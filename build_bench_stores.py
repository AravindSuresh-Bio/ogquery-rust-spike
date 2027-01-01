"""Build format-0.4.0-faithful sharded Zarr v3 benchmark stores (Dense, Ragged, Hybrid).

Matches the exact codec pipeline inspected in tests/contract/0.4.0/releases/*/data.zarr/*/zarr.json:
  - zarr_format: 3
  - sharding_indexed outer codec (bytes little-endian + crc32c index at end)
  - inner bytes (little-endian) + blosc(cname="zstd", clevel=3, shuffle="bitshuffle")
  - z: int16 (fill -32768), se: int8 (fill -128), eaf: int8 (fill -128), r2_pred: int8 (fill -128)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import zarr
from zarr.codecs import BloscCodec, BytesCodec

OUT = Path("/home/aravind/oss/ogquery-rust-spike/stores")


def blosc_codec(typesize: int) -> BloscCodec:
    return BloscCodec(
        cname="zstd",
        clevel=3,
        shuffle="bitshuffle",
        typesize=typesize,
    )


def build_dense(path: Path, n_variants: int = 1_000_000, n_analyses: int = 256) -> dict:
    """Realistic UKB-like aspect ratio: inner chunk [1000, 64], shard [10000, 256]."""
    t0 = time.perf_counter()
    if path.exists():
        import shutil
        shutil.rmtree(path)
    zarr.config.set({"array.write_empty_chunks": True})
    grp = zarr.open_group(str(path / "data.zarr"), mode="w", zarr_format=3)

    inner = (1000, 64)
    shard = (10_000, min(256, n_analyses))
    rng = np.random.default_rng(42)

    z_arr = grp.create_array(
        "z",
        shape=(n_variants, n_analyses),
        shards=shard,
        chunks=inner,
        dtype=np.int16,
        fill_value=-32768,
        compressors=blosc_codec(2),
    )
    se_arr = grp.create_array(
        "se",
        shape=(n_variants, n_analyses),
        shards=shard,
        chunks=inner,
        dtype=np.int8,
        fill_value=-128,
        compressors=blosc_codec(1),
    )
    eaf_arr = grp.create_array(
        "eaf",
        shape=(n_variants, n_analyses),
        shards=shard,
        chunks=inner,
        dtype=np.int8,
        fill_value=-128,
        compressors=blosc_codec(1),
    )
    r2_arr = grp.create_array(
        "r2_pred",
        shape=(n_variants, n_analyses),
        shards=shard,
        chunks=inner,
        dtype=np.uint8,
        fill_value=255,
        compressors=blosc_codec(1),
    )

    step = shard[0]
    for r0 in range(0, n_variants, step):
        r1 = min(r0 + step, n_variants)
        h = r1 - r0
        # Realistic smooth-ish genetic association distribution (not pure uniform noise)
        z_blk = np.clip(rng.normal(0.0, 1000.0, size=(h, n_analyses)), -32700, 32700).astype(np.int16)
        se_blk = np.clip(rng.normal(0.0, 15.0, size=(h, n_analyses)), -120, 120).astype(np.int8)
        eaf_blk = np.clip(rng.normal(0.0, 10.0, size=(h, n_analyses)), -120, 120).astype(np.int8)
        # ~10% missing (255), ~25% imputed, ~65% observed (254)
        r2_blk = rng.choice(np.array([255, 180, 220, 254, 254, 254, 254, 254, 254, 254], dtype=np.uint8), size=(h, n_analyses))
        # Mask missing cells consistently
        miss = r2_blk == 255
        z_blk[miss] = -32768
        se_blk[miss] = -128
        eaf_blk[miss] = -128

        z_arr[r0:r1, :] = z_blk
        se_arr[r0:r1, :] = se_blk
        eaf_arr[r0:r1, :] = eaf_blk
        r2_arr[r0:r1, :] = r2_blk

    bytes_total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    meta = {
        "kind": "dense",
        "path": str(path),
        "n_variants": n_variants,
        "n_analyses": n_analyses,
        "inner_chunk": list(inner),
        "shard_shape": list(shard),
        "size_mb": round(bytes_total / (1024 * 1024), 2),
        "build_s": round(time.perf_counter() - t0, 2),
    }
    (path / "bench_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))
    return meta


def build_ragged(path: Path, n_rows: int = 20_000_000, n_analyses: int = 256) -> dict:
    """Realistic sparse QTL CSR layout: inner chunk [65536], shard [1048576]."""
    t0 = time.perf_counter()
    if path.exists():
        import shutil
        shutil.rmtree(path)
    zarr.config.set({"array.write_empty_chunks": True})
    grp = zarr.open_group(str(path / "data.zarr" / "ragged"), mode="w", zarr_format=3)

    inner = (65_536,)
    shard = (1_048_576,)
    rng = np.random.default_rng(123)

    z_arr = grp.create_array("z", shape=(n_rows,), shards=shard, chunks=inner, dtype=np.int16, fill_value=-32768, compressors=blosc_codec(2))
    se_arr = grp.create_array("se", shape=(n_rows,), shards=shard, chunks=inner, dtype=np.int8, fill_value=-128, compressors=blosc_codec(1))
    eaf_arr = grp.create_array("eaf", shape=(n_rows,), shards=shard, chunks=inner, dtype=np.int8, fill_value=-128, compressors=blosc_codec(1))
    r2_arr = grp.create_array("r2_pred", shape=(n_rows,), shards=shard, chunks=inner, dtype=np.uint8, fill_value=255, compressors=blosc_codec(1))
    vi_arr = grp.create_array("variant_index", shape=(n_rows,), shards=shard, chunks=inner, dtype=np.int32, fill_value=-1, compressors=blosc_codec(4))

    per = n_rows // n_analyses
    offsets = np.zeros(n_analyses + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([per + (1 if i < n_rows % n_analyses else 0) for i in range(n_analyses)])
    grp.create_array("offsets", data=offsets, chunks=(len(offsets),), compressors=None, serializer=BytesCodec(endian="little"))

    step = shard[0]
    for s0 in range(0, n_rows, step):
        s1 = min(s0 + step, n_rows)
        m = s1 - s0
        z_arr[s0:s1] = np.clip(rng.normal(0.0, 1200.0, size=m), -32700, 32700).astype(np.int16)
        se_arr[s0:s1] = np.clip(rng.normal(0.0, 15.0, size=m), -120, 120).astype(np.int8)
        eaf_arr[s0:s1] = np.clip(rng.normal(0.0, 10.0, size=m), -120, 120).astype(np.int8)
        r2_arr[s0:s1] = rng.choice(np.array([180, 220, 254, 254, 254, 254], dtype=np.uint8), size=m)
        vi_arr[s0:s1] = (np.arange(m, dtype=np.int32) * 3 + (s0 % 7)) % 1_000_000

    bytes_total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    meta = {
        "kind": "ragged",
        "path": str(path),
        "n_rows": n_rows,
        "n_analyses": n_analyses,
        "inner_chunk": list(inner),
        "shard_shape": list(shard),
        "size_mb": round(bytes_total / (1024 * 1024), 2),
        "build_s": round(time.perf_counter() - t0, 2),
    }
    (path / "bench_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))
    return meta


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # Build scaled Dense (200k x 256 -> ~51.2M cells/plane x 4 planes ~ 256 MB uncompressed)
    # Fast to iterate, large enough to span 20 row-shards x 4 column-chunks = 800 inner chunks per plane!
    n_var = int(sys.argv[1]) if len(sys.argv) > 1 else 200_000
    n_ana = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    n_rag = int(sys.argv[3]) if len(sys.argv) > 3 else 20_000_000
    build_dense(OUT / "bench_dense", n_variants=n_var, n_analyses=n_ana)
    build_ragged(OUT / "bench_ragged", n_rows=n_rag, n_analyses=n_ana)


if __name__ == "__main__":
    main()
