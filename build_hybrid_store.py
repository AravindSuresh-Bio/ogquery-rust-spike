"""Add a realistic format-0.4.0 Hybrid benchmark store (Dense core + Ragged overflow)."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
import zarr
from zarr.codecs import BloscCodec, BytesCodec

OUT = Path("/home/aravind/oss/ogquery-rust-spike/stores/bench_hybrid")


def blosc_codec(typesize: int) -> BloscCodec:
    return BloscCodec(cname="zstd", clevel=3, shuffle="bitshuffle", typesize=typesize)


def main() -> None:
    t0 = time.perf_counter()
    if OUT.exists():
        shutil.rmtree(OUT)
    zarr.config.set({"array.write_empty_chunks": True})
    root = zarr.open_group(str(OUT / "data.zarr"), mode="w", zarr_format=3)
    rng = np.random.default_rng(77)

    # Dense core: 200k x 128 (~25.6M cells/plane)
    n_var, n_ana = 200_000, 128
    d_inner, d_shard = (1000, 64), (10_000, 128)
    dz = root.create_array("z", shape=(n_var, n_ana), shards=d_shard, chunks=d_inner, dtype=np.int16, fill_value=-32768, compressors=blosc_codec(2))
    dse = root.create_array("se", shape=(n_var, n_ana), shards=d_shard, chunks=d_inner, dtype=np.int8, fill_value=-128, compressors=blosc_codec(1))
    deaf = root.create_array("eaf", shape=(n_var, n_ana), shards=d_shard, chunks=d_inner, dtype=np.int8, fill_value=-128, compressors=blosc_codec(1))
    dr2 = root.create_array("r2_pred", shape=(n_var, n_ana), shards=d_shard, chunks=d_inner, dtype=np.uint8, fill_value=255, compressors=blosc_codec(1))
    for r0 in range(0, n_var, d_shard[0]):
        r1 = min(r0 + d_shard[0], n_var)
        h = r1 - r0
        z_blk = np.clip(rng.normal(0.0, 1000.0, size=(h, n_ana)), -32700, 32700).astype(np.int16)
        se_blk = np.clip(rng.normal(0.0, 15.0, size=(h, n_ana)), -120, 120).astype(np.int8)
        eaf_blk = np.clip(rng.normal(0.0, 10.0, size=(h, n_ana)), -120, 120).astype(np.int8)
        r2_blk = rng.choice(np.array([255, 180, 220, 254, 254, 254, 254, 254, 254, 254], dtype=np.uint8), size=(h, n_ana))
        miss = r2_blk == 255
        z_blk[miss] = -32768; se_blk[miss] = -128; eaf_blk[miss] = -128
        dz[r0:r1, :] = z_blk; dse[r0:r1, :] = se_blk; deaf[r0:r1, :] = eaf_blk; dr2[r0:r1, :] = r2_blk

    # Ragged overflow: 5M off-panel associations across 128 Analyses
    n_rows = 5_000_000
    r_inner, r_shard = (65_536,), (1_048_576,)
    rg = root.create_group("ragged")
    rz = rg.create_array("z", shape=(n_rows,), shards=r_shard, chunks=r_inner, dtype=np.int16, fill_value=-32768, compressors=blosc_codec(2))
    rse = rg.create_array("se", shape=(n_rows,), shards=r_shard, chunks=r_inner, dtype=np.int8, fill_value=-128, compressors=blosc_codec(1))
    reaf = rg.create_array("eaf", shape=(n_rows,), shards=r_shard, chunks=r_inner, dtype=np.int8, fill_value=-128, compressors=blosc_codec(1))
    rr2 = rg.create_array("r2_pred", shape=(n_rows,), shards=r_shard, chunks=r_inner, dtype=np.uint8, fill_value=255, compressors=blosc_codec(1))
    rvi = rg.create_array("variant_index", shape=(n_rows,), shards=r_shard, chunks=r_inner, dtype=np.int32, fill_value=-1, compressors=blosc_codec(4))
    per = n_rows // n_ana
    offsets = np.zeros(n_ana + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([per + (1 if i < n_rows % n_ana else 0) for i in range(n_ana)])
    rg.create_array("offsets", data=offsets, chunks=(len(offsets),), compressors=None, serializer=BytesCodec(endian="little"))
    for s0 in range(0, n_rows, r_shard[0]):
        s1 = min(s0 + r_shard[0], n_rows)
        m = s1 - s0
        rz[s0:s1] = np.clip(rng.normal(0.0, 1200.0, size=m), -32700, 32700).astype(np.int16)
        rse[s0:s1] = np.clip(rng.normal(0.0, 15.0, size=m), -120, 120).astype(np.int8)
        reaf[s0:s1] = np.clip(rng.normal(0.0, 10.0, size=m), -120, 120).astype(np.int8)
        rr2[s0:s1] = rng.choice(np.array([180, 220, 254, 254, 254, 254], dtype=np.uint8), size=m)
        rvi[s0:s1] = (np.arange(m, dtype=np.int32) * 3 + (s0 % 7)) % 1_000_000

    size_mb = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / (1024 * 1024)
    meta = {
        "kind": "hybrid",
        "path": str(OUT),
        "dense_n_variants": n_var,
        "dense_n_analyses": n_ana,
        "ragged_n_rows": n_rows,
        "size_mb": round(size_mb, 2),
        "build_s": round(time.perf_counter() - t0, 2),
    }
    (OUT / "bench_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
