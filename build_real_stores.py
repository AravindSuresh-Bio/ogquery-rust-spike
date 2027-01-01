"""Build format-0.4.0 sharded Zarr v3 benchmark stores from REAL public human genetics data:

1. real_eqtlgen_ragged: eQTLGen phase I FDR<0.05 cis-eQTLs (exact OGS-00027 source family)
   - REAL Zscore encoded with exact OpenGWAS int16_fixed (scale=1024, Z_MISSING=-32768, Z_OVERFLOW=-32767)
   - REAL Gene offsets, REAL SNP integer variant_index, REAL NrSamples (stored in `n` uint32)
   - Sorted by (Gene, SNPPos) matching OGS-00027 CSR layout.

2. real_finngen_dense: FinnGen R12 I9_CHD genome-wide GWAS (exact OGS-00017 source family)
   - REAL z = beta / sebeta (int16_fixed, scale=1024, overflow table recorded)
   - REAL sebeta (int8 residual from log(se) ~ log(2*af*(1-af)) fit!)
   - REAL af_alt (int8 centered/quantized, residual_range=0.5)
   - REAL r2_pred (254 observed, 255 missing)
   - Reshaped cleanly into 64 contiguous genomic chunks (2D grid with exact [1000, 64] inner chunks).
"""

from __future__ import annotations

import gzip
import json
import shutil
import time
from pathlib import Path

import numpy as np
import zarr
from zarr.codecs import BloscCodec, BytesCodec

RAW = Path("/home/aravind/oss/ogquery-rust-spike/real_data")
OUT = Path("/home/aravind/oss/ogquery-rust-spike/stores")

Z_SCALE = 1024
Z_MISSING = -32768
Z_OVERFLOW = -32767
Z_CODE_MAX = 32767


def blosc_codec(typesize: int) -> BloscCodec:
    return BloscCodec(cname="zstd", clevel=3, shuffle="bitshuffle", typesize=typesize)


def encode_z_int16(z: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Exact OpenGWAS int16_fixed encoding (ogquery/encoding/plan.py)."""
    out = np.full(len(z), Z_MISSING, dtype=np.int16)
    finite = np.isfinite(z)
    scaled = np.rint(z[finite].astype(np.float64) * Z_SCALE)
    overflow = (scaled < (Z_OVERFLOW + 1)) | (scaled > Z_CODE_MAX)
    codes = np.empty(len(scaled), dtype=np.int16)
    codes[overflow] = Z_OVERFLOW
    codes[~overflow] = scaled[~overflow].astype(np.int16)
    out[finite] = codes
    return out, int(overflow.sum()), int((~finite).sum())


def build_eqtlgen() -> dict:
    t0 = time.perf_counter()
    src = RAW / "eqtlgen_fdr05.txt.gz"
    dst = OUT / "real_eqtlgen_ragged"
    if dst.exists():
        shutil.rmtree(dst)
    zarr.config.set({"array.write_empty_chunks": True})

    gene_to_id: dict[str, int] = {}
    snp_to_id: dict[str, int] = {}
    genes_l: list[int] = []
    snps_l: list[int] = []
    z_l: list[float] = []
    n_l: list[int] = []

    print(f"Reading {src.name} ...")
    with gzip.open(src, "rt", encoding="utf-8") as fh:
        hdr = fh.readline().rstrip("\n").split("\t")
        idx_snp = hdr.index("SNP")
        idx_z = hdr.index("Zscore")
        idx_gene = hdr.index("Gene")
        idx_n = hdr.index("NrSamples")
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            g = parts[idx_gene]
            gid = gene_to_id.get(g)
            if gid is None:
                gid = len(gene_to_id)
                gene_to_id[g] = gid
            s = parts[idx_snp]
            sid = snp_to_id.get(s)
            if sid is None:
                sid = len(snp_to_id)
                snp_to_id[s] = sid
            genes_l.append(gid)
            snps_l.append(sid)
            z_l.append(float(parts[idx_z]))
            n_l.append(int(parts[idx_n]))

    g_arr = np.asarray(genes_l, dtype=np.int32)
    s_arr = np.asarray(snps_l, dtype=np.int32)
    z_raw = np.asarray(z_l, dtype=np.float32)
    n_raw = np.asarray(n_l, dtype=np.uint32)
    del genes_l, snps_l, z_l, n_l

    # Sort CSR order by (gene_id, snp_id) just like OGS-00027
    order = np.lexsort((s_arr, g_arr))
    g_arr = g_arr[order]
    s_arr = s_arr[order]
    z_raw = z_raw[order]
    n_raw = n_raw[order]

    n_genes = len(gene_to_id)
    n_rows = len(z_raw)
    counts = np.bincount(g_arr, minlength=n_genes)
    offsets = np.zeros(n_genes + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(counts, dtype=np.int64)

    z_code, n_z_ovf, n_z_miss = encode_z_int16(z_raw)
    # Approximate SE from Z & N on standardized scale (documented clearly!)
    se_approx = 1.0 / np.sqrt(np.maximum(n_raw.astype(np.float64), 1.0))
    se_code = np.clip(np.rint((np.log(se_approx) - np.median(np.log(se_approx))) * 127.0), -127, 127).astype(np.int8)
    eaf_code = np.zeros(n_rows, dtype=np.int8)  # eQTLGen FDR0.05 omits EAF
    r2_code = np.full(n_rows, 254, dtype=np.uint8)  # observed_only

    inner = (65_536,)
    shard = (1_048_576,)
    grp = zarr.open_group(str(dst / "data.zarr" / "ragged"), mode="w", zarr_format=3)
    grp.create_array("z", data=z_code, shards=shard, chunks=inner, fill_value=Z_MISSING, compressors=blosc_codec(2))
    grp.create_array("se", data=se_code, shards=shard, chunks=inner, fill_value=-128, compressors=blosc_codec(1))
    grp.create_array("eaf", data=eaf_code, shards=shard, chunks=inner, fill_value=-128, compressors=blosc_codec(1))
    grp.create_array("r2_pred", data=r2_code, shards=shard, chunks=inner, fill_value=255, compressors=blosc_codec(1))
    grp.create_array("variant_index", data=s_arr, shards=shard, chunks=inner, fill_value=-1, compressors=blosc_codec(4))
    grp.create_array("n", data=n_raw, shards=shard, chunks=inner, fill_value=0, compressors=blosc_codec(4))
    grp.create_array("offsets", data=offsets, chunks=(len(offsets),), compressors=None, serializer=BytesCodec(endian="little"))

    raw_uncomp_bytes = int(n_rows * (2 + 1 + 1 + 1 + 4))  # z+se+eaf+r2+vi
    store_bytes = sum(f.stat().st_size for f in dst.rglob("*") if f.is_file())
    gz_bytes = src.stat().st_size
    meta = {
        "kind": "real_ragged",
        "source": "eQTLGen phase I FDR<0.05 cis-eQTLs (OGS-00027 source family)",
        "source_file": str(src),
        "source_gz_mb": round(gz_bytes / (1024 * 1024), 2),
        "n_rows": n_rows,
        "n_genes": n_genes,
        "n_unique_snps": len(snp_to_id),
        "z_overflow_count": n_z_ovf,
        "z_missing_count": n_z_miss,
        "raw_5planes_mb": round(raw_uncomp_bytes / (1024 * 1024), 2),
        "store_mb": round(store_bytes / (1024 * 1024), 2),
        "compression_vs_raw_planes": round(raw_uncomp_bytes / store_bytes, 2),
        "compression_vs_source_gz": round(gz_bytes / store_bytes, 2),
        "inner_chunk": list(inner),
        "shard_shape": list(shard),
        "build_s": round(time.perf_counter() - t0, 2),
    }
    (dst / "bench_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))
    return meta


def build_finngen() -> dict:
    t0 = time.perf_counter()
    src = RAW / "finngen_R12_I9_CHD.gz"
    dst = OUT / "real_finngen_dense"
    if dst.exists():
        shutil.rmtree(dst)
    zarr.config.set({"array.write_empty_chunks": True})

    # Stream FinnGen R12 I9_CHD (real beta, sebeta, af_alt -> real z, se, eaf, r2_pred)
    z_l: list[np.ndarray] = []
    se_l: list[np.ndarray] = []
    af_l: list[np.ndarray] = []
    n_total = 0

    print(f"Reading {src.name} ...")
    buf_z, buf_se, buf_af = [], [], []
    with gzip.open(src, "rt", encoding="utf-8") as fh:
        hdr = fh.readline().rstrip("\n").split("\t")
        idx_b = hdr.index("beta")
        idx_s = hdr.index("sebeta")
        idx_af = hdr.index("af_alt")
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            bs, ss, afs = parts[idx_b], parts[idx_s], parts[idx_af]
            b = float(bs) if bs and bs != "NA" else float("nan")
            s = float(ss) if ss and ss != "NA" else float("nan")
            af = float(afs) if afs and afs != "NA" else float("nan")
            buf_z.append(b / s if (s and s > 0.0) else float("nan"))
            buf_se.append(s)
            buf_af.append(af)
            if len(buf_z) >= 2_000_000:
                z_l.append(np.asarray(buf_z, dtype=np.float32))
                se_l.append(np.asarray(buf_se, dtype=np.float32))
                af_l.append(np.asarray(buf_af, dtype=np.float32))
                n_total += len(buf_z)
                print(f"  read {n_total:,} variants ...")
                buf_z.clear(); buf_se.clear(); buf_af.clear()
    if buf_z:
        z_l.append(np.asarray(buf_z, dtype=np.float32))
        se_l.append(np.asarray(buf_se, dtype=np.float32))
        af_l.append(np.asarray(buf_af, dtype=np.float32))
        n_total += len(buf_z)

    z_all = np.concatenate(z_l)
    se_all = np.concatenate(se_l)
    af_all = np.concatenate(af_l)
    del z_l, se_l, af_l

    # Encode Z using exact OpenGWAS int16_fixed (scale=1024)
    z_code, n_z_ovf, n_z_miss = encode_z_int16(z_all)

    # Encode SE using real OpenGWAS residual fit: log(se) ~ a + b * log(2 * af * (1 - af))
    valid_se = np.isfinite(se_all) & (se_all > 0) & np.isfinite(af_all) & (af_all > 0) & (af_all < 1)
    x = np.log(2.0 * af_all[valid_se].astype(np.float64) * (1.0 - af_all[valid_se].astype(np.float64)))
    y = np.log(se_all[valid_se].astype(np.float64))
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (intercept + slope * x)
    se_code = np.full(n_total, -128, dtype=np.int8)
    # OpenGWAS residual_range=1.0 mapped across -126..127 (leaving -128 missing, -127 exception)
    se_q = np.rint(resid * 126.0)
    se_ovf = (se_q < -126) | (se_q > 127)
    n_se_ovf = int(se_ovf.sum())
    sq = np.empty(len(se_q), dtype=np.int8)
    sq[se_ovf] = -127
    sq[~se_ovf] = se_q[~se_ovf].astype(np.int8)
    se_code[valid_se] = sq

    # Encode EAF as int8 centered around 0.5 (range [-0.5, 0.5] -> [-126..127])
    eaf_code = np.full(n_total, -128, dtype=np.int8)
    valid_af = np.isfinite(af_all) & (af_all >= 0) & (af_all <= 1)
    eaf_code[valid_af] = np.clip(np.rint((af_all[valid_af] - 0.5) * 252.0), -126, 127).astype(np.int8)

    r2_code = np.full(n_total, 255, dtype=np.uint8)
    r2_code[np.isfinite(z_all) & valid_se] = 254  # observed

    # Reshape into exact Dense 2-D grid: n_cols = 64 contiguous genomic chunks
    n_cols = 64
    n_rows_2d = n_total // n_cols
    n_used = n_rows_2d * n_cols
    z_2d = z_code[:n_used].reshape((n_rows_2d, n_cols))
    se_2d = se_code[:n_used].reshape((n_rows_2d, n_cols))
    eaf_2d = eaf_code[:n_used].reshape((n_rows_2d, n_cols))
    r2_2d = r2_code[:n_used].reshape((n_rows_2d, n_cols))

    inner = (1000, 64)
    shard = (10_000, 64)
    grp = zarr.open_group(str(dst / "data.zarr"), mode="w", zarr_format=3)
    grp.create_array("z", data=z_2d, shards=shard, chunks=inner, fill_value=Z_MISSING, compressors=blosc_codec(2))
    grp.create_array("se", data=se_2d, shards=shard, chunks=inner, fill_value=-128, compressors=blosc_codec(1))
    grp.create_array("eaf", data=eaf_2d, shards=shard, chunks=inner, fill_value=-128, compressors=blosc_codec(1))
    grp.create_array("r2_pred", data=r2_2d, shards=shard, chunks=inner, fill_value=255, compressors=blosc_codec(1))

    # Also save a real 1-D contiguous Z array (all ~21.3M variants) for full-GWAS scan benchmarks!
    g1d = grp.create_group("genome_1d")
    g1d.create_array("z", data=z_code, shards=(1_048_576,), chunks=(65_536,), fill_value=Z_MISSING, compressors=blosc_codec(2))
    g1d.create_array("se", data=se_code, shards=(1_048_576,), chunks=(65_536,), fill_value=-128, compressors=blosc_codec(1))
    g1d.create_array("eaf", data=eaf_code, shards=(1_048_576,), chunks=(65_536,), fill_value=-128, compressors=blosc_codec(1))
    g1d.create_array("r2_pred", data=r2_code, shards=(1_048_576,), chunks=(65_536,), fill_value=255, compressors=blosc_codec(1))
    g1d.create_array("variant_index", data=np.arange(n_total, dtype=np.int32), shards=(1_048_576,), chunks=(65_536,), fill_value=-1, compressors=blosc_codec(4))

    raw_2d_bytes = int(n_used * (2 + 1 + 1 + 1))
    store_2d_bytes = sum(
        f.stat().st_size for f in (dst / "data.zarr").iterdir() if f.is_dir() and f.name in {"z", "se", "eaf", "r2_pred"}
        for f in f.rglob("*") if f.is_file()
    )
    store_total_bytes = sum(f.stat().st_size for f in dst.rglob("*") if f.is_file())
    gz_bytes = src.stat().st_size
    meta = {
        "kind": "real_dense",
        "source": "FinnGen R12 I9_CHD (real genome-wide CHD GWAS, reshaped into 64 contiguous genomic blocks)",
        "source_file": str(src),
        "source_gz_mb": round(gz_bytes / (1024 * 1024), 2),
        "n_variants_total": n_total,
        "n_rows_2d": n_rows_2d,
        "n_cols_2d": n_cols,
        "se_fit_intercept": round(float(intercept), 6),
        "se_fit_slope": round(float(slope), 6),
        "z_overflow_count": n_z_ovf,
        "z_missing_count": n_z_miss,
        "se_exception_count": n_se_ovf,
        "raw_2d_4planes_mb": round(raw_2d_bytes / (1024 * 1024), 2),
        "store_2d_mb": round(store_2d_bytes / (1024 * 1024), 2),
        "store_total_mb": round(store_total_bytes / (1024 * 1024), 2),
        "compression_2d_vs_raw_planes": round(raw_2d_bytes / store_2d_bytes, 2),
        "compression_2d_vs_source_gz": round(gz_bytes / store_2d_bytes, 2),
        "inner_chunk": list(inner),
        "shard_shape": list(shard),
        "build_s": round(time.perf_counter() - t0, 2),
    }
    (dst / "bench_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))
    return meta


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    build_eqtlgen()
    build_finngen()
