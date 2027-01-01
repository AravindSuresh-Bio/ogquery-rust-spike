"""Gold-standard benchmark on REAL public human genetics datasets:
  1. Real eQTLGen phase I FDR<0.05 cis-eQTLs (OGS-00027 source family)
  2. Real FinnGen R12 I9_CHD genome-wide GWAS (OGS-00017 source family)

Measures BOTH:
  - Cold-read (file pages evicted via os.posix_fadvise(POSIX_FADV_DONTNEED) before read)
  - Warm-read median (repeated reads from OS page cache)
Verifies 100% bit-for-bit SHA-256 digest equality against shipped Python ogquery.
"""

from __future__ import annotations

import hashlib
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
import zarr

import ogquery.arrays  # noqa: F401 - applies ogquery's shipped zarr/blosc config
import ogquery_rs

STORES = Path("/home/aravind/oss/ogquery-rust-spike/stores")
THREADS_SWEEP = [1, 2, 4, 8, 12]


def digest(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).view(np.uint8)).hexdigest()[:16]


def drop_store_cache(store_dir: Path) -> int:
    """Ask Linux kernel to evict this store's pages from page cache (no root needed)."""
    evicted_files = 0
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return 0
    for f in store_dir.rglob("*"):
        if f.is_file():
            try:
                fd = os.open(str(f), os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    evicted_files += 1
                finally:
                    os.close(fd)
            except OSError:
                pass
    return evicted_files


def time_warm_and_cold(fn, store_dir: Path, warm_reps: int = 7) -> dict:
    # Cold timing (after dropping this store's file pages)
    drop_store_cache(store_dir)
    t0 = time.perf_counter()
    out = fn()
    cold_ms = (time.perf_counter() - t0) * 1000.0
    dig = digest(out[0])

    # Warm timings
    warm = []
    for _ in range(warm_reps):
        t0 = time.perf_counter()
        out = fn()
        warm.append((time.perf_counter() - t0) * 1000.0)
    warm.sort()
    return {
        "cold_ms": round(cold_ms, 2),
        "warm_median_ms": round(warm[len(warm) // 2], 2),
        "warm_min_ms": round(warm[0], 2),
        "warm_max_ms": round(warm[-1], 2),
        "digest": dig,
    }


def main() -> None:
    eq_dir = STORES / "real_eqtlgen_ragged"
    eq_path = str(eq_dir / "data.zarr" / "ragged")
    eq_meta = json.loads((eq_dir / "bench_meta.json").read_text())

    fg_dir = STORES / "real_finngen_dense"
    fg_2d_path = str(fg_dir / "data.zarr")
    fg_1d_path = str(fg_dir / "data.zarr" / "genome_1d")
    fg_meta = json.loads((fg_dir / "bench_meta.json").read_text())

    print("=== Real Dataset Metadata ===")
    print(f"  eQTLGen: {eq_meta['n_rows']:,} rows, {eq_meta['n_genes']:,} genes, gz={eq_meta['source_gz_mb']} MB -> store={eq_meta['store_mb']} MB (ratio vs raw 5 planes: {eq_meta['compression_vs_raw_planes']}x, z_ovf={eq_meta['z_overflow_count']:,})")
    print(f"  FinnGen: {fg_meta['n_variants_total']:,} variants, gz={fg_meta['source_gz_mb']} MB -> 2D store={fg_meta['store_2d_mb']} MB (ratio vs raw 4 planes: {fg_meta['compression_2d_vs_raw_planes']}x, z_ovf={fg_meta['z_overflow_count']:,}, se_exc={fg_meta['se_exception_count']:,})")

    # Open Python handles
    eq_grp = zarr.open_group(eq_path, mode="r")
    ez, ese, eeaf, er2, evi = eq_grp["z"], eq_grp["se"], eq_grp["eaf"], eq_grp["r2_pred"], eq_grp["variant_index"]
    e_off = np.asarray(eq_grp["offsets"][:])
    eq_n = int(eq_meta["n_rows"])
    eq_g1 = (int(e_off[100]), int(e_off[101]))
    eq_g100 = (int(e_off[100]), int(e_off[200]))
    eq_g1000 = (int(e_off[100]), int(e_off[1100]))

    fg2 = zarr.open_group(fg_2d_path, mode="r")
    fz, fse, feaf, fr2 = fg2["z"], fg2["se"], fg2["eaf"], fg2["r2_pred"]
    fg1 = zarr.open_group(fg_1d_path, mode="r")
    gz, gse, geaf, gr2, gvi = fg1["z"], fg1["se"], fg1["eaf"], fg1["r2_pred"], fg1["variant_index"]
    fg_n = int(fg_meta["n_variants_total"])
    fg_nr = int(fg_meta["n_rows_2d"])
    fg_nc = int(fg_meta["n_cols_2d"])

    rng = np.random.default_rng(7)
    r10 = np.sort(rng.choice(fg_nr, 10, replace=False)).tolist()
    c64 = list(range(fg_nc))
    r100 = np.sort(rng.choice(fg_nr, 100, replace=False)).tolist()
    c10 = np.sort(rng.choice(fg_nc, 10, replace=False)).tolist()
    phe_r = fg_nr // 2
    reg_r = list(range(fg_nr // 3, fg_nr // 3 + 1000))
    col_i = 17

    py_defs = [
        ("eqtlgen_100_genes", eq_dir, lambda: (np.asarray(ez[eq_g100[0]:eq_g100[1]]), np.asarray(ese[eq_g100[0]:eq_g100[1]]), np.asarray(eeaf[eq_g100[0]:eq_g100[1]]), np.asarray(er2[eq_g100[0]:eq_g100[1]]), np.asarray(evi[eq_g100[0]:eq_g100[1]]))),
        ("eqtlgen_1000_genes", eq_dir, lambda: (np.asarray(ez[eq_g1000[0]:eq_g1000[1]]), np.asarray(ese[eq_g1000[0]:eq_g1000[1]]), np.asarray(eeaf[eq_g1000[0]:eq_g1000[1]]), np.asarray(er2[eq_g1000[0]:eq_g1000[1]]), np.asarray(evi[eq_g1000[0]:eq_g1000[1]]))),
        ("eqtlgen_full_5planes", eq_dir, lambda: (np.asarray(ez[:]), np.asarray(ese[:]), np.asarray(eeaf[:]), np.asarray(er2[:]), np.asarray(evi[:]))),
        ("eqtlgen_full_z_scan", eq_dir, lambda: (np.asarray(ez[:]),)),
        ("finngen_2d_10x64", fg_dir, lambda: (np.asarray(fz.oindex[r10, c64]), np.asarray(fse.oindex[r10, c64]), np.asarray(feaf.oindex[r10, c64]), np.asarray(fr2.oindex[r10, c64]))),
        ("finngen_2d_100x10", fg_dir, lambda: (np.asarray(fz.oindex[r100, c10]), np.asarray(fse.oindex[r100, c10]), np.asarray(feaf.oindex[r100, c10]), np.asarray(fr2.oindex[r100, c10]))),
        ("finngen_2d_phewas_1x64", fg_dir, lambda: (np.asarray(fz[phe_r, :]), np.asarray(fse[phe_r, :]), np.asarray(feaf[phe_r, :]), np.asarray(fr2[phe_r, :]))),
        ("finngen_2d_reg_1000x64", fg_dir, lambda: (np.asarray(fz.oindex[slice(reg_r[0], reg_r[-1] + 1), c64]), np.asarray(fse.oindex[slice(reg_r[0], reg_r[-1] + 1), c64]), np.asarray(feaf.oindex[slice(reg_r[0], reg_r[-1] + 1), c64]), np.asarray(fr2.oindex[slice(reg_r[0], reg_r[-1] + 1), c64]))),
        ("finngen_2d_col_320kx1", fg_dir, lambda: (np.asarray(fz[:, col_i]), np.asarray(fse[:, col_i]), np.asarray(feaf[:, col_i]), np.asarray(fr2[:, col_i]))),
        ("finngen_1d_full_5planes", fg_dir, lambda: (np.asarray(gz[:]), np.asarray(gse[:]), np.asarray(geaf[:]), np.asarray(gr2[:]), np.asarray(gvi[:]))),
        ("finngen_1d_full_z_scan", fg_dir, lambda: (np.asarray(gz[:]),)),
    ]

    print("\n=== Python shipped baseline (REAL DATA, cold via POSIX_FADV_DONTNEED + warm median) ===")
    py_res = {}
    for name, sdir, fn in py_defs:
        r = time_warm_and_cold(fn, sdir)
        py_res[name] = r
        print(f"  {name:24s} cold={r['cold_ms']:7.2f}ms  warm={r['warm_median_ms']:7.2f}ms  dig={r['digest']}")

    rust_res: dict[str, dict[str, dict]] = {}
    for t in THREADS_SWEEP:
        eq_r = ogquery_rs.RaggedReader(eq_path, n_threads=t, validate_checksums=True)
        fg2_r = ogquery_rs.DenseReader(fg_2d_path, n_threads=t, validate_checksums=True)
        fg1_r = ogquery_rs.RaggedReader(fg_1d_path, n_threads=t, validate_checksums=True)
        print(f"\n=== Rust zarrs v2 zero-copy (REAL DATA, n_threads={t}, crc32c=ON) ===")
        rs_defs = [
            ("eqtlgen_100_genes", eq_dir, lambda eq_r=eq_r: eq_r.slice_5(eq_g100[0], eq_g100[1])),
            ("eqtlgen_1000_genes", eq_dir, lambda eq_r=eq_r: eq_r.slice_5(eq_g1000[0], eq_g1000[1])),
            ("eqtlgen_full_5planes", eq_dir, lambda eq_r=eq_r: eq_r.slice_5(0, eq_n)),
            ("eqtlgen_full_z_scan", eq_dir, lambda eq_r=eq_r: (eq_r.z_slice(0, eq_n),)),
            ("finngen_2d_10x64", fg_dir, lambda fg2_r=fg2_r: fg2_r.oindex_4(r10, c64)),
            ("finngen_2d_100x10", fg_dir, lambda fg2_r=fg2_r: fg2_r.oindex_4(r100, c10)),
            ("finngen_2d_phewas_1x64", fg_dir, lambda fg2_r=fg2_r: fg2_r.phewas_4(phe_r)),
            ("finngen_2d_reg_1000x64", fg_dir, lambda fg2_r=fg2_r: fg2_r.oindex_4(reg_r, c64)),
            ("finngen_2d_col_320kx1", fg_dir, lambda fg2_r=fg2_r: fg2_r.col_4(col_i)),
            ("finngen_1d_full_5planes", fg_dir, lambda fg1_r=fg1_r: fg1_r.slice_5(0, fg_n)),
            ("finngen_1d_full_z_scan", fg_dir, lambda fg1_r=fg1_r: (fg1_r.z_slice(0, fg_n),)),
        ]
        row = {}
        for name, sdir, fn in rs_defs:
            r = time_warm_and_cold(fn, sdir)
            assert r["digest"] == py_res[name]["digest"], f"DIGEST MISMATCH {name} t={t}: {r['digest']} != {py_res[name]['digest']}"
            r["warm_speedup"] = round(py_res[name]["warm_median_ms"] / max(r["warm_median_ms"], 1e-6), 2)
            r["cold_speedup"] = round(py_res[name]["cold_ms"] / max(r["cold_ms"], 1e-6), 2)
            row[name] = r
            print(f"  {name:24s} cold={r['cold_ms']:7.2f}ms ({r['cold_speedup']:5.2f}x)  warm={r['warm_median_ms']:7.2f}ms ({r['warm_speedup']:5.2f}x)  dig={r['digest']}")
        rust_res[str(t)] = row

    rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    out = {
        "host_cpus": os.cpu_count(),
        "peak_rss_mb": rss_mb,
        "datasets": {"eqtlgen": eq_meta, "finngen": fg_meta},
        "python_shipped": py_res,
        "rust_zarrs_v2": rust_res,
    }
    out_path = Path("/home/aravind/oss/ogquery-rust-spike/real_data_benchmark_results.json")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nALL REAL-DATA DIGESTS BIT-FOR-BIT EQUAL! Saved {out_path} (RSS {rss_mb} MB)")


if __name__ == "__main__":
    main()
