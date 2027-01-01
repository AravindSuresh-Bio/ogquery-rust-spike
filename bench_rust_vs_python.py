"""Head-to-head benchmark v1: shipped Python ogquery vs persistent Rust zarrs/rayon kernel.

Uses persistent DenseReader/RaggedReader handles (same lifecycle as Python zarr Group handles),
inner-subchunk decoding via ArrayShardedExt + cached shard partial decoders, single flat rayon
pool, and CodecOptions.concurrent_target=1 (zero nested Blosc oversubscription).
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
CONTRACT_040 = Path("/home/aravind/oss/ogquery/tests/contract/0.4.0/releases")
THREADS_SWEEP = [1, 2, 4, 8, 12]


def digest(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).view(np.uint8)).hexdigest()[:16]


def verify_contract_040() -> list[dict]:
    checks = []
    for rel_dir in sorted(CONTRACT_040.iterdir()):
        if not rel_dir.is_dir():
            continue
        data_zarr = rel_dir / "data.zarr"
        if not data_zarr.exists():
            continue
        grp = zarr.open_group(str(data_zarr), mode="r")
        if all(k in grp for k in ("z", "se", "eaf", "r2_pred")):
            n_r, n_c = grp["z"].shape
            rows = list(range(n_r))
            cols = list(range(n_c))
            pz = np.asarray(grp["z"].oindex[rows, cols])
            pse = np.asarray(grp["se"].oindex[rows, cols])
            peaf = np.asarray(grp["eaf"].oindex[rows, cols])
            pr2 = np.asarray(grp["r2_pred"].oindex[rows, cols])
            dr = ogquery_rs.DenseReader(str(data_zarr), n_threads=4, validate_checksums=True)
            rz, rse, reaf, rr2 = dr.oindex_4(rows, cols)
            assert np.array_equal(pz, rz) and np.array_equal(pse, rse) and np.array_equal(peaf, reaf) and np.array_equal(pr2, rr2), f"MISMATCH {rel_dir.name}"
            checks.append({"release": rel_dir.name, "layout": "dense", "shape": [n_r, n_c], "digest": digest(rz), "ok": True})
        if "ragged" in grp and all(k in grp["ragged"] for k in ("z", "se", "eaf", "r2_pred", "variant_index")):
            rg = grp["ragged"]
            n = int(rg["z"].shape[0])
            pz = np.asarray(rg["z"][:])
            pse = np.asarray(rg["se"][:])
            peaf = np.asarray(rg["eaf"][:])
            pr2 = np.asarray(rg["r2_pred"][:])
            pvi = np.asarray(rg["variant_index"][:])
            rr = ogquery_rs.RaggedReader(str(data_zarr / "ragged"), n_threads=4, validate_checksums=True)
            rz, rse, reaf, rr2, rvi = rr.slice_5(0, n)
            assert np.array_equal(pz, rz) and np.array_equal(pse, rse) and np.array_equal(peaf, reaf) and np.array_equal(pr2, rr2) and np.array_equal(pvi, rvi), f"MISMATCH {rel_dir.name}"
            checks.append({"release": rel_dir.name, "layout": "ragged", "n_rows": n, "digest": digest(rz), "ok": True})
    return checks


def time_fn(fn, reps: int = 9) -> dict:
    times = []
    out = None
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    warm = sorted(times[1:])
    return {
        "cold_ms": round(times[0], 2),
        "warm_median_ms": round(warm[len(warm) // 2], 2),
        "warm_min_ms": round(min(warm), 2),
        "warm_max_ms": round(max(warm), 2),
        "digest": digest(out[0]),
    }


def main() -> None:
    print("=== Verifying bit-for-bit equality on 0.4.0 contract releases ===")
    checks = verify_contract_040()
    for c in checks:
        print(f"  OK  {c['release']:20s} ({c['layout']:6s})  digest={c['digest']}")

    dense_path = str(STORES / "bench_dense" / "data.zarr")
    ragged_path = str(STORES / "bench_ragged" / "data.zarr" / "ragged")
    dense_meta = json.loads((STORES / "bench_dense" / "bench_meta.json").read_text())
    rag_meta = json.loads((STORES / "bench_ragged" / "bench_meta.json").read_text())
    n_var = dense_meta["n_variants"]
    n_ana = dense_meta["n_analyses"]
    n_rows = rag_meta["n_rows"]

    rng = np.random.default_rng(7)
    scat_10x100_r = np.sort(rng.choice(n_var, size=10, replace=False)).tolist()
    scat_10x100_c = np.sort(rng.choice(n_ana, size=100, replace=False)).tolist()
    scat_100x10_r = np.sort(rng.choice(n_var, size=100, replace=False)).tolist()
    scat_100x10_c = np.sort(rng.choice(n_ana, size=10, replace=False)).tolist()
    phewas_r = int(n_var // 2)
    reg_rows = list(range(50_000, 51_000))
    reg_c = np.sort(rng.choice(n_ana, size=100, replace=False)).tolist()
    whole_col = 42

    dense = zarr.open_group(dense_path, mode="r")
    dz, dse, deaf, dr2 = dense["z"], dense["se"], dense["eaf"], dense["r2_pred"]
    ragged = zarr.open_group(ragged_path, mode="r")
    rz, rse, reaf, rr2, rvi = ragged["z"], ragged["se"], ragged["eaf"], ragged["r2_pred"], ragged["variant_index"]
    offsets = np.asarray(ragged["offsets"][:])
    rag_a, rag_b = int(offsets[10]), int(offsets[26])

    py_workloads = {
        "dense_10x100": lambda: (np.asarray(dz.oindex[scat_10x100_r, scat_10x100_c]), np.asarray(dse.oindex[scat_10x100_r, scat_10x100_c]), np.asarray(deaf.oindex[scat_10x100_r, scat_10x100_c]), np.asarray(dr2.oindex[scat_10x100_r, scat_10x100_c])),
        "dense_100x10": lambda: (np.asarray(dz.oindex[scat_100x10_r, scat_100x10_c]), np.asarray(dse.oindex[scat_100x10_r, scat_100x10_c]), np.asarray(deaf.oindex[scat_100x10_r, scat_100x10_c]), np.asarray(dr2.oindex[scat_100x10_r, scat_100x10_c])),
        "dense_phewas_1x256": lambda: (np.asarray(dz[phewas_r, :]), np.asarray(dse[phewas_r, :]), np.asarray(deaf[phewas_r, :]), np.asarray(dr2[phewas_r, :])),
        "dense_region_1000x100": lambda: (np.asarray(dz.oindex[slice(50_000, 51_000), reg_c]), np.asarray(dse.oindex[slice(50_000, 51_000), reg_c]), np.asarray(deaf.oindex[slice(50_000, 51_000), reg_c]), np.asarray(dr2.oindex[slice(50_000, 51_000), reg_c])),
        "dense_whole_col_200kx1": lambda: (np.asarray(dz[:, whole_col]), np.asarray(dse[:, whole_col]), np.asarray(deaf[:, whole_col]), np.asarray(dr2[:, whole_col])),
        "ragged_16_analyses": lambda: (np.asarray(rz[rag_a:rag_b]), np.asarray(rse[rag_a:rag_b]), np.asarray(reaf[rag_a:rag_b]), np.asarray(rr2[rag_a:rag_b]), np.asarray(rvi[rag_a:rag_b])),
        "ragged_full_z_scan": lambda: (np.asarray(rz[:]),),
    }

    print("\n=== Python shipped baseline ===")
    py_res = {}
    for name, fn in py_workloads.items():
        r = time_fn(fn)
        py_res[name] = r
        print(f"  {name:24s} cold={r['cold_ms']:7.2f}ms  warm={r['warm_median_ms']:7.2f}ms  dig={r['digest']}")

    rust_res: dict[str, dict[str, dict]] = {}
    for t in THREADS_SWEEP:
        dr = ogquery_rs.DenseReader(dense_path, n_threads=t, validate_checksums=True)
        rr = ogquery_rs.RaggedReader(ragged_path, n_threads=t, validate_checksums=True)
        print(f"\n=== Rust zarrs v1 subchunk+cached (n_threads={t}, crc32c=ON) ===")
        rs_workloads = {
            "dense_10x100": lambda dr=dr: dr.oindex_4(scat_10x100_r, scat_10x100_c),
            "dense_100x10": lambda dr=dr: dr.oindex_4(scat_100x10_r, scat_100x10_c),
            "dense_phewas_1x256": lambda dr=dr: dr.phewas_4(phewas_r),
            "dense_region_1000x100": lambda dr=dr: dr.oindex_4(reg_rows, reg_c),
            "dense_whole_col_200kx1": lambda dr=dr: dr.col_4(whole_col),
            "ragged_16_analyses": lambda rr=rr: rr.slice_5(rag_a, rag_b),
            "ragged_full_z_scan": lambda rr=rr: (rr.z_slice(0, n_rows),),
        }
        row = {}
        for name, fn in rs_workloads.items():
            r = time_fn(fn)
            assert r["digest"] == py_res[name]["digest"], f"DIGEST MISMATCH {name} t={t}: {r['digest']} != {py_res[name]['digest']}"
            speedup = py_res[name]["warm_median_ms"] / max(r["warm_median_ms"], 1e-6)
            r["speedup_vs_python"] = round(speedup, 2)
            row[name] = r
            print(f"  {name:24s} cold={r['cold_ms']:7.2f}ms  warm={r['warm_median_ms']:7.2f}ms  speedup={speedup:6.2f}x  dig={r['digest']}")
        rust_res[str(t)] = row

    rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    out = {
        "host_cpus": os.cpu_count(),
        "peak_rss_mb": rss_mb,
        "contract_040_checks": checks,
        "python_shipped": py_res,
        "rust_zarrs_v1": rust_res,
    }
    out_path = Path("/home/aravind/oss/ogquery-rust-spike/rust_vs_python_v1_results.json")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nALL CONTRACT & BENCHMARK DIGESTS BIT-FOR-BIT EQUAL! Saved {out_path} (RSS {rss_mb} MB)")


if __name__ == "__main__":
    main()
