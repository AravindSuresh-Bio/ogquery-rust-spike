"""Comprehensive #489 benchmark: Dense + Ragged + Hybrid + 0.4.0 contract verification.

Compares:
  - Python shipped (FusedCodecPipeline max_workers=1, numcodecs.blosc.use_threads=True)
  - ogquery's banded fork pool (on whole-Analysis read)
  - Rust ogquery_rs v2 (zero-copy bulk LE copy, cached shard CRC32C decoders, flat rayon pool)
    across n_threads in [1, 2, 4, 8, 12].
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
from ogquery.banded import bands_of, pooled

STORES = Path("/home/aravind/oss/ogquery-rust-spike/stores")
CONTRACT_040 = Path("/home/aravind/oss/ogquery/tests/contract/0.4.0/releases")
THREADS_SWEEP = [1, 2, 4, 8, 12]


def digest(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).view(np.uint8)).hexdigest()[:16]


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


def verify_contract_040() -> list[dict]:
    checks = []
    for rel_dir in sorted(CONTRACT_040.iterdir()):
        dz = rel_dir / "data.zarr"
        if not rel_dir.is_dir() or not dz.exists():
            continue
        grp = zarr.open_group(str(dz), mode="r")
        if all(k in grp for k in ("z", "se", "eaf", "r2_pred")):
            nr, nc = grp["z"].shape
            rows, cols = list(range(nr)), list(range(nc))
            pz = np.asarray(grp["z"].oindex[rows, cols])
            pse = np.asarray(grp["se"].oindex[rows, cols])
            peaf = np.asarray(grp["eaf"].oindex[rows, cols])
            pr2 = np.asarray(grp["r2_pred"].oindex[rows, cols])
            dr = ogquery_rs.DenseReader(str(dz), n_threads=4, validate_checksums=True)
            rz, rse, reaf, rr2 = dr.oindex_4(rows, cols)
            assert np.array_equal(pz, rz) and np.array_equal(pse, rse) and np.array_equal(peaf, reaf) and np.array_equal(pr2, rr2)
            checks.append({"release": rel_dir.name, "layout": "dense", "digest": digest(rz), "ok": True})
        if "ragged" in grp and all(k in grp["ragged"] for k in ("z", "se", "eaf", "r2_pred", "variant_index")):
            rg = grp["ragged"]
            n = int(rg["z"].shape[0])
            pz, pse, peaf, pr2, pvi = (np.asarray(rg[k][:]) for k in ("z", "se", "eaf", "r2_pred", "variant_index"))
            rr = ogquery_rs.RaggedReader(str(dz / "ragged"), n_threads=4, validate_checksums=True)
            rz, rse, reaf, rr2, rvi = rr.slice_5(0, n)
            assert np.array_equal(pz, rz) and np.array_equal(pse, rse) and np.array_equal(peaf, reaf) and np.array_equal(pr2, rr2) and np.array_equal(pvi, rvi)
            checks.append({"release": rel_dir.name, "layout": "ragged", "digest": digest(rz), "ok": True})
    return checks


# Module-level state for fork-based banded pool benchmark (mirrors ogquery/banded.py)
_FORK_ARRS: tuple | None = None
_FORK_COL: int = 42


def _fork_read_band(band: tuple[int, int]) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    assert _FORK_ARRS is not None
    r0, r1 = band
    dz, dse, deaf, dr2 = _FORK_ARRS
    return r0, r1, np.asarray(dz[r0:r1, _FORK_COL]), np.asarray(dse[r0:r1, _FORK_COL]), np.asarray(deaf[r0:r1, _FORK_COL]), np.asarray(dr2[r0:r1, _FORK_COL])


def main() -> None:
    print("=== 0.4.0 contract bit-for-bit verification ===")
    checks = verify_contract_040()
    for c in checks:
        print(f"  OK  {c['release']:20s} ({c['layout']:6s})  digest={c['digest']}")

    dp = str(STORES / "bench_dense" / "data.zarr")
    rp = str(STORES / "bench_ragged" / "data.zarr" / "ragged")
    hp = str(STORES / "bench_hybrid" / "data.zarr")
    hrp = str(STORES / "bench_hybrid" / "data.zarr" / "ragged")

    dm = json.loads((STORES / "bench_dense" / "bench_meta.json").read_text())
    rm = json.loads((STORES / "bench_ragged" / "bench_meta.json").read_text())
    hm = json.loads((STORES / "bench_hybrid" / "bench_meta.json").read_text())

    rng = np.random.default_rng(7)
    d_r10 = np.sort(rng.choice(dm["n_variants"], 10, replace=False)).tolist()
    d_c100 = np.sort(rng.choice(dm["n_analyses"], 100, replace=False)).tolist()
    d_r100 = np.sort(rng.choice(dm["n_variants"], 100, replace=False)).tolist()
    d_c10 = np.sort(rng.choice(dm["n_analyses"], 10, replace=False)).tolist()
    d_phe = dm["n_variants"] // 2
    d_reg_r = list(range(50_000, 51_000))
    d_reg_c = np.sort(rng.choice(dm["n_analyses"], 100, replace=False)).tolist()
    d_col = 42

    h_r10 = np.sort(rng.choice(hm["dense_n_variants"], 10, replace=False)).tolist()
    h_c64 = np.sort(rng.choice(hm["dense_n_analyses"], 64, replace=False)).tolist()
    h_col = 19

    d_grp = zarr.open_group(dp, mode="r")
    dz, dse, deaf, dr2 = d_grp["z"], d_grp["se"], d_grp["eaf"], d_grp["r2_pred"]
    r_grp = zarr.open_group(rp, mode="r")
    rz, rse, reaf, rr2, rvi = r_grp["z"], r_grp["se"], r_grp["eaf"], r_grp["r2_pred"], r_grp["variant_index"]
    r_off = np.asarray(r_grp["offsets"][:])
    ra, rb = int(r_off[10]), int(r_off[26])

    h_grp = zarr.open_group(hp, mode="r")
    hz, hse, heaf, hr2 = h_grp["z"], h_grp["se"], h_grp["eaf"], h_grp["r2_pred"]
    hr_grp = zarr.open_group(hrp, mode="r")
    hrz, hrse, hreaf, hrr2, hrvi = hr_grp["z"], hr_grp["se"], hr_grp["eaf"], hr_grp["r2_pred"], hr_grp["variant_index"]
    hr_off = np.asarray(hr_grp["offsets"][:])
    hra, hrb = int(hr_off[10]), int(hr_off[26])

    global _FORK_ARRS, _FORK_COL
    _FORK_ARRS = (dz, dse, deaf, dr2)
    _FORK_COL = d_col

    def fork_whole_col() -> tuple[np.ndarray, ...]:
        bands = bands_of(dm["n_variants"], 10_000)
        oz = np.empty(dm["n_variants"], dtype=np.int16)
        ose = np.empty(dm["n_variants"], dtype=np.int8)
        oeaf = np.empty(dm["n_variants"], dtype=np.int8)
        or2 = np.empty(dm["n_variants"], dtype=np.uint8)
        for _band, (r0, r1, z, se, eaf, r2) in pooled(_fork_read_band, bands, workers=12):
            oz[r0:r1] = z; ose[r0:r1] = se; oeaf[r0:r1] = eaf; or2[r0:r1] = r2
        return oz, ose, oeaf, or2

    py_workloads = {
        "dense_10x100": lambda: (np.asarray(dz.oindex[d_r10, d_c100]), np.asarray(dse.oindex[d_r10, d_c100]), np.asarray(deaf.oindex[d_r10, d_c100]), np.asarray(dr2.oindex[d_r10, d_c100])),
        "dense_100x10": lambda: (np.asarray(dz.oindex[d_r100, d_c10]), np.asarray(dse.oindex[d_r100, d_c10]), np.asarray(deaf.oindex[d_r100, d_c10]), np.asarray(dr2.oindex[d_r100, d_c10])),
        "dense_phewas_1x256": lambda: (np.asarray(dz[d_phe, :]), np.asarray(dse[d_phe, :]), np.asarray(deaf[d_phe, :]), np.asarray(dr2[d_phe, :])),
        "dense_region_1000x100": lambda: (np.asarray(dz.oindex[slice(50_000, 51_000), d_reg_c]), np.asarray(dse.oindex[slice(50_000, 51_000), d_reg_c]), np.asarray(deaf.oindex[slice(50_000, 51_000), d_reg_c]), np.asarray(dr2.oindex[slice(50_000, 51_000), d_reg_c])),
        "dense_whole_col_200kx1": lambda: (np.asarray(dz[:, d_col]), np.asarray(dse[:, d_col]), np.asarray(deaf[:, d_col]), np.asarray(dr2[:, d_col])),
        "ragged_16_analyses": lambda: (np.asarray(rz[ra:rb]), np.asarray(rse[ra:rb]), np.asarray(reaf[ra:rb]), np.asarray(rr2[ra:rb]), np.asarray(rvi[ra:rb])),
        "ragged_full_z_scan": lambda: (np.asarray(rz[:]),),
        "hybrid_dense_10x64": lambda: (np.asarray(hz.oindex[h_r10, h_c64]), np.asarray(hse.oindex[h_r10, h_c64]), np.asarray(heaf.oindex[h_r10, h_c64]), np.asarray(hr2.oindex[h_r10, h_c64])),
        "hybrid_dense_col": lambda: (np.asarray(hz[:, h_col]), np.asarray(hse[:, h_col]), np.asarray(heaf[:, h_col]), np.asarray(hr2[:, h_col])),
        "hybrid_overflow_16a": lambda: (np.asarray(hrz[hra:hrb]), np.asarray(hrse[hra:hrb]), np.asarray(hreaf[hra:hrb]), np.asarray(hrr2[hra:hrb]), np.asarray(hrvi[hra:hrb])),
        "hybrid_overflow_z_5M": lambda: (np.asarray(hrz[:]),),
    }

    print("\n=== Python shipped baseline (fused=1, blosc=ON) ===")
    py_res = {}
    for name, fn in py_workloads.items():
        r = time_fn(fn)
        py_res[name] = r
        print(f"  {name:24s} cold={r['cold_ms']:7.2f}ms  warm={r['warm_median_ms']:7.2f}ms  dig={r['digest']}")

    fork_res = time_fn(fork_whole_col, reps=5)
    assert fork_res["digest"] == py_res["dense_whole_col_200kx1"]["digest"]
    print(f"\n=== ogquery fork pool (12 workers) dense_whole_col_200kx1 ===")
    print(f"  dense_whole_col_200kx1   cold={fork_res['cold_ms']:7.2f}ms  warm={fork_res['warm_median_ms']:7.2f}ms  speedup={py_res['dense_whole_col_200kx1']['warm_median_ms']/fork_res['warm_median_ms']:.2f}x  dig={fork_res['digest']}")

    rust_res: dict[str, dict[str, dict]] = {}
    for t in THREADS_SWEEP:
        dr = ogquery_rs.DenseReader(dp, n_threads=t, validate_checksums=True)
        rr = ogquery_rs.RaggedReader(rp, n_threads=t, validate_checksums=True)
        hdr = ogquery_rs.DenseReader(hp, n_threads=t, validate_checksums=True)
        hrr = ogquery_rs.RaggedReader(hrp, n_threads=t, validate_checksums=True)
        print(f"\n=== Rust zarrs v2 zero-copy (n_threads={t}, crc32c=ON) ===")
        rs_workloads = {
            "dense_10x100": lambda dr=dr: dr.oindex_4(d_r10, d_c100),
            "dense_100x10": lambda dr=dr: dr.oindex_4(d_r100, d_c10),
            "dense_phewas_1x256": lambda dr=dr: dr.phewas_4(d_phe),
            "dense_region_1000x100": lambda dr=dr: dr.oindex_4(d_reg_r, d_reg_c),
            "dense_whole_col_200kx1": lambda dr=dr: dr.col_4(d_col),
            "ragged_16_analyses": lambda rr=rr: rr.slice_5(ra, rb),
            "ragged_full_z_scan": lambda rr=rr: (rr.z_slice(0, rm["n_rows"]),),
            "hybrid_dense_10x64": lambda hdr=hdr: hdr.oindex_4(h_r10, h_c64),
            "hybrid_dense_col": lambda hdr=hdr: hdr.col_4(h_col),
            "hybrid_overflow_16a": lambda hrr=hrr: hrr.slice_5(hra, hrb),
            "hybrid_overflow_z_5M": lambda hrr=hrr: (hrr.z_slice(0, hm["ragged_n_rows"]),),
        }
        row = {}
        for name, fn in rs_workloads.items():
            r = time_fn(fn)
            assert r["digest"] == py_res[name]["digest"], f"DIGEST MISMATCH {name} t={t}"
            r["speedup_vs_python"] = round(py_res[name]["warm_median_ms"] / max(r["warm_median_ms"], 1e-6), 2)
            row[name] = r
            print(f"  {name:24s} cold={r['cold_ms']:7.2f}ms  warm={r['warm_median_ms']:7.2f}ms  speedup={r['speedup_vs_python']:6.2f}x  dig={r['digest']}")
        rust_res[str(t)] = row

    rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    out = {
        "host_cpus": os.cpu_count(),
        "peak_rss_mb": rss_mb,
        "stores": {"dense": dm, "ragged": rm, "hybrid": hm},
        "contract_040_checks": checks,
        "python_shipped": py_res,
        "ogquery_fork_pool_12": fork_res,
        "rust_zarrs_v2": rust_res,
    }
    out_path = Path("/home/aravind/oss/ogquery-rust-spike/bench_v2_all_layouts.json")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nALL 0.4.0 CONTRACT + DENSE + RAGGED + HYBRID DIGESTS BIT-FOR-BIT EQUAL! Saved {out_path} (RSS {rss_mb} MB)")


if __name__ == "__main__":
    main()
