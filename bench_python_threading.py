"""Answer opengwasdb#489's open Python threading question in fresh subprocesses.

Runs each configuration in its own process because numcodecs.blosc.use_threads and
zarr.config are process-global. Verifies SHA-256 digest equality across every config.
"""

from __future__ import annotations

import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

STORES = Path("/home/aravind/oss/ogquery-rust-spike/stores")
CONFIGS = [
    "shipped_fused_1_blosc_on",
    "fused_12_blosc_on",
    "fused_12_blosc_off",
    "batched_blosc_on",
    "batched_blosc_off",
    "threadpool_12_blosc_off",
]
THREADS = min(12, os.cpu_count() or 4)


def digest(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).view(np.uint8)).hexdigest()[:16]


def run_worker(config_name: str, reps: int = 5) -> None:
    import importlib

    import numcodecs
    import zarr

    importlib.import_module("zarr.codecs.blosc")
    zarr.config.set({"array.write_empty_chunks": True})

    if config_name == "shipped_fused_1_blosc_on":
        numcodecs.blosc.use_threads = True
        zarr.config.set(
            {"codec_pipeline.path": "zarr.core.codec_pipeline.FusedCodecPipeline", "codec_pipeline.max_workers": 1}
        )
    elif config_name == "fused_12_blosc_on":
        numcodecs.blosc.use_threads = True
        zarr.config.set(
            {"codec_pipeline.path": "zarr.core.codec_pipeline.FusedCodecPipeline", "codec_pipeline.max_workers": THREADS}
        )
    elif config_name == "fused_12_blosc_off":
        numcodecs.blosc.use_threads = False
        zarr.config.set(
            {"codec_pipeline.path": "zarr.core.codec_pipeline.FusedCodecPipeline", "codec_pipeline.max_workers": THREADS}
        )
    elif config_name == "batched_blosc_on":
        numcodecs.blosc.use_threads = True
        zarr.config.set(
            {"codec_pipeline.path": "zarr.core.codec_pipeline.BatchedCodecPipeline", "codec_pipeline.max_workers": THREADS}
        )
    elif config_name == "batched_blosc_off":
        numcodecs.blosc.use_threads = False
        zarr.config.set(
            {"codec_pipeline.path": "zarr.core.codec_pipeline.BatchedCodecPipeline", "codec_pipeline.max_workers": THREADS}
        )
    elif config_name == "threadpool_12_blosc_off":
        numcodecs.blosc.use_threads = False
        zarr.config.set(
            {"codec_pipeline.path": "zarr.core.codec_pipeline.FusedCodecPipeline", "codec_pipeline.max_workers": 1}
        )
    else:
        raise ValueError(config_name)

    dense_meta = json.loads((STORES / "bench_dense" / "bench_meta.json").read_text())
    rag_meta = json.loads((STORES / "bench_ragged" / "bench_meta.json").read_text())
    n_var = dense_meta["n_variants"]
    n_ana = dense_meta["n_analyses"]
    rng = np.random.default_rng(7)

    # Deterministic query shapes covering #477 + #489 + ogquery#58
    scat_10x100_r = np.sort(rng.choice(n_var, size=10, replace=False))
    scat_10x100_c = np.sort(rng.choice(n_ana, size=100, replace=False))
    scat_100x10_r = np.sort(rng.choice(n_var, size=100, replace=False))
    scat_100x10_c = np.sort(rng.choice(n_ana, size=10, replace=False))
    phewas_r = int(n_var // 2)
    reg_r0, reg_r1 = 50_000, 51_000
    reg_c = np.sort(rng.choice(n_ana, size=100, replace=False))
    whole_col = 42

    dense = zarr.open_group(str(STORES / "bench_dense" / "data.zarr"), mode="r")
    dz, dse, deaf, dr2 = dense["z"], dense["se"], dense["eaf"], dense["r2_pred"]

    ragged = zarr.open_group(str(STORES / "bench_ragged" / "data.zarr" / "ragged"), mode="r")
    rz, rse, reaf, rr2, rvi = ragged["z"], ragged["se"], ragged["eaf"], ragged["r2_pred"], ragged["variant_index"]
    offsets = np.asarray(ragged["offsets"][:])

    use_pool = config_name == "threadpool_12_blosc_off"

    def read_oindex_4(rows: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, ...]:
        rl, cl = rows.tolist(), cols.tolist()
        if use_pool:
            with ThreadPoolExecutor(max_workers=THREADS) as ex:
                futs = [ex.submit(lambda a: np.asarray(a.oindex[rl, cl]), arr) for arr in (dz, dse, deaf, dr2)]
                return tuple(f.result() for f in futs)
        return (
            np.asarray(dz.oindex[rl, cl]),
            np.asarray(dse.oindex[rl, cl]),
            np.asarray(deaf.oindex[rl, cl]),
            np.asarray(dr2.oindex[rl, cl]),
        )

    def read_phewas() -> tuple[np.ndarray, ...]:
        if use_pool:
            with ThreadPoolExecutor(max_workers=THREADS) as ex:
                futs = [ex.submit(lambda a: np.asarray(a[phewas_r, :]), arr) for arr in (dz, dse, deaf, dr2)]
                return tuple(f.result() for f in futs)
        return (
            np.asarray(dz[phewas_r, :]),
            np.asarray(dse[phewas_r, :]),
            np.asarray(deaf[phewas_r, :]),
            np.asarray(dr2[phewas_r, :]),
        )

    def read_region() -> tuple[np.ndarray, ...]:
        cl = reg_c.tolist()
        if use_pool:
            with ThreadPoolExecutor(max_workers=THREADS) as ex:
                futs = [ex.submit(lambda a: np.asarray(a.oindex[slice(reg_r0, reg_r1), cl]), arr) for arr in (dz, dse, deaf, dr2)]
                return tuple(f.result() for f in futs)
        return (
            np.asarray(dz.oindex[slice(reg_r0, reg_r1), cl]),
            np.asarray(dse.oindex[slice(reg_r0, reg_r1), cl]),
            np.asarray(deaf.oindex[slice(reg_r0, reg_r1), cl]),
            np.asarray(dr2.oindex[slice(reg_r0, reg_r1), cl]),
        )

    def read_whole_col() -> tuple[np.ndarray, ...]:
        if use_pool:
            step = 10_000
            bands = [(r0, min(r0 + step, n_var)) for r0 in range(0, n_var, step)]
            out_z = np.empty(n_var, dtype=np.int16)
            out_se = np.empty(n_var, dtype=np.int8)
            out_eaf = np.empty(n_var, dtype=np.int8)
            out_r2 = np.empty(n_var, dtype=np.int8)

            def fetch(b: tuple[int, int]) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                r0, r1 = b
                return r0, r1, np.asarray(dz[r0:r1, whole_col]), np.asarray(dse[r0:r1, whole_col]), np.asarray(deaf[r0:r1, whole_col]), np.asarray(dr2[r0:r1, whole_col])

            with ThreadPoolExecutor(max_workers=THREADS) as ex:
                for r0, r1, z, se, eaf, r2 in ex.map(fetch, bands):
                    out_z[r0:r1] = z
                    out_se[r0:r1] = se
                    out_eaf[r0:r1] = eaf
                    out_r2[r0:r1] = r2
            return (out_z, out_se, out_eaf, out_r2)
        return (
            np.asarray(dz[:, whole_col]),
            np.asarray(dse[:, whole_col]),
            np.asarray(deaf[:, whole_col]),
            np.asarray(dr2[:, whole_col]),
        )

    def read_ragged_analysis() -> tuple[np.ndarray, ...]:
        a, b = int(offsets[10]), int(offsets[26])  # 16 contiguous analyses (~1.25M rows)
        if use_pool:
            step = 262_144
            bands = [(s0, min(s0 + step, b)) for s0 in range(a, b, step)]
            m = b - a
            oz = np.empty(m, dtype=np.int16)
            ose = np.empty(m, dtype=np.int8)
            oeaf = np.empty(m, dtype=np.int8)
            or2 = np.empty(m, dtype=np.int8)
            ovi = np.empty(m, dtype=np.int32)

            def fetch(bd: tuple[int, int]) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                s0, s1 = bd
                return s0, s1, np.asarray(rz[s0:s1]), np.asarray(rse[s0:s1]), np.asarray(reaf[s0:s1]), np.asarray(rr2[s0:s1]), np.asarray(rvi[s0:s1])

            with ThreadPoolExecutor(max_workers=THREADS) as ex:
                for s0, s1, z, se, eaf, r2, vi in ex.map(fetch, bands):
                    oz[s0 - a : s1 - a] = z
                    ose[s0 - a : s1 - a] = se
                    oeaf[s0 - a : s1 - a] = eaf
                    or2[s0 - a : s1 - a] = r2
                    ovi[s0 - a : s1 - a] = vi
            return (oz, ose, oeaf, or2, ovi)
        return (
            np.asarray(rz[a:b]),
            np.asarray(rse[a:b]),
            np.asarray(reaf[a:b]),
            np.asarray(rr2[a:b]),
            np.asarray(rvi[a:b]),
        )

    def read_ragged_slice_scan() -> tuple[np.ndarray, ...]:
        # Full 20M-row ragged z-only scan (like top-hit harvest)
        n_rows = rag_meta["n_rows"]
        if use_pool:
            step = 1_048_576
            bands = [(s0, min(s0 + step, n_rows)) for s0 in range(0, n_rows, step)]
            oz = np.empty(n_rows, dtype=np.int16)
            with ThreadPoolExecutor(max_workers=THREADS) as ex:
                for s0, s1, z in ex.map(lambda bd: (bd[0], bd[1], np.asarray(rz[bd[0]:bd[1]])), bands):
                    oz[s0:s1] = z
            return (oz,)
        return (np.asarray(rz[:]),)

    workloads = {
        "dense_10x100": lambda: read_oindex_4(scat_10x100_r, scat_10x100_c),
        "dense_100x10": lambda: read_oindex_4(scat_100x10_r, scat_100x10_c),
        "dense_phewas_1x256": read_phewas,
        "dense_region_1000x100": read_region,
        "dense_whole_col_200kx1": read_whole_col,
        "ragged_16_analyses": read_ragged_analysis,
        "ragged_full_z_scan": read_ragged_slice_scan,
    }

    results: dict[str, dict] = {}
    for name, fn in workloads.items():
        times_ms = []
        dig = ""
        for _ in range(reps):
            t0 = time.perf_counter()
            outs = fn()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            dig = digest(outs[0])
        warm = sorted(times_ms[1:])
        results[name] = {
            "cold_ms": round(times_ms[0], 2),
            "warm_median_ms": round(warm[len(warm) // 2], 2),
            "warm_min_ms": round(min(warm), 2),
            "warm_max_ms": round(max(warm), 2),
            "digest": dig,
        }

    rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    print(json.dumps({"config": config_name, "threads": THREADS, "peak_rss_mb": rss_mb, "results": results}))


def main() -> None:
    if len(sys.argv) >= 3 and sys.argv[1] == "--worker":
        run_worker(sys.argv[2])
        return

    all_rows = []
    for cfg in CONFIGS:
        proc = subprocess.run(
            [sys.executable, __file__, "--worker", cfg],
            capture_output=True,
            text=True,
            check=True,
        )
        row = json.loads(proc.stdout.strip().splitlines()[-1])
        all_rows.append(row)
        print(f"=== {cfg} (RSS {row['peak_rss_mb']} MB) ===")
        for k, v in row["results"].items():
            print(f"  {k:24s} cold={v['cold_ms']:8.2f}ms  warm={v['warm_median_ms']:8.2f}ms  [{v['warm_min_ms']:.1f}-{v['warm_max_ms']:.1f}]  dig={v['digest']}")

    # Verify digest equality across all configs
    ref = all_rows[0]["results"]
    for row in all_rows[1:]:
        for k, v in row["results"].items():
            assert v["digest"] == ref[k]["digest"], f"DIGEST MISMATCH {row['config']} {k}: {v['digest']} != {ref[k]['digest']}"
    print("\nALL DIGESTS EQUAL!")

    out_path = Path("/home/aravind/oss/ogquery-rust-spike/python_threading_results.json")
    out_path.write_text(json.dumps(all_rows, indent=2))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
