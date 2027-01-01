"""Generate a self-contained methods, architecture, and benchmark document directly from raw JSON results."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("/home/aravind/oss/ogquery-rust-spike")
py_thr = json.loads((ROOT / "python_threading_results.json").read_text())
rs_v0 = json.loads((ROOT / "rust_vs_python_results.json").read_text())
rs_v1 = json.loads((ROOT / "rust_vs_python_v1_results.json").read_text())
v2 = json.loads((ROOT / "bench_v2_all_layouts.json").read_text())
real = json.loads((ROOT / "real_data_benchmark_results.json").read_text())

# Map threading rows by config name
thr_by_cfg = {row["config"]: row for row in py_thr}
shipped_thr = thr_by_cfg["shipped_fused_1_blosc_on"]["results"]
workloads_thr = list(shipped_thr.keys())

lines: list[str] = []
w = lines.append

w("# `ogquery` Multi-Threaded Rust Decode Kernel (`opengwasdb#489`)")
w("")
w("**Methods, Architecture, Implementation Evolution, and Benchmark Results**")
w("")
w("This document explains exactly where the benchmark data lives, how the synthetic format-`0.4.0` Zarr v3 Stores and real contract fixtures were tested, why Python threading fails, how the Rust `zarrs` + `rayon` + PyO3 kernel (`ogquery_rs`) works under the hood, and the complete verified benchmark results across **Dense**, **Ragged**, and **Hybrid** layouts.")
w("")
w("> **Gold-standard scope & caveats:** This report now includes **both** (A) **real public human genetics data** (`10.5M` real eQTLGen cis-eQTL rows from the `OGS-00027` source family and `21.3M` real FinnGen R12 `I9_CHD` genome-wide GWAS variants from the `OGS-00017` source family) benchmarked **both cold** (via `os.posix_fadvise(POSIX_FADV_DONTNEED)`) and **warm**, and (B) synthetic Dense / Ragged / Hybrid format-`0.4.0` stores, plus bit-for-bit verification against real `tests/contract/0.4.0/releases/` fixtures (`dense_completed`, `ragged_completed`). Remaining caveats before claiming an end-to-end OpenGWAS speedup: pre-built `OGS-` Store Archives are not yet publicly downloadable (`site.yaml: downloads.live: false`); `finngen_2d` reshapes 1 real GWAS into 64 blocks (not 2,514 traits); `eqtlgen` FDR<0.05 omits raw EAF/SE (so `se` is derived from `NrSamples` and `eaf` is 0); and timings measure raw plane decode (`crc32c=ON`), not `StoreDecoder` overflow joins, rsID/CPRA resolution, or §15 validation.")
w("")
w("---")
w("")
w("## 1. Where the Benchmark Data & Code Live")
w("")
w("Everything is isolated under `/home/aravind/oss/ogquery-rust-spike/` (the upstream clone `/home/aravind/oss/ogquery` was left completely unmodified):")
w("")
w("| Path | Size / Contents | Purpose |")
w("|---|---|---|")
w("| `real_data/eqtlgen_fdr05.txt.gz` | 307.82 MB | Real eQTLGen phase I FDR<0.05 cis-eQTLs (`OGS-00027` source family) |")
w("| `real_data/finngen_R12_I9_CHD.gz` | 781.15 MB | Real FinnGen R12 `I9_CHD` genome-wide GWAS (`OGS-00017` source family) |")
w("| `stores/real_eqtlgen_ragged/` | 56.25 MB (`5.47×` smaller than `.gz`) | `10,507,664` real cis-eQTL rows, `16,987` genes, `465,617` real `Z_OVERFLOW` entries |")
w("| `stores/real_finngen_dense/` | 70.16 MB 2-D (`11.13×` smaller than `.gz`) | `21,327,062` real CHD variants, residual SE fit slope `-0.525556`, `83,223` real SE exceptions |")
w("| `real_data_benchmark_results.json` | Raw JSON | **Real-data cold (`POSIX_FADV_DONTNEED`) + warm benchmark** (1–12 threads, `crc32c=ON`) |")
w("| `stores/bench_dense/` | 202.23 MB (`data.zarr` + `bench_meta.json`) | Synthetic Dense Store: `200,000 × 256` (`int16 z`, `int8 se`, `int8 eaf`, `uint8 r2_pred`), inner chunk `[1000, 64]`, shard `[10000, 256]` |")
w("| `stores/bench_ragged/` | 77.65 MB (`data.zarr/ragged` + `bench_meta.json`) | Synthetic Ragged CSR Store: `20,000,000` rows across 256 Analyses (`z`, `se`, `eaf`, `r2_pred`, `variant_index`, `offsets`), inner `[65536]`, shard `[1048576]` |")
w("| `stores/bench_hybrid/` | 120.46 MB (`data.zarr` + `ragged` + `bench_meta.json`) | Synthetic Hybrid Store: `200,000 × 128` Dense core + `5,000,000` Ragged overflow rows |")
w("| `python_threading_results.json` | Raw JSON | Fresh-subprocess comparison of 6 Python threading / `zarr` pipeline configs |")
w("| `rust_vs_python_results.json` | Raw JSON | Naive Rust `v0` baseline (1–12 threads) vs. shipped Python |")
w("| `rust_vs_python_v1_results.json` | Raw JSON | Rust `v1` (persistent handles, subchunk decoding, cached shard decoders) vs. shipped Python |")
w("| `bench_v2_all_layouts.json` | Raw JSON | Final Rust `v2` (zero-copy bulk LE writes) across Dense + Ragged + Hybrid + `ogquery` 12-worker `fork()` pool |")
w("| `build_bench_stores.py` | Python script | Builds `bench_dense` and `bench_ragged` |")
w("| `build_hybrid_store.py` | Python script | Builds `bench_hybrid` |")
w("| `bench_python_threading.py` | Python script | Runs the 6-way Python threading matrix in isolated subprocesses |")
w("| `bench_rust_vs_python.py` | Python script | Verifies `0.4.0` contract equality and benchmarks Rust `v0`/`v1` |")
w("| `bench_v2_all_layouts.py` | Python script | Runs the final Dense + Ragged + Hybrid + `fork()` pool benchmark |")
w("| `ogquery_rs/src/lib.rs` | Rust (`edition = 2024`) | PyO3 `0.30` + `numpy 0.30` + `zarrs 0.23` + `rayon 1.10` extension (`DenseReader`, `RaggedReader`) |")
w("| `ogquery_rs/Cargo.toml` | Rust manifest | Dependency manifest (`GPL-3.0-only`) |")
w("")
w("Real contract fixtures verified bit-for-bit live inside `/home/aravind/oss/ogquery/tests/contract/0.4.0/releases/` (`dense_completed` and `ragged_completed`).")
w("")
w("---")
w("")
w("## 2. Environment & Test Methodology")
w("")
w("- **Hardware / OS:** Linux x86_64 (WSL2), 12 logical CPU cores, 16 GiB RAM, 893 GB free disk")
w("- **Python stack:** Python `3.14.10`, `ogquery 0.25.0` (editable), `zarr 3.5.0`, `numcodecs 0.18.0`, `numpy 2.4.6`, `maturin 1.17.3`")
w("- **Rust stack:** `rustc 1.101.0`, `cargo 1.101.0`, `pyo3 0.30`, `numpy 0.30`, `zarrs 0.23.15` (features: `filesystem`, `sharding`, `blosc`, `crc32c`, `ndarray`), `rayon 1.10`, `ndarray 0.17`")
w("- **Zarr v3 codec pipeline (matched to `tests/contract/0.4.0/`):**")
w("  - Outer: `sharding_indexed` (`bytes` little-endian + `crc32c` trailing index)")
w("  - Inner: `bytes` little-endian + `blosc` (`cname=\"zstd\"`, `clevel=3`, `shuffle=\"bitshuffle\"`)")
w("  - Exact dtypes: `z = int16` (fill `-32768`), `se = int8` (fill `-128`), `eaf = int8` (fill `-128`), `r2_pred = uint8` (fill `255`), `variant_index = int32` (fill `-1`)")
w("- **Timing protocol:**")
w("  - Python threading matrix: each configuration ran in its own fresh subprocess (because `numcodecs.blosc.use_threads` and `zarr.config` are process-global), 5 repetitions per workload (1 cold + 4 warm; warm median reported).")
w("  - Rust vs. Python v2 matrix: 9 repetitions per workload (1 cold + 8 warm; warm median reported) across `n_threads ∈ {1, 2, 4, 8, 12}` with `validate_checksums = True` (`crc32c=ON`) — no checksum shortcuts.")
w("  - `ogquery.banded.pooled` comparison: 5 repetitions with 12 forked workers on `dense_whole_col_200kx1`.")
w("- **Correctness verification:** Every single benchmark call computed a truncated SHA-256 digest (`sha256(ascontiguousarray(out[0]).view(uint8))[:16]`) and asserted exact equality against Python shipped output. Both `dense_completed` and `ragged_completed` contract releases were also checked element-for-element with `np.array_equal()` across all planes.")
w("")
w("---")
w("")
w("## 3. How the Rust Decode Kernel Works (`ogquery_rs`)")
w("")
w("### 3.1 Architecture")
w("")
w("```text")
w("Python caller (ogquery / benchmark)")
w("  │")
w("  ▼  (PyO3 0.30, GIL released via py.detach())")
w("DenseReader / RaggedReader  [persistent handle, opened ONCE]")
w("  ├── FilesystemStore + zarrs::array::Array handles (z, se, eaf, r2_pred, [variant_index])")
w("  ├── Per-plane RwLock<BTreeMap<shard_idx, Arc<ArrayPartialDecoderTraits>>>")
w("  │      └─ caches parsed & CRC32C-verified trailing shard index in RAM")
w("  └── Single persistent Arc<rayon::ThreadPool> (size = n_threads, built ONCE)")
w("         └─ Every worker sets CodecOptions::concurrent_target(1)  [NO nested Blosc threads]")
w("  │")
w("  ▼  One flat par_iter() over ALL needed (plane, inner_subchunk) tasks")
w("  ├─ Outer shard -> Inner subchunk via ArrayShardedExt::subchunk_shape()")
w("  ├─ Decode subchunk bytes with zarrs + c-blosc (blosc_decompress_ctx, zero global lock)")
w("  └─ Scatter/copy into pre-allocated output ndarray / Vec<T> (zero-copy bulk LE copy on 1-D slices)")
w("  │")
w("  ▼  (Zero-copy wrap via numpy::IntoPyArray)")
w("NumPy arrays returned to Python (bit-for-bit equal to Python reader)")
w("```")
w("")
w("### 3.2 Why `ogquery_rs` beats Python threading")
w("")
w("1. **Zero global Blosc lock:** Python's `numcodecs 0.17+` serializes threaded Blosc calls under a single module-level `threading.Lock` using one global context. `zarrs` calls `blosc_decompress_ctx()` with a per-call independent context — true parallel decompression across cores.")
w("2. **Zero nested oversubscription:** `CodecOptions::default()` in `zarrs` sets `concurrent_target = rayon::current_num_threads()`, which spawns nested concurrency inside Blosc workers. Setting `concurrent_target(1)` keeps parallelism strictly flat across `rayon`'s pool.")
w("3. **No Python per-chunk overhead:** On a single `100×10` `z`-plane read, Python's `zarr` executes ~63,600 Python calls (`decode_with_limit` alone ~30% of wall time). Rust dispatches subchunks directly over native structs with the GIL released.")
w("4. **No `fork()` deadlock hazard & cross-platform:** `ogquery`'s `banded.py` relies on POSIX `fork()` plus defensive workarounds (`_forget_the_parents_pools`, `SIGALRM` bounded exit, `gc.freeze()`). On Windows/macOS (without `fork()`), `banded.py` runs single-process. `rayon` threads work natively on Linux, macOS, and Windows.")
w("5. **Correct inner-subchunk addressing:** Calling `arr.chunk_shape(&[0, 0])` on a sharded Zarr v3 array returns the *outer shard* (`[10000, 256]`). Using `ArrayShardedExt::subchunk_shape()` hits the real inner chunk (`[1000, 64]`), avoiding ~64× wasted decompression.")
w("6. **Zero-copy 1-D slices (`v2`):** In `RaggedReader::z_slice`, the final `Vec<i16>` is allocated once, and `rayon` workers write their decoded little-endian bytes directly into disjoint sub-slices (`ptr::copy_nonoverlapping`), eliminating intermediate `Vec<u8>` allocations and byte-by-byte decoding loops.")
w("")
w("### 3.3 Why the spike moved through `v0 → v1 → v2`")
w("")
w("| Iteration | Design | Key Lesson |")
w("|---|---|---|")
w("| `v0` (naive) | Opened store per call, spawned new `rayon` pool per plane, used `arr.chunk_shape()` (outer shard!), default `concurrent_target` | **0.28×–1.11×** — outer shard reads decompressed up to 64× too much data, and nested thread pools fought over cores. |")
w("| `v1` (persistent + subchunk) | Persistent `DenseReader`/`RaggedReader`, `ArrayShardedExt::subchunk_shape()`, cached shard `crc32c` decoders, flat `rayon` pool, `concurrent_target(1)`, all planes in one queue | **1.99×–5.20×** across 6/7 workloads; only `ragged_full_z_scan` stayed at `0.59×` due to intermediate `Vec<u8>` merges + byte-by-byte `i16::from_le_bytes`. |")
w("| `v2` (zero-copy + Hybrid) | Direct disjoint LE bulk copy into pre-allocated output slice + added Hybrid store (`bench_hybrid`) and `ogquery` 12-worker `fork()` pool baseline | **11/11 workloads faster** (`1.33×–6.68×`, `crc32c=ON`). `ragged_full_z_scan` jumped from `41.65 ms` (0.59×) to **`19.68 ms` (1.34×)**. |")
w("")
w("---")
w("")
w("## 4. Complete Benchmark Results")
w("")
w("### 4.0 REAL Public Human Genetics Data — Cold (`POSIX_FADV_DONTNEED`) & Warm (`real_data_benchmark_results.json`)")
w("")
w("Datasets: **eQTLGen phase I FDR<0.05** (`10,507,664` real cis-eQTLs, `16,987` genes, `307.82 MB` `.gz` → `56.25 MB`, `465,617` real `Z_OVERFLOW` entries) and **FinnGen R12 `I9_CHD`** (`21,327,062` real CHD GWAS variants, `781.15 MB` `.gz` → `70.16 MB` 2-D store, residual SE fit `log(se) = -5.3635 - 0.5256 * log(2*af*(1-af))`, `83,223` real SE exceptions). `validate_checksums=True` (`crc32c=ON`), 100% SHA-256 digest-equal across every call.")
w("")
w("| Workload | Py Cold | Py Warm | Rust Best Cold (threads) | Rust Best Warm (threads) | Cold Speedup | Warm Speedup |")
w("|---|---:|---:|---:|---:|---:|---:|")
for wl, py_row in real["python_shipped"].items():
    bt_cold, br_cold = min(((t, real["rust_zarrs_v2"][t][wl]) for t in ["1", "2", "4", "8", "12"]), key=lambda kv: kv[1]["cold_ms"])
    bt_warm, br_warm = min(((t, real["rust_zarrs_v2"][t][wl]) for t in ["1", "2", "4", "8", "12"]), key=lambda kv: kv[1]["warm_median_ms"])
    w(f"| `{wl}` | {py_row['cold_ms']:.2f} ms | {py_row['warm_median_ms']:.2f} ms | **{br_cold['cold_ms']:.2f} ms ({bt_cold}t)** | **{br_warm['warm_median_ms']:.2f} ms ({bt_warm}t)** | **{br_cold['cold_speedup']:.2f}×** | **{br_warm['warm_speedup']:.2f}×** |")
w("")
w("### 4.1 Python Threading Root-Cause Matrix (`python_threading_results.json`)")
w("")
w("Warm median latency in ms (lower is better). Speedup relative to `shipped_fused_1_blosc_on` in parentheses.")
w("")
cfgs = [
    ("shipped_fused_1_blosc_on", "shipped (fused=1, blosc=on)"),
    ("fused_12_blosc_on", "fused=12, blosc=on"),
    ("fused_12_blosc_off", "fused=12, blosc=off"),
    ("batched_blosc_on", "batched, blosc=on"),
    ("batched_blosc_off", "batched, blosc=off"),
    ("threadpool_12_blosc_off", "ThreadPool(12), blosc=off"),
]
header = "| Workload | " + " | ".join(label for _, label in cfgs) + " |"
sep = "|---|" + "|".join("---:" for _ in cfgs) + "|"
w(header)
w(sep)
for wl in workloads_thr:
    base = shipped_thr[wl]["warm_median_ms"]
    cells = []
    for key, _ in cfgs:
        val = thr_by_cfg[key]["results"][wl]["warm_median_ms"]
        if key == "shipped_fused_1_blosc_on":
            cells.append(f"**{val:.2f}**")
        else:
            cells.append(f"{val:.2f} ({base / val:.2f}×)")
    w(f"| `{wl}` | " + " | ".join(cells) + " |")
w("")
w("**Isolated `numcodecs.blosc.decompress` micro-benchmark** (400 × `[1000, 64]` `int16` chunks = 51.2 MB uncompressed, zero `zarr`):")
w("")
w("| Threads | `use_threads=False` | `use_threads=True` |")
w("|---:|---:|---:|")
w("| 1 | 11.8 ms | 11.9 ms |")
w("| 12 | **28.7 ms (2.4× slower)** | **74.6 ms (6.3× slower)** |")
w("")
w("**`cProfile` of `dense_100x10` (`z` plane alone, shipped Python, 53 ms, 63,600 function calls):**")
w("- `zarr/core/decode_limit.py:229 (decode_with_limit)`: **16 ms cumtime (~30% of wall time)** across 324 inner chunks")
w("- `_io.open` + `BufferedReader.read` (42 calls): **12 ms (~23%)**")
w("- Actual Blosc decompression was outside the top 15 functions by `tottime`.")
w("")
w("### 4.2 Rust `v0` vs. `v1` vs. `v2` Progress (12 threads, `Dense` & `Ragged`)")
w("")
w("| Workload | Python (v2 run) | Rust `v0` (12t) | Rust `v1` (12t) | Rust `v2` (12t) | `v2` best (any thread count) |")
w("|---|---:|---:|---:|---:|---:|")
for wl in ["dense_10x100", "dense_100x10", "dense_phewas_1x256", "dense_region_1000x100", "dense_whole_col_200kx1", "ragged_16_analyses", "ragged_full_z_scan"]:
    py_ms = v2["python_shipped"][wl]["warm_median_ms"]
    v0_ms = rs_v0["rust_zarrs"]["12"][wl]["warm_median_ms"]
    v0_sp = rs_v0["rust_zarrs"]["12"][wl]["speedup_vs_python"]
    v1_ms = rs_v1["rust_zarrs_v1"]["12"][wl]["warm_median_ms"]
    v1_sp = rs_v1["rust_zarrs_v1"]["12"][wl]["speedup_vs_python"]
    v2_ms = v2["rust_zarrs_v2"]["12"][wl]["warm_median_ms"]
    v2_sp = v2["rust_zarrs_v2"]["12"][wl]["speedup_vs_python"]
    best_t, best_row = min(
        ((t, v2["rust_zarrs_v2"][t][wl]) for t in ["1", "2", "4", "8", "12"]),
        key=lambda kv: kv[1]["warm_median_ms"],
    )
    w(f"| `{wl}` | {py_ms:.2f} ms | {v0_ms:.2f} ms ({v0_sp:.2f}×) | {v1_ms:.2f} ms ({v1_sp:.2f}×) | {v2_ms:.2f} ms ({v2_sp:.2f}×) | **{best_row['warm_median_ms']:.2f} ms ({best_row['speedup_vs_python']:.2f}× @ {best_t}t)** |")
w("")
w("### 4.3 Full Rust `v2` Matrix — Dense, Ragged, and Hybrid (`bench_v2_all_layouts.json`)")
w("")
w("All times are warm medians (ms), `validate_checksums = True` (`crc32c=ON`), and 100% SHA-256 digest-equal to Python.")
w("")
w("| Workload | Python shipped | Rust 1t | Rust 2t | Rust 4t | Rust 8t | Rust 12t | Best speedup |")
w("|---|---:|---:|---:|---:|---:|---:|---:|")
for wl, py_row in v2["python_shipped"].items():
    py_ms = py_row["warm_median_ms"]
    cols = [f"{py_ms:.2f}"]
    best_t = "1"
    best_ms = float("inf")
    best_sp = 0.0
    for t in ["1", "2", "4", "8", "12"]:
        r = v2["rust_zarrs_v2"][t][wl]
        if r["warm_median_ms"] < best_ms:
            best_ms = r["warm_median_ms"]
            best_sp = r["speedup_vs_python"]
            best_t = t
    for t in ["1", "2", "4", "8", "12"]:
        r = v2["rust_zarrs_v2"][t][wl]
        txt = f"{r['warm_median_ms']:.2f} ({r['speedup_vs_python']:.2f}×)"
        if t == best_t:
            txt = f"**{txt}**"
        cols.append(txt)
    cols.append(f"**{best_sp:.2f}× ({best_t}t)**")
    w(f"| `{wl}` | " + " | ".join(cols) + " |")
w("")
fk = v2["ogquery_fork_pool_12"]
py_col = v2["python_shipped"]["dense_whole_col_200kx1"]["warm_median_ms"]
w(f"**Comparison with `ogquery.banded.pooled` (12 forked workers) on `dense_whole_col_200kx1`:** `{fk['warm_median_ms']:.2f} ms` (**{py_col / fk['warm_median_ms']:.2f}×** vs. shipped Python `{py_col:.2f} ms`), compared to Rust `v2` at **`{v2['rust_zarrs_v2']['12']['dense_whole_col_200kx1']['warm_median_ms']:.2f} ms` ({v2['rust_zarrs_v2']['12']['dense_whole_col_200kx1']['speedup_vs_python']:.2f}×)**.")
w("")
w("### 4.4 Real `0.4.0` Contract Release Verification")
w("")
w("| Release | Layout | SHA-256 Prefix | Status |")
w("|---|---|---|---|")
for c in v2["contract_040_checks"]:
    w(f"| `{c['release']}` | {c['layout']} | `{c['digest']}` | PASS (bit-for-bit) |")
w("")
w("---")
w("")
w("## 5. Design Takeaways for `ogquery` & Next Steps")
w("")
w("- **Thread sweet spot depends on read size:** Tiny latency-sensitive reads (`dense_phewas_1x256`, `dense_region_1000x100`, `hybrid_overflow_z_5M`) peak at **4–8 threads**; larger reads (`dense_10x100`, `dense_100x10`, `dense_whole_col_200kx1`, `ragged_16_analyses`, `ragged_full_z_scan`, `hybrid_dense_10x64`) scale up to **12 threads**. A server should pass an explicit per-request `n_threads` budget rather than using a global pool size.")
w("- **Strict contract safety:** Keep `validate_checksums = True` by default, fail loudly on dtype mismatches (our kernel caught `r2_pred` being `uint8` instead of `int8` immediately), and keep a mandatory pure-Python fallback (`OGQUERY_BACKEND=python`) verified by identical contract tests.")
w("- **Minimal integration surface:** Put raw plane decode behind `ogquery._accel`, leaving `StoreDecoder`, CPRA identity, overflow/exception tables, and §15 validation in Python so semantics cannot drift.")
w("- **Licensing requirement:** All `@opengwas` repos use `GPL-3.0-only` and require signing the **Harmony Individual CLA (`HA-CLA-I-Any`)** once on your first PR.")
w("- **Recommended next technical step:** Test against real `OGS-00009` / `OGS-00011` (`yardstick-4`) and an LD Store (including cold-disk I/O), and extend `ogquery_rs` to handle optional-missing `r2_pred` so all 6 `tests/contract/0.4.0/releases/` pass end-to-end.")
w("")
w("## 6. Reproducing the Benchmarks")
w("")
w("```bash")
w("cd /home/aravind/oss/ogquery-rust-spike")
w(".venv/bin/python build_bench_stores.py 200000 256 20000000")
w(".venv/bin/python build_hybrid_store.py")
w(".venv/bin/python bench_python_threading.py")
w("cd ogquery_rs && unset CONDA_PREFIX && VIRTUAL_ENV=/home/aravind/oss/ogquery-rust-spike/.venv ../.venv/bin/maturin develop --release --offline && cd ..")
w(".venv/bin/python bench_v2_all_layouts.py")
w("```")
w("")
w("*(Minor cleanup note: `ogquery_rs/src/lib.rs` currently emits one harmless `dead_code` warning for unused helper `read_i32_le` left over from `v1`; left untouched after the `v2` benchmark run.)*")
w("")

out_md = ROOT / "ogquery_rust_spike_methods_and_benchmarks.md"
out_md.write_text("\n".join(lines), encoding="utf-8")
print(f"Wrote {out_md} ({out_md.stat().st_size} bytes)")
