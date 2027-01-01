# `ogquery` Multi-Threaded Rust Decode Kernel (`opengwasdb#489`)

**Methods, Architecture, Implementation Evolution, and Benchmark Results**

This document explains exactly where the benchmark data lives, how the synthetic format-`0.4.0` Zarr v3 Stores and real contract fixtures were tested, why Python threading fails, how the Rust `zarrs` + `rayon` + PyO3 kernel (`ogquery_rs`) works under the hood, and the complete verified benchmark results across **Dense**, **Ragged**, and **Hybrid** layouts.

> **Gold-standard scope & caveats:** This report now includes **both** (A) **real public human genetics data** (`10.5M` real eQTLGen cis-eQTL rows from the `OGS-00027` source family and `21.3M` real FinnGen R12 `I9_CHD` genome-wide GWAS variants from the `OGS-00017` source family) benchmarked **both cold** (via `os.posix_fadvise(POSIX_FADV_DONTNEED)`) and **warm**, and (B) synthetic Dense / Ragged / Hybrid format-`0.4.0` stores, plus bit-for-bit verification against real `tests/contract/0.4.0/releases/` fixtures (`dense_completed`, `ragged_completed`). Remaining caveats before claiming an end-to-end OpenGWAS speedup: pre-built `OGS-` Store Archives are not yet publicly downloadable (`site.yaml: downloads.live: false`); `finngen_2d` reshapes 1 real GWAS into 64 blocks (not 2,514 traits); `eqtlgen` FDR<0.05 omits raw EAF/SE (so `se` is derived from `NrSamples` and `eaf` is 0); and timings measure raw plane decode (`crc32c=ON`), not `StoreDecoder` overflow joins, rsID/CPRA resolution, or §15 validation.

---

## 1. Where the Benchmark Data & Code Live

Everything is isolated under `/home/aravind/oss/ogquery-rust-spike/` (the upstream clone `/home/aravind/oss/ogquery` was left completely unmodified):

| Path | Size / Contents | Purpose |
|---|---|---|
| `real_data/eqtlgen_fdr05.txt.gz` | 307.82 MB | Real eQTLGen phase I FDR<0.05 cis-eQTLs (`OGS-00027` source family) |
| `real_data/finngen_R12_I9_CHD.gz` | 781.15 MB | Real FinnGen R12 `I9_CHD` genome-wide GWAS (`OGS-00017` source family) |
| `stores/real_eqtlgen_ragged/` | 56.25 MB (`5.47×` smaller than `.gz`) | `10,507,664` real cis-eQTL rows, `16,987` genes, `465,617` real `Z_OVERFLOW` entries |
| `stores/real_finngen_dense/` | 70.16 MB 2-D (`11.13×` smaller than `.gz`) | `21,327,062` real CHD variants, residual SE fit slope `-0.525556`, `83,223` real SE exceptions |
| `real_data_benchmark_results.json` | Raw JSON | **Real-data cold (`POSIX_FADV_DONTNEED`) + warm benchmark** (1–12 threads, `crc32c=ON`) |
| `stores/bench_dense/` | 202.23 MB (`data.zarr` + `bench_meta.json`) | Synthetic Dense Store: `200,000 × 256` (`int16 z`, `int8 se`, `int8 eaf`, `uint8 r2_pred`), inner chunk `[1000, 64]`, shard `[10000, 256]` |
| `stores/bench_ragged/` | 77.65 MB (`data.zarr/ragged` + `bench_meta.json`) | Synthetic Ragged CSR Store: `20,000,000` rows across 256 Analyses (`z`, `se`, `eaf`, `r2_pred`, `variant_index`, `offsets`), inner `[65536]`, shard `[1048576]` |
| `stores/bench_hybrid/` | 120.46 MB (`data.zarr` + `ragged` + `bench_meta.json`) | Synthetic Hybrid Store: `200,000 × 128` Dense core + `5,000,000` Ragged overflow rows |
| `python_threading_results.json` | Raw JSON | Fresh-subprocess comparison of 6 Python threading / `zarr` pipeline configs |
| `rust_vs_python_results.json` | Raw JSON | Naive Rust `v0` baseline (1–12 threads) vs. shipped Python |
| `rust_vs_python_v1_results.json` | Raw JSON | Rust `v1` (persistent handles, subchunk decoding, cached shard decoders) vs. shipped Python |
| `bench_v2_all_layouts.json` | Raw JSON | Final Rust `v2` (zero-copy bulk LE writes) across Dense + Ragged + Hybrid + `ogquery` 12-worker `fork()` pool |
| `build_bench_stores.py` | Python script | Builds `bench_dense` and `bench_ragged` |
| `build_hybrid_store.py` | Python script | Builds `bench_hybrid` |
| `bench_python_threading.py` | Python script | Runs the 6-way Python threading matrix in isolated subprocesses |
| `bench_rust_vs_python.py` | Python script | Verifies `0.4.0` contract equality and benchmarks Rust `v0`/`v1` |
| `bench_v2_all_layouts.py` | Python script | Runs the final Dense + Ragged + Hybrid + `fork()` pool benchmark |
| `ogquery_rs/src/lib.rs` | Rust (`edition = 2024`) | PyO3 `0.30` + `numpy 0.30` + `zarrs 0.23` + `rayon 1.10` extension (`DenseReader`, `RaggedReader`) |
| `ogquery_rs/Cargo.toml` | Rust manifest | Dependency manifest (`GPL-3.0-only`) |

Real contract fixtures verified bit-for-bit live inside `/home/aravind/oss/ogquery/tests/contract/0.4.0/releases/` (`dense_completed` and `ragged_completed`).

---

## 2. Environment & Test Methodology

- **Hardware / OS:** Linux x86_64 (WSL2), 12 logical CPU cores, 16 GiB RAM, 893 GB free disk
- **Python stack:** Python `3.14.10`, `ogquery 0.25.0` (editable), `zarr 3.5.0`, `numcodecs 0.18.0`, `numpy 2.4.6`, `maturin 1.17.3`
- **Rust stack:** `rustc 1.101.0`, `cargo 1.101.0`, `pyo3 0.30`, `numpy 0.30`, `zarrs 0.23.15` (features: `filesystem`, `sharding`, `blosc`, `crc32c`, `ndarray`), `rayon 1.10`, `ndarray 0.17`
- **Zarr v3 codec pipeline (matched to `tests/contract/0.4.0/`):**
  - Outer: `sharding_indexed` (`bytes` little-endian + `crc32c` trailing index)
  - Inner: `bytes` little-endian + `blosc` (`cname="zstd"`, `clevel=3`, `shuffle="bitshuffle"`)
  - Exact dtypes: `z = int16` (fill `-32768`), `se = int8` (fill `-128`), `eaf = int8` (fill `-128`), `r2_pred = uint8` (fill `255`), `variant_index = int32` (fill `-1`)
- **Timing protocol:**
  - Python threading matrix: each configuration ran in its own fresh subprocess (because `numcodecs.blosc.use_threads` and `zarr.config` are process-global), 5 repetitions per workload (1 cold + 4 warm; warm median reported).
  - Rust vs. Python v2 matrix: 9 repetitions per workload (1 cold + 8 warm; warm median reported) across `n_threads ∈ {1, 2, 4, 8, 12}` with `validate_checksums = True` (`crc32c=ON`) — no checksum shortcuts.
  - `ogquery.banded.pooled` comparison: 5 repetitions with 12 forked workers on `dense_whole_col_200kx1`.
- **Correctness verification:** Every single benchmark call computed a truncated SHA-256 digest (`sha256(ascontiguousarray(out[0]).view(uint8))[:16]`) and asserted exact equality against Python shipped output. Both `dense_completed` and `ragged_completed` contract releases were also checked element-for-element with `np.array_equal()` across all planes.

---

## 3. How the Rust Decode Kernel Works (`ogquery_rs`)

### 3.1 Architecture

```text
Python caller (ogquery / benchmark)
  │
  ▼  (PyO3 0.30, GIL released via py.detach())
DenseReader / RaggedReader  [persistent handle, opened ONCE]
  ├── FilesystemStore + zarrs::array::Array handles (z, se, eaf, r2_pred, [variant_index])
  ├── Per-plane RwLock<BTreeMap<shard_idx, Arc<ArrayPartialDecoderTraits>>>
  │      └─ caches parsed & CRC32C-verified trailing shard index in RAM
  └── Single persistent Arc<rayon::ThreadPool> (size = n_threads, built ONCE)
         └─ Every worker sets CodecOptions::concurrent_target(1)  [NO nested Blosc threads]
  │
  ▼  One flat par_iter() over ALL needed (plane, inner_subchunk) tasks
  ├─ Outer shard -> Inner subchunk via ArrayShardedExt::subchunk_shape()
  ├─ Decode subchunk bytes with zarrs + c-blosc (blosc_decompress_ctx, zero global lock)
  └─ Scatter/copy into pre-allocated output ndarray / Vec<T> (zero-copy bulk LE copy on 1-D slices)
  │
  ▼  (Zero-copy wrap via numpy::IntoPyArray)
NumPy arrays returned to Python (bit-for-bit equal to Python reader)
```

### 3.2 Why `ogquery_rs` beats Python threading

1. **Zero global Blosc lock:** Python's `numcodecs 0.17+` serializes threaded Blosc calls under a single module-level `threading.Lock` using one global context. `zarrs` calls `blosc_decompress_ctx()` with a per-call independent context — true parallel decompression across cores.
2. **Zero nested oversubscription:** `CodecOptions::default()` in `zarrs` sets `concurrent_target = rayon::current_num_threads()`, which spawns nested concurrency inside Blosc workers. Setting `concurrent_target(1)` keeps parallelism strictly flat across `rayon`'s pool.
3. **No Python per-chunk overhead:** On a single `100×10` `z`-plane read, Python's `zarr` executes ~63,600 Python calls (`decode_with_limit` alone ~30% of wall time). Rust dispatches subchunks directly over native structs with the GIL released.
4. **No `fork()` deadlock hazard & cross-platform:** `ogquery`'s `banded.py` relies on POSIX `fork()` plus defensive workarounds (`_forget_the_parents_pools`, `SIGALRM` bounded exit, `gc.freeze()`). On Windows/macOS (without `fork()`), `banded.py` runs single-process. `rayon` threads work natively on Linux, macOS, and Windows.
5. **Correct inner-subchunk addressing:** Calling `arr.chunk_shape(&[0, 0])` on a sharded Zarr v3 array returns the *outer shard* (`[10000, 256]`). Using `ArrayShardedExt::subchunk_shape()` hits the real inner chunk (`[1000, 64]`), avoiding ~64× wasted decompression.
6. **Zero-copy 1-D slices (`v2`):** In `RaggedReader::z_slice`, the final `Vec<i16>` is allocated once, and `rayon` workers write their decoded little-endian bytes directly into disjoint sub-slices (`ptr::copy_nonoverlapping`), eliminating intermediate `Vec<u8>` allocations and byte-by-byte decoding loops.

### 3.3 Why the spike moved through `v0 → v1 → v2`

| Iteration | Design | Key Lesson |
|---|---|---|
| `v0` (naive) | Opened store per call, spawned new `rayon` pool per plane, used `arr.chunk_shape()` (outer shard!), default `concurrent_target` | **0.28×–1.11×** — outer shard reads decompressed up to 64× too much data, and nested thread pools fought over cores. |
| `v1` (persistent + subchunk) | Persistent `DenseReader`/`RaggedReader`, `ArrayShardedExt::subchunk_shape()`, cached shard `crc32c` decoders, flat `rayon` pool, `concurrent_target(1)`, all planes in one queue | **1.99×–5.20×** across 6/7 workloads; only `ragged_full_z_scan` stayed at `0.59×` due to intermediate `Vec<u8>` merges + byte-by-byte `i16::from_le_bytes`. |
| `v2` (zero-copy + Hybrid) | Direct disjoint LE bulk copy into pre-allocated output slice + added Hybrid store (`bench_hybrid`) and `ogquery` 12-worker `fork()` pool baseline | **11/11 workloads faster** (`1.33×–6.68×`, `crc32c=ON`). `ragged_full_z_scan` jumped from `41.65 ms` (0.59×) to **`19.68 ms` (1.34×)**. |

---

## 4. Complete Benchmark Results

### 4.0 REAL Public Human Genetics Data — Cold (`POSIX_FADV_DONTNEED`) & Warm (`real_data_benchmark_results.json`)

Datasets: **eQTLGen phase I FDR<0.05** (`10,507,664` real cis-eQTLs, `16,987` genes, `307.82 MB` `.gz` → `56.25 MB`, `465,617` real `Z_OVERFLOW` entries) and **FinnGen R12 `I9_CHD`** (`21,327,062` real CHD GWAS variants, `781.15 MB` `.gz` → `70.16 MB` 2-D store, residual SE fit `log(se) = -5.3635 - 0.5256 * log(2*af*(1-af))`, `83,223` real SE exceptions). `validate_checksums=True` (`crc32c=ON`), 100% SHA-256 digest-equal across every call.

| Workload | Py Cold | Py Warm | Rust Best Cold (threads) | Rust Best Warm (threads) | Cold Speedup | Warm Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `eqtlgen_100_genes` | 18.57 ms | 10.56 ms | **4.49 ms (8t)** | **1.81 ms (8t)** | **4.14×** | **5.83×** |
| `eqtlgen_1000_genes` | 63.13 ms | 38.43 ms | **20.52 ms (8t)** | **11.51 ms (8t)** | **3.08×** | **3.34×** |
| `eqtlgen_full_5planes` | 323.96 ms | 234.34 ms | **110.31 ms (12t)** | **88.21 ms (8t)** | **2.94×** | **2.66×** |
| `eqtlgen_full_z_scan` | 66.94 ms | 41.15 ms | **21.63 ms (12t)** | **12.09 ms (12t)** | **3.09×** | **3.40×** |
| `finngen_2d_10x64` | 41.95 ms | 35.55 ms | **6.66 ms (8t)** | **2.17 ms (12t)** | **6.30×** | **16.38×** |
| `finngen_2d_100x10` | 236.19 ms | 129.63 ms | **36.63 ms (12t)** | **14.29 ms (12t)** | **6.45×** | **9.07×** |
| `finngen_2d_phewas_1x64` | 10.82 ms | 4.74 ms | **0.94 ms (8t)** | **0.47 ms (4t)** | **11.51×** | **10.09×** |
| `finngen_2d_reg_1000x64` | 15.27 ms | 5.75 ms | **1.85 ms (4t)** | **0.90 ms (4t)** | **8.25×** | **6.39×** |
| `finngen_2d_col_320kx1` | 228.65 ms | 140.70 ms | **100.85 ms (12t)** | **61.15 ms (12t)** | **2.27×** | **2.30×** |
| `finngen_1d_full_5planes` | 393.49 ms | 260.12 ms | **205.92 ms (12t)** | **142.62 ms (12t)** | **1.91×** | **1.82×** |
| `finngen_1d_full_z_scan` | 62.75 ms | 35.91 ms | **34.18 ms (12t)** | **18.05 ms (12t)** | **1.84×** | **1.99×** |

### 4.1 Python Threading Root-Cause Matrix (`python_threading_results.json`)

Warm median latency in ms (lower is better). Speedup relative to `shipped_fused_1_blosc_on` in parentheses.

| Workload | shipped (fused=1, blosc=on) | fused=12, blosc=on | fused=12, blosc=off | batched, blosc=on | batched, blosc=off | ThreadPool(12), blosc=off |
|---|---:|---:|---:|---:|---:|---:|
| `dense_10x100` | **37.73** | 72.13 (0.52×) | 73.13 (0.52×) | 118.92 (0.32×) | 93.06 (0.41×) | 56.93 (0.66×) |
| `dense_100x10` | **124.43** | 292.05 (0.43×) | 280.59 (0.44×) | 586.39 (0.21×) | 392.08 (0.32×) | 221.07 (0.56×) |
| `dense_phewas_1x256` | **5.51** | 5.18 (1.06×) | 6.72 (0.82×) | 10.58 (0.52×) | 9.24 (0.60×) | 7.56 (0.73×) |
| `dense_region_1000x100` | **6.57** | 6.38 (1.03×) | 7.04 (0.93×) | 11.55 (0.57×) | 9.79 (0.67×) | 9.53 (0.69×) |
| `dense_whole_col_200kx1` | **101.22** | 207.12 (0.49×) | 190.14 (0.53×) | 415.60 (0.24×) | 300.98 (0.34×) | 223.49 (0.45×) |
| `ragged_16_analyses` | **23.84** | 23.79 (1.00×) | 19.24 (1.24×) | 57.67 (0.41×) | 61.43 (0.39×) | 60.34 (0.40×) |
| `ragged_full_z_scan` | **36.54** | 64.06 (0.57×) | 55.35 (0.66×) | 126.61 (0.29×) | 124.83 (0.29×) | 81.47 (0.45×) |

**Isolated `numcodecs.blosc.decompress` micro-benchmark** (400 × `[1000, 64]` `int16` chunks = 51.2 MB uncompressed, zero `zarr`):

| Threads | `use_threads=False` | `use_threads=True` |
|---:|---:|---:|
| 1 | 11.8 ms | 11.9 ms |
| 12 | **28.7 ms (2.4× slower)** | **74.6 ms (6.3× slower)** |

**`cProfile` of `dense_100x10` (`z` plane alone, shipped Python, 53 ms, 63,600 function calls):**
- `zarr/core/decode_limit.py:229 (decode_with_limit)`: **16 ms cumtime (~30% of wall time)** across 324 inner chunks
- `_io.open` + `BufferedReader.read` (42 calls): **12 ms (~23%)**
- Actual Blosc decompression was outside the top 15 functions by `tottime`.

### 4.2 Rust `v0` vs. `v1` vs. `v2` Progress (12 threads, `Dense` & `Ragged`)

| Workload | Python (v2 run) | Rust `v0` (12t) | Rust `v1` (12t) | Rust `v2` (12t) | `v2` best (any thread count) |
|---|---:|---:|---:|---:|---:|
| `dense_10x100` | 36.15 ms | 73.15 ms (0.51×) | 7.28 ms (5.20×) | 6.96 ms (5.19×) | **6.96 ms (5.19× @ 12t)** |
| `dense_100x10` | 118.99 ms | 145.81 ms (0.89×) | 49.13 ms (2.43×) | 47.43 ms (2.51×) | **47.43 ms (2.51× @ 12t)** |
| `dense_phewas_1x256` | 5.32 ms | 20.30 ms (0.28×) | 1.41 ms (3.77×) | 1.54 ms (3.45×) | **1.32 ms (4.03× @ 4t)** |
| `dense_region_1000x100` | 6.34 ms | 19.90 ms (0.32×) | 1.73 ms (3.50×) | 1.94 ms (3.27×) | **1.56 ms (4.06× @ 4t)** |
| `dense_whole_col_200kx1` | 96.47 ms | 124.20 ms (0.77×) | 35.39 ms (2.74×) | 35.73 ms (2.70×) | **35.73 ms (2.70× @ 12t)** |
| `ragged_16_analyses` | 22.99 ms | 20.74 ms (1.11×) | 11.89 ms (1.99×) | 6.97 ms (3.30×) | **6.97 ms (3.30× @ 12t)** |
| `ragged_full_z_scan` | 26.40 ms | 36.62 ms (0.64×) | 41.65 ms (0.59×) | 19.68 ms (1.34×) | **19.68 ms (1.34× @ 12t)** |

### 4.3 Full Rust `v2` Matrix — Dense, Ragged, and Hybrid (`bench_v2_all_layouts.json`)

All times are warm medians (ms), `validate_checksums = True` (`crc32c=ON`), and 100% SHA-256 digest-equal to Python.

| Workload | Python shipped | Rust 1t | Rust 2t | Rust 4t | Rust 8t | Rust 12t | Best speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense_10x100` | 36.15 | 32.56 (1.11×) | 17.50 (2.07×) | 9.75 (3.71×) | 7.36 (4.91×) | **6.96 (5.19×)** | **5.19× (12t)** |
| `dense_100x10` | 118.99 | 263.85 (0.45×) | 160.32 (0.74×) | 91.33 (1.30×) | 55.83 (2.13×) | **47.43 (2.51×)** | **2.51× (12t)** |
| `dense_phewas_1x256` | 5.32 | 3.24 (1.64×) | 1.81 (2.94×) | **1.32 (4.03×)** | 1.45 (3.67×) | 1.54 (3.45×) | **4.03× (4t)** |
| `dense_region_1000x100` | 6.34 | 3.53 (1.80×) | 2.08 (3.05×) | **1.56 (4.06×)** | 1.83 (3.46×) | 1.94 (3.27×) | **4.06× (4t)** |
| `dense_whole_col_200kx1` | 96.47 | 165.43 (0.58×) | 107.24 (0.90×) | 52.04 (1.85×) | 40.82 (2.36×) | **35.73 (2.70×)** | **2.70× (12t)** |
| `ragged_16_analyses` | 22.99 | 23.94 (0.96×) | 13.73 (1.67×) | 9.37 (2.45×) | 7.81 (2.94×) | **6.97 (3.30×)** | **3.30× (12t)** |
| `ragged_full_z_scan` | 26.40 | 77.27 (0.34×) | 42.66 (0.62×) | 27.66 (0.95×) | 22.94 (1.15×) | **19.68 (1.34×)** | **1.34× (12t)** |
| `hybrid_dense_10x64` | 25.32 | 16.37 (1.55×) | 8.56 (2.96×) | 5.13 (4.94×) | 4.54 (5.58×) | **3.79 (6.68×)** | **6.68× (12t)** |
| `hybrid_dense_col` | 87.59 | 170.14 (0.51×) | 101.15 (0.87×) | 52.70 (1.66×) | **39.72 (2.21×)** | 43.54 (2.01×) | **2.21× (8t)** |
| `hybrid_overflow_16a` | 12.28 | 12.81 (0.96×) | 7.54 (1.63×) | 4.38 (2.80×) | **3.94 (3.12×)** | 5.07 (2.42×) | **3.12× (8t)** |
| `hybrid_overflow_z_5M` | 6.55 | 16.21 (0.40×) | 8.69 (0.75×) | 4.96 (1.32×) | **4.94 (1.33×)** | 5.43 (1.21×) | **1.33× (8t)** |

**Comparison with `ogquery.banded.pooled` (12 forked workers) on `dense_whole_col_200kx1`:** `98.46 ms` (**0.98×** vs. shipped Python `96.47 ms`), compared to Rust `v2` at **`35.73 ms` (2.70×)**.

### 4.4 Real `0.4.0` Contract Release Verification

| Release | Layout | SHA-256 Prefix | Status |
|---|---|---|---|
| `dense_completed` | dense | `98fcba05208b5c9b` | PASS (bit-for-bit) |
| `ragged_completed` | ragged | `cd254e625493aef2` | PASS (bit-for-bit) |

---

## 5. Design Takeaways for `ogquery` & Next Steps

- **Thread sweet spot depends on read size:** Tiny latency-sensitive reads (`dense_phewas_1x256`, `dense_region_1000x100`, `hybrid_overflow_z_5M`) peak at **4–8 threads**; larger reads (`dense_10x100`, `dense_100x10`, `dense_whole_col_200kx1`, `ragged_16_analyses`, `ragged_full_z_scan`, `hybrid_dense_10x64`) scale up to **12 threads**. A server should pass an explicit per-request `n_threads` budget rather than using a global pool size.
- **Strict contract safety:** Keep `validate_checksums = True` by default, fail loudly on dtype mismatches (our kernel caught `r2_pred` being `uint8` instead of `int8` immediately), and keep a mandatory pure-Python fallback (`OGQUERY_BACKEND=python`) verified by identical contract tests.
- **Minimal integration surface:** Put raw plane decode behind `ogquery._accel`, leaving `StoreDecoder`, CPRA identity, overflow/exception tables, and §15 validation in Python so semantics cannot drift.
- **Licensing requirement:** All `@opengwas` repos use `GPL-3.0-only` and require signing the **Harmony Individual CLA (`HA-CLA-I-Any`)** once on your first PR.
- **Recommended next technical step:** Test against real `OGS-00009` / `OGS-00011` (`yardstick-4`) and an LD Store (including cold-disk I/O), and extend `ogquery_rs` to handle optional-missing `r2_pred` so all 6 `tests/contract/0.4.0/releases/` pass end-to-end.

## 6. Reproducing the Benchmarks

```bash
cd /home/aravind/oss/ogquery-rust-spike
.venv/bin/python build_bench_stores.py 200000 256 20000000
.venv/bin/python build_hybrid_store.py
.venv/bin/python bench_python_threading.py
cd ogquery_rs && unset CONDA_PREFIX && VIRTUAL_ENV=/home/aravind/oss/ogquery-rust-spike/.venv ../.venv/bin/maturin develop --release --offline && cd ..
.venv/bin/python bench_v2_all_layouts.py
```

*(Minor cleanup note: `ogquery_rs/src/lib.rs` currently emits one harmless `dead_code` warning for unused helper `read_i32_le` left over from `v1`; left untouched after the `v2` benchmark run.)*
