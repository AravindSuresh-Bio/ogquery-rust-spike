# ogquery-rust-spike

Standalone, reproducible spike answering the open questions in [`opengwas/opengwasdb#489`](https://github.com/opengwas/opengwasdb/issues/489) (multi-threaded reads for [`ogquery`](https://github.com/opengwas/ogquery)):

1. **Why Python threading regressed** (fresh-subprocess matrix + isolated `numcodecs.blosc.decompress` benchmark + `cProfile`).
2. **Real public human genetics benchmarks** (`eQTLGen` phase I FDR<0.05 and `FinnGen R12 I9_CHD`), encoded with OpenGWAS's exact format-`0.4.0` rules (`int16_fixed` scale `1024`, `int8_residual`, `sharding_indexed` + `crc32c` + `blosc/zstd/bitshuffle`), timed **both cold** (`os.posix_fadvise(POSIX_FADV_DONTNEED)`) and **warm**.
3. **Synthetic Dense, Ragged, and Hybrid benchmarks** plus `ogquery.banded.pooled` comparison (12 forked workers).
4. **Bit-for-bit verification** against real `ogquery/tests/contract/0.4.0/releases/` fixtures (`dense_completed`, `ragged_completed`).

Full write-up: [`ogquery_rust_spike_methods_and_benchmarks.md`](./ogquery_rust_spike_methods_and_benchmarks.md).

---

## Headline Results

Host: Linux x86_64 (WSL2), 12 cores, 16 GiB RAM, Python `3.14.10`, `rustc 1.101.0`, `maturin 1.17.3`, `ogquery 0.25.0`, `zarr 3.5.0`, `numcodecs 0.18.0`, `zarrs 0.23.15`, `pyo3 0.30`, `rayon 1.10`.

### 1. Why Python threading fails
- `FusedCodecPipeline(max_workers=12)` with `numcodecs.blosc.use_threads=False` still loses vs. shipped `max_workers=1` (`0.44×–0.66×` on Dense, `0.66×` on 20M-row Ragged `z` scan).
- Bypassing `zarr` entirely, 400 × `[1000, 64]` `int16` chunks via `numcodecs.blosc.decompress` slows down at 12 threads: `11.8 ms → 28.7 ms` (**2.4× slower**, `use_threads=False`) and `11.9 ms → 74.6 ms` (**6.3× slower**, `use_threads=True`).
- `cProfile` on a single `100×10` `z` plane read shows **63,600 Python calls** (`zarr/core/decode_limit.py:decode_with_limit` ~30% of wall time, file open/read ~23%).

### 2. Real public human genetics data (`validate_checksums=True` / `crc32c=ON`, 100% SHA-256 digest-equal)

- **Real `eQTLGen` FDR<0.05** (`OGS-00027` source family: `10,507,664` rows, `16,987` genes, `465,617` real `Z_OVERFLOW` entries; `307.82 MB` `.txt.gz` → `56.25 MB`, `5.47×` smaller)
- **Real `FinnGen R12 I9_CHD`** (`OGS-00017` source family: `21,327,062` variants, residual SE fit slope `-0.5256`, `83,223` real SE exceptions; `781.15 MB` `.gz` → `70.16 MB` 2-D, `11.13×` smaller)

| Workload | Py Cold | Py Warm | Rust Best Cold | Rust Best Warm | Cold Speedup | Warm Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `finngen_2d_10x64` | 41.95 ms | 35.55 ms | **6.66 ms (8t)** | **2.17 ms (12t)** | **6.30×** | **16.38×** |
| `finngen_2d_phewas_1x64` | 10.82 ms | 4.74 ms | **0.94 ms (8t)** | **0.47 ms (4t)** | **11.51×** | **10.09×** |
| `finngen_2d_100x10` | 236.19 ms | 129.63 ms | **36.63 ms (12t)** | **14.29 ms (12t)** | **6.45×** | **9.07×** |
| `finngen_2d_reg_1000x64` | 15.27 ms | 5.75 ms | **1.85 ms (4t)** | **0.90 ms (4t)** | **8.25×** | **6.39×** |
| `eqtlgen_100_genes` | 18.57 ms | 10.56 ms | **4.49 ms (8t)** | **1.81 ms (8t)** | **4.14×** | **5.83×** |
| `eqtlgen_full_z_scan` (10.5M) | 66.94 ms | 41.15 ms | **21.63 ms (12t)** | **12.09 ms (12t)** | **3.09×** | **3.40×** |
| `eqtlgen_1000_genes` | 63.13 ms | 38.43 ms | **20.52 ms (8t)** | **11.51 ms (8t)** | **3.08×** | **3.34×** |
| `eqtlgen_full_5planes` (10.5M) | 323.96 ms | 234.34 ms | **110.31 ms (12t)** | **88.21 ms (12t)** | **2.94×** | **2.66×** |
| `finngen_2d_col_320kx1` | 228.65 ms | 140.70 ms | **100.85 ms (12t)** | **61.15 ms (12t)** | **2.27×** | **2.30×** |
| `finngen_1d_full_z_scan` (21.3M) | 62.75 ms | 35.91 ms | **34.18 ms (12t)** | **18.05 ms (12t)** | **1.84×** | **1.99×** |
| `finngen_1d_full_5planes` (21.3M) | 393.49 ms | 260.12 ms | **205.92 ms (12t)** | **142.62 ms (12t)** | **1.91×** | **1.82×** |

### 3. Synthetic Dense, Ragged, and Hybrid (`bench_v2_all_layouts.json`, 100% digest-equal)
All **11/11** workloads beat shipped Python (`1.33×–6.68×`, `crc32c=ON`). On `dense_whole_col_200kx1`, `ogquery.banded.pooled` (12 forked workers) measured `98.46 ms` (`0.98×` vs. shipped Python `96.47 ms`), while Rust `v2` finished in `35.73 ms` (`2.70×`) with zero `fork()` overhead.

---

## Scope Caveats

1. **No public `OGS-` Store Archives yet:** Pre-built `OGS-00009` / `OGS-00011` archives are not publicly downloadable (`opengwasdb-website/data/site.yaml: downloads.live: false`), so `yardstick-4` validation on MRC IEU hardware and LD Stores remains the next step.
2. **Real-data layout differences:** `finngen_2d` reshapes one real genome-wide trait (`21.3M` CHD variants) into 64 contiguous genomic blocks rather than 2,514 separate traits as in `OGS-00009`.
3. **eQTLGen FDR<0.05 subset:** The public FDR<0.05 file (`10.5M` rows) omits raw EAF and SE, so `se` is approximated from `NrSamples` and `eaf` is constant `0` (while `Zscore`, `Gene`, `SNP`, and `NrSamples` are exact real values).
4. **Raw plane decode only:** Timings cover raw `z`/`se`/`eaf`/`r2_pred`/`variant_index` decompression with `crc32c` validation enabled — not `StoreDecoder` physical scaling, overflow/exception table joins, rsID/CPRA resolution, or §15 validation.

*(Code note: `ogquery_rs/src/lib.rs` leaves one unused `read_i32_le` helper from `v1` in place so the committed source matches the exact `v2` benchmark binary.)*

---

## Repository Contents

- `ogquery_rs/` — Rust `zarrs 0.23` + `rayon` + PyO3 `0.30` extension (`DenseReader`, `RaggedReader`)
- `build_bench_stores.py`, `build_hybrid_store.py`, `build_real_stores.py` — store builders
- `bench_python_threading.py`, `bench_rust_vs_python.py`, `bench_v2_all_layouts.py`, `bench_real_data.py` — benchmark harnesses
- `python_threading_results.json`, `rust_vs_python_results.json`, `rust_vs_python_v1_results.json`, `bench_v2_all_layouts.json`, `real_data_benchmark_results.json` — raw JSON outputs
- `export_report.py`, `ogquery_rust_spike_methods_and_benchmarks.md` — report generator and full write-up

---

## Reproduction

```bash
# 1. Create venv and install ogquery (editable) + maturin
python3 -m venv .venv
.venv/bin/pip install -e "/path/to/ogquery[test]" maturin

# 2. Build the Rust kernel
cd ogquery_rs
unset CONDA_PREFIX
VIRTUAL_ENV="$(cd .. && pwd)/.venv" ../.venv/bin/maturin develop --release
cd ..

# 3. Synthetic Dense / Ragged / Hybrid benchmarks + Python threading matrix
.venv/bin/python build_bench_stores.py 200000 256 20000000
.venv/bin/python build_hybrid_store.py
.venv/bin/python bench_python_threading.py
.venv/bin/python bench_v2_all_layouts.py

# 4. Real public data (eQTLGen FDR<0.05 + FinnGen R12 I9_CHD)
mkdir -p real_data
curl -L -o real_data/eqtlgen_fdr05.txt.gz \
  "https://download.gcc.rug.nl/downloads/eqtlgen/cis-eqtl/2019-12-11-cis-eQTLsFDR0.05-ProbeLevel-CohortInfoRemoved-BonferroniAdded.txt.gz"
curl -L -o real_data/finngen_R12_I9_CHD.gz \
  "https://storage.googleapis.com/finngen-public-data-r12/summary_stats/release/finngen_R12_I9_CHD.gz"
.venv/bin/python build_real_stores.py
.venv/bin/python bench_real_data.py

# 5. Regenerate the full Markdown report from raw JSON
.venv/bin/python export_report.py
```

---

## License

`GPL-3.0-only` (see [`LICENSE`](./LICENSE)), matching `ogquery_rs/Cargo.toml` and the `@opengwas` ecosystem. Any future upstream contribution to `opengwas/ogquery` requires signing the Harmony Individual CLA (`HA-CLA-I-Any`).

*Drafted and benchmarked with AI assistance; executed and verified locally by the author.*
