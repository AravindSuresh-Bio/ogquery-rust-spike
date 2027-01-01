use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, RwLock};

use ndarray::{Array1, Array2};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use rayon::prelude::*;
use zarrs::array::Array;
use zarrs::array::ArrayShardedExt;
use zarrs::array::CodecOptions;
use zarrs::filesystem::FilesystemStore;
use zarrs::storage::ReadableStorage;
use zarrs::storage::ReadableStorageTraits;
use zarrs::array::ArrayPartialDecoderTraits;
use zarrs::array::ArraySubset;

fn err<E: std::fmt::Display>(e: E) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

fn single_thread_opts(validate_checksums: bool) -> CodecOptions {
    CodecOptions::default()
        .with_concurrent_target(1)
        .with_chunk_concurrent_minimum(1)
        .with_validate_checksums(validate_checksums)
}

fn build_pool(n_threads: usize) -> PyResult<Arc<rayon::ThreadPool>> {
    let t = n_threads.max(1);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(t)
        .build()
        .map_err(err)?;
    Ok(Arc::new(pool))
}

struct CachedPlane {
    arr: Array<dyn ReadableStorageTraits>,
    shard_shape: Vec<usize>,
    subchunk_shape: Vec<usize>,
    decoders: RwLock<BTreeMap<Vec<u64>, Arc<dyn ArrayPartialDecoderTraits>>>,
}

impl CachedPlane {
    fn open(store: ReadableStorage, path: &str) -> PyResult<Self> {
        let arr = Array::open(store, path).map_err(err)?;
        let shard_shape = arr
            .chunk_shape(&vec![0u64; arr.dimensionality()])
            .map_err(err)?
            .into_iter()
            .map(|d| d.get() as usize)
            .collect::<Vec<_>>();
        let subchunk_shape = arr
            .subchunk_shape()
            .map(|s| s.into_iter().map(|d| d.get() as usize).collect::<Vec<_>>())
            .unwrap_or_else(|| shard_shape.clone());
        Ok(Self {
            arr,
            shard_shape,
            subchunk_shape,
            decoders: RwLock::new(BTreeMap::new()),
        })
    }

    fn shape(&self) -> &[u64] {
        self.arr.shape()
    }

    /// Return a cached shard partial decoder (index parsed & CRC32C-verified once).
    fn decoder_for(
        &self,
        shard_idx: &[u64],
        opts: &CodecOptions,
    ) -> Result<Arc<dyn ArrayPartialDecoderTraits>, String> {
        if let Ok(guard) = self.decoders.read() {
            if let Some(dec) = guard.get(shard_idx) {
                return Ok(dec.clone());
            }
        }
        let dec = self
            .arr
            .partial_decoder_opt(shard_idx, opts)
            .map_err(|e| e.to_string())?;
        if let Ok(mut guard) = self.decoders.write() {
            guard
                .entry(shard_idx.to_vec())
                .or_insert_with(|| dec.clone());
        }
        Ok(dec)
    }

    /// Decode a single inner subchunk `(sub_r, sub_c)` as raw little-endian bytes.
    fn decode_subchunk_2d(
        &self,
        sub_r: usize,
        sub_c: usize,
        opts: &CodecOptions,
    ) -> Result<(usize, usize, Vec<u8>), String> {
        let ch_r = self.subchunk_shape[0];
        let ch_c = self.subchunk_shape[1];
        let sh_r = self.shard_shape[0];
        let sh_c = self.shard_shape[1];

        let g_r0 = sub_r * ch_r;
        let g_c0 = sub_c * ch_c;
        let sr = (g_r0 / sh_r) as u64;
        let sc = (g_c0 / sh_c) as u64;

        let local_r0 = (g_r0 % sh_r) as u64;
        let local_c0 = (g_c0 % sh_c) as u64;
        let dec_len_r = ch_r as u64;
        let dec_len_c = ch_c as u64;

        let dec = self.decoder_for(&[sr, sc], opts)?;
        let subset = ArraySubset::new_with_start_shape(
            vec![local_r0, local_c0],
            vec![dec_len_r, dec_len_c],
        )
        .map_err(|e| e.to_string())?;
        let bytes = dec.partial_decode(&subset, opts).map_err(|e| e.to_string())?;
        let fixed = bytes
            .into_fixed()
            .map_err(|e| format!("expected fixed-size array bytes: {e}"))?;
        Ok((ch_r, ch_c, fixed.into_owned()))
    }

    /// Decode a single 1-D inner subchunk `sub_i` as raw little-endian bytes.
    fn decode_subchunk_1d(
        &self,
        sub_i: usize,
        opts: &CodecOptions,
    ) -> Result<(usize, Vec<u8>), String> {
        let ch = self.subchunk_shape[0];
        let sh = self.shard_shape[0];
        let g0 = sub_i * ch;
        let s = (g0 / sh) as u64;
        let local_0 = (g0 % sh) as u64;
        let dec = self.decoder_for(&[s], opts)?;
        let subset = ArraySubset::new_with_start_shape(vec![local_0], vec![ch as u64])
            .map_err(|e| e.to_string())?;
        let bytes = dec.partial_decode(&subset, opts).map_err(|e| e.to_string())?;
        let fixed = bytes
            .into_fixed()
            .map_err(|e| format!("expected fixed-size array bytes: {e}"))?;
        Ok((ch, fixed.into_owned()))
    }
}

fn check_2d_bounds(shape: &[u64], rows: &[i64], cols: &[i64]) -> PyResult<()> {
    let nr = shape[0] as usize;
    let nc = shape[1] as usize;
    for &r in rows {
        if r < 0 || (r as usize) >= nr {
            return Err(PyRuntimeError::new_err(format!(
                "row index {r} out of bounds [0, {nr})"
            )));
        }
    }
    for &c in cols {
        if c < 0 || (c as usize) >= nc {
            return Err(PyRuntimeError::new_err(format!(
                "col index {c} out of bounds [0, {nc})"
            )));
        }
    }
    Ok(())
}

/// Group rows and cols into inner subchunk coordinates.
fn group_2d(
    rows: &[i64],
    cols: &[i64],
    ch_r: usize,
    ch_c: usize,
) -> (
    BTreeMap<usize, Vec<(usize, usize)>>,
    BTreeMap<usize, Vec<(usize, usize)>>,
) {
    let mut rg: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
    for (oi, &r) in rows.iter().enumerate() {
        let ru = r as usize;
        rg.entry(ru / ch_r).or_default().push((oi, ru % ch_r));
    }
    let mut cg: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
    for (oj, &c) in cols.iter().enumerate() {
        let cu = c as usize;
        cg.entry(cu / ch_c).or_default().push((oj, cu % ch_c));
    }
    (rg, cg)
}

#[inline]
fn read_i16_le(buf: &[u8], idx: usize) -> i16 {
    i16::from_le_bytes([buf[idx * 2], buf[idx * 2 + 1]])
}

/// Fast little-endian bulk copy straight into a pre-allocated output slice (x86/ARM64 LE).
#[inline]
fn copy_le_slice<T: Copy>(dst: &mut [T], src: &[u8], elem_offset: usize, count: usize) {
    let sz = std::mem::size_of::<T>();
    debug_assert!(src.len() >= (elem_offset + count) * sz);
    debug_assert!(dst.len() >= count);
    if cfg!(target_endian = "little") {
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.as_ptr().add(elem_offset * sz),
                dst.as_mut_ptr().cast::<u8>(),
                count * sz,
            );
        }
    } else {
        panic!("big-endian host not supported in spike");
    }
}

#[inline]
fn read_i32_le(buf: &[u8], idx: usize) -> i32 {
    let b = idx * 4;
    i32::from_le_bytes([buf[b], buf[b + 1], buf[b + 2], buf[b + 3]])
}

/// Read a single 1-D slice directly in parallel into chunk-aligned output slices (zero-copy).
fn decode_1d_slice_parallel<T: Copy + Default + Send>(
    pool: &rayon::ThreadPool,
    plane: &Arc<CachedPlane>,
    start: usize,
    stop: usize,
    opts: &CodecOptions,
) -> PyResult<Array1<T>> {
    let m = stop - start;
    if m == 0 {
        return Ok(Array1::<T>::default(0));
    }
    let ch = plane.subchunk_shape[0];
    let c0 = start / ch;
    let c1 = (stop - 1) / ch;
    let n_chunks = c1 - c0 + 1;

    // Pre-allocate final output buffer ONCE and fill disjoint slices in parallel —
    // zero intermediate merge pass, zero byte-by-byte conversion loop.
    let mut out = vec![T::default(); m];
    let chunk_spans: Vec<(usize, usize, usize, usize)> = (c0..=c1)
        .map(|c| {
            let cs = c * ch;
            let lo = start.max(cs);
            let hi = stop.min(cs + ch);
            (c, lo - start, lo - cs, hi - lo)
        })
        .collect();

    let first_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
    let out_addr = out.as_mut_ptr() as usize;
    let sz = std::mem::size_of::<T>();
    debug_assert_eq!(chunk_spans.len(), n_chunks);

    pool.install(|| {
        chunk_spans.par_iter().for_each(|&(c, out_lo, in_lo, len)| {
            match plane.decode_subchunk_1d(c, opts) {
                Ok((_ch_len, raw)) => {
                    if cfg!(target_endian = "little") {
                        unsafe {
                            let dst = (out_addr as *mut u8).add(out_lo * sz);
                            let src = raw.as_ptr().add(in_lo * sz);
                            std::ptr::copy_nonoverlapping(src, dst, len * sz);
                        }
                    } else {
                        panic!("big-endian host not supported in spike");
                    }
                }
                Err(e) => {
                    if let Ok(mut g) = first_err.lock() {
                        if g.is_none() {
                            *g = Some(e);
                        }
                    }
                }
            }
        });
    });

    if let Some(e) = first_err.into_inner().unwrap() {
        return Err(PyRuntimeError::new_err(e));
    }
    Ok(Array1::from_vec(out))
}

#[inline]
fn scatter_2d<T: Copy>(
    out: &mut Array2<T>,
    raw: &[u8],
    chunk_cols: usize,
    r_entries: &[(usize, usize)],
    c_entries: &[(usize, usize)],
    decode_at: impl Fn(&[u8], usize) -> T,
) {
    for &(oi, lr) in r_entries {
        let base = lr * chunk_cols;
        for &(oj, lc) in c_entries {
            out[[oi, oj]] = decode_at(raw, base + lc);
        }
    }
}

#[pyclass]
struct DenseReader {
    pool: Arc<rayon::ThreadPool>,
    z: Arc<CachedPlane>,
    se: Arc<CachedPlane>,
    eaf: Arc<CachedPlane>,
    r2: Arc<CachedPlane>,
    validate_checksums: bool,
}

#[pymethods]
impl DenseReader {
    #[new]
    #[pyo3(signature = (store_path, n_threads=1, validate_checksums=true))]
    fn new(store_path: &str, n_threads: usize, validate_checksums: bool) -> PyResult<Self> {
        let store: ReadableStorage = Arc::new(FilesystemStore::new(Path::new(store_path)).map_err(err)?);
        Ok(Self {
            pool: build_pool(n_threads)?,
            z: Arc::new(CachedPlane::open(store.clone(), "/z")?),
            se: Arc::new(CachedPlane::open(store.clone(), "/se")?),
            eaf: Arc::new(CachedPlane::open(store.clone(), "/eaf")?),
            r2: Arc::new(CachedPlane::open(store, "/r2_pred")?),
            validate_checksums,
        })
    }

    fn clear_cache(&self) {
        for p in [&self.z, &self.se, &self.eaf, &self.r2] {
            if let Ok(mut g) = p.decoders.write() {
                g.clear();
            }
        }
    }

    /// Orthogonal read `rows x cols` across all 4 planes in ONE flat parallel work queue.
    fn oindex_4<'py>(
        &self,
        py: Python<'py>,
        rows: Vec<i64>,
        cols: Vec<i64>,
    ) -> PyResult<(
        Bound<'py, PyArray2<i16>>,
        Bound<'py, PyArray2<i8>>,
        Bound<'py, PyArray2<i8>>,
        Bound<'py, PyArray2<u8>>,
    )> {
        check_2d_bounds(self.z.shape(), &rows, &cols)?;
        let ch_r = self.z.subchunk_shape[0];
        let ch_c = self.z.subchunk_shape[1];
        let (rg, cg) = group_2d(&rows, &cols, ch_r, ch_c);

        // Pre-warm one decoder per unique outer shard before parallel subchunk fan-out
        // avoids lock contention during cold reads.
        let mut tasks: Vec<(u8, usize, usize)> = Vec::with_capacity(rg.len() * cg.len() * 4);
        for &sr in rg.keys() {
            for &sc in cg.keys() {
                for plane_id in 0u8..4 {
                    tasks.push((plane_id, sr, sc));
                }
            }
        }

        let opts = single_thread_opts(self.validate_checksums);
        let planes = [
            self.z.clone(),
            self.se.clone(),
            self.eaf.clone(),
            self.r2.clone(),
        ];

        let (mut oz, mut ose, mut oeaf, mut or2) = py.detach(|| -> PyResult<_> {
            let decoded: Vec<(u8, usize, usize, Result<(usize, usize, Vec<u8>), String>)> = self
                .pool
                .install(|| {
                    tasks
                        .par_iter()
                        .map(|&(pid, sr, sc)| {
                            let res = planes[pid as usize].decode_subchunk_2d(sr, sc, &opts);
                            (pid, sr, sc, res)
                        })
                        .collect()
                });

            let mut oz = Array2::<i16>::default((rows.len(), cols.len()));
            let mut ose = Array2::<i8>::default((rows.len(), cols.len()));
            let mut oeaf = Array2::<i8>::default((rows.len(), cols.len()));
            let mut or2 = Array2::<u8>::default((rows.len(), cols.len()));

            for (pid, sr, sc, res) in decoded {
                let (_cr, cc, raw) = res.map_err(err)?;
                let re = &rg[&sr];
                let ce = &cg[&sc];
                match pid {
                    0 => scatter_2d(&mut oz, &raw, cc, re, ce, read_i16_le),
                    1 => scatter_2d(&mut ose, &raw, cc, re, ce, |b, i| b[i] as i8),
                    2 => scatter_2d(&mut oeaf, &raw, cc, re, ce, |b, i| b[i] as i8),
                    _ => scatter_2d(&mut or2, &raw, cc, re, ce, |b, i| b[i]),
                }
            }
            Ok((oz, ose, oeaf, or2))
        })?;

        Ok((
            std::mem::take(&mut oz).into_pyarray(py),
            std::mem::take(&mut ose).into_pyarray(py),
            std::mem::take(&mut oeaf).into_pyarray(py),
            std::mem::take(&mut or2).into_pyarray(py),
        ))
    }

    /// Single-variant PheWAS across all Analyses and all 4 planes in parallel.
    fn phewas_4<'py>(
        &self,
        py: Python<'py>,
        row: i64,
    ) -> PyResult<(
        Bound<'py, PyArray1<i16>>,
        Bound<'py, PyArray1<i8>>,
        Bound<'py, PyArray1<i8>>,
        Bound<'py, PyArray1<u8>>,
    )> {
        let nc = self.z.shape()[1] as usize;
        let cols: Vec<i64> = (0..nc as i64).collect();
        let (z2, se2, eaf2, r22) = self.oindex_4(py, vec![row], cols)?;
        use numpy::PyArrayMethods;
        let z = z2.readonly().as_array().row(0).to_owned().into_pyarray(py);
        let se = se2.readonly().as_array().row(0).to_owned().into_pyarray(py);
        let eaf = eaf2.readonly().as_array().row(0).to_owned().into_pyarray(py);
        let r2 = r22.readonly().as_array().row(0).to_owned().into_pyarray(py);
        Ok((z, se, eaf, r2))
    }

    /// Full column `[:, col]` across all inner row chunks and all 4 planes in ONE parallel queue.
    fn col_4<'py>(
        &self,
        py: Python<'py>,
        col: i64,
    ) -> PyResult<(
        Bound<'py, PyArray1<i16>>,
        Bound<'py, PyArray1<i8>>,
        Bound<'py, PyArray1<i8>>,
        Bound<'py, PyArray1<u8>>,
    )> {
        let nr = self.z.shape()[0] as usize;
        let nc = self.z.shape()[1] as usize;
        if col < 0 || (col as usize) >= nc {
            return Err(PyRuntimeError::new_err(format!(
                "col {col} out of bounds [0, {nc})"
            )));
        }
        let ch_r = self.z.subchunk_shape[0];
        let ch_c = self.z.subchunk_shape[1];
        let sc = col as usize / ch_c;
        let local_c = col as usize % ch_c;
        let n_sub_r = nr.div_ceil(ch_r);

        let mut tasks: Vec<(u8, usize)> = Vec::with_capacity(n_sub_r * 4);
        for sr in 0..n_sub_r {
            for pid in 0u8..4 {
                tasks.push((pid, sr));
            }
        }

        let opts = single_thread_opts(self.validate_checksums);
        let planes = [
            self.z.clone(),
            self.se.clone(),
            self.eaf.clone(),
            self.r2.clone(),
        ];

        let (oz, ose, oeaf, or2) = py.detach(|| -> PyResult<_> {
            let decoded: Vec<(u8, usize, Result<(usize, usize, Vec<u8>), String>)> = self
                .pool
                .install(|| {
                    tasks
                        .par_iter()
                        .map(|&(pid, sr)| {
                            let res = planes[pid as usize].decode_subchunk_2d(sr, sc, &opts);
                            (pid, sr, res)
                        })
                        .collect()
                });

            let mut oz = Array1::<i16>::default(nr);
            let mut ose = Array1::<i8>::default(nr);
            let mut oeaf = Array1::<i8>::default(nr);
            let mut or2 = Array1::<u8>::default(nr);

            for (pid, sr, res) in decoded {
                let (_cr, cc, raw) = res.map_err(err)?;
                let start = sr * ch_r;
                let count = (nr - start).min(ch_r);
                match pid {
                    0 => {
                        let s = oz.as_slice_mut().unwrap();
                        for r in 0..count {
                            s[start + r] = read_i16_le(&raw, r * cc + local_c);
                        }
                    }
                    1 => {
                        let s = ose.as_slice_mut().unwrap();
                        for r in 0..count {
                            s[start + r] = raw[r * cc + local_c] as i8;
                        }
                    }
                    2 => {
                        let s = oeaf.as_slice_mut().unwrap();
                        for r in 0..count {
                            s[start + r] = raw[r * cc + local_c] as i8;
                        }
                    }
                    _ => {
                        let s = or2.as_slice_mut().unwrap();
                        for r in 0..count {
                            s[start + r] = raw[r * cc + local_c];
                        }
                    }
                }
            }
            Ok((oz, ose, oeaf, or2))
        })?;

        Ok((
            oz.into_pyarray(py),
            ose.into_pyarray(py),
            oeaf.into_pyarray(py),
            or2.into_pyarray(py),
        ))
    }
}

#[pyclass]
struct RaggedReader {
    pool: Arc<rayon::ThreadPool>,
    z: Arc<CachedPlane>,
    se: Arc<CachedPlane>,
    eaf: Arc<CachedPlane>,
    r2: Option<Arc<CachedPlane>>,
    vi: Arc<CachedPlane>,
    validate_checksums: bool,
}

#[pymethods]
impl RaggedReader {
    #[new]
    #[pyo3(signature = (store_path, n_threads=1, validate_checksums=true))]
    fn new(store_path: &str, n_threads: usize, validate_checksums: bool) -> PyResult<Self> {
        let store: ReadableStorage = Arc::new(FilesystemStore::new(Path::new(store_path)).map_err(err)?);
        let r2 = CachedPlane::open(store.clone(), "/r2_pred").ok().map(Arc::new);
        Ok(Self {
            pool: build_pool(n_threads)?,
            z: Arc::new(CachedPlane::open(store.clone(), "/z")?),
            se: Arc::new(CachedPlane::open(store.clone(), "/se")?),
            eaf: Arc::new(CachedPlane::open(store.clone(), "/eaf")?),
            r2,
            vi: Arc::new(CachedPlane::open(store, "/variant_index")?),
            validate_checksums,
        })
    }

    fn slice_5<'py>(
        &self,
        py: Python<'py>,
        start: usize,
        stop: usize,
    ) -> PyResult<(
        Bound<'py, PyArray1<i16>>,
        Bound<'py, PyArray1<i8>>,
        Bound<'py, PyArray1<i8>>,
        Bound<'py, PyArray1<u8>>,
        Bound<'py, PyArray1<i32>>,
    )> {
        let n = self.z.shape()[0] as usize;
        if start > stop || stop > n {
            return Err(PyRuntimeError::new_err(format!(
                "slice [{start}:{stop}) out of bounds [0, {n})"
            )));
        }
        let m = stop - start;
        let ch = self.z.subchunk_shape[0];
        let c0 = start / ch;
        let c1 = (stop - 1) / ch;
        let r2_plane = self.r2.clone().ok_or_else(|| PyRuntimeError::new_err("no r2_pred plane"))?;
        let planes = [
            self.z.clone(),
            self.se.clone(),
            self.eaf.clone(),
            r2_plane,
            self.vi.clone(),
        ];

        let mut tasks: Vec<(u8, usize)> = Vec::with_capacity((c1 - c0 + 1) * 5);
        for c in c0..=c1 {
            for pid in 0u8..5 {
                tasks.push((pid, c));
            }
        }
        let opts = single_thread_opts(self.validate_checksums);

        let (oz, ose, oeaf, or2, ovi) = py.detach(|| -> PyResult<_> {
            let decoded: Vec<(u8, usize, Result<(usize, Vec<u8>), String>)> = self
                .pool
                .install(|| {
                    tasks
                        .par_iter()
                        .map(|&(pid, c)| {
                            let res = planes[pid as usize].decode_subchunk_1d(c, &opts);
                            (pid, c, res)
                        })
                        .collect()
                });

            let mut oz = Array1::<i16>::default(m);
            let mut ose = Array1::<i8>::default(m);
            let mut oeaf = Array1::<i8>::default(m);
            let mut or2 = Array1::<u8>::default(m);
            let mut ovi = Array1::<i32>::default(m);

            for (pid, c, res) in decoded {
                let (_ch_len, raw) = res.map_err(err)?;
                let cs = c * ch;
                let lo = start.max(cs);
                let hi = stop.min(cs + ch);
                let out_lo = lo - start;
                let in_lo = lo - cs;
                let len = hi - lo;
                match pid {
                    0 => copy_le_slice(&mut oz.as_slice_mut().unwrap()[out_lo..out_lo + len], &raw, in_lo, len),
                    1 => copy_le_slice(&mut ose.as_slice_mut().unwrap()[out_lo..out_lo + len], &raw, in_lo, len),
                    2 => copy_le_slice(&mut oeaf.as_slice_mut().unwrap()[out_lo..out_lo + len], &raw, in_lo, len),
                    3 => copy_le_slice(&mut or2.as_slice_mut().unwrap()[out_lo..out_lo + len], &raw, in_lo, len),
                    _ => copy_le_slice(&mut ovi.as_slice_mut().unwrap()[out_lo..out_lo + len], &raw, in_lo, len),
                }
            }
            Ok((oz, ose, oeaf, or2, ovi))
        })?;

        Ok((
            oz.into_pyarray(py),
            ose.into_pyarray(py),
            oeaf.into_pyarray(py),
            or2.into_pyarray(py),
            ovi.into_pyarray(py),
        ))
    }

    fn z_slice<'py>(
        &self,
        py: Python<'py>,
        start: usize,
        stop: usize,
    ) -> PyResult<Bound<'py, PyArray1<i16>>> {
        let n = self.z.shape()[0] as usize;
        if start > stop || stop > n {
            return Err(PyRuntimeError::new_err(format!(
                "slice [{start}:{stop}) out of bounds [0, {n})"
            )));
        }
        let opts = single_thread_opts(self.validate_checksums);
        let z = self.z.clone();
        let oz = py.detach(|| decode_1d_slice_parallel::<i16>(&self.pool, &z, start, stop, &opts))?;
        Ok(oz.into_pyarray(py))
    }
}

#[pymodule]
fn ogquery_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<DenseReader>()?;
    m.add_class::<RaggedReader>()?;
    Ok(())
}
