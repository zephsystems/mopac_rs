//! Shared utilities, hardware introspection, signal/timeout control, and GPU singletons.
//!
//! Licensed under the Apache License, Version 2.0 (the "License").

use pyo3::exceptions::{PyTimeoutError, PyUserWarning, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use mopac_core::corrections::dispersion::DispersionModel;
use mopac_core::hamiltonian::external_charges::ExternalCharge;
use mopac_core::parameters::{
    Am1Model, MndoModel, ParameterModel, Pm3Model, Pm6Model, Pm7Model, Rm1Model,
};
use mopac_core::threading::{cpu_hardware_info, current_thread_count};
use mopac_core::types::{IterationControl, IterationProgress, MolecularBatch};

static GLOBAL_NUM_THREADS: AtomicUsize = AtomicUsize::new(0);

pub fn resolve_num_threads(explicit: Option<usize>) -> Option<usize> {
    if explicit.is_some() {
        explicit
    } else {
        let g = GLOBAL_NUM_THREADS.load(Ordering::Relaxed);
        if g > 0 { Some(g) } else { None }
    }
}

/// Set default maximum number of parallel worker threads across MOPAC_RS operations.
/// Pass 1 for strict single-core fallback, or K for bounded multithreading.
#[pyfunction]
pub fn set_num_threads(threads: usize) {
    GLOBAL_NUM_THREADS.store(threads, Ordering::Relaxed);
}

/// Get the active maximum number of worker threads or ambient hardware parallelism.
#[pyfunction]
pub fn get_num_threads() -> usize {
    let g = GLOBAL_NUM_THREADS.load(Ordering::Relaxed);
    if g > 0 { g } else { current_thread_count() }
}

/// Return `True` if `mopac_py` was compiled with the `versor` (`versorc-math`) geometric algebra backend.
#[pyfunction]
pub fn has_versor_backend() -> bool {
    cfg!(feature = "versor")
}

/// Emit a standard Python `UserWarning`.
pub fn emit_user_warning(py: Python<'_>, message: &str) {
    if let Ok(warnings) = py.import_bound("warnings") {
        let _ = warnings.call_method1(
            "warn",
            (message, py.get_type_bound::<PyUserWarning>(), 2usize),
        );
    }
}

/// Check whether a compatible universal GPU compute device (CUDA or Vulkan) is available.
#[pyfunction]
pub fn is_gpu_available() -> bool {
    mopac_gpu::UniversalGpuContext::new_auto().is_ok()
}

/// Retrieve diagnostic information about the active universal GPU device (CUDA/Vulkan, or None).
#[pyfunction]
pub fn gpu_device_info(py: Python<'_>) -> PyResult<Option<PyObject>> {
    match mopac_gpu::UniversalGpuContext::new_auto() {
        Ok(ctx) => {
            let caps = &ctx.capabilities;
            let dict = PyDict::new_bound(py);
            dict.set_item("backend", ctx.backend_name())?;
            dict.set_item("device_name", &caps.device_name)?;
            dict.set_item("is_discrete", caps.is_discrete)?;
            dict.set_item("supports_float64", caps.supports_float64)?;
            dict.set_item("api_version", &caps.api_version)?;
            dict.set_item("memory_architecture", format!("{}", caps.memory_tier))?;
            dict.set_item("memory_tier", format!("{}", caps.memory_tier))?;
            dict.set_item(
                "total_vram_mb",
                (caps.total_vram_bytes as f64) / (1024.0 * 1024.0),
            )?;
            dict.set_item("supports_rebar", caps.supports_rebar)?;
            dict.set_item("is_unified_memory", caps.supports_unified_memory)?;
            dict.set_item("supports_pinned_async", caps.supports_pinned_async)?;

            let devs = mopac_gpu::UniversalGpuContext::probe_devices();
            let dev_list = PyList::empty_bound(py);
            for d in devs {
                let d_dict = PyDict::new_bound(py);
                d_dict.set_item("backend", format!("{}", d.backend))?;
                d_dict.set_item("device_index", d.device_index)?;
                d_dict.set_item("device_name", &d.device_name)?;
                d_dict.set_item("is_discrete", d.is_discrete)?;
                d_dict.set_item("supports_float64", d.supports_float64)?;
                d_dict.set_item("api_version", &d.api_version)?;
                d_dict.set_item("memory_tier", format!("{}", d.memory_tier))?;
                d_dict.set_item(
                    "total_vram_mb",
                    (d.total_vram_bytes as f64) / (1024.0 * 1024.0),
                )?;
                d_dict.set_item("supports_rebar", d.supports_rebar)?;
                d_dict.set_item("is_unified_memory", d.supports_unified_memory)?;
                d_dict.set_item("supports_pinned_async", d.supports_pinned_async)?;
                dev_list.append(d_dict)?;
            }
            dict.set_item("available_devices", dev_list)?;
            Ok(Some(dict.into()))
        }
        Err(_) => Ok(None),
    }
}

/// Retrieve runtime CPU architecture, SIMD instruction sets (AVX2/FMA/AVX-512/NEON),
/// and Rayon thread pool diagnostics.
#[pyfunction]
pub fn cpu_info(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let info = cpu_hardware_info();
    let dict = PyDict::new_bound(py);
    dict.set_item("arch", info.arch)?;
    dict.set_item("os", info.os)?;
    dict.set_item("logical_cpus", info.logical_cpus)?;
    dict.set_item("active_threads", get_num_threads())?;
    dict.set_item("rayon_threads", info.active_rayon_threads)?;
    dict.set_item("avx2", info.avx2)?;
    dict.set_item("fma", info.fma)?;
    dict.set_item("avx512f", info.avx512f)?;
    dict.set_item("neon", info.neon)?;
    let simd = PyList::new_bound(py, info.simd_features());
    dict.set_item("simd_features", simd)?;
    Ok(dict.unbind())
}

/// Resolve semi-empirical Hamiltonian model instance by string identifier.
pub fn get_model(method: &str) -> PyResult<Box<dyn ParameterModel>> {
    match method.trim().to_uppercase().as_str() {
        "PM7" => Ok(Box::new(Pm7Model)),
        "PM6" | "PM6-D3H4" | "D3H4" => Ok(Box::new(Pm6Model)),
        "AM1" => Ok(Box::new(Am1Model)),
        "RM1" => Ok(Box::new(Rm1Model)),
        "PM3" => Ok(Box::new(Pm3Model)),
        "MNDO" => Ok(Box::new(MndoModel)),
        other => Err(PyValueError::new_err(format!(
            "Unsupported semi-empirical method: '{}'. Supported methods: PM7, PM6, AM1, RM1, PM3, MNDO",
            other
        ))),
    }
}

/// Resolve dispersion model (`None` = default off except PM7 auto-dispersion in `calculate`).
pub fn resolve_dispersion_model(
    method: &str,
    dispersion: Option<&str>,
    apply_pm7_default: bool,
) -> PyResult<(Option<DispersionModel>, bool)> {
    let dispersion = dispersion.map(str::trim).or_else(|| {
        matches!(
            method.trim().to_ascii_uppercase().as_str(),
            "PM6-D3H4" | "D3H4"
        )
        .then_some("D3H4")
    });
    let auto_d3h4 = dispersion
        .is_some_and(|s| s.eq_ignore_ascii_case("D3H4") || s.eq_ignore_ascii_case("PM6-D3H4"));

    let dm = match dispersion {
        Some(d) if d.eq_ignore_ascii_case("NONE") || d.eq_ignore_ascii_case("OFF") => None,
        Some(d) => match d.trim().to_uppercase().as_str() {
            "PM6-DH+" | "DH+" | "PM6_DH+" => Some(DispersionModel::Pm6DhPlus),
            "PM6-D3H4" | "D3H4" | "D3-ZERO" => Some(DispersionModel::D3Zero),
            "PM7" => Some(DispersionModel::Pm7),
            "D3" | "D3BJ" | "D3-BJ" | "PM6-D3" | "AM1-D3" => Some(DispersionModel::D3Bj),
            other => {
                return Err(PyValueError::new_err(format!(
                    "Unknown dispersion model '{}'. Supported: 'PM6-DH+', 'PM7', 'D3-BJ', 'D3-ZERO', 'PM6-D3H4', 'D3H4', 'NONE'",
                    other
                )));
            }
        },
        None => {
            if apply_pm7_default && method.eq_ignore_ascii_case("PM7") {
                Some(DispersionModel::Pm7)
            } else {
                None
            }
        }
    };
    Ok((dm, auto_d3h4))
}

pub fn parse_coords_matrix(coordinates: &[Vec<f64>]) -> PyResult<Vec<[f64; 3]>> {
    let mut coords_3d = Vec::with_capacity(coordinates.len());
    for (i, c) in coordinates.iter().enumerate() {
        if c.len() != 3 {
            return Err(PyValueError::new_err(format!(
                "Coordinate for atom {} must have 3 elements [x, y, z], got {}",
                i,
                c.len()
            )));
        }
        coords_3d.push([c[0], c[1], c[2]]);
    }
    Ok(coords_3d)
}

pub fn parse_external_charges(ext: Option<Vec<[f64; 4]>>) -> Option<Vec<ExternalCharge>> {
    ext.filter(|v| !v.is_empty()).map(|items| {
        items
            .into_iter()
            .map(|[x, y, z, q]| ExternalCharge::new(x, y, z, q))
            .collect()
    })
}

pub fn validate_system_for_model(
    atomic_numbers: &[u8],
    coordinates: &[[f64; 3]],
    model: &dyn ParameterModel,
    method: &str,
) -> PyResult<f64> {
    let natoms = atomic_numbers.len();
    if natoms == 0 {
        return Err(PyValueError::new_err("atomic_numbers cannot be empty"));
    }
    if coordinates.len() != natoms {
        return Err(PyValueError::new_err(format!(
            "Length of atomic_numbers ({}) does not match coordinates ({})",
            natoms,
            coordinates.len()
        )));
    }
    let mut total_valence_elecs = 0.0;
    for &z in atomic_numbers {
        if let Some(p) = model.get_element(z) {
            total_valence_elecs += p.core_charge;
        } else {
            return Err(PyValueError::new_err(format!(
                "Unsupported element Z={} for semi-empirical method '{}'",
                z, method
            )));
        }
    }
    Ok(total_valence_elecs)
}

pub fn compute_net_occupied_count(
    batch: &MolecularBatch,
    model: &dyn ParameterModel,
    charge: i32,
) -> usize {
    let mut total_valence = 0.0;
    for &z in &batch.atomic_numbers {
        if let Some(p) = model.get_element(z) {
            total_valence += p.core_charge;
        }
    }
    let net_elec = (total_valence - charge as f64).round().max(0.0) as usize;
    net_elec.div_ceil(2)
}

pub fn get_cached_gpu_coulomb_calc() -> Option<Arc<Mutex<mopac_gpu::UniversalCoulombCalculator>>> {
    static CACHE: OnceLock<Option<Arc<Mutex<mopac_gpu::UniversalCoulombCalculator>>>> =
        OnceLock::new();
    CACHE
        .get_or_init(|| {
            let ctx = mopac_gpu::UniversalGpuContext::new_auto().ok()?;
            let calc = mopac_gpu::UniversalCoulombCalculator::new(Arc::new(ctx)).ok()?;
            Some(Arc::new(Mutex::new(calc)))
        })
        .clone()
}

pub fn get_cached_gpu_cube_eval() -> Option<Arc<Mutex<mopac_gpu::UniversalCubeEvaluator>>> {
    static CACHE: OnceLock<Option<Arc<Mutex<mopac_gpu::UniversalCubeEvaluator>>>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            let ctx = mopac_gpu::UniversalGpuContext::new_auto().ok()?;
            let eval = mopac_gpu::UniversalCubeEvaluator::new(Arc::new(ctx)).ok()?;
            Some(Arc::new(Mutex::new(eval)))
        })
        .clone()
}

/// Evaluates NxN pairwise Coulomb repulsion matrix on active universal GPU (CUDA or Vulkan) in FP64 or FP32.
/// When `allow_cpu_fallback=True`, falls back cleanly to exact CPU FP64 Dewar-Klopman evaluation
/// if no compatible GPU (or native Float64 support) is present.
#[pyfunction]
#[pyo3(signature = (atomic_numbers, coordinates, method = "AM1", fp32 = false, allow_cpu_fallback = false))]
pub fn compute_coulomb_matrix_gpu(
    atomic_numbers: Vec<u8>,
    coordinates: Vec<[f64; 3]>,
    method: Option<&str>,
    fp32: Option<bool>,
    allow_cpu_fallback: Option<bool>,
) -> PyResult<Vec<Vec<f64>>> {
    if atomic_numbers.is_empty() {
        return Ok(vec![]);
    }
    if atomic_numbers.len() != coordinates.len() {
        return Err(PyValueError::new_err(
            "atomic_numbers and coordinates must have same length",
        ));
    }
    let model_str = method.unwrap_or("AM1");
    let model = get_model(model_str)?;
    let batch = MolecularBatch::new_for_model(atomic_numbers, &coordinates, model.as_ref());
    let n = batch.natoms;
    let fallback_ok = allow_cpu_fallback.unwrap_or(false);
    let use_fp32 = fp32.unwrap_or(false);

    let matrix_to_py = |mat: &mopac_core::types::AlignedMatrix<f64>| -> Vec<Vec<f64>> {
        let mut res = vec![vec![0.0f64; n]; n];
        for (i, row) in res.iter_mut().enumerate().take(n) {
            for (j, val) in row.iter_mut().enumerate().take(n) {
                *val = mat.get(i, j);
            }
        }
        res
    };

    let ctx = match mopac_gpu::UniversalGpuContext::new_auto() {
        Ok(c) => Arc::new(c),
        Err(e) => {
            if fallback_ok {
                let mat = mopac_gpu::coulomb::compute_coulomb_matrix_cpu(&batch, model.as_ref());
                return Ok(matrix_to_py(&mat));
            }
            return Err(PyValueError::new_err(format!(
                "Universal GPU unavailable: {}",
                e
            )));
        }
    };

    if use_fp32 {
        let calc = mopac_gpu::UniversalCoulombCalculatorFP32::new(ctx)
            .map_err(|e| PyValueError::new_err(format!("FP32 calculator failed: {}", e)))?;
        let mat_f32 = calc
            .compute_batch(&batch, model.as_ref())
            .map_err(|e| PyValueError::new_err(format!("GPU compute failed: {}", e)))?;
        let mut res = vec![vec![0.0f64; n]; n];
        for (i, row) in res.iter_mut().enumerate().take(n) {
            for (j, val) in row.iter_mut().enumerate().take(n) {
                *val = mat_f32.get(i, j) as f64;
            }
        }
        Ok(res)
    } else {
        if !ctx.capabilities.supports_float64 {
            if fallback_ok {
                let mat = mopac_gpu::coulomb::compute_coulomb_matrix_cpu(&batch, model.as_ref());
                return Ok(matrix_to_py(&mat));
            }
            return Err(PyValueError::new_err(
                "GPU device does not support native Float64 precision (use fp32=True or allow_cpu_fallback=True)",
            ));
        }
        let calc = mopac_gpu::UniversalCoulombCalculator::new(ctx)
            .map_err(|e| PyValueError::new_err(format!("FP64 calculator failed: {}", e)))?;
        let mat = calc
            .compute_batch(&batch, model.as_ref())
            .map_err(|e| PyValueError::new_err(format!("GPU compute failed: {}", e)))?;
        Ok(matrix_to_py(&mat))
    }
}

/// Shared progress, `sys.stdout` logging, Python callback, `py.check_signals()` (Ctrl+C),
/// and timeout controller for GIL-released solver execution.
pub struct PyControlState {
    pub start: Instant,
    pub timeout_s: Option<f64>,
    pub verbose: bool,
    pub label: &'static str,
    pub check_every_iters: usize,
    pub last_signal_check: Instant,
    pub py_callback: Option<PyObject>,
    pub py_error: Option<PyErr>,
    pub timed_out: bool,
}

impl PyControlState {
    pub fn new(
        label: &'static str,
        verbose: bool,
        py_callback: Option<PyObject>,
        timeout_s: Option<f64>,
        check_every_iters: usize,
    ) -> Self {
        let now = Instant::now();
        Self {
            start: now,
            timeout_s,
            verbose,
            label,
            check_every_iters: check_every_iters.max(1),
            last_signal_check: now,
            py_callback,
            py_error: None,
            timed_out: false,
        }
    }

    pub fn on_progress(&mut self, ev: IterationProgress) -> IterationControl {
        if let Some(limit_s) = self.timeout_s
            && self.start.elapsed().as_secs_f64() > limit_s
        {
            self.timed_out = true;
            return IterationControl::Abort;
        }

        let need_gil = self.verbose
            || self.py_callback.is_some()
            || ev.iteration.is_multiple_of(self.check_every_iters)
            || self.last_signal_check.elapsed().as_millis() >= 25;

        if !need_gil {
            return IterationControl::Continue;
        }

        let mut control = IterationControl::Continue;
        Python::with_gil(|py| {
            if let Err(err) = py.check_signals() {
                self.py_error = Some(err);
                control = IterationControl::Abort;
                return;
            }
            self.last_signal_check = Instant::now();

            if self.verbose
                && let Ok(sys_mod) = py.import_bound("sys")
                && let Ok(stdout) = sys_mod.getattr("stdout")
            {
                let msg = format!(
                    "[{}] iter={:3}  E={:.6} eV  dE={:.2e}  res={:.2e}  ({:.1} ms)\n",
                    self.label,
                    ev.iteration,
                    ev.total_energy_ev,
                    ev.delta_e_ev,
                    ev.residual,
                    ev.elapsed_ms
                );
                let _ = stdout.call_method1("write", (msg,));
                let _ = stdout.call_method0("flush");
            }

            if let Some(ref cb) = self.py_callback {
                let d = PyDict::new_bound(py);
                let _ = d.set_item("stage", self.label);
                let _ = d.set_item("iteration", ev.iteration);
                let _ = d.set_item("total_energy_ev", ev.total_energy_ev);
                let _ = d.set_item("delta_e_ev", ev.delta_e_ev);
                let _ = d.set_item("residual", ev.residual);
                let _ = d.set_item("elapsed_ms", ev.elapsed_ms);
                match cb.call1(py, (d,)) {
                    Ok(ret) => {
                        if let Ok(keep_going) = ret.extract::<bool>(py)
                            && !keep_going
                        {
                            control = IterationControl::Abort;
                        }
                    }
                    Err(err) => {
                        self.py_error = Some(err);
                        control = IterationControl::Abort;
                    }
                }
            }
        });

        control
    }

    pub fn check_abort_result(&mut self) -> PyResult<()> {
        if let Some(err) = self.py_error.take() {
            return Err(err);
        }
        if self.timed_out {
            return Err(PyTimeoutError::new_err(format!(
                "{} exceeded timeout of {:.2} s",
                self.label,
                self.timeout_s.unwrap_or(0.0)
            )));
        }
        Ok(())
    }
}

/// Lock-free-fast shared abort & signal/timeout coordinator for multi-molecule batch runs.
pub struct BatchControl {
    pub start: Instant,
    pub timeout_s: Option<f64>,
    pub abort: AtomicBool,
    pub timed_out: AtomicBool,
    pub signal_state: Mutex<(Instant, Option<PyErr>)>,
}

impl BatchControl {
    pub fn new(timeout_s: Option<f64>) -> Self {
        Self {
            start: Instant::now(),
            timeout_s,
            abort: AtomicBool::new(false),
            timed_out: AtomicBool::new(false),
            signal_state: Mutex::new((Instant::now(), None)),
        }
    }

    pub fn poll(&self) -> IterationControl {
        if self.abort.load(Ordering::Relaxed) {
            return IterationControl::Abort;
        }
        if let Some(limit_s) = self.timeout_s
            && self.start.elapsed().as_secs_f64() > limit_s
        {
            self.timed_out.store(true, Ordering::Relaxed);
            self.abort.store(true, Ordering::Relaxed);
            return IterationControl::Abort;
        }
        let should_check_signals = if let Ok(mut guard) = self.signal_state.try_lock()
            && guard.0.elapsed().as_millis() >= 25
        {
            guard.0 = Instant::now();
            true
        } else {
            false
        };
        if should_check_signals {
            // Acquire the GIL strictly after releasing `signal_state` to avoid Mutex/GIL lock inversion.
            if let Some(err) = Python::with_gil(|py| py.check_signals().err()) {
                if let Ok(mut guard) = self.signal_state.lock()
                    && guard.1.is_none()
                {
                    guard.1 = Some(err);
                }
                self.abort.store(true, Ordering::Relaxed);
                return IterationControl::Abort;
            }
        }
        IterationControl::Continue
    }

    pub fn finish(&self, label: &str) -> PyResult<()> {
        if let Ok(mut guard) = self.signal_state.lock()
            && let Some(err) = guard.1.take()
        {
            return Err(err);
        }
        if self.timed_out.load(Ordering::Relaxed) {
            return Err(PyTimeoutError::new_err(format!(
                "{} exceeded timeout of {:.2} s",
                label,
                self.timeout_s.unwrap_or(0.0)
            )));
        }
        Ok(())
    }
}
