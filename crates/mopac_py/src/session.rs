//! Stateful `QuantumSession` and reusable `MopacCalculator` PyO3 classes.
//!
//! Licensed under the Apache License, Version 2.0 (the "License").

use std::path::Path;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use mopac_core::export::{export_mmcif_with_charges, export_molstar_pdb, export_mvs_session};
use mopac_core::parameters::ParameterModel;
use mopac_core::properties::{EspOptions, compute_esp_charges};
use mopac_core::scf::scf_loop::ScfResult;
use mopac_core::scf::uhf_loop::{
    UhfOptions, UhfResult, UhfWorkspace, run_uhf_scf_with_options_and_callback,
};
use mopac_core::solvation::GbsaState;
use mopac_core::threading::run_with_thread_pool;
use mopac_core::types::{IterationControl, IterationProgress, MolecularBatch, ScfWorkspace};

use crate::common::{
    PyControlState, emit_user_warning, get_model, parse_external_charges, resolve_dispersion_model,
    resolve_num_threads, validate_system_for_model,
};
use crate::exports_io::{
    render_density_cube_str, render_orbital_cube_str, resolve_orbital_spec,
    write_cubes_bundle_files, write_text_file,
};
use crate::results::{
    BondOrderPyResult, CalculationResult, DrcPyResult, EspResultPy, IrcPyResult, MeciPyResult,
    OptimizationPyResult, PbcResultPy, TransitionStatePyResult, UvVisSpectrumPy,
    VibrationalResultPy,
};
use crate::solvers::{
    ConvergedWavefunction, build_bond_order_py_result, build_solvation_params,
    calculate as solver_calculate, drc as solver_drc, finalize_calculation_result_full,
    frequencies as solver_frequencies, irc as solver_irc, meci as solver_meci,
    optimize as solver_optimize, pbc as solver_pbc, pbc_solrot as solver_pbc_solrot,
    run_converged_rhf_scf, run_meci_from_scf, solve_property_wavefunction,
    transition_state as solver_transition_state, uv_vis_spectrum as solver_uv_vis_spectrum,
};

/// Persistent configuration wrapper mimicking ASE / SciPy Calculator ergonomics.
#[pyclass]
#[derive(Clone)]
pub struct MopacCalculator {
    #[pyo3(get, set)]
    pub method: String,
    #[pyo3(get, set)]
    pub use_nddo: bool,
    #[pyo3(get, set)]
    pub cosmo_eps: Option<f64>,
    #[pyo3(get, set)]
    pub dispersion: Option<String>,
    #[pyo3(get, set)]
    pub h_bonds: bool,
    #[pyo3(get, set)]
    pub max_iter: usize,
    #[pyo3(get, set)]
    pub use_gpu: bool,
    #[pyo3(get, set)]
    pub alpb: bool,
    #[pyo3(get, set)]
    pub gb: bool,
    #[pyo3(get, set)]
    pub solvent_eps: f64,
    #[pyo3(get, set)]
    pub charge: i32,
}

#[pymethods]
impl MopacCalculator {
    #[new]
    #[pyo3(signature = (
        method = "PM6",
        use_nddo = true,
        cosmo_eps = None,
        dispersion = None,
        h_bonds = false,
        max_iter = 60,
        use_gpu = false,
        alpb = false,
        gb = false,
        solvent_eps = 78.4,
        charge = 0
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        method: &str,
        use_nddo: bool,
        cosmo_eps: Option<f64>,
        dispersion: Option<String>,
        h_bonds: bool,
        max_iter: usize,
        use_gpu: bool,
        alpb: bool,
        gb: bool,
        solvent_eps: f64,
        charge: i32,
    ) -> PyResult<Self> {
        let model = get_model(method)?;
        let _ = model;
        let _ = resolve_dispersion_model(method, dispersion.as_deref(), true)?;
        Ok(Self {
            method: method.to_string(),
            use_nddo,
            cosmo_eps,
            dispersion,
            h_bonds,
            max_iter,
            use_gpu,
            alpb,
            gb,
            solvent_eps,
            charge,
        })
    }

    #[pyo3(signature = (
        atomic_numbers,
        coordinates,
        energy_tol_ev = None,
        density_tol = None,
        level_shift_ev = None,
        damping = None,
        uhf = None,
        multiplicity = None,
        charge = None,
        compute_gradients = None,
        external_charges = None,
        verbose = None,
        callback = None,
        timeout_s = None,
        n_threads = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn calculate(
        &self,
        py: Python<'_>,
        atomic_numbers: Vec<u8>,
        coordinates: Vec<[f64; 3]>,
        energy_tol_ev: Option<f64>,
        density_tol: Option<f64>,
        level_shift_ev: Option<f64>,
        damping: Option<f64>,
        uhf: Option<bool>,
        multiplicity: Option<usize>,
        charge: Option<i32>,
        compute_gradients: Option<bool>,
        external_charges: Option<Vec<[f64; 4]>>,
        verbose: Option<bool>,
        callback: Option<PyObject>,
        timeout_s: Option<f64>,
        n_threads: Option<usize>,
    ) -> PyResult<CalculationResult> {
        solver_calculate(
            py,
            atomic_numbers,
            coordinates,
            Some(&self.method),
            self.cosmo_eps,
            self.dispersion.as_deref(),
            Some(self.h_bonds),
            Some(self.use_nddo),
            Some(self.max_iter),
            energy_tol_ev,
            density_tol,
            level_shift_ev,
            damping,
            Some(self.use_gpu),
            uhf,
            multiplicity,
            Some(charge.unwrap_or(self.charge)),
            compute_gradients,
            Some(self.alpb),
            Some(self.gb),
            Some(self.solvent_eps),
            None,
            None,
            external_charges,
            verbose,
            callback,
            timeout_s,
            n_threads,
        )
    }

    #[pyo3(signature = (
        atomic_numbers,
        coordinates,
        max_cycles = None,
        grad_rms_tol = None,
        grad_max_tol = None,
        uhf = None,
        multiplicity = None,
        charge = None,
        external_charges = None,
        verbose = None,
        callback = None,
        timeout_s = None,
        n_threads = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn optimize(
        &self,
        py: Python<'_>,
        atomic_numbers: Vec<u8>,
        coordinates: Vec<[f64; 3]>,
        max_cycles: Option<usize>,
        grad_rms_tol: Option<f64>,
        grad_max_tol: Option<f64>,
        uhf: Option<bool>,
        multiplicity: Option<usize>,
        charge: Option<i32>,
        external_charges: Option<Vec<[f64; 4]>>,
        verbose: Option<bool>,
        callback: Option<PyObject>,
        timeout_s: Option<f64>,
        n_threads: Option<usize>,
    ) -> PyResult<OptimizationPyResult> {
        solver_optimize(
            py,
            atomic_numbers,
            coordinates,
            Some(&self.method),
            max_cycles,
            grad_rms_tol,
            grad_max_tol,
            Some(self.use_nddo),
            self.cosmo_eps,
            uhf,
            multiplicity,
            Some(charge.unwrap_or(self.charge)),
            self.dispersion.as_deref(),
            Some(self.h_bonds),
            Some(self.alpb),
            Some(self.gb),
            Some(self.solvent_eps),
            None,
            None,
            external_charges,
            verbose,
            callback,
            timeout_s,
            n_threads,
        )
    }

    #[pyo3(signature = (
        atomic_numbers,
        coordinates,
        temperature_k = None,
        pressure_atm = None,
        rotational_symmetry_number = None,
        step_size_angstrom = None,
        project_external = None,
        custom_masses = None,
        charge = None,
        external_charges = None,
        verbose = None,
        callback = None,
        timeout_s = None,
        n_threads = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn frequencies(
        &self,
        py: Python<'_>,
        atomic_numbers: Vec<u8>,
        coordinates: Vec<[f64; 3]>,
        temperature_k: Option<f64>,
        pressure_atm: Option<f64>,
        rotational_symmetry_number: Option<f64>,
        step_size_angstrom: Option<f64>,
        project_external: Option<bool>,
        custom_masses: Option<Vec<f64>>,
        charge: Option<i32>,
        external_charges: Option<Vec<[f64; 4]>>,
        verbose: Option<bool>,
        callback: Option<PyObject>,
        timeout_s: Option<f64>,
        n_threads: Option<usize>,
    ) -> PyResult<VibrationalResultPy> {
        solver_frequencies(
            py,
            atomic_numbers,
            coordinates,
            Some(&self.method),
            temperature_k,
            pressure_atm,
            rotational_symmetry_number,
            step_size_angstrom,
            project_external,
            Some(self.use_nddo),
            custom_masses,
            n_threads,
            Some(charge.unwrap_or(self.charge)),
            self.cosmo_eps,
            Some(self.alpb),
            Some(self.gb),
            Some(self.solvent_eps),
            self.dispersion.as_deref(),
            Some(self.h_bonds),
            external_charges,
            verbose,
            callback,
            timeout_s,
        )
    }

    #[pyo3(signature = (
        atomic_numbers,
        coordinates,
        orbitals = None,
        include_density = true,
        padding_angstrom = 3.5,
        resolution_angstrom = 0.25,
        output_dir = None,
        use_gpu = None,
        resolution = None,
        padding = None,
        n_threads = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn generate_cubes_bundle<'py>(
        &self,
        py: Python<'py>,
        atomic_numbers: Vec<u8>,
        coordinates: Vec<[f64; 3]>,
        orbitals: Option<Vec<String>>,
        include_density: Option<bool>,
        padding_angstrom: Option<f64>,
        resolution_angstrom: Option<f64>,
        output_dir: Option<&str>,
        use_gpu: Option<bool>,
        resolution: Option<f64>,
        padding: Option<f64>,
        n_threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        crate::exports_io::generate_cubes_bundle(
            py,
            atomic_numbers,
            coordinates,
            Some(&self.method),
            orbitals,
            include_density,
            padding_angstrom,
            resolution_angstrom,
            Some(self.use_nddo),
            self.cosmo_eps,
            Some(self.charge),
            Some(use_gpu.unwrap_or(self.use_gpu)),
            output_dir,
            resolution,
            padding,
            n_threads,
        )
    }

    #[pyo3(signature = (
        atomic_numbers,
        coordinates,
        output_prefix = "molstar_output",
        orbitals = None,
        include_density = true,
        surface_opacity = 0.45,
        padding_angstrom = 3.5,
        resolution_angstrom = 0.25,
        use_esp = false,
        use_gpu = None,
        output_dir = None,
        charge = None,
        n_threads = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn export_molstar_bundle<'py>(
        &self,
        py: Python<'py>,
        atomic_numbers: Vec<u8>,
        coordinates: Vec<[f64; 3]>,
        output_prefix: Option<&str>,
        orbitals: Option<Vec<String>>,
        include_density: Option<bool>,
        surface_opacity: Option<f64>,
        padding_angstrom: Option<f64>,
        resolution_angstrom: Option<f64>,
        use_esp: Option<bool>,
        use_gpu: Option<bool>,
        output_dir: Option<&str>,
        charge: Option<i32>,
        n_threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let model = get_model(&self.method)?;
        let total_valence =
            validate_system_for_model(&atomic_numbers, &coordinates, model.as_ref(), &self.method)?;
        let chg = charge.unwrap_or(self.charge);
        let eff_threads = resolve_num_threads(n_threads);
        let (cosmo, _) = build_solvation_params(self.cosmo_eps, false, false, self.solvent_eps);
        let prefix = output_prefix.unwrap_or("molstar_output");
        let want_gpu = use_gpu.unwrap_or(self.use_gpu);
        let want_dens = include_density.unwrap_or(true);
        let pad_ang = padding_angstrom.unwrap_or(3.5);
        let res_ang = resolution_angstrom.unwrap_or(0.25);
        let net_elec = (total_valence - chg as f64).round().max(0.0) as usize;
        let n_occ = net_elec.div_ceil(2);
        let orb_list = orbitals.unwrap_or_default();

        let batch =
            MolecularBatch::new_for_model(atomic_numbers.clone(), &coordinates, model.as_ref());
        let mut orb_indices = Vec::with_capacity(orb_list.len());
        for lbl in &orb_list {
            let idx = crate::exports_io::parse_orbital_label(lbl, n_occ, batch.norbs)
                .map_err(PyValueError::new_err)?;
            orb_indices.push((lbl.clone(), idx));
        }

        struct MolstarData {
            charges: Vec<f64>,
            density_cube: Option<String>,
            orbital_cubes: Vec<(String, String)>,
            gpu_warn: Option<String>,
        }

        let data = py
            .allow_threads(|| -> Result<MolstarData, String> {
                run_with_thread_pool(eff_threads, || {
                    let wf = solve_property_wavefunction(
                        &batch,
                        model.as_ref(),
                        self.use_nddo,
                        cosmo,
                        chg,
                        self.max_iter,
                        false,
                    );
                    if !wf.has_valid_density() {
                        return Err("SCF failed to converge for Mol* bundle export".to_string());
                    }
                    let charges = if use_esp.unwrap_or(false) {
                        let esp_opts = EspOptions {
                            shell_multipliers: vec![1.4, 1.6, 1.8, 2.0],
                            points_per_shell: 64,
                            net_charge: chg as f64,
                            n_threads: eff_threads,
                        };
                        compute_esp_charges(&batch, model.as_ref(), wf.density(), &esp_opts)?
                            .charges
                    } else {
                        wf.net_charges(&batch, model.as_ref())
                    };
                    let mut first_warn = None;
                    let density_cube = if want_dens {
                        let (d_str, w_d) = render_density_cube_str(
                            &batch,
                            model.as_ref(),
                            wf.density(),
                            pad_ang,
                            res_ang,
                            want_gpu,
                            eff_threads,
                        );
                        if w_d.is_some() {
                            first_warn = w_d;
                        }
                        Some(d_str)
                    } else {
                        None
                    };
                    let mut orbital_cubes = Vec::with_capacity(orb_indices.len());
                    for (lbl, idx) in &orb_indices {
                        let (c_str, w_o) = render_orbital_cube_str(
                            &batch,
                            model.as_ref(),
                            wf.eigenvectors(),
                            wf.eigenvalues(),
                            *idx,
                            pad_ang,
                            res_ang,
                            want_gpu && first_warn.is_none(),
                            eff_threads,
                        )?;
                        if first_warn.is_none() {
                            first_warn = w_o;
                        }
                        orbital_cubes.push((lbl.clone(), c_str));
                    }
                    Ok(MolstarData {
                        charges,
                        density_cube,
                        orbital_cubes,
                        gpu_warn: first_warn,
                    })
                })
            })
            .map_err(PyValueError::new_err)?;

        if let Some(msg) = data.gpu_warn {
            emit_user_warning(py, &msg);
        }

        let pdb_name = format!("{}_molstar.pdb", prefix);
        let cif_name = format!("{}.cif", prefix);
        let mvs_name = format!("{}_session.mvs.json", prefix);

        let pdb_text = export_molstar_pdb(&atomic_numbers, &coordinates, &data.charges, None)
            .map_err(PyValueError::new_err)?;
        let cif_text =
            export_mmcif_with_charges(&atomic_numbers, &coordinates, &data.charges, Some("MOL"))
                .map_err(PyValueError::new_err)?;
        let mvs_text = export_mvs_session(&cif_name, "cif", surface_opacity.unwrap_or(0.45))
            .map_err(PyValueError::new_err)?;

        if let Some(dir_str) = output_dir {
            let dir_path = Path::new(dir_str);
            std::fs::create_dir_all(dir_path).map_err(|e| {
                PyValueError::new_err(format!("Failed creating '{}': {}", dir_str, e))
            })?;
            write_text_file(&dir_path.join(&pdb_name).to_string_lossy(), &pdb_text)
                .map_err(PyValueError::new_err)?;
            write_text_file(&dir_path.join(&cif_name).to_string_lossy(), &cif_text)
                .map_err(PyValueError::new_err)?;
            write_text_file(&dir_path.join(&mvs_name).to_string_lossy(), &mvs_text)
                .map_err(PyValueError::new_err)?;
            if let Some(ref d_cube) = data.density_cube {
                write_text_file(&dir_path.join("density.cube").to_string_lossy(), d_cube)
                    .map_err(PyValueError::new_err)?;
            }
            for (lbl, c_cube) in &data.orbital_cubes {
                let safe_lbl: String = lbl
                    .chars()
                    .map(|c| {
                        if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '+' {
                            c
                        } else {
                            '_'
                        }
                    })
                    .collect();
                write_text_file(
                    &dir_path
                        .join(format!("{}.cube", safe_lbl))
                        .to_string_lossy(),
                    c_cube,
                )
                .map_err(PyValueError::new_err)?;
            }
        }

        let d = PyDict::new_bound(py);
        d.set_item(&pdb_name, pdb_text)?;
        d.set_item(&cif_name, cif_text)?;
        d.set_item(&mvs_name, mvs_text)?;
        if let Some(d_cube) = data.density_cube {
            d.set_item("density", d_cube)?;
        }
        for (lbl, c_cube) in data.orbital_cubes {
            d.set_item(lbl, c_cube)?;
        }
        d.set_item("charges", data.charges)?;
        Ok(d)
    }

    #[pyo3(signature = (
        atomic_numbers,
        coordinates,
        padding_angstrom = 3.5,
        resolution_angstrom = 0.25,
        output_path = None,
        use_gpu = None,
        resolution = None,
        padding = None,
        n_threads = None
    ))]
    pub fn generate_density_cube(
        &self,
        py: Python<'_>,
        atomic_numbers: Vec<u8>,
        coordinates: Vec<[f64; 3]>,
        padding_angstrom: Option<f64>,
        resolution_angstrom: Option<f64>,
        output_path: Option<&str>,
        use_gpu: Option<bool>,
        resolution: Option<f64>,
        padding: Option<f64>,
        n_threads: Option<usize>,
    ) -> PyResult<String> {
        crate::exports_io::generate_density_cube(
            py,
            atomic_numbers,
            coordinates,
            Some(&self.method),
            padding_angstrom,
            resolution_angstrom,
            output_path,
            Some(self.use_nddo),
            self.cosmo_eps,
            Some(self.charge),
            Some(use_gpu.unwrap_or(self.use_gpu)),
            n_threads,
            padding,
            resolution,
        )
    }

    #[pyo3(signature = (
        atomic_numbers,
        coordinates,
        orbital = None,
        padding_angstrom = 3.5,
        resolution_angstrom = 0.25,
        output_path = None,
        use_gpu = None,
        resolution = None,
        padding = None,
        n_threads = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn generate_orbital_cube(
        &self,
        py: Python<'_>,
        atomic_numbers: Vec<u8>,
        coordinates: Vec<[f64; 3]>,
        orbital: Option<PyObject>,
        padding_angstrom: Option<f64>,
        resolution_angstrom: Option<f64>,
        output_path: Option<&str>,
        use_gpu: Option<bool>,
        resolution: Option<f64>,
        padding: Option<f64>,
        n_threads: Option<usize>,
    ) -> PyResult<String> {
        crate::exports_io::generate_orbital_cube(
            py,
            atomic_numbers,
            coordinates,
            orbital,
            Some(&self.method),
            padding_angstrom,
            resolution_angstrom,
            output_path,
            Some(self.use_nddo),
            self.cosmo_eps,
            Some(self.charge),
            Some(use_gpu.unwrap_or(self.use_gpu)),
            n_threads,
            padding,
            resolution,
        )
    }

    #[pyo3(signature = (
        atomic_numbers,
        coordinates,
        max_cycles = None,
        grad_rms_tol = None,
        grad_max_tol = None,
        trust_radius = None,
        target_mode = None,
        n_threads = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn transition_state(
        &self,
        py: Python<'_>,
        atomic_numbers: Vec<u8>,
        coordinates: Vec<[f64; 3]>,
        max_cycles: Option<usize>,
        grad_rms_tol: Option<f64>,
        grad_max_tol: Option<f64>,
        trust_radius: Option<f64>,
        target_mode: Option<usize>,
        n_threads: Option<usize>,
    ) -> PyResult<TransitionStatePyResult> {
        solver_transition_state(
            py,
            atomic_numbers,
            coordinates,
            Some(&self.method),
            max_cycles,
            grad_rms_tol,
            grad_max_tol,
            trust_radius,
            target_mode,
            Some(self.use_nddo),
            n_threads,
        )
    }

    #[pyo3(signature = (
        atomic_numbers,
        coordinates,
        step_size = None,
        max_points = None,
        direction = None,
        n_threads = None
    ))]
    pub fn irc(
        &self,
        py: Python<'_>,
        atomic_numbers: Vec<u8>,
        coordinates: Vec<[f64; 3]>,
        step_size: Option<f64>,
        max_points: Option<usize>,
        direction: Option<&str>,
        n_threads: Option<usize>,
    ) -> PyResult<IrcPyResult> {
        solver_irc(
            py,
            atomic_numbers,
            coordinates,
            Some(&self.method),
            step_size,
            max_points,
            direction,
            Some(self.use_nddo),
            n_threads,
        )
    }

    #[pyo3(signature = (
        atomic_numbers,
        coordinates,
        time_step_fs = None,
        total_steps = None,
        ensemble = None,
        temperature_k = None,
        berendsen_tau_fs = None,
        recording_interval = None,
        n_threads = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn drc(
        &self,
        py: Python<'_>,
        atomic_numbers: Vec<u8>,
        coordinates: Vec<[f64; 3]>,
        time_step_fs: Option<f64>,
        total_steps: Option<usize>,
        ensemble: Option<&str>,
        temperature_k: Option<f64>,
        berendsen_tau_fs: Option<f64>,
        recording_interval: Option<usize>,
        n_threads: Option<usize>,
    ) -> PyResult<DrcPyResult> {
        solver_drc(
            py,
            atomic_numbers,
            coordinates,
            Some(&self.method),
            time_step_fs,
            total_steps,
            ensemble,
            temperature_k,
            berendsen_tau_fs,
            recording_interval,
            Some(self.use_nddo),
            n_threads,
        )
    }

    #[pyo3(signature = (
        atomic_numbers,
        coordinates,
        active_orbitals = None,
        target_root = None,
        charge = None,
        n_threads = None
    ))]
    pub fn meci(
        &self,
        py: Python<'_>,
        atomic_numbers: Vec<u8>,
        coordinates: Vec<[f64; 3]>,
        active_orbitals: Option<usize>,
        target_root: Option<usize>,
        charge: Option<i32>,
        n_threads: Option<usize>,
    ) -> PyResult<MeciPyResult> {
        solver_meci(
            py,
            atomic_numbers,
            coordinates,
            Some(&self.method),
            active_orbitals,
            target_root,
            Some(self.use_nddo),
            Some(charge.unwrap_or(self.charge)),
            self.cosmo_eps,
            n_threads,
        )
    }

    #[pyo3(signature = (
        atomic_numbers,
        coordinates,
        active_orbitals = None,
        min_wavelength_nm = None,
        max_wavelength_nm = None,
        step_nm = None,
        fwhm_nm = None,
        charge = None,
        n_threads = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn uv_vis_spectrum(
        &self,
        py: Python<'_>,
        atomic_numbers: Vec<u8>,
        coordinates: Vec<[f64; 3]>,
        active_orbitals: Option<usize>,
        min_wavelength_nm: Option<f64>,
        max_wavelength_nm: Option<f64>,
        step_nm: Option<f64>,
        fwhm_nm: Option<f64>,
        charge: Option<i32>,
        n_threads: Option<usize>,
    ) -> PyResult<UvVisSpectrumPy> {
        solver_uv_vis_spectrum(
            py,
            atomic_numbers,
            coordinates,
            Some(&self.method),
            active_orbitals,
            min_wavelength_nm,
            max_wavelength_nm,
            step_nm,
            fwhm_nm,
            Some(self.use_nddo),
            Some(charge.unwrap_or(self.charge)),
            self.cosmo_eps,
            n_threads,
        )
    }

    #[pyo3(signature = (
        atomic_numbers,
        coordinates,
        translation_vectors,
        mers = None,
        k_grid = None,
        band_points = None,
        engine = None,
        n_threads = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn pbc(
        &self,
        py: Python<'_>,
        atomic_numbers: Vec<u8>,
        coordinates: Vec<[f64; 3]>,
        translation_vectors: Vec<[f64; 3]>,
        mers: Option<[usize; 3]>,
        k_grid: Option<[usize; 3]>,
        band_points: Option<usize>,
        engine: Option<&str>,
        n_threads: Option<usize>,
    ) -> PyResult<PbcResultPy> {
        solver_pbc(
            py,
            atomic_numbers,
            coordinates,
            translation_vectors,
            Some(&self.method),
            mers,
            k_grid,
            Some(self.use_nddo),
            Some(self.max_iter),
            band_points,
            engine,
            n_threads,
        )
    }

    #[pyo3(signature = (
        atomic_numbers,
        coordinates,
        translation_vectors,
        energy_tol = None,
        density_tol = None,
        n_threads = None
    ))]
    pub fn pbc_solrot(
        &self,
        py: Python<'_>,
        atomic_numbers: Vec<u8>,
        coordinates: Vec<[f64; 3]>,
        translation_vectors: Vec<[f64; 3]>,
        energy_tol: Option<f64>,
        density_tol: Option<f64>,
        n_threads: Option<usize>,
    ) -> PyResult<PbcResultPy> {
        solver_pbc_solrot(
            py,
            atomic_numbers,
            coordinates,
            translation_vectors,
            Some(&self.method),
            Some(self.max_iter),
            energy_tol,
            density_tol,
            n_threads,
        )
    }
}

/// Persistent single-SCF quantum chemistry session caching converged wavefunctions across
/// energy, gradient, ESP, bond-order, cube, and MECI evaluations.
#[pyclass]
pub struct QuantumSession {
    #[pyo3(get)]
    pub method: String,
    #[pyo3(get)]
    pub cosmo_eps: Option<f64>,
    #[pyo3(get)]
    pub alpb: bool,
    #[pyo3(get)]
    pub gb: bool,
    #[pyo3(get)]
    pub solvent_eps: f64,
    #[pyo3(get)]
    pub dispersion: Option<String>,
    #[pyo3(get)]
    pub h_bonds: bool,
    #[pyo3(get)]
    pub use_nddo: bool,
    #[pyo3(get)]
    pub charge: i32,
    #[pyo3(get)]
    pub atomic_numbers: Vec<u8>,
    #[pyo3(get)]
    pub coordinates: Vec<[f64; 3]>,
    #[pyo3(get)]
    pub num_orbitals: usize,
    #[pyo3(get)]
    pub is_uhf: bool,
    #[pyo3(get)]
    pub converged: bool,
    #[pyo3(get)]
    pub scf_iterations: usize,
    #[pyo3(get)]
    pub total_energy_ev: f64,
    #[pyo3(get)]
    pub electronic_energy_ev: f64,
    #[pyo3(get)]
    pub nuclear_repulsion_ev: f64,
    #[pyo3(get)]
    pub homo_energy_ev: f64,
    #[pyo3(get)]
    pub lumo_energy_ev: f64,
    #[pyo3(get)]
    pub homo_lumo_gap_ev: f64,
    #[pyo3(get)]
    pub gpu_used: bool,
    #[pyo3(get)]
    pub gpu_fallback_reason: Option<String>,

    batch: MolecularBatch,
    rhf_ws: Option<ScfWorkspace>,
    rhf_res: Option<ScfResult>,
    uhf_ws: Option<UhfWorkspace>,
    uhf_res: Option<UhfResult>,
    gbsa_state: Option<GbsaState>,
    external_charges_raw: Option<Vec<[f64; 4]>>,
    n_occ: usize,
    n_threads: Option<usize>,
}

enum SessionBuildOutput {
    Rhf {
        batch: MolecularBatch,
        ws: Box<ScfWorkspace>,
        res: ScfResult,
        gbsa_state: Option<Box<GbsaState>>,
        n_occ: usize,
        gpu_used: bool,
        gpu_fallback_reason: Option<String>,
        homo: f64,
        lumo: f64,
        aborted: bool,
    },
    Uhf {
        batch: MolecularBatch,
        ws: Box<UhfWorkspace>,
        res: UhfResult,
        n_occ: usize,
        gpu_fallback_reason: Option<String>,
        homo: f64,
        lumo: f64,
        aborted: bool,
    },
}

impl QuantumSession {
    fn model(&self) -> PyResult<Box<dyn ParameterModel>> {
        get_model(&self.method)
    }

    fn density_matrix(&self) -> PyResult<&mopac_core::types::AlignedMatrix<f64>> {
        if let Some(ref ws) = self.rhf_ws {
            Ok(&ws.density)
        } else if let Some(ref ws) = self.uhf_ws {
            Ok(&ws.density_tot)
        } else {
            Err(PyValueError::new_err(
                "QuantumSession has no converged density matrix",
            ))
        }
    }

    fn eigenvectors_and_eigenvalues(
        &self,
    ) -> PyResult<(&mopac_core::types::AlignedMatrix<f64>, &[f64])> {
        if let Some(ref ws) = self.rhf_ws {
            Ok((&ws.eigenvectors, &ws.eigenvalues))
        } else if let Some(ref ws) = self.uhf_ws {
            Ok((&ws.eigenvectors_a, &ws.eigenvalues_a))
        } else {
            Err(PyValueError::new_err("QuantumSession has no eigenvectors"))
        }
    }
}

#[pymethods]
impl QuantumSession {
    #[new]
    #[pyo3(signature = (
        atomic_numbers,
        coordinates,
        method = "PM6",
        cosmo_eps = None,
        use_nddo = true,
        max_iter = 60,
        energy_tol_ev = 1e-7,
        density_tol = 1e-6,
        level_shift_ev = 0.0,
        damping = 0.5,
        use_gpu = false,
        uhf = None,
        multiplicity = None,
        charge = None,
        dispersion = None,
        h_bonds = false,
        alpb = false,
        gb = false,
        solvent_eps = 78.4,
        external_charges = None,
        verbose = false,
        callback = None,
        timeout_s = None,
        n_threads = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        py: Python<'_>,
        atomic_numbers: Vec<u8>,
        coordinates: Vec<[f64; 3]>,
        method: &str,
        cosmo_eps: Option<f64>,
        use_nddo: bool,
        max_iter: usize,
        energy_tol_ev: f64,
        density_tol: f64,
        level_shift_ev: f64,
        damping: f64,
        use_gpu: bool,
        uhf: Option<bool>,
        multiplicity: Option<usize>,
        charge: Option<i32>,
        dispersion: Option<String>,
        h_bonds: bool,
        alpb: bool,
        gb: bool,
        solvent_eps: f64,
        external_charges: Option<Vec<[f64; 4]>>,
        verbose: bool,
        callback: Option<PyObject>,
        timeout_s: Option<f64>,
        n_threads: Option<usize>,
    ) -> PyResult<Self> {
        let model = get_model(method)?;
        let total_valence =
            validate_system_for_model(&atomic_numbers, &coordinates, model.as_ref(), method)?;
        let _ = resolve_dispersion_model(method, dispersion.as_deref(), true)?;

        let chg = charge.unwrap_or(0);
        let nelec_signed = total_valence.round() as i64 - chg as i64;
        if nelec_signed <= 0 {
            return Err(PyValueError::new_err(format!(
                "System has non-positive valence electron count ({}) with charge {}",
                nelec_signed, chg
            )));
        }
        let is_open_shell = (nelec_signed % 2) != 0;
        let run_as_uhf = uhf.unwrap_or(false) || is_open_shell;
        if run_as_uhf && (alpb || gb) {
            return Err(PyValueError::new_err(
                "ALPB/GB solvation currently requires closed-shell RHF",
            ));
        }

        let (cosmo, gbsa) = build_solvation_params(cosmo_eps, alpb, gb, solvent_eps);
        let ext_charges = parse_external_charges(external_charges.clone());
        let eff_threads = resolve_num_threads(n_threads);
        let mut ctrl = PyControlState::new("QuantumSession", verbose, callback, timeout_s, 1);

        let build_res = py.allow_threads(|| -> Result<SessionBuildOutput, String> {
            run_with_thread_pool(eff_threads, || {
                let batch = MolecularBatch::new_for_model(
                    atomic_numbers.clone(),
                    &coordinates,
                    model.as_ref(),
                );
                let mut cb = |ev: IterationProgress| -> IterationControl { ctrl.on_progress(ev) };

                if run_as_uhf {
                    let mult = multiplicity.unwrap_or(if is_open_shell { 2 } else { 1 });
                    let mut uhf_ws = UhfWorkspace::new(batch.norbs);
                    let opts = UhfOptions {
                        multiplicity: mult,
                        charge: chg,
                        max_iter,
                        energy_tol_ev,
                        density_tol,
                        damping,
                        use_nddo,
                        cosmo,
                        ..Default::default()
                    };
                    let (res, aborted) = run_uhf_scf_with_options_and_callback(
                        &batch,
                        model.as_ref(),
                        &mut uhf_ws,
                        &opts,
                        ext_charges.as_deref(),
                        Some(&mut cb),
                    );
                    let n_alpha = ((nelec_signed as usize) + (mult - 1)) / 2;
                    let homo = if n_alpha > 0 && n_alpha <= batch.norbs {
                        uhf_ws.eigenvalues_a[n_alpha - 1]
                    } else {
                        0.0
                    };
                    let lumo = if n_alpha < batch.norbs {
                        uhf_ws.eigenvalues_a[n_alpha]
                    } else {
                        0.0
                    };
                    let fallback = if use_gpu {
                        Some(
                            "GPU Coulomb acceleration is not enabled for open-shell UHF; running on CPU SIMD backend."
                                .to_string(),
                        )
                    } else {
                        None
                    };
                    Ok(SessionBuildOutput::Uhf {
                        batch,
                        ws: Box::new(uhf_ws),
                        res,
                        n_occ: n_alpha,
                        gpu_fallback_reason: fallback,
                        homo,
                        lumo,
                        aborted,
                    })
                } else {
                    let n_occ = (nelec_signed as usize) / 2;
                    let (ws, res, gbsa_state, gpu_used, gpu_fallback_reason, aborted) =
                        run_converged_rhf_scf(
                            &batch,
                            model.as_ref(),
                            use_nddo,
                            cosmo,
                            gbsa,
                            ext_charges,
                            chg,
                            max_iter,
                            energy_tol_ev,
                            density_tol,
                            level_shift_ev,
                            damping,
                            use_gpu,
                            None,
                            None,
                            Some(&mut cb),
                        );
                    let homo = if n_occ > 0 && n_occ <= batch.norbs {
                        ws.eigenvalues[n_occ - 1]
                    } else {
                        0.0
                    };
                    let lumo = if n_occ < batch.norbs {
                        ws.eigenvalues[n_occ]
                    } else {
                        0.0
                    };
                    Ok(SessionBuildOutput::Rhf {
                        batch,
                        ws: Box::new(ws),
                        res,
                        gbsa_state: gbsa_state.map(Box::new),
                        n_occ,
                        gpu_used,
                        gpu_fallback_reason,
                        homo,
                        lumo,
                        aborted,
                    })
                }
            })
        });

        ctrl.check_abort_result()?;
        let out = build_res.map_err(PyValueError::new_err)?;

        match out {
            SessionBuildOutput::Rhf {
                batch,
                ws,
                res,
                gbsa_state,
                n_occ,
                gpu_used,
                gpu_fallback_reason,
                homo,
                lumo,
                aborted,
            } => {
                if aborted {
                    return Err(PyValueError::new_err(
                        "QuantumSession SCF aborted by callback",
                    ));
                }
                if let Some(ref reason) = gpu_fallback_reason {
                    emit_user_warning(py, reason);
                }
                Ok(Self {
                    method: method.to_string(),
                    cosmo_eps,
                    alpb,
                    gb,
                    solvent_eps,
                    dispersion,
                    h_bonds,
                    use_nddo,
                    charge: chg,
                    atomic_numbers,
                    coordinates,
                    num_orbitals: batch.norbs,
                    is_uhf: false,
                    converged: res.converged,
                    scf_iterations: res.iterations,
                    total_energy_ev: res.total_energy_ev,
                    electronic_energy_ev: res.electronic_energy_ev,
                    nuclear_repulsion_ev: res.nuclear_repulsion_ev,
                    homo_energy_ev: homo,
                    lumo_energy_ev: lumo,
                    homo_lumo_gap_ev: lumo - homo,
                    gpu_used,
                    gpu_fallback_reason,
                    batch,
                    rhf_ws: Some(*ws),
                    rhf_res: Some(res),
                    uhf_ws: None,
                    uhf_res: None,
                    gbsa_state: gbsa_state.map(|b| *b),
                    external_charges_raw: external_charges,
                    n_occ,
                    n_threads: eff_threads,
                })
            }
            SessionBuildOutput::Uhf {
                batch,
                ws,
                res,
                n_occ,
                gpu_fallback_reason,
                homo,
                lumo,
                aborted,
            } => {
                if aborted {
                    return Err(PyValueError::new_err(
                        "QuantumSession UHF SCF aborted by callback",
                    ));
                }
                if let Some(ref reason) = gpu_fallback_reason {
                    emit_user_warning(py, reason);
                }
                Ok(Self {
                    method: method.to_string(),
                    cosmo_eps,
                    alpb,
                    gb,
                    solvent_eps,
                    dispersion,
                    h_bonds,
                    use_nddo,
                    charge: chg,
                    atomic_numbers,
                    coordinates,
                    num_orbitals: batch.norbs,
                    is_uhf: true,
                    converged: res.converged,
                    scf_iterations: res.iterations,
                    total_energy_ev: res.total_energy_ev,
                    electronic_energy_ev: res.electronic_energy_ev,
                    nuclear_repulsion_ev: res.nuclear_repulsion_ev,
                    homo_energy_ev: homo,
                    lumo_energy_ev: lumo,
                    homo_lumo_gap_ev: lumo - homo,
                    gpu_used: false,
                    gpu_fallback_reason,
                    batch,
                    rhf_ws: None,
                    rhf_res: None,
                    uhf_ws: Some(*ws),
                    uhf_res: Some(res),
                    gbsa_state: None,
                    external_charges_raw: external_charges,
                    n_occ,
                    n_threads: eff_threads,
                })
            }
        }
    }

    /// Extract single-point energies, dipoles, Mulliken charges, and optional analytical gradients from the cached SCF.
    #[pyo3(signature = (compute_gradients = true))]
    pub fn calculate(
        &self,
        py: Python<'_>,
        compute_gradients: Option<bool>,
    ) -> PyResult<CalculationResult> {
        let model = self.model()?;
        let ext = parse_external_charges(self.external_charges_raw.clone());
        let grad = compute_gradients.unwrap_or(true);
        let eff_threads = self.n_threads;

        py.allow_threads(|| {
            run_with_thread_pool(eff_threads, || {
                let mut batch = self.batch.clone();
                let wfn = match (&self.rhf_ws, &self.rhf_res, &self.uhf_ws, &self.uhf_res) {
                    (Some(ws), Some(res), _, _) => ConvergedWavefunction::Rhf { ws, res },
                    (_, _, Some(ws), Some(res)) => ConvergedWavefunction::Uhf { ws, res },
                    _ => return Err("QuantumSession holds no converged wavefunction".to_string()),
                };
                finalize_calculation_result_full(
                    &mut batch,
                    model.as_ref(),
                    &self.method,
                    wfn,
                    self.dispersion.as_deref(),
                    self.h_bonds,
                    self.use_nddo,
                    self.charge,
                    grad,
                    None,
                    self.gbsa_state.as_ref(),
                    ext.as_deref(),
                    self.gpu_used,
                    self.gpu_fallback_reason.clone(),
                )
            })
        })
        .map_err(PyValueError::new_err)
    }

    /// Compute Merz-Singh-Kollman ESP charges directly from the cached SCF density matrix.
    #[pyo3(signature = (points_per_shell = None, net_charge = None, n_threads = None))]
    pub fn esp_charges(
        &self,
        py: Python<'_>,
        points_per_shell: Option<usize>,
        net_charge: Option<f64>,
        n_threads: Option<usize>,
    ) -> PyResult<EspResultPy> {
        let model = self.model()?;
        let density = self.density_matrix()?;
        let eff_threads = n_threads.or(self.n_threads);
        let opts = EspOptions {
            shell_multipliers: vec![1.4, 1.6, 1.8, 2.0],
            points_per_shell: points_per_shell.unwrap_or(64),
            net_charge: net_charge.unwrap_or(self.charge as f64),
            n_threads: eff_threads,
        };
        let res = py
            .allow_threads(|| {
                run_with_thread_pool(eff_threads, || {
                    compute_esp_charges(&self.batch, model.as_ref(), density, &opts)
                })
            })
            .map_err(PyValueError::new_err)?;

        Ok(EspResultPy {
            charges: res.charges,
            dipole_debye: res.dipole_debye,
            dipole_magnitude_debye: res.dipole_magnitude_debye,
            rms_error_ev: res.rms_error_ev,
            num_grid_points: res.num_grid_points,
        })
    }

    /// Compute Armstrong-Perkins-Stewart / Mayer bond orders directly from the cached SCF density matrix.
    pub fn bond_orders(&self, py: Python<'_>) -> PyResult<BondOrderPyResult> {
        let density = self.density_matrix()?;
        let eff_threads = self.n_threads;
        Ok(py.allow_threads(|| {
            run_with_thread_pool(eff_threads, || {
                build_bond_order_py_result(&self.batch, density)
            })
        }))
    }

    /// Render total electron density Gaussian `.cube` directly from the cached SCF density matrix.
    #[pyo3(signature = (output_path = None, padding_angstrom = None, resolution_angstrom = None, resolution = None, padding = None, use_gpu = None, n_threads = None))]
    pub fn generate_density_cube(
        &self,
        py: Python<'_>,
        output_path: Option<&str>,
        padding_angstrom: Option<f64>,
        resolution_angstrom: Option<f64>,
        resolution: Option<f64>,
        padding: Option<f64>,
        use_gpu: Option<bool>,
        n_threads: Option<usize>,
    ) -> PyResult<String> {
        let model = self.model()?;
        let density = self.density_matrix()?;
        let eff_threads = n_threads.or(self.n_threads);
        let pad = padding.or(padding_angstrom).unwrap_or(3.5);
        let res_ang = resolution.or(resolution_angstrom).unwrap_or(0.25);
        let want_gpu = use_gpu.unwrap_or(false);

        let (cube_str, fallback) = py.allow_threads(|| {
            run_with_thread_pool(eff_threads, || {
                render_density_cube_str(
                    &self.batch,
                    model.as_ref(),
                    density,
                    pad,
                    res_ang,
                    want_gpu,
                    eff_threads,
                )
            })
        });
        if let Some(msg) = fallback {
            emit_user_warning(py, &msg);
        }
        if let Some(path) = output_path {
            write_text_file(path, &cube_str).map_err(PyValueError::new_err)?;
        }
        Ok(cube_str)
    }

    /// Render a Molecular Orbital Gaussian `.cube` directly from cached eigenvectors/eigenvalues.
    #[pyo3(signature = (orbital = None, output_path = None, padding_angstrom = None, resolution_angstrom = None, resolution = None, padding = None, use_gpu = None, n_threads = None))]
    pub fn generate_orbital_cube(
        &self,
        py: Python<'_>,
        orbital: Option<PyObject>,
        output_path: Option<&str>,
        padding_angstrom: Option<f64>,
        resolution_angstrom: Option<f64>,
        resolution: Option<f64>,
        padding: Option<f64>,
        use_gpu: Option<bool>,
        n_threads: Option<usize>,
    ) -> PyResult<String> {
        let model = self.model()?;
        let (eigvecs, eigvals) = self.eigenvectors_and_eigenvalues()?;
        let idx = match orbital {
            Some(spec) => resolve_orbital_spec(spec.bind(py), self.n_occ, self.batch.norbs)?,
            None => self
                .n_occ
                .checked_sub(1)
                .ok_or_else(|| PyValueError::new_err("System has no occupied orbitals"))?,
        };
        let eff_threads = n_threads.or(self.n_threads);
        let pad = padding.or(padding_angstrom).unwrap_or(3.5);
        let res_ang = resolution.or(resolution_angstrom).unwrap_or(0.25);
        let want_gpu = use_gpu.unwrap_or(false);

        let (cube_str, fallback) = py
            .allow_threads(|| {
                run_with_thread_pool(eff_threads, || {
                    render_orbital_cube_str(
                        &self.batch,
                        model.as_ref(),
                        eigvecs,
                        eigvals,
                        idx,
                        pad,
                        res_ang,
                        want_gpu,
                        eff_threads,
                    )
                })
            })
            .map_err(PyValueError::new_err)?;
        if let Some(msg) = fallback {
            emit_user_warning(py, &msg);
        }
        if let Some(path) = output_path {
            write_text_file(path, &cube_str).map_err(PyValueError::new_err)?;
        }
        Ok(cube_str)
    }

    /// Generate a Gaussian `.cube` bundle (density + orbitals) from the cached SCF wavefunction.
    #[pyo3(signature = (orbitals = None, include_density = true, padding_angstrom = None, resolution_angstrom = None, output_dir = None, resolution = None, padding = None, use_gpu = None, n_threads = None))]
    pub fn generate_cubes_bundle<'py>(
        &self,
        py: Python<'py>,
        orbitals: Option<Vec<String>>,
        include_density: Option<bool>,
        padding_angstrom: Option<f64>,
        resolution_angstrom: Option<f64>,
        output_dir: Option<&str>,
        resolution: Option<f64>,
        padding: Option<f64>,
        use_gpu: Option<bool>,
        n_threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let model = self.model()?;
        let density = self.density_matrix()?;
        let (eigvecs, eigvals) = self.eigenvectors_and_eigenvalues()?;
        write_cubes_bundle_files(
            py,
            &self.batch,
            model.as_ref(),
            density,
            eigvecs,
            eigvals,
            self.n_occ,
            output_dir,
            resolution.or(resolution_angstrom).unwrap_or(0.25),
            padding.or(padding_angstrom).unwrap_or(3.5),
            orbitals,
            include_density.unwrap_or(true),
            use_gpu.unwrap_or(false),
            n_threads.or(self.n_threads),
        )
    }

    /// Run MECI excited-state configuration interaction directly on top of the cached RHF wavefunction.
    #[pyo3(signature = (active_orbitals = None, target_root = None))]
    pub fn meci(
        &self,
        py: Python<'_>,
        active_orbitals: Option<usize>,
        target_root: Option<usize>,
    ) -> PyResult<MeciPyResult> {
        let (Some(ws), Some(res)) = (&self.rhf_ws, &self.rhf_res) else {
            return Err(PyValueError::new_err(
                "MECI excited-state solver requires a closed-shell RHF QuantumSession",
            ));
        };
        let model = self.model()?;
        let eff_threads = self.n_threads;
        py.allow_threads(|| {
            run_with_thread_pool(eff_threads, || {
                let mut batch = self.batch.clone();
                run_meci_from_scf(
                    &mut batch,
                    model.as_ref(),
                    ws,
                    res,
                    self.n_occ,
                    active_orbitals,
                    target_root,
                    self.use_nddo,
                )
            })
        })
        .map_err(PyValueError::new_err)
    }

    fn __repr__(&self) -> String {
        format!(
            "<QuantumSession method='{}' natoms={} norbs={} E={:.6} eV converged={}>",
            self.method,
            self.atomic_numbers.len(),
            self.num_orbitals,
            self.total_energy_ev,
            self.converged
        )
    }
}
