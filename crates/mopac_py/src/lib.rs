//! PyO3 Python Bindings for MOPAC_RS Quantum Chemistry Engine.
//!
//! Licensed under the Apache License, Version 2.0 (the "License").
//! Exposes single-point SCF energy, heat of formation, electric dipole moment,
//! Mulliken partial charges, analytical Cartesian gradients, and geometry optimization
//! directly to Python for seamless integration with PyTorch, RDKit, and ASE.

#![allow(clippy::useless_conversion)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::manual_is_multiple_of)]
#![allow(unsafe_op_in_unsafe_fn)]

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use mopac_core::ci::meci::{CiActiveSpace, MeciOptions, MeciWorkspace, run_meci};
use mopac_core::ci::spectrum::{
    compute_transition_dipoles_and_oscillator_strengths, simulate_uv_vis_spectrum,
};
use mopac_core::constants::codata2018::EV_TO_KCAL_MOL;
use mopac_core::corrections::dispersion::{
    DispersionModel, compute_dispersion_energy, compute_dispersion_energy_and_gradients,
};
use mopac_core::corrections::h_bonds4::{
    H4Parameters, compute_h4_energy, compute_hh_repulsion_energy_and_gradients,
};
use mopac_core::gradients::nuclear_gradients::{
    GradientWorkspace, compute_cartesian_gradients_uhf, compute_cartesian_gradients_with_options,
};
use mopac_core::mozyme::{MozymeOptions, run_mozyme_scf};
use mopac_core::opt::eigenvector_following::{
    EigenvectorFollowingWorkspace, TransitionStateOptions, optimize_transition_state,
};
use mopac_core::opt::hessian_update::HessianUpdateScheme;
use mopac_core::opt::lbfgs::{OptimizationOptions, optimize_geometry_lbfgs};
use mopac_core::parameters::{
    Am1Model, MndoModel, ParameterModel, Pm3Model, Pm6Model, Pm7Model, Rm1Model,
};
use mopac_core::pbc::{PbcOptions, PbcWorkspace, UnitCell, run_pbc_scf};
use mopac_core::properties::{
    EspOptions, PolarizabilityOptions, compute_c_triple_bond_c_correction, compute_dipole_moment,
    compute_esp_charges, compute_heat_of_formation, compute_mulliken_population,
    compute_nsp2_correction, compute_polarizability,
};
use mopac_core::reactions::{
    DrcEnsemble, DrcOptions, DrcWorkspace, InitialVelocities, IrcDirection, IrcOptions,
    IrcWorkspace, SaddleOptions, run_dynamic_reaction_coordinate, saddle::run_saddle_with_state,
    trace_intrinsic_reaction_coordinate,
};
use mopac_core::scf::scf_loop::{ScfOptions, ScfResult, run_rhf_scf_with_options};
use mopac_core::scf::uhf_loop::{UhfOptions, UhfResult, UhfWorkspace, run_uhf_scf_with_options};
use mopac_core::solvation::CosmoParams;
use mopac_core::types::{AlignedMatrix, MolecularBatch, ScfWorkspace};
use mopac_core::vibrations::{HessianOptions, compute_hessian_and_frequencies};
use std::sync::atomic::{AtomicUsize, Ordering};

static GLOBAL_NUM_THREADS: AtomicUsize = AtomicUsize::new(0);

fn resolve_num_threads(explicit: Option<usize>) -> Option<usize> {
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
    if g > 0 {
        g
    } else {
        mopac_core::threading::current_thread_count()
    }
}

/// Resolve model instance by string identifier.
fn get_model(method: &str) -> PyResult<Box<dyn ParameterModel>> {
    match method.to_uppercase().as_str() {
        "PM7" => Ok(Box::new(Pm7Model)),
        "PM6" => Ok(Box::new(Pm6Model)),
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

/// Calculation results containing quantum chemical properties and analytical gradients.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct CalculationResult {
    /// Total SCF energy in electron-volts (eV)
    pub total_energy_ev: f64,
    /// Electronic energy in electron-volts (eV)
    pub electronic_energy_ev: f64,
    /// Core-core nuclear repulsion energy in electron-volts (eV)
    pub nuclear_repulsion_ev: f64,
    /// Molecular binding energy relative to isolated atoms in electron-volts (eV)
    pub binding_energy_ev: f64,
    /// Standard heat of formation \Delta H_f^\circ in kcal/mol
    pub heat_of_formation_kcal: f64,
    /// Cartesian analytical energy gradients in eV / \AA (shape: [natoms, 3])
    pub gradients_ev_angstrom: Vec<[f64; 3]>,
    /// Cartesian analytical energy gradients in kcal / (mol * \AA) (shape: [natoms, 3])
    pub gradients_kcal_mol_angstrom: Vec<[f64; 3]>,
    /// Electric dipole moment components and magnitude [dx, dy, dz, total] in Debye
    pub dipole_debye: [f64; 4],
    /// Diagonal density atomic partial charges (shape: [natoms])
    pub atomic_charges: Vec<f64>,
    /// Mulliken net partial atomic charges (shape: [natoms])
    pub mulliken_charges: Vec<f64>,
    /// Whether SCF converged
    pub converged: bool,
    /// Number of SCF iterations executed
    pub scf_iterations: usize,
    /// Highest Occupied Molecular Orbital energy in eV
    pub homo_energy_ev: f64,
    /// Lowest Unoccupied Molecular Orbital energy in eV
    pub lumo_energy_ev: f64,
    /// Fundamental HOMO-LUMO gap in eV
    pub homo_lumo_gap_ev: f64,
}

#[pymethods]
impl CalculationResult {
    fn __repr__(&self) -> String {
        format!(
            "<CalculationResult E={:.6} eV, dHf={:.3} kcal/mol, dipole={:.3} D, converged={}>",
            self.total_energy_ev, self.heat_of_formation_kcal, self.dipole_debye[3], self.converged
        )
    }

    /// Convert calculation result to a standard Python dictionary.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new_bound(py);
        dict.set_item("total_energy_ev", self.total_energy_ev)?;
        dict.set_item("electronic_energy_ev", self.electronic_energy_ev)?;
        dict.set_item("nuclear_repulsion_ev", self.nuclear_repulsion_ev)?;
        dict.set_item("binding_energy_ev", self.binding_energy_ev)?;
        dict.set_item("heat_of_formation_kcal", self.heat_of_formation_kcal)?;
        dict.set_item("gradients_ev_angstrom", &self.gradients_ev_angstrom)?;
        dict.set_item(
            "gradients_kcal_mol_angstrom",
            &self.gradients_kcal_mol_angstrom,
        )?;
        dict.set_item("dipole_debye", self.dipole_debye.to_vec())?;
        dict.set_item("atomic_charges", &self.atomic_charges)?;
        dict.set_item("mulliken_charges", &self.mulliken_charges)?;
        dict.set_item("converged", self.converged)?;
        dict.set_item("scf_iterations", self.scf_iterations)?;
        dict.set_item("homo_energy_ev", self.homo_energy_ev)?;
        dict.set_item("lumo_energy_ev", self.lumo_energy_ev)?;
        dict.set_item("homo_lumo_gap_ev", self.homo_lumo_gap_ev)?;
        Ok(dict)
    }
}

/// Result of molecular geometry optimization.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct OptimizationPyResult {
    /// Whether geometry optimization converged
    pub converged: bool,
    /// Number of quasi-Newton L-BFGS cycles executed
    pub cycles: usize,
    /// Initial total energy in eV
    pub initial_energy_ev: f64,
    /// Final total energy in eV
    pub final_energy_ev: f64,
    /// Final heat of formation in kcal/mol
    pub final_heat_of_formation_kcal: f64,
    /// Final RMS gradient in kcal / (mol * \AA)
    pub final_grad_rms: f64,
    /// Final maximum gradient component in kcal / (mol * \AA)
    pub final_grad_max: f64,
    /// Optimized Cartesian coordinates in \AA (shape: [natoms, 3])
    pub coordinates: Vec<[f64; 3]>,
    /// Final calculation result at optimized geometry
    pub final_result: CalculationResult,
}

#[pymethods]
impl OptimizationPyResult {
    fn __repr__(&self) -> String {
        format!(
            "<OptimizationPyResult converged={} cycles={} E_final={:.6} eV, dHf={:.3} kcal/mol, grad_rms={:.4}>",
            self.converged,
            self.cycles,
            self.final_energy_ev,
            self.final_heat_of_formation_kcal,
            self.final_grad_rms
        )
    }
}

/// Result of transition state search via Eigenvector Following.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct TransitionStatePyResult {
    /// Whether the transition state search converged
    pub converged: bool,
    /// Number of EF optimization cycles executed
    pub cycles: usize,
    /// Final total energy in eV
    pub final_energy_ev: f64,
    /// Final heat of formation in kcal/mol
    pub final_heat_of_formation_kcal: f64,
    /// Initial RMS gradient in kcal / (mol * \AA)
    pub initial_grad_rms: f64,
    /// Final RMS gradient in kcal / (mol * \AA)
    pub final_grad_rms: f64,
    /// Final maximum gradient component in kcal / (mol * \AA)
    pub final_grad_max: f64,
    /// Eigenvalue of the transition state mode along which energy is maximized (kcal / (mol * \AA^2))
    pub ts_mode_eigenvalue: f64,
    /// Transition state mode index (0-indexed)
    pub ts_mode_index: usize,
    /// Transition state Cartesian coordinates in \AA (shape: [natoms, 3])
    pub coordinates: Vec<[f64; 3]>,
    /// Final calculation result at the transition state
    pub final_result: CalculationResult,
}

#[pymethods]
impl TransitionStatePyResult {
    fn __repr__(&self) -> String {
        format!(
            "<TransitionStatePyResult converged={} cycles={} E_final={:.6} eV, dHf={:.3} kcal/mol, ts_mode_val={:.3}, grad_rms={:.4}>",
            self.converged,
            self.cycles,
            self.final_energy_ev,
            self.final_heat_of_formation_kcal,
            self.ts_mode_eigenvalue,
            self.final_grad_rms
        )
    }

    /// Convert transition state result to a standard Python dictionary.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new_bound(py);
        dict.set_item("converged", self.converged)?;
        dict.set_item("cycles", self.cycles)?;
        dict.set_item("final_energy_ev", self.final_energy_ev)?;
        dict.set_item(
            "final_heat_of_formation_kcal",
            self.final_heat_of_formation_kcal,
        )?;
        dict.set_item("initial_grad_rms", self.initial_grad_rms)?;
        dict.set_item("final_grad_rms", self.final_grad_rms)?;
        dict.set_item("final_grad_max", self.final_grad_max)?;
        dict.set_item("ts_mode_eigenvalue", self.ts_mode_eigenvalue)?;
        dict.set_item("ts_mode_index", self.ts_mode_index)?;
        dict.set_item("coordinates", &self.coordinates)?;
        dict.set_item("final_result", self.final_result.to_dict(py)?)?;
        Ok(dict)
    }
}

/// Normal vibrational mode with harmonic frequency and Cartesian displacement vectors.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct NormalModePy {
    /// Harmonic frequency in cm^-1 (negative if imaginary)
    pub frequency_cm1: f64,
    /// Effective reduced mass in amu
    pub reduced_mass_amu: f64,
    /// Force constant in mdyne/Å
    pub force_constant_mdyne_a: f64,
    /// Normalized Cartesian displacements (delta x, delta y, delta z) for each atom
    pub displacements: Vec<[f64; 3]>,
}

#[pymethods]
impl NormalModePy {
    fn __repr__(&self) -> String {
        format!(
            "<NormalMode freq={:.1} cm^-1, mass={:.3} amu, k={:.3} mdyne/A>",
            self.frequency_cm1, self.reduced_mass_amu, self.force_constant_mdyne_a
        )
    }

    /// Convert normal mode to Python dictionary.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new_bound(py);
        dict.set_item("frequency_cm1", self.frequency_cm1)?;
        dict.set_item("reduced_mass_amu", self.reduced_mass_amu)?;
        dict.set_item("force_constant_mdyne_a", self.force_constant_mdyne_a)?;
        dict.set_item("displacements", &self.displacements)?;
        Ok(dict)
    }
}

/// Statistical thermodynamic properties computed from vibrational, rotational, and translational partition functions.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct ThermodynamicsPy {
    pub temperature_k: f64,
    pub pressure_atm: f64,
    /// Zero-Point Vibrational Energy in kcal/mol
    pub zpve_kcal_mol: f64,
    /// Thermal vibrational energy E_vib(T) in cal/mol
    pub e_vib_cal_mol: f64,
    /// Thermal rotational energy E_rot(T) in cal/mol
    pub e_rot_cal_mol: f64,
    /// Thermal translational energy E_trans(T) in cal/mol
    pub e_trans_cal_mol: f64,
    /// Total thermal enthalpy correction H(T) - H(0) in cal/mol
    pub enthalpy_thermal_cal_mol: f64,
    /// Constant volume vibrational heat capacity Cv,vib in cal/(mol·K)
    pub cv_vib_cal_k_mol: f64,
    /// Constant volume rotational heat capacity Cv,rot in cal/(mol·K)
    pub cv_rot_cal_k_mol: f64,
    /// Constant pressure translational heat capacity Cp,trans = 5/2 R in cal/(mol·K)
    pub cp_trans_cal_k_mol: f64,
    /// Total constant pressure heat capacity Cp(T) = Cv + R in cal/(mol·K)
    pub cp_total_cal_k_mol: f64,
    /// Vibrational entropy S_vib in cal/(mol·K)
    pub entropy_vib_cal_k_mol: f64,
    /// Rotational entropy S_rot in cal/(mol·K)
    pub entropy_rot_cal_k_mol: f64,
    /// Translational entropy S_trans (Sackur-Tetrode) in cal/(mol·K)
    pub entropy_trans_cal_k_mol: f64,
    /// Total standard entropy S°(T) in cal/(mol·K)
    pub entropy_total_cal_k_mol: f64,
    /// Gibbs free energy thermal correction G_corr = H_thermal - T*S° in kcal/mol
    pub gibbs_correction_kcal_mol: f64,
}

#[pymethods]
impl ThermodynamicsPy {
    fn __repr__(&self) -> String {
        format!(
            "<Thermodynamics T={:.2} K, ZPVE={:.2} kcal/mol, S°={:.2} cal/(mol·K), H_thermal={:.2} cal/mol, G_corr={:.2} kcal/mol>",
            self.temperature_k,
            self.zpve_kcal_mol,
            self.entropy_total_cal_k_mol,
            self.enthalpy_thermal_cal_mol,
            self.gibbs_correction_kcal_mol
        )
    }

    /// Convert thermodynamics properties to Python dictionary.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new_bound(py);
        dict.set_item("temperature_k", self.temperature_k)?;
        dict.set_item("pressure_atm", self.pressure_atm)?;
        dict.set_item("zpve_kcal_mol", self.zpve_kcal_mol)?;
        dict.set_item("e_vib_cal_mol", self.e_vib_cal_mol)?;
        dict.set_item("e_rot_cal_mol", self.e_rot_cal_mol)?;
        dict.set_item("e_trans_cal_mol", self.e_trans_cal_mol)?;
        dict.set_item("enthalpy_thermal_cal_mol", self.enthalpy_thermal_cal_mol)?;
        dict.set_item("cv_vib_cal_k_mol", self.cv_vib_cal_k_mol)?;
        dict.set_item("cv_rot_cal_k_mol", self.cv_rot_cal_k_mol)?;
        dict.set_item("cp_trans_cal_k_mol", self.cp_trans_cal_k_mol)?;
        dict.set_item("cp_total_cal_k_mol", self.cp_total_cal_k_mol)?;
        dict.set_item("entropy_vib_cal_k_mol", self.entropy_vib_cal_k_mol)?;
        dict.set_item("entropy_rot_cal_k_mol", self.entropy_rot_cal_k_mol)?;
        dict.set_item("entropy_trans_cal_k_mol", self.entropy_trans_cal_k_mol)?;
        dict.set_item("entropy_total_cal_k_mol", self.entropy_total_cal_k_mol)?;
        dict.set_item("gibbs_correction_kcal_mol", self.gibbs_correction_kcal_mol)?;
        Ok(dict)
    }
}

/// Comprehensive results of Hessian and normal coordinate analysis.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct VibrationalResultPy {
    /// All 3N harmonic frequencies in cm^-1 (sorted ascending)
    pub all_frequencies_cm1: Vec<f64>,
    /// Genuine internal vibrational frequencies (3N-6 or 3N-5) in cm^-1
    pub vibrational_frequencies_cm1: Vec<f64>,
    /// Normal modes with atom displacement vectors
    pub normal_modes: Vec<NormalModePy>,
    /// Zero-Point Vibrational Energy (ZPVE) in kcal/mol
    pub zpve_kcal_mol: f64,
    /// Statistical thermodynamic properties
    pub thermo: ThermodynamicsPy,
    /// Whether molecule is a transition state (first vibrational frequency < -10 cm^-1)
    pub is_transition_state: bool,
    /// Full Cartesian Hessian matrix [3N x 3N] in kcal / (mol * Å^2)
    pub cartesian_hessian: Vec<Vec<f64>>,
}

#[pymethods]
impl VibrationalResultPy {
    fn __repr__(&self) -> String {
        format!(
            "<VibrationalResult num_vib={}, ZPVE={:.2} kcal/mol, is_TS={}>",
            self.vibrational_frequencies_cm1.len(),
            self.zpve_kcal_mol,
            self.is_transition_state
        )
    }

    /// Convert vibrational result to Python dictionary.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new_bound(py);
        dict.set_item("all_frequencies_cm1", &self.all_frequencies_cm1)?;
        dict.set_item(
            "vibrational_frequencies_cm1",
            &self.vibrational_frequencies_cm1,
        )?;
        dict.set_item("zpve_kcal_mol", self.zpve_kcal_mol)?;
        dict.set_item("is_transition_state", self.is_transition_state)?;
        dict.set_item("thermo", self.thermo.to_dict(py)?)?;
        dict.set_item("cartesian_hessian", &self.cartesian_hessian)?;
        let modes_list = pyo3::types::PyList::empty_bound(py);
        for m in &self.normal_modes {
            modes_list.append(m.to_dict(py)?)?;
        }
        dict.set_item("normal_modes", modes_list)?;
        Ok(dict)
    }
}

/// Merz-Singh-Kollman Electrostatic Potential (ESP) fitting result.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct EspResultPy {
    /// Fitted atom-centered partial charges in atomic units (e)
    pub charges: Vec<f64>,
    /// Cartesian electric dipole moment computed from fitted ESP charges in Debye [x, y, z]
    pub dipole_debye: [f64; 3],
    /// Total dipole moment magnitude in Debye
    pub dipole_magnitude_debye: f64,
    /// Root-mean-square fitting error of the electrostatic potential in eV
    pub rms_error_ev: f64,
    /// Total number of grid points retained on the solvent-accessible envelope
    pub num_grid_points: usize,
}

#[pymethods]
impl EspResultPy {
    fn __repr__(&self) -> String {
        format!(
            "<EspResult charges={:?}, dipole={:.3} D, rms_err={:.4} eV, grid_pts={}>",
            self.charges, self.dipole_magnitude_debye, self.rms_error_ev, self.num_grid_points
        )
    }

    /// Convert ESP result to Python dictionary.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new_bound(py);
        dict.set_item("charges", &self.charges)?;
        dict.set_item("dipole_debye", self.dipole_debye)?;
        dict.set_item("dipole_magnitude_debye", self.dipole_magnitude_debye)?;
        dict.set_item("rms_error_ev", self.rms_error_ev)?;
        dict.set_item("num_grid_points", self.num_grid_points)?;
        Ok(dict)
    }
}

/// Single reaction path point along an Intrinsic Reaction Coordinate.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct IrcPointPy {
    /// Integrated reaction coordinate s in amu^(1/2) * Å (0 at TS, >0 forward, <0 reverse)
    pub path_coordinate: f64,
    /// Total electronic energy in eV
    pub energy_ev: f64,
    /// Standard heat of formation in kcal/mol
    pub heat_of_formation_kcal: f64,
    /// Cartesian coordinates in Å (shape: [natoms, 3])
    pub coordinates: Vec<[f64; 3]>,
    /// Cartesian gradient RMS in kcal / (mol * Å)
    pub cartesian_gradient_rms: f64,
    /// Mass-weighted gradient RMS in kcal / (mol * Å * amu^(1/2))
    pub mass_weighted_gradient_rms: f64,
}

#[pymethods]
impl IrcPointPy {
    fn __repr__(&self) -> String {
        format!(
            "<IrcPoint s={:+.4} E={:.6} eV, dHf={:.3} kcal/mol, grad_rms={:.4}>",
            self.path_coordinate,
            self.energy_ev,
            self.heat_of_formation_kcal,
            self.cartesian_gradient_rms
        )
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new_bound(py);
        dict.set_item("path_coordinate", self.path_coordinate)?;
        dict.set_item("energy_ev", self.energy_ev)?;
        dict.set_item("heat_of_formation_kcal", self.heat_of_formation_kcal)?;
        dict.set_item("coordinates", &self.coordinates)?;
        dict.set_item("cartesian_gradient_rms", self.cartesian_gradient_rms)?;
        dict.set_item(
            "mass_weighted_gradient_rms",
            self.mass_weighted_gradient_rms,
        )?;
        Ok(dict)
    }
}

/// Comprehensive result of Intrinsic Reaction Coordinate path tracing.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct IrcPyResult {
    /// Sequence of reaction path points ordered monotonically along reaction coordinate s
    pub points: Vec<IrcPointPy>,
    /// Index of transition state point in the points list (s = 0.0)
    pub ts_point_index: usize,
    /// Whether forward reaction branch converged to a local minimum
    pub forward_converged: bool,
    /// Whether reverse reaction branch converged to a local minimum
    pub reverse_converged: bool,
}

#[pymethods]
impl IrcPyResult {
    fn __repr__(&self) -> String {
        format!(
            "<IrcPyResult points={} ts_idx={} fwd_conv={} rev_conv={}>",
            self.points.len(),
            self.ts_point_index,
            self.forward_converged,
            self.reverse_converged
        )
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new_bound(py);
        dict.set_item("ts_point_index", self.ts_point_index)?;
        dict.set_item("forward_converged", self.forward_converged)?;
        dict.set_item("reverse_converged", self.reverse_converged)?;
        let pts_list = pyo3::types::PyList::empty_bound(py);
        for p in &self.points {
            pts_list.append(p.to_dict(py)?)?;
        }
        dict.set_item("points", pts_list)?;
        Ok(dict)
    }
}

/// Recorded frame along Dynamic Reaction Coordinate Born-Oppenheimer Molecular Dynamics.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct DrcFramePy {
    /// Integration step index (0-indexed)
    pub step: usize,
    /// Elapsed simulation time in femtoseconds
    pub time_fs: f64,
    /// Potential energy in eV
    pub potential_energy_ev: f64,
    /// Classical kinetic energy in eV
    pub kinetic_energy_ev: f64,
    /// Total energy (potential + kinetic) in eV
    pub total_energy_ev: f64,
    /// Instantaneous kinetic temperature in Kelvin
    pub temperature_k: f64,
    /// Atomic Cartesian coordinates in Å (shape: [natoms, 3])
    pub coordinates: Vec<[f64; 3]>,
    /// Atomic velocities in Å / fs (shape: [natoms, 3])
    pub velocities: Vec<[f64; 3]>,
    /// Cartesian forces in eV / Å (shape: [natoms, 3])
    pub forces: Vec<[f64; 3]>,
}

#[pymethods]
impl DrcFramePy {
    fn __repr__(&self) -> String {
        format!(
            "<DrcFrame step={} t={:.2} fs, E_tot={:.6} eV, T={:.1} K>",
            self.step, self.time_fs, self.total_energy_ev, self.temperature_k
        )
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new_bound(py);
        dict.set_item("step", self.step)?;
        dict.set_item("time_fs", self.time_fs)?;
        dict.set_item("potential_energy_ev", self.potential_energy_ev)?;
        dict.set_item("kinetic_energy_ev", self.kinetic_energy_ev)?;
        dict.set_item("total_energy_ev", self.total_energy_ev)?;
        dict.set_item("temperature_k", self.temperature_k)?;
        dict.set_item("coordinates", &self.coordinates)?;
        dict.set_item("velocities", &self.velocities)?;
        dict.set_item("forces", &self.forces)?;
        Ok(dict)
    }
}

/// Comprehensive result of Dynamic Reaction Coordinate simulation.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct DrcPyResult {
    /// Recorded trajectory frames
    pub frames: Vec<DrcFramePy>,
    /// Initial total energy in eV
    pub initial_energy_ev: f64,
    /// Final total energy in eV
    pub final_energy_ev: f64,
    /// Linear energy drift in eV / ps
    pub energy_drift_ev_per_ps: f64,
    /// Maximum absolute energy drift in eV
    pub max_energy_drift_ev: f64,
    /// Average trajectory temperature in Kelvin
    pub average_temperature_k: f64,
}

#[pymethods]
impl DrcPyResult {
    fn __repr__(&self) -> String {
        format!(
            "<DrcPyResult frames={} drift={:.3e} eV/ps, max_dev={:.3e} eV, avg_T={:.1} K>",
            self.frames.len(),
            self.energy_drift_ev_per_ps,
            self.max_energy_drift_ev,
            self.average_temperature_k
        )
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new_bound(py);
        dict.set_item("initial_energy_ev", self.initial_energy_ev)?;
        dict.set_item("final_energy_ev", self.final_energy_ev)?;
        dict.set_item("energy_drift_ev_per_ps", self.energy_drift_ev_per_ps)?;
        dict.set_item("max_energy_drift_ev", self.max_energy_drift_ev)?;
        dict.set_item("average_temperature_k", self.average_temperature_k)?;
        let frames_list = pyo3::types::PyList::empty_bound(py);
        for f in &self.frames {
            frames_list.append(f.to_dict(py)?)?;
        }
        dict.set_item("frames", frames_list)?;
        Ok(dict)
    }
}

/// A discrete point along the two-ended reaction barrier ascent in SADDLE.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct SaddlePointPy {
    /// Macro cycle iteration index
    pub cycle: usize,
    /// Which structure was relaxed (1 = reactant side, 2 = product side)
    pub moving_structure: usize,
    /// Inter-structure distance in Angstroms
    pub distance: f64,
    /// Standard heat of formation in kcal/mol
    pub heat_of_formation_kcal: f64,
    /// Electronic total energy in eV
    pub total_energy_ev: f64,
    /// RMS gradient norm in kcal/(mol * A)
    pub grad_rms: f64,
    /// Cartesian coordinates
    pub coordinates: Vec<[f64; 3]>,
}

#[pymethods]
impl SaddlePointPy {
    fn __repr__(&self) -> String {
        format!(
            "<SaddlePointPy cycle={} moving_structure={} dist={:.3} A, dHf={:.3} kcal/mol, grad_rms={:.4}>",
            self.cycle,
            self.moving_structure,
            self.distance,
            self.heat_of_formation_kcal,
            self.grad_rms
        )
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new_bound(py);
        dict.set_item("cycle", self.cycle)?;
        dict.set_item("moving_structure", self.moving_structure)?;
        dict.set_item("distance", self.distance)?;
        dict.set_item("heat_of_formation_kcal", self.heat_of_formation_kcal)?;
        dict.set_item("total_energy_ev", self.total_energy_ev)?;
        dict.set_item("grad_rms", self.grad_rms)?;
        dict.set_item("coordinates", &self.coordinates)?;
        Ok(dict)
    }
}

/// Outcome of two-ended SADDLE transition state search.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct SaddlePyResult {
    /// Whether the two endpoints converged within the distance threshold
    pub converged: bool,
    /// Number of completed SADDLE macro cycles
    pub num_cycles: usize,
    /// Final distance between endpoint structures in Angstroms
    pub final_distance: f64,
    /// Transition state Cartesian coordinates in Angstroms
    pub transition_state_coordinates: Vec<[f64; 3]>,
    /// Transition state total energy in eV
    pub transition_state_energy_ev: f64,
    /// Standard heat of formation at transition state in kcal/mol
    pub transition_state_heat_of_formation_kcal: f64,
    /// Forward reaction barrier height in kcal/mol (TS - Reactant)
    pub barrier_forward_kcal: f64,
    /// Reverse reaction barrier height in kcal/mol (TS - Product)
    pub barrier_reverse_kcal: f64,
    /// Trajectory of SADDLE relaxation points
    pub trajectory: Vec<SaddlePointPy>,
    /// Final single-point calculation result at the transition state
    pub final_result: CalculationResult,
    /// Optional eigenvector-following refinement result
    pub ts_refinement: Option<TransitionStatePyResult>,
}

#[pymethods]
impl SaddlePyResult {
    fn __repr__(&self) -> String {
        format!(
            "<SaddlePyResult converged={} cycles={} final_dist={:.4} A, TS dHf={:.3} kcal/mol, barrier_fwd={:.3} kcal/mol>",
            self.converged,
            self.num_cycles,
            self.final_distance,
            self.transition_state_heat_of_formation_kcal,
            self.barrier_forward_kcal
        )
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new_bound(py);
        dict.set_item("converged", self.converged)?;
        dict.set_item("num_cycles", self.num_cycles)?;
        dict.set_item("final_distance", self.final_distance)?;
        dict.set_item(
            "transition_state_coordinates",
            &self.transition_state_coordinates,
        )?;
        dict.set_item(
            "transition_state_energy_ev",
            self.transition_state_energy_ev,
        )?;
        dict.set_item(
            "transition_state_heat_of_formation_kcal",
            self.transition_state_heat_of_formation_kcal,
        )?;
        dict.set_item("barrier_forward_kcal", self.barrier_forward_kcal)?;
        dict.set_item("barrier_reverse_kcal", self.barrier_reverse_kcal)?;
        let traj_list = PyList::empty_bound(py);
        for pt in &self.trajectory {
            traj_list.append(pt.to_dict(py)?)?;
        }
        dict.set_item("trajectory", traj_list)?;
        dict.set_item("final_result", self.final_result.to_dict(py)?)?;
        if let Some(ref ref_res) = self.ts_refinement {
            dict.set_item("ts_refinement", ref_res.to_dict(py)?)?;
        } else {
            dict.set_item("ts_refinement", py.None())?;
        }
        Ok(dict)
    }
}

fn get_cached_gpu_coulomb_calc()
-> Option<std::sync::Arc<std::sync::Mutex<mopac_gpu::GpuCoulombCalculator>>> {
    static CACHE: std::sync::OnceLock<
        Option<std::sync::Arc<std::sync::Mutex<mopac_gpu::GpuCoulombCalculator>>>,
    > = std::sync::OnceLock::new();
    CACHE
        .get_or_init(|| {
            let ctx = mopac_gpu::VulkanContext::new().ok()?;
            let calc = mopac_gpu::GpuCoulombCalculator::new(std::sync::Arc::new(ctx)).ok()?;
            Some(std::sync::Arc::new(std::sync::Mutex::new(calc)))
        })
        .clone()
}

fn get_cached_gpu_cube_eval()
-> Option<std::sync::Arc<std::sync::Mutex<mopac_gpu::GpuCubeEvaluator>>> {
    static CACHE: std::sync::OnceLock<
        Option<std::sync::Arc<std::sync::Mutex<mopac_gpu::GpuCubeEvaluator>>>,
    > = std::sync::OnceLock::new();
    CACHE
        .get_or_init(|| {
            let ctx = mopac_gpu::VulkanContext::new().ok()?;
            let eval = mopac_gpu::GpuCubeEvaluator::new(std::sync::Arc::new(ctx)).ok()?;
            Some(std::sync::Arc::new(std::sync::Mutex::new(eval)))
        })
        .clone()
}

enum ConvergedWavefunction<'a> {
    Rhf {
        ws: &'a ScfWorkspace,
        res: &'a ScfResult,
    },
    Uhf {
        ws: &'a UhfWorkspace,
        res: &'a UhfResult,
    },
}

fn run_converged_rhf_scf(
    batch: &MolecularBatch,
    model: &dyn ParameterModel,
    use_nddo: bool,
    cosmo: Option<CosmoParams>,
    charge: i32,
    max_iter: usize,
    adaptive_max_iter: usize,
    energy_tol_ev: f64,
    density_tol: f64,
    level_shift_ev: f64,
    damping: f64,
    use_gpu: bool,
) -> (ScfWorkspace, ScfResult) {
    let mut scf_ws = ScfWorkspace::allocate(batch.norbs);

    if use_gpu
        && !use_nddo
        && let Some(gpu_calc_arc) = get_cached_gpu_coulomb_calc()
        && let Ok(gpu_calc) = gpu_calc_arc.lock()
        && let Ok(gamma_matrix) = gpu_calc.compute_batch(batch, model)
    {
        scf_ws.gamma = Some(gamma_matrix);
    }

    let opts = ScfOptions {
        max_iter,
        energy_tol_ev,
        density_tol,
        level_shift_ev,
        damping,
        use_nddo,
        cosmo,
        charge,
        ..Default::default()
    };

    let mut scf_res = if level_shift_ev > 0.0 {
        mopac_core::scf::scf_loop::run_rhf_scf_shift_safe(batch, model, &mut scf_ws, &opts)
    } else {
        run_rhf_scf_with_options(batch, model, &mut scf_ws, &opts)
    };
    if !scf_res.converged {
        scf_res = mopac_core::scf::scf_loop::run_rhf_scf_adaptive_with_nddo_cosmo_and_charge(
            batch,
            model,
            &mut scf_ws,
            adaptive_max_iter,
            energy_tol_ev,
            density_tol,
            use_nddo,
            cosmo,
            charge,
        );
    }

    (scf_ws, scf_res)
}

fn finalize_calculation_result(
    batch: &mut MolecularBatch,
    model: &dyn ParameterModel,
    method: &str,
    wfn: ConvergedWavefunction<'_>,
    dispersion: Option<&str>,
    h_bonds: bool,
    use_nddo: bool,
    charge: i32,
    compute_gradients: bool,
    grad_ws_reuse: Option<&mut GradientWorkspace>,
) -> PyResult<CalculationResult> {
    let natoms = batch.natoms;
    let mut grads_ev = vec![[0.0f64; 3]; natoms];
    let mut grads_kcal = vec![[0.0f64; 3]; natoms];

    if compute_gradients {
        let mut local_grad_ws;
        let grad_ws = match grad_ws_reuse {
            Some(ws) => ws,
            None => {
                local_grad_ws = GradientWorkspace::allocate(batch.norbs);
                &mut local_grad_ws
            }
        };
        match wfn {
            ConvergedWavefunction::Rhf { ws, .. } => {
                compute_cartesian_gradients_with_options(
                    batch,
                    model,
                    &ws.density,
                    grad_ws,
                    &mut grads_ev,
                    use_nddo,
                );
            }
            ConvergedWavefunction::Uhf { ws, .. } => {
                compute_cartesian_gradients_uhf(
                    batch,
                    model,
                    &ws.density_a,
                    &ws.density_b,
                    grad_ws,
                    &mut grads_ev,
                    use_nddo,
                );
            }
        }
        for i in 0..natoms {
            for c in 0..3 {
                grads_kcal[i][c] = grads_ev[i][c] * EV_TO_KCAL_MOL;
            }
        }
    }

    let effective_disp = match dispersion {
        Some(d) if d.eq_ignore_ascii_case("NONE") || d.eq_ignore_ascii_case("OFF") => None,
        Some(d) => Some(d),
        None => {
            if method.eq_ignore_ascii_case("PM7") {
                Some("PM7")
            } else {
                None
            }
        }
    };

    let mut non_cov_kcal = 0.0;
    if let Some(dm_name) = effective_disp {
        let dm = match dm_name.to_uppercase().as_str() {
            "PM6-DH+" | "DH+" | "PM6_DH+" => DispersionModel::Pm6DhPlus,
            "PM7" => DispersionModel::Pm7,
            "D3" | "D3BJ" | "D3-BJ" | "PM6-D3" | "AM1-D3" => DispersionModel::D3Bj,
            other => {
                return Err(PyValueError::new_err(format!(
                    "Unknown dispersion model '{}'. Supported: 'PM6-DH+', 'PM7', 'D3-BJ'",
                    other
                )));
            }
        };
        if compute_gradients {
            let mut disp_grads = vec![[0.0f64; 3]; natoms];
            let e_disp = compute_dispersion_energy_and_gradients(batch, dm, &mut disp_grads);
            non_cov_kcal += e_disp;
            for i in 0..natoms {
                for c in 0..3 {
                    grads_kcal[i][c] += disp_grads[i][c];
                    grads_ev[i][c] += disp_grads[i][c] / EV_TO_KCAL_MOL;
                }
            }
        } else {
            non_cov_kcal += compute_dispersion_energy(batch, dm);
        }
    }

    if method.eq_ignore_ascii_case("PM7") || method.eq_ignore_ascii_case("PM6") {
        non_cov_kcal += compute_c_triple_bond_c_correction(batch);
    }
    if method.eq_ignore_ascii_case("PM6") {
        non_cov_kcal += compute_nsp2_correction(batch);
    }

    if h_bonds {
        let h4_params = H4Parameters::default();
        non_cov_kcal += compute_h4_energy(batch, &h4_params);

        let (e_hh, hh_grads) = compute_hh_repulsion_energy_and_gradients(batch);
        non_cov_kcal += e_hh;
        if compute_gradients {
            for i in 0..natoms {
                for c in 0..3 {
                    grads_kcal[i][c] += hh_grads[i][c];
                    grads_ev[i][c] += hh_grads[i][c] / EV_TO_KCAL_MOL;
                }
            }
        }
    }

    let (
        scf_total_energy_ev,
        electronic_energy_ev,
        nuclear_repulsion_ev,
        converged,
        scf_iterations,
        homo,
        lumo,
        dipole_res,
        mulliken_res,
    ) = match wfn {
        ConvergedWavefunction::Rhf { ws, res } => {
            let dipole_res = compute_dipole_moment(batch, model, &ws.density);
            let num_electrons: f64 = batch
                .atomic_numbers
                .iter()
                .filter_map(|&z| model.get_element(z))
                .map(|p| p.core_charge)
                .sum();
            let net_electrons = (num_electrons - charge as f64).round().max(0.0) as usize;
            let num_occupied = net_electrons / 2;
            let mulliken_res =
                compute_mulliken_population(batch, model, &ws.eigenvectors, num_occupied);
            (
                res.total_energy_ev,
                res.electronic_energy_ev,
                res.nuclear_repulsion_ev,
                res.converged,
                res.iterations,
                res.homo_energy_ev,
                res.lumo_energy_ev,
                dipole_res,
                mulliken_res,
            )
        }
        ConvergedWavefunction::Uhf { ws, res } => {
            let dipole_res = compute_dipole_moment(batch, model, &ws.density_tot);
            let mulliken_res =
                compute_mulliken_population(batch, model, &ws.eigenvectors_a, res.n_alpha);
            (
                res.total_energy_ev,
                res.electronic_energy_ev,
                res.nuclear_repulsion_ev,
                res.converged,
                res.iterations,
                res.homo_a_energy_ev,
                res.lumo_a_energy_ev,
                dipole_res,
                mulliken_res,
            )
        }
    };

    let (binding_energy_ev, heat_of_formation_kcal) = compute_heat_of_formation(
        scf_total_energy_ev,
        &batch.atomic_numbers,
        model,
        non_cov_kcal,
    );

    Ok(CalculationResult {
        total_energy_ev: scf_total_energy_ev + (non_cov_kcal / EV_TO_KCAL_MOL),
        electronic_energy_ev,
        nuclear_repulsion_ev,
        binding_energy_ev,
        heat_of_formation_kcal,
        gradients_ev_angstrom: grads_ev,
        gradients_kcal_mol_angstrom: grads_kcal,
        dipole_debye: dipole_res.total,
        atomic_charges: dipole_res.atomic_charges,
        mulliken_charges: mulliken_res.net_charges,
        converged,
        scf_iterations,
        homo_energy_ev: homo,
        lumo_energy_ev: lumo,
        homo_lumo_gap_ev: lumo - homo,
    })
}

/// Internal engine execution for single-point calculation.
fn run_calculation_internal(
    atomic_numbers: &[u8],
    coordinates: &[[f64; 3]],
    method: &str,
    cosmo_eps: Option<f64>,
    dispersion: Option<&str>,
    h_bonds: bool,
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
    compute_gradients: bool,
) -> PyResult<CalculationResult> {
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

    let model = get_model(method)?;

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

    let chg = charge.unwrap_or(0);
    let nelec_signed = total_valence_elecs.round() as i64 - chg as i64;
    let is_open_shell = (nelec_signed % 2) != 0;
    let run_as_uhf = uhf.unwrap_or(false) || is_open_shell;

    let mut batch =
        MolecularBatch::new_for_model(atomic_numbers.to_vec(), coordinates, model.as_ref());

    let cosmo = cosmo_eps.map(|eps| CosmoParams {
        epsilon: eps,
        ..Default::default()
    });

    if run_as_uhf {
        let mult = multiplicity.unwrap_or(if is_open_shell { 2 } else { 1 });
        let uhf_opts = UhfOptions {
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
        let mut uhf_ws = UhfWorkspace::new(batch.norbs);
        let uhf_res = run_uhf_scf_with_options(&batch, model.as_ref(), &mut uhf_ws, &uhf_opts);

        return finalize_calculation_result(
            &mut batch,
            model.as_ref(),
            method,
            ConvergedWavefunction::Uhf {
                ws: &uhf_ws,
                res: &uhf_res,
            },
            dispersion,
            h_bonds,
            use_nddo,
            chg,
            compute_gradients,
            None,
        );
    }

    let (scf_ws, scf_res) = run_converged_rhf_scf(
        &batch,
        model.as_ref(),
        use_nddo,
        cosmo,
        chg,
        max_iter,
        max_iter,
        energy_tol_ev,
        density_tol,
        level_shift_ev,
        damping,
        use_gpu,
    );

    finalize_calculation_result(
        &mut batch,
        model.as_ref(),
        method,
        ConvergedWavefunction::Rhf {
            ws: &scf_ws,
            res: &scf_res,
        },
        dispersion,
        h_bonds,
        use_nddo,
        chg,
        compute_gradients,
        None,
    )
}

/// Compute single-point semi-empirical quantum chemical properties and analytical gradients.
#[pyfunction]
#[pyo3(signature = (
    atomic_numbers,
    coordinates,
    method = "PM6",
    cosmo_eps = None,
    dispersion = None,
    h_bonds = false,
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
    compute_gradients = true
))]
pub fn calculate(
    atomic_numbers: Vec<u8>,
    coordinates: Vec<[f64; 3]>,
    method: Option<&str>,
    cosmo_eps: Option<f64>,
    dispersion: Option<&str>,
    h_bonds: Option<bool>,
    use_nddo: Option<bool>,
    max_iter: Option<usize>,
    energy_tol_ev: Option<f64>,
    density_tol: Option<f64>,
    level_shift_ev: Option<f64>,
    damping: Option<f64>,
    use_gpu: Option<bool>,
    uhf: Option<bool>,
    multiplicity: Option<usize>,
    charge: Option<i32>,
    compute_gradients: Option<bool>,
) -> PyResult<CalculationResult> {
    run_calculation_internal(
        &atomic_numbers,
        &coordinates,
        method.unwrap_or("PM6"),
        cosmo_eps,
        dispersion,
        h_bonds.unwrap_or(false),
        use_nddo.unwrap_or(true),
        max_iter.unwrap_or(60),
        energy_tol_ev.unwrap_or(1e-7),
        density_tol.unwrap_or(1e-6),
        level_shift_ev.unwrap_or(0.0),
        damping.unwrap_or(0.5),
        use_gpu.unwrap_or(false),
        uhf,
        multiplicity,
        charge,
        compute_gradients.unwrap_or(true),
    )
}

/// Optimize molecular geometry using quasi-Newton L-BFGS optimizer.
#[pyfunction]
#[pyo3(signature = (
    atomic_numbers,
    coordinates,
    method = "PM6",
    max_cycles = 100,
    grad_rms_tol = 1.0,
    grad_max_tol = 2.0,
    use_nddo = true,
    cosmo_eps = None,
    uhf = None,
    multiplicity = None,
    charge = None
))]
pub fn optimize(
    atomic_numbers: Vec<u8>,
    coordinates: Vec<[f64; 3]>,
    method: Option<&str>,
    max_cycles: Option<usize>,
    grad_rms_tol: Option<f64>,
    grad_max_tol: Option<f64>,
    use_nddo: Option<bool>,
    cosmo_eps: Option<f64>,
    uhf: Option<bool>,
    multiplicity: Option<usize>,
    charge: Option<i32>,
) -> PyResult<OptimizationPyResult> {
    let natoms = atomic_numbers.len();
    if natoms == 0 {
        return Err(PyValueError::new_err("atomic_numbers cannot be empty"));
    }
    if coordinates.len() != natoms {
        return Err(PyValueError::new_err("Coordinate count mismatch"));
    }

    let m_name = method.unwrap_or("PM6");
    let model = get_model(m_name)?;

    let mut total_valence_elecs = 0.0;
    for &z in &atomic_numbers {
        if let Some(p) = model.get_element(z) {
            total_valence_elecs += p.core_charge;
        } else {
            return Err(PyValueError::new_err(format!(
                "Unsupported element Z={} for semi-empirical method '{}'",
                z, m_name
            )));
        }
    }

    let chg = charge.unwrap_or(0);
    let nelec_signed = total_valence_elecs.round() as i64 - chg as i64;
    let is_open_shell = (nelec_signed % 2) != 0;
    let run_as_uhf = uhf.unwrap_or(false) || is_open_shell;

    let mut batch =
        MolecularBatch::new_for_model(atomic_numbers.clone(), &coordinates, model.as_ref());

    let cosmo = cosmo_eps.map(|eps| CosmoParams {
        epsilon: eps,
        ..Default::default()
    });

    let use_nddo = use_nddo.unwrap_or(true);

    let opt_opts = OptimizationOptions {
        max_cycles: max_cycles.unwrap_or(100),
        grad_rms_tol: grad_rms_tol.unwrap_or(1.0),
        grad_max_tol: grad_max_tol.unwrap_or(2.0),
        use_nddo,
        cosmo,
        charge: chg,
        ..Default::default()
    };

    if run_as_uhf {
        let mult = multiplicity.unwrap_or(if is_open_shell { 2 } else { 1 });
        let uhf_opts = UhfOptions {
            multiplicity: mult,
            charge: chg,
            max_iter: 80,
            energy_tol_ev: 1e-7,
            density_tol: 1e-6,
            damping: 0.5,
            use_nddo,
            cosmo,
            ..Default::default()
        };

        let mut uhf_ws = mopac_core::scf::uhf_loop::UhfWorkspace::new(batch.norbs);
        let mut grad_ws = GradientWorkspace::allocate(batch.norbs);

        let opt_res = mopac_core::opt::lbfgs::optimize_geometry_lbfgs_uhf(
            &mut batch,
            model.as_ref(),
            &mut uhf_ws,
            &mut grad_ws,
            &uhf_opts,
            &opt_opts,
        );

        let mut final_coords = Vec::with_capacity(natoms);
        for i in 0..natoms {
            final_coords.push([batch.x[i], batch.y[i], batch.z[i]]);
        }

        let final_calc = finalize_calculation_result(
            &mut batch,
            model.as_ref(),
            m_name,
            ConvergedWavefunction::Uhf {
                ws: &uhf_ws,
                res: &opt_res.final_uhf,
            },
            None,
            false,
            use_nddo,
            chg,
            true,
            Some(&mut grad_ws),
        )?;

        return Ok(OptimizationPyResult {
            converged: opt_res.converged,
            cycles: opt_res.cycles,
            initial_energy_ev: opt_res.initial_energy_ev,
            final_energy_ev: opt_res.final_energy_ev,
            final_heat_of_formation_kcal: final_calc.heat_of_formation_kcal,
            final_grad_rms: opt_res.final_grad_rms,
            final_grad_max: opt_res.final_grad_max,
            coordinates: final_coords,
            final_result: final_calc,
        });
    }

    let mut scf_ws = ScfWorkspace::allocate(batch.norbs);
    let mut grad_ws = GradientWorkspace::allocate(batch.norbs);

    let opt_res = optimize_geometry_lbfgs(
        &mut batch,
        model.as_ref(),
        &mut scf_ws,
        &mut grad_ws,
        &opt_opts,
    );

    let mut final_coords = Vec::with_capacity(natoms);
    for i in 0..natoms {
        final_coords.push([batch.x[i], batch.y[i], batch.z[i]]);
    }

    let final_calc = finalize_calculation_result(
        &mut batch,
        model.as_ref(),
        m_name,
        ConvergedWavefunction::Rhf {
            ws: &scf_ws,
            res: &opt_res.final_scf,
        },
        None,
        false,
        use_nddo,
        chg,
        true,
        Some(&mut grad_ws),
    )?;

    Ok(OptimizationPyResult {
        converged: opt_res.converged,
        cycles: opt_res.cycles,
        initial_energy_ev: opt_res.initial_energy_ev,
        final_energy_ev: opt_res.final_energy_ev,
        final_heat_of_formation_kcal: final_calc.heat_of_formation_kcal,
        final_grad_rms: opt_res.final_grad_rms,
        final_grad_max: opt_res.final_grad_max,
        coordinates: final_coords,
        final_result: final_calc,
    })
}

/// Locate a transition state (first-order saddle point) using Eigenvector Following (P-RFO Baker).
///
/// Parameters:
/// - `atomic_numbers`: list of integer atomic numbers (e.g. `[7, 1, 1, 1]`)
/// - `coordinates`: 3D coordinates in Ångströms (shape: `[natoms, 3]`)
/// - `method`: Semi-empirical Hamiltonian ("PM7", "PM6", "AM1", "RM1", "PM3", "MNDO"; default: "PM6")
/// - `max_cycles`: Maximum EF optimization cycles (default: 100)
/// - `grad_rms_tol`: RMS gradient convergence threshold in kcal / (mol * Å) (default: 0.1)
/// - `grad_max_tol`: Maximum gradient component convergence threshold in kcal / (mol * Å) (default: 0.2)
/// - `trust_radius`: Initial P-RFO trust radius in Ångströms (default: 0.1)
/// - `target_mode`: Index of normal mode to follow (0-indexed, default: None -> lowest eigenvalue)
/// - `use_nddo`: Enable full NDDO 22-multipole integrals (default: false)
#[pyfunction]
#[pyo3(signature = (
    atomic_numbers,
    coordinates,
    method = "PM6",
    max_cycles = 100,
    grad_rms_tol = 0.1,
    grad_max_tol = 0.2,
    trust_radius = 0.1,
    target_mode = None,
    use_nddo = true,
))]
pub fn transition_state(
    atomic_numbers: Vec<u8>,
    coordinates: Vec<[f64; 3]>,
    method: Option<&str>,
    max_cycles: Option<usize>,
    grad_rms_tol: Option<f64>,
    grad_max_tol: Option<f64>,
    trust_radius: Option<f64>,
    target_mode: Option<usize>,
    use_nddo: Option<bool>,
) -> PyResult<TransitionStatePyResult> {
    let natoms = atomic_numbers.len();
    if natoms == 0 {
        return Err(PyValueError::new_err("atomic_numbers cannot be empty"));
    }
    if coordinates.len() != natoms {
        return Err(PyValueError::new_err("Coordinate count mismatch"));
    }

    let m_name = method.unwrap_or("PM6");
    let model = get_model(m_name)?;

    let mut total_valence_elecs = 0.0;
    for &z in &atomic_numbers {
        if let Some(p) = model.get_element(z) {
            total_valence_elecs += p.core_charge;
        } else {
            return Err(PyValueError::new_err(format!(
                "Unsupported element Z={} for semi-empirical method '{}'",
                z, m_name
            )));
        }
    }

    let nelec = total_valence_elecs.round() as usize;
    if nelec % 2 != 0 {
        return Err(PyValueError::new_err(format!(
            "Open-shell radical detected ({} valence electrons). Closed-shell RHF requires an even number of valence electrons (requires UHF/ROHF).",
            nelec
        )));
    }

    let use_nddo = use_nddo.unwrap_or(true);

    let mut batch =
        MolecularBatch::new_for_model(atomic_numbers.clone(), &coordinates, model.as_ref());
    let mut scf_ws = ScfWorkspace::allocate(batch.norbs);
    let mut grad_ws = GradientWorkspace::allocate(batch.norbs);
    let mut ef_ws = EigenvectorFollowingWorkspace::allocate(batch.natoms);

    let ts_opts = TransitionStateOptions {
        max_cycles: max_cycles.unwrap_or(100),
        grad_rms_tol: grad_rms_tol.unwrap_or(0.1),
        grad_max_tol: grad_max_tol.unwrap_or(0.2),
        trust_radius: trust_radius.unwrap_or(0.1),
        min_trust_radius: 0.005,
        max_trust_radius: 0.3,
        update_scheme: HessianUpdateScheme::Bofill,
        mode_following: true,
        target_mode,
        opt_mask: None,
        use_nddo,
        hessian_delta: 0.005,
        initial_hessian: None,
    };

    let ts_res = optimize_transition_state(
        &mut batch,
        model.as_ref(),
        &mut scf_ws,
        &mut grad_ws,
        &mut ef_ws,
        &ts_opts,
    );

    let mut final_coords = Vec::with_capacity(natoms);
    for i in 0..natoms {
        final_coords.push([batch.x[i], batch.y[i], batch.z[i]]);
    }

    let final_calc = finalize_calculation_result(
        &mut batch,
        model.as_ref(),
        m_name,
        ConvergedWavefunction::Rhf {
            ws: &scf_ws,
            res: &ts_res.final_scf,
        },
        None,
        false,
        use_nddo,
        0,
        true,
        Some(&mut grad_ws),
    )?;

    Ok(TransitionStatePyResult {
        converged: ts_res.converged,
        cycles: ts_res.cycles,
        final_energy_ev: ts_res.final_energy_ev,
        final_heat_of_formation_kcal: final_calc.heat_of_formation_kcal,
        initial_grad_rms: ts_res.initial_grad_rms,
        final_grad_rms: ts_res.final_grad_rms,
        final_grad_max: ts_res.final_grad_max,
        ts_mode_eigenvalue: ts_res.ts_mode_eigenvalue,
        ts_mode_index: ts_res.ts_mode_index,
        coordinates: final_coords,
        final_result: final_calc,
    })
}

/// Compute Cartesian Hessian, harmonic vibrational frequencies, normal modes, and thermodynamics.
///
/// Parameters:
/// - `atomic_numbers`: list of integer atomic numbers (e.g. `[8, 1, 1]`)
/// - `coordinates`: 3D coordinates in Ångströms (e.g. `[[0.0, 0.0, 0.0], ...]`)
/// - `method`: Semi-empirical Hamiltonian ("PM6", "AM1", "RM1", "PM3", "MNDO"; default: "PM6")
/// - `temperature_k`: Temperature in Kelvin for thermodynamics (default: 298.15 K)
/// - `pressure_atm`: Pressure in standard atmospheres (default: 1.0 atm)
/// - `rotational_symmetry_number`: Rotational symmetry number sigma (e.g. 2 for C2v water; default: 1.0)
/// - `step_size_angstrom`: Finite difference displacement step size in Ångströms (default: 0.005 Å)
/// - `project_external`: Project out 6 translational/rotational external motions via Eckart frame (default: true)
/// - `use_nddo`: Enable full NDDO potential energy surface and second derivatives (default: true)
#[pyfunction]
#[pyo3(signature = (
    atomic_numbers,
    coordinates,
    method = "PM6",
    temperature_k = 298.15,
    pressure_atm = 1.0,
    rotational_symmetry_number = 1.0,
    step_size_angstrom = 0.005,
    project_external = true,
    use_nddo = true,
    custom_masses = None,
    n_threads = None,
))]
pub fn frequencies(
    py: Python<'_>,
    atomic_numbers: Vec<u8>,
    coordinates: Vec<[f64; 3]>,
    method: Option<&str>,
    temperature_k: Option<f64>,
    pressure_atm: Option<f64>,
    rotational_symmetry_number: Option<f64>,
    step_size_angstrom: Option<f64>,
    project_external: Option<bool>,
    use_nddo: Option<bool>,
    custom_masses: Option<Vec<f64>>,
    n_threads: Option<usize>,
) -> PyResult<VibrationalResultPy> {
    let method_str = method.unwrap_or("PM6");
    let model = get_model(method_str)?;

    let natoms = atomic_numbers.len();
    if natoms == 0 {
        return Err(PyValueError::new_err(
            "Molecule must have at least one atom",
        ));
    }
    if coordinates.len() != natoms {
        return Err(PyValueError::new_err(format!(
            "Mismatch between atomic_numbers ({}) and coordinates ({})",
            natoms,
            coordinates.len()
        )));
    }

    let mut total_valence_elecs = 0.0;
    for &z in &atomic_numbers {
        if let Some(p) = model.get_element(z) {
            total_valence_elecs += p.core_charge;
        } else {
            return Err(PyValueError::new_err(format!(
                "Unsupported element Z={} for semi-empirical method '{}'",
                z, method_str
            )));
        }
    }

    let nelec = total_valence_elecs.round() as usize;
    if nelec % 2 != 0 {
        return Err(PyValueError::new_err(format!(
            "Open-shell radical detected ({} valence electrons). Closed-shell RHF requires an even number of valence electrons (requires UHF/ROHF).",
            nelec
        )));
    }

    let use_nddo = use_nddo.unwrap_or(true);

    let mut batch = MolecularBatch::new_for_model(atomic_numbers, &coordinates, model.as_ref());
    let mut ws = ScfWorkspace::allocate(batch.norbs);

    let scf_opts = ScfOptions {
        max_iter: 100,
        energy_tol_ev: 1e-8,
        density_tol: 1e-7,
        use_nddo,
        ..Default::default()
    };

    let hess_opts = HessianOptions {
        delta: step_size_angstrom.unwrap_or(1.0e-3),
        recompute_scf: true,
        use_nddo,
        project_external: project_external.unwrap_or(true),
        temperature_k: temperature_k.unwrap_or(298.15),
        pressure_atm: pressure_atm.unwrap_or(1.0),
        rotational_symmetry_number: rotational_symmetry_number.unwrap_or(1.0),
        custom_masses,
        n_threads: resolve_num_threads(n_threads),
    };

    let res = py.allow_threads(|| {
        compute_hessian_and_frequencies(&mut batch, model.as_ref(), &mut ws, &scf_opts, &hess_opts)
    });

    let normal_modes: Vec<NormalModePy> = res
        .normal_modes
        .into_iter()
        .map(|m| NormalModePy {
            frequency_cm1: m.frequency_cm1,
            reduced_mass_amu: m.reduced_mass_amu,
            force_constant_mdyne_a: m.force_constant_mdyne_a,
            displacements: m.displacements,
        })
        .collect();

    let thermo = ThermodynamicsPy {
        temperature_k: res.thermo.temperature_k,
        pressure_atm: res.thermo.pressure_atm,
        zpve_kcal_mol: res.thermo.zpve_kcal_mol,
        e_vib_cal_mol: res.thermo.e_vib_cal_mol,
        e_rot_cal_mol: res.thermo.e_rot_cal_mol,
        e_trans_cal_mol: res.thermo.e_trans_cal_mol,
        enthalpy_thermal_cal_mol: res.thermo.enthalpy_thermal_cal_mol,
        cv_vib_cal_k_mol: res.thermo.cv_vib_cal_k_mol,
        cv_rot_cal_k_mol: res.thermo.cv_rot_cal_k_mol,
        cp_trans_cal_k_mol: res.thermo.cp_trans_cal_k_mol,
        cp_total_cal_k_mol: res.thermo.cp_total_cal_k_mol,
        entropy_vib_cal_k_mol: res.thermo.entropy_vib_cal_k_mol,
        entropy_rot_cal_k_mol: res.thermo.entropy_rot_cal_k_mol,
        entropy_trans_cal_k_mol: res.thermo.entropy_trans_cal_k_mol,
        entropy_total_cal_k_mol: res.thermo.entropy_total_cal_k_mol,
        gibbs_correction_kcal_mol: res.thermo.gibbs_correction_kcal_mol,
    };

    let is_transition_state = res
        .vibrational_frequencies_cm1
        .first()
        .is_some_and(|&f| f < -10.0);

    let n3 = 3 * natoms;
    let mut cartesian_hessian = vec![vec![0.0; n3]; n3];
    for (r, row) in cartesian_hessian.iter_mut().enumerate() {
        for (c, val) in row.iter_mut().enumerate() {
            *val = res.cartesian_hessian.get(r, c);
        }
    }

    Ok(VibrationalResultPy {
        all_frequencies_cm1: res.all_frequencies_cm1,
        vibrational_frequencies_cm1: res.vibrational_frequencies_cm1,
        normal_modes,
        zpve_kcal_mol: res.zpve_kcal_mol,
        thermo,
        is_transition_state,
        cartesian_hessian,
    })
}

/// Compute Merz-Singh-Kollman atom-centered Electrostatic Potential (ESP) partial charges.
///
/// Parameters:
/// - `atomic_numbers`: list of integer atomic numbers
/// - `coordinates`: 3D Cartesian coordinates in Angstroms
/// - `method`: Semi-empirical Hamiltonian (default: "PM6")
/// - `net_charge`: Molecular net charge constraint (default: 0.0)
/// - `points_per_shell`: Fibonacci sampling points per atom per radial shell (default: 64)
#[pyfunction]
#[pyo3(signature = (
    atomic_numbers,
    coordinates,
    method = "PM6",
    net_charge = 0.0,
    points_per_shell = 64,
    n_threads = None,
))]
pub fn esp_charges(
    py: Python<'_>,
    atomic_numbers: Vec<u8>,
    coordinates: Vec<[f64; 3]>,
    method: Option<&str>,
    net_charge: Option<f64>,
    points_per_shell: Option<usize>,
    n_threads: Option<usize>,
) -> PyResult<EspResultPy> {
    let method_str = method.unwrap_or("PM6");
    let model = get_model(method_str)?;

    let natoms = atomic_numbers.len();
    if natoms == 0 {
        return Err(PyValueError::new_err(
            "Molecule must have at least one atom",
        ));
    }
    if coordinates.len() != natoms {
        return Err(PyValueError::new_err(format!(
            "Mismatch between atomic_numbers ({}) and coordinates ({})",
            natoms,
            coordinates.len()
        )));
    }

    let net_chg = net_charge.unwrap_or(0.0);
    let chg = net_chg.round() as i32;
    let total_valence_elecs: f64 = atomic_numbers
        .iter()
        .filter_map(|&z| model.get_element(z))
        .map(|p| p.core_charge)
        .sum();
    let nelec_signed = total_valence_elecs.round() as i64 - chg as i64;
    let is_open_shell = (nelec_signed % 2) != 0;

    let batch = MolecularBatch::new_for_model(atomic_numbers, &coordinates, model.as_ref());
    let opts = EspOptions {
        shell_multipliers: vec![1.4, 1.6, 1.8, 2.0],
        points_per_shell: points_per_shell.unwrap_or(64),
        net_charge: net_chg,
        n_threads: resolve_num_threads(n_threads),
    };

    let res = py
        .allow_threads(
            || -> Result<mopac_core::properties::esp::EspResult, String> {
                if is_open_shell {
                    let uhf_opts = UhfOptions {
                        multiplicity: 2,
                        charge: chg,
                        max_iter: 120,
                        use_nddo: true,
                        ..Default::default()
                    };
                    let mut uhf_ws = UhfWorkspace::new(batch.norbs);
                    let uhf_res =
                        run_uhf_scf_with_options(&batch, model.as_ref(), &mut uhf_ws, &uhf_opts);
                    if !uhf_res.converged
                        && !uhf_ws.density_tot.data.iter().any(|&x| x.abs() > 1e-6)
                    {
                        return Err(
                            "Base UHF SCF failed to produce valid density for ESP calculation"
                                .to_string(),
                        );
                    }
                    compute_esp_charges(&batch, model.as_ref(), &uhf_ws.density_tot, &opts)
                } else {
                    let (ws, scf_res) = run_converged_rhf_scf(
                        &batch,
                        model.as_ref(),
                        true,
                        None,
                        chg,
                        60,
                        120,
                        1e-7,
                        1e-6,
                        0.0,
                        0.5,
                        false,
                    );
                    if !scf_res.converged && !ws.density.data.iter().any(|&x| x.abs() > 1e-6) {
                        return Err(
                            "Base SCF failed to produce valid density for ESP calculation"
                                .to_string(),
                        );
                    }

                    compute_esp_charges(&batch, model.as_ref(), &ws.density, &opts)
                }
            },
        )
        .map_err(PyValueError::new_err)?;

    Ok(EspResultPy {
        charges: res.charges,
        dipole_debye: res.dipole_debye,
        dipole_magnitude_debye: res.dipole_magnitude_debye,
        rms_error_ev: res.rms_error_ev,
        num_grid_points: res.num_grid_points,
    })
}

/// Trace Intrinsic Reaction Coordinate (IRC) path from a transition state.
///
/// Parameters:
/// - `atomic_numbers`: list of integer atomic numbers (e.g. `[7, 1, 1, 1]`)
/// - `coordinates`: 3D coordinates in Ångströms of the transition state
/// - `method`: Semi-empirical Hamiltonian ("PM6", "AM1", "RM1", "PM3", "MNDO"; default: "PM6")
/// - `step_size`: Path arc length step size in amu^(1/2) * Å (default: 0.1)
/// - `max_points`: Maximum number of reaction path points per direction (default: 50)
/// - `direction`: Path direction: "both", "forward", or "reverse" (default: "both")
/// - `use_nddo`: Enable full NDDO potential energy surface (default: true)
#[pyfunction]
#[pyo3(signature = (
    atomic_numbers,
    coordinates,
    method = None,
    step_size = None,
    max_points = None,
    direction = None,
    use_nddo = None,
))]
pub fn irc(
    atomic_numbers: Vec<u8>,
    coordinates: Vec<[f64; 3]>,
    method: Option<&str>,
    step_size: Option<f64>,
    max_points: Option<usize>,
    direction: Option<&str>,
    use_nddo: Option<bool>,
) -> PyResult<IrcPyResult> {
    let natoms = atomic_numbers.len();
    if natoms == 0 {
        return Err(PyValueError::new_err("atomic_numbers cannot be empty"));
    }
    if coordinates.len() != natoms {
        return Err(PyValueError::new_err(format!(
            "Mismatch between atomic_numbers ({}) and coordinates ({})",
            natoms,
            coordinates.len()
        )));
    }

    let m_name = method.unwrap_or("PM6");
    let model = get_model(m_name)?;

    let irc_dir = match direction.unwrap_or("both").to_lowercase().as_str() {
        "forward" | "fwd" => IrcDirection::Forward,
        "reverse" | "rev" => IrcDirection::Reverse,
        "both" => IrcDirection::Both,
        other => {
            return Err(PyValueError::new_err(format!(
                "Unknown IRC direction '{}'. Supported: 'both', 'forward', 'reverse'",
                other
            )));
        }
    };

    let mut batch = MolecularBatch::new_for_model(atomic_numbers, &coordinates, model.as_ref());
    let mut scf_ws = ScfWorkspace::allocate(batch.norbs);
    let mut grad_ws = GradientWorkspace::allocate(batch.norbs);
    let mut irc_ws = IrcWorkspace::allocate(&batch);

    let opts = IrcOptions {
        step_size: step_size.unwrap_or(0.1),
        max_points: max_points.unwrap_or(50),
        corrector_max_iter: 25,
        corrector_tol: 1e-4,
        grad_rms_tol: 0.05,
        energy_increase_tol: 0.02,
        direction: irc_dir,
        use_nddo: use_nddo.unwrap_or(true),
        transition_vector: None,
    };

    let res = trace_intrinsic_reaction_coordinate(
        &mut batch,
        model.as_ref(),
        &mut scf_ws,
        &mut grad_ws,
        &mut irc_ws,
        &opts,
    );

    let points = res
        .points
        .into_iter()
        .map(|p| IrcPointPy {
            path_coordinate: p.path_coordinate,
            energy_ev: p.energy_ev,
            heat_of_formation_kcal: p.heat_of_formation_kcal,
            coordinates: p.coordinates,
            cartesian_gradient_rms: p.cartesian_gradient_rms,
            mass_weighted_gradient_rms: p.mass_weighted_gradient_rms,
        })
        .collect();

    Ok(IrcPyResult {
        points,
        ts_point_index: res.ts_point_index,
        forward_converged: res.forward_converged,
        reverse_converged: res.reverse_converged,
    })
}

/// Run Dynamic Reaction Coordinate (DRC) / Born-Oppenheimer Molecular Dynamics.
///
/// Parameters:
/// - `atomic_numbers`: list of integer atomic numbers (e.g. `[7, 7]`)
/// - `coordinates`: 3D coordinates in Ångströms
/// - `method`: Semi-empirical Hamiltonian ("PM6", "AM1", "RM1", "PM3", "MNDO"; default: "PM6")
/// - `time_step_fs`: Integrator time step in femtoseconds (default: 0.5 fs)
/// - `total_steps`: Number of MD integration steps (default: 500)
/// - `ensemble`: Thermodynamic ensemble: "nve" or "nvt" (default: "nve")
/// - `temperature_k`: Target temperature in Kelvin for NVT ensemble (default: 298.15 K)
/// - `berendsen_tau_fs`: Berendsen thermostat coupling constant in femtoseconds (default: 100.0 fs)
/// - `recording_interval`: Stride interval for saving trajectory frames (default: 1)
/// - `use_nddo`: Enable full NDDO potential energy surface (default: true)
#[pyfunction]
#[pyo3(signature = (
    atomic_numbers,
    coordinates,
    method = None,
    time_step_fs = None,
    total_steps = None,
    ensemble = None,
    temperature_k = None,
    berendsen_tau_fs = None,
    recording_interval = None,
    use_nddo = None,
))]
pub fn drc(
    atomic_numbers: Vec<u8>,
    coordinates: Vec<[f64; 3]>,
    method: Option<&str>,
    time_step_fs: Option<f64>,
    total_steps: Option<usize>,
    ensemble: Option<&str>,
    temperature_k: Option<f64>,
    berendsen_tau_fs: Option<f64>,
    recording_interval: Option<usize>,
    use_nddo: Option<bool>,
) -> PyResult<DrcPyResult> {
    let natoms = atomic_numbers.len();
    if natoms == 0 {
        return Err(PyValueError::new_err("atomic_numbers cannot be empty"));
    }
    if coordinates.len() != natoms {
        return Err(PyValueError::new_err(format!(
            "Mismatch between atomic_numbers ({}) and coordinates ({})",
            natoms,
            coordinates.len()
        )));
    }

    let m_name = method.unwrap_or("PM6");
    let model = get_model(m_name)?;

    let target_t = temperature_k.unwrap_or(298.15);
    let (drc_ensemble, init_vel) = match ensemble.unwrap_or("nve").to_lowercase().as_str() {
        "nve" => (DrcEnsemble::Nve, InitialVelocities::Zero),
        "nvt" => (
            DrcEnsemble::Nvt,
            InitialVelocities::MaxwellBoltzmann {
                temperature_k: target_t,
                seed: None,
            },
        ),
        other => {
            return Err(PyValueError::new_err(format!(
                "Unknown DRC ensemble '{}'. Supported: 'nve', 'nvt'",
                other
            )));
        }
    };

    let mut batch = MolecularBatch::new_for_model(atomic_numbers, &coordinates, model.as_ref());
    let mut scf_ws = ScfWorkspace::allocate(batch.norbs);
    let mut grad_ws = GradientWorkspace::allocate(batch.norbs);
    let mut drc_ws = DrcWorkspace::allocate(&batch);

    let opts = DrcOptions {
        time_step_fs: time_step_fs.unwrap_or(0.5),
        total_steps: total_steps.unwrap_or(500),
        ensemble: drc_ensemble,
        target_temperature_k: target_t,
        berendsen_tau_fs: berendsen_tau_fs.unwrap_or(100.0),
        recording_interval: recording_interval.unwrap_or(1),
        initial_velocities: init_vel,
        use_nddo: use_nddo.unwrap_or(true),
        scf_energy_tol: 1e-8,
        scf_density_tol: 1e-7,
        ..Default::default()
    };

    let res = run_dynamic_reaction_coordinate(
        &mut batch,
        model.as_ref(),
        &mut scf_ws,
        &mut grad_ws,
        &mut drc_ws,
        &opts,
    );

    let frames = res
        .frames
        .into_iter()
        .map(|f| DrcFramePy {
            step: f.step,
            time_fs: f.time_fs,
            potential_energy_ev: f.potential_energy_ev,
            kinetic_energy_ev: f.kinetic_energy_ev,
            total_energy_ev: f.total_energy_ev,
            temperature_k: f.temperature_k,
            coordinates: f.coordinates,
            velocities: f.velocities,
            forces: f.forces,
        })
        .collect();

    Ok(DrcPyResult {
        frames,
        initial_energy_ev: res.initial_energy_ev,
        final_energy_ev: res.final_energy_ev,
        energy_drift_ev_per_ps: res.energy_drift_ev_per_ps,
        max_energy_drift_ev: res.max_energy_drift_ev,
        average_temperature_k: res.average_temperature_k,
    })
}

/// Locate a transition state between two geometries using two-ended SADDLE reaction search.
///
/// Port of canonical OpenMOPAC `react1.F90`.
///
/// Parameters:
/// - `atomic_numbers`: list of integer atomic numbers (e.g. `[7, 1, 1, 1]`)
/// - `reactant_coords`: 3D coordinates in Angstroms of the reactant state
/// - `product_coords`: 3D coordinates in Angstroms of the product state
/// - `method`: Semi-empirical Hamiltonian ("PM6", "AM1", "RM1", "PM3", "MNDO"; default: "PM6")
/// - `max_cycles`: Maximum SADDLE macro stepping cycles (default: 60)
/// - `step_size`: Distance decrement step size in Angstroms (default: 0.10)
/// - `convergence_distance`: Endpoint convergence distance in Angstroms (default: 0.12)
/// - `inner_max_steps`: Maximum transverse relaxation steps per cycle (default: 12)
/// - `inner_grad_tol`: RMS gradient tolerance for transverse relaxation in kcal/(mol*A) (default: 3.0)
/// - `use_nddo`: Enable full NDDO multipole integrals (default: true)
/// - `refine_with_ts`: Refine candidate TS with eigenvector-following Baker P-RFO (default: true)
#[pyfunction]
#[pyo3(signature = (
    atomic_numbers,
    reactant_coords,
    product_coords,
    method = None,
    max_cycles = None,
    step_size = None,
    convergence_distance = None,
    inner_max_steps = None,
    inner_grad_tol = None,
    use_nddo = None,
    refine_with_ts = None,
))]
pub fn saddle(
    atomic_numbers: Vec<u8>,
    reactant_coords: Vec<[f64; 3]>,
    product_coords: Vec<[f64; 3]>,
    method: Option<&str>,
    max_cycles: Option<usize>,
    step_size: Option<f64>,
    convergence_distance: Option<f64>,
    inner_max_steps: Option<usize>,
    inner_grad_tol: Option<f64>,
    use_nddo: Option<bool>,
    refine_with_ts: Option<bool>,
) -> PyResult<SaddlePyResult> {
    let natoms = atomic_numbers.len();
    if natoms == 0 {
        return Err(PyValueError::new_err("atomic_numbers cannot be empty"));
    }
    if reactant_coords.len() != natoms {
        return Err(PyValueError::new_err(format!(
            "Mismatch between atomic_numbers ({}) and reactant_coords ({})",
            natoms,
            reactant_coords.len()
        )));
    }
    if product_coords.len() != natoms {
        return Err(PyValueError::new_err(format!(
            "Mismatch between atomic_numbers ({}) and product_coords ({})",
            natoms,
            product_coords.len()
        )));
    }

    let m_name = method.unwrap_or("PM6");
    let model = get_model(m_name)?;

    let opts = SaddleOptions {
        max_cycles: max_cycles.unwrap_or(60),
        step_size: step_size.unwrap_or(0.10),
        convergence_distance: convergence_distance.unwrap_or(0.12),
        inner_max_steps: inner_max_steps.unwrap_or(12),
        inner_grad_tol: inner_grad_tol.unwrap_or(3.0),
        use_nddo: use_nddo.unwrap_or(true),
        refine_with_ts: refine_with_ts.unwrap_or(true),
    };

    let (saddle_res, ts_state) = run_saddle_with_state(
        atomic_numbers.clone(),
        &reactant_coords,
        &product_coords,
        model.as_ref(),
        &opts,
    );

    let final_calc = match ts_state {
        Some((mut ts_batch, ts_scf_ws, ts_scf)) => finalize_calculation_result(
            &mut ts_batch,
            model.as_ref(),
            m_name,
            ConvergedWavefunction::Rhf {
                ws: &ts_scf_ws,
                res: &ts_scf,
            },
            None,
            false,
            opts.use_nddo,
            0,
            true,
            None,
        )?,
        None => run_calculation_internal(
            &atomic_numbers,
            &saddle_res.transition_state_coordinates,
            m_name,
            None,
            None,
            false,
            opts.use_nddo,
            60,
            1e-7,
            1e-6,
            0.0,
            0.5,
            false,
            None,
            None,
            None,
            true,
        )?,
    };

    let py_traj: Vec<SaddlePointPy> = saddle_res
        .trajectory
        .into_iter()
        .map(|pt| SaddlePointPy {
            cycle: pt.cycle,
            moving_structure: pt.moving_structure,
            distance: pt.distance,
            heat_of_formation_kcal: pt.heat_of_formation_kcal,
            total_energy_ev: pt.total_energy_ev,
            grad_rms: pt.grad_rms,
            coordinates: pt.coordinates,
        })
        .collect();

    let py_ts_refinement = saddle_res
        .ts_refinement
        .map(|ts_res| TransitionStatePyResult {
            converged: ts_res.converged,
            cycles: ts_res.cycles,
            final_energy_ev: ts_res.final_energy_ev,
            final_heat_of_formation_kcal: ts_res.heat_of_formation_kcal,
            initial_grad_rms: ts_res.initial_grad_rms,
            final_grad_rms: ts_res.final_grad_rms,
            final_grad_max: ts_res.final_grad_max,
            ts_mode_eigenvalue: ts_res.ts_mode_eigenvalue,
            ts_mode_index: ts_res.ts_mode_index,
            coordinates: saddle_res.transition_state_coordinates.clone(),
            final_result: final_calc.clone(),
        });

    Ok(SaddlePyResult {
        converged: saddle_res.converged,
        num_cycles: saddle_res.num_cycles,
        final_distance: saddle_res.final_distance,
        transition_state_coordinates: saddle_res.transition_state_coordinates,
        transition_state_energy_ev: saddle_res.transition_state_energy_ev,
        transition_state_heat_of_formation_kcal: saddle_res.transition_state_heat_of_formation_kcal,
        barrier_forward_kcal: saddle_res.barrier_forward_kcal,
        barrier_reverse_kcal: saddle_res.barrier_reverse_kcal,
        trajectory: py_traj,
        final_result: final_calc,
        ts_refinement: py_ts_refinement,
    })
}

/// Single CI electronic state result exposed to Python.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct CiStatePy {
    /// State index (1-indexed)
    pub root: usize,
    /// Absolute CI energy eigenvalue in eV
    pub energy_ev: f64,
    /// Excitation energy relative to ground state in eV
    pub excitation_energy_ev: f64,
    /// Excitation energy in cm^-1
    pub excitation_energy_cm1: f64,
    /// Absorption wavelength in nm
    pub wavelength_nm: f64,
    /// Spin multiplicity (1=Singlet, 2=Doublet, 3=Triplet)
    pub multiplicity: usize,
    /// Spin label
    pub spin_label: String,
    /// S^2 expectation value
    pub s_squared: f64,
    /// Transition dipole moment [x, y, z] in Debye
    pub transition_dipole_debye: [f64; 3],
    /// Total transition dipole magnitude in Debye
    pub dipole_strength_debye: f64,
    /// Polarization in Angstroms^2 [x, y, z]
    pub polarization_angstrom2: [f64; 3],
    /// Dimensionless oscillator strength
    pub oscillator_strength: f64,
}

/// Complete MECI calculation result exposed to Python.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct MeciPyResult {
    /// All computed CI states
    pub states: Vec<CiStatePy>,
    /// Number of microstates
    pub num_microstates: usize,
    /// Target root index (1-indexed)
    pub target_root: usize,
    /// CI energy correction in eV
    pub ci_energy_correction_ev: f64,
    /// Total electronic energy in eV
    pub electronic_energy_ev: f64,
    /// Total energy in eV
    pub total_energy_ev: f64,
    /// Heat of formation in kcal/mol
    pub heat_of_formation_kcal: f64,
    /// Cartesian nuclear gradients for the target root in kcal/(mol * A)
    pub gradients_kcal_mol_angstrom: Vec<[f64; 3]>,
}

/// Simulated UV-Vis spectrum exposed to Python.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct UvVisSpectrumPy {
    /// Wavelength grid in nm
    pub wavelengths_nm: Vec<f64>,
    /// Molar extinction coefficients in L/(mol*cm)
    pub extinction_coefficients: Vec<f64>,
    /// Peak absorption wavelength in nm
    pub lambda_max_nm: f64,
    /// Maximum extinction coefficient
    pub epsilon_max: f64,
}

fn run_meci_from_scf(
    batch: &mut MolecularBatch,
    model: &dyn ParameterModel,
    scf_ws: &ScfWorkspace,
    scf_res: &ScfResult,
    n_occ: usize,
    active_orbitals: Option<usize>,
    target_root: Option<usize>,
    nddo: bool,
) -> PyResult<MeciPyResult> {
    let natoms = batch.natoms;
    let n_orbs = active_orbitals.unwrap_or(2);
    let n_occ_active = n_orbs.div_ceil(2);
    if n_occ < n_occ_active {
        return Err(PyValueError::new_err(format!(
            "Not enough occupied orbitals ({}) for active space size {}",
            n_occ, n_orbs
        )));
    }
    let start_mo = n_occ - n_occ_active;
    if start_mo + n_orbs > batch.norbs {
        return Err(PyValueError::new_err(format!(
            "Active space [{}, {}) exceeds orbital count {}",
            start_mo,
            start_mo + n_orbs,
            batch.norbs
        )));
    }

    let active_space = CiActiveSpace::new(n_orbs, n_orbs);
    let options = MeciOptions {
        active_space,
        target_root: target_root.unwrap_or(1),
        spin_target: None,
        use_nddo: nddo,
    };

    let active_mo_indices: Vec<usize> = (start_mo..start_mo + n_orbs).collect();
    let max_microstates = 100;
    let mut meci_ws = MeciWorkspace::allocate(n_orbs, max_microstates);

    let mut meci_res = run_meci(
        batch,
        model,
        &scf_ws.eigenvectors,
        &scf_ws.eigenvalues,
        scf_res.electronic_energy_ev,
        scf_res.total_energy_ev,
        &options,
        &mut meci_ws,
    );

    compute_transition_dipoles_and_oscillator_strengths(
        batch,
        model,
        &scf_ws.eigenvectors,
        &active_mo_indices,
        &mut meci_res,
    );

    let states: Vec<CiStatePy> = meci_res
        .states
        .iter()
        .map(|s| CiStatePy {
            root: s.root,
            energy_ev: s.energy_ev,
            excitation_energy_ev: s.excitation_energy_ev,
            excitation_energy_cm1: s.excitation_energy_cm1,
            wavelength_nm: s.wavelength_nm,
            multiplicity: s.spin.multiplicity,
            spin_label: s.spin.label.to_string(),
            s_squared: s.spin.s_squared,
            transition_dipole_debye: s.transition_dipole_debye,
            dipole_strength_debye: s.dipole_strength_debye,
            polarization_angstrom2: s.polarization_angstrom2,
            oscillator_strength: s.oscillator_strength,
        })
        .collect();

    let mut grad_ws = GradientWorkspace::allocate(batch.norbs);
    let mut grads_ev = vec![[0.0f64; 3]; natoms];
    mopac_core::ci::compute_meci_nuclear_gradients(
        batch,
        model,
        &meci_res.state_density,
        &mut grad_ws,
        &mut grads_ev,
        nddo,
    );
    let gradients_kcal_mol_angstrom: Vec<[f64; 3]> = grads_ev
        .iter()
        .map(|g| {
            [
                g[0] * EV_TO_KCAL_MOL,
                g[1] * EV_TO_KCAL_MOL,
                g[2] * EV_TO_KCAL_MOL,
            ]
        })
        .collect();

    Ok(MeciPyResult {
        states,
        num_microstates: meci_res.microstates.len(),
        target_root: meci_res.target_root,
        ci_energy_correction_ev: meci_res.ci_energy_correction_ev,
        electronic_energy_ev: meci_res.electronic_energy_ev,
        total_energy_ev: meci_res.total_energy_ev,
        heat_of_formation_kcal: meci_res.heat_of_formation_kcal,
        gradients_kcal_mol_angstrom,
    })
}

/// Run Multi-Electron Configuration Interaction (MECI) excited state calculation.
///
/// Parameters:
/// - `atomic_numbers`: list of integer atomic numbers
/// - `coordinates`: 3D coordinates in Angstroms
/// - `method`: Semi-empirical Hamiltonian (default: "PM6")
/// - `active_orbitals`: Number of active orbitals (default: 2)
/// - `target_root`: Target root state, 1-indexed (default: 1 = ground state)
/// - `use_nddo`: Enable full NDDO integrals (default: true)
#[pyfunction]
#[pyo3(signature = (
    atomic_numbers,
    coordinates,
    method = "PM6",
    active_orbitals = 2,
    target_root = 1,
    use_nddo = true
))]
pub fn meci(
    atomic_numbers: Vec<u8>,
    coordinates: Vec<[f64; 3]>,
    method: Option<&str>,
    active_orbitals: Option<usize>,
    target_root: Option<usize>,
    use_nddo: Option<bool>,
) -> PyResult<MeciPyResult> {
    let natoms = atomic_numbers.len();
    if natoms == 0 {
        return Err(PyValueError::new_err("atomic_numbers cannot be empty"));
    }
    if coordinates.len() != natoms {
        return Err(PyValueError::new_err("Coordinate count mismatch"));
    }

    let model = get_model(method.unwrap_or("PM6"))?;
    let mut batch = MolecularBatch::new_for_model(atomic_numbers, &coordinates, model.as_ref());
    let mut scf_ws = ScfWorkspace::allocate(batch.norbs);
    let nddo = use_nddo.unwrap_or(true);

    let scf_opts = ScfOptions {
        use_nddo: nddo,
        ..ScfOptions::default()
    };
    let scf_res = run_rhf_scf_with_options(&batch, model.as_ref(), &mut scf_ws, &scf_opts);
    if !scf_res.converged {
        return Err(PyValueError::new_err("SCF did not converge"));
    }

    let n_occ = compute_net_occupied_count(&batch, model.as_ref(), 0);
    run_meci_from_scf(
        &mut batch,
        model.as_ref(),
        &scf_ws,
        &scf_res,
        n_occ,
        active_orbitals,
        target_root,
        nddo,
    )
}

/// Simulate UV-Vis electronic absorption spectrum from CI states.
///
/// Parameters:
/// - `atomic_numbers`: list of integer atomic numbers
/// - `coordinates`: 3D coordinates in Angstroms
/// - `method`: Semi-empirical Hamiltonian (default: "PM6")
/// - `active_orbitals`: Number of active orbitals (default: 2)
/// - `min_wavelength_nm`: Minimum wavelength in nm (default: 100.0)
/// - `max_wavelength_nm`: Maximum wavelength in nm (default: 800.0)
/// - `step_nm`: Wavelength step size in nm (default: 1.0)
/// - `fwhm_nm`: Gaussian broadening FWHM in nm (default: 20.0)
/// - `use_nddo`: Enable full NDDO integrals (default: true)
#[pyfunction]
#[pyo3(signature = (
    atomic_numbers,
    coordinates,
    method = "PM6",
    active_orbitals = 2,
    min_wavelength_nm = 100.0,
    max_wavelength_nm = 800.0,
    step_nm = 1.0,
    fwhm_nm = 20.0,
    use_nddo = true
))]
pub fn uv_vis_spectrum(
    atomic_numbers: Vec<u8>,
    coordinates: Vec<[f64; 3]>,
    method: Option<&str>,
    active_orbitals: Option<usize>,
    min_wavelength_nm: Option<f64>,
    max_wavelength_nm: Option<f64>,
    step_nm: Option<f64>,
    fwhm_nm: Option<f64>,
    use_nddo: Option<bool>,
) -> PyResult<UvVisSpectrumPy> {
    // Run MECI first to get CI states
    let meci_res = meci(
        atomic_numbers,
        coordinates,
        method,
        active_orbitals,
        Some(1),
        use_nddo,
    )?;

    // Convert back to CiState-like data for spectrum simulation
    // We can directly use the oscillator strengths and wavelengths from CiStatePy
    let min_wl = min_wavelength_nm.unwrap_or(100.0);
    let max_wl = max_wavelength_nm.unwrap_or(800.0);
    let step = step_nm.unwrap_or(1.0);
    let fwhm = fwhm_nm.unwrap_or(20.0);

    // Build lightweight CiState vec for spectrum simulation
    use mopac_core::ci::meci::{CiState, StateSpin};
    let ci_states: Vec<CiState> = meci_res
        .states
        .iter()
        .map(|s| CiState {
            root: s.root,
            energy_ev: s.energy_ev,
            excitation_energy_ev: s.excitation_energy_ev,
            excitation_energy_cm1: s.excitation_energy_cm1,
            wavelength_nm: s.wavelength_nm,
            spin: StateSpin {
                s_squared: s.s_squared,
                s: ((1.0 + 4.0 * s.s_squared).sqrt() - 1.0) / 2.0,
                multiplicity: s.multiplicity,
                label: match s.multiplicity {
                    1 => "Singlet",
                    2 => "Doublet",
                    3 => "Triplet",
                    _ => "Unknown",
                },
            },
            transition_dipole_debye: s.transition_dipole_debye,
            dipole_strength_debye: s.dipole_strength_debye,
            polarization_angstrom2: s.polarization_angstrom2,
            oscillator_strength: s.oscillator_strength,
            eigenvector: Vec::new(),
        })
        .collect();

    let spectrum = simulate_uv_vis_spectrum(&ci_states, min_wl, max_wl, step, fwhm);

    Ok(UvVisSpectrumPy {
        wavelengths_nm: spectrum.wavelengths_nm,
        extinction_coefficients: spectrum.extinction_coefficients,
        lambda_max_nm: spectrum.lambda_max_nm,
        epsilon_max: spectrum.epsilon_max,
    })
}

/// Object-oriented MOPAC Calculator class compatible with PyTorch / RDKit / ASE workflows.
#[pyclass]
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
        use_gpu = false
    ))]
    fn new(
        method: Option<&str>,
        use_nddo: Option<bool>,
        cosmo_eps: Option<f64>,
        dispersion: Option<&str>,
        h_bonds: Option<bool>,
        max_iter: Option<usize>,
        use_gpu: Option<bool>,
    ) -> Self {
        Self {
            method: method.unwrap_or("PM6").to_string(),
            use_nddo: use_nddo.unwrap_or(true),
            cosmo_eps,
            dispersion: dispersion.map(|s| s.to_string()),
            h_bonds: h_bonds.unwrap_or(false),
            max_iter: max_iter.unwrap_or(60),
            use_gpu: use_gpu.unwrap_or(false),
        }
    }

    /// Calculate energy, gradients, dipole, and charges for a given molecule.
    #[pyo3(signature = (
        atomic_numbers,
        coordinates,
        use_gpu = None,
        compute_gradients = true,
        charge = None,
        uhf = None,
        multiplicity = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn calculate(
        &self,
        atomic_numbers: Vec<u8>,
        coordinates: Vec<[f64; 3]>,
        use_gpu: Option<bool>,
        compute_gradients: Option<bool>,
        charge: Option<i32>,
        uhf: Option<bool>,
        multiplicity: Option<usize>,
    ) -> PyResult<CalculationResult> {
        run_calculation_internal(
            &atomic_numbers,
            &coordinates,
            &self.method,
            self.cosmo_eps,
            self.dispersion.as_deref(),
            self.h_bonds,
            self.use_nddo,
            self.max_iter,
            1e-7,
            1e-6,
            0.0,
            0.5,
            use_gpu.unwrap_or(self.use_gpu),
            uhf,
            multiplicity,
            charge,
            compute_gradients.unwrap_or(true),
        )
    }

    /// Optimize geometry for a given molecule.
    #[pyo3(signature = (
        atomic_numbers,
        coordinates,
        max_cycles = 100,
        charge = None,
        uhf = None,
        multiplicity = None
    ))]
    fn optimize(
        &self,
        atomic_numbers: Vec<u8>,
        coordinates: Vec<[f64; 3]>,
        max_cycles: Option<usize>,
        charge: Option<i32>,
        uhf: Option<bool>,
        multiplicity: Option<usize>,
    ) -> PyResult<OptimizationPyResult> {
        optimize(
            atomic_numbers,
            coordinates,
            Some(&self.method),
            max_cycles,
            Some(1.0),
            Some(2.0),
            Some(self.use_nddo),
            self.cosmo_eps,
            uhf,
            multiplicity,
            charge,
        )
    }

    /// Compute harmonic vibrational frequencies, normal modes, and thermodynamics.
    #[pyo3(signature = (atomic_numbers, coordinates, temperature_k = 298.15, pressure_atm = 1.0, rotational_symmetry_number = 1.0, custom_masses = None, n_threads = None))]
    fn frequencies(
        &self,
        py: Python<'_>,
        atomic_numbers: Vec<u8>,
        coordinates: Vec<[f64; 3]>,
        temperature_k: Option<f64>,
        pressure_atm: Option<f64>,
        rotational_symmetry_number: Option<f64>,
        custom_masses: Option<Vec<f64>>,
        n_threads: Option<usize>,
    ) -> PyResult<VibrationalResultPy> {
        frequencies(
            py,
            atomic_numbers,
            coordinates,
            Some(self.method.as_str()),
            temperature_k,
            pressure_atm,
            rotational_symmetry_number,
            Some(0.005),
            Some(true),
            Some(self.use_nddo),
            custom_masses,
            n_threads,
        )
    }

    /// Generate a bundle of Gaussian Cube (.cube) volumetric files for density and molecular orbitals.
    #[pyo3(signature = (atomic_numbers, coordinates, orbitals = None, include_density = true, padding_angstrom = 3.0, resolution_angstrom = 0.35, n_threads = None, use_gpu = None))]
    fn generate_cubes_bundle(
        &self,
        py: Python<'_>,
        atomic_numbers: Vec<u8>,
        coordinates: Vec<Vec<f64>>,
        orbitals: Option<Vec<String>>,
        include_density: Option<bool>,
        padding_angstrom: Option<f64>,
        resolution_angstrom: Option<f64>,
        n_threads: Option<usize>,
        use_gpu: Option<bool>,
    ) -> PyResult<std::collections::HashMap<String, String>> {
        generate_cubes_bundle(
            py,
            atomic_numbers,
            coordinates,
            &self.method,
            orbitals,
            include_density,
            padding_angstrom,
            resolution_angstrom,
            n_threads,
            Some(use_gpu.unwrap_or(self.use_gpu)),
            Some(0),
            self.cosmo_eps,
        )
    }

    /// Export complete visualization bundle for Mol* in a single unified SCF pass.
    ///
    /// Generates:
    /// - PDB with affine B-factor [10.0, 90.0]
    /// - mmCIF with partial charges
    /// - MolViewSpec JSON session (.mvs.json)
    /// - Volumetric Gaussian Cubes (HOMO, LUMO, Density)
    #[pyo3(signature = (
        atomic_numbers,
        coordinates,
        output_prefix = "molecule",
        orbitals = None,
        include_density = true,
        surface_opacity = 0.35,
        padding_angstrom = 3.0,
        resolution_angstrom = 0.35,
        n_threads = None,
        use_gpu = None,
        charge = 0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn export_molstar_bundle(
        &self,
        py: Python<'_>,
        atomic_numbers: Vec<u8>,
        coordinates: Vec<Vec<f64>>,
        output_prefix: Option<&str>,
        orbitals: Option<Vec<String>>,
        include_density: Option<bool>,
        surface_opacity: Option<f64>,
        padding_angstrom: Option<f64>,
        resolution_angstrom: Option<f64>,
        n_threads: Option<usize>,
        use_gpu: Option<bool>,
        charge: Option<i32>,
    ) -> PyResult<std::collections::HashMap<String, String>> {
        let prefix = output_prefix.unwrap_or("molecule");
        let natoms = atomic_numbers.len();
        if coordinates.len() != natoms {
            return Err(PyValueError::new_err(
                "Mismatch between atomic_numbers and coordinates length",
            ));
        }
        let coords_3d = parse_coords_matrix(&coordinates)?;
        let model = get_model(&self.method)?;
        let batch =
            MolecularBatch::new_for_model(atomic_numbers.clone(), &coords_3d, model.as_ref());
        let chg = charge.unwrap_or(0);
        let nocc = compute_net_occupied_count(&batch, model.as_ref(), chg);

        let requested_orbitals =
            orbitals.unwrap_or_else(|| vec!["HOMO".to_string(), "LUMO".to_string()]);
        let mut parsed_targets = Vec::with_capacity(requested_orbitals.len());
        for orb_str in requested_orbitals {
            let idx = parse_orbital_label(&orb_str, nocc, batch.norbs)?;
            parsed_targets.push((orb_str, idx));
        }

        let do_density = include_density.unwrap_or(true);
        let gpu = use_gpu.unwrap_or(self.use_gpu);
        let config = mopac_core::export::cube::CubeGridConfig {
            padding_angstrom: padding_angstrom.unwrap_or(3.0),
            resolution_angstrom: resolution_angstrom.unwrap_or(0.35),
            n_threads: resolve_num_threads(n_threads),
        };
        let cosmo = self.cosmo_eps.map(|eps| CosmoParams {
            epsilon: eps,
            ..Default::default()
        });

        let (mut bundle, charges) = py
            .allow_threads(
                || -> Result<(std::collections::HashMap<String, String>, Vec<f64>), &'static str> {
                    let wf = solve_property_wavefunction(
                        &batch,
                        model.as_ref(),
                        self.use_nddo,
                        cosmo,
                        chg,
                        self.max_iter.max(60),
                        gpu,
                    );
                    if !wf.has_valid_density() {
                        return Err("SCF failed to produce valid density for Mol* export");
                    }
                    let bundle = render_cubes_bundle_from_state(
                        &batch,
                        model.as_ref(),
                        wf.density(),
                        wf.eigenvectors(),
                        wf.eigenvalues(),
                        &parsed_targets,
                        do_density,
                        &config,
                        gpu,
                    );
                    let net_charges = wf.net_charges(&batch, model.as_ref());
                    Ok((bundle, net_charges))
                },
            )
            .map_err(PyValueError::new_err)?;

        let pdb_str = mopac_core::export::export_molstar_pdb(
            &atomic_numbers,
            &coords_3d,
            &charges,
            Some(0.6),
        )
        .map_err(PyValueError::new_err)?;
        let pdb_filename = format!("{}_molstar.pdb", prefix);
        bundle.insert(pdb_filename.clone(), pdb_str);

        let cif_str = mopac_core::export::export_mmcif_with_charges(
            &atomic_numbers,
            &coords_3d,
            &charges,
            Some(prefix),
        )
        .map_err(PyValueError::new_err)?;
        let cif_filename = format!("{}.cif", prefix);
        bundle.insert(cif_filename, cif_str);

        let mvs_str = mopac_core::export::export_mvs_session(
            &pdb_filename,
            "pdb",
            surface_opacity.unwrap_or(0.35),
        )
        .map_err(PyValueError::new_err)?;
        let mvs_filename = format!("{}_session.mvs.json", prefix);
        bundle.insert(mvs_filename, mvs_str);

        Ok(bundle)
    }

    /// Generate total electron density Gaussian Cube (.cube) string.
    #[pyo3(signature = (atomic_numbers, coordinates, padding_angstrom = 3.0, resolution_angstrom = 0.35, n_threads = None, use_gpu = None))]
    fn generate_density_cube(
        &self,
        py: Python<'_>,
        atomic_numbers: Vec<u8>,
        coordinates: Vec<Vec<f64>>,
        padding_angstrom: Option<f64>,
        resolution_angstrom: Option<f64>,
        n_threads: Option<usize>,
        use_gpu: Option<bool>,
    ) -> PyResult<String> {
        generate_density_cube(
            py,
            atomic_numbers,
            coordinates,
            &self.method,
            padding_angstrom.unwrap_or(3.0),
            resolution_angstrom.unwrap_or(0.35),
            n_threads,
            Some(use_gpu.unwrap_or(self.use_gpu)),
            Some(0),
            self.cosmo_eps,
        )
    }

    /// Generate specific molecular orbital Gaussian Cube (.cube) string.
    #[pyo3(signature = (atomic_numbers, coordinates, orbital_index = None, padding_angstrom = 3.0, resolution_angstrom = 0.35, n_threads = None, use_gpu = None))]
    fn generate_orbital_cube(
        &self,
        py: Python<'_>,
        atomic_numbers: Vec<u8>,
        coordinates: Vec<Vec<f64>>,
        orbital_index: Option<usize>,
        padding_angstrom: Option<f64>,
        resolution_angstrom: Option<f64>,
        n_threads: Option<usize>,
        use_gpu: Option<bool>,
    ) -> PyResult<String> {
        generate_orbital_cube(
            py,
            atomic_numbers,
            coordinates,
            &self.method,
            orbital_index,
            padding_angstrom.unwrap_or(3.0),
            resolution_angstrom.unwrap_or(0.35),
            n_threads,
            Some(use_gpu.unwrap_or(self.use_gpu)),
            Some(0),
            self.cosmo_eps,
        )
    }

    /// Locate transition state using Eigenvector Following (P-RFO Baker).
    #[pyo3(signature = (atomic_numbers, coordinates, max_cycles = 100, grad_rms_tol = 0.1, grad_max_tol = 0.2, trust_radius = 0.1, target_mode = None))]
    fn transition_state(
        &self,
        atomic_numbers: Vec<u8>,
        coordinates: Vec<[f64; 3]>,
        max_cycles: Option<usize>,
        grad_rms_tol: Option<f64>,
        grad_max_tol: Option<f64>,
        trust_radius: Option<f64>,
        target_mode: Option<usize>,
    ) -> PyResult<TransitionStatePyResult> {
        transition_state(
            atomic_numbers,
            coordinates,
            Some(&self.method),
            max_cycles,
            grad_rms_tol,
            grad_max_tol,
            trust_radius,
            target_mode,
            Some(self.use_nddo),
        )
    }

    /// Trace Intrinsic Reaction Coordinate (IRC) path from a transition state.
    #[pyo3(signature = (atomic_numbers, coordinates, step_size = 0.1, max_points = 50, direction = "both"))]
    fn irc(
        &self,
        atomic_numbers: Vec<u8>,
        coordinates: Vec<[f64; 3]>,
        step_size: Option<f64>,
        max_points: Option<usize>,
        direction: Option<&str>,
    ) -> PyResult<IrcPyResult> {
        irc(
            atomic_numbers,
            coordinates,
            Some(&self.method),
            step_size,
            max_points,
            direction,
            Some(self.use_nddo),
        )
    }

    /// Propagate Dynamic Reaction Coordinate (DRC) / Born-Oppenheimer Molecular Dynamics.
    #[pyo3(signature = (atomic_numbers, coordinates, time_step_fs = 0.5, total_steps = 500, ensemble = "nve", temperature_k = 298.15, berendsen_tau_fs = 100.0, recording_interval = 1))]
    fn drc(
        &self,
        atomic_numbers: Vec<u8>,
        coordinates: Vec<[f64; 3]>,
        time_step_fs: Option<f64>,
        total_steps: Option<usize>,
        ensemble: Option<&str>,
        temperature_k: Option<f64>,
        berendsen_tau_fs: Option<f64>,
        recording_interval: Option<usize>,
    ) -> PyResult<DrcPyResult> {
        drc(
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
        )
    }

    /// Run MECI excited state calculation.
    #[pyo3(signature = (atomic_numbers, coordinates, active_orbitals = 2, target_root = 1))]
    fn meci(
        &self,
        atomic_numbers: Vec<u8>,
        coordinates: Vec<[f64; 3]>,
        active_orbitals: Option<usize>,
        target_root: Option<usize>,
    ) -> PyResult<MeciPyResult> {
        meci(
            atomic_numbers,
            coordinates,
            Some(&self.method),
            active_orbitals,
            target_root,
            Some(self.use_nddo),
        )
    }

    /// Simulate UV-Vis absorption spectrum.
    #[pyo3(signature = (atomic_numbers, coordinates, active_orbitals = 2, min_wavelength_nm = 100.0, max_wavelength_nm = 800.0, step_nm = 1.0, fwhm_nm = 20.0))]
    fn uv_vis_spectrum(
        &self,
        atomic_numbers: Vec<u8>,
        coordinates: Vec<[f64; 3]>,
        active_orbitals: Option<usize>,
        min_wavelength_nm: Option<f64>,
        max_wavelength_nm: Option<f64>,
        step_nm: Option<f64>,
        fwhm_nm: Option<f64>,
    ) -> PyResult<UvVisSpectrumPy> {
        uv_vis_spectrum(
            atomic_numbers,
            coordinates,
            Some(&self.method),
            active_orbitals,
            min_wavelength_nm,
            max_wavelength_nm,
            step_nm,
            fwhm_nm,
            Some(self.use_nddo),
        )
    }

    /// Calculate periodic boundary conditions Bloch SCF and band structure.
    #[pyo3(signature = (atomic_numbers, coordinates, translation_vectors, mers = None, k_grid = None, band_points = 40))]
    fn pbc(
        &self,
        atomic_numbers: Vec<u8>,
        coordinates: Vec<[f64; 3]>,
        translation_vectors: Vec<[f64; 3]>,
        mers: Option<[usize; 3]>,
        k_grid: Option<[usize; 3]>,
        band_points: Option<usize>,
    ) -> PyResult<PbcResultPy> {
        pbc(
            atomic_numbers,
            coordinates,
            translation_vectors,
            Some(&self.method),
            mers,
            k_grid,
            Some(self.use_nddo),
            Some(self.max_iter),
            band_points,
            None,
        )
    }

    /// Calculate canonical Born-von Kármán Periodic Boundary Conditions SCF (solrot.F90).
    #[pyo3(signature = (atomic_numbers, coordinates, translation_vectors))]
    fn pbc_solrot(
        &self,
        atomic_numbers: Vec<u8>,
        coordinates: Vec<[f64; 3]>,
        translation_vectors: Vec<[f64; 3]>,
    ) -> PyResult<PbcResultPy> {
        pbc_solrot(
            atomic_numbers,
            coordinates,
            translation_vectors,
            Some(&self.method),
            Some(self.max_iter),
            Some(1e-6),
            Some(1e-5),
        )
    }
}

/// Periodic Boundary Condition calculation and band structure results.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct PbcResultPy {
    pub converged: bool,
    pub iterations: usize,
    pub total_energy_per_cell_ev: f64,
    pub electronic_energy_per_cell_ev: f64,
    pub nuclear_repulsion_per_cell_ev: f64,
    pub heat_of_formation_kcal_mol: f64,
    pub vbm_energy_ev: f64,
    pub cbm_energy_ev: f64,
    pub direct_bandgap_ev: f64,
    pub indirect_bandgap_ev: f64,
    pub band_energies_ev: Vec<Vec<f64>>,
    pub dos_energies_ev: Vec<f64>,
    pub dos_values: Vec<f64>,
}

#[pyfunction]
#[pyo3(signature = (
    atomic_numbers,
    coordinates,
    translation_vectors,
    method = "PM6",
    mers = None,
    k_grid = None,
    use_nddo = true,
    max_iter = 100,
    band_points = 40,
    engine = None
))]
pub fn pbc(
    atomic_numbers: Vec<u8>,
    coordinates: Vec<[f64; 3]>,
    translation_vectors: Vec<[f64; 3]>,
    method: Option<&str>,
    mers: Option<[usize; 3]>,
    k_grid: Option<[usize; 3]>,
    use_nddo: Option<bool>,
    max_iter: Option<usize>,
    band_points: Option<usize>,
    engine: Option<&str>,
) -> PyResult<PbcResultPy> {
    if atomic_numbers.is_empty() {
        return Err(PyValueError::new_err("atomic_numbers must not be empty"));
    }
    if atomic_numbers.len() != coordinates.len() {
        return Err(PyValueError::new_err(
            "atomic_numbers and coordinates must have same length",
        ));
    }
    if translation_vectors.is_empty() || translation_vectors.len() > 3 {
        return Err(PyValueError::new_err(
            "translation_vectors must have 1, 2, or 3 vectors",
        ));
    }

    let model_str = method.unwrap_or("PM6");
    let model = get_model(model_str)?;
    let unit_cell =
        UnitCell::from_translation_vectors(&translation_vectors).map_err(PyValueError::new_err)?;

    let batch = MolecularBatch::new_for_model(atomic_numbers, &coordinates, model.as_ref());

    let use_solrot = match engine {
        Some("solrot") => true,
        Some("bloch") => false,
        _ => k_grid.is_none(),
    };

    if use_solrot {
        let res = mopac_core::pbc::solrot::run_solrot_pbc_scf(
            &batch,
            model.as_ref(),
            &unit_cell,
            max_iter.unwrap_or(100),
            1e-6,
            1e-5,
        )
        .map_err(PyValueError::new_err)?;

        return Ok(PbcResultPy {
            converged: res.converged,
            iterations: res.iterations,
            total_energy_per_cell_ev: res.total_energy_per_cell_ev,
            electronic_energy_per_cell_ev: res.electronic_energy_per_cell_ev,
            nuclear_repulsion_per_cell_ev: res.nuclear_repulsion_per_cell_ev,
            heat_of_formation_kcal_mol: res.heat_of_formation_kcal_mol,
            vbm_energy_ev: res.vbm_energy_ev,
            cbm_energy_ev: res.cbm_energy_ev,
            direct_bandgap_ev: res.direct_bandgap_ev,
            indirect_bandgap_ev: res.indirect_bandgap_ev,
            band_energies_ev: res.band_energies_ev,
            dos_energies_ev: res.dos_energies_ev,
            dos_values: res.dos_values,
        });
    }

    let mut pbc_opts = PbcOptions::new(unit_cell);
    if let Some(m) = mers {
        pbc_opts.mers = m;
    }
    if let Some(k) = k_grid {
        pbc_opts.k_grid = k;
    }
    if let Some(nddo) = use_nddo {
        pbc_opts.use_nddo = nddo;
    }
    if let Some(mi) = max_iter {
        pbc_opts.max_iter = mi;
    }
    if let Some(bp) = band_points {
        pbc_opts.band_path_points = bp;
    }

    let n_trans = pbc_opts.mers[0] * pbc_opts.mers[1] * pbc_opts.mers[2];
    let n_k = pbc_opts.k_grid[0] * pbc_opts.k_grid[1] * pbc_opts.k_grid[2];
    let mut ws = PbcWorkspace::allocate(batch.norbs, n_trans, n_k);

    let res =
        run_pbc_scf(&batch, model.as_ref(), &pbc_opts, &mut ws).map_err(PyValueError::new_err)?;

    Ok(PbcResultPy {
        converged: res.converged,
        iterations: res.iterations,
        total_energy_per_cell_ev: res.total_energy_per_cell_ev,
        electronic_energy_per_cell_ev: res.electronic_energy_per_cell_ev,
        nuclear_repulsion_per_cell_ev: res.nuclear_repulsion_per_cell_ev,
        heat_of_formation_kcal_mol: res.heat_of_formation_kcal_mol,
        vbm_energy_ev: res.vbm_energy_ev,
        cbm_energy_ev: res.cbm_energy_ev,
        direct_bandgap_ev: res.direct_bandgap_ev,
        indirect_bandgap_ev: res.indirect_bandgap_ev,
        band_energies_ev: res.band_energies_ev,
        dos_energies_ev: res.dos_energies_ev,
        dos_values: res.dos_values,
    })
}

/// Canonical OpenMOPAC Born-von Kármán Periodic Boundary Conditions SCF (`solrot.F90`).
#[pyfunction]
#[pyo3(signature = (
    atomic_numbers,
    coordinates,
    translation_vectors,
    method = "PM6",
    max_iter = 100,
    energy_tol = 1e-6,
    density_tol = 1e-5
))]
pub fn pbc_solrot(
    atomic_numbers: Vec<u8>,
    coordinates: Vec<[f64; 3]>,
    translation_vectors: Vec<[f64; 3]>,
    method: Option<&str>,
    max_iter: Option<usize>,
    energy_tol: Option<f64>,
    density_tol: Option<f64>,
) -> PyResult<PbcResultPy> {
    if atomic_numbers.is_empty() {
        return Err(PyValueError::new_err("atomic_numbers must not be empty"));
    }
    if atomic_numbers.len() != coordinates.len() {
        return Err(PyValueError::new_err(
            "atomic_numbers and coordinates must have same length",
        ));
    }
    if translation_vectors.is_empty() || translation_vectors.len() > 3 {
        return Err(PyValueError::new_err(
            "translation_vectors must have 1, 2, or 3 vectors",
        ));
    }

    let model_str = method.unwrap_or("PM6");
    let model = get_model(model_str)?;
    let unit_cell =
        UnitCell::from_translation_vectors(&translation_vectors).map_err(PyValueError::new_err)?;
    let batch = MolecularBatch::new_for_model(atomic_numbers, &coordinates, model.as_ref());

    let res = mopac_core::pbc::solrot::run_solrot_pbc_scf(
        &batch,
        model.as_ref(),
        &unit_cell,
        max_iter.unwrap_or(100),
        energy_tol.unwrap_or(1e-6),
        density_tol.unwrap_or(1e-5),
    )
    .map_err(PyValueError::new_err)?;

    Ok(PbcResultPy {
        converged: res.converged,
        iterations: res.iterations,
        total_energy_per_cell_ev: res.total_energy_per_cell_ev,
        electronic_energy_per_cell_ev: res.electronic_energy_per_cell_ev,
        nuclear_repulsion_per_cell_ev: res.nuclear_repulsion_per_cell_ev,
        heat_of_formation_kcal_mol: res.heat_of_formation_kcal_mol,
        vbm_energy_ev: res.vbm_energy_ev,
        cbm_energy_ev: res.cbm_energy_ev,
        direct_bandgap_ev: res.direct_bandgap_ev,
        indirect_bandgap_ev: res.indirect_bandgap_ev,
        band_energies_ev: res.band_energies_ev,
        dos_energies_ev: res.dos_energies_ev,
        dos_values: res.dos_values,
    })
}

/// Comprehensive polarizability and NLO tensor calculation results for Python.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct PolarizabilityPyResult {
    /// 3x3 polarizability tensor \alpha in atomic units (a_0^3)
    pub alpha_tensor: Vec<Vec<f64>>,
    /// Isotropic average polarizability in atomic units
    pub alpha_isotropic_au: f64,
    /// Isotropic average polarizability in \AA^3
    pub alpha_isotropic_angstrom3: f64,
    /// Polarizability anisotropy in atomic units
    pub alpha_anisotropy_au: f64,
    /// Principal polarizability eigenvalues in ascending order in a.u.
    pub alpha_eigenvalues: Vec<f64>,
    /// Principal polarizability eigenvectors (shape: [3, 3])
    pub alpha_eigenvectors: Vec<Vec<f64>>,
    /// Raw uncorrected CP-SCF polarizability tensor in a.u.
    pub alpha_raw_tensor: Vec<Vec<f64>>,
    /// Raw uncorrected isotropic polarizability in a.u.
    pub alpha_raw_isotropic_au: f64,
    /// Raw uncorrected isotropic polarizability in \AA^3
    pub alpha_raw_isotropic_angstrom3: f64,
    /// Vector components of first hyperpolarizability \beta_i in a.u.
    pub beta_vector: Vec<f64>,
    /// Total norm of first hyperpolarizability vector in a.u.
    pub beta_total_au: f64,
    /// Total norm of first hyperpolarizability vector in 10^-33 esu
    pub beta_total_esu: f64,
    /// Diagonal components of second hyperpolarizability [\gamma_xxxx, \gamma_yyyy, \gamma_zzzz] in a.u.
    pub gamma_diag: Vec<f64>,
    /// Average second hyperpolarizability in a.u.
    pub gamma_average_au: f64,
    /// Average second hyperpolarizability in 10^-36 esu
    pub gamma_average_esu: f64,
    /// Unperturbed permanent dipole moment [x, y, z, total] in Debye
    pub dipole_debye: Vec<f64>,
    /// Unperturbed total SCF energy in eV
    pub unperturbed_energy_ev: f64,
}

/// Compute molecular polarizability and NLO hyperpolarizability tensors.
#[pyfunction]
#[pyo3(signature = (
    atomic_numbers,
    coordinates,
    method="PM6",
    field_step_au=0.002,
    use_nddo=true,
    reorient=true,
    apply_empirical_scaling=true,
    compute_hyperpolarizabilities=true,
    scf_max_iter=80,
    energy_tol_ev=1e-9,
    density_tol=1e-8
))]
pub fn polarizability(
    atomic_numbers: Vec<u8>,
    coordinates: Vec<Vec<f64>>,
    method: &str,
    field_step_au: f64,
    use_nddo: bool,
    reorient: bool,
    apply_empirical_scaling: bool,
    compute_hyperpolarizabilities: bool,
    scf_max_iter: usize,
    energy_tol_ev: f64,
    density_tol: f64,
) -> PyResult<PolarizabilityPyResult> {
    if atomic_numbers.len() != coordinates.len() {
        return Err(PyValueError::new_err(format!(
            "Mismatch: {} atomic numbers but {} coordinates",
            atomic_numbers.len(),
            coordinates.len()
        )));
    }

    let mut coords_flat = Vec::with_capacity(coordinates.len());
    for (i, c) in coordinates.iter().enumerate() {
        if c.len() != 3 {
            return Err(PyValueError::new_err(format!(
                "Atom {} coordinate must be [x, y, z], got {} elements",
                i,
                c.len()
            )));
        }
        coords_flat.push([c[0], c[1], c[2]]);
    }

    let model = get_model(method)?;
    let batch = MolecularBatch::new_for_model(atomic_numbers, &coords_flat, model.as_ref());

    let options = PolarizabilityOptions {
        field_step_au,
        scf_max_iter,
        energy_tol_ev,
        density_tol,
        use_nddo,
        reorient,
        apply_empirical_scaling,
        compute_hyperpolarizabilities,
    };

    let res = compute_polarizability(&batch, model.as_ref(), &options);

    let alpha_tensor = res
        .alpha_tensor
        .iter()
        .map(|row| row.to_vec())
        .collect::<Vec<_>>();
    let alpha_eigenvectors = res
        .alpha_eigenvectors
        .iter()
        .map(|row| row.to_vec())
        .collect::<Vec<_>>();
    let alpha_raw_tensor = res
        .alpha_raw_tensor
        .iter()
        .map(|row| row.to_vec())
        .collect::<Vec<_>>();

    Ok(PolarizabilityPyResult {
        alpha_tensor,
        alpha_isotropic_au: res.alpha_isotropic_au,
        alpha_isotropic_angstrom3: res.alpha_isotropic_angstrom3,
        alpha_anisotropy_au: res.alpha_anisotropy_au,
        alpha_eigenvalues: res.alpha_eigenvalues.to_vec(),
        alpha_eigenvectors,
        alpha_raw_tensor,
        alpha_raw_isotropic_au: res.alpha_raw_isotropic_au,
        alpha_raw_isotropic_angstrom3: res.alpha_raw_isotropic_angstrom3,
        beta_vector: res.beta_vector.to_vec(),
        beta_total_au: res.beta_total_au,
        beta_total_esu: res.beta_total_esu,
        gamma_diag: res.gamma_diag.to_vec(),
        gamma_average_au: res.gamma_average_au,
        gamma_average_esu: res.gamma_average_esu,
        dipole_debye: res.dipole_debye.to_vec(),
        unperturbed_energy_ev: res.unperturbed_energy_ev,
    })
}

/// Localized Molecular Orbital (LMO) representation for Python.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct MozymeLmoPy {
    /// 0-indexed LMO identifier
    pub index: usize,
    /// Classification string (e.g. "BondingSigma", "LonePair", "AntibondingSigma")
    pub lmo_type: String,
    /// Occupancy flag: true if occupied (2 electrons), false if virtual
    pub is_occupied: bool,
    /// Indices of atoms on which this LMO is localized
    pub atom_indices: Vec<usize>,
    /// Participating atomic orbital basis function indices
    pub ao_indices: Vec<usize>,
    /// Expansion coefficients
    pub coeffs: Vec<f64>,
    /// Orbital expectation energy <phi | F | phi> in eV
    pub energy_ev: f64,
}

#[pymethods]
impl MozymeLmoPy {
    fn __repr__(&self) -> String {
        format!(
            "<MozymeLmo index={} type='{}' occ={} atoms={:?} E={:.3} eV>",
            self.index, self.lmo_type, self.is_occupied, self.atom_indices, self.energy_ev
        )
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new_bound(py);
        dict.set_item("index", self.index)?;
        dict.set_item("lmo_type", &self.lmo_type)?;
        dict.set_item("is_occupied", self.is_occupied)?;
        dict.set_item("atom_indices", &self.atom_indices)?;
        dict.set_item("ao_indices", &self.ao_indices)?;
        dict.set_item("coeffs", &self.coeffs)?;
        dict.set_item("energy_ev", self.energy_ev)?;
        Ok(dict)
    }
}

/// MOZYME O(N) linear-scaling localized molecular orbital SCF results for Python.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct MozymePyResult {
    /// Whether Jacobi LMO rotation minimization converged
    pub converged: bool,
    /// Number of completed SCF iterations
    pub iterations: usize,
    /// Total electronic energy in eV
    pub electronic_energy_ev: f64,
    /// Core-core nuclear repulsion energy in eV
    pub nuclear_repulsion_ev: f64,
    /// Total energy in eV (E_elec + E_nuc)
    pub total_energy_ev: f64,
    /// Standard heat of formation \Delta H_f^\circ in kcal/mol
    pub heat_of_formation_kcal: f64,
    /// Net Mulliken partial atomic charges (shape: [natoms])
    pub atomic_charges: Vec<f64>,
    /// Converged localized molecular orbitals
    pub lmos: Vec<MozymeLmoPy>,
}

#[pymethods]
impl MozymePyResult {
    fn __repr__(&self) -> String {
        format!(
            "<MozymePyResult converged={} iter={} E_tot={:.6} eV, dHf={:.3} kcal/mol, num_lmos={}>",
            self.converged,
            self.iterations,
            self.total_energy_ev,
            self.heat_of_formation_kcal,
            self.lmos.len()
        )
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new_bound(py);
        dict.set_item("converged", self.converged)?;
        dict.set_item("iterations", self.iterations)?;
        dict.set_item("electronic_energy_ev", self.electronic_energy_ev)?;
        dict.set_item("nuclear_repulsion_ev", self.nuclear_repulsion_ev)?;
        dict.set_item("total_energy_ev", self.total_energy_ev)?;
        dict.set_item("heat_of_formation_kcal", self.heat_of_formation_kcal)?;
        dict.set_item("atomic_charges", &self.atomic_charges)?;
        let lmo_list = PyList::empty_bound(py);
        for l in &self.lmos {
            lmo_list.append(l.to_dict(py)?)?;
        }
        dict.set_item("lmos", lmo_list)?;
        Ok(dict)
    }
}

/// Perform O(N) linear-scaling localized molecular orbital calculation via MOZYME.
#[pyfunction]
#[pyo3(signature = (
    atomic_numbers,
    coordinates,
    method="PM6",
    dispersion=None,
    max_iter=200,
    max_jacobi_sweeps=50,
    energy_tol=1e-7,
    jacobi_tol=1e-4,
    cutoff_distance=8.5,
    damping=1.0,
    verbose=false
))]
pub fn mozyme(
    atomic_numbers: Vec<u8>,
    coordinates: Vec<Vec<f64>>,
    method: &str,
    dispersion: Option<&str>,
    max_iter: usize,
    max_jacobi_sweeps: usize,
    energy_tol: f64,
    jacobi_tol: f64,
    cutoff_distance: f64,
    damping: f64,
    verbose: bool,
) -> PyResult<MozymePyResult> {
    if atomic_numbers.len() != coordinates.len() {
        return Err(PyValueError::new_err(format!(
            "Mismatch: {} atomic numbers but {} coordinates",
            atomic_numbers.len(),
            coordinates.len()
        )));
    }

    let mut coords_flat = Vec::with_capacity(coordinates.len());
    for (i, c) in coordinates.iter().enumerate() {
        if c.len() != 3 {
            return Err(PyValueError::new_err(format!(
                "Atom {} coordinate must be [x, y, z], got {} elements",
                i,
                c.len()
            )));
        }
        coords_flat.push([c[0], c[1], c[2]]);
    }

    let model = get_model(method)?;
    let batch = MolecularBatch::new_for_model(atomic_numbers, &coords_flat, model.as_ref());

    let disp_model = match dispersion {
        Some("pm6-dh+") | Some("pm6-dh2") | Some("dh+") => Some(DispersionModel::Pm6DhPlus),
        Some("pm7") => Some(DispersionModel::Pm7),
        _ => None,
    };

    let options = MozymeOptions {
        max_iter,
        max_jacobi_sweeps,
        energy_tol,
        jacobi_tol,
        cutoff_distance,
        damping,
        verbose,
    };

    let res = run_mozyme_scf(&batch, model.as_ref(), disp_model, &options);

    let lmos_py = res
        .lmos
        .into_iter()
        .map(|l| MozymeLmoPy {
            index: l.index,
            lmo_type: format!("{:?}", l.lmo_type),
            is_occupied: l.is_occupied,
            atom_indices: l.atom_indices,
            ao_indices: l.ao_indices,
            coeffs: l.coeffs,
            energy_ev: l.energy,
        })
        .collect();

    Ok(MozymePyResult {
        converged: res.converged,
        iterations: res.iterations,
        electronic_energy_ev: res.electronic_energy_ev,
        nuclear_repulsion_ev: res.core_repulsion_ev,
        total_energy_ev: res.total_energy_ev,
        heat_of_formation_kcal: res.heat_of_formation_kcal,
        atomic_charges: res.atomic_charges,
        lmos: lmos_py,
    })
}

/// AM1-BCC Atomic Partial Charges result.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct Am1BccPyResult {
    /// Initial Mulliken population charges before BCC corrections
    pub initial_charges: Vec<f64>,
    /// Net bond charge corrections applied to each atom
    pub bond_charge_corrections: Vec<f64>,
    /// Final AM1-BCC charges
    pub bcc_charges: Vec<f64>,
    /// Total net charge of the molecular system
    pub total_charge: f64,
}

#[pymethods]
impl Am1BccPyResult {
    pub fn to_dict(&self, py: Python) -> PyResult<PyObject> {
        let dict = PyDict::new_bound(py);
        dict.set_item("initial_charges", self.initial_charges.clone())?;
        dict.set_item(
            "bond_charge_corrections",
            self.bond_charge_corrections.clone(),
        )?;
        dict.set_item("bcc_charges", self.bcc_charges.clone())?;
        dict.set_item("total_charge", self.total_charge)?;
        Ok(dict.into())
    }
}

/// Calculate AM1-BCC atomic partial charges.
#[pyfunction]
#[pyo3(signature = (atomic_numbers, coordinates, method="AM1", use_nddo=true))]
pub fn am1_bcc(
    atomic_numbers: Vec<u8>,
    coordinates: Vec<Vec<f64>>,
    method: &str,
    use_nddo: bool,
) -> PyResult<Am1BccPyResult> {
    let natoms = atomic_numbers.len();
    if coordinates.len() != natoms {
        return Err(PyValueError::new_err(format!(
            "Mismatch between atomic_numbers ({}) and coordinates ({})",
            natoms,
            coordinates.len()
        )));
    }

    let mut coords_slice = Vec::with_capacity(natoms);
    for (i, row) in coordinates.iter().enumerate() {
        if row.len() != 3 {
            return Err(PyValueError::new_err(format!(
                "Coordinate for atom {} must have 3 dimensions, got {}",
                i,
                row.len()
            )));
        }
        coords_slice.push([row[0], row[1], row[2]]);
    }

    let model = get_model(method)?;
    let batch = MolecularBatch::new_for_model(atomic_numbers, &coords_slice, model.as_ref());
    let mut ws = ScfWorkspace::allocate(batch.norbs);
    let scf_opts = ScfOptions {
        max_iter: 100,
        energy_tol_ev: 1e-8,
        density_tol: 1e-7,
        use_nddo,
        ..Default::default()
    };

    let scf_res = run_rhf_scf_with_options(&batch, model.as_ref(), &mut ws, &scf_opts);
    if !scf_res.converged {
        return Err(PyValueError::new_err(
            "SCF failed to converge during AM1-BCC calculation",
        ));
    }

    let mut total_valence_elecs = 0.0;
    for &z in &batch.atomic_numbers {
        if let Some(p) = model.get_element(z) {
            total_valence_elecs += p.core_charge;
        }
    }
    let nocc = (total_valence_elecs.round() as usize) / 2;

    let mulliken = compute_mulliken_population(&batch, model.as_ref(), &ws.eigenvectors, nocc);
    let bcc_res =
        mopac_core::properties::am1_bcc::compute_am1_bcc_charges(&batch, &mulliken.net_charges)
            .map_err(PyValueError::new_err)?;

    Ok(Am1BccPyResult {
        initial_charges: bcc_res.initial_charges,
        bond_charge_corrections: bcc_res.bond_charge_corrections,
        bcc_charges: bcc_res.bcc_charges,
        total_charge: bcc_res.total_charge,
    })
}

/// Export molecular structure as an MDL Molfile / SDF V2000 formatted string.
#[pyfunction]
#[pyo3(signature = (atomic_numbers, coordinates, title="MOPAC_RS", properties=None))]
pub fn export_sdf(
    atomic_numbers: Vec<u8>,
    coordinates: Vec<Vec<f64>>,
    title: &str,
    properties: Option<Vec<(String, String)>>,
) -> PyResult<String> {
    let natoms = atomic_numbers.len();
    if coordinates.len() != natoms {
        return Err(PyValueError::new_err(
            "Mismatch between atomic_numbers and coordinates length",
        ));
    }
    let mut coords_3d = Vec::with_capacity(natoms);
    for c in coordinates {
        if c.len() != 3 {
            return Err(PyValueError::new_err("Each coordinate must be [x, y, z]"));
        }
        coords_3d.push([c[0], c[1], c[2]]);
    }
    let props_refs: Vec<(&str, &str)> = match &properties {
        Some(props) => props
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect(),
        None => Vec::new(),
    };
    Ok(mopac_core::export::sdf::export_sdf_v2000(
        &atomic_numbers,
        &coords_3d,
        title,
        &props_refs,
        None,
    ))
}

/// Export multi-model relaxation or reaction trajectory as an animated multi-frame XYZ string.
#[pyfunction]
#[pyo3(signature = (atomic_numbers, frames, frame_comments=None))]
pub fn export_trajectory_xyz(
    atomic_numbers: Vec<u8>,
    frames: Vec<Vec<Vec<f64>>>,
    frame_comments: Option<Vec<String>>,
) -> PyResult<String> {
    let natoms = atomic_numbers.len();
    let mut frames_3d = Vec::with_capacity(frames.len());
    for f in frames {
        if f.len() != natoms {
            return Err(PyValueError::new_err(
                "Each frame coordinate count must match atomic_numbers length",
            ));
        }
        let mut frame_coords = Vec::with_capacity(natoms);
        for c in f {
            if c.len() != 3 {
                return Err(PyValueError::new_err("Each coordinate must be [x, y, z]"));
            }
            frame_coords.push([c[0], c[1], c[2]]);
        }
        frames_3d.push(frame_coords);
    }
    let comments = frame_comments.unwrap_or_default();
    Ok(mopac_core::export::sdf::export_trajectory_xyz(
        &atomic_numbers,
        &frames_3d,
        &comments,
    ))
}

/// Export PDB file formatted specifically for Mol* visualization.
///
/// Maps atomic partial charges linearly to the standard crystallographic B-factor
/// Export PDB file formatted specifically for Mol* visualization.
///
/// Maps atomic charges linearly to the standard crystallographic B-factor
/// range [10.0, 90.0] ensuring high-contrast Diverging Blue-White-Red coloring
/// in Mol* 'Uncertainty' color theme without surface clipping artifacts.
#[pyfunction]
#[pyo3(signature = (atomic_numbers, coordinates, charges, max_charge = None))]
pub fn export_molstar_pdb(
    atomic_numbers: Vec<u8>,
    coordinates: Vec<Vec<f64>>,
    charges: Vec<f64>,
    max_charge: Option<f64>,
) -> PyResult<String> {
    let natoms = atomic_numbers.len();
    if coordinates.len() != natoms {
        return Err(PyValueError::new_err(
            "Mismatch between atomic_numbers and coordinates length",
        ));
    }
    let mut coords_3d = Vec::with_capacity(natoms);
    for c in coordinates {
        if c.len() != 3 {
            return Err(PyValueError::new_err("Each coordinate must be [x, y, z]"));
        }
        coords_3d.push([c[0], c[1], c[2]]);
    }
    mopac_core::export::export_molstar_pdb(&atomic_numbers, &coords_3d, &charges, max_charge)
        .map_err(PyValueError::new_err)
}

/// Export molecular structure as a canonical PDBx/mmCIF string with partial charges.
#[pyfunction]
#[pyo3(signature = (atomic_numbers, coordinates, charges, molecule_name = None))]
pub fn export_mmcif_with_charges(
    atomic_numbers: Vec<u8>,
    coordinates: Vec<Vec<f64>>,
    charges: Vec<f64>,
    molecule_name: Option<&str>,
) -> PyResult<String> {
    let natoms = atomic_numbers.len();
    if coordinates.len() != natoms {
        return Err(PyValueError::new_err(
            "Mismatch between atomic_numbers and coordinates length",
        ));
    }
    let mut coords_3d = Vec::with_capacity(natoms);
    for c in coordinates {
        if c.len() != 3 {
            return Err(PyValueError::new_err("Each coordinate must be [x, y, z]"));
        }
        coords_3d.push([c[0], c[1], c[2]]);
    }
    mopac_core::export::export_mmcif_with_charges(
        &atomic_numbers,
        &coords_3d,
        &charges,
        molecule_name,
    )
    .map_err(PyValueError::new_err)
}

/// Export a MolViewSpec (MVS v1.0) JSON session string.
#[pyfunction]
#[pyo3(signature = (structure_filename, format = "pdb", surface_opacity = 0.35))]
pub fn export_mvs_session(
    structure_filename: &str,
    format: Option<&str>,
    surface_opacity: Option<f64>,
) -> PyResult<String> {
    mopac_core::export::export_mvs_session(
        structure_filename,
        format.unwrap_or("pdb"),
        surface_opacity.unwrap_or(0.35),
    )
    .map_err(PyValueError::new_err)
}

fn parse_coords_matrix(coordinates: &[Vec<f64>]) -> PyResult<Vec<[f64; 3]>> {
    let mut coords_3d = Vec::with_capacity(coordinates.len());
    for c in coordinates {
        if c.len() != 3 {
            return Err(PyValueError::new_err("Each coordinate must be [x, y, z]"));
        }
        coords_3d.push([c[0], c[1], c[2]]);
    }
    Ok(coords_3d)
}

fn compute_net_occupied_count(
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
    // Closed-shell RHF: net_elec / 2; open-shell UHF doublet: n_alpha = (net_elec + 1) / 2
    net_elec.div_ceil(2)
}

enum PropertyWavefunction {
    Rhf {
        ws: Box<ScfWorkspace>,
        nocc: usize,
        converged: bool,
    },
    Uhf {
        ws: Box<mopac_core::scf::uhf_loop::UhfWorkspace>,
        converged: bool,
    },
}

impl PropertyWavefunction {
    fn density(&self) -> &mopac_core::types::AlignedMatrix<f64> {
        match self {
            Self::Rhf { ws, .. } => &ws.density,
            Self::Uhf { ws, .. } => &ws.density_tot,
        }
    }

    fn eigenvectors(&self) -> &mopac_core::types::AlignedMatrix<f64> {
        match self {
            Self::Rhf { ws, .. } => &ws.eigenvectors,
            Self::Uhf { ws, .. } => &ws.eigenvectors_a,
        }
    }

    fn eigenvalues(&self) -> &[f64] {
        match self {
            Self::Rhf { ws, .. } => &ws.eigenvalues,
            Self::Uhf { ws, .. } => &ws.eigenvalues_a,
        }
    }

    fn converged(&self) -> bool {
        match self {
            Self::Rhf { converged, .. } | Self::Uhf { converged, .. } => *converged,
        }
    }

    fn has_valid_density(&self) -> bool {
        self.converged() || self.density().data.iter().any(|&x| x.abs() > 1e-6)
    }

    fn net_charges(&self, batch: &MolecularBatch, model: &dyn ParameterModel) -> Vec<f64> {
        match self {
            Self::Rhf { ws, nocc, .. } => {
                compute_mulliken_population(batch, model, &ws.eigenvectors, *nocc).net_charges
            }
            Self::Uhf { ws, .. } => {
                let mut charges = Vec::with_capacity(batch.natoms);
                for a in 0..batch.natoms {
                    let core = model
                        .get_element(batch.atomic_numbers[a])
                        .map(|p| p.core_charge)
                        .unwrap_or(0.0);
                    let start = batch.orbital_offsets[a];
                    let norb = batch.basis_types[a].num_orbitals();
                    let mut pop = 0.0f64;
                    for mu in start..start + norb {
                        pop += ws.density_tot.get(mu, mu);
                    }
                    charges.push(core - pop);
                }
                charges
            }
        }
    }
}

fn solve_property_wavefunction(
    batch: &MolecularBatch,
    model: &dyn ParameterModel,
    use_nddo: bool,
    cosmo: Option<CosmoParams>,
    charge: i32,
    max_iter: usize,
    use_gpu: bool,
) -> PropertyWavefunction {
    let mut total_valence = 0.0;
    for &z in &batch.atomic_numbers {
        if let Some(p) = model.get_element(z) {
            total_valence += p.core_charge;
        }
    }
    let net_elec = (total_valence - charge as f64).round().max(0.0) as usize;
    if net_elec % 2 != 0 {
        let mut uhf_ws = mopac_core::scf::uhf_loop::UhfWorkspace::new(batch.norbs);
        let uhf_opts = UhfOptions {
            multiplicity: 2,
            charge,
            max_iter: max_iter.max(80),
            energy_tol_ev: 1e-7,
            density_tol: 1e-6,
            damping: 0.5,
            use_nddo,
            cosmo,
            ..Default::default()
        };
        let uhf_res = mopac_core::scf::uhf_loop::run_uhf_scf_with_options(
            batch,
            model,
            &mut uhf_ws,
            &uhf_opts,
        );
        PropertyWavefunction::Uhf {
            ws: Box::new(uhf_ws),
            converged: uhf_res.converged,
        }
    } else {
        let (ws, scf_res) = run_converged_rhf_scf(
            batch,
            model,
            use_nddo,
            cosmo,
            charge,
            max_iter,
            max_iter.max(120),
            1e-7,
            1e-6,
            0.0,
            0.5,
            use_gpu,
        );
        PropertyWavefunction::Rhf {
            ws: Box::new(ws),
            nocc: net_elec / 2,
            converged: scf_res.converged,
        }
    }
}

fn render_density_cube(
    batch: &MolecularBatch,
    model: &dyn ParameterModel,
    density: &AlignedMatrix<f64>,
    config: &mopac_core::export::cube::CubeGridConfig,
    use_gpu: bool,
) -> String {
    if use_gpu
        && let Some(eval_arc) = get_cached_gpu_cube_eval()
        && let Ok(eval) = eval_arc.lock()
        && let Ok(cube_str) = eval.generate_density_cube(batch, model, density, config)
    {
        return cube_str;
    }
    mopac_core::export::cube::generate_density_cube(batch, model, density, config)
}

fn render_orbital_cube(
    batch: &MolecularBatch,
    model: &dyn ParameterModel,
    mo_coeffs: &[f64],
    orbital_idx_1based: usize,
    energy_ev: f64,
    config: &mopac_core::export::cube::CubeGridConfig,
    use_gpu: bool,
) -> String {
    if use_gpu
        && let Some(eval_arc) = get_cached_gpu_cube_eval()
        && let Ok(eval) = eval_arc.lock()
        && let Ok(cube_str) = eval.generate_molecular_orbital_cube(
            batch,
            model,
            mo_coeffs,
            orbital_idx_1based,
            energy_ev,
            config,
        )
    {
        return cube_str;
    }
    mopac_core::export::cube::generate_molecular_orbital_cube(
        batch,
        model,
        mo_coeffs,
        orbital_idx_1based,
        energy_ev,
        config,
    )
}

fn render_cubes_bundle_from_state(
    batch: &MolecularBatch,
    model: &dyn ParameterModel,
    density: &AlignedMatrix<f64>,
    eigenvectors: &AlignedMatrix<f64>,
    eigenvalues: &[f64],
    parsed_targets: &[(String, usize)],
    include_density: bool,
    config: &mopac_core::export::cube::CubeGridConfig,
    use_gpu: bool,
) -> std::collections::HashMap<String, String> {
    let mut bundle = std::collections::HashMap::new();
    if include_density {
        bundle.insert(
            "density".to_string(),
            render_density_cube(batch, model, density, config, use_gpu),
        );
    }
    for (label, idx) in parsed_targets {
        let idx_0 = idx - 1;
        let energy_ev = eigenvalues[idx_0];
        let mo_coeffs = eigenvectors.row(idx_0);
        bundle.insert(
            label.clone(),
            render_orbital_cube(batch, model, mo_coeffs, *idx, energy_ev, config, use_gpu),
        );
    }
    bundle
}

/// Generate a volumetric Gaussian Cube (.cube) string for a Molecular Orbital (HOMO, LUMO, etc.).
#[pyfunction]
#[pyo3(signature = (
    atomic_numbers,
    coordinates,
    method = "PM6",
    orbital_index = None,
    padding_angstrom = 3.5,
    resolution_angstrom = 0.25,
    n_threads = None,
    use_gpu = false,
    charge = 0,
    cosmo_eps = None
))]
pub fn generate_orbital_cube(
    py: Python<'_>,
    atomic_numbers: Vec<u8>,
    coordinates: Vec<Vec<f64>>,
    method: &str,
    orbital_index: Option<usize>,
    padding_angstrom: f64,
    resolution_angstrom: f64,
    n_threads: Option<usize>,
    use_gpu: Option<bool>,
    charge: Option<i32>,
    cosmo_eps: Option<f64>,
) -> PyResult<String> {
    let natoms = atomic_numbers.len();
    if coordinates.len() != natoms {
        return Err(PyValueError::new_err(
            "Mismatch between atomic_numbers and coordinates length",
        ));
    }
    let coords_3d = parse_coords_matrix(&coordinates)?;
    let model = get_model(method)?;
    let batch = MolecularBatch::new_for_model(atomic_numbers, &coords_3d, model.as_ref());
    let chg = charge.unwrap_or(0);
    let nocc = compute_net_occupied_count(&batch, model.as_ref(), chg);
    let target_idx = orbital_index.unwrap_or(nocc); // 1-indexed: default is HOMO (nocc)
    if target_idx == 0 || target_idx > batch.norbs {
        return Err(PyValueError::new_err(format!(
            "orbital_index {} out of range [1, {}]",
            target_idx, batch.norbs
        )));
    }
    let target_idx_0 = target_idx - 1;
    let cosmo = cosmo_eps.map(|eps| CosmoParams {
        epsilon: eps,
        ..Default::default()
    });
    let gpu = use_gpu.unwrap_or(false);
    let config = mopac_core::export::cube::CubeGridConfig {
        padding_angstrom,
        resolution_angstrom,
        n_threads: resolve_num_threads(n_threads),
    };

    let res = py.allow_threads(|| -> Result<String, &'static str> {
        let wf = solve_property_wavefunction(&batch, model.as_ref(), true, cosmo, chg, 100, false);
        if !wf.has_valid_density() {
            return Err("SCF failed to converge for Cube generation");
        }
        let energy_ev = wf.eigenvalues()[target_idx_0];
        let mo_coeffs = wf.eigenvectors().row(target_idx_0);
        Ok(render_orbital_cube(
            &batch,
            model.as_ref(),
            mo_coeffs,
            target_idx,
            energy_ev,
            &config,
            gpu,
        ))
    });

    res.map_err(PyValueError::new_err)
}

/// Generate a volumetric Gaussian Cube (.cube) string for total electron density rho(r).
#[pyfunction]
#[pyo3(signature = (
    atomic_numbers,
    coordinates,
    method = "PM6",
    padding_angstrom = 3.5,
    resolution_angstrom = 0.25,
    n_threads = None,
    use_gpu = false,
    charge = 0,
    cosmo_eps = None
))]
pub fn generate_density_cube(
    py: Python<'_>,
    atomic_numbers: Vec<u8>,
    coordinates: Vec<Vec<f64>>,
    method: &str,
    padding_angstrom: f64,
    resolution_angstrom: f64,
    n_threads: Option<usize>,
    use_gpu: Option<bool>,
    charge: Option<i32>,
    cosmo_eps: Option<f64>,
) -> PyResult<String> {
    let natoms = atomic_numbers.len();
    if coordinates.len() != natoms {
        return Err(PyValueError::new_err(
            "Mismatch between atomic_numbers and coordinates length",
        ));
    }
    let coords_3d = parse_coords_matrix(&coordinates)?;
    let model = get_model(method)?;
    let batch = MolecularBatch::new_for_model(atomic_numbers, &coords_3d, model.as_ref());
    let chg = charge.unwrap_or(0);
    let cosmo = cosmo_eps.map(|eps| CosmoParams {
        epsilon: eps,
        ..Default::default()
    });
    let gpu = use_gpu.unwrap_or(false);
    let config = mopac_core::export::cube::CubeGridConfig {
        padding_angstrom,
        resolution_angstrom,
        n_threads: resolve_num_threads(n_threads),
    };

    let res = py.allow_threads(|| -> Result<String, &'static str> {
        let wf = solve_property_wavefunction(&batch, model.as_ref(), true, cosmo, chg, 100, false);
        if !wf.has_valid_density() {
            return Err("SCF failed to converge for Density Cube generation");
        }
        Ok(render_density_cube(
            &batch,
            model.as_ref(),
            wf.density(),
            &config,
            gpu,
        ))
    });

    res.map_err(PyValueError::new_err)
}

fn parse_orbital_label(label: &str, nocc: usize, norbs: usize) -> PyResult<usize> {
    let clean = label.trim().to_uppercase();
    if clean == "HOMO" {
        return Ok(nocc);
    }
    if clean == "LUMO" {
        if nocc >= norbs {
            return Err(PyValueError::new_err(
                "No virtual LUMO orbital available (nocc >= norbs)",
            ));
        }
        return Ok(nocc + 1);
    }
    if let Some(rest) = clean.strip_prefix("HOMO-") {
        let k: usize = rest.parse().map_err(|_| {
            PyValueError::new_err(format!("Invalid orbital specifier: '{}'", label))
        })?;
        if k >= nocc {
            return Err(PyValueError::new_err(format!(
                "HOMO-{} underflows occupied orbitals (nocc = {})",
                k, nocc
            )));
        }
        return Ok(nocc - k);
    }
    if let Some(rest) = clean.strip_prefix("LUMO+") {
        let k: usize = rest.parse().map_err(|_| {
            PyValueError::new_err(format!("Invalid orbital specifier: '{}'", label))
        })?;
        let target = nocc + 1 + k;
        if target > norbs {
            return Err(PyValueError::new_err(format!(
                "LUMO+{} exceeds total orbitals (norbs = {})",
                k, norbs
            )));
        }
        return Ok(target);
    }
    if let Ok(idx) = clean.parse::<usize>() {
        if idx == 0 || idx > norbs {
            return Err(PyValueError::new_err(format!(
                "orbital_index {} out of range [1, {}]",
                idx, norbs
            )));
        }
        return Ok(idx);
    }
    Err(PyValueError::new_err(format!(
        "Unknown orbital label '{}'. Expected 'HOMO', 'LUMO', 'HOMO-1', 'LUMO+1', or integer 1-based index",
        label
    )))
}

/// Generate a bundle of volumetric Gaussian Cube (.cube) files in a single pass.
///
/// Executes the quantum Self-Consistent Field (SCF) cycle ONCE and reuses the converged
/// density matrix and molecular orbital eigenvectors, avoiding redundant SCF solves.
///
/// Returns a dictionary mapping requested labels to Gaussian Cube formatted strings:
/// e.g. `{"density": "...", "HOMO": "...", "LUMO": "..."}`.
#[pyfunction]
#[pyo3(signature = (
    atomic_numbers,
    coordinates,
    method = "PM6",
    orbitals = None,
    include_density = true,
    padding_angstrom = 3.0,
    resolution_angstrom = 0.35,
    n_threads = None,
    use_gpu = false,
    charge = 0,
    cosmo_eps = None
))]
pub fn generate_cubes_bundle(
    py: Python<'_>,
    atomic_numbers: Vec<u8>,
    coordinates: Vec<Vec<f64>>,
    method: &str,
    orbitals: Option<Vec<String>>,
    include_density: Option<bool>,
    padding_angstrom: Option<f64>,
    resolution_angstrom: Option<f64>,
    n_threads: Option<usize>,
    use_gpu: Option<bool>,
    charge: Option<i32>,
    cosmo_eps: Option<f64>,
) -> PyResult<std::collections::HashMap<String, String>> {
    let natoms = atomic_numbers.len();
    if coordinates.len() != natoms {
        return Err(PyValueError::new_err(
            "Mismatch between atomic_numbers and coordinates length",
        ));
    }
    let coords_3d = parse_coords_matrix(&coordinates)?;
    let model = get_model(method)?;
    let batch = MolecularBatch::new_for_model(atomic_numbers, &coords_3d, model.as_ref());
    let chg = charge.unwrap_or(0);
    let nocc = compute_net_occupied_count(&batch, model.as_ref(), chg);

    let requested_orbitals =
        orbitals.unwrap_or_else(|| vec!["HOMO".to_string(), "LUMO".to_string()]);
    let mut parsed_targets = Vec::with_capacity(requested_orbitals.len());
    for orb_str in requested_orbitals {
        let idx = parse_orbital_label(&orb_str, nocc, batch.norbs)?;
        parsed_targets.push((orb_str, idx));
    }

    let do_density = include_density.unwrap_or(true);
    let gpu = use_gpu.unwrap_or(false);
    let config = mopac_core::export::cube::CubeGridConfig {
        padding_angstrom: padding_angstrom.unwrap_or(3.0),
        resolution_angstrom: resolution_angstrom.unwrap_or(0.35),
        n_threads: resolve_num_threads(n_threads),
    };
    let cosmo = cosmo_eps.map(|eps| CosmoParams {
        epsilon: eps,
        ..Default::default()
    });

    let res = py.allow_threads(
        || -> Result<std::collections::HashMap<String, String>, &'static str> {
            let wf =
                solve_property_wavefunction(&batch, model.as_ref(), true, cosmo, chg, 100, false);
            if !wf.has_valid_density() {
                return Err("SCF failed to produce valid density for Cubes bundle generation");
            }
            Ok(render_cubes_bundle_from_state(
                &batch,
                model.as_ref(),
                wf.density(),
                wf.eigenvectors(),
                wf.eigenvalues(),
                &parsed_targets,
                do_density,
                &config,
                gpu,
            ))
        },
    );

    res.map_err(PyValueError::new_err)
}

/// Mayer and Armstrong-Perkins-Stewart bond order analysis.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct BondOrderPyResult {
    /// Bond order matrix of dimension N_atoms x N_atoms
    pub bond_orders: Vec<Vec<f64>>,
    /// Total atomic valencies
    pub valencies: Vec<f64>,
    /// Active charge used in bonding
    pub active_charges: Vec<f64>,
    /// Lone pair / self charges
    pub self_charges: Vec<f64>,
    /// Free valencies
    pub free_valencies: Vec<f64>,
}

#[pymethods]
impl BondOrderPyResult {
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new_bound(py);
        dict.set_item("bond_orders", &self.bond_orders)?;
        dict.set_item("valencies", &self.valencies)?;
        dict.set_item("active_charges", &self.active_charges)?;
        dict.set_item("self_charges", &self.self_charges)?;
        dict.set_item("free_valencies", &self.free_valencies)?;
        Ok(dict)
    }
}

/// Compute Armstrong-Perkins-Stewart / Mayer bond orders and atomic valencies.
#[pyfunction]
#[pyo3(signature = (atomic_numbers, coordinates, method = "PM7", charge = 0, cosmo_eps = None))]
pub fn bond_orders(
    atomic_numbers: Vec<u8>,
    coordinates: Vec<Vec<f64>>,
    method: Option<&str>,
    charge: Option<i32>,
    cosmo_eps: Option<f64>,
) -> PyResult<BondOrderPyResult> {
    let natoms = atomic_numbers.len();
    if coordinates.len() != natoms {
        return Err(PyValueError::new_err(
            "Mismatch between atomic_numbers and coordinates length",
        ));
    }
    let coords_3d = parse_coords_matrix(&coordinates)?;
    let m_str = method.unwrap_or("PM7");
    let model = get_model(m_str)?;
    let batch = MolecularBatch::new_for_model(atomic_numbers, &coords_3d, model.as_ref());
    let chg = charge.unwrap_or(0);
    let cosmo = cosmo_eps.map(|eps| CosmoParams {
        epsilon: eps,
        ..Default::default()
    });
    let wf = solve_property_wavefunction(&batch, model.as_ref(), true, cosmo, chg, 60, false);
    if !wf.has_valid_density() {
        return Err(PyValueError::new_err(
            "SCF failed to produce valid density for bond order calculation",
        ));
    }
    Ok(build_bond_order_py_result(&batch, wf.density()))
}

/// Check whether a compatible Vulkan GPU compute device is available for hardware acceleration.
#[pyfunction]
pub fn is_gpu_available() -> bool {
    mopac_gpu::VulkanContext::new().is_ok()
}

/// Retrieve diagnostic information about the detected Vulkan GPU device (or None if unavailable).
#[pyfunction]
pub fn gpu_device_info(py: Python<'_>) -> PyResult<Option<PyObject>> {
    match mopac_gpu::VulkanContext::new() {
        Ok(ctx) => {
            let dict = pyo3::types::PyDict::new_bound(py);
            dict.set_item("device_name", &ctx.device_info.device_name)?;
            dict.set_item("is_discrete", ctx.device_info.is_discrete)?;
            dict.set_item("supports_float64", ctx.device_info.supports_float64)?;
            let api_ver_str = format!(
                "{}.{}.{}",
                ctx.device_info.api_version.0,
                ctx.device_info.api_version.1,
                ctx.device_info.api_version.2
            );
            dict.set_item("api_version", api_ver_str)?;
            Ok(Some(dict.into()))
        }
        Err(_) => Ok(None),
    }
}

/// Evaluates NxN pairwise Coulomb repulsion matrix on Vulkan GPU in FP64 or FP32.
#[pyfunction]
#[pyo3(signature = (atomic_numbers, coordinates, method = "AM1", fp32 = false))]
pub fn compute_coulomb_matrix_gpu(
    atomic_numbers: Vec<u8>,
    coordinates: Vec<[f64; 3]>,
    method: Option<&str>,
    fp32: Option<bool>,
) -> PyResult<Vec<Vec<f64>>> {
    if atomic_numbers.is_empty() {
        return Ok(vec![]);
    }
    if atomic_numbers.len() != coordinates.len() {
        return Err(PyValueError::new_err(
            "atomic_numbers and coordinates must have same length",
        ));
    }
    let ctx = std::sync::Arc::new(
        mopac_gpu::VulkanContext::new()
            .map_err(|e| PyValueError::new_err(format!("Vulkan GPU unavailable: {}", e)))?,
    );
    let model_str = method.unwrap_or("AM1");
    let model = get_model(model_str)?;
    let batch = MolecularBatch::new_for_model(atomic_numbers, &coordinates, model.as_ref());
    let n = batch.natoms;

    let use_fp32 = fp32.unwrap_or(false);
    if use_fp32 {
        let calc = mopac_gpu::GpuCoulombCalculatorFP32::new(ctx)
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
        if !ctx.device_info.supports_float64 {
            return Err(PyValueError::new_err(
                "GPU device does not support native Float64 precision (use fp32=True)",
            ));
        }
        let calc = mopac_gpu::GpuCoulombCalculator::new(ctx)
            .map_err(|e| PyValueError::new_err(format!("FP64 calculator failed: {}", e)))?;
        let mat = calc
            .compute_batch(&batch, model.as_ref())
            .map_err(|e| PyValueError::new_err(format!("GPU compute failed: {}", e)))?;
        let mut res = vec![vec![0.0f64; n]; n];
        for (i, row) in res.iter_mut().enumerate().take(n) {
            for (j, val) in row.iter_mut().enumerate().take(n) {
                *val = mat.get(i, j);
            }
        }
        Ok(res)
    }
}

fn build_bond_order_py_result(
    batch: &MolecularBatch,
    density: &AlignedMatrix<f64>,
) -> BondOrderPyResult {
    let natoms = batch.natoms;
    let bo = mopac_core::properties::bonds::compute_bond_orders(batch, density);
    let mut bo_mat = Vec::with_capacity(natoms);
    for i in 0..natoms {
        let mut row = Vec::with_capacity(natoms);
        for j in 0..natoms {
            row.push(bo.bond_orders.get(i, j));
        }
        bo_mat.push(row);
    }
    BondOrderPyResult {
        bond_orders: bo_mat,
        valencies: bo.valencies,
        active_charges: bo.active_charges,
        self_charges: bo.self_charges,
        free_valencies: bo.free_valencies,
    }
}

enum SessionWavefunction {
    Rhf {
        ws: Box<ScfWorkspace>,
        res: ScfResult,
        nocc: usize,
    },
    Uhf {
        ws: Box<UhfWorkspace>,
        res: UhfResult,
    },
}

/// Persistent quantum chemistry session caching converged SCF wavefunctions so energies,
/// analytical gradients, ESP charges, bond orders, volumetric cubes, and MECI properties
/// can all be computed without redundant SCF solves.
#[pyclass]
pub struct QuantumSession {
    atomic_numbers: Vec<u8>,
    coordinates: Vec<[f64; 3]>,
    batch: MolecularBatch,
    method: String,
    cosmo_eps: Option<f64>,
    use_nddo: bool,
    charge: i32,
    wavefunction: SessionWavefunction,
}

impl QuantumSession {
    fn density_matrix(&self) -> &AlignedMatrix<f64> {
        match &self.wavefunction {
            SessionWavefunction::Rhf { ws, .. } => &ws.density,
            SessionWavefunction::Uhf { ws, .. } => &ws.density_tot,
        }
    }

    fn mo_basis(&self) -> (&AlignedMatrix<f64>, &[f64], usize) {
        match &self.wavefunction {
            SessionWavefunction::Rhf { ws, nocc, .. } => (&ws.eigenvectors, &ws.eigenvalues, *nocc),
            SessionWavefunction::Uhf { ws, res } => {
                (&ws.eigenvectors_a, &ws.eigenvalues_a, res.n_alpha)
            }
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
        charge = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        atomic_numbers: Vec<u8>,
        coordinates: Vec<[f64; 3]>,
        method: Option<&str>,
        cosmo_eps: Option<f64>,
        use_nddo: Option<bool>,
        max_iter: Option<usize>,
        energy_tol_ev: Option<f64>,
        density_tol: Option<f64>,
        level_shift_ev: Option<f64>,
        damping: Option<f64>,
        use_gpu: Option<bool>,
        uhf: Option<bool>,
        multiplicity: Option<usize>,
        charge: Option<i32>,
    ) -> PyResult<Self> {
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

        let m_str = method.unwrap_or("PM6");
        let model = get_model(m_str)?;
        let mut total_valence_elecs = 0.0;
        for &z in &atomic_numbers {
            if let Some(p) = model.get_element(z) {
                total_valence_elecs += p.core_charge;
            } else {
                return Err(PyValueError::new_err(format!(
                    "Unsupported element Z={} for semi-empirical method '{}'",
                    z, m_str
                )));
            }
        }

        let chg = charge.unwrap_or(0);
        let nelec_signed = total_valence_elecs.round() as i64 - chg as i64;
        let is_open_shell = (nelec_signed % 2) != 0;
        let run_as_uhf = uhf.unwrap_or(false) || is_open_shell;

        let batch =
            MolecularBatch::new_for_model(atomic_numbers.clone(), &coordinates, model.as_ref());
        let cosmo = cosmo_eps.map(|eps| CosmoParams {
            epsilon: eps,
            ..Default::default()
        });
        let nddo = use_nddo.unwrap_or(true);
        let max_it = max_iter.unwrap_or(60);
        let e_tol = energy_tol_ev.unwrap_or(1e-7);
        let d_tol = density_tol.unwrap_or(1e-6);
        let l_shift = level_shift_ev.unwrap_or(0.0);
        let damp = damping.unwrap_or(0.5);
        let gpu = use_gpu.unwrap_or(false);

        let wavefunction = py.allow_threads(|| {
            if run_as_uhf {
                let mult = multiplicity.unwrap_or(if is_open_shell { 2 } else { 1 });
                let uhf_opts = UhfOptions {
                    multiplicity: mult,
                    charge: chg,
                    max_iter: max_it,
                    energy_tol_ev: e_tol,
                    density_tol: d_tol,
                    damping: damp,
                    use_nddo: nddo,
                    cosmo,
                    ..Default::default()
                };
                let mut uhf_ws = UhfWorkspace::new(batch.norbs);
                let uhf_res =
                    run_uhf_scf_with_options(&batch, model.as_ref(), &mut uhf_ws, &uhf_opts);
                SessionWavefunction::Uhf {
                    ws: Box::new(uhf_ws),
                    res: uhf_res,
                }
            } else {
                let (ws, res) = run_converged_rhf_scf(
                    &batch,
                    model.as_ref(),
                    nddo,
                    cosmo,
                    chg,
                    max_it,
                    max_it.max(120),
                    e_tol,
                    d_tol,
                    l_shift,
                    damp,
                    gpu,
                );
                let nocc = (nelec_signed.max(0) as usize) / 2;
                SessionWavefunction::Rhf {
                    ws: Box::new(ws),
                    res,
                    nocc,
                }
            }
        });

        Ok(Self {
            atomic_numbers,
            coordinates,
            batch,
            method: m_str.to_string(),
            cosmo_eps,
            use_nddo: nddo,
            charge: chg,
            wavefunction,
        })
    }

    #[getter]
    fn method(&self) -> &str {
        &self.method
    }

    #[getter]
    fn cosmo_eps(&self) -> Option<f64> {
        self.cosmo_eps
    }

    #[getter]
    fn use_nddo(&self) -> bool {
        self.use_nddo
    }

    #[getter]
    fn charge(&self) -> i32 {
        self.charge
    }

    #[getter]
    fn atomic_numbers(&self) -> Vec<u8> {
        self.atomic_numbers.clone()
    }

    #[getter]
    fn coordinates(&self) -> Vec<[f64; 3]> {
        self.coordinates.clone()
    }

    #[getter]
    fn num_orbitals(&self) -> usize {
        self.batch.norbs
    }

    #[getter]
    fn is_uhf(&self) -> bool {
        matches!(self.wavefunction, SessionWavefunction::Uhf { .. })
    }

    #[getter]
    fn converged(&self) -> bool {
        match &self.wavefunction {
            SessionWavefunction::Rhf { res, .. } => res.converged,
            SessionWavefunction::Uhf { res, .. } => res.converged,
        }
    }

    #[getter]
    fn scf_iterations(&self) -> usize {
        match &self.wavefunction {
            SessionWavefunction::Rhf { res, .. } => res.iterations,
            SessionWavefunction::Uhf { res, .. } => res.iterations,
        }
    }

    #[getter]
    fn total_energy_ev(&self) -> f64 {
        match &self.wavefunction {
            SessionWavefunction::Rhf { res, .. } => res.total_energy_ev,
            SessionWavefunction::Uhf { res, .. } => res.total_energy_ev,
        }
    }

    #[getter]
    fn electronic_energy_ev(&self) -> f64 {
        match &self.wavefunction {
            SessionWavefunction::Rhf { res, .. } => res.electronic_energy_ev,
            SessionWavefunction::Uhf { res, .. } => res.electronic_energy_ev,
        }
    }

    #[getter]
    fn nuclear_repulsion_ev(&self) -> f64 {
        match &self.wavefunction {
            SessionWavefunction::Rhf { res, .. } => res.nuclear_repulsion_ev,
            SessionWavefunction::Uhf { res, .. } => res.nuclear_repulsion_ev,
        }
    }

    #[getter]
    fn homo_energy_ev(&self) -> f64 {
        match &self.wavefunction {
            SessionWavefunction::Rhf { res, .. } => res.homo_energy_ev,
            SessionWavefunction::Uhf { res, .. } => res.homo_a_energy_ev,
        }
    }

    #[getter]
    fn lumo_energy_ev(&self) -> f64 {
        match &self.wavefunction {
            SessionWavefunction::Rhf { res, .. } => res.lumo_energy_ev,
            SessionWavefunction::Uhf { res, .. } => res.lumo_a_energy_ev,
        }
    }

    #[getter]
    fn homo_lumo_gap_ev(&self) -> f64 {
        self.lumo_energy_ev() - self.homo_energy_ev()
    }

    #[pyo3(signature = (compute_gradients = true, dispersion = None, h_bonds = false))]
    fn calculate(
        &self,
        py: Python<'_>,
        compute_gradients: Option<bool>,
        dispersion: Option<&str>,
        h_bonds: Option<bool>,
    ) -> PyResult<CalculationResult> {
        let model = get_model(&self.method)?;
        let mut batch = self.batch.clone();
        let comp_grads = compute_gradients.unwrap_or(true);
        let hb = h_bonds.unwrap_or(false);
        py.allow_threads(|| {
            let wfn = match &self.wavefunction {
                SessionWavefunction::Rhf { ws, res, .. } => ConvergedWavefunction::Rhf { ws, res },
                SessionWavefunction::Uhf { ws, res } => ConvergedWavefunction::Uhf { ws, res },
            };
            finalize_calculation_result(
                &mut batch,
                model.as_ref(),
                &self.method,
                wfn,
                dispersion,
                hb,
                self.use_nddo,
                self.charge,
                comp_grads,
                None,
            )
        })
    }

    #[pyo3(signature = (points_per_shell = 64, n_threads = None))]
    fn esp_charges(
        &self,
        py: Python<'_>,
        points_per_shell: Option<usize>,
        n_threads: Option<usize>,
    ) -> PyResult<EspResultPy> {
        let model = get_model(&self.method)?;
        let opts = EspOptions {
            shell_multipliers: vec![1.4, 1.6, 1.8, 2.0],
            points_per_shell: points_per_shell.unwrap_or(64),
            net_charge: self.charge as f64,
            n_threads: resolve_num_threads(n_threads),
        };
        let density = self.density_matrix();
        let res = py
            .allow_threads(|| compute_esp_charges(&self.batch, model.as_ref(), density, &opts))
            .map_err(PyValueError::new_err)?;
        Ok(EspResultPy {
            charges: res.charges,
            dipole_debye: res.dipole_debye,
            dipole_magnitude_debye: res.dipole_magnitude_debye,
            rms_error_ev: res.rms_error_ev,
            num_grid_points: res.num_grid_points,
        })
    }

    fn bond_orders(&self) -> PyResult<BondOrderPyResult> {
        Ok(build_bond_order_py_result(
            &self.batch,
            self.density_matrix(),
        ))
    }

    #[pyo3(signature = (padding_angstrom = 3.5, resolution_angstrom = 0.25, n_threads = None, use_gpu = false))]
    fn generate_density_cube(
        &self,
        py: Python<'_>,
        padding_angstrom: Option<f64>,
        resolution_angstrom: Option<f64>,
        n_threads: Option<usize>,
        use_gpu: Option<bool>,
    ) -> PyResult<String> {
        let model = get_model(&self.method)?;
        let config = mopac_core::export::cube::CubeGridConfig {
            padding_angstrom: padding_angstrom.unwrap_or(3.5),
            resolution_angstrom: resolution_angstrom.unwrap_or(0.25),
            n_threads: resolve_num_threads(n_threads),
        };
        let gpu = use_gpu.unwrap_or(false);
        let density = self.density_matrix();
        Ok(py.allow_threads(|| {
            render_density_cube(&self.batch, model.as_ref(), density, &config, gpu)
        }))
    }

    #[pyo3(signature = (orbital_index = None, padding_angstrom = 3.5, resolution_angstrom = 0.25, n_threads = None, use_gpu = false))]
    fn generate_orbital_cube(
        &self,
        py: Python<'_>,
        orbital_index: Option<usize>,
        padding_angstrom: Option<f64>,
        resolution_angstrom: Option<f64>,
        n_threads: Option<usize>,
        use_gpu: Option<bool>,
    ) -> PyResult<String> {
        let model = get_model(&self.method)?;
        let (eigenvectors, eigenvalues, nocc) = self.mo_basis();
        let target_idx = orbital_index.unwrap_or(nocc);
        if target_idx == 0 || target_idx > self.batch.norbs {
            return Err(PyValueError::new_err(format!(
                "orbital_index {} out of range [1, {}]",
                target_idx, self.batch.norbs
            )));
        }
        let target_idx_0 = target_idx - 1;
        let energy_ev = eigenvalues[target_idx_0];
        let mo_coeffs = eigenvectors.row(target_idx_0);
        let config = mopac_core::export::cube::CubeGridConfig {
            padding_angstrom: padding_angstrom.unwrap_or(3.5),
            resolution_angstrom: resolution_angstrom.unwrap_or(0.25),
            n_threads: resolve_num_threads(n_threads),
        };
        let gpu = use_gpu.unwrap_or(false);
        Ok(py.allow_threads(|| {
            render_orbital_cube(
                &self.batch,
                model.as_ref(),
                mo_coeffs,
                target_idx,
                energy_ev,
                &config,
                gpu,
            )
        }))
    }

    #[pyo3(signature = (orbitals = None, include_density = true, padding_angstrom = 3.0, resolution_angstrom = 0.35, n_threads = None, use_gpu = false))]
    fn generate_cubes_bundle(
        &self,
        py: Python<'_>,
        orbitals: Option<Vec<String>>,
        include_density: Option<bool>,
        padding_angstrom: Option<f64>,
        resolution_angstrom: Option<f64>,
        n_threads: Option<usize>,
        use_gpu: Option<bool>,
    ) -> PyResult<std::collections::HashMap<String, String>> {
        let model = get_model(&self.method)?;
        let (eigenvectors, eigenvalues, nocc) = self.mo_basis();
        let requested_orbitals =
            orbitals.unwrap_or_else(|| vec!["HOMO".to_string(), "LUMO".to_string()]);
        let mut parsed_targets = Vec::with_capacity(requested_orbitals.len());
        for orb_str in requested_orbitals {
            let idx = parse_orbital_label(&orb_str, nocc, self.batch.norbs)?;
            parsed_targets.push((orb_str, idx));
        }
        let do_density = include_density.unwrap_or(true);
        let config = mopac_core::export::cube::CubeGridConfig {
            padding_angstrom: padding_angstrom.unwrap_or(3.0),
            resolution_angstrom: resolution_angstrom.unwrap_or(0.35),
            n_threads: resolve_num_threads(n_threads),
        };
        let gpu = use_gpu.unwrap_or(false);
        let density = self.density_matrix();
        Ok(py.allow_threads(|| {
            render_cubes_bundle_from_state(
                &self.batch,
                model.as_ref(),
                density,
                eigenvectors,
                eigenvalues,
                &parsed_targets,
                do_density,
                &config,
                gpu,
            )
        }))
    }

    #[pyo3(signature = (active_orbitals = 2, target_root = 1))]
    fn meci(
        &self,
        active_orbitals: Option<usize>,
        target_root: Option<usize>,
    ) -> PyResult<MeciPyResult> {
        let model = get_model(&self.method)?;
        let mut batch = self.batch.clone();
        match &self.wavefunction {
            SessionWavefunction::Rhf { ws, res, nocc } => run_meci_from_scf(
                &mut batch,
                model.as_ref(),
                ws,
                res,
                *nocc,
                active_orbitals,
                target_root,
                self.use_nddo,
            ),
            SessionWavefunction::Uhf { .. } => Err(PyValueError::new_err(
                "MECI requires a restricted closed-shell RHF reference",
            )),
        }
    }
}

/// MOPAC_RS Python Module
#[pymodule]
fn mopac_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<Am1BccPyResult>()?;
    m.add_class::<CalculationResult>()?;
    m.add_class::<QuantumSession>()?;
    m.add_class::<OptimizationPyResult>()?;
    m.add_class::<TransitionStatePyResult>()?;
    m.add_class::<NormalModePy>()?;
    m.add_class::<ThermodynamicsPy>()?;
    m.add_class::<VibrationalResultPy>()?;
    m.add_class::<IrcPointPy>()?;
    m.add_class::<IrcPyResult>()?;
    m.add_class::<DrcFramePy>()?;
    m.add_class::<DrcPyResult>()?;
    m.add_class::<SaddlePointPy>()?;
    m.add_class::<SaddlePyResult>()?;
    m.add_class::<CiStatePy>()?;
    m.add_class::<MeciPyResult>()?;
    m.add_class::<UvVisSpectrumPy>()?;
    m.add_class::<PbcResultPy>()?;
    m.add_class::<EspResultPy>()?;
    m.add_class::<PolarizabilityPyResult>()?;
    m.add_class::<MozymeLmoPy>()?;
    m.add_class::<MozymePyResult>()?;
    m.add_class::<MopacCalculator>()?;
    m.add_function(wrap_pyfunction!(calculate, m)?)?;
    m.add_function(wrap_pyfunction!(optimize, m)?)?;
    m.add_function(wrap_pyfunction!(transition_state, m)?)?;
    m.add_function(wrap_pyfunction!(frequencies, m)?)?;
    m.add_function(wrap_pyfunction!(esp_charges, m)?)?;
    m.add_function(wrap_pyfunction!(irc, m)?)?;
    m.add_function(wrap_pyfunction!(drc, m)?)?;
    m.add_function(wrap_pyfunction!(saddle, m)?)?;
    m.add_function(wrap_pyfunction!(meci, m)?)?;
    m.add_function(wrap_pyfunction!(uv_vis_spectrum, m)?)?;
    m.add_function(wrap_pyfunction!(pbc, m)?)?;
    m.add_function(wrap_pyfunction!(pbc_solrot, m)?)?;
    m.add_function(wrap_pyfunction!(is_gpu_available, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_device_info, m)?)?;
    m.add_function(wrap_pyfunction!(compute_coulomb_matrix_gpu, m)?)?;
    m.add_function(wrap_pyfunction!(polarizability, m)?)?;
    m.add_function(wrap_pyfunction!(mozyme, m)?)?;
    m.add_function(wrap_pyfunction!(am1_bcc, m)?)?;
    m.add_function(wrap_pyfunction!(export_sdf, m)?)?;
    m.add_function(wrap_pyfunction!(export_trajectory_xyz, m)?)?;
    m.add_function(wrap_pyfunction!(export_molstar_pdb, m)?)?;
    m.add_function(wrap_pyfunction!(export_mmcif_with_charges, m)?)?;
    m.add_function(wrap_pyfunction!(export_mvs_session, m)?)?;
    m.add_function(wrap_pyfunction!(generate_orbital_cube, m)?)?;
    m.add_function(wrap_pyfunction!(generate_density_cube, m)?)?;
    m.add_function(wrap_pyfunction!(generate_cubes_bundle, m)?)?;
    m.add_class::<BondOrderPyResult>()?;
    m.add_function(wrap_pyfunction!(bond_orders, m)?)?;
    m.add_function(wrap_pyfunction!(set_num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(get_num_threads, m)?)?;

    let py = m.py();
    let py_code = r#"
def from_rdkit(mol, conf_id=-1):
    """Extract atomic numbers and 3D Cartesian coordinates from an RDKit Mol object."""
    conf = mol.GetConformer(conf_id)
    atomic_numbers = [atom.GetAtomicNum() for atom in mol.GetAtoms()]
    coords = [list(conf.GetAtomPosition(i)) for i in range(len(atomic_numbers))]
    return atomic_numbers, coords

def from_ase(atoms):
    """Extract atomic numbers and 3D Cartesian coordinates from an ASE Atoms object."""
    atomic_numbers = atoms.get_atomic_numbers().tolist()
    coords = atoms.get_positions().tolist()
    return atomic_numbers, coords

try:
    from ase.calculators.calculator import Calculator, all_changes
    import numpy as np

    class MopacASECalculator(Calculator):
        """Atomic Simulation Environment (ASE) Calculator backed by MOPAC_RS."""
        implemented_properties = ['energy', 'forces', 'dipole', 'charges']

        def __init__(self, method='PM6', dispersion=None, cosmo_eps=None, use_nddo=True, **kwargs):
            super().__init__(**kwargs)
            self.method = method
            self.dispersion = dispersion
            self.cosmo_eps = cosmo_eps
            self.use_nddo = use_nddo

        def calculate(self, atoms=None, properties=['energy'], system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            atomic_numbers = atoms.get_atomic_numbers().tolist()
            coordinates = atoms.get_positions().tolist()
            calc_res = calculate(
                atomic_numbers,
                coordinates,
                method=self.method,
                dispersion=self.dispersion,
                cosmo_eps=self.cosmo_eps,
                use_nddo=self.use_nddo
            )
            self.results['energy'] = calc_res.total_energy_ev
            self.results['forces'] = -np.array(calc_res.gradients_ev_angstrom)
            self.results['dipole'] = np.array(calc_res.dipole_debye[:3])
            self.results['charges'] = np.array(calc_res.mulliken_charges)
except ImportError:
    class MopacASECalculator:
        def __init__(self, *args, **kwargs):
            raise ImportError("ase and numpy are required to instantiate MopacASECalculator")

try:
    import torch

    class MopacEnergyFunction(torch.autograd.Function):
        """Differentiable PyTorch autograd bridge to MOPAC_RS semi-empirical quantum engine."""
        @staticmethod
        def forward(ctx, coords, atomic_numbers, method="AM1", dispersion=None, cosmo_eps=None, use_nddo=True):
            coords_np = coords.detach().cpu().numpy().tolist()
            calc_res = calculate(
                atomic_numbers,
                coords_np,
                method=method,
                dispersion=dispersion,
                cosmo_eps=cosmo_eps,
                use_nddo=use_nddo
            )
            grad_tensor = torch.tensor(calc_res.gradients_ev_angstrom, dtype=coords.dtype, device=coords.device)
            ctx.save_for_backward(grad_tensor)
            return torch.tensor(calc_res.total_energy_ev, dtype=coords.dtype, device=coords.device)

        @staticmethod
        def backward(ctx, grad_output):
            grad_tensor, = ctx.saved_tensors
            return grad_output * grad_tensor, None, None, None, None, None

    class MopacPotential(torch.nn.Module):
        """Differentiable Semi-Empirical Quantum Potential Module for PyTorch and TorchMD."""
        def __init__(self, atomic_numbers, method="AM1", dispersion=None, cosmo_eps=None, use_nddo=True):
            super().__init__()
            self.atomic_numbers = list(atomic_numbers)
            self.method = method
            self.dispersion = dispersion
            self.cosmo_eps = cosmo_eps
            self.use_nddo = use_nddo

        def forward(self, coords):
            return MopacEnergyFunction.apply(
                coords,
                self.atomic_numbers,
                self.method,
                self.dispersion,
                self.cosmo_eps,
                self.use_nddo
            )
except ImportError:
    class MopacPotential:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch ('torch') is required to instantiate MopacPotential")

__all__ = list(__all__) + ["from_rdkit", "from_ase", "MopacASECalculator", "MopacPotential"]
"#;

    let dict = m.dict();
    py.run_bound(py_code, Some(&dict), Some(&dict))?;

    Ok(())
}
