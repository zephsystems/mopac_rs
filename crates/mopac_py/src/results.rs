//! Python result classes exposed via PyO3.
//!
//! Licensed under the Apache License, Version 2.0 (the "License").

use mopac_core::constants::codata2018::EV_TO_KCAL_MOL;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn render_html_table(title: &str, badge: &str, rows: &[(&str, String)]) -> String {
    let mut out = String::with_capacity(512 + rows.len() * 96);
    out.push_str(
        "<div style=\"font-family:ui-sans-serif,system-ui,-apple-system,sans-serif;\
border:1px solid rgba(128,128,128,0.3);border-radius:8px;padding:10px 14px;\
max-width:560px;margin:6px 0;\">",
    );
    out.push_str(&format!(
        "<div style=\"display:flex;justify-content:space-between;align-items:center;\
border-bottom:1px solid rgba(128,128,128,0.22);padding-bottom:6px;margin-bottom:6px;\">\
<strong>{}</strong><span style=\"font-size:12px;opacity:0.8;\">{}</span></div>",
        html_escape(title),
        html_escape(badge)
    ));
    out.push_str("<table style=\"width:100%;border-collapse:collapse;font-size:13px;\">");
    for (k, v) in rows {
        out.push_str(&format!(
            "<tr><td style=\"padding:3px 8px 3px 0;opacity:0.82;\">{}</td>\
<td style=\"padding:3px 0;text-align:right;font-family:ui-monospace,monospace;\">{}</td></tr>",
            html_escape(k),
            html_escape(v)
        ));
    }
    out.push_str("</table></div>");
    out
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
    /// Cartesian analytical energy gradients in eV / Å (shape: [natoms, 3])
    pub gradients_ev_angstrom: Vec<[f64; 3]>,
    /// Cartesian analytical energy gradients in kcal / (mol * Å) (shape: [natoms, 3])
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
    /// Whether universal GPU (CUDA or Vulkan) acceleration was actually used in this pass
    pub gpu_used: bool,
    /// Reason for falling back to CPU when `use_gpu=True` could not dispatch to GPU
    pub gpu_fallback_reason: Option<String>,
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
    pub fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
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
        dict.set_item("gpu_used", self.gpu_used)?;
        dict.set_item("gpu_fallback_reason", &self.gpu_fallback_reason)?;
        Ok(dict)
    }

    pub fn _repr_html_(&self) -> String {
        let badge = if self.converged {
            "converged"
        } else {
            "unconverged"
        };
        let backend = if self.gpu_used {
            "GPU + CPU"
        } else {
            "CPU SIMD"
        };
        render_html_table(
            "mopac_py Single-Point",
            badge,
            &[
                ("Total Energy", format!("{:.6} eV", self.total_energy_ev)),
                (
                    "Heat of Formation",
                    format!("{:.3} kcal/mol", self.heat_of_formation_kcal),
                ),
                ("Dipole Moment", format!("{:.4} D", self.dipole_debye[3])),
                (
                    "HOMO / LUMO",
                    format!("{:.3} / {:.3} eV", self.homo_energy_ev, self.lumo_energy_ev),
                ),
                ("HOMO-LUMO Gap", format!("{:.3} eV", self.homo_lumo_gap_ev)),
                (
                    "SCF Iterations",
                    format!("{} ({})", self.scf_iterations, backend),
                ),
            ],
        )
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
    /// Silent alias for `final_grad_rms_kcal_mol_angstrom` in kcal / (mol * Å)
    pub final_grad_rms: f64,
    /// Silent alias for `final_grad_max_kcal_mol_angstrom` in kcal / (mol * Å)
    pub final_grad_max: f64,
    /// Final RMS gradient in kcal / (mol * Å)
    pub final_grad_rms_kcal_mol_angstrom: f64,
    /// Final maximum gradient component in kcal / (mol * Å)
    pub final_grad_max_kcal_mol_angstrom: f64,
    /// Final RMS gradient in eV / Å
    pub final_grad_rms_ev_angstrom: f64,
    /// Final maximum gradient component in eV / Å
    pub final_grad_max_ev_angstrom: f64,
    /// Optimized Cartesian coordinates in Å (shape: [natoms, 3])
    pub coordinates: Vec<[f64; 3]>,
    /// Final calculation result at optimized geometry
    pub final_result: CalculationResult,
}

impl OptimizationPyResult {
    pub fn from_parts(
        converged: bool,
        cycles: usize,
        initial_energy_ev: f64,
        final_energy_ev: f64,
        grad_rms_kcal: f64,
        grad_max_kcal: f64,
        coordinates: Vec<[f64; 3]>,
        final_result: CalculationResult,
    ) -> Self {
        Self {
            converged,
            cycles,
            initial_energy_ev,
            final_energy_ev,
            final_heat_of_formation_kcal: final_result.heat_of_formation_kcal,
            final_grad_rms: grad_rms_kcal,
            final_grad_max: grad_max_kcal,
            final_grad_rms_kcal_mol_angstrom: grad_rms_kcal,
            final_grad_max_kcal_mol_angstrom: grad_max_kcal,
            final_grad_rms_ev_angstrom: grad_rms_kcal / EV_TO_KCAL_MOL,
            final_grad_max_ev_angstrom: grad_max_kcal / EV_TO_KCAL_MOL,
            coordinates,
            final_result,
        }
    }
}

#[pymethods]
impl OptimizationPyResult {
    fn __repr__(&self) -> String {
        format!(
            "<OptimizationPyResult converged={} cycles={} E_final={:.6} eV, dHf={:.3} kcal/mol, grad_rms={:.4} kcal/(mol*A)>",
            self.converged,
            self.cycles,
            self.final_energy_ev,
            self.final_heat_of_formation_kcal,
            self.final_grad_rms_kcal_mol_angstrom
        )
    }

    pub fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new_bound(py);
        dict.set_item("converged", self.converged)?;
        dict.set_item("cycles", self.cycles)?;
        dict.set_item("initial_energy_ev", self.initial_energy_ev)?;
        dict.set_item("final_energy_ev", self.final_energy_ev)?;
        dict.set_item(
            "final_heat_of_formation_kcal",
            self.final_heat_of_formation_kcal,
        )?;
        dict.set_item("final_grad_rms", self.final_grad_rms)?;
        dict.set_item("final_grad_max", self.final_grad_max)?;
        dict.set_item(
            "final_grad_rms_kcal_mol_angstrom",
            self.final_grad_rms_kcal_mol_angstrom,
        )?;
        dict.set_item(
            "final_grad_max_kcal_mol_angstrom",
            self.final_grad_max_kcal_mol_angstrom,
        )?;
        dict.set_item(
            "final_grad_rms_ev_angstrom",
            self.final_grad_rms_ev_angstrom,
        )?;
        dict.set_item(
            "final_grad_max_ev_angstrom",
            self.final_grad_max_ev_angstrom,
        )?;
        dict.set_item("coordinates", &self.coordinates)?;
        dict.set_item("final_result", self.final_result.to_dict(py)?)?;
        Ok(dict)
    }

    pub fn _repr_html_(&self) -> String {
        let badge = if self.converged {
            "converged"
        } else {
            "unconverged"
        };
        render_html_table(
            "mopac_py Geometry Optimization",
            badge,
            &[
                ("Cycles", format!("{}", self.cycles)),
                (
                    "Initial Energy",
                    format!("{:.6} eV", self.initial_energy_ev),
                ),
                ("Final Energy", format!("{:.6} eV", self.final_energy_ev)),
                (
                    "Heat of Formation",
                    format!("{:.3} kcal/mol", self.final_heat_of_formation_kcal),
                ),
                (
                    "RMS Gradient",
                    format!(
                        "{:.4} kcal/(mol·Å)  ({:.5} eV/Å)",
                        self.final_grad_rms_kcal_mol_angstrom, self.final_grad_rms_ev_angstrom
                    ),
                ),
                (
                    "Max Gradient",
                    format!(
                        "{:.4} kcal/(mol·Å)  ({:.5} eV/Å)",
                        self.final_grad_max_kcal_mol_angstrom, self.final_grad_max_ev_angstrom
                    ),
                ),
            ],
        )
    }
}

/// Result of transition state search via Eigenvector Following.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct TransitionStatePyResult {
    pub converged: bool,
    pub cycles: usize,
    pub final_energy_ev: f64,
    pub final_heat_of_formation_kcal: f64,
    pub initial_grad_rms: f64,
    pub final_grad_rms: f64,
    pub final_grad_max: f64,
    pub initial_grad_rms_kcal_mol_angstrom: f64,
    pub final_grad_rms_kcal_mol_angstrom: f64,
    pub final_grad_max_kcal_mol_angstrom: f64,
    pub initial_grad_rms_ev_angstrom: f64,
    pub final_grad_rms_ev_angstrom: f64,
    pub final_grad_max_ev_angstrom: f64,
    pub ts_mode_eigenvalue: f64,
    pub ts_mode_index: usize,
    pub coordinates: Vec<[f64; 3]>,
    pub final_result: CalculationResult,
}

impl TransitionStatePyResult {
    pub fn from_parts(
        converged: bool,
        cycles: usize,
        final_energy_ev: f64,
        initial_grad_rms_kcal: f64,
        final_grad_rms_kcal: f64,
        final_grad_max_kcal: f64,
        ts_mode_eigenvalue: f64,
        ts_mode_index: usize,
        coordinates: Vec<[f64; 3]>,
        final_result: CalculationResult,
    ) -> Self {
        Self {
            converged,
            cycles,
            final_energy_ev,
            final_heat_of_formation_kcal: final_result.heat_of_formation_kcal,
            initial_grad_rms: initial_grad_rms_kcal,
            final_grad_rms: final_grad_rms_kcal,
            final_grad_max: final_grad_max_kcal,
            initial_grad_rms_kcal_mol_angstrom: initial_grad_rms_kcal,
            final_grad_rms_kcal_mol_angstrom: final_grad_rms_kcal,
            final_grad_max_kcal_mol_angstrom: final_grad_max_kcal,
            initial_grad_rms_ev_angstrom: initial_grad_rms_kcal / EV_TO_KCAL_MOL,
            final_grad_rms_ev_angstrom: final_grad_rms_kcal / EV_TO_KCAL_MOL,
            final_grad_max_ev_angstrom: final_grad_max_kcal / EV_TO_KCAL_MOL,
            ts_mode_eigenvalue,
            ts_mode_index,
            coordinates,
            final_result,
        }
    }
}

#[pymethods]
impl TransitionStatePyResult {
    fn __repr__(&self) -> String {
        format!(
            "<TransitionStatePyResult converged={} cycles={} E_final={:.6} eV, dHf={:.3} kcal/mol, ts_mode_val={:.3}, grad_rms={:.4} kcal/(mol*A)>",
            self.converged,
            self.cycles,
            self.final_energy_ev,
            self.final_heat_of_formation_kcal,
            self.ts_mode_eigenvalue,
            self.final_grad_rms_kcal_mol_angstrom
        )
    }

    pub fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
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
        dict.set_item(
            "initial_grad_rms_kcal_mol_angstrom",
            self.initial_grad_rms_kcal_mol_angstrom,
        )?;
        dict.set_item(
            "final_grad_rms_kcal_mol_angstrom",
            self.final_grad_rms_kcal_mol_angstrom,
        )?;
        dict.set_item(
            "final_grad_max_kcal_mol_angstrom",
            self.final_grad_max_kcal_mol_angstrom,
        )?;
        dict.set_item(
            "initial_grad_rms_ev_angstrom",
            self.initial_grad_rms_ev_angstrom,
        )?;
        dict.set_item(
            "final_grad_rms_ev_angstrom",
            self.final_grad_rms_ev_angstrom,
        )?;
        dict.set_item(
            "final_grad_max_ev_angstrom",
            self.final_grad_max_ev_angstrom,
        )?;
        dict.set_item("ts_mode_eigenvalue", self.ts_mode_eigenvalue)?;
        dict.set_item("ts_mode_index", self.ts_mode_index)?;
        dict.set_item("coordinates", &self.coordinates)?;
        dict.set_item("final_result", self.final_result.to_dict(py)?)?;
        Ok(dict)
    }

    pub fn _repr_html_(&self) -> String {
        let badge = if self.converged {
            "converged"
        } else {
            "unconverged"
        };
        render_html_table(
            "mopac_py Transition State",
            badge,
            &[
                ("Cycles", format!("{}", self.cycles)),
                ("Final Energy", format!("{:.6} eV", self.final_energy_ev)),
                (
                    "Heat of Formation",
                    format!("{:.3} kcal/mol", self.final_heat_of_formation_kcal),
                ),
                (
                    "RMS Gradient",
                    format!(
                        "{:.4} kcal/(mol·Å)  ({:.5} eV/Å)",
                        self.final_grad_rms_kcal_mol_angstrom, self.final_grad_rms_ev_angstrom
                    ),
                ),
                (
                    "TS Mode Eigenvalue",
                    format!("{:.4}", self.ts_mode_eigenvalue),
                ),
            ],
        )
    }
}

/// Normal vibrational mode with harmonic frequency and Cartesian displacement vectors.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct NormalModePy {
    pub frequency_cm1: f64,
    pub reduced_mass_amu: f64,
    pub force_constant_mdyne_a: f64,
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

    pub fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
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
    pub zpve_kcal_mol: f64,
    pub e_vib_cal_mol: f64,
    pub e_rot_cal_mol: f64,
    pub e_trans_cal_mol: f64,
    pub enthalpy_thermal_cal_mol: f64,
    pub cv_vib_cal_k_mol: f64,
    pub cv_rot_cal_k_mol: f64,
    pub cp_trans_cal_k_mol: f64,
    pub cp_total_cal_k_mol: f64,
    pub entropy_vib_cal_k_mol: f64,
    pub entropy_rot_cal_k_mol: f64,
    pub entropy_trans_cal_k_mol: f64,
    pub entropy_total_cal_k_mol: f64,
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

    pub fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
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

    pub fn _repr_html_(&self) -> String {
        render_html_table(
            "mopac_py Thermochemistry",
            &format!("{:.1} K", self.temperature_k),
            &[
                ("ZPVE", format!("{:.3} kcal/mol", self.zpve_kcal_mol)),
                (
                    "Thermal Enthalpy",
                    format!("{:.2} cal/mol", self.enthalpy_thermal_cal_mol),
                ),
                (
                    "Total Entropy S°",
                    format!("{:.2} cal/(mol·K)", self.entropy_total_cal_k_mol),
                ),
                (
                    "Total Cp",
                    format!("{:.2} cal/(mol·K)", self.cp_total_cal_k_mol),
                ),
                (
                    "Gibbs Correction",
                    format!("{:.3} kcal/mol", self.gibbs_correction_kcal_mol),
                ),
            ],
        )
    }
}

/// Comprehensive results of Hessian and normal coordinate analysis.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct VibrationalResultPy {
    pub all_frequencies_cm1: Vec<f64>,
    pub vibrational_frequencies_cm1: Vec<f64>,
    pub normal_modes: Vec<NormalModePy>,
    pub zpve_kcal_mol: f64,
    pub thermo: ThermodynamicsPy,
    pub is_transition_state: bool,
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

    pub fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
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
        let modes_list = PyList::empty_bound(py);
        for m in &self.normal_modes {
            modes_list.append(m.to_dict(py)?)?;
        }
        dict.set_item("normal_modes", modes_list)?;
        Ok(dict)
    }

    pub fn _repr_html_(&self) -> String {
        let imag_count = self
            .vibrational_frequencies_cm1
            .iter()
            .filter(|&&f| f < 0.0)
            .count();
        let min_f = self
            .vibrational_frequencies_cm1
            .first()
            .copied()
            .unwrap_or(0.0);
        let max_f = self
            .vibrational_frequencies_cm1
            .last()
            .copied()
            .unwrap_or(0.0);
        let badge = if self.is_transition_state {
            "transition state"
        } else {
            "minimum"
        };
        render_html_table(
            "mopac_py Vibrational Frequencies",
            badge,
            &[
                (
                    "Vibrational Modes",
                    format!(
                        "{} (imaginary: {})",
                        self.vibrational_frequencies_cm1.len(),
                        imag_count
                    ),
                ),
                (
                    "Frequency Range",
                    format!("{:.1} .. {:.1} cm^-1", min_f, max_f),
                ),
                ("ZPVE", format!("{:.3} kcal/mol", self.zpve_kcal_mol)),
                (
                    "Total Entropy S°",
                    format!(
                        "{:.2} cal/(mol·K) @ {:.1} K",
                        self.thermo.entropy_total_cal_k_mol, self.thermo.temperature_k
                    ),
                ),
                (
                    "Gibbs Correction",
                    format!("{:.3} kcal/mol", self.thermo.gibbs_correction_kcal_mol),
                ),
            ],
        )
    }
}

/// Merz-Singh-Kollman Electrostatic Potential (ESP) fitting result.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct EspResultPy {
    pub charges: Vec<f64>,
    pub dipole_debye: [f64; 3],
    pub dipole_magnitude_debye: f64,
    pub rms_error_ev: f64,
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

    pub fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new_bound(py);
        dict.set_item("charges", &self.charges)?;
        dict.set_item("dipole_debye", self.dipole_debye)?;
        dict.set_item("dipole_magnitude_debye", self.dipole_magnitude_debye)?;
        dict.set_item("rms_error_ev", self.rms_error_ev)?;
        dict.set_item("num_grid_points", self.num_grid_points)?;
        Ok(dict)
    }

    pub fn _repr_html_(&self) -> String {
        render_html_table(
            "mopac_py ESP Charges",
            &format!("{} atoms", self.charges.len()),
            &[
                (
                    "Dipole Magnitude",
                    format!("{:.4} D", self.dipole_magnitude_debye),
                ),
                ("ESP RMS Error", format!("{:.5} eV", self.rms_error_ev)),
                ("Connolly Grid Points", format!("{}", self.num_grid_points)),
            ],
        )
    }
}

/// Single reaction path point along an Intrinsic Reaction Coordinate.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct IrcPointPy {
    pub path_coordinate: f64,
    pub energy_ev: f64,
    pub heat_of_formation_kcal: f64,
    pub coordinates: Vec<[f64; 3]>,
    pub cartesian_gradient_rms: f64,
    pub cartesian_gradient_rms_kcal_mol_angstrom: f64,
    pub cartesian_gradient_rms_ev_angstrom: f64,
    pub mass_weighted_gradient_rms: f64,
}

#[pymethods]
impl IrcPointPy {
    fn __repr__(&self) -> String {
        format!(
            "<IrcPoint s={:+.4} E={:.6} eV, dHf={:.3} kcal/mol, grad_rms={:.4} kcal/(mol*A)>",
            self.path_coordinate,
            self.energy_ev,
            self.heat_of_formation_kcal,
            self.cartesian_gradient_rms_kcal_mol_angstrom
        )
    }

    pub fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new_bound(py);
        dict.set_item("path_coordinate", self.path_coordinate)?;
        dict.set_item("energy_ev", self.energy_ev)?;
        dict.set_item("heat_of_formation_kcal", self.heat_of_formation_kcal)?;
        dict.set_item("coordinates", &self.coordinates)?;
        dict.set_item("cartesian_gradient_rms", self.cartesian_gradient_rms)?;
        dict.set_item(
            "cartesian_gradient_rms_kcal_mol_angstrom",
            self.cartesian_gradient_rms_kcal_mol_angstrom,
        )?;
        dict.set_item(
            "cartesian_gradient_rms_ev_angstrom",
            self.cartesian_gradient_rms_ev_angstrom,
        )?;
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
    pub points: Vec<IrcPointPy>,
    pub ts_point_index: usize,
    pub forward_converged: bool,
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

    pub fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new_bound(py);
        dict.set_item("ts_point_index", self.ts_point_index)?;
        dict.set_item("forward_converged", self.forward_converged)?;
        dict.set_item("reverse_converged", self.reverse_converged)?;
        let pts_list = PyList::empty_bound(py);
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
    pub step: usize,
    pub time_fs: f64,
    pub potential_energy_ev: f64,
    pub kinetic_energy_ev: f64,
    pub total_energy_ev: f64,
    pub temperature_k: f64,
    pub coordinates: Vec<[f64; 3]>,
    pub velocities: Vec<[f64; 3]>,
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

    pub fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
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
    pub frames: Vec<DrcFramePy>,
    pub initial_energy_ev: f64,
    pub final_energy_ev: f64,
    pub energy_drift_ev_per_ps: f64,
    pub max_energy_drift_ev: f64,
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

    pub fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new_bound(py);
        dict.set_item("initial_energy_ev", self.initial_energy_ev)?;
        dict.set_item("final_energy_ev", self.final_energy_ev)?;
        dict.set_item("energy_drift_ev_per_ps", self.energy_drift_ev_per_ps)?;
        dict.set_item("max_energy_drift_ev", self.max_energy_drift_ev)?;
        dict.set_item("average_temperature_k", self.average_temperature_k)?;
        let frames_list = PyList::empty_bound(py);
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
    pub cycle: usize,
    pub moving_structure: usize,
    pub distance: f64,
    pub heat_of_formation_kcal: f64,
    pub total_energy_ev: f64,
    pub grad_rms: f64,
    pub grad_rms_kcal_mol_angstrom: f64,
    pub grad_rms_ev_angstrom: f64,
    pub coordinates: Vec<[f64; 3]>,
}

#[pymethods]
impl SaddlePointPy {
    fn __repr__(&self) -> String {
        format!(
            "<SaddlePointPy cycle={} moving_structure={} dist={:.3} A, dHf={:.3} kcal/mol, grad_rms={:.4} kcal/(mol*A)>",
            self.cycle,
            self.moving_structure,
            self.distance,
            self.heat_of_formation_kcal,
            self.grad_rms_kcal_mol_angstrom
        )
    }

    pub fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new_bound(py);
        dict.set_item("cycle", self.cycle)?;
        dict.set_item("moving_structure", self.moving_structure)?;
        dict.set_item("distance", self.distance)?;
        dict.set_item("heat_of_formation_kcal", self.heat_of_formation_kcal)?;
        dict.set_item("total_energy_ev", self.total_energy_ev)?;
        dict.set_item("grad_rms", self.grad_rms)?;
        dict.set_item(
            "grad_rms_kcal_mol_angstrom",
            self.grad_rms_kcal_mol_angstrom,
        )?;
        dict.set_item("grad_rms_ev_angstrom", self.grad_rms_ev_angstrom)?;
        dict.set_item("coordinates", &self.coordinates)?;
        Ok(dict)
    }
}

/// Outcome of two-ended SADDLE transition state search.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct SaddlePyResult {
    pub converged: bool,
    pub num_cycles: usize,
    pub final_distance: f64,
    pub transition_state_coordinates: Vec<[f64; 3]>,
    pub transition_state_energy_ev: f64,
    pub transition_state_heat_of_formation_kcal: f64,
    pub barrier_forward_kcal: f64,
    pub barrier_reverse_kcal: f64,
    pub trajectory: Vec<SaddlePointPy>,
    pub final_result: CalculationResult,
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

    pub fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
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

/// Single CI electronic state result exposed to Python.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct CiStatePy {
    pub root: usize,
    pub energy_ev: f64,
    pub excitation_energy_ev: f64,
    pub excitation_energy_cm1: f64,
    pub wavelength_nm: f64,
    pub multiplicity: usize,
    pub spin_label: String,
    pub s_squared: f64,
    pub transition_dipole_debye: [f64; 3],
    pub dipole_strength_debye: f64,
    pub polarization_angstrom2: [f64; 3],
    pub oscillator_strength: f64,
}

/// Complete MECI calculation result exposed to Python.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct MeciPyResult {
    pub states: Vec<CiStatePy>,
    pub num_microstates: usize,
    pub target_root: usize,
    pub ci_energy_correction_ev: f64,
    pub electronic_energy_ev: f64,
    pub total_energy_ev: f64,
    pub heat_of_formation_kcal: f64,
    pub gradients_kcal_mol_angstrom: Vec<[f64; 3]>,
}

#[pymethods]
impl MeciPyResult {
    pub fn _repr_html_(&self) -> String {
        let mut rows = vec![
            ("Total Energy", format!("{:.6} eV", self.total_energy_ev)),
            (
                "Heat of Formation",
                format!("{:.3} kcal/mol", self.heat_of_formation_kcal),
            ),
            ("Microstates", format!("{}", self.num_microstates)),
        ];
        if let Some(s1) = self.states.get(1) {
            rows.push((
                "S1 Excitation",
                format!(
                    "{:.3} eV ({:.1} nm, f={:.4})",
                    s1.excitation_energy_ev, s1.wavelength_nm, s1.oscillator_strength
                ),
            ));
        }
        render_html_table(
            "mopac_py MECI Excited States",
            &format!("{} states", self.states.len()),
            &rows,
        )
    }
}

/// Simulated UV-Vis spectrum exposed to Python.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct UvVisSpectrumPy {
    pub wavelengths_nm: Vec<f64>,
    pub extinction_coefficients: Vec<f64>,
    pub lambda_max_nm: f64,
    pub epsilon_max: f64,
}

#[pymethods]
impl UvVisSpectrumPy {
    pub fn _repr_html_(&self) -> String {
        render_html_table(
            "mopac_py UV-Vis Spectrum",
            &format!("{} pts", self.wavelengths_nm.len()),
            &[
                ("Lambda Max", format!("{:.1} nm", self.lambda_max_nm)),
                ("Epsilon Max", format!("{:.1} L/(mol·cm)", self.epsilon_max)),
            ],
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

/// Comprehensive polarizability and NLO tensor calculation results for Python.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct PolarizabilityPyResult {
    pub alpha_tensor: Vec<Vec<f64>>,
    pub alpha_isotropic_au: f64,
    pub alpha_isotropic_angstrom3: f64,
    pub alpha_anisotropy_au: f64,
    pub alpha_eigenvalues: Vec<f64>,
    pub alpha_eigenvectors: Vec<Vec<f64>>,
    pub alpha_raw_tensor: Vec<Vec<f64>>,
    pub alpha_raw_isotropic_au: f64,
    pub alpha_raw_isotropic_angstrom3: f64,
    pub beta_vector: Vec<f64>,
    pub beta_total_au: f64,
    pub beta_total_esu: f64,
    pub gamma_diag: Vec<f64>,
    pub gamma_average_au: f64,
    pub gamma_average_esu: f64,
    pub dipole_debye: Vec<f64>,
    pub unperturbed_energy_ev: f64,
}

/// Localized Molecular Orbital (LMO) representation for Python.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct MozymeLmoPy {
    pub index: usize,
    pub lmo_type: String,
    pub is_occupied: bool,
    pub atom_indices: Vec<usize>,
    pub ao_indices: Vec<usize>,
    pub coeffs: Vec<f64>,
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

    pub fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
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
    pub converged: bool,
    pub iterations: usize,
    pub electronic_energy_ev: f64,
    pub nuclear_repulsion_ev: f64,
    pub total_energy_ev: f64,
    pub heat_of_formation_kcal: f64,
    pub atomic_charges: Vec<f64>,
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

    pub fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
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

    pub fn _repr_html_(&self) -> String {
        let badge = if self.converged {
            "converged"
        } else {
            "unconverged"
        };
        render_html_table(
            "mopac_py MOZYME SCF",
            badge,
            &[
                ("SCF Iterations", format!("{}", self.iterations)),
                ("Total Energy", format!("{:.6} eV", self.total_energy_ev)),
                (
                    "Heat of Formation",
                    format!("{:.3} kcal/mol", self.heat_of_formation_kcal),
                ),
                (
                    "Atoms / LMOs",
                    format!("{} / {}", self.atomic_charges.len(), self.lmos.len()),
                ),
            ],
        )
    }
}

/// AM1-BCC Atomic Partial Charges result.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct Am1BccPyResult {
    pub initial_charges: Vec<f64>,
    pub bond_charge_corrections: Vec<f64>,
    pub bcc_charges: Vec<f64>,
    pub total_charge: f64,
}

#[pymethods]
impl Am1BccPyResult {
    fn __repr__(&self) -> String {
        format!(
            "<Am1BccPyResult natoms={}, total_charge={:.4}>",
            self.bcc_charges.len(),
            self.total_charge
        )
    }

    pub fn to_dict(&self, py: Python<'_>) -> PyResult<PyObject> {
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

    pub fn _repr_html_(&self) -> String {
        let qmin = self
            .bcc_charges
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let qmax = self
            .bcc_charges
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        render_html_table(
            "mopac_py AM1-BCC Charges",
            &format!("{} atoms", self.bcc_charges.len()),
            &[
                ("Total Charge", format!("{:.4} e", self.total_charge)),
                ("Charge Range", format!("[{:.4}, {:.4}] e", qmin, qmax)),
            ],
        )
    }
}

/// Mayer and Armstrong-Perkins-Stewart bond order analysis.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct BondOrderPyResult {
    pub bond_orders: Vec<Vec<f64>>,
    pub valencies: Vec<f64>,
    pub active_charges: Vec<f64>,
    pub self_charges: Vec<f64>,
    pub free_valencies: Vec<f64>,
}

#[pymethods]
impl BondOrderPyResult {
    pub fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new_bound(py);
        dict.set_item("bond_orders", &self.bond_orders)?;
        dict.set_item("valencies", &self.valencies)?;
        dict.set_item("active_charges", &self.active_charges)?;
        dict.set_item("self_charges", &self.self_charges)?;
        dict.set_item("free_valencies", &self.free_valencies)?;
        Ok(dict)
    }

    pub fn _repr_html_(&self) -> String {
        render_html_table(
            "mopac_py Bond Orders",
            &format!("{} atoms", self.valencies.len()),
            &[(
                "Matrix Shape",
                format!("{} x {}", self.bond_orders.len(), self.bond_orders.len()),
            )],
        )
    }
}

/// Molecular structure loaded from a `.pdb`, `.ent`, `.xyz`, or `.extxyz` file.
#[pyclass]
#[derive(Clone)]
pub struct StructurePy {
    #[pyo3(get)]
    pub title: String,
    #[pyo3(get)]
    pub atomic_numbers: Vec<u8>,
    #[pyo3(get)]
    pub symbols: Vec<String>,
    #[pyo3(get)]
    pub coordinates: Vec<[f64; 3]>,
    #[pyo3(get)]
    pub source_pdb: Option<String>,
    #[pyo3(get)]
    pub atom_names: Vec<Option<String>>,
    #[pyo3(get)]
    pub residue_names: Vec<Option<String>>,
    #[pyo3(get)]
    pub chain_ids: Vec<Option<String>>,
    #[pyo3(get)]
    pub residue_seqs: Vec<Option<i32>>,
}

#[pymethods]
impl StructurePy {
    fn __len__(&self) -> usize {
        self.atomic_numbers.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "StructurePy(natoms={}, title={:?}, has_pdb={})",
            self.atomic_numbers.len(),
            self.title,
            self.source_pdb.is_some()
        )
    }
}

/// Single recorded frame from a Born-Oppenheimer Molecular Dynamics (BOMD) trajectory.
#[pyclass(get_all)]
#[derive(Clone)]
pub struct BomdFramePy {
    pub step: usize,
    pub time_fs: f64,
    pub potential_energy_ev: f64,
    pub kinetic_energy_ev: f64,
    pub total_energy_ev: f64,
    pub temperature_k: f64,
    pub scf_iterations: usize,
    pub coordinates: Vec<[f64; 3]>,
    pub velocities: Vec<[f64; 3]>,
    pub forces: Vec<[f64; 3]>,
    pub mulliken_charges: Vec<f64>,
}

/// Summary and trajectory result of a parameterized Born-Oppenheimer MD run (`mopac_py.bomd`).
#[pyclass(get_all)]
#[derive(Clone)]
pub struct BomdPyResult {
    pub frames: Vec<BomdFramePy>,
    pub initial_energy_ev: f64,
    pub final_energy_ev: f64,
    pub energy_drift_ev_per_ps: f64,
    pub max_energy_drift_ev: f64,
    pub average_temperature_k: f64,
    pub mean_scf_iterations: f64,
    pub wall_time_ms: f64,
    pub ms_per_step: f64,
    pub versor_enabled: bool,
    pub dcd_path: Option<String>,
    pub extxyz_path: Option<String>,
    pub pdb_path: Option<String>,
    pub mvs_path: Option<String>,
}

#[pymethods]
impl BomdPyResult {
    fn __repr__(&self) -> String {
        format!(
            "BomdPyResult(frames={}, avg_T={:.2}K, mean_scf={:.2}, ms_per_step={:.2}, versor={})",
            self.frames.len(),
            self.average_temperature_k,
            self.mean_scf_iterations,
            self.ms_per_step,
            self.versor_enabled
        )
    }

    pub fn _repr_html_(&self) -> String {
        render_html_table(
            "mopac_py BOMD Trajectory",
            &format!("{} frames", self.frames.len()),
            &[
                (
                    "Initial -> Final E_tot",
                    format!(
                        "{:.6} -> {:.6} eV",
                        self.initial_energy_ev, self.final_energy_ev
                    ),
                ),
                (
                    "Energy Drift",
                    format!(
                        "{:.3e} eV/ps (max {:.3e} eV)",
                        self.energy_drift_ev_per_ps, self.max_energy_drift_ev
                    ),
                ),
                (
                    "Average Temperature",
                    format!("{:.2} K", self.average_temperature_k),
                ),
                (
                    "Mean SCF / Step",
                    format!(
                        "{:.2} ({:.2} ms/step)",
                        self.mean_scf_iterations, self.ms_per_step
                    ),
                ),
            ],
        )
    }
}
