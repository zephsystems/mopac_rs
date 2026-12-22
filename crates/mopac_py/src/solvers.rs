//! Core PyO3 calculation, optimization, frequency, reaction, MOZYME, AM1-BCC, and batch solvers.
//!
//! Licensed under the Apache License, Version 2.0 (the "License").

use std::sync::atomic::{AtomicBool, Ordering};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use mopac_core::ci::meci::{
    CiActiveSpace, CiState, MeciOptions, MeciWorkspace, StateSpin, run_meci,
};
use mopac_core::ci::spectrum::{
    compute_transition_dipoles_and_oscillator_strengths, simulate_uv_vis_spectrum,
};
use mopac_core::constants::codata2018::EV_TO_KCAL_MOL;
use mopac_core::corrections::apply_noncovalent_energy_and_gradients;
use mopac_core::gradients::nuclear_gradients::{
    GradientWorkspace, compute_cartesian_gradients_uhf_with_environment,
    compute_cartesian_gradients_with_environment,
};
use mopac_core::hamiltonian::external_charges::ExternalCharge;
use mopac_core::mozyme::{MozymeOptions, run_mozyme_scf_checked_with_callback};
use mopac_core::opt::eigenvector_following::{
    EigenvectorFollowingWorkspace, TransitionStateOptions, optimize_transition_state,
};
use mopac_core::opt::hessian_update::HessianUpdateScheme;
use mopac_core::opt::lbfgs::{
    OptimizationOptions, optimize_geometry_lbfgs_uhf_with_callback,
    optimize_geometry_lbfgs_with_callback,
};
use mopac_core::parameters::ParameterModel;
use mopac_core::pbc::{PbcOptions, PbcWorkspace, UnitCell, run_pbc_scf};
use mopac_core::properties::{
    EspOptions, PolarizabilityOptions, apply_model_valence_corrections_and_gradients,
    compute_dipole_moment, compute_esp_charges, compute_heat_of_formation,
    compute_mulliken_population, compute_polarizability,
};
use mopac_core::reactions::{
    DrcEnsemble, DrcOptions, DrcWorkspace, InitialVelocities, IrcDirection, IrcOptions,
    IrcWorkspace, SaddleOptions, run_dynamic_reaction_coordinate, saddle::run_saddle_with_state,
    trace_intrinsic_reaction_coordinate,
};
use mopac_core::scf::scf_loop::{
    ScfOptions, ScfResult, run_rhf_scf_adaptive_with_options_and_callback,
    run_rhf_scf_shift_safe_with_options_and_callback, run_rhf_scf_with_options,
};
use mopac_core::scf::uhf_loop::{
    UhfOptions, UhfResult, UhfWorkspace, run_uhf_scf_with_options_and_callback,
};
use mopac_core::solvation::{ALPB_ALPHA_DEFAULT, CosmoParams, GbsaParams, GbsaState};
use mopac_core::threading::{run_batch_with_single_thread_workers, run_with_thread_pool};
use mopac_core::types::{
    AlignedMatrix, IterationControl, IterationProgress, MolecularBatch, ScfWorkspace,
};
use mopac_core::vibrations::{HessianOptions, try_compute_hessian_and_frequencies_with_control};

use crate::common::{
    BatchControl, PyControlState, compute_net_occupied_count, emit_user_warning,
    get_cached_gpu_coulomb_calc, get_model, parse_coords_matrix, parse_external_charges,
    resolve_dispersion_model, resolve_num_threads, validate_system_for_model,
};
use crate::results::{
    Am1BccPyResult, BondOrderPyResult, CalculationResult, CiStatePy, DrcFramePy, DrcPyResult,
    EspResultPy, IrcPointPy, IrcPyResult, MeciPyResult, MozymeLmoPy, MozymePyResult, NormalModePy,
    OptimizationPyResult, PbcResultPy, PolarizabilityPyResult, SaddlePointPy, SaddlePyResult,
    ThermodynamicsPy, TransitionStatePyResult, UvVisSpectrumPy, VibrationalResultPy,
};

pub enum ConvergedWavefunction<'a> {
    Rhf {
        ws: &'a ScfWorkspace,
        res: &'a ScfResult,
    },
    Uhf {
        ws: &'a UhfWorkspace,
        res: &'a UhfResult,
    },
}

pub fn build_solvation_params(
    cosmo_eps: Option<f64>,
    alpb: bool,
    gb: bool,
    solvent_eps: f64,
) -> (Option<CosmoParams>, Option<GbsaParams>) {
    let gbsa = if alpb || gb {
        Some(GbsaParams {
            epsilon: solvent_eps,
            alpb_alpha: if gb { 0.0 } else { ALPB_ALPHA_DEFAULT },
        })
    } else {
        None
    };
    let cosmo = if gbsa.is_some() {
        None
    } else {
        cosmo_eps.map(|eps| CosmoParams {
            epsilon: eps,
            ..Default::default()
        })
    };
    (cosmo, gbsa)
}

#[allow(clippy::too_many_arguments)]
pub fn run_converged_rhf_scf<F>(
    batch: &MolecularBatch,
    model: &dyn ParameterModel,
    use_nddo: bool,
    cosmo: Option<CosmoParams>,
    gbsa: Option<GbsaParams>,
    external_charges: Option<Vec<ExternalCharge>>,
    charge: i32,
    max_iter: usize,
    energy_tol_ev: f64,
    density_tol: f64,
    level_shift_ev: f64,
    damping: f64,
    use_gpu: bool,
    sp2_crossover_orbs: Option<usize>,
    sp2_block_tol: Option<f64>,
    mut callback: Option<&mut F>,
) -> (
    ScfWorkspace,
    ScfResult,
    Option<GbsaState>,
    bool,
    Option<String>,
    bool,
)
where
    F: FnMut(IterationProgress) -> IterationControl,
{
    let mut scf_ws = ScfWorkspace::allocate(batch.norbs);
    let mut gpu_used = false;
    let mut gpu_fallback_reason = None;

    if use_gpu {
        if use_nddo {
            gpu_fallback_reason = Some(
                "GPU Coulomb acceleration currently applies only when use_nddo=False; running on CPU SIMD backend."
                    .to_string(),
            );
        } else if let Some(gpu_calc_arc) = get_cached_gpu_coulomb_calc() {
            match gpu_calc_arc.lock() {
                Ok(gpu_calc) => match gpu_calc.compute_batch(batch, model) {
                    Ok(gamma_matrix) => {
                        scf_ws.gamma = Some(gamma_matrix);
                        gpu_used = true;
                    }
                    Err(err) => {
                        gpu_fallback_reason = Some(format!(
                            "GPU Coulomb dispatch failed ({}); falling back to CPU SIMD backend.",
                            err
                        ));
                    }
                },
                Err(_) => {
                    gpu_fallback_reason = Some(
                        "GPU Coulomb calculator lock poisoned; falling back to CPU SIMD backend."
                            .to_string(),
                    );
                }
            }
        } else {
            gpu_fallback_reason = Some(
                "No compatible CUDA or Vulkan GPU device found in this environment; falling back to CPU SIMD backend."
                    .to_string(),
            );
        }
    }

    let mut opts = ScfOptions {
        max_iter,
        energy_tol_ev,
        density_tol,
        level_shift_ev,
        damping,
        use_nddo,
        cosmo,
        gbsa,
        external_charges,
        charge,
        ..Default::default()
    };
    if let Some(co) = sp2_crossover_orbs {
        opts.sp2_crossover_orbs = co;
    }
    if let Some(tol) = sp2_block_tol {
        opts.sp2_block_tol = tol;
    }

    let used_shift_safe = level_shift_ev > 0.0 && gbsa.is_none();
    let (scf_res, _cs, gbsa_state, aborted) = if used_shift_safe {
        run_rhf_scf_shift_safe_with_options_and_callback(
            batch,
            model,
            &mut scf_ws,
            &opts,
            callback.as_deref_mut(),
        )
    } else {
        run_rhf_scf_adaptive_with_options_and_callback(
            batch,
            model,
            &mut scf_ws,
            &opts,
            callback.as_deref_mut(),
        )
    };

    if used_shift_safe && !aborted && !scf_res.converged {
        let (ad_res, _ad_cs, ad_gs, ad_aborted) = run_rhf_scf_adaptive_with_options_and_callback(
            batch,
            model,
            &mut scf_ws,
            &opts,
            callback,
        );
        return (
            scf_ws,
            ad_res,
            ad_gs,
            gpu_used,
            gpu_fallback_reason,
            ad_aborted,
        );
    }

    (
        scf_ws,
        scf_res,
        gbsa_state,
        gpu_used,
        gpu_fallback_reason,
        aborted,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn finalize_calculation_result_full(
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
    gbsa_state: Option<&GbsaState>,
    external_charges: Option<&[ExternalCharge]>,
    gpu_used: bool,
    gpu_fallback_reason: Option<String>,
) -> Result<CalculationResult, String> {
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
                compute_cartesian_gradients_with_environment(
                    batch,
                    model,
                    &ws.density,
                    grad_ws,
                    &mut grads_ev,
                    use_nddo,
                    None,
                    gbsa_state,
                    external_charges,
                );
            }
            ConvergedWavefunction::Uhf { ws, .. } => {
                compute_cartesian_gradients_uhf_with_environment(
                    batch,
                    model,
                    &ws.density_a,
                    &ws.density_b,
                    grad_ws,
                    &mut grads_ev,
                    use_nddo,
                    external_charges,
                );
            }
        }
        for i in 0..natoms {
            for c in 0..3 {
                grads_kcal[i][c] = grads_ev[i][c] * EV_TO_KCAL_MOL;
            }
        }
    }

    let (disp_model, auto_d3h4) =
        resolve_dispersion_model(method, dispersion, true).map_err(|e| e.to_string())?;
    let eff_h_bonds = h_bonds || auto_d3h4;
    let mut non_cov_ev = 0.0;

    if compute_gradients {
        non_cov_ev += apply_noncovalent_energy_and_gradients(
            batch,
            disp_model,
            eff_h_bonds,
            eff_h_bonds,
            &mut grads_ev,
        );
        non_cov_ev +=
            apply_model_valence_corrections_and_gradients(batch, model.name(), Some(&mut grads_ev));
        for i in 0..natoms {
            for c in 0..3 {
                grads_kcal[i][c] = grads_ev[i][c] * EV_TO_KCAL_MOL;
            }
        }
    } else {
        let mut dummy_g = vec![[0.0f64; 3]; natoms];
        non_cov_ev += apply_noncovalent_energy_and_gradients(
            batch,
            disp_model,
            eff_h_bonds,
            eff_h_bonds,
            &mut dummy_g,
        );
        non_cov_ev += apply_model_valence_corrections_and_gradients(batch, model.name(), None);
    }

    let additive_kcal = non_cov_ev * EV_TO_KCAL_MOL;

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
        additive_kcal,
    );

    Ok(CalculationResult {
        total_energy_ev: scf_total_energy_ev + (additive_kcal / EV_TO_KCAL_MOL),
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
        gpu_used,
        gpu_fallback_reason,
    })
}

#[derive(Clone)]
pub struct CalcRequest {
    pub atomic_numbers: Vec<u8>,
    pub coordinates: Vec<[f64; 3]>,
    pub method: String,
    pub cosmo_eps: Option<f64>,
    pub alpb: bool,
    pub gb: bool,
    pub solvent_eps: f64,
    pub dispersion: Option<String>,
    pub h_bonds: bool,
    pub use_nddo: bool,
    pub max_iter: usize,
    pub energy_tol_ev: f64,
    pub density_tol: f64,
    pub level_shift_ev: f64,
    pub damping: f64,
    pub use_gpu: bool,
    pub uhf: Option<bool>,
    pub multiplicity: Option<usize>,
    pub charge: i32,
    pub compute_gradients: bool,
    pub sp2_crossover_orbs: Option<usize>,
    pub sp2_block_tol: Option<f64>,
    pub external_charges: Option<Vec<ExternalCharge>>,
}

pub fn run_calculation_core<F>(
    req: &CalcRequest,
    model: &dyn ParameterModel,
    callback: Option<&mut F>,
) -> Result<(CalculationResult, bool), String>
where
    F: FnMut(IterationProgress) -> IterationControl,
{
    let mut total_valence_elecs = 0.0;
    for &z in &req.atomic_numbers {
        if let Some(p) = model.get_element(z) {
            total_valence_elecs += p.core_charge;
        } else {
            return Err(format!(
                "Unsupported element Z={} for semi-empirical method '{}'",
                z, req.method
            ));
        }
    }

    let nelec_signed = total_valence_elecs.round() as i64 - req.charge as i64;
    if nelec_signed <= 0 {
        return Err(format!(
            "System has non-positive valence electron count ({}) with charge {}",
            nelec_signed, req.charge
        ));
    }
    let is_open_shell = (nelec_signed % 2) != 0;
    let run_as_uhf = req.uhf.unwrap_or(false) || is_open_shell;

    if run_as_uhf
        && (req.alpb || req.gb || req.sp2_crossover_orbs.is_some() || req.sp2_block_tol.is_some())
    {
        return Err(
            "ALPB/GB and SP2 crossover options currently require closed-shell RHF".to_string(),
        );
    }

    let (cosmo, gbsa) = build_solvation_params(req.cosmo_eps, req.alpb, req.gb, req.solvent_eps);
    let mut batch =
        MolecularBatch::new_for_model(req.atomic_numbers.clone(), &req.coordinates, model);

    if run_as_uhf {
        let mult = req
            .multiplicity
            .unwrap_or(if is_open_shell { 2 } else { 1 });
        let gpu_fallback_reason = if req.use_gpu {
            Some(
                "GPU Coulomb acceleration is not enabled for open-shell UHF; running on CPU SIMD backend."
                    .to_string(),
            )
        } else {
            None
        };
        let uhf_opts = UhfOptions {
            multiplicity: mult,
            charge: req.charge,
            max_iter: req.max_iter,
            energy_tol_ev: req.energy_tol_ev,
            density_tol: req.density_tol,
            damping: req.damping,
            use_nddo: req.use_nddo,
            cosmo,
            ..Default::default()
        };
        let mut uhf_ws = UhfWorkspace::new(batch.norbs);
        let (uhf_res, aborted) = run_uhf_scf_with_options_and_callback(
            &batch,
            model,
            &mut uhf_ws,
            &uhf_opts,
            req.external_charges.as_deref(),
            callback,
        );
        let calc_res = finalize_calculation_result_full(
            &mut batch,
            model,
            &req.method,
            ConvergedWavefunction::Uhf {
                ws: &uhf_ws,
                res: &uhf_res,
            },
            req.dispersion.as_deref(),
            req.h_bonds,
            req.use_nddo,
            req.charge,
            req.compute_gradients,
            None,
            None,
            req.external_charges.as_deref(),
            false,
            gpu_fallback_reason,
        )?;
        return Ok((calc_res, aborted));
    }

    let (scf_ws, scf_res, gbsa_state, gpu_used, gpu_fallback_reason, aborted) =
        run_converged_rhf_scf(
            &batch,
            model,
            req.use_nddo,
            cosmo,
            gbsa,
            req.external_charges.clone(),
            req.charge,
            req.max_iter,
            req.energy_tol_ev,
            req.density_tol,
            req.level_shift_ev,
            req.damping,
            req.use_gpu,
            req.sp2_crossover_orbs,
            req.sp2_block_tol,
            callback,
        );

    let calc_res = finalize_calculation_result_full(
        &mut batch,
        model,
        &req.method,
        ConvergedWavefunction::Rhf {
            ws: &scf_ws,
            res: &scf_res,
        },
        req.dispersion.as_deref(),
        req.h_bonds,
        req.use_nddo,
        req.charge,
        req.compute_gradients,
        None,
        gbsa_state.as_ref(),
        req.external_charges.as_deref(),
        gpu_used,
        gpu_fallback_reason,
    )?;

    Ok((calc_res, aborted))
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
    compute_gradients = true,
    alpb = false,
    gb = false,
    solvent_eps = 78.4,
    sp2_crossover_orbs = None,
    sp2_block_tol = None,
    external_charges = None,
    verbose = false,
    callback = None,
    timeout_s = None,
    n_threads = None
))]
pub fn calculate(
    py: Python<'_>,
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
    alpb: Option<bool>,
    gb: Option<bool>,
    solvent_eps: Option<f64>,
    sp2_crossover_orbs: Option<usize>,
    sp2_block_tol: Option<f64>,
    external_charges: Option<Vec<[f64; 4]>>,
    verbose: Option<bool>,
    callback: Option<PyObject>,
    timeout_s: Option<f64>,
    n_threads: Option<usize>,
) -> PyResult<CalculationResult> {
    let m_name = method.unwrap_or("PM6");
    let model = get_model(m_name)?;
    validate_system_for_model(&atomic_numbers, &coordinates, model.as_ref(), m_name)?;
    let _ = resolve_dispersion_model(m_name, dispersion, true)?;

    let req = CalcRequest {
        atomic_numbers,
        coordinates,
        method: m_name.to_string(),
        cosmo_eps,
        alpb: alpb.unwrap_or(false),
        gb: gb.unwrap_or(false),
        solvent_eps: solvent_eps.unwrap_or(78.4),
        dispersion: dispersion.map(|s| s.to_string()),
        h_bonds: h_bonds.unwrap_or(false),
        use_nddo: use_nddo.unwrap_or(true),
        max_iter: max_iter.unwrap_or(60),
        energy_tol_ev: energy_tol_ev.unwrap_or(1e-7),
        density_tol: density_tol.unwrap_or(1e-6),
        level_shift_ev: level_shift_ev.unwrap_or(0.0),
        damping: damping.unwrap_or(0.5),
        use_gpu: use_gpu.unwrap_or(false),
        uhf,
        multiplicity,
        charge: charge.unwrap_or(0),
        compute_gradients: compute_gradients.unwrap_or(true),
        sp2_crossover_orbs,
        sp2_block_tol,
        external_charges: parse_external_charges(external_charges),
    };

    let eff_threads = resolve_num_threads(n_threads);
    let mut ctrl = PyControlState::new("SCF", verbose.unwrap_or(false), callback, timeout_s, 8);

    let result = py.allow_threads(|| {
        run_with_thread_pool(eff_threads, || {
            let mut cb = |ev: IterationProgress| ctrl.on_progress(ev);
            run_calculation_core(&req, model.as_ref(), Some(&mut cb))
        })
    });

    ctrl.check_abort_result()?;
    let (res, aborted) = result.map_err(PyValueError::new_err)?;
    if aborted {
        return Err(PyValueError::new_err("Calculation aborted by callback"));
    }
    if let Some(ref reason) = res.gpu_fallback_reason {
        emit_user_warning(py, reason);
    }
    Ok(res)
}

pub struct OptimizeRequest {
    pub atomic_numbers: Vec<u8>,
    pub coordinates: Vec<[f64; 3]>,
    pub method: String,
    pub max_cycles: usize,
    pub grad_rms_tol: f64,
    pub grad_max_tol: f64,
    pub use_nddo: bool,
    pub cosmo_eps: Option<f64>,
    pub alpb: bool,
    pub gb: bool,
    pub solvent_eps: f64,
    pub dispersion: Option<String>,
    pub h_bonds: bool,
    pub uhf: Option<bool>,
    pub multiplicity: Option<usize>,
    pub charge: i32,
    pub sp2_crossover_orbs: Option<usize>,
    pub sp2_block_tol: Option<f64>,
    pub external_charges: Option<Vec<ExternalCharge>>,
}

pub fn run_optimize_core<F>(
    req: &OptimizeRequest,
    model: &dyn ParameterModel,
    callback: Option<&mut F>,
) -> Result<(OptimizationPyResult, bool), String>
where
    F: FnMut(IterationProgress) -> IterationControl,
{
    let natoms = req.atomic_numbers.len();
    let mut total_valence_elecs = 0.0;
    for &z in &req.atomic_numbers {
        if let Some(p) = model.get_element(z) {
            total_valence_elecs += p.core_charge;
        } else {
            return Err(format!(
                "Unsupported element Z={} for semi-empirical method '{}'",
                z, req.method
            ));
        }
    }

    let nelec_signed = total_valence_elecs.round() as i64 - req.charge as i64;
    if nelec_signed <= 0 {
        return Err(format!(
            "System has non-positive valence electron count ({}) with charge {}",
            nelec_signed, req.charge
        ));
    }
    let is_open_shell = (nelec_signed % 2) != 0;
    let run_as_uhf = req.uhf.unwrap_or(false) || is_open_shell;

    let (disp_model, auto_d3h4) =
        resolve_dispersion_model(&req.method, req.dispersion.as_deref(), true)
            .map_err(|e| e.to_string())?;
    let eff_h_bonds = req.h_bonds || auto_d3h4;
    let (cosmo, gbsa) = build_solvation_params(req.cosmo_eps, req.alpb, req.gb, req.solvent_eps);

    let mut batch =
        MolecularBatch::new_for_model(req.atomic_numbers.clone(), &req.coordinates, model);

    let opt_opts = OptimizationOptions {
        max_cycles: req.max_cycles,
        grad_rms_tol: req.grad_rms_tol,
        grad_max_tol: req.grad_max_tol,
        use_nddo: req.use_nddo,
        cosmo,
        gbsa,
        dispersion: disp_model,
        h_bonds: eff_h_bonds,
        hh_repulsion: eff_h_bonds,
        external_charges: req.external_charges.clone(),
        sp2_crossover_orbs: req.sp2_crossover_orbs,
        sp2_block_tol: req.sp2_block_tol,
        charge: req.charge,
        ..Default::default()
    };

    if run_as_uhf {
        let mult = req
            .multiplicity
            .unwrap_or(if is_open_shell { 2 } else { 1 });
        let uhf_opts = UhfOptions {
            multiplicity: mult,
            charge: req.charge,
            max_iter: 80,
            energy_tol_ev: 1e-7,
            density_tol: 1e-6,
            damping: 0.5,
            use_nddo: req.use_nddo,
            cosmo,
            ..Default::default()
        };
        let mut uhf_ws = UhfWorkspace::new(batch.norbs);
        let mut grad_ws = GradientWorkspace::allocate(batch.norbs);

        let (opt_res, aborted) = optimize_geometry_lbfgs_uhf_with_callback(
            &mut batch,
            model,
            &mut uhf_ws,
            &mut grad_ws,
            &uhf_opts,
            &opt_opts,
            callback,
        );

        let mut final_coords = Vec::with_capacity(natoms);
        for i in 0..natoms {
            final_coords.push([batch.x[i], batch.y[i], batch.z[i]]);
        }

        let final_calc = finalize_calculation_result_full(
            &mut batch,
            model,
            &req.method,
            ConvergedWavefunction::Uhf {
                ws: &uhf_ws,
                res: &opt_res.final_uhf,
            },
            req.dispersion.as_deref(),
            req.h_bonds,
            req.use_nddo,
            req.charge,
            true,
            Some(&mut grad_ws),
            None,
            req.external_charges.as_deref(),
            false,
            None,
        )?;

        return Ok((
            OptimizationPyResult::from_parts(
                opt_res.converged,
                opt_res.cycles,
                opt_res.initial_energy_ev,
                opt_res.final_energy_ev,
                opt_res.final_grad_rms,
                opt_res.final_grad_max,
                final_coords,
                final_calc,
            ),
            aborted,
        ));
    }

    let mut scf_ws = ScfWorkspace::allocate(batch.norbs);
    let mut grad_ws = GradientWorkspace::allocate(batch.norbs);

    let (opt_res, aborted) = optimize_geometry_lbfgs_with_callback(
        &mut batch,
        model,
        &mut scf_ws,
        &mut grad_ws,
        &opt_opts,
        callback,
    );

    let mut final_coords = Vec::with_capacity(natoms);
    for i in 0..natoms {
        final_coords.push([batch.x[i], batch.y[i], batch.z[i]]);
    }

    let gbsa_final = gbsa.map(|p| GbsaState::initialize(&batch, model, p));
    let final_calc = finalize_calculation_result_full(
        &mut batch,
        model,
        &req.method,
        ConvergedWavefunction::Rhf {
            ws: &scf_ws,
            res: &opt_res.final_scf,
        },
        req.dispersion.as_deref(),
        req.h_bonds,
        req.use_nddo,
        req.charge,
        true,
        Some(&mut grad_ws),
        gbsa_final.as_ref(),
        req.external_charges.as_deref(),
        false,
        None,
    )?;

    Ok((
        OptimizationPyResult::from_parts(
            opt_res.converged,
            opt_res.cycles,
            opt_res.initial_energy_ev,
            opt_res.final_energy_ev,
            opt_res.final_grad_rms,
            opt_res.final_grad_max,
            final_coords,
            final_calc,
        ),
        aborted,
    ))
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
    charge = None,
    dispersion = None,
    h_bonds = false,
    alpb = false,
    gb = false,
    solvent_eps = 78.4,
    sp2_crossover_orbs = None,
    sp2_block_tol = None,
    external_charges = None,
    verbose = false,
    callback = None,
    timeout_s = None,
    n_threads = None
))]
pub fn optimize(
    py: Python<'_>,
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
    dispersion: Option<&str>,
    h_bonds: Option<bool>,
    alpb: Option<bool>,
    gb: Option<bool>,
    solvent_eps: Option<f64>,
    sp2_crossover_orbs: Option<usize>,
    sp2_block_tol: Option<f64>,
    external_charges: Option<Vec<[f64; 4]>>,
    verbose: Option<bool>,
    callback: Option<PyObject>,
    timeout_s: Option<f64>,
    n_threads: Option<usize>,
) -> PyResult<OptimizationPyResult> {
    let m_name = method.unwrap_or("PM6");
    let model = get_model(m_name)?;
    validate_system_for_model(&atomic_numbers, &coordinates, model.as_ref(), m_name)?;
    let _ = resolve_dispersion_model(m_name, dispersion, true)?;

    let req = OptimizeRequest {
        atomic_numbers,
        coordinates,
        method: m_name.to_string(),
        max_cycles: max_cycles.unwrap_or(100),
        grad_rms_tol: grad_rms_tol.unwrap_or(1.0),
        grad_max_tol: grad_max_tol.unwrap_or(2.0),
        use_nddo: use_nddo.unwrap_or(true),
        cosmo_eps,
        alpb: alpb.unwrap_or(false),
        gb: gb.unwrap_or(false),
        solvent_eps: solvent_eps.unwrap_or(78.4),
        dispersion: dispersion.map(|s| s.to_string()),
        h_bonds: h_bonds.unwrap_or(false),
        uhf,
        multiplicity,
        charge: charge.unwrap_or(0),
        sp2_crossover_orbs,
        sp2_block_tol,
        external_charges: parse_external_charges(external_charges),
    };

    let eff_threads = resolve_num_threads(n_threads);
    let mut ctrl = PyControlState::new("L-BFGS", verbose.unwrap_or(false), callback, timeout_s, 1);

    let res = py.allow_threads(|| {
        run_with_thread_pool(eff_threads, || {
            let mut cb = |ev: IterationProgress| ctrl.on_progress(ev);
            run_optimize_core(&req, model.as_ref(), Some(&mut cb))
        })
    });

    ctrl.check_abort_result()?;
    let (opt_res, aborted) = res.map_err(PyValueError::new_err)?;
    if aborted {
        return Err(PyValueError::new_err("Optimization aborted by callback"));
    }
    Ok(opt_res)
}

/// Evaluate a batch of molecules in parallel across molecules (Rayon) while forcing 1 internal
/// thread per molecule to avoid nested thread-pool contention.
#[pyfunction]
#[pyo3(signature = (
    items,
    method = "PM6",
    cosmo_eps = None,
    alpb = false,
    gb = false,
    solvent_eps = 78.4,
    dispersion = None,
    h_bonds = false,
    use_nddo = true,
    max_iter = 60,
    energy_tol_ev = 1e-7,
    density_tol = 1e-6,
    compute_gradients = true,
    charges = None,
    multiplicities = None,
    n_workers = None,
    timeout_s = None
))]
pub fn calculate_batch(
    py: Python<'_>,
    items: Vec<(Vec<u8>, Vec<[f64; 3]>)>,
    method: Option<&str>,
    cosmo_eps: Option<f64>,
    alpb: Option<bool>,
    gb: Option<bool>,
    solvent_eps: Option<f64>,
    dispersion: Option<&str>,
    h_bonds: Option<bool>,
    use_nddo: Option<bool>,
    max_iter: Option<usize>,
    energy_tol_ev: Option<f64>,
    density_tol: Option<f64>,
    compute_gradients: Option<bool>,
    charges: Option<Vec<i32>>,
    multiplicities: Option<Vec<Option<usize>>>,
    n_workers: Option<usize>,
    timeout_s: Option<f64>,
) -> PyResult<Vec<CalculationResult>> {
    let m_name = method.unwrap_or("PM6");
    let model = get_model(m_name)?;
    let _ = resolve_dispersion_model(m_name, dispersion, true)?;

    if let Some(ref c) = charges
        && c.len() != items.len()
    {
        return Err(PyValueError::new_err(format!(
            "charges length ({}) must match items length ({})",
            c.len(),
            items.len()
        )));
    }
    if let Some(ref m) = multiplicities
        && m.len() != items.len()
    {
        return Err(PyValueError::new_err(format!(
            "multiplicities length ({}) must match items length ({})",
            m.len(),
            items.len()
        )));
    }

    let mut requests = Vec::with_capacity(items.len());
    for (idx, (z, coords)) in items.into_iter().enumerate() {
        validate_system_for_model(&z, &coords, model.as_ref(), m_name)?;
        requests.push(CalcRequest {
            atomic_numbers: z,
            coordinates: coords,
            method: m_name.to_string(),
            cosmo_eps,
            alpb: alpb.unwrap_or(false),
            gb: gb.unwrap_or(false),
            solvent_eps: solvent_eps.unwrap_or(78.4),
            dispersion: dispersion.map(|s| s.to_string()),
            h_bonds: h_bonds.unwrap_or(false),
            use_nddo: use_nddo.unwrap_or(true),
            max_iter: max_iter.unwrap_or(60),
            energy_tol_ev: energy_tol_ev.unwrap_or(1e-7),
            density_tol: density_tol.unwrap_or(1e-6),
            level_shift_ev: 0.0,
            damping: 0.5,
            use_gpu: false,
            uhf: None,
            multiplicity: multiplicities.as_ref().and_then(|m| m[idx]),
            charge: charges.as_ref().map(|c| c[idx]).unwrap_or(0),
            compute_gradients: compute_gradients.unwrap_or(true),
            sp2_crossover_orbs: None,
            sp2_block_tol: None,
            external_charges: None,
        });
    }

    let eff_workers = resolve_num_threads(n_workers);
    let batch_ctrl = BatchControl::new(timeout_s);

    let results: Vec<Result<(CalculationResult, bool), String>> = py.allow_threads(|| {
        run_batch_with_single_thread_workers(&requests, eff_workers, |req| {
            let mut cb = |_ev: IterationProgress| batch_ctrl.poll();
            run_calculation_core(req, model.as_ref(), Some(&mut cb))
        })
    });

    batch_ctrl.finish("calculate_batch")?;

    let mut out = Vec::with_capacity(results.len());
    for res in results {
        out.push(res.map_err(PyValueError::new_err)?.0);
    }
    Ok(out)
}

/// Optimize a batch of molecules in parallel across molecules (Rayon) while forcing 1 internal
/// thread per molecule to avoid nested thread-pool contention.
#[pyfunction]
#[pyo3(signature = (
    items,
    method = "PM6",
    max_cycles = 100,
    grad_rms_tol = 1.0,
    grad_max_tol = 2.0,
    cosmo_eps = None,
    alpb = false,
    gb = false,
    solvent_eps = 78.4,
    dispersion = None,
    h_bonds = false,
    use_nddo = true,
    charges = None,
    multiplicities = None,
    n_workers = None,
    timeout_s = None
))]
pub fn optimize_batch(
    py: Python<'_>,
    items: Vec<(Vec<u8>, Vec<[f64; 3]>)>,
    method: Option<&str>,
    max_cycles: Option<usize>,
    grad_rms_tol: Option<f64>,
    grad_max_tol: Option<f64>,
    cosmo_eps: Option<f64>,
    alpb: Option<bool>,
    gb: Option<bool>,
    solvent_eps: Option<f64>,
    dispersion: Option<&str>,
    h_bonds: Option<bool>,
    use_nddo: Option<bool>,
    charges: Option<Vec<i32>>,
    multiplicities: Option<Vec<Option<usize>>>,
    n_workers: Option<usize>,
    timeout_s: Option<f64>,
) -> PyResult<Vec<OptimizationPyResult>> {
    let m_name = method.unwrap_or("PM6");
    let model = get_model(m_name)?;
    let _ = resolve_dispersion_model(m_name, dispersion, true)?;

    if let Some(ref c) = charges
        && c.len() != items.len()
    {
        return Err(PyValueError::new_err(format!(
            "charges length ({}) must match items length ({})",
            c.len(),
            items.len()
        )));
    }
    if let Some(ref m) = multiplicities
        && m.len() != items.len()
    {
        return Err(PyValueError::new_err(format!(
            "multiplicities length ({}) must match items length ({})",
            m.len(),
            items.len()
        )));
    }

    let mut requests = Vec::with_capacity(items.len());
    for (idx, (z, coords)) in items.into_iter().enumerate() {
        validate_system_for_model(&z, &coords, model.as_ref(), m_name)?;
        requests.push(OptimizeRequest {
            atomic_numbers: z,
            coordinates: coords,
            method: m_name.to_string(),
            max_cycles: max_cycles.unwrap_or(100),
            grad_rms_tol: grad_rms_tol.unwrap_or(1.0),
            grad_max_tol: grad_max_tol.unwrap_or(2.0),
            use_nddo: use_nddo.unwrap_or(true),
            cosmo_eps,
            alpb: alpb.unwrap_or(false),
            gb: gb.unwrap_or(false),
            solvent_eps: solvent_eps.unwrap_or(78.4),
            dispersion: dispersion.map(|s| s.to_string()),
            h_bonds: h_bonds.unwrap_or(false),
            uhf: None,
            multiplicity: multiplicities.as_ref().and_then(|m| m[idx]),
            charge: charges.as_ref().map(|c| c[idx]).unwrap_or(0),
            sp2_crossover_orbs: None,
            sp2_block_tol: None,
            external_charges: None,
        });
    }

    let eff_workers = resolve_num_threads(n_workers);
    let batch_ctrl = BatchControl::new(timeout_s);

    let results: Vec<Result<(OptimizationPyResult, bool), String>> = py.allow_threads(|| {
        run_batch_with_single_thread_workers(&requests, eff_workers, |req| {
            let mut cb = |_ev: IterationProgress| batch_ctrl.poll();
            run_optimize_core(req, model.as_ref(), Some(&mut cb))
        })
    });

    batch_ctrl.finish("optimize_batch")?;

    let mut out = Vec::with_capacity(results.len());
    for res in results {
        out.push(res.map_err(PyValueError::new_err)?.0);
    }
    Ok(out)
}

/// Locate a transition state (first-order saddle point) using Eigenvector Following (P-RFO Baker).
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
    n_threads = None,
))]
pub fn transition_state(
    py: Python<'_>,
    atomic_numbers: Vec<u8>,
    coordinates: Vec<[f64; 3]>,
    method: Option<&str>,
    max_cycles: Option<usize>,
    grad_rms_tol: Option<f64>,
    grad_max_tol: Option<f64>,
    trust_radius: Option<f64>,
    target_mode: Option<usize>,
    use_nddo: Option<bool>,
    n_threads: Option<usize>,
) -> PyResult<TransitionStatePyResult> {
    let m_name = method.unwrap_or("PM6");
    let model = get_model(m_name)?;
    let total_valence_elecs =
        validate_system_for_model(&atomic_numbers, &coordinates, model.as_ref(), m_name)?;

    let nelec = total_valence_elecs.round() as usize;
    if !nelec.is_multiple_of(2) {
        return Err(PyValueError::new_err(format!(
            "Open-shell radical detected ({} valence electrons). Closed-shell RHF requires an even number of valence electrons (requires UHF/ROHF).",
            nelec
        )));
    }

    let nddo = use_nddo.unwrap_or(true);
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
        use_nddo: nddo,
        hessian_delta: 0.005,
        initial_hessian: None,
    };

    let eff_threads = resolve_num_threads(n_threads);
    let natoms = atomic_numbers.len();
    let m_owned = m_name.to_string();

    let (ts_res, final_coords, final_calc) = py
        .allow_threads(|| -> Result<_, String> {
            run_with_thread_pool(eff_threads, || {
                let mut batch =
                    MolecularBatch::new_for_model(atomic_numbers, &coordinates, model.as_ref());
                let mut scf_ws = ScfWorkspace::allocate(batch.norbs);
                let mut grad_ws = GradientWorkspace::allocate(batch.norbs);
                let mut ef_ws = EigenvectorFollowingWorkspace::allocate(batch.natoms);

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
                let final_calc = finalize_calculation_result_full(
                    &mut batch,
                    model.as_ref(),
                    &m_owned,
                    ConvergedWavefunction::Rhf {
                        ws: &scf_ws,
                        res: &ts_res.final_scf,
                    },
                    None,
                    false,
                    nddo,
                    0,
                    true,
                    Some(&mut grad_ws),
                    None,
                    None,
                    false,
                    None,
                )?;
                Ok((ts_res, final_coords, final_calc))
            })
        })
        .map_err(PyValueError::new_err)?;

    Ok(TransitionStatePyResult::from_parts(
        ts_res.converged,
        ts_res.cycles,
        ts_res.final_energy_ev,
        ts_res.initial_grad_rms,
        ts_res.final_grad_rms,
        ts_res.final_grad_max,
        ts_res.ts_mode_eigenvalue,
        ts_res.ts_mode_index,
        final_coords,
        final_calc,
    ))
}

/// Compute Cartesian Hessian, harmonic vibrational frequencies, normal modes, and thermodynamics.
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
    charge = 0,
    cosmo_eps = None,
    alpb = false,
    gb = false,
    solvent_eps = 78.4,
    dispersion = None,
    h_bonds = false,
    external_charges = None,
    verbose = false,
    callback = None,
    timeout_s = None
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
    charge: Option<i32>,
    cosmo_eps: Option<f64>,
    alpb: Option<bool>,
    gb: Option<bool>,
    solvent_eps: Option<f64>,
    dispersion: Option<&str>,
    h_bonds: Option<bool>,
    external_charges: Option<Vec<[f64; 4]>>,
    verbose: Option<bool>,
    callback: Option<PyObject>,
    timeout_s: Option<f64>,
) -> PyResult<VibrationalResultPy> {
    let method_str = method.unwrap_or("PM6");
    let model = get_model(method_str)?;
    let total_valence_elecs =
        validate_system_for_model(&atomic_numbers, &coordinates, model.as_ref(), method_str)?;

    let chg = charge.unwrap_or(0);
    let nelec_signed = total_valence_elecs.round() as i64 - chg as i64;
    if nelec_signed <= 0 || nelec_signed % 2 != 0 {
        return Err(PyValueError::new_err(format!(
            "Closed-shell RHF frequencies require a positive even number of valence electrons (got {} with charge={}).",
            nelec_signed, chg
        )));
    }

    let (disp_model, auto_d3h4) = resolve_dispersion_model(method_str, dispersion, true)?;
    let eff_h_bonds = h_bonds.unwrap_or(false) || auto_d3h4;
    let (cosmo, gbsa) = build_solvation_params(
        cosmo_eps,
        alpb.unwrap_or(false),
        gb.unwrap_or(false),
        solvent_eps.unwrap_or(78.4),
    );
    let ext_charges = parse_external_charges(external_charges);

    let nddo = use_nddo.unwrap_or(true);
    let natoms = atomic_numbers.len();
    let mut batch = MolecularBatch::new_for_model(atomic_numbers, &coordinates, model.as_ref());
    let mut ws = ScfWorkspace::allocate(batch.norbs);

    let scf_opts = ScfOptions {
        max_iter: 100,
        energy_tol_ev: 1e-8,
        density_tol: 1e-7,
        use_nddo: nddo,
        charge: chg,
        cosmo,
        gbsa,
        external_charges: ext_charges,
        ..Default::default()
    };

    let hess_opts = HessianOptions {
        delta: step_size_angstrom.unwrap_or(1.0e-3),
        recompute_scf: true,
        use_nddo: nddo,
        project_external: project_external.unwrap_or(true),
        temperature_k: temperature_k.unwrap_or(298.15),
        pressure_atm: pressure_atm.unwrap_or(1.0),
        rotational_symmetry_number: rotational_symmetry_number.unwrap_or(1.0),
        custom_masses,
        n_threads: resolve_num_threads(n_threads),
        dispersion: disp_model,
        h_bonds: eff_h_bonds,
        hh_repulsion: eff_h_bonds,
    };

    let abort_flag = AtomicBool::new(false);
    let mut ctrl = PyControlState::new("Hessian", verbose.unwrap_or(false), callback, timeout_s, 1);

    let res_out = py.allow_threads(|| {
        // Channel progress events from Rayon workers to the coordinator thread so
        // `Python::with_gil` is never acquired inside a Rayon thread or Rust Mutex.
        let (tx, rx) = std::sync::mpsc::channel::<IterationProgress>();
        let worker_abort = &abort_flag;
        let batch_ref = &mut batch;
        let model_ref = model.as_ref();
        let ws_ref = &mut ws;
        let scf_opts_ref = &scf_opts;
        let hess_opts_ref = &hess_opts;

        std::thread::scope(|s| {
            let handle = s.spawn(move || {
                let tx_worker = tx;
                let progress_cb = |ev: IterationProgress| {
                    if worker_abort.load(Ordering::Relaxed) {
                        return IterationControl::Abort;
                    }
                    let _ = tx_worker.send(ev);
                    IterationControl::Continue
                };
                try_compute_hessian_and_frequencies_with_control(
                    batch_ref,
                    model_ref,
                    ws_ref,
                    scf_opts_ref,
                    hess_opts_ref,
                    Some(worker_abort),
                    Some(&progress_cb),
                )
            });

            loop {
                match rx.recv_timeout(std::time::Duration::from_millis(25)) {
                    Ok(ev) => {
                        if ctrl.on_progress(ev) == IterationControl::Abort {
                            abort_flag.store(true, Ordering::Relaxed);
                            break;
                        }
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                        if let Some(limit_s) = timeout_s
                            && ctrl.start.elapsed().as_secs_f64() > limit_s
                        {
                            ctrl.timed_out = true;
                            abort_flag.store(true, Ordering::Relaxed);
                            break;
                        }
                        if ctrl.last_signal_check.elapsed().as_millis() >= 25 {
                            let sig_err = Python::with_gil(|py| py.check_signals().err());
                            ctrl.last_signal_check = std::time::Instant::now();
                            if let Some(err) = sig_err {
                                ctrl.py_error = Some(err);
                                abort_flag.store(true, Ordering::Relaxed);
                                break;
                            }
                        }
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
            drop(rx);

            match handle.join() {
                Ok(res) => res,
                Err(_) => Err("Hessian worker thread panicked".to_string()),
            }
        })
    });

    ctrl.check_abort_result()?;
    if res_out.is_err()
        && let Some(limit_s) = timeout_s
        && ctrl.start.elapsed().as_secs_f64() > limit_s
    {
        return Err(pyo3::exceptions::PyTimeoutError::new_err(format!(
            "Hessian exceeded timeout of {:.2} s",
            limit_s
        )));
    }
    let res = res_out.map_err(PyValueError::new_err)?;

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
    let total_valence_elecs =
        validate_system_for_model(&atomic_numbers, &coordinates, model.as_ref(), method_str)?;

    let net_chg = net_charge.unwrap_or(0.0);
    let chg = net_chg.round() as i32;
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
                    let (uhf_res, _) = run_uhf_scf_with_options_and_callback::<
                        fn(IterationProgress) -> IterationControl,
                    >(
                        &batch, model.as_ref(), &mut uhf_ws, &uhf_opts, None, None
                    );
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
                    let (ws, scf_res, _, _, _, _) =
                        run_converged_rhf_scf::<fn(IterationProgress) -> IterationControl>(
                            &batch,
                            model.as_ref(),
                            true,
                            None,
                            None,
                            None,
                            chg,
                            60,
                            1e-7,
                            1e-6,
                            0.0,
                            0.5,
                            false,
                            None,
                            None,
                            None,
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
#[pyfunction]
#[pyo3(signature = (
    atomic_numbers,
    coordinates,
    method = None,
    step_size = None,
    max_points = None,
    direction = None,
    use_nddo = None,
    n_threads = None,
))]
pub fn irc(
    py: Python<'_>,
    atomic_numbers: Vec<u8>,
    coordinates: Vec<[f64; 3]>,
    method: Option<&str>,
    step_size: Option<f64>,
    max_points: Option<usize>,
    direction: Option<&str>,
    use_nddo: Option<bool>,
    n_threads: Option<usize>,
) -> PyResult<IrcPyResult> {
    let m_name = method.unwrap_or("PM6");
    let model = get_model(m_name)?;
    validate_system_for_model(&atomic_numbers, &coordinates, model.as_ref(), m_name)?;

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

    let eff_threads = resolve_num_threads(n_threads);
    let res = py.allow_threads(|| {
        run_with_thread_pool(eff_threads, || {
            let mut batch =
                MolecularBatch::new_for_model(atomic_numbers, &coordinates, model.as_ref());
            let mut scf_ws = ScfWorkspace::allocate(batch.norbs);
            let mut grad_ws = GradientWorkspace::allocate(batch.norbs);
            let mut irc_ws = IrcWorkspace::allocate(&batch);
            trace_intrinsic_reaction_coordinate(
                &mut batch,
                model.as_ref(),
                &mut scf_ws,
                &mut grad_ws,
                &mut irc_ws,
                &opts,
            )
        })
    });

    let points = res
        .points
        .into_iter()
        .map(|p| IrcPointPy {
            path_coordinate: p.path_coordinate,
            energy_ev: p.energy_ev,
            heat_of_formation_kcal: p.heat_of_formation_kcal,
            coordinates: p.coordinates,
            cartesian_gradient_rms: p.cartesian_gradient_rms,
            cartesian_gradient_rms_kcal_mol_angstrom: p.cartesian_gradient_rms,
            cartesian_gradient_rms_ev_angstrom: p.cartesian_gradient_rms / EV_TO_KCAL_MOL,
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
    n_threads = None,
))]
pub fn drc(
    py: Python<'_>,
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
    n_threads: Option<usize>,
) -> PyResult<DrcPyResult> {
    let m_name = method.unwrap_or("PM6");
    let model = get_model(m_name)?;
    validate_system_for_model(&atomic_numbers, &coordinates, model.as_ref(), m_name)?;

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

    let eff_threads = resolve_num_threads(n_threads);
    let res = py.allow_threads(|| {
        run_with_thread_pool(eff_threads, || {
            let mut batch =
                MolecularBatch::new_for_model(atomic_numbers, &coordinates, model.as_ref());
            let mut scf_ws = ScfWorkspace::allocate(batch.norbs);
            let mut grad_ws = GradientWorkspace::allocate(batch.norbs);
            let mut drc_ws = DrcWorkspace::allocate(&batch);
            run_dynamic_reaction_coordinate(
                &mut batch,
                model.as_ref(),
                &mut scf_ws,
                &mut grad_ws,
                &mut drc_ws,
                &opts,
            )
        })
    });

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
    n_threads = None,
))]
pub fn saddle(
    py: Python<'_>,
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
    n_threads: Option<usize>,
) -> PyResult<SaddlePyResult> {
    let m_name = method.unwrap_or("PM6");
    let model = get_model(m_name)?;
    validate_system_for_model(&atomic_numbers, &reactant_coords, model.as_ref(), m_name)?;
    validate_system_for_model(&atomic_numbers, &product_coords, model.as_ref(), m_name)?;

    let opts = SaddleOptions {
        max_cycles: max_cycles.unwrap_or(60),
        step_size: step_size.unwrap_or(0.10),
        convergence_distance: convergence_distance.unwrap_or(0.12),
        inner_max_steps: inner_max_steps.unwrap_or(12),
        inner_grad_tol: inner_grad_tol.unwrap_or(3.0),
        use_nddo: use_nddo.unwrap_or(true),
        refine_with_ts: refine_with_ts.unwrap_or(true),
    };

    let eff_threads = resolve_num_threads(n_threads);
    let m_owned = m_name.to_string();

    let (saddle_res, final_calc) = py
        .allow_threads(|| -> Result<_, String> {
            run_with_thread_pool(eff_threads, || {
                let (saddle_res, ts_state) = run_saddle_with_state(
                    atomic_numbers.clone(),
                    &reactant_coords,
                    &product_coords,
                    model.as_ref(),
                    &opts,
                );

                let final_calc = match ts_state {
                    Some((mut ts_batch, ts_scf_ws, ts_scf)) => finalize_calculation_result_full(
                        &mut ts_batch,
                        model.as_ref(),
                        &m_owned,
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
                        None,
                        None,
                        false,
                        None,
                    )?,
                    None => {
                        let req = CalcRequest {
                            atomic_numbers,
                            coordinates: saddle_res.transition_state_coordinates.clone(),
                            method: m_owned,
                            cosmo_eps: None,
                            alpb: false,
                            gb: false,
                            solvent_eps: 78.4,
                            dispersion: None,
                            h_bonds: false,
                            use_nddo: opts.use_nddo,
                            max_iter: 60,
                            energy_tol_ev: 1e-7,
                            density_tol: 1e-6,
                            level_shift_ev: 0.0,
                            damping: 0.5,
                            use_gpu: false,
                            uhf: None,
                            multiplicity: None,
                            charge: 0,
                            compute_gradients: true,
                            sp2_crossover_orbs: None,
                            sp2_block_tol: None,
                            external_charges: None,
                        };
                        run_calculation_core::<fn(IterationProgress) -> IterationControl>(
                            &req,
                            model.as_ref(),
                            None,
                        )?
                        .0
                    }
                };
                Ok((saddle_res, final_calc))
            })
        })
        .map_err(PyValueError::new_err)?;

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
            grad_rms_kcal_mol_angstrom: pt.grad_rms,
            grad_rms_ev_angstrom: pt.grad_rms / EV_TO_KCAL_MOL,
            coordinates: pt.coordinates,
        })
        .collect();

    let py_ts_refinement = saddle_res.ts_refinement.map(|ts_res| {
        TransitionStatePyResult::from_parts(
            ts_res.converged,
            ts_res.cycles,
            ts_res.final_energy_ev,
            ts_res.initial_grad_rms,
            ts_res.final_grad_rms,
            ts_res.final_grad_max,
            ts_res.ts_mode_eigenvalue,
            ts_res.ts_mode_index,
            saddle_res.transition_state_coordinates.clone(),
            final_calc.clone(),
        )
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

pub fn run_meci_from_scf(
    batch: &mut MolecularBatch,
    model: &dyn ParameterModel,
    scf_ws: &ScfWorkspace,
    scf_res: &ScfResult,
    n_occ: usize,
    active_orbitals: Option<usize>,
    target_root: Option<usize>,
    nddo: bool,
) -> Result<MeciPyResult, String> {
    let natoms = batch.natoms;
    let n_orbs = active_orbitals.unwrap_or(2);
    let n_occ_active = n_orbs.div_ceil(2);
    if n_occ < n_occ_active {
        return Err(format!(
            "Not enough occupied orbitals ({}) for active space size {}",
            n_occ, n_orbs
        ));
    }
    let start_mo = n_occ - n_occ_active;
    if start_mo + n_orbs > batch.norbs {
        return Err(format!(
            "Active space [{}, {}) exceeds orbital count {}",
            start_mo,
            start_mo + n_orbs,
            batch.norbs
        ));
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
#[pyfunction]
#[pyo3(signature = (
    atomic_numbers,
    coordinates,
    method = "PM6",
    active_orbitals = 2,
    target_root = 1,
    use_nddo = true,
    charge = 0,
    cosmo_eps = None,
    n_threads = None
))]
pub fn meci(
    py: Python<'_>,
    atomic_numbers: Vec<u8>,
    coordinates: Vec<[f64; 3]>,
    method: Option<&str>,
    active_orbitals: Option<usize>,
    target_root: Option<usize>,
    use_nddo: Option<bool>,
    charge: Option<i32>,
    cosmo_eps: Option<f64>,
    n_threads: Option<usize>,
) -> PyResult<MeciPyResult> {
    let m_name = method.unwrap_or("PM6");
    let model = get_model(m_name)?;
    validate_system_for_model(&atomic_numbers, &coordinates, model.as_ref(), m_name)?;
    let nddo = use_nddo.unwrap_or(true);
    let chg = charge.unwrap_or(0);
    let cosmo = cosmo_eps.map(|eps| CosmoParams {
        epsilon: eps,
        ..Default::default()
    });
    let eff_threads = resolve_num_threads(n_threads);

    py.allow_threads(|| {
        run_with_thread_pool(eff_threads, || {
            let mut batch =
                MolecularBatch::new_for_model(atomic_numbers, &coordinates, model.as_ref());
            let mut scf_ws = ScfWorkspace::allocate(batch.norbs);
            let scf_opts = ScfOptions {
                use_nddo: nddo,
                charge: chg,
                cosmo,
                ..ScfOptions::default()
            };
            let scf_res = run_rhf_scf_with_options(&batch, model.as_ref(), &mut scf_ws, &scf_opts);
            if !scf_res.converged {
                return Err("SCF did not converge".to_string());
            }
            let n_occ = compute_net_occupied_count(&batch, model.as_ref(), chg);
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
        })
    })
    .map_err(PyValueError::new_err)
}

/// Simulate UV-Vis electronic absorption spectrum from CI states.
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
    use_nddo = true,
    charge = 0,
    cosmo_eps = None,
    n_threads = None
))]
pub fn uv_vis_spectrum(
    py: Python<'_>,
    atomic_numbers: Vec<u8>,
    coordinates: Vec<[f64; 3]>,
    method: Option<&str>,
    active_orbitals: Option<usize>,
    min_wavelength_nm: Option<f64>,
    max_wavelength_nm: Option<f64>,
    step_nm: Option<f64>,
    fwhm_nm: Option<f64>,
    use_nddo: Option<bool>,
    charge: Option<i32>,
    cosmo_eps: Option<f64>,
    n_threads: Option<usize>,
) -> PyResult<UvVisSpectrumPy> {
    let meci_res = meci(
        py,
        atomic_numbers,
        coordinates,
        method,
        active_orbitals,
        Some(1),
        use_nddo,
        charge,
        cosmo_eps,
        n_threads,
    )?;

    let min_wl = min_wavelength_nm.unwrap_or(100.0);
    let max_wl = max_wavelength_nm.unwrap_or(800.0);
    let step = step_nm.unwrap_or(1.0);
    let fwhm = fwhm_nm.unwrap_or(20.0);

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

/// Periodic Boundary Conditions Bloch SCF and band structure.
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
    engine = None,
    n_threads = None
))]
pub fn pbc(
    py: Python<'_>,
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
    n_threads: Option<usize>,
) -> PyResult<PbcResultPy> {
    let model_str = method.unwrap_or("PM6");
    let model = get_model(model_str)?;
    validate_system_for_model(&atomic_numbers, &coordinates, model.as_ref(), model_str)?;
    if translation_vectors.is_empty() || translation_vectors.len() > 3 {
        return Err(PyValueError::new_err(
            "translation_vectors must have 1, 2, or 3 vectors",
        ));
    }

    let unit_cell =
        UnitCell::from_translation_vectors(&translation_vectors).map_err(PyValueError::new_err)?;
    let use_solrot = match engine {
        Some("solrot") => true,
        Some("bloch") => false,
        _ => k_grid.is_none(),
    };
    let eff_threads = resolve_num_threads(n_threads);

    let res = py
        .allow_threads(|| {
            run_with_thread_pool(eff_threads, || {
                let batch =
                    MolecularBatch::new_for_model(atomic_numbers, &coordinates, model.as_ref());
                if use_solrot {
                    mopac_core::pbc::solrot::run_solrot_pbc_scf(
                        &batch,
                        model.as_ref(),
                        &unit_cell,
                        max_iter.unwrap_or(100),
                        1e-6,
                        1e-5,
                    )
                } else {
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
                    run_pbc_scf(&batch, model.as_ref(), &pbc_opts, &mut ws)
                }
            })
        })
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

/// Canonical OpenMOPAC Born-von Kármán Periodic Boundary Conditions SCF (`solrot.F90`).
#[pyfunction]
#[pyo3(signature = (
    atomic_numbers,
    coordinates,
    translation_vectors,
    method = "PM6",
    max_iter = 100,
    energy_tol = 1e-6,
    density_tol = 1e-5,
    n_threads = None
))]
pub fn pbc_solrot(
    py: Python<'_>,
    atomic_numbers: Vec<u8>,
    coordinates: Vec<[f64; 3]>,
    translation_vectors: Vec<[f64; 3]>,
    method: Option<&str>,
    max_iter: Option<usize>,
    energy_tol: Option<f64>,
    density_tol: Option<f64>,
    n_threads: Option<usize>,
) -> PyResult<PbcResultPy> {
    let model_str = method.unwrap_or("PM6");
    let model = get_model(model_str)?;
    validate_system_for_model(&atomic_numbers, &coordinates, model.as_ref(), model_str)?;
    if translation_vectors.is_empty() || translation_vectors.len() > 3 {
        return Err(PyValueError::new_err(
            "translation_vectors must have 1, 2, or 3 vectors",
        ));
    }

    let unit_cell =
        UnitCell::from_translation_vectors(&translation_vectors).map_err(PyValueError::new_err)?;
    let eff_threads = resolve_num_threads(n_threads);
    let max_it = max_iter.unwrap_or(100);
    let e_tol = energy_tol.unwrap_or(1e-6);
    let d_tol = density_tol.unwrap_or(1e-5);

    let res = py
        .allow_threads(|| {
            run_with_thread_pool(eff_threads, || {
                let batch =
                    MolecularBatch::new_for_model(atomic_numbers, &coordinates, model.as_ref());
                mopac_core::pbc::solrot::run_solrot_pbc_scf(
                    &batch,
                    model.as_ref(),
                    &unit_cell,
                    max_it,
                    e_tol,
                    d_tol,
                )
            })
        })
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
    density_tol=1e-8,
    n_threads=None
))]
pub fn polarizability(
    py: Python<'_>,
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
    n_threads: Option<usize>,
) -> PyResult<PolarizabilityPyResult> {
    let coords_flat = parse_coords_matrix(&coordinates)?;
    let model = get_model(method)?;
    validate_system_for_model(&atomic_numbers, &coords_flat, model.as_ref(), method)?;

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
    let eff_threads = resolve_num_threads(n_threads);

    let res = py.allow_threads(|| {
        run_with_thread_pool(eff_threads, || {
            let batch = MolecularBatch::new_for_model(atomic_numbers, &coords_flat, model.as_ref());
            compute_polarizability(&batch, model.as_ref(), &options)
        })
    });

    Ok(PolarizabilityPyResult {
        alpha_tensor: res.alpha_tensor.iter().map(|r| r.to_vec()).collect(),
        alpha_isotropic_au: res.alpha_isotropic_au,
        alpha_isotropic_angstrom3: res.alpha_isotropic_angstrom3,
        alpha_anisotropy_au: res.alpha_anisotropy_au,
        alpha_eigenvalues: res.alpha_eigenvalues.to_vec(),
        alpha_eigenvectors: res.alpha_eigenvectors.iter().map(|r| r.to_vec()).collect(),
        alpha_raw_tensor: res.alpha_raw_tensor.iter().map(|r| r.to_vec()).collect(),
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

/// Perform O(N) linear-scaling localized molecular orbital calculation via MOZYME.
#[pyfunction]
#[pyo3(signature = (
    atomic_numbers,
    coordinates,
    method="PM6",
    dispersion=None,
    max_iter=200,
    max_jacobi_sweeps=10,
    energy_tol=1e-7,
    jacobi_tol=1e-4,
    cutoff_distance=8.5,
    damping=0.8,
    verbose=false,
    charge=0,
    external_charges=None,
    callback=None,
    timeout_s=None,
    n_threads=None
))]
pub fn mozyme(
    py: Python<'_>,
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
    charge: i32,
    external_charges: Option<Vec<[f64; 4]>>,
    callback: Option<PyObject>,
    timeout_s: Option<f64>,
    n_threads: Option<usize>,
) -> PyResult<MozymePyResult> {
    let coords_flat = parse_coords_matrix(&coordinates)?;
    let model = get_model(method)?;
    validate_system_for_model(&atomic_numbers, &coords_flat, model.as_ref(), method)?;
    let (disp_model, _) = resolve_dispersion_model(method, dispersion, false)?;

    let options = MozymeOptions {
        max_iter,
        max_jacobi_sweeps,
        energy_tol,
        jacobi_tol,
        cutoff_distance,
        damping,
        verbose,
        charge,
        external_charges: parse_external_charges(external_charges),
        n_threads: resolve_num_threads(n_threads),
    };

    let eff_threads = options.n_threads;
    let mut ctrl = PyControlState::new("MOZYME", verbose, callback, timeout_s, 1);

    let res = py.allow_threads(|| {
        run_with_thread_pool(eff_threads, || {
            let batch = MolecularBatch::new_for_model(atomic_numbers, &coords_flat, model.as_ref());
            let mut cb = |ev: IterationProgress| ctrl.on_progress(ev);
            run_mozyme_scf_checked_with_callback(
                &batch,
                model.as_ref(),
                disp_model,
                &options,
                Some(&mut cb),
            )
        })
    });

    ctrl.check_abort_result()?;
    let moz_res = res.map_err(PyValueError::new_err)?;

    let lmos_py = moz_res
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
        converged: moz_res.converged,
        iterations: moz_res.iterations,
        electronic_energy_ev: moz_res.electronic_energy_ev,
        nuclear_repulsion_ev: moz_res.core_repulsion_ev,
        total_energy_ev: moz_res.total_energy_ev,
        heat_of_formation_kcal: moz_res.heat_of_formation_kcal,
        atomic_charges: moz_res.atomic_charges,
        lmos: lmos_py,
    })
}

/// Calculate AM1-BCC atomic partial charges.
#[pyfunction]
#[pyo3(signature = (atomic_numbers, coordinates, method="AM1", use_nddo=true, charge=0, n_threads=None))]
pub fn am1_bcc(
    py: Python<'_>,
    atomic_numbers: Vec<u8>,
    coordinates: Vec<Vec<f64>>,
    method: &str,
    use_nddo: bool,
    charge: i32,
    n_threads: Option<usize>,
) -> PyResult<Am1BccPyResult> {
    let coords_slice = parse_coords_matrix(&coordinates)?;
    let model = get_model(method)?;
    let total_valence_elecs =
        validate_system_for_model(&atomic_numbers, &coords_slice, model.as_ref(), method)?;
    let nelec_signed = total_valence_elecs.round() as i64 - charge as i64;
    if nelec_signed <= 0 || nelec_signed % 2 != 0 {
        return Err(PyValueError::new_err(format!(
            "AM1-BCC requires a positive even number of valence electrons (got {} with charge={}).",
            nelec_signed, charge
        )));
    }
    let nocc = (nelec_signed as usize) / 2;
    let eff_threads = resolve_num_threads(n_threads);

    let bcc_res = py
        .allow_threads(|| -> Result<_, String> {
            run_with_thread_pool(eff_threads, || {
                let batch =
                    MolecularBatch::new_for_model(atomic_numbers, &coords_slice, model.as_ref());
                let mut ws = ScfWorkspace::allocate(batch.norbs);
                let scf_opts = ScfOptions {
                    max_iter: 100,
                    energy_tol_ev: 1e-8,
                    density_tol: 1e-7,
                    use_nddo,
                    charge,
                    ..Default::default()
                };
                let scf_res = run_rhf_scf_with_options(&batch, model.as_ref(), &mut ws, &scf_opts);
                if !scf_res.converged {
                    return Err("SCF failed to converge during AM1-BCC calculation".to_string());
                }
                let mulliken =
                    compute_mulliken_population(&batch, model.as_ref(), &ws.eigenvectors, nocc);
                mopac_core::properties::am1_bcc::compute_am1_bcc_charges(
                    &batch,
                    &mulliken.net_charges,
                )
            })
        })
        .map_err(PyValueError::new_err)?;

    Ok(Am1BccPyResult {
        initial_charges: bcc_res.initial_charges,
        bond_charge_corrections: bcc_res.bond_charge_corrections,
        bcc_charges: bcc_res.bcc_charges,
        total_charge: bcc_res.total_charge,
    })
}

pub enum PropertyWavefunction {
    Rhf {
        ws: Box<ScfWorkspace>,
        nocc: usize,
        converged: bool,
    },
    Uhf {
        ws: Box<UhfWorkspace>,
        converged: bool,
    },
}

impl PropertyWavefunction {
    pub fn density(&self) -> &AlignedMatrix<f64> {
        match self {
            Self::Rhf { ws, .. } => &ws.density,
            Self::Uhf { ws, .. } => &ws.density_tot,
        }
    }

    pub fn eigenvectors(&self) -> &AlignedMatrix<f64> {
        match self {
            Self::Rhf { ws, .. } => &ws.eigenvectors,
            Self::Uhf { ws, .. } => &ws.eigenvectors_a,
        }
    }

    pub fn eigenvalues(&self) -> &[f64] {
        match self {
            Self::Rhf { ws, .. } => &ws.eigenvalues,
            Self::Uhf { ws, .. } => &ws.eigenvalues_a,
        }
    }

    pub fn converged(&self) -> bool {
        match self {
            Self::Rhf { converged, .. } | Self::Uhf { converged, .. } => *converged,
        }
    }

    pub fn has_valid_density(&self) -> bool {
        self.converged() || self.density().data.iter().any(|&x| x.abs() > 1e-6)
    }

    pub fn net_charges(&self, batch: &MolecularBatch, model: &dyn ParameterModel) -> Vec<f64> {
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

pub fn solve_property_wavefunction(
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
    if !net_elec.is_multiple_of(2) {
        let mut uhf_ws = UhfWorkspace::new(batch.norbs);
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
        let (uhf_res, _) = run_uhf_scf_with_options_and_callback::<
            fn(IterationProgress) -> IterationControl,
        >(batch, model, &mut uhf_ws, &uhf_opts, None, None);
        PropertyWavefunction::Uhf {
            ws: Box::new(uhf_ws),
            converged: uhf_res.converged,
        }
    } else {
        let (ws, scf_res, _, _, _, _) =
            run_converged_rhf_scf::<fn(IterationProgress) -> IterationControl>(
                batch,
                model,
                use_nddo,
                cosmo,
                None,
                None,
                charge,
                max_iter.max(120),
                1e-7,
                1e-6,
                0.0,
                0.5,
                use_gpu,
                None,
                None,
                None,
            );
        PropertyWavefunction::Rhf {
            ws: Box::new(ws),
            nocc: net_elec / 2,
            converged: scf_res.converged,
        }
    }
}

pub fn build_bond_order_py_result(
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

/// Compute Armstrong-Perkins-Stewart / Mayer bond orders and atomic valencies.
#[pyfunction]
#[pyo3(signature = (atomic_numbers, coordinates, method = "PM7", charge = 0, cosmo_eps = None, n_threads = None))]
pub fn bond_orders(
    py: Python<'_>,
    atomic_numbers: Vec<u8>,
    coordinates: Vec<Vec<f64>>,
    method: Option<&str>,
    charge: Option<i32>,
    cosmo_eps: Option<f64>,
    n_threads: Option<usize>,
) -> PyResult<BondOrderPyResult> {
    let coords_3d = parse_coords_matrix(&coordinates)?;
    let m_str = method.unwrap_or("PM7");
    let model = get_model(m_str)?;
    validate_system_for_model(&atomic_numbers, &coords_3d, model.as_ref(), m_str)?;

    let chg = charge.unwrap_or(0);
    let cosmo = cosmo_eps.map(|eps| CosmoParams {
        epsilon: eps,
        ..Default::default()
    });
    let eff_threads = resolve_num_threads(n_threads);

    py.allow_threads(|| {
        run_with_thread_pool(eff_threads, || {
            let batch = MolecularBatch::new_for_model(atomic_numbers, &coords_3d, model.as_ref());
            let wf =
                solve_property_wavefunction(&batch, model.as_ref(), true, cosmo, chg, 60, false);
            if !wf.has_valid_density() {
                return Err(
                    "SCF failed to produce valid density for bond order calculation".to_string(),
                );
            }
            Ok(build_bond_order_py_result(&batch, wf.density()))
        })
    })
    .map_err(PyValueError::new_err)
}
