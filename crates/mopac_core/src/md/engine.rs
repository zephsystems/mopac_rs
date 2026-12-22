//! Symplectic Velocity-Verlet Born-Oppenheimer Molecular Dynamics (BOMD) engine
//! generic over zero-cost `P: DensityPredictor`.
//!
//! Licensed under the Apache License, Version 2.0 (the "License").

use crate::constants::codata2018::EV_TO_KCAL_MOL;
use crate::constants::standard_atomic_mass;
use crate::corrections::dispersion::{DispersionModel, compute_dispersion_energy_and_gradients};
use crate::corrections::h_bonds4::{
    H4Parameters, compute_h4_energy_and_gradients, compute_hh_repulsion_energy_and_gradients,
};
use crate::gradients::nuclear_gradients::{
    GradientWorkspace, compute_cartesian_gradients_with_solvation,
};
use crate::md::predictor::{DensityExtrapolation, DensityPredictor, XlBomdPredictor};
use crate::md::thermostat::{
    apply_berendsen_thermostat, apply_csvr_thermostat, compute_com_momentum_norm,
    compute_kinetic_energy, initialize_velocities, is_linear_geometry,
};
use crate::parameters::ParameterModel;
use crate::properties::apply_model_valence_corrections_and_gradients;
use crate::properties::mulliken::compute_nddo_atomic_charges;
use crate::scf::scf_loop::{
    ScfOptions, ScfResult, run_rhf_scf_adaptive_with_nddo_cosmo_and_charge,
    run_rhf_scf_with_options_and_solvation,
};
use crate::solvation::{CosmoParams, CosmoState, GbsaParams, GbsaState};
use crate::types::{IterationControl, MolecularBatch, ScfWorkspace};
use rand_chacha::ChaCha8Rng;
use rand_core::SeedableRng;

/// Unit conversion constant: Acceleration in Å / fs² from Force in eV / Å and Mass in amu.
/// $a = (F / m) \times 0.009648533212331002$
pub const EV_ANGSTROM_AMU_TO_ACCEL: f64 = 0.009648533212331002;

/// Unit conversion constant: Kinetic energy in eV from Mass in amu and Velocity in Å / fs.
/// $E_{\text{kin}} = \frac{1}{2} m v^2 \times 103.64269656261541$
pub const AMU_VEL_SQ_TO_EV: f64 = 103.64269656261541;

/// Boltzmann constant $k_B$ in eV / K.
pub const BOLTZMANN_EV_K: f64 = 8.617333262145e-5;

/// Inverse kcal/mol conversion: $1\text{ kcal/mol} = 1 / 23.06054783\dots\text{ eV}$.
const KCAL_MOL_TO_EV: f64 = 1.0 / EV_TO_KCAL_MOL;

/// Thermodynamic ensemble for trajectory integration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DrcEnsemble {
    /// Microcanonical ensemble: constant Particle number, Volume, and Energy (strictly conservative).
    Nve,
    /// Canonical-like Berendsen weak-coupling thermostat (retained for OpenMOPAC compatibility).
    Nvt,
    /// Canonical Sampling through Velocity Rescaling (Bussi-Donadio-Parrinello, J. Chem. Phys. 126, 014101, 2007)
    /// driven by deterministic `ChaCha8Rng` for bit-exact reproducible canonical trajectories.
    NvtCsvr {
        /// Relaxation time constant $\tau$ in femtoseconds (typical: 20–100 fs).
        tau_fs: f64,
        /// Fixed 64-bit seed for `ChaCha8Rng`.
        seed: u64,
    },
}

/// Smooth harmonic spherical confining wall for explicit solvent droplet + COSMO hybrid BOMD:
/// $$V_{\text{wall}}(\mathbf{r}_a) = \frac{1}{2} k \max\left(0, \|\mathbf{r}_a - \mathbf{c}\| - R_{\text{drop}}\right)^2$$
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SphericalWall {
    /// Sphere center $\mathbf{c}$ in Ångströms.
    pub center: [f64; 3],
    /// Soft wall onset radius $R_{\text{drop}}$ in Ångströms.
    pub radius_angstrom: f64,
    /// Harmonic force constant $k$ in $\text{eV} / \text{\AA}^2$.
    pub force_constant_ev_per_a2: f64,
}

/// Initial velocity distribution specification.
#[derive(Debug, Clone)]
pub enum InitialVelocities {
    /// Start completely from rest (all velocities $v = 0$).
    Zero,
    /// Thermal Maxwell-Boltzmann distribution at temperature $T$ (deterministic `ChaCha8Rng`).
    /// Removes net linear and angular momentum in vacuum (`spherical_wall: None`).
    MaxwellBoltzmann {
        temperature_k: f64,
        seed: Option<u64>,
    },
    /// Directional impulse along a normal vibrational mode with target kinetic energy in kcal/mol.
    NormalMode {
        mode_displacements: Vec<[f64; 3]>,
        kinetic_energy_kcal: f64,
    },
    /// Custom explicitly supplied Cartesian velocities in Å / fs (shape: [natoms, 3]).
    Custom(Vec<[f64; 3]>),
}

/// Configuration options for Born-Oppenheimer Molecular Dynamics / DRC trajectory propagation.
#[derive(Debug, Clone)]
pub struct DrcOptions {
    /// Integration time step $\Delta t$ in femtoseconds (default: 0.5 fs).
    pub time_step_fs: f64,
    /// Total number of molecular dynamics steps to execute (default: 500).
    pub total_steps: usize,
    /// Thermodynamic ensemble (default: NVE).
    pub ensemble: DrcEnsemble,
    /// Target temperature in Kelvin for NVT ensembles (default: 298.15 K).
    pub target_temperature_k: f64,
    /// Berendsen thermostat coupling time constant $\tau$ in femtoseconds (default: 100.0 fs).
    pub berendsen_tau_fs: f64,
    /// Stride interval for recording trajectory frames in result / callback (default: 1).
    pub recording_interval: usize,
    /// Initial velocity specification (default: Zero).
    pub initial_velocities: InitialVelocities,
    /// Whether to evaluate full NDDO diatomic multipoles (default: false for DRC legacy compat).
    pub use_nddo: bool,
    /// SCF energy convergence tolerance in eV (default: 1e-10).
    pub scf_energy_tol: f64,
    /// SCF density convergence tolerance (default: 1e-9).
    pub scf_density_tol: f64,
    /// Maximum SCF iterations per MD step (default: 60).
    pub max_scf_iter: usize,
    /// Net molecular charge in elementary charges (default: 0).
    pub charge: i32,
    /// Optional COSMO implicit solvation parameters ($\mathcal{Cl}(4,1)$ under `--features versor`).
    pub cosmo: Option<CosmoParams>,
    /// Optional smooth radial GB / ALPB implicit solvation parameters (True SoA, analytical gradients).
    pub gbsa: Option<GbsaParams>,
    /// Optional empirical dispersion correction (e.g. `DispersionModel::D3Bj`, `Pm6DhPlus`, `Pm7`).
    pub dispersion: Option<DispersionModel>,
    /// Optional Rezac-Hobza H4 hydrogen-bond correction parameters.
    pub h4_params: Option<H4Parameters>,
    /// Whether to include short-range H-H repulsion (`H_bonds4.F90`) alongside H4/D3.
    pub use_hh_repulsion: bool,
    /// Optional harmonic spherical droplet wall (switches $N_{\text{dof}} \to 3N$).
    pub spherical_wall: Option<SphericalWall>,
    /// SCF density-matrix extrapolation mode for the default `XlBomdPredictor` (default: `None`).
    pub density_extrapolation: DensityExtrapolation,
    /// Whether to compute and store fast $O(N_{\text{orbs}})$ NDDO Mulliken charges on recorded frames.
    pub record_mulliken_charges: bool,
    /// Optional override for `ScfOptions::sp2_crossover_orbs` (`None` uses default `1500`).
    pub sp2_crossover_orbs: Option<usize>,
    /// Optional override for `ScfOptions::sp2_block_tol` (`None` uses default `1e-8`).
    pub sp2_block_tol: Option<f64>,
}

impl Default for DrcOptions {
    fn default() -> Self {
        Self {
            time_step_fs: 0.5,
            total_steps: 500,
            ensemble: DrcEnsemble::Nve,
            target_temperature_k: 298.15,
            berendsen_tau_fs: 100.0,
            recording_interval: 1,
            initial_velocities: InitialVelocities::Zero,
            use_nddo: false,
            scf_energy_tol: 1e-10,
            scf_density_tol: 1e-9,
            max_scf_iter: 60,
            charge: 0,
            cosmo: None,
            gbsa: None,
            dispersion: None,
            h4_params: None,
            use_hh_repulsion: false,
            spherical_wall: None,
            density_extrapolation: DensityExtrapolation::None,
            record_mulliken_charges: true,
            sp2_crossover_orbs: None,
            sp2_block_tol: None,
        }
    }
}

/// A recorded snapshot/frame along the BOMD / DRC molecular dynamics trajectory.
#[derive(Debug, Clone)]
pub struct DrcFrame {
    /// Integration step index (0-indexed).
    pub step: usize,
    /// Elapsed simulation time in femtoseconds.
    pub time_fs: f64,
    /// Potential energy (electronic + core repulsion + COSMO + D3/H4 + wall) in eV.
    pub potential_energy_ev: f64,
    /// Total classical kinetic energy in eV.
    pub kinetic_energy_ev: f64,
    /// Total conservative energy $E_{\text{tot}} = E_{\text{pot}} + E_{\text{kin}}$ in eV.
    pub total_energy_ev: f64,
    /// Instantaneous kinetic temperature in Kelvin.
    pub temperature_k: f64,
    /// Number of SCF iterations taken at this MD step.
    pub scf_iterations: usize,
    /// Atomic Cartesian coordinates in Ångströms (shape: [natoms, 3]).
    pub coordinates: Vec<[f64; 3]>,
    /// Atomic velocities in Ångströms / femtosecond (shape: [natoms, 3]).
    pub velocities: Vec<[f64; 3]>,
    /// Cartesian forces in eV / Ångström (shape: [natoms, 3]).
    pub forces: Vec<[f64; 3]>,
    /// Fast NDDO Mulliken net atomic charges in elementary charge units (empty if disabled).
    pub mulliken_charges: Vec<f64>,
}

/// Result of complete BOMD / DRC simulation.
#[derive(Debug, Clone)]
pub struct DrcResult {
    /// Recorded trajectory frames.
    pub frames: Vec<DrcFrame>,
    /// Initial total energy in eV.
    pub initial_energy_ev: f64,
    /// Final total energy in eV.
    pub final_energy_ev: f64,
    /// Linear energy drift in eV / picosecond ($1\text{ ps} = 1000\text{ fs}$).
    pub energy_drift_ev_per_ps: f64,
    /// Maximum absolute energy deviation $|E(t) - E(0)|$ in eV.
    pub max_energy_drift_ev: f64,
    /// Average temperature across the trajectory in Kelvin.
    pub average_temperature_k: f64,
    /// Sample standard deviation of instantaneous kinetic temperature across steps (Kelvin).
    pub temperature_std_dev_k: f64,
    /// Total SCF iterations accumulated across step 0..=total_steps.
    pub total_scf_iterations: usize,
    /// Mean SCF iterations per propagated step (steps 1..=total_steps; or step 0 if total_steps == 0).
    pub mean_scf_iterations: f64,
    /// Norm of final center-of-mass linear momentum $\|\sum_a m_a \mathbf{v}_a\|$ in $\text{amu}\cdot\text{\AA}/\text{fs}$.
    pub final_com_momentum_norm: f64,
}

/// Preallocated workspace for BOMD / DRC trajectory integration ensuring 0-malloc stepping.
#[derive(Debug, Clone)]
pub struct DrcWorkspace {
    pub velocities: Vec<[f64; 3]>,
    pub accelerations: Vec<[f64; 3]>,
    pub accelerations_new: Vec<[f64; 3]>,
    pub forces: Vec<[f64; 3]>,
    pub gradients_3d: Vec<[f64; 3]>,
    pub corr_gradients_3d: Vec<[f64; 3]>,
    pub mulliken_charges: Vec<f64>,
    pub masses: Vec<f64>,
    pub inv_masses: Vec<f64>,
}

impl DrcWorkspace {
    /// Allocate workspace for molecular batch.
    pub fn allocate(batch: &MolecularBatch) -> Self {
        let natoms = batch.natoms;
        let mut masses = Vec::with_capacity(natoms);
        let mut inv_masses = Vec::with_capacity(natoms);

        for &z in batch.atomic_numbers.iter().take(natoms) {
            let m = standard_atomic_mass(z);
            masses.push(m);
            inv_masses.push(1.0 / m);
        }

        Self {
            velocities: vec![[0.0; 3]; natoms],
            accelerations: vec![[0.0; 3]; natoms],
            accelerations_new: vec![[0.0; 3]; natoms],
            forces: vec![[0.0; 3]; natoms],
            gradients_3d: vec![[0.0; 3]; natoms],
            corr_gradients_3d: vec![[0.0; 3]; natoms],
            mulliken_charges: vec![0.0; natoms],
            masses,
            inv_masses,
        }
    }
}

/// Evaluate total potential energy (eV) and Cartesian gradients (eV / Å) at the current geometry
/// using a generic `P: DensityPredictor` (zero-cost monomorphization).
#[allow(clippy::too_many_arguments)]
fn evaluate_energy_and_gradients<P: DensityPredictor>(
    batch: &mut MolecularBatch,
    model: &dyn ParameterModel,
    scf_ws: &mut ScfWorkspace,
    grad_ws: &mut GradientWorkspace,
    drc_ws: &mut DrcWorkspace,
    predictor: &mut P,
    options: &DrcOptions,
    is_initial_step: bool,
) -> (f64, ScfResult) {
    let natoms = batch.natoms;

    let (scf_res, cosmo_state, gbsa_state): (ScfResult, Option<CosmoState>, Option<GbsaState>) =
        if is_initial_step {
            scf_ws.reset();
            let default_scf = ScfOptions::default();
            let scf_opts = ScfOptions {
                max_iter: options.max_scf_iter,
                energy_tol_ev: options.scf_energy_tol,
                density_tol: options.scf_density_tol,
                use_nddo: options.use_nddo,
                charge: options.charge,
                cosmo: options.cosmo,
                gbsa: options.gbsa,
                reuse_density: false,
                skip_final_canonical_diag: true,
                sp2_crossover_orbs: options
                    .sp2_crossover_orbs
                    .unwrap_or(default_scf.sp2_crossover_orbs),
                sp2_block_tol: options.sp2_block_tol.unwrap_or(default_scf.sp2_block_tol),
                ..default_scf
            };
            let (mut res, mut cs, mut gs) =
                run_rhf_scf_with_options_and_solvation(batch, model, scf_ws, &scf_opts);
            if !res.converged {
                if options.gbsa.is_some() {
                    let fb_opts = ScfOptions {
                        max_iter: options.max_scf_iter.max(150),
                        level_shift_ev: 8.0,
                        damping: 0.35,
                        reuse_density: false,
                        skip_final_canonical_diag: false,
                        ..scf_opts.clone()
                    };
                    let (r2, c2, g2) =
                        run_rhf_scf_with_options_and_solvation(batch, model, scf_ws, &fb_opts);
                    res = r2;
                    cs = c2;
                    gs = g2;
                } else {
                    res = run_rhf_scf_adaptive_with_nddo_cosmo_and_charge(
                        batch,
                        model,
                        scf_ws,
                        options.max_scf_iter,
                        options.scf_energy_tol,
                        options.scf_density_tol,
                        options.use_nddo,
                        options.cosmo,
                        options.charge,
                    );
                    if cs.is_none() {
                        cs = options
                            .cosmo
                            .and_then(|p| CosmoState::initialize(batch, model, p).ok());
                    }
                }
            }
            predictor.seed(batch, &scf_ws.density.data);
            (res, cs, gs)
        } else {
            let reuse = predictor.predict_into(batch, scf_ws);
            scf_ws.reset_for_new_geometry(reuse);
            let default_scf = ScfOptions::default();
            let step_opts = ScfOptions {
                max_iter: options.max_scf_iter,
                energy_tol_ev: options.scf_energy_tol,
                density_tol: options.scf_density_tol,
                use_nddo: options.use_nddo,
                charge: options.charge,
                cosmo: options.cosmo,
                gbsa: options.gbsa,
                reuse_density: reuse,
                skip_final_canonical_diag: true,
                sp2_crossover_orbs: options
                    .sp2_crossover_orbs
                    .unwrap_or(default_scf.sp2_crossover_orbs),
                sp2_block_tol: options.sp2_block_tol.unwrap_or(default_scf.sp2_block_tol),
                ..default_scf
            };
            let (mut res, mut cs, mut gs) =
                run_rhf_scf_with_options_and_solvation(batch, model, scf_ws, &step_opts);
            let mut fallback_used = false;
            if !res.converged {
                fallback_used = true;
                if options.gbsa.is_some() {
                    scf_ws.reset_for_new_geometry(false);
                    let fb_opts = ScfOptions {
                        max_iter: options.max_scf_iter.max(150),
                        level_shift_ev: 8.0,
                        damping: 0.35,
                        reuse_density: false,
                        skip_final_canonical_diag: false,
                        ..step_opts.clone()
                    };
                    let (r2, c2, g2) =
                        run_rhf_scf_with_options_and_solvation(batch, model, scf_ws, &fb_opts);
                    res = r2;
                    cs = c2;
                    gs = g2;
                } else {
                    res = run_rhf_scf_adaptive_with_nddo_cosmo_and_charge(
                        batch,
                        model,
                        scf_ws,
                        options.max_scf_iter,
                        options.scf_energy_tol,
                        options.scf_density_tol,
                        options.use_nddo,
                        options.cosmo,
                        options.charge,
                    );
                    if cs.is_none() {
                        cs = options
                            .cosmo
                            .and_then(|p| CosmoState::initialize(batch, model, p).ok());
                    }
                }
            }
            predictor.update(batch, &scf_ws.density.data, fallback_used);
            (res, cs, gs)
        };

    let mut total_pot_ev = scf_res.total_energy_ev;

    // Quantum + optional COSMO / GBSA dielectric Cartesian gradients (eV / Å)
    compute_cartesian_gradients_with_solvation(
        batch,
        model,
        &scf_ws.density,
        grad_ws,
        &mut drc_ws.gradients_3d,
        options.use_nddo,
        cosmo_state.as_ref(),
        gbsa_state.as_ref(),
    );

    // Empirical Van der Waals dispersion (D3-BJ / PM6-DH+ / PM7)
    if let Some(disp_model) = options.dispersion {
        for g in drc_ws.corr_gradients_3d.iter_mut().take(natoms) {
            *g = [0.0; 3];
        }
        let e_disp_kcal = compute_dispersion_energy_and_gradients(
            batch,
            disp_model,
            &mut drc_ws.corr_gradients_3d[..natoms],
        );
        total_pot_ev += e_disp_kcal * KCAL_MOL_TO_EV;
        for a in 0..natoms {
            for c in 0..3 {
                drc_ws.gradients_3d[a][c] += drc_ws.corr_gradients_3d[a][c] * KCAL_MOL_TO_EV;
            }
        }
    }

    // Rezac-Hobza H4 hydrogen-bond correction
    if let Some(ref h4_params) = options.h4_params {
        let (e_h4_kcal, g_h4_kcal) = compute_h4_energy_and_gradients(batch, h4_params);
        total_pot_ev += e_h4_kcal * KCAL_MOL_TO_EV;
        for a in 0..natoms {
            for c in 0..3 {
                drc_ws.gradients_3d[a][c] += g_h4_kcal[a][c] * KCAL_MOL_TO_EV;
            }
        }
    }

    // Short-range H-H repulsion correction
    if options.use_hh_repulsion {
        let (e_hh_kcal, g_hh_kcal) = compute_hh_repulsion_energy_and_gradients(batch);
        total_pot_ev += e_hh_kcal * KCAL_MOL_TO_EV;
        for a in 0..natoms {
            for c in 0..3 {
                drc_ws.gradients_3d[a][c] += g_hh_kcal[a][c] * KCAL_MOL_TO_EV;
            }
        }
    }

    // PM6/PM7 valence MM corrections (C#C triple-bond and PM6 sp2-nitrogen planarity)
    total_pot_ev += apply_model_valence_corrections_and_gradients(
        batch,
        model.name(),
        Some(&mut drc_ws.gradients_3d[..natoms]),
    );

    // Smooth harmonic spherical droplet wall (breaks translational invariance -> N_dof = 3N)
    if let Some(wall) = options.spherical_wall {
        let r_drop = wall.radius_angstrom;
        let k_wall = wall.force_constant_ev_per_a2;
        for a in 0..natoms {
            let dx = batch.x[a] - wall.center[0];
            let dy = batch.y[a] - wall.center[1];
            let dz = batch.z[a] - wall.center[2];
            let r = (dx * dx + dy * dy + dz * dz).sqrt();
            if r > r_drop && r > 1e-12 {
                let dr = r - r_drop;
                total_pot_ev += 0.5 * k_wall * dr * dr;
                let factor = k_wall * dr / r;
                drc_ws.gradients_3d[a][0] += factor * dx;
                drc_ws.gradients_3d[a][1] += factor * dy;
                drc_ws.gradients_3d[a][2] += factor * dz;
            }
        }
    }

    if options.record_mulliken_charges {
        compute_nddo_atomic_charges(
            batch,
            model,
            &scf_ws.density,
            &mut drc_ws.mulliken_charges[..natoms],
        );
    }

    (total_pot_ev, scf_res)
}

/// Snapshot current frame into a `DrcFrame` object.
#[allow(clippy::too_many_arguments)]
fn record_frame(
    step: usize,
    time_fs: f64,
    pot_ev: f64,
    kin_ev: f64,
    temp_k: f64,
    scf_iterations: usize,
    batch: &MolecularBatch,
    drc_ws: &DrcWorkspace,
    record_mulliken: bool,
) -> DrcFrame {
    let natoms = batch.natoms;
    let mut coords = Vec::with_capacity(natoms);
    for a in 0..natoms {
        coords.push([batch.x[a], batch.y[a], batch.z[a]]);
    }

    DrcFrame {
        step,
        time_fs,
        potential_energy_ev: pot_ev,
        kinetic_energy_ev: kin_ev,
        total_energy_ev: pot_ev + kin_ev,
        temperature_k: temp_k,
        scf_iterations,
        coordinates: coords,
        velocities: drc_ws.velocities.clone(),
        forces: drc_ws.forces.clone(),
        mulliken_charges: if record_mulliken {
            drc_ws.mulliken_charges[..natoms].to_vec()
        } else {
            Vec::new()
        },
    }
}

/// Run Born-Oppenheimer Molecular Dynamics with an explicit `P: DensityPredictor`,
/// a per-snapshot callback, and a per-step abort/signal hook, returning `(result, aborted)`.
#[allow(clippy::too_many_arguments)]
pub fn run_bomd_with_predictor_control<P, F, S>(
    batch: &mut MolecularBatch,
    model: &dyn ParameterModel,
    scf_ws: &mut ScfWorkspace,
    grad_ws: &mut GradientWorkspace,
    drc_ws: &mut DrcWorkspace,
    predictor: &mut P,
    options: &DrcOptions,
    mut on_frame: F,
    mut on_step: S,
) -> (DrcResult, bool)
where
    P: DensityPredictor,
    F: FnMut(&DrcFrame) -> IterationControl,
    S: FnMut(usize) -> IterationControl,
{
    let natoms = batch.natoms;
    let dt = options.time_step_fs;
    let dt_sq_half = 0.5 * dt * dt;
    let half_dt = 0.5 * dt;

    let has_wall = options.spherical_wall.is_some();
    let is_linear = !has_wall && is_linear_geometry(batch, &drc_ws.masses);
    let n_dof_usize: usize = if has_wall {
        (3 * natoms).max(1)
    } else if natoms > 2 {
        let sub = if is_linear { 5 } else { 6 };
        (3 * natoms).saturating_sub(sub).max(1)
    } else if natoms == 2 {
        1
    } else {
        3
    };
    let n_dof = n_dof_usize as f64;

    // 1. Initialize velocities according to options
    initialize_velocities(batch, drc_ws, &options.initial_velocities, n_dof, has_wall);

    // Optional deterministic ChaCha8Rng for Bussi-Donadio-Parrinello CSVR thermostat
    let mut csvr_rng = match options.ensemble {
        DrcEnsemble::NvtCsvr { seed, .. } => Some(ChaCha8Rng::seed_from_u64(seed)),
        _ => None,
    };

    // 2. Initial potential energy and forces: F(0) = -\nabla E(x(0))
    let (mut current_pot_ev, initial_scf) = evaluate_energy_and_gradients(
        batch, model, scf_ws, grad_ws, drc_ws, predictor, options, true,
    );
    let mut total_scf_iters = initial_scf.iterations;
    let mut step_scf_iters_sum = 0usize;

    for a in 0..natoms {
        for c in 0..3 {
            let f = -drc_ws.gradients_3d[a][c]; // force in eV / Å
            drc_ws.forces[a][c] = f;
            drc_ws.accelerations[a][c] = f * drc_ws.inv_masses[a] * EV_ANGSTROM_AMU_TO_ACCEL;
        }
    }

    let mut current_kin_ev = compute_kinetic_energy(drc_ws, natoms);
    let mut current_temp = (2.0 * current_kin_ev) / (n_dof * BOLTZMANN_EV_K);
    let initial_total_energy = current_pot_ev + current_kin_ev;

    let mut frames =
        Vec::with_capacity(options.total_steps / options.recording_interval.max(1) + 1);

    // Record initial frame 0
    let frame0 = record_frame(
        0,
        0.0,
        current_pot_ev,
        current_kin_ev,
        current_temp,
        initial_scf.iterations,
        batch,
        drc_ws,
        options.record_mulliken_charges,
    );
    let mut aborted = on_frame(&frame0) == IterationControl::Abort;
    frames.push(frame0);

    let mut max_energy_drift = 0.0f64;
    let mut temp_sum = current_temp;
    let mut temp_sq_sum = current_temp * current_temp;
    let mut executed_steps = 0usize;

    // 3. Main Velocity-Verlet Molecular Dynamics loop
    if !aborted {
        for step in 1..=options.total_steps {
            if on_step(step) == IterationControl::Abort {
                aborted = true;
                break;
            }
            let current_time = (step as f64) * dt;

            // Step 1: Position update x(t + dt) = x(t) + v(t) * dt + 0.5 * a(t) * dt^2
            for a in 0..natoms {
                batch.x[a] +=
                    drc_ws.velocities[a][0] * dt + drc_ws.accelerations[a][0] * dt_sq_half;
                batch.y[a] +=
                    drc_ws.velocities[a][1] * dt + drc_ws.accelerations[a][1] * dt_sq_half;
                batch.z[a] +=
                    drc_ws.velocities[a][2] * dt + drc_ws.accelerations[a][2] * dt_sq_half;
            }

            // Step 2: Evaluate new potential energy and forces at x(t + dt)
            let (pot_ev, scf_res) = evaluate_energy_and_gradients(
                batch, model, scf_ws, grad_ws, drc_ws, predictor, options, false,
            );
            current_pot_ev = pot_ev;
            total_scf_iters += scf_res.iterations;
            step_scf_iters_sum += scf_res.iterations;

            for a in 0..natoms {
                for c in 0..3 {
                    let f = -drc_ws.gradients_3d[a][c];
                    drc_ws.forces[a][c] = f;
                    drc_ws.accelerations_new[a][c] =
                        f * drc_ws.inv_masses[a] * EV_ANGSTROM_AMU_TO_ACCEL;
                }
            }

            // Step 3: Velocity update v(t + dt) = v(t) + 0.5 * [a(t) + a(t + dt)] * dt
            for a in 0..natoms {
                for c in 0..3 {
                    drc_ws.velocities[a][c] +=
                        half_dt * (drc_ws.accelerations[a][c] + drc_ws.accelerations_new[a][c]);
                    drc_ws.accelerations[a][c] = drc_ws.accelerations_new[a][c];
                }
            }

            // Step 4: Optional Thermostat for NVT ensembles
            match options.ensemble {
                DrcEnsemble::Nve => {}
                DrcEnsemble::Nvt => {
                    apply_berendsen_thermostat(
                        drc_ws,
                        natoms,
                        n_dof,
                        options.target_temperature_k,
                        dt,
                        options.berendsen_tau_fs,
                    );
                }
                DrcEnsemble::NvtCsvr { tau_fs, .. } => {
                    if let Some(ref mut rng) = csvr_rng {
                        apply_csvr_thermostat(
                            drc_ws,
                            natoms,
                            n_dof_usize,
                            options.target_temperature_k,
                            dt,
                            tau_fs,
                            rng,
                        );
                    }
                }
            }

            current_kin_ev = compute_kinetic_energy(drc_ws, natoms);
            current_temp = (2.0 * current_kin_ev) / (n_dof * BOLTZMANN_EV_K);
            let current_tot = current_pot_ev + current_kin_ev;

            let drift = (current_tot - initial_total_energy).abs();
            if drift > max_energy_drift {
                max_energy_drift = drift;
            }
            temp_sum += current_temp;
            temp_sq_sum += current_temp * current_temp;
            executed_steps = step;

            // Record frame if interval matches or final step
            if step % options.recording_interval.max(1) == 0 || step == options.total_steps {
                let frame = record_frame(
                    step,
                    current_time,
                    current_pot_ev,
                    current_kin_ev,
                    current_temp,
                    scf_res.iterations,
                    batch,
                    drc_ws,
                    options.record_mulliken_charges,
                );
                let ctrl = on_frame(&frame);
                frames.push(frame);
                if ctrl == IterationControl::Abort {
                    aborted = true;
                    break;
                }
            }
        }
    }

    let final_tot = current_pot_ev + current_kin_ev;
    let total_time_ps = (executed_steps as f64 * dt) / 1000.0;
    let energy_drift_per_ps = if total_time_ps > 1e-12 {
        (final_tot - initial_total_energy).abs() / total_time_ps
    } else {
        0.0
    };
    let n_samples = (executed_steps + 1) as f64;
    let avg_temp = temp_sum / n_samples;
    let temp_var = (temp_sq_sum / n_samples - avg_temp * avg_temp).max(0.0);
    let mean_scf_iters = if executed_steps > 0 {
        step_scf_iters_sum as f64 / executed_steps as f64
    } else {
        initial_scf.iterations as f64
    };
    let com_p = compute_com_momentum_norm(drc_ws, natoms);

    (
        DrcResult {
            frames,
            initial_energy_ev: initial_total_energy,
            final_energy_ev: final_tot,
            energy_drift_ev_per_ps: energy_drift_per_ps,
            max_energy_drift_ev: max_energy_drift,
            average_temperature_k: avg_temp,
            temperature_std_dev_k: temp_var.sqrt(),
            total_scf_iterations: total_scf_iters,
            mean_scf_iterations: mean_scf_iters,
            final_com_momentum_norm: com_p,
        },
        aborted,
    )
}

/// Run Born-Oppenheimer Molecular Dynamics with an explicit `P: DensityPredictor`
/// (e.g., [`XlBomdPredictor`] or [`crate::md::ml_guess::LocalNeuralPredictor`])
/// and a per-snapshot callback for streaming Extended XYZ / CHARMM DCD export.
#[allow(clippy::too_many_arguments)]
pub fn run_bomd_with_predictor<P, F>(
    batch: &mut MolecularBatch,
    model: &dyn ParameterModel,
    scf_ws: &mut ScfWorkspace,
    grad_ws: &mut GradientWorkspace,
    drc_ws: &mut DrcWorkspace,
    predictor: &mut P,
    options: &DrcOptions,
    mut on_frame: F,
) -> DrcResult
where
    P: DensityPredictor,
    F: FnMut(&DrcFrame),
{
    run_bomd_with_predictor_control(
        batch,
        model,
        scf_ws,
        grad_ws,
        drc_ws,
        predictor,
        options,
        |frame| {
            on_frame(frame);
            IterationControl::Continue
        },
        |_| IterationControl::Continue,
    )
    .0
}

/// Run BOMD trajectory propagation with the default [`XlBomdPredictor`] and abort/progress control.
#[allow(clippy::too_many_arguments)]
pub fn run_bomd_with_control<F, S>(
    batch: &mut MolecularBatch,
    model: &dyn ParameterModel,
    scf_ws: &mut ScfWorkspace,
    grad_ws: &mut GradientWorkspace,
    drc_ws: &mut DrcWorkspace,
    options: &DrcOptions,
    on_frame: F,
    on_step: S,
) -> (DrcResult, bool)
where
    F: FnMut(&DrcFrame) -> IterationControl,
    S: FnMut(usize) -> IterationControl,
{
    let mut predictor = XlBomdPredictor::new(options.density_extrapolation, batch.norbs);
    run_bomd_with_predictor_control(
        batch,
        model,
        scf_ws,
        grad_ws,
        drc_ws,
        &mut predictor,
        options,
        on_frame,
        on_step,
    )
}

/// Run BOMD trajectory propagation with the default [`XlBomdPredictor`] and a streaming callback.
pub fn run_bomd_with_callback<F>(
    batch: &mut MolecularBatch,
    model: &dyn ParameterModel,
    scf_ws: &mut ScfWorkspace,
    grad_ws: &mut GradientWorkspace,
    drc_ws: &mut DrcWorkspace,
    options: &DrcOptions,
    on_frame: F,
) -> DrcResult
where
    F: FnMut(&DrcFrame),
{
    let mut predictor = XlBomdPredictor::new(options.density_extrapolation, batch.norbs);
    run_bomd_with_predictor(
        batch,
        model,
        scf_ws,
        grad_ws,
        drc_ws,
        &mut predictor,
        options,
        on_frame,
    )
}

/// Run BOMD trajectory propagation with the default [`XlBomdPredictor`].
pub fn run_bomd(
    batch: &mut MolecularBatch,
    model: &dyn ParameterModel,
    scf_ws: &mut ScfWorkspace,
    grad_ws: &mut GradientWorkspace,
    drc_ws: &mut DrcWorkspace,
    options: &DrcOptions,
) -> DrcResult {
    run_bomd_with_callback(batch, model, scf_ws, grad_ws, drc_ws, options, |_| {})
}
