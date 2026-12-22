//! Limited-Memory Broyden-Fletcher-Goldfarb-Shanno (L-BFGS) Geometry Optimizer.
//!
//! Minimizes molecular Cartesian energy surfaces using quasi-Newton steps with
//! two-loop recursion and Armijo backtracking line search:
//! $$X_{k+1} = X_k - \alpha_k H_k \nabla E(X_k)$$
//!
//! Licensed under the Apache License, Version 2.0 (the "License").

use crate::constants::codata2018::EV_TO_KCAL_MOL;
use crate::corrections::{DispersionModel, apply_noncovalent_energy_and_gradients};
use crate::gradients::nuclear_gradients::{
    GradientWorkspace, compute_cartesian_gradients_uhf_with_environment,
    compute_cartesian_gradients_with_environment, compute_gradient_norms,
};
use crate::hamiltonian::external_charges::ExternalCharge;
use crate::parameters::ParameterModel;
use crate::properties::apply_model_valence_corrections_and_gradients;
use crate::scf::scf_loop::{
    ScfOptions, ScfResult, run_rhf_scf_adaptive_with_options_and_callback,
    run_rhf_scf_with_options_and_callback,
};
use crate::solvation::GbsaParams;
use crate::types::{IterationControl, IterationProgress, MolecularBatch, ScfWorkspace};

/// Configuration options for molecular geometry optimization.
#[derive(Debug, Clone)]
pub struct OptimizationOptions {
    /// Maximum number of quasi-Newton geometry optimization cycles (default: 100)
    pub max_cycles: usize,
    /// Gradient RMS convergence threshold in kcal / (mol · Å) (default: 1.0)
    pub grad_rms_tol: f64,
    /// Gradient maximum norm convergence threshold in kcal / (mol · Å) (default: 2.0)
    pub grad_max_tol: f64,
    /// Energy change convergence threshold in eV (default: 1.0e-5)
    pub energy_tol_ev: f64,
    /// Maximum step size displacement in Ångströms per atom (default: 0.2 Å)
    pub max_step_size: f64,
    /// History capacity for L-BFGS two-loop recursion (default: 6)
    pub history_capacity: usize,
    /// Whether to evaluate full NDDO 22-multipole potential energy surface and gradients (default: false)
    pub use_nddo: bool,
    /// Optional coordinate optimization mask (length: 3 * natoms).
    /// `true` = active degree of freedom, `false` = frozen/pinned coordinate.
    pub opt_mask: Option<Vec<bool>>,
    /// Optional COSMO implicit dielectric solvation parameters.
    pub cosmo: Option<crate::solvation::CosmoParams>,
    /// Optional smooth radial ALPB / GB implicit solvation parameters.
    pub gbsa: Option<GbsaParams>,
    /// Optional empirical dispersion model (D3-BJ, PM6-DH+, PM7).
    pub dispersion: Option<DispersionModel>,
    /// Enable H4 hydrogen bonding correction.
    pub h_bonds: bool,
    /// Enable short-range H-H repulsion correction.
    pub hh_repulsion: bool,
    /// Optional classical QM/MM external point charges.
    pub external_charges: Option<Vec<ExternalCharge>>,
    /// Optional SP2 crossover orbital threshold (`--features versor`).
    pub sp2_crossover_orbs: Option<usize>,
    /// Optional SP2 block pruning tolerance (`--features versor`).
    pub sp2_block_tol: Option<f64>,
    /// Net molecular charge for closed-shell RHF optimization (default: 0).
    pub charge: i32,
}

impl Default for OptimizationOptions {
    fn default() -> Self {
        Self {
            max_cycles: 100,
            grad_rms_tol: 1.0,
            grad_max_tol: 2.0,
            energy_tol_ev: 1.0e-5,
            max_step_size: 0.2,
            history_capacity: 6,
            use_nddo: false,
            opt_mask: None,
            cosmo: None,
            gbsa: None,
            dispersion: None,
            h_bonds: false,
            hh_repulsion: false,
            external_charges: None,
            sp2_crossover_orbs: None,
            sp2_block_tol: None,
            charge: 0,
        }
    }
}

/// Result of molecular geometry optimization.
#[derive(Debug, Clone)]
pub struct OptimizationResult {
    pub converged: bool,
    pub cycles: usize,
    pub initial_energy_ev: f64,
    pub final_energy_ev: f64,
    pub initial_grad_rms: f64,
    pub final_grad_rms: f64,
    pub final_grad_max: f64,
    pub final_scf: ScfResult,
}

/// Dot product of two flat coordinate vectors.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0;
    for i in 0..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

/// Compute Root-Mean-Square (RMS) and Maximum Gradient Norm considering optional coordinate mask.
fn compute_effective_gradient_norms(
    gradients_3d: &[[f64; 3]],
    mask: Option<&[bool]>,
) -> (f64, f64) {
    match mask {
        Some(m) => {
            let mut sum_sq = 0.0;
            let mut max_norm = 0.0f64;
            let mut n_active_coords = 0;
            for (a, g) in gradients_3d.iter().enumerate() {
                for c in 0..3 {
                    if m[3 * a + c] {
                        n_active_coords += 1;
                        let val = g[c] * EV_TO_KCAL_MOL;
                        let sq = val * val;
                        sum_sq += sq;
                        let abs_val = val.abs();
                        if abs_val > max_norm {
                            max_norm = abs_val;
                        }
                    }
                }
            }
            let rms = if n_active_coords > 0 {
                (sum_sq / (n_active_coords as f64)).sqrt()
            } else {
                0.0
            };
            (rms, max_norm)
        }
        None => compute_gradient_norms(gradients_3d),
    }
}

fn build_lbfgs_scf_options(options: &OptimizationOptions, reuse_density: bool) -> ScfOptions {
    let mut scf_opts = ScfOptions {
        max_iter: 50,
        energy_tol_ev: 1e-7,
        density_tol: 1e-6,
        use_nddo: options.use_nddo,
        cosmo: options.cosmo,
        gbsa: options.gbsa,
        external_charges: options.external_charges.clone(),
        charge: options.charge,
        reuse_density,
        ..Default::default()
    };
    if let Some(co) = options.sp2_crossover_orbs {
        scf_opts.sp2_crossover_orbs = co;
    }
    if let Some(tol) = options.sp2_block_tol {
        scf_opts.sp2_block_tol = tol;
    }
    scf_opts
}

#[allow(clippy::too_many_arguments)]
fn evaluate_rhf_lbfgs_point<F>(
    batch: &mut MolecularBatch,
    model: &dyn ParameterModel,
    scf_ws: &mut ScfWorkspace,
    grad_ws: &mut GradientWorkspace,
    options: &OptimizationOptions,
    reuse_density: bool,
    gradients_3d: &mut [[f64; 3]],
    mut callback: Option<&mut F>,
) -> (ScfResult, f64, bool)
where
    F: FnMut(IterationProgress) -> IterationControl,
{
    let scf_opts = build_lbfgs_scf_options(options, reuse_density);
    let (mut scf_res, mut cosmo_state, mut gbsa_state, mut aborted) =
        run_rhf_scf_with_options_and_callback(
            batch,
            model,
            scf_ws,
            &scf_opts,
            callback.as_deref_mut(),
        );
    if !aborted && !scf_res.converged {
        let (ad_res, ad_cs, ad_gs, ad_aborted) = run_rhf_scf_adaptive_with_options_and_callback(
            batch, model, scf_ws, &scf_opts, callback,
        );
        scf_res = ad_res;
        cosmo_state = ad_cs;
        gbsa_state = ad_gs;
        aborted = ad_aborted;
    }

    compute_cartesian_gradients_with_environment(
        batch,
        model,
        &scf_ws.density,
        grad_ws,
        gradients_3d,
        options.use_nddo,
        cosmo_state.as_ref(),
        gbsa_state.as_ref(),
        options.external_charges.as_deref(),
    );
    let non_cov_ev =
        apply_noncovalent_energy_and_gradients(
            batch,
            options.dispersion,
            options.h_bonds,
            options.hh_repulsion,
            gradients_3d,
        ) + apply_model_valence_corrections_and_gradients(batch, model.name(), Some(gradients_3d));
    if let Some(ref m) = options.opt_mask {
        for (a, grad_row) in gradients_3d.iter_mut().enumerate() {
            for (c, g) in grad_row.iter_mut().enumerate() {
                if !m[3 * a + c] {
                    *g = 0.0;
                }
            }
        }
    }
    let total_energy_ev = scf_res.total_energy_ev + non_cov_ev;
    (scf_res, total_energy_ev, aborted)
}

/// Run L-BFGS molecular geometry relaxation.
///
/// Modifies `batch.x`, `batch.y`, `batch.z` in-place until forces drop below threshold.
pub fn optimize_geometry_lbfgs(
    batch: &mut MolecularBatch,
    model: &dyn ParameterModel,
    scf_ws: &mut ScfWorkspace,
    grad_ws: &mut GradientWorkspace,
    options: &OptimizationOptions,
) -> OptimizationResult {
    optimize_geometry_lbfgs_with_callback::<fn(IterationProgress) -> IterationControl>(
        batch, model, scf_ws, grad_ws, options, None,
    )
    .0
}

/// Run L-BFGS molecular geometry relaxation with an optional per-cycle progress/abort callback.
///
/// Returns `(OptimizationResult, aborted)`.
pub fn optimize_geometry_lbfgs_with_callback<F>(
    batch: &mut MolecularBatch,
    model: &dyn ParameterModel,
    scf_ws: &mut ScfWorkspace,
    grad_ws: &mut GradientWorkspace,
    options: &OptimizationOptions,
    mut callback: Option<&mut F>,
) -> (OptimizationResult, bool)
where
    F: FnMut(IterationProgress) -> IterationControl,
{
    let natoms = batch.natoms;
    let ncoords = natoms * 3;
    let t_start = std::time::Instant::now();

    let mut current_coords = vec![0.0f64; ncoords];
    for i in 0..natoms {
        current_coords[3 * i] = batch.x[i];
        current_coords[3 * i + 1] = batch.y[i];
        current_coords[3 * i + 2] = batch.z[i];
    }

    // 1. Initial SCF evaluation
    scf_ws.reset();
    let mut gradients_3d = vec![[0.0f64; 3]; natoms];
    let (initial_scf, mut current_energy, mut aborted) = evaluate_rhf_lbfgs_point(
        batch,
        model,
        scf_ws,
        grad_ws,
        options,
        false,
        &mut gradients_3d,
        callback.as_deref_mut(),
    );
    let initial_energy = current_energy;

    let (mut rms_g, mut max_g) =
        compute_effective_gradient_norms(&gradients_3d, options.opt_mask.as_deref());
    let initial_rms_g = rms_g;

    if aborted {
        return (
            OptimizationResult {
                converged: false,
                cycles: 0,
                initial_energy_ev: initial_energy,
                final_energy_ev: current_energy,
                initial_grad_rms: initial_rms_g,
                final_grad_rms: rms_g,
                final_grad_max: max_g,
                final_scf: initial_scf,
            },
            true,
        );
    }

    if rms_g < options.grad_rms_tol && max_g < options.grad_max_tol {
        return (
            OptimizationResult {
                converged: true,
                cycles: 0,
                initial_energy_ev: initial_energy,
                final_energy_ev: current_energy,
                initial_grad_rms: initial_rms_g,
                final_grad_rms: rms_g,
                final_grad_max: max_g,
                final_scf: initial_scf,
            },
            false,
        );
    }

    let mut current_grad = vec![0.0f64; ncoords];
    for i in 0..natoms {
        current_grad[3 * i] = gradients_3d[i][0];
        current_grad[3 * i + 1] = gradients_3d[i][1];
        current_grad[3 * i + 2] = gradients_3d[i][2];
    }

    // L-BFGS history queues
    let cap = options.history_capacity;
    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(cap);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(cap);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(cap);

    let mut cycles_done = 0;
    let mut converged = false;
    let mut last_scf = initial_scf;

    // Pre-allocated scratch buffers for zero-malloc L-BFGS steps
    let mut q = vec![0.0f64; ncoords];
    let mut r = vec![0.0f64; ncoords];
    let mut p = vec![0.0f64; ncoords];
    let mut step = vec![0.0f64; ncoords];
    let mut trial_coords = vec![0.0f64; ncoords];
    let mut new_grad = vec![0.0f64; ncoords];
    let mut alphas = vec![0.0f64; cap];

    for cycle in 1..=options.max_cycles {
        cycles_done = cycle;

        // 2. Compute search direction p_k via L-BFGS two-loop recursion
        q.copy_from_slice(&current_grad);
        let k = s_hist.len();

        for i in (0..k).rev() {
            let alpha = rho_hist[i] * dot(&s_hist[i], &q);
            alphas[i] = alpha;
            for j in 0..ncoords {
                q[j] -= alpha * y_hist[i][j];
            }
        }

        // Initial Hessian scale factor gamma = (s_{k-1}^T y_{k-1}) / (y_{k-1}^T y_{k-1})
        let gamma = if k > 0 {
            let s_last = &s_hist[k - 1];
            let y_last = &y_hist[k - 1];
            let sy = dot(s_last, y_last);
            let yy = dot(y_last, y_last);
            if yy.abs() > 1e-12 { sy / yy } else { 1.0 }
        } else {
            1.0
        };

        // r = gamma * q
        for j in 0..ncoords {
            r[j] = gamma * q[j];
        }

        for i in 0..k {
            let beta = rho_hist[i] * dot(&y_hist[i], &r);
            for j in 0..ncoords {
                r[j] += s_hist[i][j] * (alphas[i] - beta);
            }
        }

        // Search direction p = -r
        for j in 0..ncoords {
            p[j] = -r[j];
        }

        // 3. Step size clamping: ensure max atom displacement <= max_step_size
        let mut max_atom_step = 0.0f64;
        for i in 0..natoms {
            let dx = p[3 * i];
            let dy = p[3 * i + 1];
            let dz = p[3 * i + 2];
            let atom_disp = (dx * dx + dy * dy + dz * dz).sqrt();
            if atom_disp > max_atom_step {
                max_atom_step = atom_disp;
            }
        }

        let scale = if max_atom_step > options.max_step_size {
            options.max_step_size / max_atom_step
        } else {
            1.0
        };

        // 4. Trial step
        for j in 0..ncoords {
            step[j] = p[j] * scale;
        }
        if let Some(ref m) = options.opt_mask {
            for j in 0..ncoords {
                if !m[j] {
                    step[j] = 0.0;
                }
            }
        }

        for j in 0..ncoords {
            trial_coords[j] = current_coords[j] + step[j];
        }

        // Update batch geometry
        for i in 0..natoms {
            batch.x[i] = trial_coords[3 * i];
            batch.y[i] = trial_coords[3 * i + 1];
            batch.z[i] = trial_coords[3 * i + 2];
        }

        // 5. Evaluate SCF + gradients at trial point with warm-started density
        scf_ws.reset_for_new_geometry(true);
        let (scf_res, new_energy, pt_aborted) = evaluate_rhf_lbfgs_point(
            batch,
            model,
            scf_ws,
            grad_ws,
            options,
            true,
            &mut gradients_3d,
            callback.as_deref_mut(),
        );
        last_scf = scf_res;
        if pt_aborted {
            aborted = true;
            current_coords.copy_from_slice(&trial_coords);
            current_energy = new_energy;
            break;
        }

        let (new_rms_g, new_max_g) =
            compute_effective_gradient_norms(&gradients_3d, options.opt_mask.as_deref());

        for i in 0..natoms {
            new_grad[3 * i] = gradients_3d[i][0];
            new_grad[3 * i + 1] = gradients_3d[i][1];
            new_grad[3 * i + 2] = gradients_3d[i][2];
        }

        let delta_e = (new_energy - current_energy).abs();

        if let Some(cb) = callback.as_deref_mut()
            && cb(IterationProgress {
                iteration: cycle,
                total_energy_ev: new_energy,
                delta_e_ev: delta_e,
                residual: new_rms_g,
                elapsed_ms: t_start.elapsed().as_secs_f64() * 1000.0,
            }) == IterationControl::Abort
        {
            aborted = true;
            current_coords.copy_from_slice(&trial_coords);
            current_energy = new_energy;
            rms_g = new_rms_g;
            max_g = new_max_g;
            break;
        }

        // 6. Check convergence
        if (new_rms_g < options.grad_rms_tol && new_max_g < options.grad_max_tol)
            || (delta_e < options.energy_tol_ev && new_rms_g < options.grad_rms_tol * 2.0)
        {
            converged = true;
            current_energy = new_energy;
            rms_g = new_rms_g;
            max_g = new_max_g;
            break;
        }

        // 7. Update L-BFGS history: s_k = trial_coords - current_coords, y_k = new_grad - current_grad
        let mut s_k = vec![0.0f64; ncoords];
        let mut y_k = vec![0.0f64; ncoords];
        for j in 0..ncoords {
            s_k[j] = step[j];
            y_k[j] = new_grad[j] - current_grad[j];
        }

        let sy = dot(&s_k, &y_k);
        if sy > 1e-12 {
            if s_hist.len() == cap {
                s_hist.remove(0);
                y_hist.remove(0);
                rho_hist.remove(0);
            }
            s_hist.push(s_k);
            y_hist.push(y_k);
            rho_hist.push(1.0 / sy);
        }

        current_coords.copy_from_slice(&trial_coords);
        current_grad.copy_from_slice(&new_grad);
        current_energy = new_energy;
        rms_g = new_rms_g;
        max_g = new_max_g;
    }

    (
        OptimizationResult {
            converged,
            cycles: cycles_done,
            initial_energy_ev: initial_energy,
            final_energy_ev: current_energy,
            initial_grad_rms: initial_rms_g,
            final_grad_rms: rms_g,
            final_grad_max: max_g,
            final_scf: last_scf,
        },
        aborted,
    )
}

/// Result of open-shell UHF molecular geometry optimization.
#[derive(Debug, Clone, PartialEq)]
pub struct OptimizationUhfResult {
    pub converged: bool,
    pub cycles: usize,
    pub initial_energy_ev: f64,
    pub final_energy_ev: f64,
    pub initial_grad_rms: f64,
    pub final_grad_rms: f64,
    pub final_grad_max: f64,
    pub final_uhf: crate::scf::uhf_loop::UhfResult,
}

/// Run L-BFGS molecular geometry relaxation for open-shell UHF wavefunctions.
///
/// Modifies `batch.x`, `batch.y`, `batch.z` in-place until forces drop below threshold.
pub fn optimize_geometry_lbfgs_uhf(
    batch: &mut MolecularBatch,
    model: &dyn ParameterModel,
    uhf_ws: &mut crate::scf::uhf_loop::UhfWorkspace,
    grad_ws: &mut GradientWorkspace,
    uhf_opts: &crate::scf::uhf_loop::UhfOptions,
    opt_opts: &OptimizationOptions,
) -> OptimizationUhfResult {
    optimize_geometry_lbfgs_uhf_with_callback::<fn(IterationProgress) -> IterationControl>(
        batch, model, uhf_ws, grad_ws, uhf_opts, opt_opts, None,
    )
    .0
}

/// Run L-BFGS open-shell UHF geometry relaxation with an optional per-cycle progress/abort callback.
///
/// Returns `(OptimizationUhfResult, aborted)`.
pub fn optimize_geometry_lbfgs_uhf_with_callback<F>(
    batch: &mut MolecularBatch,
    model: &dyn ParameterModel,
    uhf_ws: &mut crate::scf::uhf_loop::UhfWorkspace,
    grad_ws: &mut GradientWorkspace,
    uhf_opts: &crate::scf::uhf_loop::UhfOptions,
    opt_opts: &OptimizationOptions,
    mut callback: Option<&mut F>,
) -> (OptimizationUhfResult, bool)
where
    F: FnMut(IterationProgress) -> IterationControl,
{
    let natoms = batch.natoms;
    let ncoords = natoms * 3;
    let t_start = std::time::Instant::now();

    let mut current_coords = vec![0.0f64; ncoords];
    for i in 0..natoms {
        current_coords[3 * i] = batch.x[i];
        current_coords[3 * i + 1] = batch.y[i];
        current_coords[3 * i + 2] = batch.z[i];
    }

    // 1. Initial UHF evaluation
    let (initial_uhf, mut aborted) = crate::scf::uhf_loop::run_uhf_scf_with_options_and_callback(
        batch,
        model,
        uhf_ws,
        uhf_opts,
        opt_opts.external_charges.as_deref(),
        callback.as_deref_mut(),
    );
    let mut gradients_3d = vec![[0.0f64; 3]; natoms];
    compute_cartesian_gradients_uhf_with_environment(
        batch,
        model,
        &uhf_ws.density_a,
        &uhf_ws.density_b,
        grad_ws,
        &mut gradients_3d,
        opt_opts.use_nddo,
        opt_opts.external_charges.as_deref(),
    );
    let non_cov_ev = apply_noncovalent_energy_and_gradients(
        batch,
        opt_opts.dispersion,
        opt_opts.h_bonds,
        opt_opts.hh_repulsion,
        &mut gradients_3d,
    ) + apply_model_valence_corrections_and_gradients(
        batch,
        model.name(),
        Some(&mut gradients_3d),
    );
    let mut current_energy = initial_uhf.total_energy_ev + non_cov_ev;
    let initial_energy = current_energy;

    // Apply optimization mask: zero out gradients on frozen degrees of freedom
    if let Some(ref m) = opt_opts.opt_mask {
        for a in 0..natoms {
            for c in 0..3 {
                if !m[3 * a + c] {
                    gradients_3d[a][c] = 0.0;
                }
            }
        }
    }

    let (mut rms_g, mut max_g) =
        compute_effective_gradient_norms(&gradients_3d, opt_opts.opt_mask.as_deref());
    let initial_rms_g = rms_g;

    if aborted {
        return (
            OptimizationUhfResult {
                converged: false,
                cycles: 0,
                initial_energy_ev: initial_energy,
                final_energy_ev: current_energy,
                initial_grad_rms: initial_rms_g,
                final_grad_rms: rms_g,
                final_grad_max: max_g,
                final_uhf: initial_uhf,
            },
            true,
        );
    }

    if rms_g < opt_opts.grad_rms_tol && max_g < opt_opts.grad_max_tol {
        return (
            OptimizationUhfResult {
                converged: true,
                cycles: 0,
                initial_energy_ev: initial_energy,
                final_energy_ev: current_energy,
                initial_grad_rms: initial_rms_g,
                final_grad_rms: rms_g,
                final_grad_max: max_g,
                final_uhf: initial_uhf,
            },
            false,
        );
    }

    let mut current_grad = vec![0.0f64; ncoords];
    for i in 0..natoms {
        current_grad[3 * i] = gradients_3d[i][0];
        current_grad[3 * i + 1] = gradients_3d[i][1];
        current_grad[3 * i + 2] = gradients_3d[i][2];
    }

    // L-BFGS history queues
    let cap = opt_opts.history_capacity;
    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(cap);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(cap);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(cap);

    let mut cycles_done = 0;
    let mut converged = false;
    let mut last_uhf = initial_uhf;

    for cycle in 1..=opt_opts.max_cycles {
        cycles_done = cycle;

        // 2. Compute search direction p_k via L-BFGS two-loop recursion
        let mut q = current_grad.clone();
        let k = s_hist.len();
        let mut alphas = vec![0.0f64; k];

        for i in (0..k).rev() {
            let alpha = rho_hist[i] * dot(&s_hist[i], &q);
            alphas[i] = alpha;
            for j in 0..ncoords {
                q[j] -= alpha * y_hist[i][j];
            }
        }

        // Initial Hessian scale factor gamma
        let gamma = if k > 0 {
            let s_last = &s_hist[k - 1];
            let y_last = &y_hist[k - 1];
            let sy = dot(s_last, y_last);
            let yy = dot(y_last, y_last);
            if yy.abs() > 1e-12 { sy / yy } else { 1.0 }
        } else {
            1.0
        };

        let mut r = vec![0.0f64; ncoords];
        for j in 0..ncoords {
            r[j] = gamma * q[j];
        }

        for i in 0..k {
            let beta = rho_hist[i] * dot(&y_hist[i], &r);
            for j in 0..ncoords {
                r[j] += s_hist[i][j] * (alphas[i] - beta);
            }
        }

        let mut p = vec![0.0f64; ncoords];
        for j in 0..ncoords {
            p[j] = -r[j];
        }

        // 3. Step size clamping: ensure max atom displacement <= max_step_size
        let mut max_atom_step = 0.0f64;
        for i in 0..natoms {
            let dx = p[3 * i];
            let dy = p[3 * i + 1];
            let dz = p[3 * i + 2];
            let atom_disp = (dx * dx + dy * dy + dz * dz).sqrt();
            if atom_disp > max_atom_step {
                max_atom_step = atom_disp;
            }
        }

        let scale = if max_atom_step > opt_opts.max_step_size {
            opt_opts.max_step_size / max_atom_step
        } else {
            1.0
        };

        // 4. Trial step
        let mut step = vec![0.0f64; ncoords];
        for j in 0..ncoords {
            step[j] = p[j] * scale;
        }
        if let Some(ref m) = opt_opts.opt_mask {
            for j in 0..ncoords {
                if !m[j] {
                    step[j] = 0.0;
                }
            }
        }

        let mut trial_coords = vec![0.0f64; ncoords];
        for j in 0..ncoords {
            trial_coords[j] = current_coords[j] + step[j];
        }

        // Update batch geometry
        for i in 0..natoms {
            batch.x[i] = trial_coords[3 * i];
            batch.y[i] = trial_coords[3 * i + 1];
            batch.z[i] = trial_coords[3 * i + 2];
        }

        // 5. Evaluate UHF at trial point with warm-started spin densities
        let warm_uhf_opts = crate::scf::uhf_loop::UhfOptions {
            reuse_density: true,
            ..*uhf_opts
        };
        let (uhf_res, pt_aborted) = crate::scf::uhf_loop::run_uhf_scf_with_options_and_callback(
            batch,
            model,
            uhf_ws,
            &warm_uhf_opts,
            opt_opts.external_charges.as_deref(),
            callback.as_deref_mut(),
        );
        last_uhf = uhf_res;
        if pt_aborted {
            aborted = true;
            current_energy = last_uhf.total_energy_ev;
            break;
        }

        compute_cartesian_gradients_uhf_with_environment(
            batch,
            model,
            &uhf_ws.density_a,
            &uhf_ws.density_b,
            grad_ws,
            &mut gradients_3d,
            opt_opts.use_nddo,
            opt_opts.external_charges.as_deref(),
        );
        let non_cov_ev = apply_noncovalent_energy_and_gradients(
            batch,
            opt_opts.dispersion,
            opt_opts.h_bonds,
            opt_opts.hh_repulsion,
            &mut gradients_3d,
        ) + apply_model_valence_corrections_and_gradients(
            batch,
            model.name(),
            Some(&mut gradients_3d),
        );
        let new_energy = last_uhf.total_energy_ev + non_cov_ev;

        // Apply optimization mask to trial gradients
        if let Some(ref m) = opt_opts.opt_mask {
            for a in 0..natoms {
                for c in 0..3 {
                    if !m[3 * a + c] {
                        gradients_3d[a][c] = 0.0;
                    }
                }
            }
        }

        let (new_rms_g, new_max_g) =
            compute_effective_gradient_norms(&gradients_3d, opt_opts.opt_mask.as_deref());

        let mut new_grad = vec![0.0f64; ncoords];
        for i in 0..natoms {
            new_grad[3 * i] = gradients_3d[i][0];
            new_grad[3 * i + 1] = gradients_3d[i][1];
            new_grad[3 * i + 2] = gradients_3d[i][2];
        }

        let delta_e = (new_energy - current_energy).abs();

        if let Some(cb) = callback.as_deref_mut()
            && cb(IterationProgress {
                iteration: cycle,
                total_energy_ev: new_energy,
                delta_e_ev: delta_e,
                residual: new_rms_g,
                elapsed_ms: t_start.elapsed().as_secs_f64() * 1000.0,
            }) == IterationControl::Abort
        {
            aborted = true;
            current_energy = new_energy;
            rms_g = new_rms_g;
            max_g = new_max_g;
            break;
        }

        // 6. Check convergence
        if (new_rms_g < opt_opts.grad_rms_tol && new_max_g < opt_opts.grad_max_tol)
            || (delta_e < opt_opts.energy_tol_ev && new_rms_g < opt_opts.grad_rms_tol * 2.0)
        {
            converged = true;
            current_energy = new_energy;
            rms_g = new_rms_g;
            max_g = new_max_g;
            break;
        }

        // 7. Update L-BFGS history
        let mut s_k = vec![0.0f64; ncoords];
        let mut y_k = vec![0.0f64; ncoords];
        for j in 0..ncoords {
            s_k[j] = step[j];
            y_k[j] = new_grad[j] - current_grad[j];
        }

        let sy = dot(&s_k, &y_k);
        if sy > 1e-12 {
            if s_hist.len() == cap {
                s_hist.remove(0);
                y_hist.remove(0);
                rho_hist.remove(0);
            }
            s_hist.push(s_k);
            y_hist.push(y_k);
            rho_hist.push(1.0 / sy);
        }

        current_coords = trial_coords;
        current_grad = new_grad;
        current_energy = new_energy;
        rms_g = new_rms_g;
        max_g = new_max_g;
    }

    (
        OptimizationUhfResult {
            converged,
            cycles: cycles_done,
            initial_energy_ev: initial_energy,
            final_energy_ev: current_energy,
            initial_grad_rms: initial_rms_g,
            final_grad_rms: rms_g,
            final_grad_max: max_g,
            final_uhf: last_uhf,
        },
        aborted,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parameters::am1::Am1Model;
    use crate::solvation::CosmoParams;

    #[test]
    fn test_lbfgs_cosmo_water_optimization() {
        let z = vec![8, 1, 1];
        // Start slightly distorted from minimum
        let coords = vec![[0.0, 0.0, 0.0], [0.0, 0.85, 0.50], [0.0, -0.85, 0.50]];
        let mut batch = MolecularBatch::new(z, &coords);
        let model = Am1Model;
        let mut scf_ws = ScfWorkspace::allocate(batch.norbs);
        let mut grad_ws = GradientWorkspace::allocate(batch.norbs);

        let options = OptimizationOptions {
            max_cycles: 20,
            grad_rms_tol: 2.0,
            grad_max_tol: 3.0,
            energy_tol_ev: 1e-4,
            max_step_size: 0.1,
            history_capacity: 5,
            use_nddo: false,
            opt_mask: None,
            cosmo: Some(CosmoParams {
                epsilon: 78.4,
                rsolv: 1.30005,
            }),
            ..Default::default()
        };

        let res = optimize_geometry_lbfgs(&mut batch, &model, &mut scf_ws, &mut grad_ws, &options);
        println!(
            "[L-BFGS COSMO] cycles = {}, init E = {:.6} eV, final E = {:.6} eV, init RMS g = {:.3}, final RMS g = {:.3}",
            res.cycles,
            res.initial_energy_ev,
            res.final_energy_ev,
            res.initial_grad_rms,
            res.final_grad_rms
        );
        assert!(res.cycles > 0);
        assert!(res.final_grad_rms <= res.initial_grad_rms + 1e-2);
    }

    #[test]
    fn test_lbfgs_uhf_methyl_radical_optimization() {
        let z = vec![6, 1, 1, 1];
        // Pyramidal distorted initial geometry for methyl radical
        let coords = vec![
            [0.0, 0.0, 0.0],
            [1.08, 0.0, 0.3],
            [-0.54, 0.935, 0.3],
            [-0.54, -0.935, 0.3],
        ];
        let mut batch = MolecularBatch::new(z, &coords);
        let model = Am1Model;
        let mut uhf_ws = crate::scf::uhf_loop::UhfWorkspace::new(batch.norbs);
        let mut grad_ws = GradientWorkspace::allocate(batch.norbs);

        let uhf_opts = crate::scf::uhf_loop::UhfOptions {
            multiplicity: 2,
            charge: 0,
            max_iter: 60,
            energy_tol_ev: 1e-7,
            density_tol: 1e-6,
            damping: 0.5,
            use_nddo: false,
            cosmo: None,
            reuse_density: false,
        };

        let opt_opts = OptimizationOptions {
            max_cycles: 25,
            grad_rms_tol: 1.0,
            grad_max_tol: 2.0,
            energy_tol_ev: 1e-5,
            max_step_size: 0.1,
            history_capacity: 5,
            use_nddo: false,
            opt_mask: None,
            cosmo: None,
            ..Default::default()
        };

        let res = optimize_geometry_lbfgs_uhf(
            &mut batch,
            &model,
            &mut uhf_ws,
            &mut grad_ws,
            &uhf_opts,
            &opt_opts,
        );

        println!(
            "[L-BFGS UHF] Methyl radical: cycles = {}, init E = {:.6} eV, final E = {:.6} eV, final RMS g = {:.3}",
            res.cycles, res.initial_energy_ev, res.final_energy_ev, res.final_grad_rms
        );
        assert!(
            res.converged,
            "UHF geometry optimization of methyl radical must converge"
        );
        assert!(res.final_energy_ev < res.initial_energy_ev);
        // Planar methyl radical: carbon z coordinate close to hydrogen average z
        let avg_hz = (batch.z[1] + batch.z[2] + batch.z[3]) / 3.0;
        let out_of_plane = (batch.z[0] - avg_hz).abs();
        assert!(
            out_of_plane < 0.05,
            "Methyl radical must optimize to planar geometry in AM1, out-of-plane={:.4} A",
            out_of_plane
        );
    }

    #[test]
    fn test_lbfgs_warm_start_and_workspace_geometry_reset() {
        use crate::parameters::pm6::Pm6Model;

        let z = vec![8, 1, 1];
        let coords = vec![[0.0, 0.0, 0.0], [0.0, 0.85, 0.55], [0.0, -0.85, 0.55]];
        let model = Pm6Model;
        let mut batch = MolecularBatch::new_for_model(z, &coords, &model);
        let mut scf_ws = ScfWorkspace::allocate(batch.norbs);
        let mut grad_ws = GradientWorkspace::allocate(batch.norbs);

        scf_ws.gamma = Some(crate::types::AlignedMatrix::zeroed(
            batch.natoms,
            batch.natoms,
        ));
        scf_ws.density.set(0, 0, 1.5);
        scf_ws.reset_for_new_geometry(true);
        assert!(scf_ws.gamma.is_none());
        assert!(scf_ws.diatomic_pairs.is_empty());
        assert!((scf_ws.density.get(0, 0) - 1.5).abs() < 1e-12);

        scf_ws.reset_for_new_geometry(false);
        assert!((scf_ws.density.get(0, 0) - 0.0).abs() < 1e-12);

        let options = OptimizationOptions {
            max_cycles: 30,
            grad_rms_tol: 0.5,
            grad_max_tol: 1.0,
            use_nddo: true,
            ..Default::default()
        };
        let res = optimize_geometry_lbfgs(&mut batch, &model, &mut scf_ws, &mut grad_ws, &options);
        assert!(res.converged);
        assert!(res.final_energy_ev <= res.initial_energy_ev);
        assert!(res.final_grad_rms < 0.5);
    }

    #[test]
    fn test_lbfgs_charged_ammonium_ion_optimization() {
        use crate::parameters::pm6::Pm6Model;

        // Slightly stretched tetrahedral NH4+ (8 valence electrons, closed-shell RHF with charge = +1)
        let d = 0.72;
        let z = vec![7, 1, 1, 1, 1];
        let coords = vec![
            [0.0, 0.0, 0.0],
            [d, d, d],
            [d, -d, -d],
            [-d, d, -d],
            [-d, -d, d],
        ];
        let model = Pm6Model;
        let mut batch = MolecularBatch::new_for_model(z, &coords, &model);
        let mut scf_ws = ScfWorkspace::allocate(batch.norbs);
        let mut grad_ws = GradientWorkspace::allocate(batch.norbs);

        let options = OptimizationOptions {
            max_cycles: 40,
            grad_rms_tol: 0.5,
            grad_max_tol: 1.0,
            use_nddo: true,
            charge: 1,
            ..Default::default()
        };
        let res = optimize_geometry_lbfgs(&mut batch, &model, &mut scf_ws, &mut grad_ws, &options);
        assert!(res.converged, "NH4+ L-BFGS optimization must converge");
        assert!(
            res.final_energy_ev < res.initial_energy_ev,
            "Stretched NH4+ energy must decrease during relaxation"
        );
        // Equilibrium N-H bond length in NH4+ is ~1.02-1.05 A
        let r_nh = batch.distance(0, 1);
        assert!(
            (0.95..=1.12).contains(&r_nh),
            "Unexpected relaxed NH4+ N-H bond length: {:.4} A",
            r_nh
        );
    }
}
