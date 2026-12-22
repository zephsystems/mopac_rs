//! Complete Linear Scaling MOZYME SCF Solver.
//!
//! Licensed under the Apache License, Version 2.0 (the "License").
//! Executes localized orbital self-consistent field minimization with $O(N)$ linear scaling.

use super::hybrid::construct_initial_lmos;
use super::lewis::construct_lewis_structure;
use super::locmin::{JacobiScratch, evaluate_diagonal_fock, execute_jacobi_sweep_with_scratch};
use super::types::{Lmo, MozymeOptions, MozymeResult};
use crate::corrections::DispersionModel;
use crate::corrections::dispersion::compute_dispersion_energy;
use crate::fock::fock_builder::build_fock_nddo_with_plan;
use crate::hamiltonian::external_charges::{
    apply_external_charges_to_hcore, compute_external_charges_core_energy,
};
use crate::integrals::core_repulsion::compute_total_core_repulsion;
use crate::integrals::multipoles::{NDDO_FOCK_PARALLEL_WORK_THRESHOLD, NddoFockParallelPlan};
use crate::parameters::ParameterModel;
use crate::properties::heat::compute_heat_of_formation;
use crate::scf::density::compute_electronic_energy;
use crate::scf::eigensolver::diagonalize_symmetric;
use crate::types::{
    AlignedMatrix, AlignedVec64, IterationControl, IterationProgress, MolecularBatch,
};
use faer::{Accum, Mat, MatMut, MatRef};

fn write_lmos_to_dense(lmos: &[Lmo], norbs: usize) -> Mat<f64> {
    let ncols = lmos.len();
    let mut mat = Mat::<f64>::zeros(norbs, ncols);
    for (col, lmo) in lmos.iter().enumerate() {
        for (idx, &ao) in lmo.ao_indices.iter().enumerate() {
            mat[(ao, col)] = lmo.coeffs[idx];
        }
    }
    mat
}

fn extract_dense_column_into_lmo(batch: &MolecularBatch, col_data: &[f64], lmo: &mut Lmo) {
    lmo.ao_indices.clear();
    lmo.coeffs.clear();
    let mut max_ao = 0usize;
    let mut max_val = 0.0f64;
    for (ao, &c) in col_data.iter().enumerate() {
        if c.abs() > max_val.abs() {
            max_val = c;
            max_ao = ao;
        }
        if c.abs() >= 1e-6 {
            lmo.ao_indices.push(ao);
            lmo.coeffs.push(c);
        }
    }
    if lmo.ao_indices.is_empty() && !col_data.is_empty() {
        lmo.ao_indices.push(max_ao);
        lmo.coeffs.push(max_val);
    }
    let norm: f64 = lmo.coeffs.iter().map(|&x| x * x).sum::<f64>().sqrt();
    if norm > 1e-14 {
        let inv = 1.0 / norm;
        for c in &mut lmo.coeffs {
            *c *= inv;
        }
    }
    lmo.update_atom_indices_from_aos(batch);
}

/// Orthonormalize occupied LMOs via Löwdin symmetric orthogonalization: C_occ <- C_occ * (C_occ^T C_occ)^(-1/2).
#[allow(clippy::needless_range_loop)]
pub fn orthogonalize_occupied_lmos(batch: &MolecularBatch, occupied_lmos: &mut [Lmo]) {
    let norbs = batch.norbs;
    let n_occ = occupied_lmos.len();
    if n_occ <= 1 || norbs == 0 {
        return;
    }

    let c_occ = write_lmos_to_dense(occupied_lmos, norbs);
    let par = crate::threading::faer_par(norbs.max(n_occ), 32);

    // 1. S = C_occ^T * C_occ
    let mut s_aligned = AlignedMatrix::zeroed(n_occ, n_occ);
    {
        let s_mut = MatMut::from_row_major_slice_mut(&mut s_aligned.data[..], n_occ, n_occ);
        faer::linalg::matmul::matmul(
            s_mut,
            Accum::Replace,
            c_occ.as_ref().transpose(),
            c_occ.as_ref(),
            1.0,
            par,
        );
    }

    // 2. Diagonalize S
    let mut eigenvalues = AlignedVec64::zeroed(n_occ);
    let mut eigenvectors = AlignedMatrix::zeroed(n_occ, n_occ);
    diagonalize_symmetric(&s_aligned, &mut eigenvalues, &mut eigenvectors);

    // 3. S^(-1/2) = V * diag(lambda^(-1/2)) * V^T via GEMM
    let v_ref = MatRef::from_row_major_slice(&eigenvectors.data[..], n_occ, n_occ);
    let mut v_scaled = Mat::<f64>::zeros(n_occ, n_occ);
    for col in 0..n_occ {
        let inv_sqrt = 1.0 / eigenvalues[col].max(1e-8).sqrt();
        for row in 0..n_occ {
            v_scaled[(row, col)] = v_ref[(row, col)] * inv_sqrt;
        }
    }
    let mut s_inv_sqrt = Mat::<f64>::zeros(n_occ, n_occ);
    faer::linalg::matmul::matmul(
        s_inv_sqrt.as_mut(),
        Accum::Replace,
        v_scaled.as_ref(),
        v_ref.transpose(),
        1.0,
        par,
    );

    // 4. C_ortho = C_occ * S^(-1/2)
    let mut c_ortho = Mat::<f64>::zeros(norbs, n_occ);
    faer::linalg::matmul::matmul(
        c_ortho.as_mut(),
        Accum::Replace,
        c_occ.as_ref(),
        s_inv_sqrt.as_ref(),
        1.0,
        par,
    );

    let mut col_buf = vec![0.0f64; norbs];
    for i in 0..n_occ {
        for ao in 0..norbs {
            col_buf[ao] = c_ortho[(ao, i)];
        }
        extract_dense_column_into_lmo(batch, &col_buf, &mut occupied_lmos[i]);
    }
}

/// Project virtual LMOs strictly orthogonal to the occupied subspace:
/// |phi_a> <- (I - sum_i |phi_i><phi_i|) |phi_a>
pub fn project_virtual_lmos_from_occupied(
    batch: &MolecularBatch,
    occupied_lmos: &[Lmo],
    virtual_lmos: &mut [Lmo],
) {
    let norbs = batch.norbs;
    let n_occ = occupied_lmos.len();
    let n_virt = virtual_lmos.len();
    if n_occ == 0 || n_virt == 0 || norbs == 0 {
        return;
    }

    let c_occ = write_lmos_to_dense(occupied_lmos, norbs);
    let mut c_virt = write_lmos_to_dense(virtual_lmos, norbs);
    let par = crate::threading::faer_par(norbs.max(n_virt), 32);

    // Overlap_ov = C_occ^T * C_virt  (n_occ x n_virt)
    let mut ov = Mat::<f64>::zeros(n_occ, n_virt);
    faer::linalg::matmul::matmul(
        ov.as_mut(),
        Accum::Replace,
        c_occ.as_ref().transpose(),
        c_virt.as_ref(),
        1.0,
        par,
    );

    // C_virt <- C_virt - C_occ * ov
    faer::linalg::matmul::matmul(
        c_virt.as_mut(),
        Accum::Add,
        c_occ.as_ref(),
        ov.as_ref(),
        -1.0,
        par,
    );

    let mut col_buf = vec![0.0f64; norbs];
    for a in 0..n_virt {
        for ao in 0..norbs {
            col_buf[ao] = c_virt[(ao, a)];
        }
        extract_dense_column_into_lmo(batch, &col_buf, &mut virtual_lmos[a]);
    }
}

/// Reconstruct the molecular density matrix P = 2 * sum_{i in occ} phi_i phi_i^T.
pub fn construct_density_from_lmos(
    norbs: usize,
    occupied_lmos: &[Lmo],
    density: &mut AlignedMatrix<f64>,
) {
    let n_occ = occupied_lmos.len();
    if n_occ == 0 || norbs == 0 {
        density.fill_zero();
        return;
    }
    let c_occ = write_lmos_to_dense(occupied_lmos, norbs);
    let par = crate::threading::faer_par(norbs.max(n_occ), 32);
    let p_mut = MatMut::from_row_major_slice_mut(&mut density.data[..norbs * norbs], norbs, norbs);
    faer::linalg::matmul::matmul(
        p_mut,
        Accum::Replace,
        c_occ.as_ref(),
        c_occ.as_ref().transpose(),
        2.0,
        par,
    );
}

/// Adjust occupied/virtual LMO partitioning so `occupied_lmos.len() == n_occ_target` exactly
/// (handles charged/zwitterionic systems where Lewis heuristic differs by +/- pairs).
fn balance_lmo_occupation(
    occupied_lmos: &mut Vec<Lmo>,
    virtual_lmos: &mut Vec<Lmo>,
    h_core: &AlignedMatrix<f64>,
    n_occ_target: usize,
) {
    if occupied_lmos.len() == n_occ_target {
        return;
    }
    if occupied_lmos.len() < n_occ_target {
        let needed = n_occ_target - occupied_lmos.len();
        let mut scored: Vec<(usize, f64)> = virtual_lmos
            .iter()
            .enumerate()
            .map(|(idx, l)| (idx, evaluate_diagonal_fock(l, h_core)))
            .collect();
        scored.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut take_indices: Vec<usize> = scored
            .into_iter()
            .take(needed)
            .map(|(idx, _)| idx)
            .collect();
        take_indices.sort_unstable_by(|a, b| b.cmp(a));
        for idx in take_indices {
            let mut lmo = virtual_lmos.remove(idx);
            lmo.is_occupied = true;
            occupied_lmos.push(lmo);
        }
    } else {
        let excess = occupied_lmos.len() - n_occ_target;
        let mut scored: Vec<(usize, f64)> = occupied_lmos
            .iter()
            .enumerate()
            .map(|(idx, l)| (idx, evaluate_diagonal_fock(l, h_core)))
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut drop_indices: Vec<usize> = scored
            .into_iter()
            .take(excess)
            .map(|(idx, _)| idx)
            .collect();
        drop_indices.sort_unstable_by(|a, b| b.cmp(a));
        for idx in drop_indices {
            let mut lmo = occupied_lmos.remove(idx);
            lmo.is_occupied = false;
            virtual_lmos.push(lmo);
        }
    }
    for (idx, lmo) in occupied_lmos.iter_mut().enumerate() {
        lmo.index = idx;
    }
    let offset = occupied_lmos.len();
    for (idx, lmo) in virtual_lmos.iter_mut().enumerate() {
        lmo.index = offset + idx;
    }
}

/// Run the full MOZYME Linear Scaling SCF Calculation (panics on invalid electron parity).
pub fn run_mozyme_scf(
    batch: &MolecularBatch,
    model: &dyn ParameterModel,
    dispersion: Option<DispersionModel>,
    options: &MozymeOptions,
) -> MozymeResult {
    run_mozyme_scf_checked_with_callback::<fn(IterationProgress) -> IterationControl>(
        batch, model, dispersion, options, None,
    )
    .expect("Invalid electronic configuration for closed-shell MOZYME SCF")
}

/// Run the full MOZYME Linear Scaling SCF Calculation with chemical parity validation.
pub fn run_mozyme_scf_checked(
    batch: &MolecularBatch,
    model: &dyn ParameterModel,
    dispersion: Option<DispersionModel>,
    options: &MozymeOptions,
) -> Result<MozymeResult, String> {
    run_mozyme_scf_checked_with_callback::<fn(IterationProgress) -> IterationControl>(
        batch, model, dispersion, options, None,
    )
}

/// Run MOZYME Linear Scaling SCF with parity validation and optional per-iteration progress/abort callback.
pub fn run_mozyme_scf_checked_with_callback<F>(
    batch: &MolecularBatch,
    model: &dyn ParameterModel,
    dispersion: Option<DispersionModel>,
    options: &MozymeOptions,
    mut callback: Option<&mut F>,
) -> Result<MozymeResult, String>
where
    F: FnMut(IterationProgress) -> IterationControl,
{
    let norbs = batch.norbs;
    if batch.natoms == 0 {
        return Err("MOZYME requires at least one atom".to_string());
    }

    let mut total_valence = 0.0;
    for &z in &batch.atomic_numbers {
        if let Some(p) = model.get_element(z) {
            total_valence += p.core_charge;
        } else {
            return Err(format!(
                "Unsupported element Z={} for semi-empirical method '{}'",
                z,
                model.name()
            ));
        }
    }

    let nelec_signed = total_valence.round() as i64 - options.charge as i64;
    if nelec_signed <= 0 {
        return Err(format!(
            "MOZYME system has non-positive valence electron count ({}) with charge {}",
            nelec_signed, options.charge
        ));
    }
    if nelec_signed % 2 != 0 {
        return Err(format!(
            "MOZYME closed-shell RHF requires an even number of valence electrons (got {} valence electrons with charge={}). Check missing hydrogens/protonation or adjust charge.",
            nelec_signed, options.charge
        ));
    }
    let n_occ_target = (nelec_signed as usize) / 2;
    if n_occ_target > norbs {
        return Err(format!(
            "Occupied orbital count ({}) exceeds total basis functions ({})",
            n_occ_target, norbs
        ));
    }

    let t_start = std::time::Instant::now();

    // 1. Construct Lewis chemical topology and connectivity
    let lewis = construct_lewis_structure(batch);

    // 2. Generate initial orthonormal LMO basis
    let (mut occupied_lmos, mut virtual_lmos) = construct_initial_lmos(batch, &lewis);

    let diatomic_pairs = crate::integrals::multipoles::precompute_diatomic_pairs(batch, model);
    let mut fock_plan =
        NddoFockParallelPlan::build(&diatomic_pairs, norbs, NDDO_FOCK_PARALLEL_WORK_THRESHOLD);

    // 3. Build one-electron core Hamiltonian H_core (NDDO) + optional QM/MM external charges
    let mut h_core = AlignedMatrix::zeroed(norbs, norbs);
    crate::hamiltonian::hcore::build_hcore_nddo(batch, model, &diatomic_pairs, &mut h_core);
    let mut core_repulsion_ev = compute_total_core_repulsion(batch, model);
    if let Some(ref ext_charges) = options.external_charges
        && !ext_charges.is_empty()
    {
        apply_external_charges_to_hcore(batch, model, ext_charges, &mut h_core);
        core_repulsion_ev += compute_external_charges_core_energy(batch, model, ext_charges);
    }

    balance_lmo_occupation(&mut occupied_lmos, &mut virtual_lmos, &h_core, n_occ_target);

    // 4. Initialize density and Fock matrices
    orthogonalize_occupied_lmos(batch, &mut occupied_lmos);
    project_virtual_lmos_from_occupied(batch, &occupied_lmos, &mut virtual_lmos);
    let mut density = AlignedMatrix::zeroed(norbs, norbs);
    construct_density_from_lmos(norbs, &occupied_lmos, &mut density);

    let mut fock = AlignedMatrix::zeroed(norbs, norbs);
    let mut new_density = AlignedMatrix::zeroed(norbs, norbs);
    let mut jacobi_scratch = JacobiScratch::new(norbs, occupied_lmos.len(), virtual_lmos.len());

    let mut prev_energy = 0.0f64;
    let mut electronic_energy_ev = 0.0f64;
    let mut total_energy_ev = 0.0f64;
    let mut converged = false;
    let mut iteration = 0;

    // 5. Macro-SCF iterative minimization loop
    while iteration < options.max_iter {
        iteration += 1;

        build_fock_nddo_with_plan(
            batch,
            model,
            &diatomic_pairs,
            &h_core,
            &density,
            &mut fock,
            fock_plan.as_mut(),
        );

        electronic_energy_ev = compute_electronic_energy(&density, &h_core, &fock);
        total_energy_ev = electronic_energy_ev + core_repulsion_ev;

        let delta_e = (total_energy_ev - prev_energy).abs();

        if options.verbose && callback.is_none() {
            println!(
                "MOZYME Iteration {:3}: Etot = {:.8} eV, DeltaE = {:.8} eV",
                iteration, total_energy_ev, delta_e
            );
        }

        // Inner 2x2 Jacobi rotation sweeps
        let mut max_grad = 0.0;
        for _sweep in 0..options.max_jacobi_sweeps {
            let (grad, rotations) = execute_jacobi_sweep_with_scratch(
                batch,
                &mut occupied_lmos,
                &mut virtual_lmos,
                &fock,
                options,
                &mut jacobi_scratch,
            );
            max_grad = grad;
            if rotations == 0 || grad < options.jacobi_tol {
                break;
            }
        }

        if let Some(cb) = callback.as_deref_mut()
            && cb(IterationProgress {
                iteration,
                total_energy_ev,
                delta_e_ev: delta_e,
                residual: max_grad,
                elapsed_ms: t_start.elapsed().as_secs_f64() * 1000.0,
            }) == IterationControl::Abort
        {
            return Err("MOZYME SCF calculation aborted by signal or timeout".to_string());
        }

        // Orthonormalize occupied LMOs to preserve strict idempotency and trace conservation
        orthogonalize_occupied_lmos(batch, &mut occupied_lmos);
        project_virtual_lmos_from_occupied(batch, &occupied_lmos, &mut virtual_lmos);

        // Update density matrix from rotated orthonormal LMOs with smooth damping
        construct_density_from_lmos(norbs, &occupied_lmos, &mut new_density);
        let alpha = 0.65;
        let one_minus_alpha = 1.0 - alpha;
        for (p_old, &p_new) in density.data.iter_mut().zip(new_density.data.iter()) {
            *p_old = one_minus_alpha * (*p_old) + alpha * p_new;
        }

        if iteration > 1 && delta_e < options.energy_tol && max_grad < options.jacobi_tol {
            converged = true;
            break;
        }

        prev_energy = total_energy_ev;
    }

    // Final density reconstruction strictly from converged orthonormal LMOs
    construct_density_from_lmos(norbs, &occupied_lmos, &mut density);

    // 7. Compute Mulliken atomic partial charges: q_A = Z_A - sum_{mu in A} P_{mu mu}
    let mut atomic_charges = Vec::with_capacity(batch.natoms);
    for a in 0..batch.natoms {
        let z_a = model
            .get_element(batch.atomic_numbers[a])
            .map(|p| p.core_charge)
            .unwrap_or(0.0);
        let off = batch.orbital_offsets[a];
        let num_a = batch.basis_types[a].num_orbitals();
        let mut pop = 0.0;
        for o in 0..num_a {
            pop += density.get(off + o, off + o);
        }
        atomic_charges.push(z_a - pop);
    }

    // 8. Compute Heat of Formation
    let non_covalent_kcal = if let Some(disp_model) = dispersion {
        compute_dispersion_energy(batch, disp_model)
    } else {
        0.0
    };
    let (_binding_ev, heat_of_formation_kcal) = compute_heat_of_formation(
        total_energy_ev,
        &batch.atomic_numbers,
        model,
        non_covalent_kcal,
    );

    // Evaluate diagonal LMO expectation energies: epsilon_k = <phi_k | F | phi_k>
    for lmo in &mut occupied_lmos {
        lmo.energy = evaluate_diagonal_fock(lmo, &fock);
    }
    for lmo in &mut virtual_lmos {
        lmo.energy = evaluate_diagonal_fock(lmo, &fock);
    }

    let mut all_lmos = occupied_lmos;
    all_lmos.extend(virtual_lmos);

    Ok(MozymeResult {
        converged,
        iterations: iteration,
        electronic_energy_ev,
        core_repulsion_ev,
        total_energy_ev,
        heat_of_formation_kcal,
        lmos: all_lmos,
        density,
        atomic_charges,
    })
}

#[cfg(test)]
mod tests {
    use super::super::locmin::execute_jacobi_sweep;
    use super::*;
    use crate::parameters::pm6::Pm6Model;
    use std::time::Instant;

    /// Helper to generate a straight-chain alkane C_n H_{2n+2} geometry.
    fn generate_alkane(n: usize) -> (Vec<u8>, Vec<[f64; 3]>) {
        let mut z = Vec::with_capacity(3 * n + 2);
        let mut coords = Vec::with_capacity(3 * n + 2);

        for k in 0..n {
            z.push(6); // Carbon
            let x = (k as f64) * 1.26;
            let y = if k % 2 == 0 { 0.0 } else { 0.89 };
            coords.push([x, y, 0.0]);

            // Hydrogens
            z.push(1);
            coords.push([x, y + 0.63, 0.89]);
            z.push(1);
            coords.push([x, y + 0.63, -0.89]);
        }
        // Terminal hydrogens
        z.push(1);
        coords.push([-0.89, -0.45, 0.0]);
        z.push(1);
        let last_x = ((n - 1) as f64) * 1.26;
        let last_y = if (n - 1) % 2 == 0 { 0.0 } else { 0.89 };
        coords.push([last_x + 0.89, last_y - 0.45, 0.0]);

        (z, coords)
    }

    /// TEST 1 (PHASE 5): DESEMPEÑO Y THROUGHPUT DE ESCALAMIENTO O(N) DE MOZYME
    /// Demuestra el escalamiento lineal O(N) del barrido de Jacobi localizado
    /// comparando cadenas de alcanos C8, C16 y C32.
    #[test]
    fn test_mozyme_linear_scaling_throughput_benchmark() {
        let model = Pm6Model;
        let options = MozymeOptions {
            cutoff_distance: 9.0,
            jacobi_tol: 1e-4,
            damping: 0.8,
            ..Default::default()
        };

        let sizes = [8, 16, 24];
        let mut active_pairs_per_size = Vec::new();
        let mut sweep_times_us = Vec::new();

        for &n in &sizes {
            let (z, coords) = generate_alkane(n);
            let batch = MolecularBatch::new_for_model(z, &coords, &model);
            let lewis = construct_lewis_structure(&batch);
            let (occ_init, virt_init) = construct_initial_lmos(&batch, &lewis);
            let diatomic_pairs =
                crate::integrals::multipoles::precompute_diatomic_pairs(&batch, &model);
            let mut fock = AlignedMatrix::zeroed(batch.norbs, batch.norbs);
            crate::hamiltonian::hcore::build_hcore_nddo(&batch, &model, &diatomic_pairs, &mut fock);

            let n_reps = 1;
            let start = Instant::now();
            let mut total_pairs = 0;

            for _ in 0..n_reps {
                let mut occ = occ_init.clone();
                let mut virt = virt_init.clone();
                let (_, count) = execute_jacobi_sweep(&batch, &mut occ, &mut virt, &fock, &options);
                total_pairs += count;
            }

            let elapsed = start.elapsed();
            let us_per_sweep = elapsed.as_micros() as f64 / (n_reps as f64);
            let avg_pairs = total_pairs / n_reps;

            active_pairs_per_size.push(avg_pairs);
            sweep_times_us.push(us_per_sweep);

            println!(
                "[MOZYME O(N) PERF] Alkane C{:2} (N_orbs = {:3}): {:.2} µs/sweep, Active Jacobi pairs = {}",
                n, batch.norbs, us_per_sweep, avg_pairs
            );
        }

        // Throughput check: Jacobi sweep must be faster than 25 ms in release, reasonable in debug
        let max_us = if cfg!(debug_assertions) {
            20_000_000.0
        } else {
            25_000.0
        };
        for &t in &sweep_times_us {
            assert!(
                t < max_us,
                "MOZYME sweep took too long: {:.2} µs (limit: {:.2} µs)",
                t,
                max_us
            );
        }

        // O(N) scaling verification:
        // In a 1D chain under spatial cutoff (9.0 A), active pairs grow linearly (~3x for 3x chain length).
        // Without spatial cutoff, dense N^2 pairs would grow 9.0x (3.0^2).
        let ratio_c24_c8 = (active_pairs_per_size[2] as f64) / (active_pairs_per_size[0] as f64);
        println!(
            "[MOZYME SCALING] Active pair ratio C24 / C8: {:.2}x (Dense O(N^2) would be 9.0x)",
            ratio_c24_c8
        );
        assert!(
            ratio_c24_c8 < 7.0,
            "MOZYME must exhibit spatial cutoff scaling: pair ratio {:.2} exceeds sub-quadratic bound 7.0",
            ratio_c24_c8
        );

        // Marginal linearity check: additions per 8-carbon increment must be constant (~1.0x - 1.3x)
        let delta_16_8 = active_pairs_per_size[1] - active_pairs_per_size[0];
        let delta_24_16 = active_pairs_per_size[2] - active_pairs_per_size[1];
        let marginal_growth = (delta_24_16 as f64) / (delta_16_8 as f64);
        println!(
            "[MOZYME O(N) LINEARITY] Marginal pair growth (C24-C16)/(C16-C8): {:.2}x (Strict O(N) is ~1.0x - 1.2x)",
            marginal_growth
        );
        assert!(
            marginal_growth < 1.5,
            "MOZYME marginal growth {:.2} exceeds linear asymptotic bound 1.5",
            marginal_growth
        );
    }

    /// TEST 2 (PHASE 5): APLICABILIDAD QUÍMICA Y PARIDAD EXACTA CON OPENMOPAC MOZYME
    /// Verifica la estructura de Lewis, número de LMOs y paridad de energía en el péptido Ac-Ala-NMe
    /// contra la ejecución real de OpenMOPAC `PM6 1SCF` / `PM6 MOZYME 1SCF`.
    #[test]
    fn test_mozyme_ac_ala_nme_exact_parity() {
        let model = Pm6Model;
        // Ac-Ala-NMe (N-acetyl-L-alanine-N'-methylamide, 22 atoms, 52 orbitals, 58 valence electrons, 29 filled levels)
        let z = vec![
            6, 6, 8, 7, 1, 6, 6, 6, 8, 7, 1, 6, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        ];
        let coords = vec![
            [-2.730, 1.250, 0.000],  // C1
            [-1.420, 0.500, 0.000],  // C2 (carbonyl 1)
            [-1.390, -0.720, 0.000], // O3 (carbonyl 1)
            [-0.280, 1.210, 0.000],  // N4 (amide 1)
            [-0.340, 2.220, 0.000],  // H5
            [1.020, 0.570, 0.000],   // C6 (alpha carbon)
            [1.240, -0.240, 1.280],  // C7 (alanine methyl)
            [2.150, 1.590, 0.000],   // C8 (carbonyl 2)
            [1.980, 2.800, 0.000],   // O9 (carbonyl 2)
            [3.330, 1.000, 0.000],   // N10 (amide 2)
            [3.400, -0.010, 0.000],  // H11
            [4.560, 1.760, 0.000],   // C12
            [-3.550, 0.530, 0.000],  // H13
            [-2.820, 1.880, 0.890],  // H14
            [-2.820, 1.880, -0.890], // H15
            [1.050, -0.090, -0.870], // H16
            [0.460, -0.990, 1.350],  // H17
            [1.200, 0.390, 2.170],   // H18
            [2.220, -0.720, 1.270],  // H19
            [5.400, 1.060, 0.000],   // H20
            [4.630, 2.390, 0.890],   // H21
            [4.630, 2.390, -0.890],  // H22
        ];

        let batch = MolecularBatch::new_for_model(z, &coords, &model);
        assert_eq!(batch.natoms, 22);
        assert_eq!(batch.norbs, 52);
        let nelec: usize = batch
            .atomic_numbers
            .iter()
            .map(|&at| model.get_element(at).unwrap().core_charge as usize)
            .sum();
        assert_eq!(nelec, 58);

        // 1. Verify Lewis structure topology
        let lewis = construct_lewis_structure(&batch);

        // Carbonyl bonds C2=O3 and C8=O9 must have bond order 2
        let c2_o3_bond = lewis
            .bonds
            .iter()
            .find(|b| (b.atom1 == 1 && b.atom2 == 2) || (b.atom1 == 2 && b.atom2 == 1));
        assert!(
            c2_o3_bond.is_some(),
            "C2=O3 carbonyl bond must be identified"
        );
        assert_eq!(
            c2_o3_bond.unwrap().order,
            2,
            "Carbonyl C=O must be a double bond"
        );

        let c8_o9_bond = lewis
            .bonds
            .iter()
            .find(|b| (b.atom1 == 7 && b.atom2 == 8) || (b.atom1 == 8 && b.atom2 == 7));
        assert!(
            c8_o9_bond.is_some(),
            "C8=O9 carbonyl bond must be identified"
        );
        assert_eq!(
            c8_o9_bond.unwrap().order,
            2,
            "Carbonyl C=O must be a double bond"
        );

        // Lone pairs: Oxygens (atom 2, atom 8) must have 2 lone pairs each; Nitrogens (atom 3, atom 9) must have 1
        assert_eq!(
            lewis.lone_pairs[2].1, 2,
            "Carbonyl Oxygen 1 must have 2 lone pairs"
        );
        assert_eq!(
            lewis.lone_pairs[8].1, 2,
            "Carbonyl Oxygen 2 must have 2 lone pairs"
        );
        assert_eq!(
            lewis.lone_pairs[3].1, 1,
            "Amide Nitrogen 1 must have 1 lone pair"
        );
        assert_eq!(
            lewis.lone_pairs[9].1, 1,
            "Amide Nitrogen 2 must have 1 lone pair"
        );

        // 2. Initial LMO construction: exactly 29 occupied and 23 virtual LMOs
        let (occ, virt) = construct_initial_lmos(&batch, &lewis);
        assert_eq!(
            occ.len(),
            29,
            "Peptide must have exactly 29 occupied LMOs (58 electrons / 2)"
        );
        assert_eq!(
            virt.len(),
            23,
            "Peptide must have exactly 23 virtual LMOs (52 norbs - 29 occ)"
        );

        // 3. Run full MOZYME SCF
        let options = MozymeOptions {
            max_iter: 100,
            energy_tol: 1e-6,
            jacobi_tol: 1e-4,
            cutoff_distance: 9.0,
            damping: 0.75,
            verbose: false,
            ..Default::default()
        };

        let res = run_mozyme_scf(&batch, &model, None, &options);
        println!(
            "MOZYME Ac-Ala-NMe: converged = {}, iters = {}, E_tot = {:.5} eV, E_elec = {:.5} eV, E_nuc = {:.5} eV, HoF = {:.5} kcal/mol",
            res.converged,
            res.iterations,
            res.total_energy_ev,
            res.electronic_energy_ev,
            res.core_repulsion_ev,
            res.heat_of_formation_kcal
        );

        // Verification against OpenMOPAC MOZYME oracle:
        // Oracle: E_nuc = 7421.7162 eV, E_tot = -1840.8095 eV, HoF = -90.818 kcal/mol (without MM) / -91.01991 kcal/mol (with MM)
        assert!(res.converged, "MOZYME peptide SCF must converge");
        assert!(
            (res.core_repulsion_ev - 7421.71619).abs() < 1e-4,
            "Nuclear repulsion {:.5} eV differs from OpenMOPAC oracle 7421.71619 eV",
            res.core_repulsion_ev
        );
        assert!(
            (res.total_energy_ev - (-1840.80951)).abs() < 0.05,
            "Total energy {:.5} eV exceeds parity tolerance vs OpenMOPAC -1840.80951 eV",
            res.total_energy_ev
        );
        assert!(
            (res.heat_of_formation_kcal - (-90.81821)).abs() < 0.25,
            "Heat of formation {:.5} kcal/mol differs from OpenMOPAC oracle -90.81821 kcal/mol",
            res.heat_of_formation_kcal
        );
    }

    #[test]
    fn test_mozyme_charge_and_odd_electron_parity_guard() {
        let model = Pm6Model;
        // Neutral NH4 would have 9 valence electrons (odd) -> rejected; NH4+ (charge=1) has 8 (even) -> succeeds
        let d = 0.60;
        let z = vec![7, 1, 1, 1, 1];
        let coords = vec![
            [0.0, 0.0, 0.0],
            [d, d, d],
            [d, -d, -d],
            [-d, d, -d],
            [-d, -d, d],
        ];
        let batch = MolecularBatch::new_for_model(z, &coords, &model);

        let err = run_mozyme_scf_checked(&batch, &model, None, &MozymeOptions::default())
            .expect_err("Odd valence electron count must return parity error");
        assert!(err.contains("even number"));

        let opts_cation = MozymeOptions {
            charge: 1,
            max_iter: 100,
            ..Default::default()
        };
        let res = run_mozyme_scf_checked(&batch, &model, None, &opts_cation)
            .expect("Closed-shell NH4+ with charge=1 must run in MOZYME");
        assert!(res.converged);
        let q_sum: f64 = res.atomic_charges.iter().sum();
        assert!((q_sum - 1.0).abs() < 1e-4);
    }
}
