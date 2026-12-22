//! Localized Orbital Minimization and 2x2 Jacobi Rotations for MOZYME.
//!
//! Licensed under the Apache License, Version 2.0 (the "License").
//! Performs pairwise unitary Jacobi rotations between occupied and virtual LMOs
//! matching OpenMOPAC `diagg2.F90` and `locmin.F90`.

use super::types::{Lmo, MozymeOptions};
use crate::types::{AlignedMatrix, MolecularBatch};
use faer::{Accum, MatMut, MatRef};

/// Pre-allocated scratch buffers for zero-churn 2x2 Jacobi sweeps.
pub struct JacobiScratch {
    c_i_dense: Vec<f64>,
    c_a_dense: Vec<f64>,
    in_union: Vec<bool>,
    all_aos: Vec<usize>,
    pruned_i_aos: Vec<usize>,
    pruned_i_coeffs: Vec<f64>,
    pruned_a_aos: Vec<usize>,
    pruned_a_coeffs: Vec<f64>,
    occ_centers: Vec<[f64; 3]>,
    virt_centers: Vec<[f64; 3]>,
    c_occ_t: Vec<f64>,
    w_occ_t: Vec<f64>,
    c_virt_t: Vec<f64>,
    w_virt_t: Vec<f64>,
    f_occ_diag: Vec<f64>,
    f_virt_diag: Vec<Option<f64>>,
    occ_atom_masks: Vec<u64>,
    virt_atom_masks: Vec<u64>,
}

impl JacobiScratch {
    pub fn new(norbs: usize, n_occ: usize, n_virt: usize) -> Self {
        Self {
            c_i_dense: vec![0.0; norbs],
            c_a_dense: vec![0.0; norbs],
            in_union: vec![false; norbs],
            all_aos: Vec::with_capacity(norbs.min(64)),
            pruned_i_aos: Vec::with_capacity(norbs.min(64)),
            pruned_i_coeffs: Vec::with_capacity(norbs.min(64)),
            pruned_a_aos: Vec::with_capacity(norbs.min(64)),
            pruned_a_coeffs: Vec::with_capacity(norbs.min(64)),
            occ_centers: vec![[0.0; 3]; n_occ],
            virt_centers: vec![[0.0; 3]; n_virt],
            c_occ_t: vec![0.0; n_occ * norbs],
            w_occ_t: vec![0.0; n_occ * norbs],
            c_virt_t: Vec::new(),
            w_virt_t: Vec::new(),
            f_occ_diag: vec![0.0; n_occ],
            f_virt_diag: vec![None; n_virt],
            occ_atom_masks: Vec::new(),
            virt_atom_masks: Vec::new(),
        }
    }

    fn prepare_fock_action(
        &mut self,
        occupied_lmos: &[Lmo],
        n_virt: usize,
        fock: &AlignedMatrix<f64>,
    ) {
        let norbs = fock.cols;
        let n_occ = occupied_lmos.len();
        self.c_occ_t.resize(n_occ * norbs, 0.0);
        self.c_occ_t.fill(0.0);
        self.w_occ_t.resize(n_occ * norbs, 0.0);
        self.f_occ_diag.resize(n_occ, 0.0);
        self.f_virt_diag.resize(n_virt, None);
        self.f_virt_diag.fill(None);

        if n_occ == 0 || norbs == 0 {
            return;
        }

        for (i, occ) in occupied_lmos.iter().enumerate() {
            let row = &mut self.c_occ_t[i * norbs..(i + 1) * norbs];
            for (&ao, &c) in occ.ao_indices.iter().zip(&occ.coeffs) {
                row[ao] = c;
            }
        }

        let c_ref = MatRef::from_row_major_slice(&self.c_occ_t, n_occ, norbs);
        let f_ref = MatRef::from_row_major_slice(&fock.data[..norbs * norbs], norbs, norbs);
        let w_mut = MatMut::from_row_major_slice_mut(&mut self.w_occ_t, n_occ, norbs);
        let par = crate::threading::faer_par(norbs.max(n_occ), 32);
        faer::linalg::matmul::matmul(w_mut, Accum::Replace, c_ref, f_ref, 1.0, par);

        for (i, occ) in occupied_lmos.iter().enumerate() {
            let w_i = &self.w_occ_t[i * norbs..(i + 1) * norbs];
            self.f_occ_diag[i] = occ
                .ao_indices
                .iter()
                .zip(&occ.coeffs)
                .map(|(&ao, &c)| w_i[ao] * c)
                .sum();
        }
    }

    fn prepare_dense_sweep(
        &mut self,
        batch: &MolecularBatch,
        occupied_lmos: &[Lmo],
        virtual_lmos: &[Lmo],
        fock: &AlignedMatrix<f64>,
    ) {
        self.prepare_fock_action(occupied_lmos, virtual_lmos.len(), fock);
        let norbs = fock.cols;
        let n_virt = virtual_lmos.len();
        self.c_virt_t.resize(n_virt * norbs, 0.0);
        self.c_virt_t.fill(0.0);
        self.w_virt_t.resize(n_virt * norbs, 0.0);

        if n_virt > 0 && norbs > 0 {
            for (a, virt) in virtual_lmos.iter().enumerate() {
                let row = &mut self.c_virt_t[a * norbs..(a + 1) * norbs];
                for (&ao, &c) in virt.ao_indices.iter().zip(&virt.coeffs) {
                    row[ao] = c;
                }
            }
            let c_ref = MatRef::from_row_major_slice(&self.c_virt_t, n_virt, norbs);
            let f_ref = MatRef::from_row_major_slice(&fock.data[..norbs * norbs], norbs, norbs);
            let w_mut = MatMut::from_row_major_slice_mut(&mut self.w_virt_t, n_virt, norbs);
            let par = crate::threading::faer_par(norbs.max(n_virt), 32);
            faer::linalg::matmul::matmul(w_mut, Accum::Replace, c_ref, f_ref, 1.0, par);

            for (a, virt) in virtual_lmos.iter().enumerate() {
                let w_a = &self.w_virt_t[a * norbs..(a + 1) * norbs];
                let d: f64 = virt
                    .ao_indices
                    .iter()
                    .zip(&virt.coeffs)
                    .map(|(&ao, &c)| w_a[ao] * c)
                    .sum();
                self.f_virt_diag[a] = Some(d);
            }
        }

        let words = batch.natoms.div_ceil(64).max(1);
        self.occ_atom_masks.resize(occupied_lmos.len() * words, 0);
        self.occ_atom_masks.fill(0);
        for (i, occ) in occupied_lmos.iter().enumerate() {
            let m = &mut self.occ_atom_masks[i * words..(i + 1) * words];
            for &atom in &occ.atom_indices {
                m[atom / 64] |= 1u64 << (atom % 64);
            }
        }
        self.virt_atom_masks.resize(n_virt * words, 0);
        self.virt_atom_masks.fill(0);
        for (a, virt) in virtual_lmos.iter().enumerate() {
            let m = &mut self.virt_atom_masks[a * words..(a + 1) * words];
            for &atom in &virt.atom_indices {
                m[atom / 64] |= 1u64 << (atom % 64);
            }
        }
    }

    fn refresh_occ_row(&mut self, i: usize, occ: &Lmo, fock: &AlignedMatrix<f64>) {
        let norbs = fock.cols;
        if norbs == 0 {
            return;
        }
        let w_i = &mut self.w_occ_t[i * norbs..(i + 1) * norbs];
        w_i.fill(0.0);
        for (&mu, &ci) in occ.ao_indices.iter().zip(&occ.coeffs) {
            let f_row = fock.row(mu);
            for nu in 0..norbs {
                w_i[nu] += ci * f_row[nu];
            }
        }
        self.f_occ_diag[i] = occ
            .ao_indices
            .iter()
            .zip(&occ.coeffs)
            .map(|(&ao, &c)| w_i[ao] * c)
            .sum();
    }
}

/// Evaluate single LMO expectation value `<phi | F | phi>`.
pub fn evaluate_diagonal_fock(lmo: &Lmo, fock: &AlignedMatrix<f64>) -> f64 {
    let mut val = 0.0;
    for (&mu, &c_mu) in lmo.ao_indices.iter().zip(&lmo.coeffs) {
        let row = fock.row(mu);
        let mut partial = 0.0;
        for (&nu, &c_nu) in lmo.ao_indices.iter().zip(&lmo.coeffs) {
            partial += row[nu] * c_nu;
        }
        val += c_mu * partial;
    }
    val
}

/// Compute the expectation value and off-diagonal interaction:
/// F_ii = <phi_i | F | phi_i>, F_aa = <phi_a | F | phi_a>, F_ia = <phi_i | F | phi_a>
pub fn evaluate_fock_elements(
    lmo_i: &Lmo,
    lmo_a: &Lmo,
    fock: &AlignedMatrix<f64>,
) -> (f64, f64, f64) {
    let mut f_ii = 0.0;
    for (idx_mu, &mu) in lmo_i.ao_indices.iter().enumerate() {
        let c_mu = lmo_i.coeffs[idx_mu];
        let row = fock.row(mu);
        for (idx_nu, &nu) in lmo_i.ao_indices.iter().enumerate() {
            f_ii += c_mu * row[nu] * lmo_i.coeffs[idx_nu];
        }
    }

    let mut f_aa = 0.0;
    for (idx_mu, &mu) in lmo_a.ao_indices.iter().enumerate() {
        let c_mu = lmo_a.coeffs[idx_mu];
        let row = fock.row(mu);
        for (idx_nu, &nu) in lmo_a.ao_indices.iter().enumerate() {
            f_aa += c_mu * row[nu] * lmo_a.coeffs[idx_nu];
        }
    }

    let mut f_ia = 0.0;
    for (idx_mu, &mu) in lmo_i.ao_indices.iter().enumerate() {
        let c_mu = lmo_i.coeffs[idx_mu];
        let row = fock.row(mu);
        for (idx_nu, &nu) in lmo_a.ao_indices.iter().enumerate() {
            f_ia += c_mu * row[nu] * lmo_a.coeffs[idx_nu];
        }
    }

    (f_ii, f_aa, f_ia)
}

/// Perform a 2x2 unitary Jacobi rotation between occupied LMO phi_i and virtual LMO phi_a
/// using preallocated `JacobiScratch` buffers.
#[allow(clippy::too_many_arguments)]
fn rotate_lmo_pair_with_scratch(
    batch: &MolecularBatch,
    lmo_i: &mut Lmo,
    lmo_a: &mut Lmo,
    f_ii: f64,
    f_aa: f64,
    f_ia: f64,
    damping: f64,
    scratch: &mut JacobiScratch,
) {
    if f_ia.abs() < 1e-12 {
        return;
    }

    // tan(2 * theta) = 2 * F_ia / (F_ii - F_aa), requiring F_ii - F_aa < 0 for minimization
    let delta = if (f_ii - f_aa) < -0.05 {
        f_ii - f_aa
    } else {
        -0.05
    };
    let mut theta = 0.5 * (2.0 * f_ia / delta).atan();
    theta *= damping;

    let cos_t = theta.cos();
    let sin_t = theta.sin();

    scratch.all_aos.clear();
    for (idx, &ao) in lmo_i.ao_indices.iter().enumerate() {
        scratch.c_i_dense[ao] = lmo_i.coeffs[idx];
        scratch.c_a_dense[ao] = 0.0;
        scratch.in_union[ao] = true;
        scratch.all_aos.push(ao);
    }
    for (idx, &ao) in lmo_a.ao_indices.iter().enumerate() {
        scratch.c_a_dense[ao] = lmo_a.coeffs[idx];
        if !scratch.in_union[ao] {
            scratch.c_i_dense[ao] = 0.0;
            scratch.in_union[ao] = true;
            scratch.all_aos.push(ao);
        }
    }
    scratch.all_aos.sort_unstable();

    // Normalize ci over union AOs
    let mut norm_i_sq = 0.0;
    for &ao in &scratch.all_aos {
        let v = scratch.c_i_dense[ao];
        norm_i_sq += v * v;
    }
    let norm_i = norm_i_sq.sqrt();
    if norm_i > 1e-14 {
        let inv = 1.0 / norm_i;
        for &ao in &scratch.all_aos {
            scratch.c_i_dense[ao] *= inv;
        }
    }

    // Project ca strictly orthogonal to ci
    let mut dot_ia = 0.0;
    for &ao in &scratch.all_aos {
        dot_ia += scratch.c_i_dense[ao] * scratch.c_a_dense[ao];
    }
    let mut norm_a_sq = 0.0;
    for &ao in &scratch.all_aos {
        let v = scratch.c_a_dense[ao] - dot_ia * scratch.c_i_dense[ao];
        scratch.c_a_dense[ao] = v;
        norm_a_sq += v * v;
    }
    let norm_a = norm_a_sq.sqrt();
    if norm_a < 1e-12 {
        for &ao in &scratch.all_aos {
            scratch.c_i_dense[ao] = 0.0;
            scratch.c_a_dense[ao] = 0.0;
            scratch.in_union[ao] = false;
        }
        return;
    }
    let inv_a = 1.0 / norm_a;
    for &ao in &scratch.all_aos {
        scratch.c_a_dense[ao] *= inv_a;
    }

    // Exact 2D unitary rotation with insignificant coefficient pruning (< 1e-6)
    scratch.pruned_i_aos.clear();
    scratch.pruned_i_coeffs.clear();
    scratch.pruned_a_aos.clear();
    scratch.pruned_a_coeffs.clear();

    let mut max_i_ao = scratch.all_aos[0];
    let mut max_i_val = 0.0f64;
    let mut max_a_ao = scratch.all_aos[0];
    let mut max_a_val = 0.0f64;

    for &ao in &scratch.all_aos {
        let ci_in = scratch.c_i_dense[ao];
        let ca_in = scratch.c_a_dense[ao];
        let ci = cos_t * ci_in + sin_t * ca_in;
        let ca = -sin_t * ci_in + cos_t * ca_in;

        if ci.abs() > max_i_val.abs() {
            max_i_val = ci;
            max_i_ao = ao;
        }
        if ca.abs() > max_a_val.abs() {
            max_a_val = ca;
            max_a_ao = ao;
        }
        if ci.abs() >= 1e-6 {
            scratch.pruned_i_aos.push(ao);
            scratch.pruned_i_coeffs.push(ci);
        }
        if ca.abs() >= 1e-6 {
            scratch.pruned_a_aos.push(ao);
            scratch.pruned_a_coeffs.push(ca);
        }

        scratch.c_i_dense[ao] = 0.0;
        scratch.c_a_dense[ao] = 0.0;
        scratch.in_union[ao] = false;
    }

    if scratch.pruned_i_aos.is_empty() {
        scratch.pruned_i_aos.push(max_i_ao);
        scratch.pruned_i_coeffs.push(max_i_val);
    }
    if scratch.pruned_a_aos.is_empty() {
        scratch.pruned_a_aos.push(max_a_ao);
        scratch.pruned_a_coeffs.push(max_a_val);
    }

    let norm_i_pruned: f64 = scratch
        .pruned_i_coeffs
        .iter()
        .map(|&x| x * x)
        .sum::<f64>()
        .sqrt();
    if norm_i_pruned > 1e-14 {
        let inv = 1.0 / norm_i_pruned;
        for val in &mut scratch.pruned_i_coeffs {
            *val *= inv;
        }
    }
    let norm_a_pruned: f64 = scratch
        .pruned_a_coeffs
        .iter()
        .map(|&x| x * x)
        .sum::<f64>()
        .sqrt();
    if norm_a_pruned > 1e-14 {
        let inv = 1.0 / norm_a_pruned;
        for val in &mut scratch.pruned_a_coeffs {
            *val *= inv;
        }
    }

    lmo_i.ao_indices.clear();
    lmo_i.ao_indices.extend_from_slice(&scratch.pruned_i_aos);
    lmo_i.coeffs.clear();
    lmo_i.coeffs.extend_from_slice(&scratch.pruned_i_coeffs);
    lmo_i.update_atom_indices_from_aos(batch);

    lmo_a.ao_indices.clear();
    lmo_a.ao_indices.extend_from_slice(&scratch.pruned_a_aos);
    lmo_a.coeffs.clear();
    lmo_a.coeffs.extend_from_slice(&scratch.pruned_a_coeffs);
    lmo_a.update_atom_indices_from_aos(batch);
}

/// Perform a 2x2 unitary Jacobi rotation between occupied LMO phi_i and virtual LMO phi_a.
pub fn rotate_lmo_pair(
    batch: &MolecularBatch,
    lmo_i: &mut Lmo,
    lmo_a: &mut Lmo,
    f_ii: f64,
    f_aa: f64,
    f_ia: f64,
    damping: f64,
) {
    let mut scratch = JacobiScratch::new(batch.norbs, 1, 1);
    rotate_lmo_pair_with_scratch(batch, lmo_i, lmo_a, f_ii, f_aa, f_ia, damping, &mut scratch);
}

/// Execute one complete 2x2 Jacobi rotation sweep across all interacting (occ, virt) LMO pairs.
pub fn execute_jacobi_sweep(
    batch: &MolecularBatch,
    occupied_lmos: &mut [Lmo],
    virtual_lmos: &mut [Lmo],
    fock: &AlignedMatrix<f64>,
    options: &MozymeOptions,
) -> (f64, usize) {
    let mut scratch = JacobiScratch::new(batch.norbs, occupied_lmos.len(), virtual_lmos.len());
    execute_jacobi_sweep_with_scratch(
        batch,
        occupied_lmos,
        virtual_lmos,
        fock,
        options,
        &mut scratch,
    )
}

fn write_dense_slice_into_lmo(batch: &MolecularBatch, dense: &[f64], lmo: &mut Lmo) {
    lmo.ao_indices.clear();
    lmo.coeffs.clear();
    let mut max_ao = 0usize;
    let mut max_val = 0.0f64;
    for (ao, &c) in dense.iter().enumerate() {
        if c.abs() > max_val.abs() {
            max_val = c;
            max_ao = ao;
        }
        if c.abs() >= 1e-6 {
            lmo.ao_indices.push(ao);
            lmo.coeffs.push(c);
        }
    }
    if lmo.ao_indices.is_empty() && !dense.is_empty() {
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

#[inline(always)]
fn dot_slices(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Fast L2-cached contiguous Jacobi sweep keeping `w = F * c` exact across 2x2 Givens updates
/// and pruning sparse LMO storage once at sweep completion.
fn execute_dense_cached_jacobi_sweep(
    batch: &MolecularBatch,
    occupied_lmos: &mut [Lmo],
    virtual_lmos: &mut [Lmo],
    fock: &AlignedMatrix<f64>,
    options: &MozymeOptions,
    scratch: &mut JacobiScratch,
) -> (f64, usize) {
    let norbs = fock.cols;
    let n_occ = occupied_lmos.len();
    let n_virt = virtual_lmos.len();
    let words = batch.natoms.div_ceil(64).max(1);
    let cutoff_sq = options.cutoff_distance * options.cutoff_distance;

    scratch.prepare_dense_sweep(batch, occupied_lmos, virtual_lmos, fock);

    let mut max_gradient = 0.0f64;
    let mut rotation_count = 0usize;

    for i in 0..n_occ {
        let occ_off = i * norbs;
        let mask_i_off = i * words;
        for a in 0..n_virt {
            let c1 = scratch.occ_centers[i];
            let c2 = scratch.virt_centers[a];
            let dx = c1[0] - c2[0];
            let dy = c1[1] - c2[1];
            let dz = c1[2] - c2[2];
            let dist_sq = dx * dx + dy * dy + dz * dz;
            let mask_a_off = a * words;
            if dist_sq > cutoff_sq {
                let mut shares = false;
                for w in 0..words {
                    if (scratch.occ_atom_masks[mask_i_off + w]
                        & scratch.virt_atom_masks[mask_a_off + w])
                        != 0
                    {
                        shares = true;
                        break;
                    }
                }
                if !shares {
                    continue;
                }
            }

            let f_ia = dot_slices(
                &scratch.w_occ_t[occ_off..occ_off + norbs],
                &scratch.c_virt_t[a * norbs..(a + 1) * norbs],
            );
            let grad = f_ia.abs();
            if grad > max_gradient {
                max_gradient = grad;
            }
            if grad <= options.jacobi_tol || grad < 1e-12 {
                continue;
            }

            let f_ii = scratch.f_occ_diag[i];
            let f_aa = scratch.f_virt_diag[a].unwrap_or(0.0);
            let delta = if (f_ii - f_aa) < -0.05 {
                f_ii - f_aa
            } else {
                -0.05
            };
            let theta = 0.5 * (2.0 * f_ia / delta).atan() * options.damping;
            let (sin_t, cos_t) = theta.sin_cos();

            let virt_off = a * norbs;
            let mut norm_i_sq = 0.0;
            let mut norm_a_sq = 0.0;
            let mut dot_ia = 0.0;

            for k in 0..norbs {
                let ci_old = scratch.c_occ_t[occ_off + k];
                let ca_old = scratch.c_virt_t[virt_off + k];
                let ci_new = cos_t * ci_old + sin_t * ca_old;
                let ca_new = -sin_t * ci_old + cos_t * ca_old;
                scratch.c_occ_t[occ_off + k] = ci_new;
                scratch.c_virt_t[virt_off + k] = ca_new;
                norm_i_sq += ci_new * ci_new;
                norm_a_sq += ca_new * ca_new;
                dot_ia += ci_new * ca_new;

                let wi_old = scratch.w_occ_t[occ_off + k];
                let wa_old = scratch.w_virt_t[virt_off + k];
                scratch.w_occ_t[occ_off + k] = cos_t * wi_old + sin_t * wa_old;
                scratch.w_virt_t[virt_off + k] = -sin_t * wi_old + cos_t * wa_old;
            }

            // Re-orthogonalize only when input vectors drifted noticeably from orthogonality
            if (norm_i_sq - 1.0).abs() > 1e-10
                || (norm_a_sq - 1.0).abs() > 1e-10
                || dot_ia.abs() > 1e-10
            {
                let norm_i = norm_i_sq.sqrt();
                if norm_i > 1e-14 {
                    let inv_i = 1.0 / norm_i;
                    for k in 0..norbs {
                        scratch.c_occ_t[occ_off + k] *= inv_i;
                        scratch.w_occ_t[occ_off + k] *= inv_i;
                    }
                    dot_ia *= inv_i;
                }
                let mut re_norm_a_sq = 0.0;
                for k in 0..norbs {
                    let ci = scratch.c_occ_t[occ_off + k];
                    let ca = scratch.c_virt_t[virt_off + k] - dot_ia * ci;
                    scratch.c_virt_t[virt_off + k] = ca;
                    scratch.w_virt_t[virt_off + k] -= dot_ia * scratch.w_occ_t[occ_off + k];
                    re_norm_a_sq += ca * ca;
                }
                let norm_a = re_norm_a_sq.sqrt();
                if norm_a > 1e-14 {
                    let inv_a = 1.0 / norm_a;
                    for k in 0..norbs {
                        scratch.c_virt_t[virt_off + k] *= inv_a;
                        scratch.w_virt_t[virt_off + k] *= inv_a;
                    }
                }
            }

            scratch.f_occ_diag[i] = dot_slices(
                &scratch.c_occ_t[occ_off..occ_off + norbs],
                &scratch.w_occ_t[occ_off..occ_off + norbs],
            );
            scratch.f_virt_diag[a] = Some(dot_slices(
                &scratch.c_virt_t[virt_off..virt_off + norbs],
                &scratch.w_virt_t[virt_off..virt_off + norbs],
            ));

            for w in 0..words {
                let merged = scratch.occ_atom_masks[mask_i_off + w]
                    | scratch.virt_atom_masks[mask_a_off + w];
                scratch.occ_atom_masks[mask_i_off + w] = merged;
                scratch.virt_atom_masks[mask_a_off + w] = merged;
            }
            let mid = [
                0.5 * (c1[0] + c2[0]),
                0.5 * (c1[1] + c2[1]),
                0.5 * (c1[2] + c2[2]),
            ];
            scratch.occ_centers[i] = mid;
            scratch.virt_centers[a] = mid;
            rotation_count += 1;
        }
    }

    for (i, occ) in occupied_lmos.iter_mut().enumerate() {
        write_dense_slice_into_lmo(batch, &scratch.c_occ_t[i * norbs..(i + 1) * norbs], occ);
    }
    for (a, virt) in virtual_lmos.iter_mut().enumerate() {
        write_dense_slice_into_lmo(batch, &scratch.c_virt_t[a * norbs..(a + 1) * norbs], virt);
    }

    (max_gradient, rotation_count)
}

/// Execute one 2x2 Jacobi rotation sweep using preallocated `JacobiScratch` buffers.
pub fn execute_jacobi_sweep_with_scratch(
    batch: &MolecularBatch,
    occupied_lmos: &mut [Lmo],
    virtual_lmos: &mut [Lmo],
    fock: &AlignedMatrix<f64>,
    options: &MozymeOptions,
    scratch: &mut JacobiScratch,
) -> (f64, usize) {
    let mut max_gradient = 0.0f64;
    let mut rotation_count = 0usize;
    let cutoff_sq = options.cutoff_distance * options.cutoff_distance;

    if scratch.occ_centers.len() != occupied_lmos.len() {
        scratch.occ_centers.resize(occupied_lmos.len(), [0.0; 3]);
    }
    if scratch.virt_centers.len() != virtual_lmos.len() {
        scratch.virt_centers.resize(virtual_lmos.len(), [0.0; 3]);
    }
    for (i, occ) in occupied_lmos.iter().enumerate() {
        scratch.occ_centers[i] = occ.center_of_mass(&batch.x, &batch.y, &batch.z);
    }
    for (a, virt) in virtual_lmos.iter().enumerate() {
        scratch.virt_centers[a] = virt.center_of_mass(&batch.x, &batch.y, &batch.z);
    }

    if fock.cols <= 1500 && !occupied_lmos.is_empty() && !virtual_lmos.is_empty() {
        return execute_dense_cached_jacobi_sweep(
            batch,
            occupied_lmos,
            virtual_lmos,
            fock,
            options,
            scratch,
        );
    }

    scratch.prepare_fock_action(occupied_lmos, virtual_lmos.len(), fock);
    let norbs = fock.cols;

    for (i, occ) in occupied_lmos.iter_mut().enumerate() {
        for (a, virt) in virtual_lmos.iter_mut().enumerate() {
            let c1 = scratch.occ_centers[i];
            let c2 = scratch.virt_centers[a];
            let dx = c1[0] - c2[0];
            let dy = c1[1] - c2[1];
            let dz = c1[2] - c2[2];
            let dist_sq = dx * dx + dy * dy + dz * dz;
            if dist_sq > cutoff_sq && !occ.shares_atom(virt) {
                continue;
            }

            let w_i = &scratch.w_occ_t[i * norbs..(i + 1) * norbs];
            let f_ia: f64 = virt
                .ao_indices
                .iter()
                .zip(&virt.coeffs)
                .map(|(&nu, &ca)| w_i[nu] * ca)
                .sum();
            let grad = f_ia.abs();
            if grad > max_gradient {
                max_gradient = grad;
            }

            if grad > options.jacobi_tol {
                let f_ii = scratch.f_occ_diag[i];
                let f_aa = match scratch.f_virt_diag[a] {
                    Some(v) => v,
                    None => {
                        let v = evaluate_diagonal_fock(virt, fock);
                        scratch.f_virt_diag[a] = Some(v);
                        v
                    }
                };
                rotate_lmo_pair_with_scratch(
                    batch,
                    occ,
                    virt,
                    f_ii,
                    f_aa,
                    f_ia,
                    options.damping,
                    scratch,
                );
                scratch.occ_centers[i] = occ.center_of_mass(&batch.x, &batch.y, &batch.z);
                scratch.virt_centers[a] = virt.center_of_mass(&batch.x, &batch.y, &batch.z);
                scratch.refresh_occ_row(i, occ, fock);
                scratch.f_virt_diag[a] = None;
                rotation_count += 1;
            }
        }
    }

    (max_gradient, rotation_count)
}
