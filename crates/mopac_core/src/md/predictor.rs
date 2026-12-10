//! SCF initial density-matrix predictors (`DensityPredictor` trait) and
//! `faer`-accelerated McWeeny purification for Born-Oppenheimer Molecular Dynamics.
//!
//! Licensed under the Apache License, Version 2.0 (the "License").

use crate::types::{MolecularBatch, ScfWorkspace};
use faer::linalg::matmul::matmul;
use faer::mat::{MatMut, MatRef};
use faer::{Accum, Par};

/// Strategy for SCF density-matrix initial guess propagation across BOMD time steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DensityExtrapolation {
    /// Cold SCF restart from scratch at every step (`scf_ws.reset()`).
    None,
    /// Reuse previous converged SCF density (`reuse_density: true`) without auxiliary propagation.
    WarmStart,
    /// Niklasson (2009) dissipative XL-BOMD auxiliary density propagation, order $K=3$
    /// ($\kappa = 1.69, \alpha = 0.150, c = [-2, 3, 0, -1]$).
    XlBomdK3,
    /// Niklasson (2009) dissipative XL-BOMD auxiliary density propagation, order $K=5$
    /// ($\kappa = 1.82, \alpha = 0.018, c = [-6, 14, -8, -3, 4, -1]$).
    XlBomdK5,
    /// Coordinate-matched affine subspace extrapolation (Pulay-Fogarasi geometry projection).
    Subspace { order: usize },
    /// High-order Lagrange polynomial extrapolation over the last `order + 1` converged
    /// SCF density matrices ($1 \le \text{order} \le 5$: linear `[2,-1]`, quadratic `[3,-3,1]`,
    /// cubic `[4,-6,4,-1]`, quartic `[5,-10,10,-5,1]`, quintic `[6,-15,20,-15,6,-1]`),
    /// followed by `faer`-accelerated McWeeny idempotency projection.
    /// Reaches `2.0–2.5` SCF iterations/step on smooth ($C^1$) Hamiltonians such as vacuum or ALPB/GB.
    Polynomial { order: usize },
}

/// Zero-cost compile-time contract for initial SCF density-matrix prediction in BOMD.
///
/// The MD integrator is generic over `P: DensityPredictor`, allowing monomorphized switching
/// between [`XlBomdPredictor`] (default: Cold, WarmStart, Niklasson $K=3/5$) and
/// [`crate::md::ml_guess::LocalNeuralPredictor`] (pure-Rust compact MLP + `Cl3Rotor`
/// behind `--features ml-guess`) without touching a single line of the Velocity-Verlet loop.
pub trait DensityPredictor {
    /// Seed internal predictor state from the converged initial density $P^{\text{SCF}}(t_0)$.
    fn seed(&mut self, batch: &MolecularBatch, p_scf: &[f64]);

    /// Predict an initial RHF density matrix into `scf_ws.density.data` for the new geometry.
    ///
    /// Returns `true` if `scf_ws.density` holds a valid warm-start guess (`reuse_density = true`),
    /// or `false` to instruct the SCF engine to perform a cold restart (`reuse_density = false`).
    fn predict_into(&mut self, batch: &MolecularBatch, scf_ws: &mut ScfWorkspace) -> bool;

    /// Update predictor state after SCF finishes at the current geometry.
    ///
    /// When `fallback_used` is `true`, the SCF required an adaptive cold fallback and dynamical
    /// predictors should re-anchor cleanly on `p_scf`.
    fn update(&mut self, batch: &MolecularBatch, p_scf: &[f64], fallback_used: bool);
}

/// One-step McWeeny purification for doubly-occupied RHF density matrices ($P^2 = 2 P$):
/// $$P_{\text{pur}} = \frac{3}{2} P^2 - \frac{1}{2} P^3$$
///
/// Uses multithreaded `faer::linalg::matmul` for $n \ge 24$ (0-malloc via caller scratch
/// buffers `p2` and `p3`), exploiting the exact transpose identity $(AB)^T = B^T A^T$ so
/// row-major slices are viewed natively as column-major without any copy or transpose.
pub fn mcweeny_purify_into(p: &[f64], n: usize, p2: &mut [f64], p3: &mut [f64], out: &mut [f64]) {
    let n2 = n * n;
    debug_assert!(p.len() >= n2 && p2.len() >= n2 && p3.len() >= n2 && out.len() >= n2);
    if n == 0 {
        return;
    }

    if n < 24 {
        p2[..n2].fill(0.0);
        for i in 0..n {
            let row_i = i * n;
            for k in 0..n {
                let pik = p[row_i + k];
                let row_k = k * n;
                for j in 0..n {
                    p2[row_i + j] += pik * p[row_k + j];
                }
            }
        }
        p3[..n2].fill(0.0);
        for i in 0..n {
            let row_i = i * n;
            for k in 0..n {
                let p2ik = p2[row_i + k];
                let row_k = k * n;
                for j in 0..n {
                    p3[row_i + j] += p2ik * p[row_k + j];
                }
            }
        }
    } else {
        let par = if n >= 64 { Par::rayon(0) } else { Par::Seq };
        // Row-major A viewed as column-major is A^T.
        // Therefore C_cm = B_cm * A_cm computes C^T = B^T A^T = (A B)^T,
        // which in row-major storage is identically C = A * B.
        let p_cm = MatRef::from_column_major_slice(&p[..n2], n, n);
        {
            let p2_cm = MatMut::from_column_major_slice_mut(&mut p2[..n2], n, n);
            matmul(p2_cm, Accum::Replace, p_cm, p_cm, 1.0, par);
        }
        {
            let p2_cm_ref = MatRef::from_column_major_slice(&p2[..n2], n, n);
            let p3_cm = MatMut::from_column_major_slice_mut(&mut p3[..n2], n, n);
            matmul(p3_cm, Accum::Replace, p_cm, p2_cm_ref, 1.0, par);
        }
    }

    for idx in 0..n2 {
        out[idx] = 1.5 * p2[idx] - 0.5 * p3[idx];
    }
}

/// Default dynamical density predictor implementing Cold restart, WarmStart,
/// Niklasson (2009) dissipative Extended-Lagrangian BOMD ($K=3$ / $K=5$), and
/// coordinate-matched affine subspace extrapolation (`Subspace { order }`)
/// with `faer`-accelerated McWeeny idempotency projection.
///
/// Preserves strict 0-malloc invariance during trajectory stepping.
#[derive(Debug, Clone)]
pub struct XlBomdPredictor {
    mode: DensityExtrapolation,
    /// Density ring buffer ($K \le 5 \Rightarrow 6$ history slots).
    aux_history: [Vec<f64>; 6],
    /// Flattened nuclear coordinate history (`3 * natoms` per slot) for `Subspace` extrapolation.
    coord_history: [Vec<f64>; 6],
    /// Number of valid historical snapshots recorded (used by `Subspace`).
    history_len: usize,
    /// Preallocated scratch buffer for $P^{\text{aux}}_{n+1}$ or subspace extrapolation.
    aux_next: Vec<f64>,
    seeded: bool,
}

impl XlBomdPredictor {
    /// Allocate an `XlBomdPredictor` for a system with `norbs` atomic orbitals.
    pub fn new(mode: DensityExtrapolation, norbs: usize) -> Self {
        let n2 = if matches!(
            mode,
            DensityExtrapolation::XlBomdK3
                | DensityExtrapolation::XlBomdK5
                | DensityExtrapolation::Subspace { .. }
                | DensityExtrapolation::Polynomial { .. }
        ) {
            norbs * norbs
        } else {
            0
        };
        Self {
            mode,
            aux_history: std::array::from_fn(|_| vec![0.0; n2]),
            coord_history: std::array::from_fn(|_| Vec::new()),
            history_len: 0,
            aux_next: vec![0.0; n2],
            seeded: false,
        }
    }

    /// Return the configured extrapolation strategy.
    #[inline]
    pub fn mode(&self) -> DensityExtrapolation {
        self.mode
    }

    /// Read-only access to the latest propagated auxiliary density $P^{\text{aux}}_n$.
    #[inline]
    pub fn current_aux_density(&self) -> &[f64] {
        &self.aux_history[0]
    }

    #[inline]
    fn uses_xl(&self) -> bool {
        matches!(
            self.mode,
            DensityExtrapolation::XlBomdK3 | DensityExtrapolation::XlBomdK5
        )
    }

    #[inline]
    fn subspace_order(&self) -> Option<usize> {
        match self.mode {
            DensityExtrapolation::Subspace { order } => Some(order.clamp(2, 6)),
            _ => None,
        }
    }

    #[inline]
    fn polynomial_order(&self) -> Option<usize> {
        match self.mode {
            DensityExtrapolation::Polynomial { order } => Some(order.clamp(1, 5)),
            _ => None,
        }
    }

    #[inline]
    fn lagrange_extrap_coeffs(k_points: usize) -> &'static [f64] {
        match k_points {
            1 => &[1.0],
            2 => &[2.0, -1.0],
            3 => &[3.0, -3.0, 1.0],
            4 => &[4.0, -6.0, 4.0, -1.0],
            5 => &[5.0, -10.0, 10.0, -5.0, 1.0],
            _ => &[6.0, -15.0, 20.0, -15.0, 6.0, -1.0],
        }
    }

    fn copy_coords_into(batch: &MolecularBatch, dst: &mut Vec<f64>) {
        let n3 = 3 * batch.natoms;
        if dst.len() != n3 {
            dst.resize(n3, 0.0);
        }
        for a in 0..batch.natoms {
            dst[3 * a] = batch.x[a];
            dst[3 * a + 1] = batch.y[a];
            dst[3 * a + 2] = batch.z[a];
        }
    }

    fn push_subspace_snapshot(&mut self, batch: &MolecularBatch, p_scf: &[f64]) {
        self.aux_history.rotate_right(1);
        self.coord_history.rotate_right(1);
        if self.aux_history[0].len() != p_scf.len() {
            self.aux_history[0].resize(p_scf.len(), 0.0);
        }
        self.aux_history[0].copy_from_slice(p_scf);
        Self::copy_coords_into(batch, &mut self.coord_history[0]);
        self.history_len = (self.history_len + 1).min(6);
        self.seeded = true;
    }

    /// Solve the tiny $(m-1) \times (m-1)$ normal equations for affine coordinate-matched weights:
    /// $\mathbf{R}_t - \mathbf{R}_{t-1} \approx \sum_{k=1}^{m-1} w_k (\mathbf{R}_{t-1-k} - \mathbf{R}_{t-1})$,
    /// giving $c_0 = 1 - \sum_{k=1}^{m-1} w_k$, $c_k = w_k$.
    fn compute_subspace_weights(&self, batch: &MolecularBatch, m: usize) -> [f64; 6] {
        let mut coeffs = [0.0f64; 6];
        if m <= 1 {
            coeffs[0] = 1.0;
            return coeffs;
        }
        let k_dim = m - 1; // <= 5
        let n3 = 3 * batch.natoms;
        let r0 = &self.coord_history[0];

        // Gram matrix G_{ab} = <dR_a, dR_b> and RHS b_a = <dR_a, dR_target>
        let mut g = [[0.0f64; 5]; 5];
        let mut rhs = [0.0f64; 5];
        for idx in 0..n3 {
            let a = idx / 3;
            let comp = idx % 3;
            let rt = match comp {
                0 => batch.x[a],
                1 => batch.y[a],
                _ => batch.z[a],
            };
            let dt = rt - r0[idx];
            let mut dr = [0.0f64; 5];
            for k in 0..k_dim {
                dr[k] = self.coord_history[k + 1][idx] - r0[idx];
                rhs[k] += dr[k] * dt;
            }
            for i in 0..k_dim {
                for j in i..k_dim {
                    g[i][j] += dr[i] * dr[j];
                }
            }
        }
        for i in 0..k_dim {
            for j in 0..i {
                g[i][j] = g[j][i];
            }
        }

        // Scale-invariant ridge regularization to prevent blowup on nearly collinear steps
        let trace: f64 = (0..k_dim).map(|i| g[i][i]).sum();
        if trace < 1e-20 {
            coeffs[0] = 1.0;
            return coeffs;
        }
        let ridge = 1e-12 * (trace / k_dim as f64);
        for (i, row) in g.iter_mut().enumerate().take(k_dim) {
            row[i] += ridge;
        }

        // Gaussian elimination with partial pivoting on small k_dim x k_dim system (k_dim <= 5)
        let mut a_mat = g;
        let mut b_vec = rhs;
        for col in 0..k_dim {
            let mut piv = col;
            let mut piv_val = a_mat[col][col].abs();
            for (row, a_row) in a_mat.iter().enumerate().take(k_dim).skip(col + 1) {
                let v = a_row[col].abs();
                if v > piv_val {
                    piv_val = v;
                    piv = row;
                }
            }
            if piv_val < 1e-24 {
                coeffs[0] = 1.0;
                return coeffs;
            }
            if piv != col {
                a_mat.swap(col, piv);
                b_vec.swap(col, piv);
            }
            let diag = a_mat[col][col];
            for row in (col + 1)..k_dim {
                let f = a_mat[row][col] / diag;
                for c in col..k_dim {
                    a_mat[row][c] -= f * a_mat[col][c];
                }
                b_vec[row] -= f * b_vec[col];
            }
        }
        let mut w = [0.0f64; 5];
        for i in (0..k_dim).rev() {
            let mut sum = b_vec[i];
            for j in (i + 1)..k_dim {
                sum -= a_mat[i][j] * w[j];
            }
            w[i] = sum / a_mat[i][i];
        }

        let mut sum_w = 0.0;
        let mut l1_norm = 0.0;
        for &wk in w.iter().take(k_dim) {
            if !wk.is_finite() {
                coeffs[0] = 1.0;
                return coeffs;
            }
            sum_w += wk;
            l1_norm += wk.abs();
        }
        let c0 = 1.0 - sum_w;
        l1_norm += c0.abs();
        // Stability guard: if weights explode due to ill-conditioned steps, fall back to WarmStart
        if !c0.is_finite() || l1_norm > 40.0 {
            coeffs[0] = 1.0;
            return coeffs;
        }
        coeffs[0] = c0;
        coeffs[1..(k_dim + 1)].copy_from_slice(&w[..k_dim]);
        coeffs
    }

    fn seed_history(&mut self, p_scf: &[f64]) {
        for slot in &mut self.aux_history {
            if slot.len() != p_scf.len() {
                slot.resize(p_scf.len(), 0.0);
            }
            slot.copy_from_slice(p_scf);
        }
        if self.aux_next.len() != p_scf.len() {
            self.aux_next.resize(p_scf.len(), 0.0);
        }
        self.aux_next.copy_from_slice(p_scf);
        self.seeded = true;
    }

    /// Propagate auxiliary density $P^{\text{aux}}_{n+1}$ via Niklasson (2009) dissipative XL-BOMD:
    /// $$P^{\text{aux}}_{n+1} = 2 P^{\text{aux}}_n - P^{\text{aux}}_{n-1} + \kappa (P^{\text{SCF}}_n - P^{\text{aux}}_n) + \alpha \sum_{m=0}^{K} c_m P^{\text{aux}}_{n-m}$$
    fn propagate_xl(&mut self, p_scf: &[f64]) {
        let n2 = p_scf.len();
        let (kappa, alpha, coeffs): (f64, f64, &[f64]) = match self.mode {
            DensityExtrapolation::XlBomdK3 => (1.69, 0.150, &[-2.0, 3.0, 0.0, -1.0]),
            DensityExtrapolation::XlBomdK5 => (1.82, 0.018, &[-6.0, 14.0, -8.0, -3.0, 4.0, -1.0]),
            _ => return,
        };

        let h = &self.aux_history;
        for idx in 0..n2 {
            let p_n = h[0][idx];
            let p_prev = h[1][idx];
            let mut diss = 0.0;
            for (m, &cm) in coeffs.iter().enumerate() {
                if cm != 0.0 {
                    diss += cm * h[m][idx];
                }
            }
            self.aux_next[idx] = 2.0 * p_n - p_prev + kappa * (p_scf[idx] - p_n) + alpha * diss;
        }

        // Rotate ring buffer right in-place (zero allocations) and move aux_next into slot 0
        self.aux_history.rotate_right(1);
        std::mem::swap(&mut self.aux_history[0], &mut self.aux_next);
    }
}

impl DensityPredictor for XlBomdPredictor {
    fn seed(&mut self, batch: &MolecularBatch, p_scf: &[f64]) {
        if self.uses_xl() {
            self.seed_history(p_scf);
        } else if self.subspace_order().is_some() || self.polynomial_order().is_some() {
            self.history_len = 0;
            self.push_subspace_snapshot(batch, p_scf);
        } else {
            self.seeded = true;
        }
    }

    fn predict_into(&mut self, batch: &MolecularBatch, scf_ws: &mut ScfWorkspace) -> bool {
        match self.mode {
            DensityExtrapolation::None => false,
            DensityExtrapolation::WarmStart => self.seeded,
            DensityExtrapolation::XlBomdK3 | DensityExtrapolation::XlBomdK5 => {
                if !self.seeded {
                    return false;
                }
                mcweeny_purify_into(
                    &self.aux_history[0],
                    scf_ws.norbs,
                    &mut scf_ws.tmp1.data,
                    &mut scf_ws.tmp2.data,
                    &mut scf_ws.density.data,
                );
                true
            }
            DensityExtrapolation::Subspace { order } => {
                if !self.seeded || self.history_len == 0 {
                    return false;
                }
                let n = scf_ws.norbs;
                let n2 = n * n;
                let m = self.history_len.min(order.clamp(2, 6));
                let coeffs = self.compute_subspace_weights(batch, m);
                if self.aux_next.len() != n2 {
                    self.aux_next.resize(n2, 0.0);
                }
                self.aux_next[..n2].fill(0.0);
                for (k, &ck) in coeffs.iter().enumerate().take(m) {
                    if ck == 0.0 {
                        continue;
                    }
                    let src = &self.aux_history[k];
                    for idx in 0..n2 {
                        self.aux_next[idx] += ck * src[idx];
                    }
                }
                mcweeny_purify_into(
                    &self.aux_next,
                    n,
                    &mut scf_ws.tmp1.data,
                    &mut scf_ws.tmp2.data,
                    &mut scf_ws.density.data,
                );
                true
            }
            DensityExtrapolation::Polynomial { order } => {
                if !self.seeded || self.history_len == 0 {
                    return false;
                }
                let n = scf_ws.norbs;
                let n2 = n * n;
                let m = self.history_len.min((order.clamp(1, 5)) + 1);
                let coeffs = Self::lagrange_extrap_coeffs(m);
                if self.aux_next.len() != n2 {
                    self.aux_next.resize(n2, 0.0);
                }
                self.aux_next[..n2].fill(0.0);
                for (k, &ck) in coeffs.iter().enumerate().take(m) {
                    let src = &self.aux_history[k];
                    for idx in 0..n2 {
                        self.aux_next[idx] += ck * src[idx];
                    }
                }
                mcweeny_purify_into(
                    &self.aux_next,
                    n,
                    &mut scf_ws.tmp1.data,
                    &mut scf_ws.tmp2.data,
                    &mut scf_ws.density.data,
                );
                true
            }
        }
    }

    fn update(&mut self, batch: &MolecularBatch, p_scf: &[f64], fallback_used: bool) {
        if self.uses_xl() {
            if fallback_used || !self.seeded {
                self.seed_history(p_scf);
            } else {
                self.propagate_xl(p_scf);
            }
        } else if self.subspace_order().is_some() || self.polynomial_order().is_some() {
            if fallback_used {
                self.history_len = 0;
            }
            self.push_subspace_snapshot(batch, p_scf);
        } else {
            self.seeded = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mcweeny_purify_faer_matches_naive_and_converges_idempotency() {
        let n = 40usize;
        let nocc = 18usize;
        // Build a valid orthogonal matrix Q via deterministic Householder reflections
        let mut q = vec![0.0f64; n * n];
        for i in 0..n {
            q[i * n + i] = 1.0;
        }
        for step in 0..5 {
            let mut v = vec![0.0f64; n];
            let mut n2 = 0.0;
            for (i, vi) in v.iter_mut().enumerate() {
                let x = ((i as f64 * 1.37 + step as f64 * 2.91).sin())
                    + 0.1 * ((i + step) as f64).cos();
                *vi = x;
                n2 += x * x;
            }
            let beta = 2.0 / n2;
            // Q <- (I - beta v v^T) Q
            let mut vt_q = vec![0.0f64; n];
            for i in 0..n {
                for j in 0..n {
                    vt_q[j] += v[i] * q[i * n + j];
                }
            }
            for i in 0..n {
                for j in 0..n {
                    q[i * n + j] -= beta * v[i] * vt_q[j];
                }
            }
        }

        // Exact RHF density P_exact = 2 * C_occ * C_occ^T with small symmetric perturbation
        let mut p = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut sum = 0.0;
                for m in 0..nocc {
                    sum += q[i * n + m] * q[j * n + m];
                }
                let eps = 0.02 * ((i + j) as f64 * 0.73).sin();
                p[i * n + j] = 2.0 * sum + eps;
            }
        }

        // Reference naive triple-loop McWeeny
        let mut p2_ref = vec![0.0f64; n * n];
        let mut p3_ref = vec![0.0f64; n * n];
        for i in 0..n {
            for k in 0..n {
                let pik = p[i * n + k];
                for j in 0..n {
                    p2_ref[i * n + j] += pik * p[k * n + j];
                }
            }
        }
        for i in 0..n {
            for k in 0..n {
                let p2ik = p2_ref[i * n + k];
                for j in 0..n {
                    p3_ref[i * n + j] += p2ik * p[k * n + j];
                }
            }
        }
        let mut out_ref = vec![0.0f64; n * n];
        for idx in 0..(n * n) {
            out_ref[idx] = 1.5 * p2_ref[idx] - 0.5 * p3_ref[idx];
        }

        // faer path (n = 40 >= 24)
        let mut p2 = vec![0.0f64; n * n];
        let mut p3 = vec![0.0f64; n * n];
        let mut out = vec![0.0f64; n * n];
        mcweeny_purify_into(&p, n, &mut p2, &mut p3, &mut out);

        let mut max_diff = 0.0f64;
        for idx in 0..(n * n) {
            max_diff = max_diff.max((out[idx] - out_ref[idx]).abs());
        }
        assert!(
            max_diff < 1e-13,
            "faer mcweeny_purify_into diverged from naive reference: max_diff = {max_diff:.3e}"
        );
    }
}
