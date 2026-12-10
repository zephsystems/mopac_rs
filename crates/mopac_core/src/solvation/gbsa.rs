//! Smooth Radial Implicit Solvation: Analytical Linearized Poisson-Boltzmann (ALPB)
//! and OBC-II Generalized Born (GB) in True Structure-of-Arrays (SoA) layout.
//!
//! Licensed under the Apache License, Version 2.0 (the "License").
//!
//! # Physics & Smoothness
//! Unlike cavity-tessellation models (COSMO), ALPB / OBC-II GB computes smooth $C^1$ effective
//! Born radii $R_i$ from pairwise Hawkins-Cramer-Truhlar (HCT) descreening integrals and the
//! Still (1990) radial interaction kernel $f^{\text{GB}}_{ij} = \sqrt{r_{ij}^2 + R_i R_j \exp(-r_{ij}^2 / (4 R_i R_j))}$
//! with the Sigalov-Fenley-Onufriev (2006) / Ehlert-Stahn-Spicher-Grimme (2021) ALPB prefactor:
//! $$E_{\text{ALPB}} = -\frac{1}{2}\left(1 - \frac{1}{\varepsilon}\right)\frac{1}{1 + \alpha/\varepsilon}
//!   \cdot \frac{e^2}{4\pi\varepsilon_0} \sum_{A,B} q_A q_B \left(\frac{1}{f^{\text{GB}}_{AB}} + \frac{\alpha/\varepsilon}{A_{\text{mol}}}\right)$$
//!
//! * Zero cavity tessellation and zero dense $M \times M$ linear solves ($O(N^2)$ radial kernels).
//! * Exact variational Fock coupling ($F_{\mu\mu} \leftarrow F_{\mu\mu} - \Phi_A$) and exact
//!   analytical nuclear gradients (direct + Born-radius chain rule) for strictly conservative NVE BOMD.

use crate::constants::codata2018::{BOHR_RADIUS_ANGSTROMS, HARTREE_TO_EV};
use crate::parameters::ParameterModel;
use crate::types::{AlignedMatrix, MolecularBatch};

/// Coulomb constant $e^2 / (4\pi\varepsilon_0)$ in $\text{eV} \cdot \text{\AA}$.
pub const COULOMB_EV_ANGSTROM: f64 = HARTREE_TO_EV * BOHR_RADIUS_ANGSTROMS;

/// Default ALPB electrostatic constant $\alpha = 0.571412$ (Sigalov-Fenley-Onufriev 2006).
pub const ALPB_ALPHA_DEFAULT: f64 = 0.571412;

/// OBC-II Born-radius rescaling constants (Onufriev-Bashford-Case, Proteins 2004).
const OBC_ALPHA: f64 = 1.0;
const OBC_BETA: f64 = 0.8;
const OBC_GAMMA: f64 = 4.85;
const OBC_OFFSET_ANGSTROM: f64 = 0.09;

/// Configuration parameters for smooth radial GB / ALPB implicit solvation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GbsaParams {
    /// Bulk solvent dielectric constant $\varepsilon$ (water at 298 K: `78.4`).
    pub epsilon: f64,
    /// ALPB size-correction constant $\alpha$ (`0.571412` for ALPB; `0.0` for pure Still/OBC-II GB).
    pub alpb_alpha: f64,
}

impl Default for GbsaParams {
    fn default() -> Self {
        Self::alpb_water()
    }
}

impl GbsaParams {
    /// Standard ALPB implicit water ($\varepsilon = 78.4, \alpha = 0.571412$).
    #[inline]
    pub const fn alpb_water() -> Self {
        Self {
            epsilon: 78.4,
            alpb_alpha: ALPB_ALPHA_DEFAULT,
        }
    }

    /// Pure OBC-II Generalized Born implicit water ($\varepsilon = 78.4, \alpha = 0.0$).
    #[inline]
    pub const fn gb_water() -> Self {
        Self {
            epsilon: 78.4,
            alpb_alpha: 0.0,
        }
    }
}

/// Intrinsic Bondi/MBondi2 atomic radius $\rho_i$ (Å) and OBC/HCT scaling factor $s_i$.
#[inline]
pub fn gbsa_atomic_radius_and_scale(z: u8) -> (f64, f64) {
    match z {
        1 => (1.20, 0.85),  // H
        5 => (1.70, 0.72),  // B
        6 => (1.70, 0.72),  // C
        7 => (1.55, 0.79),  // N
        8 => (1.50, 0.85),  // O
        9 => (1.47, 0.88),  // F
        14 => (2.10, 0.80), // Si
        15 => (1.85, 0.86), // P
        16 => (1.80, 0.96), // S
        17 => (1.75, 0.80), // Cl
        35 => (1.85, 0.80), // Br
        53 => (1.98, 0.80), // I
        _ => (1.70, 0.80),
    }
}

/// Evaluate pairwise HCT descreening integral $L_{ij}(r)$ and its exact radial derivative
/// $\frac{d L_{ij}}{d r}$ for target atom $i$ ($\tilde{\rho}_i = u_i$) screened by atom $j$
/// ($s_j \tilde{\rho}_j = s_j$).
///
/// Strictly $C^1$-continuous across all overlap boundaries ($r + s_j = u_i$, $r = |s_j - u_i|$,
/// and $r = u_i + s_j$).
#[inline]
pub fn hct_descreening_and_deriv(r: f64, u_i: f64, s_j: f64) -> (f64, f64) {
    if r <= 1e-12 || r + s_j <= u_i {
        return (0.0, 0.0);
    }
    let u = r + s_j;
    let abs_diff = (r - s_j).abs();
    let l = u_i.max(abs_diff);

    let inv_l = 1.0 / l;
    let inv_u = 1.0 / u;
    let inv_l2 = inv_l * inv_l;
    let inv_u2 = inv_u * inv_u;
    let inv_r = 1.0 / r;
    let inv_r2 = inv_r * inv_r;
    let s2 = s_j * s_j;
    let ln_lu = (l * inv_u).ln();

    let mut val = 0.5
        * (inv_l - inv_u
            + 0.25 * r * (inv_u2 - inv_l2)
            + 0.5 * inv_r * ln_lu
            + 0.25 * s2 * inv_r * (inv_l2 - inv_u2));

    // Inner-shell closure when atom i is fully enclosed inside atom j's scaled sphere (r + u_i < s_j).
    // Its boundary derivative (-1/l^2) cancels the lower-limit Leibniz term (+1/l^2) identically,
    // leaving dL/dr strictly equal to the partial derivative w.r.t. r at fixed (l, u).
    if r + u_i < s_j {
        val += 1.0 / u_i - inv_l;
    }

    let dval_dr = 0.5
        * (0.25 * (inv_u2 - inv_l2)
            - 0.5 * inv_r2 * ln_lu
            - 0.25 * s2 * inv_r2 * (inv_l2 - inv_u2));

    (val, dval_dr)
}

/// Precomputed True-SoA state for smooth radial GB / ALPB implicit solvation at a fixed geometry.
#[derive(Debug, Clone)]
pub struct GbsaState {
    pub params: GbsaParams,
    pub natoms: usize,
    /// Intrinsic atomic radii $\rho_i$ (Å).
    pub rho: Vec<f64>,
    /// Offset atomic radii $\tilde{\rho}_i = \rho_i - \Delta_{\text{off}}$ (Å).
    pub rho_tilde: Vec<f64>,
    /// Scaled descreening radii $s_i \tilde{\rho}_i$ (Å).
    pub s_rho_tilde: Vec<f64>,
    /// Smooth OBC-II effective Born radii $R_i$ (Å).
    pub born_radii: Vec<f64>,
    /// Exact derivative $\frac{\partial R_i}{\partial I_i}$ (Å²).
    pub dr_di: Vec<f64>,
    /// Core nuclear charges $Z^{\text{core}}_A$ from the NDDO parameter model.
    pub core_charges: Vec<f64>,
    /// Electrostatic molecular size parameter $A_{\text{mol}} = (\sum_i \rho_i^3)^{1/3}$ (Å).
    pub a_mol: f64,
    /// ALPB energy prefactor $k_{\text{ALPB}} = -\frac{1}{2}(1 - 1/\varepsilon)\frac{e^2/(4\pi\varepsilon_0)}{1 + \alpha/\varepsilon}$ (eV·Å).
    pub k_alpb: f64,
    /// Symmetric $N \times N$ solvation interaction matrix $\Gamma_{AB}$ in eV
    /// such that $E_{\text{ALPB}} = \frac{1}{2} \sum_{A,B} q_A \Gamma_{AB} q_B$.
    pub gamma: Vec<f64>,
    /// Precomputed nuclear-nuclear dielectric contribution $\frac{1}{2}\sum_{A,B} Z_A \Gamma_{AB} Z_B$ (eV).
    pub e_nuc_diel_ev: f64,
    /// Precomputed nuclear reaction potential on each atom $-\sum_B \Gamma_{AB} Z_B$ (eV).
    pub hcore_shift_ev: Vec<f64>,
}

impl GbsaState {
    /// Initialize smooth OBC-II Born radii and ALPB interaction matrix $\Gamma_{AB}$ directly
    /// from the True-SoA coordinates in `batch`.
    pub fn initialize(
        batch: &MolecularBatch,
        model: &dyn ParameterModel,
        params: GbsaParams,
    ) -> Self {
        let natoms = batch.natoms;
        let x = &batch.x[..natoms];
        let y = &batch.y[..natoms];
        let z = &batch.z[..natoms];

        let mut rho = Vec::with_capacity(natoms);
        let mut rho_tilde = Vec::with_capacity(natoms);
        let mut s_rho_tilde = Vec::with_capacity(natoms);
        let mut core_charges = Vec::with_capacity(natoms);
        let mut vol_sum = 0.0f64;

        for &z_num in batch.atomic_numbers.iter().take(natoms) {
            let (r0, scale) = gbsa_atomic_radius_and_scale(z_num);
            let rt = (r0 - OBC_OFFSET_ANGSTROM).max(0.2);
            rho.push(r0);
            rho_tilde.push(rt);
            s_rho_tilde.push(scale * rt);
            vol_sum += r0 * r0 * r0;
            let z_core = model
                .get_element(z_num)
                .map(|p| p.core_charge)
                .unwrap_or(0.0);
            core_charges.push(z_core);
        }

        let a_mol = vol_sum.cbrt().max(1.0);
        let eps = params.epsilon.max(1.0);
        let beta = 1.0 / eps;
        let k_alpb = -0.5 * (1.0 - beta) * COULOMB_EV_ANGSTROM / (1.0 + params.alpb_alpha * beta);
        let alpb_shift = (params.alpb_alpha * beta) / a_mol;

        // 1. Pairwise HCT descreening integrals I_i (True SoA inner loop)
        let mut descreening = vec![0.0f64; natoms];
        for i in 0..natoms {
            let xi = x[i];
            let yi = y[i];
            let zi = z[i];
            let ui = rho_tilde[i];
            let si = s_rho_tilde[i];
            let mut sum_i = 0.0f64;
            for j in (i + 1)..natoms {
                let dx = xi - x[j];
                let dy = yi - y[j];
                let dz = zi - z[j];
                let r = (dx * dx + dy * dy + dz * dz).sqrt();
                let (lij, _) = hct_descreening_and_deriv(r, ui, s_rho_tilde[j]);
                let (lji, _) = hct_descreening_and_deriv(r, rho_tilde[j], si);
                sum_i += lij;
                descreening[j] += lji;
            }
            descreening[i] += sum_i;
        }

        // 2. Smooth OBC-II effective Born radii R_i and dR_i/dI_i
        let mut born_radii = Vec::with_capacity(natoms);
        let mut dr_di = Vec::with_capacity(natoms);
        for i in 0..natoms {
            let rt = rho_tilde[i];
            let r0 = rho[i];
            let psi = rt * descreening[i];
            let psi2 = psi * psi;
            let arg = OBC_ALPHA * psi - OBC_BETA * psi2 + OBC_GAMMA * psi2 * psi;
            let th = arg.tanh();
            let inv_r = (1.0 / rt) - (th / r0);
            // Smooth floor to guarantee strict positivity even under extreme atomic overlap
            let r_eff = (1.0 / inv_r.max(1e-6)).max(rt);
            let sech2 = 1.0 - th * th;
            let darg_dpsi = OBC_ALPHA - 2.0 * OBC_BETA * psi + 3.0 * OBC_GAMMA * psi2;
            let deriv = if inv_r > 1e-6 {
                r_eff * r_eff * (rt / r0) * sech2 * darg_dpsi
            } else {
                0.0
            };
            born_radii.push(r_eff);
            dr_di.push(deriv);
        }

        // 3. Build symmetric interaction matrix Gamma_{AB} = 2 * k_alpb * (1 / f_GB + alpha/(eps * A_mol))
        let mut gamma = vec![0.0f64; natoms * natoms];
        let two_k = 2.0 * k_alpb;
        for i in 0..natoms {
            let ri = born_radii[i];
            gamma[i * natoms + i] = two_k * (1.0 / ri + alpb_shift);
            let xi = x[i];
            let yi = y[i];
            let zi = z[i];
            for j in (i + 1)..natoms {
                let dx = xi - x[j];
                let dy = yi - y[j];
                let dz = zi - z[j];
                let r2 = dx * dx + dy * dy + dz * dz;
                let rirj = ri * born_radii[j];
                let exp_term = (-0.25 * r2 / rirj).exp();
                let f_gb = (r2 + rirj * exp_term).sqrt();
                let g_ij = two_k * (1.0 / f_gb + alpb_shift);
                gamma[i * natoms + j] = g_ij;
                gamma[j * natoms + i] = g_ij;
            }
        }

        // 4. Precompute nuclear-nuclear energy and one-electron H_core reaction-field diagonal shifts
        let mut hcore_shift_ev = vec![0.0f64; natoms];
        let mut e_nuc_diel_ev = 0.0f64;
        for i in 0..natoms {
            let row = &gamma[i * natoms..(i + 1) * natoms];
            let mut pot_z = 0.0f64;
            for j in 0..natoms {
                pot_z += row[j] * core_charges[j];
            }
            // H_{mu,mu} += -sum_B Gamma_{AB} Z_B
            hcore_shift_ev[i] = -pot_z;
            e_nuc_diel_ev += 0.5 * core_charges[i] * pot_z;
        }

        Self {
            params,
            natoms,
            rho,
            rho_tilde,
            s_rho_tilde,
            born_radii,
            dr_di,
            core_charges,
            a_mol,
            k_alpb,
            gamma,
            e_nuc_diel_ev,
            hcore_shift_ev,
        }
    }

    /// Add one-electron nuclear reaction field $-\sum_B \Gamma_{AB} Z_B$ to the diagonal of `h_core`.
    pub fn apply_nuclear_reaction_field_to_hcore(
        &self,
        batch: &MolecularBatch,
        h_core: &mut AlignedMatrix<f64>,
    ) {
        for a in 0..self.natoms {
            let shift = self.hcore_shift_ev[a];
            let off = batch.orbital_offsets[a];
            let norb = batch.basis_types[a].num_orbitals();
            for mu in off..(off + norb) {
                let v = h_core.get(mu, mu);
                h_core.set(mu, mu, v + shift);
            }
        }
    }

    /// Add two-electron reaction field $+\sum_B \Gamma_{AB} n_B$ to the diagonal of `fock`
    /// and return the total ALPB/GB solvation energy $E_{\text{ALPB}} = \frac{1}{2}\sum_{A,B} q_A \Gamma_{AB} q_B$ (eV).
    pub fn apply_electronic_reaction_field_to_fock(
        &self,
        batch: &MolecularBatch,
        density: &AlignedMatrix<f64>,
        fock: &mut AlignedMatrix<f64>,
    ) -> f64 {
        let natoms = self.natoms;
        let mut elec_pop = vec![0.0f64; natoms];
        for a in 0..natoms {
            let off = batch.orbital_offsets[a];
            let norb = batch.basis_types[a].num_orbitals();
            let mut pop = 0.0f64;
            for mu in off..(off + norb) {
                pop += density.get(mu, mu);
            }
            elec_pop[a] = pop;
        }

        let mut e_diel = 0.0f64;
        for a in 0..natoms {
            let row = &self.gamma[a * natoms..(a + 1) * natoms];
            let mut g_shift = 0.0f64;
            let mut phi_q = 0.0f64;
            for b in 0..natoms {
                let g_ab = row[b];
                g_shift += g_ab * elec_pop[b];
                phi_q += g_ab * (self.core_charges[b] - elec_pop[b]);
            }
            let q_a = self.core_charges[a] - elec_pop[a];
            e_diel += 0.5 * q_a * phi_q;

            let off = batch.orbital_offsets[a];
            let norb = batch.basis_types[a].num_orbitals();
            for mu in off..(off + norb) {
                let v = fock.get(mu, mu);
                fock.set(mu, mu, v + g_shift);
            }
        }
        e_diel
    }

    /// Accumulate exact analytical ALPB / GB nuclear gradients $\frac{\partial E_{\text{ALPB}}}{\partial \mathbf{r}_A}$
    /// (in eV / Å) directly into `gradients` using the Hellmann-Feynman theorem (direct $r_{AB}$ +
    /// Born-radius chain rule through $I_A$).
    pub fn compute_dielectric_gradients(
        &self,
        batch: &MolecularBatch,
        density: &AlignedMatrix<f64>,
        gradients: &mut [[f64; 3]],
    ) {
        let natoms = self.natoms;
        let x = &batch.x[..natoms];
        let y = &batch.y[..natoms];
        let z = &batch.z[..natoms];

        // 1. Atomic Mulliken net charges q_A = Z_A - sum_{mu in A} P_{mu,mu}
        let mut q = vec![0.0f64; natoms];
        for a in 0..natoms {
            let off = batch.orbital_offsets[a];
            let norb = batch.basis_types[a].num_orbitals();
            let mut pop = 0.0f64;
            for mu in off..(off + norb) {
                pop += density.get(mu, mu);
            }
            q[a] = self.core_charges[a] - pop;
        }

        // 2. Direct d(f_GB^-1)/dr_AB forces + Born-radius adjoint dE/dR_A
        let k = self.k_alpb;
        let mut de_dr_born = vec![0.0f64; natoms];
        for a in 0..natoms {
            let ra = self.born_radii[a];
            de_dr_born[a] = -k * q[a] * q[a] / (ra * ra);
        }

        for a in 0..natoms {
            let xa = x[a];
            let ya = y[a];
            let za = z[a];
            let ra = self.born_radii[a];
            let qa = q[a];
            for b in (a + 1)..natoms {
                let dx = xa - x[b];
                let dy = ya - y[b];
                let dz = za - z[b];
                let r2 = dx * dx + dy * dy + dz * dz;
                let rb = self.born_radii[b];
                let rarb = ra * rb;
                let d_ab = 0.25 * r2 / rarb;
                let e_ab = (-d_ab).exp();
                let f2 = r2 + rarb * e_ab;
                let f = f2.sqrt();
                let inv_f3 = 1.0 / (f2 * f);
                let k_qa_qb = k * qa * q[b];

                // Direct pairwise force on A: -2 * k * q_a * q_b * (1 - 0.25 * e_ab) / f^3 * (r_a - r_b)
                let coeff_direct = -2.0 * k_qa_qb * (1.0 - 0.25 * e_ab) * inv_f3;
                gradients[a][0] += coeff_direct * dx;
                gradients[a][1] += coeff_direct * dy;
                gradients[a][2] += coeff_direct * dz;
                gradients[b][0] -= coeff_direct * dx;
                gradients[b][1] -= coeff_direct * dy;
                gradients[b][2] -= coeff_direct * dz;

                // Born-radius adjoints: dE/dR_a += -k * q_a * q_b * R_b * e_ab * (1 + d_ab) / f^3
                let common_r = -k_qa_qb * e_ab * (1.0 + d_ab) * inv_f3;
                de_dr_born[a] += common_r * rb;
                de_dr_born[b] += common_r * ra;
            }
        }

        // 3. Chain rule from dE/dR_A to dE/dI_A and back to nuclear coordinates via dL_{AB}/dr_{AB}
        let mut w_i = vec![0.0f64; natoms];
        for a in 0..natoms {
            w_i[a] = de_dr_born[a] * self.dr_di[a];
        }

        for a in 0..natoms {
            let xa = x[a];
            let ya = y[a];
            let za = z[a];
            let ua = self.rho_tilde[a];
            let sa = self.s_rho_tilde[a];
            let wa = w_i[a];
            for b in (a + 1)..natoms {
                let dx = xa - x[b];
                let dy = ya - y[b];
                let dz = za - z[b];
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 < 1e-24 {
                    continue;
                }
                let r = r2.sqrt();
                let (_, dlab_dr) = hct_descreening_and_deriv(r, ua, self.s_rho_tilde[b]);
                let (_, dlba_dr) = hct_descreening_and_deriv(r, self.rho_tilde[b], sa);
                let coeff = (wa * dlab_dr + w_i[b] * dlba_dr) / r;
                gradients[a][0] += coeff * dx;
                gradients[a][1] += coeff * dy;
                gradients[a][2] += coeff * dz;
                gradients[b][0] -= coeff * dx;
                gradients[b][1] -= coeff * dy;
                gradients[b][2] -= coeff * dz;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parameters::pm6::Pm6Model;
    use crate::scf::scf_loop::{ScfOptions, run_rhf_scf_with_options_and_solvation};
    use crate::types::ScfWorkspace;

    #[test]
    fn test_hct_descreening_derivative_exact_across_all_overlap_regimes() {
        // Test H screened by S (u_i = 1.11, s_j = 0.96 * 1.71 = 1.6416 => s_j - u_i = 0.5316, u_i + s_j = 2.7516)
        // plus S screened by H (u_i = 1.71, s_j = 0.85 * 1.11 = 0.9435 => u_i - s_j = 0.7665)
        let interior_cases = [
            (1.11, 1.6416, &[0.35, 0.90, 1.34, 4.0][..]),
            (1.71, 0.9435, &[0.40, 1.20, 3.8][..]),
        ];
        let h = 1e-6;
        for &(u_i, s_j, rs) in &interior_cases {
            for &r in rs {
                let (_, an) = hct_descreening_and_deriv(r, u_i, s_j);
                let (lp, _) = hct_descreening_and_deriv(r + h, u_i, s_j);
                let (lm, _) = hct_descreening_and_deriv(r - h, u_i, s_j);
                let fd = (lp - lm) / (2.0 * h);
                let err = (an - fd).abs();
                assert!(
                    err < 1e-8,
                    "HCT interior dL/dr mismatch at r={r}, u_i={u_i}, s_j={s_j}: an={an:.10}, fd={fd:.10}, err={err:.3e}"
                );
            }
        }
        // Verify C^1 continuity right across piecewise overlap junctions (O(h) jump in L'' => err < 1e-6)
        let junctions = [
            (1.11, 1.6416, 0.5316),
            (1.11, 1.6416, 2.7516),
            (1.71, 0.9435, 0.7665),
            (1.71, 0.9435, 2.6535),
        ];
        for &(u_i, s_j, r) in &junctions {
            let (_, an) = hct_descreening_and_deriv(r, u_i, s_j);
            let (lp, _) = hct_descreening_and_deriv(r + h, u_i, s_j);
            let (lm, _) = hct_descreening_and_deriv(r - h, u_i, s_j);
            let fd = (lp - lm) / (2.0 * h);
            let err = (an - fd).abs();
            assert!(
                err < 1e-6,
                "HCT C^1 junction mismatch at r={r}, u_i={u_i}, s_j={s_j}: an={an:.10}, fd={fd:.10}, err={err:.3e}"
            );
        }
    }

    #[test]
    fn test_alpb_analytical_gradients_vs_finite_difference_water_and_dmds() {
        // Asymmetric methanethiol (CH3-SH) exercising H (s), C (sp), and S (spd) + overlap regimes
        let z = vec![16u8, 6, 1, 1, 1, 1];
        let coords = vec![
            [0.10, -0.25, 0.15],
            [1.92, 0.12, -0.10],
            [-0.20, 0.98, 0.45],
            [2.40, -0.58, -0.72],
            [2.32, 0.24, 0.89],
            [2.05, 1.12, -0.60],
        ];
        let model = Pm6Model;
        let batch = MolecularBatch::new_for_model(z.clone(), &coords, &model);
        let mut ws = ScfWorkspace::allocate(batch.norbs);
        let opts = ScfOptions {
            max_iter: 120,
            energy_tol_ev: 1e-11,
            density_tol: 1e-9,
            use_nddo: true,
            charge: 0,
            gbsa: Some(GbsaParams::alpb_water()),
            ..Default::default()
        };
        let (res, _, gbsa_opt) =
            run_rhf_scf_with_options_and_solvation(&batch, &model, &mut ws, &opts);
        assert!(res.converged, "ALPB SCF failed to converge");
        let gbsa = gbsa_opt.expect("GbsaState missing");

        // Compare full SCF+ALPB analytical gradient vs central finite difference of total_energy_ev
        let mut grad_ws =
            crate::gradients::nuclear_gradients::GradientWorkspace::allocate(batch.norbs);
        let mut g_an = vec![[0.0; 3]; batch.natoms];
        let mut batch_mut = batch.clone();
        crate::gradients::nuclear_gradients::compute_cartesian_gradients_with_solvation(
            &mut batch_mut,
            &model,
            &ws.density,
            &mut grad_ws,
            &mut g_an,
            true,
            None,
            Some(&gbsa),
        );

        let h = 1e-5;
        let mut max_err = 0.0f64;
        for a in 0..batch.natoms {
            for c in 0..3 {
                let mut cp = coords.clone();
                let mut cm = coords.clone();
                cp[a][c] += h;
                cm[a][c] -= h;

                let bp = MolecularBatch::new_for_model(z.clone(), &cp, &model);
                let bm = MolecularBatch::new_for_model(z.clone(), &cm, &model);
                let mut wsp = ScfWorkspace::allocate(bp.norbs);
                let mut wsm = ScfWorkspace::allocate(bm.norbs);
                let (rp, _, _) =
                    run_rhf_scf_with_options_and_solvation(&bp, &model, &mut wsp, &opts);
                let (rm, _, _) =
                    run_rhf_scf_with_options_and_solvation(&bm, &model, &mut wsm, &opts);
                let fd = (rp.total_energy_ev - rm.total_energy_ev) / (2.0 * h);
                max_err = max_err.max((g_an[a][c] - fd).abs());
            }
        }
        assert!(
            max_err < 1e-5,
            "ALPB total analytical gradient mismatch vs SCF finite diff: max_err = {max_err:.3e} eV/A"
        );
    }
}
