//! Fast $\mathrm{Cl}(3,0)$ Local-Frame Analytical Transverse + Radial `dcart` Pair Gradients.
//!
//! Licensed under the Apache License, Version 2.0 (the "License").
//!
//! # Mathematical Formulation
//! For any diatomic pair $(A, B)$ with $\Delta\mathbf{r} = \mathbf{r}_B - \mathbf{r}_A$,
//! $r = \|\Delta\mathbf{r}\|$, and unit axis $\hat{\mathbf{u}} = \Delta\mathbf{r}/r$:
//! 1. Construct a right-handed orthonormal orbital frame $U(\hat{\mathbf{u}}) \in SO(1) \oplus SO(3) \oplus SO(5)$
//!    from a $\mathrm{Cl}(3,0)$ rotor aligning $\mathbf{e}_3 \mapsto \hat{\mathbf{u}}$.
//! 2. Transform ONLY the tiny frozen density subblocks $(P_{AA}, P_{BB}, P_{AB})$ into the
//!    canonical $+z$ diatomic frame (`A` at `(0,0,0)`, `B` at `(0,0,+r)`).
//! 3. Evaluate the strictly two-center z-axis interaction energy and local pair Fock matrix
//!    at just **2 radial points** $r \pm \delta$ (`ZERO` 3D integral rotations, `ZERO` 1-center terms,
//!    `ZERO` heap allocations; direct 34-entry `ri[0..22]` contraction for $sp$–$sp$ pairs).
//! 4. Extract the exact radial gradient $g_z^{\text{loc}} = -(E(r+\delta) - E(r-\delta))/(2\delta)$
//!    and the **exact analytical transverse gradients** via the $\mathfrak{so}(3) \cong \mathrm{Cl}_2(3,0)$
//!    angular-momentum Lie-algebra generators $J_x, J_y$ acting on $P_{\text{loc}}$:
//!    $$g_x^{\text{loc}} = +\frac{1}{r}\operatorname{Tr}\!\bigl(F_{\text{loc}}^{\text{pair}} [J_y, P_{\text{loc}}]\bigr), \qquad g_y^{\text{loc}} = -\frac{1}{r}\operatorname{Tr}\!\bigl(F_{\text{loc}}^{\text{pair}} [J_x, P_{\text{loc}}]\bigr)$$
//! 5. Rotate `(g_x^loc, g_y^loc, g_z^loc)` back into global Cartesian coordinates via `[e1, e2, e3]`.

use crate::constants::codata2018::{
    BOHR_RADIUS_ANGSTROMS as A0_BOHR, EV_ANGSTROM_FACTOR, HARTREE_TO_EV as EV_HARTREE,
};
use crate::integrals::d_orbitals::{DOrbitalRotation3D, INDDD, INDDP, INDPP};
use crate::integrals::multipoles::{
    DerivedMultipoleParams, DiatomicRotation3D, compute_22_multipoles,
    compute_electron_nuclear_attraction,
};
use crate::integrals::overlap::compute_diatomic_overlap_matrix_9x9;
use crate::parameters::{ParameterModel, SemiEmpiricalElementParams};
use crate::types::{AlignedMatrix, MolecularBatch};
use std::sync::LazyLock;

/// Constant $+z$ axis rotation for $sp$ electron-nuclear attractions (`p = [[0,0,1],[1,0,0],[0,1,0]]`).
static Z_AXIS_SP_ROT: LazyLock<DiatomicRotation3D> =
    LazyLock::new(|| DiatomicRotation3D::new_classic(0.0, 0.0, 1.0, 1.0));

/// Constant $+z$ axis rotation for $spd$ d-orbital pairs (`(0,0,+1)`).
static Z_AXIS_D_ROT: LazyLock<DOrbitalRotation3D> =
    LazyLock::new(|| DOrbitalRotation3D::new_classic(0.0, 0.0, 1.0, 1.0));

/// Exact 34 non-zero two-center $sp$–$sp$ integrals along the $+z$ internuclear axis:
/// `(i, j, k, l, ri_idx)` in `[0: s, 1: px, 2: py, 3: pz]` order (`i >= j`, `k >= l`).
///
/// Eliminates `rotate_multipoles_to_w`, `w[100]` zero-padding, and heap allocation completely.
const Z_AXIS_SP_INTEGRALS: [(usize, usize, usize, usize, usize); 34] = [
    // (s, s) on A
    (0, 0, 0, 0, 0),
    (0, 0, 3, 0, 4),
    (0, 0, 3, 3, 10),
    (0, 0, 1, 1, 11),
    (0, 0, 2, 2, 11),
    // (pz, s) on A
    (3, 0, 0, 0, 1),
    (3, 0, 3, 0, 5),
    (3, 0, 3, 3, 12),
    (3, 0, 1, 1, 13),
    (3, 0, 2, 2, 13),
    // (pz, pz) on A
    (3, 3, 0, 0, 2),
    (3, 3, 3, 0, 7),
    (3, 3, 3, 3, 15),
    (3, 3, 1, 1, 17),
    (3, 3, 2, 2, 17),
    // (px, s) and (pz, px) on A
    (1, 0, 1, 0, 6),
    (1, 0, 3, 1, 14),
    (3, 1, 1, 0, 9),
    (3, 1, 3, 1, 19),
    // (px, px) on A
    (1, 1, 0, 0, 3),
    (1, 1, 3, 0, 8),
    (1, 1, 3, 3, 16),
    (1, 1, 1, 1, 18),
    (1, 1, 2, 2, 20),
    // (py, s) and (pz, py) on A
    (2, 0, 2, 0, 6),
    (2, 0, 3, 2, 14),
    (3, 2, 2, 0, 9),
    (3, 2, 3, 2, 19),
    // (py, px) on A
    (2, 1, 2, 1, 21),
    // (py, py) on A
    (2, 2, 0, 0, 3),
    (2, 2, 3, 0, 8),
    (2, 2, 3, 3, 16),
    (2, 2, 1, 1, 20),
    (2, 2, 2, 2, 18),
];

/// Build right-handed orthonormal orbital frame `[e1, e2, e3]` (`e3 = u`) and optional $5 \times 5$
/// $d$-orbital rotation matrix `u_d` in `[dx2-y2, dxz, dz2, dyz, dxy]` order.
#[inline]
fn build_pair_cl3_frame(
    dx: f64,
    dy: f64,
    dz: f64,
    r: f64,
    need_d: bool,
) -> ([[f64; 3]; 3], [[f64; 5]; 5]) {
    #[cfg(feature = "versor")]
    {
        use versorc_math::rotor_basis::Cl3Rotor;
        if !need_d {
            // Algebraic zero-sqrt fast path for sp-sp pairs (97%+ of organic/peptide pairs)
            let p_rot = Cl3Rotor::mopac_p_from_vec_with_r(dx, dy, dz, r);
            // mopac_p_from_vec_with_r returns [e3, e1, e2]; reorder to [e1, e2, e3]
            return ([p_rot[1], p_rot[2], p_rot[0]], [[0.0; 5]; 5]);
        }
        // Single fused Cl3Rotor frame guarantees strict SO(2) azimuthal consistency between
        // L=1 (p) and L=2 (d) with zero sqrt across all orientations (including dz == 0 and uz -> -1).
        let (p_rot, d_mopac) = Cl3Rotor::mopac_pd_from_vec_with_r(dx, dy, dz, r);
        let u_p = [p_rot[1], p_rot[2], p_rot[0]];
        let u_d = [d_mopac[3], d_mopac[1], d_mopac[0], d_mopac[2], d_mopac[4]];
        (u_p, u_d)
    }
    #[cfg(not(feature = "versor"))]
    {
        let rot = DiatomicRotation3D::new_classic(dx, dy, dz, r);
        let u_p = [rot.p[1], rot.p[2], rot.p[0]];
        if !need_d {
            return (u_p, [[0.0; 5]; 5]);
        }
        let rot_d = DOrbitalRotation3D::new_classic(dx, dy, dz, r);
        let dm = rot_d.d;
        let u_d = [dm[3], dm[1], dm[0], dm[2], dm[4]];
        (u_p, u_d)
    }
}

/// Rotate an $n \times n$ atomic block $M$ ($n \in \{1, 4, 9\}$): $M_{\text{loc}} = U M U^T$.
#[inline]
fn rotate_onsite_density(
    m: &[[f64; 9]; 9],
    n: usize,
    u_p: &[[f64; 3]; 3],
    u_d: &[[f64; 5]; 5],
) -> [[f64; 9]; 9] {
    let mut out = [[0.0f64; 9]; 9];
    out[0][0] = m[0][0];
    if n == 1 {
        return out;
    }

    // Build compact block-diagonal U on stack
    let mut u = [[0.0f64; 9]; 9];
    u[0][0] = 1.0;
    for r in 0..3 {
        for c in 0..3 {
            u[1 + r][1 + c] = u_p[r][c];
        }
    }
    if n >= 9 {
        for r in 0..5 {
            for c in 0..5 {
                u[4 + r][4 + c] = u_d[r][c];
            }
        }
    }

    let mut tmp = [[0.0f64; 9]; 9];
    for r in 0..n {
        for c in 0..n {
            let mut s = 0.0;
            for k in 0..n {
                s += u[r][k] * m[k][c];
            }
            tmp[r][c] = s;
        }
    }
    for r in 0..n {
        for c in 0..n {
            let mut s = 0.0;
            for k in 0..n {
                s += tmp[r][k] * u[c][k];
            }
            out[r][c] = s;
        }
    }
    out
}

/// Rotate an $n_A \times n_B$ diatomic density block: $M_{\text{loc}} = U_A M U_B^T$.
#[inline]
fn rotate_pair_density(
    m: &[[f64; 9]; 9],
    na: usize,
    nb: usize,
    u_p: &[[f64; 3]; 3],
    u_d: &[[f64; 5]; 5],
) -> [[f64; 9]; 9] {
    let mut out = [[0.0f64; 9]; 9];
    if na == 1 && nb == 1 {
        out[0][0] = m[0][0];
        return out;
    }

    let nmax = na.max(nb);
    let mut u = [[0.0f64; 9]; 9];
    u[0][0] = 1.0;
    if nmax >= 4 {
        for r in 0..3 {
            for c in 0..3 {
                u[1 + r][1 + c] = u_p[r][c];
            }
        }
    }
    if nmax >= 9 {
        for r in 0..5 {
            for c in 0..5 {
                u[4 + r][4 + c] = u_d[r][c];
            }
        }
    }

    let mut tmp = [[0.0f64; 9]; 9];
    for r in 0..na {
        for c in 0..nb {
            let mut s = 0.0;
            for k in 0..na {
                s += u[r][k] * m[k][c];
            }
            tmp[r][c] = s;
        }
    }
    for r in 0..na {
        for c in 0..nb {
            let mut s = 0.0;
            for k in 0..nb {
                s += tmp[r][k] * u[c][k];
            }
            out[r][c] = s;
        }
    }
    out
}

/// Apply sparse antisymmetric angular-momentum generator $J_y$ (rotation about $+y$) or $J_x$
/// (rotation about $+x$) on the left of a matrix `m` (`rows x cols`): returns `J * m`.
///
/// Basis ordering: `[0: s, 1: px, 2: py, 3: pz, 4: dx2-y2, 5: dxz, 6: dz2, 7: dyz, 8: dxy]`.
#[inline]
fn apply_j_left(m: &[[f64; 9]; 9], rows: usize, cols: usize, axis_y: bool) -> [[f64; 9]; 9] {
    const SQ3: f64 = 1.7320508075688772;
    let mut out = [[0.0f64; 9]; 9];
    if rows <= 1 {
        return out;
    }
    if axis_y {
        // J_y on p: (px, pz) = +1, (pz, px) = -1
        for c in 0..cols {
            out[1][c] = m[3][c];
            out[3][c] = -m[1][c];
        }
        // J_y on d: (0,1)=+1, (1,0)=-1, (1,2)=+sq3, (2,1)=-sq3, (3,4)=-1, (4,3)=+1 (offset +4)
        if rows >= 9 {
            for c in 0..cols {
                out[4][c] = m[5][c];
                out[5][c] = -m[4][c] + SQ3 * m[6][c];
                out[6][c] = -SQ3 * m[5][c];
                out[7][c] = -m[8][c];
                out[8][c] = m[7][c];
            }
        }
    } else {
        // J_x on p: (py, pz) = -1, (pz, py) = +1
        for c in 0..cols {
            out[2][c] = -m[3][c];
            out[3][c] = m[2][c];
        }
        // J_x on d: (0,3)=+1, (3,0)=-1, (1,4)=+1, (4,1)=-1, (2,3)=+sq3, (3,2)=-sq3 (offset +4)
        if rows >= 9 {
            for c in 0..cols {
                out[4][c] = m[7][c];
                out[5][c] = m[8][c];
                out[6][c] = SQ3 * m[7][c];
                out[7][c] = -m[4][c] - SQ3 * m[6][c];
                out[8][c] = -m[5][c];
            }
        }
    }
    out
}

/// Apply $J^T = -J$ on the right of `m` (`rows x cols`): `(m * J^T)[r][c] = sum_l m[r][l] * J[c][l]`.
#[inline]
fn apply_jt_right(m: &[[f64; 9]; 9], rows: usize, cols: usize, axis_y: bool) -> [[f64; 9]; 9] {
    const SQ3: f64 = 1.7320508075688772;
    let mut out = [[0.0f64; 9]; 9];
    if cols <= 1 {
        return out;
    }
    if axis_y {
        for r in 0..rows {
            out[r][1] = m[r][3];
            out[r][3] = -m[r][1];
        }
        if cols >= 9 {
            for r in 0..rows {
                out[r][4] = m[r][5];
                out[r][5] = -m[r][4] + SQ3 * m[r][6];
                out[r][6] = -SQ3 * m[r][5];
                out[r][7] = -m[r][8];
                out[r][8] = m[r][7];
            }
        }
    } else {
        for r in 0..rows {
            out[r][2] = -m[r][3];
            out[r][3] = m[r][2];
        }
        if cols >= 9 {
            for r in 0..rows {
                out[r][4] = m[r][7];
                out[r][5] = m[r][8];
                out[r][6] = SQ3 * m[r][7];
                out[r][7] = -m[r][4] - SQ3 * m[r][6];
                out[r][8] = -m[r][5];
            }
        }
    }
    out
}

/// Evaluate exact Lie-algebra rotational trace $\operatorname{Tr}(F_{\text{loc}}^{\text{pair}} [J, P_{\text{loc}}])$
/// $= 2 \operatorname{Tr}(F_{\text{loc}}^{\text{pair}} (J P_{\text{loc}}))$.
#[inline]
#[allow(clippy::too_many_arguments)]
fn trace_f_comm_j(
    na: usize,
    nb: usize,
    f_aa: &[[f64; 9]; 9],
    f_bb: &[[f64; 9]; 9],
    f_ab: &[[f64; 9]; 9],
    p_aa: &[[f64; 9]; 9],
    p_bb: &[[f64; 9]; 9],
    p_ab: &[[f64; 9]; 9],
    axis_y: bool,
) -> f64 {
    let mut tr = 0.0f64;

    if na > 1 {
        let j_paa = apply_j_left(p_aa, na, na, axis_y);
        for i in 0..na {
            for j in 0..na {
                tr += f_aa[i][j] * j_paa[i][j];
            }
        }
    }
    if nb > 1 {
        let j_pbb = apply_j_left(p_bb, nb, nb, axis_y);
        for k in 0..nb {
            for l in 0..nb {
                tr += f_bb[k][l] * j_pbb[k][l];
            }
        }
    }
    if na > 1 || nb > 1 {
        let j_pab = apply_j_left(p_ab, na, nb, axis_y);
        let pab_jt = apply_jt_right(p_ab, na, nb, axis_y);
        for i in 0..na {
            for k in 0..nb {
                tr += f_ab[i][k] * (j_pab[i][k] + pab_jt[i][k]);
            }
        }
    }

    2.0 * tr
}

type Block9 = [[f64; 9]; 9];
type ZAxisPairEval = ([f64; 3], Block9, Block9, Block9);

/// Evaluate strictly two-center NDDO pair energy and local pair Fock blocks `(f_aa, f_bb, f_ab)`
/// along the $+z$-axis (`Atom A` at `(0,0,0)`, `Atom B` at `(0,0,+r)`), with zero heap allocations.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn eval_z_axis_nddo_pair(
    za: u8,
    zb: u8,
    na: usize,
    nb: usize,
    elem_a: &SemiEmpiricalElementParams,
    elem_b: &SemiEmpiricalElementParams,
    params_a: &DerivedMultipoleParams,
    params_b: &DerivedMultipoleParams,
    model: &dyn ParameterModel,
    r_ang: f64,
    p_aa: &Block9,
    p_bb: &Block9,
    p_ab: &Block9,
) -> ZAxisPairEval {
    let e_core = model.pair_core_repulsion(r_ang, elem_a, elem_b);

    // 1. Two-center resonance H_ab along (0, 0, +r)
    let mut h_ab = [[0.0f64; 9]; 9];
    if r_ang <= 20.0 {
        let mut s_mat = [[0.0f64; 9]; 9];
        compute_diatomic_overlap_matrix_9x9(
            za, zb, na, nb, elem_a, elem_b, 0.0, 0.0, r_ang, r_ang, &mut s_mat,
        );
        let beta_a = [
            elem_a.betas,
            elem_a.betap,
            elem_a.betap,
            elem_a.betap,
            elem_a.betad,
            elem_a.betad,
            elem_a.betad,
            elem_a.betad,
            elem_a.betad,
        ];
        let beta_b = [
            elem_b.betas,
            elem_b.betap,
            elem_b.betap,
            elem_b.betap,
            elem_b.betad,
            elem_b.betad,
            elem_b.betad,
            elem_b.betad,
            elem_b.betad,
        ];
        for i in 0..na {
            for k in 0..nb {
                h_ab[i][k] = 0.5 * (beta_a[i] + beta_b[k]) * s_mat[i][k];
            }
        }
    }

    // 2. Local 22 sp-multipoles (+ optional PM7 feathering)
    let (mut ri, _gab) = compute_22_multipoles(params_a, params_b, r_ang);
    if model.use_feathering() {
        const TRUNC_1: f64 = 7.0;
        const TRUNC_2: f64 = 0.22;
        let const_val = if r_ang < TRUNC_1 {
            let dr = r_ang - TRUNC_1;
            1.0 - (-dr * dr * TRUNC_2).exp()
        } else {
            0.0
        };
        let point = EV_ANGSTROM_FACTOR / r_ang;
        for (k, val) in ri.iter_mut().enumerate() {
            match k {
                0 | 2 | 3 | 10 | 11 | 15 | 16 | 17 | 18 | 20 => {
                    *val = *val * const_val + (1.0 - const_val) * point;
                }
                _ => {
                    *val *= const_val;
                }
            }
        }
    }

    let mut h_aa = [[0.0f64; 9]; 9];
    let mut h_bb = [[0.0f64; 9]; 9];
    let mut g_aa = [[0.0f64; 9]; 9];
    let mut g_bb = [[0.0f64; 9]; 9];
    let mut g_ab = [[0.0f64; 9]; 9];

    if na <= 4 && nb <= 4 {
        // Fast sp-sp zero-rotation path (97%+ of peptide pairs)
        let mut e1b = [0.0f64; 10];
        let mut e2a = [0.0f64; 10];
        compute_electron_nuclear_attraction(
            na,
            nb,
            params_a,
            params_b,
            elem_a.core_charge,
            elem_b.core_charge,
            r_ang,
            &Z_AXIS_SP_ROT,
            &mut e1b,
            &mut e2a,
            model.use_feathering(),
        );
        for i in 0..na {
            for j in 0..=i {
                let v = e1b[(i * (i + 1)) / 2 + j];
                h_aa[i][j] = v;
                h_aa[j][i] = v;
            }
        }
        for k in 0..nb {
            for l in 0..=k {
                let v = e2a[(k * (k + 1)) / 2 + l];
                h_bb[k][l] = v;
                h_bb[l][k] = v;
            }
        }

        // Direct contraction over the exact 34 non-zero +z-axis integrals
        if na == 1 && nb == 1 {
            let w0 = ri[0];
            g_aa[0][0] = w0 * p_bb[0][0];
            g_bb[0][0] = w0 * p_aa[0][0];
            g_ab[0][0] = -0.5 * w0 * p_ab[0][0];
        } else {
            for &(i, j, k, l, ri_idx) in &Z_AXIS_SP_INTEGRALS {
                if i >= na || k >= nb {
                    continue;
                }
                let val = ri[ri_idx];
                let aa = if i == j { 1.0 } else { 2.0 };
                let bb = if k == l { 1.0 } else { 2.0 };

                let ta = bb * val * p_bb[k][l];
                g_aa[i][j] += ta;
                if i != j {
                    g_aa[j][i] += ta;
                }
                let tb = aa * val * p_aa[i][j];
                g_bb[k][l] += tb;
                if k != l {
                    g_bb[l][k] += tb;
                }

                let ex = val * aa * bb * 0.125;
                g_ab[i][k] -= ex * p_ab[j][l];
                g_ab[i][l] -= ex * p_ab[j][k];
                g_ab[j][k] -= ex * p_ab[i][l];
                g_ab[j][l] -= ex * p_ab[i][k];
            }
        }
    } else {
        // d-orbital pair along +z axis (zero heap allocations, precomputed Z_AXIS_D_ROT)
        let r_bohr = r_ang / A0_BOHR;
        let rot_d = &*Z_AXIS_D_ROT;

        let (po_a, ddp_a) = match model.get_d_element_params(za) {
            Some(dp) => (dp.po, dp.ddp),
            None => {
                let mut po = [0.0f64; 10];
                let mut ddp = [0.0f64; 7];
                po[1] = params_a.po[0];
                po[2] = params_a.po[1];
                po[3] = params_a.po[2];
                po[7] = params_a.po[0];
                po[9] = params_a.po[0];
                ddp[2] = params_a.dd;
                ddp[3] = params_a.qq * 2.0f64.sqrt();
                (po, ddp)
            }
        };
        let (po_b, ddp_b) = match model.get_d_element_params(zb) {
            Some(dp) => (dp.po, dp.ddp),
            None => {
                let mut po = [0.0f64; 10];
                let mut ddp = [0.0f64; 7];
                po[1] = params_b.po[0];
                po[2] = params_b.po[1];
                po[3] = params_b.po[2];
                po[7] = params_b.po[0];
                po[9] = params_b.po[0];
                ddp[2] = params_b.dd;
                ddp[3] = params_b.qq * 2.0f64.sqrt();
                (po, ddp)
            }
        };

        let r2 = r_bohr * r_bohr;
        let ssi = (po_a[9] + po_b[1]).powi(2);
        let ssj = (po_b[9] + po_a[1]).powi(2);
        let mut cored = [[0.0f64; 2]; 10];
        cored[0][0] = -elem_b.core_charge * EV_HARTREE / (r2 + ssj).sqrt();
        cored[0][1] = -elem_a.core_charge * EV_HARTREE / (r2 + ssi).sqrt();

        const PXY: [f64; 7] = [1.0, -0.5, -0.5, 0.5, 0.25, 0.25, 0.5];
        if za >= 3 {
            let ppj = (po_b[9] + po_a[7]).powi(2);
            let da = ddp_a[2];
            let twoqa = 2.0 * (ddp_a[3] / 2.0f64.sqrt());
            let adj = (po_a[2] + po_b[9]).powi(2);
            let aqj = (po_a[3] + po_b[9]).powi(2);
            let xj = [
                r2 + ppj,
                r2 + aqj,
                (r_bohr + da).powi(2) + adj,
                (r_bohr - da).powi(2) + adj,
                (r_bohr - twoqa).powi(2) + aqj,
                (r_bohr + twoqa).powi(2) + aqj,
                r2 + twoqa * twoqa + aqj,
            ];
            let mut t = [0.0f64; 7];
            for k in 0..7 {
                t[k] = PXY[k] / xj[k].sqrt();
            }
            cored[1][0] = -elem_b.core_charge * (t[2] + t[3]) * EV_HARTREE;
            cored[2][0] = -elem_b.core_charge * (t[0] + t[1] + t[4] + t[5]) * EV_HARTREE;
            cored[3][0] = -elem_b.core_charge * (t[0] + t[1] + t[6]) * EV_HARTREE;
        }
        if zb >= 3 {
            let ppi = (po_a[9] + po_b[7]).powi(2);
            let db = ddp_b[2];
            let twoqb = 2.0 * (ddp_b[3] / 2.0f64.sqrt());
            let adi = (po_b[2] + po_a[9]).powi(2);
            let aqi = (po_b[3] + po_a[9]).powi(2);
            let xi = [
                r2 + ppi,
                r2 + aqi,
                (r_bohr + db).powi(2) + adi,
                (r_bohr - db).powi(2) + adi,
                (r_bohr - twoqb).powi(2) + aqi,
                (r_bohr + twoqb).powi(2) + aqi,
                r2 + twoqb * twoqb + aqi,
            ];
            let mut t = [0.0f64; 7];
            for k in 0..7 {
                t[k] = PXY[k] / xi[k].sqrt();
            }
            cored[1][1] = elem_a.core_charge * (t[2] + t[3]) * EV_HARTREE;
            cored[2][1] = -elem_a.core_charge * (t[0] + t[1] + t[4] + t[5]) * EV_HARTREE;
            cored[3][1] = -elem_a.core_charge * (t[0] + t[1] + t[6]) * EV_HARTREE;
        }

        let mut rep = [0.0f64; 492];
        #[cfg(feature = "versor")]
        crate::integrals::d_orbitals::compute_reppd2_versor(
            na,
            nb,
            r_bohr,
            &ri,
            &po_a,
            &ddp_a,
            &po_b,
            &ddp_b,
            elem_a.core_charge,
            elem_b.core_charge,
            &mut rep,
            &mut cored,
            model.use_feathering(),
        );
        #[cfg(not(feature = "versor"))]
        crate::integrals::d_orbitals::compute_reppd2(
            na,
            nb,
            r_bohr,
            &ri,
            &po_a,
            &ddp_a,
            &po_b,
            &ddp_b,
            elem_a.core_charge,
            elem_b.core_charge,
            &mut rep,
            &mut cored,
            model.use_feathering(),
        );

        if model.use_feathering() {
            let const_val = if r_ang < 7.0 {
                let dr = r_ang - 7.0;
                1.0 - (-dr * dr * 0.22).exp()
            } else {
                0.0
            };
            let point_b = -(EV_HARTREE / r_bohr) * elem_b.core_charge;
            cored[0][0] = cored[0][0] * const_val + (1.0 - const_val) * point_b;
            cored[1][0] *= const_val;
            cored[2][0] = cored[2][0] * const_val + (1.0 - const_val) * point_b;
            cored[3][0] = cored[3][0] * const_val + (1.0 - const_val) * point_b;
            cored[4][0] *= const_val;
            cored[5][0] *= const_val;
            cored[6][0] = cored[6][0] * const_val + (1.0 - const_val) * point_b;
            cored[7][0] *= const_val;
            cored[8][0] = cored[8][0] * const_val + (1.0 - const_val) * point_b;
            cored[9][0] = cored[9][0] * const_val + (1.0 - const_val) * point_b;

            let point_a = -(EV_HARTREE / r_bohr) * elem_a.core_charge;
            cored[0][1] = cored[0][1] * const_val + (1.0 - const_val) * point_a;
            cored[1][1] *= const_val;
            cored[2][1] = cored[2][1] * const_val + (1.0 - const_val) * point_a;
            cored[3][1] = cored[3][1] * const_val + (1.0 - const_val) * point_a;
            cored[4][1] *= const_val;
            cored[5][1] *= const_val;
            cored[6][1] = cored[6][1] * const_val + (1.0 - const_val) * point_a;
            cored[7][1] *= const_val;
            cored[8][1] = cored[8][1] * const_val + (1.0 - const_val) * point_a;
            cored[9][1] = cored[9][1] * const_val + (1.0 - const_val) * point_a;
        }

        let mut ww = [0.0f64; 2025];
        #[cfg(feature = "versor")]
        crate::integrals::d_orbitals::tx_rotatd_versor(na, nb, &rep, rot_d, &mut ww);
        #[cfg(not(feature = "versor"))]
        {
            let mut logv = [[false; 45]; 45];
            let mut v = [[0.0f64; 45]; 45];
            crate::integrals::d_orbitals::tx(na, nb, &rep, &mut logv, &mut v, rot_d);
            crate::integrals::d_orbitals::rotatd_step2(na, nb, &v, &logv, rot_d, &mut ww);
        }

        if model.use_feathering() {
            let has_valence_d_a = crate::integrals::d_orbitals::get_iod(za) > 0;
            let has_valence_d_b = crate::integrals::d_orbitals::get_iod(zb) > 0;
            crate::integrals::d_orbitals::apply_pm7_d_correction(
                na,
                nb,
                has_valence_d_a,
                has_valence_d_b,
                &mut ww,
                &mut cored,
            );
        }

        for i in 0..na {
            for j in 0..=i {
                let val = if i == 0 && j == 0 {
                    cored[0][0]
                } else if i < 4 && j == 0 {
                    rot_d.sp[0][i - 1] * cored[1][0]
                } else if i < 4 && j < 4 {
                    let ipp = INDPP[i - 1][j - 1] - 1;
                    cored[2][0] * rot_d.pp[ipp][0][0]
                        + cored[3][0] * (rot_d.pp[ipp][1][1] + rot_d.pp[ipp][2][2])
                } else if i >= 4 && j == 0 {
                    rot_d.sd[0][i - 4] * cored[4][0]
                } else if i >= 4 && j < 4 {
                    let idp = INDDP[i - 4][j - 1] - 1;
                    cored[5][0] * rot_d.dp[idp][0][0]
                        + cored[7][0] * (rot_d.dp[idp][1][1] + rot_d.dp[idp][2][2])
                } else {
                    let idd = INDDD[i - 4][j - 4] - 1;
                    cored[6][0] * rot_d.d_d[idd][0][0]
                        + cored[8][0] * (rot_d.d_d[idd][1][1] + rot_d.d_d[idd][2][2])
                        + cored[9][0] * (rot_d.d_d[idd][3][3] + rot_d.d_d[idd][4][4])
                };
                h_aa[i][j] = val;
                h_aa[j][i] = val;
            }
        }
        for i in 0..nb {
            for j in 0..=i {
                let val = if i == 0 && j == 0 {
                    cored[0][1]
                } else if i < 4 && j == 0 {
                    rot_d.sp[0][i - 1] * cored[1][1]
                } else if i < 4 && j < 4 {
                    let ipp = INDPP[i - 1][j - 1] - 1;
                    cored[2][1] * rot_d.pp[ipp][0][0]
                        + cored[3][1] * (rot_d.pp[ipp][1][1] + rot_d.pp[ipp][2][2])
                } else if i >= 4 && j == 0 {
                    rot_d.sd[0][i - 4] * cored[4][1]
                } else if i >= 4 && j < 4 {
                    let idp = INDDP[i - 4][j - 1] - 1;
                    cored[5][1] * rot_d.dp[idp][0][0]
                        + cored[7][1] * (rot_d.dp[idp][1][1] + rot_d.dp[idp][2][2])
                } else {
                    let idd = INDDD[i - 4][j - 4] - 1;
                    cored[6][1] * rot_d.d_d[idd][0][0]
                        + cored[8][1] * (rot_d.d_d[idd][1][1] + rot_d.d_d[idd][2][2])
                        + cored[9][1] * (rot_d.d_d[idd][3][3] + rot_d.d_d[idd][4][4])
                };
                h_bb[i][j] = val;
                h_bb[j][i] = val;
            }
        }

        let mut kr = 0usize;
        for i in 0..na {
            for j in 0..=i {
                let aa = if i == j { 1.0 } else { 2.0 };
                for k in 0..nb {
                    for l in 0..=k {
                        let bb = if k == l { 1.0 } else { 2.0 };
                        let val = ww[kr];
                        kr += 1;
                        if val == 0.0 {
                            continue;
                        }
                        let ta = bb * val * p_bb[k][l];
                        g_aa[i][j] += ta;
                        if i != j {
                            g_aa[j][i] += ta;
                        }
                        let tb = aa * val * p_aa[i][j];
                        g_bb[k][l] += tb;
                        if k != l {
                            g_bb[l][k] += tb;
                        }
                        let ex = val * aa * bb * 0.125;
                        g_ab[i][k] -= ex * p_ab[j][l];
                        g_ab[i][l] -= ex * p_ab[j][k];
                        g_ab[j][k] -= ex * p_ab[i][l];
                        g_ab[j][l] -= ex * p_ab[i][k];
                    }
                }
            }
        }
    }

    // 3. Assemble strictly two-center local Fock blocks F = H + G and separated energy components
    // (e_core, e_h, e_g) so (e_plus - e_minus) subtracts each term BEFORE huge +e_core / -e_h cancellation.
    let mut f_aa = [[0.0f64; 9]; 9];
    let mut f_bb = [[0.0f64; 9]; 9];
    let mut f_ab = [[0.0f64; 9]; 9];
    let mut e_h = 0.0f64;
    let mut e_g = 0.0f64;

    for i in 0..na {
        for j in 0..na {
            f_aa[i][j] = h_aa[i][j] + g_aa[i][j];
            e_h += p_aa[i][j] * h_aa[i][j];
            e_g += 0.5 * p_aa[i][j] * g_aa[i][j];
        }
    }
    for k in 0..nb {
        for l in 0..nb {
            f_bb[k][l] = h_bb[k][l] + g_bb[k][l];
            e_h += p_bb[k][l] * h_bb[k][l];
            e_g += 0.5 * p_bb[k][l] * g_bb[k][l];
        }
    }
    for i in 0..na {
        for k in 0..nb {
            f_ab[i][k] = h_ab[i][k] + g_ab[i][k];
            e_h += 2.0 * p_ab[i][k] * h_ab[i][k];
            e_g += p_ab[i][k] * g_ab[i][k];
        }
    }

    ([e_core, e_h, e_g], f_aa, f_bb, f_ab)
}

/// Evaluate exact RHF NDDO pair Cartesian gradient $\nabla_A E_{AB}$ (eV / Å) using the
/// $\mathrm{Cl}(3,0)$ local diatomic frame + exact analytical Lie-algebra transverse derivatives
/// and 2-point z-axis radial derivative (zero 3D integral rotations, zero heap allocations).
#[allow(clippy::too_many_arguments)]
pub fn eval_rhf_pair_gradient_nddo_local_cl3(
    a: usize,
    b: usize,
    batch: &MolecularBatch,
    model: &dyn ParameterModel,
    density: &AlignedMatrix<f64>,
    delta: f64,
    inv_2delta: f64,
) -> [f64; 3] {
    let za = batch.atomic_numbers[a];
    let zb = batch.atomic_numbers[b];
    let (elem_a, elem_b) = match (model.get_element(za), model.get_element(zb)) {
        (Some(ea), Some(eb)) => (ea, eb),
        _ => return [0.0; 3],
    };

    let dx = batch.x[b] - batch.x[a];
    let dy = batch.y[b] - batch.y[a];
    let dz = batch.z[b] - batch.z[a];
    let r2 = dx * dx + dy * dy + dz * dz;
    if r2 < 1e-18 {
        return [0.0; 3];
    }
    let r = r2.sqrt();

    let na = batch.basis_types[a].num_orbitals();
    let nb = batch.basis_types[b].num_orbitals();
    let off_a = batch.orbital_offsets[a];
    let off_b = batch.orbital_offsets[b];

    // 1. Build Cl3Rotor right-handed frame [e1, e2, e3] with e3 = (r_B - r_A) / r
    let need_d = na >= 9 || nb >= 9;
    let ([e1, e2, e3], u_d) = build_pair_cl3_frame(dx, dy, dz, r, need_d);
    let u_p = [e1, e2, e3];

    // 2. Extract and rotate frozen density blocks ONCE into canonical +z frame
    let mut p_aa_g = [[0.0f64; 9]; 9];
    let mut p_bb_g = [[0.0f64; 9]; 9];
    let mut p_ab_g = [[0.0f64; 9]; 9];
    for i in 0..na {
        for (j, cell) in p_aa_g[i].iter_mut().enumerate().take(na) {
            *cell = density.get(off_a + i, off_a + j);
        }
        for (k, cell) in p_ab_g[i].iter_mut().enumerate().take(nb) {
            *cell = density.get(off_a + i, off_b + k);
        }
    }
    for (k, row) in p_bb_g.iter_mut().enumerate().take(nb) {
        for (l, cell) in row.iter_mut().enumerate().take(nb) {
            *cell = density.get(off_b + k, off_b + l);
        }
    }

    let p_aa = rotate_onsite_density(&p_aa_g, na, &u_p, &u_d);
    let p_bb = rotate_onsite_density(&p_bb_g, nb, &u_p, &u_d);
    let p_ab = rotate_pair_density(&p_ab_g, na, nb, &u_p, &u_d);

    let params_a = DerivedMultipoleParams::from_element(&elem_a);
    let params_b = DerivedMultipoleParams::from_element(&elem_b);

    // Smooth curvature-matched radial step h(r) = min(6e-6 * (1 + (0.35*r)^4), 1e-4) A:
    // keeps O(h^2) truncation < 9e-8 on stiff covalent/1-3 bonds (r <= 2.5 A) while keeping
    // 1/h floating-point cancellation < 1e-8 per pair across 100+ long-range Coulomb pairs.
    let _ = (delta, inv_2delta);
    let r_scaled = 0.35 * r;
    let r_s2 = r_scaled * r_scaled;
    let delta_r = (6.0e-6 * (1.0 + r_s2 * r_s2)).min(1.0e-4);
    let inv_2delta_r = 0.5 / delta_r;

    // 3. Evaluate z-axis pair energy and local pair Fock at r + delta_r and r - delta_r (2 evals, zero 3D rotation)
    let (e_plus, f_aa_p, f_bb_p, f_ab_p) = eval_z_axis_nddo_pair(
        za,
        zb,
        na,
        nb,
        &elem_a,
        &elem_b,
        &params_a,
        &params_b,
        model,
        r + delta_r,
        &p_aa,
        &p_bb,
        &p_ab,
    );
    let (e_minus, f_aa_m, f_bb_m, f_ab_m) = eval_z_axis_nddo_pair(
        za,
        zb,
        na,
        nb,
        &elem_a,
        &elem_b,
        &params_a,
        &params_b,
        model,
        r - delta_r,
        &p_aa,
        &p_bb,
        &p_ab,
    );

    // Radial gradient on atom A along +e3 (moving A by +dz decreases r by dz).
    // Subtract core, 1-electron, and 2-electron energies separately before summing to avoid
    // catastrophic cancellation of opposing O(500 eV) long-range Coulomb terms.
    let de = (e_plus[0] - e_minus[0]) + (e_plus[1] - e_minus[1]) + (e_plus[2] - e_minus[2]);
    let g_z_loc = -de * inv_2delta_r;

    // 4. Exact analytical transverse gradients from Lie-algebra commutators Tr(F_loc [J_{x,y}, P_loc])
    let (g_x_loc, g_y_loc) = if na > 1 || nb > 1 {
        let mut f_aa = [[0.0f64; 9]; 9];
        let mut f_bb = [[0.0f64; 9]; 9];
        let mut f_ab = [[0.0f64; 9]; 9];
        for i in 0..na {
            for j in 0..na {
                f_aa[i][j] = 0.5 * (f_aa_p[i][j] + f_aa_m[i][j]);
            }
            for k in 0..nb {
                f_ab[i][k] = 0.5 * (f_ab_p[i][k] + f_ab_m[i][k]);
            }
        }
        for k in 0..nb {
            for l in 0..nb {
                f_bb[k][l] = 0.5 * (f_bb_p[k][l] + f_bb_m[k][l]);
            }
        }
        let inv_r = 1.0 / r;
        let tr_y = trace_f_comm_j(na, nb, &f_aa, &f_bb, &f_ab, &p_aa, &p_bb, &p_ab, true);
        let tr_x = trace_f_comm_j(na, nb, &f_aa, &f_bb, &f_ab, &p_aa, &p_bb, &p_ab, false);
        (tr_y * inv_r, -tr_x * inv_r)
    } else {
        (0.0, 0.0)
    };

    // 5. Rotate local force vector back to global Cartesian coordinates
    [
        g_x_loc * e1[0] + g_y_loc * e2[0] + g_z_loc * e3[0],
        g_x_loc * e1[1] + g_y_loc * e2[1] + g_z_loc * e3[1],
        g_x_loc * e1[2] + g_y_loc * e2[2] + g_z_loc * e3[2],
    ]
}
