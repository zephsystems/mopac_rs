//! Canonical Heat of Formation and Isolated Atomic Energy Calculation.
//!
//! Licensed under the Apache License, Version 2.0 (the "License").
//! Exact mathematical formula and experimental isolated heats \Delta H_{f,\text{atom}}
//! matching OpenMOPAC v23.2.5 (`compfg.F90`, `iter.F90`, `parameters_C.F90`).

use crate::constants::codata2018::EV_TO_KCAL_MOL;
use crate::parameters::ParameterModel;

/// Compute isolated atomic energy $E_{\text{isol}}$ (eV) and isolated atom heat of formation (kcal/mol).
pub fn get_isolated_atom_energy_and_heat(z: u8, model: &dyn ParameterModel) -> (f64, f64) {
    let p = match model.get_element(z) {
        Some(param) => param,
        None => return (0.0, 0.0),
    };

    let (ios, iop, iod, eheat): (f64, f64, f64, f64) = if (1..=107).contains(&z) {
        let entry = ISOLATED_ATOM_CONFIG[(z - 1) as usize];
        (entry.1, entry.2, entry.3, entry.4)
    } else {
        (1.0, 0.0, 0.0, 0.0)
    };

    if z == 1 {
        return (p.uss, eheat);
    }

    let k: f64 = iop;
    let l: f64 = k.min(6.0 - k);
    let gssc: f64 = (ios - 1.0).max(0.0);
    let gspc: f64 = ios * k;
    let gp2c: f64 = (k * (k - 1.0)) / 2.0 + 0.5 * (l * (l - 1.0)) / 2.0;
    let gppc: f64 = -0.5 * (l * (l - 1.0)) / 2.0;
    let hspc: f64 = -k * ios * 0.5;

    let eisol = p.uss * ios
        + p.upp * iop
        + p.udd * iod
        + p.gss * gssc
        + p.gpp * gppc
        + p.gsp * gspc
        + p.gp2 * gp2c
        + p.hsp * hspc;

    (eisol, eheat)
}

/// Compute molecular binding energy (in eV) and standard heat of formation $\Delta H_f^\circ$ (in kcal/mol).
///
/// $\Delta H_f = E_{\text{bind}} \times 23.060548 \text{ kcal/(mol}\cdot\text{eV)} + \sum_A \Delta H_{f,\text{atom}}(A) + E_{\text{non-covalent}}$
pub fn compute_heat_of_formation(
    total_energy_ev: f64,
    atomic_numbers: &[u8],
    model: &dyn ParameterModel,
    non_covalent_kcal: f64,
) -> (f64, f64) {
    let mut sum_eisol = 0.0;
    let mut sum_eheat = 0.0;

    for &z in atomic_numbers {
        let (eisol, eheat) = get_isolated_atom_energy_and_heat(z, model);
        sum_eisol += eisol;
        sum_eheat += eheat;
    }

    let binding_energy_ev = total_energy_ev - sum_eisol;
    let heat_of_formation_kcal = binding_energy_ev * EV_TO_KCAL_MOL + sum_eheat + non_covalent_kcal;

    (binding_energy_ev, heat_of_formation_kcal)
}

/// Accumulates optional analytical Cartesian gradients in **kcal / (mol · Å)** for the C≡C
/// triple-bond correction and returns energy in **kcal/mol**.
fn eval_c_triple_bond_c_correction(
    batch: &crate::types::MolecularBatch,
    mut gradients_kcal: Option<&mut [[f64; 3]]>,
) -> f64 {
    const R_MIN: f64 = 1.21;
    const R_MAX: f64 = 1.33;
    const PARAM1: f64 = -5.0;
    const PARAM2: f64 = 25.0;
    const INV_WIDTH: f64 = 1.0 / (R_MAX - R_MIN);

    let mut sum = 0.0;
    for i in 0..batch.natoms {
        if batch.atomic_numbers[i] != 6 {
            continue;
        }
        for j in 0..i {
            if batch.atomic_numbers[j] != 6 {
                continue;
            }
            let dx = batch.x[i] - batch.x[j];
            let dy = batch.y[i] - batch.y[j];
            let dz = batch.z[i] - batch.z[j];
            let r = (dx * dx + dy * dy + dz * dz).sqrt();
            if r < R_MIN {
                sum += 1.0;
            } else if r < R_MAX {
                let x = (r - R_MIN) * INV_WIDTH;
                let omx = 1.0 - x;
                let x2 = x * x;
                let x3 = x2 * x;
                let omx2 = omx * omx;
                let omx3 = omx2 * omx;
                // Quintic spline C^2 transition across [1.21, 1.33] A
                let a_val = 1.0 - 10.0 * x3 + 15.0 * x3 * x - 6.0 * x3 * x2;
                let b_val = (PARAM1 + PARAM2 * x) * x3 * omx3;
                sum += a_val + b_val;
                if let Some(g) = gradients_kcal.as_deref_mut()
                    && r > 1e-12
                {
                    let da_dx = -30.0 * x2 * omx2;
                    let db_dx = PARAM2 * x3 * omx3
                        + (PARAM1 + PARAM2 * x) * 3.0 * x2 * omx2 * (1.0 - 2.0 * x);
                    let factor = 12.0 * (da_dx + db_dx) * INV_WIDTH / r;
                    let gx = factor * dx;
                    let gy = factor * dy;
                    let gz = factor * dz;
                    g[i][0] += gx;
                    g[i][1] += gy;
                    g[i][2] += gz;
                    g[j][0] -= gx;
                    g[j][1] -= gy;
                    g[j][2] -= gz;
                }
            }
        }
    }
    sum * 12.0
}

/// Empirical C#C triple bond heat of formation correction for PM6, PM7, PM8.
/// Matching OpenMOPAC `set_up_dentate.F90` lines 214-262.
pub fn compute_c_triple_bond_c_correction(batch: &crate::types::MolecularBatch) -> f64 {
    eval_c_triple_bond_c_correction(batch, None)
}

/// Analytical C#C triple-bond energy (kcal/mol) and Cartesian gradients (**kcal / (mol · Å)**).
pub fn compute_c_triple_bond_c_correction_and_gradients(
    batch: &crate::types::MolecularBatch,
    gradients_kcal: &mut [[f64; 3]],
) -> f64 {
    eval_c_triple_bond_c_correction(batch, Some(gradients_kcal))
}

fn eval_nsp2_correction(
    batch: &crate::types::MolecularBatch,
    mut gradients_kcal: Option<&mut [[f64; 3]]>,
) -> f64 {
    if !batch.atomic_numbers.contains(&7) {
        return 0.0;
    }
    let lewis = crate::mozyme::lewis::construct_lewis_structure(batch);
    let mut nbonds = vec![0usize; batch.natoms];
    let mut ligands: Vec<Vec<usize>> = vec![Vec::new(); batch.natoms];
    for bond in &lewis.bonds {
        let (a, b) = (bond.atom1, bond.atom2);
        nbonds[a] += 1;
        nbonds[b] += 1;
        ligands[a].push(b);
        ligands[b].push(a);
    }
    let unit_vec = |center: usize, lig: usize| -> ([f64; 3], f64) {
        let ux = batch.x[lig] - batch.x[center];
        let uy = batch.y[lig] - batch.y[center];
        let uz = batch.z[lig] - batch.z[center];
        let r = (ux * ux + uy * uy + uz * uz).sqrt();
        if r > 1e-12 {
            ([ux / r, uy / r, uz / r], r)
        } else {
            ([0.0, 0.0, 0.0], r)
        }
    };
    let mut correction = 0.0;
    for i in 0..batch.natoms {
        if batch.atomic_numbers[i] != 7 || nbonds[i] != 3 {
            continue;
        }
        let ls = &ligands[i];
        let n_h = ls.iter().filter(|&&k| batch.atomic_numbers[k] == 1).count();
        if n_h >= 2 {
            continue;
        }
        let (l0, l1, l2) = (ls[0], ls[1], ls[2]);
        let (e0, r0) = unit_vec(i, l0);
        let (e1, r1) = unit_vec(i, l1);
        let (e2, r2) = unit_vec(i, l2);
        if r0 <= 1e-12 || r1 <= 1e-12 || r2 <= 1e-12 {
            continue;
        }
        let c12 = (e1[0] * e2[0] + e1[1] * e2[1] + e1[2] * e2[2]).clamp(-1.0, 1.0);
        let c02 = (e0[0] * e2[0] + e0[1] * e2[1] + e0[2] * e2[2]).clamp(-1.0, 1.0);
        let c01 = (e0[0] * e1[0] + e0[1] * e1[1] + e0[2] * e1[2]).clamp(-1.0, 1.0);
        let tot = 2.0 * std::f64::consts::PI - (c12.acos() + c02.acos() + c01.acos());
        let exp_term = (-10.0 * tot).exp();
        correction += -0.5 * exp_term;

        if let Some(g) = gradients_kcal.as_deref_mut() {
            let w5 = 5.0 * exp_term;
            let mut accum_angle =
                |p: usize, q: usize, ep: [f64; 3], eq: [f64; 3], rp: f64, rq: f64, c: f64| {
                    let sin_t = (1.0 - c * c).max(0.0).sqrt();
                    if sin_t <= 1e-12 {
                        return;
                    }
                    // E = -0.5 exp(-10 tot), tot = 2*pi - sum theta => dE/dc = +5.0*exp / sin(theta)
                    let scale = w5 / sin_t;
                    for k in 0..3 {
                        let gp = scale * (eq[k] - c * ep[k]) / rp;
                        let gq = scale * (ep[k] - c * eq[k]) / rq;
                        g[p][k] += gp;
                        g[q][k] += gq;
                        g[i][k] -= gp + gq;
                    }
                };
            accum_angle(l1, l2, e1, e2, r1, r2, c12);
            accum_angle(l0, l2, e0, e2, r0, r2, c02);
            accum_angle(l0, l1, e0, e1, r0, r1, c01);
        }
    }
    correction
}

/// Molecular-mechanics correction for sp2 (trigonal-planar) nitrogen.
///
/// Direct port of OpenMOPAC `nsp2_correction` and `nsp2_atom_correction`
/// (`corrections/set_up_dentate.F90` lines 139-210), applied to PM6 only
/// (compfg.F90 line 371: `if (method_pm6 .and. N_3_present)`):
/// for every N with exactly three ligands of which fewer than two are H, add
/// `-0.5 * exp(-10 * tot)` kcal/mol, where `tot` is the deviation of the sum of
/// the three angles at N from 2π (radians) — zero for a planar sp2 nitrogen.
pub fn compute_nsp2_correction(batch: &crate::types::MolecularBatch) -> f64 {
    eval_nsp2_correction(batch, None)
}

/// Analytical sp2-nitrogen energy (kcal/mol) and Cartesian gradients (**kcal / (mol · Å)**).
pub fn compute_nsp2_correction_and_gradients(
    batch: &crate::types::MolecularBatch,
    gradients_kcal: &mut [[f64; 3]],
) -> f64 {
    eval_nsp2_correction(batch, Some(gradients_kcal))
}

/// Accumulate model-specific molecular-mechanics valence corrections (C#C for PM6/PM7 and
/// sp2 nitrogen planarity for PM6) into energy (**eV**) and optional Cartesian gradients (**eV / Å**).
pub fn apply_model_valence_corrections_and_gradients(
    batch: &crate::types::MolecularBatch,
    model_name: &str,
    gradients_ev_angstrom: Option<&mut [[f64; 3]]>,
) -> f64 {
    let is_pm6 = model_name.eq_ignore_ascii_case("PM6");
    let is_pm7 = model_name.eq_ignore_ascii_case("PM7");
    if !is_pm6 && !is_pm7 {
        return 0.0;
    }
    let has_c = batch.atomic_numbers.iter().filter(|&&z| z == 6).count() >= 2;
    let has_n = is_pm6 && batch.atomic_numbers.contains(&7);
    if !has_c && !has_n {
        return 0.0;
    }

    let inv_ev_kcal = 1.0 / EV_TO_KCAL_MOL;
    let mut e_kcal = 0.0;
    if let Some(grads_ev) = gradients_ev_angstrom {
        let mut grads_kcal = vec![[0.0f64; 3]; batch.natoms];
        if has_c {
            e_kcal += compute_c_triple_bond_c_correction_and_gradients(batch, &mut grads_kcal);
        }
        if has_n {
            e_kcal += compute_nsp2_correction_and_gradients(batch, &mut grads_kcal);
        }
        for (a, gk) in grads_kcal.iter().enumerate() {
            for c in 0..3 {
                grads_ev[a][c] += gk[c] * inv_ev_kcal;
            }
        }
    } else {
        if has_c {
            e_kcal += compute_c_triple_bond_c_correction(batch);
        }
        if has_n {
            e_kcal += compute_nsp2_correction(batch);
        }
    }
    e_kcal * inv_ev_kcal
}

/// Authentic isolated atom configurations (ios, iop, iod, eheat) for Z=1..107
/// extracted from OpenMOPAC `parameters_C.F90`.
pub const ISOLATED_ATOM_CONFIG: &[(u8, f64, f64, f64, f64)] = &[
    (1, 1.0, 0.0, 0.0, 52.102),
    (2, 2.0, 0.0, 0.0, 0.000),
    (3, 1.0, 0.0, 0.0, 38.410),
    (4, 2.0, 0.0, 0.0, 76.960),
    (5, 2.0, 1.0, 0.0, 135.700),
    (6, 2.0, 2.0, 0.0, 170.890),
    (7, 2.0, 3.0, 0.0, 113.000),
    (8, 2.0, 4.0, 0.0, 59.559),
    (9, 2.0, 5.0, 0.0, 18.890),
    (10, 0.0, 6.0, 0.0, 0.000),
    (11, 1.0, 0.0, 0.0, 25.650),
    (12, 2.0, 0.0, 0.0, 35.000),
    (13, 2.0, 1.0, 0.0, 79.490),
    (14, 2.0, 2.0, 0.0, 108.390),
    (15, 2.0, 3.0, 0.0, 75.570),
    (16, 2.0, 4.0, 0.0, 66.400),
    (17, 2.0, 5.0, 0.0, 28.990),
    (18, 0.0, 6.0, 0.0, 0.000),
    (19, 1.0, 0.0, 0.0, 21.420),
    (20, 2.0, 0.0, 0.0, 42.600),
    (21, 2.0, 0.0, 1.0, 90.300),
    (22, 2.0, 0.0, 2.0, 112.300),
    (23, 2.0, 0.0, 3.0, 122.900),
    (24, 1.0, 0.0, 5.0, 95.000),
    (25, 2.0, 0.0, 5.0, 67.700),
    (26, 2.0, 0.0, 6.0, 99.300),
    (27, 2.0, 0.0, 7.0, 102.400),
    (28, 2.0, 0.0, 8.0, 102.800),
    (29, 1.0, 0.0, 10.0, 80.700),
    (30, 2.0, 0.0, 0.0, 31.170),
    (31, 2.0, 1.0, 0.0, 65.400),
    (32, 2.0, 2.0, 0.0, 89.500),
    (33, 2.0, 3.0, 0.0, 72.300),
    (34, 2.0, 4.0, 0.0, 54.300),
    (35, 2.0, 5.0, 0.0, 26.740),
    (36, 0.0, 6.0, 0.0, 0.000),
    (37, 1.0, 0.0, 0.0, 19.600),
    (38, 2.0, 0.0, 0.0, 39.100),
    (39, 2.0, 0.0, 1.0, 101.500),
    (40, 2.0, 0.0, 2.0, 145.500),
    (41, 1.0, 0.0, 4.0, 172.400),
    (42, 1.0, 0.0, 5.0, 157.300),
    (43, 2.0, 0.0, 5.0, 162.000),
    (44, 1.0, 0.0, 7.0, 155.500),
    (45, 1.0, 0.0, 8.0, 133.000),
    (46, 0.0, 0.0, 10.0, 90.000),
    (47, 1.0, 0.0, 10.0, 68.100),
    (48, 2.0, 0.0, 0.0, 26.720),
    (49, 2.0, 1.0, 0.0, 58.000),
    (50, 2.0, 2.0, 0.0, 72.200),
    (51, 2.0, 3.0, 0.0, 63.200),
    (52, 2.0, 4.0, 0.0, 47.000),
    (53, 2.0, 5.0, 0.0, 25.517),
    (54, 0.0, 6.0, 0.0, 0.000),
    (55, 1.0, 0.0, 0.0, 18.700),
    (56, 2.0, 0.0, 0.0, 42.500),
    (57, 2.0, 0.0, 1.0, 103.011),
    (58, 2.0, 0.0, 1.0, 101.004),
    (59, 2.0, 0.0, 1.0, 84.990),
    (60, 2.0, 0.0, 1.0, 78.298),
    (61, 2.0, 0.0, 1.0, 83.174),
    (62, 2.0, 0.0, 1.0, 49.402),
    (63, 2.0, 0.0, 1.0, 41.898),
    (64, 2.0, 0.0, 1.0, 95.007),
    (65, 2.0, 0.0, 1.0, 92.902),
    (66, 2.0, 0.0, 1.0, 69.407),
    (67, 2.0, 0.0, 1.0, 71.893),
    (68, 2.0, 0.0, 1.0, 75.791),
    (69, 2.0, 0.0, 1.0, 55.500),
    (70, 2.0, 0.0, 1.0, 36.358),
    (71, 2.0, 0.0, 1.0, 102.199),
    (72, 2.0, 0.0, 2.0, 148.000),
    (73, 2.0, 0.0, 3.0, 186.900),
    (74, 1.0, 0.0, 5.0, 203.100),
    (75, 2.0, 0.0, 5.0, 185.000),
    (76, 2.0, 0.0, 6.0, 188.000),
    (77, 2.0, 0.0, 7.0, 160.000),
    (78, 1.0, 0.0, 9.0, 135.200),
    (79, 1.0, 0.0, 10.0, 88.000),
    (80, 2.0, 0.0, 0.0, 14.690),
    (81, 2.0, 1.0, 0.0, 43.550),
    (82, 2.0, 2.0, 0.0, 46.620),
    (83, 2.0, 3.0, 0.0, 50.100),
    (84, 2.0, 4.0, 0.0, 0.000),
    (85, 2.0, 5.0, 0.0, 0.000),
    (86, 0.0, 6.0, 0.0, 0.000),
    (87, 1.0, 0.0, 0.0, 0.000),
    (88, 1.0, 0.0, 0.0, 0.000),
    (89, 2.0, 0.0, 1.0, 0.000),
    (90, 4.0, 0.0, 0.0, 1674.640),
    (91, 2.0, 0.0, 0.0, 0.000),
    (92, 2.0, 0.0, 0.0, 0.000),
    (93, 2.0, 0.0, 0.0, 0.000),
    (94, 2.0, 0.0, 0.0, 0.000),
    (95, 2.0, 0.0, 0.0, 0.000),
    (96, 2.0, 0.0, 0.0, 0.000),
    (97, 2.0, 0.0, 0.0, 0.000),
    (98, 1.0, 0.0, 0.0, 0.000),
    (99, 0.0, 0.0, 0.0, 0.000),
    (100, 3.0, 0.0, 0.0, 0.000),
    (101, -3.0, 0.0, 0.0, 0.000),
    (102, 1.0, 0.0, 0.0, 207.000),
    (103, 2.0, 0.0, 0.0, 0.000),
    (104, 1.0, 0.0, 0.0, 0.000),
    (105, -2.0, 0.0, 0.0, 0.000),
    (106, -1.0, 0.0, 0.0, 0.000),
    (107, 0.0, 0.0, 0.0, 0.000),
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::MolecularBatch;

    fn central_6pt(mut f: impl FnMut(f64) -> f64, x0: f64, h: f64) -> f64 {
        let mut s = 0.0;
        for (step, w) in [
            (-3.0, -1.0),
            (-2.0, 9.0),
            (-1.0, -45.0),
            (1.0, 45.0),
            (2.0, -9.0),
            (3.0, 1.0),
        ] {
            s += w * f(x0 + step * h);
        }
        s / (60.0 * h)
    }

    #[test]
    fn c_triple_bond_c_and_nsp2_gradients_match_6pt_fd() {
        // C#C spline window (r = 1.26 A inside [1.21, 1.33])
        let mut b_cc = MolecularBatch::new(
            vec![6, 6, 1, 1],
            &[
                [0.0, 0.0, -0.63],
                [0.0, 0.0, 0.63],
                [0.0, 0.0, -1.69],
                [0.0, 0.0, 1.69],
            ],
        );
        let mut g_cc = vec![[0.0; 3]; 4];
        let e_cc = compute_c_triple_bond_c_correction_and_gradients(&b_cc, &mut g_cc);
        assert!((e_cc - compute_c_triple_bond_c_correction(&b_cc)).abs() < 1e-12);
        for i in 0..4 {
            for axis in 0..3 {
                let x0 = [b_cc.x[i], b_cc.y[i], b_cc.z[i]][axis];
                let num = central_6pt(
                    |v| {
                        [&mut b_cc.x, &mut b_cc.y, &mut b_cc.z][axis][i] = v;
                        let e = compute_c_triple_bond_c_correction(&b_cc);
                        [&mut b_cc.x, &mut b_cc.y, &mut b_cc.z][axis][i] = x0;
                        e
                    },
                    x0,
                    1e-4,
                );
                assert!(
                    (g_cc[i][axis] - num).abs() < 1e-9,
                    "C#C atom {i} axis {axis}: {} vs {num}",
                    g_cc[i][axis]
                );
            }
        }

        // Non-planar trigonal N (N-methylformamide fragment)
        let coords_n = [
            [-1.448546246, -0.244876636, 1.091815299], // C(=O)
            [-0.670056563, 0.005916557, 0.14],         // pyramidal N
            [0.326675319, 0.122563958, 0.02],          // H
            [-1.227054574, 0.089793737, -1.319967541], // C(Me)
            [-2.660450004, -0.428479088, 1.034345768], // O
        ];
        let mut b_n = MolecularBatch::new(vec![6, 7, 1, 6, 8], &coords_n);
        let mut g_n = vec![[0.0; 3]; 5];
        let e_n = compute_nsp2_correction_and_gradients(&b_n, &mut g_n);
        assert!((e_n - compute_nsp2_correction(&b_n)).abs() < 1e-12);
        for i in 0..5 {
            for axis in 0..3 {
                let x0 = [b_n.x[i], b_n.y[i], b_n.z[i]][axis];
                let num = central_6pt(
                    |v| {
                        [&mut b_n.x, &mut b_n.y, &mut b_n.z][axis][i] = v;
                        let e = compute_nsp2_correction(&b_n);
                        [&mut b_n.x, &mut b_n.y, &mut b_n.z][axis][i] = x0;
                        e
                    },
                    x0,
                    1e-4,
                );
                assert!(
                    (g_n[i][axis] - num).abs() < 1e-9,
                    "nsp2 atom {i} axis {axis}: {} vs {num}",
                    g_n[i][axis]
                );
            }
        }
    }
}
