//! Thermostats, deterministic `ChaCha8Rng` canonical sampling, and rigid-body
//! linear/angular momentum projection for Born-Oppenheimer Molecular Dynamics.
//!
//! Licensed under the Apache License, Version 2.0 (the "License").

use crate::constants::codata2018::EV_TO_KCAL_MOL;
use crate::md::engine::{AMU_VEL_SQ_TO_EV, BOLTZMANN_EV_K, DrcWorkspace, InitialVelocities};
use crate::types::MolecularBatch;
use rand_chacha::ChaCha8Rng;
use rand_core::{RngCore, SeedableRng};

/// Apply Bussi-Donadio-Parrinello (2007) Canonical Sampling through Velocity Rescaling (CSVR).
///
/// Exact canonical kinetic-energy stochastic propagation driven by deterministic `ChaCha8Rng`.
pub fn apply_csvr_thermostat(
    drc_ws: &mut DrcWorkspace,
    natoms: usize,
    n_dof: usize,
    target_temp_k: f64,
    dt_fs: f64,
    tau_fs: f64,
    rng: &mut ChaCha8Rng,
) {
    let k_cur = compute_kinetic_energy(drc_ws, natoms);
    if k_cur <= 1e-15 || target_temp_k <= 0.0 || tau_fs <= 0.0 {
        return;
    }
    let nf = n_dof as f64;
    let k_bar = 0.5 * nf * BOLTZMANN_EV_K * target_temp_k;
    let c = (-dt_fs / tau_fs).exp();

    let r1 = sample_standard_normal(rng);
    let s_chi2 = sample_chi_squared(n_dof.saturating_sub(1), rng);

    let sigma_term = (1.0 - c) * (k_bar / nf);
    let k_new =
        c * k_cur + sigma_term * (r1 * r1 + s_chi2) + 2.0 * r1 * (c * k_cur * sigma_term).sqrt();
    if k_new > 0.0 {
        let alpha = (k_new / k_cur).sqrt();
        for v in drc_ws.velocities.iter_mut().take(natoms) {
            v[0] *= alpha;
            v[1] *= alpha;
            v[2] *= alpha;
        }
    }
}

/// Apply Berendsen weak-coupling velocity rescaling (retained for OpenMOPAC DRC compatibility).
pub fn apply_berendsen_thermostat(
    drc_ws: &mut DrcWorkspace,
    natoms: usize,
    n_dof: f64,
    target_temp_k: f64,
    dt_fs: f64,
    tau_fs: f64,
) {
    let current_kin_ev = compute_kinetic_energy(drc_ws, natoms);
    let current_temp = (2.0 * current_kin_ev) / (n_dof * BOLTZMANN_EV_K);
    if current_temp > 1e-6 && tau_fs > 0.0 {
        let lambda_sq = 1.0 + (dt_fs / tau_fs) * (target_temp_k / current_temp - 1.0);
        if lambda_sq > 0.0 {
            let lambda = lambda_sq.sqrt();
            for v in drc_ws.velocities.iter_mut().take(natoms) {
                for c in v.iter_mut() {
                    *c *= lambda;
                }
            }
        }
    }
}

/// Draw uniform `f64` in `(0, 1]` from deterministic `ChaCha8Rng`.
#[inline]
pub(crate) fn next_uniform_open01(rng: &mut ChaCha8Rng) -> f64 {
    let u = rng.next_u64() >> 11;
    ((u as f64) + 0.5) * (1.0 / 9007199254740992.0)
}

/// Draw exact standard normal variate $\mathcal{N}(0, 1)$ via Box-Muller using `ChaCha8Rng`.
#[inline]
pub(crate) fn sample_standard_normal(rng: &mut ChaCha8Rng) -> f64 {
    let u1 = next_uniform_open01(rng);
    let u2 = next_uniform_open01(rng);
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// Draw exact $\chi^2_k$ variate (sum of squares of $k$ independent $\mathcal{N}(0, 1)$ variates).
/// Uses direct summation for $k \le 16$ and exact Marsaglia-Tsang Gamma sampling for $k > 16$.
pub(crate) fn sample_chi_squared(k: usize, rng: &mut ChaCha8Rng) -> f64 {
    if k == 0 {
        return 0.0;
    }
    if k <= 16 {
        let mut sum = 0.0;
        for _ in 0..k {
            let z = sample_standard_normal(rng);
            sum += z * z;
        }
        return sum;
    }
    // Exact Marsaglia & Tsang (2000) Gamma(alpha = k / 2, scale = 2) for alpha >= 1
    let alpha = 0.5 * (k as f64);
    let d = alpha - (1.0 / 3.0);
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let x = sample_standard_normal(rng);
        let v_cbrt = 1.0 + c * x;
        if v_cbrt <= 0.0 {
            continue;
        }
        let v = v_cbrt * v_cbrt * v_cbrt;
        let u = next_uniform_open01(rng);
        let x2 = x * x;
        if u < 1.0 - 0.0331 * x2 * x2 {
            return 2.0 * d * v;
        }
        if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
            return 2.0 * d * v;
        }
    }
}

/// Compute center-of-mass linear momentum norm $\|\sum_a m_a \mathbf{v}_a\|$.
pub fn compute_com_momentum_norm(drc_ws: &DrcWorkspace, natoms: usize) -> f64 {
    let mut p = [0.0; 3];
    for a in 0..natoms {
        let m = drc_ws.masses[a];
        p[0] += m * drc_ws.velocities[a][0];
        p[1] += m * drc_ws.velocities[a][1];
        p[2] += m * drc_ws.velocities[a][2];
    }
    (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt()
}

/// Detect whether an $N > 2$ molecular geometry is collinear (principal inertia moment $\approx 0$).
pub fn is_linear_geometry(batch: &MolecularBatch, masses: &[f64]) -> bool {
    let natoms = batch.natoms;
    if natoms <= 2 {
        return true;
    }
    let (_r_cm, inertia) = compute_com_and_inertia(batch, masses);
    let trace = inertia[0][0] + inertia[1][1] + inertia[2][2];
    if trace < 1e-12 {
        return true;
    }
    let det = det3(&inertia);
    det.abs() < 1e-10 * (trace / 3.0).powi(3)
}

/// Compute center of mass and $3 \times 3$ inertia tensor about the center of mass.
pub fn compute_com_and_inertia(
    batch: &MolecularBatch,
    masses: &[f64],
) -> ([f64; 3], [[f64; 3]; 3]) {
    let natoms = batch.natoms;
    let mut total_mass = 0.0;
    let mut r_cm = [0.0; 3];
    for a in 0..natoms {
        let m = masses[a];
        total_mass += m;
        r_cm[0] += m * batch.x[a];
        r_cm[1] += m * batch.y[a];
        r_cm[2] += m * batch.z[a];
    }
    if total_mass > 0.0 {
        r_cm[0] /= total_mass;
        r_cm[1] /= total_mass;
        r_cm[2] /= total_mass;
    }

    let mut inertia = [[0.0; 3]; 3];
    for a in 0..natoms {
        let m = masses[a];
        let rx = batch.x[a] - r_cm[0];
        let ry = batch.y[a] - r_cm[1];
        let rz = batch.z[a] - r_cm[2];
        let r2 = rx * rx + ry * ry + rz * rz;
        inertia[0][0] += m * (r2 - rx * rx);
        inertia[1][1] += m * (r2 - ry * ry);
        inertia[2][2] += m * (r2 - rz * rz);
        inertia[0][1] -= m * rx * ry;
        inertia[0][2] -= m * rx * rz;
        inertia[1][2] -= m * ry * rz;
    }
    inertia[1][0] = inertia[0][1];
    inertia[2][0] = inertia[0][2];
    inertia[2][1] = inertia[1][2];

    (r_cm, inertia)
}

#[inline]
fn det3(m: &[[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// Solve symmetric $3 \times 3$ linear system $I \boldsymbol{\omega} = \mathbf{L}$ via Cramer's rule.
fn solve_3x3(m: &[[f64; 3]; 3], rhs: [f64; 3]) -> Option<[f64; 3]> {
    let d = det3(m);
    let trace = m[0][0] + m[1][1] + m[2][2];
    if d.abs() < 1e-12 * (trace / 3.0).powi(3).max(1e-12) {
        return None;
    }
    let inv_d = 1.0 / d;
    let m0 = [
        [rhs[0], m[0][1], m[0][2]],
        [rhs[1], m[1][1], m[1][2]],
        [rhs[2], m[2][1], m[2][2]],
    ];
    let m1 = [
        [m[0][0], rhs[0], m[0][2]],
        [m[1][0], rhs[1], m[1][2]],
        [m[2][0], rhs[2], m[2][2]],
    ];
    let m2 = [
        [m[0][0], m[0][1], rhs[0]],
        [m[1][0], m[1][1], rhs[1]],
        [m[2][0], m[2][1], rhs[2]],
    ];
    Some([det3(&m0) * inv_d, det3(&m1) * inv_d, det3(&m2) * inv_d])
}

/// Remove net angular momentum $\mathbf{L}_{\text{cm}}$ from velocities (vacuum runs).
pub fn remove_angular_momentum(batch: &MolecularBatch, drc_ws: &mut DrcWorkspace) {
    let natoms = batch.natoms;
    if natoms <= 1 {
        return;
    }
    let (r_cm, inertia) = compute_com_and_inertia(batch, &drc_ws.masses);
    let mut ang_mom = [0.0; 3];
    for a in 0..natoms {
        let m = drc_ws.masses[a];
        let rx = batch.x[a] - r_cm[0];
        let ry = batch.y[a] - r_cm[1];
        let rz = batch.z[a] - r_cm[2];
        let v = drc_ws.velocities[a];
        ang_mom[0] += m * (ry * v[2] - rz * v[1]);
        ang_mom[1] += m * (rz * v[0] - rx * v[2]);
        ang_mom[2] += m * (rx * v[1] - ry * v[0]);
    }

    let omega = if let Some(w) = solve_3x3(&inertia, ang_mom) {
        w
    } else {
        // Linear molecule: project L onto the two degenerate transverse axes (I_perp = trace / 2)
        let i_perp = 0.5 * (inertia[0][0] + inertia[1][1] + inertia[2][2]);
        if i_perp > 1e-12 {
            [
                ang_mom[0] / i_perp,
                ang_mom[1] / i_perp,
                ang_mom[2] / i_perp,
            ]
        } else {
            return;
        }
    };

    for a in 0..natoms {
        let rx = batch.x[a] - r_cm[0];
        let ry = batch.y[a] - r_cm[1];
        let rz = batch.z[a] - r_cm[2];
        // v <- v - omega x r
        drc_ws.velocities[a][0] -= omega[1] * rz - omega[2] * ry;
        drc_ws.velocities[a][1] -= omega[2] * rx - omega[0] * rz;
        drc_ws.velocities[a][2] -= omega[0] * ry - omega[1] * rx;
    }
}

/// Compute total kinetic energy in eV across all atoms.
pub fn compute_kinetic_energy(drc_ws: &DrcWorkspace, natoms: usize) -> f64 {
    let mut sum = 0.0;
    for a in 0..natoms {
        let m = drc_ws.masses[a];
        let v = &drc_ws.velocities[a];
        let v_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        sum += m * v_sq;
    }
    0.5 * sum * AMU_VEL_SQ_TO_EV
}

/// Initialize velocities in workspace based on specified distribution.
pub fn initialize_velocities(
    batch: &MolecularBatch,
    drc_ws: &mut DrcWorkspace,
    init: &InitialVelocities,
    n_dof: f64,
    has_wall: bool,
) {
    let natoms = batch.natoms;

    match init {
        InitialVelocities::Zero => {
            drc_ws.velocities[..natoms].fill([0.0; 3]);
        }
        InitialVelocities::Custom(custom_v) => {
            assert_eq!(custom_v.len(), natoms, "Custom velocities count mismatch");
            drc_ws.velocities[..natoms].copy_from_slice(&custom_v[..natoms]);
        }
        InitialVelocities::NormalMode {
            mode_displacements,
            kinetic_energy_kcal,
        } => {
            assert_eq!(mode_displacements.len(), natoms);
            let target_kin_ev = *kinetic_energy_kcal / EV_TO_KCAL_MOL;

            let mut sum_m_dsq = 0.0;
            for (a, d) in mode_displacements.iter().enumerate().take(natoms) {
                let m = drc_ws.masses[a];
                sum_m_dsq += m * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            }

            let denom = 0.5 * sum_m_dsq * AMU_VEL_SQ_TO_EV;
            let c = if denom > 1e-15 {
                (target_kin_ev / denom).sqrt()
            } else {
                0.0
            };

            for (a, d) in mode_displacements.iter().enumerate().take(natoms) {
                drc_ws.velocities[a][0] = c * d[0];
                drc_ws.velocities[a][1] = c * d[1];
                drc_ws.velocities[a][2] = c * d[2];
            }
        }
        InitialVelocities::MaxwellBoltzmann {
            temperature_k,
            seed,
        } => {
            let mut rng = ChaCha8Rng::seed_from_u64(seed.unwrap_or(0x123456789abcdef0));

            for a in 0..natoms {
                let m = drc_ws.masses[a];
                let sigma = ((BOLTZMANN_EV_K * temperature_k) / (m * AMU_VEL_SQ_TO_EV)).sqrt();

                for val in &mut drc_ws.velocities[a] {
                    *val = sigma * sample_standard_normal(&mut rng);
                }
            }

            // In vacuum (no external spherical wall), remove net linear + angular momentum
            if !has_wall && natoms > 1 {
                let mut total_mass = 0.0;
                let mut p_cm = [0.0; 3];
                for a in 0..natoms {
                    let m = drc_ws.masses[a];
                    total_mass += m;
                    p_cm[0] += m * drc_ws.velocities[a][0];
                    p_cm[1] += m * drc_ws.velocities[a][1];
                    p_cm[2] += m * drc_ws.velocities[a][2];
                }
                let v_cm = [
                    p_cm[0] / total_mass,
                    p_cm[1] / total_mass,
                    p_cm[2] / total_mass,
                ];
                for v in drc_ws.velocities.iter_mut().take(natoms) {
                    v[0] -= v_cm[0];
                    v[1] -= v_cm[1];
                    v[2] -= v_cm[2];
                }

                remove_angular_momentum(batch, drc_ws);
            }

            // Scale to exact target kinetic temperature
            let current_kin_ev = compute_kinetic_energy(drc_ws, natoms);
            let target_kin_ev = 0.5 * n_dof * BOLTZMANN_EV_K * temperature_k;
            if current_kin_ev > 1e-15 && target_kin_ev > 0.0 {
                let scale = (target_kin_ev / current_kin_ev).sqrt();
                for v in drc_ws.velocities.iter_mut().take(natoms) {
                    v[0] *= scale;
                    v[1] *= scale;
                    v[2] *= scale;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_csvr_canonical_distribution_moments_chacha8() {
        let n_dof = 33usize;
        let target_t = 300.0;
        let expected_sigma = target_t * (2.0 / n_dof as f64).sqrt();
        let mut rng = ChaCha8Rng::seed_from_u64(12345);

        // Verify chi^2(32) Marsaglia-Tsang moments: mean = 32, var = 64
        let n_samples = 50_000usize;
        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        for _ in 0..n_samples {
            let s = sample_chi_squared(n_dof - 1, &mut rng);
            sum += s;
            sum_sq += s * s;
        }
        let mean_chi2 = sum / n_samples as f64;
        let var_chi2 = sum_sq / n_samples as f64 - mean_chi2 * mean_chi2;
        assert!(
            (mean_chi2 - 32.0).abs() < 0.2,
            "chi2(32) mean mismatch: {mean_chi2}"
        );
        assert!(
            (var_chi2 - 64.0).abs() < 2.0,
            "chi2(32) var mismatch: {var_chi2}"
        );

        // Verify pure CSVR Markov chain stationary mean = 300 K and std = 300 * sqrt(2/33)
        let nf = n_dof as f64;
        let k_bar = 0.5 * nf * BOLTZMANN_EV_K * target_t;
        let c = (-0.5f64 / 10.0).exp();
        let mut k = k_bar;
        let mut t_sum = 0.0;
        let mut t_sq_sum = 0.0;
        let steps = 100_000usize;
        for _ in 0..steps {
            let r1 = sample_standard_normal(&mut rng);
            let s = sample_chi_squared(n_dof - 1, &mut rng);
            let sig = (1.0 - c) * (k_bar / nf);
            k = c * k + sig * (r1 * r1 + s) + 2.0 * r1 * (c * k * sig).sqrt();
            let temp = (2.0 * k) / (nf * BOLTZMANN_EV_K);
            t_sum += temp;
            t_sq_sum += temp * temp;
        }
        let t_mean = t_sum / steps as f64;
        let t_std = (t_sq_sum / steps as f64 - t_mean * t_mean).sqrt();
        assert!(
            (t_mean - target_t).abs() < 3.0,
            "CSVR stationary mean {t_mean:.2} K != {target_t:.1} K"
        );
        assert!(
            (t_std - expected_sigma).abs() < 3.0,
            "CSVR stationary std {t_std:.2} K != {expected_sigma:.2} K"
        );
    }
}
