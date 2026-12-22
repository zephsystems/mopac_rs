//! Post-SCF Empirical Non-Covalent Corrections Module.
//!
//! Licensed under the Apache License, Version 2.0 (the "License").
//! Provides canonical implementations of:
//! - `dispersion`: Empirical Van der Waals dispersion (PM6-DH+, PM7) and analytical Cartesian gradients matching OpenMOPAC `H_bond_correction_PM6_DH_Dispersion.F90`.

mod d3;
mod d3_data;
pub mod dispersion;
pub mod h_bonds4;
mod pm7;

pub use dispersion::{
    DISPERSION_C6, DISPERSION_NEFF, DISPERSION_R0, DispersionModel, compute_dispersion_energy,
    compute_dispersion_energy_and_gradients, diatomic_dispersion_parameters,
};
pub use h_bonds4::{
    COVALENT_RADII, H4Parameters, compute_h4_energy, compute_h4_energy_and_gradients,
    compute_hh_repulsion_energy_and_gradients, cvalence_contribution, hh_repulsion_potential,
};

/// Evaluate optional dispersion, H4 hydrogen-bond, and short-range H-H repulsion corrections,
/// accumulating Cartesian gradients in **eV / Å** and returning total non-covalent energy in **eV**.
pub fn apply_noncovalent_energy_and_gradients(
    batch: &crate::types::MolecularBatch,
    dispersion: Option<DispersionModel>,
    h_bonds: bool,
    hh_repulsion: bool,
    gradients_ev_angstrom: &mut [[f64; 3]],
) -> f64 {
    let natoms = batch.natoms;
    let inv_ev_kcal = 1.0 / crate::constants::codata2018::EV_TO_KCAL_MOL;
    let mut non_cov_kcal = 0.0;

    if let Some(dm) = dispersion {
        let mut disp_grads_kcal = vec![[0.0f64; 3]; natoms];
        non_cov_kcal += compute_dispersion_energy_and_gradients(batch, dm, &mut disp_grads_kcal);
        for (a, g) in disp_grads_kcal.iter().enumerate() {
            for c in 0..3 {
                gradients_ev_angstrom[a][c] += g[c] * inv_ev_kcal;
            }
        }
    }

    if h_bonds {
        let h4_params = H4Parameters::default();
        let (e_h4_kcal, g_h4_kcal) = compute_h4_energy_and_gradients(batch, &h4_params);
        non_cov_kcal += e_h4_kcal;
        for (a, g) in g_h4_kcal.iter().enumerate() {
            for c in 0..3 {
                gradients_ev_angstrom[a][c] += g[c] * inv_ev_kcal;
            }
        }
    }

    if hh_repulsion || h_bonds {
        let (e_hh_kcal, g_hh_kcal) = compute_hh_repulsion_energy_and_gradients(batch);
        non_cov_kcal += e_hh_kcal;
        for (a, g) in g_hh_kcal.iter().enumerate() {
            for c in 0..3 {
                gradients_ev_angstrom[a][c] += g[c] * inv_ev_kcal;
            }
        }
    }

    non_cov_kcal * inv_ev_kcal
}
