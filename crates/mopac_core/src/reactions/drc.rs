//! Dynamic Reaction Coordinate (DRC) backward-compatible facade over [`crate::md`].
//!
//! Licensed under the Apache License, Version 2.0 (the "License").
//!
//! The full Born-Oppenheimer Molecular Dynamics engine (Velocity-Verlet, CSVR thermostat,
//! spherical wall, [`crate::md::DensityPredictor`], [`crate::md::XlBomdPredictor`], and
//! `--features ml-guess`) now resides in [`crate::md`]. This module re-exports all DRC
//! types and entry points for seamless compatibility with OpenMOPAC DRC workflows,
//! `mopac_cli`, and `mopac_py`.

pub use crate::md::engine::{
    AMU_VEL_SQ_TO_EV, BOLTZMANN_EV_K, DrcEnsemble, DrcFrame, DrcOptions, DrcResult, DrcWorkspace,
    EV_ANGSTROM_AMU_TO_ACCEL, InitialVelocities, SphericalWall, run_bomd, run_bomd_with_callback,
    run_bomd_with_predictor,
};
pub use crate::md::predictor::{
    DensityExtrapolation, DensityPredictor, XlBomdPredictor, mcweeny_purify_into,
};

use crate::gradients::nuclear_gradients::GradientWorkspace;
use crate::parameters::ParameterModel;
use crate::types::{MolecularBatch, ScfWorkspace};

/// Run direct Dynamic Reaction Coordinate / Born-Oppenheimer Molecular Dynamics.
///
/// Delegates directly to [`crate::md::run_bomd`] with the default [`XlBomdPredictor`].
pub fn run_dynamic_reaction_coordinate(
    batch: &mut MolecularBatch,
    model: &dyn ParameterModel,
    scf_ws: &mut ScfWorkspace,
    grad_ws: &mut GradientWorkspace,
    drc_ws: &mut DrcWorkspace,
    options: &DrcOptions,
) -> DrcResult {
    run_bomd(batch, model, scf_ws, grad_ws, drc_ws, options)
}

/// Run DRC / BOMD trajectory propagation while invoking `on_frame` on every recorded snapshot.
///
/// Delegates directly to [`crate::md::run_bomd_with_callback`] with the default [`XlBomdPredictor`].
pub fn run_dynamic_reaction_coordinate_with_callback<F>(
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
    run_bomd_with_callback(batch, model, scf_ws, grad_ws, drc_ws, options, on_frame)
}
