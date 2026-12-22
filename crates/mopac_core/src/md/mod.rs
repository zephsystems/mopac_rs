//! Born-Oppenheimer Molecular Dynamics (BOMD) Engine (`mopac_core::md`).
//!
//! Licensed under the Apache License, Version 2.0 (the "License").
//!
//! Decouples full molecular dynamics from reaction-coordinate tracing (`reactions::drc`):
//! - [`engine`]: Symplectic Velocity-Verlet integrator, spherical harmonic droplet wall,
//!   COSMO $\mathcal{Cl}(4,1)$ + D3/H4/HH gradients, and generic `run_bomd_with_predictor`.
//! - [`thermostat`]: Canonical Bussi-Donadio-Parrinello CSVR (`ChaCha8Rng`), Berendsen,
//!   Maxwell-Boltzmann initialization, and rigid-body momentum projection.
//! - [`predictor`]: Zero-cost [`DensityPredictor`] trait, default [`XlBomdPredictor`]
//!   (Cold / WarmStart / Niklasson $K=3,5$), and `faer`-accelerated [`mcweeny_purify_into`].
//! - [`ml_guess`] *(behind `--features ml-guess`)*: Pure-Rust compact MLP forward pass
//!   loading binary `.mmlg` (`f32`/`f64`) weights + `Cl3Rotor` $P_{\text{local}} \to P_{\text{global}}$
//!   rotation and dataset extraction for offline Python/PyTorch training.

pub mod engine;
#[cfg(feature = "ml-guess")]
pub mod ml_guess;
pub mod predictor;
pub mod thermostat;

pub use engine::{
    AMU_VEL_SQ_TO_EV, BOLTZMANN_EV_K, DrcEnsemble, DrcFrame, DrcOptions, DrcResult, DrcWorkspace,
    EV_ANGSTROM_AMU_TO_ACCEL, InitialVelocities, SphericalWall, run_bomd, run_bomd_with_callback,
    run_bomd_with_control, run_bomd_with_predictor, run_bomd_with_predictor_control,
};
#[cfg(feature = "ml-guess")]
pub use ml_guess::{
    LocalDensityMlp, LocalNeuralPredictor, LocalOnsiteSample, LocalPairSample, MMLG_MAGIC,
    MMLG_VERSION, MlpActivation, MlpLayer, MlpPrecision, NeuralGuessMode, ONSITE_DESCRIPTOR_DIM,
    ONSITE_OUTPUT_DIM, OrbitalFrame, PAIR_DESCRIPTOR_DIM, PAIR_OUTPUT_DIM,
    build_atom_canonical_frame, build_pair_canonical_frame, compute_onsite_descriptor,
    compute_pair_descriptor, extract_local_density_samples, rotate_global_block_to_local,
    rotate_local_block_to_global,
};
pub use predictor::{DensityExtrapolation, DensityPredictor, XlBomdPredictor, mcweeny_purify_into};
pub use thermostat::{
    apply_berendsen_thermostat, apply_csvr_thermostat, compute_com_and_inertia,
    compute_com_momentum_norm, compute_kinetic_energy, initialize_velocities, is_linear_geometry,
    remove_angular_momentum,
};

/// Ergonomic BOMD type aliases mirroring `Drc*` for new MD callers.
pub type BomdEnsemble = DrcEnsemble;
pub type BomdOptions = DrcOptions;
pub type BomdWorkspace = DrcWorkspace;
pub type BomdFrame = DrcFrame;
pub type BomdResult = DrcResult;
