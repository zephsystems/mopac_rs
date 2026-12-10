//! COSMO (COnductor-like Screening MOdel) Implicit Solvation Module.
//!
//! Licensed under the Apache License, Version 2.0 (the "License").
//! Direct translation and rigorous mathematical verification of OpenMOPAC v23.2.5 `cosmo.F90`.
//!
//! Provides canonical implementations of:
//! - `radii`: Authentic Bondi and Klamt solvent-accessible cavity radii.
//! - `tessellation`: Regular icosahedral sphere tessellation (`dvfill`) with exact unit normals and area weights.
//! - `cavity`: Solvent-Accessible Surface (SAS) numerical boundary element cavity generation.
//! - `cosmo`: Electrostatic Boundary Element solver ($A$-matrix Cholesky decomposition, $B$-matrix coupling, dielectric screening, and self-consistent reaction field Fock matrix updates).

pub mod cavity;
pub mod cosmo;
pub mod gbsa;
pub mod radii;
pub mod tessellation;

pub use cavity::{CavitySegment, CosmoCavity};
pub use cosmo::{A0_EV, CosmoParams, CosmoState};
pub use gbsa::{ALPB_ALPHA_DEFAULT, COULOMB_EV_ANGSTROM, GbsaParams, GbsaState};
pub use radii::{BONDI_VDW_RADII, cosmo_atomic_radius};
pub use tessellation::{SpherePoint, generate_sphere_tessellation};
