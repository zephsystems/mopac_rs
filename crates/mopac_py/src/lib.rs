#![allow(
    unsafe_op_in_unsafe_fn,
    clippy::too_many_arguments,
    clippy::useless_conversion
)]

//! Native PyO3 extension module `_core` backing the hybrid `mopac_py` Python package.
//!
//! Licensed under the Apache License, Version 2.0 (the "License").

use pyo3::prelude::*;

mod common;
mod exports_io;
mod results;
mod session;
mod solvers;

/// Python module `mopac_py._core` exposing all native Rust quantum chemistry primitives.
#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;

    // Result & session classes
    m.add_class::<results::Am1BccPyResult>()?;
    m.add_class::<results::CalculationResult>()?;
    m.add_class::<session::QuantumSession>()?;
    m.add_class::<results::OptimizationPyResult>()?;
    m.add_class::<results::TransitionStatePyResult>()?;
    m.add_class::<results::NormalModePy>()?;
    m.add_class::<results::ThermodynamicsPy>()?;
    m.add_class::<results::VibrationalResultPy>()?;
    m.add_class::<results::IrcPointPy>()?;
    m.add_class::<results::IrcPyResult>()?;
    m.add_class::<results::DrcFramePy>()?;
    m.add_class::<results::DrcPyResult>()?;
    m.add_class::<results::StructurePy>()?;
    m.add_class::<results::BomdFramePy>()?;
    m.add_class::<results::BomdPyResult>()?;
    m.add_class::<results::SaddlePointPy>()?;
    m.add_class::<results::SaddlePyResult>()?;
    m.add_class::<results::CiStatePy>()?;
    m.add_class::<results::MeciPyResult>()?;
    m.add_class::<results::UvVisSpectrumPy>()?;
    m.add_class::<results::PbcResultPy>()?;
    m.add_class::<results::EspResultPy>()?;
    m.add_class::<results::PolarizabilityPyResult>()?;
    m.add_class::<results::MozymeLmoPy>()?;
    m.add_class::<results::MozymePyResult>()?;
    m.add_class::<session::MopacCalculator>()?;
    m.add_class::<results::BondOrderPyResult>()?;

    // Core calculation, optimization, batch & property functions
    m.add_function(wrap_pyfunction!(solvers::calculate, m)?)?;
    m.add_function(wrap_pyfunction!(solvers::calculate_batch, m)?)?;
    m.add_function(wrap_pyfunction!(solvers::optimize, m)?)?;
    m.add_function(wrap_pyfunction!(solvers::optimize_batch, m)?)?;
    m.add_function(wrap_pyfunction!(solvers::transition_state, m)?)?;
    m.add_function(wrap_pyfunction!(solvers::frequencies, m)?)?;
    m.add_function(wrap_pyfunction!(solvers::esp_charges, m)?)?;
    m.add_function(wrap_pyfunction!(solvers::irc, m)?)?;
    m.add_function(wrap_pyfunction!(solvers::drc, m)?)?;
    m.add_function(wrap_pyfunction!(solvers::saddle, m)?)?;
    m.add_function(wrap_pyfunction!(solvers::meci, m)?)?;
    m.add_function(wrap_pyfunction!(solvers::uv_vis_spectrum, m)?)?;
    m.add_function(wrap_pyfunction!(solvers::pbc, m)?)?;
    m.add_function(wrap_pyfunction!(solvers::pbc_solrot, m)?)?;
    m.add_function(wrap_pyfunction!(solvers::polarizability, m)?)?;
    m.add_function(wrap_pyfunction!(solvers::mozyme, m)?)?;
    m.add_function(wrap_pyfunction!(solvers::am1_bcc, m)?)?;
    m.add_function(wrap_pyfunction!(solvers::bond_orders, m)?)?;

    // Hardware & threading introspection
    m.add_function(wrap_pyfunction!(common::is_gpu_available, m)?)?;
    m.add_function(wrap_pyfunction!(common::gpu_device_info, m)?)?;
    m.add_function(wrap_pyfunction!(common::cpu_info, m)?)?;
    m.add_function(wrap_pyfunction!(common::compute_coulomb_matrix_gpu, m)?)?;
    m.add_function(wrap_pyfunction!(common::set_num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(common::get_num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(common::has_versor_backend, m)?)?;

    // Structure loaders, exporters, volumetric cubes & BOMD
    m.add_function(wrap_pyfunction!(exports_io::load_pdb, m)?)?;
    m.add_function(wrap_pyfunction!(exports_io::load_xyz, m)?)?;
    m.add_function(wrap_pyfunction!(exports_io::load_structure, m)?)?;
    m.add_function(wrap_pyfunction!(exports_io::export_sdf, m)?)?;
    m.add_function(wrap_pyfunction!(exports_io::export_trajectory_xyz, m)?)?;
    m.add_function(wrap_pyfunction!(exports_io::export_molstar_pdb, m)?)?;
    m.add_function(wrap_pyfunction!(exports_io::export_mmcif_with_charges, m)?)?;
    m.add_function(wrap_pyfunction!(exports_io::export_mvs_session, m)?)?;
    m.add_function(wrap_pyfunction!(
        exports_io::export_mvs_trajectory_scene,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(exports_io::generate_orbital_cube, m)?)?;
    m.add_function(wrap_pyfunction!(exports_io::generate_density_cube, m)?)?;
    m.add_function(wrap_pyfunction!(exports_io::generate_cubes_bundle, m)?)?;
    m.add_function(wrap_pyfunction!(exports_io::bomd, m)?)?;

    Ok(())
}
