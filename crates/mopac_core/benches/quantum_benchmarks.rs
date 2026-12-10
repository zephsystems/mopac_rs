//! High-Performance Criterion Benchmark Suite for MOPAC_RS.
//!
//! Licensed under the Apache License, Version 2.0 (the "License").
//! Benchmarks the 4 strategic pillars and core SCF solvers:
//! 1. Closed-shell RHF SCF on Water (AM1).
//! 2. Boron chemistry BH3 SCF convergence (AM1 & PM6).
//! 3. Open-shell UHF SCF on Methyl Radical (AM1 doublet).
//! 4. COSMO dielectric analytical gradients on Solvated Water.

use criterion::{Criterion, criterion_group, criterion_main};
use mopac_core::gradients::nuclear_gradients::{
    GradientWorkspace, compute_cartesian_gradients_full,
};
use mopac_core::parameters::am1::Am1Model;
use mopac_core::parameters::pm6::Pm6Model;
use mopac_core::scf::scf_loop::{ScfOptions, run_rhf_scf_with_options};
use mopac_core::scf::uhf_loop::{UhfOptions, UhfWorkspace, run_uhf_scf_with_options};
use mopac_core::solvation::cosmo::{CosmoParams, CosmoState};
use mopac_core::types::{MolecularBatch, ScfWorkspace};
use std::hint::black_box;

fn bench_rhf_scf(c: &mut Criterion) {
    let z = vec![8, 1, 1];
    let coords = vec![
        [0.000, 0.000, 0.000],
        [0.000, 0.757, 0.586],
        [0.000, -0.757, 0.586],
    ];
    let batch = MolecularBatch::new(z, &coords);
    let model = Am1Model;
    let mut ws = ScfWorkspace::allocate(batch.norbs);
    let scf_opts = ScfOptions {
        max_iter: 50,
        energy_tol_ev: 1e-7,
        density_tol: 1e-6,
        level_shift_ev: 0.0,
        damping: 0.5,
        use_nddo: true,
        cosmo: None,
        ..Default::default()
    };

    c.bench_function("scf/rhf_am1_water", |b| {
        b.iter(|| {
            let res = run_rhf_scf_with_options(
                black_box(&batch),
                black_box(&model),
                black_box(&mut ws),
                black_box(&scf_opts),
            );
            black_box(res.total_energy_ev);
        });
    });
}

fn bench_boron_bh3(c: &mut Criterion) {
    let z = vec![5, 1, 1, 1];
    let coords = vec![
        [0.0, 0.0, 0.0],
        [1.19, 0.0, 0.0],
        [-0.595, 1.030569, 0.0],
        [-0.595, -1.030569, 0.0],
    ];
    let batch = MolecularBatch::new(z, &coords);
    let model = Pm6Model;
    let mut ws = ScfWorkspace::allocate(batch.norbs);
    let scf_opts = ScfOptions {
        max_iter: 50,
        energy_tol_ev: 1e-7,
        density_tol: 1e-6,
        level_shift_ev: 0.0,
        damping: 0.5,
        use_nddo: true,
        cosmo: None,
        ..Default::default()
    };

    c.bench_function("boron/bh3_pm6_scf", |b| {
        b.iter(|| {
            let res = run_rhf_scf_with_options(
                black_box(&batch),
                black_box(&model),
                black_box(&mut ws),
                black_box(&scf_opts),
            );
            black_box(res.total_energy_ev);
        });
    });
}

fn bench_uhf_radicals(c: &mut Criterion) {
    let z = vec![6, 1, 1, 1];
    let coords = vec![
        [0.0, 0.0, 0.0],
        [1.079, 0.0, 0.0],
        [-0.5395, 0.934441, 0.0],
        [-0.5395, -0.934441, 0.0],
    ];
    let batch = MolecularBatch::new(z, &coords);
    let model = Am1Model;
    let mut ws = UhfWorkspace::new(batch.norbs);
    let options = UhfOptions {
        multiplicity: 2,
        charge: 0,
        max_iter: 60,
        energy_tol_ev: 1e-7,
        density_tol: 1e-6,
        damping: 0.5,
        use_nddo: true,
        cosmo: None,
        ..Default::default()
    };

    c.bench_function("uhf/ch3_radical_am1_doublet", |b| {
        b.iter(|| {
            let res = run_uhf_scf_with_options(
                black_box(&batch),
                black_box(&model),
                black_box(&mut ws),
                black_box(&options),
            );
            black_box(res.s_squared);
        });
    });
}

fn bench_cosmo_gradients(c: &mut Criterion) {
    let z = vec![8, 1, 1];
    let coords = vec![
        [0.000, 0.000, 0.000],
        [0.000, 0.757, 0.586],
        [0.000, -0.757, 0.586],
    ];
    let mut batch = MolecularBatch::new(z, &coords);
    let model = Am1Model;
    let params = CosmoParams {
        epsilon: 78.4,
        rsolv: 1.30005,
    };
    let state =
        CosmoState::initialize(&batch, &model, params).expect("COSMO initialization failed");
    let mut ws = ScfWorkspace::allocate(batch.norbs);
    let scf_opts = ScfOptions {
        max_iter: 50,
        energy_tol_ev: 1e-7,
        density_tol: 1e-6,
        level_shift_ev: 0.0,
        damping: 0.5,
        use_nddo: true,
        cosmo: Some(params),
        ..Default::default()
    };
    let _ = run_rhf_scf_with_options(&batch, &model, &mut ws, &scf_opts);
    let mut grad_ws = GradientWorkspace::allocate(batch.norbs);
    let mut grads = vec![[0.0f64; 3]; batch.natoms];

    c.bench_function("cosmo/dielectric_gradients_water", |b| {
        b.iter(|| {
            compute_cartesian_gradients_full(
                black_box(&mut batch),
                black_box(&model),
                black_box(&ws.density),
                black_box(&mut grad_ws),
                black_box(&mut grads),
                black_box(true),
                black_box(Some(&state)),
            );
            black_box(grads[0][0]);
        });
    });
}

fn bench_cosmo_cavity_aspirin(c: &mut Criterion) {
    use mopac_core::solvation::cavity::CosmoCavity;
    let z = vec![
        6, 6, 6, 6, 6, 6, 6, 8, 8, 8, 6, 8, 6, 1, 1, 1, 1, 1, 1, 1, 1,
    ];
    let coords = vec![
        [1.196, 0.231, -0.015],
        [0.273, 1.275, 0.032],
        [-1.093, 1.009, 0.056],
        [-1.547, -0.305, 0.030],
        [-0.635, -1.357, -0.016],
        [0.731, -1.087, -0.038],
        [2.660, 0.562, -0.036],
        [3.479, -0.340, -0.072],
        [3.012, 1.860, -0.012],
        [0.692, 2.592, 0.058],
        [0.269, 3.428, -0.935],
        [-0.464, 3.025, -1.812],
        [0.785, 4.832, -0.780],
        [-1.800, 1.832, 0.095],
        [-2.613, -0.514, 0.048],
        [-0.985, -2.385, -0.035],
        [1.456, -1.894, -0.073],
        [3.968, 1.976, -0.029],
        [0.468, 5.439, -1.629],
        [1.874, 4.847, -0.720],
        [0.371, 5.265, 0.132],
    ];
    let batch = MolecularBatch::new(z, &coords);
    c.bench_function("cosmo/cavity_aspirin", |b| {
        b.iter(|| {
            let cav = CosmoCavity::construct(black_box(&batch), 1.3);
            black_box((cav.total_area_angstrom2, cav.segments.len()))
        })
    });
}

criterion_group!(
    benches,
    bench_rhf_scf,
    bench_boron_bh3,
    bench_uhf_radicals,
    bench_cosmo_gradients,
    bench_cosmo_cavity_aspirin
);
criterion_main!(benches);
