//! Crossover Criterion Benchmark: FortranClassicRotator vs VersorRotator (`versorc-math`).

use criterion::{Criterion, criterion_group, criterion_main};
use mopac_core::constants::codata2018::BOHR_RADIUS_ANGSTROMS as A0_BOHR;
use mopac_core::integrals::d_orbitals::{
    DOrbitalRotation3D, compute_reppd2, compute_reppd2_batch4_versor, compute_reppd2_versor,
    rotatd_step2, tx, tx_rotatd_versor,
};
use mopac_core::integrals::multipoles::{
    DerivedMultipoleParams, DiatomicRotation3D, FortranClassicRotator, TwoCenterRotator,
    VersorRotator, compute_22_multipoles,
};
use mopac_core::parameters::ParameterModel;
use mopac_core::parameters::am1::Am1Model;
use mopac_core::parameters::pm6::Pm6Model;
use mopac_core::scf::scf_loop::{ScfOptions, run_rhf_scf_with_options};
use mopac_core::types::{MolecularBatch, ScfWorkspace};
use std::hint::black_box;
use versorc_math::rotor_basis::{Cl3Rotor, align_z_to_vec_batch_soa};

fn sample_ri() -> [f64; 22] {
    [
        10.5, 1.2, 8.4, 1.1, 0.9, 1.8, 7.6, 0.7, 0.4, 0.3, 6.2, 0.5, 0.2, 0.1, 0.05, 5.1, 0.3,
        0.15, 0.08, 0.04, 0.02, 4.3,
    ]
}

fn bench_single_rotation_setup(c: &mut Criterion) {
    let mut group = c.benchmark_group("rotation_setup");
    let dr = [1.234_f64, -0.876, 1.543];
    let r = (dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]).sqrt();

    group.bench_function("fortran_classic_new", |b| {
        b.iter(|| {
            black_box(DiatomicRotation3D::new_classic(
                black_box(dr[0]),
                black_box(dr[1]),
                black_box(dr[2]),
                black_box(r),
            ))
        })
    });

    group.bench_function("versor_cl3_rotor", |b| {
        b.iter(|| {
            black_box(DiatomicRotation3D::from_versor(
                black_box(dr[0]),
                black_box(dr[1]),
                black_box(dr[2]),
                black_box(r),
            ))
        })
    });

    group.finish();
}

fn bench_rotate_sp(c: &mut Criterion) {
    let mut group = c.benchmark_group("rotate_sp");
    let dr = [1.234_f64, -0.876, 1.543];
    let ri = sample_ri();
    let mut out = [0.0f64; 100];

    group.bench_function("fortran_classic", |b| {
        b.iter(|| {
            FortranClassicRotator::rotate_sp(black_box(dr), black_box(&ri), black_box(&mut out));
            black_box(out[0]);
        })
    });

    group.bench_function("versor_cl3", |b| {
        b.iter(|| {
            VersorRotator::rotate_sp(black_box(dr), black_box(&ri), black_box(&mut out));
            black_box(out[0]);
        })
    });

    group.finish();
}

fn bench_batch_1024_pairs(c: &mut Criterion) {
    let mut group = c.benchmark_group("batch_1024_pairs");
    let n = 1024usize;
    let dx: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).sin() * 2.5).collect();
    let dy: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.29).cos() * 2.1).collect();
    let dz: Vec<f64> = (0..n)
        .map(|i| ((i as f64) * 0.41).sin() * 1.9 + 0.1)
        .collect();
    let r: Vec<f64> = (0..n)
        .map(|i| (dx[i] * dx[i] + dy[i] * dy[i] + dz[i] * dz[i]).sqrt())
        .collect();

    group.bench_function("fortran_classic_loop", |b| {
        b.iter(|| {
            let mut acc = 0.0f64;
            for i in 0..n {
                let rot = DiatomicRotation3D::new_classic(dx[i], dy[i], dz[i], r[i]);
                acc += rot.p[0][0];
            }
            black_box(acc);
        })
    });

    let mut out_s = vec![0.0f64; n];
    let mut out_b23 = vec![0.0f64; n];
    let mut out_b31 = vec![0.0f64; n];
    let mut out_r = vec![0.0f64; n];

    group.bench_function("versor_soa_batch", |b| {
        b.iter(|| {
            align_z_to_vec_batch_soa(
                black_box(&dx),
                black_box(&dy),
                black_box(&dz),
                &mut out_s,
                &mut out_b23,
                &mut out_b31,
                &mut out_r,
            );
            black_box(out_s[0]);
        })
    });

    group.finish();
}

fn bench_benzene_scf_versor(c: &mut Criterion) {
    // Benzene (C6H6, 12 atoms, 30 orbitals, 66 atom pairs) AM1 SCF
    let r_cc = 1.397;
    let r_ch = 1.084 + r_cc;
    let mut z = Vec::with_capacity(12);
    let mut coords = Vec::with_capacity(12);
    for k in 0..6 {
        let theta = (k as f64) * std::f64::consts::FRAC_PI_3;
        z.push(6);
        coords.push([r_cc * theta.cos(), r_cc * theta.sin(), 0.0]);
    }
    for k in 0..6 {
        let theta = (k as f64) * std::f64::consts::FRAC_PI_3;
        z.push(1);
        coords.push([r_ch * theta.cos(), r_ch * theta.sin(), 0.0]);
    }
    let batch = MolecularBatch::new(z, &coords);
    let model = Am1Model;
    let mut ws = ScfWorkspace::allocate(batch.norbs);
    let opts = ScfOptions {
        max_iter: 100,
        energy_tol_ev: 1e-8,
        density_tol: 1e-7,
        use_nddo: true,
        ..Default::default()
    };

    c.bench_function("scf/am1_benzene_versor", |b| {
        b.iter(|| {
            let res = run_rhf_scf_with_options(
                black_box(&batch),
                black_box(&model),
                black_box(&mut ws),
                black_box(&opts),
            );
            black_box(res.total_energy_ev);
        })
    });
}

fn bench_rotatd_phases(c: &mut Criterion) {
    let mut group = c.benchmark_group("rotatd_phases");
    let model = Pm6Model;
    let p_s = model.get_element(16).unwrap();
    let d_s = model.get_d_element_params(16).unwrap();
    let dm_s = DerivedMultipoleParams::from_element(&p_s);

    let dr = [1.234_f64, -0.876, 1.543];
    let r = (dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]).sqrt();
    let r_bohr = r / A0_BOHR;
    let (ri, _) = compute_22_multipoles(&dm_s, &dm_s, r);

    // Fase A: Setup de bases (5.78 KB DOrbitalRotation3D classic vs Cl3Rotor L=1 & L=2)
    group.bench_function("fase_a_setup_classic_5kb", |b| {
        b.iter(|| {
            black_box(DOrbitalRotation3D::new(
                black_box(dr[0]),
                black_box(dr[1]),
                black_box(dr[2]),
                black_box(r),
            ))
        })
    });

    group.bench_function("fase_a_versor_l1_l2_only", |b| {
        b.iter(|| {
            let p = Cl3Rotor::mopac_p_from_vec_with_r(
                black_box(dr[0]),
                black_box(dr[1]),
                black_box(dr[2]),
                black_box(r),
            );
            let d = Cl3Rotor::mopac_d_from_vec_with_r(
                black_box(dr[0]),
                black_box(dr[1]),
                black_box(dr[2]),
                black_box(r),
            );
            black_box((p, d))
        })
    });

    // Fase B: Integrales locales (compute_reppd2 vs compute_reppd2_versor)
    let mut rep = [0.0f64; 492];
    let mut cored = [[0.0f64; 2]; 10];
    group.bench_function("fase_b_reppd2_local", |b| {
        b.iter(|| {
            compute_reppd2(
                9,
                9,
                black_box(r_bohr),
                black_box(&ri),
                black_box(&d_s.po),
                black_box(&d_s.ddp),
                black_box(&d_s.po),
                black_box(&d_s.ddp),
                p_s.core_charge,
                p_s.core_charge,
                &mut rep,
                &mut cored,
                true,
            );
            black_box((&rep, &cored));
        })
    });

    group.bench_function("fase_b_reppd2_versor", |b| {
        b.iter(|| {
            compute_reppd2_versor(
                9,
                9,
                black_box(r_bohr),
                black_box(&ri),
                black_box(&d_s.po),
                black_box(&d_s.ddp),
                black_box(&d_s.po),
                black_box(&d_s.ddp),
                p_s.core_charge,
                p_s.core_charge,
                &mut rep,
                &mut cored,
                true,
            );
            black_box((&rep, &cored));
        })
    });

    // Fase C: Contraccion tensorial a W[2025] (tx + rotatd_step2)
    compute_reppd2(
        9,
        9,
        r_bohr,
        &ri,
        &d_s.po,
        &d_s.ddp,
        &d_s.po,
        &d_s.ddp,
        p_s.core_charge,
        p_s.core_charge,
        &mut rep,
        &mut cored,
        true,
    );
    let rot = DOrbitalRotation3D::new(dr[0], dr[1], dr[2], r);
    let mut logv = [[false; 45]; 45];
    let mut v = [[0.0f64; 45]; 45];
    let mut ww = [0.0f64; 2025];

    group.bench_function("fase_c_tx_plus_rotatd_step2", |b| {
        b.iter(|| {
            tx(9, 9, black_box(&rep), &mut logv, &mut v, black_box(&rot));
            rotatd_step2(9, 9, &v, &logv, black_box(&rot), &mut ww);
            black_box(&ww);
        })
    });

    let rot_v = DOrbitalRotation3D::new_versor(dr[0], dr[1], dr[2], r);
    group.bench_function("fase_c_versor_direct", |b| {
        b.iter(|| {
            tx_rotatd_versor(9, 9, black_box(&rep), black_box(&rot_v), &mut ww);
            black_box(&ww);
        })
    });

    // Regimen 2: lote contiguo SoA (256 pares d-d completos, Fase A+B+C)
    let n = 256usize;
    let dx: Vec<f64> = (0..n)
        .map(|i| ((i as f64) * 0.13).sin() * 2.0 + 0.3)
        .collect();
    let dy: Vec<f64> = (0..n)
        .map(|i| ((i as f64) * 0.29).cos() * 1.8 - 0.2)
        .collect();
    let dz: Vec<f64> = (0..n)
        .map(|i| ((i as f64) * 0.41).sin() * 1.6 + 0.5)
        .collect();
    let rs: Vec<f64> = (0..n)
        .map(|i| (dx[i] * dx[i] + dy[i] * dy[i] + dz[i] * dz[i]).sqrt())
        .collect();

    group.bench_function("batch_256_dd_full_classic", |b| {
        b.iter(|| {
            let mut sum = 0.0f64;
            for i in 0..n {
                let r_i = rs[i];
                let rot_i = DOrbitalRotation3D::new(dx[i], dy[i], dz[i], r_i);
                compute_reppd2(
                    9,
                    9,
                    r_i / A0_BOHR,
                    &ri,
                    &d_s.po,
                    &d_s.ddp,
                    &d_s.po,
                    &d_s.ddp,
                    p_s.core_charge,
                    p_s.core_charge,
                    &mut rep,
                    &mut cored,
                    true,
                );
                tx(9, 9, &rep, &mut logv, &mut v, &rot_i);
                rotatd_step2(9, 9, &v, &logv, &rot_i, &mut ww);
                sum += ww[0] + ww[2024];
            }
            black_box(sum)
        })
    });

    group.bench_function("batch_256_dd_full_versor", |b| {
        b.iter(|| {
            let mut sum = 0.0f64;
            for i in 0..n {
                let r_i = rs[i];
                let rot_i = DOrbitalRotation3D::new_versor(dx[i], dy[i], dz[i], r_i);
                compute_reppd2_versor(
                    9,
                    9,
                    r_i / A0_BOHR,
                    &ri,
                    &d_s.po,
                    &d_s.ddp,
                    &d_s.po,
                    &d_s.ddp,
                    p_s.core_charge,
                    p_s.core_charge,
                    &mut rep,
                    &mut cored,
                    true,
                );
                tx_rotatd_versor(9, 9, &rep, &rot_i, &mut ww);
                sum += ww[0] + ww[2024];
            }
            black_box(sum)
        })
    });

    group.bench_function("batch_256_dd_full_versor_soa4", |b| {
        let mut reps = [[0.0f64; 492]; 4];
        let mut cores = [[[0.0f64; 2]; 10]; 4];
        let ris = [ri; 4];
        b.iter(|| {
            let mut sum = 0.0f64;
            for chunk in 0..(n / 4) {
                let base = chunk * 4;
                let r_bohrs = [
                    rs[base] / A0_BOHR,
                    rs[base + 1] / A0_BOHR,
                    rs[base + 2] / A0_BOHR,
                    rs[base + 3] / A0_BOHR,
                ];
                compute_reppd2_batch4_versor(
                    9,
                    9,
                    r_bohrs,
                    &ris,
                    &d_s.po,
                    &d_s.ddp,
                    &d_s.po,
                    &d_s.ddp,
                    p_s.core_charge,
                    p_s.core_charge,
                    &mut reps,
                    &mut cores,
                    true,
                );
                for (lane, rep_lane) in reps.iter().enumerate() {
                    let idx = base + lane;
                    let rot_i = DOrbitalRotation3D::new_versor(dx[idx], dy[idx], dz[idx], rs[idx]);
                    tx_rotatd_versor(9, 9, rep_lane, &rot_i, &mut ww);
                    sum += ww[0] + ww[2024];
                }
            }
            black_box(sum)
        })
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_single_rotation_setup,
    bench_rotate_sp,
    bench_batch_1024_pairs,
    bench_benzene_scf_versor,
    bench_rotatd_phases
);
criterion_main!(benches);
