//! Multi-topology triplicate scaling audit comparing dense `faer` EVD vs. sparse `O(N)` SP2.
//!
//! Run with:
//! ```bash
//! RAYON_NUM_THREADS=8 RUSTFLAGS="-C target-cpu=native" \
//!   cargo run --release -p mopac_core --features versor --example sp2_triplicate_audit
//! ```

use mopac_core::constants::codata2018::EV_TO_KCAL_MOL;
use mopac_core::parameters::ParameterModel;
use mopac_core::parameters::pm6::Pm6Model;
use mopac_core::scf::density::compute_density_matrix;
use mopac_core::scf::eigensolver::diagonalize_symmetric_with_work;
use mopac_core::scf::scf_loop::{ScfOptions, run_rhf_scf_with_options};
use mopac_core::types::{AlignedMatrix, MolecularBatch, ScfWorkspace};
use std::time::Instant;
use versorc_math::sp2::{BcsrSp2Workspace, Sp2Config, sp2_purify_bcsr_into};

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm(a: [f64; 3]) -> [f64; 3] {
    scale(a, 1.0 / dot(a, a).sqrt())
}

fn place_nerf(a: [f64; 3], b: [f64; 3], c: [f64; 3], r: f64, th: f64, ch: f64) -> [f64; 3] {
    let bc = norm(sub(c, b));
    let n = norm(cross(sub(b, a), bc));
    let m = cross(n, bc);
    let (th, ch) = (th.to_radians(), ch.to_radians());
    add(
        c,
        add(
            scale(bc, -r * th.cos()),
            add(
                scale(m, r * th.sin() * ch.cos()),
                scale(n, r * th.sin() * ch.sin()),
            ),
        ),
    )
}

fn build_polypeptide(k: usize, phi: f64, psi: f64, serine: bool) -> (Vec<u8>, Vec<[f64; 3]>) {
    let omega = 180.0_f64;
    let (r_n_ca, r_ca_c, r_c_n): (f64, f64, f64) = (1.458, 1.525, 1.329);
    let (r_c_o, r_c_oh, r_o_h): (f64, f64, f64) = (1.231, 1.345, 0.970);
    let (r_ca_cb, r_n_h, r_ca_ha, r_cb_hb): (f64, f64, f64, f64) = (1.521, 1.010, 1.090, 1.090);
    let (a_c_n_ca, a_n_ca_c, a_ca_c_n, a_ca_c_o): (f64, f64, f64, f64) =
        (121.7, 111.2, 116.2, 120.8);

    let p_n0 = [0.0, 0.0, 0.0];
    let p_ca0 = [r_n_ca, 0.0, 0.0];
    let seed_c = [
        r_c_n * a_c_n_ca.to_radians().cos(),
        r_c_n * a_c_n_ca.to_radians().sin(),
        0.0,
    ];
    let seed_ca = place_nerf(p_ca0, p_n0, seed_c, r_ca_c, a_ca_c_n, omega);

    let (mut z, mut coords) = (Vec::new(), Vec::new());
    let (mut prev_n, mut prev_ca, mut prev_c) = ([0.0; 3], seed_ca, seed_c);
    for res in 0..k {
        let p_n = if res == 0 {
            [0.0, 0.0, 0.0]
        } else {
            place_nerf(prev_n, prev_ca, prev_c, r_c_n, a_ca_c_n, psi)
        };
        z.push(7);
        coords.push(p_n);
        let p_ca = if res == 0 {
            [r_n_ca, 0.0, 0.0]
        } else {
            place_nerf(prev_ca, prev_c, p_n, r_n_ca, a_c_n_ca, omega)
        };
        z.push(6);
        coords.push(p_ca);
        let p_c = place_nerf(prev_c, p_n, p_ca, r_ca_c, a_n_ca_c, phi);
        z.push(6);
        coords.push(p_c);
        let p_o = place_nerf(p_n, p_ca, p_c, r_c_o, a_ca_c_o, psi + 180.0);
        z.push(8);
        coords.push(p_o);
        if res + 1 == k {
            let po = place_nerf(p_n, p_ca, p_c, r_c_oh, 114.0, psi);
            z.push(8);
            coords.push(po);
            z.push(1);
            coords.push(place_nerf(p_ca, p_c, po, r_o_h, 108.0, 180.0));
        }
        let pb = place_nerf(prev_c, p_n, p_ca, r_ca_cb, 110.4, phi - 122.4);
        z.push(6);
        coords.push(pb);
        z.push(1);
        coords.push(place_nerf(prev_c, p_n, p_ca, r_ca_ha, 108.5, phi + 122.4));
        if serine {
            let chi = if phi < -100.0 { 180.0 } else { 60.0 };
            let p_og = place_nerf(p_n, p_ca, pb, 1.417, 111.0, chi);
            z.push(8);
            coords.push(p_og);
            z.push(1);
            coords.push(place_nerf(p_n, p_ca, pb, r_cb_hb, 109.5, chi + 120.0));
            z.push(1);
            coords.push(place_nerf(p_n, p_ca, pb, r_cb_hb, 109.5, chi - 120.0));
            z.push(1);
            coords.push(place_nerf(p_ca, pb, p_og, 0.960, 109.5, 180.0));
        } else {
            for m in 0..3 {
                z.push(1);
                coords.push(place_nerf(
                    p_n,
                    p_ca,
                    pb,
                    r_cb_hb,
                    109.5,
                    60.0 + 120.0 * m as f64,
                ));
            }
        }
        if res == 0 {
            z.push(1);
            coords.push(place_nerf(p_c, p_ca, p_n, r_n_h, 111.0, 60.0));
            z.push(1);
            coords.push(place_nerf(p_c, p_ca, p_n, r_n_h, 111.0, -60.0));
        } else {
            z.push(1);
            coords.push(place_nerf(prev_ca, prev_c, p_n, r_n_h, 119.0, 0.0));
        }
        prev_n = p_n;
        prev_ca = p_ca;
        prev_c = p_c;
    }
    (z, coords)
}

fn init_pdiag(batch: &MolecularBatch, model: &Pm6Model, ws: &mut ScfWorkspace) {
    ws.density.data.fill(0.0);
    for i in 0..batch.natoms {
        let p = model.get_element(batch.atomic_numbers[i]).unwrap();
        let off = batch.orbital_offsets[i];
        let n = batch.basis_types[i].num_orbitals();
        for o in 0..n {
            ws.density.set(off + o, off + o, p.core_charge / n as f64);
        }
    }
}

fn mean_sd(xs: &[f64]) -> (f64, f64) {
    let m = xs.iter().sum::<f64>() / xs.len() as f64;
    let var = xs.iter().map(|&x| (x - m) * (x - m)).sum::<f64>()
        / (xs.len().saturating_sub(1).max(1) as f64);
    (m, var.sqrt())
}

fn main() {
    let model = Pm6Model;
    println!("=== MULTI-TOPOLOGY TRIPLICATE SP2 SCALING AUDIT (n=3 replicates) ===");
    let cases: &[(&str, usize, f64, f64, bool, bool)] = &[
        ("Ala_alpha_90", 90, -57.0, -47.0, false, true),
        ("Ala_310_90", 90, -49.0, -26.0, false, true),
        ("Ser_beta_78", 78, -139.0, 135.0, true, true),
        ("Ala_beta_90", 90, -139.0, 135.0, false, true),
        ("Ala_alpha_180", 180, -57.0, -47.0, false, false),
        ("Ser_beta_155", 155, -139.0, 135.0, true, false),
        ("Ala_beta_180", 180, -139.0, 135.0, false, false),
    ];

    for &(name, k, phi, psi, ser, do_faer_full) in cases {
        let (z, coords) = build_polypeptide(k, phi, psi, ser);
        let batch = MolecularBatch::new_for_model(z, &coords, &model);
        let total_val: f64 = batch
            .atomic_numbers
            .iter()
            .map(|&at| model.get_element(at).unwrap().core_charge)
            .sum();
        assert_eq!(total_val.round() as usize % 2, 0, "{name}: odd electrons");
        let nocc = (total_val.round() as usize) / 2;
        let mut offsets: Vec<u32> = batch.orbital_offsets.iter().map(|&o| o as u32).collect();
        offsets.push(batch.norbs as u32);
        let max_dim = batch
            .basis_types
            .iter()
            .map(|b| b.num_orbitals())
            .max()
            .unwrap_or(1);

        let mut ws_sp2 = ScfWorkspace::allocate(batch.norbs);
        init_pdiag(&batch, &model, &mut ws_sp2);
        let opts_sp2 = ScfOptions {
            max_iter: 80,
            energy_tol_ev: 1e-8,
            density_tol: 1e-7,
            use_nddo: true,
            reuse_density: true,
            sp2_crossover_orbs: 1500,
            sp2_block_tol: 1e-8,
            ..Default::default()
        };
        let t_s = Instant::now();
        let res_sp2 = run_rhf_scf_with_options(&batch, &model, &mut ws_sp2, &opts_sp2);
        let sp2_scf_ms = t_s.elapsed().as_secs_f64() * 1000.0;

        let mut de_str = String::from("n/a (solver-only)");
        let mut faer_scf_str = String::from("skipped");
        if do_faer_full {
            let mut ws_f = ScfWorkspace::allocate(batch.norbs);
            init_pdiag(&batch, &model, &mut ws_f);
            let opts_f = ScfOptions {
                max_iter: 80,
                energy_tol_ev: 1e-8,
                density_tol: 1e-7,
                use_nddo: true,
                reuse_density: true,
                sp2_crossover_orbs: usize::MAX,
                ..Default::default()
            };
            let t_f = Instant::now();
            let res_f = run_rhf_scf_with_options(&batch, &model, &mut ws_f, &opts_f);
            let faer_scf_ms = t_f.elapsed().as_secs_f64() * 1000.0;
            let de = ((res_sp2.total_energy_ev - res_f.total_energy_ev).abs() * EV_TO_KCAL_MOL)
                / (batch.natoms as f64);
            de_str = format!("{de:.2e} kcal/mol/at");
            faer_scf_str = format!("{faer_scf_ms:.1} ms ({:.2}x)", faer_scf_ms / sp2_scf_ms);
        }

        let mut p_tmp = AlignedMatrix::zeroed(batch.norbs, batch.norbs);
        let mut work = AlignedMatrix::zeroed(batch.norbs, batch.norbs);
        let (mut evals, mut evecs) = (ws_sp2.eigenvalues.clone(), ws_sp2.eigenvectors.clone());
        diagonalize_symmetric_with_work(&ws_sp2.fock, &mut work, &mut evals, &mut evecs);
        compute_density_matrix(&evecs, nocc, &mut p_tmp);
        let mut bws = BcsrSp2Workspace::new(batch.natoms, max_dim);
        let cfg = Sp2Config {
            tau: 1e-8,
            ..Default::default()
        };
        let warm_diag = sp2_purify_bcsr_into(
            &ws_sp2.fock.data,
            &offsets,
            batch.norbs,
            nocc,
            &cfg,
            &mut bws,
            &mut p_tmp.data,
        );

        let mut faer_reps = Vec::with_capacity(3);
        let mut sp2_reps = Vec::with_capacity(3);
        for _ in 0..3 {
            let tf = Instant::now();
            diagonalize_symmetric_with_work(&ws_sp2.fock, &mut work, &mut evals, &mut evecs);
            compute_density_matrix(&evecs, nocc, &mut p_tmp);
            faer_reps.push(tf.elapsed().as_secs_f64() * 1000.0);

            let ts = Instant::now();
            let _ = sp2_purify_bcsr_into(
                &ws_sp2.fock.data,
                &offsets,
                batch.norbs,
                nocc,
                &cfg,
                &mut bws,
                &mut p_tmp.data,
            );
            sp2_reps.push(ts.elapsed().as_secs_f64() * 1000.0);
        }
        let (fm, fsd) = mean_sd(&faer_reps);
        let (sm, ssd) = mean_sd(&sp2_reps);
        let gap = if nocc > 0 && nocc < evals.len() {
            evals[nocc] - evals[nocc - 1]
        } else {
            f64::NAN
        };
        println!(
            "{name:<14} | {:4} at, {:4} orb | gap={gap:.2} eV | sp2_scf={sp2_scf_ms:7.1} ms (conv={}, it={}) | faer_scf={faer_scf_str:<20} | dE={de_str:<18} | EVD={fm:8.1}+/-{fsd:5.1} ms | SP2={sm:6.1}+/-{ssd:4.1} ms (sp2_it={}, conv={}, blkNNZ={:.1}%) | speedup={:.2}x",
            batch.natoms,
            batch.norbs,
            res_sp2.converged,
            res_sp2.iterations,
            warm_diag.iterations,
            warm_diag.converged,
            warm_diag.final_block_density * 100.0,
            fm / sm,
        );
    }
}
