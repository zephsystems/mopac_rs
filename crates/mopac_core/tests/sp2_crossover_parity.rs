#![cfg(feature = "versor")]

use mopac_core::parameters::ParameterModel;
use mopac_core::parameters::pm6::Pm6Model;
use mopac_core::scf::density::compute_density_matrix;
use mopac_core::scf::eigensolver::diagonalize_symmetric_with_work;
use mopac_core::scf::scf_loop::{ScfOptions, run_rhf_scf_with_options};
use mopac_core::types::{AlignedMatrix, MolecularBatch, ScfWorkspace};
use std::time::Instant;
use versorc_math::sp2::{BcsrSp2Workspace, Sp2Config, sp2_purify_bcsr_into};

const EV_TO_KCAL_MOL: f64 = 23.060_547_830_619_03;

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

fn normalize(a: [f64; 3]) -> [f64; 3] {
    let n = dot(a, a).sqrt();
    assert!(n > 1e-12);
    scale(a, 1.0 / n)
}

fn place_nerf(
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
    r: f64,
    theta_deg: f64,
    chi_deg: f64,
) -> [f64; 3] {
    let bc = normalize(sub(c, b));
    let n = normalize(cross(sub(b, a), bc));
    let m = cross(n, bc);
    let theta = theta_deg.to_radians();
    let chi = chi_deg.to_radians();
    let d_bc = -r * theta.cos();
    let d_perp = r * theta.sin();
    add(
        c,
        add(
            scale(bc, d_bc),
            add(scale(m, d_perp * chi.cos()), scale(n, d_perp * chi.sin())),
        ),
    )
}

fn build_polyalanine_alpha_helix(k: usize) -> (Vec<u8>, Vec<[f64; 3]>) {
    let phi = -57.0_f64;
    let psi = -47.0_f64;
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

    let mut z = Vec::with_capacity(10 * k + 3);
    let mut coords = Vec::with_capacity(10 * k + 3);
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
            let p_oh_o = place_nerf(p_n, p_ca, p_c, r_c_oh, 114.0, psi);
            z.push(8);
            coords.push(p_oh_o);
            let p_oh_h = place_nerf(p_ca, p_c, p_oh_o, r_o_h, 108.0, 180.0);
            z.push(1);
            coords.push(p_oh_h);
        }

        let p_cb = place_nerf(prev_c, p_n, p_ca, r_ca_cb, 110.4, phi - 122.4);
        z.push(6);
        coords.push(p_cb);

        let p_ha = place_nerf(prev_c, p_n, p_ca, r_ca_ha, 108.5, phi + 122.4);
        z.push(1);
        coords.push(p_ha);

        for m_idx in 0..3 {
            let p_hb = place_nerf(p_n, p_ca, p_cb, r_cb_hb, 109.5, 60.0 + 120.0 * m_idx as f64);
            z.push(1);
            coords.push(p_hb);
        }

        if res == 0 {
            let p_h1 = place_nerf(p_c, p_ca, p_n, r_n_h, 111.0, 60.0);
            z.push(1);
            coords.push(p_h1);
            let p_h2 = place_nerf(p_c, p_ca, p_n, r_n_h, 111.0, -60.0);
            z.push(1);
            coords.push(p_h2);
        } else {
            let p_hn = place_nerf(prev_ca, prev_c, p_n, r_n_h, 119.0, 0.0);
            z.push(1);
            coords.push(p_hn);
        }

        prev_n = p_n;
        prev_ca = p_ca;
        prev_c = p_c;
    }
    (z, coords)
}

fn init_pdiag_density(batch: &MolecularBatch, model: &Pm6Model, ws: &mut ScfWorkspace) {
    ws.density.data.fill(0.0);
    for i in 0..batch.natoms {
        let p_i = model.get_element(batch.atomic_numbers[i]).unwrap();
        let off = batch.orbital_offsets[i];
        let norb = batch.basis_types[i].num_orbitals();
        let pop = p_i.core_charge / (norb as f64);
        for o in 0..norb {
            ws.density.set(off + o, off + o, pop);
        }
    }
}

#[test]
fn test_sp2_dispatcher_routes_below_and_above_crossover() {
    let (z, coords) = build_polyalanine_alpha_helix(4); // S1_Ala4: 43 atoms, 106 orbitals
    let model = Pm6Model;
    let batch = MolecularBatch::new_for_model(z, &coords, &model);
    assert_eq!(batch.norbs, 106);

    // 1. Default sp2_crossover_orbs = 1500 routes S1 (106 < 1500) to faer
    let mut ws_faer = ScfWorkspace::allocate(batch.norbs);
    init_pdiag_density(&batch, &model, &mut ws_faer);
    let opts_default = ScfOptions {
        max_iter: 80,
        energy_tol_ev: 1e-8,
        density_tol: 1e-7,
        use_nddo: true,
        reuse_density: true,
        ..Default::default()
    };
    assert_eq!(opts_default.sp2_crossover_orbs, 1500);
    assert!((opts_default.sp2_block_tol - 1e-8).abs() < 1e-15);

    let res_faer = run_rhf_scf_with_options(&batch, &model, &mut ws_faer, &opts_default);
    assert!(res_faer.converged);
    assert!(res_faer.lumo_energy_ev - res_faer.homo_energy_ev > 1.0);

    // 2. Lower threshold triggers SP2 BCSR cleanly inside mopac_core SCF
    let mut ws_sp2 = ScfWorkspace::allocate(batch.norbs);
    init_pdiag_density(&batch, &model, &mut ws_sp2);
    let opts_sp2 = ScfOptions {
        sp2_crossover_orbs: 100,
        sp2_block_tol: 1e-9,
        ..opts_default
    };
    let res_sp2 = run_rhf_scf_with_options(&batch, &model, &mut ws_sp2, &opts_sp2);
    assert!(res_sp2.converged);

    let de_per_atom_kcal = ((res_sp2.total_energy_ev - res_faer.total_energy_ev).abs()
        * EV_TO_KCAL_MOL)
        / (batch.natoms as f64);
    assert!(
        de_per_atom_kcal <= 1e-8,
        "S1 dispatcher energy mismatch: {:.3e} kcal/mol/at",
        de_per_atom_kcal
    );
    // SP2 active path skips canonical eigenvalues (homo=lumo=0.0)
    assert_eq!(res_sp2.homo_energy_ev, 0.0);
    assert_eq!(res_sp2.lumo_energy_ev, 0.0);
}

#[test]
fn test_sp2_d_orbital_threshold_bump_and_persistent_workspace_latch() {
    let model = Pm6Model;

    // 1. Sulfur-containing molecule (H2S: S has 9-orbital spd basis) must raise effective
    //    SP2 crossover threshold to >= 2000 orbitals, keeping it on exact faer EVD even when
    //    `sp2_crossover_orbs` is below its orbital count.
    let z_h2s = vec![16u8, 1, 1];
    let coords_h2s = vec![[0.0, 0.0, 0.0], [0.96, 0.94, 0.0], [-0.96, 0.94, 0.0]];
    let batch_h2s = MolecularBatch::new_for_model(z_h2s, &coords_h2s, &model);
    assert_eq!(batch_h2s.norbs, 11);
    let mut ws_s = ScfWorkspace::allocate(batch_h2s.norbs);
    let opts_low = ScfOptions {
        sp2_crossover_orbs: 5,
        sp2_block_tol: 1e-8,
        ..Default::default()
    };
    let res_s = run_rhf_scf_with_options(&batch_h2s, &model, &mut ws_s, &opts_low);
    assert!(res_s.converged);
    assert!(
        res_s.lumo_energy_ev - res_s.homo_energy_ev > 1.0,
        "Sulfur d-orbital system (<2000 orbs) must stay on faer EVD, got gap={}",
        res_s.lumo_energy_ev - res_s.homo_energy_ev
    );

    // 2. Persistent `sp2_latched_off` on ScfWorkspace survives `reset_for_new_geometry`
    //    across MD steps, keeping subsequent SCF steps on faer without retrying SP2,
    //    and clears cleanly on full `reset()`.
    let (z_ala4, coords_ala4) = build_polyalanine_alpha_helix(4);
    let batch_ala4 = MolecularBatch::new_for_model(z_ala4, &coords_ala4, &model);
    let mut ws = ScfWorkspace::allocate(batch_ala4.norbs);
    ws.sp2_latched_off = true;
    ws.reset_for_new_geometry(false);
    assert!(
        ws.sp2_latched_off,
        "reset_for_new_geometry must preserve sp2_latched_off across BOMD steps"
    );
    init_pdiag_density(&batch_ala4, &model, &mut ws);
    let opts_sp2 = ScfOptions {
        max_iter: 80,
        energy_tol_ev: 1e-8,
        density_tol: 1e-7,
        use_nddo: true,
        reuse_density: true,
        sp2_crossover_orbs: 50,
        sp2_block_tol: 1e-9,
        ..Default::default()
    };
    let res_latched = run_rhf_scf_with_options(&batch_ala4, &model, &mut ws, &opts_sp2);
    assert!(res_latched.converged);
    assert!(
        res_latched.lumo_energy_ev - res_latched.homo_energy_ev > 1.0,
        "Latched workspace must stay on faer EVD without re-entering SP2"
    );

    ws.reset();
    assert!(
        !ws.sp2_latched_off,
        "Full ScfWorkspace::reset() must clear sp2_latched_off for a new system"
    );
}

#[test]
#[ignore = "Heavy release regression benchmark (~3 min). Run with: RUSTFLAGS='-C target-cpu=native' cargo test --release -p mopac_core --features versor --test sp2_crossover_parity -- --ignored --nocapture"]
fn test_s4_ala90_and_s5_ala180_sp2_parity_and_speedup() {
    let model = Pm6Model;
    println!("\n=== MOPAC_CORE SP2 CROSSOVER REGRESSION AUDIT (S4_Ala90 & S5_Ala180) ===");

    for &(label, k, min_solve_speedup) in
        &[("S4_Ala90", 90usize, 1.8), ("S5_Ala180", 180usize, 10.0)]
    {
        let (z, coords) = build_polyalanine_alpha_helix(k);
        let batch = MolecularBatch::new_for_model(z, &coords, &model);
        let total_valence: f64 = batch
            .atomic_numbers
            .iter()
            .map(|&at| model.get_element(at).unwrap().core_charge)
            .sum();
        let nocc = (total_valence.round() as usize) / 2;

        let mut offsets: Vec<u32> = batch.orbital_offsets.iter().map(|&o| o as u32).collect();
        offsets.push(batch.norbs as u32);
        let max_dim = batch
            .basis_types
            .iter()
            .map(|b| b.num_orbitals())
            .max()
            .unwrap_or(1);

        // --- Baseline: faer self_adjoint_evd (sp2_crossover_orbs = usize::MAX) ---
        let mut ws_faer = ScfWorkspace::allocate(batch.norbs);
        init_pdiag_density(&batch, &model, &mut ws_faer);
        let opts_faer = ScfOptions {
            max_iter: 80,
            energy_tol_ev: 1e-8,
            density_tol: 1e-7,
            use_nddo: true,
            reuse_density: true,
            sp2_crossover_orbs: usize::MAX,
            ..Default::default()
        };
        let t_faer_scf = Instant::now();
        let res_faer = run_rhf_scf_with_options(&batch, &model, &mut ws_faer, &opts_faer);
        let faer_scf_ms = t_faer_scf.elapsed().as_secs_f64() * 1000.0;
        assert!(res_faer.converged, "{} faer SCF did not converge", label);

        // Isolated single-step density solve timing on converged Fock
        let mut p_tmp = AlignedMatrix::zeroed(batch.norbs, batch.norbs);
        let mut work = AlignedMatrix::zeroed(batch.norbs, batch.norbs);
        let mut evals = ws_faer.eigenvalues.clone();
        let mut evecs = ws_faer.eigenvectors.clone();
        diagonalize_symmetric_with_work(&ws_faer.fock, &mut work, &mut evals, &mut evecs);
        let t_faer_solve = Instant::now();
        diagonalize_symmetric_with_work(&ws_faer.fock, &mut work, &mut evals, &mut evecs);
        compute_density_matrix(&evecs, nocc, &mut p_tmp);
        let faer_solve_ms = t_faer_solve.elapsed().as_secs_f64() * 1000.0;

        for &tau in &[1e-8_f64, 1e-9_f64] {
            let mut ws_sp2 = ScfWorkspace::allocate(batch.norbs);
            init_pdiag_density(&batch, &model, &mut ws_sp2);
            let opts_sp2 = ScfOptions {
                max_iter: 80,
                energy_tol_ev: 1e-8,
                density_tol: 1e-7,
                use_nddo: true,
                reuse_density: true,
                sp2_crossover_orbs: 1500,
                sp2_block_tol: tau,
                ..Default::default()
            };
            let t_sp2_scf = Instant::now();
            let res_sp2 = run_rhf_scf_with_options(&batch, &model, &mut ws_sp2, &opts_sp2);
            let sp2_scf_ms = t_sp2_scf.elapsed().as_secs_f64() * 1000.0;
            assert!(
                res_sp2.converged,
                "{} SP2 (tau={:.0e}) SCF did not converge (dP={:.3e})",
                label, tau, res_sp2.density_change
            );

            // Isolated SP2 density solve timing on converged Fock
            let mut bcsr_ws = BcsrSp2Workspace::new(batch.natoms, max_dim);
            let sp2_cfg = Sp2Config {
                tau,
                ..Default::default()
            };
            let _ = sp2_purify_bcsr_into(
                &ws_sp2.fock.data,
                &offsets,
                batch.norbs,
                nocc,
                &sp2_cfg,
                &mut bcsr_ws,
                &mut p_tmp.data,
            );
            let t_sp2_solve = Instant::now();
            let diag = sp2_purify_bcsr_into(
                &ws_sp2.fock.data,
                &offsets,
                batch.norbs,
                nocc,
                &sp2_cfg,
                &mut bcsr_ws,
                &mut p_tmp.data,
            );
            let sp2_solve_ms = t_sp2_solve.elapsed().as_secs_f64() * 1000.0;

            let de_per_atom_kcal = ((res_sp2.total_energy_ev - res_faer.total_energy_ev).abs()
                * EV_TO_KCAL_MOL)
                / (batch.natoms as f64);
            let total_scf_speedup = faer_scf_ms / sp2_scf_ms;
            let solve_speedup = faer_solve_ms / sp2_solve_ms;

            println!(
                "  {:<10} (N_at={:4}, N_orb={:4}, tau={:.0e}) | iters: faer={:2} sp2={:2} | E_tot diff={:.3e} kcal/mol/at | Total SCF: {:.1} ms vs {:.1} ms ({:.2}x) | Solver: {:.1} ms vs {:.1} ms ({:.2}x, sp2_it={})",
                label,
                batch.natoms,
                batch.norbs,
                tau,
                res_faer.iterations,
                res_sp2.iterations,
                de_per_atom_kcal,
                faer_scf_ms,
                sp2_scf_ms,
                total_scf_speedup,
                faer_solve_ms,
                sp2_solve_ms,
                solve_speedup,
                diag.iterations,
            );

            assert!(
                de_per_atom_kcal <= 1e-4,
                "{} tau={:.0e}: energy parity failed ({:.3e} > 1e-4 kcal/mol/atom)",
                label,
                tau,
                de_per_atom_kcal
            );
            if (tau - 1e-8).abs() < 1e-15 {
                assert!(
                    solve_speedup >= min_solve_speedup,
                    "{} tau=1e-8: solver speedup {:.2}x < {:.2}x target",
                    label,
                    solve_speedup,
                    min_solve_speedup
                );
            }
        }
    }
}
