use mopac_core::constants::codata2018::EV_TO_KCAL_MOL;
use mopac_core::corrections::dispersion::DispersionModel;
use mopac_core::corrections::h_bonds4::H4Parameters;
use mopac_core::export::trajectory::ExtendedXyzWriter;
use mopac_core::gradients::nuclear_gradients::GradientWorkspace;
use mopac_core::md::{
    BomdEnsemble, BomdOptions, BomdWorkspace, DensityExtrapolation, InitialVelocities,
    run_bomd_with_callback,
};
use mopac_core::parameters::ParameterModel;
use mopac_core::parameters::pm6::Pm6Model;
#[cfg(feature = "versor")]
use mopac_core::scf::density::compute_density_matrix;
#[cfg(feature = "versor")]
use mopac_core::scf::eigensolver::diagonalize_symmetric_with_work;
use mopac_core::scf::scf_loop::{
    ScfOptions, run_rhf_scf_adaptive_with_nddo_cosmo_and_charge, run_rhf_scf_with_options,
};
use mopac_core::solvation::{CosmoParams, GbsaParams};
#[cfg(feature = "versor")]
use mopac_core::types::AlignedMatrix;
use mopac_core::types::{MolecularBatch, ScfWorkspace};
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;
#[cfg(feature = "versor")]
use versorc_math::sp2::{BcsrSp2Workspace, Sp2Config, sp2_purify_bcsr};

fn sym_to_z(s: &str) -> u8 {
    match s {
        "H" => 1,
        "C" => 6,
        "N" => 7,
        "O" => 8,
        "S" => 16,
        _ => panic!("Unsupported element symbol: {s}"),
    }
}

fn load_xyz(path: &str) -> (Vec<u8>, Vec<[f64; 3]>) {
    let text = std::fs::read_to_string(path).expect("read xyz");
    let mut lines = text.lines();
    let n: usize = lines.next().unwrap().trim().parse().unwrap();
    let _comment = lines.next();
    let mut z = Vec::with_capacity(n);
    let mut coords = Vec::with_capacity(n);
    for l in lines.take(n) {
        let p: Vec<&str> = l.split_whitespace().collect();
        z.push(sym_to_z(p[0]));
        coords.push([
            p[1].parse().unwrap(),
            p[2].parse().unwrap(),
            p[3].parse().unwrap(),
        ]);
    }
    (z, coords)
}

fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// Exact NDDO Wiberg bond order $B_{AB} = \sum_{\mu \in A} \sum_{\nu \in B} P_{\mu\nu}^2$.
fn wiberg_bond_order(batch: &MolecularBatch, p: &[f64], a: usize, b: usize) -> f64 {
    let n = batch.norbs;
    let oa = batch.orbital_offsets[a];
    let na = batch.basis_types[a].num_orbitals();
    let ob = batch.orbital_offsets[b];
    let nb = batch.basis_types[b].num_orbitals();
    let mut sum = 0.0f64;
    for mu in oa..(oa + na) {
        for nu in ob..(ob + nb) {
            let v = p[mu * n + nu];
            sum += v * v;
        }
    }
    sum
}

/// Translation-centered RMSD (exact upper bound / aligns centers of mass; for short 10-20 fs
/// zero-COM-momentum trajectories rotational drift is negligible).
fn simple_subset_rmsd(ref_coords: &[[f64; 3]], cur_coords: &[[f64; 3]], idxs: &[usize]) -> f64 {
    let m = idxs.len() as f64;
    let mut c_ref = [0.0; 3];
    let mut c_cur = [0.0; 3];
    for &i in idxs {
        for k in 0..3 {
            c_ref[k] += ref_coords[i][k] / m;
            c_cur[k] += cur_coords[i][k] / m;
        }
    }
    let mut s = 0.0f64;
    for &i in idxs {
        for k in 0..3 {
            let d = (cur_coords[i][k] - c_cur[k]) - (ref_coords[i][k] - c_ref[k]);
            s += d * d;
        }
    }
    (s / m).sqrt()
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

fn bench_subdir(sub: &str) -> String {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/gromacs_vs_quantum")
        .join(sub)
        .to_string_lossy()
        .into_owned()
}

fn run_event2_proton_transfer() {
    let dir = bench_subdir("proton_transfer");
    let (z, coords) = load_xyz(&format!("{dir}/asp_his_em.xyz"));
    let model = Pm6Model;
    let mut batch = MolecularBatch::new_for_model(z.clone(), &coords, &model);
    let mut scf_ws = ScfWorkspace::allocate(batch.norbs);
    let mut grad_ws = GradientWorkspace::allocate(batch.norbs);
    let mut drc_ws = BomdWorkspace::allocate(&batch);

    // Indices from asp_his_em.pdb: OD1=14, OD2=15, NE2=42, HE2=43
    let (idx_od1, idx_od2, idx_n, idx_h) = (14usize, 15usize, 42usize, 43usize);

    println!(
        "\n=== EVENT 2: SPONTANEOUS PROTON TRANSFER (Asp-His Salt Bridge, {} atoms, {} orbs) ===",
        batch.natoms, batch.norbs
    );
    println!(
        "  Start (AMBER EM): d(N-H)={:.4} A, d(OD2-H)={:.4} A, d(OD1-H)={:.4} A",
        dist3(coords[idx_n], coords[idx_h]),
        dist3(coords[idx_od2], coords[idx_h]),
        dist3(coords[idx_od1], coords[idx_h]),
    );

    let total_steps = 600usize; // 300 fs
    let opts = BomdOptions {
        time_step_fs: 0.5,
        total_steps,
        ensemble: BomdEnsemble::NvtCsvr {
            tau_fs: 20.0,
            seed: 20261209,
        },
        target_temperature_k: 300.0,
        recording_interval: 2, // every 1.0 fs
        initial_velocities: InitialVelocities::MaxwellBoltzmann {
            temperature_k: 300.0,
            seed: Some(20261209),
        },
        use_nddo: true,
        scf_energy_tol: 1e-8,
        scf_density_tol: 1e-6,
        max_scf_iter: 80,
        charge: 0,
        dispersion: Some(DispersionModel::D3Bj),
        h4_params: Some(H4Parameters::default()),
        use_hh_repulsion: true,
        density_extrapolation: DensityExtrapolation::XlBomdK3,
        record_mulliken_charges: true,
        ..Default::default()
    };

    let mut xyz_writer = ExtendedXyzWriter::new(
        File::create(format!("{dir}/mopac_proton_transfer.extxyz")).unwrap(),
        10,
    );
    let t0 = Instant::now();
    let res = run_bomd_with_callback(
        &mut batch,
        &model,
        &mut scf_ws,
        &mut grad_ws,
        &mut drc_ws,
        &opts,
        |frame| {
            xyz_writer.write_frame(&z, frame).unwrap();
        },
    );
    let wall_s = t0.elapsed().as_secs_f64();
    xyz_writer.flush().unwrap();

    // Evaluate exact Wiberg bond orders on every recorded frame (warm-started SCF)
    let mut csv =
        std::io::BufWriter::new(File::create(format!("{dir}/mopac_proton_transfer.csv")).unwrap());
    writeln!(
        csv,
        "step,time_fs,d_nh_a,d_oh_a,d_on_a,wiberg_nh,wiberg_oh,q_o,q_h,q_n,temp_k"
    )
    .unwrap();

    let mut sp_ws = ScfWorkspace::allocate(batch.norbs);
    let mut transfer_time_fs: Option<f64> = None;
    let mut first_row = None;
    let mut last_row = None;

    for (k, frame) in res.frames.iter().enumerate() {
        let b_fr = MolecularBatch::new_for_model(z.clone(), &frame.coordinates, &model);
        if k > 0 {
            sp_ws.reset_for_new_geometry(true);
        } else {
            sp_ws.reset();
        }
        let sp_opts = ScfOptions {
            max_iter: 80,
            energy_tol_ev: 1e-8,
            density_tol: 1e-6,
            use_nddo: true,
            charge: 0,
            reuse_density: k > 0,
            skip_final_canonical_diag: true,
            ..Default::default()
        };
        let mut sp_res = run_rhf_scf_with_options(&b_fr, &model, &mut sp_ws, &sp_opts);
        if !sp_res.converged {
            sp_res = run_rhf_scf_adaptive_with_nddo_cosmo_and_charge(
                &b_fr, &model, &mut sp_ws, 80, 1e-8, 1e-6, true, None, 0,
            );
        }
        assert!(
            sp_res.converged,
            "Event 2 Wiberg SCF failed to converge at step {}",
            frame.step
        );

        let d_nh = dist3(frame.coordinates[idx_n], frame.coordinates[idx_h]);
        let d_od1 = dist3(frame.coordinates[idx_od1], frame.coordinates[idx_h]);
        let d_od2 = dist3(frame.coordinates[idx_od2], frame.coordinates[idx_h]);
        let (idx_o, d_oh) = if d_od2 <= d_od1 {
            (idx_od2, d_od2)
        } else {
            (idx_od1, d_od1)
        };
        let d_on = dist3(frame.coordinates[idx_o], frame.coordinates[idx_n]);
        let b_nh = wiberg_bond_order(&b_fr, &sp_ws.density.data, idx_n, idx_h);
        let b_oh = wiberg_bond_order(&b_fr, &sp_ws.density.data, idx_o, idx_h);
        let q_o = frame.mulliken_charges[idx_o];
        let q_h = frame.mulliken_charges[idx_h];
        let q_n = frame.mulliken_charges[idx_n];

        if transfer_time_fs.is_none() && d_oh < d_nh && b_oh > b_nh {
            transfer_time_fs = Some(frame.time_fs);
        }
        let tuple = (frame.time_fs, d_nh, d_oh, b_nh, b_oh, q_o, q_h, q_n);
        if first_row.is_none() {
            first_row = Some(tuple);
        }
        last_row = Some(tuple);

        writeln!(
            csv,
            "{},{:.2},{:.5},{:.5},{:.5},{:.5},{:.5},{:.5},{:.5},{:.5},{:.2}",
            frame.step,
            frame.time_fs,
            d_nh,
            d_oh,
            d_on,
            b_nh,
            b_oh,
            q_o,
            q_h,
            q_n,
            frame.temperature_k
        )
        .unwrap();
    }
    csv.flush().unwrap();

    let f0 = first_row.unwrap();
    let fl = last_row.unwrap();
    println!(
        "  Done {} steps ({:.1} fs) in {:.2} s ({:.2} ms/step), mean SCF={:.2}, T={:.2}+/-{:.2} K",
        total_steps,
        total_steps as f64 * 0.5,
        wall_s,
        wall_s * 1000.0 / total_steps as f64,
        res.mean_scf_iterations,
        res.average_temperature_k,
        res.temperature_std_dev_k
    );
    println!(
        "  t={:5.1} fs | d(N-H)={:.4} A, d(O-H)={:.4} A | Wiberg B(N-H)={:.4}, B(O-H)={:.4} | q(O)={:+.3}, q(H)={:+.3}, q(N)={:+.3}",
        f0.0, f0.1, f0.2, f0.3, f0.4, f0.5, f0.6, f0.7
    );
    println!(
        "  t={:5.1} fs | d(N-H)={:.4} A, d(O-H)={:.4} A | Wiberg B(N-H)={:.4}, B(O-H)={:.4} | q(O)={:+.3}, q(H)={:+.3}, q(N)={:+.3}",
        fl.0, fl.1, fl.2, fl.3, fl.4, fl.5, fl.6, fl.7
    );
    println!(
        "  Spontaneous proton transfer crossing (d_OH < d_NH & B_OH > B_NH): {:?}",
        transfer_time_fs
    );
}

fn load_crambin_backbone_indices(pdb_path: &str) -> Vec<usize> {
    let mut idxs = Vec::new();
    let mut atom_idx = 0usize;
    for l in std::fs::read_to_string(pdb_path).unwrap().lines() {
        if l.starts_with("ATOM  ") {
            let name = l[12..16].trim();
            if matches!(name, "N" | "CA" | "C") {
                idxs.push(atom_idx);
            }
            atom_idx += 1;
        }
    }
    idxs
}

fn run_event3_crambin(solv_mode: &str) {
    let dir = bench_subdir("crambin");
    let (z, coords) = load_xyz(&format!("{dir}/1crn_em.xyz"));
    let bb_idxs = load_crambin_backbone_indices(&format!("{dir}/1crn_em.pdb"));
    let model = Pm6Model;
    let batch0 = MolecularBatch::new_for_model(z.clone(), &coords, &model);
    let gbsa = if solv_mode == "alpb" {
        Some(GbsaParams::default())
    } else {
        None
    };
    let cosmo = if solv_mode == "cosmo" {
        Some(CosmoParams {
            epsilon: 78.4,
            rsolv: 1.3,
        })
    } else {
        None
    };
    let solv_label = match solv_mode {
        "cosmo" => "COSMO water (eps=78.4)",
        "alpb" => "ALPB water (eps=78.4)",
        _ => "vacuum",
    };
    println!(
        "\n=== EVENT 3: CRAMBIN 1CRN [{}] ({} atoms, {} PM6 orbitals, {} backbone atoms) ===",
        solv_label,
        batch0.natoms,
        batch0.norbs,
        bb_idxs.len()
    );
    assert!(
        batch0.norbs >= 1500,
        "Crambin must exceed sp2_crossover_orbs=1500"
    );

    // 1. Frame 0 converged single-point SCF parity + SP2 sparsity/gap diagnostic on 1CRN
    let mut ws_faer = ScfWorkspace::allocate(batch0.norbs);
    init_pdiag_density(&batch0, &model, &mut ws_faer);
    let opts_faer = ScfOptions {
        max_iter: 100,
        energy_tol_ev: 1e-7,
        density_tol: 1e-6,
        level_shift_ev: if solv_mode == "cosmo" { 0.0 } else { 6.0 },
        damping: 0.5,
        use_nddo: true,
        cosmo,
        gbsa,
        reuse_density: true,
        sp2_crossover_orbs: usize::MAX,
        ..Default::default()
    };
    let t0 = Instant::now();
    let res_faer_sp = run_rhf_scf_with_options(&batch0, &model, &mut ws_faer, &opts_faer);
    let faer_sp_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut ws_sp2 = ScfWorkspace::allocate(batch0.norbs);
    init_pdiag_density(&batch0, &model, &mut ws_sp2);
    let opts_sp2 = ScfOptions {
        max_iter: 100,
        energy_tol_ev: 1e-7,
        density_tol: 1e-6,
        level_shift_ev: if solv_mode == "cosmo" { 0.0 } else { 6.0 },
        damping: 0.5,
        use_nddo: true,
        cosmo,
        gbsa,
        reuse_density: true,
        ..Default::default()
    };
    let t1 = Instant::now();
    let res_sp2_sp = run_rhf_scf_with_options(&batch0, &model, &mut ws_sp2, &opts_sp2);
    let sp2_sp_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let de_per_atom = ((res_sp2_sp.total_energy_ev - res_faer_sp.total_energy_ev).abs()
        * EV_TO_KCAL_MOL)
        / (batch0.natoms as f64);
    println!(
        "  Frame-0 SCF | faer: conv={}, it={}, gap={:.3} eV, {:.1} ms | SP2 (auto, tau=1e-8): conv={}, it={}, {:.1} ms | speedup={:.2}x | |dE|/at={:.3e} kcal/mol",
        res_faer_sp.converged,
        res_faer_sp.iterations,
        res_faer_sp.lumo_energy_ev - res_faer_sp.homo_energy_ev,
        faer_sp_ms,
        res_sp2_sp.converged,
        res_sp2_sp.iterations,
        sp2_sp_ms,
        faer_sp_ms / sp2_sp_ms,
        de_per_atom
    );

    #[cfg(feature = "versor")]
    {
        let total_val: f64 = batch0
            .atomic_numbers
            .iter()
            .map(|&at| model.get_element(at).unwrap().core_charge)
            .sum();
        let nocc = (total_val.round() as usize) / 2;
        let mut offsets: Vec<u32> = batch0.orbital_offsets.iter().map(|&o| o as u32).collect();
        offsets.push(batch0.norbs as u32);
        let max_dim = batch0
            .basis_types
            .iter()
            .map(|b| b.num_orbitals())
            .max()
            .unwrap_or(1);
        let mut p_tmp = AlignedMatrix::zeroed(batch0.norbs, batch0.norbs);
        let mut work = AlignedMatrix::zeroed(batch0.norbs, batch0.norbs);
        let mut evals = ws_faer.eigenvalues.clone();
        let mut evecs = ws_faer.eigenvectors.clone();
        let tf = Instant::now();
        diagonalize_symmetric_with_work(&ws_faer.fock, &mut work, &mut evals, &mut evecs);
        compute_density_matrix(&evecs, nocc, &mut p_tmp);
        let faer_1step_ms = tf.elapsed().as_secs_f64() * 1000.0;

        let mut bws = BcsrSp2Workspace::new(batch0.natoms, max_dim);
        let cfg = Sp2Config {
            tau: 1e-8,
            ..Default::default()
        };
        let ts = Instant::now();
        let sp2_res = sp2_purify_bcsr(
            &ws_faer.fock.data,
            &offsets,
            batch0.norbs,
            nocc,
            &cfg,
            &mut bws,
        );
        let sp2_1step_ms = ts.elapsed().as_secs_f64() * 1000.0;
        println!(
            "  1CRN 1-step solver diag | max_block_dim={} | faer_EVD={:.1} ms | SP2(1e-8)={:.1} ms (conv={}, it={}, BlkNNZ={:.2}%)",
            max_dim,
            faer_1step_ms,
            sp2_1step_ms,
            sp2_res.diagnostics.converged,
            sp2_res.diagnostics.iterations,
            sp2_res.diagnostics.final_block_density * 100.0,
        );
    }

    if std::env::args().nth(1).as_deref() == Some("crambin-diag") {
        return;
    }

    // 2. Head-to-head BOMD on Crambin: SP2 (auto) vs faer
    let sg_idxs = [37usize, 47, 226, 372, 448, 560];
    for &(label, override_cross, steps) in &[
        ("mopac-rs SP2 (auto, tau=1e-8)", None, 10usize),
        ("mopac-rs faer (EVD)", Some(usize::MAX), 10usize),
    ] {
        let mut batch = MolecularBatch::new_for_model(z.clone(), &coords, &model);
        let mut scf_ws = ScfWorkspace::allocate(batch.norbs);
        let mut grad_ws = GradientWorkspace::allocate(batch.norbs);
        let mut drc_ws = BomdWorkspace::allocate(&batch);
        let opts = BomdOptions {
            time_step_fs: 0.5,
            total_steps: steps,
            ensemble: BomdEnsemble::NvtCsvr {
                tau_fs: 20.0,
                seed: 20261209,
            },
            target_temperature_k: 300.0,
            recording_interval: 1,
            initial_velocities: InitialVelocities::MaxwellBoltzmann {
                temperature_k: 300.0,
                seed: Some(20261209),
            },
            use_nddo: true,
            scf_energy_tol: 1e-7,
            scf_density_tol: 1e-5,
            max_scf_iter: 80,
            charge: 0,
            cosmo,
            gbsa,
            dispersion: Some(DispersionModel::D3Bj),
            h4_params: Some(H4Parameters::default()),
            use_hh_repulsion: true,
            density_extrapolation: DensityExtrapolation::XlBomdK3,
            record_mulliken_charges: true,
            sp2_crossover_orbs: override_cross,
            ..Default::default()
        };

        let mut step_times = Vec::new();
        let mut last_t = Instant::now();
        let t_start = Instant::now();
        let res = run_bomd_with_callback(
            &mut batch,
            &model,
            &mut scf_ws,
            &mut grad_ws,
            &mut drc_ws,
            &opts,
            |frame| {
                let now = Instant::now();
                if frame.step > 0 {
                    step_times.push(now.duration_since(last_t).as_secs_f64() * 1000.0);
                }
                last_t = now;
            },
        );
        let wall_s = t_start.elapsed().as_secs_f64();
        let mean_all_ms = wall_s * 1000.0 / (steps as f64);
        let steady_ms = if step_times.len() > 2 {
            step_times[2..].iter().sum::<f64>() / ((step_times.len() - 2) as f64)
        } else {
            mean_all_ms
        };
        let rmsds: Vec<f64> = res
            .frames
            .iter()
            .map(|f| simple_subset_rmsd(&coords, &f.coordinates, &bb_idxs))
            .collect();
        let final_rmsd = *rmsds.last().unwrap_or(&0.0);
        let max_rmsd = rmsds.iter().copied().fold(0.0f64, f64::max);

        let mut max_sg_span = 0.0f64;
        for &si in &sg_idxs {
            let mn = res
                .frames
                .iter()
                .map(|f| f.mulliken_charges[si])
                .fold(f64::INFINITY, f64::min);
            let mx = res
                .frames
                .iter()
                .map(|f| f.mulliken_charges[si])
                .fold(f64::NEG_INFINITY, f64::max);
            max_sg_span = max_sg_span.max(mx - mn);
        }

        println!(
            "  {:<30} | {} steps | wall={:.2} s | mean={:.1} ms/step | steady={:.1} ms/step | SCF/step={:.2} | T={:.2}+/-{:.2} K | BB_RMSD(final/max)={:.4}/{:.4} A | max dQ(SG)={:.4} e",
            label,
            steps,
            wall_s,
            mean_all_ms,
            steady_ms,
            res.mean_scf_iterations,
            res.average_temperature_k,
            res.temperature_std_dev_k,
            final_rmsd,
            max_rmsd,
            max_sg_span
        );
    }
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "all".to_string());
    if mode == "all" || mode == "proton" {
        run_event2_proton_transfer();
    }
    if mode == "all" || mode == "crambin" || mode == "crambin-diag" {
        run_event3_crambin("vac");
    }
    if mode == "crambin-alpb" {
        run_event3_crambin("alpb");
    }
    if mode == "crambin-cosmo" {
        run_event3_crambin("cosmo");
    }
}
