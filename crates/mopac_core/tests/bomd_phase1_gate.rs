//! Phase 1 BOMD Gate:
//! Validates Velocity-Verlet + Niklasson XL-BOMD (K=3 / K=5) + CSVR (ChaCha8Rng) +
//! COSMO Cl(4,1) + D3-BJ / H4 + Spherical Wall + Extended XYZ / CHARMM DCD streaming
//! across Water (H2O), Alanine (C3H7NO2), and Dimethyl Disulfide (CH3-S-S-CH3).

use mopac_core::corrections::dispersion::DispersionModel;
use mopac_core::corrections::h_bonds4::H4Parameters;
use mopac_core::export::trajectory::{DcdWriter, ExtendedXyzWriter};
use mopac_core::gradients::nuclear_gradients::GradientWorkspace;
use mopac_core::opt::lbfgs::{OptimizationOptions, optimize_geometry_lbfgs};
use mopac_core::parameters::pm6::Pm6Model;
use mopac_core::reactions::drc::{
    DensityExtrapolation, DrcEnsemble, DrcOptions, DrcWorkspace, InitialVelocities, SphericalWall,
    run_dynamic_reaction_coordinate, run_dynamic_reaction_coordinate_with_callback,
};
use mopac_core::solvation::CosmoParams;
use mopac_core::types::{MolecularBatch, ScfWorkspace};
use std::io::Cursor;
use std::time::Instant;

fn water_geometry() -> (Vec<u8>, Vec<[f64; 3]>) {
    (
        vec![8, 1, 1],
        vec![
            [0.000000, 0.000000, 0.000000],
            [0.957200, 0.000000, 0.000000],
            [-0.239987, 0.926627, 0.000000],
        ],
    )
}

fn alanine_geometry() -> (Vec<u8>, Vec<[f64; 3]>) {
    // Neutral L-alanine (C3H7NO2, 13 atoms)
    (
        vec![6, 6, 8, 8, 7, 6, 1, 1, 1, 1, 1, 1, 1],
        vec![
            [0.0000, 0.0000, 0.0000],    // C_alpha
            [1.5200, 0.0000, 0.0000],    // C_carboxyl
            [2.1500, 1.0400, 0.0000],    // O_carbonyl
            [2.1200, -1.2100, 0.0000],   // O_hydroxyl
            [-0.5200, 1.3600, 0.0000],   // N_amino
            [-0.5200, -0.7600, 1.2200],  // C_methyl
            [-0.3600, -0.5200, -0.8900], // H_alpha
            [3.0800, -1.1200, 0.0000],   // H_hydroxyl
            [-0.1800, 1.8800, 0.8000],   // H_amino1
            [-0.1800, 1.8800, -0.8000],  // H_amino2
            [-0.1600, -1.7900, 1.2200],  // H_methyl1
            [-1.6100, -0.7600, 1.2200],  // H_methyl2
            [-0.1600, -0.2600, 2.1200],  // H_methyl3
        ],
    )
}

fn dmds_geometry() -> (Vec<u8>, Vec<[f64; 3]>) {
    // Dimethyl disulfide CH3-S-S-CH3 (10 atoms, gauche ~85 deg C-S-S-C dihedral)
    (
        vec![16, 16, 6, 6, 1, 1, 1, 1, 1, 1],
        vec![
            [-1.0200, 0.0000, 0.0000],  // S1
            [1.0200, 0.0000, 0.0000],   // S2
            [-1.5300, 1.7300, 0.0000],  // C1
            [1.5300, 0.1500, 1.7200],   // C2
            [-2.6200, 1.7600, 0.0000],  // H1
            [-1.1600, 2.2400, 0.8900],  // H2
            [-1.1600, 2.2400, -0.8900], // H3
            [2.6200, 0.1500, 1.7500],   // H4
            [1.1600, -0.7100, 2.2800],  // H5
            [1.1600, 1.0600, 2.1900],   // H6
        ],
    )
}

fn relax_geometry(z: Vec<u8>, coords: Vec<[f64; 3]>, model: &Pm6Model) -> MolecularBatch {
    let mut batch = MolecularBatch::new_for_model(z, &coords, model);
    let mut scf_ws = ScfWorkspace::allocate(batch.norbs);
    let mut grad_ws = GradientWorkspace::allocate(batch.norbs);
    let opts = OptimizationOptions {
        max_cycles: 40,
        grad_rms_tol: 0.5,
        use_nddo: true,
        ..Default::default()
    };
    let _ = optimize_geometry_lbfgs(&mut batch, model, &mut scf_ws, &mut grad_ws, &opts);
    batch
}

#[test]
fn test_phase1_bomd_nve_gate_water_alanine_and_dmds() {
    let model = Pm6Model;
    type GeomSystem<'a> = (&'a str, (Vec<u8>, Vec<[f64; 3]>));
    let systems: [GeomSystem<'_>; 3] = [
        ("H2O", water_geometry()),
        ("Alanine", alanine_geometry()),
        ("CH3-S-S-CH3", dmds_geometry()),
    ];

    let steps = 100usize;
    let dt_fs = 0.5f64;

    println!("\n=== PHASE 1 BOMD NVE GATE (100 steps, dt = 0.5 fs, T_init = 300 K) ===");
    println!(
        "{:<12} | {:<14} | {:>8} | {:>8} | {:>12} | {:>12}",
        "System", "Mode", "ms/step", "SCF/step", "max_dev(eV)", "meV/atom"
    );
    println!("{}", "-".repeat(82));

    let mut failures: Vec<String> = Vec::new();

    for (name, (z, coords)) in systems {
        let relaxed = relax_geometry(z, coords, &model);
        let natoms = relaxed.natoms;

        // 1. Vacuum: Cold vs WarmStart vs XL-BOMD K=3 vs XL-BOMD K=5
        for (label, extrap) in [
            ("Vac/Cold", DensityExtrapolation::None),
            ("Vac/Warm", DensityExtrapolation::WarmStart),
            ("Vac/XL-K3", DensityExtrapolation::XlBomdK3),
            ("Vac/XL-K5", DensityExtrapolation::XlBomdK5),
        ] {
            let mut batch = relaxed.clone();
            let mut scf_ws = ScfWorkspace::allocate(batch.norbs);
            let mut grad_ws = GradientWorkspace::allocate(batch.norbs);
            let mut drc_ws = DrcWorkspace::allocate(&batch);

            let opts = DrcOptions {
                time_step_fs: dt_fs,
                total_steps: steps,
                ensemble: DrcEnsemble::Nve,
                initial_velocities: InitialVelocities::MaxwellBoltzmann {
                    temperature_k: 300.0,
                    seed: Some(42),
                },
                use_nddo: true,
                scf_energy_tol: 1e-8,
                scf_density_tol: 1e-5,
                density_extrapolation: extrap,
                recording_interval: 10,
                ..Default::default()
            };

            let t0 = Instant::now();
            let res = run_dynamic_reaction_coordinate(
                &mut batch,
                &model,
                &mut scf_ws,
                &mut grad_ws,
                &mut drc_ws,
                &opts,
            );
            let ms_per_step = t0.elapsed().as_secs_f64() * 1000.0 / (steps as f64);
            let mev_per_atom = (res.max_energy_drift_ev * 1000.0) / (natoms as f64);

            println!(
                "{:<12} | {:<14} | {:>8.3} | {:>8.2} | {:>12.3e} | {:>12.4}",
                name,
                label,
                ms_per_step,
                res.mean_scf_iterations,
                res.max_energy_drift_ev,
                mev_per_atom
            );

            if mev_per_atom >= 1.0 {
                failures.push(format!(
                    "{name} ({label}) exceeded 1 meV/atom NVE drift gate: {mev_per_atom:.4} meV/atom"
                ));
            }
            if res.final_com_momentum_norm >= 1e-8 {
                failures.push(format!(
                    "{name} ({label}) COM momentum drift: {:.3e}",
                    res.final_com_momentum_norm
                ));
            }
            if matches!(
                extrap,
                DensityExtrapolation::XlBomdK3 | DensityExtrapolation::XlBomdK5
            ) && res.mean_scf_iterations > 5.0
            {
                failures.push(format!(
                    "{name} ({label}) mean SCF iterations {:.2} > 5.0",
                    res.mean_scf_iterations
                ));
            }
        }

        // 2. Vacuum + D3-zero + H4 + H-H repulsion on Alanine
        if name == "Alanine" {
            let mut batch = relaxed.clone();
            let mut scf_ws = ScfWorkspace::allocate(batch.norbs);
            let mut grad_ws = GradientWorkspace::allocate(batch.norbs);
            let mut drc_ws = DrcWorkspace::allocate(&batch);
            let opts = DrcOptions {
                time_step_fs: dt_fs,
                total_steps: steps,
                ensemble: DrcEnsemble::Nve,
                initial_velocities: InitialVelocities::MaxwellBoltzmann {
                    temperature_k: 300.0,
                    seed: Some(42),
                },
                use_nddo: true,
                scf_energy_tol: 1e-8,
                scf_density_tol: 1e-5,
                dispersion: Some(DispersionModel::D3Zero),
                h4_params: Some(H4Parameters::default()),
                use_hh_repulsion: true,
                density_extrapolation: DensityExtrapolation::XlBomdK3,
                recording_interval: 10,
                ..Default::default()
            };
            let t0 = Instant::now();
            let res = run_dynamic_reaction_coordinate(
                &mut batch,
                &model,
                &mut scf_ws,
                &mut grad_ws,
                &mut drc_ws,
                &opts,
            );
            let ms_per_step = t0.elapsed().as_secs_f64() * 1000.0 / (steps as f64);
            let mev_per_atom = (res.max_energy_drift_ev * 1000.0) / (natoms as f64);
            println!(
                "{:<12} | {:<14} | {:>8.3} | {:>8.2} | {:>12.3e} | {:>12.4}",
                name,
                "Vac+D3H4/K3",
                ms_per_step,
                res.mean_scf_iterations,
                res.max_energy_drift_ev,
                mev_per_atom
            );
            if mev_per_atom >= 1.0 {
                failures.push(format!(
                    "Alanine (Vac+D3H4/K3) exceeded 1 meV/atom gate: {mev_per_atom:.4} meV/atom"
                ));
            }
            if res.mean_scf_iterations > 5.0 {
                failures.push(format!(
                    "Alanine (Vac+D3H4/K3) mean SCF iterations {:.2} > 5.0",
                    res.mean_scf_iterations
                ));
            }
        }

        // 3. Separate COSMO Cl(4,1) NVE run to quantify cavity tessellation noise vs vacuum
        {
            let mut batch = relaxed.clone();
            let mut scf_ws = ScfWorkspace::allocate(batch.norbs);
            let mut grad_ws = GradientWorkspace::allocate(batch.norbs);
            let mut drc_ws = DrcWorkspace::allocate(&batch);
            let opts = DrcOptions {
                time_step_fs: dt_fs,
                total_steps: steps,
                ensemble: DrcEnsemble::Nve,
                initial_velocities: InitialVelocities::MaxwellBoltzmann {
                    temperature_k: 300.0,
                    seed: Some(42),
                },
                use_nddo: true,
                scf_energy_tol: 1e-8,
                scf_density_tol: 1e-5,
                cosmo: Some(CosmoParams {
                    epsilon: 78.4,
                    rsolv: 1.3,
                }),
                density_extrapolation: DensityExtrapolation::XlBomdK3,
                recording_interval: 10,
                ..Default::default()
            };
            let t0 = Instant::now();
            let res = run_dynamic_reaction_coordinate(
                &mut batch,
                &model,
                &mut scf_ws,
                &mut grad_ws,
                &mut drc_ws,
                &opts,
            );
            let ms_per_step = t0.elapsed().as_secs_f64() * 1000.0 / (steps as f64);
            let mev_per_atom = (res.max_energy_drift_ev * 1000.0) / (natoms as f64);
            println!(
                "{:<12} | {:<14} | {:>8.3} | {:>8.2} | {:>12.3e} | {:>12.4}",
                name,
                "COSMO/XL-K3",
                ms_per_step,
                res.mean_scf_iterations,
                res.max_energy_drift_ev,
                mev_per_atom
            );
            assert!(res.final_energy_ev.is_finite());
        }

        // 4. Phase 2 Gate: Smooth radial ALPB (GB/OBC-II) NVE with XL-K3 and Subspace(4)
        for (label, extrap) in [
            ("ALPB/XL-K3", DensityExtrapolation::XlBomdK3),
            ("ALPB/Sub4", DensityExtrapolation::Subspace { order: 4 }),
        ] {
            let mut batch = relaxed.clone();
            let mut scf_ws = ScfWorkspace::allocate(batch.norbs);
            let mut grad_ws = GradientWorkspace::allocate(batch.norbs);
            let mut drc_ws = DrcWorkspace::allocate(&batch);
            let opts = DrcOptions {
                time_step_fs: dt_fs,
                total_steps: steps,
                ensemble: DrcEnsemble::Nve,
                initial_velocities: InitialVelocities::MaxwellBoltzmann {
                    temperature_k: 300.0,
                    seed: Some(42),
                },
                use_nddo: true,
                scf_energy_tol: 1e-8,
                scf_density_tol: 1e-5,
                gbsa: Some(mopac_core::solvation::GbsaParams::alpb_water()),
                density_extrapolation: extrap,
                recording_interval: 10,
                ..Default::default()
            };
            let t0 = Instant::now();
            let res = run_dynamic_reaction_coordinate(
                &mut batch,
                &model,
                &mut scf_ws,
                &mut grad_ws,
                &mut drc_ws,
                &opts,
            );
            let ms_per_step = t0.elapsed().as_secs_f64() * 1000.0 / (steps as f64);
            let mev_per_atom = (res.max_energy_drift_ev * 1000.0) / (natoms as f64);
            println!(
                "{:<12} | {:<14} | {:>8.3} | {:>8.2} | {:>12.3e} | {:>12.4}",
                name,
                label,
                ms_per_step,
                res.mean_scf_iterations,
                res.max_energy_drift_ev,
                mev_per_atom
            );
            if mev_per_atom >= 0.5 {
                failures.push(format!(
                    "{name} ({label}) exceeded Phase 2 0.5 meV/atom ALPB NVE drift gate: {mev_per_atom:.4} meV/atom"
                ));
            }
            if res.final_com_momentum_norm >= 1e-8 {
                failures.push(format!(
                    "{name} ({label}) COM momentum drift: {:.3e}",
                    res.final_com_momentum_norm
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "Phase 1 NVE gate failures:\n{}",
        failures.join("\n")
    );
}

#[test]
fn test_phase1_nvt_csvr_determinism_canonical_temp_and_streaming_io() {
    let model = Pm6Model;
    let (z, coords) = alanine_geometry();
    let relaxed = relax_geometry(z.clone(), coords, &model);
    let natoms = relaxed.natoms;
    let n_dof = (3 * natoms - 6) as f64;
    let target_t = 300.0;
    let canonical_sigma_t = target_t * (2.0 / n_dof).sqrt();

    let run_csvr = |seed: u64, stream: bool| {
        let mut batch = relaxed.clone();
        let mut scf_ws = ScfWorkspace::allocate(batch.norbs);
        let mut grad_ws = GradientWorkspace::allocate(batch.norbs);
        let mut drc_ws = DrcWorkspace::allocate(&batch);
        let opts = DrcOptions {
            time_step_fs: 0.5,
            total_steps: 500,
            ensemble: DrcEnsemble::NvtCsvr { tau_fs: 10.0, seed },
            target_temperature_k: target_t,
            initial_velocities: InitialVelocities::MaxwellBoltzmann {
                temperature_k: target_t,
                seed: Some(seed),
            },
            use_nddo: true,
            scf_energy_tol: 1e-8,
            scf_density_tol: 1e-5,
            dispersion: Some(DispersionModel::D3Bj),
            h4_params: Some(H4Parameters::default()),
            use_hh_repulsion: true,
            density_extrapolation: DensityExtrapolation::XlBomdK3,
            recording_interval: 5,
            record_mulliken_charges: true,
            ..Default::default()
        };

        let mut xyz = ExtendedXyzWriter::new(Vec::<u8>::new(), 10);
        let mut dcd = DcdWriter::new(
            Cursor::new(Vec::<u8>::new()),
            natoms,
            0.5,
            5,
            3 * natoms - 6,
            10,
        )
        .unwrap();

        let res = run_dynamic_reaction_coordinate_with_callback(
            &mut batch,
            &model,
            &mut scf_ws,
            &mut grad_ws,
            &mut drc_ws,
            &opts,
            |frame| {
                if stream {
                    xyz.write_frame(&z, frame).unwrap();
                    dcd.write_frame(frame).unwrap();
                }
            },
        );

        let xyz_len = xyz.into_inner().unwrap().len();
        let dcd_bytes = dcd.into_inner().unwrap().into_inner();
        (res, xyz_len, dcd_bytes)
    };

    let (res_a, xyz_len, dcd_bytes) = run_csvr(20261209, true);
    let (res_b, _, _) = run_csvr(20261209, false);

    // 1. Bit-exact determinism from ChaCha8Rng
    assert_eq!(
        res_a.final_energy_ev.to_bits(),
        res_b.final_energy_ev.to_bits()
    );
    assert_eq!(
        res_a.frames.last().unwrap().coordinates,
        res_b.frames.last().unwrap().coordinates
    );

    // 2. Canonical temperature stability over post-equilibration production window (step >= 150)
    //    (Starting from the potential minimum initially converts half of K into V by equipartition.)
    let prod_temps: Vec<f64> = res_a
        .frames
        .iter()
        .filter(|f| f.step >= 150)
        .map(|f| f.temperature_k)
        .collect();
    let prod_t_avg = prod_temps.iter().sum::<f64>() / (prod_temps.len() as f64);
    let prod_t_var = prod_temps
        .iter()
        .map(|&t| (t - prod_t_avg).powi(2))
        .sum::<f64>()
        / (prod_temps.len() as f64);
    let prod_sigma_obs = prod_t_var.sqrt();

    println!(
        "\n[NVT-CSVR Alanine 500 steps, tau=10fs] T_prod(150..500) = {:.2} K (T_all = {:.2} K, target {:.1} K, sigma_canon = {:.2} K, sigma_prod = {:.2} K), SCF/step = {:.2}, |P_cm| = {:.2e}",
        prod_t_avg,
        res_a.average_temperature_k,
        target_t,
        canonical_sigma_t,
        prod_sigma_obs,
        res_a.mean_scf_iterations,
        res_a.final_com_momentum_norm
    );
    assert!(
        (prod_t_avg - target_t).abs() < canonical_sigma_t,
        "CSVR production average temperature {:.2} K outside canonical envelope {:.1} +/- {:.2} K",
        prod_t_avg,
        target_t,
        canonical_sigma_t
    );
    assert!(
        res_a.final_com_momentum_norm < 1e-8,
        "NVT-CSVR linear momentum drifted: {:.3e}",
        res_a.final_com_momentum_norm
    );
    assert!(
        res_a.mean_scf_iterations <= 5.0,
        "NVT-CSVR Alanine mean SCF iterations {:.2} > 5.0",
        res_a.mean_scf_iterations
    );

    // 3. Streaming Extended XYZ & CHARMM DCD validation (101 frames = step 0, 5, ..., 500)
    assert!(xyz_len > 25_000);
    assert_eq!(&dcd_bytes[4..8], b"CORD");
    let nset = i32::from_le_bytes(dcd_bytes[8..12].try_into().unwrap());
    assert_eq!(nset as usize, res_a.frames.len());
    assert_eq!(nset, 101);

    // 4. Spherical harmonic droplet wall test (N_dof = 3N, confines atoms inside wall)
    let (wz, wcoords) = water_geometry();
    let mut wbatch = relax_geometry(wz, wcoords, &model);
    let mut w_scf = ScfWorkspace::allocate(wbatch.norbs);
    let mut w_grad = GradientWorkspace::allocate(wbatch.norbs);
    let mut w_drc = DrcWorkspace::allocate(&wbatch);
    let wall_opts = DrcOptions {
        time_step_fs: 0.5,
        total_steps: 50,
        ensemble: DrcEnsemble::Nve,
        initial_velocities: InitialVelocities::MaxwellBoltzmann {
            temperature_k: 300.0,
            seed: Some(7),
        },
        use_nddo: true,
        scf_energy_tol: 1e-8,
        scf_density_tol: 1e-5,
        spherical_wall: Some(SphericalWall {
            center: [0.0, 0.0, 0.0],
            radius_angstrom: 0.8,
            force_constant_ev_per_a2: 1.5,
        }),
        density_extrapolation: DensityExtrapolation::XlBomdK3,
        ..Default::default()
    };
    let wall_res = run_dynamic_reaction_coordinate(
        &mut wbatch,
        &model,
        &mut w_scf,
        &mut w_grad,
        &mut w_drc,
        &wall_opts,
    );
    let wall_mev_atom = wall_res.max_energy_drift_ev * 1000.0 / 3.0;
    println!(
        "[NVE SphericalWall H2O 50 steps] max_dev = {:.3e} eV ({:.4} meV/atom), SCF/step = {:.2}",
        wall_res.max_energy_drift_ev, wall_mev_atom, wall_res.mean_scf_iterations
    );
    assert!(
        wall_mev_atom < 1.0,
        "Spherical wall broke NVE conservation: {wall_mev_atom:.4} meV/atom"
    );
}
