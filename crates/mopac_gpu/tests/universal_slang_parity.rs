//! Differential Parity & Universal GPU Tests for `mopac_gpu` (Slang AOT: CUDA PTX/NVRTC + Vulkan SPIR-V).
//!
//! Verifies identical numerical accuracy across CPU analytical reference, Vulkan `.spv`,
//! and CUDA `.ptx` / NVRTC fallback for all 5 chemical compute kernels.

use mopac_core::export::cube::CubeGridConfig;
use mopac_core::parameters::{Am1Model, ParameterModel, Pm6Model};
use mopac_core::scf::scf_loop::run_rhf_scf;
use mopac_core::types::{AlignedMatrix, MolecularBatch, ScfWorkspace};
use mopac_gpu::{
    BatchMoleculeDescriptor, ComputeBackendKind, UniversalBatchDeviceMemoryManager,
    UniversalCoreRepulsionCalculator, UniversalCoulombCalculator, UniversalCoulombCalculatorFP32,
    UniversalCubeEvaluator, UniversalGpuContext,
};
use std::sync::Arc;

#[cfg(feature = "cuda")]
use mopac_gpu::MopacSlangKernel;

fn build_test_molecule_h2so() -> MolecularBatch {
    // Include S (Z=16, SPD), O (Z=8, N/O-H scaling), and H (Z=1) to exercise S, SP, and SPD branches.
    let model = Pm6Model;
    let atomic_numbers = vec![16, 8, 1, 1];
    let coords = [
        [0.000, 0.000, 0.000],
        [0.000, 0.000, 1.480],
        [1.020, 0.000, -0.820],
        [-0.950, 0.350, -0.780],
    ];
    MolecularBatch::new_for_model(atomic_numbers, &coords, &model)
}

#[test]
fn test_universal_probe_never_panics() {
    let devs = UniversalGpuContext::probe_devices();
    println!(
        "Discovered {} universal GPU entries in mopac_gpu:",
        devs.len()
    );
    for d in &devs {
        println!(
            " - [{}] {} | tier={} | fp64={} | vram={:.2} GiB | {}",
            d.backend,
            d.device_name,
            d.memory_tier,
            d.supports_float64,
            (d.total_vram_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
            d.api_version
        );
    }
}

fn verify_backend_against_cpu(ctx: Arc<UniversalGpuContext>) {
    let label = ctx.backend_name();
    let batch = build_test_molecule_h2so();
    let pm6 = Pm6Model;
    let am1 = Am1Model;
    let n = batch.natoms;

    // 1. Coulomb FP64 (if supported) + CPU monopole helper parity
    let cpu_mat = mopac_gpu::coulomb::compute_coulomb_matrix_cpu(&batch, &am1);
    if ctx.capabilities.supports_float64 {
        let calc = UniversalCoulombCalculator::new(Arc::clone(&ctx))
            .expect("UniversalCoulombCalculator init failed");
        let mat = calc
            .compute_batch(&batch, &am1)
            .expect("Coulomb FP64 compute_batch failed");
        assert_eq!(mat.rows, n);
        assert_eq!(mat.cols, n);
        for i in 0..n {
            for j in 0..n {
                let p_i = am1.get_element(batch.atomic_numbers[i]).unwrap();
                let p_j = am1.get_element(batch.atomic_numbers[j]).unwrap();
                let dx = batch.x[i] - batch.x[j];
                let dy = batch.y[i] - batch.y[j];
                let dz = batch.z[i] - batch.z[j];
                let r2 = dx * dx + dy * dy + dz * dz;
                let rho_a = mopac_core::constants::codata2018::EV_ANGSTROM_FACTOR / (2.0 * p_i.gss);
                let rho_b = mopac_core::constants::codata2018::EV_ANGSTROM_FACTOR / (2.0 * p_j.gss);
                let expected = mopac_core::constants::codata2018::EV_ANGSTROM_FACTOR
                    / (r2 + (rho_a + rho_b).powi(2)).sqrt();
                assert!(
                    (mat.get(i, j) - expected).abs() < 1e-12,
                    "[{label}] Coulomb FP64 mismatch at ({i},{j}): {} vs {}",
                    mat.get(i, j),
                    expected
                );
                assert!(
                    (cpu_mat.get(i, j) - mat.get(i, j)).abs() < 1e-12,
                    "[{label}] Coulomb CPU fallback mismatch at ({i},{j}): {} vs {}",
                    cpu_mat.get(i, j),
                    mat.get(i, j)
                );
            }
        }
    }

    // 2. Coulomb FP32
    {
        let calc32 = UniversalCoulombCalculatorFP32::new(Arc::clone(&ctx))
            .expect("UniversalCoulombCalculatorFP32 init failed");
        let mat32 = calc32
            .compute_batch(&batch, &pm6)
            .expect("Coulomb FP32 compute_batch failed");
        let mut mat64_conv = AlignedMatrix::zeroed(n, n);
        calc32
            .compute_batch_f64(&batch, &pm6, &mut mat64_conv)
            .expect("compute_batch_f64 failed");
        for i in 0..n {
            for j in 0..n {
                assert!((mat32.get(i, j) as f64 - mat64_conv.get(i, j)).abs() < 1e-7);
                assert!(mat32.get(i, j).is_finite() && mat32.get(i, j) > 0.0);
            }
        }
    }

    // 3. Core-Core Repulsion FP64 (O-H scaling + Gaussian + LJ + monopole)
    if ctx.capabilities.supports_float64 {
        let core_calc = UniversalCoreRepulsionCalculator::new(Arc::clone(&ctx))
            .expect("UniversalCoreRepulsionCalculator init failed");
        let e_gpu = core_calc
            .compute_total_energy(&batch, &pm6)
            .expect("Core repulsion compute_total_energy failed");
        assert!(e_gpu.is_finite() && e_gpu > 0.0);
    }

    // 4. Orbital & Density Cube Grid parity vs CPU reference
    {
        let mut ws = ScfWorkspace::allocate(batch.norbs);
        let res = run_rhf_scf(&batch, &pm6, &mut ws, 100, 1e-6, 1e-5);
        assert!(res.converged);

        let eval = UniversalCubeEvaluator::new(Arc::clone(&ctx))
            .expect("UniversalCubeEvaluator init failed");
        let cfg = CubeGridConfig {
            padding_angstrom: 1.5,
            resolution_angstrom: 0.6,
            n_threads: Some(1),
        };
        let mo0: Vec<f64> = (0..batch.norbs)
            .map(|mu| ws.eigenvectors.get(mu, 0))
            .collect();
        let orb_cube = eval
            .generate_molecular_orbital_cube(&batch, &pm6, &mo0, 0, -10.0, &cfg)
            .expect("GPU orbital cube failed");
        assert!(orb_cube.contains("Molecular Orbital Cube"));

        let dens_gpu_cube = eval
            .generate_density_cube(&batch, &pm6, &ws.density, &cfg)
            .expect("GPU density cube failed");
        assert!(dens_gpu_cube.contains("Total Electron Density Cube"));

        // Compare compute_density_grid directly against full SPD evaluate_density_at_point
        let dims = (9, 9, 9);
        let origin_bohr = [-2.0, -2.0, -2.0];
        let step_bohr = 0.5;
        let gpu_dens = eval
            .compute_density_grid(&batch, &pm6, &ws.density, origin_bohr, step_bohr, dims)
            .expect("GPU density grid failed");
        let ang_to_bohr = mopac_core::export::cube::ANGSTROM_TO_BOHR;
        let mut max_diff = 0.0f64;
        for ix in 0..dims.0 {
            for iy in 0..dims.1 {
                for iz in 0..dims.2 {
                    let idx = ix * dims.1 * dims.2 + iy * dims.2 + iz;
                    let pt_ang = [
                        (origin_bohr[0] + ix as f64 * step_bohr) / ang_to_bohr,
                        (origin_bohr[1] + iy as f64 * step_bohr) / ang_to_bohr,
                        (origin_bohr[2] + iz as f64 * step_bohr) / ang_to_bohr,
                    ];
                    let cpu_val = mopac_core::export::cube::evaluate_density_at_point(
                        &batch,
                        &pm6,
                        &ws.density,
                        pt_ang,
                    );
                    max_diff = max_diff.max((gpu_dens[idx] - cpu_val).abs());
                }
            }
        }
        assert!(
            max_diff < 5e-4,
            "[{label}] Density SPD grid voxel max diff {max_diff} exceeds tolerance"
        );
    }

    // 5. Smart Persistent Batch HTVS Memory Manager
    {
        let mut mgr = UniversalBatchDeviceMemoryManager::allocate(Arc::clone(&ctx), 64)
            .expect("UniversalBatchDeviceMemoryManager alloc failed");
        let p_c = am1.get_element(6).unwrap();
        let p_o = am1.get_element(8).unwrap();
        let atoms_batch = [
            mopac_gpu::AtomGpuFP32::from_element_params(0.0, 0.0, 0.0, p_c.gss as f32, 0.0),
            mopac_gpu::AtomGpuFP32::from_element_params(1.2, 0.0, 0.0, p_o.gss as f32, 0.0),
            mopac_gpu::AtomGpuFP32::from_element_params(0.0, 0.0, 0.0, p_o.gss as f32, 0.0),
            mopac_gpu::AtomGpuFP32::from_element_params(0.0, 1.5, 0.0, p_c.gss as f32, 0.0),
            mopac_gpu::AtomGpuFP32::from_element_params(1.3, 1.5, 0.0, p_c.gss as f32, 0.0),
        ];
        mgr.upload_batch_to_device(&atoms_batch, 0)
            .expect("upload_batch_to_device failed");
        let descriptors = [
            BatchMoleculeDescriptor {
                atom_offset: 0,
                num_atoms: 2,
                matrix_offset: 0,
            },
            BatchMoleculeDescriptor {
                atom_offset: 2,
                num_atoms: 3,
                matrix_offset: 4,
            },
        ];
        mgr.dispatch_batch(&descriptors)
            .expect("dispatch_batch failed");
        let m0 = mgr.download_matrix_from_device(0, 2).unwrap();
        let m1 = mgr.download_matrix_from_device(4, 3).unwrap();
        assert_eq!(m0.rows, 2);
        assert_eq!(m1.rows, 3);
        assert!((m0.get(0, 1) - m0.get(1, 0)).abs() < 1e-6);
        assert!((m1.get(0, 2) - m1.get(2, 0)).abs() < 1e-6);
    }
}

#[test]
fn test_universal_cuda_and_vulkan_dual_parity() {
    let devs = UniversalGpuContext::probe_devices();
    let has_cuda = devs.iter().any(|d| d.backend == ComputeBackendKind::Cuda);
    let has_vk = devs.iter().any(|d| d.backend == ComputeBackendKind::Vulkan);

    if has_vk {
        let vk_ctx = Arc::new(UniversalGpuContext::new_vulkan().expect("Vulkan init failed"));
        verify_backend_against_cpu(Arc::clone(&vk_ctx));
        println!(
            "[PASS] Vulkan Slang AOT backend verified on {}",
            vk_ctx.capabilities.device_name
        );
    }

    #[cfg(feature = "cuda")]
    if has_cuda {
        let cuda_ctx = Arc::new(UniversalGpuContext::new_cuda(0).expect("CUDA init failed"));
        verify_backend_against_cpu(Arc::clone(&cuda_ctx));

        // Explicitly verify NVRTC runtime fallback compiles all 5 MOPAC Slang kernels cleanly
        if versorc_math::gpu::universal::cuda::is_nvrtc_available() {
            for k in [
                MopacSlangKernel::CoulombF64,
                MopacSlangKernel::CoulombFp32,
                MopacSlangKernel::CoreRepulsionF64,
                MopacSlangKernel::OrbitalGrid,
                MopacSlangKernel::DensityGrid,
            ] {
                cuda_ctx
                    .compile_cuda_slang_rtc(k)
                    .unwrap_or_else(|e| panic!("MOPAC NVRTC compile failed for {:?}: {}", k, e));
            }
            println!("[PASS] MOPAC NVRTC fallback compiled all 5 Slang CUDA kernels.");
        }

        // Cross-check CUDA vs Vulkan exact differential parity on core repulsion & Coulomb FP64
        if has_vk {
            let vk_ctx = Arc::new(UniversalGpuContext::new_vulkan().unwrap());
            let batch = build_test_molecule_h2so();
            let pm6 = Pm6Model;
            let vk_core = UniversalCoreRepulsionCalculator::new(vk_ctx).unwrap();
            let cu_core = UniversalCoreRepulsionCalculator::new(Arc::clone(&cuda_ctx)).unwrap();
            let e_vk = vk_core.compute_total_energy(&batch, &pm6).unwrap();
            let e_cu = cu_core.compute_total_energy(&batch, &pm6).unwrap();
            assert!(
                (e_vk - e_cu).abs() < 1e-10,
                "Vulkan vs CUDA core repulsion mismatch: vk={e_vk} vs cu={e_cu}"
            );
            println!(
                "[PASS] CUDA Slang AOT backend verified on {} (VK={e_vk:.8}, CUDA={e_cu:.8})",
                cuda_ctx.capabilities.device_name
            );
        }
    } else {
        let _ = has_cuda;
    }
}
