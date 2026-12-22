//! Universal Slang AOT (CUDA PTX/NVRTC + Vulkan SPIR-V) GPU Compute Layer.
//!
//! Licensed under the Apache License, Version 2.0 (the "License").
//! Built cleanly atop `versorc_math::gpu::universal` so MOPAC_RS automatically selects
//! CUDA (cloud / workstation CUDA GPUs) or Vulkan (discrete GPUs, APUs, MoltenVK,
//! desktop Vulkan ReBAR) with device-adaptive smart memory (`Unified` / `ReBAR` / `Pinned DMA`).
//!
//! CPU SIMD execution paths inside `mopac_core` remain untouched and act as automatic fallback.

use crate::context::{GpuMemoryArchitecture, VulkanContext};
use crate::core_repulsion::{
    CoreRepulsionPushConstants, ElementGpuParams, GpuCoreRepulsionCalculator,
    prepare_element_params_f64,
};
use crate::coulomb::{AtomGpu, CoulombPushConstantsF64, GpuCoulombCalculator, prepare_atoms_f64};
use crate::coulomb_fp32::{
    AtomGpuFP32, BatchMoleculeDescriptor, GpuBatchVramManager, GpuCoulombCalculatorFP32,
    PushConstantsFP32, prepare_atoms_fp32,
};
use crate::cube::{
    AtomDataGpu, CubeGridOutput, CubePushConstants, GpuCubeEvaluator, compute_cube_bounds,
    format_cube_string, prepare_cube_atoms,
};
use mopac_core::constants::codata2018::EV_ANGSTROM_FACTOR;
use mopac_core::export::cube::CubeGridConfig;
use mopac_core::parameters::ParameterModel;
use mopac_core::types::{AlignedMatrix, MolecularBatch};
use std::sync::Arc;
pub use versorc_math::gpu::universal::{
    ComputeBackendKind, ComputeDeviceCapabilities, DeviceMemoryTier,
};

#[cfg(feature = "cuda")]
mod slang_ptx {
    pub const COULOMB_F64_PTX: &str = include_str!("../shaders/ptx/coulomb.ptx");
    pub const COULOMB_FP32_PTX: &str = include_str!("../shaders/ptx/coulomb_fp32.ptx");
    pub const CORE_REPULSION_F64_PTX: &str = include_str!("../shaders/ptx/core_repulsion.ptx");
    pub const ORBITAL_GRID_PTX: &str = include_str!("../shaders/ptx/orbital_grid.ptx");
    pub const DENSITY_GRID_PTX: &str = include_str!("../shaders/ptx/density_grid.ptx");

    pub const COULOMB_F64_CU: &str = include_str!("../shaders/ptx/coulomb.kernel.cu");
    pub const COULOMB_FP32_CU: &str = include_str!("../shaders/ptx/coulomb_fp32.kernel.cu");
    pub const CORE_REPULSION_F64_CU: &str = include_str!("../shaders/ptx/core_repulsion.kernel.cu");
    pub const ORBITAL_GRID_CU: &str = include_str!("../shaders/ptx/orbital_grid.kernel.cu");
    pub const DENSITY_GRID_CU: &str = include_str!("../shaders/ptx/density_grid.kernel.cu");
}

/// MOPAC Slang-compiled compute kernels (SPIR-V 1.3 + CUDA PTX + NVRTC fallback).
#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MopacSlangKernel {
    CoulombF64,
    CoulombFp32,
    CoreRepulsionF64,
    OrbitalGrid,
    DensityGrid,
}

#[cfg(feature = "cuda")]
struct MopacKernelSpec {
    cache_key: &'static str,
    rtc_cache_key: &'static str,
    ptx_src: &'static str,
    cu_body_src: &'static str,
    entry_fn: &'static str,
}

#[cfg(feature = "cuda")]
impl MopacSlangKernel {
    fn spec(self) -> MopacKernelSpec {
        match self {
            Self::CoulombF64 => MopacKernelSpec {
                cache_key: "mopac_slang_coulomb_f64",
                rtc_cache_key: "mopac_slang_rtc_coulomb_f64",
                ptx_src: slang_ptx::COULOMB_F64_PTX,
                cu_body_src: slang_ptx::COULOMB_F64_CU,
                entry_fn: "mopac_coulomb_f64",
            },
            Self::CoulombFp32 => MopacKernelSpec {
                cache_key: "mopac_slang_coulomb_fp32",
                rtc_cache_key: "mopac_slang_rtc_coulomb_fp32",
                ptx_src: slang_ptx::COULOMB_FP32_PTX,
                cu_body_src: slang_ptx::COULOMB_FP32_CU,
                entry_fn: "mopac_coulomb_fp32",
            },
            Self::CoreRepulsionF64 => MopacKernelSpec {
                cache_key: "mopac_slang_core_repulsion_f64",
                rtc_cache_key: "mopac_slang_rtc_core_repulsion_f64",
                ptx_src: slang_ptx::CORE_REPULSION_F64_PTX,
                cu_body_src: slang_ptx::CORE_REPULSION_F64_CU,
                entry_fn: "mopac_core_repulsion_f64",
            },
            Self::OrbitalGrid => MopacKernelSpec {
                cache_key: "mopac_slang_orbital_grid",
                rtc_cache_key: "mopac_slang_rtc_orbital_grid",
                ptx_src: slang_ptx::ORBITAL_GRID_PTX,
                cu_body_src: slang_ptx::ORBITAL_GRID_CU,
                entry_fn: "mopac_orbital_grid",
            },
            Self::DensityGrid => MopacKernelSpec {
                cache_key: "mopac_slang_density_grid",
                rtc_cache_key: "mopac_slang_rtc_density_grid",
                ptx_src: slang_ptx::DENSITY_GRID_PTX,
                cu_body_src: slang_ptx::DENSITY_GRID_CU,
                entry_fn: "mopac_density_grid",
            },
        }
    }
}

#[cfg(feature = "cuda")]
fn load_mopac_cuda_kernel(
    rt: &versorc_math::gpu::universal::cuda::CudaComputeRuntime,
    kernel: MopacSlangKernel,
) -> Result<versorc_math::gpu::universal::cuda::CudaFunction, String> {
    let spec = kernel.spec();
    rt.load_slang_external_kernel(
        spec.cache_key,
        spec.rtc_cache_key,
        spec.ptx_src,
        spec.cu_body_src,
        spec.entry_fn,
    )
}

#[cfg(feature = "cuda")]
fn eval_pairwise_2d_cuda<Atom, Pc, Out>(
    rt: &versorc_math::gpu::universal::cuda::CudaComputeRuntime,
    kernel: MopacSlangKernel,
    atoms: &[Atom],
    n: usize,
    pc: Pc,
) -> Result<AlignedMatrix<Out>, String>
where
    Atom: versorc_math::gpu::universal::cuda::DeviceRepr
        + versorc_math::gpu::universal::cuda::ValidAsZeroBits
        + Copy,
    Pc: versorc_math::gpu::universal::cuda::DeviceRepr,
    Out: versorc_math::gpu::universal::cuda::DeviceRepr
        + versorc_math::gpu::universal::cuda::ValidAsZeroBits
        + Copy
        + Default,
{
    use versorc_math::gpu::universal::cuda::{CudaComputeRuntime, CudaLaunchDims, PushKernelArg};

    if n == 0 {
        return Ok(AlignedMatrix::zeroed(0, 0));
    }

    let func = load_mopac_cuda_kernel(rt, kernel)?;
    let mut atoms_dev = rt.alloc_smart::<Atom>(n)?;
    atoms_dev.upload(&rt.stream, atoms)?;

    let mut out_dev = rt.alloc_smart::<Out>(n * n)?;
    let n_u32 = u32::try_from(n).map_err(|_| format!("Atom count {} overflows u32", n))?;
    let dims = CudaLaunchDims::grid_2d(n_u32, n_u32, 16, 16);

    rt.launch_with(&func, dims, false, |args| {
        args.arg(&pc);
        CudaComputeRuntime::push_smart_ref(args, &atoms_dev);
        CudaComputeRuntime::push_smart_arg(args, &mut out_dev);
    })?;

    let mut out = AlignedMatrix::zeroed(n, n);
    out_dev.download(&rt.stream, &mut out.data[..n * n])?;
    Ok(out)
}

fn capabilities_from_vulkan(vk: &VulkanContext) -> ComputeDeviceCapabilities {
    let memory_tier = match vk.device_info.memory_info.architecture {
        GpuMemoryArchitecture::UnifiedMemory => DeviceMemoryTier::UnifiedMemory,
        GpuMemoryArchitecture::DiscreteReBar => DeviceMemoryTier::DiscreteReBar,
        GpuMemoryArchitecture::DiscreteStaged => DeviceMemoryTier::DiscreteStaged,
    };
    ComputeDeviceCapabilities {
        backend: ComputeBackendKind::Vulkan,
        device_index: 0,
        device_name: vk.device_info.device_name.clone(),
        is_discrete: vk.device_info.is_discrete,
        supports_float64: vk.device_info.supports_float64,
        total_vram_bytes: vk.device_info.memory_info.total_device_memory,
        memory_tier,
        supports_rebar: vk.device_info.memory_info.supports_rebar,
        supports_unified_memory: vk.device_info.memory_info.is_unified,
        supports_pinned_async: false,
        api_version: format!(
            "{}.{}.{}",
            vk.device_info.api_version.0,
            vk.device_info.api_version.1,
            vk.device_info.api_version.2
        ),
    }
}

/// Active physical GPU backend backing a `UniversalGpuContext`.
pub enum UniversalGpuBackend {
    #[cfg(feature = "cuda")]
    Cuda(Arc<versorc_math::gpu::universal::cuda::CudaComputeRuntime>),
    Vulkan(Arc<VulkanContext>),
}

/// Universal GPU compute context abstracting CUDA (PTX/NVRTC + SmartMemory)
/// and cross-vendor Vulkan (SPIR-V 1.3 + ReBAR/UMA/Staged) behind a unified API.
pub struct UniversalGpuContext {
    pub backend: UniversalGpuBackend,
    pub capabilities: ComputeDeviceCapabilities,
}

impl UniversalGpuContext {
    /// Discover all GPU devices across CUDA and Vulkan safely without panicking.
    pub fn probe_devices() -> Vec<ComputeDeviceCapabilities> {
        let mut devs = versorc_math::gpu::universal::probe_compute_devices();
        let has_vulkan_entry = devs.iter().any(|d| d.backend == ComputeBackendKind::Vulkan);
        if !has_vulkan_entry && let Ok(vk) = VulkanContext::new() {
            devs.push(capabilities_from_vulkan(&vk));
        }
        devs
    }

    /// Initialize best available GPU backend (CUDA first for cloud/Colab GPUs, then Vulkan).
    pub fn new_auto() -> Result<Self, String> {
        #[cfg(feature = "cuda")]
        if let Ok(rt) = versorc_math::gpu::universal::cuda::CudaComputeRuntime::init(0) {
            let caps = rt.capabilities.clone();
            return Ok(Self {
                backend: UniversalGpuBackend::Cuda(Arc::new(rt)),
                capabilities: caps,
            });
        }

        Self::new_vulkan()
    }

    /// Initialize preferring Vulkan (local desktops/APUs/MoltenVK) before CUDA fallback.
    pub fn new_prefer_vulkan() -> Result<Self, String> {
        if let Ok(ctx) = Self::new_vulkan() {
            return Ok(ctx);
        }
        #[cfg(feature = "cuda")]
        if let Ok(ctx) = Self::new_cuda(0) {
            return Ok(ctx);
        }
        Err("No compatible Vulkan or CUDA GPU device found".to_string())
    }

    #[cfg(feature = "cuda")]
    pub fn new_cuda(ordinal: usize) -> Result<Self, String> {
        let rt = versorc_math::gpu::universal::cuda::CudaComputeRuntime::init(ordinal)?;
        let caps = rt.capabilities.clone();
        Ok(Self {
            backend: UniversalGpuBackend::Cuda(Arc::new(rt)),
            capabilities: caps,
        })
    }

    pub fn new_vulkan() -> Result<Self, String> {
        let vk = VulkanContext::new().map_err(|e| format!("Vulkan GPU unavailable: {}", e))?;
        let caps = capabilities_from_vulkan(&vk);
        Ok(Self {
            backend: UniversalGpuBackend::Vulkan(Arc::new(vk)),
            capabilities: caps,
        })
    }

    pub fn backend_name(&self) -> &'static str {
        match &self.backend {
            #[cfg(feature = "cuda")]
            UniversalGpuBackend::Cuda(_) => "CUDA",
            UniversalGpuBackend::Vulkan(_) => "Vulkan",
        }
    }

    pub fn vulkan_context(&self) -> Option<&Arc<VulkanContext>> {
        match &self.backend {
            UniversalGpuBackend::Vulkan(vk) => Some(vk),
            #[cfg(feature = "cuda")]
            UniversalGpuBackend::Cuda(_) => None,
        }
    }

    #[cfg(feature = "cuda")]
    pub fn cuda_runtime(
        &self,
    ) -> Option<&Arc<versorc_math::gpu::universal::cuda::CudaComputeRuntime>> {
        match &self.backend {
            UniversalGpuBackend::Cuda(rt) => Some(rt),
            UniversalGpuBackend::Vulkan(_) => None,
        }
    }

    /// Compile and cache one of MOPAC's Slang CUDA kernels via NVRTC explicitly.
    #[cfg(feature = "cuda")]
    pub fn compile_cuda_slang_rtc(&self, kernel: MopacSlangKernel) -> Result<(), String> {
        let rt = self
            .cuda_runtime()
            .ok_or_else(|| "UniversalGpuContext is not backed by CUDA".to_string())?;
        let spec = kernel.spec();
        rt.compile_slang_external_rtc_function(spec.rtc_cache_key, spec.cu_body_src, spec.entry_fn)
            .map(|_| ())
    }
}

/// Universal FP64 Coulomb calculator dispatching seamlessly across CUDA and Vulkan.
pub enum UniversalCoulombCalculator {
    #[cfg(feature = "cuda")]
    Cuda(Arc<versorc_math::gpu::universal::cuda::CudaComputeRuntime>),
    Vulkan(GpuCoulombCalculator),
}

impl UniversalCoulombCalculator {
    pub fn new(ctx: Arc<UniversalGpuContext>) -> Result<Self, String> {
        match &ctx.backend {
            #[cfg(feature = "cuda")]
            UniversalGpuBackend::Cuda(rt) => Ok(Self::Cuda(Arc::clone(rt))),
            UniversalGpuBackend::Vulkan(vk) => {
                let calc = GpuCoulombCalculator::new(Arc::clone(vk))
                    .map_err(|e| format!("Vulkan GpuCoulombCalculator failed: {}", e))?;
                Ok(Self::Vulkan(calc))
            }
        }
    }

    pub fn compute_pairwise(&self, atoms: &[AtomGpu]) -> Result<AlignedMatrix<f64>, String> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(rt) => {
                let n = atoms.len();
                let n_u32 =
                    u32::try_from(n).map_err(|_| format!("Atom count {} overflows u32", n))?;
                let pc = CoulombPushConstantsF64 {
                    num_atoms: n_u32,
                    pad0: 0,
                    ev_angstrom_factor: EV_ANGSTROM_FACTOR,
                };
                eval_pairwise_2d_cuda(rt, MopacSlangKernel::CoulombF64, atoms, n, pc)
            }
            Self::Vulkan(vk_calc) => vk_calc
                .compute_pairwise_coulomb(atoms)
                .map_err(|e| format!("Vulkan Coulomb compute failed: {}", e)),
        }
    }

    pub fn compute_batch(
        &self,
        batch: &MolecularBatch,
        model: &dyn ParameterModel,
    ) -> Result<AlignedMatrix<f64>, String> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(_) => {
                let atoms = prepare_atoms_f64(batch, model);
                self.compute_pairwise(&atoms)
            }
            Self::Vulkan(vk_calc) => vk_calc
                .compute_batch(batch, model)
                .map_err(|e| format!("Vulkan Coulomb compute_batch failed: {}", e)),
        }
    }
}

/// Universal FP32 Coulomb calculator dispatching seamlessly across CUDA and Vulkan.
pub enum UniversalCoulombCalculatorFP32 {
    #[cfg(feature = "cuda")]
    Cuda(Arc<versorc_math::gpu::universal::cuda::CudaComputeRuntime>),
    Vulkan(GpuCoulombCalculatorFP32),
}

impl UniversalCoulombCalculatorFP32 {
    pub fn new(ctx: Arc<UniversalGpuContext>) -> Result<Self, String> {
        match &ctx.backend {
            #[cfg(feature = "cuda")]
            UniversalGpuBackend::Cuda(rt) => Ok(Self::Cuda(Arc::clone(rt))),
            UniversalGpuBackend::Vulkan(vk) => {
                let calc = GpuCoulombCalculatorFP32::new(Arc::clone(vk))
                    .map_err(|e| format!("Vulkan GpuCoulombCalculatorFP32 failed: {}", e))?;
                Ok(Self::Vulkan(calc))
            }
        }
    }

    pub fn compute_pairwise(&self, atoms: &[AtomGpuFP32]) -> Result<AlignedMatrix<f32>, String> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(rt) => {
                let n = atoms.len();
                let n_u32 =
                    u32::try_from(n).map_err(|_| format!("Atom count {} overflows u32", n))?;
                let pc = PushConstantsFP32 {
                    num_atoms: n_u32,
                    batch_offset: 0,
                    ev_angstrom_factor: EV_ANGSTROM_FACTOR as f32,
                    matrix_offset: 0,
                };
                eval_pairwise_2d_cuda(rt, MopacSlangKernel::CoulombFp32, atoms, n, pc)
            }
            Self::Vulkan(vk_calc) => vk_calc
                .compute_pairwise(atoms)
                .map_err(|e| format!("Vulkan FP32 Coulomb compute failed: {}", e)),
        }
    }

    pub fn compute_batch(
        &self,
        batch: &MolecularBatch,
        model: &dyn ParameterModel,
    ) -> Result<AlignedMatrix<f32>, String> {
        let atoms = prepare_atoms_fp32(batch, model);
        self.compute_pairwise(&atoms)
    }

    pub fn compute_batch_f64(
        &self,
        batch: &MolecularBatch,
        model: &dyn ParameterModel,
        out: &mut AlignedMatrix<f64>,
    ) -> Result<(), String> {
        let n = batch.natoms;
        if out.rows != n || out.cols != n {
            return Err(format!(
                "Output matrix shape ({}, {}) does not match natoms {}",
                out.rows, out.cols, n
            ));
        }
        let res_f32 = self.compute_batch(batch, model)?;
        for i in 0..n {
            for j in 0..n {
                out.set(i, j, res_f32.get(i, j) as f64);
            }
        }
        Ok(())
    }
}

/// Universal persistent GPU memory manager for zero-churn batched FP32 Coulomb HTVS.
pub enum UniversalBatchDeviceMemoryManager {
    #[cfg(feature = "cuda")]
    Cuda {
        rt: Arc<versorc_math::gpu::universal::cuda::CudaComputeRuntime>,
        capacity_atoms: usize,
        host_atoms: Vec<AtomGpuFP32>,
        atoms_dev: versorc_math::gpu::universal::cuda::SmartCudaBuffer<AtomGpuFP32>,
        matrices_dev: versorc_math::gpu::universal::cuda::SmartCudaBuffer<f32>,
        dirty_atoms: bool,
    },
    Vulkan {
        manager: GpuBatchVramManager,
        calc: GpuCoulombCalculatorFP32,
    },
}

impl UniversalBatchDeviceMemoryManager {
    pub fn allocate(
        ctx: Arc<UniversalGpuContext>,
        vram_capacity_atoms: usize,
    ) -> Result<Self, String> {
        match &ctx.backend {
            #[cfg(feature = "cuda")]
            UniversalGpuBackend::Cuda(rt) => {
                let cap = vram_capacity_atoms.max(1);
                let atoms_dev = rt.alloc_smart::<AtomGpuFP32>(cap)?;
                let matrices_dev = rt.alloc_smart::<f32>(cap * cap)?;
                Ok(Self::Cuda {
                    rt: Arc::clone(rt),
                    capacity_atoms: vram_capacity_atoms,
                    host_atoms: vec![
                        AtomGpuFP32 {
                            x: 0.0,
                            y: 0.0,
                            z: 0.0,
                            gss: 0.0
                        };
                        cap
                    ],
                    atoms_dev,
                    matrices_dev,
                    dirty_atoms: false,
                })
            }
            UniversalGpuBackend::Vulkan(vk) => {
                let manager = GpuBatchVramManager::allocate(Arc::clone(vk), vram_capacity_atoms)
                    .map_err(|e| format!("Vulkan batch VRAM allocation failed: {}", e))?;
                let calc = GpuCoulombCalculatorFP32::new(Arc::clone(vk))
                    .map_err(|e| format!("Vulkan FP32 calculator failed: {}", e))?;
                Ok(Self::Vulkan { manager, calc })
            }
        }
    }

    pub fn upload_batch_to_device(
        &mut self,
        atoms: &[AtomGpuFP32],
        vram_offset_atoms: usize,
    ) -> Result<(), String> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda {
                capacity_atoms,
                host_atoms,
                dirty_atoms,
                ..
            } => {
                if vram_offset_atoms + atoms.len() > *capacity_atoms {
                    return Err(format!(
                        "Batch upload range {}..{} exceeds capacity {}",
                        vram_offset_atoms,
                        vram_offset_atoms + atoms.len(),
                        *capacity_atoms
                    ));
                }
                host_atoms[vram_offset_atoms..vram_offset_atoms + atoms.len()]
                    .copy_from_slice(atoms);
                *dirty_atoms = true;
                Ok(())
            }
            Self::Vulkan { manager, .. } => manager
                .upload_batch_to_device(atoms, vram_offset_atoms)
                .map_err(|e| format!("Vulkan upload_batch_to_device failed: {}", e)),
        }
    }

    pub fn dispatch_batch(&mut self, molecules: &[BatchMoleculeDescriptor]) -> Result<(), String> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda {
                rt,
                capacity_atoms,
                host_atoms,
                atoms_dev,
                matrices_dev,
                dirty_atoms,
            } => {
                use versorc_math::gpu::universal::cuda::{
                    CudaComputeRuntime, CudaLaunchDims, PushKernelArg,
                };
                if molecules.is_empty() {
                    return Ok(());
                }
                if *dirty_atoms {
                    let count = (*capacity_atoms).min(host_atoms.len());
                    atoms_dev.upload(&rt.stream, &host_atoms[..count])?;
                    *dirty_atoms = false;
                }
                let func = load_mopac_cuda_kernel(rt, MopacSlangKernel::CoulombFp32)?;
                for mol in molecules {
                    let pc = PushConstantsFP32 {
                        num_atoms: mol.num_atoms,
                        batch_offset: mol.atom_offset,
                        ev_angstrom_factor: EV_ANGSTROM_FACTOR as f32,
                        matrix_offset: mol.matrix_offset,
                    };
                    let dims = CudaLaunchDims::grid_2d(mol.num_atoms, mol.num_atoms, 16, 16);
                    rt.launch_with(&func, dims, false, |args| {
                        args.arg(&pc);
                        CudaComputeRuntime::push_smart_ref(args, atoms_dev);
                        CudaComputeRuntime::push_smart_arg(args, matrices_dev);
                    })?;
                }
                rt.stream
                    .synchronize()
                    .map_err(|e| format!("CUDA batch stream sync failed: {:?}", e))?;
                Ok(())
            }
            Self::Vulkan { manager, calc } => manager
                .dispatch_batch(calc, molecules)
                .map_err(|e| format!("Vulkan batch dispatch failed: {}", e)),
        }
    }

    pub fn download_matrix_from_device(
        &mut self,
        matrix_offset: u32,
        num_atoms: usize,
    ) -> Result<AlignedMatrix<f32>, String> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda {
                rt, matrices_dev, ..
            } => {
                let offset = matrix_offset as usize;
                let count = num_atoms * num_atoms;
                if offset + count > matrices_dev.len() {
                    return Err(format!(
                        "Requested download {}..{} exceeds CUDA matrix capacity {}",
                        offset,
                        offset + count,
                        matrices_dev.len()
                    ));
                }
                let mut full = vec![0.0f32; offset + count];
                matrices_dev.download(&rt.stream, &mut full)?;
                let mut out = AlignedMatrix::zeroed(num_atoms, num_atoms);
                out.data[..count].copy_from_slice(&full[offset..offset + count]);
                Ok(out)
            }
            Self::Vulkan { manager, .. } => manager
                .download_matrix_from_device(matrix_offset, num_atoms)
                .map_err(|e| format!("Vulkan download_matrix_from_device failed: {}", e)),
        }
    }
}

/// Universal FP64 nuclear core-core repulsion calculator across CUDA and Vulkan.
pub enum UniversalCoreRepulsionCalculator {
    #[cfg(feature = "cuda")]
    Cuda(Arc<versorc_math::gpu::universal::cuda::CudaComputeRuntime>),
    Vulkan(GpuCoreRepulsionCalculator),
}

impl UniversalCoreRepulsionCalculator {
    pub fn new(ctx: Arc<UniversalGpuContext>) -> Result<Self, String> {
        match &ctx.backend {
            #[cfg(feature = "cuda")]
            UniversalGpuBackend::Cuda(rt) => Ok(Self::Cuda(Arc::clone(rt))),
            UniversalGpuBackend::Vulkan(vk) => {
                let calc = GpuCoreRepulsionCalculator::new(Arc::clone(vk))
                    .map_err(|e| format!("Vulkan GpuCoreRepulsionCalculator failed: {}", e))?;
                Ok(Self::Vulkan(calc))
            }
        }
    }

    pub fn compute_pairwise(
        &self,
        atoms: &[ElementGpuParams],
    ) -> Result<AlignedMatrix<f64>, String> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(rt) => {
                let n = atoms.len();
                let n_u32 =
                    u32::try_from(n).map_err(|_| format!("Atom count {} overflows u32", n))?;
                let pc = CoreRepulsionPushConstants {
                    num_atoms: n_u32,
                    pad0: 0,
                    ev_angstrom_factor: EV_ANGSTROM_FACTOR,
                };
                eval_pairwise_2d_cuda(rt, MopacSlangKernel::CoreRepulsionF64, atoms, n, pc)
            }
            Self::Vulkan(vk_calc) => vk_calc
                .compute_pairwise(atoms)
                .map_err(|e| format!("Vulkan core repulsion failed: {}", e)),
        }
    }

    pub fn compute_batch(
        &self,
        batch: &MolecularBatch,
        model: &dyn ParameterModel,
    ) -> Result<AlignedMatrix<f64>, String> {
        let atoms = prepare_element_params_f64(batch, model);
        self.compute_pairwise(&atoms)
    }

    pub fn compute_total_energy(
        &self,
        batch: &MolecularBatch,
        model: &dyn ParameterModel,
    ) -> Result<f64, String> {
        let mat = self.compute_batch(batch, model)?;
        let n = batch.natoms;
        let mut e_nuc = 0.0;
        for i in 0..n {
            for j in (i + 1)..n {
                e_nuc += mat.get(i, j);
            }
        }
        Ok(e_nuc)
    }
}

/// Universal 3D volumetric Gaussian Cube evaluator across CUDA and Vulkan.
pub enum UniversalCubeEvaluator {
    #[cfg(feature = "cuda")]
    Cuda(Arc<versorc_math::gpu::universal::cuda::CudaComputeRuntime>),
    Vulkan(GpuCubeEvaluator),
}

impl UniversalCubeEvaluator {
    pub fn new(ctx: Arc<UniversalGpuContext>) -> Result<Self, String> {
        match &ctx.backend {
            #[cfg(feature = "cuda")]
            UniversalGpuBackend::Cuda(rt) => Ok(Self::Cuda(Arc::clone(rt))),
            UniversalGpuBackend::Vulkan(vk) => {
                let eval = GpuCubeEvaluator::new(Arc::clone(vk))
                    .map_err(|e| format!("Vulkan GpuCubeEvaluator failed: {}", e))?;
                Ok(Self::Vulkan(eval))
            }
        }
    }

    pub fn backend_name(&self) -> &'static str {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(_) => "CUDA",
            Self::Vulkan(_) => "Vulkan",
        }
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn dispatch_grid_cuda(
        rt: &versorc_math::gpu::universal::cuda::CudaComputeRuntime,
        kernel: MopacSlangKernel,
        batch: &MolecularBatch,
        model: &dyn ParameterModel,
        weights_f32: &[f32],
        origin_bohr: [f64; 3],
        step_bohr: f64,
        dimensions: (usize, usize, usize),
    ) -> Result<Vec<f64>, String> {
        use versorc_math::gpu::universal::cuda::{
            CudaComputeRuntime, CudaLaunchDims, PushKernelArg,
        };

        let (nx, ny, nz) = dimensions;
        let total_voxels = nx * ny * nz;
        if total_voxels == 0 || batch.natoms == 0 {
            return Ok(vec![0.0; total_voxels]);
        }

        let atoms = prepare_cube_atoms(batch, model);
        let func = load_mopac_cuda_kernel(rt, kernel)?;

        let mut atoms_dev = rt.alloc_smart::<AtomDataGpu>(atoms.len())?;
        atoms_dev.upload(&rt.stream, &atoms)?;

        let mut weights_dev = rt.alloc_smart::<f32>(weights_f32.len().max(1))?;
        if !weights_f32.is_empty() {
            weights_dev.upload(&rt.stream, weights_f32)?;
        }

        let mut out_dev = rt.alloc_smart::<f32>(total_voxels)?;

        let pc = CubePushConstants {
            nx: nx as u32,
            ny: ny as u32,
            nz: nz as u32,
            natoms: batch.natoms as u32,
            norbs: batch.norbs as u32,
            origin_x: origin_bohr[0] as f32,
            origin_y: origin_bohr[1] as f32,
            origin_z: origin_bohr[2] as f32,
            step_bohr: step_bohr as f32,
        };
        let total_u32 = u32::try_from(total_voxels)
            .map_err(|_| format!("Voxel count {} overflows u32", total_voxels))?;
        rt.launch_with(
            &func,
            CudaLaunchDims::linear(total_u32, 64),
            false,
            |args| {
                args.arg(&pc);
                CudaComputeRuntime::push_smart_ref(args, &atoms_dev);
                CudaComputeRuntime::push_smart_ref(args, &weights_dev);
                CudaComputeRuntime::push_smart_arg(args, &mut out_dev);
            },
        )?;

        let mut out_f32 = vec![0.0f32; total_voxels];
        out_dev.download(&rt.stream, &mut out_f32)?;
        Ok(out_f32.into_iter().map(|v| v as f64).collect())
    }

    pub fn compute_orbital_grid(
        &self,
        batch: &MolecularBatch,
        model: &dyn ParameterModel,
        mo_coefficients: &[f64],
        origin_bohr: [f64; 3],
        step_bohr: f64,
        dimensions: (usize, usize, usize),
    ) -> Result<Vec<f64>, String> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(rt) => {
                let mo_f32: Vec<f32> = mo_coefficients.iter().map(|&v| v as f32).collect();
                Self::dispatch_grid_cuda(
                    rt,
                    MopacSlangKernel::OrbitalGrid,
                    batch,
                    model,
                    &mo_f32,
                    origin_bohr,
                    step_bohr,
                    dimensions,
                )
            }
            Self::Vulkan(eval) => eval
                .compute_orbital_grid(
                    batch,
                    model,
                    mo_coefficients,
                    origin_bohr,
                    step_bohr,
                    dimensions,
                )
                .map_err(|e| format!("Vulkan orbital grid failed: {}", e)),
        }
    }

    pub fn compute_density_grid(
        &self,
        batch: &MolecularBatch,
        model: &dyn ParameterModel,
        density_matrix: &AlignedMatrix<f64>,
        origin_bohr: [f64; 3],
        step_bohr: f64,
        dimensions: (usize, usize, usize),
    ) -> Result<Vec<f64>, String> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(rt) => {
                let mut dens_f32 = Vec::with_capacity(batch.norbs * batch.norbs);
                for mu in 0..batch.norbs {
                    for nu in 0..batch.norbs {
                        dens_f32.push(density_matrix.get(mu, nu) as f32);
                    }
                }
                Self::dispatch_grid_cuda(
                    rt,
                    MopacSlangKernel::DensityGrid,
                    batch,
                    model,
                    &dens_f32,
                    origin_bohr,
                    step_bohr,
                    dimensions,
                )
            }
            Self::Vulkan(eval) => eval
                .compute_density_grid(
                    batch,
                    model,
                    density_matrix,
                    origin_bohr,
                    step_bohr,
                    dimensions,
                )
                .map_err(|e| format!("Vulkan density grid failed: {}", e)),
        }
    }

    pub fn generate_molecular_orbital_cube(
        &self,
        batch: &MolecularBatch,
        model: &dyn ParameterModel,
        mo_coefficients: &[f64],
        orbital_index: usize,
        orbital_energy_ev: f64,
        config: &CubeGridConfig,
    ) -> Result<String, String> {
        let ((nx, ny, nz), origin_bohr, step_bohr) = compute_cube_bounds(batch, config);
        let grid_values = self.compute_orbital_grid(
            batch,
            model,
            mo_coefficients,
            origin_bohr,
            step_bohr,
            (nx, ny, nz),
        )?;
        Ok(format_cube_string(
            batch,
            model,
            config,
            CubeGridOutput {
                dims: (nx, ny, nz),
                origin_bohr,
                step_bohr,
                values: &grid_values,
            },
            Some((orbital_index, orbital_energy_ev)),
            self.backend_name(),
        ))
    }

    pub fn generate_density_cube(
        &self,
        batch: &MolecularBatch,
        model: &dyn ParameterModel,
        density_matrix: &AlignedMatrix<f64>,
        config: &CubeGridConfig,
    ) -> Result<String, String> {
        let ((nx, ny, nz), origin_bohr, step_bohr) = compute_cube_bounds(batch, config);
        let grid_values = self.compute_density_grid(
            batch,
            model,
            density_matrix,
            origin_bohr,
            step_bohr,
            (nx, ny, nz),
        )?;
        Ok(format_cube_string(
            batch,
            model,
            config,
            CubeGridOutput {
                dims: (nx, ny, nz),
                origin_bohr,
                step_bohr,
                values: &grid_values,
            },
            None,
            self.backend_name(),
        ))
    }
}
