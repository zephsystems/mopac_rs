//! # `mopac_gpu`
//!
//! Universal GPU compute engine (Slang AOT: CUDA PTX/NVRTC + Vulkan SPIR-V) for MOPAC_RS.
//!
//! Licensed under the Apache License, Version 2.0 (the "License").
//! Provides hardware-accelerated two-center two-electron Coulomb repulsion,
//! core-core interaction, and batch molecular dispatch on discrete and integrated GPUs.

pub mod context;
pub mod core_repulsion;
pub mod coulomb;
pub mod coulomb_fp32;
pub mod cube;
pub mod universal;

pub use context::{
    GpuMemoryArchitecture, GpuMemoryInfo, VulkanContext, VulkanDeviceInfo, VulkanError,
};
pub use core_repulsion::{ElementGpuParams, GaussianParamGpu, GpuCoreRepulsionCalculator};
pub use coulomb::{AtomGpu, GpuCoulombCalculator, GpuWorkspace};
pub use coulomb_fp32::{
    AtomGpuFP32, BatchMoleculeDescriptor, GpuBatchDeviceMemoryManager, GpuBatchVramManager,
    GpuCoulombCalculatorFP32, GpuWorkspaceFP32,
};
pub use cube::{AtomDataGpu, GpuCubeEvaluator};
#[cfg(feature = "cuda")]
pub use universal::MopacSlangKernel;
pub use universal::{
    ComputeBackendKind, ComputeDeviceCapabilities, DeviceMemoryTier,
    UniversalBatchDeviceMemoryManager, UniversalCoreRepulsionCalculator,
    UniversalCoulombCalculator, UniversalCoulombCalculatorFP32, UniversalCubeEvaluator,
    UniversalGpuBackend, UniversalGpuContext,
};
