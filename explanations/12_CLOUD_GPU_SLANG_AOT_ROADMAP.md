# Universal GPU Architecture (`Slang AOT`: CUDA PTX/NVRTC + Vulkan SPIR-V)

> **Status:** Implemented for `v0.2.1` (`mopac_gpu`) over `versorc-math 0.2.2` (`gpu-universal`).
> **Priority rule:** All CPU SIMD (`AVX2`/`FMA`/`AVX-512`/`NEON`, `faer`, Rayon, `NDDO`, `SP2` CPU) paths remain 100 % intact and act as automatic deterministic fallback.

## 1. Current Backend Architecture (`v0.2.1`)

- All 5 compute kernels in `crates/mopac_gpu` (`coulomb`, `coulomb_fp32`, `core_repulsion`, `orbital_grid`, `density_grid`) and all 8 kernels in `versorc-math` are maintained as single-source `.slang` modules compiled **AOT** via `slangc v2026.18.2` to:
  1. **`.spv`** (SPIR-V 1.3 / Vulkan 1.1) for AMD, Intel, Linux/Windows GPUs, and macOS via MoltenVK.
  2. **`.ptx`** (CUDA SM 7.5+) for CUDA-capable GPUs (cloud notebooks, HPC nodes, discrete workstations).
  3. **`.kernel.cu` + `slang_cuda_prelude.cuh`** for transparent **NVRTC** runtime compilation when a host CUDA driver is older than the embedded PTX version.
- Legacy `.comp` / `.glsl` sources are archived (not deleted) under `shaders/legacy_glsl/`.
- Zero `libslang.so` / `slang.dll` runtime bloat is shipped in Python wheels.

## 2. Platform Matrix

| Platform | Active GPU Backend | Precision & Caveats |
| :--- | :--- | :--- |
| **Linux / Windows CUDA GPUs** | `CUDA` (`cudarc` dynamic-loading) first, else `Vulkan` | Native `FP64` and `FP32`. Cloud notebook smoke test pending external run. |
| **Linux / Windows Vulkan GPUs** | `Vulkan` (`ash`, `.spv`) | `FP32` always; `FP64` requires driver `shaderFloat64` (else CPU fallback). |
| **macOS (`aarch64` / `x86_64`)** | `Vulkan` via **MoltenVK** (if installed) else `CPU SIMD (NEON)` | `VK_KHR_portability_enumeration` and `VK_KHR_portability_subset` enabled dynamically (not yet tested on physical macOS hardware). No hardware `f64` on ARM macOS GPUs. |

## 3. Scope in `v0.2.1` vs. Next Milestones (`v0.3.0+`)

- **Accelerated on GPU today:** monopole Coulomb matrices (`use_nddo=False`), `compute_coulomb_matrix_gpu` (`fp32` / `fp64` with optional `allow_cpu_fallback=True`), and volumetric `.cube` grids (`orbital_grid`, `density_grid`).
- **Remaining on CPU SIMD today:** full NDDO SCF (`use_nddo=True`), `optimize`, `frequencies`, `bomd`, `mozyme`, `calculate_batch`, `optimize_batch`, `esp_charges`, `bond_orders`, `am1_bcc`, `polarizability`, `meci`, `uv_vis_spectrum`, and `pbc`.
- **Planned next (`v0.3.0+`):**
  1. Native **Metal** backend via `slangc -target metal` (`8/8` `versorc-math` and `3/5` `f32` `mopac_gpu` shaders already emit `.metal` cleanly, renaming `main` -> `main_0`), plus optional `double-float` (`f32+f32`) emulation for `coulomb` and `core_repulsion`.
  2. VRAM-resident NDDO SCF (`gamma_ab`, `H_core`, `build_fock_nddo`, `cuSOLVER`/`SP2 BCSR`, analytical `dcart`, and `ALPB`).
