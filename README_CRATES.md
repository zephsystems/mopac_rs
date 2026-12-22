# MOPAC_RS (Rust Crates & CLI)

Data-oriented semi-empirical quantum chemistry engine in pure Rust (`MNDO`, `AM1`, `PM3`, `RM1`, `PM6`, `PM6-D3H4`, `PM7`) with Born-Oppenheimer MD, `MOZYME` $O(N)$ localized SCF, `COSMO`/`ALPB` implicit solvation, optional sparse $O(N)$ `SP2 BCSR` purification, and universal `Slang AOT` GPU acceleration (`CUDA` PTX/NVRTC + `Vulkan` SPIR-V).

- **Full architecture, benchmarks & visuals:** [GitHub repository](https://github.com/zephsystems/mopac_rs)
- **Python bindings (`mopac-py`):** [PyPI](https://pypi.org/project/mopac-py/) | [Python guide](https://github.com/zephsystems/mopac_rs/blob/main/README_PYPI.md)
- **API reference:** [docs.rs/mopac_core](https://docs.rs/mopac_core) | [docs.rs/mopac_gpu](https://docs.rs/mopac_gpu)
- **License:** Apache-2.0 ([LICENSE](https://github.com/zephsystems/mopac_rs/blob/main/LICENSE))

## Crates & Dependency Architecture

Dependencies form a clean one-way tree so pure-CPU Rust consumers never pull GPU crates or shaders:

```text
mopac_core (default = []: pure CPU SIMD, zero GPU dependencies or shaders)
   ├── optional feature: versor -> versorc-math 0.2.2 (Cl3Rotor, CgaSphere64, SP2 BCSR)
   └── mopac_gpu (default = ["gpu-universal"]: precompiled Slang AOT CUDA + Vulkan)
           ├── mopac (CLI executable)
           └── mopac_py (PyO3 wheel published on PyPI as mopac-py)
```

| Crate | Version | Purpose | Feature Flags |
| :--- | :---: | :--- | :--- |
| `mopac_core` | `0.2.1` | Zero-allocation RHF/UHF SCF, NDDO multipoles, analytical gradients, L-BFGS, Hessian/frequencies, transition states, IRC/DRC/SADDLE, MECI/UV-Vis, PBC (`solrot` + Bloch), MOZYME, COSMO/ALPB, `D3-zero`/`D3-BJ`/PM7 H-bond, BOMD, exporters (`.cube`, `.sdf`, `.dcd`, `.extxyz`, Mol* PDB/mmCIF/MVS). | `default = []`, `versor`, `ml-guess` |
| `mopac_gpu` | `0.2.1` | Universal GPU compute layer (`Slang AOT`: `.spv` Vulkan + `.ptx` CUDA + `.kernel.cu` NVRTC fallback) over `versorc-math 0.2.2` for monopole Coulomb (`FP64`/`FP32`), core-core repulsion, and `.cube` volumetric grids with automatic CPU fallback. | `default = ["gpu-universal"]`, `cuda`, `vulkan`, `gpu-universal` |
| `mopac` (`mopac_cli`) | `0.2.1` | Standalone CLI supporting `.mop`, `.pdb`, `.ent`, `.xyz`, `.extxyz`, `--tree` capability catalog, `--d3h4`, `--mozyme`, `--gpu`, `--bcc`, `--force`, `--ts`, `--irc`, `--drc`, `--pbc`. | `default = []`, `versor` |

> **No compiler toolchain required at install time:** Neither `versorc-math 0.2.2` (`build = false`) nor any `mopac_*` crate uses a `build.rs` script. All `.spv`, `.ptx`, and `.kernel.cu` artifacts are precompiled AOT and loaded dynamically at runtime (`ash` for `libvulkan.so.1`, `cudarc` `dynamic-loading` for `libcuda.so` / `libnvrtc.so`). Users do **not** need `slangc`, `nvcc`, or the CUDA Toolkit.

## Installation

```toml
[dependencies]
mopac_core = "0.2.1"

# Optional geometric-algebra rotor gradients, CGA cavities & O(N) SP2 BCSR:
# mopac_core = { version = "0.2.1", features = ["versor"] }

# Optional universal GPU compute (monopole Coulomb & .cube grids):
# mopac_gpu = "0.2.1"
```

Or install the CLI binary:

```bash
cargo install mopac
mopac --tree
```

## Minimal Rust Example (`mopac_core`, CPU-Only)

```rust
use mopac_core::parameters::Pm6Model;
use mopac_core::scf::scf_loop::run_rhf_scf;
use mopac_core::types::{MolecularBatch, ScfWorkspace};

fn main() {
    let model = Pm6Model;
    let atomic_numbers = vec![8, 1, 1];
    let coords = [
        [0.000, 0.000, 0.0655],
        [0.000, 0.7571, -0.5205],
        [0.000, -0.7571, -0.5205],
    ];
    let batch = MolecularBatch::new_for_model(atomic_numbers, &coords, &model);
    let mut ws = ScfWorkspace::allocate(batch.norbs);
    let res = run_rhf_scf(&batch, &model, &mut ws, 60, 1e-7, 1e-6);
    assert!(res.converged);
    println!("E_tot = {:.6} eV ({} iters)", res.total_energy_ev, res.iterations);
}
```

## Universal GPU Compute (`mopac_gpu`)

`UniversalGpuContext::new_auto()` probes CUDA first, then Vulkan (with dynamic `VK_KHR_portability_enumeration` / `VK_KHR_portability_subset` for MoltenVK on macOS). Full NDDO SCF (`use_nddo = true`), analytical gradients, and BOMD execute on CPU SIMD (`AVX2`/`FMA`/`NEON` + Rayon); GPU dispatch accelerates monopole Coulomb (`use_nddo = false`), core-core repulsion, and `.cube` orbital/density grids.

```rust
use mopac_core::parameters::Am1Model;
use mopac_core::types::MolecularBatch;
use mopac_gpu::{UniversalCoulombCalculatorFP32, UniversalGpuContext};
use std::sync::Arc;

let ctx = Arc::new(UniversalGpuContext::new_auto()?);
let batch = MolecularBatch::new_for_model(
    vec![8, 1, 1],
    &[[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]],
    &Am1Model,
);
let calc = UniversalCoulombCalculatorFP32::new(ctx)?;
let gamma = calc.compute_batch(&batch, &Am1Model)?;
```

CPU-only callers can invoke `mopac_gpu::coulomb::compute_coulomb_matrix_cpu(&batch, &model)` directly.

## CLI Quick Usage

```bash
mopac --tree
mopac water.mop --method PM6 --eps 78.4 --bonds --mullik --1scf
mopac dimer.xyz --method PM6 --d3h4 --opt
mopac peptide_h.pdb --mozyme --method PM6 --charge 1
mopac water.mop --method AM1 --gpu --fp32 --1scf
```

## Verified Benchmarks (`2026-12-21`, `versorc-math 0.2.2`, 8 Threads)

- **Campaign 1A (`S66` + `S66x8` + `L7`, 601 complexes, `0.9x..2.0x`) vs. OpenMOPAC `v23.2.5`:** `MAX |Δ| <= 1.6e-5 kcal/mol` across `PM6`, `PM7`, and `PM6-D3H4` (true coordination-dependent Grimme `D3-zero`).
- **Quantum invariants (`mopac_core/tests/quantum_theorems.rs`):** density idempotency `1.78e-15`, orbital orthonormality `2.22e-15`, `SO(3)` rotational invariance `1.13e-13 eV`.
- **Oxytocin BOMD (`136` at., `353` orb., `charge=+1`, `PM6-D3H4` true `D3-zero + N sp2`, `dt = 0.5 fs`):** `50.91 ms/step` steady profile (`3.09` SCF/step); `59.76 ms/step` median full `1.0 ps` (`121.40 s` wall, `44.6-45.6 C`, `0` pauses); `NVE` drift `0.0732 meV/atom` (vac) / `0.3868 meV/atom` (`ALPB`); `PM7 + ALPB` `NVE` drift `0.1910 meV/atom`.
- **Sparse `O(N)` `SP2 BCSR` triplicate (`n = 3`, ~4,500 orbitals):** `14.6x` (`Ala` alpha-helix), `36.0x` (polar `Ser` beta-strand), `46.1x` (`Ala` beta-strand) solver speedup vs. dense `faer` EVD (`|dE|/atom <= 8e-10 kcal/mol` at ~2,260 orb.). Reproduce with:

```bash
RAYON_NUM_THREADS=8 RUSTFLAGS="-C target-cpu=native" \
  cargo run --release -p mopac_core --features versor --example sp2_triplicate_audit
```

- **Note on `SP2` and macOS Metal:** Automatic `SP2` routing is evaluated per `MolecularBatch` (`>= 1,500` `sp` / `>= 2,000` `d`-orb.) with a per-workspace safety latch (`sp2_latched_off`) on collapsed-gap systems. Finite-temperature `SP2`, native macOS Metal kernels (`df64` emulation), and VRAM-resident NDDO SCF / BOMD are scoped for future releases.
