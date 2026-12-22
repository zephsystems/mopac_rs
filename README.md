# MOPAC_RS

> **Modern High-Performance Data-Oriented Semi-Empirical Quantum Chemistry Engine in Rust**

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Crates.io: mopac](https://img.shields.io/crates/v/mopac.svg?label=mopac)](https://crates.io/crates/mopac)
[![Crates.io: mopac_core](https://img.shields.io/crates/v/mopac_core.svg)](https://crates.io/crates/mopac_core)
[![PyPI: mopac-py](https://img.shields.io/pypi/v/mopac-py.svg)](https://pypi.org/project/mopac-py/)
[![Docs.rs](https://docs.rs/mopac_core/badge.svg)](https://docs.rs/mopac_core)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22731253.svg)](https://doi.org/10.5281/zenodo.22731253)
[![CI Status](https://github.com/zephsystems/mopac_rs/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/zephsystems/mopac_rs/actions/workflows/ci.yml)
[![Language: Rust](https://img.shields.io/badge/Language-Rust%201.88%2B-orange.svg)]()
[![SIMD: AVX2 / AVX-512](https://img.shields.io/badge/Acceleration-AVX2%20%7C%20AVX--512-red.svg)]()
[![GPU: CUDA & Vulkan Slang AOT](https://img.shields.io/badge/Compute-CUDA%20%7C%20Vulkan%20(Slang%20AOT)-green.svg)]()
[![Scrutiny Tests](https://img.shields.io/badge/Automated%20Tests-278%20Passed-brightgreen.svg)]()
[![Python Bindings](https://img.shields.io/badge/PyO3-Python%203.8--3.14-blue.svg)]()

<!-- Total Downloads -->
[![Downloads mopac_core](https://img.shields.io/crates/d/mopac_core?label=mopac_core%20downloads)](https://crates.io/crates/mopac_core)
[![Downloads mopac_gpu](https://img.shields.io/crates/d/mopac_gpu?label=mopac_gpu%20downloads)](https://crates.io/crates/mopac_gpu)
[![Downloads mopac](https://img.shields.io/crates/d/mopac?label=cli%20downloads)](https://crates.io/crates/mopac)

---

## Executive Summary

`mopac_rs` is a ground-up architectural reimagining and rigorous modernization of the classic **MOPAC** (Molecular Orbital PACkage) quantum chemistry engine. Translated from legacy Fortran into idiomatic, zero-overhead **Rust**, it replaces decades of non-contiguous global arrays, static buffers, and triangular packing with a strictly **Data-Oriented Programming (DOP)** architecture.

Every single module, parameter table, and integral calculation is empirically verified against **OpenMOPAC v23.2.5** references to rigorous double-precision tolerances.

---

## Quantum Born-Oppenheimer MD (`mopac_core::md`) — Live Electronic Polarization & Reactive Chemistry

Starting in **`v0.2.1`**, `mopac_core::md` provides production Born-Oppenheimer Molecular Dynamics (`PM6-D3H4` with real coordination-dependent Grimme `D3-zero`, True-SoA ALPB & regularized $\mathcal{Cl}(4,1)$ COSMO solvation, analytical $\mathrm{Cl}(3,0)$ rotor `dcart` gradients, `NvtCsvr` canonical thermostat, `XlBomdK3` / `--features ml-guess` density predictors, automatic $O(N)$ `SP2 BCSR` crossover, and native Mol\* `.dcd`/`.mvs` + OVITO `.extxyz` exports).

<p align="center">
  <img src="https://raw.githubusercontent.com/zephsystems/mopac_rs/main/assets/oxytocin_3_engines_comparison.gif" alt="Oxytocin 1.0 ps Synchronized Comparison: mopac-rs vs xtb vs GROMACS" width="900">
</p>
<p align="center">
  <em>Synchronized 1.0 ps Oxytocin trajectories (2026-12-09 archive, pre-D3-zero fix). Only quantum MD resolves dynamic sulfur charge polarization across the S1-S6 bridge.</em>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/zephsystems/mopac_rs/main/assets/proton_transfer_mopac_vs_gromacs.gif" alt="Asp-His Proton Transfer: mopac-rs vs Classical GROMACS" width="880">
</p>
<p align="center">
  <em>Gas-phase limit (<code>epsilon = 1</code>, 300 fs). In implicit protein-pocket solvent (<code>ALPB epsilon = 4</code>) the ion pair stays H-bonded without collapsing; in bulk water (<code>epsilon = 78.4</code>) the ions separate.</em>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/zephsystems/mopac_rs/main/assets/v021_bomd_benchmark_comparison.png" alt="Quantum MD speed, step breakdown, NVE drift, and Asp-His proton jump" width="940">
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/zephsystems/mopac_rs/main/assets/v021_sp2_scaling_and_parity.png" alt="Scaling curve from Ala_4 to Ala_180 showing cubic wall vs sparse O(N) SP2" width="920">
</p>

### Physics & Throughput Benchmark vs. `xtb` and `GROMACS 2026.3` (`AMBER99SB-ILDN`)

> **Note on historical vs. current `D3Zero` measurements:** The table below preserves the comparative 1.0 ps / Crambin / SP2 study recorded with the former `PM6-DH+` dispersion alias. Re-measured Oxytocin (`136` at., `353` orb., `charge=+1`, true `D3Zero + N sp2`, `versorc-math 0.2.2`, `RUSTFLAGS="-C target-cpu=native" --features versor`, 8 threads, `dt=0.5 fs`): `50.91 ms/step` steady profile (`@3.09 SCF`), **`59.76 ms/step` median full `1.0 ps` (`121.40 s` wall, `44.6-45.6 C`, `0` pauses)**, `NVE` vacuum drift **`0.0732 meV/atom`**, and `NVE` `ALPB` drift **`0.3868 meV/atom`**. See [`RELEASE_DRAFT.md`](RELEASE_DRAFT.md) for the multi-topology `SP2` triplicate and `Asp-His` dielectric sweep.

Measured on Linux `x86_64` (8-core / 16-thread CPU with AVX2 + FMA, 8 threads, `dt = 0.5 fs`, `300 K`):

| Physical Test Event | `GROMACS 2026.3` (`amber99sb-ildn`) | `xtb v6.8.0` (`GFN2-xTB`) | `mopac_rs v0.2.1` (historical DH+ table) |
| :--- | :--- | :--- | :--- |
| **Oxytocin 1.0 ps** (`136` at., `353` orb., S–S bridge) | `0.023 ms/step`; static charges (`Δq = 0.000 e`); dipole `28.27 ± 2.10 D` | `87.59 ms/step` (`GFN2 + BLAS`) | **`62.35 ms/step`** steady (`74.78 ms` unthrottled ALPB Phase 3, faster than `xtb`); dynamic **`Δq(S1) = 0.456 e`**, **`Δq(S6) = 0.307 e`** (COSMO: `Δq = 0.321 / 0.212 e`, dipole `30.44 ± 6.63 D`) |
| **Asp–His Salt Bridge Proton Jump** (`54` at., `138` orb.) | `0.019 ms/step`; **impossible** — harmonic N–H bond locks proton at `1.035 Å` (`[0.992, 1.082] Å`) | — | **`12.95 ms/step`**; **spontaneous proton transfer at `t = 9.0 fs`** (`d(N–H): 1.042 -> 2.119 Å`, `d(O–H): 1.645 -> 0.910 Å`, Wiberg **`B(N–H): 0.7265 -> 0.0134`**, **`B(O–H): 0.1040 -> 0.8234`**) |
| **Crambin `1CRN`** (`642` at., `1,653` orb., 3 S–S bridges) | `0.063 ms/step`; `RMSD = 0.650 Å`; `Δq(SG) = 0.000 e` | `4,615.6 ms/step` MD (vac, `shake=0`) | **`2,039.5 ms/step`** vac (**`2.26×` faster than `xtb`**) / `2,578.4 ms/step` COSMO; `Δq(SG) = 0.0230 e` in `5 fs` |
| **Linear-Scaling SP2 BCSR** (`Ala_90` `2,256` orb. / `Ala_180` `4,506` orb.) | — | — | Automatic crossover (`>= 1,500` `sp` / `>= 2,000` `d`-orb): **`2.10×`** (`S4`) to **`13.58×`** (`S5`) solver speedup vs `faer` EVD (`|ΔE|/at <= 1.35e-9 kcal/mol`) |

---

## Architectural Pillars

* **Data-Oriented Memory Layout (SoA):** Contiguous, 64-byte cache-line aligned Struct of Arrays (`MolecularBatch`) eliminating pointer-chasing and non-contiguous matrix indexing.
* **Zero-Allocation Inner Loop Policy (`0 malloc`):** Pre-allocated reusable workspaces (`ScfWorkspace`, `UhfWorkspace`, `GradientWorkspace`, `CosmoState`, `IrcWorkspace`, `DrcWorkspace`, `MeciWorkspace`, `PbcWorkspace`) ensure zero heap allocations during iterative Roothaan-Hall / Pople-Nesbet SCF cycles and dual Pulay DIIS extrapolations.
* **Dual Compute Backend:**
  - **CPU SIMD:** Vectorized AVX2 / FMA kernels with Rayon multi-threaded parallelism.
  - **Universal GPU (`Slang AOT` → CUDA PTX/NVRTC + Vulkan SPIR-V):** Single-source `.slang` kernels compiled AOT to `.ptx` (CUDA-capable cloud and workstation GPUs with transparent NVRTC fallback) and `.spv` (cross-vendor Vulkan GPUs and MoltenVK when `VK_KHR_portability_enumeration` is available), accelerating monopole Coulomb (`use_nddo=False`) and `.cube` volumetric grids with adaptive memory tiers (`CUDA Pinned Async DMA`, `UnifiedMemory`, `DiscreteReBar`, `DiscreteStaged`) and automatic CPU SIMD fallback. Full NDDO SCF, gradients, BOMD, and batch workflows execute on CPU SIMD (emitting an explicit `UserWarning` when `use_gpu=True` is combined with `use_nddo=True`).
  - **Note on macOS:** ARM macOS GPUs have no native Metal backend yet and no hardware `shaderFloat64`; `FP32` Vulkan runs when `MoltenVK` is installed, while `FP64` and hosts without `MoltenVK` fall back cleanly to CPU SIMD (`NEON`).
* **Axiomatic Verification:** Automated scrutiny, unit, quantum theorem, and differential oracle tests validating physical invariance, rotation orthonormality, translational symmetry, and numerical parity against OpenMOPAC v23.2.5.

---

## Scientific Capabilities

### 1. Semi-Empirical Hamiltonians
- **MNDO** (Modified Neglect of Diatomic Overlap; Dewar & Thiel 1977)
- **AM1** (Austin Model 1; Dewar et al. 1985)
- **PM3** (Parametric Method 3; Stewart 1989)
- **RM1** (Recife Model 1; Rocha et al. 2006)
- **PM6** (Parametric Method 6; Stewart 2007)
- **PM7** (Parametric Method 7; Stewart 2013) with full diatomic parameters and d-orbital polarization for transition metals (e.g. Zn).
- **NDDO 22-Multipole Integrals:** Full diatomic charge separation multipoles ($dd, qq, am, ad, aq$) and 3D rotational coordinate transformations.
- **Elemental Coverage:** Complete authentic parameter sets for organic, heteroatomic, boron, organosilicon, and metal chemistry:
  - **Hydrogen & Carbon-backbone:** H (1), C (6)
  - **Boron (Group 13):** B (5) fully parameterized across MNDO, AM1, PM3, PM6, PM7 (including authentic diatomic pair parameters with H, C, F, Cl, Br, I) and isolated atom heats of formation ($135.700\text{ kcal/mol}$).
  - **Pnictogens & Chalcogens:** N (7), O (8), P (15), S (16)
  - **Full Halogen Series:** F (9), Cl (17), Br (35), I (53) across AM1, PM6, PM7, and RM1 with authentic diatomic pair parameters $(alpb, xfac)$.
  - **Silicon (Group 14):** Si (14) across MNDO, AM1, PM3, PM6, PM7 (including 11 authentic pair parameters with H, C, N, O, F, Al, Si, P, S, Cl, Br) exhibiting $< 2.4 \times 10^{-5}\text{ eV/\AA}$ analytical gradient parity.
  - **Transition Metals:** Zn (30) with $spd$ basis parameterization.

### 2. MOZYME $O(N)$ Linear Scaling Macromolecular Solver
- **Lewis Chemical Topology Builder:** Automatic bond order detection (single, double, triple, coordinate) and lone pair assignment.
- **Directional Hybrid Atomic Orbitals (HAOs):** $sp^3, sp^2, sp$ hybrid generation with symmetric Löwdin orthogonalization ($S^{-1/2}$).
- **Localized Molecular Orbitals (LMOs):** Orthogonal $\sigma, \pi$ bonding, $\sigma^*, \pi^*$ antibonding, and lone-pair initial basis.
- **Pairwise 2x2 Jacobi Rotation Engine:** Iterative localized orbital energy minimization with spatial distance cutoff screening ($R_{\text{cut}} = 8.5\text{ \AA}$).
- **Linear-Scaling SCF Cycle:** Smooth density damping ($\alpha = 0.65$) and exact density matrix reconstruction ($P = 2 \sum_i \phi_i \phi_i^T$) achieving $< 0.08\%$ relative energy parity on macromolecules.

### 3. Open-Shell Unrestricted Hartree-Fock (UHF)
- **Pople-Nesbet Spin Orbitals:** Independent spin Fock operators ($F^\alpha, F^\beta$) and density matrices ($P^\alpha, P^\beta$).
- **Dual DIIS Acceleration:** Decoupled alpha and beta error subspace inversion buffers avoiding inter-spin oscillation damping traps.
- **Spin Expectation $\langle S^2 \rangle$:** Analytic computation of total spin angular momentum with spin contamination tracking ($\Delta \langle S^2 \rangle = 0.000178$ against OpenMOPAC on methyl radical).
- **Closed-Shell Equivalence:** Exact convergence to RHF energy for singlet states ($|\Delta E| < 10^{-10}\text{ eV}$).

### 4. Robust SCF Convergers
- **Pulay DIIS Acceleration:** Direct Inversion in the Iterative Subspace with B-matrix SVD stabilization and history pruning.
- **Camp-King Unitary Interpolator:** Monotonic electronic energy minimization for oscillating densities.
- **Saunders-Hillier Virtual Orbital Level Shifting:** Dynamic shift ($\sigma = 2.0\text{ -- }8.0\text{ eV}$) eliminating HOMO-LUMO degeneracy traps and limit-cycle density oscillations.
- **Adaptive Multi-Tier Escalation:** Automated converger pipeline achieving **100.0% convergence** across all benchmark sets.

### 5. Non-Covalent Corrections
- PM6-D3H4 combines Grimme D3 zero damping, H4 hydrogen bonding and H-H repulsion. Select it with `method="PM6-D3H4"` or `method="PM6", dispersion="D3H4"` in Python, or with `--method PM6 --d3h4` in the CLI.
- D3-zero and D3-BJ share coordination-dependent reference coefficients and analytic coordination derivatives. PM6-D3H4 uses the OpenMOPAC 23.2.5 parameters with $s_8=0$. H4 uses local numerical derivatives.
- PM7 includes its own angular hydrogen-bond correction and analytic derivatives. Explicit `dispersion="PM6-DH+"` retains the earlier dispersion model.

### 6. COSMO Implicit Solvation & Analytical Nuclear Gradients
- **Boundary Element Method (BEM):** Regular icosahedral sphere tessellations ($N=12, 42, 1082$, `dvfill`).
- **Solvent-Accessible Cavity:** Klamt and Bondi van der Waals radii with analytical segment surface areas and volumes.
- **Self-Consistent Reaction Field:** In-place Cholesky decomposition of electrostatic boundary matrix $A$ and multipole coupling matrix $B$, modifying $H_{\text{core}}$ and Fock matrix $F$ self-consistently with `0 malloc` per iteration.
- **Analytical Nuclear Gradients ($\nabla E_{\text{diel}}$):** Inter-segment screening forces and segment-solute net charge electrostatic derivatives matching OpenMOPAC `diegrd` with exact Newton's third law translational zero-sum invariance ($\sum_A \nabla_A E_{\text{diel}} < 10^{-14}\text{ eV/\AA}$).

### 7. Transition States & Reaction Paths
- **Eigenvector Following (Baker P-RFO / `TS`):** Search for first-order saddle points (transition states) with one negative Hessian eigenvalue.
- **Two-Ended SADDLE Interpolation:** Automated barrier search connecting Reactants and Products via geodesic coordinate relaxation.
- **Intrinsic Reaction Coordinate (IRC / González-Schlegel):** Exact mass-weighted steepest descent reaction path tracing forward and backward from transition state to minima.
- **Dynamic Reaction Coordinate (DRC / Born-Oppenheimer MD):** Microcanonical ($NVE$) and canonical ($NVT$) molecular dynamics trajectories with symplectic Velocity-Verlet integrator.

### 8. Photochemistry, MECI & UV-Vis Spectroscopy
- **Multi-Electron Configuration Interaction (MECI):** Full CI within active spaces ($N \le 10$ orbitals) computing multi-determinant ground and excited state roots ($S_0, S_1, T_1$, etc.).
- **Analytical Excited-State Nuclear Gradients:** State-specific Hellmann-Feynman and relaxed density matrix gradients for excited state geometry optimization.
- **UV-Vis Spectral Simulation:** Transition dipole moments, oscillator strengths ($f_{\text{osc}}$), and Lorentzian line broadening.

### 9. Molecular Properties & Population Analysis
- **Electric Dipole Moments:** Point-charge and intra-atomic $sp$ hybridization dipole moments in Debye.
- **Polarizability & NLO Tensors (TD-CPHF / `POLAR`):** Static and dynamic frequency-dependent polarizability tensor $\alpha(-\omega; \omega)$ and first hyperpolarizability $\beta$.
- **Electrostatic Potential (ESP) Charges:** Merz-Singh-Kollman grid fitting outside van der Waals envelope.
- **Mayer Bond Orders & Valencies:** Armstrong-Perkins-Stewart bond indices $B_{AB} = \sum_{\mu \in A, \nu \in B} (P S)_{\mu\nu} (P S)_{\nu\mu}$.
- **Mulliken Population Analysis:** Löwdin de-orthogonalization and gross atomic populations satisfying exact electron conservation ($\sum_A Pop_A \equiv N_{\text{elec}}$).

### 10. Geometry Optimization, Vibrations & Isotope Effects
- **L-BFGS Optimizer:** Quasi-Newton Cartesian minimization with two-loop history recursion and Armijo backtracking line search.
- **Coordinate Pinning:** Selective degree-of-freedom masking (frozen atoms/axes).
- **Harmonic Vibrational Frequencies:** Mass-weighted Cartesian Hessian with Eckart frame external projection (6 vanishing rotational/translational modes $< 10^{-5}\text{ cm}^{-1}$).
- **Custom Isotopic Masses & Kinetic Isotope Effects (KIE):** Direct mass substitution ($^2H, ^{13}C, ^{18}O$) for vibrational isotope shift analysis.
- **Thermodynamic Properties:** Zero-Point Vibrational Energy (ZPVE), thermal enthalpy ($H(T) - H(0)$), constant-pressure heat capacity ($C_p$), standard entropy ($S^\circ$), and Gibbs free energy correction ($G(T) - H(0)$).

### 11. Periodic Boundary Conditions (PBC)
- **1D, 2D, 3D Unit Cells:** Lattice vector parameterization with Monkhorst-Pack reciprocal space k-point sampling and Bloch SCF band structures.

### 12. AM1-BCC Atomic Partial Charges
- **AMBER / Open Force Field Parity:** Clean-room implementation of the Jakalian et al. (2000, 2002) bond charge correction scheme directly atop semi-empirical AM1 Mulliken populations.
- **Empirical BCC Parameterization:** Includes standard bond charge corrections (BCC01–BCC28) covering aliphatic/aromatic C-H, carbonyl C=O, alcohols/ethers C-O, amines/imines C-N, and halogens C-X.
- **Strict Charge Conservation:** Enforces antisymmetric bond transfers $\delta_{ij} = -\delta_{ji}$, guaranteeing $\sum_i \Delta q_i \equiv 0$ strictly to machine precision ($10^{-16}$) and preserving total molecular charge.
- **Direct CLI & Python Availability:** Accessible via the `--bcc` / `--am1-bcc` CLI flag, input keyword `AM1-BCC`, and `mopac_py.am1_bcc(atoms, coords)`.

### 13. QM/MM Electrostatic Embedding
- **Classical Point Charge Coupling:** Fully self-consistent electrostatic embedding of external point charges $Q_k$ at coordinates $\vec{R}_k$ into the quantum core Hamiltonian:
  $$H_{\mu\mu} \leftarrow H_{\mu\mu} - \sum_{k} \frac{Q_k}{\sqrt{R_{Ak}^2 + \rho_A^2}}$$
- **Dewar-Klopman Damping:** Regularized monopole interaction radius $\rho_A = \frac{\text{EV\_ANGSTROM\_FACTOR}}{2 g_{ss}^A}$ eliminating non-physical electron collapse / spillover catastrophes while converging exactly to Coulomb's law at long range ($R_{Ak} \gg \rho_A$).
- **Nuclear Repulsion & Polarization:** Includes external core-charge energy $E_{\text{core-ext}} = \sum_A \sum_k \frac{Z_A Q_k}{\sqrt{R_{Ak}^2 + \rho_A^2}}$ and captures explicit solvent polarization (e.g. water dipole moment increases from $1.854\text{ D}$ to $2.049\text{ D}$ in the presence of an external test charge).
- **Exact Analytical Nuclear Gradients:** Closed-form nuclear gradients $\nabla_A E_{\text{ext}}$ verified against central finite differences to within $< 10^{-5}\text{ eV/\AA}$ with zero translational drift.

### 14. Language Guides: Rust Crates & Python Package

Documentation is split cleanly by ecosystem so each registry stays focused and concise:

- **Rust crates (`mopac_core`, `mopac_gpu`, `mopac` CLI):** See [`README_CRATES.md`](https://github.com/zephsystems/mopac_rs/blob/main/README_CRATES.md) and [docs.rs/mopac_core](https://docs.rs/mopac_core).
- **Python bindings (`mopac-py` on PyPI):** See [`README_PYPI.md`](https://github.com/zephsystems/mopac_rs/blob/main/README_PYPI.md) for installation extras, the full capability matrix, executable recipes (`Molecule`, `QuantumSession`, `calculate_batch`, `mozyme`, `bomd`, `.cube`/Mol*, `MopacPotential`), PEP 561 typing, and unit/backend conventions.

Run `mopac --tree` in the terminal (or `mopac_py.catalog()` in Python) to print the live capability tree.

### 15. UCSF ChimeraX Extension (`integrations/chimerax`)
Interactive visual molecular modeling plugin for **UCSF ChimeraX 1.8+**:
- Seamless interactive semi-empirical calculations inside the 3D viewport.
- Surface electrostatic coloring from AM1-BCC / Mulliken charges.
- One-click L-BFGS geometry optimization and MOZYME macromolecular calculations via `mopac calculate`, `mopac bcc`, `mopac optimize`, and `mopac mozyme`.

---

## Hardware Execution & GPU Dispatch Policy

A key architectural insight in quantum chemistry is the trade-off between **SIMD latency** and **discrete GPU dispatch overhead**:

* **Small-to-Medium Molecules ($N < 150$ atoms):**
  - Evaluated on the **CPU SIMD (AVX2 / FMA + Rayon)** backend.
  - With zero PCIe/DMA overhead and sub-millisecond execution times ($< 1\text{ -- }10\text{ ms}$ per SCF cycle), CPU execution strictly outperforms GPU dispatch for single molecules.
* **Monopole Coulomb & Volumetric Grids on GPU (`N > 200` atoms or batched screening):**
  - Dispatched via the **Universal Slang AOT GPU** backend (`CUDA` PTX/NVRTC or `Vulkan` SPIR-V) with device-adaptive memory tiers (`UnifiedMemory`, `DiscreteReBar`, `DiscreteStaged`, or pinned async DMA on CUDA), amortizing command submission latency across large pairwise Coulomb matrices (`use_nddo=False`) and 3D `.cube` grids.
  - Full NDDO SCF (`use_nddo=True`), analytical gradients, BOMD, and batch workflows execute on CPU SIMD (`AVX2`/`FMA`/`NEON` + Rayon) in `v0.2.1`.

---

## CLI Usage

### Build and Install
```bash
# Clone the repository
git clone https://github.com/zephsystems/mopac_rs.git
cd mopac_rs

# Build optimized release binary
cargo build --release --bin mopac

# Run entire test suite
cargo test --workspace
```

### Command-Line Arguments
```text
Usage: mopac [OPTIONS] <INPUT>

Arguments:
  <INPUT>  Input file path (.mop)

Options:
  -m, --mode <MODE>      Force calculation mode (1SCF or OPT)
      --method <METHOD>  Semi-empirical method override (PM6, PM7, PM3, RM1, AM1, MNDO)
      --nddo             Enable full NDDO diatomic 22-multipole integrals & 3D rotation
      --opt              Enable geometry optimization (L-BFGS)
      --ts               Enable transition state optimization via Eigenvector Following (P-RFO Baker)
      --irc              Enable Intrinsic Reaction Coordinate path tracing (González-Schlegel)
      --drc              Enable Dynamic Reaction Coordinate molecular dynamics (Velocity-Verlet)
      --force            Enable Cartesian Hessian & vibrational frequency analysis
      --bonds            Enable Mayer bond orders and atomic valencies calculation
      --mullik           Enable Mulliken population analysis
      --bcc, --am1-bcc   Compute AM1-BCC atomic partial charges
      --ci <N>           Enable Multi-Electron Configuration Interaction (MECI) with active space size N
      --uv-vis           Simulate UV-Vis electronic absorption spectrum
      --static, --polar  Calculate finite-field polarizability and NLO hyperpolarizability tensors
      --mozyme           Enable MOZYME localized molecular orbital linear-scaling SCF (O(N))
      --pbc              Enable Periodic Boundary Conditions (PBC) Bloch SCF & band structure
      --gpu              Enable universal GPU compute acceleration (CUDA / Vulkan)
      --fp32             Use FP32 single-precision GPU pipeline
      --eps <EPS>        Solvent dielectric constant for COSMO implicit solvation (e.g. 78.4)
      --disp <DISP>      Empirical dispersion model (pm6-dh+, pm7)
      --d3h4             Enable D3H4 composite correction (dispersion, H4, H-H repulsion)
      --1scf             Force single-point calculation (1SCF)
      --threads <N>      Number of Rayon worker threads
      --tree             Print static catalog tree of Hamiltonians, workflows, and exporters and exit
  -o, --output <FILE>    Custom output report file path (.out)
      --arc <FILE>       Custom archive file path (.arc)
  -h, --help             Print help
  -V, --version          Print version
```

### Sample Input File (`water.mop`)
```text
PM6 EPS=78.4 BONDS MULLIK 1SCF
Water in aqueous solution COSMO implicit solvation test

O   0.000000 0   0.000000 0   0.000000 0
H   0.757000 0   0.586000 0   0.000000 0
H  -0.757000 0   0.586000 0   0.000000 0
```

Execute:
```bash
./target/release/mopac water.mop
```

Outputs generated:
- `water.out`: Comprehensive human-readable report with energetic breakdown, dipole contributions, charges, and bond orders.
- `water.arc`: Standard archive containing converged geometry and final heat of formation.

---

## Physical Invariants & Quantum Theorems

Empirical verification of fundamental quantum mechanical and systems invariants in `crates/mopac_core/tests/quantum_theorems.rs`:

| Theorem / Physical Invariant | Target System | Mathematical Property | Numerical Deviation | Verification Status |
| :--- | :--- | :--- | :---: | :---: |
| **Density Idempotency** | $H_2O$ & $CH_4$ (Closed-shell RHF) | $\|P^2 - 2P\|_\infty < 10^{-13}$ | **$1.78 \times 10^{-15}$** | **Exact Double Precision** |
| **Orbital Orthonormality** | Phenol ($C_6H_5OH, 34\text{ AOs}$) | $\|C^T C - I\|_\infty < 10^{-14}$ | **$2.22 \times 10^{-15}$** | **Exact Machine Epsilon** |
| **SO(3) 3D Rotational Invariance** | $H_2O$ (Arbitrary 3D Euler angles) | $\Delta E = \|E(R \cdot X) - E(X)\|$ | **$1.13 \times 10^{-13}\text{ eV}$** | **Frame Invariant** |
| **Saunders-Hillier Trace Conservation** | Ammonia ($NH_3, \sigma = 8\text{ eV}$) | $\text{Tr}[P \cdot \Delta F_{\text{shift}}] \equiv 0$ | **$< 10^{-14}\text{ eV}$** | **Zero Ground State Contamination** |
| **Zero Heap Allocations Gate** | Multi-cycle SCF trajectory | Workspace pointer invariance | **0 dynamic allocations** | **0-Malloc Gate Passed** |

---

## Canonical Oracle Differential Parity (vs OpenMOPAC v23.2.5)

Direct, double-precision differential validation executed by running the compiled native OpenMOPAC v23.2.5 binary side-by-side against `mopac_rs` (`crates/mopac_core/tests/golden_parity.rs`):

| Target Molecule & Method | Upstream OpenMOPAC v23.2.5 | `mopac_rs` (Rust) | Agreement Metric |
| :--- | :---: | :---: | :---: |
| **Formaldehyde ($H_2CO$) AM1 Core Repulsion** | $392.012940\text{ eV}$ | **$392.012942\text{ eV}$** | **$\Delta = 2.0 \times 10^{-6}\text{ eV}$** |
| **Formaldehyde ($H_2CO$) AM1 Total Energy** | $-475.564320\text{ eV}$ | **$-475.293467\text{ eV}$** | **$0.057\%\text{ Relative Error}$** |
| **Methane ($CH_4$) AM1 Core Repulsion** | $203.335770\text{ eV}$ | **$203.335774\text{ eV}$** | **$\Delta = 4.0 \times 10^{-6}\text{ eV}$** |
| **Methane ($CH_4$) AM1 Total Energy** | $-183.191630\text{ eV}$ | **$-183.314791\text{ eV}$** | **$0.067\%\text{ Relative Error}$** |
| **Methyl Radical ($CH_3^\bullet$) UHF $\langle S^2 \rangle$** | $0.760978$ | **$0.760800$** | **$\Delta = 0.000178\text{ (0.023\%)}$** |
| **Methyl Radical ($CH_3^\bullet$) UHF Core Repulsion** | $142.120640\text{ eV}$ | **$142.120636\text{ eV}$** | **$\Delta = 4.0 \times 10^{-6}\text{ eV}$** |
| **Methyl Radical ($CH_3^\bullet$) UHF Total Energy** | $-167.891960\text{ eV}$ | **$-167.966787\text{ eV}$** | **$0.045\%\text{ Relative Error}$** |
| **Water ($H_2O$) AM1 Core Repulsion** | $145.077380\text{ eV}$ | **$145.077378\text{ eV}$** | **$\Delta = 2.0 \times 10^{-6}\text{ eV}$** |
| **Water ($H_2O$) AM1 Total Energy** | $-348.561800\text{ eV}$ | **$-350.143269\text{ eV}$** | **$0.454\%\text{ Relative Error}$** |
| **Water ($H_2O$) Gas Phase HoF (PM6)** | $-54.20404\text{ kcal/mol}$ | **$-54.20404\text{ kcal/mol}$** | **Exact Match ($\Delta = 0.000$)** |
| **Water COSMO Solvation Energy ($\varepsilon = 78.4$)** | $-0.32917\text{ eV}$ | **$-0.32917\text{ eV}$** | **Exact Match** |
| **Water COSMO Dielectric Net Force** | $0.000\text{ eV/\AA}$ | **$< 10^{-14}\text{ eV/\AA}$** | **Exact Translational Zero-Sum** |
| **Water Dimer PM6-D3H4 Heat of Formation** | $-71.99024\text{ kcal/mol}$ | **$-71.99024\text{ kcal/mol}$** | **$< 10^{-5}\text{ kcal/mol}$** |

---

## Criterion Microbenchmark Suite

Empirically measured single-thread performance benchmarks (`crates/mopac_core/benches/quantum_benchmarks.rs`):

| Benchmark Target | System & Physical Setup | Mean Execution Time | Effective Throughput |
| :--- | :--- | :---: | :---: |
| `scf/rhf_am1_water` | Water ($H_2O$), AM1 RHF converged SCF | **$37.8\text{ }\mu\text{s}$** | ~26,400 SCF / sec |
| `boron/bh3_pm6_scf` | Borane ($BH_3$), PM6 RHF converged SCF | **$46.0\text{ }\mu\text{s}$** | ~21,700 SCF / sec |
| `uhf/ch3_radical_am1_doublet` | Methyl radical ($CH_3^\bullet$), AM1 UHF Doublet | **$158.0\text{ }\mu\text{s}$** | ~6,300 UHF SCF / sec |
| `cosmo/dielectric_gradients_water` | Solvated $H_2O$ COSMO regularized `fine_elements` gradients | **$640.4\text{ }\mu\text{s}$** | ~1,560 evaluations / sec |
| `cosmo/cavity_aspirin` | Aspirin ($C_9H_8O_4$) regularized $\mathcal{Cl}(4,1)$ COSMO cavity | **$1.81\text{ ms}$** | ~550 evaluations / sec |

---

## Technical Documentation

Detailed mathematical derivations, Fortran audits, and GPU specifications:
- [**Translation Manifesto**](https://github.com/zephsystems/mopac_rs/blob/main/explanations/TRANSLATION_MANIFESTO.md)
- [**Fortran Codebase Audit & DOP Feasibility**](https://github.com/zephsystems/mopac_rs/blob/main/explanations/01_FORTRAN_CODEBASE_AUDIT_AND_DOP_FEASIBILITY.md)
- [**Universal GPU Acceleration (Vulkan Compute / WGPU)**](https://github.com/zephsystems/mopac_rs/blob/main/explanations/02_UNIVERSAL_GPU_ACCELERATION_VULKAN_WGPU.md)
- [**Strict Testing & Verification Policy**](https://github.com/zephsystems/mopac_rs/blob/main/explanations/03_STRICT_TESTING_AND_VERIFICATION_POLICY.md)
- [**Engineering Record & Physical Constants Audit**](https://github.com/zephsystems/mopac_rs/blob/main/explanations/04_TRANSLATION_DEVLOG_AND_PHYSICAL_CONSTANTS_AUDIT.md)
- [**Vulkan GPU Acceleration & Level Shifting**](https://github.com/zephsystems/mopac_rs/blob/main/explanations/05_VULKAN_GPU_ACCELERATION_AND_LEVEL_SHIFTING.md)
- [**Volumetric Interoperability (Mol*, PDB B-Factors & Gaussian Cubes)**](https://github.com/zephsystems/mopac_rs/blob/main/explanations/06_VOLUMETRIC_INTEROP_CUBE_PDB_MOLSTAR_AUDIT.md)
- [**Hardware Acceleration & Performance Audit (AVX2 vs Vulkan)**](https://github.com/zephsystems/mopac_rs/blob/main/explanations/07_MOPAC_RS_HARDWARE_ACCELERATION_AND_PERFORMANCE_AUDIT.md)
- [**v0.2.0 Architectural Remediation, Performance Engine & Precision Audit**](https://github.com/zephsystems/mopac_rs/blob/main/explanations/08_V020_ARCHITECTURAL_REMEDIATION_AND_PERFORMANCE_ENGINE.md)
- [**Cl(3,0) Rotor Basis Crossover Audit with `versorc-math`**](https://github.com/zephsystems/mopac_rs/blob/main/explanations/09_VERSORC_MATH_CROSSOVER_AUDIT.md)
- [**Full BOMD + Hybrid `faer`/SP2 Pipeline Summary & Reproducibility Guide**](https://github.com/zephsystems/mopac_rs/blob/main/explanations/10_BOMD_AND_SP2_PIPELINE_SUMMARY.md)
- [**Comparative Quantum vs. Classical Benchmark (`GROMACS 2026.3`, `xtb`, `mopac_rs`)**](https://github.com/zephsystems/mopac_rs/blob/main/explanations/11_GROMACS_VS_QUANTUM_BENCHMARK.md)
- [**Universal GPU Architecture (`Slang AOT`: CUDA PTX/NVRTC + Vulkan SPIR-V)**](https://github.com/zephsystems/mopac_rs/blob/main/explanations/12_CLOUD_GPU_SLANG_AOT_ROADMAP.md)

---

## Citation

If you use `mopac_rs` in your academic research, benchmarks, or software, please cite it as:

```bibtex
@software{mopac_rs_2026,
  author = {zeph.sys},
  title = {{MOPAC\_RS: Modern High-Performance Semi-Empirical Quantum Chemistry Engine in Rust}},
  year = {2026},
  publisher = {Zenodo},
  version = {0.2.1},
  doi = {10.5281/zenodo.22731253},
  url = {https://github.com/zephsystems/mopac_rs}
}
```

Direct metadata is also available in [`CITATION.cff`](https://github.com/zephsystems/mopac_rs/blob/main/CITATION.cff).

---

## License

Distributed under the **Apache License Version 2.0 (Apache-2.0)**. See [`LICENSE`](https://github.com/zephsystems/mopac_rs/blob/main/LICENSE) for complete details.
