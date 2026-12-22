# Changelog

All notable changes to `mopac_rs` and `mopac-py` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.1] - 2026-12-21

### Added
- **Universal GPU Layer (`Slang AOT`: CUDA PTX/NVRTC + Vulkan SPIR-V, `mopac_gpu` / `versorc-math 0.2.2`)**:
  - Migrated all 5 chemical shaders (`coulomb`, `coulomb_fp32`, `core_repulsion`, `orbital_grid`, `density_grid`) to single-source `.slang` AOT modules compiled to `.spv` (Vulkan), `.ptx` (CUDA SM 7.5+), and `.kernel.cu` (transparent NVRTC fallback for older CUDA drivers). Preserved legacy `.comp` sources in `crates/mopac_gpu/shaders/legacy_glsl/`.
  - Added `UniversalGpuContext`, `UniversalCoulombCalculator`, `UniversalCoulombCalculatorFP32`, `UniversalBatchDeviceMemoryManager`, `UniversalCoreRepulsionCalculator`, and `UniversalCubeEvaluator` backed by `versorc_math::gpu::universal`, plus `compute_coulomb_matrix_cpu` (`allow_cpu_fallback=False` option on `compute_coulomb_matrix_gpu`).
  - Enabled dynamic `VK_KHR_portability_enumeration` / `VK_KHR_portability_subset` detection in `VulkanContext` for MoltenVK compatibility on macOS (FP32; not yet verified on physical macOS hardware).
  - Updated `mopac_py` (`system_info`, `gpu_device_info`, `is_gpu_available`) and `mopac_cli` (`--monopole --gpu`) to report active backend (`CUDA` / `Vulkan`), memory tier, pinned async DMA, and all discovered devices while retaining an honest `UserWarning` when `use_gpu=True` is passed with `use_nddo=True` (CPU SIMD).
- **Python UX & Scientific Ecosystem (`mopac_py`)**:
  - Added chainable `Molecule` / `System`, `mopac_py.io` (`from_smiles`, `to_rdkit`, `from_pdb`, `fetch_pdb`, `from_biopython`, `from_xyz`, `from_ase`, `to_sdf`), `calculate_batch` / `optimize_batch` (Rayon across molecules, 1 thread/mol), `ml` (`MopacPotential`, `MopacEnergyFunction`, `MopacASECalculator`), `diagnostics` (`system_info`, `catalog`, `validate_protein_structure`), `viz` (`plot`, `plot_3d`, `view_3d`), `_repr_html_()`, `Ctrl+C` (`py.check_signals()`), `verbose=True` with `flush()`, `tight=True` in `optimize()`, and `mopac --tree`.
- **Born-Oppenheimer Molecular Dynamics Engine (`mopac_core::md`)**:
  - Full canonical and microcanonical BOMD engine (`run_bomd`, `run_bomd_with_callback`, `run_bomd_with_predictor`) with Velocity-Verlet propagation, deterministic `ChaCha8Rng` Bussi–Donadio–Parrinello velocity-rescaling thermostat (`DrcEnsemble::NvtCsvr`), COM linear/angular momentum removal, and optional harmonic spherical confining wall (`SphericalWall`).
  - Extended-Lagrangian density extrapolation (`XlBomdPredictor`, `DensityExtrapolation::XlBomdK3` + McWeeny purification via `faer` GEMM) and optional equivariant local-frame neural initial-guess predictor (`LocalNeuralPredictor`, `--features ml-guess`).
- **True-SoA ALPB / GBSA Smooth Implicit Solvation (`mopac_core::solvation::gbsa`)**:
  - Analytical HCT-descreened Born radii (`GbsaParams`, `GbsaState`) with smooth analytical nuclear gradients verified against finite differences.
- **Analytical $\mathrm{Cl}(3,0)$ Rotor Local-Frame `dcart` Gradients (`mopac_core::gradients::local_cl3_dcart`)**:
  - Transforms pair density subblocks $(P_{AA}, P_{BB}, P_{AB})$ into the canonical $+z$ diatomic frame using $\mathrm{Cl}(3,0)$ rotors (`versorc-math`), evaluating 2-point radial derivatives and exact analytical transverse gradients via $\mathfrak{so}(3) \cong \mathrm{Cl}_2(3,0)$ commutators (`7.89e-7 kcal/(mol·Å)` max error vs 6-point numerical reference).
- **Automatic Two-Regime SCF Solver (`faer` EVD + $O(N)$ `SP2 BCSR`)**:
  - Added `ScfOptions::sp2_crossover_orbs` (default `1500`; automatically raised to `>= 2000` when `d`-orbital atoms such as sulfur are present) and `ScfOptions::sp2_block_tol` (default `1e-8`), dispatching large gapped systems under `--features versor` to 64-byte aligned block-sparse Niklasson SP2 (`versorc_math::sp2::sp2_purify_bcsr_into`).
  - Added persistent `ScfWorkspace::sp2_latched_off` small-gap circuit breaker preserved across `reset_for_new_geometry` MD steps and cleared on full `reset()`.
- **Synchronized Trajectory & MolViewSpec Exports (`mopac_core::export::trajectory`, `mvs`)**:
  - Added CHARMM v24 binary `DcdWriter`, 5-column `ExtendedXyzWriter` (`Element X Y Z Q_mulliken` for OVITO), and `export_mvs_trajectory_scene` generating MolViewSpec v1.8 JSON scenes.

### Corrected
- Implemented native PM7 hydrogen bonding (`pm7.rs`) and coordination-dependent Grimme `D3-zero` and `D3-BJ` (`d3.rs`, `d3_data.rs`, `d3_c6.bin`, `dispersion.rs`). `PM6-D3H4` now uses true `D3-zero` with H4 and H-H repulsion (`S66` + `S66x8` + `L7` 601-complex parity `MAX |Δ| <= 1.63e-5 kcal/mol` vs OpenMOPAC).
- Fixed analytical derivatives for `compute_c_triple_bond_c_correction` and `compute_nsp2_correction`, fixed Slang `lf` 64-bit literals in `coulomb.slang` and `core_repulsion.slang` (exact Vulkan vs CUDA `449.62973335` water core-repulsion parity), resolved `Mutex`+GIL deadlock paths and `FAER_EVD_SCRATCH` re-borrow panic, and added `manylinux: "2_28"` wheel builds.
- Updated cold-start screening and DIIS for large clusters (`L7 phe.xyz` convergence) and re-measured Oxytocin BOMD with true `D3Zero + N sp2` and `versorc-math 0.2.2` (`50.91 ms/step` steady profile; `59.76 ms/step` median full `1.0 ps` / `121.40 s` wall; `NVE` vacuum drift `0.0732 meV/atom`; `NVE` `ALPB` drift `0.3868 meV/atom`).

### Changed
- **Regularized $\mathcal{Cl}(4,1)$ COSMO Cavity & Gradients (`solvation/cavity.rs`, `solvation/cosmo.rs`)**:
  - Added $\mathcal{Cl}(4,1)$ conformal sphere intersections (`CgaSphere64`, `CgaPoint64` under `--features versor`) and finite-area Gaussian softening $\sigma_{fk,fl}^2 = (a_{fk}+a_{fl})/(2 f_{\text{diagr}}^2)$ with exact analytical derivatives.
- **Workspace Version Alignment to `0.2.1` (from tag `v0.2.0`) & MSRV `1.88`**: Updated `Cargo.toml`, crate manifests (eliminating workspace/homepage manifest warnings), `versorc-math` requirement to `0.2.2`, `CITATION.cff`, packaging scripts, `README.md`, and `RELEASE_DRAFT.md`.

## [0.2.0] - 2026-11-18

### Added
- **Pure-Rust $O(N^3)$ Tridiagonal Eigensolver (`mopac_core::scf::eigensolver`)**:
  - Implemented zero-allocation Householder tridiagonalization (`tred2`) followed by implicitly shifted QL (`tql2`) for symmetric matrices of dimension $N > 12$, retaining cyclic Jacobi fallback for $N \le 12$ and non-convergence safety.
- **Parallel Two-Center NDDO Fock & Gradient Engines (`mopac_core::integrals::multipoles`, `gradients::nuclear_gradients`)**:
  - Parallelized `precompute_diatomic_pairs` with Rayon for `natoms >= 16`.
  - Unified RHF and UHF two-center NDDO Fock builders (`assemble_nddo_two_center_fock`, `assemble_nddo_two_center_fock_spin`) into a shared `FockTarget` kernel with a geometry-cached zero-allocation `NddoFockParallelPlan` (`ScfWorkspace` / `UhfWorkspace`) and work-weighted integral thresholds ($W = \sum |w_{AB}|$) covering `s`, `sp`, and `d`-orbital regimes.
  - Added preallocated per-worker `DiatomicGradScratch` and Rayon parallel analytical pair gradients (`num_pairs >= 16`) for both RHF and UHF.
- **Persistent Python `QuantumSession`, Charged Optimization & Open-Shell Property Support (`mopac_py`, `mopac_core::opt::lbfgs`)**:
  - Exposed `QuantumSession` caching converged RHF/UHF state across `.calculate()`, `.esp_charges()`, `.bond_orders()`, `.generate_density_cube()`, `.generate_orbital_cube()`, `.generate_cubes_bundle()`, and `.meci()` without re-running SCF.
  - Added `pub charge: i32` to `OptimizationOptions` (wired through `optimize_geometry_lbfgs`, `mopac_cli`, and `mopac_py::optimize`) enabling closed-shell charged ion geometry optimizations (`NH4+`, `OH-`).
  - Added automatic open-shell UHF support in `bond_orders`, `generate_density_cube`, `generate_orbital_cube`, `generate_cubes_bundle`, and `MopacCalculator.export_molstar_bundle`.
  - Added `compute_gradients` (`default: true`) and optional `charge`, `uhf`, and `multiplicity` arguments to `MopacCalculator.calculate()` and `MopacCalculator.optimize()`, plus optional `charge` on `MopacCalculator.export_molstar_bundle()`.
  - Added optional `charge = 0` and `cosmo_eps = None` arguments to `bond_orders`, `generate_orbital_cube`, `generate_density_cube`, and `generate_cubes_bundle`.
  - Added `OnceLock` singleton caching for `GpuCubeEvaluator` (`get_cached_gpu_cube_eval()`).
- **SOSCF Full Hamiltonian Options & Warm-Start Infrastructure**:
  - Added `run_rhf_soscf_with_options`, `ScfWorkspace::reset_for_new_geometry(keep_density)`, and `UhfOptions::reuse_density` with SCF warm-start support in L-BFGS geometry optimization and tightened (`1e-9 / 1e-8`) parallel Rayon `map_init` vibrational Hessian workers.
- **Verification Coverage**:
  - Added parity tests for `tred2`/`tql2` up to `150x150`, single-thread vs parallel RHF/UHF nuclear gradients (`< 1e-12` eV/A), SOSCF with NDDO + charge + COSMO, L-BFGS warm-start + charged `NH4+` optimization + workspace geometry resets, parallel vs serial `NddoFockParallelPlan` Fock assembly (`< 1e-13` eV), large-work `d`-orbital zero-allocation plan gate, parallel `CosmoState::initialize` parity (`< 1e-13`), >64-atom GPU density cluster parity, `QuantumSession`, `compute_gradients=False`, charged `esp_charges`, and open-shell Python properties/cubes.

### Changed
- **Workspace Version Bump to `0.2.0`**: Updated Cargo manifests (`Cargo.toml`, crate manifests), `CITATION.cff`, Debian packaging script, and AUR packaging metadata.
- **Compact & Parallel COSMO Coupling Matrix (`mopac_core::solvation::cosmo`)**:
  - Compacted `CosmoState.b_matrix` from `(norbs^2 x nseg)` to intra-atom orbital blocks (`total_intra_pairs x nseg`) indexed by `atom_pair_offsets`, reducing COSMO memory and inner-SCF Fock complexity from quadratic to linear in atom count (`42.87x` faster Fock step, `29.11x` less `b_matrix` memory).
  - Parallelized `CosmoState::initialize` boundary matrix $A$ rows and atom-outer compact $B$-matrix bands via Rayon (`1.71x` faster initialization on `C14H30` with bit-identical screening energy).
- **Eliminated Duplicate Post-Optimization & Export SCF Passes (`mopac_py`, `mopac_core::reactions::saddle`)**:
  - Added `run_saddle_with_state` and updated `optimize`, `transition_state`, `saddle`, and `MopacCalculator.export_molstar_bundle` to reuse converged SCF wavefunctions directly.
- **Parallel Gaussian Cube Serialization (`mopac_core::export::cube`, `mopac_gpu::cube`)**:
  - Replaced per-voxel heap `String` formatting with shared Rayon slice-parallel `format_cube_voxels_into` writer preserving 6-values-per-line ASCII formatting.
- **English Audit Documentation**:
  - Translated `explanations/06` and `07` into technical English and added `explanations/08_V020_ARCHITECTURAL_REMEDIATION_AND_PERFORMANCE_ENGINE.md`.

### Fixed
- **GPU Density Grid Shader Truncation (`crates/mopac_gpu/shaders/density_grid.comp`)**:
  - Replaced fixed 64-atom cutoff buffer with tiled batch processing and cross-batch symmetric accumulation so dense clusters with >64 active atoms within 12 Bohr evaluate without truncation.
- **CLI GPU NDDO Flag Handling (`crates/mopac_cli/src/main.rs`)**:
  - Stopped silently disabling NDDO under `--gpu` and ensured GPU Coulomb `gamma` runs only in non-NDDO mode with accurate backend reporting.
- **Python Charged Systems & Guards (`mopac_py`)**:
  - Guarded GPU Coulomb setup in RHF with `if use_gpu && !use_nddo`, fixed closed-shell charged RHF Mulliken occupation counts, and fixed `esp_charges` forwarding of `net_charge` into SCF execution.

## [0.1.5] - 2026-10-31

### Added
- **Universal HPC GPU Memory Architecture (`mopac_gpu::context`, `coulomb_fp32`)**:
  - Introduced `GpuMemoryArchitecture` and `GpuMemoryInfo` for hardware introspection across discrete VRAM (HBM/dedicated VRAM), unified memory (UMA / APU / SoC), and PCIe Resizable BAR (ReBAR).
  - Implemented dynamic memory tier scoring (`find_optimal_device_memory_type`, `find_optimal_staging_memory_type`) with cached lookup.
  - Implemented zero-copy direct host mapping for UMA and ReBAR architectures, bypassing PCIe DMA staging overhead.
  - Generalized batch manager to `GpuBatchDeviceMemoryManager` while retaining full backward compatibility aliases for dedicated VRAM callers.
- **PM6 Molecular-Mechanics Additive Corrections (`nsp2`)**:
  - Implemented canonical OpenMOPAC `nsp2_correction` and `nsp2_atom_correction` (`set_up_dentate.F90`, `compfg.F90`) for trigonal planar $sp^2$ nitrogen centers with $<2$ hydrogen substituents.
  - Resolves systematic $+0.500\text{ kcal/mol}$ discrepancy on nitro/nitrate compounds ($\text{CH}_3\text{NO}_2$, $\text{CH}_3\text{NO}_3$, $\text{C}_2\text{H}_5\text{NO}_3$, $\text{FNO}_3$) and $+0.980\text{ kcal/mol}$ on $\text{N}_2\text{O}_5$, reaching $<0.001\text{ kcal/mol}$ parity with OpenMOPAC v23.2.5.
- **CLI Dispersion Model Flag Mapping (`--disp`)**:
  - Added robust case-insensitive parsing for CLI `--disp` flags (`none`, `off`, `d3`, `d3bj`, `d3-bj`, `pm6-dh+`, `pm7`).
  - Aligned CLI dispersion behavior with `mopac_py` Python API semantics while preserving exact default PM7 oracle agreement.
- **SCF Convergence Escalation and Root Invariance (`run_rhf_scf_shift_safe`)**:
  - Implemented `run_rhf_scf_shift_safe` in `mopac_core::scf::scf_loop` preventing Saunders-Hillier level shifts from converging onto higher-energy stationary points of the SCF map.
  - Added density change convergence tracking (`density_change` field in `ScfResult`).
- **Python Bindings Versioning & Provenance Stamping**:
  - Exposed runtime `__version__` attribute in `mopac_py` module reflecting workspace package version.
  - Added centralized benchmark provenance tracking (`provenance.py`) recording workspace version, wheel version, oracle binary, and execution timestamp across benchmark scripts.
- **Differential Parity Test Gates**:
  - Added CLI test suites `additive_corrections.rs` and `dispersion_flag_parity.rs` verifying bitwise and numerical agreement with canonical OpenMOPAC.
  - Added SCF escalation test `convergence_escalation.rs` and UHF spin multiplicity validation `multiplicity_handling.rs`.

## [0.1.4] - 2026-10-17

### Added
- **Exact OpenMOPAC Fortran 90 Parity Verification Suite**:
  - Implemented dual-test methodology (Performance Throughput Benchmark + Mathematical & Algorithmic Parity Test) across all core physical modules.
  - Verified bit-exact and sub-millielectronvolt parity against OpenMOPAC v23.2.5 reference binaries.
- **Canonical Solrot Solid-State Engine (`solrot.rs`)**:
  - Direct space Born-von Kármán periodic boundary condition solver mirroring OpenMOPAC `solrot.F90` and `moldat.F90:1125-1150`.
  - Reciprocal fractional lattice projection determining exact cell bounds ($L_1 = 13$ for polyacetylene).
  - $C^1$-continuous quadratic Madelung truncation function `trunk(r, clower, cutofp)`.
  - Pairwise Coulomb lattice summation $W_J$ across 27 unit cells and decoupled nearest-image exchange $W_K$.
  - Exact trans-polyacetylene nuclear repulsion parity: $E_{\text{nuc}} = 2142.99190\text{ eV}$ verbatim matching OpenMOPAC to 5 decimal places.
- **Klamt COSMO Cavity Construction Engine (`cavity.rs`, `cosmo.rs`)**:
  - Canonical 107-element Van der Waals radii table from `cosini.F90`.
  - Analytical cap intersection area and distance derivative function `ansude` (`cosmo.F90:125-189`).
  - Local frame atomic coordinate transformations $T_M$ (`cosmo.F90:326-376`).
  - Klamt 2-pass iterative clustering with complete re-entrant crevice closure `surclo` (`cosmo.F90:1440-1690`).
  - Water segment count ($NPS = 49$, $O=33, H_1=8, H_2=8$) and area ($42.316\text{ \AA}^2$) matching OpenMOPAC verbatim.

- **Vulkan GPU & Subcrates Parity Propagation (`mopac_gpu`, `mopac_cli`, `mopac_py`)**:
  - **Vulkan Transition-Metal `pocord` Screening (`coulomb.rs`, `coulomb_fp32.rs`)**: Propagated canonical `get_pocord(Z)` core radius override ($\rho_A = a_0 \cdot \text{pocord}_A$) to FP64 and FP32 GPU Coulomb pipelines, achieving $< 10^{-12}\text{ eV}$ parity on transition metals at **755,461 pair-evals/s**.
  - **Vulkan Double-Precision Core Repulsion Pipeline (`core_repulsion.rs`, `core_repulsion.comp`)**: Modernized and compiled `core_repulsion.spv` with range-reduced Horner polynomial exponentiation (`d_exp`, accuracy $< 10^{-14}$), Voityuk diatomic parameters, and Lennard-Jones $R^{-12}$ repulsion via `GpuCoreRepulsionCalculator` (**145,627 pair-evals/s**, $< 10^{-10}\text{ eV}$ parity).
  - **9-Orbital $SPD$ Spherical Harmonics in GPU Volumetric Cubes (`cube.rs`, `orbital_grid.comp`, `density_grid.comp`)**: Extended `AtomDataGpu` and Vulkan grid shaders with $z_d$, $\text{norm}_d$, principal quantum numbers $n \in \{1..6\}$, and all 5 normalized $d$-orbitals ($d_{z^2}, d_{xz}, d_{yz}, d_{x^2-y^2}, d_{xy}$), achieving **1.28 MVox/s** with max voxel difference $2.56 \times 10^{-7}$ against CPU on $\text{H}_2\text{S}$ PM7.
  - **Solid-State `solrot` Routing in CLI & Python (`mopac_cli`, `mopac_py`)**: Added `--solrot` CLI flag and Python `pbc_solrot(...)` / `pbc(..., engine="solrot")` bindings (1.03 ms unit cell convergence).
  - **Python Vulkan GPU Diagnostics & Coulomb API (`mopac_py`)**: Exposed `is_gpu_available()`, `gpu_device_info()`, and `compute_coulomb_matrix_gpu(...)` with bit-exact ($< 10^{-12}\text{ eV}$) analytical parity.

### Changed
- **Core-Core Repulsion PM6/PM7 & Coordinate Preprocessing (`core_repulsion.rs`)**:
  - Canonical port of OpenMOPAC `pocord`, `ccrep.F90`, `mndod.F90`, and `compfg.F90`.
  - Water PM6 nuclear repulsion residual vs OpenMOPAC reduced to $< 5 \times 10^{-7}\text{ eV}$ ($< 10^{-5}\text{ kcal/mol}$).
- **PM7 $d$-Orbital Valence Gating (`d_orbitals.rs`, `multipoles.rs`)**:
  - Ported OpenMOPAC `iod(Z)` parameter logic (`parameters_C.F90:142-148`) and conditional gating (`mndod.F90:1271, 1309`).
  - Ensured main-group hypervalent elements (P, S, Cl, As, Se, Br, etc.) with empty ground-state valence $d$-orbitals bypass transition metal Coulomb corrections.
  - Eliminated the $2.40\text{ kcal/mol}$ over-repulsion anomaly on $\text{H}_2\text{S}$, achieving exact $0.0000\text{ kcal/mol}$ parity.
- **MOZYME $\mathcal{O}(N)$ Localized Orbital Engine (`solver.rs`, `lewis.rs`, `hybrid.rs`)**:
  - Calibrated multiple-bond threshold ($0.89$) in `lewis.rs`, ensuring peptide $C-N$ bonds are correctly classified as single bonds with lone-pair retention on amide nitrogens.
  - Replaced ad-hoc Jacobi similarity rotation in `lowdin_orthogonalize` with the proven `diagonalize_symmetric` eigensolver, eliminating 20 spurious virtual orbitals.
  - Ac-Ala-NMe total energy matched OpenMOPAC to $1 \times 10^{-5}\text{ eV}$ ($-1840.80951\text{ eV}$ vs $-1840.8095\text{ eV}$) and nuclear repulsion to $< 10^{-5}\text{ eV}$ ($7421.71619\text{ eV}$ vs $7421.7162\text{ eV}$).
  - Confirmed asymptotic linear scaling $\mathcal{O}(N)$ with constant marginal pair growth ($\Delta P \approx 160\text{ pairs/carbon}$) under $9.0\text{ \AA}$ cutoff.
- **Diatomic Cartesian Gradients $\mathcal{O}(N^2)$**:
  - Replaced $6N$ full-molecule finite difference evaluations ($\mathcal{O}(N^3)$) with exact pairwise diatomic energy decomposition ($\mathcal{O}(N^2)$) in `gradients/nuclear_gradients.rs`, mirroring OpenMOPAC `dcart.F90` / `dhc.F90`.
  - Exact translational invariance ($\sum_A \vec{g}_A \equiv 0$) guaranteed analytically by construction; gradient evaluation accelerated by >95%.

### Fixed
- **SCF Iterative Fock Construction Precedence (`scf_loop.rs`)**:
  - Fixed order of precedence in `run_rhf_scf_with_options` so `options.use_nddo` strictly takes priority over precomputed isotropic monopole `ws.gamma`, ensuring identical NDDO convergence across CPU and GPU runs.
- **Sanitization of Local Paths**:
  - Audited all repository files, test fixtures, documentation, and metadata to eliminate absolute machine and user paths.
  - Configured compiler path remapping flags (`--remap-path-prefix`) in CI/CD pipeline.
- **Tightened Integration Tolerances**:
  - Replaced legacy loose assertions ($25-50\text{ kcal/mol}$) with strict physical thresholds ($< 0.05-0.25\text{ kcal/mol}$).
- **Eradication of Mock Data & Heuristic Shortcuts**:
  - Pruned all placeholder arrays, synthetic constants, and ad-hoc fallback branches across MNDO, AM1, PM3, RM1, PM6, and PM7.
  - Transcribed canonical PM6 parameter tables (83 elements), AM1-BCC parameter tables, and canonical atomization energies directly from reference data.

## [0.1.3] - 2026-10-01

### Added
- **NIST CCCBDB SRD 101 Experimental Validation**:
  - Full thermochemistry and geometry verification suite evaluating 707 gas-phase molecules against laboratory measurements.
  - Bit-exact CPU vs GPU Vulkan Float64 parity ($0.00\text{ kcal/mol}$ residual across all supported Hamiltonians).
  - OpenMOPAC v23.2.5 reference oracle benchmark with sub-millihartree ($P_{50} < 0.001\text{ kcal/mol}$) parity.

### Changed
- **Repository Tree Sanitization**:
  - Pruned transient 3D Gaussian cube grids, test charges, and audit files from the Git index, reducing repository footprint by ~38% (from 6.34 MB to 3.96 MB).
  - Hardened `.gitignore` to prevent tracking of volumetric grids and local cache artifacts.

### Fixed
- **CI/CD & GitHub Actions Stability**:
  - Resolved schema validation failure in `release.yml` by isolating secrets context from `if:` conditionals.
  - Enforced 100% `cargo fmt` adherence and fixed Clippy linter warnings (`field_reassign_with_default`, `if_same_then_else`).
  - Added `skip-existing: true` in `release-pypi.yml` for idempotent distribution uploads.

## [0.1.2] - 2026-09-28

### Added
- **Systematic Macromolecular Interoperability Suite**:
  - `export_molstar_pdb`: Affine mapping of continuous partial charges $q \in [-q_{\max}, +q_{\max}]$ into crystallographic B-factor domain $[10.0, 90.0]$, ensuring high-contrast Diverging Blue-White-Red coloring in Mol* Uncertainty theme without atomic radius collapse.
  - `export_mmcif_with_charges`: Native PDBx/mmCIF generation with `_atom_site.partial_charge` and `_atom_site.B_iso_or_equiv` for native Mol* partial charge color theme.
  - `export_mvs_session`: Automated MolViewSpec (MVS v1.0) JSON scene generation for 1-click loading with covalent skeleton (Ball & Stick) and translucent Gaussian Surface (`opacity: 0.35`).
  - `MopacCalculator.export_molstar_bundle`: Single unified SCF pass generating PDB, mmCIF, MVS session, and volumetric Gaussian Cubes (HOMO, LUMO, Density).
- **Volumetric Gaussian Cube Performance & Compliance**:
  - Strict Gaussian format compliance with exactly 6 values per line in scientific notation and explicit newline delimiter at the end of each $Z$-ray.
  - Physical Slater-Type Orbital (STO) spatial cutoff ($r = 12.0\text{ Bohr} = 6.35\text{ \AA}$) combined with Rayon multithreading, delivering a $20\times - 50\times$ speedup on 3D grid evaluations.
  - `generate_cubes_bundle`: Shared SCF pass for multiple orbital and density cube generations, eliminating duplicate quantum calculations.
- **Quantum Solver & Method Enhancements**:
  - Warm restart SCF with density matrix reuse (`reuse_density: true`).
  - Second-Order Self-Consistent Field (SOSCF) orbital rotation solver for heavily conjugated aromatic systems.
  - Selective DIIS subspace pruning and Saunders-Hillier dynamic damping.
  - Analytical COSMO implicit solvation gradients.
- **Ecosystem Interoperability**:
  - Bidirectional bridges with RDKit (`from_rdkit`) and ASE (`from_ase`, `MopacASECalculator`).
  - Multi-model animated trajectories (`export_trajectory_xyz`) and MDL Molfile / SDF V2000 serializer with Mayer bond orders.
- **Automated CI & Packaging**:
  - Multi-platform wheel builds for Linux (x86_64), Windows (x64), and macOS (aarch64 & x86_64) with PyPI Trusted Publishing (OIDC).
  - Graceful degradation for Vulkan GPU compute tests in headless environments without physical Float64 hardware.

### Fixed
- Fixed surface puncture and polygonal tearing artifacts in Mol* when visualizing molecules with negative partial charges.
- Fixed 3D grid desynchronization in external volumetric parsers by standardizing $Z$-ray line breaks.
- Fixed Clippy linter warnings across workspace targets and enforced 100% `cargo fmt` compliance.

## [0.1.1] - 2026-09-25

### Added
- First public release of `mopac-py` on PyPI.
- Core semi-empirical quantum chemistry engines: MNDO, AM1, PM3, RM1, PM6, PM7.
- COSMO dielectric implicit solvation model.
- Grimme D3-BJ empirical dispersion and H4 hydrogen bonding corrections.
- Quasi-Newton L-BFGS Cartesian geometry optimization.
- Vulkan GPU compute shader backend for two-center two-electron Coulomb repulsion matrices.
