# mopac-py

Fast, self-contained semi-empirical quantum chemistry and Born-Oppenheimer MD for Python (`MNDO`, `AM1`, `PM3`, `RM1`, `PM6`, `PM6-D3H4`, `PM7`), powered by pure Rust (`PyO3` `abi3-py38`, **zero required runtime dependencies**).

- **Works out of the box:** `pip install mopac-py` — no `slangc`, `nvcc`, or CUDA Toolkit required.
- **Full typing & ergonomics:** PEP 561 stubs (`py.typed` + `_core.pyi`), chainable `Molecule` API, HTML result cards in Jupyter/Colab, flushed `verbose=True` logs, and real `Ctrl+C` / Stop interruption.
- **Hybrid execution:** Full NDDO SCF, optimizations, frequencies, `MOZYME`, `BOMD`, and batch runs execute on multi-threaded CPU SIMD (`AVX2`/`FMA`/`NEON` + Rayon). Precompiled `Slang AOT` GPU kernels (`CUDA` / `Vulkan`, automatic CPU fallback) accelerate monopole Coulomb (`use_nddo=False`) and `.cube` volumetric grids.
- **Source & Rust crates:** [GitHub repository](https://github.com/zephsystems/mopac_rs) | [crates.io (`mopac_core`)](https://crates.io/crates/mopac_core) | Apache-2.0 License

## Installation

```bash
pip install mopac-py

# Optional ecosystem integrations (all lazy-imported; install only what you need):
pip install "mopac-py[rdkit]"   # SMILES / RDKit 3D embedding & coordinate injection
pip install "mopac-py[bio]"     # Biopython Structure / Model / Chain bridge
pip install "mopac-py[ml]"      # NumPy + Pandas DataFrame output
pip install "mopac-py[viz]"     # Matplotlib plots + Rich tree catalog
pip install "mopac-py[all]"     # All optional extras above
```

Additional lazy-imported optional packages: `polars`, `torch`, `torch_geometric`, `ase`, and `py3Dmol`.

## Quick Start in 10 Seconds

```python
import mopac_py

# Inspect active CPU SIMD / GPU backend and every exported method interactively
mopac_py.system_info(print_report=True)
mopac_py.catalog()

# Chainable optimization -> solvation -> frequencies (state & theory inherited automatically)
mol = mopac_py.Molecule(
    [8, 1, 1],
    [[0.0, 0.0, 0.0], [1.02, 0.0, 0.0], [-0.28, 0.96, 0.0]],
    title="water",
)
opt = mol.optimize(method="PM6", dispersion="PM6-D3H4", tight=True)
sp_aq = mol.single_point(cosmo_eps=78.4)
vib = mol.frequencies()

print(opt.converged, round(opt.final_grad_rms_kcal_mol_angstrom, 4), len(vib.vibrational_frequencies_cm1))
```

## Task-Oriented Recipes

### 1. Drug Discovery / RDKit Screening (`from_smiles` -> `optimize_batch` -> `to_sdf`)

```python
import mopac_py

mol = mopac_py.Molecule.from_smiles("CC(=O)Oc1ccccc1C(=O)O")
mol.optimize(method="PM6", dispersion="PM6-D3H4", tight=True)
rdkit_opt = mol.to_rdkit()  # updated coordinates + 'mopac_charge' atom property
```

Parallel molecule batch (`Rayon` across molecules, 1 thread/molecule):

```python
import mopac_py

mols = [
    mopac_py.Molecule([8, 1, 1], [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]], title="h2o"),
    mopac_py.Molecule([6, 1, 1, 1, 1], [[0.0, 0.0, 0.0], [0.63, 0.63, 0.63], [0.63, -0.63, -0.63], [-0.63, 0.63, -0.63], [-0.63, -0.63, 0.63]], title="ch4"),
]
opts = mopac_py.optimize_batch(mols, method="PM6", max_cycles=30, n_workers=2, inplace=True)
sdf = mopac_py.to_sdf(mols)
print([round(o.final_energy_ev, 4) for o in opts], sdf.count("$$$$"))
# Optional return_type: "pandas", "polars", "torch", "pyg", or "sdf"
```

### 2. Cached `QuantumSession`: Charges, Bond Orders & UV-Vis (1 SCF)

```python
import mopac_py

z = [6, 8, 1, 1]
coords = [[0.0, 0.0, 0.0], [1.205, 0.0, 0.0], [-0.58, 0.94, 0.0], [-0.58, -0.94, 0.0]]
sess = mopac_py.QuantumSession(z, coords, method="PM6")
esp = sess.esp_charges()
bo = sess.bond_orders()
bcc = mopac_py.am1_bcc(z, coords, method="AM1")
uv = mopac_py.uv_vis_spectrum(z, coords, method="PM6", active_orbitals=2)

print(round(esp.dipole_magnitude_debye, 3), round(bo.bond_orders[0][1], 3), round(bcc.total_charge, 4), round(uv.lambda_max_nm, 1))
```

### 3. 3D Volumetric `.cube` Orbitals & Mol* Visualization

```python
import mopac_py

z = [8, 1, 1]
coords = [[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]]
sess = mopac_py.QuantumSession(z, coords, method="PM7")
bundle = sess.generate_cubes_bundle(orbitals=["HOMO", "LUMO"], resolution_angstrom=0.4)
pdb = mopac_py.export_molstar_pdb(z, coords, sess.esp_charges().charges)

print(sorted(bundle.keys()), pdb.splitlines()[0])
# Inside Jupyter/Colab with py3Dmol installed:
# mopac_py.Molecule(z, coords).view_3d(cube_data=bundle["HOMO"], show_charges=True)
```

### 4. Proteins, `MOZYME`, QM/MM Cut & Born-Oppenheimer MD

```python
import mopac_py

z = [8, 1, 1]
coords = [[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]]
diag = mopac_py.validate_protein_structure(z, coords, charge=0, emit_warning=False)
moz = mopac_py.mozyme(z, coords, method="PM6", charge=0)
md = mopac_py.bomd(z, coords, method="PM6", dispersion="D3H4", alpb=True, steps=6, dt_fs=0.5, ensemble="nvt_csvr", seed=42)

print(diag["even_electrons"], moz.converged, len(md.frames))
# Fetch & run on real PDBs (explicit hydrogens required for QM):
# prot = mopac_py.fetch_pdb("1L2Y", charge=1)
# qm_core = prot.select_qm_region(center=0, radius_angstrom=5.0, mm_charges=mm_q, charge=0)
```

### 5. GPU Monopole Coulomb & Hardware Probe

```python
import mopac_py

info = mopac_py.system_info()
gamma = mopac_py.compute_coulomb_matrix_gpu(
    [8, 1, 1],
    [[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]],
    method="AM1",
    fp32=True,
    allow_cpu_fallback=True,
)
print(info["gpu_available"], len(gamma), round(gamma[0][0], 3))
```

## Complete Public API Reference

Every native PyO3 function, native result/session class, and Python helper exported at the top level of `mopac_py` is listed below.

### High-Level Python Classes & Modules
- **State & Submodules:** `Molecule` (alias `System`), `io`, `batch`, `diagnostics`, `ml`, `viz`, `_core`
- **I/O Bridges:** `from_smiles`, `from_rdkit`, `to_rdkit`, `from_pdb`, `fetch_pdb`, `from_biopython`, `from_xyz`, `from_ase`, `to_sdf`, `to_xyz`
- **Batch & ML:** `calculate_batch`, `optimize_batch`, `MopacPotential`, `MopacEnergyFunction`, `MopacASECalculator`
- **Diagnostics & Visualization:** `system_info`, `catalog`, `validate_protein_structure`, `plot`, `plot_3d`, `view_3d`

### Native Rust / PyO3 Functions (`38`)

| Domain | Functions | Backend |
| :--- | :--- | :--- |
| **Energy, Opt & Dynamics** | `calculate`, `optimize`, `calculate_batch`, `optimize_batch`, `transition_state`, `frequencies`, `irc`, `drc`, `saddle`, `bomd`, `mozyme` | CPU SIMD (`calculate` monopole uses GPU if `use_nddo=False, use_gpu=True`; batch uses Rayon across molecules) |
| **Charges, Spectra & PBC** | `am1_bcc`, `esp_charges`, `bond_orders`, `polarizability`, `meci`, `uv_vis_spectrum`, `pbc`, `pbc_solrot` | CPU SIMD |
| **GPU Coulomb & Cubes** | `compute_coulomb_matrix_gpu`, `generate_orbital_cube`, `generate_density_cube`, `generate_cubes_bundle` | **CUDA / Vulkan** + CPU fallback |
| **Structure Loaders** | `load_pdb`, `load_xyz`, `load_structure` | CPU |
| **Exporters** | `export_sdf`, `export_trajectory_xyz`, `export_molstar_pdb`, `export_mmcif_with_charges`, `export_mvs_session`, `export_mvs_trajectory_scene` | CPU |
| **Hardware & Threads** | `cpu_info`, `is_gpu_available`, `gpu_device_info`, `has_versor_backend`, `set_num_threads`, `get_num_threads` | System probe / Rayon |

### Native Rust / PyO3 Classes (`27`)

| Category | Classes |
| :--- | :--- |
| **Sessions & Wrappers** | `QuantumSession`, `MopacCalculator`, `StructurePy` |
| **Single-Point & Opt** | `CalculationResult`, `OptimizationPyResult`, `TransitionStatePyResult` |
| **Vibrations & Thermo** | `VibrationalResultPy`, `NormalModePy`, `ThermodynamicsPy` |
| **Reaction Paths & MD** | `IrcPyResult`, `IrcPointPy`, `DrcPyResult`, `DrcFramePy`, `SaddlePyResult`, `SaddlePointPy`, `BomdPyResult`, `BomdFramePy` |
| **Charges, Bonding & MOZYME** | `Am1BccPyResult`, `EspResultPy`, `BondOrderPyResult`, `PolarizabilityPyResult`, `MozymePyResult`, `MozymeLmoPy` |
| **Excited States & PBC** | `MeciPyResult`, `CiStatePy`, `UvVisSpectrumPy`, `PbcResultPy` |

## Practical Conventions & Pitfalls

- **Explicit gradient units:** `OptimizationPyResult` and `TransitionStatePyResult` expose both `*_kcal_mol_angstrom` and `*_ev_angstrom` (unsuffixed `final_grad_rms` / `final_grad_max` alias `kcal/(mol*A)`). `CalculationResult` exposes both `gradients_ev_angstrom` and `gradients_kcal_mol_angstrom`.
- **`use_gpu=True` scope:** Full NDDO SCF (`use_nddo=True`), `optimize`, `frequencies`, `bomd`, `mozyme`, and batch workflows run on CPU SIMD and emit an explicit `UserWarning` when `use_gpu=True` is combined with `use_nddo=True`.
- **`MopacPotential` (PyTorch):** Instantiate with model options first, then call with tensors: `pot = MopacPotential(method="PM6", dispersion="D3-BJ"); energy = pot(z_tensor, coords_tensor)`.
- **Pre-frequency optimization:** Run `mol.optimize(tight=True)` (`grad_rms_tol=0.05 kcal/(mol*A)`) before `mol.frequencies()`; otherwise a `UserWarning` is emitted when `final_grad_rms > 0.2`.
- **Proteins & hydrogens:** Keep/add explicit protons before QM MD or `MOZYME` (use `pdbfixer` or `obabel -p 7.0` on heavy-atom-only crystal PDBs). Closed-shell RHF / `MOZYME` require an even valence electron count.
- **Dispersion aliases:** `method="PM6-D3H4"` (or `dispersion="D3H4"` / `"D3-ZERO"`) enables coordination-dependent Grimme `D3-zero` with `H4` and `H-H`. `method="PM7"` activates native `PM7` H-bonding and dispersion automatically.
