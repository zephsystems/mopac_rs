# MOPAC_RS v0.2.1 — Release Overview

**Fast, reproducible semi-empirical quantum chemistry and Born-Oppenheimer MD in Rust & Python.**  
Built on `versorc-math 0.2.2` (`crates.io`) with true coordination-dependent Grimme `D3-zero` / `D3-BJ`, native `PM7` hydrogen bonding, `ALPB` implicit solvation, `Cl3Rotor` analytical gradients, automatic sparse `O(N)` `SP2 BCSR` diagonalization, and universal `Slang AOT` GPU kernels (`CUDA` PTX/NVRTC + `Vulkan` SPIR-V, automatic CPU fallback).

---

## At a Glance — 4 Data-Backed Takeaways

| Question | Plain Answer | Supporting Measurement (`2026-12-21`) |
| :--- | :--- | :--- |
| **1. Is it fast enough for real quantum MD?** | **Yes.** 1.0 ps of Oxytocin (136 atoms) runs in ~2 minutes on 8 CPU threads with zero thermal throttling. | **`59.76 ms/step` median** (`121.40 s` wall time, `Tctl: 44.6 -> 45.6 C`, `0` pauses), `1.47x` faster than `xtb v6.8.0` (`87.59 ms/step`). Steady-state profile: **`50.91 ms/step`**. |
| **2. Does it match reference quantum chemistry and keep energy stable?** | **Yes.** Sub-`2e-5` parity on 601 non-covalent complexes and low `NVE` drift across two Hamiltonians. | `S66 + S66x8 + L7` vs. OpenMOPAC `v23.2.5`: **`MAX \|dE\| <= 1.6e-5 kcal/mol`**. `NVE` drift: **`0.0732`** (vac) / **`0.3868`** (`ALPB`) meV/atom (`PM6-D3H4`); **`0.1910 meV/atom`** (`PM7 + ALPB`). |
| **3. Does realistic chemistry emerge without hard-coded rules?** | **Yes.** Changing only the solvent dielectric `epsilon` flips `Asp-His` between gas-phase neutralization, a tight pocket H-bond, and dissolved ions. | `epsilon = 1`: jumps at **`9.0 fs`** (`97.0%` on `O`). `epsilon = 4`: stable salt bridge (**`0.0%`**, `1.774 A`). `epsilon = 78.4`: ions separate (**`4.031 A`**). Sulfur charges fluctuate live (`dQ = 0.32-0.48 e`) in Oxytocin. |
| **4. Does it scale past dense `O(N^3)` limits without breaking?** | **Yes.** Above 1,500 orbitals it switches automatically to sparse `O(N)` `SP2`, and falls back safely to dense `faer` whenever the HOMO-LUMO gap collapses. | At ~4,500 orbitals (`n = 3` replicates): **`14.64x`** (`Ala` alpha-helix), **`35.99x`** (polar `Ser` beta-strand), **`46.10x`** (`Ala` beta-strand) solver speedup; `\|dE\|/atom <= 8e-10 kcal/mol`. On narrow-gap `Ser_alpha_78` (`0.01 eV`) and `1CRN`, fallback preserves `0.000e0-2.49e-11 kcal/mol/atom`. |

*(Also included: zero-boilerplate Python API `mopac_py` with `Molecule`, `fetch_pdb`, `scripts/run_pdb_bomd.py`, PEP 561 typing, and parallel batch workflows — 5 RDKit drug/bio molecules optimize and evaluate in `0.48 s`.)*

---

## Visual Summary

### Quantum MD Speed, Step Breakdown, and Real Proton Jump
<p align="center">
  <img src="https://raw.githubusercontent.com/zephsystems/mopac_rs/v0.2.1/assets/v021_bomd_benchmark_comparison.png" alt="Quantum MD speed, step breakdown, NVE drift, and Asp-His proton jump" width="940">
</p>

- **Left:** Shorter bars mean faster MD; `v0.2.1` completes 1.0 ps of Oxytocin in `121.4 s` at `~45 C`.
- **Center:** Solving electron wavefunctions (SCF) accounts for `70%` of each step; non-covalent corrections (`D3-zero + H4 + H-H + N sp2`) cost `2.48 ms` (`4.9%`), matching legacy `D3-BJ` (`2.51 ms`).
- **Right:** Actual bond-length trace (`PM6-D3H4`, gas phase `epsilon = 1`): `N-H` breaks, `O-H` forms at `t = 9.0 fs`, while classical `GROMACS` stays locked at `~1.03 A`.

### Why Sparse `O(N)` SP2 Matters as Proteins Grow
<p align="center">
  <img src="https://raw.githubusercontent.com/zephsystems/mopac_rs/v0.2.1/assets/v021_sp2_scaling_and_parity.png" alt="Scaling curve from Ala_4 to Ala_180 showing cubic wall vs sparse O(N) SP2" width="920">
</p>

- **Left (linear scale):** Standard dense diagonalization hits a cubic wall (`11.46 s` per solve at `Ala_180`), while sparse `SP2` stays nearly flat (`0.87 s`, `13.13x` single run / `14.64x` triplicate mean).
- **Right (log-log scale):** Exact crossover near `~1,500` orbitals, where `MOPAC_RS` switches automatically when no `d`-orbital atoms are present (threshold rises to `2,000` with `d`-orbitals).

### Watch It Happen (Archived `2026-12-09` Trajectories)
<p align="center">
  <img src="https://raw.githubusercontent.com/zephsystems/mopac_rs/v0.2.1/assets/proton_transfer_mopac_vs_gromacs.gif" alt="Asp-His proton transfer: mopac-rs vs classical GROMACS" width="880">
</p>
<p align="center">
  <em>Gas-phase limit (<code>epsilon = 1</code>, 300 fs). In implicit protein-pocket solvent (<code>ALPB epsilon = 4</code>) the ion pair stays H-bonded without collapsing; in bulk water (<code>epsilon = 78.4</code>) the ions separate.</em>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/zephsystems/mopac_rs/v0.2.1/assets/oxytocin_3_engines_comparison.gif" alt="Oxytocin 1.0 ps synchronized comparison: mopac-rs vs xtb vs GROMACS" width="900">
</p>
<p align="center">
  <em>Synchronized 1.0 ps Oxytocin trajectories (2026-12-09 archive, pre-D3-zero fix). Only quantum MD resolves dynamic sulfur charge polarization across the S1-S6 bridge.</em>
</p>

---

## Try It in 3 Commands

```bash
# 1. Run quantum MD on any protonated PDB (or fetch directly from RCSB)
python3 scripts/run_pdb_bomd.py --pdb-id 1L2Y --charge 1 --optimize --steps 200 --solvation alpb

# 2. Reproduce the v0.2.1 benchmarks and regenerate all charts from measured data
bash scripts/reproduce_v021_benchmarks.sh
python3 scripts/generate_v021_figures.py

# 3. Run the multi-topology SP2 triplicate scaling audit
RAYON_NUM_THREADS=8 RUSTFLAGS="-C target-cpu=native" \
  cargo run --release -p mopac_core --features versor --example sp2_triplicate_audit
```

---

## Technical Deep Dive & Reproducibility Audit (Specialized Review)

<details>
<summary>Expand full triplicate tables, dielectric sweep, analytical gradients, GPU/CPU packaging notes, and known limits</summary>

### A. Multi-Topology Triplicate Scaling Audit (`O(N^3)` EVD vs. Sparse `O(N)` SP2)

All timings report `mean +/- SD` across `n = 3` independent solver evaluations on the converged Fock matrix (`versorc-math 0.2.2`, `RAYON_NUM_THREADS=8`, `RUSTFLAGS="-C target-cpu=native"`, `k10temp Tctl` peak `57.2-59.0 C`, zero throttling). Raw data: [`benchmarks/v021_reproduction/sp2_triplicate_metrics.json`](benchmarks/v021_reproduction/sp2_triplicate_metrics.json).

**Medium regime (~2,256-2,268 orbitals, full SCF parity checked):**

| Polypeptide (explicit H) | Motif / Chemistry | HOMO-LUMO Gap | Block NNZ | `faer` EVD (ms, n=3) | `SP2` `1e-8` (ms, n=3) | Solver Speedup | Full SCF (`faer` -> `SP2`) | `\|dE\|/atom` (kcal/mol) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Ala_alpha_90` (903 at.) | alpha-helix (hydrophobic) | 6.03 eV | 22.6% | 997.4 +/- 7.3 | 438.7 +/- 6.0 | 2.27x | 18.05 -> 10.25 s (1.76x) | 5.83e-10 |
| `Ala_310_90` (903 at.) | 3_10-helix (hydrophobic) | 6.96 eV | 19.9% | 923.7 +/- 11.5 | 314.2 +/- 10.9 | 2.94x | 18.06 -> 7.67 s (2.35x) | 7.97e-10 |
| `Ser_beta_78` (861 at.) | beta-strand (polar `-OH`) | 10.06 eV | 12.2% | 1,001.4 +/- 51.8 | 129.4 +/- 0.5 | 7.74x | 18.78 -> 5.03 s (3.74x) | 4.37e-10 |
| `Ala_beta_90` (903 at.) | beta-strand (hydrophobic) | 8.98 eV | 11.1% | 1,186.8 +/- 161.3 | 118.1 +/- 2.6 | 10.05x | 17.25 -> 4.59 s (3.75x) | 1.31e-10 |
| `Ser_alpha_78` (control) | collapsed gap (unrelaxed) | 0.01 eV | 2.2% | 1,134.2 +/- 92.0 | latched off -> `faer` | 0.96x (SCF) | 102.30 -> 107.08 s (n/c) | 2.49e-11 |

**Large regime (~4,501-4,506 orbitals, solver-only triplicate + converged SP2 SCF):**

| Polypeptide (explicit H) | Motif / Chemistry | HOMO-LUMO Gap | Block NNZ | `faer` EVD (ms, n=3) | `SP2` `1e-8` (ms, n=3) | Solver Speedup | Full SP2 SCF (conv.) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Ala_alpha_180` (1,803 at.) | alpha-helix (hydrophobic) | 5.95 eV | 11.7% | 12,817.6 +/- 442.5 | 875.5 +/- 4.3 | 14.64x | 33.56 s (14 iters) |
| `Ser_beta_155` (1,708 at.) | beta-strand (polar `-OH`) | 10.06 eV | 6.3% | 13,492.7 +/- 451.5 | 374.9 +/- 28.9 | 35.99x | 24.94 s (13 iters) |
| `Ala_beta_180` (1,803 at.) | beta-strand (hydrophobic) | 8.98 eV | 5.6% | 12,777.6 +/- 272.7 | 277.2 +/- 3.9 | 46.10x | 22.83 s (13 iters) |

`SP2` routing and the `d`-orbital guard (`>= 2,000` orbitals) are evaluated **per `MolecularBatch`** (not globally across a multi-molecule batch), with a per-`ScfWorkspace` fallback latch (`sp2_latched_off`) after two consecutive non-converged SP2 iterations.

### B. Emergent Dielectric Response — `Asp-His` (`HIP+ / ASP-`, 54 atoms, 300 fs)

Changing **only** the `ALPB` dielectric constant (`epsilon`) shifts the physical regime without any hard-coded proton-transfer rules (`PM6-D3H4`, `600` steps x `0.5 fs`, `NVT-CSVR 300 K`, same seed):

| Dielectric Environment | `epsilon` | First `N -> O` Transfer | Time Spent on `OD2` | Final `d(N-H)` / `d(O-H)` |
| :--- | :---: | :---: | :---: | :---: |
| Vacuum (gas phase) | 1.0 | `t = 9.0 fs` | 97.0% | `2.267 A` / `0.897 A` |
| Protein-pocket proxy (`ALPB`) | 4.0 | None in 300 fs | 0.0% | `1.072 A` / `1.774 A` |
| Bulk water (`ALPB`) | 78.4 | None in 300 fs | 0.0% | `1.008 A` / `4.031 A` |

### C. Cross-Hamiltonian Conservation, Parity & Analytical Gradient Checks

- **Campaign 1A (`S66` + `S66x8` + `L7`, 601 complexes, `0.9x..2.0x`) vs. OpenMOPAC `v23.2.5`:** `MAX |dE| <= 1.6e-5 kcal/mol` across `PM6`, `PM7`, and `PM6-D3H4` (true `D3-zero`).
- **Oxytocin `PM7 + ALPB` `NVE` (136 at., 100 steps, `dt = 0.5 fs`):** `max_drift = 0.1910 meV/atom`, `d(S-S) = 1.991..2.040 A` (matching `PM6-D3H4` `NVE` drift: `0.0732` vacuum / `0.3868 meV/atom` ALPB).
- **Crambin `1CRN` (642 at., 1,653 orb., 3 S-S bridges, true `D3-zero`):** `d`-orbital threshold keeps `1CRN` on `faer`: `2,422.7 ms/step` steady (vac) / `3,394.8 ms/step` steady (COSMO, matching explicit `faer` `3,309.7 ms/step`), `max dQ(SG) = 0.0213-0.0233 e`, exact parity `|dE|/atom = 0.000e0 kcal/mol`.
- **H-bonded dimer gradients vs. central FD (`h = 1e-4 A`):** `WaterWater` (`PM7` `4.52e-4`, `PM6-D3H4` `5.73e-5`), `PeptidePeptide` (`PM7` `2.92e-4`, `PM6-D3H4` `2.88e-4`), `UracilUracilBP` (`PM6-D3H4` `2.87e-4 kcal/(mol*A)`). On planar `UracilUracilBP` (`PM7` `atom 20 N, z`), `EH_plus` sits near a piecewise cusp (`|check| = 0`); refining the step to `h = 1e-5 A` confirms `|ana - FD| = 4.9e-5 kcal/(mol*A)` (and `1.47e-5` off-plane at `z = +0.05 A`).
- **RDKit multi-molecule batch (`PM6-D3H4`, 8 workers):** Aspirin, Caffeine, Ibuprofen, Acetaminophen, and Glycine optimize and evaluate in `0.48 s` (`5/5` converged, DataFrame `(5, 16)`).

### D. Universal GPU Coverage & Packaging Architecture

- **`mopac_gpu` (`default = ["gpu-universal"]`)** wraps 5 precompiled `.slang` AOT kernels (`coulomb`, `coulomb_fp32`, `core_repulsion`, `orbital_grid`, `density_grid`) as `.spv` (Vulkan), `.ptx` (CUDA), and `.kernel.cu` (NVRTC fallback) — **180,342 bytes (`~176 KiB`)** total embedded assets, with zero `build.rs`, `slangc`, or `nvcc` required at install time. Fixed a concurrent Vulkan `SIGSEGV` via `VK_LIFECYCLE_LOCK` and cached `ash::Entry`.
- **Crate tree:** `mopac_core` (`default = []`, `735.7 KiB` `.crate`, pure CPU, no GPU/shaders), `versorc-math 0.2.2` (`default = []`, `540 KiB` `.crate`), `mopac_gpu`, `mopac` (CLI), and `mopac_py` (`_core.abi3.so` `8.7 MiB` on disk).
- **Execution scope:** Monopole Coulomb (`use_nddo=False`), `compute_coulomb_matrix_gpu`, and `.cube` grids run on `CUDA` / `Vulkan` (with automatic CPU fallback). Full NDDO SCF (`use_nddo=True`), optimizations, frequencies, `MOZYME`, `BOMD`, and batch workflows run on CPU SIMD in `v0.2.1` (emitting an explicit `UserWarning` when `use_gpu=True` is combined with `use_nddo=True`).

### E. Known Limits & Open External Checks

- Idealized explicit-hydrogen polypeptides were used for the `SP2` triplicate; large protonated crystallographic globular proteins (`2LZM`, `1AO6` after `pdbfixer`/`obabel`) are not yet benchmarked in this release.
- `Crambin 1CRN` cold-start `Frame-0 SCF` (`damping=0.5`, `max_iter=100`) ends `conv=false` in both `auto` and `faer` (`|dE|/atom = 0.000e0`, narrow gap `0.09-0.57 eV`).
- Google Colab `manylinux_2_28` wheel smoke test (`glibc`, `torch`, `py3Dmol`, `verbose=True`, `Ctrl+C`, CUDA GPU) remains pending before PyPI announcement.
- Native macOS `Metal` backend (`df64` emulation) and VRAM-resident NDDO SCF / BOMD are planned for `v0.3.0+`.

</details>
