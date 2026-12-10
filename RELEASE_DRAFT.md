# Release Notes: MOPAC_RS v0.3.0

> **Status**: Release v0.3.0 — Quantum Born-Oppenheimer MD, True-SoA ALPB, $\mathrm{Cl}(3,0)$ Rotor `dcart`, and $O(N)$ `SP2 BCSR` Dispatcher  
> **Date**: 2026-12-10  
> **Base Branch**: `main`  
> **Target Tag**: `v0.3.0`

---

## 1. Visual Highlight — Real-Time Quantum Charge Dynamics in Pure Rust

<p align="center">
  <img src="https://raw.githubusercontent.com/zephsystems/mopac_rs/v0.3.0/assets/oxytocin_fase3_qcharge_movie.gif" alt="Oxytocin 1.0 ps Quantum BOMD — Real-Time Mulliken Charge Dynamics" width="760">
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/zephsystems/mopac_rs/v0.3.0/assets/oxytocin_fase3_quantum_render.png" alt="Oxytocin 1.0 ps Quantum BOMD 4-Panel Analysis" width="900">
</p>

---

## 2. Benchmark Summary vs. `xtb` and `GROMACS 2026.3` (`AMBER99SB-ILDN`)

All timings measured on Linux `x86_64` (AMD Ryzen 7 170, 8 threads, `dt = 0.5 fs`, `300 K`):

| Test Event | `GROMACS 2026.3` (`amber99sb-ildn`) | `xtb v6.8.0` (`GFN2-xTB`) | `mopac_rs v0.3.0` (`PM6-D3H4`, Pure Rust) |
| :--- | :--- | :--- | :--- |
| **Oxytocin 1.0 ps** (`136` at., `353` orb., S–S bridge) | `0.023 ms/step`; frozen charges (`Δq = 0.000 e`); dipole `28.27 ± 2.10 D` | `87.59 ms/step` (`GFN2 + MKL`) | **`62.35 ms/step`** steady (`74.78 ms` unthrottled ALPB Fase 3); dynamic **`Δq(S1) = 0.456 e`**, **`Δq(S6) = 0.307 e`** (COSMO: `Δq = 0.321 / 0.212 e`, dipole `30.44 ± 6.63 D`) |
| **Asp–His Proton Jump** (`54` at., `138` orb.) | `0.019 ms/step`; **impossible** (harmonic N–H bond locks proton at `1.035 Å`) | — | **`12.95 ms/step`**; **spontaneous proton transfer at `t = 9.0 fs`** (`d(N–H): 1.042 -> 2.119 Å`, `d(O–H): 1.645 -> 0.910 Å`, Wiberg **`B(N–H): 0.7265 -> 0.0134`**, **`B(O–H): 0.1040 -> 0.8234`**) |
| **Crambin `1CRN`** (`642` at., `1,653` orb., 3 S–S bridges) | `0.063 ms/step`; `RMSD = 0.650 Å`; `Δq(SG) = 0.000 e` | `4,615.6 ms/step` MD (vac, `shake=0`) | **`2,039.5 ms/step`** vac (**`2.26×` faster than `xtb`**) / `2,578.4 ms/step` COSMO (with persistent SP2 latch & `d`-orb threshold); `Δq(SG) = 0.0230 e` in `5 fs` |
| **$O(N)$ `SP2 BCSR` Scaling** (`Ala_90` `2,256` / `Ala_180` `4,506` orb.) | — | — | **`2.10×`** (`S4`, `1.87×` full SCF) to **`13.58×`** (`S5`, `3.91×–5.19×` full SCF) solver speedup vs `faer` EVD (`|ΔE|/at <= 1.35e-9 kcal/mol`) |

---

## 3. What's New in `v0.3.0`

1. **Production Born-Oppenheimer MD (`mopac_core::md`)**:
   - Canonical Bussi–Donadio–Parrinello velocity-rescaling thermostat (`DrcEnsemble::NvtCsvr` with deterministic `ChaCha8Rng`), Velocity-Verlet integrator, COM linear/angular momentum projection, and optional spherical droplet wall (`SphericalWall`).
   - Extended-Lagrangian density extrapolation (`XlBomdPredictor` / `XlBomdK3` + McWeeny purification) and equivariant local neural initial-guess predictor (`LocalNeuralPredictor`, `--features ml-guess`).
2. **True-SoA ALPB Implicit Solvation (`mopac_core::solvation::gbsa`) & Regularized $\mathcal{Cl}(4,1)$ COSMO**:
   - Smooth HCT-descreened ALPB Born radii and analytical forces (`GbsaParams`, `GbsaState`).
   - Finite-area Gaussian softening in `cosmo.rs` with exact analytical derivatives and $\mathcal{Cl}(4,1)$ `CgaSphere64` sphere intersections (`cavity.rs`), cutting Alanine COSMO NVE drift $30\times$ (`34.85 -> 1.15 meV/atom`).
3. **Analytical $\mathrm{Cl}(3,0)$ Rotor `dcart` Gradients (`local_cl3_dcart.rs`)**:
   - Local $+z$ frame transformation of pair density blocks with 2-point radial derivative and analytical $\mathfrak{so}(3) \cong \mathrm{Cl}_2(3,0)$ transverse gradients (`7.89e-7 kcal/(mol·Å)` max error vs 6-point numerical reference).
4. **Automatic Two-Regime SCF Dispatcher (`faer` EVD + `versorc_math::sp2` BCSR)**:
   - Dispatches $N_{\text{orbs}} \ge 1{,}500$ (`sp` basis) or $N_{\text{orbs}} \ge 2{,}000$ (`d`-orbital basis such as sulfur) under `--features versor` to 64-byte aligned block-sparse Niklasson SP2 (`AVX2/FMA` `*_auto` with scalar fallback).
   - Persistent `ScfWorkspace::sp2_latched_off` circuit breaker remembers small-gap SP2 non-convergence across consecutive BOMD steps without re-probing (reducing Crambin `1CRN` COSMO from `9,280.8` to `2,578.4 ms/step`).
5. **Direct Visualization Exports (`Mol*` & `OVITO`)**:
   - Binary CHARMM v24 `DcdWriter`, 5-column Mulliken `ExtendedXyzWriter`, and `export_mvs_trajectory_scene` emitting validated MolViewSpec v1.8 JSON scenes.

---

## 4. Crate-by-Crate Release Status (`v0.3.0`)

| Crate | Version | Key Updates in `v0.3.0` |
| :--- | :--- | :--- |
| **`mopac_core`** | `0.3.0` | `md` BOMD engine (`NvtCsvr`, `XlBomdK3`, `ml-guess`), True-SoA ALPB (`gbsa`), regularized $\mathcal{Cl}(4,1)$ COSMO, `Cl3Rotor` local `dcart`, `SP2 BCSR` two-regime SCF dispatcher + persistent latch, `DcdWriter`, `ExtendedXyzWriter`, `export_mvs_trajectory_scene`. |
| **`mopac_gpu`** | `0.3.0` | Workspace alignment with `mopac_core 0.3.0`. |
| **`mopac` (`mopac_cli`)** | `0.3.0` | Optional `versor` feature wiring and workspace alignment with `0.3.0`. |
| **`mopac_py` (`mopac-py`)** | `0.3.0` | Workspace alignment with `0.3.0`. |

---

## 5. Verification & Release Notes

- `cargo fmt --all -- --check`
- `cargo clippy --workspace --all-targets -- -D warnings` (and `-p mopac_core --features versor --all-targets -- -D warnings`)
- `cargo test -p mopac_core --features versor --lib` (54/54), `sp2_crossover_parity` (2/2 fast + S4/S5 parity/speedup), `export_tests` (13/13), `bomd_phase1_gate`.
- Full technical audits: [`explanations/09_VERSORC_MATH_CROSSOVER_AUDIT.md`](explanations/09_VERSORC_MATH_CROSSOVER_AUDIT.md), [`explanations/10_BOMD_AND_SP2_PIPELINE_SUMMARY.md`](explanations/10_BOMD_AND_SP2_PIPELINE_SUMMARY.md), [`explanations/11_GROMACS_VS_QUANTUM_BENCHMARK.md`](explanations/11_GROMACS_VS_QUANTUM_BENCHMARK.md).
