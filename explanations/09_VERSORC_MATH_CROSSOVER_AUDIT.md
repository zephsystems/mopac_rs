# VersorC Math x MOPAC-RS Crossover Audit ($\mathrm{Cl}(3,0)$ + $\mathcal{Cl}(4,1)$)

> **Scope & Status:** Comprehensive audit of the controlled integration of `versorc-math` (`Cl3Rotor` in $\mathrm{Cl}(3,0)$ and `CgaPoint64`/`CgaSphere64`/`CgaCircle64` in $\mathcal{Cl}(4,1)$) into `mopac_core` behind the zero-cost compile-time feature flag `--features versor` (default off). Benchmarked against both `mopac_core` Classic (`rotate.F90` / `rotatd.F90` / Klamt COSMO ports) and **Fortran MOPAC 23.2.5**. `versorc-chem` remains intentionally deferred.

---

## 1. Architecture & Zero-Cost Integration (`--features versor`)

- **Feature Flag:** `mopac_core/Cargo.toml` and `mopac_cli/Cargo.toml` wire `versorc-math` as an optional dependency under `[features] versor = ["dep:versorc-math"]`.
- **Two-Center Rotation Trait (`TwoCenterRotator`):**
  - `FortranClassicRotator`: exact `rotate.F90` / `rotatd.F90` baseline.
  - `VersorRotator` (`#[cfg(feature = "versor")]`): uses `Cl3Rotor::mopac_p_from_vec_with_r` ($L=1$, $p$-orbitals) and `Cl3Rotor::mopac_d_from_vec_with_r` ($L=2$, $d$-orbitals), eliminating trigonometric branches and the `if sb > 1e-7` polar discontinuity.
- **Planar Symmetry Preservation (`ISSUE-006`):** `Cl3Rotor::mopac_p_from_vec_with_r` decouples out-of-plane $z$-components when $|dz| \le 10^{-14} r$, preserving bit-exact `0.0` out-of-plane elements in periodic systems (`pbc::solrot::tests::test_solrot_pbc_polyacetylene_exact_parity`).

---

## 2. `versorc-math` 6-Regime Numerical & Performance Audit (`--features audit`)

Evaluated against a 256-bit pure-Rust oracle (`dashu-float` `FBig<HalfEven, 2>`), $10^6$ Fibonacci $S^2$ samples, logarithmic polar sweep ($\theta = \pi - 10^{-k}, k \in [1..16]$), $K = 10^5$ chain compositions, and cross-ISA `ChaCha8Rng` parity (`cargo test --release --features audit --test test_rotor_audit` $\to$ `2 passed; 0 failed`):

- **Matrix-norm ULP precision ($10^6$ $S^2$):** `median = 1 ULP`, `max = 6 ULPs` (error $\le 16\epsilon_{\text{f64}}$), `polar_rel = 8.882e-16`.
- **Orthogonality ($10^6$ $S^2$):** $L=1$ `3.707e-15` (`|det - 1| = 2.665e-15`); $L=2$ `8.920e-15` (`|det - 1| = 9.437e-15`).
- **Analytical $\sqrt{2(1+u_z)}$ cancellation:** $L=1$ `3.43 ns` vs `4.96 ns` Classic (`0.69x`); $L=2$ `10.71 ns` vs `12.58 ns` Classic (`1.17x`).
- **Chain drift ($K = 10^5$ steps, renormalized every 16 steps):** `0.44 ms` (`2.720e-16` drift) vs `0.69 ms` (`3.249e-16` drift) for $3 \times 3$ Gram-Schmidt (**`1.56x`** speedup).
- **ISA consistency:** `90,000 / 90,000` outputs identical (`0 ULPs`) between `-C target-feature=-fma,-avx2` and `-C target-cpu=native`.

---

## 3. `rotatd` ($d$-Orbital, `norb = 9`) Phased Profiling & Optimization

Frozen PM6 `1SCF` parity oracles against Fortran MOPAC 23.2.5 (`sf6_pm6`: `0.000e+00`, `h2so4_pm6`: `3.000e-05`, `s2f10_pm6`: `3.000e-05`, `s2_polar_pm6`: `1.000e-05 kcal/mol`; pre-existing Titanium `ticl4_pm6` baseline divergence excluded and logged).

| Criterion Phase (`d`–`d` $\text{S}$–$\text{S}$, `black_box` full `W[2025]`) | Classic (`rotatd.F90`) | Versor (`Cl3Rotor` + `ChargPlan` + `tx_rotatd_versor`) | Speedup |
| :--- | ---: | ---: | ---: |
| **Fase A (basis setup)** | `411.59 ns` (5.78 KB) | `33.79 ns` ($L=1,2$ bases only) | `12.2x` *(bases)* |
| **Fase B (`compute_reppd2` local)** | `14.256 us` | **`2.156 us`** (`ChargPlan`) | **`6.61x`** |
| **Fase C (`tx` + `rotatd_step2` -> `W`)** | `17.241 us` | **`7.315 us`** (`TX_SPARSE_TABLE` + `accum_row_k`) | **`2.36x`** |
| **Batch 256 `d`–`d` pairs (single)** | `8.320 ms` (`32.50 us/pair`) | **`2.541 ms`** (`9.93 us/pair`) | **`3.27x`** |
| **Batch 256 `d`–`d` pairs (`SoA4`)** | `8.320 ms` (`32.50 us/pair`) | **`2.348 ms`** (`9.17 us/pair`) | **`3.54x`** |

---

## 4. Expanded End-to-End Chemical Panorama (`1SCF` + `OPT`)

Median wall time, CPU User+Sys time, peak RSS memory, and HOF across 3 isolated runs per engine:

| System | Regime | Fortran 23.2.5 (Wall / CPU / RSS) | `mopac-rs` Classic (Wall / CPU / RSS) | `mopac-rs` Versor (Wall / CPU / RSS) | $|\Delta\text{HOF}|$ vs Fortran |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `water_am1` (3 at.) | $sp$ | `67.07 ms` / `779.49 ms` / `20.6 MB` | `5.58 ms` / `4.56 ms` / `20.7 MB` | `5.83 ms` / `4.73 ms` / `20.7 MB` | `0.000e+00` |
| `benzene_am1` (12 at.) | $sp$ | `48.82 ms` / `559.64 ms` / `20.4 MB` | `10.25 ms` / `9.23 ms` / `20.6 MB` | `11.95 ms` / `10.74 ms` / `20.6 MB` | `0.000e+00` |
| `aspirin_pm6` (21 at.) | $sp$ | `78.04 ms` / `1010.98 ms` / `51.4 MB` | `45.99 ms` / `55.96 ms` / `20.6 MB` | `47.02 ms` / `57.20 ms` / `20.5 MB` | `2.000e-05` |
| `sf6_pm6` (7 at.) | $sp$–$d$ | `54.21 ms` / `645.32 ms` / `20.6 MB` | `10.77 ms` / `9.68 ms` / `20.7 MB` | **`10.76 ms`** / `9.60 ms` / `20.7 MB` | `0.000e+00` |
| `h2so4_pm6` (7 at.) | $sp$–$d$ | `140.43 ms` / `1873.66 ms` / `20.6 MB` | `10.13 ms` / `8.86 ms` / `20.6 MB` | `10.54 ms` / `9.36 ms` / `20.6 MB` | `3.000e-05` |
| `pf5_pm6` (6 at.) | $sp$–$d$ | `41.70 ms` / `485.24 ms` / `20.5 MB` | `8.17 ms` / `7.29 ms` / `20.7 MB` | **`7.65 ms`** / `6.88 ms` / `20.7 MB` | `0.000e+00` |
| `s2f10_pm6` (12 at.) | $d$–$d$ + $sp$ | `42.71 ms` / `549.60 ms` / `51.5 MB` | `16.73 ms` / `15.90 ms` / `20.6 MB` | **`15.56 ms`** / `14.82 ms` / `20.6 MB` | `3.000e-05` |
| `s8_crown_pm6` (8 S, 28 $d$–$d$) | $d$–$d$ pure | `169.62 ms` / `2405.03 ms` / `51.8 MB` | `31.60 ms` / `30.72 ms` / `20.4 MB` | **`29.15 ms`** / `28.28 ms` / `20.4 MB` | `0.000e+00` |
| `s2_polar_pm6` ($u_z \to -1$) | polar $d$–$d$ | `22.71 ms` / `251.88 ms` / `20.6 MB` | `4.73 ms` / `3.97 ms` / `20.6 MB` | `4.77 ms` / `3.98 ms` / `20.5 MB` | `1.000e-05` |
| `h2so4_opt_pm6` (L-BFGS `OPT`) | $sp$–$d$ opt | `205.36 ms` / `2976.19 ms` / `20.6 MB` | `48.22 ms` / `134.13 ms` / `20.6 MB` | `49.73 ms` / `146.84 ms` / `20.7 MB` | `7.080e-03` *(classic: `1.593e-02`)* |

- **All 9 `1SCF` systems:** `|Versor - Classic| = 0.000e+00 kcal/mol`.

---

## 5. Radial Solvation (COSMO) Crossover with $\mathcal{Cl}(4,1)$

In [`crates/mopac_core/src/solvation/cavity.rs`](../crates/mopac_core/src/solvation/cavity.rs) (`#[cfg(feature = "versor")]`), both the `1082`-point SAS grid culling and `surclo` (surface closure) were migrated to `versorc_math::CgaPoint64`, `CgaSphere64`, and `CgaCircle64::intersect_sphere_with_status`:

1. **Zero-`sqrt` containment:** $P \cdot S = \frac{1}{2}(R^2 - \|\mathbf{x}-\mathbf{c}\|^2) > 0$.
2. **Collinear & tangent guards:** Explicit handling for $u^2 < 10^{-24}$ (collinear 3-atom centers such as $\text{CO}_2$, alkynes, nitriles) and tangent discriminant clamping `beta2.max(0.0)` when $\beta^2 \ge -10^{-14} h^2$.
3. **Full-precision azimuthal angle:** Replaced `.acos()` with `spy.atan2(spx)` to avoid half-precision loss near $0$ and $\pm\pi$.

### Criterion A/B (`cosmo/`)
| Benchmark | Classic | Versor ($\mathcal{Cl}(4,1)$) | Speedup / Delta |
| :--- | ---: | ---: | ---: |
| `cosmo/cavity_aspirin` (21 atoms) | `1.8692 ms` | **`1.4727 ms`** | **`-21.2%`** (**`1.27x`**) |
| `cosmo/dielectric_gradients_water` (3 atoms) | `33.884 us` | **`31.701 us`** | **`-6.4%`** (`1.07x`) |

### End-to-End `PM6 1SCF EPS=78.4` COSMO Parity (Classic vs Versor vs Fortran 23.2.5)
| System | Classic HOF (Area / Vol) | Versor HOF (Area / Vol) | $|\text{Versor} - \text{Classic}|$ | Fortran 23.2.5 HOF (Area / Vol) |
| :--- | ---: | ---: | ---: | ---: |
| `water_cosmo` | `-61.02929` (`42.32` / `19.63`) | `-61.02929` (`42.32` / `19.63`) | **`0.00e+00`** | `-61.16549` (`42.49` / `25.19`) |
| `benzene_cosmo` | `22.34072` (`116.35` / `58.00`) | `22.34072` (`116.35` / `58.00`) | **`0.00e+00`** | `22.20351` (`119.50` / `108.14`) |
| `aspirin_cosmo` | `-148.91908` (`186.52` / `97.60`) | `-148.91908` (`186.52` / `97.60`) | **`0.00e+00`** | `-150.36709` (`197.29` / `202.45`) |
| `co2_cosmo` (collinear) | `-87.55184` (`65.42` / `37.28`) | `-87.55184` (`65.42` / `37.28`) | **`0.00e+00`** | `-87.85125` (`65.42` / `47.12`) |

- **Note on baseline COSMO vs Fortran:** `Versor` matches `mopac-rs` Classic bit-for-bit (`0.00e+00 kcal/mol`, identical Area and Volume across all 4 systems including collinear $\text{CO}_2$). The pre-existing `0.13–1.45 kcal/mol` offset vs Fortran 23.2.5 (and a baseline `steroid_cosmo` SCF/COSMO divergence observed in Classic) originates in `mopac-rs`'s existing Klamt cavity/dielectric implementation, not in $\mathcal{Cl}(4,1)$.
- **Full `mopac_core --features versor --lib` suite:** **`47 passed; 0 failed`**.
