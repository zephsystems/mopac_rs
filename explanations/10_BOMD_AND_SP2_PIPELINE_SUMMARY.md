# Pipeline Completo BOMD + Dispatcher Híbrido `faer`/SP2 (`mopac-rs` + `versorc-math`)

> **Propósito:** Resumen arquitectónico y guía reproducible del motor cuántico PM6/PM6-D3H4 BOMD en `mopac-rs`, integrando operadores geométricos de `versorc-math` ($\mathrm{Cl}(3,0)$, $\mathcal{Cl}(4,1)$ y purificación espectral SP2 $O(N)$ en BCSR) junto con exportación sincronizada para **Mol\*** y **OVITO**.

---

## 1. Arquitectura Integrada del Pipeline

| Etapa | Módulo / Implementación | Tecnología / Régimen | Papel en BOMD |
| :--- | :--- | :--- | :--- |
| **Gradientes nucleares diatómicos** | [`crates/mopac_core/src/gradients/local_cl3_dcart.rs`](../crates/mopac_core/src/gradients/local_cl3_dcart.rs) (`eval_rhf_pair_gradient_nddo_local_cl3`) | Rotores $\mathrm{Cl}(3,0)$ (`versorc_math::Cl3Rotor::mopac_pd_from_vec_with_r`, `--features versor`) | Transforma bloques $(P_{AA}, P_{BB}, P_{AB})$ una sola vez al marco canónico $+z$; evalúa derivada radial $g_z$ en 2 puntos con paso adaptativo $h(r)$ y sustracción separada $(E_{\text{core}}, E_H, E_G)$ (cero rotaciones 3D de integrales, tabla directa de 34 entradas $sp$–$sp$, cero heap), y derivadas transversales analíticas exactas $g_x, g_y$ vía conmutadores $\mathfrak{so}(3) \cong \mathrm{Cl}_2(3,0)$ (`5.44×` más rápido: `27.24 -> 5.00 ms`). |
| **Solvatación implícita COSMO / ALPB** | [`crates/mopac_core/src/solvation/cavity.rs`](../crates/mopac_core/src/solvation/cavity.rs), [`cosmo.rs`](../crates/mopac_core/src/solvation/cosmo.rs), [`gbsa.rs`](../crates/mopac_core/src/solvation/gbsa.rs) | Álgebra Conforme $\mathcal{Cl}(4,1)$ (`CgaSphere64`, `CgaPoint64`) + ALPB / OBC-II HCT radial en True SoA | COSMO suavizado ($\sigma_{fk,fl}^2$) reduce deriva NVE de Alanina $30\times$ (`34.85 -> 1.15 meV/at`). La ruta radial **ALPB True-SoA** (`gbsa.rs`) elimina por completo el ruido de teselación, baja el costo del solvente $36\times$ (`34.49 -> 0.95 ms/step` en Oxitocina) y la deriva NVE de Alanina a **`0.1101 meV/at`**. |
| **Dispatcher SCF de dos regímenes** | [`crates/mopac_core/src/scf/scf_loop.rs`](../crates/mopac_core/src/scf/scf_loop.rs) (`ScfOptions::sp2_crossover_orbs`, `sp2_block_tol`), [`types.rs`](../crates/mopac_core/src/types.rs) (`ScfWorkspace::sp2_latched_off`) | Régimen $N_{\text{orb}} < 1{,}500$ (o $< 2{,}000$ con orbitales $d$): `faer 0.24` (`self_adjoint_evd`)<br>Régimen superior: `versorc_math::sp2::sp2_purify_bcsr_into` | Despacho automático sin intervención manual. Por debajo del cruce (elevado automáticamente a $\ge 2{,}000$ cuando hay átomos con orbitales $d$ como azufre `9×9`) usa EVD multihilo; por encima ejecuta purificación SP2 de Niklasson en BCSR alineado a 64 bytes (`AVX2/FMA` `*_auto`, `ISSUE-001`), arranque `pdiag` $O(N_{\text{at}})$ y *latch* persistente `sp2_latched_off` en `ScfWorkspace` que recuerda un fallo de convergencia por *gap* pequeño a través de toda la trayectoria BOMD sin reintentar SP2. |
| **Extrapolación y ML-Guess** | [`crates/mopac_core/src/md/predictor.rs`](../crates/mopac_core/src/md/predictor.rs) (`Subspace`, `XlBomdPredictor`), [`ml_guess.rs`](../crates/mopac_core/src/md/ml_guess.rs) (`LocalNeuralPredictor`, `--features ml-guess`) | `DensityExtrapolation::Subspace { order: 3 }` + `skip_final_canonical_diag` / MLP equivariante en marco local | En solvente suave ALPB, `Subspace(3)` reduce las iteraciones SCF de Oxitocina casi a la mitad (`6.07 -> 3.087 iters/paso`). `LocalNeuralPredictor` acelera arranques en frío `2.23×` (`26 -> 11.65` iters), aunque en BOMD cálido no supera el piso de truncamiento de `5` iters para $r < 4.5\text{ \AA}$. |
| **Termostato canónico** | [`crates/mopac_core/src/md/thermostat.rs`](../crates/mopac_core/src/md/thermostat.rs), [`engine.rs`](../crates/mopac_core/src/md/engine.rs) | `DrcEnsemble::NvtCsvr` (Bussi–Donadio–Parrinello + `ChaCha8Rng`) | Muestreo canónico exacto y bit-reproducible con eliminación de momento lineal/angular de centro de masa. |
| **Exportación sincronizada** | [`crates/mopac_core/src/export/trajectory.rs`](../crates/mopac_core/src/export/trajectory.rs), [`mvs.rs`](../crates/mopac_core/src/export/mvs.rs) | CHARMM v24 `.dcd`, `.extxyz` 5 cols, PDB `CONECT`, MolViewSpec v1.8 `.mvs` | Genera el paquete `render_ready/` con `system_init.pdb`, `trajectory.dcd`, `trajectory.extxyz` y `scene.mvs` listos para Mol\* y OVITO. |

---

## 2. Resultados Empíricos Verificados

### 2.1 Oxitocina 1 ps (`C43H67N12O12S2+`, 136 átomos, 353 orbitales — Régimen `faer` + Progresión Fases 1–3)

Progresión completa verificada sobre 2,000 pasos ($\Delta t = 0.5\text{ fs}$, `501` frames, `NvtCsvr 300 K`, `RAYON_NUM_THREADS=8`, `RUSTFLAGS="-C target-cpu=native"`), manteniendo `baseline_v2` congelado y usando semilla independiente (`99887766`) en Fases 1–3:

| Etapa | Predictor | Solvatación | `dcart` 2-centros | SCF/paso | Perfil estable (`ms/step`) | BOMD real sin throttle (`ms/step`) | Peak RSS |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| Pre-Fix Baseline | `XL-K3` | COSMO (sin reg.) | 6-pt FD (`1e-4`) | `6.93` | `884.42` | `872.99` | `95.88 MB` |
| **Frozen `baseline_v2`** | `XL-K3` | COSMO $\mathcal{Cl}(4,1)$ reg. | 6-pt FD (`1e-4`) | `6.07` (`12,150`) | `204.47` | `220.75` | `114.09 MB` |
| **Fase 1 (`ml-guess`)** | `LocalNeural` (`r<4.5 Å`) | COSMO reg. | 6-pt FD (`1e-4`) | `7.50–11.65` *(frío `26→11.65`)* | *(piloto 40 pasos)* | *(auditoría negativa en BOMD)* | — |
| **Fase 2 (`ALPB + sub3`)** | `Subspace(3)` | **ALPB True-SoA** (`0.87 ms`) | 6-pt FD (`1e-4`) | **`3.087`** (`6,189`) | `~85` | **`84.7–91.1`** | **`95.94 MB`** |
| **Fase 3 (`+ Cl3Rotor dcart`)** | `Subspace(3)` | **ALPB True-SoA** (`0.95 ms`) | **`Cl3Rotor` Lie + 2-pt** (`5.00 ms`) | **`3.087`** (`6,189`) | **`62.35`** | **`74.78` med** (`66.95` mín, `76.51` media) | **`98.51 MB`** |
| **Rival SOTA (`xtb v6.8.0`)** | SCC (`acc=2.0`) | ALPB water | Analítico (Intel MKL) | — | — | `87.59` | `106.70 MB` |

> **Nota de transparencia térmica (Fase 3, 2,000 pasos):** En la corrida continua de 1.0 ps inmediata tras compilar `release`, 166/500 bloques corrieron sin limitación térmica PL1 (`66.95 ms` mín., `74.78 ms` mediana, `76.51 ms` media — `1.17×–1.40×` más rápido que `xtb v6.8.0` con MKL y `2.95×–3.54×` sobre `baseline_v2`), mientras que 334/500 bloques sufrieron throttling térmico de laptop (`wall total = 680.54 s`, mediana global `471.26 ms/step`).

#### Desglose estacionario Fase 3 (`62.35 ms/step`, 20 reps) y Compuerta Dura de Gradientes Frame 0:
- **Fases internas:** `SCF (3.09 × 14.314 ms/iter) = 44.23 ms (70.9%)`, `Pairs + H_core = 7.82 ms (12.5%)`, **`Cl3Rotor dcart = 5.00 ms (8.0%)`** (`5.44×` vs `27.24 ms` en 6-pt), `D3-BJ + H4 + H-H = 4.35 ms (7.0%)`, **`ALPB True-SoA (init 0.43 + grad 0.52) = 0.95 ms (1.5%)`**.
- **Auditoría Frame 0 (`verify-dcart-fase3`, 136 átomos, 9,180 pares) vs. oráculo Richardson orden 4:**
  - **PM6 + ALPB:** $\max|\Delta\mathbf{g}| =$ **`7.894e-7 kcal/(mol·Å)`** (`RMS = 1.583e-7`; pasa `< 1e-6`, **`28.3×` más preciso** que el error de truncamiento `2.237e-5` del stencil clásico de 6 puntos $\delta=10^{-4}$).
  - **PM7 + ALPB:** $\max|\Delta\mathbf{g}| =$ **`6.977e-7 kcal/(mol·Å)`** (`RMS = 1.563e-7`; pasa `< 1e-6`, **`30.1×` más preciso**).
- **Física e integridad Fase 3 (1.0 ps, `501` frames, `results/fase3_alpb_cl3dcart/`):**
  - `T = 296.06 ± 21.30 K` (canónica $\sigma = 21.16\text{ K}$), `|P_cm| = 9.129e-10`, puente disulfuro $d(\text{S}_1\text{–S}_6) = 2.0706 \pm 0.0339\text{ \AA}$ (`[1.999, 2.149]`), RMSD backbone (27 `N,CA,C`) = `0.8149 ± 0.3229 Å` (final `1.1940 Å`).
  - **Polarización dinámica cuántica:** $q(\text{S}_1) \in [-0.2902, +0.1658]$ (**`Δq = 0.4560 e`**), $q(\text{S}_6) \in [-0.2247, +0.0824]$ (**`Δq = 0.3070 e`**), carga total conservada a `1.20e-5 e` en los 501 frames.
  - **Paridad de trayectoria Fase 2 (6-pt) vs Fase 3 (`Cl3Rotor`) tras 2,000 pasos caóticos:** `1.91e-6 Å` a `20 fs`, **`3.41e-4 Å`** a `1,000 fs`, con idénticos `6,189` pasos SCF, `T = 296.06 ± 21.30 K` y `d(S–S) = 2.0706 ± 0.0339 Å`.
- **Compuertas NVE (`tests/bomd_phase1_gate.rs`, 100 pasos, `dt = 0.5 fs`):** `H2O ALPB/Sub4` `0.021 ms/step` (`0.1816 meV/at`), `Alanina ALPB/Sub4` `0.570 ms/step` (**`0.1101 meV/at`**, `4.5×` bajo `< 0.5 meV/at`, `18.7×` más rápido que COSMO `10.64 ms/step`), `CH3-S-S-CH3 ALPB/Sub4` `1.230 ms/step` (`0.0926 meV/at`).

#### Dos bugs numéricos preexistentes detectados y resueltos en Fase 3:
1. **Inconsistencia de gauge azimutal $SO(2)$ en `DOrbitalRotation3D::new_versor` ([d_orbitals.rs](../crates/mopac_core/src/integrals/d_orbitals.rs)):** Cuando `dz == 0` en pares con orbitales $d$, `p` usaba la rama planar de `mopac_p_from_vec_with_r` mientras `d` usaba la rama branchless de `mopac_d_from_vec_with_r`, introduciendo un desfase de hasta $180^\circ$ en los términos cruzados `dp` (`0.2836 kcal/(mol·Å)` en pares planares `S–H`). Se resolvió fusionando ambos marcos en `Cl3Rotor::mopac_pd_from_vec_with_r` (`0.2836 -> 1.612e-7 kcal/(mol·Å)`).
2. **Cancelación catastrófica en `fill_aux_b` ([overlap.rs](../crates/mopac_core/src/integrals/overlap.rs)):** La recurrencia ascendente de $B_k(\beta)$ perdía ~10 dígitos para $|\beta|$ pequeño —en particular en enlaces peptídicos PM6 `C(2s)–N(2p)` donde $\zeta_s(\text{C}) - \zeta_p(\text{N}) = 0.0483$ ($|\beta| \approx 0.06$)—, inyectando `2.57e-3 kcal/(mol·Å)` de ruido incluso en `dcart` de 6 puntos. Se sustituyó $|\beta| \le 3.5$ por la serie de Taylor convergente de términos de mismo signo (cero cancelación, `3.62e-2 -> 7.89e-7 kcal/(mol·Å)`).

#### Referencia congelada `baseline_v2` (PM6-D3H4 + COSMO reg., semilla `20261209`):
| Métrica | Valor Medido (`results/baseline_v2/`) |
| :--- | ---: |
| Tiempo total / por paso | `452.37 s` (`226.18 ms/step` media, `220.75 ms/step` mediana, `277.91 ms/step` p95) |
| Perfil por fase (media) | SCF Fock+EVD `139.14 ms`, `dcart_rotatd` `26.32 ms`, `cosmo_init` `23.02 ms`, `cosmo_grad` `11.48 ms`, D3/H4/HH `4.49 ms`, I/O+Mulliken `0.02 ms` |
| Iteraciones SCF / paso | `6.07` media (`12,150` totales) |
| Temperatura / Momento COM | `302.71 ± 22.68 K` / `|P_cm| = 3.61e-10` |
| Puente disulfuro / RMSD BB | `2.065 ± 0.040 Å` / `0.784 ± 0.291 Å` (final `1.042 Å`) |
| Polarización dinámica $q(\text{S}_1), q(\text{S}_6)$ | `Δq(S1) = 0.3214 e`, `Δq(S6) = 0.2120 e`, dipolo `30.44 ± 6.63 D` |

### 2.2 Escalado `S1`–`S5` y Regresión del Dispatcher en `mopac_core` (`S4_Ala90` & `S5_Ala180`)

#### Kernel puro SP2 BCSR vs. `faer::self_adjoint_evd` (`versorc-math/benches/sp2_scaling.rs`, `RUSTFLAGS="-C target-cpu=native"`):

| Nivel | Sistema | $N_{\text{at}}$ | $N_{\text{orb}}$ | `faer_MT` (ms) | `SP2_1e-8_MT` (ms) | `SP2_1e-9_MT` (ms) | Speedup (`1e-9` / `1e-8`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `S1` | `Ala_4` | 43 | 106 | 1.36 | 2.36 | 2.44 | `0.56×` / `0.58×` |
| `S2` | `Ala_12` | 123 | 306 | 8.34 | 20.29 | 21.82 | `0.38×` / `0.41×` |
| `S3` | `Ala_35` | 353 | 881 | 72.24 | 135.53 | 167.36 | `0.43×` / `0.53×` |
| `S4` | `Ala_90` | 903 | 2,256 | 1,091.40 | 474.47 | 586.22 | **`1.86×`** / **`2.30×`** |
| `S5` | `Ala_180` | 1,803 | 4,506 | 12,109.41 | 806.84 | 1,090.52 | **`11.10×`** / **`15.01×`** |

- Punto de cruce multihilo: **$N^* \approx 1{,}320$ orbitales** (`tau = 1e-8`), **$N^* \approx 1{,}513$ orbitales** (`tau = 1e-9`).
- Exponente empírico $\alpha$ en régimen disperso (`S3 -> S5`): `1.093` (`1e-8`) y `1.148` (`1e-9`), y en `S4 -> S5`: `0.767` (`1e-8`) y `0.897` (`1e-9`), frente a `3.14–3.48` de `faer_MT`.

#### Regresión de SCF completo en `mopac_core` (`tests/sp2_crossover_parity.rs`, `sp2_crossover_orbs = 1500`):

| Sistema | $\tau$ | Iters SCF (`faer` / `SP2`) | $|\Delta E_{\text{tot}}| / N_{\text{at}}$ (kcal/mol) | SCF Completo (`faer` vs `SP2`) | Speedup SCF | Fase Solver (`EVD+P` vs `SP2`) | Speedup Solver |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `S4_Ala90` (`2,256` orb.) | `1e-8` | `14 / 14` | **`4.88e-10`** | `19,746.9 ms` vs `10,554.2 ms` | **`1.87×`** | `1,093.6 ms` vs `521.7 ms` | **`2.10×`** |
| `S4_Ala90` (`2,256` orb.) | `1e-9` | `14 / 14` | **`1.90e-10`** | `19,746.9 ms` vs `12,892.4 ms` | `1.53×` | `1,093.6 ms` vs `623.9 ms` | `1.75×` |
| `S5_Ala180` (`4,506` orb.) | `1e-8` | `14 / 14` | **`1.35e-9`** | `200,391.1 ms` vs `51,306.4 ms` | **`3.91×`** | `11,468.3 ms` vs `844.3 ms` | **`13.58×`** |
| `S5_Ala180` (`4,506` orb.) | `1e-9` | `14 / 14` | **`2.38e-11`** | `200,391.1 ms` vs `38,648.0 ms` | **`5.19×`** | `11,468.3 ms` vs `1,191.8 ms` | `9.62×` |

> **Observación de perfilado en `S5_Ala180`:** Una vez acelerada la fase de diagonalización en `13.58×` (`11.47 s -> 0.84 s` por iteración), el costo dominante restante en el bucle SCF completo pasa a ser el conmutador denso DIIS $[F, P] = FP - PF$ (`faer::matmul`) y el ensamblado NDDO de Fock.

---

## 3. Comandos Exactos de Reproducción

### 3.1 Oxitocina 1 ps (PM6-D3H4 + COSMO + `NvtCsvr` + `render_ready/`)

```bash
cd /home/cyclop/Projects/n/oxytocin_bomd_mvp/runner

# 1. Ejecutar trayectoria completa de 1.0 ps (2,000 pasos x 0.5 fs, 501 frames) y generar render_ready/
RAYON_NUM_THREADS=8 RUSTFLAGS="-C target-cpu=native" \
  cargo run --release -- block-b 2000 cosmo

# 2. Alternativa rápida: empaquetar y verificar render_ready/ desde una trayectoria existente (501 frames)
RUSTFLAGS="-C target-cpu=native" cargo run --release -- render-ready

# 3. Variante ALPB + gradiente Cl(3,0) local + predictor de subespacio / ml-guess
RAYON_NUM_THREADS=8 RUSTFLAGS="-C target-cpu=native" \
  cargo run --release -- bench-fase3 sub3 2000 99887766
```

### 3.2 Escalado `S1`–`S5` y Compuertas SP2 (`versorc-math`)

```bash
cd /home/cyclop/Projects/n/versorc/00_versorc-math

# Verificación unitaria, clippy y formato
cargo fmt --all -- --check
cargo clippy --locked --all-targets --features serde,vulkan -- -D warnings
cargo test --locked --release --lib sp2

# Auditoría de precisión, traza e idempotencia sobre S1..S5
RUSTFLAGS="-C target-cpu=native" cargo test --locked --release --test test_sp2_audit -- --nocapture

# Benchmark de escalado SP2 BCSR vs. faer::self_adjoint_evd (S1..S5)
RUSTFLAGS="-C target-cpu=native" cargo bench --bench sp2_scaling
```

### 3.3 Regresión del Dispatcher Híbrido en `mopac-rs` (`S4_Ala90` y `S5_Ala180`)

```bash
cd /home/cyclop/Projects/n/05_mopacrs

# Suite unitaria completa con --features versor
cargo test -p mopac_core --features versor --lib

# Regresión rápida de enrutamiento (<1500 vs >=1500)
cargo test --release -p mopac_core --features versor --test sp2_crossover_parity -- --nocapture

# Regresión completa S4_Ala90 (2,256 orb.) + S5_Ala180 (4,506 orb.) contra faer
RUSTFLAGS="-C target-cpu=native" cargo test --release -p mopac_core --features versor \
  --test sp2_crossover_parity -- --include-ignored --nocapture
```

### 3.4 Inspección Visual en Mol\* y OVITO (`render_ready/`)

Se mantienen ambos paquetes sincronizados sin mezclar baselines:
- **Fase 3 (ALPB + `Cl3Rotor dcart`, `Δq(S1) = 0.456 e`, `Δq(S6) = 0.307 e`):** `oxytocin_bomd_mvp/results/fase3_alpb_cl3dcart/render_ready/` (y aliases `oxytocin_1ps.dcd` / `oxytocin_1ps.extxyz` en `fase3_alpb_cl3dcart/`).
- **Baseline v2 congelado (COSMO reg.):** `oxytocin_bomd_mvp/results/render_ready/`.

Cada paquete `render_ready/` contiene los 4 archivos sincronizados (`max |DCD - ExtXYZ| = 4.81e-7 Å`):
- `system_init.pdb`: Topología PDB completa (136 átomos) con `CONECT 6 49` / `CONECT 49 6` para el puente disulfuro $\text{S}_1\text{–S}_6$.
- `trajectory.dcd`: Trayectoria binaria CHARMM v24 (`501` frames, 60 FPS en Mol\*).
- `trajectory.extxyz`: Extended XYZ de 5 columnas (`Element X Y Z Q_mulliken`) para OVITO (`Add Modification -> Color Coding -> Property: charge`, mapa de color azul–blanco–rojo en rango `[-0.30, +0.20]`).
- `scene.mvs`: Escena declarativa MolViewSpec v1.8 que enlaza `system_init.pdb` + `trajectory.dcd`, dibuja el esqueleto polimérico en `cartoon` translúcido (`opacity = 0.30`) y enfoca el puente $\text{Cys}_1\text{–Cys}_6$ en `ball_and_stick`.
- En `fase3_alpb_cl3dcart/render_ready/` se incluye además `launch_molstar.py` (servidor HTTP local con cabeceras CORS para abrir `scene.mvs` directo en `https://molstar.org/viewer/`) y los renders generados desde los 501 frames reales (`oxytocin_fase3_quantum_render.png` y `oxytocin_fase3_qcharge_movie.gif`).
