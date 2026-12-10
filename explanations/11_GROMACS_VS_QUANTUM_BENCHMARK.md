# Benchmark Comparativo: Capacidad Física vs. Costo Computacional (`GROMACS 2026.3 / AMBER99SB-ILDN` vs. `mopac-rs + versorc-math` vs. `xtb`)

> **Hardware y entorno:** Linux `x86_64`, AMD Ryzen 7 170 (8 núcleos / 16 hilos, AVX2 + FMA), 8 hilos de cómputo (`-nt 8` / `RAYON_NUM_THREADS=8` / `OMP_NUM_THREADS=8`).  
> **Motores medidos empíricamente (cero datos simulados):**
> - **Clásico:** `GROMACS 2026.3` (`conda-forge`, `AVX2_256`) con campo de fuerzas `amber99sb-ildn.ff`, `dt = 0.5 fs`, termostato `V-rescale` a `300 K` ($\tau = 20\text{ fs}$).
> - **Cuántico (`mopac-rs` + `versorc-math`):** `PM6-D3H4` (`--features versor`, `RUSTFLAGS="-C target-cpu=native"`), `Cl3Rotor` `dcart`, COSMO $\mathcal{Cl}(4,1)$ regularizado, `NvtCsvr` (`300 K`, $\tau = 20\text{ fs}$), `XlBomdK3` y dispatcher automático `faer` / `SP2 BCSR` (`sp2_crossover_orbs = 1500`, `tau = 1e-8`).
> - **Semiempírico externo:** `xtb` (`GFN2-xTB`, `shake = 0`, `hmass = 1`, `dt = 0.5 fs`, `300 K`).

---

## Resumen Ejecutivo por Evento Físico

Un campo de fuerzas clásico (`AMBER99SB-ILDN`) siempre será entre $10^3\times$ y $10^4\times$ más rápido en `ms/step` porque solo evalúa resortes armónicos y cargas puntuales fijas. La comparativa rigurosa evalúa **qué física captura cada motor** frente a su costo:

| Evento de Prueba | `GROMACS 2026.3` (`amber99sb-ildn`) | `mopac-rs` + `versorc-math` (`PM6-D3H4`) | `xtb` (`GFN2-xTB`) | Conclusión Física |
| :--- | :--- | :--- | :--- | :--- |
| **1. Polarización dinámica S–S en Oxitocina** (`136` at., `353` orb., `1.0 ps`) | `0.023 ms/step`; $q(\text{S}_1) \equiv -0.0984\,e$, $q(\text{S}_6) \equiv -0.1081\,e$ (**$\Delta q = 0.0000\,e$**); $\mu = 28.27 \pm 2.10\text{ D}$ (span `9.38 D`). | `226.18 ms/step` (COSMO); **$q(\text{S}_1) \in [-0.330, -0.009]\,e$ ($\Delta q = 0.3214\,e$)**, **$q(\text{S}_6) \in [-0.148, +0.064]\,e$ ($\Delta q = 0.2120\,e$)**; $\mu = 30.44 \pm 6.63\text{ D}$ (span **`23.46 D`**, $3.16\times$ mayor fluctuación RMS). | `bb_rmsd = 0.484 Å`, `d(S-S) = 2.022 Å` (trayectoria 500 frames de referencia). | `mopac-rs` iguala la estabilidad estructural (`RMSD = 0.784 Å` vs. `0.763 Å` GROMACS) y captura polarización electrónica real acoplada al puente S–S ($r(d_{\text{SS}}, q_{\text{S1}}+q_{\text{S6}}) = -0.332$). |
| **2. Transferencia protónica espontánea** (`Asp–His`, `54` at., `138` orb.) | `0.019 ms/step`; en `1.0 ps` el protón queda **bloqueado** por el resorte armónico: $d(\text{N–H}) = 1.035\text{ \AA}$ (`[0.992, 1.082] Å`), $d(\text{O–H}) = 1.820\text{ \AA}$ (mín. `1.551 Å`). | `12.95 ms/step`; partiendo de la **misma geometría**, el protón salta espontáneamente a **`t = 9.0 fs`**: $d(\text{N–H}): 1.042 \to 2.119\text{ \AA}$, $d(\text{O–H}): 1.645 \to 0.910\text{ \AA}$, orden de Wiberg **$B(\text{N–H}): 0.7265 \to 0.0134$**, **$B(\text{O–H}): 0.1040 \to 0.8234$**. | — | Fenómeno reactivo imposible en mecánica molecular clásica no reactiva; capturado sin topología fija en `mopac-rs`. |
| **3. Proteína grande Crambina `1CRN`** (`642` at., `1,653` orb., 3 puentes S–S) | `0.063 ms/step` (`689.9 ns/day`), `T = 298.39 ± 21.12 K`, `BB RMSD = 0.650 ± 0.240 Å` (`1.0 ps`), **$\Delta q(\text{SG}) = 0.0000\,e$**. | **Dispatcher automático (con umbral `>=2,000` para orbitales $d$ + *latch* persistente):** **`2,578.4 ms/step`** en COSMO (`2,039.5 ms/step` en vacío, **`2.26×` más rápido que `xtb`**), con `Δq(SG) = 0.0230 e` en solo 5 fs y cero sobrecosto respecto a `faer` (`2,593.5 ms/step`). | `4,615.6 ms/step` MD (`4,920.2 ms/step` total en 40 pasos vacío, SCF inicial `12.01 s`). | `mopac-rs` supera `2.26×` a `xtb` en 642 átomos; el ajuste del umbral $d$ y el *latch* persistente eliminaron por completo la penalización de `9,280.8 -> 2,578.4 ms/step` (`3.60×` más rápido en COSMO). |

---

## 1. Evento 1 — Polarización Dinámica del Puente Disulfuro en Oxitocina (`1NPO` Cadena B)

Sistema idéntico de `136` átomos (`C43H67N12O12S2+`, carga `+1`), `2,000` pasos × `0.5 fs` = `1.0 ps` (`501` frames), `300 K` (`V-rescale` en GROMACS vs. `NvtCsvr` en `mopac-rs`):

| Métrica (`501` frames, `1.0 ps`) | `GROMACS 2026.3` (`amber99sb-ildn`) | `mopac-rs` (`PM6-D3H4 + COSMO`) |
| :--- | ---: | ---: |
| Rendimiento (`8` hilos) | `0.023 ms/step` (`1,898.6 ns/day`) | `226.18 ms/step` (`452.37 s` total) |
| Temperatura media ± σ | `300.09 ± 26.35 K` | `302.71 ± 22.68 K` |
| RMSD de backbone | `0.763 ± 0.259 Å` (máx `1.235 Å`) | `0.784 ± 0.291 Å` (máx `1.055 Å`) |
| Distancia $d(\text{S}_1\text{–S}_6)$ | `2.040 ± 0.042 Å` (`[1.949, 2.122]`) | `2.065 ± 0.040 Å` (`[1.978, 2.151]`) |
| Carga $q(\text{S}_1)$ (`Cys1 SG`) | `-0.0984 e` fija (**$\Delta q = 0.0000\,e$**) | `-0.1335 ± 0.0698 e` (**$\Delta q = 0.3214\,e$**) |
| Carga $q(\text{S}_6)$ (`Cys6 SG`) | `-0.1081 e` fija (**$\Delta q = 0.0000\,e$**) | `-0.0508 ± 0.0398 e` (**$\Delta q = 0.2120\,e$**) |
| Momento dipolar total $\mu(t)$ | `28.27 ± 2.10 D` (span `9.38 D`) | `30.44 ± 6.63 D` (span **`23.46 D`**) |

Archivos fuente reproducibles:
- Clásico: `benchmarks/gromacs_vs_quantum/oxytocin/{topol.top, nvt_frames.pdb, rmsd_bb.xvg, d_ss.xvg}`
- Cuántico: `/home/cyclop/Projects/n/oxytocin_bomd_mvp/results/render_ready/{system_init.pdb, trajectory.dcd, trajectory.extxyz, scene.mvs}`

---

## 2. Evento 2 — Transferencia Protónica Espontánea (`Asp–His`)

Puente salino peptídico neutro `ACE-ASP(-)-NME` + `ACE-HIP(+)-NME` (`54` átomos, `138` orbitales PM6), inicializado desde la misma estructura minimizada con `AMBER99SB-ILDN` (`d(N–H) = 1.0419 Å`, `d(O–H) = 1.6450 Å`, `d(O–N) = 2.6546 Å`):

| Tiempo / Motor | $d(\text{N–H})$ (Å) | $d(\text{O–H})$ (Å) | Wiberg $B(\text{N–H})$ | Wiberg $B(\text{O–H})$ | $q(\text{O}_{\text{Asp}})$ | $q(\text{H})$ | $q(\text{N}_{\text{His}})$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `t = 0.0 fs` (Inicio común) | `1.0419` | `1.6450` | `0.7265` | `0.1040` | `-0.773` | `+0.370` | `-0.042` |
| **`mopac-rs` `t = 9.0 fs` (Cruce)** | **`1.3607`** | **`1.3541`** | — *(cruce $B_{\text{OH}} > B_{\text{NH}}$)* | — | `-0.696` | `+0.444` | `-0.266` |
| **`mopac-rs` `t = 300.0 fs` (Final)** | **`2.1191`** | **`0.9100`** | **`0.0134`** | **`0.8234`** | **`-0.520`** | `+0.371` | **`-0.333`** |
| `GROMACS` `0–1000 fs` (media `[min, max]`) | `1.0349` `[0.992, 1.082]` | `1.8201` `[1.551, 2.384]` | *fijo (`1` armónico)* | *fijo (`0`)* | fija | fija | fija |

- Rendimiento `mopac-rs`: `7.77 s` por `600` pasos (`300 fs`) = **`12.95 ms/step`** (`6.74` iters SCF/paso, `T = 283.85 ± 28.62 K`).
- Serie completa de tiempo (`301` frames, cada `1.0 fs`): `benchmarks/gromacs_vs_quantum/proton_transfer/mopac_proton_transfer.csv` y `mopac_proton_transfer.extxyz`.

---

## 3. Evento 3 — Proteína Grande Crambina `1CRN` (`642` átomos, `1,653` orbitales PM6)

Proteína cristalográfica `1CRN` protonada con `gmx pdb2gmx -ff amber99sb-ildn` (`46` residuos, `642` átomos, carga `0`, 3 puentes disulfuro `Cys3–Cys40`, `Cys4–Cys32`, `Cys16–Cys26`, `6` azufres con bloques $9\times 9$ de orbitales $d$, diámetro globular `31.45 Å`):

### 3.1 Comparativa de Velocidad y Estabilidad (`8` hilos)

| Motor / Régimen | Tiempo por paso (`ms/step`) | SCF / paso | Temperatura | RMSD Backbone | Polarización S–S $\Delta q(\text{SG})$ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`GROMACS 2026.3`** (`amber99sb-ildn`, `1.0 ps` / 2,000 pasos) | **`0.063 ms/step`** | — | `298.39 ± 21.12 K` | `0.650 ± 0.240 Å` (`1.0 ps`) | `0.0000 e` (congelada) |
| **`mopac-rs` `faer` EVD** (`PM6-D3H4`, vacío, 10 pasos) | **`2,039.5 ms/step`** *(steady)* / `2,730.9` *(mean)* | `5.70` | `277.25 ± 19.59 K` | `0.0369 Å` (`5 fs`) | **`0.0215 e`** *(en 5 fs)* |
| **`mopac-rs` `faer` EVD** (`PM6-D3H4 + COSMO`, 10 pasos) | **`2,617.1 ms/step`** *(steady)* / `3,247.3` *(mean)* | `6.30` | `274.36 ± 21.85 K` | `0.0362 Å` (`5 fs`) | **`0.0230 e`** *(en 5 fs)* |
| **`xtb`** (`GFN2-xTB`, vacío, `shake=0`, 40 pasos) | **`4,615.6 ms/step`** *(MD)* / `4,920.2` *(total)* | — | `423.28 K` *(Berendsen)* | — | dinámica |
| **`mopac-rs` dispatcher auto** (`PM6-D3H4 + COSMO`, tras ajuste $d \ge 2{,}000$ + *latch*) | **`2,578.4 ms/step`** *(steady)* / `3,211.0` *(mean)* | `6.30` | `274.36 ± 21.85 K` | `0.0362 Å` (`5 fs`) | **`0.0230 e`** *(paridad `0.000e0` kcal/mol)* |
| **`mopac-rs` `SP2` sin ajuste** *(medición previa, sondeo repetido por paso)* | `7,470.5` *(vacío)* / `9,280.8 ms/step` *(COSMO)* | `5.35` / `6.30` | idéntica a `faer` | `0.0362 Å` *(COSMO)* | `0.0230 e` |

### 3.2 Hallazgo Empírico Crítico sobre el Régimen SP2 en Crambina `1CRN`

La medición real sobre Crambina reveló dos efectos físicos/algorítmicos genuinos que no aparecen en hélices sintéticas de polialanina (`Ala_k`, gap `6.0 eV`, `max_block_dim = 4`):

1. **Colapso del *gap* HOMO–LUMO en proteínas zwitteriónicas sin contraiones explícitos:** `1CRN` contiene 6 grupos formalmente cargados (`Thr1 NH3+`, `Arg10+`, `Arg17+`, `Glu23-`, `Asp43-`, `Asn46 COO-`), lo que reduce el *gap* HOMO–LUMO PM6 a `0.321 eV` (vacío) / `0.288 eV` (COSMO) / `0.030 eV` (ALPB). Como el número de iteraciones de purificación de Niklasson crece como $O(\log(\Delta\epsilon_{\text{span}}/\Delta\epsilon_{\text{gap}}))$, un *gap* de `~0.3 eV` excede `max_iter = 40` (`conv = false`), activando el **fallback de seguridad a `faer` EVD** en `scf_loop.rs` (preservando paridad exacta `0.000e0`–`3.51e-10 kcal/mol/at`).
2. **Geometría globular compacta (`31.45 Å`) + bloques $9\times 9$ de azufre (`max_block_dim = 9`):** En `N = 1,653` orbitales, `faer` EVD tarda solo `222–254 ms`. En la matriz Fock convergida en vacío (`BlkNNZ = 7.69%`), una llamada aislada a SP2 sí fue **`2.24×` más rápida** (`113.6 ms` vs. `253.9 ms`), pero en iteraciones tempranas de SCF con Fock más denso y *circuit breaker* de 2 intentos por paso MD (`sp2_fail_streak >= 2`), los intentos previos al enganche a `faer` añadieron sobrecosto.
3. **Remediación aplicada y verificada (`types.rs`, `scf_loop.rs`, `md/engine.rs`):**
   - **Umbral automático por orbitales $d$:** Cuando `batch.basis_types` contiene átomos con $>4$ orbitales (como los 6 azufres `9×9` de `1CRN`), el umbral efectivo del dispatcher sube automáticamente a `options.sp2_crossover_orbs.max(2000)`, manteniendo `1CRN` (`1,653` orb.) directamente en `faer` sin sondeos innecesarios.
   - ***Latch* persistente `ScfWorkspace::sp2_latched_off`:** Si en una proteína grande ($\ge 2{,}000$ orb.) con *gap* colapsado SP2 falla dos iteraciones consecutivas, `ws.sp2_latched_off = true` se conserva a través de `reset_for_new_geometry` durante toda la trayectoria BOMD (y se limpia solo en `ScfWorkspace::reset()`).
   - **Verificación en `1CRN` COSMO:** El dispatcher por defecto cayó de `9,280.8 ms/step` a **`2,578.4 ms/step`** (**`3.60×` más rápido**, idéntico a `faer` explícito `2,593.5 ms/step`, `|ΔE|/N_at = 0.000e0 kcal/mol`). En sistemas con *gap* abierto sin bloques `9×9` (`S4_Ala90`, `S5_Ala180`), SP2 sigue activándose automáticamente en $N \ge 1{,}500$ con **`2.10×`–`13.58×`** de aceleración en solver.

---

## 4. Reproducción

```bash
# Evento 2 (Transferencia protónica Asp-His en mopac-rs)
RAYON_NUM_THREADS=8 RUSTFLAGS="-C target-cpu=native" \
  cargo run --manifest-path /home/cyclop/Projects/n/05_mopacrs/Cargo.toml \
  --release -p mopac_core --features versor --example quantum_vs_gromacs_bench -- proton

# Evento 3 (Crambina 1CRN en vacío y COSMO agua)
RAYON_NUM_THREADS=8 RUSTFLAGS="-C target-cpu=native" \
  cargo run --manifest-path /home/cyclop/Projects/n/05_mopacrs/Cargo.toml \
  --release -p mopac_core --features versor --example quantum_vs_gromacs_bench -- crambin-cosmo
```
