#!/usr/bin/env python3
"""Generate publication-ready, plain-English benchmark diagrams from real measured files.

Inputs (under benchmarks/v021_reproduction/):
    - v021_verified_metrics.json
    - asp_his_d3zero_traj.csv
    - asp_his_gromacs_traj.csv

Outputs (under assets/):
    - v021_bomd_benchmark_comparison.png
    - v021_sp2_scaling_and_parity.png
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "benchmarks" / "v021_reproduction"
ASSETS_DIR = REPO_ROOT / "assets"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "#f8fafc",
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#cbd5e1",
        }
    )


def _load_traj(path: Path) -> dict[str, np.ndarray]:
    rows: list[dict[str, float]] = []
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows.append({k: float(v) for k, v in row.items()})
    return {k: np.array([r[k] for r in rows], dtype=float) for k in rows[0]}


def generate_bomd_overview(metrics: dict, qm_traj: dict[str, np.ndarray], gmx_traj: dict[str, np.ndarray]) -> Path:
    oxy = metrics["oxytocin_1ps"]
    prof = metrics["oxytocin_steady_profile_ms"]
    drift = metrics["oxytocin_nve_200steps_drift_mev_per_atom"]
    hist = oxy["historical_references"]
    meta = metrics["metadata"]
    ah = metrics["asp_his_300fs"]

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.8), gridspec_kw={"width_ratios": [1.08, 1.25, 1.25]})
    fig.suptitle(
        f"MOPAC_RS v{meta['version']} — Quantum Molecular Dynamics Benchmarks (PM6-D3H4, Real Measurements)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.928,
        f"Measured on Linux x86_64 ({meta['threads']} threads, true D3-Zero + H4 + H-H + N sp2, versorc-math {meta['versorc_math_version']}, zero thermal throttling)",
        ha="center",
        fontsize=9.2,
        color="#475569",
    )

    # --- Panel A: Simulation speed comparison ---
    ax = axes[0]
    labels = [
        "Previous\nCOSMO\n(2026-12-09)",
        "xtb v6.8.0\nGFN2 + ALPB\n(reference)",
        "v0.2.1 Full\n1.0 ps ALPB\n(median)",
        "v0.2.1 Steady\nPhase Profile\n(3.09 SCF)",
    ]
    vals = [
        hist["baseline_v2_cosmo_median_ms"],
        hist["xtb_v680_gfn2_alpb_ms"],
        oxy["median_ms_per_step"],
        prof["total_at_3_09_scf"],
    ]
    colors = ["#94a3b8", "#d97706", "#0f766e", "#14b8a6"]
    bars = ax.bar(labels, vals, color=colors, width=0.60, edgecolor="#0f172a", linewidth=0.7)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 5, f"{v:.1f} ms", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    speedup_xtb = hist["xtb_v680_gfn2_alpb_ms"] / oxy["median_ms_per_step"]
    ax.set_ylabel("Milliseconds per 0.5 fs MD step (lower = faster)")
    ax.set_title("A. Simulation Speed on Oxytocin (136 atoms)", pad=10)
    ax.text(
        0.5,
        0.96,
        f"2,000 steps completed in {oxy['wall_time_s']:.1f} s ({speedup_xtb:.2f}x faster than xtb)\n"
        f"CPU temp: {oxy['tctl_start_c']:.1f} -> {oxy['tctl_end_c']:.1f} C ({oxy['thermal_pauses']} pauses)",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ecfeff", edgecolor="#0f766e", alpha=0.95),
    )
    ax.set_ylim(0, 305)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.tick_params(axis="x", labelsize=8.1)

    # --- Panel B: Where the time goes per step ---
    ax = axes[1]
    phase_items = [
        ("Water cavity radii\n(ALPB setup)", prof["alpb_init"], "#38bdf8"),
        ("Water solvent force\n(ALPB gradient)", prof["alpb_grad"], "#0284c7"),
        ("Dispersion & H-bonds\n(D3-Zero + H4 + H-H)", prof["d3zero_h4_hh_nsp2"], "#6366f1"),
        ("Atomic nuclear forces\n(Cl3Rotor gradients)", prof["cl3rotor_dcart"], "#10b981"),
        ("Atom-pair integrals\n(Pairs + H_core)", prof["pairs_and_hcore"], "#f97316"),
        ("Electron wavefunction\n(SCF, 3.09 iters avg)", prof["scf_3_09_iters"], "#0f766e"),
    ]
    total_ms = sum(x[1] for x in phase_items)
    y = np.arange(len(phase_items))
    hb = ax.barh(
        y,
        [x[1] for x in phase_items],
        color=[x[2] for x in phase_items],
        height=0.62,
        edgecolor="#0f172a",
        linewidth=0.6,
    )
    for b, (_, v, _) in zip(hb, phase_items):
        pct = 100.0 * v / total_ms
        ax.text(v + 0.65, b.get_y() + b.get_height() / 2, f"{v:.2f} ms ({pct:.1f}%)", va="center", fontsize=8.3)
    ax.set_yticks(y)
    ax.set_yticklabels([x[0] for x in phase_items], fontsize=8.3)
    ax.set_xlabel("Time per MD step (ms; total = 50.9 ms)")
    ax.set_title("B. Cost Breakdown of One Quantum MD Step", pad=10)
    ax.set_xlim(0, 49.5)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.text(
        0.98,
        0.07,
        "Force accuracy check (NVE energy drift):\n"
        f"  Vacuum D3-Zero: {drift['vacuum_d3zero']:.3f} meV/atom\n"
        f"  ALPB D3-Zero:   {drift['alpb_d3zero']:.3f} meV/atom\n"
        f"  ALPB D3-BJ old: {drift['alpb_d3bj_legacy']:.3f} meV/atom\n"
        "(Lower drift = more accurate forces)",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.7,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f1f5f9", edgecolor="#64748b", alpha=0.96),
    )

    # --- Panel C: Real bond-length trajectory of Asp-His proton transfer ---
    ax = axes[2]
    max_t = 60.0
    qm_mask = qm_traj["time_fs"] <= max_t
    gmx_mask = gmx_traj["time_fs"] <= max_t
    t_qm = qm_traj["time_fs"][qm_mask]
    nh_qm = qm_traj["d_nh_angstrom"][qm_mask]
    oh_qm = qm_traj["d_od2h_angstrom"][qm_mask]
    t_gmx = gmx_traj["time_fs"][gmx_mask]
    nh_gmx = gmx_traj["d_nh_angstrom"][gmx_mask]

    ax.axhspan(0.85, 1.22, color="#dcfce7", alpha=0.75, zorder=0, label="Covalent bond zone (0.85-1.22 A)")
    ax.plot(t_qm, nh_qm, color="#dc2626", linewidth=2.2, label="MOPAC_RS: N-H (old bond breaks)")
    ax.plot(t_qm, oh_qm, color="#0f766e", linewidth=2.2, label="MOPAC_RS: O-H (new bond forms)")
    ax.plot(t_gmx, nh_gmx, color="#64748b", linewidth=1.4, linestyle=":", label="GROMACS (classical): N-H locked")

    cross_idx = np.where(oh_qm < nh_qm)[0]
    t_cross = float(t_qm[cross_idx[0]]) if len(cross_idx) else ah["crossover_time_fs"]
    d_cross = float(0.5 * (nh_qm[cross_idx[0]] + oh_qm[cross_idx[0]])) if len(cross_idx) else 1.36
    ax.axvline(t_cross, color="#334155", linestyle="--", linewidth=1.1, alpha=0.8)
    ax.scatter([t_cross], [d_cross], color="#0f172a", s=34, zorder=5)
    ax.annotate(
        f"Proton jump\nt = {t_cross:.1f} fs",
        xy=(t_cross, d_cross),
        xytext=(t_cross + 10.5, d_cross + 0.36),
        arrowprops=dict(arrowstyle="->", color="#334155", lw=1.0),
        fontsize=8.0,
        fontweight="bold",
        color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#94a3b8", alpha=0.92),
    )

    ax.set_xlim(0, max_t)
    ax.set_ylim(0.75, 2.45)
    ax.set_xlabel("Simulation time (fs; full run = 300 fs)")
    ax.set_ylabel("Interatomic distance to proton (Angstrom)")
    ax.set_title("C. Real Chemical Reaction: Asp-His Proton Jump", pad=10)
    ax.legend(fontsize=7.3, loc="upper left")
    ax.grid(linestyle="--", alpha=0.4)
    ax.text(
        0.5,
        -0.18,
        f"Bond order confirms switch (0 -> 300 fs): N-H {ah['wiberg_nh_start']:.2f} -> {ah['wiberg_nh_end']:.2f}  |  "
        f"O-H {ah['wiberg_od2h_start']:.2f} -> {ah['wiberg_od2h_end']:.2f}",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=7.8,
        color="#334155",
    )

    fig.tight_layout(rect=[0, 0.04, 1, 0.90])
    out_path = ASSETS_DIR / "v021_bomd_benchmark_comparison.png"
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_sp2_overview(metrics: dict) -> Path:
    meta = metrics["metadata"]
    pts = metrics["sp2_scaling_curve"]
    orbs = np.array([e["orbitals"] for e in pts], dtype=float)
    f_ms = np.array([e["faer_solver_ms"] for e in pts], dtype=float)
    s8_ms = np.array([e["sp2_1e8_solver_ms"] for e in pts], dtype=float)
    s9_ms = np.array([e["sp2_1e9_solver_ms"] for e in pts], dtype=float)
    names = [e["label"] for e in pts]
    s4 = next(e for e in pts if e["stage"] == "S4")
    s5 = next(e for e in pts if e["stage"] == "S5")

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.6))
    fig.suptitle(
        f"How Solve Time Grows With Protein Length: Cubic O(N^3) Wall vs. Sparse O(N) SP2",
        fontsize=13.2,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.922,
        f"Real measurements across polyalanine helices from Ala_4 (43 atoms) to Ala_180 (1,803 atoms) | "
        f"versorc-math {meta['versorc_math_version']}, {meta['threads']} threads, zero throttling",
        ha="center",
        fontsize=9.1,
        color="#475569",
    )

    crossover_orbs = 1500.0

    # --- Panel A: Linear scale (makes the cubic explosion unmistakable) ---
    ax = axes[0]
    ax.axvspan(0, crossover_orbs, color="#f1f5f9", alpha=0.85, zorder=0)
    ax.axvspan(crossover_orbs, 4850, color="#ecfeff", alpha=0.70, zorder=0)
    ax.axvline(crossover_orbs, color="#334155", linestyle="--", linewidth=1.2, zorder=2)

    ax.plot(orbs, f_ms / 1000.0, marker="o", markersize=6.5, linewidth=2.4, color="#dc2626", label="Dense diagonalization (faer, O(N^3))")
    ax.plot(orbs, s8_ms / 1000.0, marker="s", markersize=6.0, linewidth=2.4, color="#0f766e", label="Sparse SP2 (tau=1e-8, O(N))")
    ax.plot(orbs, s9_ms / 1000.0, marker="^", markersize=5.8, linewidth=2.0, linestyle="--", color="#2563eb", label="Sparse SP2 (tau=1e-9, O(N))")

    ax.annotate(
        f"{f_ms[-1]/1000.0:.2f} s\n(cubic wall!)",
        xy=(orbs[-1], f_ms[-1] / 1000.0),
        xytext=(orbs[-1] - 1200, 8.6),
        ha="right",
        fontsize=8.3,
        fontweight="bold",
        color="#b91c1c",
        arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.0),
    )
    ax.annotate(
        f"{s8_ms[-1]/1000.0:.2f} s\n({f_ms[-1]/s8_ms[-1]:.1f}x faster)",
        xy=(orbs[-1], s8_ms[-1] / 1000.0),
        xytext=(orbs[-1] - 1050, s8_ms[-1] / 1000.0 + 2.1),
        ha="right",
        fontsize=8.4,
        fontweight="bold",
        color="#0f766e",
        arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.0),
    )
    ax.text(740, 12.15, "Small/medium:\ndense is faster", ha="center", va="top", fontsize=7.8, color="#475569")
    ax.text(3050, 12.15, "Large proteins (auto-switch >= 1,500 orb.):\nsparse SP2 avoids the O(N^3) wall", ha="center", va="top", fontsize=7.8, color="#0f766e", fontweight="bold")
    ax.set_xlim(0, 4850)
    ax.set_ylim(-0.3, 12.8)
    ax.set_xticks([orbs[1], orbs[2], orbs[3], orbs[4]])
    ax.set_xticklabels(["Ala_4-12\n(106-306)", f"Ala_35\n({int(orbs[2]):,})", f"Ala_90\n({int(orbs[3]):,})", f"Ala_180\n({int(orbs[4]):,})"], fontsize=7.8)
    ax.set_xlabel("Helix length (number of basis orbitals)")
    ax.set_ylabel("Time per single density solve (seconds, linear)")
    ax.set_title("A. Linear Scale — The Cubic Runtime Wall", pad=10)
    ax.legend(fontsize=7.9, loc="upper left", bbox_to_anchor=(0.01, 0.80))
    ax.grid(linestyle="--", alpha=0.4)

    # --- Panel B: Log-log scale (shows exact crossover & growth slope) ---
    ax = axes[1]
    ax.axvline(crossover_orbs, color="#334155", linestyle="--", linewidth=1.2, zorder=2)
    ax.loglog(orbs, f_ms, marker="o", markersize=6.5, linewidth=2.4, color="#dc2626", label="Dense diag. (faer, O(N^3))")
    ax.loglog(orbs, s8_ms, marker="s", markersize=6.0, linewidth=2.4, color="#0f766e", label="Sparse SP2 (tau=1e-8, O(N))")
    ax.loglog(orbs, s9_ms, marker="^", markersize=5.8, linewidth=2.0, linestyle="--", color="#2563eb", label="Sparse SP2 (tau=1e-9, O(N))")

    for o, nm, fv, sv in zip(orbs, names, f_ms, s8_ms):
        if nm in ("Ala_4", "Ala_35", "Ala_180"):
            ax.text(o, max(fv, sv) * 1.48, nm, ha="center", fontsize=7.8, color="#334155")
    ax.annotate(
        "Auto-switch\n~1,500 orb.",
        xy=(crossover_orbs, 260),
        xytext=(crossover_orbs * 0.42, 1600),
        fontsize=8.0,
        fontweight="bold",
        color="#334155",
        arrowprops=dict(arrowstyle="->", color="#334155", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#94a3b8", alpha=0.92),
    )

    ax.set_xlim(85, 5800)
    ax.set_ylim(1.0, 28000)
    ax.set_xlabel("Number of basis orbitals (log scale)")
    ax.set_ylabel("Time per single density solve (ms, log scale)")
    ax.set_title("B. Log-Log Scale — Crossover & Growth Rate", pad=10)
    ax.legend(fontsize=7.9, loc="lower right")
    ax.grid(which="both", linestyle="--", alpha=0.32)

    fig.text(
        0.5,
        0.015,
        f"Full converged SCF (14 iterations): Ala_90 {s4['faer_scf_ms']/1000:.1f} -> {s4['sp2_1e8_scf_ms']/1000:.1f} s "
        f"({s4['faer_scf_ms']/s4['sp2_1e8_scf_ms']:.2f}x, |dE|={s4['sp2_1e8_de_kcal_per_atom']:.2e} kcal/mol/at)  |  "
        f"Ala_180 {s5['faer_scf_ms']/1000:.1f} -> {s5['sp2_1e8_scf_ms']/1000:.1f} s "
        f"({s5['faer_scf_ms']/s5['sp2_1e8_scf_ms']:.2f}x, |dE|={s5['sp2_1e8_de_kcal_per_atom']:.2e} kcal/mol/at).",
        ha="center",
        va="bottom",
        fontsize=8.1,
        color="#334155",
    )

    fig.tight_layout(rect=[0, 0.052, 1, 0.90])
    out_path = ASSETS_DIR / "v021_sp2_scaling_and_parity.png"
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> int:
    _apply_style()
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((DATA_DIR / "v021_verified_metrics.json").read_text(encoding="utf-8"))
    qm_traj = _load_traj(DATA_DIR / "asp_his_d3zero_traj.csv")
    gmx_traj = _load_traj(DATA_DIR / "asp_his_gromacs_traj.csv")
    p1 = generate_bomd_overview(metrics, qm_traj, gmx_traj)
    p2 = generate_sp2_overview(metrics)
    print(f"Generated:\n  {p1}\n  {p2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
