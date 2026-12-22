#!/usr/bin/env python3
"""Fetch or load a PDB/XYZ structure, validate protons/charge, optionally minimize, and run BOMD.

Note on hydrogens:
    Semi-empirical quantum MD (PM6 / PM6-D3H4 / PM7) explicitly requires hydrogen atoms.
    Do NOT strip protons from a PDB before running QM BOMD. If an experimental crystal PDB
    contains no hydrogens (0 H), add them first with an external tool such as:
        pdbfixer input.pdb --add-residues --add-atoms=all --ph=7.0 --output=prepared.pdb
    or:
        obabel input.pdb -O prepared.pdb -p 7.0
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import mopac_py


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="End-to-end PDB/XYZ -> validation -> optional minimization -> BOMD workflow using mopac_py."
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--pdb-id", help="4-letter RCSB PDB ID to download (e.g., 1L2Y, 1CRN).")
    src.add_argument("--input", help="Local .pdb, .ent, or .xyz/.extxyz structure path.")
    p.add_argument("--charge", type=int, default=0, help="Net formal charge (default: 0).")
    p.add_argument("--method", default="PM6", help="Hamiltonian: PM6, PM7, AM1, PM3, RM1, MNDO.")
    p.add_argument("--dispersion", default="PM6-D3H4", help="Dispersion correction (default: PM6-D3H4; use NONE for PM7).")
    p.add_argument("--solvation", choices=["vac", "alpb", "cosmo"], default="alpb", help="Implicit solvent model.")
    p.add_argument("--eps", type=float, default=78.4, help="Dielectric constant for ALPB/COSMO (default: 78.4).")
    p.add_argument("--optimize", action="store_true", help="Run L-BFGS pre-minimization before BOMD.")
    p.add_argument("--opt-cycles", type=int, default=100, help="Max L-BFGS cycles when --optimize is enabled.")
    p.add_argument("--steps", type=int, default=200, help="Number of BOMD steps (default: 200).")
    p.add_argument("--dt-fs", type=float, default=0.5, help="BOMD timestep in fs (default: 0.5).")
    p.add_argument("--temp-k", type=float, default=300.0, help="Target temperature in K (default: 300.0).")
    p.add_argument("--ensemble", choices=["nvt_csvr", "nve"], default="nvt_csvr", help="MD ensemble.")
    p.add_argument("--extrapolation", default="subspace:3", help="Density predictor (default: subspace:3; supported: none, warm, xl3, xl5, subspace[:N]).")
    p.add_argument("--record-every", type=int, default=2, help="Frame recording interval in steps.")
    p.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="Thread cap (default: 50% logical CPUs).")
    p.add_argument("--out-dir", default="pdb_bomd_out", help="Output directory for trajectories.")
    p.add_argument("--no-md", action="store_true", help="Only validate (and optionally optimize); skip BOMD.")
    return p


def main() -> int:
    args = _build_parser().parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mopac_py.system_info(print_report=True)

    if args.pdb_id:
        print(f"\nFetching RCSB PDB {args.pdb_id.upper()}...")
        mol = mopac_py.fetch_pdb(args.pdb_id, charge=args.charge, method=args.method, validate=False)
        stem = args.pdb_id.upper()
    else:
        in_path = Path(args.input)
        if not in_path.exists():
            print(f"Error: input file not found: {in_path}", file=sys.stderr)
            return 2
        stem = in_path.stem
        if in_path.suffix.lower() in {".xyz", ".extxyz"}:
            mol = mopac_py.from_xyz(str(in_path), charge=args.charge, method=args.method)
        else:
            mol = mopac_py.from_pdb(str(in_path), charge=args.charge, method=args.method, validate=False)

    report = mopac_py.validate_protein_structure(
        mol.atomic_numbers, mol.coordinates, charge=args.charge, emit_warning=True
    )
    print(
        f"\nStructure: {stem} ({mol.formula}) | atoms={report['natoms']} "
        f"(H={report['n_hydrogens']}, heavy={report['n_heavy']}) | "
        f"valence_e-={report['net_valence_electrons']} | even={report['even_electrons']} | "
        f"close_contacts={report['close_contacts']}"
    )

    if report["missing_hydrogens"]:
        print(
            "\nAborting before QM calculation: no hydrogens detected.\n"
            "Keep/add explicit protons for quantum MD using an external tool:\n"
            "  pdbfixer <in.pdb> --add-residues --add-atoms=all --ph=7.0 --output=<prep.pdb>\n"
            "  obabel <in.pdb> -O <prep.pdb> -p 7.0",
            file=sys.stderr,
        )
        return 3

    disp = None if args.dispersion.upper() == "NONE" else args.dispersion
    if args.method.upper() == "PM7" and disp is None:
        disp = "PM7"
    alpb = args.solvation == "alpb"
    cosmo_eps = args.eps if args.solvation == "cosmo" else None
    mol.set_level(method=args.method, dispersion=disp, alpb=alpb, cosmo_eps=cosmo_eps, solvent_eps=args.eps)

    if args.optimize:
        print(f"\nRunning L-BFGS pre-minimization (max_cycles={args.opt_cycles}, threads={args.threads})...")
        opt = mol.optimize(max_cycles=args.opt_cycles, verbose=True, n_threads=args.threads)
        print(
            f"Optimization done: converged={opt.converged}, cycles={opt.cycles}, "
            f"HOF={opt.final_heat_of_formation_kcal:.3f} kcal/mol, "
            f"grad_rms={opt.final_grad_rms_kcal_mol_angstrom:.4f} kcal/(mol*A)"
        )
        opt_xyz = out_dir / f"{stem}_minimized.xyz"
        mopac_py.to_xyz(mol, path=str(opt_xyz), comment=f"{stem} minimized with {args.method}")
        print(f"Saved minimized geometry: {opt_xyz}")

    if args.no_md:
        return 0

    dcd_path = out_dir / f"{stem}_bomd.dcd"
    extxyz_path = out_dir / f"{stem}_bomd.extxyz"
    print(
        f"\nRunning BOMD: {args.steps} steps x {args.dt_fs} fs | ensemble={args.ensemble} ({args.temp_k} K) "
        f"| solvation={args.solvation} | dispersion={disp} | threads={args.threads}"
    )
    res = mol.bomd(
        total_steps=args.steps,
        dt_fs=args.dt_fs,
        ensemble=args.ensemble,
        temperature_k=args.temp_k,
        recording_interval=args.record_every,
        density_extrapolation=args.extrapolation,
        verbose=True,
        n_threads=args.threads,
        dcd_path=str(dcd_path),
        extxyz_path=str(extxyz_path),
        update_coords=True,
    )
    print(
        f"\nBOMD completed: frames={len(res.frames)}, mean_SCF={res.mean_scf_iterations:.2f}, "
        f"avg_T={res.average_temperature_k:.2f} K, max_drift={res.max_energy_drift_ev * 1000.0 / mol.natoms:.4f} meV/atom"
    )
    print(f"Trajectories saved: {dcd_path} and {extxyz_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
