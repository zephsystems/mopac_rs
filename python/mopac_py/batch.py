"""High-throughput molecule-parallel batch runners returning DataFrames or PyTorch tensors."""

from __future__ import annotations

from typing import Any, Iterable, Optional, Sequence, Tuple, Union

from . import _core
from .molecule import Molecule

BatchItem = Union[Molecule, _core.StructurePy, Tuple[Sequence[int], Sequence[Sequence[float]]]]


def _unpack_items(
    items: Sequence[BatchItem],
    default_charge: Optional[int],
    default_mult: Optional[Sequence[Optional[int]]],
) -> tuple[list[tuple[list[int], list[list[float]]]], list[int], Optional[list[Optional[int]]], list[Optional[Molecule]]]:
    raw_pairs: list[tuple[list[int], list[list[float]]]] = []
    charges: list[int] = []
    mults: list[Optional[int]] = []
    mol_refs: list[Optional[Molecule]] = []

    for idx, item in enumerate(items):
        if isinstance(item, Molecule):
            raw_pairs.append((item.atomic_numbers, item.coordinates))
            charges.append(item.charge if default_charge is None else int(default_charge))
            mults.append(
                default_mult[idx] if default_mult is not None else item.multiplicity
            )
            mol_refs.append(item)
        elif hasattr(item, "atomic_numbers") and hasattr(item, "coordinates"):
            z = [int(a) for a in item.atomic_numbers]
            coords = [[float(c[0]), float(c[1]), float(c[2])] for c in item.coordinates]
            raw_pairs.append((z, coords))
            charges.append(0 if default_charge is None else int(default_charge))
            mults.append(default_mult[idx] if default_mult is not None else None)
            mol_refs.append(None)
        else:
            z_seq, c_seq = item
            z = [int(a) for a in z_seq]
            coords = [[float(c[0]), float(c[1]), float(c[2])] for c in c_seq]
            raw_pairs.append((z, coords))
            charges.append(0 if default_charge is None else int(default_charge))
            mults.append(default_mult[idx] if default_mult is not None else None)
            mol_refs.append(None)

    has_mult = any(m is not None for m in mults)
    return raw_pairs, charges, (mults if has_mult else None), mol_refs


def _format_calc_records(
    raw_pairs: Sequence[tuple[list[int], list[list[float]]]],
    results: Sequence[_core.CalculationResult],
    mol_refs: Sequence[Optional[Molecule]],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx, (res, (z, _coords)) in enumerate(zip(results, raw_pairs)):
        m = mol_refs[idx]
        records.append(
            {
                "index": idx,
                "title": m.title if m is not None else f"mol_{idx}",
                "natoms": len(z),
                "converged": res.converged,
                "scf_iterations": res.scf_iterations,
                "total_energy_ev": res.total_energy_ev,
                "electronic_energy_ev": res.electronic_energy_ev,
                "nuclear_repulsion_ev": res.nuclear_repulsion_ev,
                "heat_of_formation_kcal": res.heat_of_formation_kcal,
                "dipole_magnitude_debye": res.dipole_debye[3],
                "homo_energy_ev": res.homo_energy_ev,
                "lumo_energy_ev": res.lumo_energy_ev,
                "homo_lumo_gap_ev": res.homo_lumo_gap_ev,
                "mulliken_charges": list(res.mulliken_charges),
                "gradients_ev_angstrom": [list(g) for g in res.gradients_ev_angstrom],
                "gradients_kcal_mol_angstrom": [list(g) for g in res.gradients_kcal_mol_angstrom],
            }
        )
    return records


def _format_opt_records(
    raw_pairs: Sequence[tuple[list[int], list[list[float]]]],
    results: Sequence[_core.OptimizationPyResult],
    mol_refs: Sequence[Optional[Molecule]],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx, (opt, (z, _coords)) in enumerate(zip(results, raw_pairs)):
        m = mol_refs[idx]
        records.append(
            {
                "index": idx,
                "title": m.title if m is not None else f"mol_{idx}",
                "natoms": len(z),
                "converged": opt.converged,
                "cycles": opt.cycles,
                "initial_energy_ev": opt.initial_energy_ev,
                "final_energy_ev": opt.final_energy_ev,
                "final_heat_of_formation_kcal": opt.final_heat_of_formation_kcal,
                "final_grad_rms_kcal_mol_angstrom": opt.final_grad_rms_kcal_mol_angstrom,
                "final_grad_max_kcal_mol_angstrom": opt.final_grad_max_kcal_mol_angstrom,
                "final_grad_rms_ev_angstrom": opt.final_grad_rms_ev_angstrom,
                "final_grad_max_ev_angstrom": opt.final_grad_max_ev_angstrom,
                "coordinates": [list(c) for c in opt.coordinates],
            }
        )
    return records


def _to_torch_or_pyg(
    raw_pairs: Sequence[tuple[list[int], list[list[float]]]],
    results: Sequence[_core.CalculationResult],
    *,
    pyg: bool = False,
) -> Any:
    try:
        import numpy as np
        import torch
    except ImportError as exc:
        raise ImportError(
            "Both `numpy` and `torch` are required when return_type is 'torch' or 'pyg'."
        ) from exc

    energies = torch.as_tensor(
        np.asarray([r.total_energy_ev for r in results], dtype=np.float64)
    )
    dhf = torch.as_tensor(
        np.asarray([r.heat_of_formation_kcal for r in results], dtype=np.float64)
    )
    dipoles = torch.as_tensor(
        np.asarray([r.dipole_debye for r in results], dtype=np.float64)
    )

    z_all: list[int] = []
    pos_all: list[list[float]] = []
    forces_all: list[list[float]] = []
    charges_all: list[float] = []
    batch_idx: list[int] = []
    for mol_i, ((z, coords), r) in enumerate(zip(raw_pairs, results)):
        z_all.extend(z)
        pos_all.extend(coords)
        forces_all.extend([-g[0], -g[1], -g[2]] for g in r.gradients_ev_angstrom)
        charges_all.extend(r.mulliken_charges)
        batch_idx.extend([mol_i] * len(z))

    z_tensor = torch.as_tensor(np.asarray(z_all, dtype=np.int64))
    pos_tensor = torch.as_tensor(np.asarray(pos_all, dtype=np.float64))
    forces_tensor = torch.as_tensor(np.asarray(forces_all, dtype=np.float64))
    q_tensor = torch.as_tensor(np.asarray(charges_all, dtype=np.float64))
    batch_tensor = torch.as_tensor(np.asarray(batch_idx, dtype=np.int64))

    payload = {
        "z": z_tensor,
        "pos": pos_tensor,
        "batch": batch_tensor,
        "energy_ev": energies,
        "heat_of_formation_kcal": dhf,
        "forces_ev_angstrom": forces_tensor,
        "mulliken_charges": q_tensor,
        "dipole_debye": dipoles,
    }

    if not pyg:
        return payload

    try:
        from torch_geometric.data import Batch, Data
    except ImportError:
        return payload

    data_list = []
    offset = 0
    for mol_i, ((z, _), r) in enumerate(zip(raw_pairs, results)):
        n = len(z)
        data_list.append(
            Data(
                z=z_tensor[offset : offset + n],
                pos=pos_tensor[offset : offset + n],
                y=energies[mol_i : mol_i + 1],
                forces=forces_tensor[offset : offset + n],
                charges=q_tensor[offset : offset + n],
            )
        )
        offset += n
    return Batch.from_data_list(data_list)


def calculate_batch(
    items: Sequence[BatchItem],
    *,
    method: Optional[str] = None,
    cosmo_eps: Optional[float] = None,
    alpb: bool = False,
    gb: bool = False,
    solvent_eps: float = 78.4,
    dispersion: Optional[str] = None,
    h_bonds: bool = False,
    use_nddo: bool = True,
    max_iter: int = 60,
    energy_tol_ev: float = 1e-7,
    density_tol: float = 1e-6,
    compute_gradients: bool = True,
    charges: Optional[Sequence[int]] = None,
    charge: Optional[int] = None,
    multiplicities: Optional[Sequence[Optional[int]]] = None,
    n_workers: Optional[int] = None,
    timeout_s: Optional[float] = None,
    return_type: str = "list",
) -> Any:
    """Evaluate a batch of molecules in parallel across molecules (Rayon, 1 thread/molecule).

    ``return_type`` may be ``"list"``, ``"pandas"``, ``"polars"``, ``"torch"``, or ``"pyg"``.
    """
    seq = list(items)
    if not seq:
        if return_type in ("pandas", "df"):
            import pandas as pd

            return pd.DataFrame()
        if return_type == "polars":
            import polars as pl

            return pl.DataFrame()
        return []

    raw_pairs, inferred_charges, inferred_mults, mol_refs = _unpack_items(
        seq, charge, multiplicities
    )
    eff_charges = list(charges) if charges is not None else inferred_charges

    first_mol = next((m for m in mol_refs if m is not None), None)
    eff_method = method if method is not None else (first_mol.method if first_mol else "PM6")
    eff_disp = dispersion if dispersion is not None else (first_mol.dispersion if first_mol else None)
    eff_hb = h_bonds or (first_mol.h_bonds if first_mol else False)

    results = _core.calculate_batch(
        raw_pairs,
        method=eff_method,
        cosmo_eps=cosmo_eps,
        alpb=alpb,
        gb=gb,
        solvent_eps=solvent_eps,
        dispersion=eff_disp,
        h_bonds=eff_hb,
        use_nddo=use_nddo,
        max_iter=max_iter,
        energy_tol_ev=energy_tol_ev,
        density_tol=density_tol,
        compute_gradients=compute_gradients,
        charges=eff_charges,
        multiplicities=inferred_mults,
        n_workers=n_workers,
        timeout_s=timeout_s,
    )

    for m, res in zip(mol_refs, results):
        if m is not None:
            m.last_result = res

    fmt = return_type.lower()
    if fmt == "list":
        return results
    if fmt in ("pandas", "df"):
        import pandas as pd

        return pd.DataFrame(_format_calc_records(raw_pairs, results, mol_refs))
    if fmt == "polars":
        import polars as pl

        return pl.DataFrame(_format_calc_records(raw_pairs, results, mol_refs))
    if fmt in ("torch", "pytorch"):
        return _to_torch_or_pyg(raw_pairs, results, pyg=False)
    if fmt in ("pyg", "torch_geometric"):
        return _to_torch_or_pyg(raw_pairs, results, pyg=True)
    raise ValueError(
        f"Unsupported return_type {return_type!r} (expected 'list', 'pandas', 'polars', 'torch', 'pyg')"
    )


def optimize_batch(
    items: Sequence[BatchItem],
    *,
    method: Optional[str] = None,
    max_cycles: int = 100,
    grad_rms_tol: float = 1.0,
    grad_max_tol: float = 2.0,
    cosmo_eps: Optional[float] = None,
    alpb: bool = False,
    gb: bool = False,
    solvent_eps: float = 78.4,
    dispersion: Optional[str] = None,
    h_bonds: bool = False,
    use_nddo: bool = True,
    charges: Optional[Sequence[int]] = None,
    charge: Optional[int] = None,
    multiplicities: Optional[Sequence[Optional[int]]] = None,
    n_workers: Optional[int] = None,
    timeout_s: Optional[float] = None,
    inplace: bool = True,
    return_type: str = "list",
) -> Any:
    """Optimize a batch of molecules in parallel across molecules (Rayon, 1 thread/molecule)."""
    seq = list(items)
    if not seq:
        if return_type in ("pandas", "df"):
            import pandas as pd

            return pd.DataFrame()
        if return_type == "polars":
            import polars as pl

            return pl.DataFrame()
        return "" if return_type == "sdf" else []

    raw_pairs, inferred_charges, inferred_mults, mol_refs = _unpack_items(
        seq, charge, multiplicities
    )
    eff_charges = list(charges) if charges is not None else inferred_charges

    first_mol = next((m for m in mol_refs if m is not None), None)
    eff_method = method if method is not None else (first_mol.method if first_mol else "PM6")
    eff_disp = dispersion if dispersion is not None else (first_mol.dispersion if first_mol else None)
    eff_hb = h_bonds or (first_mol.h_bonds if first_mol else False)

    results = _core.optimize_batch(
        raw_pairs,
        method=eff_method,
        max_cycles=max_cycles,
        grad_rms_tol=grad_rms_tol,
        grad_max_tol=grad_max_tol,
        cosmo_eps=cosmo_eps,
        alpb=alpb,
        gb=gb,
        solvent_eps=solvent_eps,
        dispersion=eff_disp,
        h_bonds=eff_hb,
        use_nddo=use_nddo,
        charges=eff_charges,
        multiplicities=inferred_mults,
        n_workers=n_workers,
        timeout_s=timeout_s,
    )

    if inplace:
        for m, opt in zip(mol_refs, results):
            if m is not None:
                m.coordinates = [list(c) for c in opt.coordinates]
                m.method = eff_method
                m.dispersion = eff_disp
                m.h_bonds = eff_hb
                m.use_nddo = use_nddo
                m.last_result = opt

    fmt = return_type.lower()
    if fmt == "list":
        return results
    if fmt in ("pandas", "df"):
        import pandas as pd

        return pd.DataFrame(_format_opt_records(raw_pairs, results, mol_refs))
    if fmt == "polars":
        import polars as pl

        return pl.DataFrame(_format_opt_records(raw_pairs, results, mol_refs))
    if fmt == "sdf":
        from .io import to_sdf

        export_mols = []
        for idx, ((z, _), opt) in enumerate(zip(raw_pairs, results)):
            if mol_refs[idx] is not None:
                m = mol_refs[idx]
                assert m is not None
                if not inplace:
                    m = m.copy()
                    m.coordinates = [list(c) for c in opt.coordinates]
                    m.last_result = opt
                export_mols.append(m)
            else:
                m = Molecule(z, opt.coordinates, charge=eff_charges[idx], method=eff_method)
                m.last_result = opt
                export_mols.append(m)
        return to_sdf(export_mols)
    raise ValueError(
        f"Unsupported return_type {return_type!r} (expected 'list', 'pandas', 'polars', 'sdf')"
    )


__all__ = ("calculate_batch", "optimize_batch")
