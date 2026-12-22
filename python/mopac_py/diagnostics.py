"""Hardware diagnostics, Colab/Jupyter transparency, chemical guardrails, and method catalog."""

from __future__ import annotations

import importlib.util
import os
import sys
import warnings
from collections import Counter
from typing import Iterable, Optional, Sequence

from . import _core

ELEMENT_SYMBOLS: dict[int, str] = {
    1: "H", 2: "He", 3: "Li", 4: "Be", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 10: "Ne",
    11: "Na", 12: "Mg", 13: "Al", 14: "Si", 15: "P", 16: "S", 17: "Cl", 18: "Ar",
    19: "K", 20: "Ca", 21: "Sc", 22: "Ti", 23: "V", 24: "Cr", 25: "Mn", 26: "Fe",
    27: "Co", 28: "Ni", 29: "Cu", 30: "Zn", 31: "Ga", 32: "Ge", 33: "As", 34: "Se",
    35: "Br", 36: "Kr", 37: "Rb", 38: "Sr", 47: "Ag", 48: "Cd", 49: "In", 50: "Sn",
    51: "Sb", 52: "Te", 53: "I", 54: "Xe", 78: "Pt", 79: "Au", 80: "Hg", 82: "Pb",
}

SYMBOL_TO_Z: dict[str, int] = {sym.upper(): z for z, sym in ELEMENT_SYMBOLS.items()}
SYMBOL_TO_Z.update({"D": 1, "T": 1})

# Standard main-group + common bio-ion valence electron counts used by NDDO / PM6 / PM7.
NEUTRAL_VALENCE_ELECTRONS: dict[int, int] = {
    1: 1, 3: 1, 4: 2, 5: 3, 6: 4, 7: 5, 8: 6, 9: 7,
    11: 1, 12: 2, 13: 3, 14: 4, 15: 5, 16: 6, 17: 7,
    19: 1, 20: 2, 30: 12, 31: 3, 32: 4, 33: 5, 34: 6, 35: 7,
    48: 12, 50: 4, 51: 5, 52: 6, 53: 7,
}


def format_chemical_formula(atomic_numbers: Sequence[int]) -> str:
    """Return Hill-system molecular formula string (e.g., ``C9H8O4``)."""
    counts = Counter(ELEMENT_SYMBOLS.get(int(z), f"Z{int(z)}") for z in atomic_numbers)
    parts: list[str] = []
    if "C" in counts:
        n_c = counts.pop("C")
        parts.append("C" if n_c == 1 else f"C{n_c}")
        if "H" in counts:
            n_h = counts.pop("H")
            parts.append("H" if n_h == 1 else f"H{n_h}")
    for sym in sorted(counts):
        n = counts[sym]
        parts.append(sym if n == 1 else f"{sym}{n}")
    return "".join(parts)


def system_info(print_report: bool = False) -> dict:
    """Return CPU SIMD/threading, universal GPU (CUDA/Vulkan), Versor backend, and environment diagnostics."""
    cpu = _core.cpu_info()
    gpu_ok = bool(_core.is_gpu_available())
    gpu = _core.gpu_device_info() if gpu_ok else None
    versor = bool(_core.has_versor_backend())
    active_threads = int(_core.get_num_threads())

    in_colab = bool(os.environ.get("COLAB_RELEASE_TAG") or "google.colab" in sys.modules)
    in_notebook = "ipykernel" in sys.modules or in_colab
    optional_pkgs = {
        name: (importlib.util.find_spec(mod) is not None)
        for name, mod in (
            ("numpy", "numpy"),
            ("rdkit", "rdkit"),
            ("pandas", "pandas"),
            ("polars", "polars"),
            ("torch", "torch"),
            ("torch_geometric", "torch_geometric"),
            ("biopython", "Bio"),
            ("ase", "ase"),
            ("matplotlib", "matplotlib"),
            ("rich", "rich"),
        )
    }

    if gpu_ok and gpu is not None:
        backend_label = gpu.get("backend", "GPU")
        active_backend = (
            f"CPU SIMD ({cpu.get('simd_features', ['scalar'])}, {active_threads} threads) + "
            f"{backend_label} GPU ({gpu.get('device_name', 'unknown')})"
        )
    else:
        active_backend = (
            f"CPU SIMD ({cpu.get('simd_features', ['scalar'])}, {active_threads} threads; GPU unavailable)"
        )

    info = {
        "version": getattr(_core, "__version__", "0.2.1"),
        "active_backend": active_backend,
        "cpu": cpu,
        "gpu_available": gpu_ok,
        "gpu": gpu,
        "active_threads": active_threads,
        "versor_enabled": versor,
        "in_colab": in_colab,
        "in_notebook": in_notebook,
        "optional_packages": optional_pkgs,
    }

    if print_report:
        if gpu:
            gpu_summary = (
                f"{gpu.get('backend', 'GPU')}: {gpu.get('device_name')} "
                f"({gpu.get('memory_architecture', 'unknown')}, fp64={gpu.get('supports_float64')})"
            )
            all_devs = gpu.get("available_devices") or []
            devs_line = (
                "  GPU devices    : "
                + ", ".join(
                    f"[{d.get('backend')}] {d.get('device_name')} ({d.get('memory_tier')})"
                    for d in all_devs
                )
                if all_devs
                else None
            )
        else:
            gpu_summary = "Not detected (CPU SIMD active)"
            devs_line = None

        lines = [
            f"mopac_py {info['version']} Hardware & Backend Diagnostics",
            f"  Active backend : {active_backend}",
            f"  CPU            : {cpu.get('arch')} | SIMD={cpu.get('simd_features')} | logical_cpus={cpu.get('logical_cpus')}",
            f"  GPU            : {gpu_summary}",
        ]
        if devs_line:
            lines.append(devs_line)
        lines.extend(
            [
                f"  Versor backend : {'enabled' if versor else 'disabled'}",
                f"  Environment    : {'Google Colab' if in_colab else ('Jupyter' if in_notebook else 'Python CLI')}",
                "  Bridges ready  : "
                + ", ".join(k for k, v in optional_pkgs.items() if v),
            ]
        )
        print("\n".join(lines))

    return info


def validate_protein_structure(
    atomic_numbers: Sequence[int],
    coordinates: Optional[Sequence[Sequence[float]]] = None,
    charge: int = 0,
    emit_warning: bool = True,
    strict_parity: bool = False,
) -> dict:
    """Validate macromolecular/PDB inputs for missing hydrogens and closed-shell electron parity."""
    natoms = len(atomic_numbers)
    n_h = sum(1 for z in atomic_numbers if int(z) == 1)
    n_heavy = natoms - n_h

    missing_hydrogens = n_heavy >= 15 and n_h == 0
    if missing_hydrogens and emit_warning:
        warnings.warn(
            f"This PDB/structure appears to have no hydrogens (0 H across {n_heavy} heavy atoms). "
            "Add explicit hydrogens with pdbfixer or obabel before running MOZYME/QM.",
            UserWarning,
            stacklevel=2,
        )

    valence_sum: Optional[int] = 0
    for z in atomic_numbers:
        v = NEUTRAL_VALENCE_ELECTRONS.get(int(z))
        if v is None:
            valence_sum = None
            break
        assert valence_sum is not None
        valence_sum += v

    net_electrons: Optional[int] = None
    even_electrons: Optional[bool] = None
    if valence_sum is not None:
        net_electrons = valence_sum - int(charge)
        even_electrons = net_electrons > 0 and (net_electrons % 2 == 0)
        if not even_electrons:
            msg = (
                f"Odd or non-positive valence electron count ({net_electrons} with charge={charge}) "
                f"across {natoms} atoms. Closed-shell RHF / MOZYME requires an even number of electrons; "
                "set explicit charge=... (for example protonation states) or use UHF for open-shell radicals."
            )
            if strict_parity:
                raise ValueError(msg)
            if emit_warning:
                warnings.warn(msg, UserWarning, stacklevel=2)

    close_contacts = 0
    if coordinates is not None and len(coordinates) == natoms and natoms <= 1500:
        for i in range(natoms):
            xi, yi, zi = coordinates[i]
            for j in range(i + 1, natoms):
                dx = xi - coordinates[j][0]
                dy = yi - coordinates[j][1]
                dz = zi - coordinates[j][2]
                if dx * dx + dy * dy + dz * dz < 0.25:  # < 0.5 A
                    close_contacts += 1
        if close_contacts > 0 and emit_warning:
            warnings.warn(
                f"Detected {close_contacts} severe interatomic overlap(s) (< 0.5 A) in input coordinates.",
                UserWarning,
                stacklevel=2,
            )

    return {
        "natoms": natoms,
        "n_hydrogens": n_h,
        "n_heavy": n_heavy,
        "missing_hydrogens": missing_hydrogens,
        "net_valence_electrons": net_electrons,
        "even_electrons": even_electrons,
        "close_contacts": close_contacts,
    }


_CATALOG_SPEC: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Semiempirical Hamiltonians & Corrections",
        (
            "Methods: PM7 (auto PM7 H-bond + dispersion), PM6, PM6-D3H4, PM3, AM1, RM1, MNDO",
            "Dispersion: 'D3-ZERO' / 'PM6-D3H4' / 'D3H4', 'D3-BJ', 'PM7', 'PM6-DH+', 'NONE'",
            "Solvation: cosmo_eps=<float> (COSMO), alpb=True / gb=True (ALPB/GBSA, solvent_eps=78.4)",
            "QM/MM embedding: external_charges=[[x, y, z, q], ...] (Dewar-Klopman damped point charges)",
        ),
    ),
    (
        "Chainable Object API (mopac_py.Molecule / System)",
        (
            "from_smiles(smiles, add_hs=True, optimize_ff='MMFF94', method='PM6') -> Molecule [CPU, lazy rdkit]",
            "from_rdkit(mol) / to_rdkit(mol, inplace=False) [CPU, lazy rdkit]",
            "from_pdb(path, charge=0) / fetch_pdb(pdb_id, charge=0) / from_biopython(struct) [CPU]",
            "from_xyz(path) / from_ase(atoms) / to_sdf(mols, path=None) / to_xyz(mol, path=None) [CPU]",
            "Raw loaders: load_pdb(path) / load_xyz(path) / load_structure(path) -> StructurePy [CPU]",
            "mol.optimize(tight=False, method=..., dispersion=..., verbose=False) -> OptimizationPyResult [CPU]",
            "mol.single_point(cosmo_eps=..., alpb=..., use_gpu=False) -> CalculationResult [CPU / GPU monopole]",
            "mol.frequencies(temperature_k=298.15, custom_masses=...) -> VibrationalResultPy [CPU]",
            "mol.mozyme(charge=..., validate=True) / mol.select_qm_region(center, radius_angstrom=5.0) [CPU]",
            "mol.am1_bcc() / mol.esp_charges() / mol.bond_orders() / mol.meci() / mol.uv_vis_spectrum() [CPU]",
        ),
    ),
    (
        "Core Functional Solvers & Cached Wavefunctions",
        (
            "calculate(z, coords, method='PM6', use_nddo=True, use_gpu=False, charge=None, uhf=None) [CPU; GPU monopole if use_nddo=False]",
            "optimize(z, coords, method='PM6', max_cycles=100, grad_rms_tol=1.0, charge=None) [CPU]",
            "transition_state(z, coords, method='PM6', trust_radius=0.1, target_mode=None) [CPU]",
            "frequencies(z, coords, method='PM6', step_size_angstrom=0.005, charge=0, verbose=False) [CPU]",
            "irc(z, coords, step_size=..., direction='both') / saddle(z, r_coords, p_coords) / drc(...) [CPU]",
            "bomd(z=..., coords=..., input_path=..., ensemble='nvt_csvr', dt_fs=0.5, steps=..., dcd_path=...) [CPU]",
            "MOZYME: mozyme(z, coords, method='PM6', charge=0, cutoff_distance=8.5, verbose=False) [CPU]",
            "am1_bcc(z, coords, method='AM1', charge=0) / esp_charges(z, coords, net_charge=0.0) / bond_orders(z, coords) [CPU]",
            "meci(z, coords, active_orbitals=2, target_root=1) / uv_vis_spectrum(z, coords, active_orbitals=2) [CPU]",
            "polarizability(z, coords, field_step_au=0.002) / pbc(z, coords, tv, k_grid=...) / pbc_solrot(z, coords, tv) [CPU]",
            "QuantumSession(z, coords, method='PM6', ...) -> single SCF reused across calculate/esp/bonds/cubes/meci [CPU]",
            "MopacCalculator(method='PM6', ...) -> reusable ASE-style configuration wrapper [CPU]",
        ),
    ),
    (
        "High-Throughput Batch & ML Bridges",
        (
            "calculate_batch(items, n_workers=None, return_type='list'|'pandas'|'polars'|'torch'|'pyg') [CPU Rayon, 1 thread/mol]",
            "optimize_batch(items, n_workers=None, return_type='list'|'pandas'|'polars'|'sdf') [CPU Rayon, 1 thread/mol]",
            "MopacPotential(method='PM6', ...)(z_tensor, coords_tensor) [CPU PyTorch autograd wrapper]",
            "MopacEnergyFunction.apply(z_tensor, coords_tensor, ...) / MopacASECalculator(method='PM6') [CPU]",
        ),
    ),
    (
        "GPU Compute, 3D Volumetrics & Exporters",
        (
            "compute_coulomb_matrix_gpu(z, coords, method='AM1', fp32=False, allow_cpu_fallback=False) [CUDA/Vulkan + opt CPU]",
            "generate_orbital_cube(z, coords, orbital='HOMO', resolution_angstrom=0.25, use_gpu=False) [CUDA/Vulkan FP32 or CPU]",
            "generate_density_cube(z, coords, resolution_angstrom=0.25, use_gpu=False) [CUDA/Vulkan FP32 or CPU]",
            "generate_cubes_bundle(z, coords, orbitals=['HOMO','LUMO'], output_dir=None, use_gpu=False) [CUDA/Vulkan FP32 or CPU]",
            "export_sdf / export_trajectory_xyz / export_molstar_pdb / export_mmcif_with_charges [CPU]",
            "export_mvs_session / export_mvs_trajectory_scene (dcd|xtc|trr) [CPU]",
            "plot(obj, kind=None) / plot_3d(obj) / view_3d(obj, cube_data=..., show_charges=False) [Matplotlib / lazy py3Dmol]",
        ),
    ),
    (
        "Hardware Transparency, Control & Guardrails",
        (
            "system_info(print_report=False) / cpu_info() / is_gpu_available() / gpu_device_info() / has_versor_backend()",
            "set_num_threads(n) / get_num_threads() / validate_protein_structure(z, coords, charge=0) / catalog(print_tree=True)",
            "Controls: verbose=True (flushed stdout), callback=fn(dict)->bool, timeout_s=..., real Ctrl+C via py.check_signals()",
            "Explicit units on OptimizationPyResult & TransitionStatePyResult: *_kcal_mol_angstrom and *_ev_angstrom",
        ),
    ),
)


def _render_ascii_tree() -> str:
    lines = ["mopac_py Method & API Tree"]
    n_groups = len(_CATALOG_SPEC)
    for g_idx, (group, items) in enumerate(_CATALOG_SPEC):
        last_g = g_idx == n_groups - 1
        branch = "└──" if last_g else "├──"
        prefix = "    " if last_g else "│   "
        lines.append(f"{branch} {group}")
        for i_idx, item in enumerate(items):
            sub_branch = "└──" if i_idx == len(items) - 1 else "├──"
            lines.append(f"{prefix}{sub_branch} {item}")
    return "\n".join(lines)


def catalog(print_tree: bool = True) -> str:
    """Render and optionally print a static capability tree of ``mopac_py`` (Jupyter/Colab friendly)."""
    rendered = _render_ascii_tree()
    try:
        import io
        from rich.console import Console
        from rich.tree import Tree

        try:
            from rich.markup import escape as _escape
        except ImportError:
            _escape = lambda s: s  # noqa: E731

        tree = Tree("[bold cyan]mopac_py Method & API Tree[/bold cyan]")
        for group, items in _CATALOG_SPEC:
            node = tree.add(f"[bold]{_escape(group)}[/bold]")
            for item in items:
                node.add(_escape(item))
        buf = io.StringIO()
        Console(file=buf, force_terminal=False, color_system=None, width=108).print(tree)
        rendered = buf.getvalue().rstrip()
    except ImportError:
        pass

    if print_tree:
        print(rendered)
    return rendered


__all__: Iterable[str] = (
    "ELEMENT_SYMBOLS",
    "NEUTRAL_VALENCE_ELECTRONS",
    "SYMBOL_TO_Z",
    "catalog",
    "format_chemical_formula",
    "system_info",
    "validate_protein_structure",
)
