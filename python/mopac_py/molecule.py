"""Chainable stateful Molecule / System API preserving coordinates and theory settings."""

from __future__ import annotations

import copy
import math
import warnings
from typing import Any, Callable, Iterable, Optional, Sequence, Union

from . import _core
from .diagnostics import ELEMENT_SYMBOLS, format_chemical_formula, validate_protein_structure
from .results import render_html_card


def _normalize_coords(coords: Sequence[Sequence[float]]) -> list[list[float]]:
    out: list[list[float]] = []
    for c in coords:
        if len(c) != 3:
            raise ValueError(f"Each coordinate row must have length 3, got {len(c)}")
        out.append([float(c[0]), float(c[1]), float(c[2])])
    return out


class Molecule:
    """Mutable quantum-chemistry molecular system with zero-boilerplate method chaining.

    Tracks ``atomic_numbers``, ``coordinates``, ``charge``, ``multiplicity``, solvation/dispersion
    defaults, optional QM/MM external charges, and residue metadata across optimizations and
    downstream property calculations.
    """

    def __init__(
        self,
        atomic_numbers: Sequence[int],
        coordinates: Sequence[Sequence[float]],
        *,
        charge: int = 0,
        multiplicity: Optional[int] = None,
        method: str = "PM6",
        dispersion: Optional[str] = None,
        h_bonds: bool = False,
        use_nddo: bool = True,
        cosmo_eps: Optional[float] = None,
        alpb: bool = False,
        gb: bool = False,
        solvent_eps: float = 78.4,
        external_charges: Optional[Sequence[Sequence[float]]] = None,
        title: str = "",
        atom_names: Optional[Sequence[Optional[str]]] = None,
        residue_names: Optional[Sequence[Optional[str]]] = None,
        chain_ids: Optional[Sequence[Optional[str]]] = None,
        residue_seqs: Optional[Sequence[Optional[int]]] = None,
        _rdkit_mol: Any = None,
        _source_pdb: Optional[str] = None,
    ) -> None:
        self.atomic_numbers: list[int] = [int(z) for z in atomic_numbers]
        self.coordinates: list[list[float]] = _normalize_coords(coordinates)
        if len(self.atomic_numbers) != len(self.coordinates):
            raise ValueError(
                f"atomic_numbers length ({len(self.atomic_numbers)}) != coordinates length ({len(self.coordinates)})"
            )
        if not self.atomic_numbers:
            raise ValueError("Molecule cannot be empty")

        self.charge: int = int(charge)
        self.multiplicity: Optional[int] = None if multiplicity is None else int(multiplicity)
        self.method: str = str(method)
        self.dispersion: Optional[str] = dispersion
        self.h_bonds: bool = bool(h_bonds)
        self.use_nddo: bool = bool(use_nddo)
        self.cosmo_eps: Optional[float] = None if cosmo_eps is None else float(cosmo_eps)
        self.alpb: bool = bool(alpb)
        self.gb: bool = bool(gb)
        self.solvent_eps: float = float(solvent_eps)
        self.external_charges: Optional[list[list[float]]] = (
            None
            if external_charges is None
            else [[float(v) for v in row] for row in external_charges]
        )
        self.title: str = str(title)
        self.atom_names: Optional[list[Optional[str]]] = list(atom_names) if atom_names is not None else None
        self.residue_names: Optional[list[Optional[str]]] = list(residue_names) if residue_names is not None else None
        self.chain_ids: Optional[list[Optional[str]]] = list(chain_ids) if chain_ids is not None else None
        self.residue_seqs: Optional[list[Optional[int]]] = list(residue_seqs) if residue_seqs is not None else None
        self._rdkit_mol = _rdkit_mol
        self._source_pdb = _source_pdb
        self.last_result: Any = None
        self._last_opt_grad_rms: Optional[float] = None
        self._last_opt_coords: Optional[list[list[float]]] = None

    @property
    def natoms(self) -> int:
        return len(self.atomic_numbers)

    @property
    def symbols(self) -> list[str]:
        return [ELEMENT_SYMBOLS.get(z, f"Z{z}") for z in self.atomic_numbers]

    @property
    def formula(self) -> str:
        return format_chemical_formula(self.atomic_numbers)

    def copy(self) -> Molecule:
        return copy.deepcopy(self)

    def set_level(
        self,
        *,
        method: Optional[str] = None,
        dispersion: Optional[str] = None,
        h_bonds: Optional[bool] = None,
        use_nddo: Optional[bool] = None,
        cosmo_eps: Optional[float] = None,
        alpb: Optional[bool] = None,
        gb: Optional[bool] = None,
        solvent_eps: Optional[float] = None,
        charge: Optional[int] = None,
        multiplicity: Optional[int] = None,
    ) -> Molecule:
        """Update remembered level-of-theory defaults on this Molecule and return ``self``."""
        if method is not None:
            self.method = str(method)
        if dispersion is not None:
            self.dispersion = dispersion
        if h_bonds is not None:
            self.h_bonds = bool(h_bonds)
        if use_nddo is not None:
            self.use_nddo = bool(use_nddo)
        if cosmo_eps is not None:
            self.cosmo_eps = float(cosmo_eps)
        if alpb is not None:
            self.alpb = bool(alpb)
        if gb is not None:
            self.gb = bool(gb)
        if solvent_eps is not None:
            self.solvent_eps = float(solvent_eps)
        if charge is not None:
            self.charge = int(charge)
        if multiplicity is not None:
            self.multiplicity = int(multiplicity)
        return self

    # --- Alternate constructors (lazy I/O delegation) ---

    @classmethod
    def from_structure(
        cls,
        structure: _core.StructurePy,
        *,
        charge: int = 0,
        multiplicity: Optional[int] = None,
        method: str = "PM6",
        validate: bool = True,
    ) -> Molecule:
        if validate:
            validate_protein_structure(
                structure.atomic_numbers,
                structure.coordinates,
                charge=charge,
                emit_warning=True,
            )
        return cls(
            structure.atomic_numbers,
            structure.coordinates,
            charge=charge,
            multiplicity=multiplicity,
            method=method,
            title=structure.title,
            atom_names=structure.atom_names,
            residue_names=structure.residue_names,
            chain_ids=structure.chain_ids,
            residue_seqs=structure.residue_seqs,
            _source_pdb=structure.source_pdb,
        )

    @classmethod
    def from_smiles(cls, smiles: str, **kwargs: Any) -> Molecule:
        from . import io

        return io.from_smiles(smiles, **kwargs)

    @classmethod
    def from_rdkit(cls, mol: Any, **kwargs: Any) -> Molecule:
        from . import io

        return io.from_rdkit(mol, **kwargs)

    @classmethod
    def from_pdb(cls, path: str, **kwargs: Any) -> Molecule:
        from . import io

        return io.from_pdb(path, **kwargs)

    @classmethod
    def fetch_pdb(cls, pdb_id: str, **kwargs: Any) -> Molecule:
        from . import io

        return io.fetch_pdb(pdb_id, **kwargs)

    @classmethod
    def from_biopython(cls, structure: Any, **kwargs: Any) -> Molecule:
        from . import io

        return io.from_biopython(structure, **kwargs)

    @classmethod
    def from_xyz(cls, path: str, **kwargs: Any) -> Molecule:
        from . import io

        return io.from_xyz(path, **kwargs)

    @classmethod
    def from_ase(cls, atoms: Any, **kwargs: Any) -> Molecule:
        from . import io

        return io.from_ase(atoms, **kwargs)

    # --- Solvers & workflows ---

    def optimize(
        self,
        *,
        method: Optional[str] = None,
        max_cycles: Optional[int] = None,
        grad_rms_tol: Optional[float] = None,
        grad_max_tol: Optional[float] = None,
        tight: bool = False,
        use_nddo: Optional[bool] = None,
        cosmo_eps: Optional[float] = None,
        uhf: Optional[bool] = None,
        multiplicity: Optional[int] = None,
        charge: Optional[int] = None,
        dispersion: Optional[str] = None,
        h_bonds: Optional[bool] = None,
        alpb: Optional[bool] = None,
        gb: Optional[bool] = None,
        solvent_eps: Optional[float] = None,
        external_charges: Optional[Sequence[Sequence[float]]] = None,
        sp2_crossover_orbs: Optional[int] = None,
        sp2_block_tol: Optional[float] = None,
        verbose: bool = False,
        callback: Optional[Callable[[dict], Optional[bool]]] = None,
        timeout_s: Optional[float] = None,
        n_threads: Optional[int] = None,
        inplace: bool = True,
    ) -> _core.OptimizationPyResult:
        """Optimize geometry with L-BFGS and update ``self.coordinates`` + remembered theory.

        Pass ``tight=True`` to tighten defaults to ``grad_rms_tol=0.05`` kcal/(mol*A),
        ``grad_max_tol=0.1`` kcal/(mol*A), and ``max_cycles=200`` (recommended before
        harmonic vibrational frequency calculations).
        """
        eff_cycles = (200 if tight else 100) if max_cycles is None else int(max_cycles)
        eff_rms_tol = (0.05 if tight else 1.0) if grad_rms_tol is None else float(grad_rms_tol)
        eff_max_tol = (0.1 if tight else 2.0) if grad_max_tol is None else float(grad_max_tol)
        eff_method = self.method if method is None else method
        eff_disp = self.dispersion if dispersion is None else dispersion
        eff_hb = self.h_bonds if h_bonds is None else h_bonds
        eff_nddo = self.use_nddo if use_nddo is None else use_nddo
        eff_cosmo = self.cosmo_eps if cosmo_eps is None else cosmo_eps
        eff_alpb = self.alpb if alpb is None else alpb
        eff_gb = self.gb if gb is None else gb
        eff_eps = self.solvent_eps if solvent_eps is None else solvent_eps
        eff_chg = self.charge if charge is None else int(charge)
        eff_mult = self.multiplicity if multiplicity is None else multiplicity
        eff_ext = self.external_charges if external_charges is None else _normalize_ext(external_charges)

        opt = _core.optimize(
            self.atomic_numbers,
            self.coordinates,
            method=eff_method,
            max_cycles=eff_cycles,
            grad_rms_tol=eff_rms_tol,
            grad_max_tol=eff_max_tol,
            use_nddo=eff_nddo,
            cosmo_eps=eff_cosmo,
            uhf=uhf,
            multiplicity=eff_mult,
            charge=eff_chg,
            dispersion=eff_disp,
            h_bonds=eff_hb,
            alpb=eff_alpb,
            gb=eff_gb,
            solvent_eps=eff_eps,
            sp2_crossover_orbs=sp2_crossover_orbs,
            sp2_block_tol=sp2_block_tol,
            external_charges=eff_ext,
            verbose=verbose,
            callback=callback,
            timeout_s=timeout_s,
            n_threads=n_threads,
        )
        if inplace:
            self.coordinates = [list(c) for c in opt.coordinates]
            self.method = eff_method
            self.dispersion = eff_disp
            self.h_bonds = eff_hb
            self.use_nddo = eff_nddo
            self.cosmo_eps = eff_cosmo
            self.alpb = eff_alpb
            self.gb = eff_gb
            self.solvent_eps = eff_eps
            self.charge = eff_chg
            self.multiplicity = eff_mult
            if external_charges is not None:
                self.external_charges = eff_ext
            self.last_result = opt
            self._last_opt_grad_rms = float(opt.final_grad_rms_kcal_mol_angstrom)
            self._last_opt_coords = [list(c) for c in opt.coordinates]
        return opt

    def single_point(
        self,
        *,
        method: Optional[str] = None,
        cosmo_eps: Optional[float] = None,
        dispersion: Optional[str] = None,
        h_bonds: Optional[bool] = None,
        use_nddo: Optional[bool] = None,
        max_iter: int = 60,
        energy_tol_ev: float = 1e-7,
        density_tol: float = 1e-6,
        level_shift_ev: float = 0.0,
        damping: float = 0.5,
        use_gpu: bool = False,
        uhf: Optional[bool] = None,
        multiplicity: Optional[int] = None,
        charge: Optional[int] = None,
        compute_gradients: bool = True,
        alpb: Optional[bool] = None,
        gb: Optional[bool] = None,
        solvent_eps: Optional[float] = None,
        external_charges: Optional[Sequence[Sequence[float]]] = None,
        sp2_crossover_orbs: Optional[int] = None,
        sp2_block_tol: Optional[float] = None,
        verbose: bool = False,
        callback: Optional[Callable[[dict], Optional[bool]]] = None,
        timeout_s: Optional[float] = None,
        n_threads: Optional[int] = None,
        remember: bool = False,
    ) -> _core.CalculationResult:
        """Run a single-point SCF calculation inheriting molecule settings."""
        eff_method = self.method if method is None else method
        eff_disp = self.dispersion if dispersion is None else dispersion
        eff_hb = self.h_bonds if h_bonds is None else h_bonds
        eff_nddo = self.use_nddo if use_nddo is None else use_nddo
        eff_cosmo = self.cosmo_eps if cosmo_eps is None else cosmo_eps
        eff_alpb = self.alpb if alpb is None else alpb
        eff_gb = self.gb if gb is None else gb
        eff_eps = self.solvent_eps if solvent_eps is None else solvent_eps
        eff_chg = self.charge if charge is None else int(charge)
        eff_mult = self.multiplicity if multiplicity is None else multiplicity
        eff_ext = self.external_charges if external_charges is None else _normalize_ext(external_charges)

        res = _core.calculate(
            self.atomic_numbers,
            self.coordinates,
            method=eff_method,
            cosmo_eps=eff_cosmo,
            dispersion=eff_disp,
            h_bonds=eff_hb,
            use_nddo=eff_nddo,
            max_iter=max_iter,
            energy_tol_ev=energy_tol_ev,
            density_tol=density_tol,
            level_shift_ev=level_shift_ev,
            damping=damping,
            use_gpu=use_gpu,
            uhf=uhf,
            multiplicity=eff_mult,
            charge=eff_chg,
            compute_gradients=compute_gradients,
            alpb=eff_alpb,
            gb=eff_gb,
            solvent_eps=eff_eps,
            sp2_crossover_orbs=sp2_crossover_orbs,
            sp2_block_tol=sp2_block_tol,
            external_charges=eff_ext,
            verbose=verbose,
            callback=callback,
            timeout_s=timeout_s,
            n_threads=n_threads,
        )
        self.last_result = res
        if remember:
            self.set_level(
                method=eff_method,
                dispersion=eff_disp,
                h_bonds=eff_hb,
                use_nddo=eff_nddo,
                cosmo_eps=eff_cosmo,
                alpb=eff_alpb,
                gb=eff_gb,
                solvent_eps=eff_eps,
                charge=eff_chg,
                multiplicity=eff_mult,
            )
        return res

    calculate = single_point

    def frequencies(
        self,
        *,
        method: Optional[str] = None,
        temperature_k: float = 298.15,
        pressure_atm: float = 1.0,
        rotational_symmetry_number: float = 1.0,
        step_size_angstrom: float = 1e-3,
        project_external: bool = True,
        use_nddo: Optional[bool] = None,
        custom_masses: Optional[Sequence[float]] = None,
        n_threads: Optional[int] = None,
        charge: Optional[int] = None,
        cosmo_eps: Optional[float] = None,
        alpb: Optional[bool] = None,
        gb: Optional[bool] = None,
        solvent_eps: Optional[float] = None,
        dispersion: Optional[str] = None,
        h_bonds: Optional[bool] = None,
        external_charges: Optional[Sequence[Sequence[float]]] = None,
        verbose: bool = False,
        callback: Optional[Callable[[dict], Optional[bool]]] = None,
        timeout_s: Optional[float] = None,
    ) -> _core.VibrationalResultPy:
        """Compute harmonic vibrational frequencies and thermodynamics inheriting method/solvation."""
        grad_rms = None
        if hasattr(self.last_result, "final_grad_rms_kcal_mol_angstrom"):
            grad_rms = float(self.last_result.final_grad_rms_kcal_mol_angstrom)
        elif hasattr(self.last_result, "final_grad_rms"):
            grad_rms = float(self.last_result.final_grad_rms)
        elif (
            self._last_opt_grad_rms is not None
            and self._last_opt_coords is not None
            and self._coords_match(self._last_opt_coords)
        ):
            grad_rms = float(self._last_opt_grad_rms)

        if grad_rms is not None and grad_rms > 0.2:
            warnings.warn(
                f"Molecule geometry has final_grad_rms={grad_rms:.3f} > 0.2 kcal/(mol*A), which may "
                "produce spurious imaginary vibrational frequencies (e.g., around -40 cm^-1); "
                "run mol.optimize(tight=True) before frequencies().",
                UserWarning,
                stacklevel=2,
            )

        res = _core.frequencies(
            self.atomic_numbers,
            self.coordinates,
            method=self.method if method is None else method,
            temperature_k=temperature_k,
            pressure_atm=pressure_atm,
            rotational_symmetry_number=rotational_symmetry_number,
            step_size_angstrom=step_size_angstrom,
            project_external=project_external,
            use_nddo=self.use_nddo if use_nddo is None else use_nddo,
            custom_masses=None if custom_masses is None else list(custom_masses),
            n_threads=n_threads,
            charge=self.charge if charge is None else int(charge),
            cosmo_eps=self.cosmo_eps if cosmo_eps is None else cosmo_eps,
            alpb=self.alpb if alpb is None else alpb,
            gb=self.gb if gb is None else gb,
            solvent_eps=self.solvent_eps if solvent_eps is None else solvent_eps,
            dispersion=self.dispersion if dispersion is None else dispersion,
            h_bonds=self.h_bonds if h_bonds is None else h_bonds,
            external_charges=self.external_charges if external_charges is None else _normalize_ext(external_charges),
            verbose=verbose,
            callback=callback,
            timeout_s=timeout_s,
        )
        self.last_result = res
        return res

    def _coords_match(self, other: Sequence[Sequence[float]], tol: float = 1e-6) -> bool:
        if len(other) != len(self.coordinates):
            return False
        for row_a, row_b in zip(self.coordinates, other):
            for a, b in zip(row_a, row_b):
                if abs(float(a) - float(b)) > tol:
                    return False
        return True

    def mozyme(
        self,
        *,
        method: Optional[str] = None,
        dispersion: Optional[str] = None,
        max_iter: int = 200,
        max_jacobi_sweeps: int = 10,
        energy_tol: float = 1e-7,
        jacobi_tol: float = 1e-4,
        cutoff_distance: float = 8.5,
        damping: float = 0.8,
        verbose: bool = False,
        charge: Optional[int] = None,
        external_charges: Optional[Sequence[Sequence[float]]] = None,
        callback: Optional[Callable[[dict], Optional[bool]]] = None,
        timeout_s: Optional[float] = None,
        n_threads: Optional[int] = None,
        validate: bool = True,
    ) -> _core.MozymePyResult:
        """Run O(N) linear-scaling MOZYME SCF with protein hydrogen and electron-parity guardrails."""
        eff_chg = self.charge if charge is None else int(charge)
        if validate:
            validate_protein_structure(
                self.atomic_numbers,
                self.coordinates,
                charge=eff_chg,
                emit_warning=True,
                strict_parity=True,
            )
        res = _core.mozyme(
            self.atomic_numbers,
            self.coordinates,
            method=self.method if method is None else method,
            dispersion=self.dispersion if dispersion is None else dispersion,
            max_iter=max_iter,
            max_jacobi_sweeps=max_jacobi_sweeps,
            energy_tol=energy_tol,
            jacobi_tol=jacobi_tol,
            cutoff_distance=cutoff_distance,
            damping=damping,
            verbose=verbose,
            charge=eff_chg,
            external_charges=self.external_charges if external_charges is None else _normalize_ext(external_charges),
            callback=callback,
            timeout_s=timeout_s,
            n_threads=n_threads,
        )
        self.last_result = res
        return res

    def am1_bcc(
        self,
        *,
        method: str = "AM1",
        use_nddo: bool = True,
        charge: Optional[int] = None,
        n_threads: Optional[int] = None,
    ) -> _core.Am1BccPyResult:
        """Compute AM1-BCC partial atomic charges."""
        res = _core.am1_bcc(
            self.atomic_numbers,
            self.coordinates,
            method=method,
            use_nddo=use_nddo,
            charge=self.charge if charge is None else int(charge),
            n_threads=n_threads,
        )
        self.last_result = res
        return res

    def esp_charges(
        self,
        *,
        method: Optional[str] = None,
        net_charge: Optional[float] = None,
        points_per_shell: int = 64,
        n_threads: Optional[int] = None,
    ) -> _core.EspResultPy:
        """Compute Merz-Singh-Kollman ESP charges."""
        res = _core.esp_charges(
            self.atomic_numbers,
            self.coordinates,
            method=self.method if method is None else method,
            net_charge=float(self.charge) if net_charge is None else float(net_charge),
            points_per_shell=points_per_shell,
            n_threads=n_threads,
        )
        self.last_result = res
        return res

    def bond_orders(
        self,
        *,
        method: Optional[str] = None,
        charge: Optional[int] = None,
        cosmo_eps: Optional[float] = None,
        n_threads: Optional[int] = None,
    ) -> _core.BondOrderPyResult:
        """Compute Mayer / Armstrong-Perkins-Stewart bond orders and valencies."""
        res = _core.bond_orders(
            self.atomic_numbers,
            self.coordinates,
            method=self.method if method is None else method,
            charge=self.charge if charge is None else int(charge),
            cosmo_eps=self.cosmo_eps if cosmo_eps is None else cosmo_eps,
            n_threads=n_threads,
        )
        self.last_result = res
        return res

    def meci(
        self,
        *,
        method: Optional[str] = None,
        active_orbitals: int = 2,
        target_root: int = 1,
        use_nddo: Optional[bool] = None,
        charge: Optional[int] = None,
        cosmo_eps: Optional[float] = None,
        n_threads: Optional[int] = None,
    ) -> _core.MeciPyResult:
        res = _core.meci(
            self.atomic_numbers,
            self.coordinates,
            method=self.method if method is None else method,
            active_orbitals=active_orbitals,
            target_root=target_root,
            use_nddo=self.use_nddo if use_nddo is None else use_nddo,
            charge=self.charge if charge is None else int(charge),
            cosmo_eps=self.cosmo_eps if cosmo_eps is None else cosmo_eps,
            n_threads=n_threads,
        )
        self.last_result = res
        return res

    def uv_vis_spectrum(
        self,
        *,
        method: Optional[str] = None,
        active_orbitals: int = 4,
        min_wavelength_nm: float = 150.0,
        max_wavelength_nm: float = 700.0,
        step_nm: float = 1.0,
        fwhm_nm: float = 25.0,
        use_nddo: Optional[bool] = None,
        charge: Optional[int] = None,
        cosmo_eps: Optional[float] = None,
        n_threads: Optional[int] = None,
    ) -> _core.UvVisSpectrumPy:
        res = _core.uv_vis_spectrum(
            self.atomic_numbers,
            self.coordinates,
            method=self.method if method is None else method,
            active_orbitals=active_orbitals,
            min_wavelength_nm=min_wavelength_nm,
            max_wavelength_nm=max_wavelength_nm,
            step_nm=step_nm,
            fwhm_nm=fwhm_nm,
            use_nddo=self.use_nddo if use_nddo is None else use_nddo,
            charge=self.charge if charge is None else int(charge),
            cosmo_eps=self.cosmo_eps if cosmo_eps is None else cosmo_eps,
            n_threads=n_threads,
        )
        self.last_result = res
        return res

    def bomd(
        self,
        *,
        method: Optional[str] = None,
        dt_fs: float = 0.5,
        total_steps: int = 100,
        ensemble: str = "nvt_csvr",
        temperature_k: float = 300.0,
        tau_fs: float = 50.0,
        seed: int = 42,
        recording_interval: int = 1,
        density_extrapolation: str = "xl5",
        cosmo_eps: Optional[float] = None,
        alpb: Optional[bool] = None,
        gb: Optional[bool] = None,
        solvent_eps: Optional[float] = None,
        dispersion: Optional[str] = None,
        h_bonds: Optional[bool] = None,
        charge: Optional[int] = None,
        verbose: bool = False,
        timeout_s: Optional[float] = None,
        n_threads: Optional[int] = None,
        update_coords: bool = False,
        **kwargs: Any,
    ) -> _core.BomdPyResult:
        res = _core.bomd(
            self.atomic_numbers,
            self.coordinates,
            method=self.method if method is None else method,
            dt_fs=dt_fs,
            total_steps=total_steps,
            ensemble=ensemble,
            temperature_k=temperature_k,
            tau_fs=tau_fs,
            seed=seed,
            recording_interval=recording_interval,
            density_extrapolation=density_extrapolation,
            use_nddo=self.use_nddo,
            cosmo_eps=self.cosmo_eps if cosmo_eps is None else cosmo_eps,
            alpb=self.alpb if alpb is None else alpb,
            gb=self.gb if gb is None else gb,
            solvent_eps=self.solvent_eps if solvent_eps is None else solvent_eps,
            dispersion=self.dispersion if dispersion is None else dispersion,
            h_bonds=self.h_bonds if h_bonds is None else h_bonds,
            verbose=verbose,
            timeout_s=timeout_s,
            n_threads=n_threads,
            charge=self.charge if charge is None else int(charge),
            **kwargs,
        )
        if update_coords and res.frames:
            self.coordinates = [list(c) for c in res.frames[-1].coordinates]
        self.last_result = res
        return res

    def session(
        self,
        *,
        method: Optional[str] = None,
        use_gpu: bool = False,
        verbose: bool = False,
        callback: Optional[Callable[[dict], Optional[bool]]] = None,
        timeout_s: Optional[float] = None,
        n_threads: Optional[int] = None,
        **kwargs: Any,
    ) -> _core.QuantumSession:
        """Open a cached single-SCF ``QuantumSession`` inheriting molecule configuration."""
        return _core.QuantumSession(
            self.atomic_numbers,
            self.coordinates,
            method=self.method if method is None else method,
            cosmo_eps=kwargs.pop("cosmo_eps", self.cosmo_eps),
            use_nddo=kwargs.pop("use_nddo", self.use_nddo),
            use_gpu=use_gpu,
            multiplicity=kwargs.pop("multiplicity", self.multiplicity),
            charge=kwargs.pop("charge", self.charge),
            dispersion=kwargs.pop("dispersion", self.dispersion),
            h_bonds=kwargs.pop("h_bonds", self.h_bonds),
            alpb=kwargs.pop("alpb", self.alpb),
            gb=kwargs.pop("gb", self.gb),
            solvent_eps=kwargs.pop("solvent_eps", self.solvent_eps),
            external_charges=kwargs.pop("external_charges", self.external_charges),
            verbose=verbose,
            callback=callback,
            timeout_s=timeout_s,
            n_threads=n_threads,
            **kwargs,
        )

    # --- Structural biology QM/MM active-site cutting ---

    def select_qm_region(
        self,
        center: Union[int, Sequence[int], Sequence[float], tuple[str, int]],
        radius_angstrom: float = 5.0,
        *,
        by_residue: bool = True,
        mm_charges: Optional[Sequence[float]] = None,
        charge: int = 0,
        validate: bool = True,
    ) -> Molecule:
        """Extract a radial QM active-site ``Molecule`` (whole residues by default).

        ``center`` may be an atom index, a list of atom indices, a ``[x, y, z]`` point, or a
        ``(chain_id, residue_seq)`` tuple when residue metadata is present. If ``mm_charges``
        are supplied (one per atom in ``self``), excluded outer MM atoms are attached as QM/MM
        ``external_charges`` (`[x, y, z, q]`).
        """
        if mm_charges is not None and len(mm_charges) != self.natoms:
            raise ValueError(
                f"mm_charges length ({len(mm_charges)}) must equal natoms ({self.natoms})"
            )

        center_points = self._resolve_center_points(center)
        r2_limit = float(radius_angstrom) ** 2

        atom_within: list[bool] = []
        for idx, (x, y, z) in enumerate(self.coordinates):
            min_d2 = min(
                (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 for cx, cy, cz in center_points
            )
            atom_within.append(min_d2 <= r2_limit)

        has_residues = (
            self.residue_seqs is not None and any(seq is not None for seq in self.residue_seqs)
        )
        if by_residue and has_residues:
            selected_res_keys: set[tuple[Optional[str], Optional[int], Optional[str]]] = set()
            for idx, inside in enumerate(atom_within):
                if inside:
                    key = (
                        self.chain_ids[idx] if self.chain_ids else None,
                        self.residue_seqs[idx] if self.residue_seqs else None,
                        self.residue_names[idx] if self.residue_names else None,
                    )
                    selected_res_keys.add(key)
            qm_mask = [
                (
                    self.chain_ids[i] if self.chain_ids else None,
                    self.residue_seqs[i] if self.residue_seqs else None,
                    self.residue_names[i] if self.residue_names else None,
                )
                in selected_res_keys
                for i in range(self.natoms)
            ]
        else:
            qm_mask = atom_within

        qm_indices = [i for i, keep in enumerate(qm_mask) if keep]
        if not qm_indices:
            raise ValueError(
                f"No atoms fell within radius {radius_angstrom:.2f} A of the specified center"
            )

        ext_charges: Optional[list[list[float]]] = None
        if mm_charges is not None:
            ext_charges = [
                [
                    self.coordinates[i][0],
                    self.coordinates[i][1],
                    self.coordinates[i][2],
                    float(mm_charges[i]),
                ]
                for i, keep in enumerate(qm_mask)
                if not keep and abs(float(mm_charges[i])) > 0.0
            ]
            if not ext_charges:
                ext_charges = None

        qm_atoms = [self.atomic_numbers[i] for i in qm_indices]
        qm_coords = [list(self.coordinates[i]) for i in qm_indices]
        if validate:
            validate_protein_structure(
                qm_atoms, qm_coords, charge=charge, emit_warning=True, strict_parity=False
            )

        return Molecule(
            qm_atoms,
            qm_coords,
            charge=charge,
            multiplicity=None,
            method=self.method,
            dispersion=self.dispersion,
            h_bonds=self.h_bonds,
            use_nddo=self.use_nddo,
            cosmo_eps=self.cosmo_eps,
            alpb=self.alpb,
            gb=self.gb,
            solvent_eps=self.solvent_eps,
            external_charges=ext_charges,
            title=f"{self.title or 'QM_region'} (R={radius_angstrom:.1f}A)",
            atom_names=[self.atom_names[i] for i in qm_indices] if self.atom_names else None,
            residue_names=[self.residue_names[i] for i in qm_indices] if self.residue_names else None,
            chain_ids=[self.chain_ids[i] for i in qm_indices] if self.chain_ids else None,
            residue_seqs=[self.residue_seqs[i] for i in qm_indices] if self.residue_seqs else None,
        )

    def _resolve_center_points(
        self, center: Union[int, Sequence[int], Sequence[float], tuple[str, int]]
    ) -> list[list[float]]:
        if isinstance(center, int):
            return [self.coordinates[center]]
        if isinstance(center, tuple) and len(center) == 2 and isinstance(center[0], str):
            chain, seq = center[0], int(center[1])
            pts = [
                self.coordinates[i]
                for i in range(self.natoms)
                if (self.chain_ids and self.chain_ids[i] == chain)
                and (self.residue_seqs and self.residue_seqs[i] == seq)
            ]
            if not pts:
                raise ValueError(f"Residue ({chain!r}, {seq}) not found in Molecule metadata")
            return pts
        seq_c = list(center)
        if len(seq_c) == 3 and all(isinstance(v, (int, float)) for v in seq_c):
            # Ambiguity only if 3-element int sequence could be atom indices vs Cartesian point:
            # treat floats as coordinates; if user passes explicit float/point we treat as point.
            if any(isinstance(v, float) or v < 0 or v >= self.natoms for v in seq_c):
                return [[float(seq_c[0]), float(seq_c[1]), float(seq_c[2])]]
        if all(isinstance(v, int) for v in seq_c) and seq_c:
            return [self.coordinates[int(i)] for i in seq_c]
        raise ValueError(f"Unsupported center specification: {center!r}")

    # --- Exporters & representations ---

    def view_3d(
        self,
        *,
        charges: Optional[Sequence[float]] = None,
        cube_path: Optional[str] = None,
        cube_data: Optional[str] = None,
        isovalue: float = 0.03,
        style: str = "stick",
        width: int = 640,
        height: int = 420,
        show_charges: bool = False,
        show: bool = False,
    ) -> Any:
        """Render an interactive 3D notebook view using optional lazy ``py3Dmol``."""
        from .viz import view_3d

        return view_3d(
            self,
            charges=charges,
            cube_path=cube_path,
            cube_data=cube_data,
            isovalue=isovalue,
            style=style,
            width=width,
            height=height,
            show_charges=show_charges,
            show=show,
        )

    def to_rdkit(self, mol: Any = None, *, conf_id: int = 0) -> Any:
        from . import io

        return io.to_rdkit(self, mol=mol, conf_id=conf_id)

    def to_sdf(
        self,
        path: Optional[str] = None,
        *,
        use_mayer_bonds: bool = False,
        properties: Optional[Sequence[tuple[str, str]]] = None,
    ) -> str:
        from . import io

        return io.to_sdf(
            self,
            path=path,
            use_mayer_bonds=use_mayer_bonds,
            method=self.method,
            properties=properties,
        )

    def to_xyz(self, path: Optional[str] = None, *, comment: Optional[str] = None) -> str:
        from . import io

        return io.to_xyz(self, path=path, comment=comment)

    def to_pdb(
        self,
        path: Optional[str] = None,
        *,
        charges: Optional[Sequence[float]] = None,
        max_charge: Optional[float] = None,
    ) -> str:
        if charges is None:
            if self.last_result is not None and hasattr(self.last_result, "mulliken_charges"):
                q = list(self.last_result.mulliken_charges)
            elif self.last_result is not None and hasattr(self.last_result, "atomic_charges"):
                q = list(self.last_result.atomic_charges)
            elif self.last_result is not None and hasattr(self.last_result, "final_result"):
                q = list(self.last_result.final_result.mulliken_charges)
            else:
                q = [0.0] * self.natoms
        else:
            q = [float(v) for v in charges]
        text = _core.export_molstar_pdb(self.atomic_numbers, self.coordinates, q, max_charge=max_charge)
        if path is not None:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        return text

    def __iter__(self):
        return iter((self.atomic_numbers, self.coordinates))

    def __len__(self) -> int:
        return self.natoms

    def __repr__(self) -> str:
        return (
            f"Molecule({self.formula}, natoms={self.natoms}, charge={self.charge}, "
            f"method={self.method!r}, dispersion={self.dispersion!r})"
        )

    def _repr_html_(self) -> str:
        solv = (
            f"ALPB (eps={self.solvent_eps:g})"
            if self.alpb
            else (
                f"GB (eps={self.solvent_eps:g})"
                if self.gb
                else (f"COSMO (eps={self.cosmo_eps:g})" if self.cosmo_eps is not None else "Vacuum")
            )
        )
        rows = [
            ("Formula / Atoms", f"{self.formula} ({self.natoms} atoms)"),
            ("Charge / Multiplicity", f"{self.charge:+d} / {self.multiplicity or 'auto'}"),
            ("Theory Level", f"{self.method}" + (f" + {self.dispersion}" if self.dispersion else "")),
            ("Solvation", solv),
        ]
        if self.external_charges:
            rows.append(("QM/MM External Charges", f"{len(self.external_charges)} point charges"))
        if self.last_result is not None:
            e = getattr(
                self.last_result,
                "total_energy_ev",
                getattr(self.last_result, "final_energy_ev", math.nan),
            )
            if not math.isnan(e):
                rows.append(("Last Total Energy", f"{e:.6f} eV"))
        return render_html_card("mopac_py Molecule", self.title or self.formula, rows)


def _normalize_ext(ext: Sequence[Sequence[float]]) -> list[list[float]]:
    out = []
    for row in ext:
        if len(row) != 4:
            raise ValueError(f"Each external charge must be [x, y, z, q], got len {len(row)}")
        out.append([float(row[0]), float(row[1]), float(row[2]), float(row[3])])
    return out


System = Molecule

__all__ = ("Molecule", "System")
