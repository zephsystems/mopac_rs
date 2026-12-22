"""Lazy zero-boilerplate chemistry and structural biology I/O bridges."""

from __future__ import annotations

import os
import tempfile
import urllib.request
from typing import Any, Iterable, Optional, Sequence, Union

from . import _core
from .diagnostics import SYMBOL_TO_Z
from .molecule import Molecule


def _require_rdkit():
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
    except ImportError as exc:
        raise ImportError(
            "RDKit is required for this operation. Install it with `pip install rdkit` "
            "or `pip install mopac-py[rdkit]`."
        ) from exc
    return Chem, AllChem


def from_smiles(
    smiles: str,
    *,
    add_hs: bool = True,
    optimize_ff: str = "MMFF94",
    seed: int = 42,
    charge: Optional[int] = None,
    multiplicity: Optional[int] = None,
    method: str = "PM6",
    name: Optional[str] = None,
) -> Molecule:
    """Create a 3D ``Molecule`` directly from a SMILES string using lazy RDKit embedding."""
    Chem, AllChem = _require_rdkit()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Failed to parse SMILES: {smiles!r}")
    if add_hs:
        mol = Chem.AddHs(mol)

    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    cid = AllChem.EmbedMolecule(mol, params)
    if cid < 0:
        params_rand = AllChem.ETKDGv3()
        params_rand.randomSeed = int(seed)
        params_rand.useRandomCoords = True
        cid = AllChem.EmbedMolecule(mol, params_rand)
    if cid < 0:
        raise ValueError(f"RDKit 3D conformer generation failed for SMILES: {smiles!r}")

    ff = optimize_ff.upper() if optimize_ff else ""
    if ff == "MMFF94":
        try:
            if AllChem.MMFFHasAllMoleculeParams(mol):
                AllChem.MMFFOptimizeMolecule(mol, maxIters=200)
            else:
                AllChem.UFFOptimizeMolecule(mol, maxIters=200)
        except Exception:
            AllChem.UFFOptimizeMolecule(mol, maxIters=200)
    elif ff == "UFF":
        AllChem.UFFOptimizeMolecule(mol, maxIters=200)

    return from_rdkit(
        mol,
        conf_id=0,
        charge=charge,
        multiplicity=multiplicity,
        method=method,
        title=name or smiles,
    )


def from_rdkit(
    mol: Any,
    *,
    conf_id: int = -1,
    charge: Optional[int] = None,
    multiplicity: Optional[int] = None,
    method: str = "PM6",
    title: Optional[str] = None,
) -> Molecule:
    """Convert an ``rdkit.Chem.Mol`` (embedding a 3D conformer if needed) to ``Molecule``."""
    Chem, AllChem = _require_rdkit()
    work_mol = Chem.Mol(mol)
    if work_mol.GetNumConformers() == 0:
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        if AllChem.EmbedMolecule(work_mol, params) < 0:
            raise ValueError("RDKit Mol has no conformers and 3D embedding failed")
        cid = 0
    else:
        cid = conf_id if conf_id >= 0 else work_mol.GetConformer().GetId()

    conf = work_mol.GetConformer(cid)
    atomic_numbers = [atom.GetAtomicNum() for atom in work_mol.GetAtoms()]
    coords = []
    for idx in range(len(atomic_numbers)):
        pos = conf.GetAtomPosition(idx)
        coords.append([float(pos.x), float(pos.y), float(pos.z)])

    eff_charge = int(Chem.GetFormalCharge(work_mol)) if charge is None else int(charge)
    n_rad = sum(int(atom.GetNumRadicalElectrons()) for atom in work_mol.GetAtoms())
    eff_mult = multiplicity if multiplicity is not None else (n_rad + 1 if n_rad > 0 else None)
    mol_title = title
    if mol_title is None and work_mol.HasProp("_Name"):
        mol_title = work_mol.GetProp("_Name")

    return Molecule(
        atomic_numbers,
        coords,
        charge=eff_charge,
        multiplicity=eff_mult,
        method=method,
        title=mol_title or "",
        _rdkit_mol=work_mol,
    )


def to_rdkit(
    molecule: Molecule,
    mol: Any = None,
    *,
    conf_id: int = 0,
    inplace: bool = False,
) -> Any:
    """Inject updated 3D coordinates from a ``Molecule`` back into an RDKit ``Mol``."""
    Chem, _AllChem = _require_rdkit()
    from rdkit.Geometry import Point3D

    base_mol = mol if mol is not None else molecule._rdkit_mol
    if base_mol is None:
        sdf_block = to_sdf(molecule, use_mayer_bonds=False)
        parsed = Chem.MolFromMolBlock(sdf_block, removeHs=False, sanitize=True)
        if parsed is None:
            parsed = Chem.MolFromMolBlock(sdf_block, removeHs=False, sanitize=False)
        if parsed is None:
            raise ValueError("Failed to construct RDKit Mol from Molecule geometry")
        return parsed

    target = base_mol if inplace else Chem.Mol(base_mol)
    if target.GetNumAtoms() != molecule.natoms:
        raise ValueError(
            f"RDKit Mol atom count ({target.GetNumAtoms()}) does not match Molecule ({molecule.natoms})"
        )
    if target.GetNumConformers() == 0:
        conf = Chem.Conformer(target.GetNumAtoms())
        target.AddConformer(conf, assignId=True)
        conf = target.GetConformer(0)
    else:
        conf = target.GetConformer(conf_id)

    for idx, (x, y, z) in enumerate(molecule.coordinates):
        conf.SetAtomPosition(idx, Point3D(float(x), float(y), float(z)))

    charges = None
    if molecule.last_result is not None:
        for attr in ("bcc_charges", "mulliken_charges", "atomic_charges"):
            if hasattr(molecule.last_result, attr):
                charges = getattr(molecule.last_result, attr)
                break
        if charges is None and hasattr(molecule.last_result, "final_result"):
            charges = getattr(molecule.last_result.final_result, "mulliken_charges", None)
    if charges is not None and len(charges) == molecule.natoms:
        for idx, q in enumerate(charges):
            target.GetAtomWithIdx(idx).SetDoubleProp("mopac_charge", float(q))

    return target


def from_pdb(
    path: str,
    *,
    charge: int = 0,
    multiplicity: Optional[int] = None,
    method: str = "PM6",
    validate: bool = True,
) -> Molecule:
    """Load a ``Molecule`` with PDB atom/residue metadata from a local ``.pdb``/``.ent`` file."""
    struct = _core.load_pdb(path)
    return Molecule.from_structure(
        struct, charge=charge, multiplicity=multiplicity, method=method, validate=validate
    )


def fetch_pdb(
    pdb_id: str,
    *,
    timeout: float = 15.0,
    charge: int = 0,
    multiplicity: Optional[int] = None,
    method: str = "PM6",
    validate: bool = True,
) -> Molecule:
    """Download a structure by 4-letter RCSB PDB ID and load it into ``Molecule``."""
    code = pdb_id.strip().upper()
    if len(code) != 4 or not code.isalnum():
        raise ValueError(f"Expected 4-character RCSB PDB identifier, got {pdb_id!r}")

    url = f"https://files.rcsb.org/download/{code}.pdb"
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        pdb_text = resp.read().decode("utf-8", errors="replace")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = os.path.join(tmpdir, f"{code}.pdb")
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(pdb_text)
        return from_pdb(
            tmp_path,
            charge=charge,
            multiplicity=multiplicity,
            method=method,
            validate=validate,
        )


def _infer_element_z(raw_elem: str, atom_name: str) -> int:
    clean = (raw_elem or "").strip().upper()
    if clean in SYMBOL_TO_Z:
        return SYMBOL_TO_Z[clean]
    letters = "".join(ch for ch in atom_name.strip() if ch.isalpha()).upper()
    if len(letters) >= 2 and letters[:2] in SYMBOL_TO_Z:
        return SYMBOL_TO_Z[letters[:2]]
    if letters and letters[0] in SYMBOL_TO_Z:
        return SYMBOL_TO_Z[letters[0]]
    raise ValueError(
        f"Cannot resolve chemical element from Biopython atom (element={raw_elem!r}, name={atom_name!r})"
    )


def from_biopython(
    structure: Any,
    *,
    model_id: int = 0,
    charge: int = 0,
    multiplicity: Optional[int] = None,
    method: str = "PM6",
    validate: bool = True,
) -> Molecule:
    """Convert a Biopython ``Structure``, ``Model``, or ``Chain`` into ``Molecule``."""
    target = structure
    if hasattr(structure, "get_models"):
        models = list(structure.get_models())
        if not models:
            raise ValueError("Biopython Structure contains no models")
        target = models[model_id] if model_id < len(models) else structure[model_id]

    atoms_iter = list(target.get_atoms())
    if not atoms_iter:
        raise ValueError("Biopython structure contains no atoms")

    atomic_numbers: list[int] = []
    coordinates: list[list[float]] = []
    atom_names: list[Optional[str]] = []
    residue_names: list[Optional[str]] = []
    chain_ids: list[Optional[str]] = []
    residue_seqs: list[Optional[int]] = []

    for atom in atoms_iter:
        aname = str(atom.get_name()) if hasattr(atom, "get_name") else ""
        elem = str(getattr(atom, "element", "") or "")
        atomic_numbers.append(_infer_element_z(elem, aname))
        xyz = atom.get_coord()
        coordinates.append([float(xyz[0]), float(xyz[1]), float(xyz[2])])
        atom_names.append(aname.strip() or None)

        parent_res = atom.get_parent() if hasattr(atom, "get_parent") else None
        if parent_res is not None:
            resname = (
                str(parent_res.get_resname()).strip()
                if hasattr(parent_res, "get_resname")
                else None
            )
            residue_names.append(resname or None)
            res_id = getattr(parent_res, "id", None)
            residue_seqs.append(int(res_id[1]) if isinstance(res_id, tuple) and len(res_id) > 1 else None)
            parent_chain = parent_res.get_parent() if hasattr(parent_res, "get_parent") else None
            chain_ids.append(str(getattr(parent_chain, "id", "")).strip() or None if parent_chain is not None else None)
        else:
            residue_names.append(None)
            residue_seqs.append(None)
            chain_ids.append(None)

    if validate:
        from .diagnostics import validate_protein_structure

        validate_protein_structure(
            atomic_numbers, coordinates, charge=charge, emit_warning=True
        )

    title = str(getattr(structure, "id", "") or "BioPython Structure")
    return Molecule(
        atomic_numbers,
        coordinates,
        charge=charge,
        multiplicity=multiplicity,
        method=method,
        title=title,
        atom_names=atom_names,
        residue_names=residue_names,
        chain_ids=chain_ids,
        residue_seqs=residue_seqs,
    )


def from_xyz(
    path: str,
    *,
    charge: int = 0,
    multiplicity: Optional[int] = None,
    method: str = "PM6",
) -> Molecule:
    """Load an ``.xyz`` or ``.extxyz`` geometry into ``Molecule``."""
    struct = _core.load_xyz(path)
    return Molecule.from_structure(
        struct, charge=charge, multiplicity=multiplicity, method=method, validate=False
    )


def from_ase(
    atoms: Any,
    *,
    charge: Optional[int] = None,
    multiplicity: Optional[int] = None,
    method: str = "PM6",
) -> Molecule:
    """Convert an ``ase.Atoms`` instance into ``Molecule``."""
    atomic_numbers = [int(z) for z in atoms.get_atomic_numbers()]
    coordinates = [[float(c[0]), float(c[1]), float(c[2])] for c in atoms.get_positions()]
    if charge is None:
        info = getattr(atoms, "info", {}) or {}
        if "charge" in info:
            eff_charge = int(round(float(info["charge"])))
        elif hasattr(atoms, "get_initial_charges"):
            eff_charge = int(round(float(sum(atoms.get_initial_charges()))))
        else:
            eff_charge = 0
    else:
        eff_charge = int(charge)
    return Molecule(
        atomic_numbers,
        coordinates,
        charge=eff_charge,
        multiplicity=multiplicity,
        method=method,
    )


def to_sdf(
    molecules: Union[Molecule, Iterable[Molecule]],
    path: Optional[str] = None,
    *,
    use_mayer_bonds: bool = False,
    method: Optional[str] = None,
    properties: Optional[Sequence[tuple[str, str]]] = None,
) -> str:
    """Serialize one or many ``Molecule`` objects to multi-record V2000 SDF."""
    mol_list = [molecules] if isinstance(molecules, Molecule) else list(molecules)
    chunks: list[str] = []
    for idx, m in enumerate(mol_list):
        props: list[tuple[str, str]] = list(properties) if properties else []
        if m.charge != 0:
            props.append(("Formal_Charge", str(m.charge)))
        if m.last_result is not None:
            e = getattr(
                m.last_result,
                "total_energy_ev",
                getattr(m.last_result, "final_energy_ev", None),
            )
            dhf = getattr(
                m.last_result,
                "heat_of_formation_kcal",
                getattr(m.last_result, "final_heat_of_formation_kcal", None),
            )
            if e is not None:
                props.append(("Total_Energy_eV", f"{float(e):.6f}"))
            if dhf is not None:
                props.append(("Heat_of_Formation_kcal_mol", f"{float(dhf):.4f}"))
        title = m.title or f"{m.formula}_{idx + 1}"
        chunks.append(
            _core.export_sdf(
                m.atomic_numbers,
                m.coordinates,
                title=title,
                properties=props or None,
                use_mayer_bonds=use_mayer_bonds,
                method=method or m.method,
                charge=m.charge,
                cosmo_eps=m.cosmo_eps,
            )
        )
    text = "".join(chunks)
    if path is not None:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
    return text


def to_xyz(
    molecule: Molecule,
    path: Optional[str] = None,
    *,
    comment: Optional[str] = None,
) -> str:
    """Export a ``Molecule`` to XYZ format."""
    c_line = comment or molecule.title or molecule.formula
    text = _core.export_trajectory_xyz(
        molecule.atomic_numbers, [molecule.coordinates], frame_comments=[c_line]
    )
    if path is not None:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
    return text


__all__ = (
    "fetch_pdb",
    "from_ase",
    "from_biopython",
    "from_pdb",
    "from_rdkit",
    "from_smiles",
    "from_xyz",
    "to_rdkit",
    "to_sdf",
    "to_xyz",
)
