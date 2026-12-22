"""End-to-end Python API packaging tests for parameterized PDB/XYZ loading,
BOMD (NvtCsvr, Subspace(3), ALPB, D3H4, Cl3Rotor dcart, SP2), and Mol* exports.
"""

import json
import struct
from pathlib import Path

import pytest
import mopac_py


DMDS_PDB = """\
TITLE     DIMETHYL DISULFIDE PYTHON PACKAGING TEST
ATOM      1  S1  DMS A   1      -1.020   0.000   0.000  1.00 20.00           S
ATOM      2  S2  DMS A   1       1.020   0.000   0.000  1.00 20.00           S
ATOM      3  C1  DMS A   1      -1.600   1.700   0.200  1.00 20.00           C
ATOM      4  C2  DMS A   1       1.600  -0.200   1.700  1.00 20.00           C
ATOM      5  H1  DMS A   1      -2.690   1.700   0.200  1.00 20.00           H
ATOM      6  H2  DMS A   1      -1.250   2.250  -0.670  1.00 20.00           H
ATOM      7  H3  DMS A   1      -1.250   2.180   1.110  1.00 20.00           H
ATOM      8  H4  DMS A   1       2.690  -0.200   1.700  1.00 20.00           H
ATOM      9  H5  DMS A   1       1.250  -1.150   2.100  1.00 20.00           H
ATOM     10  H6  DMS A   1       1.250   0.610   2.340  1.00 20.00           H
TER
END
"""

WATER_XYZ = """\
3
Water molecule
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
"""


def test_versor_backend_and_structure_loaders(tmp_path: Path):
    assert mopac_py.has_versor_backend() is True

    pdb_file = tmp_path / "dmds.pdb"
    pdb_file.write_text(DMDS_PDB)
    struct_pdb = mopac_py.load_pdb(str(pdb_file))
    assert len(struct_pdb) == 10
    assert struct_pdb.atomic_numbers == [16, 16, 6, 6, 1, 1, 1, 1, 1, 1]
    assert struct_pdb.chain_ids[0] == "A"
    assert struct_pdb.residue_seqs[0] == 1
    assert struct_pdb.source_pdb is not None
    assert "DMS A   1" in struct_pdb.source_pdb

    xyz_file = tmp_path / "water.xyz"
    xyz_file.write_text(WATER_XYZ)
    struct_xyz = mopac_py.load_structure(str(xyz_file))
    assert len(struct_xyz) == 3
    assert struct_xyz.atomic_numbers == [8, 1, 1]
    assert struct_xyz.source_pdb is None


def test_calculate_alpb_gradients_match_finite_difference(tmp_path: Path):
    xyz_file = tmp_path / "water.xyz"
    xyz_file.write_text(WATER_XYZ)
    s = mopac_py.load_xyz(str(xyz_file))

    res_vac = mopac_py.calculate(s.atomic_numbers, s.coordinates, method="PM6")
    res_alpb = mopac_py.calculate(
        s.atomic_numbers,
        s.coordinates,
        method="PM6",
        alpb=True,
        solvent_eps=78.4,
        sp2_crossover_orbs=1,
        sp2_block_tol=1e-8,
    )
    assert res_alpb.converged
    # Water in implicit water must be stabilized relative to vacuum
    assert res_alpb.total_energy_ev < res_vac.total_energy_ev - 0.15

    # Verify analytical ALPB gradient on O_z vs central finite difference
    h = 1e-4
    coords_p = [list(c) for c in s.coordinates]
    coords_m = [list(c) for c in s.coordinates]
    coords_p[0][2] += h
    coords_m[0][2] -= h
    ep = mopac_py.calculate(
        s.atomic_numbers, coords_p, method="PM6", alpb=True, compute_gradients=False
    ).total_energy_ev
    em = mopac_py.calculate(
        s.atomic_numbers, coords_m, method="PM6", alpb=True, compute_gradients=False
    ).total_energy_ev
    fd_grad = (ep - em) / (2.0 * h)
    ana_grad = res_alpb.gradients_ev_angstrom[0][2]
    assert abs(ana_grad - fd_grad) < 1e-5, (
        f"ALPB analytical gradient mismatch: ana={ana_grad}, fd={fd_grad}"
    )


def test_bomd_from_pdb_with_alpb_d3h4_exports_and_determinism(tmp_path: Path):
    pdb_file = tmp_path / "dmds.pdb"
    pdb_file.write_text(DMDS_PDB)

    run1 = tmp_path / "run1"
    res1 = mopac_py.bomd(
        input_path=str(pdb_file),
        method="PM6",
        steps=8,
        dt_fs=0.5,
        ensemble="nvt-csvr",
        temperature_k=300.0,
        tau_fs=20.0,
        seed=777,
        init_velocities="mb",
        extrapolation="subspace:3",
        alpb=True,
        dispersion="D3H4",
        record_every=2,
        dcd_path=str(run1 / "traj.dcd"),
        extxyz_path=str(run1 / "traj.extxyz"),
        pdb_path=str(run1 / "init.pdb"),
        mvs_path=str(run1 / "scene.mvs"),
        focus_residues=[("A", 1)],
        backbone_opacity=0.25,
    )
    assert res1.versor_enabled is True
    assert len(res1.frames) == 5  # steps 0, 2, 4, 6, 8
    assert res1.ms_per_step > 0.0
    assert len(res1.frames[0].mulliken_charges) == 10
    assert any(abs(q) > 1e-4 for q in res1.frames[0].mulliken_charges)

    # Validate DCD header magic & frame count
    dcd_bytes1 = (run1 / "traj.dcd").read_bytes()
    rec_len, magic, nset = struct.unpack_from("<i4si", dcd_bytes1, 0)
    assert rec_len == 84
    assert magic == b"CORD"
    assert nset == 5

    # Validate ExtXYZ
    extxyz_text = (run1 / "traj.extxyz").read_text()
    assert extxyz_text.count("Properties=species:S:1:pos:R:3:charge:R:1") == 5

    # Validate MVS v1.8 JSON
    mvs_obj = json.loads((run1 / "scene.mvs").read_text())
    assert mvs_obj["metadata"]["version"] == "1.8"
    assert mvs_obj["root"]["children"][0]["params"]["url"] == "traj.dcd"
    assert mvs_obj["root"]["children"][1]["params"]["url"] == "init.pdb"

    # Validate export_mvs_trajectory_scene supports xtc format as well
    mvs_xtc = json.loads(
        mopac_py.export_mvs_trajectory_scene(
            "oxy_h.pdb", "nvt.xtc", topology_format="pdb", trajectory_format="xtc"
        )
    )
    assert mvs_xtc["root"]["children"][0]["children"][0]["params"]["format"] == "xtc"

    # Determinism check with identical seed
    run2 = tmp_path / "run2"
    res2 = mopac_py.bomd(
        input_path=str(pdb_file),
        method="PM6",
        steps=8,
        dt_fs=0.5,
        ensemble="nvt-csvr",
        temperature_k=300.0,
        tau_fs=20.0,
        seed=777,
        init_velocities="mb",
        extrapolation="subspace:3",
        alpb=True,
        dispersion="D3H4",
        record_every=2,
        dcd_path=str(run2 / "traj.dcd"),
    )
    assert (run2 / "traj.dcd").read_bytes() == dcd_bytes1
    assert abs(res1.final_energy_ev - res2.final_energy_ev) < 1e-12


@pytest.mark.parametrize("fixture", ["WaterWater.xyz", "PeptidePeptide.xyz"])
@pytest.mark.parametrize("method", ["PM7", "PM6-D3H4"])
def test_dimer_all_cartesian_composite_gradients(fixture: str, method: str):
    path = Path(__file__).resolve().parents[2] / "mopac_core/tests/s66" / fixture
    system = mopac_py.load_xyz(str(path))
    xyz = [list(row) for row in system.coordinates]

    def calculate(name, dispersion=None, gradients=False):
        return mopac_py.calculate(
            system.atomic_numbers,
            xyz,
            method=name,
            dispersion=dispersion,
            compute_gradients=gradients,
            energy_tol_ev=1e-10,
            density_tol=1e-9,
        )

    result = calculate(method, gradients=True)
    assert result.converged
    if method == "PM6-D3H4":
        assert result.total_energy_ev == pytest.approx(
            calculate("PM6", "D3H4").total_energy_ev, abs=1e-10
        )

    h = 1e-5
    for atom_idx in range(len(system.atomic_numbers)):
        for axis in range(3):
            orig = xyz[atom_idx][axis]
            xyz[atom_idx][axis] = orig + h
            plus = calculate(method).total_energy_ev
            xyz[atom_idx][axis] = orig - h
            minus = calculate(method).total_energy_ev
            xyz[atom_idx][axis] = orig
            fd = (plus - minus) / (2.0 * h)
            assert result.gradients_ev_angstrom[atom_idx][axis] == pytest.approx(
                fd, abs=1e-5
            ), f"{fixture} {method} atom={atom_idx} axis={axis}"


@pytest.mark.parametrize("method", ["PM7", "PM6-D3H4"])
def test_water_dimer_nve_bomd_conservation(method: str):
    path = Path(__file__).resolve().parents[2] / "mopac_core/tests/s66/WaterWater.xyz"
    mol = mopac_py.Molecule.from_xyz(str(path))
    opt = mol.optimize(method=method, tight=True, max_cycles=120)
    assert opt.converged

    res = mopac_py.bomd(
        atomic_numbers=mol.atomic_numbers,
        coordinates=mol.coordinates,
        method=method,
        steps=200,
        dt_fs=0.5,
        ensemble="nve",
        temperature_k=300.0,
        seed=42,
        init_velocities="mb",
        extrapolation="xl3",
        record_every=10,
    )
    assert len(res.frames) == 21
    mev_per_atom = (res.max_energy_drift_ev * 1000.0) / float(mol.natoms)
    assert mev_per_atom < 1.0, (
        f"NVE {method} WaterWater drift {mev_per_atom:.4f} meV/atom >= 1.0"
    )
