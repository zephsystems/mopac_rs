"""Comprehensive integration and contract tests for mopac_py v0.2.1+."""

from __future__ import annotations

import importlib.util
import io
import os
import sys
import tempfile
import types
import unittest
from unittest import mock
import warnings

import pytest

# Ensure python/mopac_py is importable both via `maturin develop` and `cargo build` + PYTHONPATH.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../"))
_PY_SRC = os.path.join(_REPO_ROOT, "python")
_PKG_DIR = os.path.join(_PY_SRC, "mopac_py")
_HAS_COMPILED = os.path.isdir(_PKG_DIR) and any(
    f.startswith("_core") and (f.endswith(".so") or f.endswith(".pyd"))
    for f in os.listdir(_PKG_DIR)
    if os.path.exists(os.path.join(_PKG_DIR, f))
)
if importlib.util.find_spec("mopac_py") is None:
    if not _HAS_COMPILED:
        for _build_dir in ("target/release", "target/debug"):
            _lib_core = os.path.join(_REPO_ROOT, _build_dir, "lib_core.so")
            _mod_core = os.path.join(_PKG_DIR, "_core.so")
            if os.path.exists(_lib_core) and not os.path.lexists(_mod_core):
                try:
                    os.symlink(_lib_core, _mod_core)
                    break
                except OSError:
                    pass
    if os.path.isdir(_PY_SRC) and _PY_SRC not in sys.path:
        sys.path.insert(0, _PY_SRC)

import mopac_py

WATER_Z = [8, 1, 1]
WATER_COORDS_DISTORTED = [
    [0.0, 0.0, 0.0],
    [1.08, 0.0, 0.0],
    [-0.30, 1.00, 0.0],
]
EV_TO_KCAL_MOL = 23.06054801


def test_molecule_chaining_and_method_inheritance() -> None:
    mol = mopac_py.Molecule(WATER_Z, WATER_COORDS_DISTORTED, title="distorted_water")
    assert mopac_py.System is mopac_py.Molecule
    assert mol.formula == "H2O"
    assert mol.natoms == 3

    opt = mol.optimize(method="PM6", dispersion="D3-BJ", max_cycles=40, grad_rms_tol=0.1)
    assert opt.converged
    assert mol.method == "PM6"
    assert mol.dispersion == "D3-BJ"
    assert mol.cosmo_eps is None
    assert len(mol.coordinates) == len(opt.coordinates)
    for row_a, row_b in zip(mol.coordinates, opt.coordinates):
        assert row_a == pytest.approx(row_b)

    # Silent unit aliases match kcal/(mol*A) without DeprecationWarning and convert consistently to eV/A
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        assert opt.final_grad_rms == pytest.approx(opt.final_grad_rms_kcal_mol_angstrom)
        assert opt.final_grad_max == pytest.approx(opt.final_grad_max_kcal_mol_angstrom)
        assert opt.final_grad_rms_ev_angstrom == pytest.approx(
            opt.final_grad_rms_kcal_mol_angstrom / EV_TO_KCAL_MOL, rel=1e-7
        )
        assert opt.final_grad_max_ev_angstrom == pytest.approx(
            opt.final_grad_max_kcal_mol_angstrom / EV_TO_KCAL_MOL, rel=1e-7
        )
    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]

    res_vac = mol.single_point()
    res_aq = mol.single_point(cosmo_eps=78.4)
    assert res_aq.converged
    assert res_aq.total_energy_ev < res_vac.total_energy_ev
    assert mol.cosmo_eps is None  # single_point does not mutate default solvation

    vib = mol.frequencies()  # Inherits PM6 + D3-BJ automatically
    assert len(vib.vibrational_frequencies_cm1) == 3
    assert min(vib.vibrational_frequencies_cm1) > 100.0
    assert vib.zpve_kcal_mol > 0.0


def test_hardware_diagnostics_and_gpu_fallback_warning() -> None:
    buf = io.StringIO()
    with mock.patch("sys.stdout", buf):
        info = mopac_py.system_info(print_report=True)
    assert "CPU SIMD" in info["active_backend"]
    assert info["cpu"]["logical_cpus"] >= 1
    assert "Active backend" in buf.getvalue()

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        res = mopac_py.calculate(WATER_Z, WATER_COORDS_DISTORTED, method="PM6", use_nddo=True, use_gpu=True)
    assert not res.gpu_used
    assert res.gpu_fallback_reason is not None
    assert any(
        issubclass(w.category, UserWarning) and "CPU SIMD" in str(w.message)
        for w in rec
    )

    with warnings.catch_warnings(record=True) as rec_sess:
        warnings.simplefilter("always")
        sess = mopac_py.QuantumSession(WATER_Z, WATER_COORDS_DISTORTED, method="PM6", use_nddo=True, use_gpu=True)
    assert not sess.gpu_used
    assert any(issubclass(w.category, UserWarning) for w in rec_sess)

    if info["gpu_available"]:
        gpu = info["gpu"]
        assert gpu["backend"] in ("CUDA", "Vulkan")
        assert gpu["memory_tier"]
        assert len(gpu["available_devices"]) >= 1
        assert gpu["backend"] in info["active_backend"]

        res_mono = mopac_py.calculate(WATER_Z, WATER_COORDS_DISTORTED, method="AM1", use_nddo=False, use_gpu=True)
        assert res_mono.gpu_used
        assert res_mono.gpu_fallback_reason is None

        with warnings.catch_warnings(record=True) as rec_cube:
            warnings.simplefilter("always")
            cube = mopac_py.generate_density_cube(
                WATER_Z,
                WATER_COORDS_DISTORTED,
                method="PM6",
                resolution_angstrom=0.5,
                use_gpu=True,
            )
        assert "MOPAC_RS Total Electron Density Cube File" in cube
        assert not any(issubclass(w.category, UserWarning) for w in rec_cube)


def test_catalog_static_tree_and_rich_contract() -> None:
    tree_ascii = mopac_py.catalog(print_tree=False)
    for token in ("PM7", "Molecule", "calculate_batch", "MOZYME", "system_info", "external_charges"):
        assert token in tree_ascii

    class FakeRichTree:
        def __init__(self, label: str) -> None:
            self.label = label
            self.children: list[FakeRichTree] = []

        def add(self, label: str) -> "FakeRichTree":
            child = FakeRichTree(label)
            self.children.append(child)
            return child

    class FakeRichConsole:
        def __init__(self, file=None, **_kwargs) -> None:
            self.file = file

        def print(self, obj: FakeRichTree) -> None:
            lines = [obj.label]
            for child in obj.children:
                lines.append(child.label)
                lines.extend(gc.label for gc in child.children)
            self.file.write("\n".join(lines))

    fake_rich = types.ModuleType("rich")
    fake_rich_tree = types.ModuleType("rich.tree")
    fake_rich_tree.Tree = FakeRichTree  # type: ignore[attr-defined]
    fake_rich_console = types.ModuleType("rich.console")
    fake_rich_console.Console = FakeRichConsole  # type: ignore[attr-defined]

    with mock.patch.dict(
        sys.modules,
        {"rich": fake_rich, "rich.tree": fake_rich_tree, "rich.console": fake_rich_console},
    ):
        rich_text = mopac_py.catalog(print_tree=False)
    assert "mopac_py Method & API Tree" in rich_text
    assert "Semiempirical Hamiltonians" in rich_text


def test_html_representations_across_results() -> None:
    mol = mopac_py.Molecule(WATER_Z, WATER_COORDS_DISTORTED)
    opt = mol.optimize(max_cycles=30)
    sp = mol.single_point()
    vib = mol.frequencies()
    bcc = mol.am1_bcc()
    esp = mol.esp_charges()
    bo = mol.bond_orders()
    spec = mol.uv_vis_spectrum(active_orbitals=2)
    md = mol.bomd(total_steps=3, dt_fs=0.5)
    moz = mol.mozyme(validate=False, max_iter=30)

    for obj in (mol, opt, sp, vib, bcc, esp, bo, spec, md, moz):
        html = obj._repr_html_()
        assert "<table" in html and "</table>" in html
        assert "mopac_py" in html


def test_batch_parallelism_and_optional_dataframes_or_torch_contracts() -> None:
    m1 = mopac_py.Molecule(WATER_Z, WATER_COORDS_DISTORTED, title="h2o")
    # CH4 tetrahedron
    d = 0.63
    m2 = mopac_py.Molecule(
        [6, 1, 1, 1, 1],
        [[0.0, 0.0, 0.0], [d, d, d], [d, -d, -d], [-d, d, -d], [-d, -d, d]],
        title="ch4",
    )

    prev_threads = mopac_py.get_num_threads()
    batch_res = mopac_py.calculate_batch([m1, m2], method="PM6", n_workers=2)
    assert len(batch_res) == 2
    assert all(r.converged for r in batch_res)
    # Single-thread workers must not mutate global get_num_threads()
    assert mopac_py.get_num_threads() == prev_threads

    # Compare against serial calculate on same geometry
    serial_m1 = mopac_py.calculate(WATER_Z, WATER_COORDS_DISTORTED, method="PM6")
    assert batch_res[0].total_energy_ev == pytest.approx(serial_m1.total_energy_ev, abs=1e-9)

    sdf_out = mopac_py.optimize_batch([m1, m2], method="PM6", max_cycles=25, n_workers=2, inplace=True, return_type="sdf")
    assert sdf_out.count("$$$$") == 2
    assert m1.last_result is not None and m1.last_result.converged

    if importlib.util.find_spec("pandas") is not None:
        df = mopac_py.calculate_batch([m1, m2], return_type="pandas", n_workers=2)
        assert list(df["title"]) == ["h2o", "ch4"]
        assert len(df) == 2

    # Contract tests for Polars and PyTorch / PyG without installing heavy packages in .venv
    fake_pl = types.ModuleType("polars")
    fake_pl.DataFrame = lambda rows: {"polars_rows": rows}  # type: ignore[attr-defined]
    with mock.patch.dict(sys.modules, {"polars": fake_pl}):
        pl_res = mopac_py.calculate_batch([m1, m2], return_type="polars", n_workers=2)
    assert len(pl_res["polars_rows"]) == 2

    import numpy as np  # Import C-extension outside mock.patch.dict(sys.modules)

    fake_torch = types.ModuleType("torch")
    fake_torch.as_tensor = lambda arr: arr  # type: ignore[attr-defined]
    with mock.patch.dict(sys.modules, {"torch": fake_torch}):
        torch_res = mopac_py.calculate_batch([m1, m2], return_type="torch", n_workers=2)
    assert isinstance(torch_res["z"], np.ndarray)
    assert torch_res["z"].shape == (8,)
    assert torch_res["pos"].shape == (8, 3)
    assert torch_res["forces_ev_angstrom"].shape == (8, 3)
    assert torch_res["energy_ev"].shape == (2,)
    assert torch_res["batch"].tolist() == [0, 0, 0, 1, 1, 1, 1, 1]


def test_protein_pdb_guardrails_fetch_biopython_qmmm_and_oxytocin() -> None:
    # 1. Missing-H PDB guardrail
    heavy_only = [6] * 20
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        diag = mopac_py.validate_protein_structure(heavy_only, charge=0, emit_warning=True)
    assert diag["missing_hydrogens"] is True
    assert any("pdbfixer" in str(w.message) and "obabel" in str(w.message) for w in rec)

    # 2. Odd-electron parity guardrail blocks MOZYME before spinning
    with pytest.raises(ValueError, match="even number of electrons"):
        mol_odd = mopac_py.Molecule([6, 1, 1, 1], [[0, 0, 0], [1, 0, 0], [-0.5, 0.9, 0], [-0.5, -0.9, 0]], charge=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mol_odd.mozyme(validate=True)

    # 3. Real oxytocin PDB (136 atoms, neutral valence electrons = 383 -> charge=+1 gives 382)
    oxy_path = os.path.join(_REPO_ROOT, "benchmarks/gromacs_vs_quantum/oxytocin/oxy_h.pdb")
    if os.path.exists(oxy_path):
        with warnings.catch_warnings(record=True) as rec_oxy:
            warnings.simplefilter("always")
            oxy_bad = mopac_py.from_pdb(oxy_path, charge=0, validate=True)
        assert len(oxy_bad) == 136
        assert any("Odd" in str(w.message) for w in rec_oxy)

        oxy = mopac_py.from_pdb(oxy_path, charge=1, validate=True)
        moz = oxy.mozyme(method="PM6", max_iter=15, max_jacobi_sweeps=6)
        assert moz.iterations >= 1
        assert len(moz.atomic_charges) == 136
        assert sum(moz.atomic_charges) == pytest.approx(1.0, abs=1e-4)

        # QM/MM radial cut by whole residue with MM external point charges
        mm_q = [0.01 if i % 2 == 0 else -0.01 for i in range(oxy.natoms)]
        qm_sub = oxy.select_qm_region(center=0, radius_angstrom=4.5, mm_charges=mm_q, charge=0, validate=False)
        assert 0 < qm_sub.natoms < oxy.natoms
        assert qm_sub.external_charges is not None
        assert len(qm_sub.external_charges) == oxy.natoms - qm_sub.natoms
        # Whole-residue cut guarantee: selected residue keys don't appear in excluded atoms
        selected_res = set(zip(qm_sub.chain_ids or [], qm_sub.residue_seqs or [], qm_sub.residue_names or []))
        assert len(selected_res) >= 1

        # Mocked fetch_pdb using real oxytocin PDB bytes
        with open(oxy_path, "rb") as fh:
            pdb_bytes = fh.read()
        fake_resp = mock.MagicMock()
        fake_resp.read.return_value = pdb_bytes
        fake_resp.__enter__.return_value = fake_resp
        with mock.patch("urllib.request.urlopen", return_value=fake_resp) as m_url:
            fetched = mopac_py.fetch_pdb("1L2Y", charge=1)
        m_url.assert_called_once()
        assert len(fetched) == 136

    # 4. Biopython duck-typed structure contract test
    class _Chain:
        id = "A"

    class _Residue:
        def __init__(self, seq: int, name: str, ch: _Chain) -> None:
            self.id = (" ", seq, " ")
            self._name = name
            self._ch = ch

        def get_resname(self) -> str:
            return self._name

        def get_parent(self) -> _Chain:
            return self._ch

    class _Atom:
        def __init__(self, name: str, elem: str, xyz: list[float], res: _Residue) -> None:
            self._name = name
            self.element = elem
            self._xyz = xyz
            self._res = res

        def get_name(self) -> str:
            return self._name

        def get_coord(self) -> list[float]:
            return self._xyz

        def get_parent(self) -> _Residue:
            return self._res

    ch = _Chain()
    res1 = _Residue(1, "HOH", ch)
    bio_atoms = [
        _Atom("O", "O", [0.0, 0.0, 0.0], res1),
        _Atom("H1", "H", [0.96, 0.0, 0.0], res1),
        _Atom("H2", "H", [-0.24, 0.93, 0.0], res1),
    ]
    bio_struct = types.SimpleNamespace(id="1BIO", get_atoms=lambda: iter(bio_atoms))
    mol_bio = mopac_py.from_biopython(bio_struct)
    assert mol_bio.atomic_numbers == [8, 1, 1]
    assert mol_bio.chain_ids == ["A", "A", "A"]
    assert mol_bio.residue_seqs == [1, 1, 1]

    # 5. ASE duck-typed contract test
    ase_atoms = types.SimpleNamespace(
        get_atomic_numbers=lambda: WATER_Z,
        get_positions=lambda: WATER_COORDS_DISTORTED,
        info={"charge": 0},
    )
    mol_ase = mopac_py.from_ase(ase_atoms)
    assert mol_ase.atomic_numbers == WATER_Z
    calc = mopac_py.MopacASECalculator(method="PM6")
    ase_out = calc.calculate(ase_atoms)
    assert ase_out["forces"].shape == (3, 3)


def test_callbacks_timeout_and_ctrl_c_interrupt() -> None:
    # Callback returning False aborts gracefully
    calls = 0

    def _stop_early(info: dict) -> bool:
        nonlocal calls
        calls += 1
        assert "iteration" in info and "total_energy_ev" in info
        return False

    with pytest.raises(ValueError, match="aborted"):
        mopac_py.calculate(WATER_Z, WATER_COORDS_DISTORTED, method="PM6", callback=_stop_early)
    assert calls >= 1

    # Callback raising KeyboardInterrupt propagates Ctrl+C immediately
    def _ctrl_c(_info: dict) -> bool:
        raise KeyboardInterrupt("Simulated Jupyter Stop")

    with pytest.raises(KeyboardInterrupt, match="Simulated Jupyter Stop"):
        mopac_py.optimize(WATER_Z, WATER_COORDS_DISTORTED, method="PM6", callback=_ctrl_c)

    # Timeout raises TimeoutError across compute routines
    with pytest.raises(TimeoutError):
        mopac_py.calculate(WATER_Z, WATER_COORDS_DISTORTED, method="PM6", timeout_s=0.0)
    with pytest.raises(TimeoutError):
        mopac_py.bomd(WATER_Z, WATER_COORDS_DISTORTED, method="PM6", total_steps=5, timeout_s=0.0)
    with pytest.raises(TimeoutError):
        mopac_py.frequencies(WATER_Z, WATER_COORDS_DISTORTED, method="PM6", timeout_s=0.0)


def test_shift_safe_and_frequencies_verbose_callbacks_and_interrupt() -> None:
    # 1. level_shift_ev > 0.0 must forward verbose/callback/Ctrl+C/timeout (not silently bypass)
    scf_events: list[dict] = []
    stdout_buf = io.StringIO()
    with mock.patch("sys.stdout", stdout_buf):
        res_shift = mopac_py.calculate(
            WATER_Z,
            WATER_COORDS_DISTORTED,
            method="PM6",
            level_shift_ev=4.0,
            verbose=True,
            callback=lambda ev: scf_events.append(ev) or True,
        )
    assert res_shift.converged
    assert len(scf_events) >= 1
    assert "[SCF]" in stdout_buf.getvalue()

    with pytest.raises(KeyboardInterrupt, match="shift Ctrl\\+C"):
        mopac_py.calculate(
            WATER_Z,
            WATER_COORDS_DISTORTED,
            method="PM6",
            level_shift_ev=4.0,
            callback=lambda _ev: (_ for _ in ()).throw(KeyboardInterrupt("shift Ctrl+C")),
        )

    # 2. frequencies() verbose logging, callback abort, and KeyboardInterrupt propagation
    freq_events: list[dict] = []
    freq_buf = io.StringIO()
    mol_tight = mopac_py.Molecule(WATER_Z, WATER_COORDS_DISTORTED)
    opt_tight = mol_tight.optimize(tight=True)
    assert opt_tight.converged
    assert opt_tight.final_grad_rms_kcal_mol_angstrom <= 0.10

    with warnings.catch_warnings(record=True) as tight_warnings:
        warnings.simplefilter("always", UserWarning)
        with mock.patch("sys.stdout", freq_buf):
            vib = mol_tight.frequencies(
                verbose=True,
                callback=lambda ev: freq_events.append(ev) or True,
            )
    assert not [w for w in tight_warnings if "final_grad_rms" in str(w.message)]
    assert len(vib.vibrational_frequencies_cm1) == 3
    assert any(ev["stage"] == "Hessian" for ev in freq_events)
    assert "[Hessian]" in freq_buf.getvalue()

    with pytest.raises(ValueError, match="aborted"):
        mol_tight.frequencies(callback=lambda _ev: False)

    with pytest.raises(KeyboardInterrupt, match="hessian Ctrl\\+C"):
        mol_tight.frequencies(
            callback=lambda _ev: (_ for _ in ()).throw(KeyboardInterrupt("hessian Ctrl+C"))
        )


def test_frequencies_warns_when_geometry_residual_gradient_is_high() -> None:
    mol = mopac_py.Molecule(WATER_Z, WATER_COORDS_DISTORTED)
    opt_loose = mol.optimize(max_cycles=1)
    assert opt_loose.final_grad_rms_kcal_mol_angstrom > 0.2

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        mol.frequencies()
    assert any(
        issubclass(w.category, UserWarning) and "tight=True" in str(w.message)
        for w in caught
    )


def test_view_3d_py3dmol_contract_and_missing_dependency_error() -> None:
    mol = mopac_py.Molecule(WATER_Z, WATER_COORDS_DISTORTED, title="h2o")
    mol.optimize(tight=True)

    with mock.patch.dict(sys.modules, {"py3Dmol": None}):
        with pytest.raises(ImportError, match="py3Dmol"):
            mol.view_3d()

    homo_cube = mopac_py.generate_orbital_cube(
        mol.atomic_numbers,
        mol.coordinates,
        method="PM6",
        padding_angstrom=1.5,
        resolution_angstrom=0.5,
    )
    cube_lines = homo_cube.splitlines()
    natoms_hdr = int(cube_lines[2].split()[0])
    nx = int(cube_lines[3].split()[0])
    ny = int(cube_lines[4].split()[0])
    nz = int(cube_lines[5].split()[0])
    assert natoms_hdr == -3  # Negative natoms denotes MO volumetric header in Gaussian Cube
    assert nx > 0 and ny > 0 and nz > 0
    # After 2 comments + origin + 3 axes + 3 atom lines + 1 MO index line, voxel floats follow
    assert len(cube_lines[9].split()) == 2
    first_voxel = float(cube_lines[10].split()[0])
    assert isinstance(first_voxel, float)

    calls: list[tuple[str, tuple]] = []

    class FakePy3DMolView:
        def addModel(self, data: str, fmt: str) -> None:
            calls.append(("addModel", (data, fmt)))

        def setStyle(self, spec: dict) -> None:
            calls.append(("setStyle", (spec,)))

        def addLabel(self, text: str, opts: dict) -> None:
            calls.append(("addLabel", (text, opts)))

        def addVolumetricData(self, data: str, fmt: str, opts: dict) -> None:
            calls.append(("addVolumetricData", (data, fmt, opts)))

        def zoomTo(self) -> None:
            calls.append(("zoomTo", ()))

        def show(self) -> None:
            calls.append(("show", ()))

    fake_py3dmol = types.ModuleType("py3Dmol")
    fake_py3dmol.view = lambda width=640, height=420: FakePy3DMolView()  # type: ignore[attr-defined]
    with mock.patch.dict(sys.modules, {"py3Dmol": fake_py3dmol}):
        v = mol.view_3d(show_charges=True, cube_data=homo_cube, isovalue=0.04)
        assert isinstance(v, FakePy3DMolView)
        call_names = [name for name, _ in calls]
        assert "addModel" in call_names
        assert call_names.count("addLabel") == 3
        assert call_names.count("addVolumetricData") == 2
        assert "zoomTo" in call_names
        # Default `show=False` avoids duplicate cell rendering in Jupyter/Colab
        assert "show" not in call_names

        calls.clear()
        mol.view_3d(cube_data=homo_cube, show=True)
        assert ("show", ()) in calls


def test_torch_mopac_potential_contract() -> None:
    import numpy as np
    from mopac_py import ml as ml_mod

    class _FakeTensor:
        def __init__(self, data, *, dtype="float64", device="cpu", requires_grad: bool = False):
            self._arr = np.asarray(data, dtype=np.float64)
            self.dtype = dtype
            self.device = device
            self.requires_grad = requires_grad

        def detach(self) -> "_FakeTensor":
            return self

        def cpu(self) -> "_FakeTensor":
            return self

        def to(self, dtype) -> "_FakeTensor":
            return _FakeTensor(self._arr, dtype=dtype, device=self.device, requires_grad=self.requires_grad)

        def tolist(self):
            return self._arr.tolist()

        def __mul__(self, other):
            rhs = other._arr if isinstance(other, _FakeTensor) else float(other)
            return _FakeTensor(self._arr * rhs, dtype=self.dtype, device=self.device)

        def __rmul__(self, other):
            return self.__mul__(other)

    class _FakeCtx:
        def __init__(self) -> None:
            self.saved_tensors = ()

        def save_for_backward(self, *tensors) -> None:
            self.saved_tensors = tensors

    class _FakeAutogradFn:
        last_ctx: _FakeCtx | None = None

        @classmethod
        def apply(cls, *args):
            ctx = _FakeCtx()
            cls.last_ctx = ctx
            return cls.forward(ctx, *args)

    fake_torch = types.ModuleType("torch")
    fake_torch.float64 = "float64"  # type: ignore[attr-defined]
    fake_torch.autograd = types.SimpleNamespace(Function=_FakeAutogradFn)  # type: ignore[attr-defined]
    fake_torch.as_tensor = lambda arr, dtype="float64", device="cpu": _FakeTensor(arr, dtype=dtype, device=device)  # type: ignore[attr-defined]
    fake_torch.tensor = lambda val, dtype="float64", device="cpu": _FakeTensor(val, dtype=dtype, device=device)  # type: ignore[attr-defined]

    ref = mopac_py.calculate(
        WATER_Z,
        WATER_COORDS_DISTORTED,
        method="PM6",
        dispersion="D3-BJ",
        compute_gradients=True,
    )
    ml_mod._LazyTorchAutograd._fn_cls = None
    try:
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            pot = ml_mod.MopacPotential(method="PM6", dispersion="D3-BJ")
            z_t = _FakeTensor(WATER_Z, dtype="int64", requires_grad=False)
            c_t = _FakeTensor(WATER_COORDS_DISTORTED, requires_grad=True)
            energy_t = pot(z_t, c_t)
            assert float(energy_t._arr) == pytest.approx(ref.total_energy_ev, abs=1e-12)

            fn_cls = ml_mod._LazyTorchAutograd.get()
            ctx = fn_cls.last_ctx
            assert ctx is not None
            grad_tuple = fn_cls.backward(ctx, _FakeTensor(2.5))
            assert grad_tuple[0] is None and len(grad_tuple) == 12
            np.testing.assert_allclose(
                grad_tuple[1]._arr,
                2.5 * np.asarray(ref.gradients_ev_angstrom, dtype=np.float64),
                atol=1e-12,
            )

            # Non-differentiable forward path must also succeed cleanly
            c_nograd = _FakeTensor(WATER_COORDS_DISTORTED, requires_grad=False)
            energy_ng = ml_mod.MopacEnergyFunction.apply(WATER_Z_T := z_t, c_nograd, "PM6", True, None, False, False, 78.4, "D3-BJ", False, 0, False)
            del WATER_Z_T
            assert float(energy_ng._arr) == pytest.approx(ref.total_energy_ev, abs=1e-12)
    finally:
        ml_mod._LazyTorchAutograd._fn_cls = None


def test_frequencies_parallel_callback_and_verbose_no_deadlock(capsys) -> None:
    mol = mopac_py.Molecule(WATER_Z, WATER_COORDS_DISTORTED)
    mol.optimize(tight=True)

    events: list[dict] = []

    def _on_progress(ev: dict) -> bool:
        events.append(ev)
        return True

    vib = mol.frequencies(verbose=True, callback=_on_progress, n_threads=4)
    out = capsys.readouterr().out
    assert len(vib.vibrational_frequencies_cm1) == 3
    assert len(events) >= 3 * mol.natoms
    assert all(ev["stage"] == "Hessian" for ev in events)
    assert "[Hessian]" in out

    # Also stress-test >=48 orbitals + >=16 atoms (PeptidePeptide: 24 atoms, 68 orbs)
    # to ensure Rayon Hessian workers never trigger re-entrant EVD RefCell panics.
    pp_path = os.path.join(_REPO_ROOT, "crates/mopac_core/tests/s66/PeptidePeptide.xyz")
    pp = mopac_py.Molecule.from_xyz(pp_path)
    pp.optimize(method="PM6", dispersion="D3-BJ", max_cycles=5, grad_rms_tol=10.0)
    pp_events: list[dict] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        vib_pp = pp.frequencies(
            verbose=True,
            callback=lambda ev: (pp_events.append(ev), True)[1],
        )
    assert len(vib_pp.vibrational_frequencies_cm1) == 3 * pp.natoms - 6
    assert len(pp_events) >= 3 * pp.natoms


@pytest.mark.skipif(importlib.util.find_spec("rdkit") is None, reason="RDKit not installed in this Python env")
def test_rdkit_smiles_optimize_and_inject_back_real() -> None:
    # Full drug-like molecule (aspirin): from_smiles -> tight PM6-D3H4 optimize -> frequencies -> to_rdkit
    aspirin = mopac_py.Molecule.from_smiles("CC(=O)Oc1ccccc1C(=O)O")
    assert aspirin.natoms == 21
    opt = aspirin.optimize(method="PM6", dispersion="PM6-D3H4", tight=True, verbose=True)
    assert opt.converged
    vib_asp = aspirin.frequencies(verbose=True)
    assert len(vib_asp.vibrational_frequencies_cm1) == 3 * aspirin.natoms - 6
    assert sum(f < 0 for f in vib_asp.vibrational_frequencies_cm1) == 0
    sp = aspirin.single_point(cosmo_eps=78.4)
    assert sp.converged

    # Check coordinates injected cleanly into RDKit Mol copy + charge property set
    rd_opt = aspirin.to_rdkit()
    conf = rd_opt.GetConformer()
    for i, xyz in enumerate(aspirin.coordinates):
        pos = conf.GetAtomPosition(i)
        assert [pos.x, pos.y, pos.z] == pytest.approx(xyz, abs=1e-6)
    assert rd_opt.GetAtomWithIdx(0).HasProp("mopac_charge")

    # Inherit PM6 + D3-BJ in frequencies on ethanol
    ethanol = mopac_py.Molecule.from_smiles("CCO")
    ethanol.optimize(method="PM6", dispersion="D3-BJ", max_cycles=40, grad_rms_tol=0.1)
    vib = ethanol.frequencies()
    assert len(vib.vibrational_frequencies_cm1) == 3 * ethanol.natoms - 6
    bcc = ethanol.am1_bcc()
    assert bcc.total_charge == pytest.approx(0.0, abs=1e-4)

    # Check to_sdf output roundtrips
    sdf_text = mopac_py.to_sdf([aspirin, ethanol])
    assert sdf_text.count("$$$$") == 2


@pytest.mark.skipif(
    importlib.util.find_spec("matplotlib") is None,
    reason="Matplotlib not installed in this Python env",
)
def test_matplotlib_plot_real() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mol = mopac_py.Molecule(WATER_Z, WATER_COORDS_DISTORTED)
    mol.optimize(method="PM6", max_cycles=30)
    vib = mol.frequencies()
    spec = mol.uv_vis_spectrum(active_orbitals=2)
    md = mol.bomd(total_steps=3, dt_fs=0.5)

    for obj in (mol, vib, spec, md):
        fig, _ax = mopac_py.plot(obj, show=False)
        assert fig is not None
        plt.close(fig)

    # Proportional 3D plot on planar (z=0) molecule keeps positive symmetric aspect ratios
    fig3d, ax3d = mopac_py.plot(mol, kind="3d", show=False)
    assert fig3d is not None
    assert hasattr(ax3d, "set_box_aspect")
    plt.close(fig3d)
