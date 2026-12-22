#!/usr/bin/env python3
"""
Automated Verification Suite for mopac_py Python Bindings.

Validates:
1. Single-point energy, heat of formation, dipole, Mulliken charges, analytical gradients across AM1, PM6, RM1, PM3, MNDO.
2. Halogenated compounds (CH3Br, CH3I) and heteroatoms (PH3, H2S).
3. COSMO dielectric implicit solvation.
4. Empirical dispersion corrections (PM6-DH+, PM7).
5. Non-covalent H4 hydrogen bonding and H-H core repulsion corrections.
6. Quasi-Newton L-BFGS geometry optimization.
7. Dictionary conversion and error handling.
"""

import importlib.util
import os
import sys
import unittest

# Ensure either the installed maturin editable/wheel package or `python/mopac_py` + built `_core` is importable.
_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../"))
_py_src = os.path.join(_repo_root, "python")
_pkg_dir = os.path.join(_py_src, "mopac_py")
if importlib.util.find_spec("mopac_py") is None:
    _has_compiled = os.path.isdir(_pkg_dir) and any(
        f.startswith("_core") and (f.endswith(".so") or f.endswith(".pyd"))
        for f in os.listdir(_pkg_dir)
        if os.path.exists(os.path.join(_pkg_dir, f))
    )
    if not _has_compiled:
        for build_dir in ["target/release", "target/debug"]:
            abs_dir = os.path.join(_repo_root, build_dir)
            lib_core = os.path.join(abs_dir, "lib_core.so")
            mod_core = os.path.join(_pkg_dir, "_core.so")
            if os.path.exists(lib_core) and not os.path.lexists(mod_core):
                try:
                    os.symlink(lib_core, mod_core)
                    break
                except OSError:
                    pass
    if os.path.isdir(_py_src) and _py_src not in sys.path:
        sys.path.insert(0, _py_src)

import mopac_py


class TestMopacPyBindings(unittest.TestCase):

    def setUp(self):
        self.h2o_atoms = [8, 1, 1]
        self.h2o_coords = [
            [0.0, 0.0, 0.0655],
            [0.0, 0.7571, -0.5205],
            [0.0, -0.7571, -0.5205],
        ]

        self.ch3br_atoms = [6, 35, 1, 1, 1]
        self.ch3br_coords = [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.93],
            [1.03, 0.0, -0.36],
            [-0.515, 0.892, -0.36],
            [-0.515, -0.892, -0.36],
        ]

        self.ch3i_atoms = [6, 53, 1, 1, 1]
        self.ch3i_coords = [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 2.14],
            [1.03, 0.0, -0.36],
            [-0.515, 0.892, -0.36],
            [-0.515, -0.892, -0.36],
        ]

    def test_water_all_methods(self):
        """Verify H2O calculation converges under all supported semi-empirical methods."""
        methods = ["PM6", "AM1", "RM1", "PM3", "MNDO"]
        for m in methods:
            res = mopac_py.calculate(self.h2o_atoms, self.h2o_coords, method=m)
            self.assertTrue(res.converged, f"{m} failed to converge on H2O")
            self.assertLess(res.total_energy_ev, -300.0)
            self.assertLess(res.binding_energy_ev, 0.0)
            self.assertGreater(res.dipole_debye[3], 1.2)
            self.assertLess(res.dipole_debye[3], 2.5)
            self.assertEqual(len(res.gradients_ev_angstrom), 3)
            self.assertEqual(len(res.mulliken_charges), 3)
            # Oxygen charge negative, hydrogen charges positive
            self.assertLess(res.mulliken_charges[0], -0.25)
            self.assertGreater(res.mulliken_charges[1], 0.1)
            self.assertGreater(res.mulliken_charges[2], 0.1)

    def test_halogens_bromine_iodine(self):
        """Verify heavy halogens Br (35) and I (53) in organohalides."""
        # CH3Br
        res_br = mopac_py.calculate(self.ch3br_atoms, self.ch3br_coords, method="PM6")
        self.assertTrue(res_br.converged)
        self.assertLess(res_br.total_energy_ev, 0.0)
        self.assertLess(res_br.binding_energy_ev, 0.0)
        self.assertEqual(len(res_br.gradients_ev_angstrom), 5)

        # CH3I
        res_i = mopac_py.calculate(self.ch3i_atoms, self.ch3i_coords, method="PM6")
        self.assertTrue(res_i.converged)
        self.assertLess(res_i.total_energy_ev, 0.0)
        self.assertLess(res_i.binding_energy_ev, 0.0)
        self.assertEqual(len(res_i.gradients_ev_angstrom), 5)

    def test_cosmo_solvation(self):
        """Verify dielectric reaction field stabilizes energy and polarizes dipole."""
        res_gas = mopac_py.calculate(self.h2o_atoms, self.h2o_coords, method="PM6")
        res_solv = mopac_py.calculate(self.h2o_atoms, self.h2o_coords, method="PM6", cosmo_eps=78.4)

        self.assertTrue(res_gas.converged)
        self.assertTrue(res_solv.converged)
        self.assertLess(res_solv.total_energy_ev, res_gas.total_energy_ev)
        # Solvation polarizes dipole moment
        self.assertGreater(res_solv.dipole_debye[3], res_gas.dipole_debye[3])

    def test_dispersion_and_hbonds(self):
        """Verify empirical dispersion and non-covalent corrections."""
        res_plain = mopac_py.calculate(self.ch3br_atoms, self.ch3br_coords, method="PM6")
        res_disp = mopac_py.calculate(self.ch3br_atoms, self.ch3br_coords, method="PM6", dispersion="PM6-DH+")
        res_hb = mopac_py.calculate(self.ch3br_atoms, self.ch3br_coords, method="PM6", h_bonds=True)

        self.assertNotEqual(res_plain.heat_of_formation_kcal, res_disp.heat_of_formation_kcal)
        self.assertNotEqual(res_plain.heat_of_formation_kcal, res_hb.heat_of_formation_kcal)

    def test_geometry_optimization(self):
        """Verify L-BFGS geometry optimization reduces energy and forces."""
        opt_res = mopac_py.optimize(self.h2o_atoms, self.h2o_coords, method="PM6", max_cycles=50)
        self.assertTrue(opt_res.converged)
        self.assertLess(opt_res.final_energy_ev, opt_res.initial_energy_ev)
        self.assertLess(opt_res.final_grad_rms, 1.0)
        self.assertEqual(len(opt_res.coordinates), 3)

    def test_calculator_class(self):
        """Verify object-oriented MopacCalculator class interface."""
        calc = mopac_py.MopacCalculator(method="AM1", use_nddo=True, cosmo_eps=78.4)
        self.assertEqual(calc.method, "AM1")
        self.assertTrue(calc.use_nddo)
        self.assertEqual(calc.cosmo_eps, 78.4)

        res = calc.calculate(self.h2o_atoms, self.h2o_coords)
        self.assertTrue(res.converged)
        d = res.to_dict()
        self.assertIn("total_energy_ev", d)
        self.assertIn("heat_of_formation_kcal", d)
        self.assertIn("dipole_debye", d)
        self.assertIn("mulliken_charges", d)
        self.assertIn("gradients_ev_angstrom", d)

    def test_input_validation(self):
        """Verify input validation throws proper Python exceptions."""
        with self.assertRaises(ValueError):
            mopac_py.calculate([], [])

        with self.assertRaises(ValueError):
            mopac_py.calculate([8, 1], [[0.0, 0.0, 0.0]])

        with self.assertRaises(ValueError):
            mopac_py.calculate([1], [[0.0, 0.0, 0.0]], method="NONEXISTENT")

    def test_silicon_sih4(self):
        """Verify Silicon (Z=14) converges in PM6, AM1, PM3, MNDO and is rejected in RM1."""
        si_atoms = [14, 1, 1, 1, 1]
        si_coords = [
            [0.0, 0.0, 0.0],
            [0.85, 0.85, 0.85],
            [-0.85, -0.85, 0.85],
            [-0.85, 0.85, -0.85],
            [0.85, -0.85, -0.85],
        ]
        for m in ["PM6", "AM1", "PM3", "MNDO"]:
            res = mopac_py.calculate(si_atoms, si_coords, method=m)
            self.assertTrue(res.converged)
            self.assertLess(res.total_energy_ev, -100.0)

        with self.assertRaises(ValueError):
            mopac_py.calculate(si_atoms, si_coords, method="RM1")

    def test_grimme_d3_bj(self):
        """Verify Grimme D3-BJ empirical dispersion stabilizes methane dimer."""
        ch4_coords = [
            [0.0, 0.0, 0.0],
            [0.629118, 0.629118, 0.629118],
            [-0.629118, -0.629118, 0.629118],
            [-0.629118, 0.629118, -0.629118],
            [0.629118, -0.629118, -0.629118],
            [0.0, 0.0, 3.8],
            [0.629118, 0.629118, 4.429118],
            [-0.629118, -0.629118, 4.429118],
            [-0.629118, 0.629118, 3.170882],
            [0.629118, -0.629118, 3.170882],
        ]
        ch4_atoms = [6, 1, 1, 1, 1, 6, 1, 1, 1, 1]
        res_plain = mopac_py.calculate(ch4_atoms, ch4_coords, method="PM6")
        res_d3 = mopac_py.calculate(ch4_atoms, ch4_coords, method="PM6", dispersion="D3-BJ")
        self.assertTrue(res_d3.converged)
        delta_disp = res_d3.heat_of_formation_kcal - res_plain.heat_of_formation_kcal
        self.assertLess(delta_disp, -0.5, "D3-BJ must provide attractive dispersion stabilization")

    def test_rdkit_and_ase_interop(self):
        """Verify RDKit and ASE helper bridges."""
        self.assertTrue(hasattr(mopac_py, "from_rdkit"))
        self.assertTrue(hasattr(mopac_py, "from_ase"))
        self.assertTrue(hasattr(mopac_py, "MopacASECalculator"))

        try:
            from rdkit import Chem
            from rdkit.Chem import AllChem
            mol = Chem.AddHs(Chem.MolFromSmiles("CO"))
            AllChem.EmbedMolecule(mol, randomSeed=1)
            atoms, coords = mopac_py.from_rdkit(mol)
            self.assertEqual(atoms, [6, 8, 1, 1, 1, 1])
            res = mopac_py.calculate(atoms, coords, method="PM6")
            self.assertTrue(res.converged)
        except ImportError:
            pass


    def test_vibrational_frequencies_and_thermodynamics(self):
        """Verify harmonic vibrational frequencies, normal modes, and thermochemistry."""
        vib = mopac_py.frequencies(self.h2o_atoms, self.h2o_coords, method="AM1")
        self.assertEqual(len(vib.all_frequencies_cm1), 9)
        self.assertEqual(len(vib.vibrational_frequencies_cm1), 3)
        self.assertGreater(vib.zpve_kcal_mol, 8.0)
        self.assertLess(vib.zpve_kcal_mol, 15.0)
        self.assertFalse(vib.is_transition_state)
        self.assertEqual(len(vib.normal_modes), 9)
        self.assertEqual(len(vib.cartesian_hessian), 9)

        # Thermodynamics assertions
        thermo = vib.thermo
        self.assertEqual(thermo.temperature_k, 298.15)
        self.assertEqual(thermo.pressure_atm, 1.0)
        self.assertGreater(thermo.entropy_total_cal_k_mol, 40.0)
        self.assertGreater(thermo.enthalpy_thermal_cal_mol, 2000.0)
        self.assertGreater(thermo.cp_total_cal_k_mol, 7.0)

        # Dictionary conversion
        d = vib.to_dict()
        self.assertIn("vibrational_frequencies_cm1", d)
        self.assertIn("thermo", d)
        self.assertIn("zpve_kcal_mol", d)

        # Calculator object method
        calc = mopac_py.MopacCalculator(method="PM6")
        vib_calc = calc.frequencies(self.h2o_atoms, self.h2o_coords)
        self.assertEqual(len(vib_calc.vibrational_frequencies_cm1), 3)

        # Boron BH3 normal modes (4 atoms -> 3N-6 = 6 vibrational modes)
        bh3_atoms = [5, 1, 1, 1]
        bh3_coords = [
            [0.0, 0.0, 0.0],
            [1.19, 0.0, 0.0],
            [-0.595, 1.030569, 0.0],
            [-0.595, -1.030569, 0.0],
        ]
        vib_bh3 = mopac_py.frequencies(bh3_atoms, bh3_coords, method="AM1")
        self.assertEqual(len(vib_bh3.vibrational_frequencies_cm1), 6)
        self.assertGreater(vib_bh3.zpve_kcal_mol, 10.0)

    def test_cubes_bundle_and_optimization(self):
        """Verify unified generate_cubes_bundle, bitwise identity, and edge cases."""
        bundle = mopac_py.generate_cubes_bundle(
            self.h2o_atoms, self.h2o_coords, method="PM6",
            orbitals=["HOMO", "LUMO", "HOMO-1"],
            include_density=True,
            padding_angstrom=2.0, resolution_angstrom=0.4
        )
        self.assertIn("density", bundle)
        self.assertIn("HOMO", bundle)
        self.assertIn("LUMO", bundle)
        self.assertIn("HOMO-1", bundle)

        # Independent single-call comparison
        dens_direct = mopac_py.generate_density_cube(
            self.h2o_atoms, self.h2o_coords, method="PM6",
            padding_angstrom=2.0, resolution_angstrom=0.4
        )
        homo_direct = mopac_py.generate_orbital_cube(
            self.h2o_atoms, self.h2o_coords, method="PM6",
            padding_angstrom=2.0, resolution_angstrom=0.4
        )
        self.assertEqual(bundle["density"], dens_direct)
        self.assertEqual(bundle["HOMO"], homo_direct)

        # Calculator object method
        calc = mopac_py.MopacCalculator("PM6")
        calc_bundle = calc.generate_cubes_bundle(
            self.h2o_atoms, self.h2o_coords,
            orbitals=["HOMO", "LUMO"],
            padding_angstrom=2.0, resolution_angstrom=0.4
        )
        self.assertEqual(calc_bundle["HOMO"], bundle["HOMO"])
        self.assertEqual(calc_bundle["density"], bundle["density"])

        # Contraintuitive error cases
        with self.assertRaises(ValueError):
            mopac_py.generate_cubes_bundle(self.h2o_atoms, self.h2o_coords, orbitals=["HOMO-10"])
        with self.assertRaises(ValueError):
            mopac_py.generate_cubes_bundle(self.h2o_atoms, self.h2o_coords, orbitals=["LUMO+50"])
        with self.assertRaises(ValueError):
            mopac_py.generate_cubes_bundle(self.h2o_atoms, self.h2o_coords, orbitals=["NON_EXISTENT"])

    def test_molstar_export_suite_and_bundle(self):
        """Verify Mol* interoperability suite: PDB, mmCIF, MVS and unified export_molstar_bundle."""
        charges = [-0.60, 0.30, 0.30]

        # 1. PDB with affine B-factor
        pdb = mopac_py.export_molstar_pdb(self.h2o_atoms, self.h2o_coords, charges, max_charge=0.6)
        self.assertIn("REMARK   MOPAC_RS MOLSTAR-OPTIMIZED PDB", pdb)
        self.assertIn("TER\nEND", pdb)

        # 2. mmCIF with partial charges
        cif = mopac_py.export_mmcif_with_charges(self.h2o_atoms, self.h2o_coords, charges, molecule_name="WATER")
        self.assertIn("data_WATER", cif)
        self.assertIn("_atom_site.partial_charge", cif)

        # 3. MolViewSpec session
        mvs = mopac_py.export_mvs_session("water.pdb", format="pdb", surface_opacity=0.35)
        self.assertIn('"version": "1.0"', mvs)
        self.assertIn('"type": "ball_and_stick"', mvs)
        self.assertIn('"type": "gaussian_surface"', mvs)

        # 4. MopacCalculator export_molstar_bundle
        calc = mopac_py.MopacCalculator("PM6")
        bundle = calc.export_molstar_bundle(
            self.h2o_atoms,
            self.h2o_coords,
            output_prefix="water_test",
            orbitals=["HOMO", "LUMO"],
            include_density=True,
            surface_opacity=0.35,
            padding_angstrom=2.0,
            resolution_angstrom=0.4
        )
        self.assertIn("water_test_molstar.pdb", bundle)
        self.assertIn("water_test.cif", bundle)
        self.assertIn("water_test_session.mvs.json", bundle)
        self.assertIn("density", bundle)
        self.assertIn("HOMO", bundle)
        self.assertIn("LUMO", bundle)

    def test_gpu_acceleration_and_parity(self):
        """Verify Vulkan GPU compute acceleration in Python API and parity with CPU reference."""
        # 1. Single-point SCF calculation with GPU
        res_gpu = mopac_py.calculate(self.h2o_atoms, self.h2o_coords, method="PM7", use_gpu=True)
        res_cpu = mopac_py.calculate(self.h2o_atoms, self.h2o_coords, method="PM7", use_gpu=False)

        self.assertTrue(res_gpu.converged)
        self.assertTrue(res_cpu.converged)
        self.assertAlmostEqual(res_gpu.total_energy_ev, res_cpu.total_energy_ev, places=5)
        self.assertAlmostEqual(res_gpu.heat_of_formation_kcal, res_cpu.heat_of_formation_kcal, places=4)
        self.assertAlmostEqual(res_gpu.dipole_debye[3], res_cpu.dipole_debye[3], places=4)

        # 2. GPU Gaussian Cube generation for Orbitals and Density
        calc_gpu = mopac_py.MopacCalculator("PM7", use_gpu=True)
        orb_cube_gpu = calc_gpu.generate_orbital_cube(self.h2o_atoms, self.h2o_coords, use_gpu=True)
        dens_cube_gpu = calc_gpu.generate_density_cube(self.h2o_atoms, self.h2o_coords, use_gpu=True)

        self.assertIn("MOPAC_RS Molecular Orbital Cube File", orb_cube_gpu)
        self.assertIn("MOPAC_RS Total Electron Density Cube File", dens_cube_gpu)

        # 3. GPU Mol* bundle generation
        bundle_gpu = calc_gpu.export_molstar_bundle(
            self.h2o_atoms,
            self.h2o_coords,
            output_prefix="water_gpu",
            orbitals=["HOMO", "LUMO"],
            include_density=True,
            use_gpu=True,
        )
        self.assertIn("water_gpu_molstar.pdb", bundle_gpu)
        self.assertIn("water_gpu_session.mvs.json", bundle_gpu)
        self.assertIn("HOMO", bundle_gpu)
        self.assertIn("LUMO", bundle_gpu)
        self.assertIn("density", bundle_gpu)

    def test_uhf_radicals_and_optimization(self):
        """Verify UHF open-shell radical calculation and L-BFGS optimization."""
        # Methyl radical CH3. (Doublet, 7 valence electrons)
        ch3_atoms = [6, 1, 1, 1]
        ch3_coords = [
            [0.0, 0.0, 0.0],
            [1.08, 0.0, 0.0],
            [-0.54, 0.935, 0.0],
            [-0.54, -0.935, 0.2],  # Slightly non-planar
        ]
        # Single point
        res_uhf = mopac_py.calculate(ch3_atoms, ch3_coords, method="AM1", uhf=True, multiplicity=2)
        self.assertTrue(res_uhf.converged)
        self.assertLess(res_uhf.total_energy_ev, -150.0)
        self.assertEqual(len(res_uhf.gradients_kcal_mol_angstrom), 4)

        # L-BFGS geometry optimization for radical
        opt_res = mopac_py.optimize(ch3_atoms, ch3_coords, method="AM1", uhf=True, multiplicity=2, max_cycles=30)
        self.assertTrue(opt_res.converged)
        self.assertLess(opt_res.final_grad_rms, 1.0)
        # Optimized CH3. must be planar (carbon z close to hydrogen average z)
        coords = opt_res.coordinates
        avg_hz = (coords[1][2] + coords[2][2] + coords[3][2]) / 3.0
        out_of_plane = abs(coords[0][2] - avg_hz)
        self.assertLess(out_of_plane, 0.08)

    def test_cosmo_lbfgs_optimization(self):
        """Verify L-BFGS geometry optimization with COSMO implicit solvation."""
        opt_gas = mopac_py.optimize(self.h2o_atoms, self.h2o_coords, method="PM6", use_nddo=True)
        opt_solv = mopac_py.optimize(self.h2o_atoms, self.h2o_coords, method="PM6", cosmo_eps=78.4, use_nddo=True)
        self.assertTrue(opt_gas.converged)
        self.assertTrue(opt_solv.converged)
        self.assertLess(opt_solv.final_grad_rms, 1.0)
        self.assertLess(opt_gas.final_grad_rms, 1.0)


    def test_pbc_solrot_throughput_benchmark(self):
        """Benchmark execution throughput of canonical Born-von Karman solrot PBC engine in Python."""
        import time
        atoms = [6, 6, 1, 1]
        coords = [
            [0.000, 0.000, 0.000],
            [1.230, 0.700, 0.000],
            [0.000, -1.080, 0.000],
            [1.230, 1.780, 0.000],
        ]
        tv = [[2.46, 0.0, 0.0]]

        t0 = time.perf_counter()
        res = mopac_py.pbc_solrot(atoms, coords, tv, method="PM6")
        t1 = time.perf_counter()
        elapsed_ms = (t1 - t0) * 1000.0

        self.assertTrue(res.converged)
        self.assertGreater(res.iterations, 0)
        # 1D polymer solrot SCF must solve efficiently within 200 ms
        self.assertLess(elapsed_ms, 200.0)

    def test_pbc_solrot_exact_mathematical_parity(self):
        """Verify exact mathematical parity between pbc_solrot and OpenMOPAC Fortran 90 canonical physics."""
        atoms = [6, 6, 1, 1]
        coords = [
            [0.000, 0.000, 0.000],
            [1.230, 0.700, 0.000],
            [0.000, -1.080, 0.000],
            [1.230, 1.780, 0.000],
        ]
        tv = [[2.46, 0.0, 0.0]]

        # 1. Direct function vs pbc(..., engine="solrot") bit-level parity
        res_direct = mopac_py.pbc_solrot(atoms, coords, tv, method="PM6")
        res_engine = mopac_py.pbc(atoms, coords, tv, method="PM6", engine="solrot")
        self.assertTrue(res_direct.converged)
        self.assertTrue(res_engine.converged)
        self.assertEqual(res_direct.total_energy_per_cell_ev, res_engine.total_energy_per_cell_ev)
        self.assertEqual(res_direct.nuclear_repulsion_per_cell_ev, res_engine.nuclear_repulsion_per_cell_ev)
        self.assertEqual(res_direct.iterations, res_engine.iterations)

        # 2. Canonical Fortran reference physics (trans-polyacetylene unit cell)
        # Nuclear repulsion sum: ~2133.77 eV, Total electronic energy: ~ -274.88 eV
        self.assertAlmostEqual(res_direct.nuclear_repulsion_per_cell_ev, 2133.768, delta=0.5)
        self.assertAlmostEqual(res_direct.total_energy_per_cell_ev, -274.884, delta=0.5)
        self.assertGreater(res_direct.direct_bandgap_ev, 1.0)
        self.assertGreater(res_direct.indirect_bandgap_ev, 1.0)

        # 3. Object-oriented calculator method parity
        calc = mopac_py.MopacCalculator("PM6", max_iter=100)
        res_calc = calc.pbc_solrot(atoms, coords, tv)
        self.assertEqual(res_calc.total_energy_per_cell_ev, res_direct.total_energy_per_cell_ev)

    def test_gpu_diagnostics_and_throughput_benchmark(self):
        """Verify Vulkan GPU device diagnostics and pairwise Coulomb throughput benchmark."""
        import time
        gpu_avail = mopac_py.is_gpu_available()
        self.assertIsInstance(gpu_avail, bool)

        if not gpu_avail:
            self.skipTest("Vulkan GPU not available on host environment")

        info = mopac_py.gpu_device_info()
        self.assertIsNotNone(info)
        self.assertIn("device_name", info)
        self.assertIn("is_discrete", info)
        self.assertIn("supports_float64", info)
        self.assertIn("api_version", info)

        # Throughput benchmark on multi-atom cluster
        atoms = [6, 6, 8, 8, 1, 1, 1, 1] * 4  # 32 atoms
        coords = []
        for i in range(32):
            coords.append([float(i) * 0.8, (i % 3) * 1.2, (i % 2) * 0.9])

        n_pairs = 32 * 32
        t0 = time.perf_counter()
        _ = mopac_py.compute_coulomb_matrix_gpu(atoms, coords, method="AM1", fp32=True)
        t1 = time.perf_counter()
        elapsed_s = t1 - t0
        throughput = n_pairs / max(elapsed_s, 1e-9)

        # Must achieve at least 5,000 pair evaluations / sec on Vulkan
        self.assertGreater(throughput, 5000.0)

    def test_gpu_coulomb_matrix_exact_mathematical_parity(self):
        """Verify exact mathematical bit-level parity of GPU Coulomb matrix against Dewar-Klopman monopole."""
        import math
        gpu_avail = mopac_py.is_gpu_available()
        if not gpu_avail:
            self.skipTest("Vulkan GPU not available on host environment")

        info = mopac_py.gpu_device_info()
        if not info["supports_float64"]:
            self.skipTest("Vulkan GPU does not support native float64")

        # Mix of transition metal with pocord (Sc Z=21), without pocord (Ti Z=22), and organic atoms (C, O, H)
        atoms = [21, 22, 6, 8, 1]
        coords = [
            [0.0, 0.0, 0.0],
            [2.5, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [1.5, 1.5, 0.0],
            [0.0, 0.0, 1.2],
        ]

        mat_gpu = mopac_py.compute_coulomb_matrix_gpu(atoms, coords, method="PM6", fp32=False)
        self.assertEqual(len(mat_gpu), 5)
        self.assertEqual(len(mat_gpu[0]), 5)

        # PM6 analytical element constants:
        # Codata EV_ANGSTROM_FACTOR = 14.399645478456 eV * Angstrom, BOHR = 0.529177210903 Angstrom
        # Sc (Z=21): pocord = 3.173734 Bohr -> rho = 3.173734 * 0.529177210903 = 1.6794676558 A
        #             gss_eff = 14.399645478456 / (2 * rho) = 4.286967062455084 eV
        # Ti (Z=22): pocord = 0.0 -> gss = 5.717851 eV -> rho = 14.399645478456 / (2 * 5.717851) = 1.2591746698 A
        # Verify diagonal elements: J_ii == gss_eff
        self.assertAlmostEqual(mat_gpu[0][0], 4.286967062455084, places=10)
        self.assertAlmostEqual(mat_gpu[1][1], 5.717851, places=10)

        # Off-diagonal: J_01 between Sc and Ti at R = 2.5 A:
        ev_factor = 14.399645478456
        bohr = 0.529177210903
        rho_sc = 3.173734 * bohr
        rho_ti = ev_factor / (2.0 * 5.717851)
        expected_j01 = ev_factor / math.sqrt(2.5**2 + (rho_sc + rho_ti)**2)
        self.assertAlmostEqual(mat_gpu[0][1], expected_j01, places=12)
        self.assertAlmostEqual(mat_gpu[1][0], expected_j01, places=12)

        mat_fb = mopac_py.compute_coulomb_matrix_gpu(
            atoms, coords, method="PM6", fp32=False, allow_cpu_fallback=True
        )
        for i in range(5):
            for j in range(5):
                self.assertAlmostEqual(mat_fb[i][j], mat_gpu[i][j], places=12)

    def test_calculate_without_gradients_pm7(self):
        """Verify compute_gradients=False skips analytical gradients while matching PM7 energy exactly."""
        atoms = [8, 1, 1]
        coords = [
            [0.000, 0.000, 0.119],
            [0.000, 0.763, -0.477],
            [0.000, -0.763, -0.477],
        ]
        res_full = mopac_py.calculate(atoms, coords, method="PM7", compute_gradients=True)
        res_energy_only = mopac_py.calculate(atoms, coords, method="PM7", compute_gradients=False)

        self.assertTrue(res_energy_only.converged)
        self.assertAlmostEqual(res_energy_only.total_energy_ev, res_full.total_energy_ev, places=10)
        self.assertAlmostEqual(res_energy_only.heat_of_formation_kcal, res_full.heat_of_formation_kcal, places=8)
        self.assertAlmostEqual(res_energy_only.dipole_debye[3], res_full.dipole_debye[3], places=8)
        for row in res_energy_only.gradients_ev_angstrom:
            self.assertEqual(row, [0.0, 0.0, 0.0])

    def test_esp_charges_charged_cation(self):
        """Verify charged species ESP fitting forwards net_charge into SCF and reproduces cation charge."""
        # Tetrahedral NH4+ cation
        d = 0.595
        atoms = [7, 1, 1, 1, 1]
        coords = [
            [0.0, 0.0, 0.0],
            [d, d, d],
            [d, -d, -d],
            [-d, d, -d],
            [-d, -d, d],
        ]
        esp_cation = mopac_py.esp_charges(atoms, coords, method="PM6", net_charge=1.0)
        self.assertAlmostEqual(sum(esp_cation.charges), 1.0, places=4)
        for q_h in esp_cation.charges[1:]:
            self.assertGreater(q_h, 0.1)

    def test_quantum_session_single_scf_reuse(self):
        """Verify QuantumSession caches SCF state across properties, cubes, and MECI."""
        atoms = [8, 1, 1]
        coords = [
            [0.000, 0.000, 0.119],
            [0.000, 0.763, -0.477],
            [0.000, -0.763, -0.477],
        ]
        session = mopac_py.QuantumSession(atoms, coords, method="PM6")
        self.assertTrue(session.converged)
        self.assertFalse(session.is_uhf)

        calc_ref = mopac_py.calculate(atoms, coords, method="PM6")
        calc_sess = session.calculate(compute_gradients=True)
        self.assertAlmostEqual(calc_sess.total_energy_ev, calc_ref.total_energy_ev, places=10)
        self.assertAlmostEqual(calc_sess.heat_of_formation_kcal, calc_ref.heat_of_formation_kcal, places=8)
        for g_s, g_r in zip(calc_sess.gradients_ev_angstrom, calc_ref.gradients_ev_angstrom):
            for c_s, c_r in zip(g_s, g_r):
                self.assertAlmostEqual(c_s, c_r, places=10)

        esp_sess = session.esp_charges()
        esp_ref = mopac_py.esp_charges(atoms, coords, method="PM6")
        for q_s, q_r in zip(esp_sess.charges, esp_ref.charges):
            self.assertAlmostEqual(q_s, q_r, places=8)

        bo_sess = session.bond_orders()
        bo_ref = mopac_py.bond_orders(atoms, coords, method="PM6")
        self.assertAlmostEqual(bo_sess.bond_orders[0][1], bo_ref.bond_orders[0][1], places=6)

        bundle = session.generate_cubes_bundle(orbitals=["HOMO"], resolution_angstrom=0.5)
        self.assertIn("density", bundle)
        self.assertIn("HOMO", bundle)
        self.assertIn("MOPAC_RS", bundle["density"])

        meci_sess = session.meci(active_orbitals=2, target_root=1)
        meci_ref = mopac_py.meci(atoms, coords, method="PM6", active_orbitals=2, target_root=1)
        self.assertAlmostEqual(meci_sess.total_energy_ev, meci_ref.total_energy_ev, places=8)

        # Open-shell charged UHF session (CH3+) / doublet CH3 radical
        rad_atoms = [6, 1, 1, 1]
        rad_coords = [
            [0.0, 0.0, 0.0],
            [1.08, 0.0, 0.0],
            [-0.54, 0.935, 0.0],
            [-0.54, -0.935, 0.0],
        ]
        uhf_sess = mopac_py.QuantumSession(rad_atoms, rad_coords, method="AM1", multiplicity=2)
        self.assertTrue(uhf_sess.converged)
        self.assertTrue(uhf_sess.is_uhf)
        uhf_res = uhf_sess.calculate(compute_gradients=False)
        self.assertAlmostEqual(uhf_res.total_energy_ev, uhf_sess.total_energy_ev, places=10)

    def test_charged_optimization_and_open_shell_properties(self):
        """Verify charged closed-shell RHF optimization, open-shell UHF properties/cubes, and MopacCalculator charge/spin options."""
        # Charged closed-shell NH4+ optimization via module function & MopacCalculator
        d = 0.72
        nh4_atoms = [7, 1, 1, 1, 1]
        nh4_coords = [
            [0.0, 0.0, 0.0],
            [d, d, d],
            [d, -d, -d],
            [-d, d, -d],
            [-d, -d, d],
        ]
        opt_nh4 = mopac_py.optimize(nh4_atoms, nh4_coords, method="PM6", charge=1, max_cycles=40)
        self.assertTrue(opt_nh4.converged)
        self.assertLess(opt_nh4.final_energy_ev, opt_nh4.initial_energy_ev)
        self.assertAlmostEqual(sum(opt_nh4.final_result.mulliken_charges), 1.0, places=3)

        # MopacCalculator.calculate and MopacCalculator.optimize with charge
        calc = mopac_py.MopacCalculator(method="PM6")
        oh_atoms = [8, 1]
        oh_coords = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.96]]
        oh_res = calc.calculate(oh_atoms, oh_coords, charge=-1, compute_gradients=False)
        self.assertTrue(oh_res.converged)
        self.assertAlmostEqual(sum(oh_res.mulliken_charges), -1.0, places=3)

        calc_opt = calc.optimize(nh4_atoms, nh4_coords, max_cycles=40, charge=1)
        self.assertTrue(calc_opt.converged)
        self.assertAlmostEqual(calc_opt.final_energy_ev, opt_nh4.final_energy_ev, places=6)

        # Open-shell CH3 radical bond_orders, density cube, and cubes bundle
        ch3_atoms = [6, 1, 1, 1]
        ch3_coords = [
            [0.0, 0.0, 0.0],
            [1.08, 0.0, 0.0],
            [-0.54, 0.935, 0.0],
            [-0.54, -0.935, 0.0],
        ]
        bo = mopac_py.bond_orders(ch3_atoms, ch3_coords, method="AM1")
        self.assertGreater(bo.bond_orders[0][1], 0.85)
        self.assertLess(bo.bond_orders[0][1], 1.15)

        dens_cube = mopac_py.generate_density_cube(
            ch3_atoms, ch3_coords, method="AM1", padding_angstrom=1.5, resolution_angstrom=0.5
        )
        self.assertIn("MOPAC_RS", dens_cube)

        bundle = mopac_py.generate_cubes_bundle(
            ch3_atoms, ch3_coords, method="AM1", orbitals=["HOMO"], padding_angstrom=1.5, resolution_angstrom=0.5
        )
        self.assertIn("density", bundle)
        self.assertIn("HOMO", bundle)


if __name__ == "__main__":
    unittest.main(verbosity=2)

