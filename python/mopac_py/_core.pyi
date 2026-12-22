"""PEP 561 typing stubs for the native PyO3 extension module `mopac_py._core`."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

__version__: str

Coords3D = Sequence[Sequence[float]]
ExtCharge = Sequence[float]
ProgressCallback = Callable[[Dict[str, Any]], Optional[bool]]
BatchItem = Tuple[Sequence[int], Coords3D]

class CalculationResult:
    total_energy_ev: float
    electronic_energy_ev: float
    nuclear_repulsion_ev: float
    binding_energy_ev: float
    heat_of_formation_kcal: float
    gradients_ev_angstrom: List[List[float]]
    gradients_kcal_mol_angstrom: List[List[float]]
    dipole_debye: List[float]
    atomic_charges: List[float]
    mulliken_charges: List[float]
    converged: bool
    scf_iterations: int
    homo_energy_ev: float
    lumo_energy_ev: float
    homo_lumo_gap_ev: float
    gpu_used: bool
    gpu_fallback_reason: Optional[str]
    def to_dict(self) -> Dict[str, Any]: ...
    def _repr_html_(self) -> str: ...

class OptimizationPyResult:
    converged: bool
    cycles: int
    initial_energy_ev: float
    final_energy_ev: float
    final_heat_of_formation_kcal: float
    final_grad_rms: float
    final_grad_max: float
    final_grad_rms_kcal_mol_angstrom: float
    final_grad_max_kcal_mol_angstrom: float
    final_grad_rms_ev_angstrom: float
    final_grad_max_ev_angstrom: float
    coordinates: List[List[float]]
    final_result: CalculationResult
    def to_dict(self) -> Dict[str, Any]: ...
    def _repr_html_(self) -> str: ...

class TransitionStatePyResult:
    converged: bool
    cycles: int
    final_energy_ev: float
    final_heat_of_formation_kcal: float
    initial_grad_rms: float
    final_grad_rms: float
    final_grad_max: float
    initial_grad_rms_kcal_mol_angstrom: float
    final_grad_rms_kcal_mol_angstrom: float
    final_grad_max_kcal_mol_angstrom: float
    initial_grad_rms_ev_angstrom: float
    final_grad_rms_ev_angstrom: float
    final_grad_max_ev_angstrom: float
    ts_mode_eigenvalue: float
    ts_mode_index: int
    coordinates: List[List[float]]
    final_result: CalculationResult
    def to_dict(self) -> Dict[str, Any]: ...
    def _repr_html_(self) -> str: ...

class NormalModePy:
    frequency_cm1: float
    reduced_mass_amu: float
    force_constant_mdyne_a: float
    displacements: List[List[float]]
    def to_dict(self) -> Dict[str, Any]: ...

class ThermodynamicsPy:
    temperature_k: float
    pressure_atm: float
    zpve_kcal_mol: float
    e_vib_cal_mol: float
    e_rot_cal_mol: float
    e_trans_cal_mol: float
    enthalpy_thermal_cal_mol: float
    cv_vib_cal_k_mol: float
    cv_rot_cal_k_mol: float
    cp_trans_cal_k_mol: float
    cp_total_cal_k_mol: float
    entropy_vib_cal_k_mol: float
    entropy_rot_cal_k_mol: float
    entropy_trans_cal_k_mol: float
    entropy_total_cal_k_mol: float
    gibbs_correction_kcal_mol: float
    def to_dict(self) -> Dict[str, Any]: ...
    def _repr_html_(self) -> str: ...

class VibrationalResultPy:
    all_frequencies_cm1: List[float]
    vibrational_frequencies_cm1: List[float]
    normal_modes: List[NormalModePy]
    zpve_kcal_mol: float
    thermo: ThermodynamicsPy
    is_transition_state: bool
    cartesian_hessian: List[List[float]]
    def to_dict(self) -> Dict[str, Any]: ...
    def _repr_html_(self) -> str: ...

class EspResultPy:
    charges: List[float]
    dipole_debye: List[float]
    dipole_magnitude_debye: float
    rms_error_ev: float
    num_grid_points: int
    def to_dict(self) -> Dict[str, Any]: ...
    def _repr_html_(self) -> str: ...

class IrcPointPy:
    path_coordinate: float
    energy_ev: float
    heat_of_formation_kcal: float
    coordinates: List[List[float]]
    cartesian_gradient_rms: float
    cartesian_gradient_rms_kcal_mol_angstrom: float
    cartesian_gradient_rms_ev_angstrom: float
    mass_weighted_gradient_rms: float
    def to_dict(self) -> Dict[str, Any]: ...

class IrcPyResult:
    points: List[IrcPointPy]
    ts_point_index: int
    forward_converged: bool
    reverse_converged: bool
    def to_dict(self) -> Dict[str, Any]: ...

class DrcFramePy:
    step: int
    time_fs: float
    potential_energy_ev: float
    kinetic_energy_ev: float
    total_energy_ev: float
    temperature_k: float
    coordinates: List[List[float]]
    velocities: List[List[float]]
    forces: List[List[float]]
    def to_dict(self) -> Dict[str, Any]: ...

class DrcPyResult:
    frames: List[DrcFramePy]
    initial_energy_ev: float
    final_energy_ev: float
    energy_drift_ev_per_ps: float
    max_energy_drift_ev: float
    average_temperature_k: float
    def to_dict(self) -> Dict[str, Any]: ...

class SaddlePointPy:
    cycle: int
    moving_structure: int
    distance: float
    heat_of_formation_kcal: float
    total_energy_ev: float
    grad_rms: float
    grad_rms_kcal_mol_angstrom: float
    grad_rms_ev_angstrom: float
    coordinates: List[List[float]]
    def to_dict(self) -> Dict[str, Any]: ...

class SaddlePyResult:
    converged: bool
    num_cycles: int
    final_distance: float
    transition_state_coordinates: List[List[float]]
    transition_state_energy_ev: float
    transition_state_heat_of_formation_kcal: float
    barrier_forward_kcal: float
    barrier_reverse_kcal: float
    trajectory: List[SaddlePointPy]
    final_result: CalculationResult
    ts_refinement: Optional[TransitionStatePyResult]
    def to_dict(self) -> Dict[str, Any]: ...

class CiStatePy:
    root: int
    energy_ev: float
    excitation_energy_ev: float
    excitation_energy_cm1: float
    wavelength_nm: float
    multiplicity: int
    spin_label: str
    s_squared: float
    transition_dipole_debye: List[float]
    dipole_strength_debye: float
    polarization_angstrom2: List[float]
    oscillator_strength: float

class MeciPyResult:
    states: List[CiStatePy]
    num_microstates: int
    target_root: int
    ci_energy_correction_ev: float
    electronic_energy_ev: float
    total_energy_ev: float
    heat_of_formation_kcal: float
    gradients_kcal_mol_angstrom: List[List[float]]
    def _repr_html_(self) -> str: ...

class UvVisSpectrumPy:
    wavelengths_nm: List[float]
    extinction_coefficients: List[float]
    lambda_max_nm: float
    epsilon_max: float
    def _repr_html_(self) -> str: ...

class PbcResultPy:
    converged: bool
    iterations: int
    total_energy_per_cell_ev: float
    electronic_energy_per_cell_ev: float
    nuclear_repulsion_per_cell_ev: float
    heat_of_formation_kcal_mol: float
    vbm_energy_ev: float
    cbm_energy_ev: float
    direct_bandgap_ev: float
    indirect_bandgap_ev: float
    band_energies_ev: List[List[float]]
    dos_energies_ev: List[float]
    dos_values: List[float]

class PolarizabilityPyResult:
    alpha_tensor: List[List[float]]
    alpha_isotropic_au: float
    alpha_isotropic_angstrom3: float
    alpha_anisotropy_au: float
    alpha_eigenvalues: List[float]
    alpha_eigenvectors: List[List[float]]
    alpha_raw_tensor: List[List[float]]
    alpha_raw_isotropic_au: float
    alpha_raw_isotropic_angstrom3: float
    beta_vector: List[float]
    beta_total_au: float
    beta_total_esu: float
    gamma_diag: List[float]
    gamma_average_au: float
    gamma_average_esu: float
    dipole_debye: List[float]
    unperturbed_energy_ev: float

class MozymeLmoPy:
    index: int
    lmo_type: str
    is_occupied: bool
    atom_indices: List[int]
    ao_indices: List[int]
    coeffs: List[float]
    energy_ev: float
    def to_dict(self) -> Dict[str, Any]: ...

class MozymePyResult:
    converged: bool
    iterations: int
    electronic_energy_ev: float
    nuclear_repulsion_ev: float
    total_energy_ev: float
    heat_of_formation_kcal: float
    atomic_charges: List[float]
    lmos: List[MozymeLmoPy]
    def to_dict(self) -> Dict[str, Any]: ...
    def _repr_html_(self) -> str: ...

class Am1BccPyResult:
    initial_charges: List[float]
    bond_charge_corrections: List[float]
    bcc_charges: List[float]
    total_charge: float
    def to_dict(self) -> Dict[str, Any]: ...
    def _repr_html_(self) -> str: ...

class BondOrderPyResult:
    bond_orders: List[List[float]]
    valencies: List[float]
    active_charges: List[float]
    self_charges: List[float]
    free_valencies: List[float]
    def to_dict(self) -> Dict[str, Any]: ...
    def _repr_html_(self) -> str: ...

class StructurePy:
    title: str
    atomic_numbers: List[int]
    symbols: List[str]
    coordinates: List[List[float]]
    source_pdb: Optional[str]
    atom_names: List[Optional[str]]
    residue_names: List[Optional[str]]
    chain_ids: List[Optional[str]]
    residue_seqs: List[Optional[int]]
    def __len__(self) -> int: ...

class BomdFramePy:
    step: int
    time_fs: float
    potential_energy_ev: float
    kinetic_energy_ev: float
    total_energy_ev: float
    temperature_k: float
    scf_iterations: int
    coordinates: List[List[float]]
    velocities: List[List[float]]
    forces: List[List[float]]
    mulliken_charges: List[float]

class BomdPyResult:
    frames: List[BomdFramePy]
    initial_energy_ev: float
    final_energy_ev: float
    energy_drift_ev_per_ps: float
    max_energy_drift_ev: float
    average_temperature_k: float
    mean_scf_iterations: float
    wall_time_ms: float
    ms_per_step: float
    versor_enabled: bool
    dcd_path: Optional[str]
    extxyz_path: Optional[str]
    pdb_path: Optional[str]
    mvs_path: Optional[str]
    def _repr_html_(self) -> str: ...

class MopacCalculator:
    method: str
    use_nddo: bool
    cosmo_eps: Optional[float]
    dispersion: Optional[str]
    h_bonds: bool
    max_iter: int
    use_gpu: bool
    alpb: bool
    gb: bool
    solvent_eps: float
    charge: int
    def __init__(
        self,
        method: str = "PM6",
        use_nddo: bool = True,
        cosmo_eps: Optional[float] = None,
        dispersion: Optional[str] = None,
        h_bonds: bool = False,
        max_iter: int = 60,
        use_gpu: bool = False,
        alpb: bool = False,
        gb: bool = False,
        solvent_eps: float = 78.4,
        charge: int = 0,
    ) -> None: ...
    def calculate(
        self,
        atomic_numbers: Sequence[int],
        coordinates: Coords3D,
        energy_tol_ev: Optional[float] = None,
        density_tol: Optional[float] = None,
        level_shift_ev: Optional[float] = None,
        damping: Optional[float] = None,
        uhf: Optional[bool] = None,
        multiplicity: Optional[int] = None,
        charge: Optional[int] = None,
        compute_gradients: Optional[bool] = None,
        external_charges: Optional[Sequence[ExtCharge]] = None,
        verbose: Optional[bool] = None,
        callback: Optional[ProgressCallback] = None,
        timeout_s: Optional[float] = None,
        n_threads: Optional[int] = None,
    ) -> CalculationResult: ...
    def optimize(
        self,
        atomic_numbers: Sequence[int],
        coordinates: Coords3D,
        max_cycles: Optional[int] = None,
        grad_rms_tol: Optional[float] = None,
        grad_max_tol: Optional[float] = None,
        uhf: Optional[bool] = None,
        multiplicity: Optional[int] = None,
        charge: Optional[int] = None,
        external_charges: Optional[Sequence[ExtCharge]] = None,
        verbose: Optional[bool] = None,
        callback: Optional[ProgressCallback] = None,
        timeout_s: Optional[float] = None,
        n_threads: Optional[int] = None,
    ) -> OptimizationPyResult: ...
    def frequencies(
        self,
        atomic_numbers: Sequence[int],
        coordinates: Coords3D,
        temperature_k: Optional[float] = None,
        pressure_atm: Optional[float] = None,
        rotational_symmetry_number: Optional[float] = None,
        step_size_angstrom: Optional[float] = None,
        project_external: Optional[bool] = None,
        custom_masses: Optional[Sequence[float]] = None,
        charge: Optional[int] = None,
        external_charges: Optional[Sequence[ExtCharge]] = None,
        verbose: Optional[bool] = None,
        callback: Optional[ProgressCallback] = None,
        timeout_s: Optional[float] = None,
        n_threads: Optional[int] = None,
    ) -> VibrationalResultPy: ...
    def generate_cubes_bundle(
        self,
        atomic_numbers: Sequence[int],
        coordinates: Coords3D,
        orbitals: Optional[Sequence[str]] = None,
        include_density: bool = True,
        padding_angstrom: float = 3.5,
        resolution_angstrom: float = 0.25,
        output_dir: Optional[str] = None,
        use_gpu: Optional[bool] = None,
        resolution: Optional[float] = None,
        padding: Optional[float] = None,
        n_threads: Optional[int] = None,
    ) -> Dict[str, str]: ...
    def export_molstar_bundle(
        self,
        atomic_numbers: Sequence[int],
        coordinates: Coords3D,
        output_prefix: str = "molstar_output",
        orbitals: Optional[Sequence[str]] = None,
        include_density: bool = True,
        surface_opacity: float = 0.45,
        padding_angstrom: float = 3.5,
        resolution_angstrom: float = 0.25,
        use_esp: bool = False,
        use_gpu: Optional[bool] = None,
        output_dir: Optional[str] = None,
        charge: Optional[int] = None,
        n_threads: Optional[int] = None,
    ) -> Dict[str, Any]: ...
    def generate_density_cube(
        self,
        atomic_numbers: Sequence[int],
        coordinates: Coords3D,
        padding_angstrom: float = 3.5,
        resolution_angstrom: float = 0.25,
        output_path: Optional[str] = None,
        use_gpu: Optional[bool] = None,
        resolution: Optional[float] = None,
        padding: Optional[float] = None,
        n_threads: Optional[int] = None,
    ) -> str: ...
    def generate_orbital_cube(
        self,
        atomic_numbers: Sequence[int],
        coordinates: Coords3D,
        orbital: Optional[Union[int, str]] = None,
        padding_angstrom: float = 3.5,
        resolution_angstrom: float = 0.25,
        output_path: Optional[str] = None,
        use_gpu: Optional[bool] = None,
        resolution: Optional[float] = None,
        padding: Optional[float] = None,
        n_threads: Optional[int] = None,
    ) -> str: ...
    def transition_state(
        self,
        atomic_numbers: Sequence[int],
        coordinates: Coords3D,
        max_cycles: Optional[int] = None,
        grad_rms_tol: Optional[float] = None,
        grad_max_tol: Optional[float] = None,
        trust_radius: Optional[float] = None,
        target_mode: Optional[int] = None,
        n_threads: Optional[int] = None,
    ) -> TransitionStatePyResult: ...
    def irc(
        self,
        atomic_numbers: Sequence[int],
        coordinates: Coords3D,
        step_size: Optional[float] = None,
        max_points: Optional[int] = None,
        direction: Optional[str] = None,
        n_threads: Optional[int] = None,
    ) -> IrcPyResult: ...
    def drc(
        self,
        atomic_numbers: Sequence[int],
        coordinates: Coords3D,
        time_step_fs: Optional[float] = None,
        total_steps: Optional[int] = None,
        ensemble: Optional[str] = None,
        temperature_k: Optional[float] = None,
        berendsen_tau_fs: Optional[float] = None,
        recording_interval: Optional[int] = None,
        n_threads: Optional[int] = None,
    ) -> DrcPyResult: ...
    def meci(
        self,
        atomic_numbers: Sequence[int],
        coordinates: Coords3D,
        active_orbitals: Optional[int] = None,
        target_root: Optional[int] = None,
        charge: Optional[int] = None,
        n_threads: Optional[int] = None,
    ) -> MeciPyResult: ...
    def uv_vis_spectrum(
        self,
        atomic_numbers: Sequence[int],
        coordinates: Coords3D,
        active_orbitals: Optional[int] = None,
        min_wavelength_nm: Optional[float] = None,
        max_wavelength_nm: Optional[float] = None,
        step_nm: Optional[float] = None,
        fwhm_nm: Optional[float] = None,
        charge: Optional[int] = None,
        n_threads: Optional[int] = None,
    ) -> UvVisSpectrumPy: ...
    def pbc(
        self,
        atomic_numbers: Sequence[int],
        coordinates: Coords3D,
        translation_vectors: Coords3D,
        mers: Optional[Sequence[int]] = None,
        k_grid: Optional[Sequence[int]] = None,
        band_points: Optional[int] = None,
        engine: Optional[str] = None,
        n_threads: Optional[int] = None,
    ) -> PbcResultPy: ...
    def pbc_solrot(
        self,
        atomic_numbers: Sequence[int],
        coordinates: Coords3D,
        translation_vectors: Coords3D,
        energy_tol: Optional[float] = None,
        density_tol: Optional[float] = None,
        n_threads: Optional[int] = None,
    ) -> PbcResultPy: ...

class QuantumSession:
    method: str
    cosmo_eps: Optional[float]
    alpb: bool
    gb: bool
    solvent_eps: float
    dispersion: Optional[str]
    h_bonds: bool
    use_nddo: bool
    charge: int
    atomic_numbers: List[int]
    coordinates: List[List[float]]
    num_orbitals: int
    is_uhf: bool
    converged: bool
    scf_iterations: int
    total_energy_ev: float
    electronic_energy_ev: float
    nuclear_repulsion_ev: float
    homo_energy_ev: float
    lumo_energy_ev: float
    homo_lumo_gap_ev: float
    gpu_used: bool
    gpu_fallback_reason: Optional[str]
    def __init__(
        self,
        atomic_numbers: Sequence[int],
        coordinates: Coords3D,
        method: str = "PM6",
        cosmo_eps: Optional[float] = None,
        use_nddo: bool = True,
        max_iter: int = 60,
        energy_tol_ev: float = 1e-7,
        density_tol: float = 1e-6,
        level_shift_ev: float = 0.0,
        damping: float = 0.5,
        use_gpu: bool = False,
        uhf: Optional[bool] = None,
        multiplicity: Optional[int] = None,
        charge: Optional[int] = None,
        dispersion: Optional[str] = None,
        h_bonds: bool = False,
        alpb: bool = False,
        gb: bool = False,
        solvent_eps: float = 78.4,
        external_charges: Optional[Sequence[ExtCharge]] = None,
        verbose: bool = False,
        callback: Optional[ProgressCallback] = None,
        timeout_s: Optional[float] = None,
        n_threads: Optional[int] = None,
    ) -> None: ...
    def calculate(self, compute_gradients: bool = True) -> CalculationResult: ...
    def esp_charges(
        self,
        points_per_shell: Optional[int] = None,
        net_charge: Optional[float] = None,
        n_threads: Optional[int] = None,
    ) -> EspResultPy: ...
    def bond_orders(self) -> BondOrderPyResult: ...
    def generate_density_cube(
        self,
        output_path: Optional[str] = None,
        padding_angstrom: Optional[float] = None,
        resolution_angstrom: Optional[float] = None,
        resolution: Optional[float] = None,
        padding: Optional[float] = None,
        use_gpu: Optional[bool] = None,
        n_threads: Optional[int] = None,
    ) -> str: ...
    def generate_orbital_cube(
        self,
        orbital: Optional[Union[int, str]] = None,
        output_path: Optional[str] = None,
        padding_angstrom: Optional[float] = None,
        resolution_angstrom: Optional[float] = None,
        resolution: Optional[float] = None,
        padding: Optional[float] = None,
        use_gpu: Optional[bool] = None,
        n_threads: Optional[int] = None,
    ) -> str: ...
    def generate_cubes_bundle(
        self,
        orbitals: Optional[Sequence[str]] = None,
        include_density: bool = True,
        padding_angstrom: Optional[float] = None,
        resolution_angstrom: Optional[float] = None,
        output_dir: Optional[str] = None,
        resolution: Optional[float] = None,
        padding: Optional[float] = None,
        use_gpu: Optional[bool] = None,
        n_threads: Optional[int] = None,
    ) -> Dict[str, str]: ...
    def meci(
        self,
        active_orbitals: Optional[int] = None,
        target_root: Optional[int] = None,
    ) -> MeciPyResult: ...

def calculate(
    atomic_numbers: Sequence[int],
    coordinates: Coords3D,
    method: Optional[str] = "PM6",
    cosmo_eps: Optional[float] = None,
    dispersion: Optional[str] = None,
    h_bonds: Optional[bool] = False,
    use_nddo: Optional[bool] = True,
    max_iter: Optional[int] = 60,
    energy_tol_ev: Optional[float] = 1e-7,
    density_tol: Optional[float] = 1e-6,
    level_shift_ev: Optional[float] = 0.0,
    damping: Optional[float] = 0.5,
    use_gpu: Optional[bool] = False,
    uhf: Optional[bool] = None,
    multiplicity: Optional[int] = None,
    charge: Optional[int] = None,
    compute_gradients: Optional[bool] = True,
    alpb: Optional[bool] = False,
    gb: Optional[bool] = False,
    solvent_eps: Optional[float] = 78.4,
    sp2_crossover_orbs: Optional[int] = None,
    sp2_block_tol: Optional[float] = None,
    external_charges: Optional[Sequence[ExtCharge]] = None,
    verbose: Optional[bool] = False,
    callback: Optional[ProgressCallback] = None,
    timeout_s: Optional[float] = None,
    n_threads: Optional[int] = None,
) -> CalculationResult: ...

def calculate_batch(
    items: Sequence[BatchItem],
    method: Optional[str] = "PM6",
    cosmo_eps: Optional[float] = None,
    alpb: Optional[bool] = False,
    gb: Optional[bool] = False,
    solvent_eps: Optional[float] = 78.4,
    dispersion: Optional[str] = None,
    h_bonds: Optional[bool] = False,
    use_nddo: Optional[bool] = True,
    max_iter: Optional[int] = 60,
    energy_tol_ev: Optional[float] = 1e-7,
    density_tol: Optional[float] = 1e-6,
    compute_gradients: Optional[bool] = True,
    charges: Optional[Sequence[int]] = None,
    multiplicities: Optional[Sequence[Optional[int]]] = None,
    n_workers: Optional[int] = None,
    timeout_s: Optional[float] = None,
) -> List[CalculationResult]: ...

def optimize(
    atomic_numbers: Sequence[int],
    coordinates: Coords3D,
    method: Optional[str] = "PM6",
    max_cycles: Optional[int] = 100,
    grad_rms_tol: Optional[float] = 1.0,
    grad_max_tol: Optional[float] = 2.0,
    use_nddo: Optional[bool] = True,
    cosmo_eps: Optional[float] = None,
    uhf: Optional[bool] = None,
    multiplicity: Optional[int] = None,
    charge: Optional[int] = None,
    dispersion: Optional[str] = None,
    h_bonds: Optional[bool] = False,
    alpb: Optional[bool] = False,
    gb: Optional[bool] = False,
    solvent_eps: Optional[float] = 78.4,
    sp2_crossover_orbs: Optional[int] = None,
    sp2_block_tol: Optional[float] = None,
    external_charges: Optional[Sequence[ExtCharge]] = None,
    verbose: Optional[bool] = False,
    callback: Optional[ProgressCallback] = None,
    timeout_s: Optional[float] = None,
    n_threads: Optional[int] = None,
) -> OptimizationPyResult: ...

def optimize_batch(
    items: Sequence[BatchItem],
    method: Optional[str] = "PM6",
    max_cycles: Optional[int] = 100,
    grad_rms_tol: Optional[float] = 1.0,
    grad_max_tol: Optional[float] = 2.0,
    cosmo_eps: Optional[float] = None,
    alpb: Optional[bool] = False,
    gb: Optional[bool] = False,
    solvent_eps: Optional[float] = 78.4,
    dispersion: Optional[str] = None,
    h_bonds: Optional[bool] = False,
    use_nddo: Optional[bool] = True,
    charges: Optional[Sequence[int]] = None,
    multiplicities: Optional[Sequence[Optional[int]]] = None,
    n_workers: Optional[int] = None,
    timeout_s: Optional[float] = None,
) -> List[OptimizationPyResult]: ...

def transition_state(
    atomic_numbers: Sequence[int],
    coordinates: Coords3D,
    method: Optional[str] = "PM6",
    max_cycles: Optional[int] = 100,
    grad_rms_tol: Optional[float] = 0.1,
    grad_max_tol: Optional[float] = 0.2,
    trust_radius: Optional[float] = 0.1,
    target_mode: Optional[int] = None,
    use_nddo: Optional[bool] = True,
    n_threads: Optional[int] = None,
) -> TransitionStatePyResult: ...

def frequencies(
    atomic_numbers: Sequence[int],
    coordinates: Coords3D,
    method: Optional[str] = "PM6",
    temperature_k: Optional[float] = 298.15,
    pressure_atm: Optional[float] = 1.0,
    rotational_symmetry_number: Optional[float] = 1.0,
    step_size_angstrom: Optional[float] = 0.005,
    project_external: Optional[bool] = True,
    use_nddo: Optional[bool] = True,
    custom_masses: Optional[Sequence[float]] = None,
    n_threads: Optional[int] = None,
    charge: Optional[int] = 0,
    cosmo_eps: Optional[float] = None,
    alpb: Optional[bool] = False,
    gb: Optional[bool] = False,
    solvent_eps: Optional[float] = 78.4,
    dispersion: Optional[str] = None,
    h_bonds: Optional[bool] = False,
    external_charges: Optional[Sequence[ExtCharge]] = None,
    verbose: Optional[bool] = False,
    callback: Optional[ProgressCallback] = None,
    timeout_s: Optional[float] = None,
) -> VibrationalResultPy: ...

def esp_charges(
    atomic_numbers: Sequence[int],
    coordinates: Coords3D,
    method: Optional[str] = "PM6",
    net_charge: Optional[float] = 0.0,
    points_per_shell: Optional[int] = 64,
    n_threads: Optional[int] = None,
) -> EspResultPy: ...

def irc(
    atomic_numbers: Sequence[int],
    coordinates: Coords3D,
    method: Optional[str] = None,
    step_size: Optional[float] = None,
    max_points: Optional[int] = None,
    direction: Optional[str] = None,
    use_nddo: Optional[bool] = None,
    n_threads: Optional[int] = None,
) -> IrcPyResult: ...

def drc(
    atomic_numbers: Sequence[int],
    coordinates: Coords3D,
    method: Optional[str] = None,
    time_step_fs: Optional[float] = None,
    total_steps: Optional[int] = None,
    ensemble: Optional[str] = None,
    temperature_k: Optional[float] = None,
    berendsen_tau_fs: Optional[float] = None,
    recording_interval: Optional[int] = None,
    use_nddo: Optional[bool] = None,
    n_threads: Optional[int] = None,
) -> DrcPyResult: ...

def saddle(
    atomic_numbers: Sequence[int],
    reactant_coords: Coords3D,
    product_coords: Coords3D,
    method: Optional[str] = None,
    max_cycles: Optional[int] = None,
    step_size: Optional[float] = None,
    convergence_distance: Optional[float] = None,
    inner_max_steps: Optional[int] = None,
    inner_grad_tol: Optional[float] = None,
    use_nddo: Optional[bool] = None,
    refine_with_ts: Optional[bool] = None,
    n_threads: Optional[int] = None,
) -> SaddlePyResult: ...

def meci(
    atomic_numbers: Sequence[int],
    coordinates: Coords3D,
    method: Optional[str] = "PM6",
    active_orbitals: Optional[int] = 2,
    target_root: Optional[int] = 1,
    use_nddo: Optional[bool] = True,
    charge: Optional[int] = 0,
    cosmo_eps: Optional[float] = None,
    n_threads: Optional[int] = None,
) -> MeciPyResult: ...

def uv_vis_spectrum(
    atomic_numbers: Sequence[int],
    coordinates: Coords3D,
    method: Optional[str] = "PM6",
    active_orbitals: Optional[int] = 2,
    min_wavelength_nm: Optional[float] = 100.0,
    max_wavelength_nm: Optional[float] = 800.0,
    step_nm: Optional[float] = 1.0,
    fwhm_nm: Optional[float] = 20.0,
    use_nddo: Optional[bool] = True,
    charge: Optional[int] = 0,
    cosmo_eps: Optional[float] = None,
    n_threads: Optional[int] = None,
) -> UvVisSpectrumPy: ...

def pbc(
    atomic_numbers: Sequence[int],
    coordinates: Coords3D,
    translation_vectors: Coords3D,
    method: Optional[str] = "PM6",
    mers: Optional[Sequence[int]] = None,
    k_grid: Optional[Sequence[int]] = None,
    use_nddo: Optional[bool] = True,
    max_iter: Optional[int] = 100,
    band_points: Optional[int] = 40,
    engine: Optional[str] = None,
    n_threads: Optional[int] = None,
) -> PbcResultPy: ...

def pbc_solrot(
    atomic_numbers: Sequence[int],
    coordinates: Coords3D,
    translation_vectors: Coords3D,
    method: Optional[str] = "PM6",
    max_iter: Optional[int] = 100,
    energy_tol: Optional[float] = 1e-6,
    density_tol: Optional[float] = 1e-5,
    n_threads: Optional[int] = None,
) -> PbcResultPy: ...

def polarizability(
    atomic_numbers: Sequence[int],
    coordinates: Coords3D,
    method: str = "PM6",
    field_step_au: float = 0.002,
    use_nddo: bool = True,
    reorient: bool = True,
    apply_empirical_scaling: bool = True,
    compute_hyperpolarizabilities: bool = True,
    scf_max_iter: int = 80,
    energy_tol_ev: float = 1e-9,
    density_tol: float = 1e-8,
    n_threads: Optional[int] = None,
) -> PolarizabilityPyResult: ...

def mozyme(
    atomic_numbers: Sequence[int],
    coordinates: Coords3D,
    method: str = "PM6",
    dispersion: Optional[str] = None,
    max_iter: int = 200,
    max_jacobi_sweeps: int = 10,
    energy_tol: float = 1e-7,
    jacobi_tol: float = 1e-4,
    cutoff_distance: float = 8.5,
    damping: float = 0.8,
    verbose: bool = False,
    charge: int = 0,
    external_charges: Optional[Sequence[ExtCharge]] = None,
    callback: Optional[ProgressCallback] = None,
    timeout_s: Optional[float] = None,
    n_threads: Optional[int] = None,
) -> MozymePyResult: ...

def am1_bcc(
    atomic_numbers: Sequence[int],
    coordinates: Coords3D,
    method: str = "AM1",
    use_nddo: bool = True,
    charge: int = 0,
    n_threads: Optional[int] = None,
) -> Am1BccPyResult: ...

def bond_orders(
    atomic_numbers: Sequence[int],
    coordinates: Coords3D,
    method: Optional[str] = "PM7",
    charge: Optional[int] = 0,
    cosmo_eps: Optional[float] = None,
    n_threads: Optional[int] = None,
) -> BondOrderPyResult: ...

def is_gpu_available() -> bool: ...
def gpu_device_info() -> Optional[Dict[str, Any]]: ...
def cpu_info() -> Dict[str, Any]: ...
def set_num_threads(threads: int) -> None: ...
def get_num_threads() -> int: ...
def has_versor_backend() -> bool: ...

def compute_coulomb_matrix_gpu(
    atomic_numbers: Sequence[int],
    coordinates: Coords3D,
    method: Optional[str] = "AM1",
    fp32: Optional[bool] = False,
    allow_cpu_fallback: Optional[bool] = False,
) -> List[List[float]]: ...

def load_pdb(path: str) -> StructurePy: ...
def load_xyz(path: str) -> StructurePy: ...
def load_structure(path: str) -> StructurePy: ...

def export_sdf(
    atomic_numbers: Sequence[int],
    coordinates: Coords3D,
    title: Optional[str] = "MOPAC_RS Structure",
    properties: Optional[Sequence[Tuple[str, str]]] = None,
    use_mayer_bonds: Optional[bool] = False,
    method: Optional[str] = "PM7",
    charge: Optional[int] = 0,
    cosmo_eps: Optional[float] = None,
    n_threads: Optional[int] = None,
) -> str: ...

def export_trajectory_xyz(
    atomic_numbers: Sequence[int],
    frames: Sequence[Coords3D],
    frame_comments: Optional[Sequence[str]] = None,
) -> str: ...

def export_molstar_pdb(
    atomic_numbers: Sequence[int],
    coordinates: Coords3D,
    charges: Sequence[float],
    max_charge: Optional[float] = None,
) -> str: ...

def export_mmcif_with_charges(
    atomic_numbers: Sequence[int],
    coordinates: Coords3D,
    charges: Sequence[float],
    molecule_name: Optional[str] = None,
) -> str: ...

def export_mvs_session(
    structure_filename: str,
    format: Optional[str] = "pdb",
    surface_opacity: Optional[float] = 0.45,
) -> str: ...

def export_mvs_trajectory_scene(
    topology_filename: str,
    trajectory_filename: str,
    topology_format: Optional[str] = "pdb",
    trajectory_format: Optional[str] = "dcd",
    active_site_residues: Optional[Sequence[Tuple[str, int]]] = None,
    backbone_opacity: Optional[float] = 0.20,
) -> str: ...

def generate_orbital_cube(
    atomic_numbers: Sequence[int],
    coordinates: Coords3D,
    orbital: Optional[Union[int, str]] = None,
    method: Optional[str] = "PM6",
    padding_angstrom: Optional[float] = 3.5,
    resolution_angstrom: Optional[float] = 0.25,
    output_path: Optional[str] = None,
    use_nddo: Optional[bool] = True,
    cosmo_eps: Optional[float] = None,
    charge: Optional[int] = 0,
    use_gpu: Optional[bool] = False,
    n_threads: Optional[int] = None,
    padding: Optional[float] = None,
    resolution: Optional[float] = None,
) -> str: ...

def generate_density_cube(
    atomic_numbers: Sequence[int],
    coordinates: Coords3D,
    method: Optional[str] = "PM6",
    padding_angstrom: Optional[float] = 3.5,
    resolution_angstrom: Optional[float] = 0.25,
    output_path: Optional[str] = None,
    use_nddo: Optional[bool] = True,
    cosmo_eps: Optional[float] = None,
    charge: Optional[int] = 0,
    use_gpu: Optional[bool] = False,
    n_threads: Optional[int] = None,
    padding: Optional[float] = None,
    resolution: Optional[float] = None,
) -> str: ...

def generate_cubes_bundle(
    atomic_numbers: Sequence[int],
    coordinates: Coords3D,
    method: Optional[str] = "PM6",
    orbitals: Optional[Sequence[str]] = None,
    include_density: Optional[bool] = True,
    padding_angstrom: Optional[float] = 3.5,
    resolution_angstrom: Optional[float] = 0.25,
    use_nddo: Optional[bool] = True,
    cosmo_eps: Optional[float] = None,
    charge: Optional[int] = 0,
    use_gpu: Optional[bool] = False,
    output_dir: Optional[str] = None,
    resolution: Optional[float] = None,
    padding: Optional[float] = None,
    n_threads: Optional[int] = None,
) -> Dict[str, str]: ...

def bomd(
    atomic_numbers: Optional[Sequence[int]] = None,
    coordinates: Optional[Coords3D] = None,
    input_path: Optional[str] = None,
    method: Optional[str] = "PM6",
    dt_fs: Optional[float] = 0.5,
    total_steps: Optional[int] = None,
    steps: Optional[int] = None,
    ensemble: Optional[str] = "nvt_csvr",
    temperature_k: Optional[float] = 300.0,
    tau_fs: Optional[float] = 50.0,
    seed: Optional[int] = 42,
    init_velocities: Optional[str] = "mb",
    recording_interval: Optional[int] = None,
    record_every: Optional[int] = None,
    density_extrapolation: Optional[str] = None,
    extrapolation: Optional[str] = None,
    use_nddo: Optional[bool] = True,
    cosmo_eps: Optional[float] = None,
    alpb: Optional[bool] = False,
    gb: Optional[bool] = False,
    solvent_eps: Optional[float] = 78.4,
    dispersion: Optional[str] = None,
    h_bonds: Optional[bool] = False,
    wall_radius_angstrom: Optional[float] = None,
    wall_center: Optional[Sequence[float]] = None,
    wall_force_constant: Optional[float] = 1.0,
    record_mulliken_charges: Optional[bool] = True,
    dcd_path: Optional[str] = None,
    extxyz_path: Optional[str] = None,
    pdb_path: Optional[str] = None,
    mvs_path: Optional[str] = None,
    active_site_residues: Optional[Sequence[Tuple[str, int]]] = None,
    focus_residues: Optional[Sequence[Tuple[str, int]]] = None,
    backbone_opacity: Optional[float] = 0.20,
    flush_interval: Optional[int] = 10,
    sp2_crossover_orbs: Optional[int] = None,
    sp2_block_tol: Optional[float] = None,
    verbose: Optional[bool] = False,
    timeout_s: Optional[float] = None,
    n_threads: Optional[int] = None,
    charge: Optional[int] = 0,
) -> BomdPyResult: ...
