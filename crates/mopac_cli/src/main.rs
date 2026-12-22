//! Canonical MOPAC Command-Line Interface (CLI).
//!
//! Licensed under the Apache License, Version 2.0 (the "License").
//! Provides drop-in MOPAC CLI compatibility with CPU AVX2 and Vulkan GPU FP32/FP64 backends.

#![allow(clippy::manual_is_multiple_of)]

use clap::Parser;
use mopac_core::ci::meci::{CiActiveSpace, MeciOptions, MeciWorkspace, run_meci};
use mopac_core::ci::spectrum::{
    compute_transition_dipoles_and_oscillator_strengths, simulate_uv_vis_spectrum,
};
use mopac_core::constants::codata2018::EV_TO_KCAL_MOL;
use mopac_core::corrections::{
    DispersionModel, H4Parameters, compute_dispersion_energy, compute_h4_energy,
    compute_hh_repulsion_energy_and_gradients,
};
use mopac_core::export::{
    DcdWriter, ExtendedXyzWriter, export_molstar_pdb, export_mvs_trajectory_scene,
};
use mopac_core::geometry::io::load_structure_file;
use mopac_core::geometry::zmatrix::{ZMatrixAtom, zmatrix_to_cartesian};
use mopac_core::gradients::GradientWorkspace;
use mopac_core::md::{DensityExtrapolation, SphericalWall, run_bomd_with_callback};
use mopac_core::mozyme::{MozymeOptions, run_mozyme_scf};
use mopac_core::opt::{
    EigenvectorFollowingWorkspace, HessianUpdateScheme, OptimizationOptions,
    TransitionStateOptions, optimize_geometry_lbfgs, optimize_geometry_lbfgs_uhf,
    optimize_transition_state,
};
use mopac_core::parameters::ParameterModel;
use mopac_core::parameters::am1::Am1Model;
use mopac_core::parameters::mndo::MndoModel;
use mopac_core::parameters::pm3::Pm3Model;
use mopac_core::parameters::pm6::Pm6Model;
use mopac_core::parameters::pm7::Pm7Model;
use mopac_core::parameters::rm1::Rm1Model;
use mopac_core::pbc::{PbcOptions, PbcWorkspace, UnitCell, run_pbc_scf};
use mopac_core::properties::{
    DipoleResult, PolarizabilityOptions, compute_bond_orders, compute_dipole_moment,
    compute_mulliken_population, compute_nsp2_correction, compute_polarizability,
};
use mopac_core::reactions::{
    DrcEnsemble, DrcOptions, DrcWorkspace, InitialVelocities, IrcDirection, IrcOptions,
    IrcWorkspace, trace_intrinsic_reaction_coordinate,
};
use mopac_core::scf::scf_loop::{
    ScfOptions, ScfResult, run_rhf_scf_adaptive_with_nddo,
    run_rhf_scf_adaptive_with_nddo_cosmo_and_charge, run_rhf_scf_with_options,
};
use mopac_core::scf::uhf_loop::{UhfOptions, UhfWorkspace, run_uhf_scf_with_options};
use mopac_core::solvation::{ALPB_ALPHA_DEFAULT, CosmoCavity, CosmoParams, GbsaParams};
use mopac_core::types::{AlignedMatrix, MolecularBatch, ScfWorkspace};
use mopac_core::vibrations::{HessianOptions, compute_hessian_and_frequencies};
use mopac_gpu::{UniversalCoulombCalculator, UniversalCoulombCalculatorFP32, UniversalGpuContext};
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(
    name = "mopac",
    version,
    about = "MOPAC_RS: Modern Data-Oriented Semi-Empirical Quantum Chemistry Engine"
)]
struct Cli {
    /// Input structure file path (.mop, .pdb, .ent, .xyz, .extxyz)
    #[arg(required_unless_present = "tree")]
    input: Option<PathBuf>,

    /// Force calculation mode (1SCF or OPT)
    #[arg(short, long)]
    mode: Option<String>,

    /// Semi-empirical method override (PM6, PM3, RM1, AM1, MNDO)
    #[arg(long)]
    method: Option<String>,

    /// Enable full NDDO diatomic 22-multipole integrals & 3D rotation frame (enabled by default)
    #[arg(long)]
    nddo: bool,

    /// Force simplified monopole approximation (neglecting diatomic multipoles)
    #[arg(long)]
    monopole: bool,

    /// Enable geometry optimization (L-BFGS)
    #[arg(long)]
    opt: bool,

    /// Enable transition state optimization via Eigenvector Following (P-RFO Baker)
    #[arg(long)]
    ts: bool,

    /// Enable Intrinsic Reaction Coordinate (IRC) path tracing (González-Schlegel)
    #[arg(long)]
    irc: bool,

    /// Enable Dynamic Reaction Coordinate (DRC) molecular dynamics (Velocity-Verlet)
    #[arg(long)]
    drc: bool,

    /// Enable Born-Oppenheimer Molecular Dynamics (BOMD; defaults to NVT-CSVR + Subspace(3))
    #[arg(long)]
    bomd: bool,

    /// Number of BOMD/DRC integration steps (default: 500)
    #[arg(long)]
    steps: Option<usize>,

    /// BOMD/DRC integration time step in femtoseconds (default: 0.5 fs)
    #[arg(long)]
    dt: Option<f64>,

    /// Thermodynamic ensemble for BOMD/DRC: nve, nvt (Berendsen), or nvt-csvr (Bussi canonical)
    #[arg(long)]
    ensemble: Option<String>,

    /// Target temperature in Kelvin for NVT / Maxwell-Boltzmann velocities (default: 300.0 for --bomd, 298.15 for --drc)
    #[arg(long)]
    temp: Option<f64>,

    /// Thermostat coupling time constant tau in femtoseconds (default: 20.0 for nvt-csvr, 100.0 for nvt)
    #[arg(long)]
    tau: Option<f64>,

    /// Deterministic 64-bit ChaCha8Rng seed for CSVR thermostat and Maxwell-Boltzmann velocities (default: 42)
    #[arg(long)]
    seed: Option<u64>,

    /// Initial velocity distribution: zero or mb (Maxwell-Boltzmann)
    #[arg(long = "init-vel")]
    init_vel: Option<String>,

    /// SCF density extrapolation for BOMD: none, warm, xl-k3, xl-k5, subspace:N, poly:N
    #[arg(long)]
    extrap: Option<String>,

    /// Trajectory frame recording stride in MD steps (default: 1 for --bomd, 10 for --drc)
    #[arg(long = "record-every")]
    record_every: Option<usize>,

    /// SCF energy convergence tolerance in eV for BOMD (default: 1e-8)
    #[arg(long = "scf-etol")]
    scf_etol: Option<f64>,

    /// SCF density convergence tolerance for BOMD (default: 1e-5 for --bomd, 1e-7 for --drc)
    #[arg(long = "scf-dtol")]
    scf_dtol: Option<f64>,

    /// Optional harmonic spherical droplet confining wall radius in Angstroms
    #[arg(long = "wall-radius")]
    wall_radius: Option<f64>,

    /// Harmonic spherical wall force constant in eV/A^2 (default: 1.0)
    #[arg(long = "wall-k")]
    wall_k: Option<f64>,

    /// Enable smooth radial ALPB implicit solvation (uses --eps dielectric, default 78.4 water)
    #[arg(long)]
    alpb: bool,

    /// Enable pure OBC-II Generalized Born implicit solvation (uses --eps dielectric, default 78.4)
    #[arg(long)]
    gb: bool,

    /// Orbital threshold for automatic O(N) block-sparse SP2 SCF purification under --features versor (default: 1500)
    #[arg(long = "sp2-crossover")]
    sp2_crossover: Option<usize>,

    /// Block Frobenius-norm pruning tolerance for BCSR SP2 purification (default: 1e-8)
    #[arg(long = "sp2-tol")]
    sp2_tol: Option<f64>,

    /// Write streaming CHARMM v24 binary DCD trajectory during BOMD/DRC
    #[arg(long)]
    dcd: Option<PathBuf>,

    /// Write streaming Extended XYZ trajectory (with Mulliken charges) during BOMD/DRC
    #[arg(long)]
    extxyz: Option<PathBuf>,

    /// Write initial topology PDB file (preserves residue metadata when input is .pdb)
    #[arg(long = "pdb-out")]
    pdb_out: Option<PathBuf>,

    /// Write MolViewSpec v1.8 scene (.mvs) binding topology PDB + DCD trajectory for Mol*
    #[arg(long)]
    mvs: Option<PathBuf>,

    /// Comma-separated active-site residues to highlight/focus in Mol* MVS (e.g. --focus B:1,B:6)
    #[arg(long)]
    focus: Option<String>,

    /// Backbone cartoon opacity in Mol* MVS scene (default: 0.30)
    #[arg(long = "backbone-opacity")]
    backbone_opacity: Option<f64>,

    /// Enable Cartesian Hessian, mass-weighting and normal mode vibrational analysis
    #[arg(long)]
    force: bool,

    /// Enable Mayer bond orders and atomic valencies calculation
    #[arg(long)]
    bonds: bool,

    /// Force single-point calculation (1SCF)
    #[arg(long = "1scf", default_value_t = false)]
    one_scf: bool,

    /// Enable Mulliken population analysis and Löwdin de-orthogonalization
    #[arg(long, alias = "mulliken")]
    mullik: bool,

    /// Enable Multi-Electron Configuration Interaction (MECI) with active space size N (e.g. --ci 2)
    #[arg(long = "ci")]
    ci: Option<usize>,

    /// Simulate UV-Vis electronic absorption spectrum
    #[arg(long = "uv-vis")]
    uv_vis: bool,

    /// Enable Unrestricted Hartree-Fock (UHF) for open-shell systems / radicals
    #[arg(long)]
    uhf: bool,

    /// Force doublet spin state (multiplicity = 2)
    #[arg(long)]
    doublet: bool,

    /// Force triplet spin state (multiplicity = 3)
    #[arg(long)]
    triplet: bool,

    /// Force quartet spin state (multiplicity = 4)
    #[arg(long)]
    quartet: bool,

    /// Total molecular charge (e.g. --charge 1 or --charge -1)
    #[arg(long)]
    charge: Option<i32>,

    /// Spin multiplicity 2S+1 (e.g. --mult 2 or --multiplicity 3)
    #[arg(long, alias = "mult")]
    multiplicity: Option<usize>,

    /// Enable universal GPU compute acceleration (CUDA or Vulkan)
    #[arg(long)]
    gpu: bool,

    /// Use FP32 single-precision GPU pipeline (faster on consumer gaming GPUs)
    #[arg(long)]
    fp32: bool,

    /// Number of Rayon worker threads
    #[arg(long)]
    threads: Option<usize>,

    /// Solvent dielectric constant for COSMO implicit solvation (e.g. --eps 78.4)
    #[arg(long)]
    eps: Option<f64>,

    /// Non-covalent empirical dispersion model (e.g. --disp pm6-dh+ or --disp pm7)
    #[arg(long)]
    disp: Option<String>,

    /// Enable D3H4 composite correction (dispersion, H4 hydrogen bonding, and H-H repulsion)
    #[arg(long)]
    d3h4: bool,

    /// Custom output file path (.out)
    #[arg(short, long)]
    output: Option<PathBuf>,

    /// Enable Periodic Boundary Conditions (PBC) Bloch SCF & band structure calculation
    #[arg(long)]
    pbc: bool,

    /// Number of k-points in Monkhorst-Pack grid [nk1, nk2, nk3] or scalar nk (e.g. --k-grid 16 or --k-grid 16,1,1)
    #[arg(long = "k-grid")]
    k_grid: Option<String>,

    /// Number of fundamental unit cells in Born-von Kármán cluster [n1, n2, n3] or scalar n (e.g. --mers 5)
    #[arg(long = "mers")]
    mers: Option<String>,

    /// Use canonical OpenMOPAC Born-von Kármán direct-space solrot PBC engine (default for 1SCF runs with Tv vectors)
    #[arg(long = "solrot")]
    solrot: bool,

    /// Custom archive file path (.arc)
    #[arg(long)]
    arc: Option<PathBuf>,

    /// Calculate finite-field polarizability and NLO hyperpolarizability tensors (STATIC/POLAR)
    #[arg(long = "static", alias = "polar")]
    polar: bool,

    /// Enable MOZYME localized molecular orbital linear-scaling SCF ($O(N)$)
    #[arg(long = "mozyme")]
    mozyme: bool,

    /// Calculate AM1-BCC partial atomic charges with bond charge corrections
    #[arg(long = "bcc", alias = "am1-bcc")]
    bcc: bool,

    /// Print the static capability tree of supported methods, workflows, and exporters and exit
    #[arg(long)]
    tree: bool,
}

fn print_method_tree() {
    println!(
        "\
mopac CLI & mopac_py v{} Method & Capability Tree
├── Semiempirical Hamiltonians & Corrections
│   ├── PM7 (default biomolecular / D3H4), PM6, PM6-D3H4, PM3, AM1, RM1, MNDO
│   ├── Non-covalent: --disp (d3-bj | d3-zero | pm6-dh+ | pm7), --d3h4 (H4 + H-H repulsion)
│   ├── Solvation: COSMO (--eps), ALPB (--alpb), GB/SA
│   └── Environment: QM/MM external_charges (Python API), --pbc / --solrot
├── Structure Formats & Bridges
│   ├── CLI inputs: .mop, .pdb, .ent, .xyz, .extxyz
│   └── Python mopac_py.io: from_smiles, from_rdkit, to_rdkit, from_pdb, fetch_pdb, from_biopython, from_ase, to_sdf
├── Core Quantum Workflows
│   ├── SCF / Gradient (--1scf), L-BFGS Geometry Opt (--opt), Frequencies & Thermo (FORCE)
│   ├── O(N) Linear-Scaling MOZYME (--mozyme, charge + parity guards) & AM1-BCC (--bcc)
│   ├── XL-BOMD / DRC (--bomd, --drc, --dcd, --extxyz, --mvs), TS / IRC / SADDLE
│   └── Excited States & Solid State: MECI, UV-Vis (--uv-vis), Polarizability (--static), PBC Bands
├── Batch, ML & Visualization
│   ├── Rayon molecule-parallel calculate_batch / optimize_batch (Pandas, Polars, PyTorch, PyG)
│   ├── Gaussian .cube volumetric orbitals/density & Mol* PDB / mmCIF / MolViewSpec (.mvs)
│   └── Stateful Python API: mopac_py.Molecule (System), catalog(), system_info(), plot()
└── Hardware Backends
    ├── CPU SIMD (AVX2 / FMA / AVX-512 / NEON via faer + Rayon)
    └── Universal GPU: CUDA PTX/NVRTC + Vulkan SPIR-V (--gpu; automatic CPU fallback notice)",
        env!("CARGO_PKG_VERSION")
    );
}

#[derive(Debug, Clone, Copy, Default)]
struct NonCovalentBreakdown {
    dispersion_kcal: f64,
    h4_kcal: f64,
    hh_repulsion_kcal: f64,
    nsp2_kcal: f64,
}

#[derive(Debug, Clone)]
struct ParsedAtom {
    #[allow(dead_code)]
    symbol: String,
    z: u8,
    x: f64,
    y: f64,
    z_coord: f64,
    opt_x: bool,
    opt_y: bool,
    opt_z: bool,
}

#[derive(Debug)]
struct ParsedInput {
    keywords: Vec<String>,
    title: String,
    comment: String,
    atoms: Vec<ParsedAtom>,
    is_opt_requested: bool,
    is_ts_requested: bool,
    is_irc_requested: bool,
    is_drc_requested: bool,
    is_force_requested: bool,
    is_gpu_requested: bool,
    is_fp32_requested: bool,
    is_mozyme_requested: bool,
    is_uhf_requested: bool,
    multiplicity: Option<usize>,
    charge: Option<i32>,
    method: Option<String>,
    is_nddo_requested: bool,
    is_monopole_requested: bool,
    #[allow(dead_code)]
    is_dipole_requested: bool,
    is_bonds_requested: bool,
    is_mullik_requested: bool,
    is_bcc_requested: bool,
    is_meci_requested: bool,
    ci_active_orbitals: Option<usize>,
    is_uv_vis_requested: bool,
    is_static_requested: bool,
    eps: Option<f64>,
    dispersion: Option<DispersionModel>,
    use_h4: bool,
    use_hh: bool,
    translation_vectors: Vec<[f64; 3]>,
    mers: Option<[usize; 3]>,
    k_grid: Option<[usize; 3]>,
    source_pdb: Option<String>,
}

fn parse_grid_dim(s: &str) -> Option<[usize; 3]> {
    let clean = s.trim_matches(|c| c == '(' || c == ')');
    let parts: Vec<&str> = clean.split(',').collect();
    if parts.len() == 1 {
        parts[0].trim().parse::<usize>().ok().map(|n| [n, 1, 1])
    } else if parts.len() >= 3 {
        let n1 = parts[0].trim().parse::<usize>().ok()?;
        let n2 = parts[1].trim().parse::<usize>().ok()?;
        let n3 = parts[2].trim().parse::<usize>().ok()?;
        Some([n1, n2, n3])
    } else {
        None
    }
}

fn symbol_to_atomic_number(sym: &str) -> Option<u8> {
    let s = sym.trim();
    if let Ok(num) = s.parse::<u8>() {
        if (1..=118).contains(&num) {
            return Some(num);
        } else if num == 0 || num == 99 {
            return Some(0);
        }
    }
    match s.to_uppercase().as_str() {
        "X" | "XX" | "99" | "0" => Some(0),
        "H" => Some(1),
        "HE" => Some(2),
        "LI" => Some(3),
        "BE" => Some(4),
        "B" => Some(5),
        "C" => Some(6),
        "N" => Some(7),
        "O" => Some(8),
        "F" => Some(9),
        "NE" => Some(10),
        "NA" => Some(11),
        "MG" => Some(12),
        "AL" => Some(13),
        "SI" => Some(14),
        "P" => Some(15),
        "S" => Some(16),
        "CL" => Some(17),
        "AR" => Some(18),
        "K" => Some(19),
        "CA" => Some(20),
        "SC" => Some(21),
        "TI" => Some(22),
        "V" => Some(23),
        "CR" => Some(24),
        "MN" => Some(25),
        "FE" => Some(26),
        "CO" => Some(27),
        "NI" => Some(28),
        "CU" => Some(29),
        "ZN" => Some(30),
        "GA" => Some(31),
        "GE" => Some(32),
        "AS" => Some(33),
        "SE" => Some(34),
        "BR" => Some(35),
        "KR" => Some(36),
        "RB" => Some(37),
        "SR" => Some(38),
        "Y" => Some(39),
        "ZR" => Some(40),
        "NB" => Some(41),
        "MO" => Some(42),
        "TC" => Some(43),
        "RU" => Some(44),
        "RH" => Some(45),
        "PD" => Some(46),
        "AG" => Some(47),
        "CD" => Some(48),
        "IN" => Some(49),
        "SN" => Some(50),
        "SB" => Some(51),
        "TE" => Some(52),
        "I" => Some(53),
        "XE" => Some(54),
        "CS" => Some(55),
        "BA" => Some(56),
        "LA" => Some(57),
        "CE" => Some(58),
        "PR" => Some(59),
        "ND" => Some(60),
        "PM" => Some(61),
        "SM" => Some(62),
        "EU" => Some(63),
        "GD" => Some(64),
        "TB" => Some(65),
        "DY" => Some(66),
        "HO" => Some(67),
        "ER" => Some(68),
        "TM" => Some(69),
        "YB" => Some(70),
        "LU" => Some(71),
        "HF" => Some(72),
        "TA" => Some(73),
        "W" => Some(74),
        "RE" => Some(75),
        "OS" => Some(76),
        "IR" => Some(77),
        "PT" => Some(78),
        "AU" => Some(79),
        "HG" => Some(80),
        "TL" => Some(81),
        "PB" => Some(82),
        "BI" => Some(83),
        "PO" => Some(84),
        "AT" => Some(85),
        "RN" => Some(86),
        "FR" => Some(87),
        "RA" => Some(88),
        "AC" => Some(89),
        "TH" => Some(90),
        "PA" => Some(91),
        "U" => Some(92),
        "NP" => Some(93),
        "PU" => Some(94),
        "AM" => Some(95),
        "CM" => Some(96),
        "BK" => Some(97),
        "CF" => Some(98),
        "ES" => Some(99),
        "FM" => Some(100),
        "MD" => Some(101),
        "NO" => Some(102),
        "LR" => Some(103),
        "RF" => Some(104),
        "DB" => Some(105),
        "SG" => Some(106),
        "BH" => Some(107),
        "HS" => Some(108),
        "MT" => Some(109),
        "DS" => Some(110),
        "RG" => Some(111),
        "CN" => Some(112),
        "NH" => Some(113),
        "FL" => Some(114),
        "MC" => Some(115),
        "LV" => Some(116),
        "TS" => Some(117),
        "OG" => Some(118),
        _ => None,
    }
}

const ELEMENT_SYMBOLS: [&str; 119] = [
    "X", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S",
    "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge",
    "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd",
    "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm",
    "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn",
    "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
];

fn atomic_number_to_symbol(z: u8) -> &'static str {
    if (z as usize) < ELEMENT_SYMBOLS.len() {
        ELEMENT_SYMBOLS[z as usize]
    } else {
        "X"
    }
}

fn get_isolated_atom_energy_and_heat(z: u8, model: &dyn ParameterModel) -> (f64, f64) {
    mopac_core::properties::get_isolated_atom_energy_and_heat(z, model)
}

fn parse_mopac_input(content: &str) -> io::Result<ParsedInput> {
    let lines: Vec<&str> = content.lines().collect();
    if lines.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Empty input file",
        ));
    }

    let kw_line = lines[0].trim();
    let keywords: Vec<String> = kw_line.split_whitespace().map(|s| s.to_string()).collect();

    let title = if lines.len() > 1 {
        lines[1].trim().to_string()
    } else {
        String::new()
    };
    let comment = if lines.len() > 2 {
        lines[2].trim().to_string()
    } else {
        String::new()
    };

    let mut is_opt_requested = false;
    let mut is_ts_requested = false;
    let mut is_irc_requested = false;
    let mut is_drc_requested = false;
    let mut is_force_requested = false;
    let mut is_gpu = false;
    let mut is_fp32 = false;
    let mut is_mozyme = false;
    let mut is_1scf = false;
    let mut is_uhf = false;
    let mut multiplicity = None;
    let mut charge = None;
    let mut method = None;
    let mut is_nddo_requested = false;
    let mut is_monopole_requested = false;
    let mut is_dipole_requested = false;
    let mut is_bonds_requested = false;
    let mut is_mullik_requested = false;
    let mut is_bcc_requested = false;
    let mut is_meci_requested = false;
    let mut ci_active_orbitals = None;
    let mut is_uv_vis_requested = false;
    let mut is_static_requested = false;
    let mut eps = None;
    let mut dispersion = None;
    let mut use_h4 = false;
    let mut use_hh = false;
    let mut mers = None;
    let mut k_grid = None;

    for kw in &keywords {
        let u = kw.to_uppercase();
        if u == "MOZYME" || u == "MOZYM" {
            is_mozyme = true;
        } else if u == "UHF" {
            is_uhf = true;
        } else if u == "DOUBLET" {
            is_uhf = true;
            multiplicity = Some(2);
        } else if u == "TRIPLET" {
            is_uhf = true;
            multiplicity = Some(3);
        } else if u == "QUARTET" {
            is_uhf = true;
            multiplicity = Some(4);
        } else if u == "QUINTET" {
            is_uhf = true;
            multiplicity = Some(5);
        } else if u == "SEXTET" {
            is_uhf = true;
            multiplicity = Some(6);
        } else if let Some(stripped) = u.strip_prefix("CHARGE=") {
            if let Ok(c) = stripped.parse::<i32>() {
                charge = Some(c);
            }
        } else if let Some(stripped) = u.strip_prefix("MULT=") {
            if let Ok(m) = stripped.parse::<usize>() {
                is_uhf = true;
                multiplicity = Some(m);
            }
        } else if let Some(stripped) = u.strip_prefix("MS=") {
            if let Ok(m) = stripped.parse::<usize>() {
                is_uhf = true;
                multiplicity = Some(m);
            }
        } else if u == "TS" {
            is_ts_requested = true;
        } else if u == "IRC" || u.starts_with("IRC=") {
            is_irc_requested = true;
        } else if u == "DRC" {
            is_drc_requested = true;
        } else if u == "OPT" || u == "EF" || u == "BFGS" {
            is_opt_requested = true;
        } else if u == "FORCE" || u == "VIB" || u == "FREQ" || u == "THERMO" {
            is_force_requested = true;
        } else if u == "DIPOLE" {
            is_dipole_requested = true;
        } else if u == "BONDS" {
            is_bonds_requested = true;
        } else if u == "MULLIK" || u == "MULLIKEN" {
            is_mullik_requested = true;
        } else if u == "BCC" || u == "AM1-BCC" {
            is_bcc_requested = true;
        } else if u == "1SCF" {
            is_1scf = true;
        } else if u == "GPU" {
            is_gpu = true;
        } else if u == "FP32" {
            is_fp32 = true;
        } else if u == "PM6-D3H4" || u == "D3H4" {
            method = Some("PM6".to_string());
            dispersion = Some(DispersionModel::D3Zero);
            use_h4 = true;
            use_hh = true;
        } else if u == "PM6-DH+" || u == "PM6-DH2" || u == "DH+" {
            if method.is_none() {
                method = Some("PM6".to_string());
            }
            dispersion = Some(DispersionModel::Pm6DhPlus);
        } else if u == "DISP" {
            if dispersion.is_none() {
                dispersion = Some(DispersionModel::Pm6DhPlus);
            }
        } else if u == "PM7" {
            method = Some("PM7".to_string());
            dispersion = Some(DispersionModel::Pm7);
        } else if u == "H4" {
            use_h4 = true;
        } else if u == "PM6" {
            method = Some("PM6".to_string());
        } else if u == "PM3" {
            method = Some("PM3".to_string());
        } else if u == "RM1" {
            method = Some("RM1".to_string());
        } else if u == "AM1" {
            method = Some("AM1".to_string());
        } else if u == "MNDO" {
            method = Some("MNDO".to_string());
        } else if u == "NDDO" {
            is_nddo_requested = true;
        } else if u == "MONOPOLE" {
            is_monopole_requested = true;
        } else if u.starts_with("C.I.=") || u.starts_with("CI=") {
            let val = if u.starts_with("C.I.=") {
                u.strip_prefix("C.I.=").unwrap_or("")
            } else {
                u.strip_prefix("CI=").unwrap_or("")
            };
            if val.starts_with('(') {
                let inner = val.trim_matches(|c| c == '(' || c == ')');
                let parts: Vec<&str> = inner.split(',').collect();
                if let Ok(n) = parts[0].trim().parse::<usize>() {
                    ci_active_orbitals = Some(n);
                }
            } else if let Ok(n) = val.parse::<usize>() {
                ci_active_orbitals = Some(n);
            }
            is_meci_requested = true;
        } else if u == "MECI" || u == "CI" {
            is_meci_requested = true;
        } else if u == "UV-VIS" || u == "UVVIS" || u == "SPECTRUM" {
            is_uv_vis_requested = true;
        } else if u == "STATIC" || u == "POLAR" {
            is_static_requested = true;
        } else if let Some(stripped) = u.strip_prefix("EPS=") {
            if let Ok(v) = stripped.parse::<f64>() {
                eps = Some(v);
            }
        } else if let Some(stripped) = u.strip_prefix("MERS=") {
            mers = parse_grid_dim(stripped);
        } else if let Some(stripped) = u.strip_prefix("K-GRID=") {
            k_grid = parse_grid_dim(stripped);
        }
    }

    let mut raw_atom_lines = Vec::new();
    let mut translation_vectors = Vec::new();
    for line in lines.iter().skip(3) {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.is_empty() {
            continue;
        }
        if tokens[0].eq_ignore_ascii_case("Tv") {
            let x = tokens.get(1).and_then(|s| s.parse().ok()).unwrap_or(0.0);
            let y = tokens.get(3).and_then(|s| s.parse().ok()).unwrap_or(0.0);
            let z = tokens.get(5).and_then(|s| s.parse().ok()).unwrap_or(0.0);
            translation_vectors.push([x, y, z]);
            continue;
        }
        raw_atom_lines.push(tokens);
    }

    // Determine if input is Z-matrix or Cartesian
    // XYZ keyword explicitly mandates Cartesian format
    let has_xyz_kw = keywords.iter().any(|k| k.eq_ignore_ascii_case("XYZ"));
    let is_zmat = if has_xyz_kw {
        false
    } else if raw_atom_lines.len() >= 3 {
        let l1 = raw_atom_lines[0].len();
        let l2 = raw_atom_lines[1].len();
        (l1 == 1 || l1 == 2) && (l2 == 2 || l2 == 3 || l2 == 4)
    } else {
        false
    };

    let mut atoms = Vec::new();
    if is_zmat {
        let mut zmat_entries = Vec::with_capacity(raw_atom_lines.len());
        for (idx, tokens) in raw_atom_lines.iter().enumerate() {
            let sym = tokens[0];
            let z = symbol_to_atomic_number(sym).unwrap_or(0);
            let mut r = 0.0;
            let mut j = None;
            let mut theta = 0.0;
            let mut k = None;
            let mut phi = 0.0;
            let mut l = None;
            let mut opt_r = true;
            let mut opt_t = true;
            let mut opt_p = true;

            if idx == 1 {
                r = tokens.get(1).and_then(|s| s.parse().ok()).unwrap_or(0.0);
                opt_r = tokens.get(2).map(|&s| s == "1").unwrap_or(true);
                j = tokens
                    .get(3)
                    .and_then(|s| s.parse::<usize>().ok())
                    .map(|n| n.saturating_sub(1))
                    .or(Some(0));
            } else if idx == 2 {
                r = tokens.get(1).and_then(|s| s.parse().ok()).unwrap_or(0.0);
                opt_r = tokens.get(2).map(|&s| s == "1").unwrap_or(true);
                theta = tokens.get(3).and_then(|s| s.parse().ok()).unwrap_or(0.0);
                opt_t = tokens.get(4).map(|&s| s == "1").unwrap_or(true);
                if tokens.len() >= 9 {
                    phi = tokens.get(5).and_then(|s| s.parse().ok()).unwrap_or(0.0);
                    opt_p = tokens.get(6).map(|&s| s == "1").unwrap_or(true);
                    j = tokens
                        .get(7)
                        .and_then(|s| s.parse::<usize>().ok())
                        .map(|n| n.saturating_sub(1))
                        .or(Some(1));
                    k = tokens
                        .get(8)
                        .and_then(|s| s.parse::<usize>().ok())
                        .map(|n| n.saturating_sub(1))
                        .or(Some(0));
                } else {
                    j = tokens
                        .get(5)
                        .and_then(|s| s.parse::<usize>().ok())
                        .map(|n| n.saturating_sub(1))
                        .or(Some(1));
                    k = tokens
                        .get(6)
                        .and_then(|s| s.parse::<usize>().ok())
                        .map(|n| n.saturating_sub(1))
                        .or(Some(0));
                }
            } else if idx >= 3 {
                if tokens.len() >= 10 {
                    r = tokens.get(1).and_then(|s| s.parse().ok()).unwrap_or(0.0);
                    opt_r = tokens.get(2).map(|&s| s == "1").unwrap_or(true);
                    theta = tokens.get(3).and_then(|s| s.parse().ok()).unwrap_or(0.0);
                    opt_t = tokens.get(4).map(|&s| s == "1").unwrap_or(true);
                    phi = tokens.get(5).and_then(|s| s.parse().ok()).unwrap_or(0.0);
                    opt_p = tokens.get(6).map(|&s| s == "1").unwrap_or(true);
                    j = tokens
                        .get(7)
                        .and_then(|s| s.parse::<usize>().ok())
                        .map(|n| n.saturating_sub(1));
                    k = tokens
                        .get(8)
                        .and_then(|s| s.parse::<usize>().ok())
                        .map(|n| n.saturating_sub(1));
                    l = tokens
                        .get(9)
                        .and_then(|s| s.parse::<usize>().ok())
                        .map(|n| n.saturating_sub(1));
                } else if tokens.len() >= 7 {
                    r = tokens.get(1).and_then(|s| s.parse().ok()).unwrap_or(0.0);
                    theta = tokens.get(2).and_then(|s| s.parse().ok()).unwrap_or(0.0);
                    phi = tokens.get(3).and_then(|s| s.parse().ok()).unwrap_or(0.0);
                    j = tokens
                        .get(4)
                        .and_then(|s| s.parse::<usize>().ok())
                        .map(|n| n.saturating_sub(1));
                    k = tokens
                        .get(5)
                        .and_then(|s| s.parse::<usize>().ok())
                        .map(|n| n.saturating_sub(1));
                    l = tokens
                        .get(6)
                        .and_then(|s| s.parse::<usize>().ok())
                        .map(|n| n.saturating_sub(1));
                }
            }

            zmat_entries.push(ZMatrixAtom {
                symbol: sym.to_string(),
                atomic_number: z,
                bond_length: r,
                bond_to: j,
                bond_angle_deg: theta,
                angle_to: k,
                dihedral_deg: phi,
                dihedral_to: l,
                opt_bond: opt_r,
                opt_angle: opt_t,
                opt_dihedral: opt_p,
            });
        }

        if let Ok(coords) = zmatrix_to_cartesian(&zmat_entries) {
            for (i, entry) in zmat_entries.iter().enumerate() {
                // Filter out dummy atoms (Z == 0, "XX", "X")
                if entry.atomic_number == 0
                    || entry.symbol.eq_ignore_ascii_case("XX")
                    || entry.symbol.eq_ignore_ascii_case("X")
                {
                    continue;
                }
                atoms.push(ParsedAtom {
                    symbol: entry.symbol.clone(),
                    z: entry.atomic_number,
                    x: coords[i][0],
                    y: coords[i][1],
                    z_coord: coords[i][2],
                    opt_x: entry.opt_bond,
                    opt_y: entry.opt_angle,
                    opt_z: entry.opt_dihedral,
                });
            }
        }
    } else {
        for tokens in raw_atom_lines {
            let sym = tokens[0];
            let mut x = 0.0;
            let mut y = 0.0;
            let mut z_c = 0.0;
            let mut opt_x = true;
            let mut opt_y = true;
            let mut opt_z = true;

            if tokens.len() >= 7 {
                x = tokens[1].parse().unwrap_or(0.0);
                opt_x = tokens[2] == "1";
                y = tokens[3].parse().unwrap_or(0.0);
                opt_y = tokens[4] == "1";
                z_c = tokens[5].parse().unwrap_or(0.0);
                opt_z = tokens[6] == "1";
            } else if tokens.len() >= 4 {
                x = tokens[1].parse().unwrap_or(0.0);
                y = tokens[2].parse().unwrap_or(0.0);
                z_c = tokens[3].parse().unwrap_or(0.0);
            }

            let z = match symbol_to_atomic_number(sym) {
                Some(num) => num,
                None => continue,
            };

            atoms.push(ParsedAtom {
                symbol: sym.to_string(),
                z,
                x,
                y,
                z_coord: z_c,
                opt_x,
                opt_y,
                opt_z,
            });
        }
    }

    if !is_1scf && !is_opt_requested {
        let any_opt = atoms.iter().any(|a| a.opt_x || a.opt_y || a.opt_z);
        if any_opt {
            is_opt_requested = true;
        }
    }

    if is_1scf {
        is_opt_requested = false;
    }

    Ok(ParsedInput {
        keywords,
        title,
        comment,
        atoms,
        is_opt_requested,
        is_ts_requested,
        is_irc_requested,
        is_drc_requested,
        is_force_requested,
        is_gpu_requested: is_gpu,
        is_fp32_requested: is_fp32,
        is_mozyme_requested: is_mozyme,
        is_uhf_requested: is_uhf,
        multiplicity,
        charge,
        method,
        is_nddo_requested,
        is_monopole_requested,
        is_dipole_requested,
        is_bonds_requested,
        is_mullik_requested,
        is_bcc_requested,
        is_meci_requested,
        ci_active_orbitals,
        is_uv_vis_requested,
        is_static_requested,
        eps,
        dispersion,
        use_h4,
        use_hh,
        translation_vectors,
        mers,
        k_grid,
        source_pdb: None,
    })
}

fn parse_input_file(path: &Path) -> io::Result<ParsedInput> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase());

    match ext.as_deref() {
        Some("pdb") | Some("ent") | Some("xyz") | Some("extxyz") | Some("trj") => {
            let loaded = load_structure_file(path)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            let atoms = loaded
                .atoms
                .iter()
                .map(|a| ParsedAtom {
                    symbol: a.symbol.clone(),
                    z: a.atomic_number,
                    x: a.coords[0],
                    y: a.coords[1],
                    z_coord: a.coords[2],
                    opt_x: true,
                    opt_y: true,
                    opt_z: true,
                })
                .collect();
            Ok(ParsedInput {
                keywords: Vec::new(),
                title: if loaded.title.is_empty() {
                    path.file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("structure")
                        .to_string()
                } else {
                    loaded.title
                },
                comment: format!("Loaded from {}", path.display()),
                atoms,
                is_opt_requested: false,
                is_ts_requested: false,
                is_irc_requested: false,
                is_drc_requested: false,
                is_force_requested: false,
                is_gpu_requested: false,
                is_fp32_requested: false,
                is_mozyme_requested: false,
                is_uhf_requested: false,
                multiplicity: None,
                charge: None,
                method: Some("PM6".to_string()),
                is_nddo_requested: true,
                is_monopole_requested: false,
                is_dipole_requested: false,
                is_bonds_requested: false,
                is_mullik_requested: false,
                is_bcc_requested: false,
                is_meci_requested: false,
                ci_active_orbitals: None,
                is_uv_vis_requested: false,
                is_static_requested: false,
                eps: None,
                dispersion: None,
                use_h4: false,
                use_hh: false,
                translation_vectors: Vec::new(),
                mers: None,
                k_grid: None,
                source_pdb: loaded.source_pdb,
            })
        }
        _ => {
            let content = fs::read_to_string(path)?;
            parse_mopac_input(&content)
        }
    }
}

fn parse_density_extrapolation(spec: &str) -> Result<DensityExtrapolation, String> {
    let lower = spec.trim().to_ascii_lowercase();
    if lower == "none" || lower == "cold" {
        return Ok(DensityExtrapolation::None);
    }
    if lower == "warm" || lower == "warm-start" || lower == "warmstart" {
        return Ok(DensityExtrapolation::WarmStart);
    }
    if lower == "xl-k3" || lower == "xlk3" || lower == "k3" {
        return Ok(DensityExtrapolation::XlBomdK3);
    }
    if lower == "xl-k5" || lower == "xlk5" || lower == "k5" {
        return Ok(DensityExtrapolation::XlBomdK5);
    }
    if let Some(rest) = lower
        .strip_prefix("subspace:")
        .or_else(|| lower.strip_prefix("subspace"))
    {
        let order = if rest.is_empty() {
            3
        } else {
            rest.parse::<usize>()
                .map_err(|_| format!("Invalid subspace order in '{}'", spec))?
        };
        return Ok(DensityExtrapolation::Subspace {
            order: order.max(1),
        });
    }
    if let Some(rest) = lower
        .strip_prefix("poly:")
        .or_else(|| lower.strip_prefix("polynomial:"))
    {
        let order = rest
            .parse::<usize>()
            .map_err(|_| format!("Invalid polynomial order in '{}'", spec))?;
        return Ok(DensityExtrapolation::Polynomial {
            order: order.clamp(1, 5),
        });
    }
    Err(format!(
        "Unknown extrapolation mode '{}'. Supported: none, warm, xl-k3, xl-k5, subspace:N, poly:N",
        spec
    ))
}

fn parse_focus_residues(spec: &str) -> Result<Vec<(String, i32)>, String> {
    let mut out = Vec::new();
    for token in spec.split(',') {
        let trimmed = token.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (chain, seq_str) = trimmed.split_once(':').ok_or_else(|| {
            format!(
                "Invalid --focus residue '{}': expected CHAIN:RESID (e.g. B:1,B:6)",
                trimmed
            )
        })?;
        let seq: i32 = seq_str.trim().parse().map_err(|_| {
            format!(
                "Invalid residue sequence number '{}' in --focus '{}'",
                seq_str, trimmed
            )
        })?;
        out.push((chain.trim().to_string(), seq));
    }
    Ok(out)
}

fn relative_url_for_mvs(mvs_path: &Path, target_path: &Path) -> String {
    let mvs_dir = mvs_path.parent().unwrap_or_else(|| Path::new("."));
    if let Ok(rel) = target_path.strip_prefix(mvs_dir) {
        rel.to_string_lossy().replace('\\', "/")
    } else {
        target_path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| target_path.to_string_lossy().into_owned())
    }
}

fn build_batch(atoms: &[ParsedAtom], model: &dyn ParameterModel) -> MolecularBatch {
    let natoms = atoms.len();
    let mut atomic_numbers = Vec::with_capacity(natoms);
    let mut coords = Vec::with_capacity(natoms);

    for a in atoms {
        atomic_numbers.push(a.z);
        coords.push([a.x, a.y, a.z_coord]);
    }

    MolecularBatch::new_for_model(atomic_numbers, &coords, model)
}

fn compute_wavefunction_properties(
    batch: &MolecularBatch,
    model: &dyn ParameterModel,
    ws: &ScfWorkspace,
    scf: &ScfResult,
    disp_model: Option<DispersionModel>,
    use_h4: bool,
    use_hh: bool,
) -> (
    f64,
    Vec<f64>,
    Vec<[f64; 3]>,
    DipoleResult,
    NonCovalentBreakdown,
) {
    let mut sum_eisol = 0.0;
    let mut sum_eheat = 0.0;
    for &z in &batch.atomic_numbers {
        let (eisol, eheat) = get_isolated_atom_energy_and_heat(z, model);
        sum_eisol += eisol;
        sum_eheat += eheat;
    }

    let mut non_cov = NonCovalentBreakdown::default();
    if let Some(dm) = disp_model {
        non_cov.dispersion_kcal = compute_dispersion_energy(batch, dm);
    }
    if use_h4 {
        let params = H4Parameters::default();
        non_cov.h4_kcal = compute_h4_energy(batch, &params);
    }
    if use_hh {
        let (e_hh, _) = compute_hh_repulsion_energy_and_gradients(batch);
        non_cov.hh_repulsion_kcal = e_hh;
    }
    if model.name() == "PM6" {
        non_cov.nsp2_kcal = compute_nsp2_correction(batch);
    }
    let non_cov_total =
        non_cov.dispersion_kcal + non_cov.h4_kcal + non_cov.hh_repulsion_kcal + non_cov.nsp2_kcal;

    let binding_energy_ev = scf.total_energy_ev - sum_eisol;
    let heat_of_formation_kcal = binding_energy_ev * EV_TO_KCAL_MOL + sum_eheat + non_cov_total;

    let dipole = compute_dipole_moment(batch, model, &ws.density);
    let charges = dipole.atomic_charges.clone();

    let mut populations = Vec::with_capacity(batch.natoms);
    for i in 0..batch.natoms {
        let orb_start = batch.orbital_offsets[i];
        let norbs = batch.basis_types[i].num_orbitals();

        let s_pop = ws.density.get(orb_start, orb_start);
        let mut p_pop = 0.0;
        for o in 1..norbs {
            p_pop += ws.density.get(orb_start + o, orb_start + o);
        }
        populations.push([s_pop, p_pop, s_pop + p_pop]);
    }

    (
        heat_of_formation_kcal,
        charges,
        populations,
        dipole,
        non_cov,
    )
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    if cli.tree {
        print_method_tree();
        return Ok(());
    }
    let start_time = Instant::now();

    if let Some(nthr) = cli.threads {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(nthr)
            .build_global();
    }

    let input_path = cli
        .input
        .as_ref()
        .ok_or("Missing input file path (or pass --tree to inspect capabilities)")?;
    let parsed = parse_input_file(input_path)?;

    let input_stem = input_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("mopac_job");
    let parent_dir = input_path.parent().unwrap_or_else(|| Path::new("."));

    let out_file = cli
        .output
        .clone()
        .unwrap_or_else(|| parent_dir.join(format!("{}.out", input_stem)));
    let arc_file = cli
        .arc
        .clone()
        .unwrap_or_else(|| parent_dir.join(format!("{}.arc", input_stem)));

    let use_gpu = cli.gpu || parsed.is_gpu_requested;
    let use_fp32 = cli.fp32 || parsed.is_fp32_requested;
    let is_mozyme = cli.mozyme || parsed.is_mozyme_requested;
    let is_irc = (cli.irc || parsed.is_irc_requested) && !cli.one_scf && !is_mozyme;
    let is_bomd = cli.bomd && !cli.one_scf && !is_irc && !is_mozyme;
    let is_drc =
        (is_bomd || cli.drc || parsed.is_drc_requested) && !cli.one_scf && !is_irc && !is_mozyme;
    let is_ts =
        (cli.ts || parsed.is_ts_requested) && !cli.one_scf && !is_irc && !is_drc && !is_mozyme;
    let is_opt = (cli.opt || parsed.is_opt_requested)
        && !cli.one_scf
        && !is_ts
        && !is_irc
        && !is_drc
        && !is_mozyme;

    let method_name = cli
        .method
        .or(parsed.method)
        .unwrap_or_else(|| "AM1".to_string())
        .to_uppercase();

    let disp_key = cli.disp.as_deref().map(str::to_ascii_lowercase);
    let composite = cli.d3h4
        || matches!(method_name.as_str(), "PM6-D3H4" | "D3H4")
        || matches!(disp_key.as_deref(), Some("pm6-d3h4" | "d3h4"));
    let disp_model = match disp_key.as_deref() {
        Some("none" | "off") => None,
        Some("d3" | "d3bj" | "d3-bj" | "pm6-d3" | "am1-d3") => Some(DispersionModel::D3Bj),
        Some("d3-zero") => Some(DispersionModel::D3Zero),
        Some("pm6-dh+" | "pm6-dh2" | "dh+") => Some(DispersionModel::Pm6DhPlus),
        Some("pm7") => Some(DispersionModel::Pm7),
        _ if composite => Some(DispersionModel::D3Zero),
        _ if method_name == "PM7" => Some(DispersionModel::Pm7),
        _ => parsed.dispersion,
    };
    let use_h4 = composite || parsed.use_h4;
    let use_hh = composite || parsed.use_hh;
    let model: Box<dyn ParameterModel> = match method_name.as_str() {
        "PM7" => Box::new(Pm7Model),
        "PM6" | "PM6-D3H4" | "D3H4" => Box::new(Pm6Model),
        "PM3" => Box::new(Pm3Model),
        "RM1" => Box::new(Rm1Model),
        "MNDO" => Box::new(MndoModel),
        _ => Box::new(Am1Model),
    };

    let use_nddo =
        (!cli.monopole && !parsed.is_monopole_requested) || cli.nddo || parsed.is_nddo_requested;
    let charge = cli.charge.or(parsed.charge).unwrap_or(0);

    println!("===============================================================================");
    println!("                          MOPAC_RS CANONICAL QUANTUM ENGINE                     ");
    println!(
        "                                Version {:<32}",
        env!("CARGO_PKG_VERSION")
    );
    println!("===============================================================================");
    println!(" Job Input File        : {}", input_path.display());
    println!(" Method / Hamiltonian   : {}", model.name());
    println!(
        " NDDO Multipoles       : {}",
        if use_nddo {
            "Enabled (Full 22 Multipoles)"
        } else if use_gpu {
            "GPU Monopole Coulomb Pipeline"
        } else {
            "Monopole Approximation"
        }
    );
    println!(
        " Calculation Mode      : {}",
        if is_mozyme {
            "MOZYME Linear-Scaling Localized Orbitals (O(N))"
        } else if is_irc {
            "Intrinsic Reaction Coordinate (IRC) Path Tracing"
        } else if is_bomd {
            "Born-Oppenheimer Molecular Dynamics (BOMD)"
        } else if is_drc {
            "Dynamic Reaction Coordinate (DRC) Molecular Dynamics"
        } else if is_ts {
            "Eigenvector Following (P-RFO) Transition State Search"
        } else if is_opt {
            "L-BFGS Geometry Optimization"
        } else {
            "1SCF (Single Point)"
        }
    );
    println!(
        " Compute Backend       : {}",
        if use_gpu && !use_nddo {
            format!("Universal GPU ({})", if use_fp32 { "FP32" } else { "FP64" })
        } else if use_gpu && use_nddo {
            "CPU NDDO (Universal GPU initialized for diagnostics/monopole)".to_string()
        } else {
            "CPU".to_string()
        }
    );
    println!(" Number of Atoms       : {}", parsed.atoms.len());
    println!(" Title Line            : \"{}\"", parsed.title);
    println!("-------------------------------------------------------------------------------");

    let mut batch = build_batch(&parsed.atoms, model.as_ref());

    let is_pbc = cli.pbc || !parsed.translation_vectors.is_empty();
    if is_pbc {
        if parsed.translation_vectors.is_empty() {
            eprintln!(
                "Error: PBC calculation requested but no Tv translation vectors found in input."
            );
            std::process::exit(1);
        }

        let unit_cell = match UnitCell::from_translation_vectors(&parsed.translation_vectors) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("Error constructing unit cell: {}", e);
                std::process::exit(1);
            }
        };

        let mut pbc_opts = PbcOptions::new(unit_cell);
        if let Some(m) = cli.mers.as_deref().and_then(parse_grid_dim).or(parsed.mers) {
            pbc_opts.mers = m;
        }
        if let Some(k) = cli
            .k_grid
            .as_deref()
            .and_then(parse_grid_dim)
            .or(parsed.k_grid)
        {
            pbc_opts.k_grid = k;
        }
        pbc_opts.use_nddo = use_nddo;

        let is_solrot = cli.solrot || (cli.k_grid.is_none() && parsed.k_grid.is_none());
        let pbc_res = if is_solrot {
            println!(
                " [PBC] Using Canonical OpenMOPAC Born-von Kármán Direct-Space Engine (solrot.F90)..."
            );
            println!(
                " [PBC] Periodic System : {:?}",
                pbc_opts.unit_cell.dimension
            );
            println!(" [PBC] Lattice Cutoff  : 30.0 A (clower=17.0 A, cutofp=30.0 A)");
            match mopac_core::pbc::solrot::run_solrot_pbc_scf(
                &batch,
                model.as_ref(),
                &pbc_opts.unit_cell,
                pbc_opts.max_iter,
                1e-6,
                1e-5,
            ) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("Error in PBC solrot SCF: {}", e);
                    std::process::exit(1);
                }
            }
        } else {
            println!(" [PBC] Starting Crystal Orbital Roothaan-Hall Bloch SCF...");
            println!(
                " [PBC] Periodic System : {:?}",
                pbc_opts.unit_cell.dimension
            );
            println!(" [PBC] Supercell MERS  : {:?}", pbc_opts.mers);
            println!(" [PBC] k-point grid    : {:?}", pbc_opts.k_grid);

            let n_trans = pbc_opts.mers[0] * pbc_opts.mers[1] * pbc_opts.mers[2];
            let n_k = pbc_opts.k_grid[0] * pbc_opts.k_grid[1] * pbc_opts.k_grid[2];
            let mut pbc_ws = PbcWorkspace::allocate(batch.norbs, n_trans, n_k);

            match run_pbc_scf(&batch, model.as_ref(), &pbc_opts, &mut pbc_ws) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("Error in PBC Bloch SCF: {}", e);
                    std::process::exit(1);
                }
            }
        };

        let elapsed = start_time.elapsed();

        println!("-------------------------------------------------------------------------------");
        println!("                 PERIODIC BOUNDARY CONDITIONS & BAND STRUCTURE                 ");
        println!("-------------------------------------------------------------------------------");
        println!(
            " SCF Status                   : {}",
            if pbc_res.converged {
                "CONVERGED"
            } else {
                "NOT CONVERGED"
            }
        );
        println!(" SCF Iterations               : {}", pbc_res.iterations);
        println!(
            " Wall Clock Time              : {:.3} s",
            elapsed.as_secs_f64()
        );
        println!(
            " Total Energy / Unit Cell     : {:15.5} eV",
            pbc_res.total_energy_per_cell_ev
        );
        println!(
            " Electronic Energy / Cell     : {:15.5} eV",
            pbc_res.electronic_energy_per_cell_ev
        );
        println!(
            " Nuclear Repulsion / Cell     : {:15.5} eV",
            pbc_res.nuclear_repulsion_per_cell_ev
        );
        println!(
            " Heat of Formation / Cell     : {:15.5} kcal/mol ({:12.5} kJ/mol)",
            pbc_res.heat_of_formation_kcal_mol,
            pbc_res.heat_of_formation_kcal_mol * 4.184
        );
        println!(
            " Valence Band Maximum (VBM)   : {:15.5} eV",
            pbc_res.vbm_energy_ev
        );
        println!(
            " Conduction Band Minimum (CBM): {:15.5} eV",
            pbc_res.cbm_energy_ev
        );
        println!(
            " Fundamental Direct Bandgap   : {:15.5} eV",
            pbc_res.direct_bandgap_ev
        );
        println!(
            " Fundamental Indirect Bandgap : {:15.5} eV",
            pbc_res.indirect_bandgap_ev
        );
        println!("-------------------------------------------------------------------------------");
        println!(
            " High-Symmetry Band Path ({} k-points):",
            pbc_res.band_k_points.len()
        );
        for (idx, kp) in pbc_res.band_k_points.iter().enumerate() {
            if let Some(ref l) = kp.label {
                println!(
                    "   k = {:>6} (frac={:?}): Bands = {:?}",
                    l, kp.fractional, pbc_res.band_energies_ev[idx]
                );
            }
        }
        println!("-------------------------------------------------------------------------------");

        let mut f = File::create(&out_file)?;
        writeln!(
            f,
            "*******************************************************************************"
        )?;
        writeln!(
            f,
            "**                 MOPAC_RS PERIODIC CALCULATION RESULTS                     **"
        )?;
        writeln!(
            f,
            "*******************************************************************************"
        )?;
        writeln!(
            f,
            " PERIODIC DIMENSION         = {:?}",
            pbc_opts.unit_cell.dimension
        )?;
        writeln!(f, " BORN-VON KARMAN MERS       = {:?}", pbc_opts.mers)?;
        writeln!(f, " MONKHORST-PACK K-GRID      = {:?}", pbc_opts.k_grid)?;
        writeln!(
            f,
            " FINAL TOTAL ENERGY (EV)    = {:15.6}",
            pbc_res.total_energy_per_cell_ev
        )?;
        writeln!(
            f,
            " FINAL HEAT OF FORMATION    = {:15.6} KCAL/MOL",
            pbc_res.heat_of_formation_kcal_mol
        )?;
        writeln!(
            f,
            " VALENCE BAND MAXIMUM (EV)  = {:15.6}",
            pbc_res.vbm_energy_ev
        )?;
        writeln!(
            f,
            " CONDUCTION BAND MIN (EV)   = {:15.6}",
            pbc_res.cbm_energy_ev
        )?;
        writeln!(
            f,
            " DIRECT BANDGAP (EV)        = {:15.6}",
            pbc_res.direct_bandgap_ev
        )?;
        writeln!(
            f,
            " INDIRECT BANDGAP (EV)      = {:15.6}",
            pbc_res.indirect_bandgap_ev
        )?;
        writeln!(f, " SCF ITERATIONS             = {}", pbc_res.iterations)?;
        writeln!(f, " JOB TERMINATED NORMALLY")?;

        println!(" [Output] Results written to {}", out_file.display());
        return Ok(());
    }

    if is_mozyme {
        println!(" [MOZYME] Starting Linear Scaling Localized Molecular Orbital (LMO) SCF...");
        let mozyme_opts = MozymeOptions {
            max_iter: 200,
            max_jacobi_sweeps: 50,
            energy_tol: 1.0e-7,
            jacobi_tol: 1.0e-4,
            cutoff_distance: 8.5,
            damping: 1.0,
            verbose: false,
            ..Default::default()
        };

        let mozyme_res = run_mozyme_scf(&batch, model.as_ref(), disp_model, &mozyme_opts);
        let elapsed = start_time.elapsed();

        println!("-------------------------------------------------------------------------------");
        println!("                    MOZYME LINEAR SCALING SCF RESULTS                          ");
        println!("-------------------------------------------------------------------------------");
        println!(
            " SCF Status                   : {}",
            if mozyme_res.converged {
                "CONVERGED"
            } else {
                "NOT CONVERGED"
            }
        );
        println!(" SCF Iterations               : {}", mozyme_res.iterations);
        println!(
            " Wall Clock Time              : {:.4} s",
            elapsed.as_secs_f64()
        );
        println!(
            " Total Energy                 : {:15.6} eV",
            mozyme_res.total_energy_ev
        );
        println!(
            " Electronic Energy            : {:15.6} eV",
            mozyme_res.electronic_energy_ev
        );
        println!(
            " Nuclear Repulsion            : {:15.6} eV",
            mozyme_res.core_repulsion_ev
        );
        println!(
            " Final Heat of Formation      : {:15.5} kcal/mol ({:12.5} kJ/mol)",
            mozyme_res.heat_of_formation_kcal,
            mozyme_res.heat_of_formation_kcal * 4.184
        );
        println!(" Total Localized Orbitals     : {}", mozyme_res.lmos.len());
        let n_occ = mozyme_res.lmos.iter().filter(|l| l.is_occupied).count();
        let n_virt = mozyme_res.lmos.len() - n_occ;
        println!("   Occupied LMOs              : {}", n_occ);
        println!("   Virtual LMOs               : {}", n_virt);
        println!("-------------------------------------------------------------------------------");
        println!("                  LOCALIZED MOLECULAR ORBITALS (LMOs)                          ");
        println!("-------------------------------------------------------------------------------");
        println!("  NO.   TYPE                 OCC    ATOMS         ENERGY (EV)");
        for lmo in &mozyme_res.lmos {
            let at_str = lmo
                .atom_indices
                .iter()
                .map(|&a| {
                    format!(
                        "{}{}",
                        atomic_number_to_symbol(batch.atomic_numbers[a]),
                        a + 1
                    )
                })
                .collect::<Vec<_>>()
                .join("-");
            println!(
                "  {:3}   {:20}  {:3}    {:12}  {:10.4}",
                lmo.index + 1,
                format!("{:?}", lmo.lmo_type),
                if lmo.is_occupied { "2.0" } else { "0.0" },
                at_str,
                lmo.energy
            );
        }
        println!("-------------------------------------------------------------------------------");
        println!("              NET ATOMIC CHARGES (MULLIKEN POPULATION)                         ");
        println!("-------------------------------------------------------------------------------");
        println!("  ATOM NO.   TYPE          CHARGE");
        for i in 0..batch.natoms {
            let sym = atomic_number_to_symbol(batch.atomic_numbers[i]);
            println!(
                "   {:4}       {:2}         {:10.6}",
                i + 1,
                sym,
                mozyme_res.atomic_charges[i]
            );
        }
        println!("===============================================================================");

        let mut out = File::create(&out_file)?;
        writeln!(
            out,
            " *******************************************************************************"
        )?;
        writeln!(
            out,
            " **                 MOPAC_RS MOZYME LINEAR SCALING RESULTS                    **"
        )?;
        writeln!(
            out,
            " *******************************************************************************"
        )?;
        writeln!(out)?;
        writeln!(out, " KEYWORDS: {}", parsed.keywords.join(" "))?;
        writeln!(out, " TITLE:    {}", parsed.title)?;
        writeln!(out, " METHOD:   {}", model.name())?;
        writeln!(out)?;
        writeln!(
            out,
            " FINAL HEAT OF FORMATION = {:17.5} KCAL/MOL",
            mozyme_res.heat_of_formation_kcal
        )?;
        writeln!(
            out,
            " TOTAL ENERGY            = {:17.6} EV",
            mozyme_res.total_energy_ev
        )?;
        writeln!(
            out,
            " ELECTRONIC ENERGY       = {:17.6} EV",
            mozyme_res.electronic_energy_ev
        )?;
        writeln!(
            out,
            " NUCLEAR REPULSION       = {:17.6} EV",
            mozyme_res.core_repulsion_ev
        )?;
        writeln!(out, " SCF ITERATIONS          = {}", mozyme_res.iterations)?;
        writeln!(
            out,
            " WALL CLOCK TIME         = {:.4} SECONDS",
            elapsed.as_secs_f64()
        )?;
        writeln!(out)?;
        writeln!(out, "              NET ATOMIC CHARGES")?;
        for i in 0..batch.natoms {
            let sym = atomic_number_to_symbol(batch.atomic_numbers[i]);
            writeln!(
                out,
                "   {:4}       {:2}         {:10.6}",
                i + 1,
                sym,
                mozyme_res.atomic_charges[i]
            )?;
        }
        writeln!(out, " == MOPAC_RS MOZYME DONE ==")?;

        let mut arc = File::create(&arc_file)?;
        writeln!(arc, "{} MOZYME 1SCF", model.name())?;
        writeln!(arc, "{}", parsed.title)?;
        writeln!(
            arc,
            "Final Heat of Formation: {:12.5} kcal/mol",
            mozyme_res.heat_of_formation_kcal
        )?;
        for i in 0..batch.natoms {
            let sym = atomic_number_to_symbol(batch.atomic_numbers[i]);
            let (x, y, z) = (batch.x[i], batch.y[i], batch.z[i]);
            writeln!(arc, " {:2}   {:14.8} 1  {:14.8} 1  {:14.8} 1", sym, x, y, z)?;
        }

        println!(" Output files written to:");
        println!("   .out Report : {}", out_file.display());
        println!("   .arc Archive: {}", arc_file.display());
        println!(" Done.");
        return Ok(());
    }

    let mut ws = ScfWorkspace::allocate(batch.norbs);

    // If GPU is requested, initialize universal GPU context (CUDA or Vulkan) and evaluate monopole Coulomb when monopole mode is active
    if use_gpu {
        match UniversalGpuContext::new_auto() {
            Ok(c) => {
                let ctx = Arc::new(c);
                let mem_gb =
                    (ctx.capabilities.total_vram_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
                println!(
                    " [{} GPU] Device: {} (Memory: {}, VRAM/HBM: {:.2} GB, Float64: {})",
                    ctx.backend_name(),
                    ctx.capabilities.device_name,
                    ctx.capabilities.memory_tier,
                    mem_gb,
                    ctx.capabilities.supports_float64
                );
                if use_nddo {
                    println!(
                        " [{} GPU] Full 22-multipole NDDO SCF executes on CPU; GPU Coulomb kernel applies to --monopole runs.",
                        ctx.backend_name()
                    );
                } else if use_fp32 {
                    match UniversalCoulombCalculatorFP32::new(Arc::clone(&ctx)) {
                        Ok(gpu_calc) => match gpu_calc.compute_batch(&batch, model.as_ref()) {
                            Ok(gpu_matrix) => {
                                let mut gamma_f64 =
                                    AlignedMatrix::zeroed(gpu_matrix.rows, gpu_matrix.cols);
                                for i in 0..gpu_matrix.data.len() {
                                    gamma_f64.data[i] = gpu_matrix.data[i] as f64;
                                }
                                ws.gamma = Some(gamma_f64);
                                println!(
                                    " [{} GPU] Evaluated pairwise Coulomb matrix using FP32 Slang pipeline & dispatched to SCF solver.",
                                    ctx.backend_name()
                                );
                            }
                            Err(e) => {
                                eprintln!(
                                    " [GPU Warning] Kernel dispatch failed: {}. Continuing on CPU.",
                                    e
                                );
                            }
                        },
                        Err(e) => {
                            eprintln!(
                                " [GPU Warning] Failed to initialize FP32 pipeline: {}. Continuing on CPU.",
                                e
                            );
                        }
                    }
                } else {
                    match UniversalCoulombCalculator::new(Arc::clone(&ctx)) {
                        Ok(gpu_calc) => match gpu_calc.compute_batch(&batch, model.as_ref()) {
                            Ok(gpu_matrix) => {
                                ws.gamma = Some(gpu_matrix);
                                println!(
                                    " [{} GPU] Evaluated pairwise Coulomb matrix using native Float64 Slang pipeline & dispatched to SCF solver.",
                                    ctx.backend_name()
                                );
                            }
                            Err(e) => {
                                eprintln!(
                                    " [GPU Warning] Kernel dispatch failed: {}. Continuing on CPU.",
                                    e
                                );
                            }
                        },
                        Err(e) => {
                            eprintln!(
                                " [GPU Warning] Failed to initialize FP64 pipeline: {}. Continuing on CPU.",
                                e
                            );
                        }
                    }
                }
            }
            Err(e) => {
                eprintln!(
                    " [GPU Warning] Failed to initialize CUDA/Vulkan GPU device: {}. Falling back to CPU.",
                    e
                );
            }
        }
    }

    let (scf_final, total_scf_cycles) = if is_irc {
        println!(
            " [IRC] Starting Intrinsic Reaction Coordinate Path Tracing (González-Schlegel)..."
        );
        let irc_opts = IrcOptions {
            step_size: 0.1,
            max_points: 50,
            corrector_max_iter: 25,
            corrector_tol: 1e-4,
            grad_rms_tol: 0.05,
            energy_increase_tol: 0.02,
            direction: IrcDirection::Both,
            use_nddo,
            transition_vector: None,
        };
        let mut grad_ws = GradientWorkspace::allocate(batch.norbs);
        let mut irc_ws = IrcWorkspace::allocate(&batch);
        let irc_res = trace_intrinsic_reaction_coordinate(
            &mut batch,
            model.as_ref(),
            &mut ws,
            &mut grad_ws,
            &mut irc_ws,
            &irc_opts,
        );
        println!(
            " [IRC] Traced {} points along reaction coordinate.",
            irc_res.points.len()
        );
        println!("   TS Point Index : {} (s = 0.000)", irc_res.ts_point_index);
        if let Some(ts_pt) = irc_res.points.get(irc_res.ts_point_index) {
            println!(
                "   TS Energy      : {:12.6} eV | HoF: {:12.5} kcal/mol",
                ts_pt.energy_ev, ts_pt.heat_of_formation_kcal
            );
        }
        if let Some(first_pt) = irc_res.points.first() {
            println!(
                "   Reverse Extr   : s = {:+.4} | {:12.6} eV | HoF: {:12.5} kcal/mol",
                first_pt.path_coordinate, first_pt.energy_ev, first_pt.heat_of_formation_kcal
            );
        }
        if let Some(last_pt) = irc_res.points.last() {
            println!(
                "   Forward Extr   : s = {:+.4} | {:12.6} eV | HoF: {:12.5} kcal/mol",
                last_pt.path_coordinate, last_pt.energy_ev, last_pt.heat_of_formation_kcal
            );
        }
        let final_scf = run_rhf_scf_adaptive_with_nddo(
            &batch,
            model.as_ref(),
            &mut ws,
            60,
            1e-7,
            1e-6,
            use_nddo,
        );
        let niter = final_scf.iterations;
        (final_scf, niter)
    } else if is_drc {
        let gbsa_params = if cli.alpb || cli.gb {
            Some(GbsaParams {
                epsilon: cli.eps.or(parsed.eps).unwrap_or(78.4),
                alpb_alpha: if cli.gb { 0.0 } else { ALPB_ALPHA_DEFAULT },
            })
        } else {
            None
        };
        let cosmo_params = if gbsa_params.is_some() {
            None
        } else {
            cli.eps.or(parsed.eps).map(|epsilon| CosmoParams {
                epsilon,
                rsolv: 1.30005,
            })
        };

        let md_h4 = if use_h4 {
            Some(H4Parameters::default())
        } else {
            None
        };
        let md_hh = use_hh;

        let target_temp = cli.temp.unwrap_or(if is_bomd { 300.0 } else { 298.15 });
        let seed = cli.seed.unwrap_or(42);
        let ensemble_name = cli
            .ensemble
            .as_deref()
            .unwrap_or(if is_bomd { "nvt-csvr" } else { "nve" })
            .to_ascii_lowercase();
        let (ensemble, berendsen_tau_fs) = match ensemble_name.as_str() {
            "nve" => (DrcEnsemble::Nve, cli.tau.unwrap_or(100.0)),
            "nvt" | "berendsen" => (DrcEnsemble::Nvt, cli.tau.unwrap_or(100.0)),
            "nvt-csvr" | "csvr" | "bussi" => (
                DrcEnsemble::NvtCsvr {
                    tau_fs: cli.tau.unwrap_or(20.0),
                    seed,
                },
                cli.tau.unwrap_or(20.0),
            ),
            other => {
                return Err(format!(
                    "Unknown --ensemble '{}'. Supported: nve, nvt, nvt-csvr",
                    other
                )
                .into());
            }
        };

        let default_init_vel = if is_bomd && !matches!(ensemble, DrcEnsemble::Nve) {
            "mb"
        } else {
            "zero"
        };
        let init_vel_name = cli
            .init_vel
            .as_deref()
            .unwrap_or(default_init_vel)
            .to_ascii_lowercase();
        let initial_velocities = match init_vel_name.as_str() {
            "zero" | "rest" => InitialVelocities::Zero,
            "mb" | "maxwell-boltzmann" | "thermal" => InitialVelocities::MaxwellBoltzmann {
                temperature_k: target_temp,
                seed: Some(seed),
            },
            other => {
                return Err(format!("Unknown --init-vel '{}'. Supported: zero, mb", other).into());
            }
        };

        let extrap_spec =
            cli.extrap
                .as_deref()
                .unwrap_or(if is_bomd { "subspace:3" } else { "none" });
        let density_extrapolation = parse_density_extrapolation(extrap_spec)?;

        let spherical_wall = cli.wall_radius.map(|radius_angstrom| {
            let mut center = [0.0; 3];
            let inv_n = 1.0 / (batch.natoms.max(1) as f64);
            for i in 0..batch.natoms {
                center[0] += batch.x[i] * inv_n;
                center[1] += batch.y[i] * inv_n;
                center[2] += batch.z[i] * inv_n;
            }
            SphericalWall {
                center,
                radius_angstrom,
                force_constant_ev_per_a2: cli.wall_k.unwrap_or(1.0),
            }
        });

        let total_steps = cli.steps.unwrap_or(500);
        let time_step_fs = cli.dt.unwrap_or(0.5);
        let recording_interval = cli
            .record_every
            .unwrap_or(if is_bomd { 1 } else { 10 })
            .max(1);

        println!(
            " [{}] Starting Velocity-Verlet BOMD ({} steps, dt={:.3} fs, ensemble={}, extrap={}, solv={})...",
            if is_bomd { "BOMD" } else { "DRC" },
            total_steps,
            time_step_fs,
            ensemble_name,
            extrap_spec,
            if let Some(gp) = gbsa_params {
                format!(
                    "{}(eps={:.1})",
                    if gp.alpb_alpha > 0.0 { "ALPB" } else { "GB" },
                    gp.epsilon
                )
            } else if let Some(cp) = cosmo_params {
                format!("COSMO(eps={:.1})", cp.epsilon)
            } else {
                "vacuum".to_string()
            }
        );

        let drc_opts = DrcOptions {
            time_step_fs,
            total_steps,
            ensemble,
            target_temperature_k: target_temp,
            berendsen_tau_fs,
            recording_interval,
            initial_velocities,
            use_nddo,
            scf_energy_tol: cli.scf_etol.unwrap_or(1e-8),
            scf_density_tol: cli.scf_dtol.unwrap_or(if is_bomd { 1e-5 } else { 1e-7 }),
            max_scf_iter: 60,
            charge,
            cosmo: cosmo_params,
            gbsa: gbsa_params,
            dispersion: disp_model,
            h4_params: md_h4,
            use_hh_repulsion: md_hh,
            spherical_wall,
            density_extrapolation,
            record_mulliken_charges: true,
            sp2_crossover_orbs: cli.sp2_crossover,
            sp2_block_tol: cli.sp2_tol,
        };

        // Determine output trajectory / Mol* artifact paths
        let resolved_dcd_path = cli.dcd.clone().or_else(|| {
            cli.mvs
                .as_ref()
                .map(|mvs_p| mvs_p.with_file_name("trajectory.dcd"))
        });
        let resolved_pdb_path = cli.pdb_out.clone().or_else(|| {
            cli.mvs
                .as_ref()
                .map(|mvs_p| mvs_p.with_file_name("system_init.pdb"))
        });

        let mut dcd_writer = if let Some(ref p) = resolved_dcd_path {
            if let Some(parent) = p.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            let n_dof = if spherical_wall.is_some() {
                3 * batch.natoms
            } else {
                (3 * batch.natoms).saturating_sub(6).max(1)
            };
            Some(DcdWriter::new(
                File::create(p)?,
                batch.natoms,
                time_step_fs,
                recording_interval,
                n_dof,
                16,
            )?)
        } else {
            None
        };

        let mut extxyz_writer = if let Some(ref p) = cli.extxyz {
            if let Some(parent) = p.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            Some(ExtendedXyzWriter::new(File::create(p)?, 16))
        } else {
            None
        };

        let atomic_numbers = batch.atomic_numbers.clone();
        let initial_coords: Vec<[f64; 3]> = (0..batch.natoms)
            .map(|i| [batch.x[i], batch.y[i], batch.z[i]])
            .collect();
        let mut io_error: Option<io::Error> = None;

        let md_start = Instant::now();
        let mut grad_ws = GradientWorkspace::allocate(batch.norbs);
        let mut drc_ws = DrcWorkspace::allocate(&batch);
        let drc_res = run_bomd_with_callback(
            &mut batch,
            model.as_ref(),
            &mut ws,
            &mut grad_ws,
            &mut drc_ws,
            &drc_opts,
            |frame| {
                if io_error.is_some() {
                    return;
                }
                if let Some(ref mut w) = dcd_writer
                    && let Err(e) = w.write_frame(frame)
                {
                    io_error = Some(e);
                    return;
                }
                if let Some(ref mut w) = extxyz_writer
                    && let Err(e) = w.write_frame(&atomic_numbers, frame)
                {
                    io_error = Some(e);
                }
            },
        );
        let md_elapsed_ms = md_start.elapsed().as_secs_f64() * 1000.0;

        if let Some(err) = io_error {
            return Err(err.into());
        }
        if let Some(mut w) = dcd_writer {
            w.finish()?;
        }
        if let Some(mut w) = extxyz_writer {
            w.flush()?;
        }

        if let Some(ref pdb_p) = resolved_pdb_path {
            if let Some(parent) = pdb_p.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            if let Some(ref orig_pdb) = parsed.source_pdb {
                fs::write(pdb_p, orig_pdb)?;
            } else {
                let init_charges = drc_res
                    .frames
                    .first()
                    .map(|f| f.mulliken_charges.clone())
                    .filter(|q| q.len() == atomic_numbers.len())
                    .unwrap_or_else(|| vec![0.0; atomic_numbers.len()]);
                let pdb_text =
                    export_molstar_pdb(&atomic_numbers, &initial_coords, &init_charges, None)?;
                fs::write(pdb_p, pdb_text)?;
            }
        }

        if let Some(ref mvs_p) = cli.mvs {
            if let Some(parent) = mvs_p.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            let topo_p = resolved_pdb_path
                .as_ref()
                .expect("resolved_pdb_path is always set when --mvs is provided");
            let dcd_p = resolved_dcd_path
                .as_ref()
                .expect("resolved_dcd_path is always set when --mvs is provided");
            let focus_owned = if let Some(ref spec) = cli.focus {
                parse_focus_residues(spec)?
            } else {
                Vec::new()
            };
            let focus_refs: Vec<(&str, i32)> = focus_owned
                .iter()
                .map(|(c, seq)| (c.as_str(), *seq))
                .collect();
            let topo_url = relative_url_for_mvs(mvs_p, topo_p);
            let dcd_url = relative_url_for_mvs(mvs_p, dcd_p);
            let mvs_json = export_mvs_trajectory_scene(
                &topo_url,
                "pdb",
                &dcd_url,
                &focus_refs,
                cli.backbone_opacity.unwrap_or(0.30),
            )?;
            fs::write(mvs_p, mvs_json)?;
        }

        let mean_scf = if !drc_res.frames.is_empty() {
            drc_res
                .frames
                .iter()
                .map(|f| f.scf_iterations as f64)
                .sum::<f64>()
                / (drc_res.frames.len() as f64)
        } else {
            0.0
        };
        println!(
            " [{}] Trajectory complete: {} steps ({} frames recorded) in {:.2} ms ({:.2} ms/step)",
            if is_bomd { "BOMD" } else { "DRC" },
            drc_opts.total_steps,
            drc_res.frames.len(),
            md_elapsed_ms,
            md_elapsed_ms / (drc_opts.total_steps.max(1) as f64)
        );
        println!(
            "   Initial Energy : {:12.6} eV | Final Energy : {:12.6} eV",
            drc_res.initial_energy_ev, drc_res.final_energy_ev
        );
        println!(
            "   Energy Drift   : {:12.6e} eV/ps (Max Dev: {:12.6e} eV)",
            drc_res.energy_drift_ev_per_ps, drc_res.max_energy_drift_ev
        );
        println!(
            "   Avg Temperature: {:8.2} K | Mean SCF/step: {:.2}",
            drc_res.average_temperature_k, mean_scf
        );
        if let Some(ref p) = resolved_dcd_path {
            println!("   Exported DCD   : {}", p.display());
        }
        if let Some(ref p) = cli.extxyz {
            println!("   Exported ExtXYZ: {}", p.display());
        }
        if let Some(ref p) = resolved_pdb_path {
            println!("   Exported PDB   : {}", p.display());
        }
        if let Some(ref p) = cli.mvs {
            println!("   Exported MVS   : {}", p.display());
        }

        let mut final_scf_opts = ScfOptions {
            max_iter: 60,
            energy_tol_ev: 1e-7,
            density_tol: 1e-6,
            use_nddo,
            charge,
            cosmo: cosmo_params,
            gbsa: gbsa_params,
            ..Default::default()
        };
        if let Some(co) = cli.sp2_crossover {
            final_scf_opts.sp2_crossover_orbs = co;
        }
        if let Some(tol) = cli.sp2_tol {
            final_scf_opts.sp2_block_tol = tol;
        }
        let final_scf =
            if gbsa_params.is_some() || cli.sp2_crossover.is_some() || cli.sp2_tol.is_some() {
                run_rhf_scf_with_options(&batch, model.as_ref(), &mut ws, &final_scf_opts)
            } else {
                run_rhf_scf_adaptive_with_nddo_cosmo_and_charge(
                    &batch,
                    model.as_ref(),
                    &mut ws,
                    60,
                    1e-7,
                    1e-6,
                    use_nddo,
                    cosmo_params,
                    charge,
                )
            };
        let niter = final_scf.iterations;
        (final_scf, niter)
    } else if is_ts {
        println!(" [Optimizer] Starting Transition State Search (Eigenvector Following P-RFO)...");
        let mut opt_mask = Vec::with_capacity(3 * parsed.atoms.len());
        for a in &parsed.atoms {
            opt_mask.push(a.opt_x);
            opt_mask.push(a.opt_y);
            opt_mask.push(a.opt_z);
        }

        let opts = TransitionStateOptions {
            max_cycles: 100,
            grad_rms_tol: 0.1,
            grad_max_tol: 0.2,
            trust_radius: 0.1,
            min_trust_radius: 0.005,
            max_trust_radius: 0.3,
            update_scheme: HessianUpdateScheme::Bofill,
            mode_following: true,
            target_mode: None,
            opt_mask: Some(opt_mask),
            use_nddo,
            hessian_delta: 0.005,
            initial_hessian: None,
        };

        let mut grad_ws = GradientWorkspace::allocate(batch.norbs);
        let mut ef_ws = EigenvectorFollowingWorkspace::allocate(batch.natoms);
        let ts_res = optimize_transition_state(
            &mut batch,
            model.as_ref(),
            &mut ws,
            &mut grad_ws,
            &mut ef_ws,
            &opts,
        );

        println!(
            " [Optimizer] TS Search finished in {} cycles (Converged: {})",
            ts_res.cycles, ts_res.converged
        );
        println!(
            "   Transition Mode Eigenvalue : {:12.4} kcal/(mol*A^2) (Mode #{})",
            ts_res.ts_mode_eigenvalue,
            ts_res.ts_mode_index + 1
        );
        println!(
            "   Final Electronic Energy    : {:12.6} eV",
            ts_res.final_energy_ev
        );
        println!(
            "   Standard Heat of Formation : {:12.5} kcal/mol",
            ts_res.heat_of_formation_kcal
        );
        println!(
            "   Initial RMS G: {:10.4} | Final RMS G: {:10.4} kcal/(mol*A)",
            ts_res.initial_grad_rms, ts_res.final_grad_rms
        );
        let niter = ts_res.final_scf.iterations;
        (ts_res.final_scf, niter)
    } else if is_opt {
        println!(" [Optimizer] Starting Cartesian L-BFGS Relaxation...");
        let mut opt_mask = Vec::with_capacity(3 * parsed.atoms.len());
        for a in &parsed.atoms {
            opt_mask.push(a.opt_x);
            opt_mask.push(a.opt_y);
            opt_mask.push(a.opt_z);
        }

        let cosmo_params = cli.eps.or(parsed.eps).map(|epsilon| CosmoParams {
            epsilon,
            rsolv: 1.30005,
        });
        if let Some(cp) = cosmo_params {
            println!(
                " [COSMO] Solvation active in optimization: EPS = {:.2}, RSOLV = {:.5} A",
                cp.epsilon, cp.rsolv
            );
        }

        let charge = cli.charge.or(parsed.charge).unwrap_or(0);
        let opts = OptimizationOptions {
            dispersion: disp_model,
            h_bonds: use_h4,
            hh_repulsion: use_hh,
            max_cycles: 100,
            grad_rms_tol: 0.5,
            grad_max_tol: 1.0,
            energy_tol_ev: 1e-6,
            max_step_size: 0.1,
            history_capacity: 6,
            use_nddo,
            opt_mask: Some(opt_mask),
            cosmo: cosmo_params,
            charge,
            ..Default::default()
        };

        let mut grad_ws = GradientWorkspace::allocate(batch.norbs);
        let mut total_val_elecs = -(charge as f64);
        for &z in &batch.atomic_numbers {
            if let Some(p) = model.get_element(z) {
                total_val_elecs += p.core_charge;
            }
        }
        let nelec = total_val_elecs.round().max(0.0) as usize;
        let is_open_shell = nelec % 2 != 0;
        let is_uhf = cli.uhf
            || cli.doublet
            || cli.triplet
            || cli.quartet
            || cli.multiplicity.is_some()
            || parsed.is_uhf_requested
            || is_open_shell;

        if is_uhf {
            let mult = cli
                .multiplicity
                .or(if cli.doublet {
                    Some(2)
                } else if cli.triplet {
                    Some(3)
                } else if cli.quartet {
                    Some(4)
                } else {
                    None
                })
                .or(parsed.multiplicity)
                .unwrap_or(if is_open_shell { 2 } else { 1 });

            println!(
                " [UHF] Open-Shell Unrestricted Hartree-Fock active (Multiplicity = {}, Charge = {})",
                mult, charge
            );
            let uhf_opts = UhfOptions {
                multiplicity: mult,
                charge,
                max_iter: 80,
                energy_tol_ev: 1e-7,
                density_tol: 1e-6,
                damping: 0.5,
                use_nddo,
                cosmo: cosmo_params,
                ..Default::default()
            };

            let mut uhf_ws = UhfWorkspace::new(batch.norbs);
            let opt_res = optimize_geometry_lbfgs_uhf(
                &mut batch,
                model.as_ref(),
                &mut uhf_ws,
                &mut grad_ws,
                &uhf_opts,
                &opts,
            );

            println!(
                " [Optimizer UHF] Finished in {} cycles (Converged: {})",
                opt_res.cycles, opt_res.converged
            );
            println!(
                "   Initial Energy: {:12.6} eV | Final Energy: {:12.6} eV",
                opt_res.initial_energy_ev, opt_res.final_energy_ev
            );
            println!(
                "   Initial RMS G : {:12.4} kcal/(mol*A) | Final RMS G: {:12.4} kcal/(mol*A)",
                opt_res.initial_grad_rms, opt_res.final_grad_rms
            );
            println!(
                "   <S^2> Total Spin Expectation: {:10.6} (Ideal S*(S+1) = {:.4})",
                opt_res.final_uhf.s_squared,
                ((mult as f64 - 1.0) / 2.0) * ((mult as f64 - 1.0) / 2.0 + 1.0)
            );

            ws.density.copy_from(&uhf_ws.density_tot);
            ws.eigenvectors.copy_from(&uhf_ws.eigenvectors_a);

            let dummy_scf = ScfResult {
                converged: opt_res.converged,
                iterations: opt_res.final_uhf.iterations,
                total_energy_ev: opt_res.final_uhf.total_energy_ev,
                electronic_energy_ev: opt_res.final_uhf.electronic_energy_ev,
                nuclear_repulsion_ev: opt_res.final_uhf.nuclear_repulsion_ev,
                homo_energy_ev: opt_res.final_uhf.homo_a_energy_ev,
                lumo_energy_ev: opt_res.final_uhf.lumo_a_energy_ev,
                dielectric_energy_ev: opt_res.final_uhf.dielectric_energy_ev,
                density_change: 0.0,
            };
            (dummy_scf, opt_res.final_uhf.iterations)
        } else {
            let opt_res =
                optimize_geometry_lbfgs(&mut batch, model.as_ref(), &mut ws, &mut grad_ws, &opts);

            println!(
                " [Optimizer] Optimization finished in {} cycles (Converged: {})",
                opt_res.cycles, opt_res.converged
            );
            println!(
                "   Initial Energy: {:12.6} eV | Final Energy: {:12.6} eV",
                opt_res.initial_energy_ev, opt_res.final_energy_ev
            );
            println!(
                "   Initial RMS G : {:12.4} kcal/(mol*A) | Final RMS G: {:12.4} kcal/(mol*A)",
                opt_res.initial_grad_rms, opt_res.final_grad_rms
            );
            let niter = opt_res.final_scf.iterations;
            (opt_res.final_scf, niter)
        }
    } else {
        let gbsa_params = if cli.alpb || cli.gb {
            Some(GbsaParams {
                epsilon: cli.eps.or(parsed.eps).unwrap_or(78.4),
                alpb_alpha: if cli.gb { 0.0 } else { ALPB_ALPHA_DEFAULT },
            })
        } else {
            None
        };
        let cosmo_params = if gbsa_params.is_some() {
            None
        } else {
            cli.eps.or(parsed.eps).map(|epsilon| CosmoParams {
                epsilon,
                rsolv: 1.30005,
            })
        };

        let charge = cli.charge.or(parsed.charge).unwrap_or(0);
        let mut total_val_elecs = -(charge as f64);
        for &z in &batch.atomic_numbers {
            if let Some(p) = model.get_element(z) {
                total_val_elecs += p.core_charge;
            }
        }
        let nelec = total_val_elecs.round().max(0.0) as usize;
        let is_open_shell = nelec % 2 != 0;
        let is_uhf = cli.uhf
            || cli.doublet
            || cli.triplet
            || cli.quartet
            || cli.multiplicity.is_some()
            || parsed.is_uhf_requested
            || is_open_shell;

        if is_uhf {
            let mult = cli
                .multiplicity
                .or(if cli.doublet {
                    Some(2)
                } else if cli.triplet {
                    Some(3)
                } else if cli.quartet {
                    Some(4)
                } else {
                    None
                })
                .or(parsed.multiplicity)
                .unwrap_or(if is_open_shell { 2 } else { 1 });

            println!(
                " [UHF] Running Unrestricted Hartree-Fock Open-Shell SCF (NDDO: {}, Mult: {}, Charge: {})...",
                use_nddo, mult, charge
            );
            if let Some(cp) = cosmo_params {
                println!(
                    " [COSMO] Implicit solvation active: EPS = {:.2}, RSOLV = {:.5} A",
                    cp.epsilon, cp.rsolv
                );
            }

            let uhf_opts = UhfOptions {
                multiplicity: mult,
                charge,
                max_iter: 80,
                energy_tol_ev: 1e-7,
                density_tol: 1e-6,
                damping: 0.5,
                use_nddo,
                cosmo: cosmo_params,
                ..Default::default()
            };

            let mut uhf_ws = UhfWorkspace::new(batch.norbs);
            let uhf_res = run_uhf_scf_with_options(&batch, model.as_ref(), &mut uhf_ws, &uhf_opts);
            println!(
                " [UHF] Done in {} iterations. <S^2> = {:.6} (Ideal S*(S+1) = {:.4})",
                uhf_res.iterations,
                uhf_res.s_squared,
                ((mult as f64 - 1.0) / 2.0) * ((mult as f64 - 1.0) / 2.0 + 1.0)
            );

            ws.density.copy_from(&uhf_ws.density_tot);
            ws.eigenvectors.copy_from(&uhf_ws.eigenvectors_a);

            let dummy_scf = ScfResult {
                converged: uhf_res.converged,
                iterations: uhf_res.iterations,
                total_energy_ev: uhf_res.total_energy_ev,
                electronic_energy_ev: uhf_res.electronic_energy_ev,
                nuclear_repulsion_ev: uhf_res.nuclear_repulsion_ev,
                homo_energy_ev: uhf_res.homo_a_energy_ev,
                lumo_energy_ev: uhf_res.lumo_a_energy_ev,
                dielectric_energy_ev: uhf_res.dielectric_energy_ev,
                density_change: 0.0,
            };
            (dummy_scf, uhf_res.iterations)
        } else {
            println!(
                " [SCF] Running Roothaan-Hall Self-Consistent Field (NDDO: {}, Charge: {})...",
                use_nddo, charge
            );
            if let Some(gp) = gbsa_params {
                println!(
                    " [{}] Smooth radial solvation active: EPS = {:.2}, ALPHA = {:.6}",
                    if gp.alpb_alpha > 0.0 { "ALPB" } else { "GB" },
                    gp.epsilon,
                    gp.alpb_alpha
                );
            } else if let Some(cp) = cosmo_params {
                println!(
                    " [COSMO] Implicit solvation active: EPS = {:.2}, RSOLV = {:.5} A",
                    cp.epsilon, cp.rsolv
                );
            }
            let res =
                if gbsa_params.is_some() || cli.sp2_crossover.is_some() || cli.sp2_tol.is_some() {
                    let mut scf_opts = ScfOptions {
                        max_iter: 60,
                        energy_tol_ev: 1e-7,
                        density_tol: 1e-6,
                        use_nddo,
                        charge,
                        cosmo: cosmo_params,
                        gbsa: gbsa_params,
                        ..Default::default()
                    };
                    if let Some(co) = cli.sp2_crossover {
                        scf_opts.sp2_crossover_orbs = co;
                    }
                    if let Some(tol) = cli.sp2_tol {
                        scf_opts.sp2_block_tol = tol;
                    }
                    run_rhf_scf_with_options(&batch, model.as_ref(), &mut ws, &scf_opts)
                } else {
                    run_rhf_scf_adaptive_with_nddo_cosmo_and_charge(
                        &batch,
                        model.as_ref(),
                        &mut ws,
                        60,
                        1e-7,
                        1e-6,
                        use_nddo,
                        cosmo_params,
                        charge,
                    )
                };
            let niter = res.iterations;
            (res, niter)
        }
    };

    let cosmo_params = if cli.alpb || cli.gb {
        None
    } else {
        cli.eps.or(parsed.eps).map(|epsilon| CosmoParams {
            epsilon,
            rsolv: 1.30005,
        })
    };

    let is_force = cli.force || parsed.is_force_requested;
    let force_result = if is_force {
        println!(" [Vibrations] Computing Cartesian Hessian, mass-weighting & normal modes...");
        let scf_opts = ScfOptions {
            max_iter: 50,
            energy_tol_ev: 1e-8,
            density_tol: 1e-7,
            level_shift_ev: 0.0,
            damping: 0.5,
            use_nddo,
            cosmo: cosmo_params,
            ..Default::default()
        };

        let hess_opts = HessianOptions {
            dispersion: disp_model,
            h_bonds: use_h4,
            hh_repulsion: use_hh,
            delta: 1.0e-3,
            recompute_scf: true,
            use_nddo,
            project_external: true,
            temperature_k: 298.15,
            pressure_atm: 1.0,
            rotational_symmetry_number: 1.0,
            custom_masses: None,
            n_threads: cli.threads,
        };
        let h_res = compute_hessian_and_frequencies(
            &mut batch,
            model.as_ref(),
            &mut ws,
            &scf_opts,
            &hess_opts,
        );
        println!(
            " [Vibrations] Done: {} vibrational modes, ZPVE = {:.3} kcal/mol",
            h_res.vibrational_frequencies_cm1.len(),
            h_res.zpve_kcal_mol
        );
        Some(h_res)
    } else {
        None
    };

    // -- MECI / Configuration Interaction --
    let ci_n_orbs = cli.ci.or(parsed.ci_active_orbitals);
    let is_meci = ci_n_orbs.is_some() || parsed.is_meci_requested;
    let is_uv_vis = cli.uv_vis || parsed.is_uv_vis_requested;

    let meci_result = if is_meci {
        let n_orbs = ci_n_orbs.unwrap_or(2);
        println!(
            " [MECI] Running Multi-Electron Configuration Interaction (C.I.={})...",
            n_orbs
        );

        // Determine active space: n_orbs MOs, n_elec = n_orbs electrons (canonical CAS)
        let active_space = CiActiveSpace::new(n_orbs, n_orbs);
        let options = MeciOptions {
            active_space,
            target_root: 1,
            spin_target: None,
            use_nddo,
        };

        // Compute active MO indices (mirrors internal logic of run_meci)
        let mut total_valence_elecs = -(charge as f64);
        for &z in &batch.atomic_numbers {
            if let Some(p) = model.get_element(z) {
                total_valence_elecs += p.core_charge;
            }
        }
        let n_occ = (total_valence_elecs.round() as usize) / 2;
        let n_occ_active = n_orbs.div_ceil(2);
        let start_mo = n_occ - n_occ_active;
        let active_mo_indices: Vec<usize> = (start_mo..start_mo + n_orbs).collect();

        // Allocate MECI workspace
        let max_microstates = 100; // upper bound for small active spaces
        let mut meci_ws = MeciWorkspace::allocate(n_orbs, max_microstates);

        let mut meci_res = run_meci(
            &batch,
            model.as_ref(),
            &ws.eigenvectors,
            &ws.eigenvalues,
            scf_final.electronic_energy_ev,
            scf_final.total_energy_ev,
            &options,
            &mut meci_ws,
        );

        // Compute transition dipoles and oscillator strengths
        compute_transition_dipoles_and_oscillator_strengths(
            &batch,
            model.as_ref(),
            &ws.eigenvectors,
            &active_mo_indices,
            &mut meci_res,
        );

        println!(
            " [MECI] Done: {} CI states, CI correction = {:.6} eV, HoF = {:.3} kcal/mol",
            meci_res.states.len(),
            meci_res.ci_energy_correction_ev,
            meci_res.heat_of_formation_kcal
        );
        Some((meci_res, active_mo_indices))
    } else {
        None
    };

    let elapsed = start_time.elapsed();
    let (hof_kcal, charges, pops, dipole, non_cov) = compute_wavefunction_properties(
        &batch,
        model.as_ref(),
        &ws,
        &scf_final,
        disp_model,
        use_h4,
        use_hh,
    );

    println!("-------------------------------------------------------------------------------");
    println!("                             FINAL SCF RESULTS                                 ");
    println!("-------------------------------------------------------------------------------");
    println!(
        " Final Heat of Formation : {:15.5} kcal/mol ({:12.5} kJ/mol)",
        hof_kcal,
        hof_kcal * 4.184
    );
    if non_cov.dispersion_kcal.abs() > 1e-6 {
        println!(
            " Dispersion Energy (D3)  : {:15.5} kcal/mol",
            non_cov.dispersion_kcal
        );
    }
    if non_cov.h4_kcal.abs() > 1e-6 {
        println!(
            " H4 Hydrogen Bond Energy : {:15.5} kcal/mol",
            non_cov.h4_kcal
        );
    }
    if non_cov.hh_repulsion_kcal.abs() > 1e-6 {
        println!(
            " H-H Repulsion Energy    : {:15.5} kcal/mol",
            non_cov.hh_repulsion_kcal
        );
    }
    println!(
        " Total SCF Energy        : {:15.6} eV",
        scf_final.total_energy_ev
    );
    println!(
        " Electronic Energy       : {:15.6} eV",
        scf_final.electronic_energy_ev
    );
    println!(
        " Nuclear Repulsion       : {:15.6} eV",
        scf_final.nuclear_repulsion_ev
    );
    if let Some(diel_ev) = scf_final.dielectric_energy_ev {
        println!(
            " Dielectric Solv Energy  : {:15.6} eV ({:12.5} kcal/mol)",
            diel_ev,
            diel_ev * 23.06054801
        );
    }
    if let Some(cp) = cosmo_params {
        let cav = CosmoCavity::construct(&batch, cp.rsolv);
        println!(
            " COSMO Cavity Area       : {:15.2} Square Angstroms",
            cav.total_area_angstrom2
        );
        println!(
            " COSMO Cavity Volume     : {:15.2} Cubic Angstroms",
            cav.total_volume_angstrom3
        );
    }
    println!(
        " HOMO Energy (IP)        : {:15.4} eV",
        scf_final.homo_energy_ev
    );
    println!(
        " LUMO Energy             : {:15.4} eV",
        scf_final.lumo_energy_ev
    );
    println!(
        " HOMO-LUMO Gap           : {:15.4} eV",
        scf_final.lumo_energy_ev - scf_final.homo_energy_ev
    );
    println!(" Total Dipole Moment     : {:15.4} Debye", dipole.total[3]);
    println!(
        "   Point-Charge Dipole   : {:15.4} Debye",
        dipole.point_charge[3]
    );
    println!(
        "   Hybridization Dipole  : {:15.4} Debye",
        dipole.hybridization[3]
    );
    println!(" SCF Iterations Total    : {}", total_scf_cycles);
    println!(
        " Total Wall-Clock Time   : {:.4} seconds",
        elapsed.as_secs_f64()
    );

    if let Some(ref h_res) = force_result {
        println!("-------------------------------------------------------------------------------");
        println!("                   NORMAL MODES & VIBRATIONAL FREQUENCIES                      ");
        println!("-------------------------------------------------------------------------------");
        println!("  MODE        FREQUENCY (CM^-1)      FORCE CONST (MDYNE/A)     REDUCED MASS");
        for (i, &nu) in h_res.vibrational_frequencies_cm1.iter().enumerate() {
            let mode_idx =
                h_res.all_frequencies_cm1.len() - h_res.vibrational_frequencies_cm1.len() + i;
            let mode = &h_res.normal_modes[mode_idx];
            println!(
                "   {:3}             {:10.2}                 {:8.4}              {:8.4} amu",
                i + 1,
                nu,
                mode.force_constant_mdyne_a,
                mode.reduced_mass_amu
            );
        }
        println!(
            " Zero-Point Vibrational Energy : {:12.3} kcal/mol",
            h_res.zpve_kcal_mol
        );
        println!();
        println!(
            " CALCULATED THERMODYNAMIC PROPERTIES (T = {:.2} K, P = {:.2} atm):",
            h_res.thermo.temperature_k, h_res.thermo.pressure_atm
        );
        println!(
            "   Enthalpy (Thermal)          : {:12.4} cal/mol",
            h_res.thermo.enthalpy_thermal_cal_mol
        );
        println!(
            "   Heat Capacity (Cp)          : {:12.4} cal/(mol K)",
            h_res.thermo.cp_total_cal_k_mol
        );
        println!(
            "   Standard Entropy (S°)       : {:12.4} cal/(mol K)",
            h_res.thermo.entropy_total_cal_k_mol
        );
        println!(
            "   Gibbs Free Energy Corr.     : {:12.4} kcal/mol",
            h_res.thermo.gibbs_correction_kcal_mol
        );
    }

    let is_bonds = cli.bonds || parsed.is_bonds_requested;
    let bond_result = if is_bonds {
        Some(compute_bond_orders(&batch, &ws.density))
    } else {
        None
    };

    if let Some(ref b_res) = bond_result {
        println!("-------------------------------------------------------------------------------");
        println!("                         (VALENCIES)   BOND ORDERS                             ");
        println!("-------------------------------------------------------------------------------");
        for i in 0..batch.natoms {
            let sym_i = atomic_number_to_symbol(batch.atomic_numbers[i]);
            let mut line = format!(
                "   {:3}  {:2}     ({:6.3})",
                i + 1,
                sym_i,
                b_res.valencies[i]
            );
            for (j, &zj) in batch.atomic_numbers[..batch.natoms].iter().enumerate() {
                if i != j {
                    let b_val = b_res.bond_orders.get(i, j);
                    if b_val > 0.01 {
                        let sym_j = atomic_number_to_symbol(zj);
                        line.push_str(&format!("     {:3}  {:2} {:5.3}", j + 1, sym_j, b_val));
                    }
                }
            }
            println!("{}", line);
        }
    }

    let total_core: i32 = batch
        .atomic_numbers
        .iter()
        .map(|&z| model.get_element(z).unwrap().core_charge as i32)
        .sum();
    let n_electrons: usize = (total_core - charge).max(0) as usize;
    let num_occupied = n_electrons / 2;

    let is_mullik = cli.mullik || parsed.is_mullik_requested;
    let mullik_result = if is_mullik {
        Some(compute_mulliken_population(
            &batch,
            model.as_ref(),
            &ws.eigenvectors,
            num_occupied,
        ))
    } else {
        None
    };

    if let Some(ref m_res) = mullik_result {
        println!("-------------------------------------------------------------------------------");
        println!("                        MULLIKEN POPULATION ANALYSIS                           ");
        println!("-------------------------------------------------------------------------------");
        println!("      NO.  ATOM   POPULATION      CHARGE");
        for i in 0..batch.natoms {
            let sym = atomic_number_to_symbol(batch.atomic_numbers[i]);
            println!(
                "    {:4}    {:2}     {:10.6}     {:10.6}",
                i + 1,
                sym,
                m_res.atomic_populations[i],
                m_res.net_charges[i]
            );
        }
    }

    let is_bcc = cli.bcc || parsed.is_bcc_requested;
    if is_bcc {
        let mullik_ref = if let Some(ref m_res) = mullik_result {
            m_res.clone()
        } else {
            compute_mulliken_population(&batch, model.as_ref(), &ws.eigenvectors, num_occupied)
        };

        if let Ok(bcc_res) = mopac_core::properties::am1_bcc::compute_am1_bcc_charges(
            &batch,
            &mullik_ref.net_charges,
        ) {
            println!(
                "-------------------------------------------------------------------------------"
            );
            println!(
                "                       AM1-BCC ATOMIC PARTIAL CHARGES                          "
            );
            println!(
                "-------------------------------------------------------------------------------"
            );
            println!("      NO.  ATOM   MULLIKEN CHARGE    BCC CORRECTION    AM1-BCC CHARGE");
            for i in 0..batch.natoms {
                let sym = atomic_number_to_symbol(batch.atomic_numbers[i]);
                println!(
                    "    {:4}    {:2}       {:10.6}        {:10.6}        {:10.6}",
                    i + 1,
                    sym,
                    bcc_res.initial_charges[i],
                    bcc_res.bond_charge_corrections[i],
                    bcc_res.bcc_charges[i]
                );
            }
            println!("    TOTAL MOLECULAR CHARGE: {:10.6}", bcc_res.total_charge);
        }
    }

    let is_static = cli.polar || parsed.is_static_requested;
    if is_static {
        println!("-------------------------------------------------------------------------------");
        println!(" ******************** FINITE-FIELD POLARIZABILITIES ********************");
        println!();
        println!("    THE F-F METHOD IS PERFORMED USING BOTH AN ENERGY");
        println!("    AND DIPOLE MOMENT EXPANSION.  THESE RESULTS ARE");
        println!("    LISTED BELOW AS \"H.o.F.\" AND \"Dipole\", RESPECTIVELY.");
        println!();

        let pol_opts = PolarizabilityOptions {
            use_nddo,
            ..Default::default()
        };
        let pol_res = compute_polarizability(&batch, model.as_ref(), &pol_opts);

        println!(" ****************************** POLARIZABILITY ********************");
        println!();
        println!(" Polarizability Tensor from Dipole Moment (atomic units):");
        println!("            X           Y           Z");
        for (i, ax) in ["X", "Y", "Z"].iter().enumerate() {
            println!(
                "   *={}:   {:10.4}  {:10.4}  {:10.4}",
                ax,
                pol_res.alpha_tensor[i][0],
                pol_res.alpha_tensor[i][1],
                pol_res.alpha_tensor[i][2]
            );
        }
        println!();
        println!(
            "  ISOTROPIC AVERAGE ALPHA = {:12.5} A.U. = {:12.5} ANG.**3",
            pol_res.alpha_isotropic_au, pol_res.alpha_isotropic_angstrom3
        );
        println!(
            "  ANISOTROPY              = {:12.5} A.U.",
            pol_res.alpha_anisotropy_au
        );
        println!(
            "  PRINCIPAL EIGENVALUES   = [{:9.4}, {:9.4}, {:9.4}] A.U.",
            pol_res.alpha_eigenvalues[0],
            pol_res.alpha_eigenvalues[1],
            pol_res.alpha_eigenvalues[2]
        );
        println!();
        println!(
            " First Hyperpolarizability Vector |beta| = {:10.4} a.u. = {:12.4e} esu",
            pol_res.beta_total_au, pol_res.beta_total_esu
        );
        println!(
            " Second Hyperpolarizability gamma_avg   = {:10.4} a.u. = {:12.4e} esu",
            pol_res.gamma_average_au, pol_res.gamma_average_esu
        );
        println!("-------------------------------------------------------------------------------");
    }

    if let Some((ref meci_res, _)) = meci_result {
        println!("-------------------------------------------------------------------------------");
        println!(
            "                    MULTI-ELECTRON CONFIGURATION INTERACTION                    "
        );
        println!("-------------------------------------------------------------------------------");
        println!(
            "  STATE     ENERGY (EV)      DELTA-E (EV)    SPIN      POLARIZATION X   Y   Z     DIPOLE (D)     OSC.STR."
        );
        for st in &meci_res.states {
            let pol_x = st.polarization_angstrom2[0].sqrt();
            let pol_y = st.polarization_angstrom2[1].sqrt();
            let pol_z = st.polarization_angstrom2[2].sqrt();
            println!(
                "   {:3}   {:12.6}     {:10.6}     {:8}    {:7.4} {:7.4} {:7.4}    {:10.4}     {:8.6}",
                st.root,
                st.energy_ev,
                st.excitation_energy_ev,
                st.spin.label,
                pol_x,
                pol_y,
                pol_z,
                st.dipole_strength_debye,
                st.oscillator_strength
            );
        }
        println!();
        println!(
            " CI Energy Correction    : {:15.6} eV",
            meci_res.ci_energy_correction_ev
        );
        println!(
            " CI Total Energy         : {:15.6} eV",
            meci_res.total_energy_ev
        );
        println!(
            " CI Heat of Formation    : {:15.5} kcal/mol",
            meci_res.heat_of_formation_kcal
        );
    }

    if is_uv_vis {
        if let Some((ref meci_res, _)) = meci_result {
            let spectrum = simulate_uv_vis_spectrum(&meci_res.states, 100.0, 800.0, 1.0, 20.0);
            println!(
                "-------------------------------------------------------------------------------"
            );
            println!(
                "                         UV-VIS ABSORPTION SPECTRUM                             "
            );
            println!(
                "-------------------------------------------------------------------------------"
            );
            println!(
                " Lambda_max = {:.1} nm,  Epsilon_max = {:.1} L/(mol*cm)",
                spectrum.lambda_max_nm, spectrum.epsilon_max
            );
            println!();
            println!("   WAVELENGTH (NM)     EPSILON (L/MOL/CM)");
            for (i, (&wl, &eps)) in spectrum
                .wavelengths_nm
                .iter()
                .zip(spectrum.extinction_coefficients.iter())
                .enumerate()
            {
                if eps > 1.0 || i % 50 == 0 {
                    println!("     {:7.1}             {:12.1}", wl, eps);
                }
            }
        } else {
            println!(" [UV-VIS] Warning: UV-VIS requires C.I. / MECI keyword. Skipped.");
        }
    }

    println!("===============================================================================");

    // Write .out file matching standard MOPAC format
    let mut out = File::create(&out_file)?;
    writeln!(
        out,
        " *******************************************************************************"
    )?;
    writeln!(
        out,
        " **                                                                           **"
    )?;
    writeln!(
        out,
        " **                              MOPAC_RS v{:<5}                              **",
        env!("CARGO_PKG_VERSION")
    )?;
    writeln!(
        out,
        " **                Canonical Semi-Empirical Quantum Chemistry Engine          **"
    )?;
    writeln!(
        out,
        " **                                                                           **"
    )?;
    writeln!(
        out,
        " *******************************************************************************"
    )?;
    writeln!(out)?;
    writeln!(out, " KEYWORDS: {}", parsed.keywords.join(" "))?;
    writeln!(out, " TITLE:    {}", parsed.title)?;
    writeln!(out, " COMMENT:  {}", parsed.comment)?;
    writeln!(out)?;
    writeln!(out, " CALCULATION PARAMETERS:")?;
    writeln!(out, "   Method:    {}", model.name())?;
    writeln!(
        out,
        "   NDDO:      {}",
        if use_nddo {
            "Enabled (Full 22 Multipoles)"
        } else {
            "Monopole Approximation"
        }
    )?;
    writeln!(
        out,
        "   Mode:      {}",
        if is_opt {
            "L-BFGS Geometry Optimization"
        } else {
            "1SCF"
        }
    )?;
    writeln!(
        out,
        "   Backend:   {}",
        if use_gpu && !use_nddo {
            "Universal GPU (Monopole)"
        } else {
            "CPU"
        }
    )?;
    writeln!(out)?;
    writeln!(
        out,
        " FINAL HEAT OF FORMATION = {:17.5} KCAL/MOL = {:14.5} KJ/MOL",
        hof_kcal,
        hof_kcal * 4.184
    )?;
    if non_cov.dispersion_kcal.abs() > 1e-6 {
        writeln!(
            out,
            " DISPERSION ENERGY       = {:17.5} KCAL/MOL",
            non_cov.dispersion_kcal
        )?;
    }
    if non_cov.h4_kcal.abs() > 1e-6 {
        writeln!(
            out,
            " H4 HYDROGEN BOND ENERGY = {:17.5} KCAL/MOL",
            non_cov.h4_kcal
        )?;
    }
    if non_cov.hh_repulsion_kcal.abs() > 1e-6 {
        writeln!(
            out,
            " H-H REPULSION ENERGY    = {:17.5} KCAL/MOL",
            non_cov.hh_repulsion_kcal
        )?;
    }
    writeln!(
        out,
        " TOTAL ENERGY            = {:17.6} EV",
        scf_final.total_energy_ev
    )?;
    writeln!(
        out,
        " ELECTRONIC ENERGY       = {:17.6} EV",
        scf_final.electronic_energy_ev
    )?;
    writeln!(
        out,
        " NUCLEAR REPULSION       = {:17.6} EV",
        scf_final.nuclear_repulsion_ev
    )?;
    if let Some(diel_ev) = scf_final.dielectric_energy_ev {
        writeln!(out, " DIELECTRIC ENERGY       = {:17.5} EV", diel_ev)?;
    }
    if let Some(cp) = cosmo_params {
        let cav = CosmoCavity::construct(&batch, cp.rsolv);
        writeln!(
            out,
            " COSMO AREA              = {:17.2} SQUARE ANGSTROMS",
            cav.total_area_angstrom2
        )?;
        writeln!(
            out,
            " COSMO VOLUME            = {:17.2} CUBIC ANGSTROMS",
            cav.total_volume_angstrom3
        )?;
    }
    writeln!(
        out,
        " IONIZATION POTENTIAL    = {:17.5} EV",
        -scf_final.homo_energy_ev
    )?;
    writeln!(
        out,
        " HOMO LUMO ENERGIES (EV) = {:12.4} {:12.4}",
        scf_final.homo_energy_ev, scf_final.lumo_energy_ev
    )?;
    writeln!(
        out,
        " DIPOLE MOMENT           = {:17.4} DEBYE",
        dipole.total[3]
    )?;
    writeln!(
        out,
        " WALL-CLOCK TIME         = {:17.4} SECONDS",
        elapsed.as_secs_f64()
    )?;
    writeln!(out)?;
    writeln!(out, " DIPOLE           X         Y         Z       TOTAL")?;
    writeln!(
        out,
        " POINT-CHG.   {:9.3} {:9.3} {:9.3} {:10.3}",
        dipole.point_charge[0],
        dipole.point_charge[1],
        dipole.point_charge[2],
        dipole.point_charge[3]
    )?;
    writeln!(
        out,
        " HYBRID       {:9.3} {:9.3} {:9.3} {:10.3}",
        dipole.hybridization[0],
        dipole.hybridization[1],
        dipole.hybridization[2],
        dipole.hybridization[3]
    )?;
    writeln!(
        out,
        " SUM          {:9.3} {:9.3} {:9.3} {:10.3}",
        dipole.total[0], dipole.total[1], dipole.total[2], dipole.total[3]
    )?;
    writeln!(out)?;
    writeln!(
        out,
        "              NET ATOMIC CHARGES AND DIPOLE CONTRIBUTIONS"
    )?;
    writeln!(
        out,
        "  ATOM NO.   TYPE          CHARGE      No. of ELECS.   s-Pop       p-Pop"
    )?;
    for i in 0..batch.natoms {
        let sym = atomic_number_to_symbol(batch.atomic_numbers[i]);
        writeln!(
            out,
            "   {:4}       {:2}         {:10.6}        {:8.4}     {:8.4}    {:8.4}",
            i + 1,
            sym,
            charges[i],
            pops[i][2],
            pops[i][0],
            pops[i][1]
        )?;
    }
    writeln!(out)?;
    writeln!(out, "                             CARTESIAN COORDINATES")?;
    for i in 0..batch.natoms {
        let sym = atomic_number_to_symbol(batch.atomic_numbers[i]);
        let (x, y, z) = (batch.x[i], batch.y[i], batch.z[i]);
        writeln!(
            out,
            "  {:4}    {:2}       {:16.9}  {:16.9}  {:16.9}",
            i + 1,
            sym,
            x,
            y,
            z
        )?;
    }
    writeln!(out)?;

    if let Some(ref b_res) = bond_result {
        writeln!(out, "            (VALENCIES)   BOND ORDERS")?;
        writeln!(out)?;
        for i in 0..batch.natoms {
            let sym_i = atomic_number_to_symbol(batch.atomic_numbers[i]);
            let mut line = format!(
                "   {:3}  {:2}     ({:6.3})",
                i + 1,
                sym_i,
                b_res.valencies[i]
            );
            for (j, &zj) in batch.atomic_numbers[..batch.natoms].iter().enumerate() {
                if i != j {
                    let b_val = b_res.bond_orders.get(i, j);
                    if b_val > 0.01 {
                        let sym_j = atomic_number_to_symbol(zj);
                        line.push_str(&format!("     {:3}  {:2} {:5.3}", j + 1, sym_j, b_val));
                    }
                }
            }
            writeln!(out, "{}", line)?;
        }
        writeln!(out)?;
    }

    if let Some(ref m_res) = mullik_result {
        writeln!(out, "           MULLIKEN POPULATION ANALYSIS")?;
        writeln!(out)?;
        writeln!(out, "        MULLIKEN POPULATIONS AND CHARGES")?;
        writeln!(out)?;
        writeln!(out, "      NO.  ATOM   POPULATION      CHARGE")?;
        for i in 0..batch.natoms {
            let sym = atomic_number_to_symbol(batch.atomic_numbers[i]);
            writeln!(
                out,
                "    {:4}    {:2}     {:10.6}     {:10.6}",
                i + 1,
                sym,
                m_res.atomic_populations[i],
                m_res.net_charges[i]
            )?;
        }
        writeln!(out)?;
    }

    if let Some(ref h_res) = force_result {
        writeln!(
            out,
            "           NORMAL COORDINATE ANALYSIS & VIBRATIONAL FREQUENCIES"
        )?;
        writeln!(
            out,
            "  ROOT NO.     FREQUENCY (CM^-1)      FORCE CONST (MDYNE/A)     REDUCED MASS"
        )?;
        for (i, &nu) in h_res.vibrational_frequencies_cm1.iter().enumerate() {
            let mode_idx =
                h_res.all_frequencies_cm1.len() - h_res.vibrational_frequencies_cm1.len() + i;
            let mode = &h_res.normal_modes[mode_idx];
            writeln!(
                out,
                "   {:3}             {:10.2}                 {:8.4}              {:8.4} amu",
                i + 1,
                nu,
                mode.force_constant_mdyne_a,
                mode.reduced_mass_amu
            )?;
        }
        writeln!(out)?;
        writeln!(
            out,
            " ZERO POINT VIBRATIONAL ENERGY = {:12.3} KCAL/MOL",
            h_res.zpve_kcal_mol
        )?;
        writeln!(out)?;
        writeln!(
            out,
            " CALCULATED THERMODYNAMIC PROPERTIES (T = {:.2} K, P = {:.2} ATM):",
            h_res.thermo.temperature_k, h_res.thermo.pressure_atm
        )?;
        writeln!(
            out,
            "   ENTHALPY (THERMAL)          = {:12.4} CAL/MOL",
            h_res.thermo.enthalpy_thermal_cal_mol
        )?;
        writeln!(
            out,
            "   HEAT CAPACITY (CP)          = {:12.4} CAL/(MOL K)",
            h_res.thermo.cp_total_cal_k_mol
        )?;
        writeln!(
            out,
            "   STANDARD ENTROPY (S°)       = {:12.4} CAL/(MOL K)",
            h_res.thermo.entropy_total_cal_k_mol
        )?;
        writeln!(
            out,
            "   GIBBS FREE ENERGY CORR.     = {:12.4} KCAL/MOL",
            h_res.thermo.gibbs_correction_kcal_mol
        )?;
        writeln!(out)?;
    }

    if let Some((ref meci_res, _)) = meci_result {
        writeln!(out, "           MULTI-ELECTRON CONFIGURATION INTERACTION")?;
        writeln!(out)?;
        writeln!(
            out,
            "  STATE     ENERGY (EV)      DELTA-E (EV)    SPIN      POL-X   POL-Y   POL-Z     DIPOLE (D)     OSC.STR."
        )?;
        for st in &meci_res.states {
            let pol_x = st.polarization_angstrom2[0].sqrt();
            let pol_y = st.polarization_angstrom2[1].sqrt();
            let pol_z = st.polarization_angstrom2[2].sqrt();
            writeln!(
                out,
                "   {:3}   {:12.6}     {:10.6}     {:8}    {:7.4} {:7.4} {:7.4}    {:10.4}     {:8.6}",
                st.root,
                st.energy_ev,
                st.excitation_energy_ev,
                st.spin.label,
                pol_x,
                pol_y,
                pol_z,
                st.dipole_strength_debye,
                st.oscillator_strength
            )?;
        }
        writeln!(out)?;
        writeln!(
            out,
            " CI ENERGY CORRECTION    = {:17.6} EV",
            meci_res.ci_energy_correction_ev
        )?;
        writeln!(
            out,
            " CI TOTAL ENERGY         = {:17.6} EV",
            meci_res.total_energy_ev
        )?;
        writeln!(
            out,
            " CI HEAT OF FORMATION    = {:17.5} KCAL/MOL",
            meci_res.heat_of_formation_kcal
        )?;
        writeln!(out)?;
    }

    if is_uv_vis && let Some((ref meci_res, _)) = meci_result {
        let spectrum = simulate_uv_vis_spectrum(&meci_res.states, 100.0, 800.0, 1.0, 20.0);
        writeln!(out, "           UV-VIS ABSORPTION SPECTRUM")?;
        writeln!(out)?;
        writeln!(
            out,
            " LAMBDA_MAX = {:.1} NM,  EPSILON_MAX = {:.1} L/(MOL*CM)",
            spectrum.lambda_max_nm, spectrum.epsilon_max
        )?;
        writeln!(out)?;
        writeln!(out, "   WAVELENGTH (NM)     EPSILON (L/MOL/CM)")?;
        for (i, (&wl, &eps)) in spectrum
            .wavelengths_nm
            .iter()
            .zip(spectrum.extinction_coefficients.iter())
            .enumerate()
        {
            if eps > 1.0 || i % 50 == 0 {
                writeln!(out, "     {:7.1}             {:12.1}", wl, eps)?;
            }
        }
        writeln!(out)?;
    }

    writeln!(out, " == MOPAC_RS DONE ==")?;

    // Write .arc file with optimized geometry
    let mut arc = File::create(&arc_file)?;
    writeln!(
        arc,
        "{} {}",
        model.name(),
        if is_opt { "OPT" } else { "1SCF" }
    )?;
    writeln!(arc, "{}", parsed.title)?;
    writeln!(arc, "Final Heat of Formation: {:12.5} kcal/mol", hof_kcal)?;
    for i in 0..batch.natoms {
        let sym = atomic_number_to_symbol(batch.atomic_numbers[i]);
        let (x, y, z) = (batch.x[i], batch.y[i], batch.z[i]);
        writeln!(arc, " {:2}   {:14.8} 1  {:14.8} 1  {:14.8} 1", sym, x, y, z)?;
    }

    println!(" Output files written to:");
    println!("   .out Report : {}", out_file.display());
    println!("   .arc Archive: {}", arc_file.display());
    println!(" Done.");

    Ok(())
}
