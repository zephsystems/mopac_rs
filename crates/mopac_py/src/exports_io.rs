//! Structure loading, volumetric cube generation, Mol*/SDF/XYZ/mmCIF/MVS exporters,
//! and Born-Oppenheimer MD Python bindings.
//!
//! Licensed under the Apache License, Version 2.0 (the "License").

use std::fs::{self, File};
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

use pyo3::exceptions::{PyTimeoutError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use mopac_core::export::{
    CubeGridConfig, DcdWriter, ExtendedXyzWriter,
    export_mmcif_with_charges as core_export_mmcif_with_charges,
    export_molstar_pdb as core_export_molstar_pdb, export_mvs_session as core_export_mvs_session,
    export_mvs_trajectory_scene_with_format, export_sdf_v2000,
    export_trajectory_xyz as core_export_trajectory_xyz,
    generate_density_cube as core_generate_density_cube,
    generate_molecular_orbital_cube as core_generate_molecular_orbital_cube,
};
use mopac_core::geometry::io::{LoadedStructure, load_structure_file, parse_pdb, parse_xyz};
use mopac_core::gradients::nuclear_gradients::GradientWorkspace;
use mopac_core::md::predictor::DensityExtrapolation;
use mopac_core::md::{DrcWorkspace, is_linear_geometry, run_bomd_with_control};
use mopac_core::parameters::ParameterModel;
use mopac_core::properties::bonds::compute_bond_orders;
use mopac_core::reactions::{DrcEnsemble, DrcOptions, InitialVelocities, SphericalWall};
use mopac_core::threading::{current_thread_count, run_with_thread_pool};
use mopac_core::types::{AlignedMatrix, IterationControl, MolecularBatch, ScfWorkspace};

use crate::common::{
    emit_user_warning, get_cached_gpu_cube_eval, get_model, parse_coords_matrix,
    resolve_dispersion_model, resolve_num_threads, validate_system_for_model,
};
use crate::results::{BomdFramePy, BomdPyResult, StructurePy};
use crate::solvers::{PropertyWavefunction, build_solvation_params, solve_property_wavefunction};

/// Convert a core [`LoadedStructure`] into a Python [`StructurePy`].
pub fn loaded_structure_to_py(s: LoadedStructure) -> StructurePy {
    let mut atomic_numbers = Vec::with_capacity(s.atoms.len());
    let mut symbols = Vec::with_capacity(s.atoms.len());
    let mut coordinates = Vec::with_capacity(s.atoms.len());
    let mut atom_names = Vec::with_capacity(s.atoms.len());
    let mut residue_names = Vec::with_capacity(s.atoms.len());
    let mut chain_ids = Vec::with_capacity(s.atoms.len());
    let mut residue_seqs = Vec::with_capacity(s.atoms.len());

    for a in s.atoms {
        atomic_numbers.push(a.atomic_number);
        symbols.push(a.symbol);
        coordinates.push(a.coords);
        atom_names.push(a.atom_name);
        residue_names.push(a.residue_name);
        chain_ids.push(a.chain_id);
        residue_seqs.push(a.residue_seq);
    }

    StructurePy {
        title: s.title,
        atomic_numbers,
        symbols,
        coordinates,
        source_pdb: s.source_pdb,
        atom_names,
        residue_names,
        chain_ids,
        residue_seqs,
    }
}

/// Load atomic numbers, coordinates, and residue metadata from a PDB / `.ent` file.
#[pyfunction]
#[pyo3(signature = (path))]
pub fn load_pdb(path: &str) -> PyResult<StructurePy> {
    let content = fs::read_to_string(path)
        .map_err(|e| PyValueError::new_err(format!("Failed to read PDB file '{}': {}", path, e)))?;
    let loaded = parse_pdb(&content).map_err(PyValueError::new_err)?;
    Ok(loaded_structure_to_py(loaded))
}

/// Load atomic numbers and coordinates from an `.xyz` or `.extxyz` file.
#[pyfunction]
#[pyo3(signature = (path))]
pub fn load_xyz(path: &str) -> PyResult<StructurePy> {
    let content = fs::read_to_string(path)
        .map_err(|e| PyValueError::new_err(format!("Failed to read XYZ file '{}': {}", path, e)))?;
    let loaded = parse_xyz(&content).map_err(PyValueError::new_err)?;
    Ok(loaded_structure_to_py(loaded))
}

/// Auto-detect and load a `.pdb`, `.ent`, `.xyz`, or `.extxyz` molecular structure file.
#[pyfunction]
#[pyo3(signature = (path))]
pub fn load_structure(path: &str) -> PyResult<StructurePy> {
    let loaded = load_structure_file(Path::new(path)).map_err(PyValueError::new_err)?;
    Ok(loaded_structure_to_py(loaded))
}

/// Parse an orbital selector string (`"HOMO"`, `"HOMO-1"`, `"LUMO"`, `"LUMO+1"`, or numeric index).
pub fn parse_orbital_label(label: &str, n_occ: usize, norbs: usize) -> Result<usize, String> {
    let trimmed = label.trim();
    if trimmed.is_empty() || norbs == 0 {
        return Err(format!("Invalid orbital specification '{}'", label));
    }
    let upper = trimmed.to_ascii_uppercase();
    if upper == "HOMO" {
        return n_occ
            .checked_sub(1)
            .filter(|&idx| idx < norbs)
            .ok_or_else(|| "System has no occupied orbitals for HOMO".to_string());
    }
    if upper == "LUMO" {
        return if n_occ < norbs {
            Ok(n_occ)
        } else {
            Err("System has no virtual orbitals for LUMO".to_string())
        };
    }
    if let Some(rest) = upper.strip_prefix("HOMO") {
        let homo = n_occ
            .checked_sub(1)
            .ok_or_else(|| "System has no occupied orbitals".to_string())?
            as isize;
        let offset: isize = rest
            .trim()
            .parse()
            .map_err(|_| format!("Invalid HOMO offset '{}'", label))?;
        let idx = homo + offset;
        if idx >= 0 && (idx as usize) < norbs {
            return Ok(idx as usize);
        }
        return Err(format!(
            "Orbital '{}' resolves to out-of-range index {} (norbs={})",
            label, idx, norbs
        ));
    }
    if let Some(rest) = upper.strip_prefix("LUMO") {
        let lumo = n_occ as isize;
        let offset: isize = rest
            .trim()
            .parse()
            .map_err(|_| format!("Invalid LUMO offset '{}'", label))?;
        let idx = lumo + offset;
        if idx >= 0 && (idx as usize) < norbs {
            return Ok(idx as usize);
        }
        return Err(format!(
            "Orbital '{}' resolves to out-of-range index {} (norbs={})",
            label, idx, norbs
        ));
    }
    let idx: usize = trimmed
        .parse()
        .map_err(|_| format!("Unrecognized orbital specification '{}'", label))?;
    if idx < norbs {
        Ok(idx)
    } else {
        Err(format!(
            "Orbital index {} out of bounds for {} molecular orbitals",
            idx, norbs
        ))
    }
}

/// Resolve either an integer orbital index or a Python string orbital label.
pub fn resolve_orbital_spec(
    spec: &Bound<'_, PyAny>,
    n_occ: usize,
    norbs: usize,
) -> PyResult<usize> {
    if let Ok(idx) = spec.extract::<isize>() {
        if idx < 0 || (idx as usize) >= norbs {
            return Err(PyValueError::new_err(format!(
                "Orbital index {} out of bounds (norbs={})",
                idx, norbs
            )));
        }
        return Ok(idx as usize);
    }
    let s = spec.extract::<String>().map_err(|_| {
        PyValueError::new_err(
            "Orbital specifier must be an integer index or label ('HOMO', 'LUMO', 'HOMO-1', ...)",
        )
    })?;
    parse_orbital_label(&s, n_occ, norbs).map_err(PyValueError::new_err)
}

/// Render a Gaussian `.cube` string for total electron density (GPU if requested & available, else CPU).
#[allow(clippy::too_many_arguments)]
pub fn render_density_cube_str(
    batch: &MolecularBatch,
    model: &dyn ParameterModel,
    density: &AlignedMatrix<f64>,
    padding: f64,
    resolution: f64,
    use_gpu: bool,
    n_threads: Option<usize>,
) -> (String, Option<String>) {
    let cfg = CubeGridConfig {
        padding_angstrom: padding,
        resolution_angstrom: resolution,
        n_threads,
    };
    let mut fallback_warning = None;
    if use_gpu {
        if let Some(gpu_arc) = get_cached_gpu_cube_eval()
            && let Ok(gpu_eval) = gpu_arc.lock()
        {
            match gpu_eval.generate_density_cube(batch, model, density, &cfg) {
                Ok(cube) => return (cube, None),
                Err(e) => {
                    fallback_warning = Some(format!(
                        "GPU density cube evaluation failed ({}); falling back to CPU cube renderer.",
                        e
                    ));
                }
            }
        } else {
            fallback_warning = Some(
                "No compatible CUDA or Vulkan GPU device found for density cube; falling back to CPU cube renderer."
                    .to_string(),
            );
        }
    }
    let cube = core_generate_density_cube(batch, model, density, &cfg);
    (cube, fallback_warning)
}

/// Render a Gaussian `.cube` string for a single molecular orbital (GPU if requested & available, else CPU).
#[allow(clippy::too_many_arguments)]
pub fn render_orbital_cube_str(
    batch: &MolecularBatch,
    model: &dyn ParameterModel,
    eigenvectors: &AlignedMatrix<f64>,
    eigenvalues: &[f64],
    orbital_idx: usize,
    padding: f64,
    resolution: f64,
    use_gpu: bool,
    n_threads: Option<usize>,
) -> Result<(String, Option<String>), String> {
    if orbital_idx >= batch.norbs {
        return Err(format!(
            "Orbital index {} out of range (norbs={})",
            orbital_idx, batch.norbs
        ));
    }
    let mut mo_coeffs = Vec::with_capacity(batch.norbs);
    for mu in 0..batch.norbs {
        mo_coeffs.push(eigenvectors.get(mu, orbital_idx));
    }
    let orbital_energy_ev = eigenvalues.get(orbital_idx).copied().unwrap_or(0.0);
    let cfg = CubeGridConfig {
        padding_angstrom: padding,
        resolution_angstrom: resolution,
        n_threads,
    };

    let mut fallback_warning = None;
    if use_gpu {
        if let Some(gpu_arc) = get_cached_gpu_cube_eval()
            && let Ok(gpu_eval) = gpu_arc.lock()
        {
            match gpu_eval.generate_molecular_orbital_cube(
                batch,
                model,
                &mo_coeffs,
                orbital_idx,
                orbital_energy_ev,
                &cfg,
            ) {
                Ok(cube) => return Ok((cube, None)),
                Err(e) => {
                    fallback_warning = Some(format!(
                        "GPU orbital cube evaluation failed ({}); falling back to CPU cube renderer.",
                        e
                    ));
                }
            }
        } else {
            fallback_warning = Some(
                "No compatible CUDA or Vulkan GPU device found for orbital cube; falling back to CPU cube renderer."
                    .to_string(),
            );
        }
    }

    let cube = core_generate_molecular_orbital_cube(
        batch,
        model,
        &mo_coeffs,
        orbital_idx,
        orbital_energy_ev,
        &cfg,
    );
    Ok((cube, fallback_warning))
}

/// Write string content to disk, creating parent directories when non-empty.
pub fn write_text_file(path: &str, content: &str) -> Result<(), String> {
    let p = Path::new(path);
    if let Some(parent) = p.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create directory '{}': {}", parent.display(), e))?;
    }
    fs::write(p, content).map_err(|e| format!("Failed to write file '{}': {}", path, e))
}

/// Export molecular geometry (with optional quantum Mayer bond orders) as an MDL SDF V2000 record string.
#[pyfunction]
#[pyo3(signature = (
    atomic_numbers,
    coordinates,
    title = "MOPAC_RS Structure",
    properties = None,
    use_mayer_bonds = false,
    method = "PM7",
    charge = 0,
    cosmo_eps = None,
    n_threads = None
))]
#[allow(clippy::too_many_arguments)]
pub fn export_sdf(
    py: Python<'_>,
    atomic_numbers: Vec<u8>,
    coordinates: Vec<Vec<f64>>,
    title: Option<&str>,
    properties: Option<Vec<(String, String)>>,
    use_mayer_bonds: Option<bool>,
    method: Option<&str>,
    charge: Option<i32>,
    cosmo_eps: Option<f64>,
    n_threads: Option<usize>,
) -> PyResult<String> {
    let coords_3d = parse_coords_matrix(&coordinates)?;
    let title_str = title.unwrap_or("MOPAC_RS Structure");
    let props_owned = properties.unwrap_or_default();
    let prop_refs: Vec<(&str, &str)> = props_owned
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();

    if use_mayer_bonds.unwrap_or(false) {
        let m_str = method.unwrap_or("PM7");
        let model = get_model(m_str)?;
        validate_system_for_model(&atomic_numbers, &coords_3d, model.as_ref(), m_str)?;
        let chg = charge.unwrap_or(0);
        let (cosmo, _) = build_solvation_params(cosmo_eps, false, false, 78.4);
        let eff_threads = resolve_num_threads(n_threads);

        let sdf_str = py
            .allow_threads(|| -> Result<String, String> {
                run_with_thread_pool(eff_threads, || {
                    let batch = MolecularBatch::new_for_model(
                        atomic_numbers.clone(),
                        &coords_3d,
                        model.as_ref(),
                    );
                    let wf = solve_property_wavefunction(
                        &batch,
                        model.as_ref(),
                        true,
                        cosmo,
                        chg,
                        60,
                        false,
                    );
                    if !wf.has_valid_density() {
                        return Err(
                            "SCF failed to converge for Mayer bond-order SDF export".to_string()
                        );
                    }
                    let bo = compute_bond_orders(&batch, wf.density());
                    Ok(export_sdf_v2000(
                        &atomic_numbers,
                        &coords_3d,
                        title_str,
                        &prop_refs,
                        Some(&bo.bond_orders),
                    ))
                })
            })
            .map_err(PyValueError::new_err)?;
        Ok(sdf_str)
    } else {
        Ok(export_sdf_v2000(
            &atomic_numbers,
            &coords_3d,
            title_str,
            &prop_refs,
            None,
        ))
    }
}

/// Export multi-frame Cartesian coordinates as a multi-model `.xyz` trajectory string.
#[pyfunction]
#[pyo3(signature = (atomic_numbers, frames, frame_comments = None))]
pub fn export_trajectory_xyz(
    atomic_numbers: Vec<u8>,
    frames: Vec<Vec<[f64; 3]>>,
    frame_comments: Option<Vec<String>>,
) -> PyResult<String> {
    for (idx, frame) in frames.iter().enumerate() {
        if frame.len() != atomic_numbers.len() {
            return Err(PyValueError::new_err(format!(
                "Trajectory frame {} has {} atoms, expected {}",
                idx,
                frame.len(),
                atomic_numbers.len()
            )));
        }
    }
    let comments = frame_comments.unwrap_or_default();
    Ok(core_export_trajectory_xyz(
        &atomic_numbers,
        &frames,
        &comments,
    ))
}

/// Export structure as a Mol*-optimized PDB string with affine B-factor partial charge mapping.
#[pyfunction]
#[pyo3(signature = (atomic_numbers, coordinates, charges, max_charge = None))]
pub fn export_molstar_pdb(
    atomic_numbers: Vec<u8>,
    coordinates: Vec<[f64; 3]>,
    charges: Vec<f64>,
    max_charge: Option<f64>,
) -> PyResult<String> {
    core_export_molstar_pdb(&atomic_numbers, &coordinates, &charges, max_charge)
        .map_err(PyValueError::new_err)
}

/// Export structure as a canonical PDBx/mmCIF string including native `_atom_site.partial_charge`.
#[pyfunction]
#[pyo3(signature = (atomic_numbers, coordinates, charges, molecule_name = None))]
pub fn export_mmcif_with_charges(
    atomic_numbers: Vec<u8>,
    coordinates: Vec<[f64; 3]>,
    charges: Vec<f64>,
    molecule_name: Option<&str>,
) -> PyResult<String> {
    core_export_mmcif_with_charges(&atomic_numbers, &coordinates, &charges, molecule_name)
        .map_err(PyValueError::new_err)
}

/// Generate a MolViewSpec (MVS v1.0) JSON scene referencing a static PDB or mmCIF file.
#[pyfunction]
#[pyo3(signature = (structure_filename, format = "pdb", surface_opacity = 0.45))]
pub fn export_mvs_session(
    structure_filename: &str,
    format: Option<&str>,
    surface_opacity: Option<f64>,
) -> PyResult<String> {
    core_export_mvs_session(
        structure_filename,
        format.unwrap_or("pdb"),
        surface_opacity.unwrap_or(0.45),
    )
    .map_err(PyValueError::new_err)
}

/// Generate a MolViewSpec (MVS v1.8) declarative JSON scene binding topology and trajectory files.
#[pyfunction]
#[pyo3(signature = (
    topology_filename,
    trajectory_filename,
    topology_format = "pdb",
    trajectory_format = "dcd",
    active_site_residues = None,
    backbone_opacity = 0.20
))]
pub fn export_mvs_trajectory_scene(
    topology_filename: &str,
    trajectory_filename: &str,
    topology_format: Option<&str>,
    trajectory_format: Option<&str>,
    active_site_residues: Option<Vec<(String, i32)>>,
    backbone_opacity: Option<f64>,
) -> PyResult<String> {
    let owned = active_site_residues.unwrap_or_default();
    let refs: Vec<(&str, i32)> = owned.iter().map(|(c, r)| (c.as_str(), *r)).collect();
    export_mvs_trajectory_scene_with_format(
        topology_filename,
        topology_format.unwrap_or("pdb"),
        trajectory_filename,
        trajectory_format.unwrap_or("dcd"),
        &refs,
        backbone_opacity.unwrap_or(0.20),
    )
    .map_err(PyValueError::new_err)
}

/// Evaluate and return (optionally writing to disk) a Gaussian `.cube` file for a Molecular Orbital (`HOMO`, `LUMO`, index).
#[pyfunction]
#[pyo3(signature = (
    atomic_numbers,
    coordinates,
    orbital = None,
    method = "PM6",
    padding_angstrom = 3.5,
    resolution_angstrom = 0.25,
    output_path = None,
    use_nddo = true,
    cosmo_eps = None,
    charge = 0,
    use_gpu = false,
    n_threads = None,
    padding = None,
    resolution = None
))]
#[allow(clippy::too_many_arguments)]
pub fn generate_orbital_cube(
    py: Python<'_>,
    atomic_numbers: Vec<u8>,
    coordinates: Vec<[f64; 3]>,
    orbital: Option<PyObject>,
    method: Option<&str>,
    padding_angstrom: Option<f64>,
    resolution_angstrom: Option<f64>,
    output_path: Option<&str>,
    use_nddo: Option<bool>,
    cosmo_eps: Option<f64>,
    charge: Option<i32>,
    use_gpu: Option<bool>,
    n_threads: Option<usize>,
    padding: Option<f64>,
    resolution: Option<f64>,
) -> PyResult<String> {
    let m_str = method.unwrap_or("PM6");
    let model = get_model(m_str)?;
    let total_valence =
        validate_system_for_model(&atomic_numbers, &coordinates, model.as_ref(), m_str)?;

    let chg = charge.unwrap_or(0);
    let nddo = use_nddo.unwrap_or(true);
    let res_ang = resolution.or(resolution_angstrom).unwrap_or(0.25);
    let pad_ang = padding.or(padding_angstrom).unwrap_or(3.5);
    let want_gpu = use_gpu.unwrap_or(false);
    let eff_threads = resolve_num_threads(n_threads);
    let (cosmo, _) = build_solvation_params(cosmo_eps, false, false, 78.4);

    let net_elec = (total_valence - chg as f64).round().max(0.0) as usize;
    let n_occ = net_elec.div_ceil(2);
    let batch = MolecularBatch::new_for_model(atomic_numbers, &coordinates, model.as_ref());

    let orb_idx = match orbital {
        Some(spec) => resolve_orbital_spec(spec.bind(py), n_occ, batch.norbs)?,
        None => parse_orbital_label("HOMO", n_occ, batch.norbs).map_err(PyValueError::new_err)?,
    };

    let (cube_str, fallback_warn) = py
        .allow_threads(|| -> Result<(String, Option<String>), String> {
            run_with_thread_pool(eff_threads, || {
                let wf = solve_property_wavefunction(
                    &batch,
                    model.as_ref(),
                    nddo,
                    cosmo,
                    chg,
                    60,
                    false,
                );
                if !wf.has_valid_density() {
                    return Err("SCF failed to converge for molecular orbital cube".to_string());
                }
                render_orbital_cube_str(
                    &batch,
                    model.as_ref(),
                    wf.eigenvectors(),
                    wf.eigenvalues(),
                    orb_idx,
                    pad_ang,
                    res_ang,
                    want_gpu,
                    eff_threads,
                )
            })
        })
        .map_err(PyValueError::new_err)?;

    if let Some(warn_msg) = fallback_warn {
        emit_user_warning(py, &warn_msg);
    }

    if let Some(path) = output_path {
        write_text_file(path, &cube_str).map_err(PyValueError::new_err)?;
    }
    Ok(cube_str)
}

/// Evaluate and return (optionally writing to disk) a Gaussian `.cube` file for total SCF valence electron density.
#[pyfunction]
#[pyo3(signature = (
    atomic_numbers,
    coordinates,
    method = "PM6",
    padding_angstrom = 3.5,
    resolution_angstrom = 0.25,
    output_path = None,
    use_nddo = true,
    cosmo_eps = None,
    charge = 0,
    use_gpu = false,
    n_threads = None,
    padding = None,
    resolution = None
))]
#[allow(clippy::too_many_arguments)]
pub fn generate_density_cube(
    py: Python<'_>,
    atomic_numbers: Vec<u8>,
    coordinates: Vec<[f64; 3]>,
    method: Option<&str>,
    padding_angstrom: Option<f64>,
    resolution_angstrom: Option<f64>,
    output_path: Option<&str>,
    use_nddo: Option<bool>,
    cosmo_eps: Option<f64>,
    charge: Option<i32>,
    use_gpu: Option<bool>,
    n_threads: Option<usize>,
    padding: Option<f64>,
    resolution: Option<f64>,
) -> PyResult<String> {
    let m_str = method.unwrap_or("PM6");
    let model = get_model(m_str)?;
    validate_system_for_model(&atomic_numbers, &coordinates, model.as_ref(), m_str)?;

    let chg = charge.unwrap_or(0);
    let nddo = use_nddo.unwrap_or(true);
    let res_ang = resolution.or(resolution_angstrom).unwrap_or(0.25);
    let pad_ang = padding.or(padding_angstrom).unwrap_or(3.5);
    let want_gpu = use_gpu.unwrap_or(false);
    let eff_threads = resolve_num_threads(n_threads);
    let (cosmo, _) = build_solvation_params(cosmo_eps, false, false, 78.4);

    let batch = MolecularBatch::new_for_model(atomic_numbers, &coordinates, model.as_ref());

    let (cube_str, fallback_warn) = py
        .allow_threads(|| -> Result<(String, Option<String>), String> {
            run_with_thread_pool(eff_threads, || {
                let wf = solve_property_wavefunction(
                    &batch,
                    model.as_ref(),
                    nddo,
                    cosmo,
                    chg,
                    60,
                    false,
                );
                if !wf.has_valid_density() {
                    return Err("SCF failed to converge for electron density cube".to_string());
                }
                Ok(render_density_cube_str(
                    &batch,
                    model.as_ref(),
                    wf.density(),
                    pad_ang,
                    res_ang,
                    want_gpu,
                    eff_threads,
                ))
            })
        })
        .map_err(PyValueError::new_err)?;

    if let Some(warn_msg) = fallback_warn {
        emit_user_warning(py, &warn_msg);
    }

    if let Some(path) = output_path {
        write_text_file(path, &cube_str).map_err(PyValueError::new_err)?;
    }
    Ok(cube_str)
}

/// Shared bundle writer/renderer for both standalone `generate_cubes_bundle` and `QuantumSession`.
#[allow(clippy::too_many_arguments)]
pub fn write_cubes_bundle_files<'py>(
    py: Python<'py>,
    batch: &MolecularBatch,
    model: &dyn ParameterModel,
    density: &AlignedMatrix<f64>,
    eigenvectors: &AlignedMatrix<f64>,
    eigenvalues: &[f64],
    n_occ: usize,
    output_dir: Option<&str>,
    resolution: f64,
    padding: f64,
    orbitals: Option<Vec<String>>,
    include_density: bool,
    use_gpu: bool,
    n_threads: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let orb_labels = orbitals.unwrap_or_else(|| vec!["HOMO".to_string(), "LUMO".to_string()]);
    let mut orb_indices = Vec::with_capacity(orb_labels.len());
    for lbl in &orb_labels {
        let idx = parse_orbital_label(lbl, n_occ, batch.norbs).map_err(PyValueError::new_err)?;
        orb_indices.push((lbl.clone(), idx));
    }

    struct CubeBundleRender {
        density: Option<String>,
        orbitals: Vec<(String, String)>,
        warning: Option<String>,
    }

    let bundle = py
        .allow_threads(|| -> Result<CubeBundleRender, String> {
            run_with_thread_pool(n_threads, || {
                let mut first_warn = None;
                let dens = if include_density {
                    let (d, w_d) = render_density_cube_str(
                        batch, model, density, padding, resolution, use_gpu, n_threads,
                    );
                    if w_d.is_some() {
                        first_warn = w_d;
                    }
                    Some(d)
                } else {
                    None
                };
                let mut outs = Vec::with_capacity(orb_indices.len());
                for (lbl, idx) in &orb_indices {
                    let (cube, w_o) = render_orbital_cube_str(
                        batch,
                        model,
                        eigenvectors,
                        eigenvalues,
                        *idx,
                        padding,
                        resolution,
                        use_gpu && first_warn.is_none(),
                        n_threads,
                    )?;
                    if first_warn.is_none() {
                        first_warn = w_o;
                    }
                    outs.push((lbl.clone(), cube));
                }
                Ok(CubeBundleRender {
                    density: dens,
                    orbitals: outs,
                    warning: first_warn,
                })
            })
        })
        .map_err(PyValueError::new_err)?;

    if let Some(msg) = bundle.warning {
        emit_user_warning(py, &msg);
    }

    let result_dict = PyDict::new_bound(py);
    if let Some(out_dir_str) = output_dir {
        let out_dir = Path::new(out_dir_str);
        fs::create_dir_all(out_dir).map_err(|e| {
            PyValueError::new_err(format!(
                "Failed to create output dir '{}': {}",
                out_dir_str, e
            ))
        })?;
        if let Some(ref dens_str) = bundle.density {
            let dens_path = out_dir.join("density.cube");
            write_text_file(&dens_path.to_string_lossy(), dens_str)
                .map_err(PyValueError::new_err)?;
        }
        for (lbl, cube_str) in &bundle.orbitals {
            let safe_lbl: String = lbl
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '+' {
                        c
                    } else {
                        '_'
                    }
                })
                .collect();
            let file_path = out_dir.join(format!("{}.cube", safe_lbl));
            write_text_file(&file_path.to_string_lossy(), cube_str)
                .map_err(PyValueError::new_err)?;
        }
    }

    if let Some(dens_str) = bundle.density {
        result_dict.set_item("density", dens_str)?;
    }
    for (lbl, cube_str) in bundle.orbitals {
        result_dict.set_item(lbl, cube_str)?;
    }

    Ok(result_dict)
}

/// Generate a complete bundle of Gaussian `.cube` files (density + HOMO/LUMO orbitals) from a single SCF.
#[pyfunction]
#[pyo3(signature = (
    atomic_numbers,
    coordinates,
    method = "PM6",
    orbitals = None,
    include_density = true,
    padding_angstrom = 3.5,
    resolution_angstrom = 0.25,
    use_nddo = true,
    cosmo_eps = None,
    charge = 0,
    use_gpu = false,
    output_dir = None,
    resolution = None,
    padding = None,
    n_threads = None
))]
#[allow(clippy::too_many_arguments)]
pub fn generate_cubes_bundle<'py>(
    py: Python<'py>,
    atomic_numbers: Vec<u8>,
    coordinates: Vec<[f64; 3]>,
    method: Option<&str>,
    orbitals: Option<Vec<String>>,
    include_density: Option<bool>,
    padding_angstrom: Option<f64>,
    resolution_angstrom: Option<f64>,
    use_nddo: Option<bool>,
    cosmo_eps: Option<f64>,
    charge: Option<i32>,
    use_gpu: Option<bool>,
    output_dir: Option<&str>,
    resolution: Option<f64>,
    padding: Option<f64>,
    n_threads: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let m_str = method.unwrap_or("PM6");
    let model = get_model(m_str)?;
    let total_valence =
        validate_system_for_model(&atomic_numbers, &coordinates, model.as_ref(), m_str)?;

    let chg = charge.unwrap_or(0);
    let nddo = use_nddo.unwrap_or(true);
    let eff_threads = resolve_num_threads(n_threads);
    let (cosmo, _) = build_solvation_params(cosmo_eps, false, false, 78.4);

    let net_elec = (total_valence - chg as f64).round().max(0.0) as usize;
    let n_occ = net_elec.div_ceil(2);
    let batch = MolecularBatch::new_for_model(atomic_numbers, &coordinates, model.as_ref());

    let wf = py
        .allow_threads(|| -> Result<PropertyWavefunction, String> {
            run_with_thread_pool(eff_threads, || {
                let w = solve_property_wavefunction(
                    &batch,
                    model.as_ref(),
                    nddo,
                    cosmo,
                    chg,
                    60,
                    false,
                );
                if !w.has_valid_density() {
                    return Err("SCF failed to converge for cubes bundle generation".to_string());
                }
                Ok(w)
            })
        })
        .map_err(PyValueError::new_err)?;

    write_cubes_bundle_files(
        py,
        &batch,
        model.as_ref(),
        wf.density(),
        wf.eigenvectors(),
        wf.eigenvalues(),
        n_occ,
        output_dir,
        resolution.or(resolution_angstrom).unwrap_or(0.25),
        padding.or(padding_angstrom).unwrap_or(3.5),
        orbitals,
        include_density.unwrap_or(true),
        use_gpu.unwrap_or(false),
        eff_threads,
    )
}

/// Run Born-Oppenheimer Molecular Dynamics (BOMD) with XL-BOMD density extrapolation and streaming export.
#[pyfunction]
#[pyo3(signature = (
    atomic_numbers = None,
    coordinates = None,
    input_path = None,
    method = "PM6",
    dt_fs = 0.5,
    total_steps = None,
    steps = None,
    ensemble = "nvt_csvr",
    temperature_k = 300.0,
    tau_fs = 50.0,
    seed = 42,
    init_velocities = "mb",
    recording_interval = None,
    record_every = None,
    density_extrapolation = None,
    extrapolation = None,
    use_nddo = true,
    cosmo_eps = None,
    alpb = false,
    gb = false,
    solvent_eps = 78.4,
    dispersion = None,
    h_bonds = false,
    wall_radius_angstrom = None,
    wall_center = None,
    wall_force_constant = 1.0,
    record_mulliken_charges = true,
    dcd_path = None,
    extxyz_path = None,
    pdb_path = None,
    mvs_path = None,
    active_site_residues = None,
    focus_residues = None,
    backbone_opacity = 0.20,
    flush_interval = 10,
    sp2_crossover_orbs = None,
    sp2_block_tol = None,
    verbose = false,
    timeout_s = None,
    n_threads = None,
    charge = 0
))]
#[allow(clippy::too_many_arguments)]
pub fn bomd(
    py: Python<'_>,
    atomic_numbers: Option<Vec<u8>>,
    coordinates: Option<Vec<[f64; 3]>>,
    input_path: Option<&str>,
    method: Option<&str>,
    dt_fs: Option<f64>,
    total_steps: Option<usize>,
    steps: Option<usize>,
    ensemble: Option<&str>,
    temperature_k: Option<f64>,
    tau_fs: Option<f64>,
    seed: Option<u64>,
    init_velocities: Option<&str>,
    recording_interval: Option<usize>,
    record_every: Option<usize>,
    density_extrapolation: Option<&str>,
    extrapolation: Option<&str>,
    use_nddo: Option<bool>,
    cosmo_eps: Option<f64>,
    alpb: Option<bool>,
    gb: Option<bool>,
    solvent_eps: Option<f64>,
    dispersion: Option<&str>,
    h_bonds: Option<bool>,
    wall_radius_angstrom: Option<f64>,
    wall_center: Option<[f64; 3]>,
    wall_force_constant: Option<f64>,
    record_mulliken_charges: Option<bool>,
    dcd_path: Option<&str>,
    extxyz_path: Option<&str>,
    pdb_path: Option<&str>,
    mvs_path: Option<&str>,
    active_site_residues: Option<Vec<(String, i32)>>,
    focus_residues: Option<Vec<(String, i32)>>,
    backbone_opacity: Option<f64>,
    flush_interval: Option<usize>,
    sp2_crossover_orbs: Option<usize>,
    sp2_block_tol: Option<f64>,
    verbose: Option<bool>,
    timeout_s: Option<f64>,
    n_threads: Option<usize>,
    charge: Option<i32>,
) -> PyResult<BomdPyResult> {
    let loaded_struct = if let Some(path) = input_path {
        Some(load_structure_file(Path::new(path)).map_err(PyValueError::new_err)?)
    } else {
        None
    };

    let (atomic_numbers, coordinates, loaded_source_pdb) =
        match (atomic_numbers, coordinates, loaded_struct) {
            (Some(z), Some(c), s) => (z, c, s.and_then(|x| x.source_pdb)),
            (_, _, Some(s)) => (s.atomic_numbers(), s.coordinates(), s.source_pdb),
            _ => {
                return Err(PyValueError::new_err(
                    "bomd requires either (atomic_numbers, coordinates) or input_path",
                ));
            }
        };

    let m_str = method.unwrap_or("PM6");
    let model = get_model(m_str)?;
    validate_system_for_model(&atomic_numbers, &coordinates, model.as_ref(), m_str)?;

    let (disp_model, auto_d3h4) = resolve_dispersion_model(m_str, dispersion, true)?;
    let eff_h_bonds = h_bonds.unwrap_or(false) || auto_d3h4;
    let (cosmo, gbsa) = build_solvation_params(
        cosmo_eps,
        alpb.unwrap_or(false),
        gb.unwrap_or(false),
        solvent_eps.unwrap_or(78.4),
    );

    let temp_k = temperature_k.unwrap_or(300.0);
    let tau = tau_fs.unwrap_or(50.0);
    let rng_seed = seed.unwrap_or(42);
    let dt = dt_fs.unwrap_or(0.5);
    let eff_steps = steps.or(total_steps).unwrap_or(100);
    let rec_int = record_every.or(recording_interval).unwrap_or(1).max(1);
    let fl_int = flush_interval.unwrap_or(10).max(1);

    let ens_key = ensemble
        .unwrap_or("nvt_csvr")
        .to_ascii_lowercase()
        .replace('-', "_");
    let ens = match ens_key.as_str() {
        "nve" => DrcEnsemble::Nve,
        "nvt" | "berendsen" => DrcEnsemble::Nvt,
        "nvt_csvr" | "csvr" | "bussi" => DrcEnsemble::NvtCsvr {
            tau_fs: tau,
            seed: rng_seed,
        },
        other => {
            return Err(PyValueError::new_err(format!(
                "Unknown BOMD ensemble '{}' (supported: 'nve', 'nvt', 'nvt_csvr')",
                other
            )));
        }
    };

    let init_vel = match init_velocities
        .unwrap_or("mb")
        .to_ascii_lowercase()
        .as_str()
    {
        "zero" | "rest" => InitialVelocities::Zero,
        _ => InitialVelocities::MaxwellBoltzmann {
            temperature_k: temp_k,
            seed: Some(rng_seed),
        },
    };

    let extrap_raw = extrapolation
        .or(density_extrapolation)
        .unwrap_or("xl5")
        .to_ascii_lowercase()
        .replace('-', "_");
    let extrap = if let Some(rest) = extrap_raw.strip_prefix("subspace:") {
        let order: usize = rest.parse().map_err(|_| {
            PyValueError::new_err(format!("Invalid subspace order in '{}'", extrap_raw))
        })?;
        DensityExtrapolation::Subspace { order }
    } else {
        match extrap_raw.as_str() {
            "none" | "cold" => DensityExtrapolation::None,
            "warm" | "warmstart" | "warm_start" => DensityExtrapolation::WarmStart,
            "xl3" | "niklasson3" | "k3" | "xlbomd_k3" => DensityExtrapolation::XlBomdK3,
            "xl5" | "niklasson5" | "k5" | "xlbomd_k5" => DensityExtrapolation::XlBomdK5,
            "subspace" | "aspc" => DensityExtrapolation::Subspace { order: 4 },
            other => {
                return Err(PyValueError::new_err(format!(
                    "Unknown density_extrapolation '{}' (supported: 'none', 'warm', 'xl3', 'xl5', 'subspace[:N]')",
                    other
                )));
            }
        }
    };

    let mut batch =
        MolecularBatch::new_for_model(atomic_numbers.clone(), &coordinates, model.as_ref());
    let natoms = batch.natoms;
    let mut scf_ws = ScfWorkspace::allocate(batch.norbs);
    let mut grad_ws = GradientWorkspace::allocate(batch.norbs);
    let mut drc_ws = DrcWorkspace::allocate(&batch);

    let sph_wall = wall_radius_angstrom.map(|r| {
        let center = wall_center.unwrap_or_else(|| {
            let mut c = [0.0f64; 3];
            if natoms > 0 {
                for coord in &coordinates {
                    c[0] += coord[0];
                    c[1] += coord[1];
                    c[2] += coord[2];
                }
                c[0] /= natoms as f64;
                c[1] /= natoms as f64;
                c[2] /= natoms as f64;
            }
            c
        });
        SphericalWall {
            center,
            radius_angstrom: r,
            force_constant_ev_per_a2: wall_force_constant.unwrap_or(1.0),
        }
    });

    let opts = DrcOptions {
        time_step_fs: dt,
        total_steps: eff_steps,
        ensemble: ens,
        target_temperature_k: temp_k,
        berendsen_tau_fs: tau,
        recording_interval: rec_int,
        initial_velocities: init_vel,
        use_nddo: use_nddo.unwrap_or(true),
        cosmo,
        gbsa,
        dispersion: disp_model,
        h4_params: if eff_h_bonds {
            Some(mopac_core::corrections::h_bonds4::H4Parameters::default())
        } else {
            None
        },
        use_hh_repulsion: eff_h_bonds,
        spherical_wall: sph_wall,
        density_extrapolation: extrap,
        record_mulliken_charges: record_mulliken_charges.unwrap_or(true),
        sp2_crossover_orbs,
        sp2_block_tol,
        charge: charge.unwrap_or(0),
        ..Default::default()
    };

    let n_dof = if sph_wall.is_some() {
        (3 * natoms).max(1)
    } else if natoms > 2 {
        let sub = if is_linear_geometry(&batch, &drc_ws.masses) {
            5
        } else {
            6
        };
        (3 * natoms).saturating_sub(sub).max(1)
    } else if natoms == 2 {
        1
    } else {
        3
    };

    let mut extxyz_writer = if let Some(path) = extxyz_path {
        if let Some(parent) = Path::new(path).parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| PyValueError::new_err(e.to_string()))?;
        }
        let f = File::create(path).map_err(|e| {
            PyValueError::new_err(format!("Failed to create EXTXYZ '{}': {}", path, e))
        })?;
        Some(ExtendedXyzWriter::new(f, fl_int))
    } else {
        None
    };

    let mut dcd_writer = if let Some(path) = dcd_path {
        if let Some(parent) = Path::new(path).parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| PyValueError::new_err(e.to_string()))?;
        }
        let f = File::create(path).map_err(|e| {
            PyValueError::new_err(format!("Failed to create DCD '{}': {}", path, e))
        })?;
        Some(
            DcdWriter::new(f, natoms, dt, rec_int, n_dof, fl_int).map_err(|e| {
                PyValueError::new_err(format!("Failed to write DCD header '{}': {}", path, e))
            })?,
        )
    } else {
        None
    };

    let start = Instant::now();
    let is_verbose = verbose.unwrap_or(false);
    let eff_threads = resolve_num_threads(n_threads);
    let _threads_used = eff_threads.unwrap_or_else(current_thread_count);

    struct BomdSignalGuard {
        last_check: Instant,
        signal_err: Option<PyErr>,
        timed_out: bool,
    }
    let guard = Mutex::new(BomdSignalGuard {
        last_check: start,
        signal_err: None,
        timed_out: false,
    });
    let check_abort = |maybe_frame: Option<&mopac_core::reactions::DrcFrame>| -> IterationControl {
        let should_check = {
            let mut g = guard.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(limit_s) = timeout_s
                && start.elapsed().as_secs_f64() > limit_s
            {
                g.timed_out = true;
                return IterationControl::Abort;
            }
            if maybe_frame.is_some() || g.last_check.elapsed().as_millis() >= 25 {
                g.last_check = Instant::now();
                true
            } else {
                false
            }
        };
        if should_check {
            // Release `guard` before acquiring the GIL to avoid Mutex/GIL lock inversion.
            let sig_err = Python::with_gil(|py| {
                if let Err(err) = py.check_signals() {
                    return Some(err);
                }
                if is_verbose
                    && let Some(frame) = maybe_frame
                    && let Ok(sys_mod) = py.import_bound("sys")
                    && let Ok(stdout) = sys_mod.getattr("stdout")
                {
                    let msg = format!(
                        "[BOMD] step={:5}  t={:8.2} fs  E_tot={:.6} eV  T={:7.2} K  scf={}\n",
                        frame.step,
                        frame.time_fs,
                        frame.total_energy_ev,
                        frame.temperature_k,
                        frame.scf_iterations
                    );
                    let _ = stdout.call_method1("write", (msg,));
                    let _ = stdout.call_method0("flush");
                }
                None
            });
            if let Some(err) = sig_err {
                let mut g = guard.lock().unwrap_or_else(|e| e.into_inner());
                if g.signal_err.is_none() {
                    g.signal_err = Some(err);
                }
                return IterationControl::Abort;
            }
        }
        IterationControl::Continue
    };

    let (drc_res, io_err) = py.allow_threads(|| {
        run_with_thread_pool(eff_threads, || {
            let mut stream_err: Option<String> = None;
            let (res, _aborted) = run_bomd_with_control(
                &mut batch,
                model.as_ref(),
                &mut scf_ws,
                &mut grad_ws,
                &mut drc_ws,
                &opts,
                |frame| {
                    if let Some(ref mut w) = extxyz_writer
                        && let Err(e) = w.write_frame(&atomic_numbers, frame)
                    {
                        stream_err = Some(format!("Failed writing EXTXYZ frame: {}", e));
                        return IterationControl::Abort;
                    }
                    if let Some(ref mut d) = dcd_writer
                        && let Err(e) = d.write_coords(&frame.coordinates, frame.step)
                    {
                        stream_err = Some(format!("Failed writing DCD frame: {}", e));
                        return IterationControl::Abort;
                    }
                    check_abort(Some(frame))
                },
                |_step| check_abort(None),
            );
            (res, stream_err)
        })
    });

    let mut g_final = guard.into_inner().unwrap_or_else(|e| e.into_inner());
    if let Some(err) = g_final.signal_err.take() {
        return Err(err);
    }
    if g_final.timed_out {
        return Err(PyTimeoutError::new_err(format!(
            "BOMD exceeded timeout of {:.2} s",
            timeout_s.unwrap_or(0.0)
        )));
    }
    if let Some(err_str) = io_err {
        return Err(PyValueError::new_err(err_str));
    }

    if let Some(ref mut w) = extxyz_writer {
        w.flush()
            .map_err(|e| PyValueError::new_err(format!("Failed flushing EXTXYZ: {}", e)))?;
    }
    if let Some(ref mut d) = dcd_writer {
        d.finish()
            .map_err(|e| PyValueError::new_err(format!("Failed finalizing DCD: {}", e)))?;
    }

    if let Some(path) = pdb_path {
        let pdb_text = if let Some(ref src) = loaded_source_pdb {
            src.clone()
        } else {
            let charges = drc_res
                .frames
                .first()
                .map(|f| f.mulliken_charges.as_slice())
                .filter(|c| c.len() == natoms);
            let zero_charges = vec![0.0f64; natoms];
            core_export_molstar_pdb(
                &atomic_numbers,
                &coordinates,
                charges.unwrap_or(&zero_charges),
                None,
            )
            .map_err(PyValueError::new_err)?
        };
        write_text_file(path, &pdb_text).map_err(PyValueError::new_err)?;
    }

    if let Some(path) = mvs_path {
        let basename_or = |p: &str| {
            Path::new(p)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(p)
                .to_string()
        };
        let topo_name = pdb_path
            .map(basename_or)
            .unwrap_or_else(|| "topology.pdb".to_string());
        let (traj_name, traj_fmt) = if let Some(d) = dcd_path {
            (basename_or(d), "dcd")
        } else if let Some(x) = extxyz_path {
            (basename_or(x), "xyz")
        } else {
            ("trajectory.dcd".to_string(), "dcd")
        };
        let owned_res = focus_residues.or(active_site_residues).unwrap_or_default();
        let res_refs: Vec<(&str, i32)> = owned_res.iter().map(|(c, r)| (c.as_str(), *r)).collect();
        let mvs_json = if traj_fmt == "dcd" {
            export_mvs_trajectory_scene_with_format(
                &topo_name,
                "pdb",
                &traj_name,
                "dcd",
                &res_refs,
                backbone_opacity.unwrap_or(0.20),
            )
            .map_err(PyValueError::new_err)?
        } else {
            core_export_mvs_session(&topo_name, "pdb", backbone_opacity.unwrap_or(0.45))
                .map_err(PyValueError::new_err)?
        };
        write_text_file(path, &mvs_json).map_err(PyValueError::new_err)?;
    }

    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let ms_per_step = if eff_steps > 0 {
        elapsed_ms / (eff_steps as f64)
    } else {
        elapsed_ms
    };

    let py_frames: Vec<BomdFramePy> = drc_res
        .frames
        .into_iter()
        .map(|f| BomdFramePy {
            step: f.step,
            time_fs: f.time_fs,
            potential_energy_ev: f.potential_energy_ev,
            kinetic_energy_ev: f.kinetic_energy_ev,
            total_energy_ev: f.total_energy_ev,
            temperature_k: f.temperature_k,
            scf_iterations: f.scf_iterations,
            coordinates: f.coordinates,
            velocities: f.velocities,
            forces: f.forces,
            mulliken_charges: f.mulliken_charges,
        })
        .collect();

    Ok(BomdPyResult {
        frames: py_frames,
        initial_energy_ev: drc_res.initial_energy_ev,
        final_energy_ev: drc_res.final_energy_ev,
        energy_drift_ev_per_ps: drc_res.energy_drift_ev_per_ps,
        max_energy_drift_ev: drc_res.max_energy_drift_ev,
        average_temperature_k: drc_res.average_temperature_k,
        mean_scf_iterations: drc_res.mean_scf_iterations,
        wall_time_ms: elapsed_ms,
        ms_per_step,
        versor_enabled: cfg!(feature = "versor"),
        dcd_path: dcd_path.map(|s| s.to_string()),
        extxyz_path: extxyz_path.map(|s| s.to_string()),
        pdb_path: pdb_path.map(|s| s.to_string()),
        mvs_path: mvs_path.map(|s| s.to_string()),
    })
}
