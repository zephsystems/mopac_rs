//! End-to-end CLI packaging tests for parameterized PDB/XYZ inputs, BOMD, ALPB, SP2,
//! and Mol* trajectory export (`.dcd`, `.extxyz`, `.pdb`, `scene.mvs`).
//!
//! Licensed under the Apache License, Version 2.0 (the "License").

use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mopac_cli_packaging_{}_{}",
        tag,
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

/// Read the CHARMM DCD header (`CORD` + `NSET`) to verify binary integrity.
fn parse_dcd_nset(bytes: &[u8]) -> (String, i32, i32) {
    assert!(
        bytes.len() >= 92,
        "DCD file too short: {} bytes",
        bytes.len()
    );
    let rec_len = i32::from_le_bytes(bytes[0..4].try_into().unwrap());
    assert_eq!(rec_len, 84, "DCD block-1 record marker must be 84");
    let magic = String::from_utf8_lossy(&bytes[4..8]).to_string();
    let nset = i32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let nstep = i32::from_le_bytes(bytes[20..24].try_into().unwrap());
    (magic, nset, nstep)
}

#[test]
fn test_cli_pdb_bomd_alpb_exports_dcd_extxyz_mvs_and_determinism() {
    let dir = temp_test_dir("pdb_bomd");
    let pdb_in = dir.join("dmds_input.pdb");
    // Dimethyl disulfide (CH3-S-S-CH3, 10 atoms, exercises d-orbitals + ALPB + Cl3Rotor dcart)
    let pdb_content = "\
TITLE     DIMETHYL DISULFIDE TEST PDB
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
";
    fs::write(&pdb_in, pdb_content).expect("write test pdb");

    let run1_dir = dir.join("run1");
    let dcd1 = run1_dir.join("traj.dcd");
    let extxyz1 = run1_dir.join("traj.extxyz");
    let pdb_out1 = run1_dir.join("init.pdb");
    let mvs1 = run1_dir.join("scene.mvs");
    let out1 = run1_dir.join("job.out");

    let bin = env!("CARGO_BIN_EXE_mopac");
    let output1 = Command::new(bin)
        .arg(&pdb_in)
        .args([
            "--method",
            "PM6",
            "--bomd",
            "--alpb",
            "--d3h4",
            "--steps",
            "8",
            "--dt",
            "0.5",
            "--ensemble",
            "nvt-csvr",
            "--temp",
            "300.0",
            "--tau",
            "20.0",
            "--seed",
            "12345",
            "--extrap",
            "subspace:3",
            "--record-every",
            "2",
            "--focus",
            "A:1",
            "--backbone-opacity",
            "0.25",
            "--dcd",
            dcd1.to_str().unwrap(),
            "--extxyz",
            extxyz1.to_str().unwrap(),
            "--pdb-out",
            pdb_out1.to_str().unwrap(),
            "--mvs",
            mvs1.to_str().unwrap(),
            "--output",
            out1.to_str().unwrap(),
        ])
        .output()
        .expect("execute mopac CLI run1");

    assert!(
        output1.status.success(),
        "mopac CLI run1 failed:\nSTDOUT:\n{}\nSTDERR:\n{}",
        String::from_utf8_lossy(&output1.stdout),
        String::from_utf8_lossy(&output1.stderr)
    );

    // 1. Validate DCD binary header and frame count (steps 0, 2, 4, 6, 8 => 5 frames)
    let dcd_bytes1 = fs::read(&dcd1).expect("read traj.dcd");
    let (magic, nset, nstep) = parse_dcd_nset(&dcd_bytes1);
    assert_eq!(magic, "CORD");
    assert_eq!(nset, 5, "Expected 5 recorded frames for 8 steps stride 2");
    assert_eq!(nstep, 8);

    // 2. Validate Extended XYZ with Mulliken charges
    let extxyz_text = fs::read_to_string(&extxyz1).expect("read traj.extxyz");
    let frame_headers: Vec<&str> = extxyz_text
        .lines()
        .filter(|l| l.starts_with("Properties=species:S:1:pos:R:3:charge:R:1"))
        .collect();
    assert_eq!(frame_headers.len(), 5, "Expected 5 ExtXYZ frames");
    // Ensure non-zero Mulliken charges were written in the 5th column
    let has_nonzero_charge = extxyz_text.lines().any(|line| {
        let cols: Vec<&str> = line.split_whitespace().collect();
        cols.len() == 5
            && (cols[0] == "S" || cols[0] == "C" || cols[0] == "H")
            && cols[4]
                .parse::<f64>()
                .is_ok_and(|q| q.is_finite() && q.abs() > 1e-4)
    });
    assert!(
        has_nonzero_charge,
        "ExtXYZ must contain non-zero Mulliken charges in column 5"
    );

    // 3. Validate preserved PDB metadata
    let pdb_saved = fs::read_to_string(&pdb_out1).expect("read init.pdb");
    assert!(pdb_saved.contains("DMS A   1"));

    // 4. Validate MolViewSpec v1.8 JSON references relative files and focus residue
    let mvs_text = fs::read_to_string(&mvs1).expect("read scene.mvs");
    assert!(mvs_text.contains("\"version\": \"1.8\""));
    assert!(mvs_text.contains("\"url\": \"traj.dcd\""));
    assert!(mvs_text.contains("\"format\": \"dcd\""));
    assert!(mvs_text.contains("\"url\": \"init.pdb\""));
    assert!(mvs_text.contains("\"auth_asym_id\": \"A\""));
    assert!(mvs_text.contains("\"auth_seq_id\": 1"));

    // 5. Run a second time with the exact same seed and verify bit-identical DCD output
    let run2_dir = dir.join("run2");
    let dcd2 = run2_dir.join("traj.dcd");
    let out2 = run2_dir.join("job.out");
    let output2 = Command::new(bin)
        .arg(&pdb_in)
        .args([
            "--method",
            "PM6",
            "--bomd",
            "--alpb",
            "--d3h4",
            "--steps",
            "8",
            "--dt",
            "0.5",
            "--ensemble",
            "nvt-csvr",
            "--temp",
            "300.0",
            "--tau",
            "20.0",
            "--seed",
            "12345",
            "--extrap",
            "subspace:3",
            "--record-every",
            "2",
            "--dcd",
            dcd2.to_str().unwrap(),
            "--output",
            out2.to_str().unwrap(),
        ])
        .output()
        .expect("execute mopac CLI run2");
    assert!(output2.status.success());
    let dcd_bytes2 = fs::read(&dcd2).expect("read traj2.dcd");
    assert_eq!(
        dcd_bytes1, dcd_bytes2,
        "Same --seed must produce bit-identical DCD trajectories"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_cli_xyz_1scf_with_alpb_and_sp2_override() {
    let dir = temp_test_dir("xyz_1scf");
    let xyz_in = dir.join("water.xyz");
    let xyz_content = "\
3
Water geometry
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
";
    fs::write(&xyz_in, xyz_content).expect("write test xyz");
    let out_file = dir.join("water.out");

    let bin = env!("CARGO_BIN_EXE_mopac");
    let output = Command::new(bin)
        .arg(&xyz_in)
        .args([
            "--1scf",
            "--method",
            "PM6",
            "--alpb",
            "--eps",
            "78.4",
            "--sp2-crossover",
            "1",
            "--sp2-tol",
            "1e-8",
            "--output",
            out_file.to_str().unwrap(),
        ])
        .output()
        .expect("execute mopac CLI 1SCF on xyz");

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "mopac CLI 1SCF failed:\nSTDOUT:\n{}\nSTDERR:\n{}",
        stdout,
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        stdout.contains("[ALPB] Smooth radial solvation active"),
        "Expected ALPB banner in stdout:\n{}",
        stdout
    );
    assert!(
        stdout.contains("Dielectric Solv Energy"),
        "Expected Dielectric Solv Energy in stdout:\n{}",
        stdout
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_cli_tree_prints_static_catalog_without_input() {
    let bin = env!("CARGO_BIN_EXE_mopac");
    let output = Command::new(bin)
        .arg("--tree")
        .output()
        .expect("execute mopac --tree");

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "mopac --tree failed:\nSTDOUT:\n{}\nSTDERR:\n{}",
        stdout,
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(stdout.contains("Method & Capability Tree"), "{}", stdout);
    assert!(
        stdout.contains("MOZYME") && stdout.contains("COSMO"),
        "{}",
        stdout
    );
    assert!(stdout.contains("from_smiles"), "{}", stdout);
}
