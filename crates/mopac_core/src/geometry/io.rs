//! Molecular Structure File Parsers (`.pdb`, `.ent`, `.xyz`, `.extxyz`).
//!
//! Licensed under the Apache License, Version 2.0 (the "License").
//!
//! Provides zero-dependency structure loaders shared across `mopac_core`, `mopac_cli`,
//! and `mopac_py` so any `.pdb` or `.xyz` geometry can drive 1SCF, geometry optimization,
//! ALPB/COSMO solvation, SP2 linear-scaling SCF, and BOMD trajectories with Mol* export.

use std::fs;
use std::path::Path;

/// A single atom loaded from a `.pdb` or `.xyz` file with optional biomolecular metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct StructureAtom {
    /// Atomic number $Z \in [1, 118]$.
    pub atomic_number: u8,
    /// Canonical IUPAC element symbol (e.g. `"C"`, `"S"`, `"Zn"`).
    pub symbol: String,
    /// Cartesian coordinates in Ångströms `[x, y, z]`.
    pub coords: [f64; 3],
    /// Optional PDB atom name (columns 13–16, e.g. `"CA"`, `"SG"`).
    pub atom_name: Option<String>,
    /// Optional PDB residue name (columns 18–20, e.g. `"CYS"`, `"TYR"`).
    pub residue_name: Option<String>,
    /// Optional PDB chain identifier (column 22, e.g. `"A"`, `"B"`).
    pub chain_id: Option<String>,
    /// Optional PDB residue sequence number (columns 23–26).
    pub residue_seq: Option<i32>,
}

/// Parsed molecular structure ready for `MolecularBatch` construction and Mol* visualization.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedStructure {
    /// Title / header extracted from `TITLE` / `HEADER` (PDB) or comment line (XYZ).
    pub title: String,
    /// Ordered atoms belonging to the loaded model.
    pub atoms: Vec<StructureAtom>,
    /// Cleaned single-model PDB text when loaded from `.pdb`/`.ent`, preserving original
    /// chain IDs and residue numbering for MolViewSpec (`scene.mvs`) visualization.
    pub source_pdb: Option<String>,
}

impl LoadedStructure {
    /// Extract atomic numbers vector `Vec<u8>`.
    pub fn atomic_numbers(&self) -> Vec<u8> {
        self.atoms.iter().map(|a| a.atomic_number).collect()
    }

    /// Extract Cartesian coordinates vector `Vec<[f64; 3]>`.
    pub fn coordinates(&self) -> Vec<[f64; 3]> {
        self.atoms.iter().map(|a| a.coords).collect()
    }
}

/// Map an IUPAC element symbol (case-insensitive) or numeric string (`"1"`..`"118"`)
/// to its atomic number $Z$. Returns `None` for unrecognized symbols.
pub fn symbol_to_atomic_number(raw: &str) -> Option<u8> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    if let Ok(z) = s.parse::<u8>() {
        return if (1..=118).contains(&z) {
            Some(z)
        } else {
            None
        };
    }
    let upper = s.to_ascii_uppercase();
    match upper.as_str() {
        "H" | "D" | "T" => Some(1),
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

/// Map atomic number $Z \in [1, 118]$ to canonical IUPAC symbol.
pub fn atomic_number_to_symbol(z: u8) -> &'static str {
    const SYMBOLS: [&str; 119] = [
        "X", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P",
        "S", "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
        "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh",
        "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
        "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re",
        "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
        "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db",
        "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
    ];
    SYMBOLS.get(z as usize).copied().unwrap_or("X")
}

/// Infer atomic number from PDB columns 77–78 (element field) with standard fallback
/// to columns 13–16 (atom name, e.g. `" CA "` -> Carbon, `"CA  "` -> Calcium, `"1HB "` -> H).
fn infer_pdb_element(element_col: &str, atom_name_col: &str, is_hetatm: bool) -> Option<u8> {
    let elem = element_col.trim();
    if !elem.is_empty() {
        let letters: String = elem.chars().filter(|c| c.is_ascii_alphabetic()).collect();
        if let Some(z) = symbol_to_atomic_number(&letters) {
            return Some(z);
        }
    }

    // Fallback: PDB fixed-width atom name field (4 chars, columns 13-16)
    let raw = atom_name_col;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }

    // Hydrogen names starting with a digit (e.g. "1HB", "2HG1", "3HH")
    if trimmed.as_bytes()[0].is_ascii_digit() {
        let rest: String = trimmed
            .chars()
            .skip_while(|c| c.is_ascii_digit())
            .take_while(|c| c.is_ascii_alphabetic())
            .collect();
        if let Some(first) = rest.chars().next() {
            let s1 = first.to_string();
            if let Some(z) = symbol_to_atomic_number(&s1) {
                return Some(z);
            }
        }
    }

    // If column 13 (index 0 of 4-char field) is a letter and HETATM or non-standard biomolecule atom,
    // check two-letter element first (e.g. "FE  ", "ZN  ", "CL1 ", "BR  ", "NA  ", "MG  ", "CA  ").
    let first_is_letter = raw
        .as_bytes()
        .first()
        .is_some_and(|b| b.is_ascii_alphabetic());
    let alpha_prefix: String = trimmed
        .chars()
        .take_while(|c| c.is_ascii_alphabetic())
        .collect();

    if (is_hetatm || first_is_letter) && alpha_prefix.len() >= 2 {
        let two = &alpha_prefix[..2];
        // On standard protein ATOM records, names like "CA", "CB", "CD", "CE", "CG", "HA", "HB",
        // "HD", "HE", "HG", "NA", "NE", "NH", "ND", "OD", "OE", "OG", "SG", "SD" are C/H/N/O/S.
        let is_standard_protein_atom = !is_hetatm
            && matches!(
                two.to_ascii_uppercase().as_str(),
                "CA" | "CB"
                    | "CD"
                    | "CE"
                    | "CG"
                    | "CH"
                    | "CN"
                    | "CO"
                    | "CS"
                    | "HA"
                    | "HB"
                    | "HD"
                    | "HE"
                    | "HG"
                    | "HH"
                    | "HN"
                    | "HO"
                    | "HS"
                    | "NA"
                    | "NB"
                    | "ND"
                    | "NE"
                    | "NH"
                    | "NZ"
                    | "OA"
                    | "OB"
                    | "OD"
                    | "OE"
                    | "OG"
                    | "OH"
                    | "OT"
                    | "SD"
                    | "SG"
            );
        if !is_standard_protein_atom && let Some(z) = symbol_to_atomic_number(two) {
            return Some(z);
        }
    }

    if let Some(first_ch) = alpha_prefix.chars().next() {
        let one = first_ch.to_string();
        if let Some(z) = symbol_to_atomic_number(&one) {
            return Some(z);
        }
    }

    None
}

fn slice_cols(line: &str, start: usize, end: usize) -> &str {
    let bytes = line.as_bytes();
    if start >= bytes.len() {
        return "";
    }
    let clamped_end = end.min(bytes.len());
    // PDB records are ASCII; fall back gracefully if non-ASCII bytes appear in remarks.
    std::str::from_utf8(&bytes[start..clamped_end]).unwrap_or("")
}

/// Parse a Protein Data Bank (`.pdb` / `.ent`) string into a [`LoadedStructure`].
///
/// - Reads `ATOM` and `HETATM` records from the first model (stops at `ENDMDL` so multi-model
///   PDB trajectories load cleanly as a single starting frame).
/// - Keeps only primary conformations (`altLoc` = `' '` or `'A'`) to prevent duplicate atoms.
/// - Preserves chain IDs, residue names/numbers, and a clean single-model `source_pdb` string.
pub fn parse_pdb(content: &str) -> Result<LoadedStructure, String> {
    let mut title = String::new();
    let mut atoms = Vec::new();
    let mut kept_lines = Vec::new();
    let mut seen_atoms = false;

    for (line_idx, raw_line) in content.lines().enumerate() {
        let line = raw_line.trim_end_matches('\r');
        if line.starts_with("TITLE") && title.is_empty() {
            title = slice_cols(line, 10, 80).trim().to_string();
            kept_lines.push(line.to_string());
            continue;
        }
        if line.starts_with("HEADER") && title.is_empty() {
            title = slice_cols(line, 10, 50).trim().to_string();
            kept_lines.push(line.to_string());
            continue;
        }
        if line.starts_with("ENDMDL") && seen_atoms {
            break;
        }

        let is_atom = line.starts_with("ATOM  ");
        let is_hetatm = line.starts_with("HETATM");
        if is_atom || is_hetatm {
            if line.len() < 54 {
                return Err(format!(
                    "PDB line {} is too short ({} chars, need >= 54): '{}'",
                    line_idx + 1,
                    line.len(),
                    line
                ));
            }
            // Alternate location indicator (column 17, 0-based index 16)
            let alt_loc = slice_cols(line, 16, 17);
            if !alt_loc.is_empty() && alt_loc != " " && alt_loc != "A" && alt_loc != "1" {
                continue;
            }

            let atom_name_raw = slice_cols(line, 12, 16);
            let res_name = slice_cols(line, 17, 20).trim();
            let chain = slice_cols(line, 21, 22).trim();
            let res_seq = slice_cols(line, 22, 26).trim().parse::<i32>().ok();

            let x = slice_cols(line, 30, 38)
                .trim()
                .parse::<f64>()
                .map_err(|_| format!("Invalid X coordinate on PDB line {}", line_idx + 1))?;
            let y = slice_cols(line, 38, 46)
                .trim()
                .parse::<f64>()
                .map_err(|_| format!("Invalid Y coordinate on PDB line {}", line_idx + 1))?;
            let z = slice_cols(line, 46, 54)
                .trim()
                .parse::<f64>()
                .map_err(|_| format!("Invalid Z coordinate on PDB line {}", line_idx + 1))?;

            let elem_col = slice_cols(line, 76, 78);
            let atomic_number =
                infer_pdb_element(elem_col, atom_name_raw, is_hetatm).ok_or_else(|| {
                    format!(
                        "Could not determine element on PDB line {} (atom='{}', elem='{}')",
                        line_idx + 1,
                        atom_name_raw.trim(),
                        elem_col.trim()
                    )
                })?;

            seen_atoms = true;
            atoms.push(StructureAtom {
                atomic_number,
                symbol: atomic_number_to_symbol(atomic_number).to_string(),
                coords: [x, y, z],
                atom_name: Some(atom_name_raw.trim().to_string()).filter(|s| !s.is_empty()),
                residue_name: Some(res_name.to_string()).filter(|s| !s.is_empty()),
                chain_id: Some(chain.to_string()).filter(|s| !s.is_empty()),
                residue_seq: res_seq,
            });
            kept_lines.push(line.to_string());
        } else if (line.starts_with("TER") || line.starts_with("CONECT")) && seen_atoms {
            kept_lines.push(line.to_string());
        }
    }

    if atoms.is_empty() {
        return Err("PDB file contains no ATOM or HETATM records".to_string());
    }

    kept_lines.push("END".to_string());
    let mut source_pdb = kept_lines.join("\n");
    source_pdb.push('\n');

    Ok(LoadedStructure {
        title,
        atoms,
        source_pdb: Some(source_pdb),
    })
}

/// Parse the first frame of a standard `.xyz` or Extended XYZ (`.extxyz` / `.trj`) string
/// into a [`LoadedStructure`].
pub fn parse_xyz(content: &str) -> Result<LoadedStructure, String> {
    let mut lines = content.lines();
    let first = lines
        .next()
        .ok_or_else(|| "XYZ file is empty".to_string())?
        .trim();
    let natoms: usize = first.parse().map_err(|_| {
        format!(
            "First line of XYZ file must be atom count, found '{}'",
            first
        )
    })?;
    if natoms == 0 {
        return Err("XYZ atom count must be > 0".to_string());
    }

    let title = lines.next().unwrap_or("").trim().to_string();
    let mut atoms = Vec::with_capacity(natoms);

    for idx in 0..natoms {
        let line = lines
            .next()
            .ok_or_else(|| format!("XYZ truncated: expected {} atoms, found {}", natoms, idx))?
            .trim();
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < 4 {
            return Err(format!(
                "XYZ atom line {} has fewer than 4 columns: '{}'",
                idx + 3,
                line
            ));
        }
        let z = symbol_to_atomic_number(parts[0]).ok_or_else(|| {
            format!(
                "Unknown element symbol '{}' on XYZ line {}",
                parts[0],
                idx + 3
            )
        })?;
        let x: f64 = parts[1]
            .parse()
            .map_err(|_| format!("Invalid X coordinate on XYZ line {}", idx + 3))?;
        let y: f64 = parts[2]
            .parse()
            .map_err(|_| format!("Invalid Y coordinate on XYZ line {}", idx + 3))?;
        let zc: f64 = parts[3]
            .parse()
            .map_err(|_| format!("Invalid Z coordinate on XYZ line {}", idx + 3))?;

        atoms.push(StructureAtom {
            atomic_number: z,
            symbol: atomic_number_to_symbol(z).to_string(),
            coords: [x, y, zc],
            atom_name: None,
            residue_name: None,
            chain_id: None,
            residue_seq: None,
        });
    }

    Ok(LoadedStructure {
        title,
        atoms,
        source_pdb: None,
    })
}

/// Load a `.pdb`, `.ent`, `.xyz`, `.extxyz`, or `.trj` file from disk, auto-detecting the format
/// by extension (with content fallback if extension is missing or non-standard).
pub fn load_structure_file(path: &Path) -> Result<LoadedStructure, String> {
    let content = fs::read_to_string(path)
        .map_err(|e| format!("Failed to read structure file '{}': {}", path.display(), e))?;
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase());

    match ext.as_deref() {
        Some("pdb") | Some("ent") => parse_pdb(&content),
        Some("xyz") | Some("extxyz") | Some("trj") => parse_xyz(&content),
        _ => {
            if content
                .lines()
                .any(|l| l.starts_with("ATOM  ") || l.starts_with("HETATM"))
            {
                parse_pdb(&content)
            } else {
                parse_xyz(&content)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_pdb_multimodel_altloc_and_fallback_elements() {
        let pdb = "\
TITLE     SAMPLE PEPTIDE FRAGMENT
MODEL        1
ATOM      1  N   CYS B   1       1.000   2.000   3.000  1.00 20.00           N
ATOM      2  CA ACYS B   1       2.450   2.100   3.100  0.50 20.00           C
ATOM      3  CA BCYS B   1       2.500   2.150   3.150  0.50 20.00           C
ATOM      4  SG  CYS B   1       3.200   3.400   3.200  1.00 20.00
ATOM      5 1HB  CYS B   1       2.800   1.500   3.900  1.00 20.00
HETATM    6 ZN    ZN B   2       5.000   5.000   5.000  1.00 10.00
ENDMDL
MODEL        2
ATOM      1  N   CYS B   1       9.000   9.000   9.000  1.00 20.00           N
ENDMDL
";
        let loaded = parse_pdb(pdb).expect("parse_pdb must succeed");
        assert_eq!(loaded.title, "SAMPLE PEPTIDE FRAGMENT");
        // Model 1 has 5 kept atoms (altLoc B skipped; Model 2 stopped at ENDMDL)
        assert_eq!(loaded.atoms.len(), 5);
        assert_eq!(loaded.atomic_numbers(), vec![7, 6, 16, 1, 30]);
        assert_eq!(loaded.atoms[0].chain_id.as_deref(), Some("B"));
        assert_eq!(loaded.atoms[0].residue_seq, Some(1));
        assert_eq!(loaded.atoms[1].coords, [2.45, 2.1, 3.1]);
        assert!(loaded.source_pdb.as_deref().unwrap().contains("END\n"));
        assert!(!loaded.source_pdb.as_deref().unwrap().contains("9.000"));
    }

    #[test]
    fn test_parse_xyz_and_extxyz() {
        let extxyz = "\
3
Properties=species:S:1:pos:R:3:charge:R:1 Time=0.0
O  0.000000  0.000000  0.117300 -0.3500
H  0.000000  0.757200 -0.469200  0.1750
H  0.000000 -0.757200 -0.469200  0.1750
";
        let loaded = parse_xyz(extxyz).expect("parse_xyz must succeed");
        assert_eq!(loaded.atoms.len(), 3);
        assert_eq!(loaded.atomic_numbers(), vec![8, 1, 1]);
        assert!((loaded.atoms[1].coords[1] - 0.7572).abs() < 1e-12);
        assert!(loaded.source_pdb.is_none());
    }
}
