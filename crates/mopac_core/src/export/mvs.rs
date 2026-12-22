//! MolViewSpec (MVS v1.0) Declarative Session Generator for Mol*.
//!
//! Generates JSON session descriptions enabling single-click loading into Mol*
//! with an optimized covalent skeleton (Ball & Stick) and a translucent Gaussian Surface.
//!
//! Licensed under the Apache License, Version 2.0 (the "License").

/// Export a MolViewSpec (MVS v1.0) JSON session string.
///
/// Sets up:
/// 1. Download node referencing `structure_filename`.
/// 2. Parse node with appropriate format ("pdb", "cif", or "mmcif").
/// 3. Structure and Component 'all' nodes.
/// 4. Ball & Stick representation with 'element_symbol' coloring.
/// 5. Gaussian Surface representation with translucent opacity and 'uncertainty' coloring.
pub fn export_mvs_session(
    structure_filename: &str,
    format: &str,
    surface_opacity: f64,
) -> Result<String, String> {
    if structure_filename.trim().is_empty() {
        return Err("Structure filename cannot be empty in MVS session".to_string());
    }

    let fmt_lower = format.to_ascii_lowercase();
    let valid_fmt = match fmt_lower.as_str() {
        "pdb" | "cif" | "mmcif" => fmt_lower.as_str(),
        _ => {
            return Err(format!(
                "Unsupported format '{}' for MVS session (expected pdb, cif, or mmcif)",
                format
            ));
        }
    };

    let opacity_clamped = surface_opacity.clamp(0.05, 1.0);

    // Escape string values for valid JSON output
    let escaped_url = structure_filename
        .replace('\\', "\\\\")
        .replace('"', "\\\"");

    let mvs_json = format!(
        r#"{{
  "metadata": {{
    "version": "1.0",
    "generator": "mopac_rs"
  }},
  "root": {{
    "kind": "root",
    "children": [
      {{
        "kind": "download",
        "params": {{
          "url": "{}"
        }},
        "children": [
          {{
            "kind": "parse",
            "params": {{
              "format": "{}"
            }},
            "children": [
              {{
                "kind": "structure",
                "children": [
                  {{
                    "kind": "component",
                    "params": {{
                      "selector": "all"
                    }},
                    "children": [
                      {{
                        "kind": "representation",
                        "params": {{
                          "type": "ball_and_stick",
                          "color_theme": "element_symbol"
                        }}
                      }},
                      {{
                        "kind": "representation",
                        "params": {{
                          "type": "gaussian_surface",
                          "color_theme": "uncertainty",
                          "opacity": {:.2},
                          "size_theme": "physical"
                        }}
                      }}
                    ]
                  }}
                ]
              }}
            ]
          }}
        ]
      }}
    ]
  }}
}}"#,
        escaped_url, valid_fmt, opacity_clamped
    );

    Ok(mvs_json)
}

fn escape_json_str(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

/// Export a MolViewSpec (MVS v1.8) declarative JSON scene binding a topology file (`.pdb` / `.cif`)
/// with a binary coordinate trajectory (`.dcd`), rendering the polymer backbone as a translucent
/// `cartoon` while highlighting and focusing `active_site_residues` (`(auth_asym_id, auth_seq_id)`)
/// in `ball_and_stick` with `element-symbol` coloring.
pub fn export_mvs_trajectory_scene(
    topology_filename: &str,
    topology_format: &str,
    trajectory_filename: &str,
    active_site_residues: &[(&str, i32)],
    backbone_opacity: f64,
) -> Result<String, String> {
    export_mvs_trajectory_scene_with_format(
        topology_filename,
        topology_format,
        trajectory_filename,
        "dcd",
        active_site_residues,
        backbone_opacity,
    )
}

/// Export a MolViewSpec (MVS v1.8) declarative JSON scene binding a topology file (`.pdb` / `.cif` /
/// `.gro` / `.psf`) with a binary coordinate trajectory (`"dcd"`, `"xtc"`, or `"trr"`).
pub fn export_mvs_trajectory_scene_with_format(
    topology_filename: &str,
    topology_format: &str,
    trajectory_filename: &str,
    trajectory_format: &str,
    active_site_residues: &[(&str, i32)],
    backbone_opacity: f64,
) -> Result<String, String> {
    if topology_filename.trim().is_empty() {
        return Err("Topology filename cannot be empty in MVS trajectory scene".to_string());
    }
    if trajectory_filename.trim().is_empty() {
        return Err("Trajectory filename cannot be empty in MVS trajectory scene".to_string());
    }

    let topo_fmt = topology_format.to_ascii_lowercase();
    let valid_topo_fmt = match topo_fmt.as_str() {
        "pdb" | "cif" | "mmcif" | "psf" | "gro" => topo_fmt.as_str(),
        _ => {
            return Err(format!(
                "Unsupported topology format '{}' for MVS trajectory scene",
                topology_format
            ));
        }
    };

    let traj_fmt = trajectory_format.to_ascii_lowercase();
    let valid_traj_fmt = match traj_fmt.as_str() {
        "dcd" | "xtc" | "trr" => traj_fmt.as_str(),
        _ => {
            return Err(format!(
                "Unsupported trajectory format '{}' for MVS trajectory scene (expected dcd, xtc, or trr)",
                trajectory_format
            ));
        }
    };

    let opacity_clamped = backbone_opacity.clamp(0.05, 1.0);
    let escaped_topo = escape_json_str(topology_filename);
    let escaped_traj = escape_json_str(trajectory_filename);

    let site_selector = if active_site_residues.is_empty() {
        "\"all\"".to_string()
    } else {
        let entries: Vec<String> = active_site_residues
            .iter()
            .map(|(chain, res_id)| {
                format!(
                    "{{\n                        \"auth_asym_id\": \"{}\",\n                        \"auth_seq_id\": {}\n                      }}",
                    escape_json_str(chain),
                    res_id
                )
            })
            .collect();
        format!(
            "[\n                      {}\n                    ]",
            entries.join(",\n                      ")
        )
    };

    let mvs_json = format!(
        r##"{{
  "kind": "single",
  "metadata": {{
    "version": "1.8",
    "generator": "mopac_rs"
  }},
  "root": {{
    "kind": "root",
    "children": [
      {{
        "kind": "download",
        "params": {{
          "url": "{escaped_traj}"
        }},
        "children": [
          {{
            "kind": "parse",
            "params": {{
              "format": "{valid_traj_fmt}"
            }},
            "children": [
              {{
                "kind": "coordinates",
                "params": {{}},
                "ref": "trajectory-coords"
              }}
            ]
          }}
        ]
      }},
      {{
        "kind": "download",
        "params": {{
          "url": "{escaped_topo}"
        }},
        "children": [
          {{
            "kind": "parse",
            "params": {{
              "format": "{valid_topo_fmt}"
            }},
            "children": [
              {{
                "kind": "structure",
                "params": {{
                  "type": "model",
                  "coordinates_ref": "trajectory-coords"
                }},
                "children": [
                  {{
                    "kind": "component",
                    "params": {{
                      "selector": "polymer"
                    }},
                    "children": [
                      {{
                        "kind": "representation",
                        "params": {{
                          "type": "cartoon"
                        }},
                        "children": [
                          {{
                            "kind": "opacity",
                            "params": {{
                              "opacity": {opacity_clamped:.2}
                            }}
                          }},
                          {{
                            "kind": "color",
                            "params": {{
                              "color": "#8fa3b0"
                            }}
                          }}
                        ]
                      }}
                    ]
                  }},
                  {{
                    "kind": "component",
                    "params": {{
                      "selector": {site_selector}
                    }},
                    "children": [
                      {{
                        "kind": "representation",
                        "params": {{
                          "type": "ball_and_stick"
                        }},
                        "children": [
                          {{
                            "kind": "color",
                            "params": {{
                              "color": "element-symbol"
                            }}
                          }}
                        ]
                      }},
                      {{
                        "kind": "focus",
                        "params": {{}}
                      }}
                    ]
                  }}
                ]
              }}
            ]
          }}
        ]
      }}
    ]
  }}
}}"##
    );

    Ok(mvs_json)
}
