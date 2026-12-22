//! Chemical Topology and Lewis Structure Builder for MOZYME.
//!
//! Licensed under the Apache License, Version 2.0 (the "License").
//! Automatically identifies covalent bonding connectivity, bond orders,
//! formal charges, lone pairs, and coordination geometries matching OpenMOPAC `mbonds.F90`.

use super::types::{LewisBond, LewisStructure};
use crate::types::MolecularBatch;

/// Covalent radius in Angstroms for main-group and transition elements.
pub fn covalent_radius(z: u8) -> f64 {
    match z {
        1 => 0.31,  // H
        2 => 0.28,  // He
        3 => 1.28,  // Li
        4 => 0.96,  // Be
        5 => 0.84,  // B
        6 => 0.76,  // C
        7 => 0.71,  // N
        8 => 0.66,  // O
        9 => 0.57,  // F
        10 => 0.58, // Ne
        11 => 1.66, // Na
        12 => 1.41, // Mg
        13 => 1.21, // Al
        14 => 1.11, // Si
        15 => 1.07, // P
        16 => 1.05, // S
        17 => 1.02, // Cl
        18 => 1.06, // Ar
        20 => 1.76, // Ca
        25 => 1.39, // Mn
        26 => 1.25, // Fe (Heme cofactor)
        27 => 1.26, // Co
        28 => 1.24, // Ni
        29 => 1.28, // Cu
        30 => 1.22, // Zn
        35 => 1.20, // Br
        53 => 1.39, // I
        _ => 1.20,  // Generic default for extended elements
    }
}

/// Valence electron count for an isolated neutral atom.
pub fn valence_electron_count(z: u8) -> usize {
    match z {
        1 => 1,
        2 => 2,
        3 => 1,
        4 => 2,
        5 => 3,  // B
        6 => 4,  // C
        7 => 5,  // N
        8 => 6,  // O
        9 => 7,  // F
        10 => 8, // Ne
        11 => 1,
        12 => 2, // Mg
        13 => 3,
        14 => 4, // Si
        15 => 5, // P
        16 => 6, // S
        17 => 7, // Cl
        18 => 8,
        20 => 2, // Ca
        25 => 2, // Mn
        26 => 2, // Fe
        27 => 2, // Co
        28 => 2, // Ni
        29 => 1, // Cu
        30 => 2, // Zn (3d is treated as core)
        35 => 7, // Br
        53 => 7, // I
        _ => 4,
    }
}

/// Construct the Lewis structure and covalent connectivity from a MolecularBatch.
#[allow(clippy::needless_range_loop)]
pub fn construct_lewis_structure(batch: &MolecularBatch) -> LewisStructure {
    let natoms = batch.natoms;
    let mut bonds = Vec::new();
    let mut coordination_numbers = vec![0usize; natoms];

    // 1. Identify pairwise covalent bonds based on interatomic distances and covalent radii
    for i in 0..natoms {
        let z_i = batch.atomic_numbers[i];
        let r_cov_i = covalent_radius(z_i);
        let xi = batch.x[i];
        let yi = batch.y[i];
        let zi = batch.z[i];

        for j in (i + 1)..natoms {
            let z_j = batch.atomic_numbers[j];
            let r_cov_j = covalent_radius(z_j);
            let xj = batch.x[j];
            let yj = batch.y[j];
            let zj = batch.z[j];

            let dx = xi - xj;
            let dy = yi - yj;
            let dz = zi - zj;
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();

            // Covalent bonding threshold: R_ij <= 1.20 * (r_cov(i) + r_cov(j)) + 0.20 A
            let max_covalent_dist = 1.20 * (r_cov_i + r_cov_j) + 0.20;

            if dist <= max_covalent_dist && dist > 0.40 {
                // Determine initial bond order based on distance and atom valencies
                let order = determine_bond_order(z_i, z_j, dist, r_cov_i + r_cov_j);
                bonds.push(LewisBond {
                    atom1: i,
                    atom2: j,
                    order,
                    distance: dist,
                });
                coordination_numbers[i] += 1;
                coordination_numbers[j] += 1;
            }
        }
    }

    // 1b. Conjugated / Kekule pi-bond completion (handles aromatic sp2 rings like Phe/Tyr/Trp/His
    //     and carboxylate/amide carbonyls whose C-C/C-O distance falls just above 0.89 * r_sum).
    assign_kekule_pi_bonds(batch, &mut bonds, &coordination_numbers);

    // 2. Compute lone pairs and formal charges on each atom
    let mut lone_pairs = Vec::with_capacity(natoms);
    let mut formal_charges = vec![0i8; natoms];

    for i in 0..natoms {
        let z_i = batch.atomic_numbers[i];
        let val_e = valence_electron_count(z_i);

        // Sum of bond orders attached to atom i
        let mut total_bond_order = 0;
        for b in &bonds {
            if b.atom1 == i || b.atom2 == i {
                total_bond_order += b.order;
            }
        }

        // Remaining electrons form non-bonding lone pairs
        let non_bonding_electrons = val_e.saturating_sub(total_bond_order);

        let lp_count = non_bonding_electrons / 2;
        lone_pairs.push((i, lp_count));

        // Formal charge: metal cations are assigned their +2 formal oxidation state,
        // while main-group atoms follow Val_e - (Lone_electrons + Shared_electrons / 2)
        let fc = if matches!(z_i, 20 | 25..=30) {
            2i8
        } else {
            let assigned_electrons = (lp_count * 2) + total_bond_order;
            let val_diff = val_e as i64 - assigned_electrons as i64;
            val_diff.clamp(-4, 4) as i8
        };
        formal_charges[i] = fc;
    }

    LewisStructure {
        bonds,
        lone_pairs,
        formal_charges,
        coordination_numbers,
    }
}

/// Helper function to estimate bond order (1, 2, or 3) from distance and sum of covalent radii.
fn determine_bond_order(z1: u8, z2: u8, dist: f64, r_sum: f64) -> usize {
    // Hydrogen only forms single bonds
    if z1 == 1 || z2 == 1 {
        return 1;
    }

    // Halogens (F, Cl, Br, I) generally form single bonds with main group atoms
    if matches!(z1, 9 | 17 | 35 | 53) || matches!(z2, 9 | 17 | 35 | 53) {
        return 1;
    }

    // Transition metals (Fe, Co, Ni, Cu, Zn, Mn) and alkaline earth (Ca) form single/coordination bonds
    if matches!(z1, 20 | 25..=30) || matches!(z2, 20 | 25..=30) {
        return 1;
    }

    // Disulfide bonds (S-S) in cystine bridges form single bonds
    if z1 == 16 && z2 == 16 {
        return 1;
    }

    // Carbon-Carbon, Carbon-Nitrogen, Carbon-Oxygen, Nitrogen-Nitrogen, Nitrogen-Oxygen bonds
    let ratio = dist / r_sum;
    if ratio < 0.82 {
        // Triple bond region (e.g. C#C ~ 1.20 A / 1.52 = 0.79, C#N ~ 1.16 A / 1.47 = 0.79)
        3
    } else if ratio < 0.89 {
        // Double bond region (e.g. C=C ~ 1.34 A / 1.52 = 0.88, C=O ~ 1.22 A / 1.42 = 0.86)
        2
    } else {
        // Single bond region (e.g. peptide C-N ~ 1.34 A / 1.47 = 0.91, C-C ~ 1.54 A / 1.52 = 1.01)
        1
    }
}

/// Upgrade single bonds to conjugated double (or triple) bonds so unsaturated `sp2`/`sp`
/// atoms (aromatic rings, guanidinium, carboxylates, imines) reach closed-shell Lewis octets.
fn assign_kekule_pi_bonds(
    batch: &MolecularBatch,
    bonds: &mut [LewisBond],
    coordination_numbers: &[usize],
) {
    let natoms = batch.natoms;
    let mut bond_order_sum = vec![0usize; natoms];
    for b in bonds.iter() {
        bond_order_sum[b.atom1] += b.order;
        bond_order_sum[b.atom2] += b.order;
    }

    let mut pi_demand = vec![0usize; natoms];
    for i in 0..natoms {
        let z = batch.atomic_numbers[i];
        let deg = coordination_numbers[i];
        let bsum = bond_order_sum[i];
        pi_demand[i] = match z {
            6 | 14 => 4usize.saturating_sub(bsum), // C, Si target octet bond sum 4 when sp2/sp
            7 | 15 => {
                // Pyridine/imine/his N with 2 neighbors wants 1 pi bond; sp3/amide N (deg >= 3) has lone pair
                if deg == 2 {
                    3usize.saturating_sub(bsum)
                } else {
                    0
                }
            }
            8 | 16 => {
                // Terminal carbonyl/carboxylate O/S (deg == 1) may accept 1 pi bond
                if deg == 1
                    && bonds
                        .iter()
                        .any(|b| (b.atom1 == i || b.atom2 == i) && b.distance < 1.75)
                {
                    2usize.saturating_sub(bsum)
                } else {
                    0
                }
            }
            _ => 0,
        };
    }

    // Build adjacency list of upgradeable bond indices per atom
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); natoms];
    for (b_idx, b) in bonds.iter().enumerate() {
        if b.order < 3 && pi_demand[b.atom1] > 0 && pi_demand[b.atom2] > 0 {
            adj[b.atom1].push(b_idx);
            adj[b.atom2].push(b_idx);
        }
    }

    // Karp-Sipser matching: prioritize unsaturated atoms with the fewest unsaturated neighbors
    loop {
        let mut best_u: Option<usize> = None;
        let mut best_deg = usize::MAX;
        for u in 0..natoms {
            if pi_demand[u] == 0 {
                continue;
            }
            let cand_count = adj[u]
                .iter()
                .filter(|&&bi| {
                    let b = &bonds[bi];
                    let v = if b.atom1 == u { b.atom2 } else { b.atom1 };
                    b.order < 3 && pi_demand[v] > 0
                })
                .count();
            if cand_count > 0 && cand_count < best_deg {
                best_deg = cand_count;
                best_u = Some(u);
                if cand_count == 1 {
                    break;
                }
            }
        }
        let Some(u) = best_u else {
            break;
        };

        let mut best_edge: Option<(usize, usize)> = None;
        let mut best_v_score = usize::MAX;
        for &bi in &adj[u] {
            let b = &bonds[bi];
            if b.order >= 3 {
                continue;
            }
            let v = if b.atom1 == u { b.atom2 } else { b.atom1 };
            if pi_demand[v] == 0 {
                continue;
            }
            let v_deg = adj[v]
                .iter()
                .filter(|&&bj| {
                    let b2 = &bonds[bj];
                    let w = if b2.atom1 == v { b2.atom2 } else { b2.atom1 };
                    b2.order < 3 && pi_demand[w] > 0
                })
                .count();
            if v_deg < best_v_score {
                best_v_score = v_deg;
                best_edge = Some((bi, v));
            }
        }

        if let Some((bi, v)) = best_edge {
            bonds[bi].order += 1;
            pi_demand[u] -= 1;
            pi_demand[v] -= 1;
        } else {
            pi_demand[u] = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lewis_water() {
        let z = vec![8, 1, 1];
        let coords = vec![[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]];
        let batch = MolecularBatch::new(z, &coords);
        let lewis = construct_lewis_structure(&batch);

        assert_eq!(lewis.bonds.len(), 2, "Water must have 2 O-H bonds");
        assert_eq!(lewis.bonds[0].order, 1);
        assert_eq!(lewis.bonds[1].order, 1);
        assert_eq!(lewis.lone_pairs[0].1, 2, "Oxygen must have 2 lone pairs");
        assert_eq!(lewis.lone_pairs[1].1, 0, "Hydrogen must have 0 lone pairs");
        assert_eq!(lewis.lone_pairs[2].1, 0, "Hydrogen must have 0 lone pairs");
    }

    #[test]
    fn test_lewis_methane() {
        let z = vec![6, 1, 1, 1, 1];
        let r = 1.09;
        let coords = vec![
            [0.0, 0.0, 0.0],
            [r, 0.0, 0.0],
            [-r / 3.0, r * (8.0f64 / 9.0).sqrt(), 0.0],
            [
                -r / 3.0,
                -r * (2.0f64 / 9.0).sqrt(),
                r * (2.0f64 / 3.0).sqrt(),
            ],
            [
                -r / 3.0,
                -r * (2.0f64 / 9.0).sqrt(),
                -r * (2.0f64 / 3.0).sqrt(),
            ],
        ];
        let batch = MolecularBatch::new(z, &coords);
        let lewis = construct_lewis_structure(&batch);

        assert_eq!(lewis.bonds.len(), 4, "Methane must have 4 C-H bonds");
        assert_eq!(lewis.lone_pairs[0].1, 0, "Carbon in CH4 has 0 lone pairs");
    }

    #[test]
    fn test_lewis_disulfide_bond() {
        // Dimethyl disulfide model: CH3 - S - S - CH3
        // S1 at (0, 0, 0), S2 at (2.05, 0, 0)
        let z = vec![16, 16];
        let coords = vec![[0.0, 0.0, 0.0], [2.05, 0.0, 0.0]];
        let batch = MolecularBatch::new(z, &coords);
        let lewis = construct_lewis_structure(&batch);

        assert_eq!(
            lewis.bonds.len(),
            1,
            "Disulfide must form single bond between S atoms"
        );
        assert_eq!(lewis.bonds[0].order, 1);
        assert_eq!(lewis.bonds[0].atom1, 0);
        assert_eq!(lewis.bonds[0].atom2, 1);
    }

    #[test]
    fn test_lewis_heme_iron_nitrogen() {
        // Fe center at (0,0,0) with 4 equatorial pyrrole nitrogens at ~1.98 A
        let z = vec![26, 7, 7, 7, 7];
        let d = 1.98;
        let coords = vec![
            [0.0, 0.0, 0.0],
            [d, 0.0, 0.0],
            [-d, 0.0, 0.0],
            [0.0, d, 0.0],
            [0.0, -d, 0.0],
        ];
        let batch = MolecularBatch::new(z, &coords);
        let lewis = construct_lewis_structure(&batch);

        assert_eq!(
            lewis.coordination_numbers[0], 4,
            "Fe center must have coordination number 4"
        );
        assert_eq!(
            lewis.formal_charges[0], 2,
            "Fe(II) formal oxidation state must be +2"
        );
        assert_eq!(
            lewis.bonds.len(),
            4,
            "Fe must form 4 coordination bonds with porphyrin N"
        );
    }
}
