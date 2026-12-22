//! Molecular D3, OpenMOPAC 23.2.5. Distances in Å, energies in kcal/mol.
use super::d3_data::*;
use crate::{
    constants::codata2018::{BOHR_RADIUS_ANGSTROMS as A, EV_TO_KCAL_MOL, HARTREE_TO_EV},
    types::MolecularBatch,
};

// Little-endian triples (C6, CN_high_Z, CN_low_Z), grouped by triangular pair index.
fn interpolate(k: usize, x: f64, y: f64) -> (f64, f64, f64) {
    let data = include_bytes!("d3_c6.bin");
    let mut sum = [0.; 6];
    let mut fallback = 0.;
    for row in data[24 * OFFSET[k] as usize..24 * OFFSET[k + 1] as usize]
        .as_chunks::<24>()
        .0
    {
        let read = |i: usize| f64::from_le_bytes(row[i..i + 8].try_into().unwrap());
        let c = read(0);
        fallback = c;
        let u = read(8) - x;
        let v = read(16) - y;
        let w = (-4. * (u * u + v * v)).exp();
        for (s, t) in sum.iter_mut().zip([1., c, u, v, c * u, c * v]) {
            *s += w * t;
        }
    }
    let [w, s, u, v, a, b] = sum;
    if w < f64::MIN_POSITIVE {
        return (fallback, 0., 0.);
    }
    let c = s / w;
    (c, 8. * (a - c * u) / w, 8. * (b - c * v) / w)
}

pub(super) fn evaluate(b: &MolecularBatch, bj: bool, g: &mut [[f64; 3]]) -> f64 {
    let mut cn = vec![0.; b.natoms];
    let mut de = cn.clone();
    let mut energy = 0.;
    let pairs = |visit: &mut dyn FnMut(usize, usize, usize, usize, f64, f64, f64)| {
        for i in 0..b.natoms {
            for j in 0..i {
                let (i, j) = if b.atomic_numbers[i] >= b.atomic_numbers[j] {
                    (i, j)
                } else {
                    (j, i)
                };
                let z = b.atomic_numbers[i] as usize;
                let t = b.atomic_numbers[j] as usize;
                if t == 0 || z > 94 {
                    continue;
                }
                let r = b.distance(i, j);
                if r < 1e-10 {
                    continue;
                }
                let rr = (RCOV[z - 1] + RCOV[t - 1]) * 4. / (3. * r);
                let f = 1. / (1. + (16. * (1. - rr)).exp());
                visit(i, j, z, t, r, f, -16. * rr * f * (1. - f) / r);
            }
        }
    };
    pairs(&mut |i, j, _, _, _, f, _| {
        cn[i] += f;
        cn[j] += f;
    });
    let mut add = |i: usize, j: usize, d: f64| {
        for (axis, p) in [&b.x, &b.y, &b.z].iter().enumerate() {
            let v = d * (p[i] - p[j]);
            g[i][axis] += v;
            g[j][axis] -= v;
        }
    };
    pairs(&mut |i, j, z, t, r, _, _| {
        if r > 15. {
            return;
        }
        let k = z * (z - 1) / 2 + t - 1;
        let (c, ci, cj) = interpolate(k, cn[i], cn[j]);
        let scale = -HARTREE_TO_EV * EV_TO_KCAL_MOL;
        let (e, d) = if bj {
            let q = |n: usize| (0.5 * R2R4[n - 1] * (n as f64).sqrt()).sqrt();
            let ratio = 3. * q(z) * q(t);
            let cut = 0.538 * ratio.sqrt() * A + 2.33;
            let mut e = 0.;
            let mut d = 0.;
            for (n, s) in [(6, 1.), (8, 1.009 * ratio)] {
                let den = r.powi(n) + cut.powi(n);
                let term = scale * s * A.powi(n) / den;
                e += term;
                d -= term * n as f64 * r.powi(n - 1) / den;
            }
            (e, d)
        } else {
            // PM6 v_par6(7:10): s6=0.88, alpha=22, rs6=1.18, s8=0.
            let f = 1. / (1. + 6. * (1.18 * R0[k] / r).powi(22));
            let e = scale * 0.88 * f * (A / r).powi(6);
            (e, e * (22. * (1. - f) - 6.) / r)
        };
        energy += c * e;
        de[i] += ci * e;
        de[j] += cj * e;
        add(i, j, c * d / r);
    });
    // Reverse accumulation of the coordination contribution, including distant atoms.
    pairs(&mut |i, j, _, _, r, _, df| add(i, j, (de[i] + de[j]) * df / r));
    energy
}
