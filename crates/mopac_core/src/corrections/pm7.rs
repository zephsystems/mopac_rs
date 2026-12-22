//! PM7 EH_plus (OpenMOPAC 23.2.5, Apache-2.0).
//! Differentiate the local nine-site expression, then scatter repeated sites.
use super::d3_data::RCOV;
use crate::{constants::codata2018::*, types::MolecularBatch};
use std::{
    array::from_fn,
    f64::consts::PI,
    ops::{Add, Div, Mul, Sub},
};

#[derive(Clone, Copy)]
struct Dual(f64, [f64; 27]);
fn c(x: f64) -> Dual {
    Dual(x, [0.; 27])
}
impl Dual {
    fn map(self, v: f64, d: f64) -> Self {
        Self(v, self.1.map(|x| x * d))
    }
    fn cos(self) -> Self {
        self.map(self.0.cos(), -self.0.sin())
    }
    fn exp(self) -> Self {
        let y = self.0.exp();
        self.map(y, y)
    }
    fn sq(self) -> Self {
        self * self
    }
    fn sqrt(self) -> Self {
        if self.0 <= 1e-28 {
            return c(0.);
        }
        let y = self.0.sqrt();
        self.map(y, 0.5 / y)
    }
    fn abs(self) -> Self {
        self.map(self.0.abs(), self.0.signum())
    }
    fn max(self, b: Self) -> Self {
        if self.0 >= b.0 { self } else { b }
    }
    fn angle(self) -> Self {
        let x = self.0.clamp(-1., 1.);
        if x.abs() == 1. {
            return c(x.acos());
        }
        self.map(x.acos(), -1. / (1. - x * x).sqrt())
    }
}
impl Add for Dual {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        Self(self.0 + b.0, from_fn(|i| self.1[i] + b.1[i]))
    }
}
impl Sub for Dual {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        Self(self.0 - b.0, from_fn(|i| self.1[i] - b.1[i]))
    }
}
#[allow(clippy::suspicious_arithmetic_impl)]
impl Mul for Dual {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        Self(self.0 * b.0, from_fn(|i| self.1[i] * b.0 + self.0 * b.1[i]))
    }
}
#[allow(clippy::suspicious_arithmetic_impl)]
impl Div for Dual {
    type Output = Self;
    fn div(self, b: Self) -> Self {
        self * b.map(1. / b.0, -1. / (b.0 * b.0))
    }
}
type V = [Dual; 3];
fn sub(a: V, b: V) -> V {
    from_fn(|i| a[i] - b[i])
}
fn dot(a: V, b: V) -> Dual {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn norm(a: V) -> Dual {
    dot(a, a).sqrt()
}
fn cosine(a: V, b: V) -> Dual {
    let d = norm(a) * norm(b);
    if d.0 == 0. {
        return c(1.);
    }
    dot(a, b) / d
}
fn cross(a: V, b: V) -> V {
    from_fn(|i| {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        a[j] * b[k] - a[k] * b[j]
    })
}
fn torsion(a: V, b: V, d: V, e: V) -> Dual {
    let axis = sub(d, b);
    let u = cross(sub(b, a), axis);
    let v = cross(axis, sub(e, d));
    let x = dot(u, v);
    if norm(axis).0 == 0. {
        return c(0.);
    }
    let y = dot(cross(u, v), axis) / norm(axis);
    let den = x.0 * x.0 + y.0 * y.0;
    if den < 1e-28 {
        return c(0.);
    }
    Dual(
        y.0.atan2(x.0),
        from_fn(|i| (x.0 * y.1[i] - y.0 * x.1[i]) / den),
    )
}
fn fold(t: Dual) -> Dual {
    c(PI.copysign(t.0)) - t
}
fn orientation(p: &[V], h: V, n: usize, oxygen: bool, free: bool, donor: bool) -> Option<Dual> {
    let deg = PI / 180.;
    let carbonyl = oxygen && n == 1;
    let mut theta = c(109.48 * deg);
    let mut phi = c(54.74 * deg);
    let mut check = c(0.);
    if carbonyl || (!oxygen && n == 2) {
        theta = c(120. * deg);
        phi = c(0.)
    } else if !oxygen {
        check = fold(torsion(p[2], p[1], p[0], p[3]));
        let factor = c(1.) - check.abs() / c(54.74 * deg);
        theta = theta - factor * c(19.48 * deg);
        phi = phi + factor * c(35.26 * deg);
    }
    let a = cosine(sub(p[1], p[0]), sub(h, p[0])).angle();
    let mut weight = (theta - a).cos();
    if carbonyl {
        weight = weight.max((c(PI) - a).cos())
    }
    if weight.0 <= 0. {
        return None;
    }
    if free {
        return Some(weight);
    }
    let mut t = torsion(p[2], p[1], p[0], h);
    if !carbonyl || t.0.abs() > PI / 2. {
        t = fold(t)
    }
    let pos = (phi - t).cos();
    let neg = (phi + t).cos();
    let mut w = if check.0 < 0. {
        pos
    } else if check.0 > 0. {
        neg
    } else {
        pos.max(neg)
    };
    if carbonyl && norm(sub(h, p[0])).0 > norm(sub(h, p[1])).0 {
        w = c(0.)
    }
    if donor && w.0 < 0. {
        return None;
    }
    Some(weight * w.abs())
}

pub(super) fn evaluate(b: &MolecularBatch, g: &mut [[f64; 3]]) -> f64 {
    let z = &b.atomic_numbers;
    let centers: Vec<_> = (0..b.natoms).filter(|&i| matches!(z[i], 7 | 8)).collect();
    let bonded = |i: usize, j: usize| {
        i != j
            && (1..=94).contains(&z[j])
            && b.distance(i, j) < (RCOV[z[i] as usize - 1] + RCOV[z[j] as usize - 1]) * 4. / 3.
    };
    let neighbors = |i| {
        let mut v: Vec<_> = (0..b.natoms).filter(|&j| bonded(i, j)).collect();
        v.sort_by(|&a, &d| b.distance(i, a).total_cmp(&b.distance(i, d)));
        v.truncate(4);
        v
    };
    let bonds: Vec<_> = centers.iter().map(|&i| neighbors(i)).collect();
    let mut total = 0.;
    for h in (0..b.natoms).filter(|&i| z[i] == 1) {
        for (ia, &a) in centers.iter().enumerate() {
            if b.distance(a, h) > 1.4 {
                continue;
            }
            for (ib, &d) in centers.iter().enumerate() {
                if a == d || b.distance(a, d) > 7. || (d < a && b.distance(d, h) <= 1.4) {
                    continue;
                }
                if b.distance(a, d).powi(2) <= b.distance(a, h).powi(2) + b.distance(d, h).powi(2) {
                    continue;
                }
                let (na, nd) = (&bonds[ia], &bonds[ib]);
                if na.contains(&d) || na.iter().any(|&x| x != h && nd.contains(&x)) {
                    continue;
                }
                let sites = |i, v: &Vec<usize>| {
                    let mut r = v.clone();
                    let far =
                        |x: &usize, y: &usize| b.distance(*y, h).total_cmp(&b.distance(*x, h));
                    r.sort_by(far);
                    if r.len() == 1 {
                        let mut next = neighbors(r[0]);
                        next.sort_by(far);
                        r.push(next.first().copied().unwrap_or(i))
                    }
                    r.resize(3, if bonded(i, h) { h } else { i });
                    [i, r[0], r[1], r[2]]
                };
                let x = sites(a, na);
                let y = sites(d, nd);
                let ids = [x[0], x[1], x[2], x[3], y[0], y[1], y[2], y[3], h];
                let p: [V; 9] = from_fn(|i| {
                    from_fn(|k| {
                        let mut v = c([&b.x, &b.y, &b.z][k][ids[i]]);
                        v.1[3 * i + k] = 1.;
                        v
                    })
                });
                let free = |s: [usize; 4]| s[2] == s[3] || s[3] == h;
                let Some(wa) = orientation(&p[..4], p[8], na.len(), z[a] == 8, free(x), true)
                else {
                    continue;
                };
                let Some(wd) = orientation(&p[4..8], p[8], nd.len(), z[d] == 8, free(y), false)
                else {
                    continue;
                };
                let u = sub(p[0], p[8]);
                let v = sub(p[4], p[8]);
                let r = norm(sub(p[0], p[4]));
                let cos2 = cosine(u, v).sq();
                let mut damp = c(1.)
                    / ((c(1.) + (c(-100.) * (r / c(2.4) - c(1.))).exp())
                        * (c(1.) + (c(10.) * (r / c(7.) - c(1.))).exp()));
                let ra = norm(u);
                let rd = norm(v);
                if (ra.0 - rd.0).abs() > 0.5 {
                    let near = if ra.0 < rd.0 { ra } else { rd };
                    damp = damp / (c(1.) + (c(60.) * (near / c(1.2) - c(1.))).exp());
                }
                let scale = |i: usize| if z[i] == 8 { -0.098822 } else { -0.171271 };
                let mut e = c((scale(a) + scale(d))
                    * 0.5
                    * BOHR_RADIUS_ANGSTROMS.powi(2)
                    * HARTREE_TO_EV
                    * EV_TO_KCAL_MOL)
                    * cos2
                    * (c(1.) - (c(1.) - wa * wd).sq())
                    * damp
                    / r.sq();
                if z[a] == 8 && z[d] == 8 {
                    e = e - c(2.5) * (c(-80.) * (r - c(2.67)).max(c(0.)).sq()).exp() * cos2.sq()
                }
                total += e.0;
                for (i, &id) in ids.iter().enumerate() {
                    for k in 0..3 {
                        g[id][k] += e.1[3 * i + k];
                    }
                }
            }
        }
    }
    total
}
