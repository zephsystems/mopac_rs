//! Pure-Rust compact MLP initial density-matrix predictor (`LocalNeuralPredictor`)
//! with $\mathrm{Cl}(3,0)$ versor frame rotation ($P_{\text{local}} \to P_{\text{global}}$).
//!
//! Licensed under the Apache License, Version 2.0 (the "License").
//!
//! # Architecture
//! * **Zero PyTorch / libtorch in `mopac-rs`:** Only compact binary weights (`f32` or `f64`,
//!   format magic `"MMLG"`, v1) exported from Python (`mopac_py` + PyTorch) are loaded at runtime.
//! * **Strict $SO(3)$ Equivariance:** Each atom $A$ and pair $(A, B)$ constructs a smooth
//!   canonical right-handed local triad using [`versorc_math::rotor_basis::Cl3Rotor`] (when
//!   compiled with `--features versor`, or a Gram-Schmidt fallback otherwise), evaluates
//!   $C^\infty$ species-resolved $SO(3)$-invariant descriptors projected onto that triad,
//!   predicts $P_{\text{local}}$ in parallel with `rayon`, and rotates
//!   $P_{\text{local}} \to P_{\text{global}} = U_A^T P_{\text{local}} U_B$ across $s, p, d$ shells.
//! * **Direct & Residual Extended-Lagrangian Modes (`NeuralGuessMode`):**
//!   - [`NeuralGuessMode::Direct`]: standalone geometry-only guess $P_{\text{guess}} = P_{\text{ML}}(\mathbf{r}_t)$.
//!   - [`NeuralGuessMode::ResidualXlK3`] / [`NeuralGuessMode::ResidualXlK5`]: control-variate
//!     Extended-Lagrangian propagation $P_{\text{guess}}(t) = P_{\text{ML}}(\mathbf{r}_t) + R_{\text{aux}}(t)$,
//!     where $P_{\text{ML}}(\mathbf{r}_t)$ predicts the instantaneous local bonded/rotational
//!     electronic response (99.8% of $\Delta P$ in 0.5 fs) with zero time-lag, while Niklasson
//!     XL-BOMD propagates only the ultra-smooth residual $R(t) = P^{\text{SCF}}(t) - P_{\text{ML}}(\mathbf{r}_t)$
//!     (preserving the exact long-range tail $r \ge R_c$ and time-reversibility).

use crate::md::predictor::{
    DensityExtrapolation, DensityPredictor, XlBomdPredictor, mcweeny_purify_into,
};
use crate::types::{AlignedMatrix, MolecularBatch, ScfWorkspace};
use rayon::prelude::*;
use std::io::{self, ErrorKind};
use std::path::Path;

/// Binary magic header for `mopac-rs` ML density-guess weight files (`MMLG` = Mopac ML Guess).
pub const MMLG_MAGIC: &[u8; 4] = b"MMLG";
/// Binary weight file format version.
pub const MMLG_VERSION: u32 = 1;

/// Fixed input feature dimension for the species-resolved on-site local environment descriptor.
pub const ONSITE_DESCRIPTOR_DIM: usize = 48;
/// Fixed output dimension for the symmetric upper triangle of a padded $9 \times 9$ local on-site block.
pub const ONSITE_OUTPUT_DIM: usize = 45;
/// Fixed input feature dimension for the species-resolved two-center pair descriptor.
pub const PAIR_DESCRIPTOR_DIM: usize = 48;
/// Fixed output dimension for the padded $9 \times 9$ local pair block $P_{\text{local}}^{(AB)}$.
pub const PAIR_OUTPUT_DIM: usize = 81;

/// Operating mode of [`LocalNeuralPredictor`] across BOMD steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NeuralGuessMode {
    /// Pure geometry-conditioned prediction $P_{\text{guess}}(t) = P_{\text{ML}}(\mathbf{r}_t)$
    /// with zero dynamical history (ideal for single-point / cold geometries).
    Direct,
    /// Control-variate warm delta: $P_{\text{guess}}(t) = P_{\text{ML}}(\mathbf{r}_t) + [P^{\text{SCF}}(t-\Delta t) - P_{\text{ML}}(\mathbf{r}_{t-\Delta t})]$.
    ResidualWarm,
    /// Control-variate Niklasson XL-BOMD ($K=3$) on the residual $R = P^{\text{SCF}} - P_{\text{ML}}(\mathbf{r})$:
    /// $P_{\text{guess}}(t) = P_{\text{ML}}(\mathbf{r}_t) + R_{\text{aux}}^{(K=3)}(t)$.
    ResidualXlK3,
    /// Control-variate Niklasson XL-BOMD ($K=5$) on the residual $R = P^{\text{SCF}} - P_{\text{ML}}(\mathbf{r})$:
    /// $P_{\text{guess}}(t) = P_{\text{ML}}(\mathbf{r}_t) + R_{\text{aux}}^{(K=5)}(t)$.
    ResidualXlK5,
}

/// Floating-point storage precision inside `.mmlg` binary weight files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MlpPrecision {
    /// 32-bit IEEE 754 little-endian floats (compact weights exported from PyTorch `float32`).
    F32 = 1,
    /// 64-bit IEEE 754 little-endian floats (full double precision).
    F64 = 2,
}

impl MlpPrecision {
    fn from_u8(v: u8) -> io::Result<Self> {
        match v {
            1 => Ok(Self::F32),
            2 => Ok(Self::F64),
            _ => Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("Unknown MlpPrecision tag: {v}"),
            )),
        }
    }
}

/// Element-wise layer activation function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MlpActivation {
    Linear = 0,
    ReLU = 1,
    Tanh = 2,
    SiLU = 3,
}

impl MlpActivation {
    fn from_u8(v: u8) -> io::Result<Self> {
        match v {
            0 => Ok(Self::Linear),
            1 => Ok(Self::ReLU),
            2 => Ok(Self::Tanh),
            3 => Ok(Self::SiLU),
            _ => Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("Unknown MlpActivation tag: {v}"),
            )),
        }
    }

    #[inline(always)]
    fn apply(self, x: f64) -> f64 {
        match self {
            Self::Linear => x,
            Self::ReLU => x.max(0.0),
            Self::Tanh => x.tanh(),
            Self::SiLU => x / (1.0 + (-x).exp()),
        }
    }
}

/// Single dense affine layer $y = \sigma(W x + b)$ with row-major weights `[out_dim, in_dim]`.
#[derive(Debug, Clone, PartialEq)]
pub struct MlpLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    pub activation: MlpActivation,
    /// Row-major weights of length `out_dim * in_dim`.
    pub weights: Vec<f64>,
    /// Bias vector of length `out_dim`.
    pub biases: Vec<f64>,
}

impl MlpLayer {
    /// Create and validate a dense layer.
    pub fn new(
        in_dim: usize,
        out_dim: usize,
        activation: MlpActivation,
        weights: Vec<f64>,
        biases: Vec<f64>,
    ) -> io::Result<Self> {
        if in_dim == 0 || out_dim == 0 {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "MLP layer dimensions must be non-zero",
            ));
        }
        if weights.len() != out_dim * in_dim {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                format!(
                    "Expected {} weights for {}x{} layer, got {}",
                    out_dim * in_dim,
                    out_dim,
                    in_dim,
                    weights.len()
                ),
            ));
        }
        if biases.len() != out_dim {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                format!("Expected {out_dim} biases, got {}", biases.len()),
            ));
        }
        Ok(Self {
            in_dim,
            out_dim,
            activation,
            weights,
            biases,
        })
    }

    #[inline]
    fn forward(&self, input: &[f64], output: &mut [f64]) {
        debug_assert_eq!(input.len(), self.in_dim);
        debug_assert_eq!(output.len(), self.out_dim);
        let in_dim = self.in_dim;
        for (o, out_val) in output.iter_mut().enumerate().take(self.out_dim) {
            let row = &self.weights[o * in_dim..(o + 1) * in_dim];
            let mut acc = self.biases[o];
            for i in 0..in_dim {
                acc += row[i] * input[i];
            }
            *out_val = self.activation.apply(acc);
        }
    }
}

/// Compact pure-Rust Multilayer Perceptron for predicting local density blocks.
///
/// # Binary Format (`MMLG` v1, little-endian)
/// - `0..4`: Magic `b"MMLG"`
/// - `4..8`: Version `u32` (`1`)
/// - `8`: Precision tag `u8` (`1 = f32`, `2 = f64`)
/// - `9..12`: Reserved padding (`[0, 0, 0]`)
/// - `12..16`: Layer count `L: u32`
/// - For each layer `0..L`:
///   - `in_dim: u32`, `out_dim: u32`, `activation: u8`, `pad: [u8; 3]`
///   - `weights`: `out_dim * in_dim` little-endian `f32` or `f64`
///   - `biases`: `out_dim` little-endian `f32` or `f64`
#[derive(Debug, Clone, PartialEq)]
pub struct LocalDensityMlp {
    layers: Vec<MlpLayer>,
    max_width: usize,
}

impl LocalDensityMlp {
    /// Construct and validate a multi-layer perceptron from ordered layers.
    pub fn new(layers: Vec<MlpLayer>) -> io::Result<Self> {
        if layers.is_empty() {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "LocalDensityMlp requires at least one layer",
            ));
        }
        let mut max_width = layers[0].in_dim;
        for pair in layers.windows(2) {
            if pair[0].out_dim != pair[1].in_dim {
                return Err(io::Error::new(
                    ErrorKind::InvalidInput,
                    format!(
                        "Layer dimension mismatch: {} -> {}",
                        pair[0].out_dim, pair[1].in_dim
                    ),
                ));
            }
        }
        for l in &layers {
            max_width = max_width.max(l.in_dim).max(l.out_dim);
        }
        Ok(Self { layers, max_width })
    }

    #[inline]
    pub fn input_dim(&self) -> usize {
        self.layers[0].in_dim
    }

    #[inline]
    pub fn output_dim(&self) -> usize {
        self.layers[self.layers.len() - 1].out_dim
    }

    #[inline]
    pub fn layers(&self) -> &[MlpLayer] {
        &self.layers
    }

    /// Zero-allocation forward pass using caller-provided scratch buffers.
    pub fn forward_into(
        &self,
        input: &[f64],
        scratch_a: &mut Vec<f64>,
        scratch_b: &mut Vec<f64>,
        output: &mut [f64],
    ) {
        debug_assert_eq!(input.len(), self.input_dim());
        debug_assert_eq!(output.len(), self.output_dim());
        if self.layers.len() == 1 {
            self.layers[0].forward(input, output);
            return;
        }
        if scratch_a.len() < self.max_width {
            scratch_a.resize(self.max_width, 0.0);
        }
        if scratch_b.len() < self.max_width {
            scratch_b.resize(self.max_width, 0.0);
        }

        let last_idx = self.layers.len() - 1;
        self.layers[0].forward(input, &mut scratch_a[..self.layers[0].out_dim]);
        let mut src_is_a = true;

        for layer in &self.layers[1..last_idx] {
            if src_is_a {
                layer.forward(&scratch_a[..layer.in_dim], &mut scratch_b[..layer.out_dim]);
            } else {
                layer.forward(&scratch_b[..layer.in_dim], &mut scratch_a[..layer.out_dim]);
            }
            src_is_a = !src_is_a;
        }

        let last = &self.layers[last_idx];
        if src_is_a {
            last.forward(&scratch_a[..last.in_dim], output);
        } else {
            last.forward(&scratch_b[..last.in_dim], output);
        }
    }

    /// Serialize weights to the compact `.mmlg` v1 binary format (`f32` or `f64`).
    pub fn to_bytes(&self, precision: MlpPrecision) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(MMLG_MAGIC);
        buf.extend_from_slice(&MMLG_VERSION.to_le_bytes());
        buf.push(precision as u8);
        buf.extend_from_slice(&[0u8; 3]);
        buf.extend_from_slice(&(self.layers.len() as u32).to_le_bytes());

        for layer in &self.layers {
            buf.extend_from_slice(&(layer.in_dim as u32).to_le_bytes());
            buf.extend_from_slice(&(layer.out_dim as u32).to_le_bytes());
            buf.push(layer.activation as u8);
            buf.extend_from_slice(&[0u8; 3]);
            match precision {
                MlpPrecision::F32 => {
                    for &w in &layer.weights {
                        buf.extend_from_slice(&(w as f32).to_le_bytes());
                    }
                    for &b in &layer.biases {
                        buf.extend_from_slice(&(b as f32).to_le_bytes());
                    }
                }
                MlpPrecision::F64 => {
                    for &w in &layer.weights {
                        buf.extend_from_slice(&w.to_le_bytes());
                    }
                    for &b in &layer.biases {
                        buf.extend_from_slice(&b.to_le_bytes());
                    }
                }
            }
        }
        buf
    }

    /// Deserialize a `LocalDensityMlp` from `.mmlg` v1 binary bytes.
    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        let mut cursor = 0usize;
        let read_exact = |cur: &mut usize, n: usize| -> io::Result<&[u8]> {
            if *cur + n > bytes.len() {
                return Err(io::Error::new(
                    ErrorKind::UnexpectedEof,
                    "Truncated MMLG binary weight buffer",
                ));
            }
            let slice = &bytes[*cur..*cur + n];
            *cur += n;
            Ok(slice)
        };

        let magic = read_exact(&mut cursor, 4)?;
        if magic != MMLG_MAGIC {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "Invalid MMLG magic header",
            ));
        }
        let version = u32::from_le_bytes(read_exact(&mut cursor, 4)?.try_into().unwrap());
        if version != MMLG_VERSION {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("Unsupported MMLG version: {version}"),
            ));
        }
        let precision = MlpPrecision::from_u8(read_exact(&mut cursor, 1)?[0])?;
        let _pad = read_exact(&mut cursor, 3)?;
        let num_layers =
            u32::from_le_bytes(read_exact(&mut cursor, 4)?.try_into().unwrap()) as usize;
        if num_layers == 0 || num_layers > 64 {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("Invalid layer count in MMLG file: {num_layers}"),
            ));
        }

        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let in_dim =
                u32::from_le_bytes(read_exact(&mut cursor, 4)?.try_into().unwrap()) as usize;
            let out_dim =
                u32::from_le_bytes(read_exact(&mut cursor, 4)?.try_into().unwrap()) as usize;
            let activation = MlpActivation::from_u8(read_exact(&mut cursor, 1)?[0])?;
            let _lpad = read_exact(&mut cursor, 3)?;

            let n_weights = in_dim.checked_mul(out_dim).ok_or_else(|| {
                io::Error::new(ErrorKind::InvalidData, "Layer weight size overflow")
            })?;
            let mut weights = Vec::with_capacity(n_weights);
            let mut biases = Vec::with_capacity(out_dim);

            match precision {
                MlpPrecision::F32 => {
                    for _ in 0..n_weights {
                        let v = f32::from_le_bytes(read_exact(&mut cursor, 4)?.try_into().unwrap());
                        weights.push(v as f64);
                    }
                    for _ in 0..out_dim {
                        let v = f32::from_le_bytes(read_exact(&mut cursor, 4)?.try_into().unwrap());
                        biases.push(v as f64);
                    }
                }
                MlpPrecision::F64 => {
                    for _ in 0..n_weights {
                        let v = f64::from_le_bytes(read_exact(&mut cursor, 8)?.try_into().unwrap());
                        weights.push(v);
                    }
                    for _ in 0..out_dim {
                        let v = f64::from_le_bytes(read_exact(&mut cursor, 8)?.try_into().unwrap());
                        biases.push(v);
                    }
                }
            }
            layers.push(MlpLayer::new(in_dim, out_dim, activation, weights, biases)?);
        }

        Self::new(layers)
    }

    /// Load a `LocalDensityMlp` directly from a binary `.mmlg` file on disk.
    pub fn from_file<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let bytes = std::fs::read(path)?;
        Self::from_bytes(&bytes)
    }
}

/// Orthogonal local-to-global orbital transformation frame for $s$ ($1$), $p$ ($3$), and $d$ ($5$)
/// shells built from a right-handed 3D triad `(e1', e2', e3')` via `Cl3Rotor` (`--features versor`).
#[derive(Debug, Clone, Copy)]
pub struct OrbitalFrame {
    /// Rotated orthonormal axes `[e1', e2', e3']` = $3 \times 3$ p-orbital rotation $U_p$.
    pub p: [[f64; 3]; 3],
    /// $5 \times 5$ real spherical-harmonic d-orbital rotation $U_d$ in `[dx2-y2, dxz, dz2, dyz, dxy]` order.
    pub d: [[f64; 5]; 5],
}

impl OrbitalFrame {
    /// Identity orbital frame ($U_p = I_3, U_d = I_5$).
    pub const IDENTITY: Self = Self {
        p: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        d: [
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0],
        ],
    };

    /// Construct a right-handed canonical orbital frame whose local $z'$-axis aligns with `primary_dir`
    /// and whose local $x'$-axis aligns with the transverse component of `secondary_ref`.
    #[cfg(feature = "versor")]
    pub fn from_axes(primary_dir: [f64; 3], secondary_ref: [f64; 3]) -> Self {
        use versorc_math::rotor_basis::Cl3Rotor;

        let n1 = (primary_dir[0] * primary_dir[0]
            + primary_dir[1] * primary_dir[1]
            + primary_dir[2] * primary_dir[2])
            .sqrt();
        if n1 < 1e-12 {
            return Self::IDENTITY;
        }
        let uz = [
            primary_dir[0] / n1,
            primary_dir[1] / n1,
            primary_dir[2] / n1,
        ];

        let r_tilt = Cl3Rotor::align_z_to_unit_vec(uz[0], uz[1], uz[2]);
        let [t1, t2, _t3] = r_tilt.to_basis_vectors();

        let px = secondary_ref[0] * t1[0] + secondary_ref[1] * t1[1] + secondary_ref[2] * t1[2];
        let py = secondary_ref[0] * t2[0] + secondary_ref[1] * t2[1] + secondary_ref[2] * t2[2];
        let p_norm = (px * px + py * py).sqrt();

        let r_total = if p_norm > 1e-12 {
            let c_phi = (px / p_norm).clamp(-1.0, 1.0);
            let s_phi = (py / p_norm).clamp(-1.0, 1.0);
            let (cos_half, sin_half) = if c_phi >= 0.0 {
                let ch = (0.5 * (1.0 + c_phi)).sqrt();
                let sh = if ch > 1e-15 { s_phi / (2.0 * ch) } else { 0.0 };
                (ch, sh)
            } else {
                let sh_mag = (0.5 * (1.0 - c_phi)).sqrt();
                let sh = if s_phi >= 0.0 { sh_mag } else { -sh_mag };
                let ch = if sh_mag > 1e-15 {
                    (s_phi / (2.0 * sh)).abs()
                } else {
                    0.0
                };
                (ch, sh)
            };
            let r_twist = Cl3Rotor {
                s: cos_half,
                b23: 0.0,
                b31: 0.0,
                b12: -sin_half,
            };
            let mut composed = r_tilt.compose(&r_twist);
            composed.renormalize();
            composed
        } else {
            r_tilt
        };

        let p = r_total.to_basis_vectors();
        let d_mopac = r_total.to_d_orbital_matrix();
        let d = [d_mopac[3], d_mopac[1], d_mopac[0], d_mopac[2], d_mopac[4]];
        Self { p, d }
    }

    /// Fallback canonical orbital frame without `versorc-math` (Gram-Schmidt + algebraic $L=2$).
    #[cfg(not(feature = "versor"))]
    pub fn from_axes(primary_dir: [f64; 3], secondary_ref: [f64; 3]) -> Self {
        let n1 = (primary_dir[0] * primary_dir[0]
            + primary_dir[1] * primary_dir[1]
            + primary_dir[2] * primary_dir[2])
            .sqrt();
        if n1 < 1e-12 {
            return Self::IDENTITY;
        }
        let z = [
            primary_dir[0] / n1,
            primary_dir[1] / n1,
            primary_dir[2] / n1,
        ];

        let dot = secondary_ref[0] * z[0] + secondary_ref[1] * z[1] + secondary_ref[2] * z[2];
        let mut x = [
            secondary_ref[0] - dot * z[0],
            secondary_ref[1] - dot * z[1],
            secondary_ref[2] - dot * z[2],
        ];
        let mut nx = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
        if nx < 1e-12 {
            let fallback = if z[0].abs() < 0.9 {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 1.0, 0.0]
            };
            let d2 = fallback[0] * z[0] + fallback[1] * z[1] + fallback[2] * z[2];
            x = [
                fallback[0] - d2 * z[0],
                fallback[1] - d2 * z[1],
                fallback[2] - d2 * z[2],
            ];
            nx = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
        }
        x = [x[0] / nx, x[1] / nx, x[2] / nx];
        let y = [
            z[1] * x[2] - z[2] * x[1],
            z[2] * x[0] - z[0] * x[2],
            z[0] * x[1] - z[1] * x[0],
        ];

        let d = d_matrix_from_xyz(x, y, z);
        Self { p: [x, y, z], d }
    }

    /// Build the full $n \times n$ block-diagonal orthogonal matrix $U$ ($n \in \{1, 4, 9\}$).
    #[inline]
    pub fn orbital_matrix(&self, norb: usize) -> [[f64; 9]; 9] {
        let mut u = [[0.0f64; 9]; 9];
        u[0][0] = 1.0;
        if norb >= 4 {
            for r in 0..3 {
                for c in 0..3 {
                    u[1 + r][1 + c] = self.p[r][c];
                }
            }
        }
        if norb >= 9 {
            for r in 0..5 {
                for c in 0..5 {
                    u[4 + r][4 + c] = self.d[r][c];
                }
            }
        }
        u
    }
}

#[cfg(not(feature = "versor"))]
fn d_matrix_from_xyz(x: [f64; 3], y: [f64; 3], z: [f64; 3]) -> [[f64; 5]; 5] {
    const SQ3: f64 = 1.7320508075688772;
    const PT5_SQ3: f64 = 0.8660254037844386;
    const TWO_INV_SQ3: f64 = 1.1547005383792517;

    let z00 = z[0] * z[0];
    let z11 = z[1] * z[1];
    let z22 = z[2] * z[2];
    let x00 = x[0] * x[0];
    let x11 = x[1] * x[1];
    let x22 = x[2] * x[2];
    let y00 = y[0] * y[0];
    let y11 = y[1] * y[1];
    let y22 = y[2] * y[2];

    let row_dz2 = [
        PT5_SQ3 * (z00 - z11),
        SQ3 * z[0] * z[2],
        z22 - 0.5 * (z00 + z11),
        SQ3 * z[1] * z[2],
        SQ3 * z[0] * z[1],
    ];
    let row_dxz = [
        x[0] * z[0] - x[1] * z[1],
        x[0] * z[2] + x[2] * z[0],
        TWO_INV_SQ3 * (x[2] * z[2] - 0.5 * (x[0] * z[0] + x[1] * z[1])),
        x[1] * z[2] + x[2] * z[1],
        x[0] * z[1] + x[1] * z[0],
    ];
    let row_dyz = [
        y[0] * z[0] - y[1] * z[1],
        y[0] * z[2] + y[2] * z[0],
        TWO_INV_SQ3 * (y[2] * z[2] - 0.5 * (y[0] * z[0] + y[1] * z[1])),
        y[1] * z[2] + y[2] * z[1],
        y[0] * z[1] + y[1] * z[0],
    ];
    let row_dx2y2 = [
        0.5 * ((x00 - x11) - (y00 - y11)),
        x[0] * x[2] - y[0] * y[2],
        PT5_SQ3 * (x22 - y22),
        x[1] * x[2] - y[1] * y[2],
        x[0] * x[1] - y[0] * y[1],
    ];
    let row_dxy = [
        x[0] * y[0] - x[1] * y[1],
        x[0] * y[2] + x[2] * y[0],
        TWO_INV_SQ3 * (x[2] * y[2] - 0.5 * (x[0] * y[0] + x[1] * y[1])),
        x[1] * y[2] + x[2] * y[1],
        x[0] * y[1] + x[1] * y[0],
    ];
    [row_dx2y2, row_dxz, row_dz2, row_dyz, row_dxy]
}

/// Rotate a local density subblock $P_{\text{local}}^{(AB)}$ (`norb_a x norb_b`) into the
/// global Cartesian molecular basis: $P_{\text{global}}^{(AB)} = U_A^T P_{\text{local}}^{(AB)} U_B$.
pub fn rotate_local_block_to_global(
    frame_a: &OrbitalFrame,
    frame_b: &OrbitalFrame,
    norb_a: usize,
    norb_b: usize,
    p_local: &[[f64; 9]; 9],
) -> [[f64; 9]; 9] {
    let ua = frame_a.orbital_matrix(norb_a);
    let ub = frame_b.orbital_matrix(norb_b);
    let mut tmp = [[0.0f64; 9]; 9];
    for g_a in 0..norb_a {
        for l_b in 0..norb_b {
            let mut sum = 0.0;
            for l_a in 0..norb_a {
                sum += ua[l_a][g_a] * p_local[l_a][l_b];
            }
            tmp[g_a][l_b] = sum;
        }
    }
    let mut out = [[0.0f64; 9]; 9];
    for g_a in 0..norb_a {
        for g_b in 0..norb_b {
            let mut sum = 0.0;
            for l_b in 0..norb_b {
                sum += tmp[g_a][l_b] * ub[l_b][g_b];
            }
            out[g_a][g_b] = sum;
        }
    }
    out
}

/// Rotate a global Cartesian density subblock $P_{\text{global}}^{(AB)}$ into the canonical
/// local frame: $P_{\text{local}}^{(AB)} = U_A P_{\text{global}}^{(AB)} U_B^T$.
pub fn rotate_global_block_to_local(
    frame_a: &OrbitalFrame,
    frame_b: &OrbitalFrame,
    norb_a: usize,
    norb_b: usize,
    p_global: &[[f64; 9]; 9],
) -> [[f64; 9]; 9] {
    let ua = frame_a.orbital_matrix(norb_a);
    let ub = frame_b.orbital_matrix(norb_b);
    let mut tmp = [[0.0f64; 9]; 9];
    for l_a in 0..norb_a {
        for g_b in 0..norb_b {
            let mut sum = 0.0;
            for g_a in 0..norb_a {
                sum += ua[l_a][g_a] * p_global[g_a][g_b];
            }
            tmp[l_a][g_b] = sum;
        }
    }
    let mut out = [[0.0f64; 9]; 9];
    for l_a in 0..norb_a {
        for l_b in 0..norb_b {
            let mut sum = 0.0;
            for g_b in 0..norb_b {
                sum += tmp[l_a][g_b] * ub[l_b][g_b];
            }
            out[l_a][l_b] = sum;
        }
    }
    out
}

#[inline]
fn smooth_cutoff(r: f64, rc: f64) -> f64 {
    if r >= rc || r <= 1e-12 {
        0.0
    } else {
        0.5 * (1.0 + (std::f64::consts::PI * r / rc).cos())
    }
}

#[inline]
fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn species_channel(z: u8) -> usize {
    match z {
        1 => 0,     // H
        6 => 1,     // C
        7 | 8 => 2, // N, O
        _ => 3,     // S and heavier elements
    }
}

#[inline]
fn encode_element_6(z: u8, dst: &mut [f64]) {
    dst[0] = (z == 1) as u8 as f64;
    dst[1] = (z == 6) as u8 as f64;
    dst[2] = (z == 7) as u8 as f64;
    dst[3] = (z == 8) as u8 as f64;
    dst[4] = (z == 16) as u8 as f64;
    dst[5] = (z as f64) / 20.0;
}

/// Build an $SO(3)$-covariant canonical orbital frame for atom `a` from its local neighbors.
pub fn build_atom_canonical_frame(batch: &MolecularBatch, a: usize, cutoff: f64) -> OrbitalFrame {
    let natoms = batch.natoms;
    let mut w1 = [0.0f64; 3];
    let mut w2 = [0.0f64; 3];

    let mut best_r = f64::INFINITY;
    let mut best_u = [0.0, 0.0, 1.0];

    for k in 0..natoms {
        if k == a {
            continue;
        }
        let dx = batch.x[k] - batch.x[a];
        let dy = batch.y[k] - batch.y[a];
        let dz = batch.z[k] - batch.z[a];
        let r2 = dx * dx + dy * dy + dz * dz;
        if r2 < 1e-24 {
            continue;
        }
        let r = r2.sqrt();
        if r < best_r {
            best_r = r;
            best_u = [dx / r, dy / r, dz / r];
        }
        let fc = smooth_cutoff(r, cutoff);
        if fc <= 0.0 {
            continue;
        }
        let z_w = (batch.atomic_numbers[k] as f64) + 0.5;
        let f1 = fc * z_w / (r2 * r);
        let f2 = f1 / r;
        w1[0] += f1 * dx;
        w1[1] += f1 * dy;
        w1[2] += f1 * dz;
        w2[0] += f2 * dx;
        w2[1] += f2 * dy;
        w2[2] += f2 * dz;
    }

    let primary = if norm3(w1) > 1e-8 { w1 } else { best_u };
    let n_p = norm3(primary);
    let uz = if n_p > 1e-12 {
        [primary[0] / n_p, primary[1] / n_p, primary[2] / n_p]
    } else {
        return OrbitalFrame::IDENTITY;
    };

    let secondary = if norm3(cross3(uz, w2)) > 1e-8 * norm3(w2).max(1.0) {
        w2
    } else {
        let mut best_sec = [0.0f64; 3];
        let mut best_score = 0.0f64;
        for k in 0..natoms {
            if k == a {
                continue;
            }
            let dx = batch.x[k] - batch.x[a];
            let dy = batch.y[k] - batch.y[a];
            let dz = batch.z[k] - batch.z[a];
            let r = (dx * dx + dy * dy + dz * dz).sqrt();
            if r < 1e-12 || r >= cutoff {
                continue;
            }
            let u = [dx / r, dy / r, dz / r];
            let score = norm3(cross3(uz, u)) * smooth_cutoff(r, cutoff) / r;
            if score > best_score {
                best_score = score;
                best_sec = u;
            }
        }
        best_sec
    };

    OrbitalFrame::from_axes(uz, secondary)
}

/// Build an $SO(3)$-covariant canonical pair orbital frame with local $z'$-axis along $\mathbf{r}_B - \mathbf{r}_A$.
pub fn build_pair_canonical_frame(
    batch: &MolecularBatch,
    a: usize,
    b: usize,
    cutoff: f64,
) -> OrbitalFrame {
    let dx_ab = batch.x[b] - batch.x[a];
    let dy_ab = batch.y[b] - batch.y[a];
    let dz_ab = batch.z[b] - batch.z[a];
    let r_ab = (dx_ab * dx_ab + dy_ab * dy_ab + dz_ab * dz_ab).sqrt();
    if r_ab < 1e-12 {
        return OrbitalFrame::IDENTITY;
    }
    let uz = [dx_ab / r_ab, dy_ab / r_ab, dz_ab / r_ab];

    let mut env = [0.0f64; 3];
    for k in 0..batch.natoms {
        if k == a || k == b {
            continue;
        }
        let z_w = (batch.atomic_numbers[k] as f64) + 0.5;
        for &(center, sign) in &[(a, 1.0), (b, 0.75)] {
            let dx = batch.x[k] - batch.x[center];
            let dy = batch.y[k] - batch.y[center];
            let dz = batch.z[k] - batch.z[center];
            let r2 = dx * dx + dy * dy + dz * dz;
            if r2 < 1e-24 {
                continue;
            }
            let r = r2.sqrt();
            let fc = smooth_cutoff(r, cutoff);
            if fc > 0.0 {
                let w = sign * fc * z_w / (r2 * r);
                env[0] += w * dx;
                env[1] += w * dy;
                env[2] += w * dz;
            }
        }
    }

    let secondary = if norm3(cross3(uz, env)) > 1e-8 {
        env
    } else {
        let mut best_sec = [0.0f64; 3];
        let mut best_score = 0.0f64;
        for k in 0..batch.natoms {
            if k == a || k == b {
                continue;
            }
            let dx = batch.x[k] - batch.x[a];
            let dy = batch.y[k] - batch.y[a];
            let dz = batch.z[k] - batch.z[a];
            let r = (dx * dx + dy * dy + dz * dz).sqrt();
            if r < 1e-12 || r >= cutoff {
                continue;
            }
            let u = [dx / r, dy / r, dz / r];
            let score = norm3(cross3(uz, u)) * smooth_cutoff(r, cutoff) / r;
            if score > best_score {
                best_score = score;
                best_sec = u;
            }
        }
        best_sec
    };

    OrbitalFrame::from_axes(uz, secondary)
}

const ONSITE_RADIAL_8: [f64; 8] = [0.95, 1.25, 1.55, 1.90, 2.35, 2.90, 3.60, 4.30];
const SPECIES_RADIAL_3: [f64; 3] = [1.05, 1.48, 2.08];
const PAIR_RADIAL_12: [f64; 12] = [
    0.85, 1.05, 1.25, 1.45, 1.65, 1.90, 2.20, 2.55, 2.95, 3.40, 3.90, 4.35,
];
const RADIAL_ETA: f64 = 5.0;

/// Compute the 48-element $C^\infty$ species-resolved, strictly $SO(3)$-invariant on-site descriptor.
pub fn compute_onsite_descriptor(
    batch: &MolecularBatch,
    a: usize,
    frame: &OrbitalFrame,
    cutoff: f64,
) -> [f64; ONSITE_DESCRIPTOR_DIM] {
    let mut desc = [0.0f64; ONSITE_DESCRIPTOR_DIM];
    encode_element_6(batch.atomic_numbers[a], &mut desc[0..6]);
    desc[6] = (batch.basis_types[a].num_orbitals() as f64) / 9.0;

    let [e1, e2, e3] = frame.p;
    let mut sp_dip = [[0.0f64; 3]; 4];
    let mut quad = [0.0f64; 6];
    let mut coord_num = 0.0;
    let mut z_coord = 0.0;
    let mut coulomb_env = 0.0;

    for k in 0..batch.natoms {
        if k == a {
            continue;
        }
        let dx = batch.x[k] - batch.x[a];
        let dy = batch.y[k] - batch.y[a];
        let dz = batch.z[k] - batch.z[a];
        let r2 = dx * dx + dy * dy + dz * dz;
        if r2 >= cutoff * cutoff || r2 < 1e-24 {
            continue;
        }
        let r = r2.sqrt();
        let fc = smooth_cutoff(r, cutoff);
        if fc <= 0.0 {
            continue;
        }
        let zk_u8 = batch.atomic_numbers[k];
        let zk = zk_u8 as f64;
        let ch = species_channel(zk_u8);

        coord_num += fc;
        z_coord += fc * (zk / 10.0);
        coulomb_env += fc * (zk / 10.0) / r;

        // [7..15]: 8 total radial Gaussians
        for (idx, &rk) in ONSITE_RADIAL_8.iter().enumerate() {
            let dr = r - rk;
            desc[7 + idx] += (-RADIAL_ETA * dr * dr).exp() * fc;
        }
        // [15..27]: 4 species x 3 covalent/short-range radial Gaussians
        for (idx, &rk) in SPECIES_RADIAL_3.iter().enumerate() {
            let dr = r - rk;
            desc[15 + ch * 3 + idx] += (-RADIAL_ETA * dr * dr).exp() * fc;
        }

        // Local-frame directional projections (strictly SO(3)-invariant)
        let inv_r = 1.0 / r;
        let ux = (dx * e1[0] + dy * e1[1] + dz * e1[2]) * inv_r;
        let uy = (dx * e2[0] + dy * e2[1] + dz * e2[2]) * inv_r;
        let uz = (dx * e3[0] + dy * e3[1] + dz * e3[2]) * inv_r;

        let w_sp = fc / r2;
        sp_dip[ch][0] += w_sp * ux;
        sp_dip[ch][1] += w_sp * uy;
        sp_dip[ch][2] += w_sp * uz;

        let w_q = fc * (zk + 0.5) / (r2 * 10.0);
        quad[0] += w_q * ux * ux;
        quad[1] += w_q * uy * uy;
        quad[2] += w_q * uz * uz;
        quad[3] += w_q * ux * uy;
        quad[4] += w_q * ux * uz;
        quad[5] += w_q * uy * uz;
    }

    // [27..39]: 4 species x 3D local dipole
    for ch in 0..4 {
        desc[27 + ch * 3] = sp_dip[ch][0];
        desc[27 + ch * 3 + 1] = sp_dip[ch][1];
        desc[27 + ch * 3 + 2] = sp_dip[ch][2];
    }
    // [39..45]: 6 symmetric local quadrupole components
    desc[39..45].copy_from_slice(&quad);
    // [45..48]: coordination & Coulomb environment
    desc[45] = coord_num / 10.0;
    desc[46] = z_coord / 10.0;
    desc[47] = coulomb_env / 5.0;
    desc
}

/// Compute the 48-element $C^\infty$ species-resolved, strictly $SO(3)$-invariant two-center pair descriptor.
pub fn compute_pair_descriptor(
    batch: &MolecularBatch,
    a: usize,
    b: usize,
    frame: &OrbitalFrame,
    cutoff: f64,
) -> [f64; PAIR_DESCRIPTOR_DIM] {
    let mut desc = [0.0f64; PAIR_DESCRIPTOR_DIM];
    encode_element_6(batch.atomic_numbers[a], &mut desc[0..6]);
    encode_element_6(batch.atomic_numbers[b], &mut desc[6..12]);

    let dx = batch.x[b] - batch.x[a];
    let dy = batch.y[b] - batch.y[a];
    let dz = batch.z[b] - batch.z[a];
    let r_ab = (dx * dx + dy * dy + dz * dz).sqrt();
    let fc_ab = smooth_cutoff(r_ab, cutoff);

    desc[12] = batch.basis_types[a].num_orbitals() as f64 / 9.0;
    desc[13] = batch.basis_types[b].num_orbitals() as f64 / 9.0;
    desc[14] = r_ab / cutoff.max(1e-6);
    desc[15] = fc_ab;

    // [16..28]: 12 high-resolution radial Gaussians of r_AB
    for (idx, &rk) in PAIR_RADIAL_12.iter().enumerate() {
        let dr = r_ab - rk;
        desc[16 + idx] = (-8.0 * dr * dr).exp() * fc_ab;
    }

    let [e1, e2, e3] = frame.p;
    let mut env_a = [0.0f64; 3];
    let mut env_b = [0.0f64; 3];
    let mut h_a = [0.0f64; 3];
    let mut h_b = [0.0f64; 3];
    let mut heavy_a = [0.0f64; 3];
    let mut heavy_b = [0.0f64; 3];
    let mut coord_a = 0.0;
    let mut coord_b = 0.0;
    let rc2 = cutoff * cutoff;

    for k in 0..batch.natoms {
        if k == a || k == b {
            continue;
        }
        let zk_u8 = batch.atomic_numbers[k];
        let zk = zk_u8 as f64;
        // Relative to A
        let dxa = batch.x[k] - batch.x[a];
        let dya = batch.y[k] - batch.y[a];
        let dza = batch.z[k] - batch.z[a];
        let ra2 = dxa * dxa + dya * dya + dza * dza;
        if ra2 < rc2 && ra2 > 1e-24 {
            let ra = ra2.sqrt();
            let fca = smooth_cutoff(ra, cutoff);
            if fca > 0.0 {
                coord_a += fca;
                let px = dxa * e1[0] + dya * e1[1] + dza * e1[2];
                let py = dxa * e2[0] + dya * e2[1] + dza * e2[2];
                let pz = dxa * e3[0] + dya * e3[1] + dza * e3[2];
                let w = fca * (zk + 0.5) / (ra2 * ra * 10.0);
                env_a[0] += w * px;
                env_a[1] += w * py;
                env_a[2] += w * pz;
                let w1 = fca / (ra2 * ra);
                if zk_u8 == 1 {
                    h_a[0] += w1 * px;
                    h_a[1] += w1 * py;
                    h_a[2] += w1 * pz;
                } else {
                    heavy_a[0] += w1 * px;
                    heavy_a[1] += w1 * py;
                    heavy_a[2] += w1 * pz;
                }
            }
        }
        // Relative to B
        let dxb = batch.x[k] - batch.x[b];
        let dyb = batch.y[k] - batch.y[b];
        let dzb = batch.z[k] - batch.z[b];
        let rb2 = dxb * dxb + dyb * dyb + dzb * dzb;
        if rb2 < rc2 && rb2 > 1e-24 {
            let rb = rb2.sqrt();
            let fcb = smooth_cutoff(rb, cutoff);
            if fcb > 0.0 {
                coord_b += fcb;
                let px = dxb * e1[0] + dyb * e1[1] + dzb * e1[2];
                let py = dxb * e2[0] + dyb * e2[1] + dzb * e2[2];
                let pz = dxb * e3[0] + dyb * e3[1] + dzb * e3[2];
                let w = fcb * (zk + 0.5) / (rb2 * rb * 10.0);
                env_b[0] += w * px;
                env_b[1] += w * py;
                env_b[2] += w * pz;
                let w1 = fcb / (rb2 * rb);
                if zk_u8 == 1 {
                    h_b[0] += w1 * px;
                    h_b[1] += w1 * py;
                    h_b[2] += w1 * pz;
                } else {
                    heavy_b[0] += w1 * px;
                    heavy_b[1] += w1 * py;
                    heavy_b[2] += w1 * pz;
                }
            }
        }
    }

    desc[28..31].copy_from_slice(&env_a);
    desc[31..34].copy_from_slice(&env_b);
    desc[34..37].copy_from_slice(&h_a);
    desc[37..40].copy_from_slice(&h_b);
    desc[40..43].copy_from_slice(&heavy_a);
    desc[43..46].copy_from_slice(&heavy_b);
    desc[46] = coord_a / 10.0;
    desc[47] = coord_b / 10.0;
    desc
}

/// Training sample for an on-site atomic block extracted from a converged MD frame.
#[derive(Debug, Clone)]
pub struct LocalOnsiteSample {
    pub atom_index: usize,
    pub atomic_number: u8,
    pub norb: usize,
    pub descriptor: [f64; ONSITE_DESCRIPTOR_DIM],
    /// Symmetric upper triangle of the padded $9 \times 9$ local density block (45 values).
    pub target_p_local_upper: [f64; ONSITE_OUTPUT_DIM],
}

/// Training sample for a two-center pair block extracted from a converged MD frame.
#[derive(Debug, Clone)]
pub struct LocalPairSample {
    pub atom_a: usize,
    pub atom_b: usize,
    pub z_a: u8,
    pub z_b: u8,
    pub norb_a: usize,
    pub norb_b: usize,
    pub distance_angstrom: f64,
    pub descriptor: [f64; PAIR_DESCRIPTOR_DIM],
    /// Row-major padded $9 \times 9$ local pair density block (81 values).
    pub target_p_local: [f64; PAIR_OUTPUT_DIM],
}

/// Extract `(descriptors, P_local)` training samples from a converged BOMD snapshot
/// for offline Python (`mopac_py` + PyTorch) MLP training pipelines.
pub fn extract_local_density_samples(
    batch: &MolecularBatch,
    density: &AlignedMatrix<f64>,
    cutoff_angstrom: f64,
) -> (Vec<LocalOnsiteSample>, Vec<LocalPairSample>) {
    let natoms = batch.natoms;
    let mut onsite_samples = Vec::with_capacity(natoms);
    let mut pair_samples = Vec::new();

    for a in 0..natoms {
        let norb_a = batch.basis_types[a].num_orbitals();
        let off_a = batch.orbital_offsets[a];
        let frame_a = build_atom_canonical_frame(batch, a, cutoff_angstrom);
        let desc = compute_onsite_descriptor(batch, a, &frame_a, cutoff_angstrom);

        let mut p_glob = [[0.0f64; 9]; 9];
        for (r, row) in p_glob.iter_mut().enumerate().take(norb_a) {
            for (c, cell) in row.iter_mut().enumerate().take(norb_a) {
                *cell = density.get(off_a + r, off_a + c);
            }
        }
        let p_loc = rotate_global_block_to_local(&frame_a, &frame_a, norb_a, norb_a, &p_glob);
        let mut upper = [0.0f64; ONSITE_OUTPUT_DIM];
        let mut idx = 0usize;
        for r in 0..9 {
            for c in r..9 {
                upper[idx] = if r < norb_a && c < norb_a {
                    0.5 * (p_loc[r][c] + p_loc[c][r])
                } else {
                    0.0
                };
                idx += 1;
            }
        }
        onsite_samples.push(LocalOnsiteSample {
            atom_index: a,
            atomic_number: batch.atomic_numbers[a],
            norb: norb_a,
            descriptor: desc,
            target_p_local_upper: upper,
        });
    }

    for a in 0..natoms {
        let norb_a = batch.basis_types[a].num_orbitals();
        let off_a = batch.orbital_offsets[a];
        for b in (a + 1)..natoms {
            let r_ab = batch.distance(a, b);
            if r_ab >= cutoff_angstrom {
                continue;
            }
            let norb_b = batch.basis_types[b].num_orbitals();
            let off_b = batch.orbital_offsets[b];
            let frame_ab = build_pair_canonical_frame(batch, a, b, cutoff_angstrom);
            let desc = compute_pair_descriptor(batch, a, b, &frame_ab, cutoff_angstrom);

            let mut p_glob = [[0.0f64; 9]; 9];
            for (r, row) in p_glob.iter_mut().enumerate().take(norb_a) {
                for (c, cell) in row.iter_mut().enumerate().take(norb_b) {
                    *cell = density.get(off_a + r, off_b + c);
                }
            }
            let p_loc = rotate_global_block_to_local(&frame_ab, &frame_ab, norb_a, norb_b, &p_glob);
            let mut flat = [0.0f64; PAIR_OUTPUT_DIM];
            for r in 0..norb_a {
                for c in 0..norb_b {
                    flat[r * 9 + c] = p_loc[r][c];
                }
            }
            pair_samples.push(LocalPairSample {
                atom_a: a,
                atom_b: b,
                z_a: batch.atomic_numbers[a],
                z_b: batch.atomic_numbers[b],
                norb_a,
                norb_b,
                distance_angstrom: r_ab,
                descriptor: desc,
                target_p_local: flat,
            });
        }
    }

    (onsite_samples, pair_samples)
}

/// Pure-Rust local neural density-matrix predictor implementing [`DensityPredictor`].
///
/// Combines `rayon`-parallel compact MLP inference + $\mathrm{Cl}(3,0)$ `OrbitalFrame` rotation
/// ($P_{\text{local}} \to P_{\text{global}}$), optional control-variate residual propagation
/// ($P_{\text{ML}}(\mathbf{r}_t) + R_{\text{aux}}(t)$), and optional `faer`-accelerated McWeeny
/// purification to slash BOMD SCF iterations.
#[derive(Debug, Clone)]
pub struct LocalNeuralPredictor {
    onsite_mlp: LocalDensityMlp,
    pair_mlp: LocalDensityMlp,
    cutoff_angstrom: f64,
    purify_steps: usize,
    mode: NeuralGuessMode,
    /// Latest geometry-conditioned neural density $P_{\text{ML}}(\mathbf{r}_t)$.
    last_ml_density: Vec<f64>,
    /// Residual buffer $R(t) = P^{\text{SCF}}(t) - P_{\text{ML}}(\mathbf{r}_t)$ (0-malloc after warmup).
    residual_buf: Vec<f64>,
    /// Optional Niklasson XL-BOMD propagator operating purely on the smooth residual $R(t)$.
    residual_xl: Option<XlBomdPredictor>,
    /// Preallocated scratch for McWeeny purification.
    purify_buf: Vec<f64>,
    seeded: bool,
}

impl LocalNeuralPredictor {
    /// Construct a `LocalNeuralPredictor` in [`NeuralGuessMode::Direct`] mode.
    pub fn new(
        onsite_mlp: LocalDensityMlp,
        pair_mlp: LocalDensityMlp,
        cutoff_angstrom: f64,
        purify_steps: usize,
    ) -> io::Result<Self> {
        Self::new_with_mode(
            onsite_mlp,
            pair_mlp,
            cutoff_angstrom,
            purify_steps,
            NeuralGuessMode::Direct,
        )
    }

    /// Construct a `LocalNeuralPredictor` with an explicit [`NeuralGuessMode`].
    pub fn new_with_mode(
        onsite_mlp: LocalDensityMlp,
        pair_mlp: LocalDensityMlp,
        cutoff_angstrom: f64,
        purify_steps: usize,
        mode: NeuralGuessMode,
    ) -> io::Result<Self> {
        if onsite_mlp.input_dim() != ONSITE_DESCRIPTOR_DIM
            || onsite_mlp.output_dim() != ONSITE_OUTPUT_DIM
        {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                format!(
                    "onsite_mlp must be {ONSITE_DESCRIPTOR_DIM}->{ONSITE_OUTPUT_DIM}, got {}->{}",
                    onsite_mlp.input_dim(),
                    onsite_mlp.output_dim()
                ),
            ));
        }
        if pair_mlp.input_dim() != PAIR_DESCRIPTOR_DIM || pair_mlp.output_dim() != PAIR_OUTPUT_DIM {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                format!(
                    "pair_mlp must be {PAIR_DESCRIPTOR_DIM}->{PAIR_OUTPUT_DIM}, got {}->{}",
                    pair_mlp.input_dim(),
                    pair_mlp.output_dim()
                ),
            ));
        }
        if !cutoff_angstrom.is_finite() || cutoff_angstrom <= 0.0 {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "cutoff_angstrom must be finite and positive",
            ));
        }
        let residual_xl = match mode {
            NeuralGuessMode::ResidualXlK3 => {
                Some(XlBomdPredictor::new(DensityExtrapolation::XlBomdK3, 0))
            }
            NeuralGuessMode::ResidualXlK5 => {
                Some(XlBomdPredictor::new(DensityExtrapolation::XlBomdK5, 0))
            }
            NeuralGuessMode::Direct | NeuralGuessMode::ResidualWarm => None,
        };
        Ok(Self {
            onsite_mlp,
            pair_mlp,
            cutoff_angstrom,
            purify_steps,
            mode,
            last_ml_density: Vec::new(),
            residual_buf: Vec::new(),
            residual_xl,
            purify_buf: Vec::new(),
            seeded: false,
        })
    }

    /// Load on-site and pair MLPs directly from `.mmlg` binary weight files.
    pub fn from_files<P1: AsRef<Path>, P2: AsRef<Path>>(
        onsite_path: P1,
        pair_path: P2,
        cutoff_angstrom: f64,
        purify_steps: usize,
    ) -> io::Result<Self> {
        Self::from_files_with_mode(
            onsite_path,
            pair_path,
            cutoff_angstrom,
            purify_steps,
            NeuralGuessMode::Direct,
        )
    }

    /// Load on-site and pair MLPs from `.mmlg` binary files with an explicit [`NeuralGuessMode`].
    pub fn from_files_with_mode<P1: AsRef<Path>, P2: AsRef<Path>>(
        onsite_path: P1,
        pair_path: P2,
        cutoff_angstrom: f64,
        purify_steps: usize,
        mode: NeuralGuessMode,
    ) -> io::Result<Self> {
        let onsite = LocalDensityMlp::from_file(onsite_path)?;
        let pair = LocalDensityMlp::from_file(pair_path)?;
        Self::new_with_mode(onsite, pair, cutoff_angstrom, purify_steps, mode)
    }

    #[inline]
    pub fn cutoff_angstrom(&self) -> f64 {
        self.cutoff_angstrom
    }

    #[inline]
    pub fn mode(&self) -> NeuralGuessMode {
        self.mode
    }

    /// Predict the symmetric global local-cutoff density matrix $P_{\text{ML}}(\mathbf{r})$
    /// into `out` (row-major `norbs x norbs`) using `rayon`-parallel MLP forward passes and
    /// `Cl3Rotor` orbital rotations.
    pub fn predict_raw_into(&mut self, batch: &MolecularBatch, out: &mut [f64]) {
        let norbs = batch.norbs;
        let natoms = batch.natoms;
        let rc = self.cutoff_angstrom;
        let rc2 = rc * rc;
        debug_assert_eq!(out.len(), norbs * norbs);
        out.fill(0.0);

        let onsite_mlp = &self.onsite_mlp;
        let pair_mlp = &self.pair_mlp;

        // 0. Precompute active pairs, neighbor lists, and per-atom Cartesian environment sums once (O(N^2) tiny pass)
        let mut active_pairs = Vec::with_capacity(natoms * 14);
        let mut nbrs: Vec<Vec<usize>> = vec![Vec::with_capacity(24); natoms];
        // Per-atom sums over all k != a within rc:
        // w1_sum: sum fc * (Z_k + 0.5) / r^3 * (r_k - r_a)
        // h_sum:  sum_{Z_k == 1} fc / r^3 * (r_k - r_a)
        // hv_sum: sum_{Z_k != 1} fc / r^3 * (r_k - r_a)
        // c_sum:  sum fc
        let mut w1_sum = vec![[0.0f64; 3]; natoms];
        let mut h_sum = vec![[0.0f64; 3]; natoms];
        let mut hv_sum = vec![[0.0f64; 3]; natoms];
        let mut c_sum = vec![0.0f64; natoms];

        for a in 0..natoms {
            let xa = batch.x[a];
            let ya = batch.y[a];
            let za = batch.z[a];
            let za_u8 = batch.atomic_numbers[a];
            let za_w = (za_u8 as f64) + 0.5;
            for b in (a + 1)..natoms {
                let dx = batch.x[b] - xa;
                let dy = batch.y[b] - ya;
                let dz = batch.z[b] - za;
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 < rc2 && r2 > 1e-24 {
                    active_pairs.push((a, b));
                    nbrs[a].push(b);
                    nbrs[b].push(a);
                    let r = r2.sqrt();
                    let fc = smooth_cutoff(r, rc);
                    if fc > 0.0 {
                        let inv_r3 = fc / (r2 * r);
                        let zb_u8 = batch.atomic_numbers[b];
                        let zb_w = (zb_u8 as f64) + 0.5;

                        // Contribution of b to atom a (dr = r_b - r_a)
                        let wb = inv_r3 * zb_w;
                        w1_sum[a][0] += wb * dx;
                        w1_sum[a][1] += wb * dy;
                        w1_sum[a][2] += wb * dz;
                        c_sum[a] += fc;
                        if zb_u8 == 1 {
                            h_sum[a][0] += inv_r3 * dx;
                            h_sum[a][1] += inv_r3 * dy;
                            h_sum[a][2] += inv_r3 * dz;
                        } else {
                            hv_sum[a][0] += inv_r3 * dx;
                            hv_sum[a][1] += inv_r3 * dy;
                            hv_sum[a][2] += inv_r3 * dz;
                        }

                        // Contribution of a to atom b (dr = r_a - r_b = -d)
                        let wa = inv_r3 * za_w;
                        w1_sum[b][0] -= wa * dx;
                        w1_sum[b][1] -= wa * dy;
                        w1_sum[b][2] -= wa * dz;
                        c_sum[b] += fc;
                        if za_u8 == 1 {
                            h_sum[b][0] -= inv_r3 * dx;
                            h_sum[b][1] -= inv_r3 * dy;
                            h_sum[b][2] -= inv_r3 * dz;
                        } else {
                            hv_sum[b][0] -= inv_r3 * dx;
                            hv_sum[b][1] -= inv_r3 * dy;
                            hv_sum[b][2] -= inv_r3 * dz;
                        }
                    }
                }
            }
        }

        // 1. On-site diagonal blocks in parallel
        let onsite_blocks: Vec<(usize, usize, [[f64; 9]; 9])> = (0..natoms)
            .into_par_iter()
            .map_init(
                || (Vec::new(), Vec::new()),
                |(sa, sb), a| {
                    let norb_a = batch.basis_types[a].num_orbitals();
                    let off_a = batch.orbital_offsets[a];
                    let frame_a = build_atom_canonical_frame(batch, a, rc);
                    let desc = compute_onsite_descriptor(batch, a, &frame_a, rc);
                    let mut onsite_out = [0.0f64; ONSITE_OUTPUT_DIM];
                    onsite_mlp.forward_into(&desc, sa, sb, &mut onsite_out);

                    let mut p_loc = [[0.0f64; 9]; 9];
                    let mut idx = 0usize;
                    for r in 0..9 {
                        for c in r..9 {
                            let val = onsite_out[idx];
                            p_loc[r][c] = val;
                            p_loc[c][r] = val;
                            idx += 1;
                        }
                    }
                    let p_glob =
                        rotate_local_block_to_global(&frame_a, &frame_a, norb_a, norb_a, &p_loc);
                    (off_a, norb_a, p_glob)
                },
            )
            .collect();

        for (off_a, norb_a, p_glob) in onsite_blocks {
            for (r, p_row) in p_glob.iter().enumerate().take(norb_a) {
                let row_off = (off_a + r) * norbs + off_a;
                out[row_off..row_off + norb_a].copy_from_slice(&p_row[..norb_a]);
            }
        }

        // 2. Active two-center pairs within cutoff in parallel with O(1) precomputed env subtraction
        type PairBlockEntry = (usize, usize, usize, usize, [[f64; 9]; 9]);
        let pair_blocks: Vec<PairBlockEntry> = active_pairs
            .par_iter()
            .map_init(
                || (Vec::new(), Vec::new()),
                |(sa, sb), &(a, b)| {
                    let norb_a = batch.basis_types[a].num_orbitals();
                    let norb_b = batch.basis_types[b].num_orbitals();
                    let off_a = batch.orbital_offsets[a];
                    let off_b = batch.orbital_offsets[b];

                    let dx = batch.x[b] - batch.x[a];
                    let dy = batch.y[b] - batch.y[a];
                    let dz = batch.z[b] - batch.z[a];
                    let r2 = dx * dx + dy * dy + dz * dz;
                    let r_ab = r2.sqrt();
                    let fc_ab = smooth_cutoff(r_ab, rc);
                    let inv_r3 = if r_ab > 1e-12 {
                        fc_ab / (r2 * r_ab)
                    } else {
                        0.0
                    };
                    let za_u8 = batch.atomic_numbers[a];
                    let zb_u8 = batch.atomic_numbers[b];
                    let za_w = (za_u8 as f64) + 0.5;
                    let zb_w = (zb_u8 as f64) + 0.5;

                    // Subtract direct (a,b) partner from precomputed per-atom sums -> exact O(1) match
                    let w1_a = [
                        w1_sum[a][0] - inv_r3 * zb_w * dx,
                        w1_sum[a][1] - inv_r3 * zb_w * dy,
                        w1_sum[a][2] - inv_r3 * zb_w * dz,
                    ];
                    let w1_b = [
                        w1_sum[b][0] + inv_r3 * za_w * dx,
                        w1_sum[b][1] + inv_r3 * za_w * dy,
                        w1_sum[b][2] + inv_r3 * za_w * dz,
                    ];

                    let uz = if r_ab > 1e-12 {
                        [dx / r_ab, dy / r_ab, dz / r_ab]
                    } else {
                        [0.0, 0.0, 1.0]
                    };
                    let env_frame = [
                        w1_a[0] + 0.75 * w1_b[0],
                        w1_a[1] + 0.75 * w1_b[1],
                        w1_a[2] + 0.75 * w1_b[2],
                    ];
                    let frame_ab = if norm3(cross3(uz, env_frame)) > 1e-8 {
                        OrbitalFrame::from_axes(uz, env_frame)
                    } else {
                        let mut best_sec = [0.0f64; 3];
                        let mut best_score = 0.0f64;
                        for &k in &nbrs[a] {
                            if k == b {
                                continue;
                            }
                            let dkx = batch.x[k] - batch.x[a];
                            let dky = batch.y[k] - batch.y[a];
                            let dkz = batch.z[k] - batch.z[a];
                            let rk = (dkx * dkx + dky * dky + dkz * dkz).sqrt();
                            if rk > 1e-12 && rk < rc {
                                let u = [dkx / rk, dky / rk, dkz / rk];
                                let sc = norm3(cross3(uz, u)) * smooth_cutoff(rk, rc) / rk;
                                if sc > best_score {
                                    best_score = sc;
                                    best_sec = u;
                                }
                            }
                        }
                        OrbitalFrame::from_axes(uz, best_sec)
                    };

                    let mut desc = [0.0f64; PAIR_DESCRIPTOR_DIM];
                    encode_element_6(za_u8, &mut desc[0..6]);
                    encode_element_6(zb_u8, &mut desc[6..12]);
                    desc[12] = norb_a as f64 / 9.0;
                    desc[13] = norb_b as f64 / 9.0;
                    desc[14] = r_ab / rc.max(1e-6);
                    desc[15] = fc_ab;
                    for (idx, &rk) in PAIR_RADIAL_12.iter().enumerate() {
                        let dr = r_ab - rk;
                        desc[16 + idx] = (-8.0 * dr * dr).exp() * fc_ab;
                    }

                    let h_a_cart = if zb_u8 == 1 {
                        [
                            h_sum[a][0] - inv_r3 * dx,
                            h_sum[a][1] - inv_r3 * dy,
                            h_sum[a][2] - inv_r3 * dz,
                        ]
                    } else {
                        h_sum[a]
                    };
                    let hv_a_cart = if zb_u8 != 1 {
                        [
                            hv_sum[a][0] - inv_r3 * dx,
                            hv_sum[a][1] - inv_r3 * dy,
                            hv_sum[a][2] - inv_r3 * dz,
                        ]
                    } else {
                        hv_sum[a]
                    };
                    let h_b_cart = if za_u8 == 1 {
                        [
                            h_sum[b][0] + inv_r3 * dx,
                            h_sum[b][1] + inv_r3 * dy,
                            h_sum[b][2] + inv_r3 * dz,
                        ]
                    } else {
                        h_sum[b]
                    };
                    let hv_b_cart = if za_u8 != 1 {
                        [
                            hv_sum[b][0] + inv_r3 * dx,
                            hv_sum[b][1] + inv_r3 * dy,
                            hv_sum[b][2] + inv_r3 * dz,
                        ]
                    } else {
                        hv_sum[b]
                    };

                    let [e1, e2, e3] = frame_ab.p;
                    let proj = |v: [f64; 3], scale: f64| -> [f64; 3] {
                        [
                            scale * (v[0] * e1[0] + v[1] * e1[1] + v[2] * e1[2]),
                            scale * (v[0] * e2[0] + v[1] * e2[1] + v[2] * e2[2]),
                            scale * (v[0] * e3[0] + v[1] * e3[1] + v[2] * e3[2]),
                        ]
                    };
                    desc[28..31].copy_from_slice(&proj(w1_a, 0.1));
                    desc[31..34].copy_from_slice(&proj(w1_b, 0.1));
                    desc[34..37].copy_from_slice(&proj(h_a_cart, 1.0));
                    desc[37..40].copy_from_slice(&proj(h_b_cart, 1.0));
                    desc[40..43].copy_from_slice(&proj(hv_a_cart, 1.0));
                    desc[43..46].copy_from_slice(&proj(hv_b_cart, 1.0));
                    desc[46] = (c_sum[a] - fc_ab) / 10.0;
                    desc[47] = (c_sum[b] - fc_ab) / 10.0;

                    let mut pair_out = [0.0f64; PAIR_OUTPUT_DIM];
                    pair_mlp.forward_into(&desc, sa, sb, &mut pair_out);

                    let mut p_loc = [[0.0f64; 9]; 9];
                    for r in 0..norb_a {
                        for c in 0..norb_b {
                            p_loc[r][c] = pair_out[r * 9 + c];
                        }
                    }
                    let p_glob =
                        rotate_local_block_to_global(&frame_ab, &frame_ab, norb_a, norb_b, &p_loc);
                    (off_a, off_b, norb_a, norb_b, p_glob)
                },
            )
            .collect();

        for (off_a, off_b, norb_a, norb_b, p_glob) in pair_blocks {
            for r in 0..norb_a {
                let row_a = (off_a + r) * norbs;
                for c in 0..norb_b {
                    let v = p_glob[r][c];
                    out[row_a + off_b + c] = v;
                    out[(off_b + c) * norbs + off_a + r] = v;
                }
            }
        }
    }
}

impl DensityPredictor for LocalNeuralPredictor {
    fn seed(&mut self, batch: &MolecularBatch, p_scf: &[f64]) {
        let n2 = p_scf.len();
        if self.mode == NeuralGuessMode::Direct {
            self.seeded = true;
            return;
        }
        if self.last_ml_density.len() != n2 {
            self.last_ml_density.resize(n2, 0.0);
        }
        if self.residual_buf.len() != n2 {
            self.residual_buf.resize(n2, 0.0);
        }
        // Compute P_ML(r_0) and anchor residual R_0 = P_SCF(r_0) - P_ML(r_0)
        let mut ml_tmp = std::mem::take(&mut self.last_ml_density);
        self.predict_raw_into(batch, &mut ml_tmp[..n2]);
        for i in 0..n2 {
            self.residual_buf[i] = p_scf[i] - ml_tmp[i];
        }
        self.last_ml_density = ml_tmp;

        if let Some(ref mut xl) = self.residual_xl {
            xl.seed(batch, &self.residual_buf[..n2]);
        }
        self.seeded = true;
    }

    fn predict_into(&mut self, batch: &MolecularBatch, scf_ws: &mut ScfWorkspace) -> bool {
        let n = scf_ws.norbs;
        let n2 = n * n;
        if self.last_ml_density.len() != n2 {
            self.last_ml_density.resize(n2, 0.0);
        }

        // 1. Evaluate instantaneous equivariant P_ML(r_t)
        let mut ml_tmp = std::mem::take(&mut self.last_ml_density);
        self.predict_raw_into(batch, &mut ml_tmp[..n2]);

        // 2. Combine P_ML(r_t) with smooth residual according to operating mode
        match self.mode {
            NeuralGuessMode::Direct => {
                scf_ws.density.data[..n2].copy_from_slice(&ml_tmp[..n2]);
            }
            NeuralGuessMode::ResidualWarm => {
                if self.seeded && self.residual_buf.len() == n2 {
                    for i in 0..n2 {
                        scf_ws.density.data[i] = ml_tmp[i] + self.residual_buf[i];
                    }
                } else {
                    scf_ws.density.data[..n2].copy_from_slice(&ml_tmp[..n2]);
                }
            }
            NeuralGuessMode::ResidualXlK3 | NeuralGuessMode::ResidualXlK5 => {
                if let Some(ref xl) = self.residual_xl {
                    let r_aux = xl.current_aux_density();
                    if self.seeded && r_aux.len() == n2 {
                        for i in 0..n2 {
                            scf_ws.density.data[i] = ml_tmp[i] + r_aux[i];
                        }
                    } else {
                        scf_ws.density.data[..n2].copy_from_slice(&ml_tmp[..n2]);
                    }
                } else {
                    scf_ws.density.data[..n2].copy_from_slice(&ml_tmp[..n2]);
                }
            }
        }
        self.last_ml_density = ml_tmp;

        if !scf_ws.density.data[..n2].iter().all(|v| v.is_finite()) {
            scf_ws.density.fill_zero();
            return false;
        }

        // 3. Optional Grassmannian projection via faer-accelerated McWeeny purification
        if self.purify_steps > 0 {
            if self.purify_buf.len() != n2 {
                self.purify_buf.resize(n2, 0.0);
            }
            for _ in 0..self.purify_steps {
                self.purify_buf.copy_from_slice(&scf_ws.density.data[..n2]);
                mcweeny_purify_into(
                    &self.purify_buf,
                    n,
                    &mut scf_ws.tmp1.data,
                    &mut scf_ws.tmp2.data,
                    &mut scf_ws.density.data,
                );
            }
        }

        scf_ws.density.data[..n2].iter().all(|v| v.is_finite())
    }

    fn update(&mut self, batch: &MolecularBatch, p_scf: &[f64], fallback_used: bool) {
        if self.mode == NeuralGuessMode::Direct {
            return;
        }
        let n2 = p_scf.len();
        if self.residual_buf.len() != n2 {
            self.residual_buf.resize(n2, 0.0);
        }
        if self.last_ml_density.len() != n2 {
            self.seed(batch, p_scf);
            return;
        }
        for i in 0..n2 {
            self.residual_buf[i] = p_scf[i] - self.last_ml_density[i];
        }
        if let Some(ref mut xl) = self.residual_xl {
            xl.update(batch, &self.residual_buf[..n2], fallback_used);
        }
        self.seeded = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::BasisType;

    fn make_deterministic_mlp(
        in_dim: usize,
        hidden: usize,
        out_dim: usize,
        seed: u64,
    ) -> LocalDensityMlp {
        let mut s = seed;
        let mut next_f = || -> f64 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = ((s >> 11) as f64) / (1u64 << 53) as f64;
            (bits - 0.5) * 0.4
        };
        let w1: Vec<f64> = (0..hidden * in_dim).map(|_| next_f()).collect();
        let b1: Vec<f64> = (0..hidden).map(|_| next_f()).collect();
        let w2: Vec<f64> = (0..out_dim * hidden).map(|_| next_f()).collect();
        let b2: Vec<f64> = (0..out_dim).map(|_| next_f()).collect();
        let l1 = MlpLayer::new(in_dim, hidden, MlpActivation::SiLU, w1, b1).unwrap();
        let l2 = MlpLayer::new(hidden, out_dim, MlpActivation::Linear, w2, b2).unwrap();
        LocalDensityMlp::new(vec![l1, l2]).unwrap()
    }

    #[test]
    fn test_mmlg_binary_roundtrip_f32_and_f64() {
        let mlp = make_deterministic_mlp(ONSITE_DESCRIPTOR_DIM, 16, ONSITE_OUTPUT_DIM, 42);
        let input: [f64; ONSITE_DESCRIPTOR_DIM] = std::array::from_fn(|i| (i as f64) * 0.02 - 0.3);
        let mut sa = Vec::new();
        let mut sb = Vec::new();
        let mut out_orig = [0.0f64; ONSITE_OUTPUT_DIM];
        mlp.forward_into(&input, &mut sa, &mut sb, &mut out_orig);

        let bytes_f64 = mlp.to_bytes(MlpPrecision::F64);
        let loaded_f64 = LocalDensityMlp::from_bytes(&bytes_f64).unwrap();
        assert_eq!(mlp, loaded_f64);
        let mut out_f64 = [0.0f64; ONSITE_OUTPUT_DIM];
        loaded_f64.forward_into(&input, &mut sa, &mut sb, &mut out_f64);
        for i in 0..ONSITE_OUTPUT_DIM {
            assert_eq!(out_orig[i], out_f64[i]);
        }

        let bytes_f32 = mlp.to_bytes(MlpPrecision::F32);
        assert!(bytes_f32.len() < bytes_f64.len());
        let loaded_f32 = LocalDensityMlp::from_bytes(&bytes_f32).unwrap();
        let mut out_f32 = [0.0f64; ONSITE_OUTPUT_DIM];
        loaded_f32.forward_into(&input, &mut sa, &mut sb, &mut out_f32);
        let max_err = out_orig
            .iter()
            .zip(out_f32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_err < 1e-6,
            "f32 roundtrip error too large: {max_err:.3e}"
        );
    }

    #[test]
    fn test_cl3_orbital_frame_orthogonality_and_so3_equivariance_spd() {
        let z = vec![16u8, 6, 1, 1, 1, 1];
        let basis = vec![
            BasisType::SPD,
            BasisType::SP,
            BasisType::S,
            BasisType::S,
            BasisType::S,
            BasisType::S,
        ];
        let coords = vec![
            [0.12, -0.34, 0.25],
            [1.91, 0.18, -0.14],
            [-0.22, 0.92, 0.45],
            [2.41, -0.58, -0.74],
            [2.32, 0.24, 0.87],
            [2.05, 1.15, -0.62],
        ];

        let q_frame = OrbitalFrame::from_axes([0.37, -0.81, 0.45], [0.92, 0.28, -0.27]);
        let q = q_frame.p;
        for i in 0..3 {
            for j in 0..3 {
                let dot = q[i][0] * q[j][0] + q[i][1] * q[j][1] + q[i][2] * q[j][2];
                assert!((dot - if i == j { 1.0 } else { 0.0 }).abs() < 1e-14);
            }
        }
        for i in 0..5 {
            for j in 0..5 {
                let mut dot = 0.0;
                for k in 0..5 {
                    dot += q_frame.d[i][k] * q_frame.d[j][k];
                }
                assert!(
                    (dot - if i == j { 1.0 } else { 0.0 }).abs() < 1e-13,
                    "d-matrix orthogonality failure at ({i},{j}): {dot}"
                );
            }
        }

        let rot_coords: Vec<[f64; 3]> = coords
            .iter()
            .map(|r| {
                [
                    q[0][0] * r[0] + q[0][1] * r[1] + q[0][2] * r[2],
                    q[1][0] * r[0] + q[1][1] * r[1] + q[1][2] * r[2],
                    q[2][0] * r[0] + q[2][1] * r[1] + q[2][2] * r[2],
                ]
            })
            .collect();

        let batch = MolecularBatch::new_with_basis(z.clone(), &coords, basis.clone());
        let batch_rot = MolecularBatch::new_with_basis(z, &rot_coords, basis);

        let onsite_mlp = make_deterministic_mlp(ONSITE_DESCRIPTOR_DIM, 20, ONSITE_OUTPUT_DIM, 777);
        let pair_mlp = make_deterministic_mlp(PAIR_DESCRIPTOR_DIM, 20, PAIR_OUTPUT_DIM, 999);
        let mut predictor = LocalNeuralPredictor::new(onsite_mlp, pair_mlp, 4.5, 0).unwrap();

        let n = batch.norbs;
        let mut p_orig = vec![0.0f64; n * n];
        let mut p_rot = vec![0.0f64; n * n];
        predictor.predict_raw_into(&batch, &mut p_orig);
        predictor.predict_raw_into(&batch_rot, &mut p_rot);

        let mut dq = vec![0.0f64; n * n];
        for a in 0..batch.natoms {
            let norb = batch.basis_types[a].num_orbitals();
            let off = batch.orbital_offsets[a];
            let block = q_frame.orbital_matrix(norb);
            for r in 0..norb {
                for c in 0..norb {
                    dq[(off + r) * n + (off + c)] = block[r][c];
                }
            }
        }

        let mut tmp = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut sum = 0.0;
                for k in 0..n {
                    sum += dq[i * n + k] * p_orig[k * n + j];
                }
                tmp[i * n + j] = sum;
            }
        }
        let mut p_expected = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut sum = 0.0;
                for k in 0..n {
                    sum += tmp[i * n + k] * dq[j * n + k];
                }
                p_expected[i * n + j] = sum;
            }
        }

        let mut max_equiv_err = 0.0f64;
        for idx in 0..(n * n) {
            max_equiv_err = max_equiv_err.max((p_rot[idx] - p_expected[idx]).abs());
        }
        assert!(
            max_equiv_err < 1e-12,
            "LocalNeuralPredictor failed SO(3) equivariance on SPD molecule: max_err = {max_equiv_err:.3e}"
        );

        let mut mat_orig = AlignedMatrix::zeroed(n, n);
        mat_orig.data.copy_from_slice(&p_orig);
        let mut mat_rot = AlignedMatrix::zeroed(n, n);
        mat_rot.data.copy_from_slice(&p_rot);

        let (on_orig, pr_orig) = extract_local_density_samples(&batch, &mat_orig, 4.5);
        let (on_rot, pr_rot) = extract_local_density_samples(&batch_rot, &mat_rot, 4.5);
        assert_eq!(on_orig.len(), on_rot.len());
        assert_eq!(pr_orig.len(), pr_rot.len());

        let mut max_sample_err = 0.0f64;
        for (a, b) in on_orig.iter().zip(on_rot.iter()) {
            for i in 0..ONSITE_DESCRIPTOR_DIM {
                max_sample_err = max_sample_err.max((a.descriptor[i] - b.descriptor[i]).abs());
            }
            for i in 0..ONSITE_OUTPUT_DIM {
                max_sample_err = max_sample_err
                    .max((a.target_p_local_upper[i] - b.target_p_local_upper[i]).abs());
            }
        }
        for (a, b) in pr_orig.iter().zip(pr_rot.iter()) {
            for i in 0..PAIR_DESCRIPTOR_DIM {
                max_sample_err = max_sample_err.max((a.descriptor[i] - b.descriptor[i]).abs());
            }
            for i in 0..PAIR_OUTPUT_DIM {
                max_sample_err =
                    max_sample_err.max((a.target_p_local[i] - b.target_p_local[i]).abs());
            }
        }
        assert!(
            max_sample_err < 1e-12,
            "extract_local_density_samples failed SO(3) invariance: max_err = {max_sample_err:.3e}"
        );
    }
}
