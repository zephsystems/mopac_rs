#!/usr/bin/env python3
"""Render English GitHub-ready MD comparison GIFs directly from real trajectory files.

Outputs (under assets/):
  1. proton_transfer_mopac_vs_gromacs.gif (301 frames, Asp-His H+ jump vs static GROMACS)
  2. oxytocin_3_engines_comparison.gif    (500 frames, 3-panel synchronized comparison)
"""

from __future__ import annotations

import argparse
import math
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GMX = REPO_ROOT / "benchmarks" / "gromacs_vs_quantum"
DEFAULT_MVP = REPO_ROOT.parent / "oxytocin_bomd_mvp"
DEFAULT_ASSETS = REPO_ROOT / "assets"

FONT_REG_PATH = "/usr/share/fonts/TTF/DejaVuSans.ttf"
FONT_BOLD_PATH = "/usr/share/fonts/TTF/DejaVuSansCondensed-Bold.ttf"
FONT_MONO_PATH = "/usr/share/fonts/TTF/DejaVuSansMono.ttf"

CPK_COLORS: Dict[str, Tuple[int, int, int]] = {
    "H": (232, 236, 242),
    "C": (136, 148, 164),
    "N": (76, 142, 245),
    "O": (238, 78, 78),
    "S": (245, 204, 62),
    "P": (255, 145, 50),
}

COV_RADII: Dict[str, float] = {
    "H": 0.31,
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "S": 1.05,
    "P": 1.07,
}

VIS_RADII: Dict[str, float] = {
    "H": 0.28,
    "C": 0.44,
    "N": 0.43,
    "O": 0.42,
    "S": 0.56,
    "P": 0.52,
}


@dataclass
class Trajectory:
    name: str
    symbols: List[str]
    coords: np.ndarray  # (T, N, 3)
    times_fs: np.ndarray  # (T,)
    charges: Optional[np.ndarray]  # (T, N) or None
    temps_k: Optional[np.ndarray]  # (T,) or None


def load_xyz_trajectory(path: Path, name: str, default_dt_fs: float = 2.0) -> Trajectory:
    lines = path.read_text().splitlines()
    n = int(lines[0].strip())
    stride = n + 2
    nframes = len(lines) // stride
    symbols: List[str] = []
    coords = np.zeros((nframes, n, 3), dtype=np.float64)
    times = np.zeros(nframes, dtype=np.float64)
    has_charges = len(lines[2].split()) >= 5
    charges = np.zeros((nframes, n), dtype=np.float64) if has_charges else None
    temps = np.full(nframes, np.nan, dtype=np.float64)
    has_temp = False

    re_time = re.compile(r"Time=([0-9.eE+-]+)")
    re_temp = re.compile(r"Temp=([0-9.eE+-]+)")

    for f in range(nframes):
        base = f * stride
        hdr = lines[base + 1]
        mt = re_time.search(hdr)
        times[f] = float(mt.group(1)) if mt else f * default_dt_fs
        mtemp = re_temp.search(hdr)
        if mtemp:
            temps[f] = float(mtemp.group(1))
            has_temp = True
        for i in range(n):
            parts = lines[base + 2 + i].split()
            if f == 0:
                symbols.append(parts[0].capitalize())
            coords[f, i, 0] = float(parts[1])
            coords[f, i, 1] = float(parts[2])
            coords[f, i, 2] = float(parts[3])
            if charges is not None:
                charges[f, i] = float(parts[4])

    return Trajectory(
        name=name,
        symbols=symbols,
        coords=coords,
        times_fs=times,
        charges=charges,
        temps_k=temps if has_temp else None,
    )


def load_pdb_trajectory(path: Path, name: str, default_dt_fs: float = 2.0) -> Trajectory:
    lines = path.read_text().splitlines()
    frames_coords: List[List[Tuple[float, float, float]]] = []
    times: List[float] = []
    symbols: List[str] = []
    cur_coords: List[Tuple[float, float, float]] = []
    cur_time: Optional[float] = None
    re_t = re.compile(r"t=\s*([0-9.eE+-]+)")

    for line in lines:
        if line.startswith("TITLE"):
            m = re_t.search(line)
            if m:
                # GROMACS PDB TITLE time is in ps -> convert to fs
                cur_time = float(m.group(1)) * 1000.0
        elif line.startswith(("ATOM  ", "HETATM")):
            if not frames_coords:
                elem = line[76:78].strip()
                if not elem:
                    aname = line[12:16].strip()
                    elem = "".join(c for c in aname if c.isalpha())[:1]
                symbols.append(elem.capitalize())
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            cur_coords.append((x, y, z))
        elif line.startswith("ENDMDL"):
            if cur_coords:
                frames_coords.append(cur_coords)
                times.append(
                    cur_time if cur_time is not None else (len(frames_coords) - 1) * default_dt_fs
                )
                cur_coords = []
                cur_time = None

    if cur_coords:
        frames_coords.append(cur_coords)
        times.append(cur_time if cur_time is not None else (len(frames_coords) - 1) * default_dt_fs)

    return Trajectory(
        name=name,
        symbols=symbols,
        coords=np.asarray(frames_coords, dtype=np.float64),
        times_fs=np.asarray(times, dtype=np.float64),
        charges=None,
        temps_k=None,
    )


def kabsch_align(P: np.ndarray, Q: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Align coordinates P onto reference Q using atoms where mask is True."""
    p_c = P[mask].mean(axis=0)
    q_c = Q[mask].mean(axis=0)
    P0 = P[mask] - p_c
    Q0 = Q[mask] - q_c
    H = P0.T @ Q0
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R = Vt.T @ D @ U.T
    return (P - p_c) @ R.T + q_c


def orient_canonical(
    traj: Trajectory, focus_indices: Tuple[int, ...]
) -> np.ndarray:
    """Center and orient frame 0 by heavy-atom PCA with focus atoms placed in +Z foreground,
    then Kabsch-align every subsequent frame to frame 0 for drift-free vibration playback."""
    heavy = np.array([s != "H" for s in traj.symbols], dtype=bool)
    c0 = traj.coords[0].copy()
    center0 = c0[heavy].mean(axis=0)
    c0 -= center0
    # PCA axes of heavy atoms
    _, _, vt = np.linalg.svd(c0[heavy], full_matrices=False)
    axes = vt  # rows are principal axes (largest spread along X, second along Y, thinnest along Z)
    if np.linalg.det(axes) < 0:
        axes[2] *= -1.0
    c0_rot = c0 @ axes.T
    # Ensure focus atoms (e.g. S1-S6 or H-N-O) sit slightly toward viewer (+Z)
    if focus_indices:
        focus_z = np.mean([c0_rot[idx, 2] for idx in focus_indices])
        if focus_z < 0:
            # Rotate 180 deg around Y axis so +Z flips and det stays +1
            c0_rot[:, 0] *= -1.0
            c0_rot[:, 2] *= -1.0

    aligned = np.empty_like(traj.coords)
    aligned[0] = c0_rot
    for f in range(1, len(traj.coords)):
        aligned[f] = kabsch_align(traj.coords[f], c0_rot, heavy)
    return aligned


def align_heavy_to_reference(
    coords_aligned: np.ndarray,
    ref_coords0: np.ndarray,
    traj_focus: Tuple[int, int],
    ref_focus: Tuple[int, int],
) -> np.ndarray:
    """For GROMACS where atom ordering differs from mopac/xtb, ensure the S1-S6 vector
    points in the same hemisphere (+X/+Y/+Z) as the reference so all 3 panels face identically."""
    v_cur = coords_aligned[0, traj_focus[1]] - coords_aligned[0, traj_focus[0]]
    v_ref = ref_coords0[ref_focus[1]] - ref_coords0[ref_focus[0]]
    c_cur = 0.5 * (coords_aligned[0, traj_focus[0]] + coords_aligned[0, traj_focus[1]])
    c_ref = 0.5 * (ref_coords0[ref_focus[0]] + ref_coords0[ref_focus[1]])
    # Check 4 valid proper 180-degree PCA sign flips (det = +1)
    flips = [
        np.array([1.0, 1.0, 1.0]),
        np.array([1.0, -1.0, -1.0]),
        np.array([-1.0, 1.0, -1.0]),
        np.array([-1.0, -1.0, 1.0]),
    ]
    best_flip = flips[0]
    best_score = -1e18
    for fl in flips:
        score = float(np.dot(c_cur * fl, c_ref)) + 0.5 * float(np.dot(v_cur * fl, v_ref))
        if score > best_score:
            best_score = score
            best_flip = fl
    return coords_aligned * best_flip[None, None, :]


def charge_to_rgb(q: float, q_max: float = 0.55) -> Tuple[int, int, int]:
    """Diverging Blue (+q) -> Light Gray (0) -> Red (-q) colormap matching Mol* charge themes."""
    t = max(-1.0, min(1.0, q / q_max))
    if t >= 0.0:
        # Positive -> Deep Blue (#2563eb)
        r = int(235 + (37 - 235) * t)
        g = int(238 + (99 - 238) * t)
        b = int(244 + (235 - 244) * t)
    else:
        u = -t
        # Negative -> Crimson Red (#dc2626)
        r = int(235 + (226 - 235) * u)
        g = int(238 + (52 - 238) * u)
        b = int(244 + (52 - 244) * u)
    return (r, g, b)


class SphereSpriteFactory:
    """Fast Phong-shaded glossy 3D sphere sprite generator with quantization caching."""

    def __init__(self, base_res: int = 64):
        yy, xx = np.mgrid[-1.0 : 1.0 : complex(base_res), -1.0 : 1.0 : complex(base_res)]
        r2 = xx * xx + yy * yy
        mask = r2 <= 1.0
        zz = np.zeros_like(r2)
        zz[mask] = np.sqrt(1.0 - r2[mask])

        # Light direction (upper-left-front)
        lx, ly, lz = -0.42, -0.48, 0.77
        ln = math.sqrt(lx * lx + ly * ly + lz * lz)
        lx, ly, lz = lx / ln, ly / ln, lz / ln

        ndotl = np.clip(xx * lx + yy * ly + zz * lz, 0.0, 1.0)
        # Blinn-Phong half vector with view=(0,0,1)
        hx, hy, hz = lx, ly, lz + 1.0
        hn = math.sqrt(hx * hx + hy * hy + hz * hz)
        ndoth = np.clip((xx * hx + yy * hy + zz * hz) / hn, 0.0, 1.0)
        spec = np.power(ndoth, 34.0) * 0.62

        # Soft antialiased circle edge + subtle dark rim for crisp 3D depth separation
        dist = np.sqrt(r2)
        alpha = np.clip((1.0 - dist) * (base_res * 0.42), 0.0, 1.0)
        rim = np.clip(zz, 0.18, 1.0) ** 0.35

        self.diffuse = (0.24 + 0.76 * ndotl) * rim
        self.spec = spec * mask
        self.alpha_u8 = (alpha * 255.0).astype(np.uint8)
        self.cache: Dict[Tuple[int, int, int, int], Image.Image] = {}

    def get(self, rgb: Tuple[int, int, int], diameter: int) -> Image.Image:
        # Quantize color to 8-step buckets for >98% cache hit rate while preserving smooth gradients
        qr = (rgb[0] // 6) * 6
        qg = (rgb[1] // 6) * 6
        qb = (rgb[2] // 6) * 6
        d = max(5, diameter)
        key = (qr, qg, qb, d)
        img = self.cache.get(key)
        if img is not None:
            return img
        arr = np.empty((self.alpha_u8.shape[0], self.alpha_u8.shape[1], 4), dtype=np.uint8)
        arr[..., 0] = np.clip(qr * self.diffuse + 255.0 * self.spec, 0, 255).astype(np.uint8)
        arr[..., 1] = np.clip(qg * self.diffuse + 255.0 * self.spec, 0, 255).astype(np.uint8)
        arr[..., 2] = np.clip(qb * self.diffuse + 255.0 * self.spec, 0, 255).astype(np.uint8)
        arr[..., 3] = self.alpha_u8
        sprite = Image.fromarray(arr, mode="RGBA").resize((d, d), Image.Resampling.BILINEAR)
        if len(self.cache) > 12000:
            self.cache.clear()
        self.cache[key] = sprite
        return sprite


def compute_bonds_matrix(
    coords: np.ndarray, symbols: List[str], h_cut: float = 1.32
) -> List[Tuple[int, int, float]]:
    """Compute real-time covalent bonds for a single frame using covalent radii."""
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    n = len(symbols)
    bonds: List[Tuple[int, int, float]] = []
    for i in range(n):
        si = symbols[i]
        ri = COV_RADII.get(si, 0.77)
        for j in range(i + 1, n):
            d = float(dist[i, j])
            if d < 0.45:
                continue
            sj = symbols[j]
            if si == "H" or sj == "H":
                if si == "H" and sj == "H":
                    continue
                if d <= h_cut:
                    bonds.append((i, j, d))
            else:
                rj = COV_RADII.get(sj, 0.77)
                if d <= ri + rj + 0.42:
                    bonds.append((i, j, d))
    return bonds


def render_3d_panel(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    sprites: SphereSpriteFactory,
    box: Tuple[int, int, int, int],
    coords: np.ndarray,
    symbols: List[str],
    scale_px: float,
    cam_dist: float,
    charges: Optional[np.ndarray],
    highlight_atoms: Tuple[int, ...],
    highlight_pair: Optional[Tuple[int, int]],
    highlight_color: Tuple[int, int, int] = (255, 214, 48),
    dashed_pair: Optional[Tuple[int, int]] = None,
    yaw_rad: float = 0.0,
) -> None:
    """Render glossy 3D depth-sorted atoms and bonds into `box = (x0, y0, w, h)`."""
    x0, y0, w, h = box
    cx = x0 + w * 0.5
    cy = y0 + h * 0.52

    if abs(yaw_rad) > 1e-6:
        c, s = math.cos(yaw_rad), math.sin(yaw_rad)
        rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        xyz = coords @ rot.T
    else:
        xyz = coords

    # Perspective projection (+Z is toward camera)
    z_depth = cam_dist - xyz[:, 2]
    persp = cam_dist / np.clip(z_depth, 4.0, 1e6)
    sx = cx + xyz[:, 0] * scale_px * persp
    sy = cy - xyz[:, 1] * scale_px * persp

    z_min, z_max = float(xyz[:, 2].min()), float(xyz[:, 2].max())
    z_span = max(z_max - z_min, 1e-3)

    bonds = compute_bonds_matrix(coords, symbols)
    hl_set = set(highlight_atoms)

    # Interleave bonds and atoms sorted back-to-front by Z
    primitives: List[Tuple[float, int, Tuple]] = []
    for i, j, _ in bonds:
        zm = 0.5 * (float(xyz[i, 2]) + float(xyz[j, 2]))
        primitives.append((zm, 0, (i, j)))
    for i in range(len(symbols)):
        primitives.append((float(xyz[i, 2]), 1, (i,)))
    primitives.sort(key=lambda item: (item[0], item[1]))

    bg = (13, 17, 23)

    # Optional dashed H-bond line (e.g. N...H or O...H before/after transfer)
    if dashed_pair is not None:
        a, b = dashed_pair
        p1x, p1y = float(sx[a]), float(sy[a])
        p2x, p2y = float(sx[b]), float(sy[b])
        steps = 8
        for s_i in range(0, steps, 2):
            t0 = s_i / steps
            t1 = min(1.0, (s_i + 1) / steps)
            draw.line(
                [
                    (p1x + (p2x - p1x) * t0, p1y + (p2y - p1y) * t0),
                    (p1x + (p2x - p1x) * t1, p1y + (p2y - p1y) * t1),
                ],
                fill=(96, 205, 255),
                width=3,
            )

    for z_val, kind, payload in primitives:
        # Depth cueing (far atoms fade gently into dark background)
        fog = 0.42 + 0.58 * ((z_val - z_min) / z_span)
        if kind == 0:
            i, j = payload
            is_hl_bond = highlight_pair is not None and (
                (i == highlight_pair[0] and j == highlight_pair[1])
                or (i == highlight_pair[1] and j == highlight_pair[0])
            )
            p1 = (float(sx[i]), float(sy[i]))
            p2 = (float(sx[j]), float(sy[j]))
            pm = (0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1]))
            if is_hl_bond:
                draw.line([p1, p2], fill=highlight_color, width=max(5, int(0.18 * scale_px)))
                draw.line([p1, p2], fill=(255, 248, 196), width=max(2, int(0.07 * scale_px)))
            else:
                ci = (
                    charge_to_rgb(float(charges[i]))
                    if charges is not None
                    else CPK_COLORS.get(symbols[i], (180, 180, 180))
                )
                cj = (
                    charge_to_rgb(float(charges[j]))
                    if charges is not None
                    else CPK_COLORS.get(symbols[j], (180, 180, 180))
                )
                c1 = tuple(int(bg[k] + (ci[k] - bg[k]) * fog * 0.85) for k in range(3))
                c2 = tuple(int(bg[k] + (cj[k] - bg[k]) * fog * 0.85) for k in range(3))
                bw = max(2, int(0.10 * scale_px * float(0.5 * (persp[i] + persp[j]))))
                draw.line([p1, pm], fill=c1, width=bw)
                draw.line([pm, p2], fill=c2, width=bw)
        else:
            (i,) = payload
            base_rgb = (
                charge_to_rgb(float(charges[i]))
                if charges is not None
                else CPK_COLORS.get(symbols[i], (180, 180, 180))
            )
            rgb = tuple(int(bg[k] + (base_rgb[k] - bg[k]) * fog) for k in range(3))
            r_atom = VIS_RADII.get(symbols[i], 0.42)
            if i in hl_set:
                r_atom *= 1.22
            diam = int(round(2.0 * r_atom * scale_px * float(persp[i])))
            diam = max(6, diam)
            px = int(round(float(sx[i]) - diam * 0.5))
            py = int(round(float(sy[i]) - diam * 0.5))
            if i in hl_set:
                # Subtle glow halo ring around active-site atoms (S1/S6 or H/N/O)
                pad = 3
                draw.ellipse(
                    [px - pad, py - pad, px + diam + pad, py + diam + pad],
                    outline=highlight_color,
                    width=2,
                )
            sprite = sprites.get(rgb, diam)
            canvas.alpha_composite(sprite, (px, py))


def draw_sparkline(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    times: np.ndarray,
    series: List[Tuple[np.ndarray, Tuple[int, int, int], str]],
    frame_idx: int,
    y_min: float,
    y_max: float,
    ylabel: str,
    font_sm: ImageFont.FreeTypeFont,
) -> None:
    x0, y0, w, h = box
    draw.rounded_rectangle([x0, y0, x0 + w, y0 + h], radius=8, fill=(20, 26, 35), outline=(48, 56, 70))
    px0, py0 = x0 + 54, y0 + 24
    pw, ph = w - 68, h - 42

    # Horizontal gridlines
    for frac in (0.0, 0.5, 1.0):
        gy = py0 + int(round((1.0 - frac) * ph))
        val = y_min + frac * (y_max - y_min)
        draw.line([(px0, gy), (px0 + pw, gy)], fill=(36, 44, 58), width=1)
        draw.text((x0 + 8, gy - 7), f"{val:.2f}", fill=(140, 152, 168), font=font_sm)

    draw.text((x0 + 10, y0 + 5), ylabel, fill=(195, 206, 222), font=font_sm)

    t_max = max(float(times[-1]), 1.0)
    # Legend on top right
    lx = x0 + w - 12
    for vals, color, lbl in reversed(series):
        cur_v = float(vals[min(frame_idx, len(vals) - 1)])
        txt = f"{lbl}: {cur_v:+.3f}" if y_min < 0 else f"{lbl}: {cur_v:.3f}"
        tw = draw.textlength(txt, font=font_sm)
        lx -= int(tw) + 18
        draw.rectangle([lx, y0 + 7, lx + 9, y0 + 16], fill=color)
        draw.text((lx + 13, y0 + 5), txt, fill=color, font=font_sm)

    # Full faint trace + active trajectory up to frame_idx
    y_span = max(y_max - y_min, 1e-6)
    for vals, color, _ in series:
        n_pts = len(vals)
        pts_all = []
        for k in range(n_pts):
            tx = px0 + (float(times[k]) / t_max) * pw
            ty = py0 + (1.0 - (float(vals[k]) - y_min) / y_span) * ph
            ty = max(py0, min(py0 + ph, ty))
            pts_all.append((tx, ty))
        faint = tuple(int(20 + (c - 20) * 0.28) for c in color)
        if len(pts_all) >= 2:
            draw.line(pts_all, fill=faint, width=1)
        upto = min(frame_idx + 1, n_pts)
        if upto >= 2:
            draw.line(pts_all[:upto], fill=color, width=2)
        cx, cy = pts_all[min(frame_idx, n_pts - 1)]
        draw.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=color, outline=(255, 255, 255))


def draw_colorbar(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    w: int,
    h: int,
    font_sm: ImageFont.FreeTypeFont,
) -> None:
    for dx in range(w):
        q = -0.55 + 1.10 * (dx / max(1, w - 1))
        draw.line([(x + dx, y), (x + dx, y + h)], fill=charge_to_rgb(q))
    draw.rectangle([x, y, x + w, y + h], outline=(90, 102, 120))
    draw.text((x, y + h + 3), "-0.55 e", fill=(235, 110, 110), font=font_sm)
    mid = "Q_mulliken"
    mw = draw.textlength(mid, font=font_sm)
    draw.text((x + (w - mw) * 0.5, y + h + 3), mid, fill=(195, 205, 218), font=font_sm)
    pos = "+0.55 e"
    pw = draw.textlength(pos, font=font_sm)
    draw.text((x + w - pw, y + h + 3), pos, fill=(110, 165, 255), font=font_sm)


def open_ffmpeg(out_path: Path, width: int, height: int, fps: int = 30) -> subprocess.Popen:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{width}x{height}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def render_single_oxytocin_video(
    out_path: Path,
    traj: Trajectory,
    aligned: np.ndarray,
    s_pair: Tuple[int, int],
    title: str,
    subtitle: str,
    accent: Tuple[int, int, int],
    sprites: SphereSpriteFactory,
    fonts: Tuple[ImageFont.FreeTypeFont, ...],
) -> None:
    W, H = 1280, 720
    f_title, f_sub, f_mono, f_sm = fonts
    nframes = len(aligned)
    d_ss = np.linalg.norm(aligned[:, s_pair[0]] - aligned[:, s_pair[1]], axis=-1)
    q_s1 = traj.charges[:, s_pair[0]] if traj.charges is not None else None
    q_s6 = traj.charges[:, s_pair[1]] if traj.charges is not None else None

    max_ext = float(np.max(np.abs(aligned[0, :, :2]))) + 1.8
    scale_px = min(W * 0.44, 480 * 0.46) / max_ext

    proc = open_ffmpeg(out_path, W, H, fps=30)
    assert proc.stdin is not None
    t0 = time.time()
    for f in range(nframes):
        canvas = Image.new("RGBA", (W, H), (13, 17, 23, 255))
        draw = ImageDraw.Draw(canvas)

        # Top header bar
        draw.rectangle([0, 0, W, 62], fill=(20, 26, 35, 255))
        draw.line([(0, 62), (W, 62)], fill=(48, 56, 70), width=1)
        draw.text((20, 10), title, fill=accent, font=f_title)
        draw.text((20, 38), subtitle, fill=(160, 172, 188), font=f_sub)

        t_fs = float(traj.times_fs[f])
        hud = f"t = {t_fs:6.1f} fs  |  frame {f+1:3d}/{nframes}  |  d(S1-S6) = {d_ss[f]:.3f} A"
        if traj.temps_k is not None and not math.isnan(float(traj.temps_k[f])):
            hud += f"  |  T = {traj.temps_k[f]:5.1f} K"
        hw = draw.textlength(hud, font=f_mono)
        draw.text((W - hw - 20, 22), hud, fill=(230, 237, 245), font=f_mono)

        # Gentle +/-12 deg slow sway to reveal full 3D depth
        yaw = math.radians(14.0 * math.sin(2.0 * math.pi * f / max(1, nframes)))
        render_3d_panel(
            canvas,
            draw,
            sprites,
            (0, 64, W, 486),
            aligned[f],
            traj.symbols,
            scale_px=scale_px,
            cam_dist=36.0,
            charges=traj.charges[f] if traj.charges is not None else None,
            highlight_atoms=s_pair,
            highlight_pair=s_pair,
            yaw_rad=yaw,
        )

        if traj.charges is not None:
            draw_colorbar(draw, W - 240, 82, 210, 12, f_sm)
            draw_sparkline(
                draw,
                (18, 558, 612, 148),
                traj.times_fs,
                [(d_ss, (250, 204, 21), "d(S1-S6) A")],
                f,
                1.90,
                2.25,
                "S1-S6 disulfide bond (A)",
                f_sm,
            )
            draw_sparkline(
                draw,
                (650, 558, 612, 148),
                traj.times_fs,
                [(q_s1, (248, 113, 113), "q(S1) e"), (q_s6, (96, 165, 250), "q(S6) e")],
                f,
                -0.35,
                0.35,
                "Mulliken quantum charge (e)",
                f_sm,
            )
        else:
            draw_sparkline(
                draw,
                (18, 558, W - 36, 148),
                traj.times_fs,
                [(d_ss, accent, "d(S1-S6) A")],
                f,
                1.90,
                2.25,
                "S1-S6 disulfide bond distance (A) [CPK: C gray, N blue, O red, S yellow]",
                f_sm,
            )

        proc.stdin.write(canvas.convert("RGB").tobytes())

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with code {rc} for {out_path}")
    print(
        f"[OK] {out_path.name} ({nframes} frames, {out_path.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s",
        flush=True,
    )


def render_3way_oxytocin_comparison(
    out_path: Path,
    t_mopac: Trajectory,
    a_mopac: np.ndarray,
    t_xtb: Trajectory,
    a_xtb: np.ndarray,
    t_gmx: Trajectory,
    a_gmx: np.ndarray,
    sprites: SphereSpriteFactory,
    fonts: Tuple[ImageFont.FreeTypeFont, ...],
) -> None:
    W, H = 1920, 720
    f_title, f_sub, f_mono, f_sm = fonts
    nframes = min(len(a_mopac), len(a_xtb), len(a_gmx))
    d_m = np.linalg.norm(a_mopac[:nframes, 5] - a_mopac[:nframes, 48], axis=-1)
    d_x = np.linalg.norm(a_xtb[:nframes, 5] - a_xtb[:nframes, 48], axis=-1)
    d_g = np.linalg.norm(a_gmx[:nframes, 9] - a_gmx[:nframes, 90], axis=-1)
    times = t_mopac.times_fs[:nframes]

    pw = W // 3  # 640 px each
    max_ext = float(np.max(np.abs(a_mopac[0, :, :2]))) + 2.0
    scale_px = min(pw * 0.45, 450 * 0.45) / max_ext

    panels = [
        ("mopac-rs (PM6 + ALPB + Cl3Rotor)", "Live Mulliken charge | 2026-12-09 run", (74, 222, 128), t_mopac, a_mopac, (5, 48), True),
        ("xtb v6.8.0 (GFN2-xTB + ALPB)", "87.6 ms/step | CPK coloring", (96, 165, 250), t_xtb, a_xtb, (5, 48), False),
        ("GROMACS (AMBER99SB classical)", "Fixed bonds | Static point charges", (251, 146, 60), t_gmx, a_gmx, (9, 90), False),
    ]

    proc = open_ffmpeg(out_path, W, H, fps=30)
    assert proc.stdin is not None
    t0 = time.time()
    for f in range(nframes):
        canvas = Image.new("RGBA", (W, H), (13, 17, 23, 255))
        draw = ImageDraw.Draw(canvas)

        draw.rectangle([0, 0, W, 56], fill=(20, 26, 35, 255))
        draw.line([(0, 56), (W, 56)], fill=(48, 56, 70), width=1)
        draw.text(
            (20, 14),
            "Oxytocin (136 atoms, 1.0 ps, 300 K) - Synchronized comparison: mopac-rs vs xtb vs GROMACS",
            fill=(235, 241, 248),
            font=f_title,
        )
        hud = f"t = {times[f]:6.1f} fs  |  frame {f+1:3d}/{nframes}"
        hw = draw.textlength(hud, font=f_mono)
        draw.text((W - hw - 20, 18), hud, fill=(220, 230, 242), font=f_mono)

        yaw = math.radians(12.0 * math.sin(2.0 * math.pi * f / max(1, nframes)))
        for idx, (ptitle, psub, color, traj, aligned, spair, show_q) in enumerate(panels):
            x0 = idx * pw
            if idx > 0:
                draw.line([(x0, 56), (x0, 550)], fill=(42, 50, 64), width=2)
            draw.text((x0 + 16, 66), ptitle, fill=color, font=f_sub)
            draw.text((x0 + 16, 88), psub, fill=(148, 160, 176), font=f_sm)
            render_3d_panel(
                canvas,
                draw,
                sprites,
                (x0, 96, pw, 450),
                aligned[f],
                traj.symbols,
                scale_px=scale_px,
                cam_dist=36.0,
                charges=traj.charges[f] if (show_q and traj.charges is not None) else None,
                highlight_atoms=spair,
                highlight_pair=spair,
                yaw_rad=yaw,
            )
            if show_q:
                draw_colorbar(draw, x0 + 18, 508, 185, 10, f_sm)

        draw_sparkline(
            draw,
            (18, 556, W - 36, 150),
            times,
            [
                (d_m, (74, 222, 128), "mopac-rs d(S-S) A"),
                (d_x, (96, 165, 250), "xtb d(S-S) A"),
                (d_g, (251, 146, 60), "GROMACS d(S-S) A"),
            ],
            f,
            1.90,
            2.25,
            "Synchronized S1-S6 disulfide bond distance (Angstrom)",
            f_sm,
        )
        proc.stdin.write(canvas.convert("RGB").tobytes())

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with code {rc} for {out_path}")
    print(
        f"[OK] {out_path.name} ({nframes} frames, {out_path.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s",
        flush=True,
    )


def render_proton_transfer_comparison(
    out_path: Path,
    t_mopac: Trajectory,
    a_mopac: np.ndarray,
    t_gmx: Trajectory,
    a_gmx: np.ndarray,
    sprites: SphereSpriteFactory,
    fonts: Tuple[ImageFont.FreeTypeFont, ...],
) -> None:
    W, H = 1600, 720
    f_title, f_sub, f_mono, f_sm = fonts
    # H=43 transfers from N=42 (His) to O=15 (Asp) over 0..300 fs
    h_idx, n_idx, o_idx = 43, 42, 15
    nframes = len(a_mopac)  # 301 frames (0..300 fs, 1 fs/frame)
    times = t_mopac.times_fs

    # Resample GROMACS (2 fs/frame) onto exact matching timestamps 0..300 fs
    gmx_indices = np.clip(np.round(times / 2.0).astype(int), 0, len(a_gmx) - 1)
    a_gmx_sync = a_gmx[gmx_indices]

    d_nh_m = np.linalg.norm(a_mopac[:, n_idx] - a_mopac[:, h_idx], axis=-1)
    d_oh_m = np.linalg.norm(a_mopac[:, o_idx] - a_mopac[:, h_idx], axis=-1)
    d_nh_g = np.linalg.norm(a_gmx_sync[:, n_idx] - a_gmx_sync[:, h_idx], axis=-1)
    d_oh_g = np.linalg.norm(a_gmx_sync[:, o_idx] - a_gmx_sync[:, h_idx], axis=-1)

    pw = W // 2
    max_ext = float(np.max(np.abs(a_mopac[0, :, :2]))) + 1.4
    scale_px = min(pw * 0.44, 440 * 0.44) / max_ext

    proc = open_ffmpeg(out_path, W, H, fps=30)
    assert proc.stdin is not None
    t0 = time.time()
    for f in range(nframes):
        canvas = Image.new("RGBA", (W, H), (13, 17, 23, 255))
        draw = ImageDraw.Draw(canvas)

        draw.rectangle([0, 0, W, 56], fill=(20, 26, 35, 255))
        draw.line([(0, 56), (W, 56)], fill=(48, 56, 70), width=1)
        draw.text(
            (20, 14),
            "Asp-His Proton Transfer (54 atoms, 300 fs) - Quantum Bond Breaking vs Classical Force Field",
            fill=(235, 241, 248),
            font=f_title,
        )
        hud = f"t = {times[f]:5.1f} fs  |  frame {f+1:3d}/{nframes}"
        hw = draw.textlength(hud, font=f_mono)
        draw.text((W - hw - 20, 18), hud, fill=(220, 230, 242), font=f_mono)

        draw.line([(pw, 56), (pw, 550)], fill=(42, 50, 64), width=2)
        yaw = math.radians(10.0 * math.sin(2.0 * math.pi * f / max(1, nframes)))

        # Left: mopac-rs (proton jumps from N42 to O15!)
        transferred = d_oh_m[f] < d_nh_m[f]
        status_m = (
            "PROTON TRANSFERRED: new O-H bond formed (N-H broken)"
            if transferred
            else "Initial state: proton bonded to N (His -> Asp)"
        )
        draw.text(
            (18, 66),
            "mopac-rs (PM6-D3H4 + Cl3Rotor) - Real bond breaking & formation",
            fill=(74, 222, 128),
            font=f_sub,
        )
        draw.text((18, 88), status_m, fill=(250, 204, 21) if transferred else (148, 160, 176), font=f_sm)
        render_3d_panel(
            canvas,
            draw,
            sprites,
            (0, 96, pw, 450),
            a_mopac[f],
            t_mopac.symbols,
            scale_px=scale_px,
            cam_dist=28.0,
            charges=t_mopac.charges[f] if t_mopac.charges is not None else None,
            highlight_atoms=(h_idx, n_idx, o_idx),
            highlight_pair=(o_idx, h_idx) if transferred else (n_idx, h_idx),
            highlight_color=(74, 222, 128) if transferred else (250, 204, 21),
            dashed_pair=(n_idx, h_idx) if transferred else (o_idx, h_idx),
            yaw_rad=yaw,
        )
        draw_colorbar(draw, 18, 508, 195, 10, f_sm)

        # Right: GROMACS (frozen covalent topology)
        draw.text(
            (pw + 18, 66),
            "GROMACS (AMBER99SB) - Fixed topology (cannot transfer proton)",
            fill=(251, 146, 60),
            font=f_sub,
        )
        draw.text(
            (pw + 18, 88),
            f"Locked N-H bond ({d_nh_g[f]:.2f} A) | O...H unbonded ({d_oh_g[f]:.2f} A)",
            fill=(148, 160, 176),
            font=f_sm,
        )
        render_3d_panel(
            canvas,
            draw,
            sprites,
            (pw, 96, pw, 450),
            a_gmx_sync[f],
            t_gmx.symbols,
            scale_px=scale_px,
            cam_dist=28.0,
            charges=None,
            highlight_atoms=(h_idx, n_idx, o_idx),
            highlight_pair=(n_idx, h_idx),
            highlight_color=(251, 146, 60),
            dashed_pair=(o_idx, h_idx),
            yaw_rad=yaw,
        )

        draw_sparkline(
            draw,
            (18, 556, pw - 28, 150),
            times,
            [(d_nh_m, (96, 165, 250), "mopac d(N-H) A"), (d_oh_m, (74, 222, 128), "mopac d(O-H) A")],
            f,
            0.80,
            2.40,
            "mopac-rs: quantum crossover N-H -> O-H (A)",
            f_sm,
        )
        draw_sparkline(
            draw,
            (pw + 10, 556, pw - 28, 150),
            times,
            [(d_nh_g, (96, 165, 250), "GMX d(N-H) A"), (d_oh_g, (251, 146, 60), "GMX d(O-H) A")],
            f,
            0.80,
            2.40,
            "GROMACS: no bond breaking or formation (A)",
            f_sm,
        )

        proc.stdin.write(canvas.convert("RGB").tobytes())

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with code {rc} for {out_path}")
    print(
        f"[OK] {out_path.name} ({nframes} frames, {out_path.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s",
        flush=True,
    )


def mp4_to_gif(mp4_path: Path, gif_path: Path, width: int, fps: int, max_colors: int) -> None:
    vf = (
        f"fps={fps},scale={width}:-1:flags=lanczos,"
        f"split[s0][s1];[s0]palettegen=max_colors={max_colors}:stats_mode=diff[p];"
        f"[s1][p]paletteuse=dither=bayer:bayer_scale=3"
    )
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(mp4_path), "-vf", vf, "-loop", "0", str(gif_path), "-loglevel", "error"],
        check=True,
    )
    print(f"[GIF] {gif_path.name} ({gif_path.stat().st_size / 1e6:.2f} MB)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Render English comparison GIFs from real MD trajectories.")
    ap.add_argument("--gmx-dir", type=Path, default=DEFAULT_GMX)
    ap.add_argument("--mvp-dir", type=Path, default=DEFAULT_MVP)
    ap.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS)
    ap.add_argument("--skip-oxytocin", action="store_true", help="Only render Asp-His proton transfer GIF.")
    args = ap.parse_args()

    args.assets_dir.mkdir(parents=True, exist_ok=True)
    fonts = (
        ImageFont.truetype(FONT_BOLD_PATH, 22),
        ImageFont.truetype(FONT_REG_PATH, 16),
        ImageFont.truetype(FONT_MONO_PATH, 16),
        ImageFont.truetype(FONT_REG_PATH, 13),
    )
    sprites = SphereSpriteFactory(base_res=64)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        if not args.skip_oxytocin:
            oxy_mopac_path = args.mvp_dir / "results/fase3_alpb_cl3dcart/render_ready/trajectory.extxyz"
            oxy_xtb_path = args.mvp_dir / "results/xtb_1ps/xtb.trj"
            oxy_gmx_path = args.gmx_dir / "oxytocin/nvt_frames.pdb"
            if oxy_mopac_path.exists() and oxy_xtb_path.exists() and oxy_gmx_path.exists():
                print("Loading oxytocin trajectories...", flush=True)
                t_mopac = load_xyz_trajectory(oxy_mopac_path, "mopac-rs")
                t_xtb = load_xyz_trajectory(oxy_xtb_path, "xtb")
                t_gmx = load_pdb_trajectory(oxy_gmx_path, "GROMACS")

                a_mopac = orient_canonical(t_mopac, (5, 48))
                heavy_m = np.array([s != "H" for s in t_mopac.symbols], dtype=bool)
                a_xtb = np.empty_like(t_xtb.coords)
                for f in range(len(t_xtb.coords)):
                    a_xtb[f] = kabsch_align(t_xtb.coords[f], a_mopac[0], heavy_m)
                a_gmx = orient_canonical(t_gmx, (9, 90))
                a_gmx = align_heavy_to_reference(a_gmx, a_mopac[0], (9, 90), (5, 48))

                oxy_mp4 = tmp / "oxytocin_3_engines_en.mp4"
                render_3way_oxytocin_comparison(
                    oxy_mp4, t_mopac, a_mopac, t_xtb, a_xtb, t_gmx, a_gmx, sprites, fonts
                )
                mp4_to_gif(oxy_mp4, args.assets_dir / "oxytocin_3_engines_comparison.gif", width=960, fps=7, max_colors=96)
            else:
                print("Skipping oxytocin 3-engine GIF (external trajectory archive not found).")

        t_pt_m = load_xyz_trajectory(
            args.gmx_dir / "proton_transfer/mopac_proton_transfer.extxyz", "mopac-rs PT", default_dt_fs=1.0
        )
        t_pt_g = load_pdb_trajectory(
            args.gmx_dir / "proton_transfer/nvt_frames.pdb", "GROMACS PT", default_dt_fs=2.0
        )
        a_pt_m = orient_canonical(t_pt_m, (43, 42, 15))
        heavy_pt = np.array([s != "H" for s in t_pt_m.symbols], dtype=bool)
        a_pt_g = np.empty_like(t_pt_g.coords)
        for f in range(len(t_pt_g.coords)):
            a_pt_g[f] = kabsch_align(t_pt_g.coords[f], a_pt_m[0], heavy_pt)

        pt_mp4 = tmp / "proton_transfer_en.mp4"
        render_proton_transfer_comparison(pt_mp4, t_pt_m, a_pt_m, t_pt_g, a_pt_g, sprites, fonts)
        mp4_to_gif(pt_mp4, args.assets_dir / "proton_transfer_mopac_vs_gromacs.gif", width=920, fps=10, max_colors=128)
    print("ALL_ENGLISH_GIFS_RENDERED", flush=True)


if __name__ == "__main__":
    main()
