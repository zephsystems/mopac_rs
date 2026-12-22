"""One-line Matplotlib & interactive py3Dmol visualizers for Jupyter/Colab and quicklooks."""

from __future__ import annotations

from typing import Any, Optional, Sequence

from . import _core
from .diagnostics import ELEMENT_SYMBOLS
from .molecule import Molecule

_CPK_COLORS: dict[int, str] = {
    1: "#f5f5f5",
    5: "#ffb5b5",
    6: "#404040",
    7: "#3050f8",
    8: "#ff0d0d",
    9: "#90e050",
    14: "#f0c8a0",
    15: "#ff8000",
    16: "#ffff30",
    17: "#1ff01f",
    30: "#7d80b0",
    35: "#a62929",
    53: "#940094",
}

_COVALENT_RADII: dict[int, float] = {
    1: 0.37,
    5: 0.82,
    6: 0.77,
    7: 0.75,
    8: 0.73,
    9: 0.71,
    14: 1.11,
    15: 1.06,
    16: 1.02,
    17: 0.99,
    30: 1.31,
    35: 1.14,
    53: 1.33,
}


def _ensure_axes(ax: Any = None, *, nrows: int = 1, figsize: tuple[float, float] = (7.2, 4.2)):
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "Matplotlib is required for `mopac_py.plot()`. Install it with `pip install matplotlib`."
        ) from exc

    if ax is not None:
        return ax.figure, ax, plt
    fig, created = plt.subplots(nrows=nrows, figsize=figsize, constrained_layout=True)
    return fig, created, plt


def _extract_charges(target: Any) -> tuple[Optional[Sequence[float]], str]:
    for attr, lbl in (
        ("bcc_charges", "AM1-BCC Partial Charges"),
        ("mulliken_charges", "Mulliken Partial Charges"),
        ("atomic_charges", "Atomic Partial Charges"),
        ("charges", "ESP Partial Charges"),
    ):
        if hasattr(target, attr):
            return getattr(target, attr), lbl
    if hasattr(target, "final_result"):
        fr = getattr(target, "final_result")
        if hasattr(fr, "mulliken_charges"):
            return fr.mulliken_charges, "Optimized Mulliken Partial Charges"
    return None, "Atomic Partial Charges"


def _extract_3d_geometry(
    obj: Any, atomic_numbers: Optional[Sequence[int]] = None
) -> tuple[list[int], Any, Optional[Sequence[float]], str]:
    import numpy as np

    title = "3D Molecular Geometry"
    charges: Optional[Sequence[float]] = None
    if isinstance(obj, Molecule):
        z = list(obj.atomic_numbers)
        coords = np.asarray(obj.coordinates, dtype=np.float64)
        title = obj.title or obj.formula
        if obj.last_result is not None:
            charges, _ = _extract_charges(obj.last_result)
        return z, coords, charges, title

    if hasattr(obj, "coordinates"):
        coords = np.asarray(obj.coordinates, dtype=np.float64)
        if hasattr(obj, "atomic_numbers"):
            z = [int(v) for v in obj.atomic_numbers]
        elif atomic_numbers is not None:
            z = [int(v) for v in atomic_numbers]
        else:
            z = [6] * len(coords)
        charges, _ = _extract_charges(obj)
        return z, coords, charges, title

    raise TypeError(f"Object of type {type(obj).__name__} does not carry 3D coordinates")


def plot_3d(
    obj: Any,
    *,
    atomic_numbers: Optional[Sequence[int]] = None,
    charges: Optional[Sequence[float]] = None,
    ax: Any = None,
    show: bool = False,
    label: Optional[str] = None,
    bond_scale: float = 1.25,
) -> tuple[Any, Any]:
    """Render an isotropic-aspect 3D ball-and-stick plot in Matplotlib."""
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            "Matplotlib and NumPy are required for 3D plotting. Install with `pip install matplotlib numpy`."
        ) from exc

    z, coords, inferred_charges, title = _extract_3d_geometry(obj, atomic_numbers=atomic_numbers)
    if coords.ndim != 2 or coords.shape[1] != 3 or len(coords) == 0:
        raise ValueError("3D plot requires non-empty coordinates of shape (N, 3)")

    if ax is None:
        fig = plt.figure(figsize=(6.4, 5.4), constrained_layout=True)
        ax_obj = fig.add_subplot(111, projection="3d")
    else:
        fig = ax.figure
        ax_obj = ax

    n = len(coords)
    for i in range(n):
        ri = _COVALENT_RADII.get(z[i], 0.90)
        for j in range(i + 1, n):
            rj = _COVALENT_RADII.get(z[j], 0.90)
            dist = float(np.linalg.norm(coords[i] - coords[j]))
            if 0.2 < dist <= bond_scale * (ri + rj):
                ax_obj.plot(
                    [coords[i, 0], coords[j, 0]],
                    [coords[i, 1], coords[j, 1]],
                    [coords[i, 2], coords[j, 2]],
                    color="#7f7f7f",
                    linewidth=1.8,
                    alpha=0.8,
                    zorder=1,
                )

    use_charges = charges if charges is not None else inferred_charges
    sizes = [110.0 if zi == 1 else 260.0 for zi in z]
    if use_charges is not None and len(use_charges) == n:
        q_arr = np.asarray(use_charges, dtype=np.float64)
        vmax = max(float(np.max(np.abs(q_arr))), 0.1)
        sc = ax_obj.scatter(
            coords[:, 0],
            coords[:, 1],
            coords[:, 2],
            c=q_arr,
            cmap="coolwarm",
            vmin=-vmax,
            vmax=vmax,
            s=sizes,
            edgecolors="#222222",
            linewidths=0.9,
            depthshade=False,
        )
        fig.colorbar(sc, ax=ax_obj, shrink=0.7, pad=0.08, label="Partial Charge (e)")
    else:
        colors = [_CPK_COLORS.get(zi, "#8090a0") for zi in z]
        ax_obj.scatter(
            coords[:, 0],
            coords[:, 1],
            coords[:, 2],
            c=colors,
            s=sizes,
            edgecolors="#222222",
            linewidths=0.9,
            depthshade=False,
        )

    # Set limits and box aspect proportionally so planar/linear molecules stay unstretched.
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    mids = 0.5 * (mins + maxs)
    raw_spans = np.ptp(coords, axis=0)
    spans = np.maximum(raw_spans + 0.8, 1.2)
    ax_obj.set_xlim(mids[0] - 0.5 * spans[0], mids[0] + 0.5 * spans[0])
    ax_obj.set_ylim(mids[1] - 0.5 * spans[1], mids[1] + 0.5 * spans[1])
    ax_obj.set_zlim(mids[2] - 0.5 * spans[2], mids[2] + 0.5 * spans[2])
    ax_obj.set_box_aspect(spans)

    ax_obj.set_xlabel("X (A)")
    ax_obj.set_ylabel("Y (A)")
    ax_obj.set_zlabel("Z (A)")
    ax_obj.set_title(label or title)
    if show:
        plt.show()
    return fig, ax_obj


def view_3d(
    obj: Any,
    *,
    charges: Optional[Sequence[float]] = None,
    cube_path: Optional[str] = None,
    cube_data: Optional[str] = None,
    isovalue: float = 0.03,
    pos_color: str = "#1f77b4",
    neg_color: str = "#d62728",
    style: str = "stick",
    width: int = 640,
    height: int = 420,
    show_charges: bool = False,
    show: bool = False,
) -> Any:
    """Interactive Jupyter/Colab 3D viewer using lazy ``py3Dmol`` with optional charges and ``.cube`` lobes."""
    try:
        import py3Dmol
    except ImportError as exc:
        raise ImportError(
            "py3Dmol is required for `view_3d()`. Install it with `pip install py3Dmol`."
        ) from exc

    if isinstance(obj, Molecule):
        z = list(obj.atomic_numbers)
        coords = obj.coordinates
        xyz_block = obj.to_xyz()
        use_charges = charges
        if use_charges is None and obj.last_result is not None:
            use_charges, _ = _extract_charges(obj.last_result)
    elif hasattr(obj, "coordinates") and hasattr(obj, "atomic_numbers"):
        z = [int(v) for v in obj.atomic_numbers]
        coords = obj.coordinates
        lines = [str(len(z)), "mopac_py view_3d"]
        for zi, c in zip(z, coords):
            sym = ELEMENT_SYMBOLS.get(zi, "X")
            lines.append(f"{sym:<2} {float(c[0]):14.8f} {float(c[1]):14.8f} {float(c[2]):14.8f}")
        xyz_block = "\n".join(lines) + "\n"
        use_charges = charges
    else:
        raise TypeError(f"Unsupported object for view_3d(): {type(obj).__name__}")

    view = py3Dmol.view(width=int(width), height=int(height))
    view.addModel(xyz_block, "xyz")
    if style == "sphere":
        view.setStyle({"sphere": {"scale": 0.32}, "stick": {"radius": 0.14}})
    else:
        view.setStyle({"stick": {"radius": 0.18}, "sphere": {"scale": 0.25}})

    if use_charges is not None and len(use_charges) == len(coords) and show_charges:
        for c, q in zip(coords, use_charges):
            view.addLabel(
                f"{float(q):+.2f}",
                {
                    "position": {"x": float(c[0]), "y": float(c[1]), "z": float(c[2])},
                    "fontSize": 11,
                    "backgroundOpacity": 0.6,
                },
            )

    vol_text = cube_data
    if vol_text is None and cube_path is not None:
        with open(cube_path, "r", encoding="utf-8") as fh:
            vol_text = fh.read()
    if vol_text is not None:
        iso = abs(float(isovalue))
        view.addVolumetricData(
            vol_text,
            "cube",
            {"isoval": iso, "color": pos_color, "opacity": 0.78},
        )
        view.addVolumetricData(
            vol_text,
            "cube",
            {"isoval": -iso, "color": neg_color, "opacity": 0.78},
        )

    view.zoomTo()
    if show:
        view.show()
    return view


def plot(
    obj: Any,
    *,
    kind: Optional[str] = None,
    ax: Any = None,
    show: bool = False,
    include_imaginary: bool = True,
    fwhm_cm1: float = 25.0,
    label: Optional[str] = None,
) -> tuple[Any, Any]:
    """Plot spectra, MD trajectories, reaction paths, partial charges, or proportional 3D geometry.

    Supports ``UvVisSpectrumPy``, ``VibrationalResultPy``, ``BomdPyResult``, ``IrcPyResult``,
    ``SaddlePyResult``, ``CalculationResult``, ``MozymePyResult``, ``Am1BccPyResult``,
    ``EspResultPy``, and ``Molecule`` (pass ``kind='3d'`` for proportional 3D geometry).
    """
    if kind is not None and str(kind).lower() in ("3d", "geometry", "structure"):
        return plot_3d(obj, ax=ax, show=show, label=label)

    if isinstance(obj, Molecule):
        if obj.last_result is not None and kind is None:
            target = obj.last_result
        else:
            target = obj
    else:
        target = obj

    if isinstance(target, Molecule):
        return plot_3d(target, ax=ax, show=show, label=label)

    if isinstance(target, _core.UvVisSpectrumPy):
        fig, ax_obj, plt = _ensure_axes(ax)
        ax_obj.plot(
            target.wavelengths_nm,
            target.extinction_coefficients,
            linewidth=2.0,
            label=label or f"lambda_max={target.lambda_max_nm:.1f} nm",
        )
        ax_obj.axvline(target.lambda_max_nm, linestyle="--", alpha=0.55)
        ax_obj.set_xlabel("Wavelength (nm)")
        ax_obj.set_ylabel("Molar Extinction (L mol^-1 cm^-1)")
        ax_obj.set_title("Simulated UV-Vis Absorption Spectrum")
        ax_obj.legend()
        if show:
            plt.show()
        return fig, ax_obj

    if isinstance(target, _core.VibrationalResultPy):
        import numpy as np

        fig, ax_obj, plt = _ensure_axes(ax)
        freqs = np.asarray(target.vibrational_frequencies_cm1, dtype=np.float64)
        if not include_imaginary:
            freqs = freqs[freqs >= 0.0]
        if len(freqs) == 0:
            ax_obj.text(0.5, 0.5, "No vibrational frequencies to display", ha="center", va="center")
            return fig, ax_obj

        grid_min = min(0.0, float(freqs.min()) - 100.0)
        grid_max = float(freqs.max()) + 200.0
        grid = np.linspace(grid_min, grid_max, 800)
        gamma = max(float(fwhm_cm1) * 0.5, 1.0)
        intensity = np.zeros_like(grid)
        # Weight stick amplitudes by reduced force constant when IR dipoles are absent.
        weights = np.asarray(
            [
                max(float(m.force_constant_mdyne_a), 0.1)
                for m in target.normal_modes
                if (include_imaginary or m.frequency_cm1 >= 0.0)
            ],
            dtype=np.float64,
        )
        if len(weights) != len(freqs):
            weights = np.ones_like(freqs)
        for f0, w in zip(freqs, weights):
            intensity += w * (gamma**2) / ((grid - f0) ** 2 + gamma**2)

        ax_obj.plot(grid, intensity, linewidth=1.8, label=label or "Vibrational Density")
        markerline, stemlines, _ = ax_obj.stem(freqs, weights, linefmt="C1-", markerfmt="C1o", basefmt=" ")
        markerline.set_markersize(3.5)
        stemlines.set_alpha(0.6)
        ax_obj.axvline(0.0, linestyle=":", color="gray", alpha=0.6)
        ax_obj.set_xlabel("Wavenumber (cm^-1)")
        ax_obj.set_ylabel("Relative Intensity (a.u.)")
        ax_obj.set_title("Harmonic Vibrational Spectrum")
        ax_obj.invert_xaxis()
        ax_obj.legend()
        if show:
            plt.show()
        return fig, ax_obj

    if isinstance(target, (_core.BomdPyResult, _core.DrcPyResult)):
        fig, axes, plt = _ensure_axes(ax, nrows=2, figsize=(7.6, 5.6))
        ax_e, ax_t = axes if hasattr(axes, "__len__") else (axes, axes)
        times = [f.time_fs for f in target.frames]
        e_tot = [f.total_energy_ev for f in target.frames]
        e_pot = [f.potential_energy_ev for f in target.frames]
        temps = [f.temperature_k for f in target.frames]

        ax_e.plot(times, e_tot, label="E_total (eV)", linewidth=1.8)
        ax_e.plot(times, e_pot, label="E_pot (eV)", linewidth=1.4, alpha=0.8)
        ax_e.set_ylabel("Energy (eV)")
        ax_e.set_title("BOMD / DRC Energy & Temperature")
        ax_e.legend()

        ax_t.plot(times, temps, color="C3", linewidth=1.6, label=label or "Temperature (K)")
        ax_t.set_xlabel("Time (fs)")
        ax_t.set_ylabel("Temperature (K)")
        ax_t.legend()
        if show:
            plt.show()
        return fig, axes

    if isinstance(target, _core.IrcPyResult):
        fig, ax_obj, plt = _ensure_axes(ax)
        s_vals = [p.path_coordinate for p in target.points]
        dhf = [p.heat_of_formation_kcal for p in target.points]
        ax_obj.plot(s_vals, dhf, "-o", markersize=3.5, label=label or "IRC Profile")
        ax_obj.axvline(0.0, linestyle="--", alpha=0.5)
        ax_obj.set_xlabel("Reaction Coordinate s")
        ax_obj.set_ylabel("Heat of Formation (kcal/mol)")
        ax_obj.set_title("Intrinsic Reaction Coordinate (IRC)")
        ax_obj.legend()
        if show:
            plt.show()
        return fig, ax_obj

    if isinstance(target, _core.SaddlePyResult):
        fig, ax_obj, plt = _ensure_axes(ax)
        dists = [p.distance for p in target.trajectory]
        dhf = [p.heat_of_formation_kcal for p in target.trajectory]
        ax_obj.plot(
            dists,
            dhf,
            "-o",
            markersize=4.0,
            label=label or f"TS Barrier Fwd={target.barrier_forward_kcal:.2f} kcal/mol",
        )
        ax_obj.set_xlabel("Inter-structure Distance (A)")
        ax_obj.set_ylabel("Heat of Formation (kcal/mol)")
        ax_obj.set_title("SADDLE Reaction Pathway")
        ax_obj.legend()
        if show:
            plt.show()
        return fig, ax_obj

    charges, title = _extract_charges(target)
    if charges is not None:
        fig, ax_obj, plt = _ensure_axes(ax)
        indices = list(range(len(charges)))
        colors = ["#d62728" if q < 0 else "#1f77b4" for q in charges]
        ax_obj.bar(indices, charges, color=colors, alpha=0.88)
        ax_obj.axhline(0.0, color="black", linewidth=0.8)
        if isinstance(obj, Molecule) and len(obj.symbols) == len(charges) and len(charges) <= 32:
            ax_obj.set_xticks(indices)
            ax_obj.set_xticklabels([f"{s}{i+1}" for i, s in enumerate(obj.symbols)], rotation=45, ha="right")
        else:
            ax_obj.set_xlabel("Atom Index")
        ax_obj.set_ylabel("Partial Charge (e)")
        ax_obj.set_title(title)
        if show:
            plt.show()
        return fig, ax_obj

    raise TypeError(f"Unsupported object type for mopac_py.plot(): {type(obj).__name__}")


__all__ = ("plot", "plot_3d", "view_3d")
