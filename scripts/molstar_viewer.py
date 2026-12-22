#!/usr/bin/env python3
"""Parameterized local CORS server & dashboard for Mol* 3D trajectory playback.

Supports opening one or multiple trajectories side-by-side in Mol* (https://molstar.org/viewer/):
  - --mvs  LABEL=path/to/scene.mvs               (MolViewSpec v1.8 bundle; serves sibling files too)
  - --dcd  LABEL=topology.pdb:traj.dcd[:B:1,B:6] (Auto-generates MVS v1.8 for PDB + DCD)
  - --xtc  LABEL=topology.pdb:traj.xtc[:B:1,B:6] (Auto-generates MVS v1.8 for GROMACS PDB + XTC)
  - --pdb  LABEL=multimodel.pdb                  (Multi-MODEL PDB via structure-url)
  - --xyz  LABEL=trajectory.xyz_or_trj           (Multi-frame XYZ / xtb.trj / .extxyz via structure-url)
  - --media LABEL=render.gif_or_png              (Local PNG/GIF render preview card)
  - --dir  PATH                                  (Auto-discover scene.mvs / pdb+dcd / xyz / media in dir)

Example (any new PDB run from mopac_cli or mopac_py):
  python3 scripts/molstar_viewer.py --dir ./render_ready --port 8765
"""

from __future__ import annotations

import argparse
import html
import http.server
import json
import mimetypes
import os
import socketserver
import sys
import urllib.parse
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class SceneEntry:
    slug: str
    label: str
    kind: str  # "mvs", "pdb", "xyz", "media"
    badge: str
    subtitle: str
    primary_route: str
    files: Dict[str, Path] = field(default_factory=dict)
    virtual_files: Dict[str, Tuple[bytes, str]] = field(default_factory=dict)

    def molstar_url(self, base_url: str) -> Optional[str]:
        target = f"{base_url}{self.primary_route}"
        quoted = urllib.parse.quote(target, safe=":/")
        if self.kind == "mvs":
            return f"https://molstar.org/viewer/?mvs-url={quoted}"
        if self.kind == "pdb":
            return f"https://molstar.org/viewer/?structure-url={quoted}&structure-url-format=pdb"
        if self.kind == "xyz":
            return f"https://molstar.org/viewer/?structure-url={quoted}&structure-url-format=xyz"
        return None


def parse_label_spec(spec: str) -> Tuple[str, str]:
    if "=" not in spec:
        p = Path(spec)
        return p.stem, spec
    label, rest = spec.split("=", 1)
    return label.strip(), rest.strip()


def make_slug(label: str, idx: int) -> str:
    cleaned = "".join(
        ch.lower() if (ch.isascii() and ch.isalnum()) else "-" for ch in label
    ).strip("-")
    cleaned = "-".join(part for part in cleaned.split("-") if part)
    return f"s{idx}_{cleaned or 'scene'}"


def parse_focus_spec(focus_str: str) -> List[Tuple[str, int]]:
    out: List[Tuple[str, int]] = []
    for tok in focus_str.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise ValueError(f"Invalid focus residue '{tok}': expected CHAIN:RESID (e.g. B:1,B:6)")
        chain, seq = tok.split(":", 1)
        out.append((chain.strip(), int(seq.strip())))
    return out


def build_mvs_trajectory_json(
    topo_url: str,
    topo_fmt: str,
    traj_url: str,
    traj_fmt: str,
    focus_residues: List[Tuple[str, int]],
    backbone_opacity: float = 0.30,
) -> bytes:
    selector = (
        [{"auth_asym_id": c, "auth_seq_id": r} for c, r in focus_residues]
        if focus_residues
        else "all"
    )
    doc = {
        "kind": "single",
        "metadata": {"version": "1.8", "generator": "mopac_rs"},
        "root": {
            "kind": "root",
            "children": [
                {
                    "kind": "download",
                    "params": {"url": traj_url},
                    "children": [
                        {
                            "kind": "parse",
                            "params": {"format": traj_fmt},
                            "children": [
                                {
                                    "kind": "coordinates",
                                    "params": {},
                                    "ref": "trajectory-coords",
                                }
                            ],
                        }
                    ],
                },
                {
                    "kind": "download",
                    "params": {"url": topo_url},
                    "children": [
                        {
                            "kind": "parse",
                            "params": {"format": topo_fmt},
                            "children": [
                                {
                                    "kind": "structure",
                                    "params": {
                                        "type": "model",
                                        "coordinates_ref": "trajectory-coords",
                                    },
                                    "children": [
                                        {
                                            "kind": "component",
                                            "params": {"selector": "polymer"},
                                            "children": [
                                                {
                                                    "kind": "representation",
                                                    "params": {"type": "cartoon"},
                                                    "children": [
                                                        {
                                                            "kind": "opacity",
                                                            "params": {
                                                                "opacity": round(
                                                                    max(0.05, min(1.0, backbone_opacity)),
                                                                    2,
                                                                )
                                                            },
                                                        },
                                                        {
                                                            "kind": "color",
                                                            "params": {"color": "#8fa3b0"},
                                                        },
                                                    ],
                                                }
                                            ],
                                        },
                                        {
                                            "kind": "component",
                                            "params": {"selector": selector},
                                            "children": [
                                                {
                                                    "kind": "representation",
                                                    "params": {"type": "ball_and_stick"},
                                                    "children": [
                                                        {
                                                            "kind": "color",
                                                            "params": {"color": "element-symbol"},
                                                        }
                                                    ],
                                                },
                                                {"kind": "focus", "params": {}},
                                            ],
                                        },
                                    ],
                                }
                            ],
                        }
                    ],
                },
            ],
        },
    }
    return json.dumps(doc, indent=2).encode("utf-8")


def register_mvs(entries: List[SceneEntry], spec: str) -> None:
    label, path_str = parse_label_spec(spec)
    mvs_path = Path(path_str).resolve()
    if not mvs_path.is_file():
        raise FileNotFoundError(f"MVS file not found: {mvs_path}")
    slug = make_slug(label, len(entries) + 1)
    files: Dict[str, Path] = {}
    for sibling in mvs_path.parent.iterdir():
        if sibling.is_file():
            files[f"/{slug}/{sibling.name}"] = sibling
    entries.append(
        SceneEntry(
            slug=slug,
            label=label,
            kind="mvs",
            badge="MVS v1.8",
            subtitle=f"{mvs_path.parent.name}/{mvs_path.name}",
            primary_route=f"/{slug}/{mvs_path.name}",
            files=files,
        )
    )


def register_paired_traj(entries: List[SceneEntry], spec: str, traj_fmt: str) -> None:
    label, rest = parse_label_spec(spec)
    parts = rest.split(":", 2)
    if len(parts) < 2:
        raise ValueError(
            f"Expected LABEL=topology.pdb:trajectory.{traj_fmt}[:CHAIN:RES,...], got '{spec}'"
        )
    topo_path = Path(parts[0]).resolve()
    traj_path = Path(parts[1]).resolve()
    if not topo_path.is_file():
        raise FileNotFoundError(f"Topology file not found: {topo_path}")
    if not traj_path.is_file():
        raise FileNotFoundError(f"Trajectory file not found: {traj_path}")
    focus = parse_focus_spec(parts[2]) if len(parts) == 3 and parts[2].strip() else []
    slug = make_slug(label, len(entries) + 1)
    topo_ext = topo_path.suffix.lstrip(".").lower() or "pdb"
    if topo_ext == "ent":
        topo_ext = "pdb"
    mvs_bytes = build_mvs_trajectory_json(
        topo_url=topo_path.name,
        topo_fmt=topo_ext,
        traj_url=traj_path.name,
        traj_fmt=traj_fmt,
        focus_residues=focus,
    )
    entries.append(
        SceneEntry(
            slug=slug,
            label=label,
            kind="mvs",
            badge=f"{topo_ext.upper()} + {traj_fmt.upper()}",
            subtitle=f"{topo_path.name} + {traj_path.name}",
            primary_route=f"/{slug}/scene.mvs",
            files={
                f"/{slug}/{topo_path.name}": topo_path,
                f"/{slug}/{traj_path.name}": traj_path,
            },
            virtual_files={f"/{slug}/scene.mvs": (mvs_bytes, "application/json")},
        )
    )


def register_single_structure(entries: List[SceneEntry], spec: str, fmt: str) -> None:
    label, path_str = parse_label_spec(spec)
    file_path = Path(path_str).resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"Structure file not found: {file_path}")
    slug = make_slug(label, len(entries) + 1)
    served_name = file_path.name
    if fmt == "xyz" and not served_name.lower().endswith(".xyz"):
        served_name = f"{file_path.stem}.xyz"
    entries.append(
        SceneEntry(
            slug=slug,
            label=label,
            kind=fmt,
            badge=f"Multi-{fmt.upper()}",
            subtitle=f"{file_path.parent.name}/{file_path.name} ({file_path.stat().st_size / 1e6:.2f} MB)",
            primary_route=f"/{slug}/{served_name}",
            files={f"/{slug}/{served_name}": file_path},
        )
    )


def register_media(entries: List[SceneEntry], spec: str) -> None:
    label, path_str = parse_label_spec(spec)
    file_path = Path(path_str).resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"Media file not found: {file_path}")
    slug = make_slug(label, len(entries) + 1)
    entries.append(
        SceneEntry(
            slug=slug,
            label=label,
            kind="media",
            badge=file_path.suffix.lstrip(".").upper() or "IMG",
            subtitle=f"{file_path.parent.name}/{file_path.name}",
            primary_route=f"/{slug}/{file_path.name}",
            files={f"/{slug}/{file_path.name}": file_path},
        )
    )


def register_directory(entries: List[SceneEntry], dir_path_str: str) -> None:
    d = Path(dir_path_str).resolve()
    if not d.is_dir():
        raise FileNotFoundError(f"Directory not found: {d}")
    mvs_files = sorted(d.glob("*.mvs"))
    if mvs_files:
        for mf in mvs_files:
            register_mvs(entries, f"{d.name} ({mf.stem})={mf}")
    else:
        pdbs = sorted(d.glob("*.pdb"))
        dcds = sorted(d.glob("*.dcd"))
        xtcs = sorted(d.glob("*.xtc"))
        if pdbs and dcds:
            register_paired_traj(entries, f"{d.name}={pdbs[0]}:{dcds[0]}", "dcd")
        elif pdbs and xtcs:
            register_paired_traj(entries, f"{d.name}={pdbs[0]}:{xtcs[0]}", "xtc")
        elif pdbs:
            register_single_structure(entries, f"{d.name}={pdbs[0]}", "pdb")
        for xyz in sorted(list(d.glob("*.xyz")) + list(d.glob("*.extxyz")) + list(d.glob("*.trj"))):
            register_single_structure(entries, f"{d.name} ({xyz.name})={xyz}", "xyz")
    for media in sorted(list(d.glob("*.gif")) + list(d.glob("*.png"))):
        register_media(entries, f"{media.stem}={media}")


def render_dashboard_html(entries: List[SceneEntry], base_url: str, title: str) -> bytes:
    traj_cards: List[str] = []
    media_cards: List[str] = []

    for e in entries:
        esc_label = html.escape(e.label)
        esc_badge = html.escape(e.badge)
        esc_sub = html.escape(e.subtitle)
        if e.kind == "media":
            media_cards.append(
                f"""
                <article class="card media-card">
                  <div class="card-head">
                    <h3>{esc_label}</h3>
                    <span class="badge">{esc_badge}</span>
                  </div>
                  <p class="sub">{esc_sub}</p>
                  <a href="{html.escape(e.primary_route)}" target="_blank" rel="noopener">
                    <img src="{html.escape(e.primary_route)}" alt="{esc_label}" loading="lazy" />
                  </a>
                </article>
                """
            )
        else:
            murl = e.molstar_url(base_url) or "#"
            raw_links = " · ".join(
                f'<a href="{html.escape(r)}" download>{html.escape(Path(r).name)}</a>'
                for r in sorted(list(e.files.keys()) + list(e.virtual_files.keys()))
            )
            traj_cards.append(
                f"""
                <article class="card">
                  <div class="card-head">
                    <h3>{esc_label}</h3>
                    <span class="badge">{esc_badge}</span>
                  </div>
                  <p class="sub">{esc_sub}</p>
                  <div class="actions">
                    <a class="btn" href="{html.escape(murl)}" target="_blank" rel="noopener">
                      Abrir en Mol* (3D / 60 FPS)
                    </a>
                  </div>
                  <p class="files">Archivos locales: {raw_links}</p>
                </article>
                """
            )

    media_section = (
        f"""
        <section>
          <h2>Renders y animaciones locales (cargas Q_mulliken)</h2>
          <div class="grid media-grid">{''.join(media_cards)}</div>
        </section>
        """
        if media_cards
        else ""
    )

    doc = f"""<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(title)}</title>
  <style>
    :root {{ color-scheme: dark; }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: #0d1117;
      color: #e6edf3;
      line-height: 1.5;
      padding: 2rem 1.5rem 3rem;
    }}
    main {{ max-width: 1120px; margin: 0 auto; }}
    header {{ margin-bottom: 1.75rem; border-bottom: 1px solid #30363d; padding-bottom: 1rem; }}
    h1 {{ margin: 0 0 0.4rem; font-size: 1.65rem; }}
    h2 {{ margin: 2rem 0 1rem; font-size: 1.2rem; color: #9ecbff; }}
    .tip {{
      background: #161b22;
      border: 1px solid #30363d;
      border-left: 4px solid #2f81f7;
      border-radius: 8px;
      padding: 0.75rem 1rem;
      font-size: 0.92rem;
      color: #c9d1d9;
      margin-bottom: 1.5rem;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(310px, 1fr));
      gap: 1rem;
    }}
    .card {{
      background: #161b22;
      border: 1px solid #30363d;
      border-radius: 12px;
      padding: 1.1rem 1.2rem;
      display: flex;
      flex-direction: column;
      gap: 0.6rem;
    }}
    .card-head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 0.6rem; }}
    .card h3 {{ margin: 0; font-size: 1.05rem; }}
    .badge {{
      font-size: 0.75rem;
      font-weight: 600;
      padding: 0.18rem 0.55rem;
      border-radius: 999px;
      background: #1f6feb33;
      color: #79c0ff;
      border: 1px solid #388bfd66;
      white-space: nowrap;
    }}
    .sub {{ margin: 0; font-size: 0.85rem; color: #8b949e; word-break: break-word; }}
    .actions {{ margin-top: 0.35rem; }}
    .btn {{
      display: inline-block;
      background: #238636;
      color: #ffffff;
      text-decoration: none;
      font-weight: 600;
      font-size: 0.9rem;
      padding: 0.55rem 0.95rem;
      border-radius: 8px;
    }}
    .btn:hover {{ background: #2ea043; }}
    .files {{ margin: 0.25rem 0 0; font-size: 0.8rem; color: #8b949e; }}
    .files a {{ color: #58a6ff; text-decoration: none; }}
    .files a:hover {{ text-decoration: underline; }}
    .media-card img {{
      width: 100%;
      border-radius: 8px;
      border: 1px solid #30363d;
      display: block;
      background: #010409;
    }}
  </style>
</head>
<body>
  <main>
    <header>
      <h1>{html.escape(title)}</h1>
      <p class="sub">Local CORS server at <code>{html.escape(base_url)}</code> - 100% local, no files uploaded.</p>
    </header>
    <div class="tip">
      <strong>How to play a trajectory in Mol*:</strong> open any scene and click <strong>Play</strong> in the top-center frame selector (<code>1 / N</code>), or open the right panel: <strong>Animation -&gt; Animate Model Index -&gt; Start</strong>.
    </div>
    <section>
      <h2>Interactive 3D Trajectories</h2>
      <div class="grid">{''.join(traj_cards)}</div>
    </section>
    {media_section}
  </main>
</body>
</html>
"""
    return doc.encode("utf-8")


def build_handler(entries: List[SceneEntry], base_url: str, title: str):
    file_routes: Dict[str, Path] = {}
    virtual_routes: Dict[str, Tuple[bytes, str]] = {}
    for e in entries:
        file_routes.update(e.files)
        virtual_routes.update(e.virtual_files)

    index_html = render_dashboard_html(entries, base_url, title)

    class CorsTrajectoryHandler(http.server.BaseHTTPRequestHandler):
        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "*")
            self.send_header("Cache-Control", "no-store")

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._send_cors_headers()
            self.end_headers()

        def _serve(self, head_only: bool) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            route = urllib.parse.unquote(parsed.path)
            if route in ("", "/", "/index.html"):
                self.send_response(200)
                self._send_cors_headers()
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(index_html)))
                self.end_headers()
                if not head_only:
                    self.wfile.write(index_html)
                return

            if route in virtual_routes:
                payload, ctype = virtual_routes[route]
                self.send_response(200)
                self._send_cors_headers()
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                if not head_only:
                    self.wfile.write(payload)
                return

            if route in file_routes:
                fpath = file_routes[route]
                if not fpath.is_file():
                    self.send_error(404, "File no longer exists")
                    return
                ctype, _ = mimetypes.guess_type(str(fpath))
                if not ctype:
                    if fpath.suffix.lower() in (".mvs", ".json"):
                        ctype = "application/json"
                    elif fpath.suffix.lower() in (".pdb", ".xyz", ".extxyz", ".trj", ".gro"):
                        ctype = "text/plain; charset=utf-8"
                    else:
                        ctype = "application/octet-stream"
                size = fpath.stat().st_size
                self.send_response(200)
                self._send_cors_headers()
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(size))
                self.end_headers()
                if not head_only:
                    with fpath.open("rb") as fh:
                        while True:
                            chunk = fh.read(65536)
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                return

            self.send_error(404, f"Unknown route: {route}")

        def do_HEAD(self) -> None:
            self._serve(head_only=True)

        def do_GET(self) -> None:
            self._serve(head_only=False)

        def log_message(self, fmt: str, *args) -> None:
            sys.stderr.write(f"[molstar_viewer] {self.address_string()} - {fmt % args}\n")

    return CorsTrajectoryHandler


class ReusableTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Local CORS launcher & comparison dashboard for Mol* trajectories"
    )
    parser.add_argument("--title", default="MOPAC_RS — Mol* Trajectory Viewer")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--mvs", action="append", default=[], help="LABEL=path/to/scene.mvs")
    parser.add_argument(
        "--dcd", action="append", default=[], help="LABEL=topology.pdb:traj.dcd[:CHAIN:RES,...]"
    )
    parser.add_argument(
        "--xtc", action="append", default=[], help="LABEL=topology.pdb:traj.xtc[:CHAIN:RES,...]"
    )
    parser.add_argument("--pdb", action="append", default=[], help="LABEL=multimodel.pdb")
    parser.add_argument("--xyz", action="append", default=[], help="LABEL=traj.xyz_or_trj")
    parser.add_argument("--media", action="append", default=[], help="LABEL=render.gif_or_png")
    parser.add_argument("--dir", action="append", default=[], help="Auto-discover directory")
    args = parser.parse_args(argv)

    entries: List[SceneEntry] = []
    for spec in args.mvs:
        register_mvs(entries, spec)
    for spec in args.dcd:
        register_paired_traj(entries, spec, "dcd")
    for spec in args.xtc:
        register_paired_traj(entries, spec, "xtc")
    for spec in args.pdb:
        register_single_structure(entries, spec, "pdb")
    for spec in args.xyz:
        register_single_structure(entries, spec, "xyz")
    for spec in args.media:
        register_media(entries, spec)
    for d in args.dir:
        register_directory(entries, d)

    if not entries:
        parser.error("Provide at least one --mvs, --dcd, --xtc, --pdb, --xyz, --media, or --dir")

    base_url = f"http://127.0.0.1:{args.port}"
    handler = build_handler(entries, base_url, args.title)

    with ReusableTCPServer(("127.0.0.1", args.port), handler) as httpd:
        print(f"[molstar_viewer] Dashboard ready at: {base_url}/", flush=True)
        for e in entries:
            murl = e.molstar_url(base_url)
            if murl:
                print(f"  - {e.label}: {murl}", flush=True)
            else:
                print(f"  - {e.label}: {base_url}{e.primary_route}", flush=True)
        if not args.no_browser:
            webbrowser.open(f"{base_url}/")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
