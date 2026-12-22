"""Shared HTML rendering helpers for notebook/Colab result inspection."""

from __future__ import annotations

import html
from typing import Iterable, Tuple


def render_html_card(
    title: str,
    badge: str,
    rows: Iterable[Tuple[str, str]],
) -> str:
    """Render a compact light/dark-mode-safe HTML summary card."""
    title_esc = html.escape(title)
    badge_esc = html.escape(badge)
    row_html = "".join(
        f"<tr><td style=\"padding:3px 8px 3px 0;opacity:0.82;\">{html.escape(k)}</td>"
        f"<td style=\"padding:3px 0;text-align:right;font-family:ui-monospace,monospace;\">{html.escape(v)}</td></tr>"
        for k, v in rows
    )
    return (
        "<div style=\"font-family:ui-sans-serif,system-ui,-apple-system,sans-serif;"
        "border:1px solid rgba(128,128,128,0.3);border-radius:8px;padding:10px 14px;"
        "max-width:560px;margin:6px 0;\">"
        "<div style=\"display:flex;justify-content:space-between;align-items:center;"
        "border-bottom:1px solid rgba(128,128,128,0.22);padding-bottom:6px;margin-bottom:6px;\">"
        f"<strong>{title_esc}</strong>"
        f"<span style=\"font-size:12px;opacity:0.8;\">{badge_esc}</span></div>"
        f"<table style=\"width:100%;border-collapse:collapse;font-size:13px;\">{row_html}</table>"
        "</div>"
    )
