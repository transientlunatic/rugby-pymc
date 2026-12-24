"""Rasterise an SVG with headless Chromium (already needed for the dashboard
work; avoids a cairo dependency and gives proper font/gradient support)."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

_CANDIDATES = ("/opt/pw-browsers/chromium", "chromium", "chromium-browser", "google-chrome")


def _find_chromium() -> str:
    env = os.environ.get("CHROMIUM")
    if env:
        return env
    for c in _CANDIDATES:
        p = shutil.which(c) or (c if Path(c).is_file() else None)
        if p:
            return p
    # Playwright layout: /opt/pw-browsers/chromium-<rev>/chrome-linux/chrome
    for p in sorted(Path("/opt/pw-browsers").glob("chromium-*/chrome-linux*/chrome")):
        return str(p)
    raise RuntimeError("No Chromium found; set the CHROMIUM env var")


def svg_to_png(svg: str, out: str | Path, width: int = 1080, height: int = 1350, scale: int = 1) -> Path:
    out = Path(out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    html = f"<!doctype html><meta charset=utf-8><style>html,body{{margin:0;background:#000}}svg{{display:block}}</style>{svg}"
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "card.html"
        f.write_text(html, encoding="utf-8")
        subprocess.run(
            [_find_chromium(), "--headless", "--no-sandbox", "--disable-gpu", "--hide-scrollbars",
             f"--force-device-scale-factor={scale}", f"--window-size={width},{height}",
             f"--screenshot={out}", f.as_uri()],
            check=True, capture_output=True, timeout=120,
        )
    return out
