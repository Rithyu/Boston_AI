"""Text contrast of the UI's colour tokens (Step 7, D-067): every text/background pair the screens use is at least
4.5:1 (WCAG 2.x AA for body text) in both themes. Reads the token values from web/src/styles/app.css itself."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

CSS = Path(__file__).resolve().parents[2] / "web" / "src" / "styles" / "app.css"

TEXT = ["text", "muted", "faint", "nm", "accent", "alert", "tentative", "verified"]
GROUNDS = ["bg", "surface", "surface-2"]
# coloured text on its own tinted chip background, and button text on the accent fill
PAIRS = [("accent", "accent-soft"), ("alert", "alert-soft"), ("tentative", "tentative-soft"),
         ("verified", "verified-soft"), ("on-accent", "accent"), ("text", "surface-3"), ("muted", "surface-3"),
         ("text", "accent-soft")]
# box labels drawn over video frames (same palette in both themes) on the label backing
VIDEO = ["video-person", "video-stack", "video-pallet", "video-forklift", "video-robot", "video-other", "video-follow"]


def _block(css: str, selector: str) -> dict[str, str]:
    m = re.search(re.escape(selector) + r"\s*\{(.*?)\n\}", css, re.S)
    assert m, f"no block for {selector}"
    return dict(re.findall(r"--([\w-]+):\s*([^;]+);", m.group(1)))


def _tokens(theme: str) -> dict[str, str]:
    css = CSS.read_text(encoding="utf-8")
    base = _block(css, ":root")
    sel = ':root, html[data-theme="light"]' if theme == "light" else 'html[data-theme="dark"]'
    return {**base, **_block(css, sel)}


def _lum(hex_: str) -> float:
    h = hex_.strip().lstrip("#")
    assert len(h) == 6, hex_
    def ch(c: int) -> float:
        v = c / 255
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b)


def ratio(a: str, b: str) -> float:
    la, lb = sorted((_lum(a), _lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_text_pairs_meet_4_5_to_1(theme: str) -> None:
    t = _tokens(theme)
    pairs = [(f, g) for f in TEXT for g in GROUNDS] + PAIRS
    low = [(f, g, round(ratio(t[f], t[g]), 2)) for f, g in pairs if ratio(t[f], t[g]) < 4.5]
    assert not low, f"{theme}: below 4.5:1: {low}"


def test_video_labels_meet_4_5_to_1_on_their_backing() -> None:
    t = _tokens("dark")
    backing = t["frame-bg"]  # the label backing is a near-opaque scrim of this colour over the frame
    low = [(v, round(ratio(t[v], backing), 2)) for v in VIDEO if ratio(t[v], backing) < 4.5]
    assert not low, low
