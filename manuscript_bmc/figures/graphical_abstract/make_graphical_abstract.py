#!/usr/bin/env python3
"""Graphical abstract of the scRL3 methods paper (BMC Bioinformatics): one picture, no data.

Writes, next to this script:
  scRL3_Fig1_graphical_abstract.svg   editable SVG, one named Inkscape layer per part, text kept as text
  scRL3_Fig1_graphical_abstract.pdf   vector PDF exported by Inkscape (Lato Bold embedded)
  scRL3_Fig1_graphical_abstract.png   600-dpi PNG exported by Inkscape
  scRL3_Fig1_caption.md               caption and alt text

The canvas is 7.0 x 3.5 in (504 x 252 pt), one SVG unit per point, so every type size is a printed size: tags 12.5 pt
(no title in the picture: the finding is drawn, and the title is the caption's). The tags are set in Lato Bold, a warm
humanist sans whose rounded details suit the drawn cells and pebbles, tracked +0.2 pt, each in a darkened colour of
what it names; the rings' tag, "fate probabilities", names what the rings and the streams show.

The picture. The same snapshot three times, set in a V around two matching fate rings. Full (upper left): dark early cells fork
toward a rose and a teal end population; the early cells' fate probabilities are drawn as a forked stream, split
evenly. Thinned (lower centre): four of every five rose cells are gone (dashed outlines) and the stream bends away
from the rose population. Weighted (upper right): each kept rose cell stands for the cells it represents (enlarged,
with a glow) and the stream is even again. A light path leads from full through thinned to weighted, past two small
scenes: one in five rose cells passes a gate while the others drift off; a kept cell balances five on a scale (x5).

The cell layout, the stream widths and the scenes are illustrative. The one design value, the kept fraction (one in
five, weight x5), is read from code/protocol_b.py (F) without running it, after its SHA-256 matched
results/protocol/confirmation/analysis.json (fixed.code_sha256).

Run:
    ../external-envs/env/matrix/bin/python -I make_graphical_abstract.py
"""

from __future__ import annotations

import ast
import hashlib
import html
import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageFont

TITLE_LINES = ("Inverse-probability", "weights undo", "the thinning shift", "in fate predictions")
TITLE = " ".join(TITLE_LINES)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # scrl3-design/
STEM = "scRL3_Fig1_graphical_abstract"
CAPTION = HERE / "scRL3_Fig1_caption.md"
CONF = "results/protocol/confirmation/analysis.json"
CODE_RULES = "code/protocol_b.py"

# ------------------------------------------------------------------------------------------------------- style
W, H = 504.0, 252.0  # 7.0 x 3.5 in
FS_TITLE, FS_TAG = 18.0, 12.5
LEAD_TITLE = 21.4
MARGIN = 4.0
WORD_BUDGET = 24

INK, WHITE = "#000000", "#ffffff"
TEAL, ROSE, OCHRE = "#00939a", "#cf5c7c", "#c18a12"  # scRL 3 teal-led theme
GREY_D, GREY_M, GREY_L = "#4d4d4d", "#8c8c8c", "#c2c2c2"
TEXT_COLOURS = {INK}


def mix(c1: str, c2: str, k: float) -> str:
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * k):02x}" for x, y in zip(a, b))


def dark(c: str, k: float = 0.28) -> str:
    return mix(c, "#000000", k)


BLOB_IN, BLOB_OUT, BLOB_EDGE = "#f7fcfc", mix(TEAL, WHITE, 0.88), mix(TEAL, WHITE, 0.72)
PATH_FILL, PATH_HEAD = mix(TEAL, "#e9eeef", 0.86), mix(TEAL, GREY_M, 0.62)
EDGE = mix(GREY_L, WHITE, 0.15)
STREAM = {"stem": mix(GREY_L, WHITE, 0.30), "E1": mix(ROSE, WHITE, 0.52), "E2": mix(TEAL, WHITE, 0.52)}
CELL = {"early": GREY_D, "mid": GREY_L, "E1": ROSE, "E2": TEAL}
R_CELL = {"early": 4.2, "mid": 3.4, "E1": 4.2, "E2": 4.2}
R_WEIGHTED = 6.0
BRASS, BRASS_D = mix(OCHRE, WHITE, 0.10), dark(OCHRE, 0.25)
# tags take the colour of what they name, darkened for contrast on white (checked: at least 4.5:1); the rings' tag is
# grey, as it names both populations' shares
TAG_COLOUR = {"full": dark(TEAL, 0.38), "thinned": dark(ROSE, 0.30), "weighted": dark(OCHRE, 0.42), "fate": GREY_D}


def contrast(c1: str, c2: str = WHITE) -> float:
    def lum(c: str) -> float:
        v = [int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        v = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in v]
        return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]
    a, b = sorted((lum(c1), lum(c2)), reverse=True)
    return (a + 0.05) / (b + 0.05)


# ------------------------------------------------------------------------------------------------------- fonts
def _font_file(pattern: str, expect: str) -> str:
    path = subprocess.run(["fc-match", "-f", "%{file}", pattern], check=True, capture_output=True, text=True).stdout
    assert expect in Path(path).name, f"{pattern} resolved to {path}"
    return path


FONT_FAMILY, FONT_WEIGHT, TRACK = "Lato", 700, 0.2  # tags: Lato Bold, tracked +0.2 pt
FONT = ImageFont.truetype(_font_file("Lato:style=Bold", "Lato-Bold"), 100)


def measure(s: str, size: float) -> tuple[float, float, float]:
    """Advance width (tracking included), ink top and ink bottom (relative to the baseline) of a line of the tag face."""
    _, t, _, b = FONT.getbbox(s, anchor="ls")
    return FONT.getlength(s) * size / 100 + TRACK * len(s), t * size / 100, b * size / 100


# ------------------------------------------------------------------------------------------------------- canvas
class Canvas:
    """SVG elements in named Inkscape layers, shared gradients, and the box of every text and registered mark."""

    def __init__(self) -> None:
        self.defs: list[str] = []
        self.layers: dict[str, list[str]] = {}
        self._layer: list[str] = []
        self.texts: list[tuple[float, float, float, float, str]] = []
        self.marks: list[tuple[float, float, float, float, str]] = []
        self.audit: list[dict] = []
        self._ids: set[str] = set()

    # -- structure
    def layer(self, label: str) -> None:
        self._layer = self.layers.setdefault(label, [])

    def add(self, element: str) -> None:
        self._layer.append(element)

    def open_group(self, label: str, opacity: float | None = None) -> None:
        o = f' opacity="{opacity:g}"' if opacity is not None else ""
        self.add(f'<g inkscape:label="{html.escape(label)}"{o}>')

    def close_group(self) -> None:
        self.add("</g>")

    def mark(self, x0: float, y0: float, x1: float, y1: float, name: str) -> None:
        self.marks.append((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1), name))

    # -- gradients
    def _new_id(self, gid: str) -> str:
        assert gid not in self._ids, gid
        self._ids.add(gid)
        return gid

    def radial(self, gid: str, stops: list[tuple[float, str, float]], fx: float = 0.5, fy: float = 0.5) -> str:
        """Bounding-box radial gradient; stops are (offset, colour, opacity)."""
        self._new_id(gid)
        s = "".join(f'<stop offset="{o:g}" stop-color="{col}" stop-opacity="{a:g}"/>' for o, col, a in stops)
        self.defs.append(f'<radialGradient id="{gid}" cx="0.5" cy="0.5" r="0.5" fx="{fx:g}" fy="{fy:g}">{s}'
                         f"</radialGradient>")
        return f"url(#{gid})"

    def linear(self, gid: str, stops: list[tuple[float, str, float]], x1: float, y1: float, x2: float,
               y2: float) -> str:
        """User-space linear gradient from (x1, y1) to (x2, y2)."""
        self._new_id(gid)
        s = "".join(f'<stop offset="{o:g}" stop-color="{col}" stop-opacity="{a:g}"/>' for o, col, a in stops)
        self.defs.append(f'<linearGradient id="{gid}" gradientUnits="userSpaceOnUse" x1="{x1:.2f}" y1="{y1:.2f}" '
                         f'x2="{x2:.2f}" y2="{y2:.2f}">{s}</linearGradient>')
        return f"url(#{gid})"

    # -- marks
    def text(self, x: float, y: float, s: str, size: float = FS_TAG, anchor: str = "start",
             role: str = "tag", color: str = INK) -> tuple[float, float, float, float]:
        w, top, bottom = measure(s, size)
        x0 = {"start": x, "middle": x - w / 2, "end": x - w}[anchor]
        box = (x0, y + top, x0 + w, y + bottom)
        self.texts.append((*box, s))
        self.audit.append(dict(text=s, size=size, color=color, role=role))
        a = f' text-anchor="{anchor}"' if anchor != "start" else ""
        self.add(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size:g}"{a} fill="{color}">'
                 f"{html.escape(s, quote=False)}</text>")
        return box

    def circle(self, cx: float, cy: float, r: float, fill: str = "none", stroke: str = "none", sw: float = 0.0,
               dash: str | None = None, opacity: float | None = None, name: str | None = None,
               stroke_opacity: float | None = None) -> None:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        o = f' opacity="{opacity:g}"' if opacity is not None else ""
        so = f' stroke-opacity="{stroke_opacity:g}"' if stroke_opacity is not None else ""
        st = f' stroke="{stroke}" stroke-width="{sw:g}"{so}' if stroke != "none" else ""
        self.add(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="{fill}"{st}{d}{o}/>')
        if name:
            rr = r + sw / 2
            self.mark(cx - rr, cy - rr, cx + rr, cy + rr, name)

    def path(self, d: str, fill: str = "none", stroke: str = "none", sw: float = 0.0, dash: str | None = None,
             opacity: float | None = None, cap: str = "round", join: str = "round") -> None:
        st = (f' stroke="{stroke}" stroke-width="{sw:g}" stroke-linecap="{cap}" stroke-linejoin="{join}"'
              if stroke != "none" else "")
        da = f' stroke-dasharray="{dash}"' if dash else ""
        o = f' opacity="{opacity:g}"' if opacity is not None else ""
        self.add(f'<path d="{d}" fill="{fill}"{st}{da}{o}/>')

    def line(self, x1: float, y1: float, x2: float, y2: float, stroke: str, sw: float, cap: str = "round",
             dash: str | None = None, opacity: float | None = None) -> None:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        o = f' opacity="{opacity:g}"' if opacity is not None else ""
        self.add(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{stroke}" '
                 f'stroke-width="{sw:g}" stroke-linecap="{cap}"{da}{o}/>')

    def polygon(self, pts, fill: str, stroke: str = "none", sw: float = 0.0) -> None:
        p = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        st = f' stroke="{stroke}" stroke-width="{sw:g}" stroke-linejoin="round"' if stroke != "none" else ""
        self.add(f'<polygon points="{p}" fill="{fill}"{st}/>')

    # -- output
    def svg(self, title: str, desc: str) -> str:
        groups = []
        for label, elements in self.layers.items():
            slug = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")
            lock = ' sodipodi:insensitive="true"' if label == "Background" else ""
            body = "\n    ".join(elements)
            groups.append(f'  <g inkscape:groupmode="layer" id="layer-{slug}" inkscape:label="{label}"{lock}>\n'
                          f"    {body}\n  </g>")
        defs = "\n    ".join(self.defs)
        return (f'<?xml version="1.0" encoding="UTF-8"?>\n'
                f'<svg xmlns="http://www.w3.org/2000/svg" '
                f'xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" '
                f'xmlns:sodipodi="http://sodipodi.sourceforge.net/DTD/sodipodi-0.dtd" xml:space="preserve" '
                f'width="{W / 72:.4f}in" height="{H / 72:.4f}in" viewBox="0 0 {W:g} {H:g}" '
                f'font-family="{FONT_FAMILY}, sans-serif" font-weight="{FONT_WEIGHT}" letter-spacing="{TRACK:g}" '
                f'style="font-variant-ligatures:none" '  # Lato's "ti" ligature would join letters in a tag
                f'role="img" aria-labelledby="figure-title figure-description">\n'
                f'  <title id="figure-title">{html.escape(title)}</title>\n'
                f'  <desc id="figure-description">{html.escape(desc)}</desc>\n'
                f'  <sodipodi:namedview id="namedview" pagecolor="#ffffff" inkscape:document-units="pt"/>\n'
                f"  <defs>\n    {defs}\n  </defs>\n" + "\n".join(groups) + "\n</svg>\n")


def check_layout(c: Canvas, gap: float = 1.2) -> None:
    """Every text inside the canvas; no two texts, and no text and registered mark, closer than `gap` pt."""

    def near(a, b, g) -> bool:
        return min(a[2], b[2]) - max(a[0], b[0]) > -g and min(a[3], b[3]) - max(a[1], b[1]) > -g

    for t in c.texts:
        assert t[0] >= MARGIN - 0.5 and t[2] <= W - MARGIN + 0.5 and t[1] >= 0.5 and t[3] <= H - 0.5, \
            f"clipped: {t[4]}"
    for i, a in enumerate(c.texts):
        for b in c.texts[i + 1:]:
            assert not near(a, b, gap), f"texts touch: {a[4]!r} and {b[4]!r}"
        for m in c.marks:
            assert not near(a, m, gap), f"text {a[4]!r} {tuple(round(v, 1) for v in a[:4])} touches {m[4]} " \
                                        f"{tuple(round(v, 1) for v in m[:4])}"


def count_words(strings: list[str]) -> int:
    return sum(1 for s in strings for tok in s.split() if re.search(r"[0-9A-Za-z]", tok))


# ------------------------------------------------------------------------------------------------------- records
def _locked_literals(rel: str, names: tuple[str, ...], sha256: str) -> dict:
    """Module-level literals of a locked code file, read without running it, after checking its SHA-256."""
    data = (ROOT / rel).read_bytes()
    assert hashlib.sha256(data).hexdigest() == sha256, f"{rel} differs from the locked file"
    out = {}
    for node in ast.parse(data.decode()).body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id in names:
                    out[tgt.id] = ast.literal_eval(node.value)
    assert set(out) == set(names), (rel, set(names) - set(out))
    return out


def load_design() -> dict:
    conf = json.loads((ROOT / CONF).read_text())
    f = _locked_literals(CODE_RULES, ("F",), conf["fixed"]["code_sha256"][CODE_RULES])["F"]
    m = round(1 / f)
    assert math.isclose(1 / f, m) and m > 1
    return {"f": f, "m": m}


WORDS = dict(enumerate("zero one two three four five six seven eight nine ten".split()))


# ------------------------------------------------------------------------------------------------------- shapes
def smooth_closed(pts: list[tuple[float, float]]) -> str:
    """A closed Catmull-Rom curve through the points, as cubic Beziers."""
    n = len(pts)
    d = [f"M {pts[0][0]:.2f} {pts[0][1]:.2f}"]
    for i in range(n):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[(i + 1) % n], pts[(i + 2) % n]
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        d.append(f"C {c1[0]:.2f} {c1[1]:.2f} {c2[0]:.2f} {c2[1]:.2f} {p2[0]:.2f} {p2[1]:.2f}")
    return " ".join(d) + " Z"


BLOB_N, WOBBLE = 3.1, 0.026


def blob_points(x0: float, y0: float, w: float, h: float, k: int = 30, phase: float = 0.0,
                n: float = BLOB_N) -> list[tuple[float, float]]:
    """A pebble: a squircle with a slow hand-drawn wobble that only ever pulls the outline in."""
    cx, cy, a, b = x0 + w / 2, y0 + h / 2, w / 2, h / 2
    pts = []
    for i in range(k):
        t = 2 * math.pi * i / k
        ct, st = math.cos(t), math.sin(t)
        wob = 1.0 - WOBBLE * (1 + math.sin(2 * t + 0.7 + phase)) - 0.6 * WOBBLE * (1 + math.sin(3 * t + 2.1 - phase))
        pts.append((cx + wob * a * math.copysign(abs(ct) ** (2 / n), ct),
                    cy + wob * b * math.copysign(abs(st) ** (2 / n), st)))
    return pts


def blob_edge_x(x0: float, y0: float, w: float, h: float, y: float, side: str, phase: float = 0.0) -> float:
    """The x of the snapshot outline at height y, on its left or right side (from a dense sampling)."""
    pts = np.array(blob_points(x0, y0, w, h, k=1440, phase=phase))
    xs = pts[:, 0][np.abs(pts[:, 1] - y) < 0.6]
    cx = x0 + w / 2
    return float(xs[xs < cx].min() if side == "left" else xs[xs > cx].max())


def blob_edge_y(x0: float, y0: float, w: float, h: float, x: float, side: str, phase: float = 0.0) -> float:
    """The y of the snapshot outline at x, on its top or bottom side (from a dense sampling)."""
    pts = np.array(blob_points(x0, y0, w, h, k=1440, phase=phase))
    ys = pts[:, 1][np.abs(pts[:, 0] - x) < 0.6]
    cy = y0 + h / 2
    return float(ys[ys < cy].min() if side == "top" else ys[ys > cy].max())


def inside_blob(px: float, py: float, x0: float, y0: float, w: float, h: float, pad: float,
                n: float = BLOB_N) -> bool:
    cx, cy, a, b = x0 + w / 2, y0 + h / 2, w / 2 - pad, h / 2 - pad
    wob = 1.0 - 3.2 * WOBBLE
    return (abs(px - cx) / (wob * a)) ** n + (abs(py - cy) / (wob * b)) ** n <= 1.0


def pointer(c: Canvas, p0: tuple[float, float], tip: tuple[float, float], col: str, sw: float = 1.1,
            hl: float = 5.0, hh: float = 2.7) -> None:
    """A straight arrow from p0 to its tip: the body ends under the head and is at least 1.5 head lengths long."""
    L = math.hypot(tip[0] - p0[0], tip[1] - p0[1])
    assert L - hl >= 1.5 * hl, f"arrow too short for its head: {L:.1f} pt"
    ux, uy = (tip[0] - p0[0]) / L, (tip[1] - p0[1]) / L
    c.line(p0[0], p0[1], tip[0] - ux * (hl - 0.4), tip[1] - uy * (hl - 0.4), col, sw, cap="butt")
    head(c, tip, ux, uy, hl, hh, col)


def head(c: Canvas, tip: tuple[float, float], ux: float, uy: float, length: float, half: float, fill: str) -> None:
    """A filled arrowhead with its tip at `tip`, pointing along the unit vector (ux, uy)."""
    bx, by = tip[0] - ux * length, tip[1] - uy * length
    c.polygon([tip, (bx - uy * half, by + ux * half), (bx + uy * half, by - ux * half)], fill)


# ------------------------------------------------------------------------------------------------------- cells
SW, SH = 160.0, 140.0  # one snapshot
Y_STEM = 70.0
PHASE = {"full": 0.0, "thinned": 1.9, "weighted": 3.7}  # each outline wobbles a little differently


def snapshot_cells() -> tuple[np.ndarray, list[str]]:
    """Snapshot-local cell centres: early cells at the left, intermediate cells on a forking trajectory, the
    population that is thinned (rose) at the upper right and the other end population (teal) at the lower right."""
    rng = np.random.default_rng(11)
    pts: list[tuple[float, float]] = []
    kinds: list[str] = []

    def hexblob(cx: float, cy: float, rows: list[int], kind: str, s: float) -> None:
        dy = s * math.sqrt(3) / 2
        for r, n in enumerate(rows):
            y = cy + (r - (len(rows) - 1) / 2) * dy
            for j in range(n):
                x = cx + (j - (n - 1) / 2) * s
                pts.append((x + rng.uniform(-0.6, 0.6), y + rng.uniform(-0.6, 0.6)))
                kinds.append(kind)

    hexblob(30.0, Y_STEM, [2, 3, 2], "early", 10.2)
    for x, dy in ((48.0, -2.5), (59.5, 2.5), (74.0, -12.5), (82.5, -24.0), (90.5, -35.0), (74.0, 12.5),
                  (82.5, 24.0), (90.5, 35.0)):
        pts.append((x, Y_STEM + dy))
        kinds.append("mid")
    hexblob(116.0, Y_STEM - 42.0, [3, 4, 3], "E1", 10.8)
    hexblob(116.0, Y_STEM + 42.0, [3, 4, 3], "E2", 10.8)
    return np.array(pts), kinds


def knn_edges(P: np.ndarray, idx: np.ndarray, k: int = 3, reach: float = 19.0) -> set[tuple[int, int]]:
    edges: set[tuple[int, int]] = set()
    Q = P[idx]
    for a, i in enumerate(idx):
        d = np.hypot(*(Q - Q[a]).T)
        d[a] = np.inf
        for b in np.argsort(d, kind="stable")[:k]:
            if d[b] <= reach:
                j = int(idx[b])
                edges.add((min(int(i), j), max(int(i), j)))
    return edges


class Cells:
    """Shaded cells: one radial gradient per cell colour, highlight at the upper left."""

    def __init__(self, c: Canvas) -> None:
        self.c = c
        self.fill = {k: c.radial(f"cell-{k}", [(0.0, mix(col, WHITE, 0.42), 1.0), (0.55, col, 1.0),
                                               (1.0, dark(col, 0.10), 1.0)], fx=0.34, fy=0.30)
                     for k, col in CELL.items()}
        self.glow = c.radial("glow-E1", [(0.0, ROSE, 0.0), (0.42, ROSE, 0.42), (0.62, ROSE, 0.20), (1.0, ROSE, 0.0)])

    def cell(self, x: float, y: float, kind: str, r: float | None = None, name: str | None = None) -> None:
        r = R_CELL[kind] if r is None else r
        self.c.circle(x, y, r, self.fill[kind], dark(CELL[kind]), 0.6, name=name)

    def ghost(self, x: float, y: float, r: float = R_CELL["E1"], fade: float | None = None,
              name: str | None = None) -> None:
        self.c.circle(x, y, r, WHITE, GREY_M, 0.75, dash="1.6 1.1", stroke_opacity=fade, name=name)

    def weighted(self, x: float, y: float, name: str | None = None) -> None:
        self.c.circle(x, y, R_WEIGHTED * 2.35, self.glow)
        self.cell(x, y, "E1", R_WEIGHTED, name=name)
        self.c.circle(x, y, R_WEIGHTED + 1.5, "none", dark(ROSE, 0.35), 0.8)


# ------------------------------------------------------------------------------------------------------- scenes
def stream(c: Canvas, x0: float, y0: float, share_e1: float, key: str) -> None:
    """The early cells' fate probabilities as a forked stream: branch widths are the probabilities."""
    total = 22.0
    w1, w2 = total * share_e1, total * (1.0 - share_e1)
    X = lambda u: x0 + u  # noqa: E731
    Y = lambda v: y0 + v  # noqa: E731
    yc, xf = Y_STEM, 60.0
    stem = c.linear(f"stream-{key}-stem", [(0.0, STREAM["stem"], 0.0), (1.0, STREAM["stem"], 1.0)], X(22), Y(yc),
                    X(42), Y(yc))
    c.path(f"M {X(22):.2f} {Y(yc):.2f} L {X(xf + 0.6):.2f} {Y(yc):.2f}", stroke=stem, sw=total, cap="butt")
    for w, sign, kind in ((w1, -1, "E1"), (w2, 1, "E2")):
        ys = yc + sign * (total / 2 - w / 2)
        ex, ey = 97.0, yc + sign * 23.0
        cx1, cy1 = xf + 14.0, ys
        cx2, cy2 = ex - 3.0, ey - sign * 19.0
        grad = c.linear(f"stream-{key}-{kind}", [(0.0, STREAM["stem"], 1.0), (1.0, STREAM[kind], 1.0)],
                        X(xf), Y(ys), X(ex), Y(ey))
        c.path(f"M {X(xf):.2f} {Y(ys):.2f} C {X(cx1):.2f} {Y(cy1):.2f} {X(cx2):.2f} {Y(cy2):.2f} {X(ex):.2f} "
               f"{Y(ey):.2f}", stroke=grad, sw=w, cap="butt")
        dx, dy = ex - cx2, ey - cy2
        L = math.hypot(dx, dy)
        ux, uy = dx / L, dy / L
        hw, hl = max(4.8, 0.5 * w + 3.6), max(6.8, 0.3 * w + 5.6)
        head(c, (X(ex + ux * hl), Y(ey + uy * hl)), ux, uy, hl, hw, STREAM[kind])


def snapshot(c: Canvas, cells: Cells, x0: float, y0: float, P: np.ndarray, kinds: list[str], keep: np.ndarray,
             share_e1: float, key: str, weighted: bool = False) -> None:
    pts = blob_points(x0, y0, SW, SH, phase=PHASE[key])
    shade = smooth_closed([(x + 1.2, y + 2.2) for x, y in pts])
    c.path(shade, fill="#000000", opacity=0.06)
    fill = c.radial(f"blob-{key}", [(0.0, BLOB_IN, 1.0), (0.62, BLOB_IN, 1.0), (1.0, BLOB_OUT, 1.0)], 0.42, 0.40)
    c.path(smooth_closed(pts), fill=fill)
    stream(c, x0, y0, share_e1, key)
    idx = np.flatnonzero(keep)
    for i, j in sorted(knn_edges(P, idx)):
        c.line(x0 + P[i, 0], y0 + P[i, 1], x0 + P[j, 0], y0 + P[j, 1], EDGE, 0.7)
    for i in np.flatnonzero(~keep):
        cells.ghost(x0 + P[i, 0], y0 + P[i, 1], name="removed cell")
    for kind in ("mid", "E2", "early", "E1"):
        for i in idx:
            if kinds[i] != kind:
                continue
            x, y = x0 + P[i, 0], y0 + P[i, 1]
            pad = (R_WEIGHTED if weighted and kind == "E1" else R_CELL[kind]) + 1.5
            assert inside_blob(x, y, x0, y0, SW, SH, pad), (key, kind, x, y)
            if weighted and kind == "E1":
                cells.weighted(x, y, name="weighted cell")
            else:
                cells.cell(x, y, kind, name=f"{kind} cell")
    c.mark(x0 + 14.0, y0 + Y_STEM - 13.0, x0 + 108.0, y0 + Y_STEM + 13.0, "stream")


def ribbon(c: Canvas, d: str, tip: tuple[float, float], ux: float, uy: float) -> None:
    c.path(d, stroke=PATH_FILL, sw=9.0, cap="round")
    head(c, tip, ux, uy, 10.0, 8.5, PATH_HEAD)


def gate_scene(c: Canvas, cells: Cells, y: float, x_gate: float, design: dict) -> None:
    """One in five rose cells passes the gate; the others lift off the path and drift away (dashed, fading)."""
    m = design["m"]
    r = 4.8
    before = [(x_gate - 52.0, y), (x_gate - 40.0, y - 6.4), (x_gate - 40.0, y + 6.4), (x_gate - 28.0, y),
              (x_gate - 15.5, y)]
    assert len(before) == m
    for x, yy in before:
        cells.cell(x, yy, "E1", r, name="sorted cell")
    c.line(x_gate, y - 9.0, x_gate, y + 9.0, BRASS_D, 0.9, dash="1.6 1.6")
    for y_a, y_b in ((y - 23.0, y - 9.0), (y + 9.0, y + 23.0)):
        c.path(f"M {x_gate:.2f} {y_a:.2f} L {x_gate:.2f} {y_b:.2f}", stroke=BRASS_D, sw=5.2, cap="round")
        c.path(f"M {x_gate:.2f} {y_a:.2f} L {x_gate:.2f} {y_b:.2f}", stroke=BRASS, sw=3.2, cap="round")
    c.mark(x_gate - 2.6, y - 25.6, x_gate + 2.6, y + 25.6, "gate")
    cells.cell(x_gate + 22.0, y, "E1", r, name="kept cell")
    drift = [(x_gate - 9.0, y - 24.0), (x_gate - 24.0, y - 38.0), (x_gate - 43.0, y - 47.0), (x_gate - 64.0, y - 50.0)]
    assert len(drift) == m - 1
    trail = c.linear("drift-trail", [(0.0, GREY_M, 0.15), (1.0, GREY_M, 0.95)], x_gate - 64.0, y - 50.0,
                     x_gate - 4.0, y - 10.0)
    c.path(f"M {x_gate - 4.0:.2f} {y - 10.0:.2f} C {x_gate - 12:.2f} {y - 34:.2f} {x_gate - 40:.2f} {y - 49:.2f} "
           f"{x_gate - 64:.2f} {y - 50:.2f}", stroke=trail, sw=0.75, dash="1.2 2.2")
    for k, (x, yy) in enumerate(drift):
        cells.ghost(x, yy, r, fade=1.0 - 0.2 * k, name="drifting cell")


def balance_scene(c: Canvas, cells: Cells, x_mid: float, y_floor: float, design: dict) -> tuple[float, float]:
    """A kept cell (x m) balances m cells: the beam is level. Returns the left pan's centre (for the tag)."""
    m = design["m"]
    y_beam = y_floor - 60.0
    half = 37.0
    # stand: base, post, pivot
    c.path(f"M {x_mid - 12:.2f} {y_floor:.2f} L {x_mid + 12:.2f} {y_floor:.2f} L {x_mid + 6:.2f} {y_floor - 5:.2f} "
           f"L {x_mid - 6:.2f} {y_floor - 5:.2f} Z", fill=BRASS, stroke=BRASS_D, sw=0.7)
    c.line(x_mid, y_floor - 5.0, x_mid, y_beam, BRASS_D, 2.4, cap="butt")
    c.line(x_mid - half, y_beam, x_mid + half, y_beam, BRASS_D, 2.6)
    c.circle(x_mid, y_beam, 3.0, BRASS, BRASS_D, 0.8)
    c.mark(x_mid - 12.0, y_floor - 5.0, x_mid + 12.0, y_floor, "balance base")
    c.mark(x_mid - half - 1.3, y_beam - 3.0, x_mid + half + 1.3, y_beam + 3.0, "balance beam")
    pans = []
    for sign in (-1, 1):
        px = x_mid + sign * half
        py = y_beam + 27.0
        pw = 15.0
        for sx in (-1, 1):
            c.line(px, y_beam + 1.0, px + sx * (pw - 1.5), py, BRASS_D, 0.6)
        c.path(f"M {px - pw:.2f} {py:.2f} Q {px:.2f} {py + 9.0:.2f} {px + pw:.2f} {py:.2f} Z", fill=BRASS,
               stroke=BRASS_D, sw=0.7)
        c.mark(px - pw, py - 0.5, px + pw, py + 5.0, "pan")
        pans.append((px, py))
    (lx, ly), (rx, ry) = pans
    cells.weighted(lx, ly - R_WEIGHTED - 0.6, name="kept cell on the pan")
    r = 3.9
    pile = [(rx - 2 * r - 0.4, ry - r - 0.3), (rx, ry - r - 0.3), (rx + 2 * r + 0.4, ry - r - 0.3),
            (rx - r - 0.2, ry - 3 * r - 0.6), (rx + r + 0.2, ry - 3 * r - 0.6)]
    assert len(pile) == m
    for x, y in pile:
        cells.ghost(x, y, r, name="cells on the pan")
    return lx, ly


# ------------------------------------------------------------------------------------------------------- build
def build(design: dict) -> tuple[Canvas, str]:
    c = Canvas()
    c.layer("Background")
    c.add(f'<rect x="0" y="0" width="{W:g}" height="{H:g}" fill="{WHITE}"/>')
    cells_ = None

    # places: full upper left, weighted upper right, thinned lower centre; the title between full and weighted
    x_full, y_full = MARGIN, MARGIN
    x_wt, y_wt = W - MARGIN - SW, MARGIN
    x_th, y_th = (W - SW) / 2, 100.0
    y_path = 223.0

    c.layer("Path")
    # full -> thinned: down the left edge, along the bottom, into the thinned snapshot
    xl = x_full + 18.0
    x_in = blob_edge_x(x_th, y_th, SW, SH, y_path, "left", PHASE["thinned"]) - 2.0  # the arrowhead's tip
    c_path = (f"M {xl:.2f} {y_full + SH - 18:.2f} L {xl:.2f} {y_path - 20:.2f} Q {xl:.2f} {y_path:.2f} "
              f"{xl + 20:.2f} {y_path:.2f} L {x_in - 10:.2f} {y_path:.2f}")
    ribbon(c, c_path, (x_in, y_path), 1.0, 0.0)
    # thinned -> weighted: along the bottom, up the right edge, into the weighted snapshot
    xr = W - MARGIN - 18.0
    x_out = x_th + SW - 13.0
    y_top = blob_edge_y(x_wt, y_wt, SW, SH, W - MARGIN - 18.0, "bottom", PHASE["weighted"]) + 2.0
    c_path = (f"M {x_out:.2f} {y_path:.2f} L {xr - 20:.2f} {y_path:.2f} Q {xr:.2f} {y_path:.2f} {xr:.2f} "
              f"{y_path - 20:.2f} L {xr:.2f} {y_top + 10:.2f}")
    ribbon(c, c_path, (xr, y_top), 0.0, -1.0)
    c.mark(xl - 5.5, y_full + SH, xl + 5.5, y_path + 5.5, "path left")
    c.mark(xl, y_path - 5.5, x_in, y_path + 5.5, "path bottom left")
    c.mark(x_out, y_path - 5.5, xr, y_path + 5.5, "path bottom right")
    c.mark(xr - 5.5, y_top, xr + 5.5, y_path + 5.5, "path right")

    P, kinds = snapshot_cells()
    K = np.array(kinds)
    e1 = np.flatnonzero(K == "E1")
    n_keep = round(design["f"] * len(e1))
    assert 0 < n_keep < len(e1)
    kept = [int(e1[3]), int(e1[8])][:n_keep]
    keep_full = np.ones(len(K), bool)
    keep_thin = keep_full.copy()
    keep_thin[e1] = False
    keep_thin[kept] = True
    shares = {"full": 0.5, "thinned": 0.14, "weighted": 0.5}  # illustrative fate probabilities (stream widths)

    for label, (x0, y0), keep, wt in (("Full snapshot", (x_full, y_full), keep_full, False),
                                      ("Thinned snapshot", (x_th, y_th), keep_thin, False),
                                      ("Weighted snapshot", (x_wt, y_wt), keep_thin, True)):
        c.layer(label)
        if cells_ is None:
            cells_ = Cells(c)
        key = label.split()[0].lower()
        snapshot(c, cells_, x0, y0, P, kinds, keep, shares[key], key, weighted=wt)
        c.text(x0 + 22.0, y0 + 29.0, key, color=TAG_COLOUR[key])

    c.layer("Gate")
    gate_scene(c, cells_, y_path, x_full + 106.0, design)
    c.text(x_full + 106.0 + 7.5, y_path - 17.0, f"1 in {design['m']} kept", color=TAG_COLOUR["thinned"])

    c.layer("Balance")
    lx, ly = balance_scene(c, cells_, x_wt + 76.0, y_path - 5.5, design)
    c.text(lx - 2 * R_WEIGHTED - 6.0, ly - 1.0, f"×{design['m']}", anchor="end", color=TAG_COLOUR["weighted"])

    c.layer("Finding: weighted matches full")
    finding(c, cells_, shares, x_full + SW, x_wt)
    # what the rings (and the streams) show: under the nearly-equal sign, nearer the rings than the thinned snapshot
    box = c.text((x_full + SW + x_wt) / 2, 91.0, "fate probabilities", anchor="middle", color=TAG_COLOUR["fate"])
    for x in np.linspace(box[0], box[2], 13):
        assert blob_edge_y(x_th, y_th, SW, SH, x, "top", PHASE["thinned"]) - box[3] >= 6.0, "fate tag near thinned"
    # the thinned sample's ring, in the open space beside it: pushed off the even split
    tx, ty, tr = x_th - 40.0, y_th + 66.0, 22.0
    fate_ring(c, cells_, tx, ty, tr, shares["thinned"], "thinned")
    xe = blob_edge_x(x_th, y_th, SW, SH, ty + 4.0, "left", PHASE["thinned"])
    pointer(c, (xe + 2.0, ty + 3.0), (tx + tr + 2.0, ty + 1.0), GREY_M)

    check_layout(c)
    return c, alt_text(design, n_keep, len(e1))


# ------------------------------------------------------------------------------------------------------- caption
def alt_text(design: dict, n_keep: int, n_e1: int) -> str:
    m = WORDS[design["m"]]
    return (
        "Three drawings of the same cell sample, set in a V around two fate rings. Full, at the upper left: dark early "
        "cells at the left fork toward a rose end population at the upper right and a teal one at the lower right, "
        "on a graph of neighbouring cells; a forked stream from the early cells splits evenly toward the two. "
        f"Thinned, at the lower centre: {WORDS[n_e1 - n_keep]} of the {WORDS[n_e1]} rose cells are dashed "
        "outlines, and the stream's rose branch narrows while its teal branch widens. Weighted, at the upper right: "
        "the kept rose cells are enlarged with a rose glow, and the stream is even again. Between full and weighted, "
        "at the top, two rings around a small cluster of early cells, each half rose and half teal, stand side by side "
        "with a nearly-equal sign between them and the tag fate probabilities below it; each ring is fed by a short "
        "grey arrow from its snapshot. A smaller ring left of the thinned snapshot is mostly teal. A light path leads from "
        f"full to thinned to weighted. On it, at the lower left, one of {m} rose cells passes between two posts "
        f"while the other {WORDS[design['m'] - 1]} drift away as dashed outlines, tagged one in {m} kept; at the "
        f"lower right, a kept rose cell on one pan of a level balance weighs as much as {m} dashed cells on the "
        f"other, tagged times {m}."
    )


def write_caption(design: dict, alt: str) -> None:
    m = design["m"]
    text = f"""# Graphical abstract

**{TITLE}.** The same sample of cells drawn three times. Full: early cells (dark) differentiate through intermediate cells (grey) into two end populations (rose, teal), linked by a graph of neighbouring cells; the forked stream from the early cells shows their fate probabilities. Thinned: one end population is thinned at random to one cell in {WORDS[m]} (dashed: removed), which pushes the early cells' fate probabilities away from it. Weighted: each kept cell carries a weight of {WORDS[m]}, the inverse of its inclusion probability, in the components, the neighbour lists and the walk, which brings the early cells' fate probabilities back to nearly those of the full sample. The rings show the early cells' fate probabilities: nearly equal in the full and the weighted samples (top), pushed toward the other population in the thinned one. The drawing is illustrative.

## Alt text

{alt}
"""
    CAPTION.write_text(text, encoding="utf-8")


def fate_ring(c: Canvas, cells: Cells, cx: float, cy: float, ro: float, share_e1: float, key: str) -> None:
    """The early cells' fate probabilities as a ring (rose share from the top, clockwise) around the early cells."""
    ri = 0.58 * ro
    c.circle(cx + 1.0, cy + 1.8, ro, "#000000", opacity=0.07)
    a_end = -math.pi / 2 + 2 * math.pi * share_e1

    def sector(a0: float, a1: float, col: str) -> None:
        large = 1 if a1 - a0 > math.pi else 0
        p = [(cx + ro * math.cos(a0), cy + ro * math.sin(a0)), (cx + ro * math.cos(a1), cy + ro * math.sin(a1)),
             (cx + ri * math.cos(a1), cy + ri * math.sin(a1)), (cx + ri * math.cos(a0), cy + ri * math.sin(a0))]
        c.path(f"M {p[0][0]:.2f} {p[0][1]:.2f} A {ro} {ro} 0 {large} 1 {p[1][0]:.2f} {p[1][1]:.2f} "
               f"L {p[2][0]:.2f} {p[2][1]:.2f} A {ri} {ri} 0 {large} 0 {p[3][0]:.2f} {p[3][1]:.2f} Z",
               fill=col, stroke=WHITE, sw=1.2)

    sector(-math.pi / 2, a_end, ROSE)
    sector(a_end, 3 * math.pi / 2, TEAL)
    c.circle(cx, cy, ri - 0.6, BLOB_IN)
    r = 0.17 * ro
    for k in range(7):  # the early cells, a small hexagon of seven
        a = 2 * math.pi * k / 6
        x, y = (cx, cy) if k == 6 else (cx + 2.05 * r * math.cos(a), cy + 2.05 * r * math.sin(a))
        cells.cell(x, y, "early", r)
    c.mark(cx - ro, cy - ro, cx + ro, cy + ro, f"fate ring {key}")


def finding(c: Canvas, cells: Cells, shares: dict, x_left: float, x_right: float) -> None:
    """Between the full and the weighted snapshots: their early cells' fate rings, side by side and equal."""
    ro, cy = 29.0, 48.0
    xm = (x_left + x_right) / 2
    xa, xb = xm - 40.0, xm + 40.0
    fate_ring(c, cells, xa, cy, ro, shares["full"], "full")
    fate_ring(c, cells, xb, cy, ro, shares["weighted"], "weighted")
    for dy in (-4.0, 4.0):  # nearly equal: two waves
        c.path(f"M {xm - 10:.2f} {cy + dy + 1.2:.2f} C {xm - 5:.2f} {cy + dy - 3.2:.2f} {xm - 2:.2f} {cy + dy - 3.0:.2f} "
               f"{xm:.2f} {cy + dy:.2f} S {xm + 5:.2f} {cy + dy + 3.2:.2f} {xm + 10:.2f} {cy + dy - 1.2:.2f}",
               stroke=GREY_D, sw=2.6, cap="round")
    c.mark(xm - 11.5, cy - 8.5, xm + 11.5, cy + 8.5, "nearly equal")
    # each ring is read off its own snapshot
    for x0, x1 in ((x_left - 3.0, xa - ro - 2.0), (x_right + 3.0, xb + ro + 2.0)):
        pointer(c, (x0, cy + 14.0), (x1, cy + 4.0), GREY_M)


def audit_text(c: Canvas) -> dict:
    strings = [a["text"] for a in c.audit]
    words = count_words(strings)
    assert words <= WORD_BUDGET, f"{words} words (budget {WORD_BUDGET})"
    assert all(contrast(a["color"]) >= 4.5 and contrast(a["color"], BLOB_OUT) >= 4.5 for a in c.audit)
    assert min(a["size"] for a in c.audit) >= FS_TAG
    assert not any(a["role"] == "title" for a in c.audit)  # the finding is drawn; the title is the caption's
    return dict(words=words, min_size=min(a["size"] for a in c.audit))


# ------------------------------------------------------------------------------------------------------- main
def main() -> None:
    design = load_design()
    c, alt = build(design)
    report = audit_text(c)
    svg_path, pdf_path, png_path = (HERE / f"{STEM}.{ext}" for ext in ("svg", "pdf", "png"))
    svg_path.write_text(c.svg(TITLE, alt), encoding="utf-8")
    subprocess.run(["inkscape", str(svg_path), "--export-area-page", "--export-type=pdf",
                    f"--export-filename={pdf_path}"], check=True, capture_output=True)
    subprocess.run(["inkscape", str(svg_path), "--export-area-page", "--export-type=png", "--export-dpi=600",
                    "--export-background=#ffffff", "--export-background-opacity=1", f"--export-filename={png_path}"],
                   check=True, capture_output=True)
    with Image.open(png_path) as im:  # opaque RGB for submission systems
        rgb = im.convert("RGB")
    rgb.save(png_path, dpi=(600, 600))
    write_caption(design, alt)
    print(f"{STEM}: {W / 72:.2f} x {H / 72:.2f} in; {report['words']} words (budget {WORD_BUDGET}); smallest type "
          f"{report['min_size']:g} pt; kept fraction F = {design['f']} <- {CODE_RULES} (SHA-256 checked)")


if __name__ == "__main__":
    main()
