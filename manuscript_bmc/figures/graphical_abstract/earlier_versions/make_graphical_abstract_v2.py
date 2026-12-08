#!/usr/bin/env python3
"""Graphical abstract of the scRL3 methods paper (BMC Bioinformatics): a picture story with two mini gauges.

Writes, next to this script:
  scRL3_Fig1_graphical_abstract.svg   editable SVG, one named Inkscape layer per part, text kept as text
  scRL3_Fig1_graphical_abstract.pdf   vector PDF exported by Inkscape
  scRL3_Fig1_graphical_abstract.png   300-dpi PNG exported by Inkscape
  scRL3_Fig1_caption.md               caption, alt text and figure sources

The canvas is 7.0 x 3.5 in (504 x 252 pt), one SVG unit per point, so every type size is a printed size: title
16 pt, tags 12 pt, secondary tags and ticks 11 pt; Arial, black, normal weight; 4 pt outer margin. The pictures carry
the message:

  top     three snapshots of the same cells: full; thinned (most cells of the rose end population removed, dashed);
          weighted (the kept rose cells enlarged, marked x5). The walk from the scored early cells is drawn as a
          forked band whose branch widths illustrate the early cells' fate probabilities, repeated as a short stacked
          bar under the early cells: even in the full snapshot, pushed away from the thinned population after
          thinning, even again after weighting.
  bottom  excess shift: the share of the excess squared shift left by weighting (rule S, locked analysis), against
          100% for the unweighted thinned sample; clonal skill: the mean skill loss K with its one-sided 95% upper
          limit against the margin of rule K (locked analysis). Badges give the verdicts (check: held; question
          mark: undecided).

Every printed number and plotted value is read from the locked confirmation record and the locked code
(code/protocol_b.py, read without running it after its SHA-256 matched the record). The cell drawings and the band
widths are illustrative.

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
from PIL import ImageFont

TITLE = "Inverse-probability weights undo the thinning shift in fate predictions"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # scrl3-design/
STEM = "scRL3_Fig1_graphical_abstract"
CAPTION = HERE / "scRL3_Fig1_caption.md"
CONF = "results/protocol/confirmation/analysis.json"
CODE_RULES = "code/protocol_b.py"

# ------------------------------------------------------------------------------------------------------- style
W, H = 504.0, 252.0  # 7.0 x 3.5 in
FS_TITLE, FS_TAG, FS_TICK, FS_MIN = 16.0, 12.5, 11.5, 10.5
MARGIN = 4.0
WORD_BUDGET = 40

INK, INK2, WHITE = "#000000", "#4d4d4d", "#ffffff"
GREY_D, GREY_M, GREY_L, HAIR = "#4d4d4d", "#8c8c8c", "#c2c2c2", "#e7e7e7"
TEAL, ROSE, FOREST, OCHRE, BRICK = "#00939a", "#cf5c7c", "#2e7d4f", "#c18a12", "#c0492f"  # scRL 3 teal-led theme
TEXT_COLOURS = {INK, INK2}


def mix(hex_colour: str, other: str, k: float) -> str:
    a = [int(hex_colour[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(other[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * k):02x}" for x, y in zip(a, b))


def dark(c: str) -> str:
    return mix(c, "#000000", 0.28)


FRAME = mix(HAIR, WHITE, 0.45)
EDGE = GREY_L
FLOW = {"stem": mix(GREY_L, WHITE, 0.35), "E1": mix(ROSE, WHITE, 0.58), "E2": mix(TEAL, WHITE, 0.58)}
CELL = {"early": (GREY_D, dark(GREY_D)), "mid": (GREY_L, GREY_M), "E1": (ROSE, dark(ROSE)),
        "E2": (TEAL, dark(TEAL))}
R_CELL = {"early": 4.2, "mid": 3.4, "E1": 4.2, "E2": 4.2}
R_WEIGHTED, RING_GAP = 5.6, 1.4


# ------------------------------------------------------------------------------------------------------- fonts
def _font_file(pattern: str, expect: str) -> str:
    path = subprocess.run(["fc-match", "-f", "%{file}", pattern], check=True, capture_output=True, text=True).stdout
    assert expect in Path(path).name, f"{pattern} resolved to {path}"
    return path


FONT = ImageFont.truetype(_font_file("Arial:style=Regular", "Arial"), 100)


def measure(s: str, size: float) -> tuple[float, float, float]:
    l, t, r, b = FONT.getbbox(s, anchor="ls")
    return FONT.getlength(s) * size / 100, t * size / 100, b * size / 100


# ------------------------------------------------------------------------------------------------------- canvas
class Canvas:
    """SVG elements collected into named Inkscape layers, with the ink box of every text and of every mark."""

    def __init__(self, width_pt: float) -> None:
        self.width = width_pt
        self.layers: dict[str, list[str]] = {}
        self._layer: list[str] = []
        self.texts: list[tuple[float, float, float, float, str]] = []
        self.marks: list[tuple[float, float, float, float, str]] = []
        self.audit: list[dict] = []

    def layer(self, label: str) -> None:
        self._layer = self.layers.setdefault(label, [])

    def add(self, element: str) -> None:
        self._layer.append(element)

    def mark(self, x0: float, y0: float, x1: float, y1: float, name: str) -> None:
        self.marks.append((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1), name))

    def text(self, x: float, y: float, s: str, size: float = FS_TAG, anchor: str = "start", color: str = INK,
             role: str = "tag") -> tuple[float, float, float, float]:
        assert color in TEXT_COLOURS
        w, top, bottom = measure(s, size)
        x0 = {"start": x, "middle": x - w / 2, "end": x - w}[anchor]
        box = (x0, y + top, x0 + w, y + bottom)
        self.texts.append((*box, s))
        self.audit.append(dict(text=s, size=size, color=color, bold=False, role=role))
        a = f' text-anchor="{anchor}"' if anchor != "start" else ""
        self.add(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size:g}"{a} fill="{color}">'
                 f"{html.escape(s, quote=False)}</text>")
        return box

    def line(self, x1, y1, x2, y2, color=INK, sw=0.6, dash: str | None = None, cap: str = "butt", name=None) -> None:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}" '
                 f'stroke-width="{sw:g}" stroke-linecap="{cap}"{d}/>')
        if name:
            h = sw / 2
            self.mark(min(x1, x2) - h, min(y1, y2) - h, max(x1, x2) + h, max(y1, y2) + h, name)

    def circle(self, cx, cy, r, fill, stroke="none", sw=0.0, dash: str | None = None, name=None) -> None:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:g}" fill="{fill}" stroke="{stroke}" '
                 f'stroke-width="{sw:g}"{d}/>')
        if name:
            rr = r + sw / 2
            self.mark(cx - rr, cy - rr, cx + rr, cy + rr, name)

    def rect(self, x, y, w, h, fill="none", stroke="none", sw=0.0, rx=0.0, dash: str | None = None, name=None) -> None:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{rx:g}" fill="{fill}" '
                 f'stroke="{stroke}" stroke-width="{sw:g}"{d}/>')
        if name:
            self.mark(x - sw / 2, y - sw / 2, x + w + sw / 2, y + h + sw / 2, name)

    def path(self, d: str, fill="none", stroke=INK, sw=0.6, extra: str = "") -> None:
        self.add(f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:g}"{extra}/>')

    def polygon(self, pts, fill, name=None) -> None:
        p = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        self.add(f'<polygon points="{p}" fill="{fill}"/>')
        if name:
            xs, ys = [q[0] for q in pts], [q[1] for q in pts]
            self.mark(min(xs), min(ys), max(xs), max(ys), name)

    def arrow(self, x1, y1, x2, y2, color=INK, sw=1.0, head: float | None = None, name=None) -> None:
        L = math.hypot(x2 - x1, y2 - y1)
        ux, uy = (x2 - x1) / L, (y2 - y1) / L
        hl = head if head is not None else max(4.5, 1.5 * sw + 3.0)
        hw = max(2.2, 0.95 * sw + 1.6)
        bx, by = x2 - ux * hl, y2 - uy * hl
        self.line(x1, y1, bx + ux * 0.3, by + uy * 0.3, color, sw)
        self.polygon([(x2, y2), (bx - uy * hw, by + ux * hw), (bx + uy * hw, by - ux * hw)], color)
        if name:
            pad = max(hw, sw / 2)
            self.mark(min(x1, x2) - pad, min(y1, y2) - pad, max(x1, x2) + pad, max(y1, y2) + pad, name)

    def svg(self, height: float, title: str, desc: str) -> str:
        groups = []
        for label, elements in self.layers.items():
            slug = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")
            lock = ' sodipodi:insensitive="true"' if label == "Background" else ""
            body = "\n    ".join(elements)
            groups.append(f'  <g inkscape:groupmode="layer" id="layer-{slug}" inkscape:label="{label}"{lock}>\n'
                          f"    {body}\n  </g>")
        return (f'<?xml version="1.0" encoding="UTF-8"?>\n'
                f'<svg xmlns="http://www.w3.org/2000/svg" '
                f'xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" '
                f'xmlns:sodipodi="http://sodipodi.sourceforge.net/DTD/sodipodi-0.dtd" xml:space="preserve" '
                f'width="{self.width / 72:.4f}in" height="{height / 72:.4f}in" '
                f'viewBox="0 0 {self.width:g} {height:g}" font-family="Arial" role="img" '
                f'aria-labelledby="figure-title figure-description">\n'
                f'  <title id="figure-title">{html.escape(title)}</title>\n'
                f'  <desc id="figure-description">{html.escape(desc)}</desc>\n'
                f'  <sodipodi:namedview id="namedview" pagecolor="#ffffff" inkscape:document-units="pt"/>\n'
                + "\n".join(groups) + "\n</svg>\n")


def check_layout(c: Canvas, height: float, gap: float = 1.0) -> None:
    """No text outside the canvas; no two texts, and no text and registered mark, closer than `gap` pt."""

    def near(a, b, g) -> bool:
        return min(a[2], b[2]) - max(a[0], b[0]) > -g and min(a[3], b[3]) - max(a[1], b[1]) > -g

    for t in c.texts:
        assert t[0] >= 0.0 and t[2] <= c.width and t[1] >= 0.0 and t[3] <= height, f"clipped: {t[4]}"
    def inside(a, m, g) -> bool:
        return m[0] + g <= a[0] and a[2] <= m[2] - g and m[1] + g <= a[1] and a[3] <= m[3] - g

    for i, a in enumerate(c.texts):
        for b in c.texts[i + 1:]:
            assert not near(a, b, gap), f"texts touch: {a[4]!r} and {b[4]!r}"
        for m in c.marks:
            if m[4].startswith("container:") and inside(a, m, gap):
                continue  # a text inside its own container (the weight badge)
            assert not near(a, m, gap), f"text {a[4]!r} {a[:4]} touches {m[4]} {m[:4]}"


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


def load_values() -> dict:
    v: dict = {"prov": []}

    def note(label: str, value, path: str, file: str = CONF) -> None:
        v["prov"].append((label, value, file, path))

    conf = json.loads((ROOT / CONF).read_text())
    lit = _locked_literals(CODE_RULES, ("F", "RULE_S", "RULE_K"), conf["fixed"]["code_sha256"][CODE_RULES])
    v.update(f=lit["F"], rule_S=tuple(lit["RULE_S"]), rule_K=tuple(lit["RULE_K"]))
    weight = 1 / v["f"]
    assert math.isclose(weight, round(weight)) and weight > 1
    v["m"] = round(weight)
    note("kept fraction f (drawing: kept cells of the rose population)", v["f"], "F", CODE_RULES)
    note("nominal weight 1/f (badge x5)", v["m"], "1 / F", CODE_RULES)
    note("rule K margin (dashed line)", v["rule_K"][1], "RULE_K[1]", CODE_RULES)
    acr = conf["across_design_A"]
    v["S"] = {k: acr["S"][k] for k in ("mean", "holds")}
    v["K"] = {k: acr["K"][k] for k in ("mean", "upper", "holds")}
    note("excess shift left by weighting, e_S mean (black bar, printed as a percentage)", v["S"]["mean"],
         "across_design_A.S.mean")
    note("rule S held (check badge)", v["S"]["holds"], "across_design_A.S.holds")
    note("clonal skill loss K, mean (square)", v["K"]["mean"], "across_design_A.K.mean")
    note("clonal skill loss K, one-sided 95% upper limit (bar end)", v["K"]["upper"], "across_design_A.K.upper")
    note("rule K held (question-mark badge: undecided)", v["K"]["holds"], "across_design_A.K.holds")
    assert v["S"]["holds"] is True
    assert v["K"]["holds"] is False and v["K"]["mean"] <= v["rule_K"][0] and v["K"]["upper"] >= v["rule_K"][1]
    v["n_datasets"] = len(acr["datasets"])
    return v


# ------------------------------------------------------------------------------------------------------- drawing
GAP = 16.0  # between the snapshot cards (the arrows sit in the gaps)
FW, FH = (W - 2 * MARGIN - 2 * GAP) / 3, 162.0  # snapshot card
SY = FH / 150.0  # the drawing was laid out on a 150-pt card; stretched to FH
Y_STEM = 78.0 * SY  # card-local height of the trajectory stem (and of the arrows between cards)


def snapshot_cells() -> tuple[np.ndarray, list[str]]:
    """Card-local cell centres: scored early cells at the left, intermediate cells on a forking trajectory, the
    thinned end population (rose) at the top right and the other end population (teal) at the bottom right."""
    rng = np.random.default_rng(11)
    pts: list[tuple[float, float]] = []
    kinds: list[str] = []

    def hexblob(cx: float, cy: float, rows: list[int], kind: str, s: float) -> None:
        dy = s * math.sqrt(3) / 2
        for r, n in enumerate(rows):
            y = cy + (r - (len(rows) - 1) / 2) * dy
            for j in range(n):
                x = cx + (j - (n - 1) / 2) * s
                pts.append((x + rng.uniform(-0.5, 0.5), y + rng.uniform(-0.5, 0.5)))
                kinds.append(kind)

    hexblob(25.0, Y_STEM, [2, 3, 2], "early", 10.0)
    for x, dy in ((47.0, -2.5), (58.5, 2.5), (73.0, -12.5), (81.5, -24.5), (89.5, -36.0), (73.0, 12.5), (81.5, 24.5),
                  (89.5, 36.0)):
        pts.append((x, Y_STEM + dy))
        kinds.append("mid")
    hexblob(123.0, 31.0, [3, 4, 3], "E1", 11.0)
    hexblob(123.0, FH - 25.5, [3, 4, 3], "E2", 11.0)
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


def flow(c: Canvas, x0: float, y0: float, share_e1: float) -> None:
    """The walk from the early cells as a forked band: branch widths illustrate the fate probabilities."""
    total = 22.0
    w1, w2 = total * share_e1, total * (1.0 - share_e1)
    X = lambda u: x0 + u  # noqa: E731
    Y = lambda v: y0 + v  # noqa: E731
    yc, xf = Y_STEM, 63.0
    c.path(f"M {X(16):.2f} {Y(yc):.2f} L {X(xf + 0.5):.2f} {Y(yc):.2f}", stroke=FLOW["stem"], sw=total)
    for w, sign, kind, end in ((w1, -1, "E1", (98.0, 49.0)), (w2, 1, "E2", (98.0, FH - 42.0))):
        ys = yc + sign * (total / 2 - w / 2)
        ex, ey = end
        cx1, cy1 = xf + 13.0, ys
        cx2, cy2 = ex - 2.5, ey - sign * 21.0
        c.path(f"M {X(xf):.2f} {Y(ys):.2f} C {X(cx1):.2f} {Y(cy1):.2f} {X(cx2):.2f} {Y(cy2):.2f} {X(ex):.2f} "
               f"{Y(ey):.2f}", stroke=FLOW[kind], sw=w)
        dx, dy = ex - cx2, ey - cy2
        L = math.hypot(dx, dy)
        ux, uy = dx / L, dy / L
        hw, hl = max(4.6, 0.5 * w + 3.4), max(6.5, 0.3 * w + 5.5)
        tip = (X(ex + ux * hl), Y(ey + uy * hl))
        c.polygon([tip, (X(ex) - uy * hw, Y(ey) + ux * hw), (X(ex) + uy * hw, Y(ey) - ux * hw)], FLOW[kind])


def prediction_bar(c: Canvas, x: float, y: float, w: float, h: float, share_e1: float) -> None:
    """The scored cells' predicted fate shares as a short stacked bar: rose and teal end populations."""
    c.rect(x, y, w * share_e1, h, fill=ROSE)
    c.rect(x + w * share_e1, y, w * (1.0 - share_e1), h, fill=TEAL)
    c.rect(x, y, w, h, stroke=GREY_D, sw=0.7, rx=1.2, name="prediction bar")


def snapshot(c: Canvas, x0: float, y0: float, P: np.ndarray, kinds: list[str], keep: np.ndarray, share_e1: float,
             weighted: bool = False) -> None:
    c.rect(x0, y0, FW, FH, fill=FRAME, rx=8.0)
    flow(c, x0, y0, share_e1)
    idx = np.flatnonzero(keep)
    for i, j in sorted(knn_edges(P, idx)):
        c.line(x0 + P[i, 0], y0 + P[i, 1], x0 + P[j, 0], y0 + P[j, 1], EDGE, 0.7)
    for i in np.flatnonzero(~keep):
        c.circle(x0 + P[i, 0], y0 + P[i, 1], R_CELL["E1"], WHITE, GREY_M, 0.8, dash="1.5 1.0", name="removed cell")
    for kind in ("mid", "E2", "early", "E1"):
        for i in idx:
            if kinds[i] != kind:
                continue
            x, y = x0 + P[i, 0], y0 + P[i, 1]
            fill, stroke = CELL[kind]
            if weighted and kind == "E1":
                c.circle(x, y, R_WEIGHTED + RING_GAP, "none", INK, 1.1, name="weighted cell")
                c.circle(x, y, R_WEIGHTED, fill, stroke, 0.8)
            else:
                c.circle(x, y, R_CELL[kind], fill, stroke, 0.7, name=f"{kind} cell")
    # the scored cells' predicted fate shares, under them (illustrative; the same shares as the band widths)
    prediction_bar(c, x0 + 7.0, y0 + Y_STEM + 25.0, 40.0, 11.0, share_e1)


def badge(c: Canvas, x: float, y: float, kind: str, r: float = 7.0) -> None:
    col = {"held": FOREST, "undecided": OCHRE}[kind]
    c.circle(x, y, r, col, dark(col), 0.7, name=f"badge {kind}")
    k = r / 5.6
    if kind == "held":
        c.path(f"M {x - 2.6 * k:.2f} {y + 0.1 * k:.2f} L {x - 0.7 * k:.2f} {y + 2.2 * k:.2f} "
               f"L {x + 2.8 * k:.2f} {y - 2.3 * k:.2f}", stroke=INK, sw=1.4,
               extra=' stroke-linecap="round" stroke-linejoin="round"')
    else:
        c.path(f"M {x - 1.9 * k:.2f} {y - 1.6 * k:.2f} C {x - 1.9 * k:.2f} {y - 4.1 * k:.2f} {x + 2.1 * k:.2f} "
               f"{y - 4.1 * k:.2f} {x + 2.0 * k:.2f} {y - 1.7 * k:.2f} C {x + 1.9 * k:.2f} {y - 0.2 * k:.2f} "
               f"{x:.2f} {y - 0.3 * k:.2f} {x:.2f} {y + 1.3 * k:.2f}", stroke=INK, sw=1.35,
               extra=' stroke-linecap="round"')
        c.circle(x, y + 3.25 * k, 0.9, INK)


def pct(v: float) -> str:
    return f"{100 * v:.1f}%"


def build(v: dict) -> tuple[Canvas, float, str]:
    c = Canvas(W)
    c.layer("Background")
    c.add(f'<rect x="0" y="0" width="{W:g}" height="{H:g}" fill="{WHITE}"/>')
    x_left, x_right = MARGIN, W - MARGIN

    c.layer("Title")
    c.text(x_left, MARGIN + 11.7, TITLE, FS_TITLE, role="title")

    # ---------------------------------------------------------------- top: the picture story
    c.layer("Story: full, thinned, weighted")
    P, kinds = snapshot_cells()
    K = np.array(kinds)
    e1 = np.flatnonzero(K == "E1")
    n_keep = round(v["f"] * len(e1))
    assert 0 < n_keep < len(e1)
    kept = [int(e1[3]), int(e1[8])][:n_keep]
    keep_full = np.ones(len(K), bool)
    keep_thin = keep_full.copy()
    keep_thin[e1] = False
    keep_thin[kept] = True
    y0 = MARGIN + 11.7 + 7.0
    xs = [x_left + k * (FW + GAP) for k in range(3)]
    shares = (0.5, 0.14, 0.5)  # illustrative fate probabilities of the early cells (band widths)
    for x, keep, share, weighted in zip(xs, (keep_full, keep_thin, keep_thin), shares, (False, False, True)):
        snapshot(c, x, y0, P, kinds, keep, share, weighted)
    for x, tag in zip(xs, ("full", "thinned", "weighted")):
        c.text(x + 7.0, y0 + 17.0, tag)
    for k in range(2):
        c.arrow(xs[k] + FW + 3.0, y0 + Y_STEM, xs[k + 1] - 3.0, y0 + Y_STEM, INK, 1.2, head=6.0, name="story arrow")
    # the weight badge, beside the enlarged cells
    bw, bh = 25.0, 15.0
    ring = R_WEIGHTED + RING_GAP + 0.55
    bx = xs[2] + P[kept, 0].min() - ring - 3.5 - bw
    by = y0 + P[kept, 1].min() - 5.5 - bh / 2
    c.rect(bx, by, bw, bh, fill=WHITE, stroke=INK, sw=0.8, rx=bh / 2, name="container: weight badge")
    c.text(bx + bw / 2, by + 11.2, f"×{v['m']}", FS_TICK, anchor="middle")
    story_bottom = y0 + FH

    # ---------------------------------------------------------------- bottom: two mini gauges, side by side
    c.layer("Gauges")
    y_t = story_bottom + 19.5  # baseline of the gauge titles
    # excess shift, under the first two cards: unweighted thinned sample 100%, weighted e_S
    tb = c.text(x_left, y_t, "excess shift")
    badge(c, tb[2] + 12.0, y_t - 4.3, "held", r=8.0)
    x_lab = x_left + 46.0
    x_bar0 = x_lab + 5.0
    x_g1 = xs[1] + FW  # the gauge ends under the right edge of the second card
    L = x_g1 - x_bar0 - 33.0
    rows = (("thinned", 1.0, GREY_M), ("weighted", v["S"]["mean"], INK))
    for i, (lab, val, col) in enumerate(rows):
        yc = y_t + 16.0 + 19.5 * i
        c.text(x_lab, yc + 4.0, lab, FS_TICK, anchor="end")
        c.rect(x_bar0, yc - 7.5, max(L * val, 2.2), 15.0, fill=col, name=f"bar {lab}")
        c.text(x_bar0 + max(L * val, 2.2) + 4.5, yc + 4.0, "100%" if val == 1.0 else pct(val), FS_TICK)
    # clonal skill, under the third card: K mean and one-sided upper limit against the margin
    xg = xs[2]
    tb = c.text(xg, y_t, "clonal skill")
    badge(c, tb[2] + 12.0, y_t - 4.3, "undecided", r=8.0)
    c.text(tb[2] + 25.0, y_t, "undecided", FS_TICK)
    lo, hi = -0.13, 0.13
    xa0, xa1 = xg + 1.0, x_right - 1.0
    X = lambda val: xa0 + (val - lo) / (hi - lo) * (xa1 - xa0)  # noqa: E731
    assert lo < v["K"]["mean"] < hi and lo < v["K"]["upper"] < hi
    y_pt = y_t + 17.0
    y_ax = y_pt + 10.5
    margin = v["rule_K"][1]
    c.line(X(margin), y_pt - 9.0, X(margin), y_ax, GREY_M, 1.2, dash="3.0 2.0", name="margin")
    c.line(xa0, y_ax, xa1, y_ax, INK, 0.8, name="skill axis")
    c.line(X(0.0), y_ax, X(0.0), y_ax + 3.2, INK, 0.8)
    c.text(X(0.0), y_ax + 13.5, "0", FS_TICK, anchor="middle")
    c.text(xa0, y_ax + 13.5, "gain", FS_TICK)
    c.text(xa1, y_ax + 13.5, "loss", FS_TICK, anchor="end")
    xm, xu = X(v["K"]["mean"]), X(v["K"]["upper"])
    c.line(xm, y_pt, xu, y_pt, GREY_D, 1.8, name="K upper bar")
    c.line(xu, y_pt - 3.8, xu, y_pt + 3.8, GREY_D, 1.8, name="K upper cap")
    s_ = 6.6
    c.rect(xm - s_ / 2, y_pt - s_ / 2, s_, s_, fill=GREY_D, stroke=WHITE, sw=0.6, name="K mean")
    height = H
    check_layout(c, height)
    v["n_keep"] = n_keep
    return c, height, alt_text(v)


# ------------------------------------------------------------------------------------------------------- caption
def alt_text(v: dict) -> str:
    return (
        "Three drawings of the same cell snapshot, above two small gauges. Full: dark early cells at the left, grey "
        "intermediate cells on a "
        "forking trajectory, an rose end population at the top right and a teal end population at the bottom "
        "right; a forked band from the early cells splits evenly toward the two end populations, and a stacked bar "
        "under the early cells is half rose, half teal. Thinned: "
        f"{len_words(10 - v['n_keep'])} of ten rose cells are dashed (removed), the band toward the rose "
        "population narrows and the bar turns mostly teal. Weighted: the kept rose cells are enlarged and marked "
        "x5, and the band and the bar are even again. "
        f"Below: excess shift, a grey bar of 100% for the thinned sample and a black bar of {pct(v['S']['mean'])} "
        f"after weighting, with a check mark; clonal skill, a mean skill loss of {v['K']['mean']:.3f} (a gain) with an "
        f"upper limit of {v['K']['upper']:.3f} crossing the dashed {v['rule_K'][1]:g} margin, with a question mark "
        "and the word undecided."
    )


def len_words(n: int) -> str:
    return dict(enumerate("zero one two three four five six seven eight nine ten".split()))[n]


def write_caption(v: dict) -> None:
    links = {
        "Locked evaluation": "../../../results/protocol/confirmation/analysis.json",
        "protocol_b.py": "../../../code/protocol_b.py",
        "Manuscript": "../../latex/main.tex",
        "Generator": "make_graphical_abstract.py",
    }
    for target in links.values():
        assert (HERE / target).resolve().exists(), target
    L = {k: f"[{k}]({t})" for k, t in links.items()}
    text = f"""# Figure 1 graphical abstract

**{TITLE}.** Top, the same snapshot three times. Full: scored early cells (dark), intermediate cells (grey) and two end populations (rose, teal) on a neighbour graph. Thinned: a fraction *f* = {v['f']:g} of the rose population is kept at random and the rest removed (dashed). Weighted: each kept rose cell carries the weight 1/*f* = {v['m']} in the components, the neighbour lists and the walk. The forked band from the early cells, and the stacked bar under them, illustrate their fate probabilities: thinning pushes them away from the thinned population; weighting restores them. Below, the locked evaluation ({len_words(v['n_datasets'])} datasets): weighting left {pct(v['S']['mean'])} of the excess squared shift that thinning adds beyond a uniform subsample of the same size (rule S held, check mark); the mean clonal skill loss was {v['K']['mean']:.3f}, a gain, but its one-sided 95% upper limit, {v['K']['upper']:.3f}, exceeded the {v['rule_K'][1]:g} margin (dashed), so clonal noninferiority was undecided (question mark).

## Alt text

{alt_text(v)}

## Figure sources

- {L['Locked evaluation']}: `across_design_A.S.mean` and `.holds` (excess shift); `across_design_A.K.mean`, `.upper` and `.holds` (clonal skill); `across_design_A.datasets`.
- {L['protocol_b.py']}: `F` (kept fraction) and `RULE_K` (margin), read without running the file after its SHA-256 matched `fixed.code_sha256` of the locked evaluation.
- The cell drawings and the band widths are illustrative. {L['Manuscript']} gives the methods and the full results.
- {L['Generator']} writes this caption, the SVG, PDF and 300-dpi PNG.
"""
    CAPTION.write_text(text, encoding="utf-8")


def audit_text(c: Canvas) -> dict:
    strings = [a["text"] for a in c.audit]
    words = count_words(strings)
    assert words <= WORD_BUDGET, f"{words} words (budget {WORD_BUDGET})"
    assert min(a["size"] for a in c.audit) >= FS_MIN
    assert all(a["color"] in TEXT_COLOURS for a in c.audit) and not any(a["bold"] for a in c.audit)
    titles = [a for a in c.audit if a["role"] == "title"]
    assert len(titles) == 1 and count_words([titles[0]["text"]]) <= 12
    return dict(strings=strings, words=words, min_size=min(a["size"] for a in c.audit))


# ------------------------------------------------------------------------------------------------------- main
def main() -> None:
    v = load_values()
    c, height, desc = build(v)
    report = audit_text(c)
    svg_text = c.svg(height, TITLE, desc)
    svg_path, pdf_path, png_path = (HERE / f"{STEM}.{ext}" for ext in ("svg", "pdf", "png"))
    svg_path.write_text(svg_text, encoding="utf-8")
    subprocess.run(["inkscape", str(svg_path), "--export-type=pdf", f"--export-filename={pdf_path}"], check=True)
    subprocess.run(["inkscape", str(svg_path), "--export-type=png", "--export-dpi=300", "--export-background=#ffffff",
                    "--export-background-opacity=1", f"--export-filename={png_path}"], check=True)
    write_caption(v)
    print(f"{STEM}: {W / 72:.2f} x {height / 72:.2f} in ({W:g} x {height:g} pt); {report['words']} words "
          f"(budget {WORD_BUDGET}); smallest type {report['min_size']:g} pt")
    for label, value, file, path in v["prov"]:
        print(f"  {label}: {value}  <- {file} {path}")


if __name__ == "__main__":
    main()
