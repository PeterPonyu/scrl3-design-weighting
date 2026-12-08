#!/usr/bin/env python3
"""Figure 1 of the scRL3 paper: a pictorial schematic of design-weighted graph absorption.

Drawn at printed size, 6.929 in wide (the A4 text width with 17 mm margins), one SVG unit per point, so every type
size is a printed size; the height is cropped to the content (4 pt outer margin, 10 pt gutters between panels). The
pictures carry the explanation; the text is a few short tags. Arial throughout: tags 9 pt, ticks 8.5 pt, panel titles
10 pt in normal weight, panel letters 12 pt bold (the only bold text), nothing below 8 pt; math symbols in Liberation
Sans Italic, as in Figures 2-6; all text black. Definitions and formulas are in the caption.

  a  Controlled thinning: the full snapshot; the thinned sample (E1 kept at f); the design-weighted sample (kept E1
     cells carry weight 1/f); the uniform twin (the same number of cells removed at random). Under the scored cells,
     a short stacked bar shows their predicted fate shares (E1 rose, E2 teal): even, pushed toward E2 by thinning,
     restored by weighting, nearly unchanged in the twin (illustrative).
  b  Where weights enter: the principal components (a weighted cell enters as copies), the neighbour lists (cut at
     the first neighbour where the summed weight reaches k - 1, that neighbour kept whole) and the walk
     (W_ij = A_ij m_j); bars give the residual shift e_S with each part weighted alone and with all three (exact
     neighbour search, analyses E9 and E1).
  c  Verdict: shift and noise over repeated draws (pictogram), and the rules S, P and K as gauges with the mean and
     one-sided 95% upper limit for the locked approximate search (dark grey squares) and exact search (black
     circles); dashed lines are the rule limits; badges give the verdicts.

Every plotted value is read from the records (results/protocol/confirmation/analysis.json, results/prep/analysis.json)
and the locked code (code/protocol_b.py, code/test_b.py, read without running them after their SHA-256 matched the
confirmation record) and listed in Fig1.provenance.tsv. The cell drawings and the dot strips are illustrative.

Outputs (next to this script): Fig1.svg, Fig1.pdf, Fig1.png (300 dpi), the companion aliases
Fig1_schematic_overview.svg/.pdf/.html, and Fig1.provenance.tsv.

Run (cwd = this folder):
    ../external-envs/env/matrix/bin/python -I make_schematic_overview.py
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # scrl3-design/

CONF = "results/protocol/confirmation/analysis.json"
PREP = "results/prep/analysis.json"
CODE_RULES = "code/protocol_b.py"
CODE_LISTS = "code/test_b.py"

# ------------------------------------------------------------------------------------------------ style
W = 498.9  # 6.929 in: A4 text width with 17 mm margins, in pt (1 SVG unit = 1 pt)
H_MAX = 324.0  # 4.50 in
FS_TAG, FS_TICK, FS_TITLE, FS_LETTER, FS_MIN = 9.5, 9.0, 10.5, 12.0, 8.5
MARGIN, GUTTER = 4.0, 10.0  # outer margin; space between panels
X0, X1 = MARGIN, W - MARGIN
WORD_BUDGET = 75

INK, INK2, WHITE = "#000000", "#4d4d4d", "#ffffff"
GREY_D, GREY_M, GREY_L, HAIR = "#4d4d4d", "#8c8c8c", "#c2c2c2", "#e7e7e7"
TEAL, ROSE, FOREST, OCHRE, BRICK = "#00939a", "#cf5c7c", "#2e7d4f", "#c18a12", "#c0492f"  # scRL 3 teal-led theme
TEXT_COLOURS = {INK, INK2}


def mix(hex_colour: str, other: str, k: float) -> str:
    """Mix a colour toward another by fraction k (k = 0 keeps the colour)."""
    a = [int(hex_colour[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(other[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * k):02x}" for x, y in zip(a, b))


def dark(c: str) -> str:
    """One shade darker: the cell outline."""
    return mix(c, "#000000", 0.28)


FRAME = mix(HAIR, WHITE, 0.45)  # lightly tinted snapshot frame
BAND = mix(HAIR, GREY_L, 0.25)  # trajectory band
EDGE = GREY_L  # neighbour graph
ROSE_TINT = mix(ROSE, WHITE, 0.72)

# Cell kinds: fill and outline (outline one shade darker)
CELL = {
    "early": (GREY_D, dark(GREY_D)),
    "mid": (GREY_L, GREY_M),
    "E1": (ROSE, dark(ROSE)),
    "E2": (TEAL, dark(TEAL)),
}
R_CELL = {"early": 2.6, "mid": 2.2, "E1": 2.6, "E2": 2.6}
R_WEIGHTED, RING_GAP = 3.4, 0.95  # a kept, weighted E1 cell is drawn larger, with a dark ring


# ------------------------------------------------------------------------------------------------ fonts
def _font_file(pattern: str, expect: str) -> str:
    path = subprocess.run(["fc-match", "-f", "%{file}", pattern], check=True, capture_output=True, text=True).stdout
    assert expect in Path(path).name, f"{pattern} resolved to {path}"
    return path


FONTS = {
    "regular": ImageFont.truetype(_font_file("Arial:style=Regular", "Arial"), 100),
    "bold": ImageFont.truetype(_font_file("Arial:style=Bold", "Arial"), 100),
    "italic": ImageFont.truetype(_font_file("Liberation Sans:style=Italic", "LiberationSans"), 100),
}
MATH_FAMILY = "Liberation Sans"


def _runs(s: str, level: int = 0, italic: bool = False) -> list[tuple[str, bool, int]]:
    """Mini-markup: *x* sets x in italics (math symbols), _{x} sets a subscript."""
    out: list[tuple[str, bool, int]] = []
    buf, i = "", 0
    while i < len(s):
        ch = s[i]
        if ch == "*":
            j = s.index("*", i + 1)
            if buf:
                out.append((buf, italic, level))
                buf = ""
            out.extend(_runs(s[i + 1:j], level, True))
            i = j + 1
        elif ch == "_" and s[i + 1:i + 2] == "{":
            j = s.index("}", i + 2)
            if buf:
                out.append((buf, italic, level))
                buf = ""
            out.extend(_runs(s[i + 2:j], -1, italic))
            i = j + 1
        else:
            buf += ch
            i += 1
    if buf:
        out.append((buf, italic, level))
    return out


def sub_size(size: float) -> float:
    return max(FS_MIN, round(0.89 * size, 2))


def plain(s: str) -> str:
    """The visible string of a marked-up tag."""
    return "".join(t for t, _, _ in _runs(s))


def measure(s: str, size: float, bold: bool = False) -> tuple[float, float, float]:
    """Advance width, ink top (negative, above the baseline) and ink bottom of a tag, in pt."""
    x, top, bottom = 0.0, 0.0, 0.0
    for text_, it, lv in _runs(s):
        sz = sub_size(size) if lv else size
        dy = 0.22 * size if lv < 0 else 0.0
        font = FONTS["italic" if it else ("bold" if bold else "regular")]
        l, t, r, b = font.getbbox(text_, anchor="ls")
        top = min(top, t * sz / 100 + dy)
        bottom = max(bottom, b * sz / 100 + dy)
        x += font.getlength(text_) * sz / 100
    return x, top, bottom


# ------------------------------------------------------------------------------------------------ canvas
class Canvas:
    """SVG elements, with the ink box of every text and of the marks no text may touch."""

    def __init__(self, width: float) -> None:
        self.width = width
        self.parts: list[str] = []
        self.texts: list[tuple[float, float, float, float, str]] = []
        self.marks: list[tuple[float, float, float, float, str]] = []
        self.audit: list[dict] = []
        self._open = False

    def add(self, element: str) -> None:
        self.parts.append(element)

    def group(self, label: str) -> None:
        """Start a named group (one per panel), closing the previous one."""
        self.close()
        slug = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")
        self.parts.append(f'<g id="fig1-{slug}">')
        self._open = True

    def close(self) -> None:
        if self._open:
            self.parts.append("</g>")
            self._open = False

    def mark(self, x0: float, y0: float, x1: float, y1: float, name: str) -> None:
        self.marks.append((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1), name))

    # ---------------------------------------------------------------- text
    def text(self, x: float, y: float, s: str, size: float = FS_TAG, anchor: str = "start", bold: bool = False,
             color: str = INK, role: str = "tag") -> tuple[float, float, float, float]:
        assert color in TEXT_COLOURS, color
        runs = _runs(s)
        w, top, bottom = measure(s, size, bold)
        x0 = {"start": x, "middle": x - w / 2, "end": x - w}[anchor]
        box = (x0, y + top, x0 + w, y + bottom)
        self.texts.append((*box, plain(s)))
        sizes = [sub_size(size) if lv else size for _, _, lv in runs]
        self.audit.append(dict(text=plain(s), size=min(sizes), color=color, bold=bold, role=role))
        shift, parts = 0.0, []
        for text_, it, lv in runs:
            target = 0.22 * size if lv < 0 else 0.0
            attrs = []
            if target != shift:
                attrs.append(f'dy="{target - shift:.2f}"')
                shift = target
            if lv:
                attrs.append(f'font-size="{sub_size(size):g}"')
            if it:
                attrs.append(f'font-family="{MATH_FAMILY}" font-style="italic"')
            esc = html.escape(text_, quote=False)
            parts.append(f"<tspan {' '.join(attrs)}>{esc}</tspan>" if attrs else esc)
        a = f' text-anchor="{anchor}"' if anchor != "start" else ""
        b = ' font-weight="bold"' if bold else ""
        self.add(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size:g}"{b}{a} fill="{color}">{"".join(parts)}</text>')
        return box

    # ---------------------------------------------------------------- shapes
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

    def arrow(self, x1, y1, x2, y2, color=INK, sw=0.8, head: float | None = None, name=None) -> None:
        """Straight arrow with a filled head ending exactly at (x2, y2); the head grows with the line width."""
        L = math.hypot(x2 - x1, y2 - y1)
        ux, uy = (x2 - x1) / L, (y2 - y1) / L
        hl = head if head is not None else max(3.6, 1.5 * sw + 2.6)
        assert L >= 1.9 * hl, f"arrow {name!r} of {L:.1f} pt too short for a {hl:.1f}-pt head"
        hw = max(1.7, 0.95 * sw + 1.25)
        bx, by = x2 - ux * hl, y2 - uy * hl
        self.line(x1, y1, bx + ux * 0.3, by + uy * 0.3, color, sw)
        self.polygon([(x2, y2), (bx - uy * hw, by + ux * hw), (bx + uy * hw, by - ux * hw)], color)
        if name:
            pad = max(hw, sw / 2)
            self.mark(min(x1, x2) - pad, min(y1, y2) - pad, max(x1, x2) + pad, max(y1, y2) + pad, name)

    # ---------------------------------------------------------------- output
    def svg(self, height: float, title: str, desc: str) -> str:
        self.close()
        body = "\n".join(self.parts)
        return (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" xml:space="preserve" viewBox="0 0 {self.width:g} {height:g}" '
            f'width="{self.width / 72:.4f}in" height="{height / 72:.4f}in" font-family="Arial" role="img" '
            f'aria-labelledby="fig1-title fig1-desc">\n'
            f'<title id="fig1-title">{html.escape(title)}</title>\n'
            f'<desc id="fig1-desc">{html.escape(desc)}</desc>\n'
            f'<rect x="0" y="0" width="{self.width:g}" height="{height:g}" fill="{WHITE}"/>\n'
            f"{body}\n</svg>\n"
        )


def check_layout(c: Canvas, height: float, gap: float = 0.8) -> None:
    """No text outside the canvas; no two texts, and no text and registered mark, closer than `gap` pt."""

    def near(a, b, g) -> bool:
        return min(a[2], b[2]) - max(a[0], b[0]) > -g and min(a[3], b[3]) - max(a[1], b[1]) > -g

    for t in c.texts:
        assert t[0] >= 0.0 and t[2] <= c.width and t[1] >= 0.0 and t[3] <= height, f"clipped: {t[4]!r} {t[:4]}"
    def inside(a, m, g) -> bool:
        return m[0] + g <= a[0] and a[2] <= m[2] - g and m[1] + g <= a[1] and a[3] <= m[3] - g

    for i, a in enumerate(c.texts):
        for b in c.texts[i + 1:]:
            assert not near(a, b, gap), f"texts touch: {a[4]!r} {a[:4]} and {b[4]!r} {b[:4]}"
        for m in c.marks:
            if m[4].startswith("container:") and inside(a, m, gap):
                continue
            assert not near(a, m, gap), f"text {a[4]!r} {a[:4]} touches {m[4]} {m[:4]}"


def count_words(strings: list[str]) -> int:
    return sum(1 for s in strings for tok in s.split() if re.search(r"[0-9A-Za-z]", tok))


# ------------------------------------------------------------------------------------------------ records
PROV: list[tuple[str, object, str, str]] = []


def _key(k) -> str:
    return k if re.fullmatch(r"[A-Za-z0-9_\-]+", k) else f'"{k}"'


class Source:
    def __init__(self, rel: str) -> None:
        self.rel = rel
        self.doc = json.loads((ROOT / rel).read_text())

    def get(self, label: str, *keys):
        o = self.doc
        for k in keys:
            o = o[k]
        PROV.append((label, o, self.rel, ".".join(_key(k) for k in keys)))
        return o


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


def _default_arg(rel: str, func: str, arg: str, sha256: str):
    data = (ROOT / rel).read_bytes()
    assert hashlib.sha256(data).hexdigest() == sha256, f"{rel} differs from the locked file"
    for node in ast.parse(data.decode()).body:
        if isinstance(node, ast.FunctionDef) and node.name == func:
            names = [a.arg for a in node.args.args]
            defaults = dict(zip(names[len(names) - len(node.args.defaults):], node.args.defaults))
            return ast.literal_eval(defaults[arg])
    raise KeyError(func)


def load_values() -> dict:
    conf, prep = Source(CONF), Source(PREP)
    sha = conf.doc["fixed"]["code_sha256"]
    lit = _locked_literals(CODE_RULES, ("F", "RULE_S", "RULE_P_UPPER", "RULE_K"), sha[CODE_RULES])
    k_nn = _default_arg(CODE_LISTS, "weighted_lists", "k", sha[CODE_LISTS])
    v: dict = {"f": lit["F"], "rule_S": tuple(lit["RULE_S"]), "rule_P": lit["RULE_P_UPPER"],
               "rule_K": tuple(lit["RULE_K"]), "cut": k_nn - 1}
    weight = 1 / v["f"]
    assert math.isclose(weight, round(weight)) and weight > 1
    v["m"] = round(weight)
    PROV.append(("a: kept fraction f (tag f = 0.2)", v["f"], CODE_RULES, "F (SHA-256 = fixed.code_sha256)"))
    PROV.append(("a, b: nominal weight 1/f (badge x5, five copies, five-unit tiles, walk arrow 5x wider)", v["m"],
                 CODE_RULES, "1 / F"))
    PROV.append(("b: neighbour-list cut k - 1 (tag 14)", v["cut"], CODE_LISTS,
                 "weighted_lists(k=15) default, minus 1 (SHA-256 = fixed.code_sha256)"))
    for i, lim in enumerate(v["rule_S"]):
        PROV.append((f"b, c: rule S limit ({'mean' if i == 0 else 'upper limit'}), dashed line", lim, CODE_RULES,
                     f"RULE_S[{i}]"))
    PROV.append(("c: rule P limit (upper limit), dashed line", v["rule_P"], CODE_RULES, "RULE_P_UPPER"))
    for i, lim in enumerate(v["rule_K"]):
        PROV.append((f"c: rule K limit ({'mean' if i == 0 else 'upper limit'}), dashed line", lim, CODE_RULES,
                     f"RULE_K[{i}]"))

    # b: residual shift e_S with each part weighted alone (E9) and with all three (E1), exact neighbour search
    parts = [("components", "E9_pca|GA"), ("lists", "E9_lists|GA"), ("walk", "E9_walk|GA"), ("all three", "E1|GA")]
    v["bars"] = [(name, prep.get(f"b: e_S, {name} weighted (bar; exact search, {key.split('|')[0]})",
                                 "analyses", key, "across", "S", "mean")) for name, key in parts]

    # c: rules S, P and K, mean and one-sided 95% upper limit, locked approximate and exact search
    v["gauges"] = {}
    for rk, key in (("S", "e_S"), ("P", "q"), ("K", "K")):
        g = {}
        for search, src, root in (("locked", conf, ("across_design_A",)), ("exact", prep, ("analyses", "E1|GA", "across"))):
            mean_ = src.get(f"c: {key}, {search} search, mean ({'square' if search == 'locked' else 'circle'})",
                            *root, rk, "mean")
            upper = src.get(f"c: {key}, {search} search, one-sided 95% upper limit (bar end)", *root, rk, "upper")
            holds = src.get(f"c: rule {rk}, {search} search, holds (badge)", *root, rk, "holds")
            g[search] = dict(mean=mean_, upper=upper, holds=holds)
        v["gauges"][rk] = g
    # The badges: S and P held, K undecided (mean within its limit, upper limit not below the margin)
    for rk in ("S", "P"):
        assert all(v["gauges"][rk][s]["holds"] is True for s in ("locked", "exact")), rk
    for s in ("locked", "exact"):
        k = v["gauges"]["K"][s]
        assert k["holds"] is False and k["mean"] <= v["rule_K"][0] and k["upper"] >= v["rule_K"][1]
    v["verdict"] = {"S": "held", "P": "held", "K": "undecided"}
    return v


# ------------------------------------------------------------------------------------------------ panel a: snapshots
FGAP = 13.0  # between snapshot frames (the arrows sit in the gaps)
FW, FH = (X1 - X0 - 3 * FGAP) / 4, 82.0  # snapshot frame
Y_STEM = 43.0  # frame-local height of the trajectory stem (and of the arrows between frames)


def snapshot_cells() -> tuple[np.ndarray, list[str]]:
    """Frame-local cell centres (pt) of a branching snapshot: scored early cells at the left, intermediate cells on
    a forking trajectory, end population E1 at the upper right and E2 at the lower right."""
    rng = np.random.default_rng(11)
    pts: list[tuple[float, float]] = []
    kinds: list[str] = []

    def hexblob(cx: float, cy: float, rows: list[int], kind: str, s: float) -> None:
        dy = s * math.sqrt(3) / 2
        for r, n in enumerate(rows):
            y = cy + (r - (len(rows) - 1) / 2) * dy
            for j in range(n):
                x = cx + (j - (n - 1) / 2) * s
                pts.append((x + rng.uniform(-0.35, 0.35), y + rng.uniform(-0.35, 0.35)))
                kinds.append(kind)

    hexblob(18.0, Y_STEM, [2, 3, 2], "early", 6.8)
    stem = ((31.5, -1.4), (38.5, 1.6), (45.5, -1.4), (52.5, 1.4))
    upper = ((59.5, -4.5), (66.0, -9.5), (72.5, -14.0))
    lower = ((59.5, 5.0), (66.0, 10.0), (72.5, 14.5))
    for x, dy in (*stem, *upper, *lower):
        pts.append((x, Y_STEM + dy))
        kinds.append("mid")
    hexblob(93.5, 20.0, [3, 4, 3], "E1", 7.9)
    hexblob(93.5, 66.0, [3, 4, 3], "E2", 7.9)
    return np.array(pts), kinds


def knn_edges(P: np.ndarray, idx: np.ndarray, k: int = 3, reach: float = 14.0) -> set[tuple[int, int]]:
    """Edges of the k-nearest-neighbour graph among the cells idx, joined either way (edges longer than `reach`
    are left out of the drawing so that the two end populations stay visually apart)."""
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


def draw_cell(c: Canvas, x: float, y: float, kind: str, weighted: bool = False, name: str | None = None) -> None:
    fill, stroke = CELL[kind]
    if weighted:
        c.circle(x, y, R_WEIGHTED + RING_GAP, "none", INK, 0.85, name=name)
        c.circle(x, y, R_WEIGHTED, fill, stroke, 0.6)
    else:
        c.circle(x, y, R_CELL[kind], fill, stroke, 0.55, name=name)


def draw_removed(c: Canvas, x: float, y: float, r: float = R_CELL["E1"], name: str | None = None) -> None:
    c.circle(x, y, r, WHITE, GREY_M, 0.65, dash="1.2 0.8", name=name)


def prediction_bar(c: Canvas, x: float, y: float, w: float, h: float, share_e1: float) -> None:
    """The scored cells' predicted fate shares as a short stacked bar: E1 (rose) and E2 (teal)."""
    c.rect(x, y, w * share_e1, h, fill=ROSE)
    c.rect(x + w * share_e1, y, w * (1.0 - share_e1), h, fill=TEAL)
    c.rect(x, y, w, h, stroke=GREY_D, sw=0.55, rx=0.8, name="prediction bar")


def snapshot(c: Canvas, x0: float, y0: float, P: np.ndarray, kinds: list[str], keep: np.ndarray, share_e1: float,
             weighted: bool = False, dashed_frame: bool = False) -> None:
    c.rect(x0, y0, FW, FH, fill=FRAME, rx=6.0, stroke=GREY_M if dashed_frame else "none",
           sw=0.65 if dashed_frame else 0.0, dash="2.6 1.7" if dashed_frame else None)
    X = lambda u: x0 + u  # noqa: E731
    Y = lambda v: y0 + v  # noqa: E731
    # trajectory band: time runs left to right, forking toward E1 and E2
    c.path(f"M {X(16):.2f} {Y(Y_STEM):.2f} L {X(54):.2f} {Y(Y_STEM):.2f} "
           f"C {X(65):.2f} {Y(Y_STEM):.2f} {X(73):.2f} {Y(24):.2f} {X(89):.2f} {Y(21):.2f} "
           f"M {X(54):.2f} {Y(Y_STEM):.2f} C {X(65):.2f} {Y(Y_STEM):.2f} {X(73):.2f} {Y(62):.2f} {X(89):.2f} "
           f"{Y(65):.2f}", stroke=BAND, sw=10.0, extra=' stroke-linecap="round" stroke-linejoin="round"')
    idx = np.flatnonzero(keep)
    for i, j in sorted(knn_edges(P, idx)):
        c.line(X(P[i, 0]), Y(P[i, 1]), X(P[j, 0]), Y(P[j, 1]), EDGE, 0.55)
    for i in np.flatnonzero(~keep):
        draw_removed(c, X(P[i, 0]), Y(P[i, 1]), name="removed cell")
    for kind in ("mid", "E2", "early", "E1"):
        for i in idx:
            if kinds[i] == kind:
                draw_cell(c, X(P[i, 0]), Y(P[i, 1]), kind, weighted=weighted and kind == "E1", name=f"{kind} cell")
    # the scored cells' predicted fate shares, under them (illustrative)
    prediction_bar(c, X(4.5), Y(Y_STEM + 14.0), 27.0, 6.5, share_e1)


def title_line(c: Canvas, top: float, letter: str, title: str) -> float:
    """Panel letter and title with their ink top at `top`; returns the baseline."""
    y = top + 8.7
    c.text(X0, y, letter, FS_LETTER, bold=True, role="letter")
    c.text(X0 + 12.5, y, title, FS_TITLE, role="title")
    return y


def panel_a(c: Canvas, v: dict, top: float) -> float:
    c.group("panel a")
    y_title = title_line(c, top, "a", "Thinning")
    P, kinds = snapshot_cells()
    K = np.array(kinds)
    e1 = np.flatnonzero(K == "E1")
    n_keep = round(v["f"] * len(e1))
    assert 0 < n_keep < len(e1)
    kept_e1 = [int(e1[3]), int(e1[8])][:n_keep]  # one cell near the inflow, one far from it
    keep_full = np.ones(len(K), bool)
    keep_thin = keep_full.copy()
    keep_thin[e1] = False
    keep_thin[kept_e1] = True
    n_removed = int((~keep_thin).sum())
    # Uniform twin: the same number of cells removed at random from all unscored cells
    rng = np.random.default_rng(1)
    pool = np.flatnonzero(K != "early")
    drop = rng.choice(pool, n_removed, replace=False)
    keep_twin = keep_full.copy()
    keep_twin[drop] = False
    assert all((K[drop] == kind).sum() >= 2 for kind in ("mid", "E1", "E2")), "twin removals not spread"

    y0 = y_title + 3.6
    xs = [X0 + k * (FW + FGAP) for k in range(4)]
    shares = (0.50, 0.15, 0.49, 0.47)  # illustrative predicted share of E1 at the scored cells
    snapshot(c, xs[0], y0, P, kinds, keep_full, shares[0])
    snapshot(c, xs[1], y0, P, kinds, keep_thin, shares[1])
    snapshot(c, xs[2], y0, P, kinds, keep_thin, shares[2], weighted=True)
    snapshot(c, xs[3], y0, P, kinds, keep_twin, shares[3], dashed_frame=True)
    for x, tag in zip(xs, ("full", "thinned", "weighted", "uniform twin")):
        c.text(x + 5.5, y0 + 12.0, tag)
    # beside their objects: the end populations and the scored cells (full), the kept fraction (thinned)
    x_tag = 77.5  # frame-local right edge of the tags left of E1 and E2
    c.text(xs[0] + x_tag, y0 + 17.0, "*E*_{1}", anchor="end")
    c.text(xs[0] + x_tag, y0 + 74.5, "*E*_{2}", anchor="end")
    c.text(xs[0] + 4.5, y0 + 29.0, "scored")
    c.text(xs[1] + x_tag, y0 + 17.0, "*f* = 0.2" if math.isclose(v["f"], 0.2) else f"*f* = {v['f']:g}", anchor="end")
    # the weight badge, beside the kept, weighted cells
    bw, bh = 17.5, 11.0
    ring = R_WEIGHTED + RING_GAP + 0.45
    bx = xs[2] + P[kept_e1, 0].min() - ring - 2.6 - bw
    by = y0 + 16.0 - bh / 2
    c.mark(bx, by, bx + bw, by + bh, "container: weight tag")
    c.text(bx + bw / 2, by + 8.0, f"×{v['m']}", FS_TICK, anchor="middle")
    ya = y0 + Y_STEM
    for k in range(2):
        c.arrow(xs[k] + FW + 2.4, ya, xs[k + 1] - 2.4, ya, INK, 0.85, head=4.0, name="panel a arrow")
    return y0 + FH


# ------------------------------------------------------------------------------------------------ panel b
def scissors(c: Canvas, x: float, y: float) -> None:
    """Scissors with the blades pointing down onto a cut at (x, y)."""
    c.circle(x - 3.6, y - 12.2, 1.7, WHITE, INK, 0.7)
    c.circle(x + 3.6, y - 12.2, 1.7, WHITE, INK, 0.7)
    c.line(x - 2.7, y - 10.6, x + 1.3, y - 1.0, INK, 0.8, cap="round")
    c.line(x + 2.7, y - 10.6, x - 1.3, y - 1.0, INK, 0.8, cap="round")
    c.mark(x - 5.6, y - 14.3, x + 5.6, y - 0.5, "scissors")


def panel_b(c: Canvas, v: dict, top: float) -> float:
    c.group("panel b")
    y_title = title_line(c, top, "b", "Weighted parts")
    m = v["m"]
    ym = y_title + 27.0  # the drawings' mid-line
    y_tag = y_title + 56.5

    # ---- (i) components: one weighted cell enters as m copies, which feed the principal axes
    xc = X0 + 5.2
    draw_cell(c, xc, ym, "E1", weighted=True, name="weighted cell")
    c.arrow(xc + 7.5, ym, xc + 19.5, ym, INK, 0.8, head=4.0, name="components arrow 1")
    sx0, step = xc + 26.5, 1.6  # the m copies, stacked like coins
    for k in range(m):
        c.circle(sx0 + step * k, ym + step * ((m - 1) / 2 - k), R_CELL["E1"], *CELL["E1"], 0.55, name="copy")
    x_after = sx0 + step * (m - 1) + R_CELL["E1"]
    c.arrow(x_after + 3.5, ym, x_after + 15.0, ym, INK, 0.8, head=4.0, name="components arrow 2")
    ox, oy = x_after + 41.0, ym  # the principal-component plot: a cloud of cells and its two axes
    ang = math.radians(-25.0)
    ca, sa = math.cos(ang), math.sin(ang)

    def at(u_: float, w_: float) -> tuple[float, float]:
        """Point u_ along the long axis and w_ across it (positive w_ below the axis)."""
        return ox + u_ * ca - w_ * sa, oy + u_ * sa + w_ * ca

    c.add(f'<ellipse cx="{ox:.2f}" cy="{oy:.2f}" rx="25" ry="13" transform="rotate({math.degrees(ang):.1f} '
          f'{ox:.2f} {oy:.2f})" fill="{FRAME}" stroke="none"/>')
    for u_, w_ in ((-17.0, 3.5), (-11.5, -4.5), (-5.5, 5.5), (0.5, -5.5), (6.5, 5.0), (12.5, -4.0), (18.0, 3.5)):
        c.circle(*at(u_, w_), R_CELL["mid"], *CELL["mid"], 0.55, name="component cell")
    c.arrow(*at(-22.5, 0.0), *at(24.0, 0.0), INK2, 0.85, head=4.0, name="PC1")
    c.arrow(*at(0.0, 8.5), *at(0.0, -11.0), INK2, 0.85, head=4.0, name="PC2")
    c.mark(ox - 25.0, oy - 17.0, ox + 25.0, oy + 17.0, "component plot")
    c.text((X0 + ox + 25.0) / 2, y_tag, "components", anchor="middle")

    # ---- (ii) lists: neighbours nearest first; tile width = weight; cut where the summed weight reaches k - 1
    weights = [1, m, 1, 1, 1, 1, m]  # the listed neighbours, nearest first
    cum = np.cumsum(weights)
    assert cum[-1] >= v["cut"] > cum[-2], "the last listed neighbour must be the one that reaches k - 1"
    trailing = 2  # later neighbours, cut off
    u = 5.6  # pt per unit weight
    xi = 120.0
    c.circle(xi, ym, 2.9, GREY_L, INK, 0.75, name="cell i (lists)")
    t0 = xi + 7.0
    th = 10.5
    ty = ym - th / 2
    edges = np.concatenate([[0], cum, cum[-1] + np.arange(1, trailing + 1)])
    for j in range(len(weights) + trailing):
        a, b = t0 + u * edges[j] + 0.5, t0 + u * edges[j + 1] - 0.5
        if j >= len(weights):
            c.rect(a, ty, b - a, th, fill=WHITE, stroke=GREY_M, sw=0.65, rx=1.3, dash="1.2 0.8", name="cut tile")
        elif weights[j] == 1:
            c.rect(a, ty, b - a, th, fill=GREY_L, stroke=GREY_M, sw=0.55, rx=1.3, name="tile")
        else:
            c.rect(a, ty, b - a, th, fill=ROSE, stroke=dark(ROSE), sw=0.55, rx=1.3, name="weighted tile")
            for q in range(1, weights[j]):  # one unit per unit of weight
                xq = t0 + u * (edges[j] + q)
                c.line(xq, ty + 1.8, xq, ty + th - 1.8, ROSE_TINT, 0.65)
    # the running total: a ruler under the tiles, with the threshold k - 1 marked
    yr = ty + th + 3.4
    c.line(t0, yr, t0 + u * edges[-1], yr, GREY_M, 0.6, name="ruler")
    xk = t0 + u * v["cut"]
    c.line(xk, yr - 2.0, xk, yr + 2.0, INK, 0.8, name="threshold tick")
    c.text(xk, yr + 10.2, f"{v['cut']}", FS_TICK, anchor="middle")
    xcut = t0 + u * cum[-1]
    c.line(xcut, ty - 3.2, xcut, ty + th + 1.6, INK, 1.2, name="cut line")
    scissors(c, xcut, ty - 3.7)
    c.text((xi + t0 + u * edges[-1]) / 2, y_tag, "lists", anchor="middle")

    # ---- (iii) walk: from cell i to each neighbour in proportion to its weight
    xi2, xn = 240.0, 295.0
    ys = [ym - 17.0, ym, ym + 17.0]
    wid = 0.8
    for y, kind, wt in zip(ys, ("mid", "mid", "E1"), (1, 1, m)):
        r_end = R_WEIGHTED + RING_GAP + 1.0 if wt > 1 else R_CELL["mid"] + 1.0
        dx, dy = xn - xi2, y - ym
        L = math.hypot(dx, dy)
        c.arrow(xi2 + 4.4 * dx / L, ym + 4.4 * dy / L, xn - r_end * dx / L, y - r_end * dy / L, INK2, wid * wt,
                name="walk arrow")
        draw_cell(c, xn, y, kind, weighted=wt > 1, name="walk neighbour")
    c.circle(xi2, ym, 2.9, GREY_L, INK, 0.75, name="cell i (walk)")
    c.text((xi2 + xn) / 2, y_tag, "walk", anchor="middle")

    # ---- residual shift e_S, each part weighted alone and all three (exact search); its label on the title line
    x0, x1 = 364.0, X1 - 2.0
    x_lab = x0 - 3.0
    lo, hi = 0.0, 2.0
    sx_ = lambda val: x0 + (val - lo) / (hi - lo) * (x1 - x0)  # noqa: E731
    bars = v["bars"]
    assert max(b for _, b in bars) < hi
    row, bh = 11.5, 7.5
    yb0 = y_title + 4.5
    y_axis = yb0 + row * len(bars) + 1.0
    c.text(x0, y_title, "residual shift *e*_{*S*}")
    c.line(sx_(1.0), yb0, sx_(1.0), y_axis, HAIR, 0.65)  # weighting that removes nothing: e_S = 1
    for i, (name, val) in enumerate(bars):
        yc = yb0 + row * i + row / 2
        col = INK if name == "all three" else GREY_M
        c.rect(x0, yc - bh / 2, sx_(val) - x0, bh, fill=col, name=f"bar {name}")
        c.text(x_lab, yc + 3.1, name, anchor="end")
    lim = v["rule_S"][0]
    c.line(sx_(lim), yb0, sx_(lim), y_axis, GREY_M, 0.85, dash="2.4 1.7", name="rule S limit (bars)")
    c.line(x0, y_axis, x1, y_axis, INK, 0.65, name="bar axis")
    for t in (0, 1, 2):
        c.line(sx_(t), y_axis, sx_(t), y_axis + 2.4, INK, 0.65)
        c.text(sx_(t), y_axis + 10.6, f"{t}", FS_TICK, anchor="middle")
    return max(y_tag + 2.2, y_axis + 10.6)


# ------------------------------------------------------------------------------------------------ panel c
def badge(c: Canvas, x: float, y: float, kind: str, r: float = 6.4) -> None:
    """Status badge: the glyph carries the meaning (check, question mark), the colour repeats it."""
    col = {"held": FOREST, "undecided": OCHRE, "failed": BRICK}[kind]
    c.circle(x, y, r, col, dark(col), 0.65, name=f"badge {kind}")
    k = r / 5.6
    if kind == "held":
        c.path(f"M {x - 2.6 * k:.2f} {y + 0.1 * k:.2f} L {x - 0.7 * k:.2f} {y + 2.2 * k:.2f} "
               f"L {x + 2.8 * k:.2f} {y - 2.3 * k:.2f}", stroke=INK, sw=1.25,
               extra=' stroke-linecap="round" stroke-linejoin="round"')
    elif kind == "undecided":
        c.path(f"M {x - 1.9 * k:.2f} {y - 1.6 * k:.2f} C {x - 1.9 * k:.2f} {y - 4.1 * k:.2f} {x + 2.1 * k:.2f} "
               f"{y - 4.1 * k:.2f} {x + 2.0 * k:.2f} {y - 1.7 * k:.2f} C {x + 1.9 * k:.2f} {y - 0.2 * k:.2f} "
               f"{x:.2f} {y - 0.3 * k:.2f} {x:.2f} {y + 1.3 * k:.2f}", stroke=INK, sw=1.2,
               extra=' stroke-linecap="round"')
        c.circle(x, y + 3.25 * k, 0.8, INK)
    else:
        c.line(x - 2.2 * k, y - 2.2 * k, x + 2.2 * k, y + 2.2 * k, INK, 1.2, cap="round")
        c.line(x - 2.2 * k, y + 2.2 * k, x + 2.2 * k, y - 2.2 * k, INK, 1.2, cap="round")


def marker(c: Canvas, x: float, y: float, search: str, name: str) -> None:
    if search == "locked":
        s = 4.9
        c.rect(x - s / 2, y - s / 2, s, s, fill=GREY_D, stroke=WHITE, sw=0.45, name=name)
    else:
        c.circle(x, y, 2.8, INK, WHITE, 0.45, name=name)


def one_sided(c: Canvas, x0: float, x1: float, y: float, col: str, name: str) -> None:
    c.line(x0, y, x1, y, col, 1.3, name=name)
    c.line(x1, y - 2.5, x1, y + 2.5, col, 1.3, name=name + " cap")


def panel_c(c: Canvas, v: dict, top: float) -> float:
    c.group("panel c")
    y_title = title_line(c, top, "c", "Verdict")
    pitch, y_first = 30.0, y_title + 12.5  # gauge rows (right); the dot strips share their mid-lines
    rows = [y_first + pitch * n for n in range(3)]

    # ---- left: shift and noise over repeated draws (illustrative)
    x_full = 129.0
    xs0, xs1 = X0 + 31.0, 196.0
    y_ga, y_gaw, y_twin = (y + 3.75 for y in rows)
    strips = [
        ("GA", y_ga, x_full - 58.0, [-9.0, -5.4, -1.8, 1.8, 5.4, 9.0], (GREY_M, GREY_D), None),
        ("GA-w", y_gaw, x_full + 1.5, [-31.0, -18.8, -6.5, 6.0, 18.5, 31.5], (INK, INK), None),
        ("twin", y_twin, x_full + 1.0, [-8.5, -5.1, -1.7, 1.7, 5.1, 8.5], (GREY_L, GREY_M), "2.4 1.7"),
    ]
    c.line(x_full, y_ga - 10.0, x_full, y_twin + 7.0, INK2, 0.85, dash="2.4 1.7", name="full answer line")
    for lab, y, mu, ds, (fill, stroke), dash in strips:
        c.line(xs0, y, xs1, y, GREY_M if dash else HAIR, 0.65, dash=dash)
        c.text(xs0 - 4.0, y + 3.1, lab, anchor="end")
        for d in ds:
            c.circle(mu + d, y, 2.45, fill, stroke if stroke != INK else WHITE, 0.55 if stroke != INK else 0.45,
                     name=f"{lab} draw")
        c.line(mu, y - 5.2, mu, y + 5.2, INK, 1.3, name=f"{lab} mean")
    # shift: from the GA mean to the full answer; the full answer named beside the top of its line
    mu_ga = strips[0][2]
    yb = y_ga - 8.6
    c.path(f"M {mu_ga:.2f} {yb + 2.4:.2f} L {mu_ga:.2f} {yb:.2f} L {x_full - 1.6:.2f} {yb:.2f} "
           f"L {x_full - 1.6:.2f} {yb + 2.4:.2f}", stroke=INK, sw=0.75)
    c.mark(mu_ga - 0.4, yb - 0.4, x_full - 1.2, yb + 2.4, "shift bracket")
    c.text((mu_ga + x_full) / 2, yb - 2.4, "shift", anchor="middle")
    c.text(x_full + 3.2, yb - 2.4, "full answer")
    # noise: the spread of the GA-w draws
    ds = strips[1][3]
    a, b = strips[1][2] + ds[0], strips[1][2] + ds[-1]
    yn = y_gaw + 7.2
    c.path(f"M {a:.2f} {yn - 2.4:.2f} L {a:.2f} {yn:.2f} L {b:.2f} {yn:.2f} L {b:.2f} {yn - 2.4:.2f}",
           stroke=INK, sw=0.75)
    c.mark(a - 0.4, yn - 2.4, b + 0.4, yn + 0.4, "noise bracket")
    c.text(b + 4.0, yn + 3.2, "noise")

    # ---- right: the rules as gauges, locked (square) and exact (circle) search
    xg_lab, xa0, xa1, xbadge = 207.0, 277.0, 467.0, X1 - 7.2
    rs, rp, rk = v["rule_S"], v["rule_P"], v["rule_K"]
    specs = [
        ("S", "residual shift *e*_{*S*}", (0.0, 0.56), [(0.0, "0"), (0.25, "0.25"), (0.5, "0.5")], list(rs)),
        ("P", "added noise *q*", (0.0, 1.12), [(0.0, "0"), (0.5, "0.5"), (1.0, "1")], [rp]),
        ("K", "skill loss *K*", (-0.125, 0.125), [(-0.1, "−0.1"), (0.0, "0"), (0.1, "0.1")], list(rk)),
    ]
    assert rs == (0.25, 0.5) and rp == 1.0, "tick labels assume the locked limits"
    for (rule, label, (lo, hi), ticks, limits), y_l in zip(specs, rows):
        g = v["gauges"][rule]
        y_e = y_l + 7.5
        y_ax = y_e + 6.2
        X = lambda val, lo=lo, hi=hi: xa0 + (val - lo) / (hi - lo) * (xa1 - xa0)  # noqa: E731
        for s in ("locked", "exact"):
            assert lo < g[s]["mean"] < hi and lo < g[s]["upper"] < hi, (rule, s)
        c.text(xg_lab, (y_l + y_e) / 2 + 3.1, label)
        for lim in limits:
            c.line(X(lim), y_l - 3.6, X(lim), y_ax, GREY_M, 0.85, dash="2.4 1.7", name=f"rule {rule} limit")
        if lo < 0 < hi:
            c.line(X(0.0), y_l - 3.6, X(0.0), y_ax, HAIR, 0.65)
        c.line(xa0, y_ax, xa1, y_ax, INK, 0.65, name=f"axis {rule}")
        for t, lab in ticks:
            c.line(X(t), y_ax, X(t), y_ax + 2.4, INK, 0.65)
            c.text(X(t), y_ax + 10.4, lab, FS_TICK, anchor="middle")
        for s, y in (("locked", y_l), ("exact", y_e)):
            col = GREY_D if s == "locked" else INK
            one_sided(c, X(g[s]["mean"]), X(g[s]["upper"]), y, col, f"{rule} {s} upper bar")
            marker(c, X(g[s]["mean"]), y, s, f"{rule} {s} mean")
        badge(c, xbadge, (y_l + y_e) / 2, v["verdict"][rule])
    # key, on the title line
    x = X1
    for s, lab in (("exact", "exact"), ("locked", "locked")):
        w, _, _ = measure(lab, FS_TAG)
        c.text(x, y_title, lab, anchor="end")
        marker(c, x - w - 5.0, y_title - 3.1, s, f"key {s}")
        x -= w + 5.0 + 2.8 + 10.0
    return rows[-1] + 7.5 + 6.2 + 10.4


# ------------------------------------------------------------------------------------------------ figure
def build(v: dict) -> tuple[Canvas, float]:
    c = Canvas(W)
    a_bottom = panel_a(c, v, MARGIN)
    b_bottom = panel_b(c, v, a_bottom + GUTTER)
    c_bottom = panel_c(c, v, b_bottom + GUTTER)
    height = round(c_bottom + MARGIN, 1)
    assert height <= H_MAX, f"Figure 1 is {height / 72:.3f} in tall (limit {H_MAX / 72:.2f} in)"
    check_layout(c, height)
    return c, height


def audit_text(c: Canvas) -> dict:
    strings = [a["text"] for a in c.audit]
    words = count_words(strings)
    assert words <= WORD_BUDGET, f"{words} words (budget {WORD_BUDGET})"
    assert min(a["size"] for a in c.audit) >= FS_MIN
    assert all(a["color"] in TEXT_COLOURS for a in c.audit)
    assert all(a["role"] == "letter" for a in c.audit if a["bold"])
    assert all(a["bold"] for a in c.audit if a["role"] == "letter")
    return dict(strings=strings, words=words, min_size=min(a["size"] for a in c.audit))


# ------------------------------------------------------------------------------------------------ caption, outputs
def _math_text(m: str) -> str:
    m = m.replace("\\hat q", "q\u0302").replace("\\times", "\u00d7").replace("\\pm", "\u00b1")
    m = re.sub(r"_\{([^}]*)\}", r"_\1", m).replace("{", "").replace("}", "")
    m = m.replace(" - ", " \u2212 ")
    return re.sub(r"^-", "\u2212", m)


def caption_from_main() -> str:
    """The Figure 1 caption of the manuscript, as plain text (the same conversion as make_figures.py)."""
    tex = (HERE.parent / "latex" / "main.tex").read_text(encoding="utf-8")
    m = re.search(r"\\caption\{((?:(?!\\caption\{).)*?)\\label\{fig:fig1\}\}", tex, re.S)
    assert m, "caption of Figure 1 not found in main.tex"
    txt = re.sub(r"\$([^$]*)\$", lambda g: _math_text(g.group(1)), m.group(1))
    txt = txt.replace("\\%", "%").replace("---", "\u2014").replace("--", "\u2013").replace("~", " ")
    txt = re.sub(r"\s+", " ", txt).strip()
    assert "\\" not in txt, f"unconverted LaTeX in the Figure 1 caption: {txt}"
    return f"Figure 1. {txt}"


def alt_text(v: dict) -> str:
    s, p, k = (v["gauges"][r] for r in ("S", "P", "K"))
    bars = ", ".join(f"{name} {val:.3f}" for name, val in v["bars"])
    return (
        "Schematic. (a) Four cell snapshots: full; thinned, with most rose end-population cells removed (dashed); "
        "weighted, with the kept rose cells enlarged and marked x5; and a uniform twin with the same number of "
        "cells removed at random. Under the dark scored cells of each snapshot, a stacked bar of their predicted "
        "fate shares is half rose and half teal in the full snapshot, mostly teal after thinning, about half and "
        "half again after weighting and in the twin. (b) A weighted cell entering the principal components as five "
        "copies; a "
        "neighbour list cut where the summed weight reaches 14; a walk whose arrow into the weighted cell is five "
        f"times wider; bars of residual shift (exact search): {bars}, with the rule limit 0.25 dashed. "
        "(c) Dot strips: GA shifted from the full answer, GA-w centred but wider, the twin centred and tight; gauges "
        f"for residual shift (locked {s['locked']['mean']:.3f}, upper {s['locked']['upper']:.3f}; exact "
        f"{s['exact']['mean']:.3f}, upper {s['exact']['upper']:.3f}; held), added noise (locked "
        f"{p['locked']['mean']:.3f}, upper {p['locked']['upper']:.3f}; exact {p['exact']['mean']:.3f}, upper "
        f"{p['exact']['upper']:.3f}; held) and skill loss (locked {k['locked']['mean']:.3f}, upper "
        f"{k['locked']['upper']:.3f}; exact {k['exact']['mean']:.3f}, upper {k['exact']['upper']:.3f}; undecided)."
    )


def write_single_file_html(svg_text: str, out_html: Path) -> None:
    title = "Figure 1 — Design-weighted graph absorption"
    caption = caption_from_main()
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{html.escape(title)}</title>
<style>
  body {{ margin: 0; padding: 24px; background: #f5f5f5; font-family: Arial, Helvetica, sans-serif; color: #000000; }}
  .card {{ max-width: 1080px; margin: 0 auto; background: #ffffff; border: 1px solid #c2c2c2; border-radius: 8px; padding: 20px 24px 22px; }}
  .bar {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; gap: 12px; flex-wrap: wrap; }}
  .title {{ font-size: 16px; font-weight: normal; color: #000000; }}
  .btn {{ background: #ffffff; color: #000000; border: 1px solid #4d4d4d; border-radius: 6px; padding: 7px 14px; font-size: 13px; cursor: pointer; }}
  .btn:hover {{ background: #e7e7e7; }}
  .stage {{ width: 100%; overflow-x: auto; border: 1px solid #e7e7e7; border-radius: 6px; background: #ffffff; }}
  .stage svg {{ display: block; width: 100%; height: auto; }}
  .caption {{ margin-top: 14px; font-size: 13px; line-height: 1.5; color: #000000; }}
</style>
</head>
<body>
<div class="card">
  <div class="bar">
    <div class="title">{html.escape(title)}</div>
    <button class="btn" id="dlBtn">Download Vector SVG</button>
  </div>
  <div class="stage" id="svgStage">
{svg_text}
  </div>
  <p class="caption">{html.escape(caption)}</p>
</div>
<script>
document.getElementById('dlBtn').addEventListener('click', function () {{
  const svg = document.querySelector('#svgStage svg');
  const blob = new Blob([svg.outerHTML], {{ type: 'image/svg+xml;charset=utf-8' }});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'Fig1.svg';
  a.click();
  URL.revokeObjectURL(a.href);
}});
</script>
</body>
</html>
"""
    out_html.write_text(doc, encoding="utf-8")


def write_provenance(path: Path) -> None:
    def cell(x) -> str:
        return (repr(x) if isinstance(x, float) else str(x)).replace("\t", " ")

    rows = ["label\tvalue\tfile\tjson path"]
    rows += [f"{cell(lab)}\t{cell(val)}\t{f}\t{p}" for lab, val, f, p in PROV]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def main() -> None:
    v = load_values()
    c, height = build(v)
    report = audit_text(c)
    svg_text = c.svg(height, "Figure 1. Design-weighted graph absorption and its evaluation", alt_text(v))

    fig1_svg, fig1_pdf, fig1_png = HERE / "Fig1.svg", HERE / "Fig1.pdf", HERE / "Fig1.png"
    alias_svg, alias_pdf = HERE / "Fig1_schematic_overview.svg", HERE / "Fig1_schematic_overview.pdf"
    alias_html = HERE / "Fig1_schematic_overview.html"
    fig1_svg.write_text(svg_text, encoding="utf-8")
    alias_svg.write_text(svg_text, encoding="utf-8")
    write_single_file_html(svg_text.split("\n", 1)[1], alias_html)  # without the XML declaration
    subprocess.run(["inkscape", str(fig1_svg), "--export-type=pdf", f"--export-filename={fig1_pdf}"], check=True)
    subprocess.run(["inkscape", str(fig1_svg), "--export-type=png", "--export-dpi=300", "--export-background=#ffffff",
                    "--export-background-opacity=1", f"--export-filename={fig1_png}"], check=True)
    alias_pdf.write_bytes(fig1_pdf.read_bytes())
    write_provenance(HERE / "Fig1.provenance.tsv")
    print(f"Fig1: {W / 72:.3f} x {height / 72:.3f} in ({W:g} x {height:g} pt); {report['words']} words "
          f"(budget {WORD_BUDGET}); smallest type {report['min_size']:g} pt; {len(PROV)} provenance rows")


if __name__ == "__main__":
    main()
