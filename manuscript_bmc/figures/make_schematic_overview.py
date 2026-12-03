#!/usr/bin/env python3
"""Generate publication-grade Figure 1 vector schematic for scRL3 design-weighted graph absorption.

Outputs (under manuscript_bmc/figures/):
  - Fig1.svg, Fig1.pdf, Fig1.png (7.0 in wide, embedded directly as Figure 1 in scRL3-manuscript.pdf)
  - Fig1_schematic_overview.svg, Fig1_schematic_overview.html (standalone companion aliases)
"""

from __future__ import annotations

import html
import math
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# Unified scRL3 colour-blind-safe palette
C_INK = "#0F172A"
C_NAVY = "#163A52"
C_TEXT = "#334155"
C_MUTED = "#64748B"
C_BORDER = "#CBD5E1"
C_PANEL_BG = "#F8FAFC"
C_GA = "#1F6FA8"       # Unweighted thinned GA (deep steel blue)
C_GAW = "#D55E00"      # Design-weighted GA-w (vermilion orange)
C_APPROX = "#3D4652"   # Locked approximate (charcoal)
C_TWIN = "#8892A0"     # Uniform twin (neutral slate)
C_E1 = "#7B4EA3"       # End population E1 (muted plum)
C_E2 = "#1B8A6B"       # End population E2 (forest teal)
C_PASS = "#1B8A6B"     # Protocol pass accent
C_OPEN = "#B91C1C"     # Protocol open / unresolved accent


def sub(text: str, after: str = "", sz: float = 9.0) -> str:
    """Inkscape- and browser-safe subscript preserving following space."""
    if after:
        if after.startswith(" "):
            after = "&#160;" + after[1:]
        return f'<tspan font-size="{sz:.1f}" dy="2.8">{text}</tspan><tspan dy="-2.8">{after}</tspan>'
    return f'<tspan font-size="{sz:.1f}" dy="2.8">{text}</tspan>'


def sup(text: str, after: str = "", sz: float = 9.0) -> str:
    """Inkscape- and browser-safe superscript preserving following space."""
    if after:
        if after.startswith(" "):
            after = "&#160;" + after[1:]
        return f'<tspan font-size="{sz:.1f}" dy="-3.8">{text}</tspan><tspan dy="3.8">{after}</tspan>'
    return f'<tspan font-size="{sz:.1f}" dy="-3.8">{text}</tspan>'


def generate_cloud_points():
    """Deterministic branching cell cloud: early scored cells, intermediate trajectory, E1 and E2."""
    rng = np.random.default_rng(7)
    pts: list[tuple[float, float]] = []
    kinds: list[str] = []

    def add(n: int, sampler, kind: str, dmin: float = 0.052):
        k = tries = 0
        while k < n:
            tries += 1
            if tries > 50000:
                raise RuntimeError("Could not place schematic cells")
            p = sampler()
            if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 >= dmin ** 2 for q in pts):
                pts.append(p)
                kinds.append(kind)
                k += 1

    def ellipse(cx: float, cy: float, rx: float, ry: float):
        def s():
            while True:
                u, v = rng.uniform(-1, 1, 2)
                if u * u + v * v <= 1:
                    return (cx + rx * u, cy + ry * v)
        return s

    def seg(x0: float, y0: float, x1: float, y1: float, jit: float):
        def s():
            t = rng.uniform(0, 1)
            n = rng.uniform(-jit, jit)
            dx, dy = x1 - x0, y1 - y0
            L = math.hypot(dx, dy)
            return (x0 + t * dx - n * dy / L, y0 + t * dy + n * dx / L)
        return s

    add(7, ellipse(0.11, 0.0, 0.075, 0.13), "early")
    add(5, seg(0.22, 0.0, 0.43, 0.0, 0.045), "mid")
    add(5, seg(0.47, 0.03, 0.77, 0.22, 0.035), "mid")
    add(5, seg(0.47, -0.03, 0.77, -0.22, 0.035), "mid")
    add(15, ellipse(0.95, 0.29, 0.115, 0.15), "E1")
    add(15, ellipse(0.95, -0.29, 0.115, 0.15), "E2")

    P = np.array(pts)
    K = np.array(kinds)
    e1 = np.flatnonzero(K == "E1")
    chosen = [e1[int(np.argmin(np.hypot(*(P[e1] - P[e1].mean(0)).T)))]]
    while len(chosen) < 3:
        d = np.min([np.hypot(*(P[e1] - P[c]).T) for c in chosen], axis=0)
        chosen.append(e1[int(np.argmax(d))])

    keep_A = np.ones(len(K), bool)
    keep_A[e1] = False
    keep_A[chosen] = True

    removable = np.flatnonzero(K != "early")
    keep_T = np.ones(len(K), bool)
    keep_T[rng.permutation(removable)[: len(e1) - 3]] = False
    return P, K, keep_A, keep_T


def render_cloud_svg(
    bx: float,
    by: float,
    bw: float,
    bh: float,
    P: np.ndarray,
    K: np.ndarray,
    keep: np.ndarray,
    weighted_e1: bool = False,
) -> str:
    """Map normalized cloud coords [-0.04..1.12] x [-0.50..0.50] into SVG box."""
    pad_x, pad_y = 14.0, 26.0
    iw, ih = bw - 2 * pad_x, bh - pad_y - 16.0

    def tx(x: float) -> float:
        return bx + pad_x + (x + 0.04) / 1.16 * iw

    def ty(y: float) -> float:
        return by + pad_y + (0.50 - y) / 1.00 * ih

    out = []
    x_root, y_root = tx(0.14), ty(0.0)
    x_fork, y_fork = tx(0.45), ty(0.0)
    x_e1, y_e1 = tx(0.84), ty(0.25)
    x_e2, y_e2 = tx(0.84), ty(-0.25)
    out.append(
        f'    <path d="M {x_root:.1f} {y_root:.1f} L {x_fork:.1f} {y_fork:.1f} '
        f'Q {tx(0.62):.1f} {ty(0.14):.1f} {x_e1:.1f} {y_e1:.1f}" '
        f'fill="none" stroke="#E2E8F0" stroke-width="6" stroke-linecap="round"/>'
    )
    out.append(
        f'    <path d="M {x_fork:.1f} {y_fork:.1f} '
        f'Q {tx(0.62):.1f} {ty(-0.14):.1f} {x_e2:.1f} {y_e2:.1f}" '
        f'fill="none" stroke="#E2E8F0" stroke-width="6" stroke-linecap="round"/>'
    )

    color_map = {"early": C_INK, "mid": "#94A3B8", "E1": C_E1, "E2": C_E2}
    for idx in np.flatnonzero(~keep):
        cx, cy = tx(P[idx, 0]), ty(P[idx, 1])
        out.append(
            f'    <circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.4" fill="#FFFFFF" '
            f'stroke="#94A3B8" stroke-width="0.9" stroke-dasharray="1.8 1.3"/>'
        )
    for kind in ("mid", "E2", "early", "E1"):
        for idx in np.flatnonzero(keep & (K == kind)):
            cx, cy = tx(P[idx, 0]), ty(P[idx, 1])
            if weighted_e1 and kind == "E1":
                out.append(
                    f'    <circle cx="{cx:.1f}" cy="{cy:.1f}" r="7.6" fill="{C_E1}" '
                    f'fill-opacity="0.22" stroke="{C_GAW}" stroke-width="1.3"/>'
                )
                out.append(
                    f'    <circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.2" fill="{C_E1}" '
                    f'stroke="#FFFFFF" stroke-width="0.8"/>'
                )
            else:
                r = 3.9 if kind in ("E1", "E2", "early") else 3.2
                out.append(
                    f'    <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{color_map[kind]}" '
                    f'stroke="#FFFFFF" stroke-width="0.7"/>'
                )
    return "\n".join(out)


def build_svg() -> str:
    """Build 7.0 in x 4.86 in (1008 x 700 SVG units at 144 u/in -> 1 u = 0.5 pt) vector schematic."""
    P, K, keep_A, keep_T = generate_cloud_points()

    bw, bh = 224.0, 148.0
    by = 46.0
    xs = [24.0, 268.0, 512.0, 756.0]

    cloud0 = render_cloud_svg(xs[0], by, bw, bh, P, K, np.ones(len(K), bool), False)
    cloud1 = render_cloud_svg(xs[1], by, bw, bh, P, K, keep_A, False)
    cloud2 = render_cloud_svg(xs[2], by, bw, bh, P, K, keep_A, True)
    cloud3 = render_cloud_svg(xs[3], by, bw, bh, P, K, keep_T, False)

    # Panel B(ii) weight-cut neighbour list tiles
    mj = [1, 5, 1, 1, 5, 1, 1, 1]
    cum = np.cumsum(mj)
    tile_w, tile_h, tile_gap = 24.0, 24.0, 4.5
    tx0, ty0 = 408.0, 314.0
    tiles_svg = []
    for i, m in enumerate(mj):
        x = tx0 + i * (tile_w + tile_gap)
        is_cut = i >= 6
        fc = C_E1 if m == 5 else "#E2E8F0"
        tc = "#FFFFFF" if m == 5 else C_INK
        op = "0.30" if is_cut else "1.0"
        tiles_svg.append(
            f'    <rect x="{x:.1f}" y="{ty0:.1f}" width="{tile_w:.1f}" height="{tile_h:.1f}" rx="3.5" '
            f'fill="{fc}" fill-opacity="{op}" stroke="#FFFFFF" stroke-width="0.8"/>'
        )
        tiles_svg.append(
            f'    <text x="{x + tile_w/2:.1f}" y="{ty0 + 16.0:.1f}" font-size="12.5" font-weight="700" '
            f'fill="{tc}" fill-opacity="{op}" text-anchor="middle">{m}</text>'
        )
        if not is_cut:
            tiles_svg.append(
                f'    <text x="{x + tile_w/2:.1f}" y="{ty0 + 38.5:.1f}" font-size="11.5" '
                f'fill="{C_MUTED}" text-anchor="middle">{int(cum[i])}</text>'
            )
    xcut = tx0 + 6 * (tile_w + tile_gap) - tile_gap / 2.0
    tiles_svg.append(
        f'    <line x1="{xcut:.1f}" y1="{ty0 - 7:.1f}" x2="{xcut:.1f}" y2="{ty0 + 44:.1f}" '
        f'stroke="{C_INK}" stroke-width="2.0" stroke-linecap="round"/>'
    )
    # Place "trimmed" cleanly beneath the two trimmed tiles (tiles 6 & 7)
    x_trim_mid = tx0 + 6.5 * (tile_w + tile_gap) + tile_w / 2.0 - tile_gap / 2.0
    tiles_svg.append(
        f'    <text x="{x_trim_mid:.1f}" y="{ty0 + 38.5:.1f}" font-size="11" '
        f'fill="{C_MUTED}" text-anchor="middle">trimmed</text>'
    )
    tiles_block = "\n".join(tiles_svg)

    # Panel C left: Bias-variance dot plot around full answer p (shifted cleanly below title)
    def px(val: float) -> float:
        return 94.0 + (val - 0.18) / 0.70 * 358.0

    p_full = 0.58
    x_p = px(p_full)
    bv_rows = [
        ("GA", 542.0, C_GA, 0.37, [-0.032, -0.019, -0.007, 0.006, 0.019, 0.032]),
        ("GA-w", 574.0, C_GAW, 0.585, [-0.105, -0.062, -0.020, 0.022, 0.064, 0.102]),
        ("Twin", 606.0, C_TWIN, 0.576, [-0.024, -0.014, -0.005, 0.005, 0.014, 0.024]),
    ]
    bv_svg = []
    for label, yy, col, mu, deltas in bv_rows:
        bv_svg.append(
            f'    <line x1="94" y1="{yy:.1f}" x2="452" y2="{yy:.1f}" stroke="#E5E9EF" stroke-width="1"/>'
        )
        bv_svg.append(
            f'    <text x="84" y="{yy + 4.5:.1f}" font-size="12.5" font-weight="700" fill="{col}" text-anchor="end">{label}</text>'
        )
        for d in deltas:
            bv_svg.append(
                f'    <circle cx="{px(mu + d):.1f}" cy="{yy:.1f}" r="4.0" fill="{col}" stroke="#FFFFFF" stroke-width="0.8"/>'
            )
        bv_svg.append(
            f'    <line x1="{px(mu):.1f}" y1="{yy - 8.5:.1f}" x2="{px(mu):.1f}" y2="{yy + 8.5:.1f}" stroke="{C_INK}" stroke-width="2.0"/>'
        )
    bv_block = "\n".join(bv_svg)

    return f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1008 700" width="7in" height="4.8611in" font-family="Arial, Liberation Sans, Helvetica, sans-serif">
  <defs>
    <marker id="arr-ink" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{C_TEXT}"/>
    </marker>
    <marker id="arr-gaw" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{C_GAW}"/>
    </marker>
    <marker id="arr-ga" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{C_GA}"/>
    </marker>
  </defs>

  <rect x="0" y="0" width="1008" height="700" fill="#FFFFFF"/>

  <!-- ======================== PANEL A ======================== -->
  <g id="panel-a">
    <text x="12" y="24" font-size="20" font-weight="700" fill="{C_INK}">a</text>
    <text x="34" y="24" font-size="15.5" font-weight="700" fill="{C_NAVY}">Controlled thinning of a terminal population (f = 0.2) versus inverse-probability weighting and uniform twin</text>
    <rect x="12" y="34" width="984" height="174" rx="8" fill="{C_PANEL_BG}" stroke="{C_BORDER}" stroke-width="1.2"/>

    <!-- Box 1: Full snapshot -->
    <rect x="{xs[0]:.0f}" y="{by:.0f}" width="{bw:.0f}" height="{bh:.0f}" rx="6" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1.2"/>
    <text x="{xs[0]+bw/2:.1f}" y="{by+17:.1f}" font-size="13.5" font-weight="700" fill="{C_INK}" text-anchor="middle">Full snapshot</text>
{cloud0}
    <text x="{xs[0]+14:.1f}" y="{by+118:.1f}" font-size="11.5" font-weight="700" fill="{C_INK}">Scored</text>
    <text x="{xs[0]+14:.1f}" y="{by+131:.1f}" font-size="11.5" fill="{C_TEXT}">early cells</text>
    <text x="{xs[0]+148:.1f}" y="{by+37:.1f}" font-size="11.5" font-weight="700" fill="{C_E1}" text-anchor="end">End E{sub('1', ' (100%)', 8.5)}</text>
    <text x="{xs[0]+148:.1f}" y="{by+135:.1f}" font-size="11.5" font-weight="700" fill="{C_E2}" text-anchor="end">End E{sub('2', ' (100%)', 8.5)}</text>

    <!-- Connector 1->2 -->
    <line x1="{xs[0]+bw+2:.1f}" y1="{by+bh/2:.1f}" x2="{xs[1]-3:.1f}" y2="{by+bh/2:.1f}" stroke="{C_TEXT}" stroke-width="1.7" marker-end="url(#arr-ink)"/>

    <!-- Box 2: Design A thinned (GA) -->
    <rect x="{xs[1]:.0f}" y="{by:.0f}" width="{bw:.0f}" height="{bh:.0f}" rx="6" fill="#F2F7FB" stroke="{C_GA}" stroke-width="1.4"/>
    <text x="{xs[1]+bw/2:.1f}" y="{by+17:.1f}" font-size="13.5" font-weight="700" fill="{C_GA}" text-anchor="middle">Thinned sample (GA)</text>
{cloud1}
    <text x="{xs[1]+144:.1f}" y="{by+37:.1f}" font-size="11.5" font-weight="700" fill="{C_E1}" text-anchor="end">E{sub('1', ' kept f = 0.2', 8.5)}</text>
    <circle cx="{xs[1]+18:.1f}" cy="{by+131:.1f}" r="3.4" fill="#FFFFFF" stroke="#94A3B8" stroke-width="0.9" stroke-dasharray="1.8 1.3"/>
    <text x="{xs[1]+26:.1f}" y="{by+135:.1f}" font-size="11.5" fill="{C_TEXT}">removed (80% of E{sub('1', ')', 8.5)}</text>

    <!-- Connector 2->3 -->
    <line x1="{xs[1]+bw+2:.1f}" y1="{by+bh/2:.1f}" x2="{xs[2]-3:.1f}" y2="{by+bh/2:.1f}" stroke="{C_GAW}" stroke-width="1.7" marker-end="url(#arr-gaw)"/>

    <!-- Box 3: Weighted (GA-w) -->
    <rect x="{xs[2]:.0f}" y="{by:.0f}" width="{bw:.0f}" height="{bh:.0f}" rx="6" fill="#FFF7F0" stroke="{C_GAW}" stroke-width="1.5"/>
    <text x="{xs[2]+bw/2:.1f}" y="{by+17:.1f}" font-size="13.5" font-weight="700" fill="{C_GAW}" text-anchor="middle">Design-weighted (GA-w)</text>
{cloud2}
    <text x="{xs[2]+138:.1f}" y="{by+37:.1f}" font-size="11.5" font-weight="700" fill="{C_GAW}" text-anchor="end">Weight m = 1/f = 5</text>
    <text x="{xs[2]+14:.1f}" y="{by+135:.1f}" font-size="11.5" fill="{C_TEXT}">Unthinned cells keep m = 1</text>

    <!-- Divider bar before Twin -->
    <line x1="{xs[2]+bw+10:.1f}" y1="{by+10:.1f}" x2="{xs[2]+bw+10:.1f}" y2="{by+bh-10:.1f}" stroke="{C_BORDER}" stroke-width="1.2" stroke-dasharray="4 3"/>

    <!-- Box 4: Uniform twin -->
    <rect x="{xs[3]:.0f}" y="{by:.0f}" width="{bw:.0f}" height="{bh:.0f}" rx="6" fill="#F8FAFC" stroke="{C_TWIN}" stroke-width="1.4"/>
    <text x="{xs[3]+bw/2:.1f}" y="{by+17:.1f}" font-size="13.5" font-weight="700" fill="{C_APPROX}" text-anchor="middle">Uniform twin (floor)</text>
{cloud3}
    <text x="{xs[3]+14:.1f}" y="{by+122:.1f}" font-size="11.5" fill="{C_TEXT}">Same cell count removed</text>
    <text x="{xs[3]+14:.1f}" y="{by+136:.1f}" font-size="11.5" fill="{C_TEXT}">uniformly at random</text>
  </g>

  <!-- ======================== PANEL B ======================== -->
  <g id="panel-b">
    <text x="12" y="238" font-size="20" font-weight="700" fill="{C_INK}">b</text>
    <text x="34" y="238" font-size="15.5" font-weight="700" fill="{C_NAVY}">Three entry points of inverse-probability weights (m = 1/f) in the graph-absorption pipeline</text>
    <rect x="12" y="248" width="984" height="178" rx="8" fill="{C_PANEL_BG}" stroke="{C_BORDER}" stroke-width="1.2"/>

    <!-- Stage (i) Principal components -->
    <rect x="26" y="262" width="296" height="150" rx="6" fill="#FFFFFF" stroke="{C_BORDER}" stroke-width="1.2"/>
    <text x="40" y="283" font-size="14" font-weight="700" fill="{C_NAVY}">(i) Principal components</text>
    <text x="40" y="299" font-size="12" fill="{C_MUTED}">Weighted covariance (or m-fold replication)</text>
    <circle cx="58" cy="336" r="9.5" fill="{C_E1}" fill-opacity="0.22" stroke="{C_GAW}" stroke-width="1.3"/>
    <circle cx="58" cy="336" r="5.0" fill="{C_E1}"/>
    <text x="58" y="361" font-size="11.5" fill="{C_TEXT}" text-anchor="middle">m = 5</text>
    <line x1="74" y1="336" x2="104" y2="336" stroke="{C_TEXT}" stroke-width="1.4" marker-end="url(#arr-ink)"/>
    <g fill="{C_E1}" stroke="#FFFFFF" stroke-width="0.9">
      <circle cx="122" cy="324" r="5.5"/><circle cx="131" cy="330" r="5.5"/><circle cx="140" cy="336" r="5.5"/>
      <circle cx="149" cy="342" r="5.5"/><circle cx="158" cy="348" r="5.5"/>
    </g>
    <text x="140" y="365" font-size="11.5" fill="{C_TEXT}" text-anchor="middle">5 copies</text>
    <line x1="170" y1="336" x2="198" y2="336" stroke="{C_TEXT}" stroke-width="1.4" marker-end="url(#arr-ink)"/>
    <rect x="204" y="317" width="102" height="38" rx="5" fill="#F1F5F9" stroke="#94A3B8" stroke-width="1.1"/>
    <text x="255" y="334" font-size="12.5" font-weight="700" fill="{C_NAVY}" text-anchor="middle">50 PCs</text>
    <text x="255" y="349" font-size="11" fill="{C_TEXT}" text-anchor="middle">1 copy per cell</text>
    <rect x="40" y="378" width="268" height="24" rx="4" fill="#F1F5F9" stroke="#CBD5E1"/>
    <text x="174" y="394" font-size="11.8" fill="{C_TEXT}" text-anchor="middle">PCA weighting alone: e{sub('S', ' = 1.047 (no recovery)', 8.8)}</text>

    <!-- Connector (i)->(ii) -->
    <line x1="324" y1="337" x2="347" y2="337" stroke="{C_TEXT}" stroke-width="1.7" marker-end="url(#arr-ink)"/>

    <!-- Stage (ii) Neighbour lists -->
    <rect x="352" y="262" width="302" height="150" rx="6" fill="#FFFFFF" stroke="{C_BORDER}" stroke-width="1.2"/>
    <text x="366" y="283" font-size="14" font-weight="700" fill="{C_NAVY}">(ii) Weight-cut neighbour lists</text>
    <text x="366" y="299" font-size="12" fill="{C_MUTED}">Exact Euclidean kNN, cut when &#931; m{sub('j', ' &#8805; k &#8722; 1 = 14', 8.8)}</text>
    <text x="394" y="330" font-size="12" font-weight="700" fill="{C_MUTED}" text-anchor="end">m{sub('j', '', 8.8)}</text>
    <text x="394" y="352" font-size="12" font-weight="700" fill="{C_MUTED}" text-anchor="end">&#931;</text>
{tiles_block}
    <rect x="366" y="378" width="274" height="24" rx="4" fill="#F1F5F9" stroke="#CBD5E1"/>
    <text x="503" y="394" font-size="11.8" fill="{C_TEXT}" text-anchor="middle">List weighting alone: e{sub('S', ' = 1.763 (worsens shift)', 8.8)}</text>

    <!-- Connector (ii)->(iii) -->
    <line x1="656" y1="337" x2="679" y2="337" stroke="{C_GAW}" stroke-width="1.9" marker-end="url(#arr-gaw)"/>

    <!-- Stage (iii) Transition walk (ESSENTIAL) -->
    <rect x="684" y="262" width="298" height="150" rx="6" fill="#FFF7F0" stroke="{C_GAW}" stroke-width="1.8"/>
    <text x="698" y="283" font-size="14" font-weight="700" fill="{C_GAW}">(iii) Transition walk (essential)</text>
    <text x="698" y="299" font-size="12" fill="{C_TEXT}">W{sub('ij', ' = A', 8.8)}{sub('ij', ' &#183; m', 8.8)}{sub('j', '  &#8594;  solve (I &#8722; Q) h', 8.8)}{sub('l', ' = R', 8.8)}{sub('l', '', 8.8)}</text>
    <circle cx="716" cy="340" r="6" fill="#94A3B8" stroke="{C_INK}" stroke-width="1.1"/>
    <text x="716" y="359" font-size="12" font-style="italic" fill="{C_INK}" text-anchor="middle">i</text>
    <line x1="724" y1="336" x2="800" y2="316" stroke="{C_TEXT}" stroke-width="1.2" marker-end="url(#arr-ink)"/>
    <line x1="724" y1="340" x2="800" y2="340" stroke="{C_TEXT}" stroke-width="1.2" marker-end="url(#arr-ink)"/>
    <line x1="723" y1="344" x2="794" y2="365" stroke="{C_GAW}" stroke-width="3.2" marker-end="url(#arr-gaw)"/>
    <text x="760" y="321" font-size="11.5" fill="{C_TEXT}" text-anchor="middle">1/7</text>
    <text x="765" y="336" font-size="11.5" fill="{C_TEXT}" text-anchor="middle">1/7</text>
    <text x="757" y="369" font-size="12" font-weight="700" fill="{C_GAW}" text-anchor="middle">5/7</text>
    <circle cx="810" cy="314" r="4.5" fill="#94A3B8"/>
    <circle cx="810" cy="340" r="4.5" fill="#94A3B8"/>
    <circle cx="810" cy="367" r="9.0" fill="{C_E1}" fill-opacity="0.24" stroke="{C_GAW}" stroke-width="1.3"/>
    <circle cx="810" cy="367" r="5.0" fill="{C_E1}"/>
    <text x="826" y="318" font-size="11.5" fill="{C_TEXT}">m = 1</text>
    <text x="826" y="344" font-size="11.5" fill="{C_TEXT}">m = 1</text>
    <text x="826" y="371" font-size="12" font-weight="700" fill="{C_GAW}">m = 5</text>
    <text x="968" y="324" font-size="11.5" font-weight="700" fill="{C_NAVY}" text-anchor="end">P{sub('ij', ' &#8733; m', 8.8)}{sub('j', '', 8.8)}</text>
    <text x="968" y="341" font-size="11" fill="{C_MUTED}" text-anchor="end">Extends to</text>
    <text x="968" y="354" font-size="11" fill="{C_MUTED}" text-anchor="end">CellRank 2</text>
    <rect x="698" y="378" width="270" height="24" rx="4" fill="#FEE8D6" stroke="{C_GAW}" stroke-width="1"/>
    <text x="833" y="394" font-size="11.8" font-weight="700" fill="{C_GAW}" text-anchor="middle">Walk alone: e{sub('S', ' = 0.184 &#183; All three: 0.041', 8.8)}</text>
  </g>

  <!-- ======================== PANEL C ======================== -->
  <g id="panel-c">
    <text x="12" y="454" font-size="20" font-weight="700" fill="{C_INK}">c</text>
    <text x="34" y="454" font-size="15.5" font-weight="700" fill="{C_NAVY}">Bias&#8211;variance decomposition over repeated draws and joint protocol decision rules</text>
    <rect x="12" y="464" width="984" height="224" rx="8" fill="{C_PANEL_BG}" stroke="{C_BORDER}" stroke-width="1.2"/>

    <!-- Left card: Bias-variance decomposition -->
    <rect x="26" y="476" width="452" height="200" rx="6" fill="#FFFFFF" stroke="{C_BORDER}" stroke-width="1.2"/>
    <text x="40" y="496" font-size="13" font-weight="700" fill="{C_NAVY}">Repeated draws (R = 6) around full-snapshot answer p</text>
    <!-- Vertical full-answer line -->
    <line x1="{x_p:.1f}" y1="518" x2="{x_p:.1f}" y2="622" stroke="{C_INK}" stroke-width="1.5"/>
    <text x="{x_p + 7:.1f}" y="527" font-size="11.5" font-weight="700" fill="{C_INK}">full answer p</text>
{bv_block}
    <!-- Shift C arrow placed cleanly below subtitle -->
    <line x1="{x_p - 2:.1f}" y1="523" x2="{px(0.37) + 2:.1f}" y2="523" stroke="{C_GA}" stroke-width="1.5" marker-end="url(#arr-ga)"/>
    <text x="{(x_p + px(0.37))/2:.1f}" y="517" font-size="11.5" font-weight="700" fill="{C_GA}" text-anchor="middle">shift C</text>
    <!-- Noise N bracket under GA-w -->
    <path d="M {px(0.48):.1f} 585 L {px(0.48):.1f} 591 L {px(0.69):.1f} 591 L {px(0.69):.1f} 585" fill="none" stroke="{C_GAW}" stroke-width="1.3"/>
    <text x="{px(0.69) + 6:.1f}" y="593" font-size="11.5" font-weight="700" fill="{C_GAW}">noise N</text>
    <!-- X-axis & Equations -->
    <line x1="94" y1="622" x2="452" y2="622" stroke="#94A3B8" stroke-width="1"/>
    <text x="273" y="636" font-size="11.2" fill="{C_MUTED}" text-anchor="middle">Estimated share of E{sub('1', ' at one scored cell (dots: draws; ticks: mean)', 8.2)}</text>
    <rect x="36" y="644" width="432" height="24" rx="4" fill="#F8FAFC" stroke="#E2E8F0"/>
    <text x="252" y="659.5" font-size="10.6" fill="{C_INK}" text-anchor="middle">Mean &#8214;&#916;{sub('r', '&#8214;', 8.0)}{sup('2', ' = C + N  &#183;  e', 8.0)}{sub('S', ' = [C(GA-w)&#8722;C(twin)]/[C(GA)&#8722;C(twin)]  &#183;  q = &#916;N/(&#8722;&#916;C)', 8.0)}</text>

    <!-- Right card: Three protocol rules -->
    <rect x="492" y="476" width="490" height="200" rx="6" fill="#FFFFFF" stroke="{C_BORDER}" stroke-width="1.2"/>
    <text x="506" y="496" font-size="13" font-weight="700" fill="{C_NAVY}">Joint protocol criteria (locked approx n = 5; exact n = 6)</text>

    <!-- Rule S row -->
    <rect x="506" y="510" width="462" height="47" rx="5" fill="#F0FAF7" stroke="{C_PASS}" stroke-width="1.1"/>
    <rect x="506" y="510" width="64" height="47" rx="5" fill="{C_PASS}"/>
    <text x="538" y="531" font-size="12" font-weight="700" fill="#FFFFFF" text-anchor="middle">Rule S</text>
    <text x="538" y="546" font-size="10" font-weight="700" fill="#D1FAE5" text-anchor="middle">PASSED</text>
    <text x="580" y="529" font-size="11.8" font-weight="700" fill="{C_INK}">Residual shift e{sub('S', ' &#8804; 0.25, one-sided 95% UL &lt; 0.50', 8.5)}</text>
    <text x="580" y="547" font-size="11" fill="{C_TEXT}">Locked: 0.018 [0.043] &#183; Exact: 0.041 [0.090] (output rescale: 3.17)</text>

    <!-- Rule P row -->
    <rect x="506" y="566" width="462" height="47" rx="5" fill="#F2F7FB" stroke="{C_GA}" stroke-width="1.1"/>
    <rect x="506" y="566" width="64" height="47" rx="5" fill="{C_GA}"/>
    <text x="538" y="587" font-size="12" font-weight="700" fill="#FFFFFF" text-anchor="middle">Rule P</text>
    <text x="538" y="602" font-size="10" font-weight="700" fill="#DBEAFE" text-anchor="middle">PASSED</text>
    <text x="580" y="585" font-size="11.8" font-weight="700" fill="{C_INK}">Added noise per shift removed: 95% UL of q &lt; 1.00</text>
    <text x="580" y="603" font-size="11" fill="{C_TEXT}">Locked: 0.136 [0.210] &#183; Exact: 0.153 [0.225] (variance 3.6&#8211;5.4&#215;)</text>

    <!-- Rule K row -->
    <rect x="506" y="622" width="462" height="47" rx="5" fill="#FEF2F2" stroke="{C_OPEN}" stroke-width="1.1"/>
    <rect x="506" y="622" width="64" height="47" rx="5" fill="{C_OPEN}"/>
    <text x="538" y="643" font-size="12" font-weight="700" fill="#FFFFFF" text-anchor="middle">Rule K</text>
    <text x="538" y="658" font-size="10" font-weight="700" fill="#FEE2E2" text-anchor="middle">UNMET</text>
    <text x="580" y="641" font-size="11.8" font-weight="700" fill="{C_INK}">Clonal skill loss K &#8804; 0.01, one-sided 95% UL &lt; 0.02</text>
    <text x="580" y="659" font-size="11" fill="{C_TEXT}">Locked: &#8722;0.090 [0.069] &#183; Exact: &#8722;0.076 [0.051] (cohort SD = 0.167)</text>
  </g>
</svg>
'''


def write_single_file_html(svg_text: str, out_html: Path) -> None:
    title = "Figure 1 — Overview Schematic (scRL3 Design-Weighted Graph Absorption)"
    caption = (
        "Figure 1. Design-weighted graph absorption under terminal population thinning. "
        "(a) Controlled random thinning removes 80% of one terminal population (E1, f = 0.2), shifting unweighted graph "
        "absorption (GA); design-weighted graph absorption (GA-w) assigns inverse-probability weight m = 1/f = 5 to retained "
        "E1 cells and weight 1 to all other cells; the uniform twin removes the same number of non-scored cells at random to "
        "set the sampling floor. (b) Weights enter principal components, weight-cut neighbour lists, and transition "
        "probabilities; weighting the transition walk is essential, whereas weighting PCA or neighbour lists without the walk "
        "fails to remove the shift. (c) Mean squared deviation from the unthinned answer decomposes over repeated draws into "
        "squared shift C and draw variance N, defining e_S and q evaluated alongside clonal skill loss K under joint protocol rules."
    )
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{html.escape(title)}</title>
<style>
  body {{ margin: 0; padding: 24px; background: #F1F5F9; font-family: Arial, Helvetica, sans-serif; color: #0F172A; }}
  .card {{ max-width: 1080px; margin: 0 auto; background: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 10px; padding: 20px 24px 22px; }}
  .bar {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; gap: 12px; flex-wrap: wrap; }}
  .title {{ font-size: 16px; font-weight: 700; color: #163A52; }}
  .btn {{ background: #163A52; color: #FFFFFF; border: none; border-radius: 6px; padding: 7px 14px; font-size: 13px; cursor: pointer; }}
  .btn:hover {{ background: #1F6FA8; }}
  .stage {{ width: 100%; overflow-x: auto; border: 1px solid #E2E8F0; border-radius: 6px; background: #FFFFFF; }}
  .stage svg {{ display: block; width: 100%; height: auto; }}
  .caption {{ margin-top: 14px; font-size: 13px; line-height: 1.5; color: #334155; }}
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


def main() -> None:
    svg_text = build_svg()
    fig1_svg = HERE / "Fig1.svg"
    fig1_pdf = HERE / "Fig1.pdf"
    fig1_png = HERE / "Fig1.png"
    alias_svg = HERE / "Fig1_schematic_overview.svg"
    alias_pdf = HERE / "Fig1_schematic_overview.pdf"
    alias_html = HERE / "Fig1_schematic_overview.html"

    fig1_svg.write_text(svg_text, encoding="utf-8")
    alias_svg.write_text(svg_text, encoding="utf-8")
    write_single_file_html(svg_text, alias_html)

    subprocess.run(
        ["inkscape", str(fig1_svg), "--export-type=pdf", f"--export-filename={fig1_pdf}"],
        check=True,
    )
    subprocess.run(
        ["inkscape", str(fig1_svg), "--export-type=png", "--export-dpi=300", f"--export-filename={fig1_png}"],
        check=True,
    )
    alias_pdf.write_bytes(fig1_pdf.read_bytes())
    print(
        f"Generated Fig1.svg ({fig1_svg.stat().st_size} B), Fig1.pdf ({fig1_pdf.stat().st_size} B), "
        f"Fig1.png ({fig1_png.stat().st_size} B) and companion aliases."
    )


if __name__ == "__main__":
    main()
