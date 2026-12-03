"""Figures 1-5 of manuscript_bmc/DRAFT_v1.md, drawn from the result files named in its figure legends.

Run:
    /home/zeyufu/Desktop/labs/active/scrl2-paper/env/matrix/bin/python -I make_figures.py

Inputs (relative to the scrl3-design folder):
    results/protocol/confirmation/analysis.json   confirmatory: Fig. 1c, Fig. 2
    results/prep/analysis.json                    exploratory: Fig. 2, Fig. 3, Fig. 4a,b
    review/2026-12-02-round3/common_outcomes.json paired clonal Brier differences: Fig. 4c
    results/prep/e10.json, results/prep/e7b.json  exploratory: Fig. 5
    results/prep/e10_full.json                    GA on the full (unthinned) snapshot: Fig. 5a
Outputs, next to this script: Fig1..Fig5 as .pdf (vector) and .png (300 dpi), 7.2 in wide, and provenance.tsv with one
row per plotted value (figure, panel, label, value, file, JSON path). Fig. 1a and 1b are schematics and carry no data.
"""
import json
import math
import os
import re
import sys

import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.transforms import blended_transform_factory as blend  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # the scrl3-design folder
CONF = 'results/protocol/confirmation/analysis.json'
PREP = 'results/prep/analysis.json'
E7B = 'results/prep/e7b.json'
E10 = 'results/prep/e10.json'
E10F = 'results/prep/e10_full.json'
COMMON = 'review/2026-12-02-round3/common_outcomes.json'

W = 7.2  # double-column width, inches


# ------------------------------------------------------------------------------------------------------------ fonts
def pick_font():
    for name in ('Arial', 'Liberation Sans'):
        try:
            fm.findfont(fm.FontProperties(family=name), fallback_to_default=False)
            return name
        except ValueError:
            continue
    return 'DejaVu Sans'


def face_ok(family, **kw):
    """The font file for this face exists and can be subset for the PDF (fontTools reads its glyph table)."""
    try:
        path = fm.findfont(fm.FontProperties(family=family, **kw), fallback_to_default=False)
        from fontTools.ttLib import TTFont
        font = TTFont(path)
        if 'glyf' in font:
            font['glyf']
        return True
    except Exception:
        return False


FONT = pick_font()
if FONT != 'Arial':
    print(f'NOTE: Arial was not found; the figures use {FONT}.', file=sys.stderr)
# Italic glyphs (the mathematical symbols) come from the first family whose italic file is sound. On the machine
# these figures were made on, the Arial italic files are truncated, so Liberation Sans Italic (metric-compatible
# with Arial) is used for them.
ITALIC = next((f for f in (FONT, 'Liberation Sans') if face_ok(f, style='italic')), 'DejaVu Sans')
if ITALIC != FONT:
    print(f'NOTE: the {FONT} italic face is missing or damaged; italic symbols use {ITALIC} Italic.', file=sys.stderr)

plt.rcParams.update({
    'font.family': FONT, 'font.size': 7, 'axes.titlesize': 7.5, 'axes.labelsize': 7,
    'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.minor.width': 0.4,
    'ytick.minor.width': 0.4, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.minor.size': 1.5,
    'ytick.minor.size': 1.5, 'xtick.major.pad': 2, 'ytick.major.pad': 2,
    'lines.linewidth': 0.9, 'axes.spines.top': False, 'axes.spines.right': False, 'hatch.linewidth': 0.5,
    'axes.titlepad': 3, 'axes.labelpad': 2, 'legend.frameon': False, 'legend.handletextpad': 0.4,
    'legend.columnspacing': 1.0, 'legend.borderaxespad': 0.2, 'legend.handlelength': 1.2,
    'mathtext.fontset': 'custom', 'mathtext.rm': FONT, 'mathtext.it': f'{ITALIC}:italic',
    'mathtext.bf': f'{FONT}:bold', 'mathtext.fallback': 'stixsans', 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'savefig.dpi': 300,
})

CYC = plt.rcParams['axes.prop_cycle'].by_key()['color']   # the default colour cycle
COL = {'GA': CYC[0], 'GA-w': CYC[1], 'twin': CYC[7]}
POP = {'early': '0.15', 'mid': '0.74', 'E1': CYC[4], 'E2': CYC[2]}   # Fig. 1a cell populations
RULE = dict(ls='--', lw=0.7, color='0.3', zorder=1)               # rule thresholds
ZERO = dict(ls='-', lw=0.5, color='0.6', zorder=0)
NOTE = '0.3'                                                       # colour of explanatory text

ORDER = ['invivo', 'cytokine', 'ctm_lsk', 'ctm_iep', 'crest', 'cordblood', 'rodriguez']
NAME = {'invivo': 'in vivo', 'cytokine': 'cytokine', 'ctm_lsk': 'LSK', 'ctm_iep': 'iEP', 'crest': 'CREST',
        'cordblood': 'cord blood', 'rodriguez': 'transplant'}
MARK = {'invivo': 'o', 'cytokine': 's', 'ctm_lsk': '^', 'ctm_iep': 'D', 'crest': 'v', 'cordblood': 'P',
        'rodriguez': 'X'}
DSCOL = {'invivo': CYC[2], 'cytokine': CYC[3], 'ctm_lsk': CYC[4], 'ctm_iep': CYC[5], 'crest': CYC[6],
         'cordblood': CYC[9], 'rodriguez': CYC[8]}

# rule limits fixed by the protocol (code/protocol_b.py: RULE_S, RULE_P_UPPER, RULE_K; DRAFT_v0.md, Methods)
RULE_SRC = 'code/protocol_b.py'
RULE_S = (0.25, 0.5)
RULE_P = 1.0
RULE_K = (0.01, 0.02)


# ------------------------------------------------------------------------------------------------------- provenance
PROV = []


def _key(k):
    if isinstance(k, int):
        return f'[{k}]'
    return k if re.fullmatch(r'[A-Za-z0-9_\-]+', k) else f'"{k}"'


def jpath(keys):
    s = ''
    for k in keys:
        t = _key(k)
        s += t if t.startswith('[') else (('.' if s else '') + t)
    return s


class Source:
    def __init__(self, rel):
        self.rel = rel
        with open(os.path.join(ROOT, rel)) as fh:
            self.doc = json.load(fh)

    def raw(self, *keys):
        o = self.doc
        for k in keys:
            o = o[k]
        return o

    def get(self, fig, panel, label, *keys):
        v = self.raw(*keys)
        record(fig, panel, label, v, self.rel, jpath(keys))
        return v


def record(fig, panel, label, value, file, path):
    PROV.append((fig, panel, label, value, file, path))


def rule(fig, panel, label, value, name):
    record(fig, panel, label, value, RULE_SRC, name)


def fmt(x, nd=3, plus=False):
    """A number as printed in the figures: fixed decimals, a true minus sign."""
    s = f'{x:+.{nd}f}' if plus else f'{x:.{nd}f}'
    return s.replace('-', '−')


# ----------------------------------------------------------------------------------------------------------- layout
def axes_in(fig, x, y, w, h, **kw):
    """Axes x, y inches from the figure's left and top edges, w by h inches."""
    FW, FH = fig.get_size_inches()
    return fig.add_axes([x / FW, 1 - (y + h) / FH, w / FW, h / FH], **kw)


def text_in(fig, x, y, s, **kw):
    """Figure text at x, y inches from the left and top edges."""
    FW, FH = fig.get_size_inches()
    return fig.text(x / FW, 1 - y / FH, s, **kw)


def letter(fig, x, y, s):
    text_in(fig, x, y, s, fontsize=10, fontweight='bold', ha='left', va='top')


def title(ax, s, **kw):
    ax.set_title(s, loc='left', fontsize=7.5, **kw)


def one_sided(ax, x, y, upper, color='k', lw=1.0, cap=4, z=4):
    """A horizontal line from the estimate x to its one-sided upper limit, capped at the limit only."""
    ax.plot([x, upper], [y, y], color=color, lw=lw, zorder=z, solid_capstyle='butt')
    ax.plot([upper], [y], marker='|', ms=cap, mew=lw, color=color, zorder=z)


def visible_ticklabels(ax):
    out = []
    for axis in (ax.xaxis, ax.yaxis):
        try:
            ticks = axis._update_ticks()        # the ticks that are drawn (inside the view interval)
        except Exception:
            ticks = axis.get_major_ticks()
        for t in ticks:
            for lab, on in ((t.label1, t.label1.get_visible()), (t.label2, t.label2.get_visible())):
                if on and lab.get_text().strip():
                    out.append(lab)
    return out


def check_layout(fig, name):
    """Report text that overlaps other text or leaves the figure (the visual check follows on the PNG)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    texts = list(fig.texts)
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        texts += list(ax.texts) + [ax.title, ax._left_title, ax._right_title]
        if ax.axison:
            texts += [ax.xaxis.label, ax.yaxis.label] + visible_ticklabels(ax)
        if ax.get_legend():
            texts += ax.get_legend().get_texts()
    for lg in fig.legends:
        texts += lg.get_texts()
    texts = [t for t in texts if isinstance(t, Text) and t.get_visible() and t.get_text().strip()]
    boxes = [(t, t.get_window_extent(r)) for t in texts]
    Wp, Hp = fig.bbox.width, fig.bbox.height
    problems = 0
    for t, b in boxes:
        if b.x0 < -0.5 or b.y0 < -0.5 or b.x1 > Wp + 0.5 or b.y1 > Hp + 0.5:
            print(f'  [{name}] outside the figure: {t.get_text()!r}')
            problems += 1
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            if min(a.x1, b.x1) - max(a.x0, b.x0) > 1 and min(a.y1, b.y1) - max(a.y0, b.y0) > 1:
                print(f'  [{name}] text overlap: {boxes[i][0].get_text()!r} / {boxes[j][0].get_text()!r}')
                problems += 1
    print(f'{name}: {len(boxes)} text items, {problems} overlap or edge problem(s)')


def save(fig, name):
    check_layout(fig, name)
    for ext in ('pdf', 'png'):
        metadata = {'CreationDate': None} if ext == 'pdf' else None
        fig.savefig(os.path.join(HERE, f'{name}.{ext}'), dpi=300, metadata=metadata)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------- Figure 1
def schematic_cells():
    """A branching snapshot for the schematic: scored early cells, intermediate cells and two end populations."""
    rng = np.random.default_rng(4)
    pts, kinds = [], []

    def add(n, sample, kind, dmin=0.056):
        k = tries = 0
        while k < n:
            tries += 1
            if tries > 50000:
                raise RuntimeError('schematic: could not place the cells')
            p = sample()
            if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 >= dmin ** 2 for q in pts):
                pts.append(p)
                kinds.append(kind)
                k += 1

    def ellipse(cx, cy, rx, ry):
        def s():
            while True:
                u, v = rng.uniform(-1, 1, 2)
                if u * u + v * v <= 1:
                    return (cx + rx * u, cy + ry * v)
        return s

    def segment(x0, y0, x1, y1, jit):
        def s():
            t, n = rng.uniform(0, 1), rng.uniform(-jit, jit)
            dx, dy = x1 - x0, y1 - y0
            L = math.hypot(dx, dy)
            return (x0 + t * dx - n * dy / L, y0 + t * dy + n * dx / L)
        return s

    add(8, ellipse(0.09, 0.0, 0.075, 0.12), 'early')
    add(5, segment(0.2, 0.0, 0.42, 0.0, 0.05), 'mid')
    add(6, segment(0.46, 0.03, 0.78, 0.21, 0.035), 'mid')
    add(6, segment(0.46, -0.03, 0.78, -0.21, 0.035), 'mid')
    add(15, ellipse(0.96, 0.29, 0.115, 0.145), 'E1')
    add(15, ellipse(0.96, -0.29, 0.115, 0.145), 'E2')
    P, K = np.array(pts), np.array(kinds)
    e1 = np.flatnonzero(K == 'E1')
    # f = 0.2: 3 of the 15 E1 cells kept; for a legible schematic, three cells far apart
    chosen = [e1[np.argmin(np.hypot(*(P[e1] - P[e1].mean(0)).T))]]
    while len(chosen) < 3:
        d = np.min([np.hypot(*(P[e1] - P[c]).T) for c in chosen], axis=0)
        chosen.append(e1[np.argmax(d)])
    keep_A = np.ones(len(K), bool)
    keep_A[e1] = False
    keep_A[chosen] = True
    removable = np.flatnonzero(K != 'early')
    keep_T = np.ones(len(K), bool)
    keep_T[rng.permutation(removable)[:len(e1) - 3]] = False  # the twin: as many cells removed, at random
    return P, K, keep_A, keep_T


def draw_cloud(ax, P, K, keep, weight):
    gone = ~keep
    ax.scatter(P[gone, 0], P[gone, 1], s=11, facecolors='none', edgecolors='0.6', linewidths=0.45, zorder=1)
    for kind in ('mid', 'E2', 'E1', 'early'):
        m = keep & (K == kind)
        ax.scatter(P[m, 0], P[m, 1], s=11 * weight[m], c=POP[kind], edgecolors='white', linewidths=0.3,
                   zorder=2 if kind != 'E1' else 3)
    ax.set_xlim(-0.06, 1.14)
    ax.set_ylim(-0.4815, 0.4815)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color('0.8')
        s.set_linewidth(0.5)


def fig1(conf):
    FH = 5.55
    fig = plt.figure(figsize=(W, FH))
    P, K, keep_A, keep_T = schematic_cells()
    n = len(K)
    ones = np.ones(n)
    wts = ones.copy()
    wts[keep_A & (K == 'E1')] = 5
    e1c = POP['E1']

    # (a) row 1: the snapshot, the thinned sample (GA), the same sample weighted (GA-w), the uniform twin
    letter(fig, 0.02, 0.03, 'a')
    ttl = ['Full snapshot', 'Design A: thinned, GA', 'Thinned and weighted, GA-w', 'Uniform twin, GA']
    keeps = [np.ones(n, bool), keep_A, keep_A, keep_T]
    weights = [ones, ones, wts, ones]
    axs = []
    for x, t, kp, wt in zip([0.2, 1.95, 3.7, 5.45], ttl, keeps, weights):
        ax = axes_in(fig, x, 0.25, 1.62, 1.30)
        draw_cloud(ax, P, K, kp, wt)
        title(ax, t)
        axs.append(ax)
    a0, a1, a2, a3 = axs
    a0.text(0.09, -0.17, 'scored\nearly cells', ha='center', va='top', fontsize=6.5)
    a0.text(0.80, 0.40, 'end population E1', ha='right', va='center', fontsize=6.5, color=e1c)
    a0.text(0.80, -0.40, 'end population E2', ha='right', va='center', fontsize=6.5, color=POP['E2'])
    a1.text(0.80, 0.38, 'E1 kept\nwith f = 0.2', ha='right', va='center', fontsize=6.5, color=e1c)
    a1.scatter([0.0], [-0.42], s=11, facecolors='none', edgecolors='0.6', linewidths=0.45)
    a1.text(0.04, -0.42, 'removed', ha='left', va='center', fontsize=6.5, color=NOTE)
    a2.text(0.80, 0.38, 'weight\n1/f = 5', ha='right', va='center', fontsize=6.5, color=e1c)
    a2.text(-0.02, -0.42, 'other cells: weight 1', ha='left', va='center', fontsize=6.5, color=NOTE)
    a3.text(-0.02, -0.44, 'as many cells\nremoved at random', ha='left', va='bottom', fontsize=6.5, color=NOTE)

    # (a) row 2: the three places where the weight enters GA-w
    text_in(fig, 0.2, 1.66, 'GA-w: the weight m = 1/f of each kept E1 cell enters three places', ha='left',
            va='top', fontsize=7)
    m1 = axes_in(fig, 0.2, 2.02, 1.3, 1.16)
    m2 = axes_in(fig, 1.6, 2.02, 1.3, 1.16)
    m3 = axes_in(fig, 3.0, 2.02, 1.3, 1.16)
    for ax in (m1, m2, m3):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
    title(m1, '(i) Components')
    title(m2, '(ii) Neighbour lists')
    title(m3, '(iii) Walk')
    # (i) one kept cell of weight 5 enters the PCA as 5 copies; its components are read at one copy
    m1.text(0.0, 0.93, 'replicated m times', ha='left', va='center', fontsize=6.5, color=NOTE)
    m1.scatter([0.09], [0.58], s=55, c=e1c, edgecolors='white', linewidths=0.3)
    m1.text(0.09, 0.40, 'kept cell\nm = 5', ha='center', va='top', fontsize=6.5)
    for k in range(5):
        m1.scatter([0.40 + 0.03 * k], [0.66 - 0.045 * k], s=30, c=e1c, edgecolors='white', linewidths=0.5,
                   zorder=3 + k)
    m1.text(0.46, 0.40, '5 copies', ha='center', va='top', fontsize=6.5)
    m1.add_patch(FancyBboxPatch((0.74, 0.49), 0.22, 0.18, boxstyle='round,pad=0.01', fc='0.93', ec='0.5', lw=0.5))
    m1.text(0.85, 0.58, 'PCA', ha='center', va='center', fontsize=6.5)
    m1.text(0.85, 0.40, 'read at\none copy', ha='center', va='top', fontsize=6.5)
    for x0, x1 in ((0.18, 0.33), (0.58, 0.72)):
        m1.annotate('', xy=(x1, 0.58), xytext=(x0, 0.58),
                    arrowprops=dict(arrowstyle='-|>', lw=0.6, color='0.3', mutation_scale=6))
    # (ii) a neighbour list, nearest first, cut where the summed weight reaches k - 1 = 14
    mj = [1, 5, 1, 1, 5, 1, 1, 1]
    cum = np.cumsum(mj)
    side, gap, x0 = 0.098, 0.02, 0.06
    hs = side * 1.3 / 1.16        # square on the page
    m2.text(0.0, 0.93, 'nearest first', ha='left', va='center', fontsize=6.5, color=NOTE)
    m2.text(0.0, 0.55 + hs / 2, 'm', ha='left', va='center', fontsize=6.5, color=NOTE)
    m2.text(0.0, 0.47, 'Σ', ha='left', va='top', fontsize=6.5, color=NOTE)
    for i, m in enumerate(mj):
        x = x0 + i * (side + gap)
        cut = i >= 6
        m2.add_patch(Rectangle((x, 0.55), side, hs, fc=(e1c if m == 5 else '0.85'), ec='white', lw=0.4,
                               alpha=0.3 if cut else 1.0))
        m2.text(x + side / 2, 0.55 + hs / 2, str(m), ha='center', va='center', fontsize=6.5,
                color=('white' if m == 5 else 'k'), alpha=0.35 if cut else 1.0)
        if not cut:
            m2.text(x + side / 2, 0.47, str(cum[i]), ha='center', va='top', fontsize=6.5, color=NOTE)
    xc = x0 + 6 * (side + gap) - gap / 2
    m2.plot([xc, xc], [0.40, 0.55 + hs + 0.06], color='k', lw=0.9)
    m2.text(0.0, 0.25, 'cut where Σm reaches k − 1 = 14;\nan unweighted list keeps 14 cells',
            ha='left', va='top', fontsize=6.5)
    # (iii) the walk from cell i moves to a joined neighbour j with probability proportional to m_j
    m3.text(0.0, 0.93, 'moves in proportion to weight', ha='left', va='center', fontsize=6.5, color=NOTE)
    xi, yi = 0.10, 0.52
    m3.scatter([xi], [yi], s=16, c=POP['mid'], edgecolors='0.3', linewidths=0.4, zorder=3)
    m3.text(xi, yi - 0.08, r'$i$', ha='center', va='top', fontsize=7)
    for x, y, m in ((0.66, 0.78, 1), (0.66, 0.52, 1), (0.66, 0.22, 5)):
        m3.scatter([x], [y], s=16 * m, c=(e1c if m == 5 else POP['mid']), edgecolors='white', linewidths=0.3,
                   zorder=3)
        m3.annotate('', xy=(x - (0.06 if m == 5 else 0.035), y), xytext=(xi + 0.03, yi),
                    arrowprops=dict(arrowstyle='-|>', lw=0.5 + 2.4 * m / 7, color='0.35',
                                    mutation_scale=5 + 3 * (m == 5), shrinkA=0, shrinkB=0))
        m3.text(x + 0.08, y, f'm = {m}', ha='left', va='center', fontsize=6.5)
    m3.text(0.28, 0.69, '1/7', ha='center', va='bottom', fontsize=6.5, color='0.2')
    m3.text(0.50, 0.555, '1/7', ha='center', va='bottom', fontsize=6.5, color='0.2')
    m3.text(0.33, 0.33, '5/7', ha='center', va='top', fontsize=6.5, color='0.2')
    m3.text(0.0, 0.08, r'$P_{ij} \propto m_j$', ha='left', va='center', fontsize=7)

    # (b) the shift C and the noise N of one draw, and the two ratios
    letter(fig, 4.45, 1.62, 'b')
    b = axes_in(fig, 4.95, 1.86, 2.15, 0.78)
    title(b, 'Shift and noise of one draw')
    p = 0.58
    rows = {'GA': (2, 0.38, [-0.03, -0.018, -0.006, 0.006, 0.018, 0.03]),
            'GA-w': (1, 0.585, [-0.105, -0.06, -0.02, 0.025, 0.065, 0.095]),
            'twin': (0, 0.575, [-0.024, -0.014, -0.005, 0.005, 0.014, 0.024])}
    for e, (y, mu, d) in rows.items():
        b.scatter(mu + np.array(d), np.full(6, y), s=10, c=COL[e], edgecolors='white', linewidths=0.3, zorder=3)
        b.plot([mu], [y], marker='|', ms=7, mew=1.0, color='k', zorder=4)
    b.axvline(p, color='k', lw=0.7, zorder=1)
    b.text(p + 0.012, 2.72, 'full answer p', ha='left', va='center', fontsize=6.5)
    b.annotate('', xy=(0.38, 2.42), xytext=(p, 2.42),
               arrowprops=dict(arrowstyle='-|>', lw=0.7, color='k', mutation_scale=6, shrinkA=0, shrinkB=0))
    b.text(0.26, 2.42, 'shift C', ha='right', va='center', fontsize=6.5)
    lo, hi = 0.585 - 0.085, 0.585 + 0.085
    b.plot([lo, lo, hi, hi], [0.66, 0.56, 0.56, 0.66], color='k', lw=0.6)
    b.text(hi + 0.02, 0.62, 'noise N', ha='left', va='center', fontsize=6.5)
    b.set_xlim(0.12, 1.0)
    b.set_ylim(-0.45, 2.95)
    b.set_yticks([2, 1, 0])
    b.set_yticklabels(['GA', 'GA-w', 'twin'])
    for lab, e in zip(b.get_yticklabels(), ['GA', 'GA-w', 'twin']):
        lab.set_color(COL[e])
    b.set_xticks([])
    b.set_xlabel('share of E1 at one scored cell; dots: draws', fontsize=6.5)
    lines = [r'mean over draws of $\|\Delta_r\|^2$ = $C$ + $N$',
             r'$e_S$ = [$C$(GA-w) $-$ $C$(twin)] / [$C$(GA) $-$ $C$(twin)]',
             r'$q$ = [$N$(GA-w) $-$ $N$(GA)] / [$C$(GA) $-$ $C$(GA-w)]']
    for i, s in enumerate(lines):
        text_in(fig, 4.62, 2.93 + 0.165 * i, s, ha='left', va='top', fontsize=6.5)

    # (c) mean total variation of one draw from the full answer, per dataset
    letter(fig, 0.02, 3.40, 'c')
    c = axes_in(fig, 0.55, 3.62, 6.55, 1.70)
    title(c, "Change of one draw's fate shares from the full snapshot's")
    off = {'GA': -0.27, 'GA-w': 0.0, 'twin': 0.27}
    for i, ds in enumerate(ORDER):
        groups = conf.raw('datasets', ds, 'A', 'groups')
        fates = list(groups)
        is_open = ds in ('crest', 'rodriguez')
        for e in ('GA', 'GA-w', 'twin'):
            vals = [conf.get('Fig1', 'c', f'{NAME[ds]}, {e}, fate {f}: TV of one draw (dot)', 'datasets', ds, 'A',
                             'groups', f, e, 'tv_one_draw') for f in fates]
            mean = float(np.mean(vals))
            record('Fig1', 'c', f'{NAME[ds]}, {e}: mean over {len(fates)} fates (bar)', mean, CONF,
                   f'mean over fates of datasets.{ds}.A.groups.*.{e}.tv_one_draw')
            x = i + off[e]
            c.bar(x, mean, width=0.25, color='white' if is_open else COL[e], edgecolor=COL[e],
                  linewidth=0.9 if is_open else 0, zorder=2)
            jit = np.linspace(-0.08, 0.08, len(vals)) if len(vals) > 1 else [0.0]
            c.scatter(x + np.asarray(jit), vals, s=3, c='k', linewidths=0, alpha=0.8, zorder=3)
    c.set_xticks(range(len(ORDER)))
    c.set_xticklabels([NAME[d] for d in ORDER])
    c.tick_params(axis='x', length=0)
    c.set_xlim(-0.55, len(ORDER) - 0.45)
    c.set_ylim(0, 0.33)
    c.set_ylabel('mean total variation')
    hand = [Patch(fc=COL['GA'], label='GA'), Patch(fc=COL['GA-w'], label='GA-w'),
            Patch(fc=COL['twin'], label='twin'),
            Line2D([], [], ls='', marker='o', ms=2, mfc='k', mec='k', label='one fate thinned; bar: mean of fates'),
            Patch(fc='white', ec='0.4', lw=0.8, label='open: CREST (guard failed), transplant (beside)')]
    c.legend(handles=hand, loc='upper left', ncol=5, bbox_to_anchor=(0.0, 1.0))
    save(fig, 'Fig1')


# ------------------------------------------------------------------------------------------------------- Figure 2
def fig2(conf, prep):
    fig = plt.figure(figsize=(W, 3.85))
    spec = [('e_S', 'S', 'Residual excess shift', r'$e_S$', (-0.16, 0.62), 'a', 1.20, 1.86),
            ('q', 'P', 'Added noise per shift removed', r'$q$', (-0.20, 1.23), 'b', 3.34, 1.73),
            ('loss', 'K', 'Loss of clonal skill', 'skill loss', (-0.45, 0.15), 'c', 5.38, 1.72)]
    exact_root = ('analyses', 'E1|GA')
    exact_ids = prep.raw(*exact_root, 'counted')
    locked_ids = conf.raw('across_design_A', 'datasets')
    exact_summary, locked_summary = 7.5, 8.6
    configs = [
        (prep, exact_ids, -0.17, exact_summary, COL['GA-w'], 'o', 'Exact'),
        (conf, locked_ids, 0.17, locked_summary, '0.28', 's', 'Locked approximate'),
    ]
    for key, rk, ttl, xl, xlim, panel, x, width in spec:
        ax = axes_in(fig, x, 0.52, width, 2.72)
        letter(fig, x - 0.22, 0.25, panel)
        title(ax, ttl)
        ax.axvline(0, **ZERO)
        limits = {'S': RULE_S, 'P': (RULE_P,), 'K': RULE_K}
        for limit in limits[rk]:
            ax.axvline(limit, **RULE)
            rule('Fig2', panel, f'rule limit {limit}', limit, f'rule {rk}')
        for src, ids, dy, y_mean, colour, marker, label in configs:
            for i, ds in enumerate(ORDER):
                prefix = (*exact_root, 'datasets', ds, key) if src is prep else ('datasets', ds, 'A', 'GA-w', key)
                mark = f'{label}, {NAME[ds]}, {key}'
                value = src.get('Fig2', panel, mark, *prefix, 'value')
                lower = src.get('Fig2', panel, mark + ', 95% lower', *prefix, 'ci95', 0)
                upper = src.get('Fig2', panel, mark + ', 95% upper', *prefix, 'ci95', 1)
                ax.plot([lower, upper], [i + dy] * 2, color=colour, lw=0.85, solid_capstyle='butt')
                ax.plot(value, i + dy, marker=marker, ms=3.6, mec=colour, mew=0.8,
                        mfc=colour if ds in ids else 'white', zorder=3)
            prefix = (*exact_root, 'across', rk) if src is prep else ('across_design_A', rk)
            val = src.get('Fig2', panel, f'{label}, mean {key}', *prefix, 'mean')
            upper = src.get('Fig2', panel, f'{label}, one-sided 95% upper', *prefix, 'upper')
            one_sided(ax, val, y_mean, upper, color=colour)
            ax.plot(val, y_mean, marker=marker, color=colour, ms=4)
            gap = 0.02 * (xlim[1] - xlim[0])
            pos, align = (val - gap, 'right') if rk == 'K' else (upper + gap, 'left')
            ax.text(pos, y_mean, f'{fmt(val)} [{fmt(upper)}]', color=colour, va='center', ha=align, fontsize=6.2)
        ax.axhline(6.75, lw=0.5, color='0.8')
        ax.set_xlim(*xlim)
        ax.set_ylim(9.25, -0.7)
        ax.set_yticks([*range(len(ORDER)), exact_summary, locked_summary])
        ax.set_yticklabels([*(NAME[d] for d in ORDER), f'Exact mean (n = {len(exact_ids)})',
                            f'Locked mean (n = {len(locked_ids)})'] if panel == 'a' else [])
        if panel != 'a':
            ax.tick_params(axis='y', length=0)
        ax.set_xlabel(xl)
    handles = [Line2D([], [], marker=marker, color=colour, lw=0.9, ms=4, label=label)
               for _, _, _, _, colour, marker, label in configs]
    handles.append(Line2D([], [], **{k: v for k, v in RULE.items() if k != 'zorder'}, label='Protocol limits'))
    fig.legend(handles=handles, loc='upper center', ncol=3, bbox_to_anchor=(0.54, 1.0), fontsize=7)
    text_in(fig, 1.20, 3.69, 'Open marks fall outside their cohort mean. Brackets give one-sided 95% upper limits.',
            fontsize=6.5, va='center', color=NOTE)
    save(fig, 'Fig2')


# ------------------------------------------------------------------------------------------------------- Figure 3
FIG3_ROWS = [('E1', None, [('E1|GA', 'exact neighbours')]),
             ('E2', 'retention varied',
              [('E2_0.5|GA', 'weights 0.5 × true'), ('E2_0.75|GA', 'weights 0.75 × true'),
               ('E2_1.25|GA', 'weights 1.25 × true'), ('E2_1.5|GA', 'weights 1.5 × true')]),
             ('E13', 'fixed retention',
              [('E13_0.5|GA', 'weights 0.5 × true'), ('E13_0.75|GA', 'weights 0.75 × true'),
               ('E13_1.0|GA', 'weights 1.0 × true'), ('E13_1.25|GA', 'weights 1.25 × true'),
               ('E13_1.5|GA', 'weights 1.5 × true')]),
             ('E3', None, [('E3_0.1|GA', 'f = 0.1, weights 10'), ('E3_0.5|GA', 'f = 0.5, weights 2')]),
             ('E4', None, [('E4_0.9|GA', 'purity 0.9'), ('E4_0.8|GA', 'purity 0.8')]),
             ('E5', None, [('E5_0.25_label|GA', 'gate +25%, by label'), ('E5_0.25_gate|GA', 'gate +25%, by gate'),
                           ('E5_0.5_label|GA', 'gate +50%, by label'), ('E5_0.5_gate|GA', 'gate +50%, by gate')]),
             ('E11', None, [('E11|GA', 'genes on kept cells')])]


def fig3(prep):
    FH = 3.95
    fig = plt.figure(figsize=(W, FH))
    ys, labels, keys, groups = [], [], [], []
    y = 0.0
    for g, sub, rows in FIG3_ROWS:
        start = y
        for k, lab in rows:
            ys.append(y)
            labels.append(lab)
            keys.append(k)
            y += 1
        groups.append((g, sub, start, y - 1))
        y += 0.5
    ymax = ys[-1]
    spec = [('S', r'$e_S$, mean and one-sided 95% upper limit', 'Share of the shift left', 'a',
             [(RULE_S[0], 'rule S: mean ≤ 0.25'), (RULE_S[1], 'rule S: upper limit < 0.5')], (-0.02, 0.56),
             1.85, 2.42),
            ('P', r'$q$, mean and one-sided 95% upper limit', 'Noise per shift removed', 'b',
             [(RULE_P, 'rule P: upper limit < 1')], (0.0, 1.08), 4.62, 2.48)]
    for rk, xl, ttl, L, lims, xlim, x, w in spec:
        ax = axes_in(fig, x, 0.27, w, 3.30)
        letter(fig, 0.02 if L == 'a' else x - 0.22, 0.03, L)
        title(ax, ttl)
        if rk == 'S':
            ax.axvline(0, **ZERO)
        tr = blend(ax.transData, ax.transAxes)
        for xv, lab in lims:
            ax.axvline(xv, **RULE)
            rule('Fig3', L, f'rule limit {xv}', xv, f'rule {rk}')
            ax.text(xv + 0.012 * (xlim[1] - xlim[0]), 0.985, lab, transform=tr, rotation=90, ha='left', va='top',
                    fontsize=6, color=NOTE)
        for yy, k, lab in zip(ys, keys, labels):
            mu = prep.get('Fig3', L, f'{k}: mean of 6', 'analyses', k, 'across', rk, 'mean')
            up = prep.get('Fig3', L, f'{k}: one-sided 95% upper', 'analyses', k, 'across', rk, 'upper')
            n_counted = len(prep.raw('analyses', k, 'across', 'datasets'))
            assert n_counted == 6, (k, n_counted)
            one_sided(ax, mu, yy, up, color=COL['GA-w'])
            ax.plot([mu], [yy], marker='o', ms=4, color=COL['GA-w'], zorder=5)
        ax.set_xlim(*xlim)
        ax.set_ylim(ymax + 0.6, -0.6)
        ax.set_yticks(ys)
        ax.set_yticklabels(labels if L == 'a' else [])
        if L != 'a':
            ax.tick_params(axis='y', length=0)
        ax.set_xlabel(xl)
        if L == 'a':
            trg = blend(ax.transAxes, ax.transData)
            xt, xb = (0.14 - x) / w, (0.09 - x) / w     # group label and its bar, 0.14 and 0.09 in from the edge
            for g, sub, y0, y1 in groups:
                ym = (y0 + y1) / 2
                ax.text(xt, ym, g, transform=trg, ha='left', va='bottom' if sub else 'center', fontsize=7,
                        fontweight='bold')
                if sub:
                    ax.text(xt, ym + 0.15, sub, transform=trg, ha='left', va='top', fontsize=6, color=NOTE)
                ax.plot([xb, xb], [y0 - 0.3, y1 + 0.3], transform=trg, color='0.5', lw=0.6, clip_on=False)
    save(fig, 'Fig3')


# ------------------------------------------------------------------------------------------------------- Figure 4
def strip(ax, prep, fig, panel, analyses, key, ticklabels, xs=None):
    """Bars: the mean over the counted datasets, hatched up to its one-sided 95% upper limit; points: datasets with
    their 95% intervals, open where a dataset is not counted in the mean. xs: the bars' positions (default 0, 1, ...)."""
    rk = {'e_S': 'S', 'q': 'P'}[key]
    dod = np.linspace(-0.3, 0.3, len(ORDER))
    xs = list(range(len(analyses))) if xs is None else list(xs)
    for i, an in zip(xs, analyses):
        mu = prep.get(fig, panel, f'{an}: {key}, mean over counted (bar)', 'analyses', an, 'across', rk, 'mean')
        up = prep.get(fig, panel, f'{an}: {key}, one-sided 95% upper (hatched)', 'analyses', an, 'across', rk,
                      'upper')
        counted = prep.raw('analyses', an, 'across', 'datasets')
        record(fig, panel, f'{an}: datasets in the mean', len(counted), PREP, f'analyses."{an}".across.datasets')
        ax.bar(i, mu, width=0.8, color='0.88', edgecolor='0.55', linewidth=0.5, zorder=1)
        ax.bar(i, up - mu, bottom=mu, width=0.8, color='none', edgecolor='0.45', linewidth=0.5, hatch='//////',
               zorder=1)
        for j, ds in enumerate(ORDER):
            d = prep.raw('analyses', an, 'datasets', ds)
            if 'missing' in d:
                continue
            v = prep.get(fig, panel, f'{an}: {NAME[ds]} {key}', 'analyses', an, 'datasets', ds, key, 'value')
            lo = prep.get(fig, panel, f'{an}: {NAME[ds]} {key}, 95% lower', 'analyses', an, 'datasets', ds, key,
                          'ci95', 0)
            hi = prep.get(fig, panel, f'{an}: {NAME[ds]} {key}, 95% upper', 'analyses', an, 'datasets', ds, key,
                          'ci95', 1)
            is_open = ds not in counted
            x = i + dod[j]
            ax.plot([x, x], [lo, hi], color=DSCOL[ds], lw=0.7, zorder=3, solid_capstyle='butt')
            ax.plot([x], [v], marker=MARK[ds], ms=3.4, mew=0.7, mec=DSCOL[ds],
                    mfc='white' if is_open else DSCOL[ds], zorder=4)
    ax.set_xticks(xs)
    ax.set_xticklabels(ticklabels)
    ax.set_xlim(xs[0] - 0.55, xs[-1] + 0.55)
    ax.tick_params(axis='x', length=0)


def rule_line_h(ax, fig, panel, rk, yv, lab=None, x=0.99, ha='right'):
    ax.axhline(yv, **RULE)
    rule(fig, panel, f'rule limit {yv}', yv, f'rule {rk}')
    if lab:
        ax.text(x, yv, lab, transform=blend(ax.transAxes, ax.transData), ha=ha, va='bottom', fontsize=6, color=NOTE)


def fig4(prep, common):
    FH = 7.32
    fig = plt.figure(figsize=(W, FH))
    fam = ['E1|GA', 'E1|CR-CK', 'E1|CR-PT']
    famlab = ['GA', 'CellRank\nconnectivity', 'CellRank\npseudotime']
    a1 = axes_in(fig, 0.47, 0.27, 1.85, 1.78)
    a2 = axes_in(fig, 2.74, 0.27, 1.85, 1.78)
    b = axes_in(fig, 0.47, 2.80, 6.66, 1.72)
    letter(fig, 0.02, 0.03, 'a')
    letter(fig, 0.02, 2.56, 'b')
    title(a1, 'Shift left, per kernel')
    title(a2, 'Noise per shift removed, per kernel')
    title(b, 'Excess squared shift left, relative to each family’s full graph and twin')
    for ax in (a1, a2, b):
        ax.axhline(0, **ZERO)
    strip(a1, prep, 'Fig4', 'a', fam, 'e_S', famlab)
    rule_line_h(a1, 'Fig4', 'a', 'S', RULE_S[0], 'rule S: mean ≤ 0.25', x=0.5, ha='center')
    rule_line_h(a1, 'Fig4', 'a', 'S', RULE_S[1], 'rule S: upper limit < 0.5', x=0.5, ha='center')
    a1.set_ylim(-0.42, 0.6)
    a1.set_ylabel(r'$e_S$')
    strip(a2, prep, 'Fig4', 'a', fam, 'q', famlab)
    rule_line_h(a2, 'Fig4', 'a', 'P', RULE_P, 'rule P: upper limit < 1', x=0.02, ha='left')
    a2.set_ylim(-0.12, 1.32)
    a2.set_ylabel(r'$q$')
    # (b) the full lattice of where the weights enter, then target-measure diffusion (E15), set apart
    pl = ['E9_pca|GA', 'E9_lists|GA', 'E12_pca_lists|GA', 'E9_walk|GA', 'E12_walk_pca|GA', 'E12_walk_lists|GA',
          'E1|GA', 'E15|TMD']
    pll = ['components\nonly', 'lists\nonly', 'components\n+ lists', 'walk\nonly', 'walk +\ncomponents',
           'walk +\nlists', 'all\nthree', 'reweighted\ndiffusion (TMD)']
    strip(b, prep, 'Fig4', 'b', pl, 'e_S', pll, xs=[0, 1, 2, 3, 4, 5, 6, 7.4])
    rule_line_h(b, 'Fig4', 'b', 'S', RULE_S[0])
    rule_line_h(b, 'Fig4', 'b', 'S', RULE_S[1])
    b.text(4.5, RULE_S[1], 'rule S: 0.25, 0.5', ha='center', va='bottom', fontsize=6, color=NOTE)
    b.axhline(1, ls='-', lw=0.6, color='0.45', zorder=0)
    b.text(0.99, 1.0, 'no shift removed', transform=blend(b.transAxes, b.transData), ha='right', va='bottom',
           fontsize=6, color=NOTE)
    b.set_ylim(-0.15, 3.6)
    b.set_ylabel(r'$e_S$')
    hand = [Line2D([], [], ls='', marker=MARK[d], ms=3.6, mew=0.7, mec=DSCOL[d],
                   mfc='white' if d == 'rodriguez' else DSCOL[d], label=NAME[d]) for d in ORDER]
    fig.legend(handles=hand, loc='upper left', bbox_to_anchor=(4.85 / W, 1 - 0.30 / FH), ncol=2,
               handletextpad=0.25, columnspacing=1.0, borderaxespad=0.0)
    fig.legend(handles=[Patch(fc='0.88', ec='0.55', lw=0.5, label='mean of counted datasets'),
                        Patch(fc='white', ec='0.45', lw=0.5, hatch='//////', label='to its one-sided 95% upper limit')],
               loc='upper left', bbox_to_anchor=(4.85 / W, 1 - 0.98 / FH), ncol=1, handletextpad=0.4,
               borderaxespad=0.0)
    for i, s in enumerate(['Points: datasets, with 95% intervals.', 'Open points are not counted in the mean:',
                           'the transplant dataset (reported beside) and,',
                           'under the pseudotime kernel, CREST (guard failed).']):
        text_in(fig, 4.87, 1.42 + 0.115 * i, s, ha='left', va='top', fontsize=6, color=NOTE)
    letter(fig, 0.02, 5.07, 'c')
    c = axes_in(fig, 1.19, 5.36, 5.79, 1.52)
    title(c, 'Difference in raw Brier error against the same observed clonal outcomes')
    datasets = list(common.raw('datasets'))
    for y, ds in enumerate(datasets):
        val = common.get('Fig4', 'c', NAME[ds], 'datasets', ds, 'brier_GAw_minus_TMDw')
        lo, hi = [common.get('Fig4', 'c', f'{NAME[ds]} interval {i}', 'datasets', ds,
                             'paired_clone_ci95', i) for i in range(2)]
        c.plot([lo, hi], [y, y], color=DSCOL[ds], lw=1)
        c.plot(val, y, marker=MARK[ds], color=DSCOL[ds], ms=4)
    avg = common.get('Fig4', 'c', 'Equal-dataset mean', 'equal_dataset_mean', 'brier_GAw_minus_TMDw')
    c.plot(avg, len(datasets), marker='D', color='0.2', ms=4)
    c.axvline(0, **ZERO)
    c.set_yticks(range(len(datasets) + 1), [NAME[d] for d in datasets] + ['Equal-dataset mean'])
    c.set_ylim(len(datasets) + 0.5, -0.5)
    c.set_xlabel('Weighted graph absorption minus weighted target-measure diffusion')
    save(fig, 'Fig4')


# ------------------------------------------------------------------------------------------------------- Figure 5
def fig5(e10, e10f, e7b):
    FH = 2.56
    fig = plt.figure(figsize=(W, FH))
    a = axes_in(fig, 0.55, 0.27, 3.05, 1.98)
    b = axes_in(fig, 4.32, 0.27, 1.85, 1.66)
    bs = axes_in(fig, 4.32, 1.99, 1.85, 0.14)     # the strip for a negative q-hat, below the log axes
    letter(fig, 0.02, 0.03, 'a')
    letter(fig, 3.84, 0.03, 'b')
    title(a, 'Calibration in the large after thinning')
    title(b, 'Re-thinning underperformed the baseline')

    # (a) mean estimated minus mean observed share over clones, per fate: GA and GA-w on the thinned sample, and GA on
    # the full (unthinned) snapshot, the answer that GA-w aims at
    UNTH = dict(color='0.8', edgecolor='0.3', linewidth=0.5)
    sets = [('cordblood', 'Mast cell', ['Mast cell', 'Monocyte', 'DC'], 'cord blood, mast cells thinned'),
            ('ctm_iep', 'reprogramming', ['reprogramming', 'dead-end'], 'iEP, reprogramming thinned')]
    fate_lab = {'Mast cell': 'mast cell', 'Monocyte': 'monocyte', 'DC': 'DC', 'reprogramming': 'reprogramming',
                'dead-end': 'dead-end'}
    a.axhline(0, color='0.4', lw=0.6, zorder=1)
    x = 0.0
    ticks, tlab = [], []
    tr = blend(a.transData, a.transAxes)
    for ds, thinned, fates, glab in sets:
        x_start = x
        for f in fates:
            for e, dx in (('GA', -0.31), ('GA-w', 0.0)):
                v = e10.get('Fig5', 'a', f'{NAME[ds]}, {thinned} thinned: {e} bias, {f}', ds, thinned, e,
                            'bias_by_fate', f)
                a.bar(x + dx, v, width=0.29, color=COL[e], zorder=2)
            v = e10f.get('Fig5', 'a', f'{NAME[ds]}, unthinned: GA bias, {f}', ds, 'bias_by_fate', f)
            a.bar(x + 0.31, v, width=0.29, zorder=2, **UNTH)
            ticks.append(x)
            tlab.append(fate_lab[f] + ('\n(thinned)' if f == thinned else ''))
            x += 1.2
        mid = (x_start + x - 1.2) / 2
        sk = {e: e10.get('Fig5', 'a', f'{NAME[ds]}, {thinned} thinned: skill {e}', ds, thinned, 'skill', e)
              for e in ('GA', 'GA-w')}
        sk_full = e10f.get('Fig5', 'a', f'{NAME[ds]}, unthinned: skill GA', ds, 'skill')
        txt = (f'skill: GA {fmt(sk["GA"], plus=sk["GA"] > 0)}, GA-w {fmt(sk["GA-w"], plus=sk["GA-w"] > 0)},\n'
               f'unthinned {fmt(sk_full, plus=sk_full > 0)}')
        record('Fig5', 'a', f'printed: "{txt}"'.replace('\n', ' '), f'{sk["GA"]!r}; {sk["GA-w"]!r}; {sk_full!r}',
               f'{E10}; {E10F}', f'{jpath([ds, thinned, "skill", "GA"])}; {jpath([ds, thinned, "skill", "GA-w"])}; '
               f'{E10F}: {jpath([ds, "skill"])}')
        a.text(mid, 0.985, glab, transform=tr, ha='center', va='top', fontsize=6.5)
        a.text(mid, 0.905, txt, transform=tr, ha='center', va='top', fontsize=6.5, color=NOTE, linespacing=1.15)
        x += 0.4
    a.set_xticks(ticks)
    a.set_xticklabels(tlab)
    a.tick_params(axis='x', length=0)
    a.set_xlim(-0.55, ticks[-1] + 0.85)
    a.set_ylim(-0.52, 0.88)
    a.set_ylabel('mean estimated − observed share')
    a.legend(handles=[Patch(fc=COL['GA'], label='GA'), Patch(fc=COL['GA-w'], label='GA-w'),
                      Patch(fc=UNTH['color'], ec=UNTH['edgecolor'], lw=UNTH['linewidth'], label='GA, unthinned')],
             loc='lower right', ncol=1)

    # (b) q-hat from re-thinning one sample (the first draw) against q measured against the full data on draws 2-6,
    # which did not enter q-hat (E7b)
    pts, undefined_harmful = [], []
    for i, r in enumerate(e7b.raw('fates')):
        q, qh = r['q_draws_1_5'], r['q_hat']
        lab = f'{NAME[r["dataset"]]}, {r["fate"]}'
        if np.isfinite(q) and q >= 1 and not np.isfinite(qh):
            undefined_harmful.append(lab)
        if not (np.isfinite(q) and np.isfinite(qh)):
            continue
        e7b.get('Fig5', 'b', f'{lab}: q on draws 2-6', 'fates', i, 'q_draws_1_5')
        e7b.get('Fig5', 'b', f'{lab}: q_hat' + (' (negative: drawn in the strip below)' if qh <= 0 else ''),
                'fates', i, 'q_hat')
        pts.append((r['dataset'], q, qh))
    n_both = e7b.get('Fig5', 'b', 'fates with both q and q_hat', 'all', 'n')
    assert len(pts) == n_both, (len(pts), n_both)
    XL, YL = (3e-3, 6.0), (5e-5, 100.0)
    for ax in (b, bs):
        ax.set_xscale('log')
        ax.set_xlim(*XL)
    b.set_yscale('log')
    b.set_ylim(*YL)
    for ds in [d for d in ORDER if d != 'rodriguez']:
        P = [(q, qh) for d, q, qh in pts if d == ds]
        pos = [(q, qh) for q, qh in P if qh > 0]
        neg = [q for q, qh in P if qh <= 0]
        b.scatter(*zip(*pos), s=13, marker=MARK[ds], c=DSCOL[ds], edgecolors='white', linewidths=0.3, zorder=3,
                  alpha=0.8, label=NAME[ds])
        if neg:
            bs.scatter(neg, [0.5] * len(neg), s=13, marker=MARK[ds], c=DSCOL[ds], edgecolors='white',
                       linewidths=0.3, zorder=3)
    b.axvline(1.0, **RULE)
    b.axhline(1.0, **RULE)
    bs.axvline(1.0, **RULE)
    for lab in ('line at q = 1', 'line at q_hat = 1'):
        record('Fig5', 'b', lab, 1.0, 'manuscript_bmc/DRAFT_v1.md', 'Figure 5 legend: "lines at 1" (Eq. 5: q < 1 '
               'means one GA-w draw is nearer to the full answer than one GA draw)')
    b.set_xticklabels([])
    b.tick_params(axis='x', which='both', labelbottom=False)
    bs.set_ylim(0, 1)
    bs.set_yticks([0.5])
    bs.set_yticklabels([r'$\hat{q}$ < 0'])
    bs.tick_params(axis='y', length=0)
    bs.spines['left'].set_visible(False)
    bs.set_xlabel(r'$q$ on draws 2–6, against the full data')
    b.set_ylabel(r'$\hat{q}$, from re-thinning one sample')
    # quadrant counts, checked against e7b's own summary (adverse: the fates with q >= 1; alarms: q-hat >= 1)
    tl = sum(1 for _, q, qh in pts if q < 1 and qh >= 1)
    tr_ = sum(1 for _, q, qh in pts if q >= 1 and qh >= 1)
    bl = sum(1 for _, q, qh in pts if q < 1 and qh < 1)
    br = sum(1 for _, q, qh in pts if q >= 1 and qh < 1)
    adv, alarms = e7b.raw('adverse'), e7b.raw('alarms')
    assert (tr_, br, len(undefined_harmful)) == (adv['flagged'], adv['missed'], adv['undefined']), adv
    assert adv['n'] == tr_ + br + len(undefined_harmful) and (tl, tl + tr_) == (alarms['false'], alarms['n'])
    for lab, cnt, path, xx, yy, ha, va in (
            ('false alarms', tl, 'alarms.false', 3.5e-3, 80, 'left', 'top'),
            ('no alarm', bl, 'count over fates[*] with q < 1 and q_hat < 1, both defined', 3.5e-3, 3e-3, 'left',
             'center'),
            ('flagged', tr_, 'adverse.flagged', 5.6, 80, 'right', 'top'),
            ('missed', br, 'adverse.missed', 5.6, 7e-5, 'right', 'bottom')):
        s = f'{lab}: {cnt}'
        b.text(xx, yy, s, ha=ha, va=va, fontsize=6, color=NOTE)
        record('Fig5', 'b', f'printed: "{s}"', cnt, E7B, path)
    rho = e7b.get('Fig5', 'b', 'Spearman rho over the 34 fates', 'all', 'spearman')
    lo = e7b.get('Fig5', 'b', 'Spearman rho, 95% interval over a bootstrap of datasets: lower',
                 'spearman_bootstrap_over_datasets', 0)
    hi = e7b.get('Fig5', 'b', 'Spearman rho, 95% interval over a bootstrap of datasets: upper',
                 'spearman_bootstrap_over_datasets', 1)
    agr = e7b.get('Fig5', 'b', 'agreement on q < 1', 'all', 'agreement')
    baseline = e7b.get('Fig5', 'b', 'agreement for always predicting benefit', 'all', 'always_helps')
    assert abs(agr - (bl + tr_) / len(pts)) < 1e-12
    assert abs(baseline - (bl + tl) / len(pts)) < 1e-12
    from scipy.stats import spearmanr
    rho_pts = spearmanr([q for _, q, _ in pts], [qh for _, _, qh in pts])[0]
    assert abs(rho_pts - rho) < 1e-9, (rho_pts, rho)      # the printed rho is that of the points drawn
    stats = [rf'{len(pts)} fates', rf'Spearman $\rho$ = {rho:.2f}', f'95% interval {lo:.2f}–{hi:.2f}',
             '(bootstrap of datasets)', f'Diagnostic: {bl + tr_}/{len(pts)} correct',
             f'Always benefit: {bl + tl}/{len(pts)}',
             rf'$q$ ≥ 1, $\hat{{q}}$ undefined: {len(undefined_harmful)}']
    record('Fig5', 'b', f'printed: Spearman rho = {rho:.2f}, 95% interval {lo:.2f}-{hi:.2f}', f'{rho!r}; {lo!r}; '
           f'{hi!r}', E7B, 'all.spearman; spearman_bootstrap_over_datasets[0]; spearman_bootstrap_over_datasets[1]')
    record('Fig5', 'b', 'printed: diagnostic correct', bl + tr_, E7B, 'all.n × all.agreement')
    record('Fig5', 'b', 'printed: always benefit correct', bl + tl, E7B, 'all.n × all.always_helps')
    record('Fig5', 'b', f'printed: "{len(pts)} fates"', len(pts), E7B, 'all.n')
    record('Fig5', 'b', f'printed: "q >= 1, q_hat undefined: {len(undefined_harmful)}" '
           f'({"; ".join(undefined_harmful)})', adv['undefined'], E7B, 'adverse.undefined')
    for i, s in enumerate(stats):
        text_in(fig, 6.27, 1.22 + 0.13 * i, s, ha='left', va='top', fontsize=6, color=NOTE)
    b.legend(loc='upper left', bbox_to_anchor=(1.03, 1.0), handletextpad=0.2, borderaxespad=0.0)
    save(fig, 'Fig5')


# ----------------------------------------------------------------------------------------------------------- main
def main():
    conf, prep, e7b, e10, e10f = Source(CONF), Source(PREP), Source(E7B), Source(E10), Source(E10F)
    fig1(conf)
    fig2(conf, prep)
    fig3(prep)
    fig4(prep, Source(COMMON))
    fig5(e10, e10f, e7b)
    with open(os.path.join(HERE, 'provenance.tsv'), 'w') as fh:
        fh.write('figure\tpanel\tlabel\tvalue\tfile\tjson_path\n')
        for fig, panel, label, value, file, path in PROV:
            fh.write('\t'.join([fig, panel, label, repr(value) if isinstance(value, float) else str(value),
                                file, path]) + '\n')
    print(f'font: {FONT}; italic symbols: {ITALIC}; provenance rows: {len(PROV)}')


if __name__ == '__main__':
    main()
