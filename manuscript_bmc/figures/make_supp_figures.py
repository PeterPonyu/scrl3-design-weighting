#!/usr/bin/env python3
"""Generate Figures S1-S6 of Additional file 1 and one provenance TSV per figure.

Each panel is drawn from its record, and every plotted value is written to FigS<n>.provenance.tsv beside the
figure. Style, palette and type sizes come from make_figures.py (Arial 9 pt, titled panels, teal-led theme; colour
means dataset only, estimators and conditions are ink and greys).

Run:
    ../external-envs/env/matrix/bin/python -I make_supp_figures.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from statistics import mean, stdev

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_figures as MF  # noqa: E402  (rcParams, palette, helpers)

from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from scipy.stats import t as tdist  # noqa: E402

plt = MF.plt
blend = MF.blend
ROOT = MF.ROOT
W = MF.W
FS, FS_DENSE, FS_AX = MF.FS, MF.FS_DENSE, MF.FS_AX
INK, GREY_D, GREY_M, GREY_L, HAIR = MF.INK, MF.GREY_D, MF.GREY_M, MF.GREY_L, MF.HAIR
NAME, DSCOL, ORDER = MF.NAME, MF.DSCOL, MF.ORDER
SIX = ORDER[:6]

PREP = "results/prep/analysis.json"
CONF = "results/protocol/confirmation/analysis.json"
E16 = "results/prep/E16/analysis.json"
E17 = "results/prep/E17/analysis.json"
E14 = "results/prep/e14.json"
E7B = "results/prep/e7b.json"
COMMON = "review/2026-12-02-round3/common_outcomes.json"
TUBES = "review/2026-12-02-round3/library_concordance.json"
E19E = "results/prep/E19_entrants/analysis.json"
E20 = "results/prep/E20/analysis.json"
E21 = "results/prep/E21/analysis.json"
E22 = "results/prep/E22/analysis.json"
E22F = "results/prep/E22/forced_m1_check.json"
E23 = "results/prep/E23/analysis.json"
# Full-size snapshots: (analysis record, snapshot record, datasets). A later full-size record of further datasets is
# added here as one more entry with the same layout (settings.<weights>.common_fates.datasets.<ds>).
FULLSIZE = [("results/prep/E18/analysis.json", "results/prep/E18/snapshots.json", ("cordblood", "crest", "ctm_lsk", "cytokine")),
            ("results/prep/E24/analysis.json", "results/prep/E24/snapshots.json", ("invivo",)),
            ("results/prep/E26/analysis.json", "results/prep/E26/snapshots.json", ("ctm_iep",))]   # E26 (post hoc): iEP by conjugate gradients

UNIT = 0.150  # inches per strip row
RULE, ZERO, GRID = MF.RULE, MF.ZERO, MF.GRID


# ------------------------------------------------------------------------------------------------ helpers
def src(rel: str) -> MF.Source:
    s = MF.Source.__new__(MF.Source)
    s.rel = rel
    s.doc = json.loads((ROOT / rel).read_text(), parse_constant=lambda _: float("nan"))
    return s


def rec(fig: str, panel: str, label: str, value, file: str, path: str) -> None:
    MF.record(fig, panel, label, value, file, path)


def write_prov(name: str) -> None:
    with (HERE / f"{name}.provenance.tsv").open("w", encoding="utf-8") as fh:
        fh.write("figure\tpanel\tlabel\tvalue\tfile\tjson_path\n")
        for fig_id, panel, label, value, file_rel, path in MF.PROV:
            val = repr(value) if isinstance(value, float) else str(value)
            fh.write("\t".join([fig_id, panel, label, val, file_rel, path]) + "\n")
    MF.PROV.clear()


def save(fig, name: str, pad: float = 0.06) -> None:
    """MF.save with the page width kept and empty bands above and below the drawing cropped."""
    from matplotlib.transforms import Bbox
    MF.check_layout(fig, name)
    fig.canvas.draw()
    tb = fig.get_tightbbox(fig.canvas.get_renderer())
    fh = fig.get_figheight()
    box = Bbox.from_extents(0.0, max(0.0, tb.y0 - pad), W, min(fh, tb.y1 + pad))
    for ext in ("pdf", "png", "svg"):
        meta = {"CreationDate": None} if ext == "pdf" else ({"Date": None} if ext == "svg" else None)
        out = HERE / f"{name}.{ext}"
        fig.savefig(out, dpi=300, metadata=meta, bbox_inches=box)
        if ext == "svg":
            MF.clean_svg_fonts(out)
    plt.close(fig)


def upper_t(vals):
    m = mean(vals)
    return m, m + float(tdist.ppf(0.95, len(vals) - 1)) * stdev(vals) / math.sqrt(len(vals))


def strip_axes(fig, x, y, w, n, title=None, letter=None, letter_x=0.02, pad=MF.TITLE_PAD, row=UNIT, top_pad=0.45, bot_pad=0.45):
    """Axes for n rows (row 0 on top) at (x, y) inches; returns ax, its height in inches."""
    h = row * (n - 1 + top_pad + bot_pad)
    ax = MF.axes_in(fig, x, y, w, h)
    ax.set_ylim(n - 1 + bot_pad, -top_pad)
    ax.set_yticks([])
    ax.xaxis.grid(True, **GRID)
    ax.set_axisbelow(True)
    if title:
        MF.panel_title(ax, title, pad=pad)
    if letter:
        MF.letter_at(fig, ax, letter, x=letter_x, pad=pad)
    return ax, h


def labels_left(fig, ax, ys, texts, x_in, **kw):
    tr = blend(fig.dpi_scale_trans, ax.transData)
    for y, s in zip(ys, texts):
        ax.text(x_in, y, s, transform=tr, ha="left", va="center", clip_on=False, **kw)


def mark(ax, x, y, filled=True, color=INK, ms=4.4, marker="o", z=5):
    if filled:
        ax.plot([x], [y], marker=marker, ms=ms, mfc=color, mec="white", mew=0.4, zorder=z, ls="")
    else:
        ax.plot([x], [y], marker=marker, ms=ms - 0.4, mfc="white", mec=color, mew=0.9, zorder=z, ls="")


def dot_ul(ax, x, y, ul, filled=True, color=INK, xmax=None, label_clip=True, ms=4.4):
    """Mean with a one-sided bar to the 95% upper limit; values past xmax end in an arrowhead with their value."""
    if xmax is not None and x > xmax:
        ax.plot([xmax], [y], marker=">", ms=4.6, mfc=color if filled else "white", mec=color, mew=0.8, zorder=6, clip_on=False)
        if label_clip:
            ax.text(xmax - 0.035 * (ax.get_xlim()[1] - ax.get_xlim()[0]), y, f"{MF.fmt(x)} [{MF.fmt(ul)}]", ha="right",
                    va="center", fontsize=FS_DENSE, zorder=6)
        return
    end = min(ul, xmax) if xmax is not None else ul
    MF.one_sided(ax, x, y, end, color=color, lw=1.1, cap=0 if (xmax is not None and ul > xmax) else 4.0)
    if xmax is not None and ul > xmax:
        ax.plot([xmax], [y], marker=">", ms=3.6, mfc=color, mec=color, mew=0.6, zorder=6, clip_on=False)
    mark(ax, x, y, filled=filled, color=color, ms=ms)


def rule_lines(ax, values, labels=None, panel_is_right=False):
    tr = blend(ax.transData, ax.transAxes)
    for i, v in enumerate(values):
        ax.axvline(v, **RULE)
        if labels and labels[i]:
            ax.text(v, 1.0, labels[i], transform=tr, ha="center", va="bottom", fontsize=FS_DENSE)


def key_handles(items):
    hs = []
    for lab, kind in items:
        if kind == "filled":
            hs.append(Line2D([], [], ls="", marker="o", ms=4.4, mfc=INK, mec="white", mew=0.4, label=lab))
        elif kind == "open":
            hs.append(Line2D([], [], ls="", marker="o", ms=4.0, mfc="white", mec=INK, mew=0.9, label=lab))
        elif kind == "grey":
            hs.append(Line2D([], [], ls="", marker="o", ms=4.4, mfc=GREY_M, mec="white", mew=0.4, label=lab))
        elif kind == "ul":
            hs.append(Line2D([], [], color=INK, lw=1.1, marker="|", ms=4.0, markevery=[1], label=lab))
    return hs


# ------------------------------------------------------------------------------------------------ Figure S1
S1_GROUPS = [
    ("Reference (E1)", [("E1|GA", "f = 0.2, weight 5")]),
    ("CellRank 2 kernels (E6)", [("E1|CR-CK", "Connectivity"), ("E1|CR-PT", "Pseudotime")]),
    ("Weighted parts (E9, E12)", [("E9_pca|GA", "Components only"), ("E9_lists|GA", "Lists only"), ("E9_walk|GA", "Walk only"),
                                  ("E12_walk_pca|GA", "Walk and components"), ("E12_walk_lists|GA", "Walk and lists"),
                                  ("E12_pca_lists|GA", "Components and lists")]),
    ("Weight error, retention varied (E2)", [("E2_0.5|GA", "0.5×"), ("E2_0.75|GA", "0.75×"), ("E2_1.25|GA", "1.25×"),
                                             ("E2_1.5|GA", "1.5×")]),
    ("Weight error at f = 0.2 (E13)", [("E13_0.5|GA", "0.5×"), ("E13_0.75|GA", "0.75×"), ("E13_1.0|GA", "1×"),
                                       ("E13_1.25|GA", "1.25×"), ("E13_1.5|GA", "1.5×")]),
    ("Exact inclusion probabilities (E16)", [("E16", "Weight n/round(fn)")]),
    ("Retention (E3)", [("E3_0.1|GA", "f = 0.1, weight 10"), ("E3_0.5|GA", "f = 0.5, weight 2")]),
    ("Sort purity (E4)", [("E4_0.9|GA", "90%"), ("E4_0.8|GA", "80%")]),
    ("Gate with maturing cells (E5)", [("E5_0.25_label|GA", "+25%, weight by label"), ("E5_0.25_gate|GA", "+25%, weight by gate"),
                                       ("E5_0.5_label|GA", "+50%, weight by label"), ("E5_0.5_gate|GA", "+50%, weight by gate")]),
    ("Genes chosen on kept cells (E11)", [("E11|GA", "2,000 variable genes")]),
    ("Target-measure diffusion (E15)", [("E15|TMD", "TMD, weighted")]),
    ("24 draws per fate (E17)", [("E17|nominal", "Nominal weights"), ("E17|exact", "Exact weights")]),
]


def figS1() -> None:
    prep, e16, e17 = src(PREP), src(E16), src(E17)
    listed = {k for _, rows in S1_GROUPS for k, _ in rows}
    extra = [k for k, v in prep.raw("analyses").items() if "across" in v and k not in listed]
    assert not extra, f"analyses missing from Fig. S1: {extra}"
    ys, labels, keys, heads = [], [], [], []
    y = 0.0
    for gname, rows in S1_GROUPS:
        heads.append((y, gname))
        y += 0.95
        for k, lab in rows:
            ys.append(y)
            labels.append(lab)
            keys.append(k)
            y += 1.0
        y += 0.2
    n_lines = ys[-1] + 1.0
    top = 0.47
    ax_h = UNIT * (n_lines + 0.5)
    fh = round(top + ax_h + 0.45, 2)
    fig = plt.figure(figsize=(W, fh))

    def values(k):
        if k == "E16":
            root, s = ("variants", "exact", "across_six"), e16
        elif k.startswith("E17|"):
            root, s = ("settings", k.split("|")[1], "by_R", "24", "across_six"), e17
        else:
            root, s = ("analyses", k, "across"), prep
        n = len(s.raw(*root, "datasets"))
        out = {}
        for rk in "SPK":
            out[rk] = (s.get("FigS1", rk, f"{k}: {rk} mean over {n} datasets", *root, rk, "mean"),
                       s.get("FigS1", rk, f"{k}: {rk} one-sided 95% upper", *root, rk, "upper"))
        return out, n

    vals = {k: values(k) for k in keys}
    spec = [
        ("S", "a", r"$e_S$", (-0.06, 0.62), [MF.RULE_S[0], MF.RULE_S[1]], ["≤ 0.25", "UL < 0.5"], 2.30, 1.42),
        ("P", "b", r"$q$", (-0.12, 1.12), [MF.RULE_P], ["UL < 1"], 3.97, 1.30),
        ("K", "c", r"$K$", (-0.17, 0.115), [MF.RULE_K[0], MF.RULE_K[1]], [None, "≤ 0.01, UL < 0.02"], 5.50, 1.38),
    ]
    for rk, letter, xl, xlim, rules, rlabs, x0, w in spec:
        ax = MF.axes_in(fig, x0, top, w, ax_h)
        ax.set_xlim(*xlim)
        ax.set_ylim(n_lines - 0.5, -0.75)
        ax.set_yticks([])
        ax.xaxis.grid(True, **GRID)
        ax.set_axisbelow(True)
        title = {"S": "Residual excess shift", "P": "Added noise", "K": "Clonal skill loss"}[rk]
        MF.panel_title(ax, title, pad=MF.TITLE_PAD + 11.0)
        MF.letter_at(fig, ax, letter, x=0.02 if letter == "a" else x0 - 0.20, pad=MF.TITLE_PAD + 11.0)
        ax.axvline(0.0, **ZERO)
        rule_lines(ax, rules, rlabs)
        for v in rules:
            MF.rule("FigS1", rk, f"rule limit {v}", v, f"rule {rk}")
        for yy, k in zip(ys, keys):
            mu, ul = vals[k][0][rk]
            dot_ul(ax, mu, yy, ul, xmax=xlim[1])
        ax.set_xlabel(xl)
        if letter == "a":
            tr = blend(fig.dpi_scale_trans, ax.transData)
            for yy, h in heads:
                ax.text(0.02, yy, h, transform=tr, ha="left", va="center", clip_on=False)
            for yy, lab in zip(ys, labels):
                ax.text(0.17, yy, lab, transform=tr, ha="left", va="center", clip_on=False)
    save(fig, "FigS1")
    write_prov("FigS1")


# ------------------------------------------------------------------------------------------------ shared layout
def sh(n: float, row: float, top_pad: float = 0.45, bot_pad: float = 0.45) -> float:
    """Height in inches of a strip axes holding n rows (as strip_axes)."""
    return row * (n - 1 + top_pad + bot_pad)


def title_left(fig, ax, s: str, x_in: float, pad: float = MF.TITLE_PAD) -> None:
    """Panel title starting at x_in inches (beside the panel letter), on the baseline used by letter_at."""
    fh = fig.get_size_inches()[1]
    y_top = (1.0 - ax.get_position().y1) * fh
    MF.text_in(fig, x_in, y_top - pad / 72.0, s, fontsize=MF.FS_TITLE, ha="left", va="baseline", color=INK)


def ds_dot(ax, tr, x_in, y, ds):
    ax.plot([x_in], [y], transform=tr, marker=MF.MARK[ds], ms=4.4 * MF.MS_K[MF.MARK[ds]], mfc=DSCOL[ds], mec="white",
            mew=0.4, clip_on=False, ls="")


def span(values, pad=0.06, lo=None, hi=None):
    a, b = min(values), max(values)
    d = (b - a) or 1.0
    a, b = a - pad * d, b + pad * d
    return (a if lo is None else min(a, lo), b if hi is None else max(b, hi))


# ------------------------------------------------------------------------------------------------ Figure S2
def figS2() -> None:
    e17, conf, prep, common = src(E17), src(CONF), src(PREP), src(COMMON)
    rows = []
    for st in ("nominal", "exact"):
        rows.append(("head", "Nominal weights" if st == "nominal" else "Exact weights", None))
        for R in ("6", "24"):
            for key, name in (("S_eS", "$e_S$"), ("P_q", "$q$"), ("K_loss", "$K$")):
                rows.append(("row", f"{name}, {R} draws", (st, R, key)))
    row_a, top = 0.150, 0.34
    a_h = sh(len(rows), row_a, 0.6, 0.6)
    cell_h = 0.200
    b_h = cell_h * 8
    top_c = top + max(a_h, b_h + 0.40) + 0.80
    row_c = 0.30
    c_h = sh(3, row_c, 0.55, 0.55)
    fig = plt.figure(figsize=(W, round(top_c + c_h + 0.50, 2)))

    # (a) where the variance of each mean over datasets comes from
    ax, _ = strip_axes(fig, 1.12, top, 1.98, len(rows), row=row_a, top_pad=0.6, bot_pad=0.6)
    title_left(fig, ax, "Variance of the mean over datasets", 0.24)
    MF.letter_at(fig, ax, "a")
    ax.set_xlim(0, 100)
    ax.xaxis.grid(False)
    cols = {"share_draws": GREY_D, "share_clones": GREY_M, "share_datasets": GREY_L}
    tr = blend(fig.dpi_scale_trans, ax.transData)
    first = True
    for i, (kind, lab, k) in enumerate(rows):
        if kind == "head":
            ax.text(0.02, i, lab, transform=tr, ha="left", va="center", clip_on=False)
            continue
        ax.text(0.17, i, lab, transform=tr, ha="left", va="center", clip_on=False)
        st, R, key = k
        left, parts = 0.0, {}
        for part in ("share_draws", "share_clones", "share_datasets"):
            v = 100 * e17.get("FigS2", "a", f"{st}, {R} draws, {key}: {part} (%)", "settings", st, "by_R", R,
                              "variance_decomposition_six", key, part)
            ax.barh(i, v, left=left, height=0.66, color=cols[part], lw=0, zorder=2)
            left += v
            parts[part] = v
        d, dd = parts["share_draws"], parts["share_datasets"]
        if d >= 12:
            ax.text(d / 2, i, f"draws {d:.0f}" if first else f"{d:.0f}", ha="center", va="center", color="white",
                    fontsize=FS_DENSE, zorder=3)
        if dd >= 12:
            ax.text(100 - dd / 2, i, f"datasets {dd:.0f}" if first else f"{dd:.0f}", ha="center", va="center", color=INK,
                    fontsize=FS_DENSE, zorder=3)
        first = False
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Share of variance (%)")

    # (b) jackknife variance over the variance between disjoint blocks of draws
    stats = [("e_S", "$e_S$"), ("q", "$q$"), ("K", "$K$"), ("C_GA", "C(GA)"), ("C_GAw", "C(GA-w)"), ("C_twin", "C(twin)"),
             ("N_GA", "N(GA)"), ("N_GAw", "N(GA-w)")]
    blocks = ("3", "6", "12")
    mat = np.zeros((len(stats), 6))
    for j, (st, R) in enumerate([(s_, r) for s_ in ("nominal", "exact") for r in blocks]):
        for i, (m, _) in enumerate(stats):
            mat[i, j] = e17.get("FigS2", "b", f"{st}, blocks of {R}: {m} jackknife/block variance",
                                "settings", st, "jackknife_summary", R, m, "rand200_median_of_ratio_means")
    bx, bw = 4.28, 2.58
    axb = MF.axes_in(fig, bx, top + 0.40, bw, b_h)
    axb.imshow(np.log(mat), cmap=MF.RAMP, vmin=0.0, vmax=math.log(3.3), aspect="auto", interpolation="nearest")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            axb.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=FS_DENSE, color=INK)
    axb.set_xticks(range(6))
    axb.set_xticklabels([b for _ in range(2) for b in blocks])
    axb.set_yticks(range(len(stats)))
    axb.set_yticklabels([s_ for _, s_ in stats])
    axb.tick_params(length=0)
    for sp in axb.spines.values():
        sp.set_visible(False)
    axb.axvline(2.5, color="white", lw=2.0)
    axb.set_xlabel("Draws per block")
    trb = blend(axb.transData, axb.transAxes)
    axb.text(1.0, 1.02, "Nominal", transform=trb, ha="center", va="bottom")
    axb.text(4.0, 1.02, "Exact", transform=trb, ha="center", va="bottom")
    title_left(fig, axb, "Jackknife ÷ block variance", bx - 0.56, pad=MF.TITLE_PAD + 12.0)
    MF.letter_at(fig, axb, "b", x=bx - 0.78, pad=MF.TITLE_PAD + 12.0)

    # (c) means over datasets and over studies (studies averaged first), locked and exact search
    sources = {ds: common.raw("datasets", ds, "source") for ds in SIX}
    locked_ids = conf.raw("across_design_A", "datasets")
    exact_counted = prep.raw("analyses", "E1|GA", "counted")
    sets = [("Locked", locked_ids, "locked"), ("Exact", locked_ids, "exact"), ("Exact", exact_counted, "exact")]
    xs = [(1.30, 1.60, "S", "e_S", r"$e_S$", (-0.02, 0.16), [0.0, 0.05, 0.10, 0.15]),
          (3.20, 1.60, "P", "q", r"$q$", (0.0, 0.30), [0.0, 0.1, 0.2, 0.3]),
          (5.10, 1.60, "K", "loss", r"$K$", (-0.17, 0.20), [-0.1, 0.0, 0.1])]
    for idx, (x0, w, rk, metric, xl, xlim, ticks) in enumerate(xs):
        axc, _ = strip_axes(fig, x0, top_c, w, len(sets), row=row_c, top_pad=0.55, bot_pad=0.55)
        if idx == 0:
            title_left(fig, axc, "Means over datasets and over studies", 0.24)
            MF.letter_at(fig, axc, "c")
        axc.set_xlim(*xlim)
        axc.set_xticks(ticks)
        axc.axvline(0.0, **ZERO)
        if rk == "K":
            for v in MF.RULE_K:
                axc.axvline(v, **RULE)
                MF.rule("FigS2", "c", f"rule limit {v}", v, "rule K")
        for i, (lab, ids, kind) in enumerate(sets):
            if kind == "locked":
                vals = {ds: conf.get("FigS2", "c", f"{lab}: {NAME[ds]} {metric}", "datasets", ds, "A", "GA-w", metric, "value")
                        for ds in ids}
            else:
                vals = {ds: prep.get("FigS2", "c", f"{lab}: {NAME[ds]} {metric}", "analyses", "E1|GA", "datasets", ds, metric, "value")
                        for ds in ids}
            studies = sorted({sources[ds] for ds in ids})
            by_s = [mean(vals[ds] for ds in ids if sources[ds] == s_) for s_ in studies]
            for j, (ests, filled, unit) in enumerate(((list(vals.values()), True, "datasets"), (by_s, False, "studies"))):
                m, ul = upper_t(ests)
                rec("FigS2", "c", f"{lab} ({len(ids)} datasets): {metric} mean over {len(ests)} {unit}", m, "computed",
                    "mean of the values above")
                rec("FigS2", "c", f"{lab} ({len(ids)} datasets): {metric} one-sided 95% t upper over {len(ests)} {unit}", ul,
                    "computed", "mean + t(0.95, n-1) SD / sqrt(n)")
                dot_ul(axc, m, i + (-0.14 if j == 0 else 0.14), ul, filled=filled)
            if idx == 0:
                trc = blend(fig.dpi_scale_trans, axc.transData)
                axc.text(0.24, i, f"{lab} ({len(ids)}, {len(studies)})", transform=trc, ha="left", va="center", clip_on=False)
        axc.set_xlabel(xl)
        if idx == 2:
            axc.legend(handles=key_handles([("Datasets", "filled"), ("Studies", "open")]), loc="lower right",
                       bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False, borderaxespad=0.1)
    save(fig, "FigS2")
    write_prov("FigS2")


# ------------------------------------------------------------------------------------------------ Figure S3
E23_GA = [("GA", "GA", GREY_L, GREY_M, INK), ("GA-w_nominal", "GA-w", INK, INK, "white"),
          ("GA-w_exact", "GA-w, exact", "white", INK, INK), ("twin", "Twin", HAIR, GREY_M, INK)]
E23_CK = [("CR-CK", "CK", GREY_L, GREY_M, INK), ("CR-CK-w_nominal", "CK-w", INK, INK, "white"),
          ("CR-CK-w_exact", "CK-w, exact", "white", INK, INK), ("CR-CK_twin", "Twin", HAIR, GREY_M, INK)]


def box_glyph(ax, y, s, face, edge, tick, hgt=0.62, floor=1.5e-4):
    q25, med, q75, p95, mx = (max(s[k], floor) for k in ("q25", "median", "q75", "p95", "max"))
    ax.add_patch(Rectangle((q25, y - hgt / 2), q75 - q25, hgt, fc=face, ec=edge, lw=0.6, zorder=3))
    ax.plot([med, med], [y - hgt / 2, y + hgt / 2], color=tick, lw=1.1, zorder=4, solid_capstyle="butt")
    ax.plot([q75, p95], [y, y], color=edge, lw=0.8, zorder=2, solid_capstyle="butt")
    ax.plot([p95, p95], [y - hgt / 3, y + hgt / 3], color=edge, lw=0.8, zorder=2)
    ax.plot([mx], [y], marker="o", ms=1.9, mfc=edge, mec=edge, zorder=2, ls="")


def figS3() -> None:
    e23 = src(E23)
    groups = SIX + ["pooled"]
    row = 0.088
    n = len(groups) * 4 + (len(groups) - 1) * 0.6
    xa, wa, xb = 1.03, 2.62, 4.27
    top = 0.50
    ab_h = row * (n + 0.8)
    top_c = top + ab_h + 0.86
    row_c = 0.26
    c_h = sh(len(groups), row_c, 0.55, 0.55)
    fig = plt.figure(figsize=(W, round(top_c + c_h + 0.50, 2)))
    for fam_key, fam, title, x0, letter in (("e23a", E23_GA, "Graph absorption", xa, "a"),
                                            ("e23b", E23_CK, "CellRank 2 connectivity kernel", xb, "b")):
        rootkey = "errors_vs_full_GA" if fam_key == "e23a" else "errors_vs_full_CRCK"
        ax = MF.axes_in(fig, x0, top, wa, ab_h)
        ax.set_xscale("log")
        ax.set_xlim(1.5e-4, 0.7)
        ax.set_ylim(n - 0.1, -0.7)
        ax.set_yticks([])
        ax.xaxis.grid(True, which="major", **GRID)
        ax.set_axisbelow(True)
        ax.axvline(0.05, **RULE)
        tr = blend(fig.dpi_scale_trans, ax.transData)
        y = 0.0
        for g in groups:
            if letter == "a":
                ax.text(0.30, y + 1.5, "Pooled" if g == "pooled" else NAME[g], transform=tr, ha="left", va="center", clip_on=False)
                if g != "pooled":
                    ds_dot(ax, tr, 0.16, y + 1.5, g)
            for k, (est, lab, face, edge, tick) in enumerate(fam):
                path = (fam_key, rootkey, est) + (("pooled",) if g == "pooled" else ("datasets", g)) + ("abs_err_thinned",)
                s_ = {q: e23.get("FigS3", letter, f"{fam_key} {est} {g}: thinned-fate error {q}", *path, q)
                      for q in ("q25", "median", "q75", "p95", "max")}
                box_glyph(ax, y + k, s_, face, edge, tick)
            y += 4.6
        ax.set_xticks([1e-3, 1e-2, 1e-1])
        ax.set_xticklabels(["0.001", "0.01", "0.1"])
        ax.set_xlabel("|Thinned-fate share − unthinned share|")
        handles = [Patch(fc=face, ec=edge, lw=0.6, label=lab) for _, lab, face, edge, _ in fam]
        ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.0 + 0.02), ncol=4, frameon=False,
                  borderaxespad=0.0, handlelength=0.9, columnspacing=0.7, handletextpad=0.3)
        MF.panel_title(ax, title, pad=MF.TITLE_PAD + 13.0)
        MF.letter_at(fig, ax, letter, x=0.02 if letter == "a" else x0 - 0.25, pad=MF.TITLE_PAD + 13.0)

    # (c) thinned samples with a per-cell nominal-against-exact change above 0.05; (d) largest single-cell change
    rr, pooled = e23.raw("reading_rule", "datasets"), e23.raw("reading_rule", "pooled")
    axc, _ = strip_axes(fig, xa, top_c, 2.08, len(groups), title="Samples changed by > 0.05", letter="c", row=row_c,
                        top_pad=0.55, bot_pad=0.55)
    axd, _ = strip_axes(fig, xb, top_c, wa, len(groups), title="Largest single-cell change", letter="d",
                        letter_x=xb - 0.25, row=row_c, top_pad=0.55, bot_pad=0.55)
    trc = blend(fig.dpi_scale_trans, axc.transData)
    counts_row = []
    for i, g in enumerate(groups):
        for fam_i, (cnt_key, share_key, rootk) in enumerate((("GAw_count", "GAw_share", ("e23a", "tie_sensitivity", "vs_E1")),
                                                            ("CRCK_count", "CRCK_share", ("e23b", "tie_sensitivity", "vs_E1")))):
            where = ("pooled",) if g == "pooled" else ("datasets", g)
            share = 100 * e23.get("FigS3", "c", f"{g} {share_key} (%)", "reading_rule", *where, share_key)
            cnt = (pooled if g == "pooled" else rr[g])[cnt_key]
            nunit = (pooled if g == "pooled" else rr[g])["n_units"]
            rec("FigS3", "c", f"{g} {cnt_key} of {nunit}", cnt, E23, "reading_rule." + ".".join(where) + f".{cnt_key}")
            mx = e23.get("FigS3", "d", f"{g} {rootk[0]} largest per-cell change", *rootk, *where, "max_col", "cell_summary", "max")
            yy = i + (-0.16 if fam_i == 0 else 0.16)
            mark(axc, share, yy, filled=fam_i == 0)
            mark(axd, mx, yy, filled=fam_i == 0)
            counts_row = (counts_row if fam_i else []) + [cnt]
        axc.text(3.16, i, f"{counts_row[0]}, {counts_row[1]} of {nunit}", transform=blend(fig.dpi_scale_trans, axc.transData),
                 ha="left", va="center", fontsize=FS_DENSE, clip_on=False)
        axc.text(0.30, i, "Pooled" if g == "pooled" else NAME[g], transform=trc, ha="left", va="center", clip_on=False)
        if g != "pooled":
            ds_dot(axc, trc, 0.16, i, g)
    axc.set_xlim(-1.0, 23.0)
    axc.set_xlabel("Thinned samples (%)")
    axd.set_xlim(0.0, 0.215)
    axd.axvline(0.05, **RULE)
    axd.set_xlabel("Largest |nominal − exact| over cells")
    axd.legend(handles=key_handles([("GA-w", "filled"), ("CK-w", "open")]), loc="center left", bbox_to_anchor=(0.45, 0.50),
               frameon=False, borderaxespad=0.0)
    save(fig, "FigS3")
    write_prov("FigS3")


# ------------------------------------------------------------------------------------------------ Figure S5
def figS5() -> None:
    e14, common, e7b, tubes = src(E14), src(COMMON), src(E7B), src(TUBES)
    studies = list(common.raw("leave_one_source_out"))

    def layout(datasets):
        rows, y = [], 0.0
        for ds in datasets:
            rows.append((ds, NAME[ds], y))
            y += 1.0
        y += 0.45
        for key, lab in (("eq_ds", "Equal datasets"), ("eq_st", "Equal studies")):
            rows.append((key, lab, y))
            y += 1.0
        rows.append(("head", "One study left out", y))
        y += 1.0
        for s_ in studies:
            rows.append((("loso", s_), s_, y))
            y += 1.0
        return rows, y - 1.0

    rows_a, ymax_a = layout(ORDER)
    rows_b, ymax_b = layout(SIX)
    row = 0.150
    top = 0.50
    a_h = row * (ymax_a + 1.2)
    top_c = top + a_h + 0.95
    row_c = 0.235
    rows_c = [("all", "None")] + [(s_, s_) for s_ in e7b.raw("leave_one_source_out")]
    c_h = sh(len(rows_c), row_c, 0.55, 0.55)
    counts = tubes.raw("annotations_by_library")
    libs = list(counts)
    cell_h = 0.215
    d_h = cell_h * len(libs)
    fig = plt.figure(figsize=(W, round(top_c + max(c_h + 0.50, d_h + 0.62), 2)))

    def crow(key, metric, panel):
        if key == "eq_ds":
            return common.get("FigS5", panel, f"equal-dataset mean {metric}", "equal_dataset_mean", metric)
        if key == "eq_st":
            return common.get("FigS5", panel, f"equal-study mean {metric}", "equal_source_mean", metric)
        if isinstance(key, tuple):
            return common.get("FigS5", panel, f"without {key[1]} {metric}", "leave_one_source_out", key[1], metric)
        return common.get("FigS5", panel, f"{NAME[key]} {metric}", "datasets", key, metric)

    def strip(x0, w, ymax):
        ax = MF.axes_in(fig, x0, top, w, a_h)
        ax.set_ylim(ymax + 0.6, -0.6)
        ax.set_yticks([])
        ax.xaxis.grid(True, **GRID)
        ax.set_axisbelow(True)
        ax.axvline(0.0, **ZERO)
        return ax

    def labels(ax, rows, x_mark, x_head, x_text):
        tr = blend(fig.dpi_scale_trans, ax.transData)
        for key, lab, y in rows:
            if key == "head":
                ax.text(x_head, y, lab, transform=tr, ha="left", va="center", clip_on=False)
                continue
            ax.text(x_text if isinstance(key, tuple) else x_mark + 0.14, y, lab, transform=tr, ha="left", va="center",
                    clip_on=False)
            if isinstance(key, str) and key in DSCOL:
                ds_dot(ax, tr, x_mark, y, key)

    # (a) weighted minus unweighted raw clonal Brier error, within GA and within TMD
    ax = strip(1.40, 1.85, ymax_a)
    by_source_ga = [common.get("FigS5", "a", f"{s_}: weighted - unweighted GA", "by_source", s_, "brier_weight_effect_GA")
                    for s_ in common.raw("by_source")]
    m_st, lo_st, hi_st = MF.two_sided_ci_t(by_source_ga)
    rec("FigS5", "a", "equal studies, weighted - unweighted GA: two-sided 95% t low", lo_st, "computed", "t(0.975, 3) over by_source")
    rec("FigS5", "a", "equal studies, weighted - unweighted GA: two-sided 95% t high", hi_st, "computed", "t(0.975, 3) over by_source")
    for key, _, y in rows_a:
        if key == "head":
            continue
        lo = hi = None
        if isinstance(key, str) and key in ORDER:
            v = e14.get("FigS5", "a", f"{NAME[key]}: raw Brier GA-w - GA", "datasets", key, "raw_brier_GAw_minus_GA", "value")
            lo = e14.get("FigS5", "a", f"{NAME[key]}: 95% CI low", "datasets", key, "raw_brier_GAw_minus_GA", "ci95", 0)
            hi = e14.get("FigS5", "a", f"{NAME[key]}: 95% CI high", "datasets", key, "raw_brier_GAw_minus_GA", "ci95", 1)
            if key in SIX:
                assert math.isclose(v, common.raw("datasets", key, "brier_weight_effect_GA"), rel_tol=1e-9, abs_tol=1e-12), key
        else:
            v = crow(key, "brier_weight_effect_GA", "a")
            if key == "eq_st":
                assert math.isclose(m_st, v, rel_tol=1e-9), (m_st, v)
                lo, hi = lo_st, hi_st
        if lo is not None:
            ax.plot([lo, hi], [y - 0.15, y - 0.15], color=INK, lw=0.9, zorder=3, solid_capstyle="butt")
        mark(ax, v, y - 0.15, filled=True)
        if key != "rodriguez":
            mark(ax, crow(key, "brier_weight_effect_TMD", "a"), y + 0.15, filled=False)
    ax.set_xlim(-0.11, 0.075)
    ax.set_xticks([-0.1, -0.05, 0.0, 0.05])
    ax.set_xlabel("Raw Brier difference")
    labels(ax, rows_a, 0.16, 0.02, 0.44)
    title_left(fig, ax, "Weighted − unweighted Brier error", 0.24, pad=MF.TITLE_PAD + 11.0)
    MF.letter_at(fig, ax, "a", pad=MF.TITLE_PAD + 11.0)
    ax.legend(handles=key_handles([("GA, 95% CI", "filled"), ("TMD", "open")]), loc="lower left",
              bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False, borderaxespad=0.1)

    # (b) weighted GA minus weighted TMD, squared error to a common full graph (GA target, TMD target)
    axb = strip(4.98, 1.88, ymax_a)
    for key, _, y in rows_b:
        if key == "head":
            continue
        mark(axb, crow(key, "difference_on_full_GA", "b"), y - 0.15, filled=True)
        mark(axb, crow(key, "difference_on_full_TMD", "b"), y + 0.15, filled=False)
    axb.set_xlim(-0.025, 0.004)
    axb.set_xticks([-0.02, -0.01, 0.0])
    axb.set_xlabel("Squared-error difference")
    labels(axb, rows_b, 3.64, 3.50, 3.92)
    title_left(fig, axb, "GA-w − TMD-w, error to a full graph", 3.72, pad=MF.TITLE_PAD + 11.0)
    MF.letter_at(fig, axb, "b", x=3.50, pad=MF.TITLE_PAD + 11.0)
    axb.legend(handles=key_handles([("Full GA", "filled"), ("Full TMD", "open")]), loc="lower left",
               bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False, borderaxespad=0.1)

    # (c) re-thinning diagnostic with one study left out
    axc, _ = strip_axes(fig, 1.40, top_c, 1.85, len(rows_c), row=row_c, top_pad=0.55, bot_pad=0.55)
    title_left(fig, axc, "Diagnostic, one study left out", 0.24, pad=MF.TITLE_PAD + 11.0)
    MF.letter_at(fig, axc, "c", pad=MF.TITLE_PAD + 11.0)
    trc = blend(fig.dpi_scale_trans, axc.transData)
    for i, (key, lab) in enumerate(rows_c):
        path = ("all",) if key == "all" else ("leave_one_source_out", key)
        ag = 100 * e7b.get("FigS5", "c", f"{lab} left out: diagnostic right (share)", *path, "agreement")
        al = 100 * e7b.get("FigS5", "c", f"{lab} left out: always benefit right (share)", *path, "always_helps")
        rho = e7b.get("FigS5", "c", f"{lab} left out: Spearman rho", *path, "spearman")
        nn = e7b.get("FigS5", "c", f"{lab} left out: paired fates", *path, "n")
        mark(axc, ag, i - 0.12, filled=True)
        mark(axc, al, i + 0.12, filled=False)
        axc.text(107.5, i, f"ρ {rho:.2f}, n {nn}", ha="right", va="center", fontsize=FS_DENSE)
        axc.text(0.24, i, lab, transform=trc, ha="left", va="center", clip_on=False)
    axc.set_xlim(70, 108)
    axc.set_xticks([70, 80, 90, 100])
    axc.set_xlabel("Fates classified correctly (%)")
    axc.legend(handles=key_handles([("Diagnostic", "filled"), ("Always benefit", "open")]), loc="lower left",
               bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False, borderaxespad=0.1)

    # (d) IV4 day-9 libraries by expression annotation (cell counts)
    labs = sorted({lab for r in counts.values() for lab in r})
    mat = np.array([[counts[lib].get(lab, 0) for lab in labs] for lib in libs], dtype=float)
    for lib in libs:
        for lab in labs:
            rec("FigS5", "d", f"{lib} / {lab}: cells", int(counts[lib].get(lab, 0)), TUBES, f"annotations_by_library.{lib}.{lab}")
        assert int(mat[libs.index(lib)].sum()) == tubes.raw("library_totals", lib)
    dx, dw = 4.30, 2.56
    axd = MF.axes_in(fig, dx, top_c, dw, d_h)
    axd.imshow(np.log10(mat + 1.0), cmap=MF.RAMP, vmin=0.0, vmax=math.log10(2100.0), aspect="auto", interpolation="nearest")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if mat[i, j] > 0:
                axd.text(j, i, f"{int(mat[i, j])}", ha="center", va="center", fontsize=7.5, color=INK)
    short = {"Undifferentiated": "Undiff."}
    axd.set_xticks(range(len(labs)))
    axd.set_xticklabels([short.get(x, x) for x in labs], rotation=90)
    axd.set_yticks(range(len(libs)))
    axd.set_yticklabels([lib.replace("IV4_", "").replace("_", " ") for lib in libs])
    axd.tick_params(length=0)
    for sp in axd.spines.values():
        sp.set_visible(False)
    title_left(fig, axd, "IV4 day-9 libraries by annotation", dx - 0.50, pad=MF.TITLE_PAD + 11.0)
    MF.letter_at(fig, axd, "d", x=dx - 0.72, pad=MF.TITLE_PAD + 11.0)
    save(fig, "FigS5")
    write_prov("FigS5")


# ------------------------------------------------------------------------------------------------ Figure S4
E20_ARMS = [("unequal_pairs", "unequal_pairs", "Pairs, 0.1 and 0.5"), ("equal_pairs", "equal_pairs", "Pairs, 0.2 and 0.2"),
            ("triple", "triples", "Three, 0.1, 0.2, 0.5"), ("singles_0.1", "singles_0.1", "One, 0.1"),
            ("singles_0.2", "singles_0.2", "One, 0.2"), ("singles_0.5", "singles_0.5", "One, 0.5")]


def fullsize_rows():
    """(dataset, cells, {weights: {stat: (12k, full)}}) for every full-size record listed in FULLSIZE."""
    out = []
    for rel, snap_rel, cohorts in FULLSIZE:
        s_, snaps = src(rel), json.loads((ROOT / snap_rel).read_text())
        for ds in cohorts:
            vals = {}
            for st in ("nominal", "exact"):
                root = ("settings", st, "common_fates", "datasets", ds)
                vals[st] = {}
                for stat, k12, kf in (("S", "12k_e_S", "e_S"), ("P", "12k_q", "q"), ("K", "12k_loss", "loss")):
                    a = s_.get("FigS4", "a", f"{ds} {st}: {stat} at 12,000 cells", *root, "vs_12k", k12)
                    b = s_.get("FigS4", "a", f"{ds} {st}: {stat} at full size", *root, kf, "value")
                    vals[st][stat] = (a, b)
            cells = int(snaps[ds]["cells"])
            rec("FigS4", "a", f"{ds}: full-size cells", cells, snap_rel, f"{ds}.cells")
            out.append((ds, cells, vals))
    return sorted(out, key=lambda r: r[1])


def figS4() -> None:
    e20 = src(E20)
    rows = fullsize_rows()
    top, h = 0.36, 1.42
    top_b = top + h + 0.88
    row_b = 0.205
    n = len(E20_ARMS)
    b_h = sh(n, row_b, 0.55, 0.55)
    fig = plt.figure(figsize=(W, round(top_b + b_h + 0.50, 2)))

    # (a) slopes from 12,000 cells to full size (one line per dataset; dashed, exact weights)
    specs = [("S", r"$e_S$", [MF.RULE_S[0]]), ("P", r"$q$", []), ("K", r"$K$", [MF.RULE_K[0], MF.RULE_K[1]])]
    xs0 = [0.50, 2.05, 3.60]
    for idx, (stat, yl, rules) in enumerate(specs):
        ax = MF.axes_in(fig, xs0[idx], top, 1.08, h)
        vals = [v for _, _, vv in rows for st in vv for v in vv[st][stat]]
        lo, hi = span(vals, 0.10, lo=0.0 if stat != "K" else None)
        if stat == "K":
            lo, hi = min(lo, -0.02), max(hi, MF.RULE_K[1] + 0.01)
        ax.set_xlim(-0.30, 1.30)
        ax.set_ylim(lo, hi)
        ax.yaxis.grid(True, **GRID)
        ax.set_axisbelow(True)
        ax.axhline(0.0, **ZERO)
        for v in rules:
            if lo < v < hi:
                ax.axhline(v, **RULE)
                MF.rule("FigS4", "a", f"rule limit {v}", v, f"rule {stat}")
        for ds, cells, vv in rows:
            for st, ls, filled in (("nominal", "-", True), ("exact", (0, (2.0, 1.6)), False)):
                a, b = vv[st][stat]
                ax.plot([0, 1], [a, b], color=DSCOL[ds], lw=0.9, ls=ls, zorder=3)
                for x, v in ((0, a), (1, b)):
                    MF.ds_marker(ax, x, v, ds, hollow=not filled, ms=4.2)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["12,000", "Full"])
        ax.set_ylabel(yl)
        if idx == 0:
            title_left(fig, ax, "From 12,000 cells to full size", 0.24)
            MF.letter_at(fig, ax, "a")
    handles = [MF.ds_handle(ds, ms=4.2) for ds, _, _ in rows] + [
        Line2D([], [], color=GREY_D, lw=0.9, ls="-"), Line2D([], [], color=GREY_D, lw=0.9, ls=(0, (2.0, 1.6)))]
    labels_ = [f"{NAME[ds]} ({cells:,})" for ds, cells, _ in rows] + ["Nominal weights", "Exact weights"]
    fh = fig.get_size_inches()[1]
    fig.legend(handles=handles, labels=labels_, loc="upper left", bbox_to_anchor=(4.92 / W, 1.0 - (top + 0.05) / fh),
               ncol=1, frameon=False, handletextpad=0.4, borderaxespad=0.0, labelspacing=0.45)

    # (b-d) joint thinning on the six datasets (nominal, exact weights) and in the 20 planning simulations
    stat_specs = [("S", "e_S", r"$e_S$", [MF.RULE_S[0], MF.RULE_S[1]], "b", "Residual shift"),
                  ("P", "q", r"$q$", [MF.RULE_P], "c", "Added noise"),
                  ("K", None, r"$K$", [MF.RULE_K[0], MF.RULE_K[1]], "d", "Skill loss")]
    xs = [(1.62, 1.55), (3.42, 1.55), (5.22, 1.55)]
    for (rk, simk, xl, rules, letter, title), (x0, w) in zip(stat_specs, xs):
        vals = []
        for arm, sarm, _ in E20_ARMS:
            for st in ("nominal", "exact"):
                vals += [e20.raw("real", st, "arms", arm, "across", rk, k) for k in ("mean", "upper")]
            if simk:
                vals += [e20.raw("sim", "arms", sarm, simk, k) for k in ("mean", "upper")]
        xlim = span(vals + rules, 0.08, lo=0.0 if rk == "P" else None)
        ax, _ = strip_axes(fig, x0, top_b, w, n, title=title, letter=letter,
                           letter_x=0.02 if letter == "b" else x0 - 0.22, row=row_b, top_pad=0.55, bot_pad=0.55)
        ax.set_xlim(*xlim)
        ax.axvline(0.0, **ZERO)
        for v in rules:
            ax.axvline(v, **RULE)
            MF.rule("FigS4", letter, f"rule limit {v}", v, f"rule {rk}")
        for i, (arm, sarm, lab) in enumerate(E20_ARMS):
            for j, st in enumerate(("nominal", "exact")):
                root = ("real", st, "arms", arm, "across")
                mu = e20.get("FigS4", letter, f"{lab}, {st}: {rk} mean", *root, rk, "mean")
                ul = e20.get("FigS4", letter, f"{lab}, {st}: {rk} one-sided 95% upper", *root, rk, "upper")
                dot_ul(ax, mu, i - 0.22 + 0.22 * j, ul, filled=st == "nominal")
            if simk:
                mu = e20.get("FigS4", letter, f"{lab}, simulations: {simk} mean", "sim", "arms", sarm, simk, "mean")
                ul = e20.get("FigS4", letter, f"{lab}, simulations: {simk} one-sided 95% upper", "sim", "arms", sarm, simk, "upper")
                MF.one_sided(ax, mu, i + 0.22, ul, color=GREY_M, lw=1.1, cap=4.0)
                mark(ax, mu, i + 0.22, color=GREY_M)
            if letter == "b":
                trb = blend(fig.dpi_scale_trans, ax.transData)
                nc = len(e20.raw("real", "nominal", "arms", arm, "counted"))
                rec("FigS4", "b", f"{lab}: datasets counted (nominal)", nc, E20, f"real.nominal.arms.{arm}.counted")
                ax.text(0.02, i, f"{lab} ({nc})", transform=trb, ha="left", va="center", clip_on=False)
        ax.set_xlabel(xl)
        if letter == "c":
            ax.legend(handles=key_handles([("Nominal", "filled"), ("Exact", "open"), ("Simulations", "grey")]),
                      loc="lower right", frameon=False, borderaxespad=0.2, handletextpad=0.2)
    save(fig, "FigS4")
    write_prov("FigS4")


# ------------------------------------------------------------------------------------------------ Figure S6
ENTRANTS = [("palantir", "Palantir"), ("wot", "Waddington-OT"), ("moscot", "moscot"), ("statot", "StationaryOT"), ("stemnet", "STEMNET")]


def figS6() -> None:
    e19, e21, e22, e22f = src(E19E), src(E21), src(E22), src(E22F)
    n = len(ENTRANTS)
    row = 0.205
    top = 0.50
    a_h = sh(n, row, 0.55, 0.55)
    variants = [("F", "Partial weight"), ("M5", "At least five"), ("U", "Unweighted")]
    bh = 0.215 * len(variants)
    top_b = top + a_h + 0.78
    cuts = [("L", "Locked"), ("F", "Partial weight"), ("M5", "At least five"), ("U", "Unweighted")]
    c_h = sh(len(cuts), row, 0.55, 0.55)
    top_d = top_b + max(c_h, bh + 0.20) + 0.86
    vm = e22.raw("verify_m1", "datasets")
    lines = [("head", "moscot, two readouts", None)] + [("ds", NAME[d], d) for d in SIX] + [
        ("head", "Wrappers, weighted code", None)] + [("tool", lab, key) for key, lab in ENTRANTS]
    e_h = sh(len(lines), 0.150, 0.6, 0.6)
    fig = plt.figure(figsize=(W, round(top_d + max(e_h, sh(4, row, 0.55, 0.55)) + 0.50, 2)))

    # (a) nominal and exact weights in five other estimators
    specs = [("S", r"$e_S$", (-0.05, 0.82), [MF.RULE_S[0], MF.RULE_S[1]], "Residual shift"),
             ("P", r"$q$", (-0.05, 1.10), [MF.RULE_P], "Added noise"),
             ("K", r"$K$", (-0.20, 0.36), [MF.RULE_K[0], MF.RULE_K[1]], "Skill loss")]
    xs = [(1.30, 1.66), (3.25, 1.66), (5.20, 1.66)]
    for idx, ((rk, xl, xlim, rules, title), (x0, w)) in enumerate(zip(specs, xs)):
        ax, _ = strip_axes(fig, x0, top, w, n, title=title, letter="a" if idx == 0 else None, row=row,
                           top_pad=0.55, bot_pad=0.55)
        ax.set_xlim(*xlim)
        ax.axvline(0.0, **ZERO)
        for v in rules:
            ax.axvline(v, **RULE)
            MF.rule("FigS6", "a", f"rule limit {v}", v, f"rule {rk}")
        for i, (key, lab) in enumerate(ENTRANTS):
            for j, st in enumerate(("nominal", "exact")):
                v = e19.raw("tools", key, st)
                ncount = len(v["counted"])
                if idx == 0:
                    rec("FigS6", "a", f"{lab}, {st}: datasets passing the guard", ncount, E19E, f"tools.{key}.{st}.counted")
                if ncount < 4:
                    if j == 0 and idx == 0:
                        ax.text(0.04, i, f"guard on {ncount} of 6, no mean", ha="left", va="center", fontsize=FS_DENSE,
                                color=GREY_D, zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
                    continue
                mu = e19.get("FigS6", "a", f"{lab}, {st}: {rk} mean", "tools", key, st, "across_six", rk, "mean")
                ul = e19.get("FigS6", "a", f"{lab}, {st}: {rk} one-sided 95% upper", "tools", key, st, "across_six", rk, "upper")
                dot_ul(ax, mu, i - 0.14 + 0.28 * j, ul, filled=st == "nominal", xmax=xlim[1])
            if idx == 0:
                tr = blend(fig.dpi_scale_trans, ax.transData)
                ax.text(0.02, i, lab, transform=tr, ha="left", va="center", clip_on=False)
        ax.set_xlabel(xl)
        if idx == 1:
            ax.legend(handles=key_handles([("Nominal", "filled"), ("Exact", "open")]), loc="lower right",
                      frameon=False, borderaxespad=0.2)

    # (b) simulations in which each variant of the list cut left less shift than the locked cut (of 20)
    paired = e21.raw("sim_paired_vs_L")
    ks = sorted({r["k"] for r in paired})
    fs = sorted({r["f"] for r in paired})
    mat = np.zeros((len(variants), len(ks) * len(fs)))
    for i, (v, _) in enumerate(variants):
        for a, k in enumerate(ks):
            for b, f in enumerate(fs):
                j = [jj for jj, r in enumerate(paired) if (r["variant"], r["k"], r["f"]) == (v, k, f)][0]
                mat[i, a * len(fs) + b] = e21.get("FigS6", "b", f"{v}, k {k}, f {f}: simulations below the locked cut",
                                                  "sim_paired_vs_L", j, "wins_below_L")
    bx, bw = 1.30, 3.30
    axb = MF.axes_in(fig, bx, top_b + 0.20, bw, bh)
    axb.imshow(mat, cmap=MF.RAMP, vmin=0, vmax=20, aspect="auto", interpolation="nearest")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            axb.text(j, i, f"{int(mat[i, j])}", ha="center", va="center", fontsize=FS_DENSE, color=INK)
    axb.set_xticks(range(mat.shape[1]))
    axb.set_xticklabels([f"{f:g}" for _ in ks for f in fs], rotation=90)
    axb.set_yticks(range(len(variants)))
    axb.set_yticklabels([lab for _, lab in variants])
    axb.tick_params(length=0)
    for sp in axb.spines.values():
        sp.set_visible(False)
    for a in range(1, len(ks)):
        axb.axvline(a * len(fs) - 0.5, color="white", lw=2.0)
    trb = blend(axb.transData, axb.transAxes)
    for a, k in enumerate(ks):
        axb.text(a * len(fs) + (len(fs) - 1) / 2, 1.03, f"k = {k}", transform=trb, ha="center", va="bottom")
    axb.set_xlabel("Retention f")
    title_left(fig, axb, "Simulations with less shift than the locked cut (of 20)", 0.24, pad=MF.TITLE_PAD + 12.0)
    MF.letter_at(fig, axb, "b", x=0.02, pad=MF.TITLE_PAD + 12.0)

    # (c) the six datasets at f = 0.02 (filled) and 0.05 (open), description only
    desc = e21.raw("real_descriptive")
    fkeys = sorted(desc, key=float)
    axc, _ = strip_axes(fig, 5.62, top_b, 1.24, len(cuts), row=row, top_pad=0.55, bot_pad=0.55)
    title_left(fig, axc, "Six datasets", 4.98)
    MF.letter_at(fig, axc, "c", x=4.78)
    trc = blend(fig.dpi_scale_trans, axc.transData)
    for i, (v, lab) in enumerate(cuts):
        for j, fk in enumerate(fkeys):
            V = desc[fk]["variants"][v]["datasets"]
            vals = [e21.get("FigS6", "c", f"f {fk}, {v}: {NAME[d]} e_S", "real_descriptive", fk, "variants", v, "datasets", d, "e_S", "value")
                    for d in SIX if V[d]["guard"]]
            m, ul = upper_t(vals)
            rec("FigS6", "c", f"f {fk}, {v}: mean e_S over {len(vals)} datasets", m, "computed", "mean of the values above")
            rec("FigS6", "c", f"f {fk}, {v}: one-sided 95% upper", ul, "computed", "mean + t(0.95, n-1) SD / sqrt(n)")
            dot_ul(axc, m, i - 0.14 + 0.28 * j, ul, filled=j == 0)
        axc.text(4.80, i, lab, transform=trc, ha="left", va="center", clip_on=False)
    axc.set_xlim(0.0, 0.38)
    axc.set_xticks([0.0, 0.1, 0.2, 0.3])
    axc.set_xticklabels(["0", "0.1", "0.2", "0.3"])
    axc.set_xlabel(r"$e_S$")

    # (d) moscot read with and without division by the target marginals
    reads = [("scaled", "nominal", "Divided, nominal"), ("scaled", "exact", "Divided, exact"),
             ("unscaled", "nominal", "Not divided, nominal"), ("unscaled", "exact", "Not divided, exact")]
    dspecs = [("S", r"$e_S$", (0.0, 0.95), [MF.RULE_S[0], MF.RULE_S[1]]), ("P", r"$q$", (0.0, 1.32), [MF.RULE_P])]
    dxs = [(1.30, 1.10), (2.62, 1.10)]
    for idx, ((rk, xl, xlim, rules), (x0, w)) in enumerate(zip(dspecs, dxs)):
        ax, _ = strip_axes(fig, x0, top_d, w, len(reads), row=row, top_pad=0.55, bot_pad=0.55)
        if idx == 0:
            title_left(fig, ax, "moscot readout", 0.24)
            MF.letter_at(fig, ax, "d")
        ax.set_xlim(*xlim)
        for v in rules:
            ax.axvline(v, **RULE)
            MF.rule("FigS6", "d", f"rule limit {v}", v, f"rule {rk}")
        for i, (r, st, lab) in enumerate(reads):
            mu = e22.get("FigS6", "d", f"{lab}: {rk} mean", "readouts", r, st, "across_six", rk, "mean")
            ul = e22.get("FigS6", "d", f"{lab}: {rk} one-sided 95% upper", "readouts", r, st, "across_six", rk, "upper")
            dot_ul(ax, mu, i, ul, filled=st == "nominal", xmax=xlim[1])
            if idx == 0:
                trd = blend(fig.dpi_scale_trans, ax.transData)
                ax.text(0.02, i, lab, transform=trd, ha="left", va="center", clip_on=False)
        ax.set_xlabel(xl)

    # (e) unit weights: largest difference between the two moscot readouts, and from the forced weighted code
    tools = e22f.raw("tools")
    ex, ew = 5.58, 1.28
    axe, _ = strip_axes(fig, ex, top_d, ew, len(lines), row=0.150, top_pad=0.6, bot_pad=0.6)
    title_left(fig, axe, "Unit weights", 4.18)
    MF.letter_at(fig, axe, "e", x=3.96)
    axe.set_xscale("log")
    axe.set_xlim(3e-17, 2.0)
    tre = blend(fig.dpi_scale_trans, axe.transData)
    for i, (kind, lab, key) in enumerate(lines):
        if kind == "head":
            axe.text(3.98, i, lab, transform=tre, ha="left", va="center", clip_on=False)
            continue
        axe.text(4.12, i, lab, transform=tre, ha="left", va="center", clip_on=False)
        if kind == "ds":
            mx = e22.get("FigS6", "e", f"{lab}: largest readout difference", "verify_m1", "datasets", key, "max_abs_diff")
            p99 = e22.get("FigS6", "e", f"{lab}: 99th percentile", "verify_m1", "datasets", key, "p99_abs_diff")
            axe.plot([p99, mx], [i, i], color=INK, lw=0.9, zorder=3)
            mark(axe, p99, i, filled=False)
            mark(axe, mx, i, filled=True)
        else:
            mx = e22f.get("FigS6", "e", f"{lab}: largest difference, forced weighted code", "tools", key, "max_abs_diff")
            if mx > 0:
                mark(axe, mx, i, filled=True)
            else:
                axe.text(4.5e-17, i, "0", ha="left", va="center", fontsize=FS_DENSE)
    axe.set_xticks([1e-15, 1e-8, 1.0])
    axe.set_xticklabels(["10$^{-15}$", "10$^{-8}$", "1"])
    axe.set_xlabel("Largest |difference|")
    axe.legend(handles=key_handles([("Largest", "filled"), ("99th pct.", "open")]), loc="upper left",
               frameon=False, borderaxespad=0.2, handletextpad=0.2, labelspacing=0.2)
    save(fig, "FigS6")
    write_prov("FigS6")


def main() -> None:
    MF.PROV.clear()
    figS1()
    figS2()
    figS3()
    figS4()
    figS5()
    figS6()


if __name__ == "__main__":
    main()
