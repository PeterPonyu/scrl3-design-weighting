#!/usr/bin/env python3
"""Build concise Additional file 1 and export full archived TSV tables for scRL3."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
CONFIRM = ROOT / "results/protocol/confirmation/analysis.json"
PREP = ROOT / "results/prep/analysis.json"
DEVIATIONS = ROOT / "results/protocol/DEVIATIONS.md"
FIXED = ROOT / "results/protocol/FIXED.md"
PREP_PROTOCOL = ROOT / "PREP_PROTOCOL.md"
ROUND3 = ROOT / "review/2026-12-02-round3"
COMMON = ROUND3 / "common_outcomes.json"
TUBES = ROUND3 / "library_concordance.json"
SKILL_GRID = ROUND3 / "skill_loss_design.tsv"
PROVENANCE = ROOT / "manuscript_bmc/figures/provenance.tsv"
ARCHIVE_DIR = ROOT / "manuscript_bmc/archived_tables"
SUPP_URL = (
    "https://ftp.ebi.ac.uk/pub/databases/biostudies/S-EPMC/074/S-EPMC7608074/Files/"
    "NIHMS1633606-supplement-Supplmentary_Information.pdf"
)
OUT = ROOT / "manuscript_bmc/ADDITIONAL_FILE_1.md"

NAMES = {
    "invivo": "In vivo (LARRY)",
    "cytokine": "Cytokine (LARRY)",
    "ctm_lsk": "CellTag-multi LSK",
    "ctm_iep": "CellTag-multi iEP",
    "crest": "CREST",
    "cordblood": "Cord blood",
    "rodriguez": "Transplant (non-longitudinal)",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fmt(value, digits=4):
    if value is None:
        return "—"
    value = float(value)
    if abs(value) >= 1000 or (value and abs(value) < 10 ** (-digits)):
        return f"{value:.3g}"
    return f"{value:.{digits}f}".rstrip("0").rstrip(".")


def ci(item):
    lo, hi = item["ci95"]
    return f"{fmt(item['value'])} [{fmt(lo)} to {fmt(hi)}]"


def upper(item):
    return f"{fmt(item['mean'])}, {fmt(item['upper'])}"


def md_escape(value):
    return str(value).replace("|", r"\|").replace("\n", " ")


def rule_l_text(item):
    if not item:
        return "—"
    return f"{fmt(item['value'])} [{fmt(item['ci95'][0])}, {fmt(item['ci95'][1])}] — {item['verdict']}"


def ratio(num, den):
    return num / den if den else None


def write_archived_tsv(path: Path, headers: list[str], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(headers)
        w.writerows(rows)


def export_full_dump_tsvs(confirmation: dict, prep_dir: Path) -> None:
    """Write deterministic full multi-page per-fate tables to archived_tables/ for Figshare ZIP."""

    def read(name):
        return json.loads((prep_dir / name).read_text(), parse_constant=lambda _: None)

    # 1. Per-fate confirmatory table (formerly 40-row PDF table in A3)
    rows_a3 = []
    for short, result in confirmation["datasets"].items():
        a = result["A"]
        for fate, group in a["groups"].items():
            c_ga, c_w, c_t = group["GA"]["C"], group["GA-w"]["C"], group["twin"]["C"]
            n_ga, n_w = group["GA"]["N"], group["GA-w"]["N"]
            es = ratio(c_w - c_t, c_ga - c_t)
            q = ratio(n_w - n_ga, c_ga - c_w)
            skill = group.get("skill", {})
            k = float(skill["GA"]["mean"]) - float(skill["GA-w"]["mean"]) if ("GA" in skill and "GA-w" in skill) else None
            dec = a["rule_L"].get(fate, {})
            rows_a3.append([
                NAMES[short], fate, group["cells"], fmt(es), fmt(q), fmt(k),
                rule_l_text(dec.get("against_twin")), rule_l_text(dec.get("against_GA")),
            ])
    write_archived_tsv(
        ARCHIVE_DIR / "per_fate_confirmation.tsv",
        ["Dataset", "Fate", "Scored_cells", "e_S", "q", "K", "Rule_L_vs_twin", "Rule_L_vs_GA"],
        rows_a3,
    )

    # 2. Disjoint-draw 39-fate diagnostic table (formerly PDF table in A6)
    diag = read("e7b.json")
    rows_diag = []
    for r in diag["fates"]:
        q, pred = r["q_draws_1_5"], r["q_hat"]
        if q is None:
            outcome = "No measured ratio"
        elif pred is None:
            outcome = "Abstained"
        elif (q >= 1) == (pred >= 1):
            outcome = "Detected harm" if q >= 1 else "Correct benefit"
        else:
            outcome = "Missed harm" if q >= 1 else "False alarm"
        rows_diag.append([NAMES[r["dataset"]], r["fate"], fmt(q), fmt(pred), outcome])
    write_archived_tsv(
        ARCHIVE_DIR / "diagnostic_39fates.tsv",
        ["Cohort", "Thinned_fate", "Measured_q_draws2_6", "Predicted_q_hat", "Decision"],
        rows_diag,
    )

    # 3. Fate-level calibration breakdown (formerly PDF table in A7)
    cal = read("e10.json")
    full = read("e10_full.json")
    rows_cal = []
    for cohort, fates in cal.items():
        for fate, r in fates.items():
            for outcome, obs in r["observed_share_by_fate"].items():
                vals = (
                    obs, full[cohort]["bias_by_fate"][outcome],
                    r["GA"]["bias_by_fate"][outcome], r["GA-w"]["bias_by_fate"][outcome],
                    r["GA"]["brier_by_fate"][outcome], r["GA-w"]["brier_by_fate"][outcome],
                )
                rows_cal.append([NAMES[cohort], fate, outcome, *(fmt(v) for v in vals)])
    write_archived_tsv(
        ARCHIVE_DIR / "calibration_by_fate.tsv",
        ["Cohort", "Thinned_population", "Scored_outcome", "Observed_share", "Bias_full_GA", "Bias_GA", "Bias_GAw", "Brier_GA", "Brier_GAw"],
        rows_cal,
    )


def main():
    confirmation = json.loads(CONFIRM.read_text())
    prep = json.loads(PREP.read_text())
    common = json.loads(COMMON.read_text())
    tubes = json.loads(TUBES.read_text())
    prep_dir = ROOT / "results/prep"
    export_full_dump_tsvs(confirmation, prep_dir)

    def read_prep(name):
        return json.loads((prep_dir / name).read_text(), parse_constant=lambda _: None)

    counted = set(confirmation["across_design_A"]["datasets"])
    across = confirmation["across_design_A"]

    lines = [
        "# Additional file 1",
        "",
        "## Concise verification, study-level uncertainty and archive guide",
        "",
        "This supplement summarises the locked confirmation results, exploratory sensitivity tables, paired estimator contrasts, study-level uncertainty, physical-sort library audit, and protocol deviations (A1–A9). Full multi-page per-fate TSVs and verbatim frozen protocol files live inside `scRL3-supporting-records.zip`.",
        "",
        "### A1. Source records, code pins and public-input vignette",
        "",
        "All numbers trace directly to the SHA-256-indexed JSON/TSV files below (`results/protocol/FIXED.md` and `harness_pin.json` record the exact code pins inside `scRL3-supporting-records.zip`).",
        "",
        "| Record | Path | SHA-256 prefix |",
        "|---|---|---|",
        f"| Confirmation analysis | `{CONFIRM.relative_to(ROOT)}` | `{sha(CONFIRM)[:16]}` |",
        f"| Exploratory analyses (E1–E15) | `{PREP.relative_to(ROOT)}` | `{sha(PREP)[:16]}` |",
        f"| Frozen protocol & code hashes | `{FIXED.relative_to(ROOT)}` | `{sha(FIXED)[:16]}` |",
        f"| Exploratory plan | `{PREP_PROTOCOL.relative_to(ROOT)}` | `{sha(PREP_PROTOCOL)[:16]}` |",
        f"| Paired GA-w vs TMD-w outcomes | `{COMMON.relative_to(ROOT)}` | `{sha(COMMON)[:16]}` |",
        f"| IV4 day-9 library cross-tab | `{TUBES.relative_to(ROOT)}` | `{sha(TUBES)[:16]}` |",
        f"| Sample-size planning grid | `{SKILL_GRID.relative_to(ROOT)}` | `{sha(SKILL_GRID)[:16]}` |",
        f"| Figure mark provenance (882 rows) | `{PROVENANCE.relative_to(ROOT)}` | `{sha(PROVENANCE)[:16]}` |",
        "",
        "**Public-input vignette & reproduction.** The standalone vignette (`PUBLIC_VIGNETTE.md`, `public_vignette.py`) runs one controlled thinning on Scanpy’s PBMC example and checks predictions against `public_vignette_expected.json`. Run the commands below to reproduce the verification suite, Additional file 1, figures, and PDFs:",
        "",
        "- Verify math & sample sizes: `python manuscript_bmc/verify_numbers.py`",
        "- Reproduce Additional file 1: `python -B manuscript_bmc/build_additional_file.py`",
        "- Reproduce public vignette: `python -B manuscript_bmc/public_vignette.py --check`",
        "",
        "### A2. Protocol-locked retrospective validation by cohort and CREST guard",
        "",
        "Five longitudinal cohorts passed the shift guard (Twin/GA ≤ 0.25) under four-thread approximate neighbour search. CREST failed the approximate guard (Twin/GA = `0.4324`) and was excluded from the primary aggregate; under single-thread exact neighbours CREST passed (`0.109`), leaving the frozen confirmation verdict unchanged.",
        "",
        "| Dataset | Counted | Guard C(GA) | C(twin) | Twin/GA | e_S [95% CI] | Noise q [95% CI] | Skill loss K [95% CI] |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for short, result in confirmation["datasets"].items():
        a = result["A"]
        g = a["guard"]
        lines.append(
            f"| {NAMES[short]} | {'yes' if short in counted else 'no'} | "
            f"{fmt(g['C_GA'])} | {fmt(g['C_twin'])} | {fmt(ratio(g['C_twin'], g['C_GA']))} | "
            f"{ci(a['GA-w']['e_S'])} | {ci(a['GA-w']['q'])} | {ci(a['GA-w']['loss'])} |"
        )
    lines += [
        "",
        f"Across the {len(across['datasets'])} qualifying cohorts, Rules S ({upper(across['S'])}) and P ({upper(across['P'])}) passed, whereas Rule K ({upper(across['K'])}) missed the 0.02 margin. "
        "All 39 per-fate values (`e_S`, `q`, `K`, and Rule L) are archived in `archived_tables/per_fate_confirmation.tsv`.",
        "",
        "### A3. Exploratory analyses (E1–E15) and implementation check",
        "",
        "Exploratory analyses opened the confirmation cohorts under single-thread exact Euclidean kNN search to test weight sensitivity (E2, E3, E13), sort purity (E4), boundary-cutting gates (E5), feature selection (E11), CellRank 2 kernels (E6), component ablation (E9, E12), reweighted diffusion (E15), and fractional-weight vs integer-replication equivalence (E13 check).",
        "",
        "| Code | Analysis summary | Family | Counted | S (mean, UL) | P (mean, UL) | K (mean, UL) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    e_desc = {
        "E1|GA": "Exact kNN reference (f = 0.2, w = 5)",
        "E1|CR-CK": "CellRank 2 weighted connectivity kernel",
        "E1|CR-PT": "CellRank 2 weighted pseudotime kernel",
        "E9_pca|GA": "Ablation: PCA weighting only",
        "E9_lists|GA": "Ablation: neighbour-list cut weighting only",
        "E9_walk|GA": "Ablation: transition-walk weighting only",
        "E12_walk_pca|GA": "Ablation: walk + PCA weighting",
        "E12_walk_lists|GA": "Ablation: walk + list-cut weighting",
        "E12_pca_lists|GA": "Ablation: PCA + list-cut (no walk)",
        "E2_0.5|GA": "Weight error 0.5× (f = 0.10, w = 5)",
        "E2_0.75|GA": "Weight error 0.75× (f = 0.15, w = 5)",
        "E2_1.25|GA": "Weight error 1.25× (f = 0.25, w = 5)",
        "E2_1.5|GA": "Weight error 1.5× (f = 0.30, w = 5)",
        "E3_0.1|GA": "Severe thinning (f = 0.10, w = 10)",
        "E3_0.5|GA": "Mild thinning (f = 0.50, w = 2)",
        "E13_0.5|GA": "Fixed f = 0.2, weight 2.5 (weighted PCA)",
        "E13_0.75|GA": "Fixed f = 0.2, weight 3.75 (weighted PCA)",
        "E13_1.0|GA": "Fixed f = 0.2, true weight 5.0 (weighted PCA)",
        "E13_1.25|GA": "Fixed f = 0.2, weight 6.25 (weighted PCA)",
        "E13_1.5|GA": "Fixed f = 0.2, weight 7.5 (weighted PCA)",
        "E4_0.9|GA": "Impure sort, 90% purity",
        "E4_0.8|GA": "Impure sort, 80% purity",
        "E5_0.25_label|GA": "Boundary gate +25% maturing, weighted by label",
        "E5_0.25_gate|GA": "Boundary gate +25% maturing, weighted by gate",
        "E5_0.5_label|GA": "Boundary gate +50% maturing, weighted by label",
        "E5_0.5_gate|GA": "Boundary gate +50% maturing, weighted by gate",
        "E11|GA": "2,000 HVGs reselected on kept cells only",
        "E15|TMD": "Reweighted target-measure diffusion (TMD-w)",
    }
    ordered_keys = [k for k in e_desc if k in prep["analyses"]] + [
        k for k in prep["analyses"] if "across" in prep["analyses"][k] and k not in e_desc
    ]
    for key in ordered_keys:
        a = prep["analyses"][key]["across"]
        code, fam = key.rsplit("|", 1)
        lines.append(
            f"| {md_escape(code)} | {e_desc.get(key, code)} | {fam} | {len(a['datasets'])} | "
            f"{upper(a['S'])} | {upper(a['P'])} | {upper(a['K'])} |"
        )
    lines += [
        "",
        "At weight 5, weighted-covariance PCA (E13) and integer cell replication (E1) produced the same rule decisions across all cohorts (`e13_check.json`); maximum single-cell fate-share difference was `0.00013` (Cord blood), `0.00059` (iEP), `0.00073` (CREST), `0.00762` (In vivo), `0.01711` (LSK), `0.02294` (Cytokine), and `0.06522` (Transplant).",
        "",
        "### A4. Absolute graph errors and clonal calibration mechanism",
        "",
        "Under exact neighbours (E1), single-draw total variation (TV) and squared deviation (C + N) measure proximity to the full snapshot, while raw clonal Brier score compares thinned versus weighted forecasts against clonal outcomes (`e14.json`). Weighting moves predictions toward the unthinned graph, improving skill on iEP (−0.283 to +0.286, matching unthinned +0.323) while restoring an existing unthinned mast-cell overprediction on cord blood (−0.459 to −0.715, matching unthinned −0.827).",
        "",
        "| Cohort | TV (GA → GA-w → twin) | Squared dev. (GA → GA-w → twin) | Raw Brier GA-w − GA [95% CI] |",
        "|---|---|---|---:|",
    ]
    err = read_prep("e14.json")["datasets"]
    for ds, r in err.items():
        tv_str = f"{fmt(r['tv_one_draw']['GA'], 3)} → {fmt(r['tv_one_draw']['GA-w'], 3)} → {fmt(r['tv_one_draw']['twin'], 3)}"
        sq_str = f"{fmt(r['sq_change_one_draw']['GA'], 4)} → {fmt(r['sq_change_one_draw']['GA-w'], 4)} → {fmt(r['sq_change_one_draw']['twin'], 4)}"
        lines.append(f"| {NAMES[ds]} | {tv_str} | {sq_str} | {ci(r['raw_brier_GAw_minus_GA'])} |")
    lines += ["", "| Calibration contrast (`e10.json`) | Thinned fate | Corrected Brier (floor / GA / GA-w) | Skill (full / GA / GA-w) |", "|---|---|---:|---:|"]
    cal = read_prep("e10.json")
    full = read_prep("e10_full.json")
    for cohort, fates in cal.items():
        for fate, r in fates.items():
            lines.append(
                f"| {NAMES[cohort]} | {fate} | "
                f"{fmt(r['floor_corrected_brier'], 3)} / {fmt(r['GA']['corrected_brier'], 3)} / {fmt(r['GA-w']['corrected_brier'], 3)} | "
                f"{fmt(full[cohort]['skill'], 3)} / {fmt(r['skill']['GA'], 3)} / {fmt(r['skill']['GA-w'], 3)} |"
            )
    lines += ["", "Detailed per-outcome prediction biases are archived in `archived_tables/calibration_by_fate.tsv`.", ""]

    # A5. Disjoint-draw re-thinning diagnostic summary
    diag = read_prep("e7b.json")
    pairs = [r for r in diag["fates"] if r["q_hat"] is not None and r["q_draws_1_5"] is not None]
    correct = sum((r["q_hat"] >= 1) == (r["q_draws_1_5"] >= 1) for r in pairs)
    baseline = sum(r["q_draws_1_5"] < 1 for r in pairs)
    assert math.isclose(correct / len(pairs), diag["all"]["agreement"])
    assert math.isclose(baseline / len(pairs), diag["all"]["always_helps"])
    lo_d, hi_d = diag["spearman_bootstrap_over_datasets"]
    lines += [
        "### A5. Disjoint-draw diagnostic at the tested threshold",
        "",
        f"Across {len(pairs)} paired fates (draw 1 predicting q ≥ 1 on draws 2–6), the diagnostic achieved {correct}/{len(pairs)} ({fmt(diag['all']['agreement'], 3)}) accuracy versus {baseline}/{len(pairs)} ({fmt(diag['all']['always_helps'], 3)}) for always predicting benefit, with 6 of 9 alarms false and 3 of 5 true harms flagged (1 missed, 1 abstained). "
        f"Overall Spearman ρ was {fmt(diag['all']['spearman'], 3)} (dataset-bootstrap 95% CI {lo_d:.2f}–{hi_d:.2f}); leave-one-study-out checks follow, and all 39 fate rows live in `archived_tables/diagnostic_39fates.tsv`.",
        "",
        "| Omitted study | Paired fates | Spearman ρ | Diagnostic accuracy | Always-benefit accuracy |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, r in [("None (all studies)", diag["all"]), *diag["leave_one_source_out"].items()]:
        lines.append(f"| {label} | {r['n']} | {fmt(r['spearman'], 3)} | {fmt(r['agreement'], 3)} | {fmt(r['always_helps'], 3)} |")

    # A6. Paired comparison GA-w vs TMD-w
    c_rows = common["datasets"]
    lines += [
        "",
        "### A6. Paired comparison of weighted GA and weighted TMD on common outcomes",
        "",
        f"Across all {sum(r['fates'] for r in c_rows.values())} fates ({sum(r['matched_draws'] for r in c_rows.values())} paired draws, {sum(r['common_graph_cell_fates'] for r in c_rows.values()):,} scored cell–fate entries), weighted GA lowered raw clonal Brier error relative to weighted TMD in five of six cohorts (equal-cohort mean −0.01144; equal-study −0.01347, 95% CI −0.02704 to +0.00011).",
        "",
        "| Cohort / omission | Weighted GA − weighted TMD [95% CI] | Weighted − plain GA | Weighted − plain TMD | GA − TMD MSE (full GA / full TMD) |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, r in c_rows.items():
        lo, hi = r["paired_clone_ci95"]
        lines.append(
            f"| {NAMES[key]} | {r['brier_GAw_minus_TMDw']:+.5f} [{lo:+.5f}, {hi:+.5f}] | "
            f"{r['brier_weight_effect_GA']:+.5f} | {r['brier_weight_effect_TMD']:+.5f} | "
            f"{r['difference_on_full_GA']:+.5f} / {r['difference_on_full_TMD']:+.5f} |"
        )
    for label, values in [("Equal datasets", common["equal_dataset_mean"]), ("Equal studies", common["equal_source_mean"]), *((f"Without {nm}", row) for nm, row in common["leave_one_source_out"].items())]:
        lines.append(
            f"| {label} | {values['brier_GAw_minus_TMDw']:+.5f} | "
            f"{values['brier_weight_effect_GA']:+.5f} | {values['brier_weight_effect_TMD']:+.5f} | — |"
        )

    # A7. Study-level uncertainty and neighbour-search comparison
    exact = prep["analyses"]["E1|GA"]
    locked_ids = confirmation["across_design_A"]["datasets"]
    sources = {ds: row["source"] for ds, row in common["datasets"].items()}
    lines += [
        "",
        "### A7. Study-level uncertainty and neighbour-search comparison",
        "",
        "Cohorts within the same publication were averaged first before applying one-sided 95% Student t upper limits (t(0.95, k−1) SD / √k) across independent studies. Restricting exact neighbours to the original five cohorts isolates search algorithmic differences from CREST’s eligibility change.",
        "",
        "| Pipeline and cohort set | Unit | n | Residual shift e_S [95% UL] | Added noise q [95% UL] | Skill loss K [95% UL] |",
        "|---|---|---:|---:|---:|---:|",
    ]
    locked = {ds: confirmation["datasets"][ds]["A"]["GA-w"] for ds in locked_ids}
    for label, ids, recs in (
        ("Locked approximate (4 threads)", locked_ids, locked),
        ("Exact neighbours, same five (1 thread)", locked_ids, exact["datasets"]),
        ("Exact neighbours, all qualifying (1 thread)", exact["counted"], exact["datasets"]),
    ):
        studies = sorted({sources[ds] for ds in ids})
        coh_cols, stu_cols = [], []
        for metric in ("e_S", "q", "loss"):
            vals = {ds: recs[ds][metric]["value"] for ds in ids}
            by_s = [mean(vals[ds] for ds in ids if sources[ds] == s) for s in studies]
            for ests, cols in ((list(vals.values()), coh_cols), (by_s, stu_cols)):
                ub = mean(ests) + t.ppf(0.95, len(ests) - 1) * stdev(ests) / math.sqrt(len(ests))
                cols.append(f"{mean(ests):.4f} [{ub:.4f}]")
        lines.append(f"| {label} | Cohort | {len(ids)} | " + " | ".join(coh_cols) + " |")
        lines.append(f"| {label} | Study | {len(studies)} | " + " | ".join(stu_cols) + " |")
    lines += ["", "| Study-level paired raw Brier contrast (4 studies, df = 3) | Mean | Two-sided 95% t interval |", "|---|---:|---:|"]
    for title, key in (("Weighted GA minus weighted TMD", "brier_GAw_minus_TMDw"), ("Weighted minus unweighted GA", "brier_weight_effect_GA")):
        vals = [rec[key] for rec in common["by_source"].values()]
        half = t.ppf(0.975, len(vals) - 1) * stdev(vals) / math.sqrt(len(vals))
        lines.append(f"| {title} | {mean(vals):+.5f} | [{mean(vals)-half:+.5f}, {mean(vals)+half:+.5f}] |")

    # A8. Day-9 IV4 physical-sort library audit
    counts = tubes["annotations_by_library"]
    labels = sorted({label for row in counts.values() for label in row})
    lines += [
        "",
        "### A8. Day-9 IV4 library and expression annotations",
        "",
        f"Public metadata for the Weinreb in vivo day-9 IV4 harvest contain {tubes['harvest_rows']:,} cells across six libraries (GEO GSM4185643; Weinreb Supplementary Methods §2.6). "
        f"Although overall cohort harvest fractions (~10% Gr1+, ~50% Ter119+, ~100% other) are reported, neither GEO nor the supplement maps each individual IV4 library to specific gate and tissue retention fractions (SHA-256 `{tubes['sha256'][:16]}`).",
        "",
        "| Library | " + " | ".join(labels) + " | Total |",
        "|---|" + "---:|" * (len(labels) + 1),
    ]
    for lib, c_map in counts.items():
        vals = [c_map.get(name, 0) for name in labels]
        assert sum(vals) == tubes["library_totals"][lib]
        lines.append(f"| {lib} | " + " | ".join(map(str, [*vals, tubes["library_totals"][lib]])) + " |")

    # A9. Deviations, prior exposure and archive index
    lines += [
        "",
        "### A9. Protocol deviations, prior exposure and archive index",
        "",
        "The confirmation protocol and code were frozen on 26 November before weighting results were computed. Before running confirmation, the analyst had inspected prior benchmark outcomes (`scRL2`) on these datasets; all weighting estimands, decision thresholds, and adapter mappings were locked prior to scoring. Verbatim protocol logs (`FIXED.md`, `DEVIATIONS.md`, `PREP_PROTOCOL.md`) are preserved in `scRL3-supporting-records.zip`.",
        "",
        "| Deviation | Scope | Summary and impact on primary verdict |",
        "|---|---|---|",
        "| D1 | Transplant Design B omitted | Prepared per-cell fields lacked HSC/Kit library IDs; Transplant Design A and all primary tier-1 cohorts ran as specified (unaffected). |",
        "| D2 | Expression scaling tolerance | `CellTag-multi` snapshots (`ctm_lsk`, `ctm_iep`) were count-normalised per cell before log1p; adapter verifies per-cell scaling factor (max spread ≤ 8.5×10⁻⁷), changing zero values. |",
        "| D3 | Confirmation harness SHA pins | Seven benchmark truth/scoring modules plus dataset inputs and adapter were SHA-256 pinned in `harness_pin.json` before execution; runs abort on mismatch. |",
        "| D4 | Subdirectories for slash fates | CellTag LSK fates `Baso/Eos` and `Ery/Meg` map onto nested unit paths; parent directories (`A_Baso/`, `A_Ery/`, `TA_*`) were created with zero change to code or unit contents. |",
        "",
        "| Archive entry inside `scRL3-supporting-records.zip` | Contents archived for source verification | Linked figure or section |",
        "|---|---|---|",
        "| `results/protocol/confirmation/analysis.json`, `FIXED.md`, `DEVIATIONS.md`, `harness_pin.json` | Frozen confirmation results, code pins, and complete verbatim deviation ledger | Fig. 2, A2, A9 |",
        "| `PREP_PROTOCOL.md`, `results/prep/analysis.json`, `e7*.json`, `e10*.json`, `e13_check.json`, `e14.json` | Exploratory specifications and full exact-neighbour result JSONs (E0–E15) | Figs 2–5, A3–A5 |",
        "| `archived_tables/per_fate_confirmation.tsv`, `diagnostic_39fates.tsv`, `calibration_by_fate.tsv` | Complete multi-page per-fate confirmation (39 rows), diagnostic (39 rows), and bias breakdown tables | A2, A4, A5 |",
        "| `review/2026-12-02-round3/{common_outcomes,library_concordance}.json`, `skill_loss_design.tsv` | Paired GA-w/TMD-w Brier matrices, IV4 library cross-tab, and sample-size planning grid | Figs 4c, 5c, A6–A8 |",
        "| `manuscript_bmc/figures/provenance.tsv`, `public_vignette*` | Mark-level figure provenance (882 rows) and self-contained PBMC public vignette | Figs 1–5, A1 |",
    ]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
