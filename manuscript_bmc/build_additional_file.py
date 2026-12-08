#!/usr/bin/env python3
"""Build Additional file 1 (ADDITIONAL_FILE_1.md) and the archived TSV tables for scRL3.

Additional file 1 holds Figures S1-S6 (drawn by figures/make_supp_figures.py) with short captions and notes, and four
tables: S1 absent values, S2 estimator settings, S3 records, S4 protocol deviations. Every other tabulation is written
to archived_tables/*.tsv, which travels in scRL3-supporting-records.zip. Values are read from the records; nothing is
typed in by hand except the wording.

Run from the repository root:
    python -B manuscript_bmc/build_additional_file.py
"""

import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t

import archive_paths as AP  # noqa: E402  (archive paths and bytes, shared with build_latex.py)

ROOT = Path(__file__).resolve().parents[1]
CONFIRM = ROOT / "results/protocol/confirmation/analysis.json"
PREP = ROOT / "results/prep/analysis.json"
PREP_DIR = ROOT / "results/prep"
E16 = PREP_DIR / "E16/analysis.json"
E16_COUNT = PREP_DIR / "E16/count.json"
E17 = PREP_DIR / "E17/analysis.json"
E17_VERIFY = PREP_DIR / "E17/verify_stored.json"
E18 = PREP_DIR / "E18/analysis.json"
E18_SNAP = PREP_DIR / "E18/snapshots.json"
E18_COHORTS = ("cordblood", "crest", "ctm_lsk", "cytokine")
E19E = PREP_DIR / "E19_entrants/analysis.json"
E19E_ACCEPT = PREP_DIR / "E19_entrants/acceptance.json"
E19F = PREP_DIR / "E19_failure_map/analysis.json"
E20 = PREP_DIR / "E20/analysis.json"
E21 = PREP_DIR / "E21/analysis.json"
E22 = PREP_DIR / "E22/analysis.json"
E22_FORCED = PREP_DIR / "E22/forced_m1_check.json"
E23 = PREP_DIR / "E23/analysis.json"
E24 = PREP_DIR / "E24/analysis.json"
E24_SNAP = PREP_DIR / "E24/snapshots.json"
E24_COHORTS = ("invivo",)
E26 = PREP_DIR / "E26/analysis.json"
E26_SNAP = PREP_DIR / "E26/snapshots.json"
E26_COHORTS = ("ctm_iep",)
E26_GATE3 = PREP_DIR / "E26/gate3.json"
E26_AGREE = PREP_DIR / "E26/agreement.json"
E23_VERIFY = PREP_DIR / "E23/verify.json"
E25 = PREP_DIR / "E25/analysis.json"
E27 = PREP_DIR / "E27/analysis.json"
E7B = PREP_DIR / "e7b.json"
E10 = PREP_DIR / "e10.json"
E13_CHECK = PREP_DIR / "e13_check.json"
E14 = PREP_DIR / "e14.json"
PLANNING_FIX = ROOT / "results/protocol/planning/power_fixed.json"
FIXED = ROOT / "results/protocol/FIXED.md"
PREP_PROTOCOL = ROOT / "PREP_PROTOCOL.md"
ROUND3 = ROOT / "review/2026-12-02-round3"
COMMON = ROUND3 / "common_outcomes.json"
TUBES = ROUND3 / "library_concordance.json"
SKILL_GRID = ROUND3 / "skill_loss_design.tsv"
FIG_DIR = ROOT / "manuscript_bmc/figures"
PROVENANCE = FIG_DIR / "provenance.tsv"
PROVENANCE_FIG1 = FIG_DIR / "Fig1.provenance.tsv"
ARCHIVE_DIR = ROOT / "manuscript_bmc/archived_tables"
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
SHORT = {"invivo": "in vivo", "cytokine": "cytokine", "ctm_lsk": "LSK", "ctm_iep": "iEP", "crest": "CREST",
         "cordblood": "cord blood", "rodriguez": "transplant"}
SIX = ["invivo", "cytokine", "ctm_lsk", "ctm_iep", "crest", "cordblood"]
ENTRANTS = [("palantir", "Palantir"), ("wot", "Waddington-OT"), ("moscot", "moscot"), ("statot", "StationaryOT"),
            ("stemnet", "STEMNET")]
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}


# ------------------------------------------------------------------------------------------------ helpers
def load(path: Path):
    return json.loads(path.read_text(), parse_constant=lambda _: None)


def sha(path: Path) -> str:
    """SHA-256 of the record as the attached archive holds it (archive_paths.py)."""
    return AP.archived_sha256(str(path.relative_to(ROOT)))


def rel(path: Path) -> str:
    """The record's path in the attached archive."""
    return AP.archive_path(str(path.relative_to(ROOT)))


def fmt(value, digits=4):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "NA"
    value = float(value)
    if abs(value) >= 1000 or (value and abs(value) < 10 ** (-digits)):
        return f"{value:.3g}"
    return f"{value:.{digits}f}".rstrip("0").rstrip(".")


def f3(value) -> str:
    """Three decimals with a typographic minus, for prose."""
    return f"{float(value):.3f}".replace("-", "−")


def sci(value, digits: int = 1) -> str:
    """a × 10⁻ⁿ with superscript exponent, for prose."""
    mant, exp = f"{float(value):.{digits}e}".split("e")
    return f"{mant} × 10{str(int(exp)).translate(str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'))}"


def ratio(num, den):
    return num / den if den else None


def upper_t(vals):
    m = mean(vals)
    return m, m + float(t.ppf(0.95, len(vals) - 1)) * stdev(vals) / math.sqrt(len(vals))


def write_tsv(name: str, headers: list[str], rows: list[list[object]]) -> str:
    path = ARCHIVE_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(headers)
        for r in rows:
            w.writerow(["NA" if v is None else fmt(v, 6) if isinstance(v, float) else v for v in r])
    return name


def rules_met(a: dict) -> str:
    if not a["S"]["holds"]:
        return "none (S fails)"
    return ", ".join(r for r in ("S", "P", "K") if a[r]["holds"])


def rule_l_text(item):
    if not item:
        return "NA"
    return f"{fmt(item['value'])} [{fmt(item['ci95'][0])}, {fmt(item['ci95'][1])}] {item['verdict']}"


# ------------------------------------------------------------------------------------------------ archived tables
def archive_tables() -> list[str]:
    """Write every tabulation that is not one of Tables S1-S4 to archived_tables/; return the file names."""
    written = []
    conf = load(CONFIRM)
    prep = load(PREP)
    common = load(COMMON)

    # Per-fate locked results
    rows = []
    for ds, result in conf["datasets"].items():
        a = result["A"]
        for fate, g in a["groups"].items():
            c_ga, c_w, c_t = g["GA"]["C"], g["GA-w"]["C"], g["twin"]["C"]
            n_ga, n_w = g["GA"]["N"], g["GA-w"]["N"]
            skill = g.get("skill", {})
            k = float(skill["GA"]["mean"]) - float(skill["GA-w"]["mean"]) if ("GA" in skill and "GA-w" in skill) else None
            dec = a["rule_L"].get(fate, {})
            rows.append([NAMES[ds], fate, g["cells"], fmt(ratio(c_w - c_t, c_ga - c_t)), fmt(ratio(n_w - n_ga, c_ga - c_w)),
                         fmt(k), rule_l_text(dec.get("against_twin")), rule_l_text(dec.get("against_GA"))])
    written.append(write_tsv("per_fate_confirmation.tsv",
                             ["Dataset", "Fate", "Scored_cells", "e_S", "q", "K", "Rule_L_vs_twin", "Rule_L_vs_GA"], rows))

    # Locked evaluation by dataset
    counted = set(conf["across_design_A"]["datasets"])
    rows = []
    for ds, result in conf["datasets"].items():
        a, g = result["A"], result["A"]["guard"]
        row = [NAMES[ds], "yes" if ds in counted else "no", g["C_GA"], g["C_twin"], ratio(g["C_twin"], g["C_GA"])]
        for m in ("e_S", "q", "loss"):
            row += [a["GA-w"][m]["value"], a["GA-w"][m]["ci95"][0], a["GA-w"][m]["ci95"][1]]
        rows.append(row)
    written.append(write_tsv("locked_by_dataset.tsv",
                             ["Dataset", "In_mean", "C_GA", "C_twin", "Twin_over_GA", "e_S", "e_S_ci_low", "e_S_ci_high",
                              "q", "q_ci_low", "q_ci_high", "K", "K_ci_low", "K_ci_high"], rows))

    # Exploratory analyses E1-E17 (Fig. S1)
    e16 = load(E16)
    e17 = load(E17)
    desc = {
        "E1|GA": "Reference (f = 0.2, w = 5)", "E1|CR-CK": "CellRank 2 connectivity kernel, weighted",
        "E1|CR-PT": "CellRank 2 pseudotime kernel, weighted", "E9_pca|GA": "Components weighted only",
        "E9_lists|GA": "Neighbour lists weighted only", "E9_walk|GA": "Transition probabilities weighted only",
        "E12_walk_pca|GA": "Transitions and components", "E12_walk_lists|GA": "Transitions and neighbour lists",
        "E12_pca_lists|GA": "Components and lists, no transitions", "E2_0.5|GA": "Weight error 0.5x (f = 0.10, w = 5)",
        "E2_0.75|GA": "Weight error 0.75x (f = 0.15, w = 5)", "E2_1.25|GA": "Weight error 1.25x (f = 0.25, w = 5)",
        "E2_1.5|GA": "Weight error 1.5x (f = 0.30, w = 5)", "E3_0.1|GA": "Retention 0.1, weight 10",
        "E3_0.5|GA": "Retention 0.5, weight 2", "E13_0.5|GA": "f = 0.2, weight 2.5 (weighted covariance)",
        "E13_0.75|GA": "f = 0.2, weight 3.75 (weighted covariance)", "E13_1.0|GA": "f = 0.2, weight 5 (weighted covariance)",
        "E13_1.25|GA": "f = 0.2, weight 6.25 (weighted covariance)", "E13_1.5|GA": "f = 0.2, weight 7.5 (weighted covariance)",
        "E4_0.9|GA": "Sort purity 90%", "E4_0.8|GA": "Sort purity 80%",
        "E5_0.25_label|GA": "Gate +25% maturing cells, weighted by label",
        "E5_0.25_gate|GA": "Gate +25% maturing cells, weighted by gate",
        "E5_0.5_label|GA": "Gate +50% maturing cells, weighted by label",
        "E5_0.5_gate|GA": "Gate +50% maturing cells, weighted by gate",
        "E11|GA": "2,000 variable genes chosen on kept cells", "E15|TMD": "Target-measure diffusion, weighted",
    }

    def across_row(code, label, fam, a):
        return [code, label, fam, len(a["datasets"]), a["S"]["mean"], a["S"]["upper"], a["P"]["mean"], a["P"]["upper"],
                a["K"]["mean"], a["K"]["upper"]]

    rows = []
    for key, label in desc.items():
        code, fam = key.rsplit("|", 1)
        rows.append(across_row("E6" if fam in ("CR-CK", "CR-PT") else code, label, fam, prep["analyses"][key]["across"]))
    rows.append(across_row("E16", "f = 0.2, weight n/round(fn)", "GA", e16["variants"]["exact"]["across_six"]))
    for st, label in (("nominal", "24 draws, w = 5"), ("exact", "24 draws, weight n/round(fn)")):
        rows.append(across_row("E17", label, "GA", e17["settings"][st]["by_R"]["24"]["across_six"]))
    written.append(write_tsv("exploratory_overview.tsv",
                             ["Code", "Analysis", "Estimator", "n", "e_S_mean", "e_S_upper", "q_mean", "q_upper", "K_mean",
                              "K_upper"], rows))

    # E17 variance split and jackknife ratios (Fig. S2a-b)
    rows = []
    for st in ("nominal", "exact"):
        for R in ("6", "24"):
            vd = e17["settings"][st]["by_R"][R]["variance_decomposition_six"]
            for key, name in (("S_eS", "e_S"), ("P_q", "q"), ("K_loss", "K")):
                v = vd[key]
                rows.append([st, R, name, v["mean"], v["upper_t95"], 100 * v["share_draws"], 100 * v["share_clones"],
                             100 * v["share_datasets"], v["implied_R_inf_upper"]])
    written.append(write_tsv("e17_variance_split.tsv",
                             ["Weights", "Draws", "Statistic", "Mean", "Upper_limit", "Draws_pct", "Clones_pct",
                              "Datasets_pct", "Upper_limit_unlimited_draws"], rows))
    rows = []
    for st in ("nominal", "exact"):
        js = e17["settings"][st]["jackknife_summary"]
        for R in ("3", "6", "12"):
            rows.append([st, R, *(js[R][m]["rand200_median_of_ratio_means"]
                                  for m in ("e_S", "q", "K", "C_GA", "C_GAw", "C_twin", "N_GA", "N_GAw"))])
    written.append(write_tsv("e17_jackknife_ratio.tsv",
                             ["Weights", "Draws_per_block", "e_S", "q", "K", "C_GA", "C_GAw", "C_twin", "N_GA", "N_GAw"],
                             rows))

    # Study-level means (Fig. S2c) and study-level Brier intervals (Fig. S5a)
    exact = prep["analyses"]["E1|GA"]
    locked_ids = conf["across_design_A"]["datasets"]
    sources = {ds: row["source"] for ds, row in common["datasets"].items()}
    locked = {ds: conf["datasets"][ds]["A"]["GA-w"] for ds in locked_ids}
    rows = []
    for label, ids, recs in (("Locked approximate, four threads", locked_ids, locked),
                             ("Exact, same five datasets", locked_ids, exact["datasets"]),
                             ("Exact, all six passing the guard", exact["counted"], exact["datasets"])):
        studies = sorted({sources[ds] for ds in ids})
        for unit in ("Dataset", "Study"):
            row = [label, unit, len(ids) if unit == "Dataset" else len(studies)]
            for metric in ("e_S", "q", "loss"):
                vals = {ds: recs[ds][metric]["value"] for ds in ids}
                ests = list(vals.values()) if unit == "Dataset" else [mean(vals[ds] for ds in ids if sources[ds] == s)
                                                                       for s in studies]
                row += list(upper_t(ests))
            rows.append(row)
    written.append(write_tsv("study_level_means.tsv",
                             ["Search_and_datasets", "Unit", "n", "e_S_mean", "e_S_upper", "q_mean", "q_upper", "K_mean",
                              "K_upper"], rows))
    rows = []
    for title, key in (("Weighted GA minus weighted TMD", "brier_GAw_minus_TMDw"),
                       ("Weighted minus unweighted GA", "brier_weight_effect_GA")):
        vals = [r[key] for r in common["by_source"].values()]
        half = float(t.ppf(0.975, len(vals) - 1)) * stdev(vals) / math.sqrt(len(vals))
        rows.append([title, len(vals), mean(vals), mean(vals) - half, mean(vals) + half])
    written.append(write_tsv("study_level_brier.tsv", ["Difference", "Studies", "Mean", "t95_low", "t95_high"], rows))

    # Weighted GA against weighted TMD on common outcomes (Figs 4c, S5a-b), all rows filled from the record
    rows = []
    for key, r in common["datasets"].items():
        lo, hi = r["paired_clone_ci95"]
        rows.append([NAMES[key], r["brier_GAw_minus_TMDw"], lo, hi, r["brier_weight_effect_GA"],
                     r["brier_weight_effect_TMD"], r["difference_on_full_GA"], r["difference_on_full_TMD"]])
    for label, v in [("Equal datasets", common["equal_dataset_mean"]), ("Equal studies", common["equal_source_mean"]),
                     *((f"Without {nm}", row) for nm, row in common["leave_one_source_out"].items())]:
        rows.append([label, v["brier_GAw_minus_TMDw"], "", "", v["brier_weight_effect_GA"], v["brier_weight_effect_TMD"],
                     v["difference_on_full_GA"], v["difference_on_full_TMD"]])
    written.append(write_tsv("common_outcomes_ga_tmd.tsv",
                             ["Dataset_or_set", "Brier_GAw_minus_TMDw", "paired_clone_ci95_low", "paired_clone_ci95_high",
                              "Brier_weighted_minus_unweighted_GA", "Brier_weighted_minus_unweighted_TMD",
                              "SqErr_GAw_minus_TMDw_to_full_GA", "SqErr_GAw_minus_TMDw_to_full_TMD"], rows))

    # Absolute errors and raw Brier (E14), calibration (E10), biases by outcome
    err = load(E14)["datasets"]
    rows = []
    for ds, r in err.items():
        b = r["raw_brier_GAw_minus_GA"]
        rows.append([NAMES[ds], *(r["tv_one_draw"][x] for x in ("GA", "GA-w", "twin")),
                     *(r["sq_change_one_draw"][x] for x in ("GA", "GA-w", "twin")), b["value"], b["ci95"][0], b["ci95"][1]])
    written.append(write_tsv("absolute_errors_e14.tsv",
                             ["Dataset", "TV_GA", "TV_GAw", "TV_twin", "SqDev_GA", "SqDev_GAw", "SqDev_twin",
                              "RawBrier_GAw_minus_GA", "ci95_low", "ci95_high"], rows))
    cal, full = load(E10), load(PREP_DIR / "e10_full.json")
    rows = [[NAMES[c], fate, r["floor_corrected_brier"], r["GA"]["corrected_brier"], r["GA-w"]["corrected_brier"],
             full[c]["skill"], r["skill"]["GA"], r["skill"]["GA-w"]] for c, fates in cal.items() for fate, r in fates.items()]
    written.append(write_tsv("calibration_e10.tsv",
                             ["Dataset", "Thinned_fate", "Corrected_Brier_floor", "Corrected_Brier_GA",
                              "Corrected_Brier_GAw", "Skill_unthinned", "Skill_GA", "Skill_GAw"], rows))
    rows = []
    for c, fates in cal.items():
        for fate, r in fates.items():
            for outcome, obs in r["observed_share_by_fate"].items():
                rows.append([NAMES[c], fate, outcome, obs, full[c]["bias_by_fate"][outcome], r["GA"]["bias_by_fate"][outcome],
                             r["GA-w"]["bias_by_fate"][outcome], r["GA"]["brier_by_fate"][outcome],
                             r["GA-w"]["brier_by_fate"][outcome]])
    written.append(write_tsv("calibration_by_fate.tsv",
                             ["Cohort", "Thinned_population", "Scored_outcome", "Observed_share", "Bias_full_GA", "Bias_GA",
                              "Bias_GAw", "Brier_GA", "Brier_GAw"], rows))

    # Re-thinning diagnostic: all 39 fates and by study left out (Figs 5b, S5c)
    diag = load(E7B)
    rows = []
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
        rows.append([NAMES[r["dataset"]], r["fate"], fmt(q), fmt(pred), outcome])
    written.append(write_tsv("diagnostic_39fates.tsv",
                             ["Cohort", "Thinned_fate", "Measured_q_draws2_6", "Predicted_q_hat", "Decision"], rows))
    rows = [[label, r["n"], r["spearman"], r["agreement"], r["always_helps"]]
            for label, r in [("None (all studies)", diag["all"]), *diag["leave_one_source_out"].items()]]
    written.append(write_tsv("diagnostic_by_study.tsv",
                             ["Study_left_out", "Paired_fates", "Spearman_rho", "Diagnostic_right", "Always_benefit_right"],
                             rows))

    # IV4 day-9 libraries (Fig. S5d)
    tubes = load(TUBES)
    counts = tubes["annotations_by_library"]
    labels = sorted({lab for row in counts.values() for lab in row})
    rows = []
    for lib, c_map in counts.items():
        vals = [c_map.get(lab, 0) for lab in labels]
        assert sum(vals) == tubes["library_totals"][lib]
        rows.append([lib, *vals, tubes["library_totals"][lib]])
    written.append(write_tsv("iv4_libraries.tsv", ["Library", *labels, "Total"], rows))

    # Full-size snapshots (E18, E24, E26; Fig. S4a)
    rows = []
    for st in ("nominal", "exact"):
        for rec_, snap_, cohorts_ in ((E18, E18_SNAP, E18_COHORTS), (E24, E24_SNAP, E24_COHORTS), (E26, E26_SNAP, E26_COHORTS)):
          e18, snaps = load(rec_), load(snap_)
          for ds in cohorts_:
            r = e18["settings"][st]["common_fates"]["datasets"][ds]
            v, al = r["vs_12k"], r["alignment"]
            rows.append([st, NAMES[ds], snaps[ds]["cells"], ", ".join(al["added_ends"]) or "none",
                         100 * al["mean_added_mass_units"] if al["added_ends"] else 0.0, v["12k_e_S"], r["e_S"]["value"],
                         v["12k_q"], r["q"]["value"], v["12k_loss"], r["loss"]["value"],
                         ", ".join(k for k, key in (("S", "rule_S"), ("P", "rule_P"), ("K", "rule_K")) if r[key]) or "none"])
    written.append(write_tsv("fullsize_e18_e24_e26.tsv",
                             ["Weights", "Dataset", "Cells", "Added_fates", "Added_fates_GAw_share_pct", "e_S_12k",
                              "e_S_full", "q_12k", "q_full", "K_12k", "K_full", "Rules_met_full"], rows))

    # Five other estimators (E19; Figs 6a, S6a), by dataset, and the failure map (Fig. 6b)
    e19e, e19f = load(E19E), load(E19F)
    rows = []
    for key, label in ENTRANTS:
        for st in ("nominal", "exact"):
            v = e19e["tools"][key][st]
            n = len(v["counted"])
            if n >= 4:
                a = v["across_six"]
                vals = [a[m][x] for m in ("S", "P", "K") for x in ("mean", "upper")]
                verdict = rules_met(a)
            else:
                vals, verdict = ["NA"] * 6, f"no verdict (guard on {n} of 6)"
            rows.append([label, st, n, *vals, verdict])
    written.append(write_tsv("e19_estimators.tsv",
                             ["Estimator", "Weights", "n", "e_S_mean", "e_S_upper", "q_mean", "q_upper", "K_mean", "K_upper",
                              "Rules_met"], rows))
    rows = []
    for key, label in ENTRANTS:
        for st in ("nominal", "exact"):
            for ds in SIX:
                r = e19e["tools"][key][st]["datasets"][ds]
                rows.append([label, st, NAMES[ds], "yes" if r["guard"] else "no", r["e_S"]["value"], r["q"]["value"],
                             r["loss"]["value"]])
    written.append(write_tsv("e19_by_dataset.tsv",
                             ["Estimator", "Weights", "Dataset", "Guard", "e_S", "q", "K"], rows))
    rows = [[r["design"], r["alpha"], r["f"], r["k"], r["guard_pass"], r["e_S"]["mean"], r["e_S"]["upper"], r["q"]["upper"],
             "yes" if r["pass_SP"] else "no"] for r in e19f["grid"]]
    written.append(write_tsv("failure_map_e19.tsv",
                             ["Design", "Weight_times_1_over_f", "f", "k", "Guard_of_20", "e_S_mean", "e_S_upper",
                              "q_upper", "Rules_S_and_P"], rows))

    # Joint thinning (E20; Figs 3, S4b-d)
    e20 = load(E20)
    arms = [("unequal_pairs", "Pairs, 0.1 and 0.5"), ("equal_pairs", "Pairs, 0.2 and 0.2"),
            ("triple", "Three, 0.1, 0.2 and 0.5"), ("singles_0.1", "One, 0.1"), ("singles_0.2", "One, 0.2"),
            ("singles_0.5", "One, 0.5")]
    rows = []
    for arm, label in arms:
        for st in ("nominal", "exact"):
            rec = e20["real"][st]["arms"][arm]
            a = rec["across"]
            rows.append([label, st, len(rec["counted"]), a["S"]["mean"], a["S"]["upper"], a["P"]["mean"], a["P"]["upper"],
                         a["K"]["mean"], a["K"]["upper"], rules_met(a)])
    written.append(write_tsv("e20_joint_datasets.tsv",
                             ["Thinning", "Weights", "n", "e_S_mean", "e_S_upper", "q_mean", "q_upper", "K_mean", "K_upper",
                              "Rules_met"], rows))
    sim_arms = [("unequal_pairs", "Pairs, 0.1 and 0.5 (both orders)"), ("equal_pairs", "Pairs, 0.2 and 0.2"),
                ("triples", "Three, 0.1, 0.2 and 0.5 (all orders)"), ("singles_0.1", "One, 0.1"),
                ("singles_0.2", "One, 0.2"), ("singles_0.5", "One, 0.5")]
    rows = []
    for arm, label in sim_arms:
        a = e20["sim"]["arms"][arm]
        rows.append([label, a["guard_pass"], a["e_S"]["mean"], a["e_S"]["upper"], a["q"]["mean"], a["q"]["upper"],
                     "held" if a["pass_SP"] else "failed"])
    written.append(write_tsv("e20_joint_simulations.tsv",
                             ["Thinning", "Guard_of_20", "e_S_mean", "e_S_upper", "q_mean", "q_upper", "Rules_S_and_P"],
                             rows))

    # Neighbour-list cut (E21; Figs 6c, S6b-c)
    e21 = load(E21)
    grid = {(r["k"], r["f"], r["variant"]): r for r in e21["sim_grid"]}
    wins = {(r["variant"], r["k"], r["f"]): r["wins_below_L"] for r in e21["sim_paired_vs_L"]}
    rows = []
    for k in sorted({r["k"] for r in e21["sim_grid"]}):
        for f in sorted({r["f"] for r in e21["sim_grid"]}):
            row = [k, f]
            for v in ("L", "F", "M5", "U"):
                row += [grid[(k, f, v)]["e_S"]["mean"], grid[(k, f, v)]["q"]["mean"], "" if v == "L" else wins[(v, k, f)]]
            rows.append(row)
    written.append(write_tsv("e21_cut_simulations.tsv",
                             ["k", "f", "L_e_S", "L_q", "L_wins", "F_e_S", "F_q", "F_wins_below_L", "M5_e_S", "M5_q",
                              "M5_wins_below_L", "U_e_S", "U_q", "U_wins_below_L"], rows))
    d21 = e21["real_descriptive"]
    rows = []
    for fs_ in sorted(d21, key=float):
        for v in ("L", "F", "M5", "U"):
            vals = [d21[fs_]["variants"][v]["datasets"][d]["e_S"]["value"] for d in SIX
                    if d21[fs_]["variants"][v]["datasets"][d]["guard"]]
            rows.append([fs_, v, len(vals), *upper_t(vals), sum(d21[fs_]["included_counts"].values())])
    written.append(write_tsv("e21_datasets.tsv", ["f", "Variant", "n", "e_S_mean", "e_S_upper", "Fates_thinned_of_39"], rows))

    # moscot readouts and unit-weight checks (E22; Fig. S6d-e)
    e22, forced = load(E22), load(E22_FORCED)
    rows = []
    for ro in ("scaled", "unscaled"):
        for st in ("nominal", "exact"):
            a = e22["readouts"][ro][st]["across_six"]
            rows.append([ro, st, a["S"]["mean"], a["S"]["upper"], a["P"]["mean"], a["P"]["upper"], a["K"]["mean"],
                         a["K"]["upper"], rules_met(a)])
    written.append(write_tsv("e22_readouts.tsv",
                             ["Readout", "Weights", "e_S_mean", "e_S_upper", "q_mean", "q_upper", "K_mean", "K_upper",
                              "Rules_met"], rows))
    vm = e22["verify_m1"]
    rows = [[NAMES[d], vm["datasets"][d]["max_abs_diff"], vm["datasets"][d]["p99_abs_diff"],
             "yes" if vm["datasets"][d]["same_nan"] else "no"] for d in SIX]
    written.append(write_tsv("e22_unit_weight_readouts.tsv",
                             ["Dataset", "Largest_difference", "p99_difference", "Same_cells_without_value"], rows))
    rows = [[label, forced["tools"][key]["max_abs_diff"], "yes" if forced["tools"][key]["same_nan"] else "no"]
            for key, label in ENTRANTS]
    written.append(write_tsv("e22_forced_unit_weights.tsv", ["Estimator", "Largest_difference", "Same_cells_without_value"],
                             rows))

    # Single-cell error and near-ties (E23; Fig. S3)
    e23 = load(E23)
    rows = []
    for fam, block, ests in (("GA", e23["e23a"]["errors_vs_full_GA"], ("GA", "GA-w_nominal", "GA-w_exact", "twin")),
                             ("CR-CK", e23["e23b"]["errors_vs_full_CRCK"],
                              ("CR-CK", "CR-CK-w_nominal", "CR-CK-w_exact", "CR-CK_twin"))):
        for est in ests:
            for ds in [*SIX, "pooled"]:
                s = (block[est]["pooled"] if ds == "pooled" else block[est]["datasets"][ds])["abs_err_thinned"]
                rows.append([fam, est, "Pooled" if ds == "pooled" else NAMES[ds], s["n"], s["q25"], s["median"], s["q75"],
                             s["p95"], s["max"], s["share_gt_0_05"], s["share_gt_0_10"]])
    written.append(write_tsv("e23_cell_errors.tsv",
                             ["Family", "Estimator", "Dataset", "Cells", "q25", "Median", "q75", "p95", "Max",
                              "Share_above_0.05", "Share_above_0.10"], rows))
    rows = []
    for ds in [*SIX, "pooled"]:
        rr = e23["reading_rule"]["pooled" if ds == "pooled" else "datasets"]
        rr = rr if ds == "pooled" else rr[ds]
        ga = e23["e23a"]["tie_sensitivity"]["vs_E1"]
        ck = e23["e23b"]["tie_sensitivity"]["vs_E1"]
        ga_s = (ga["pooled"] if ds == "pooled" else ga["datasets"][ds])["max_col"]["cell_summary"]["max"]
        ck_s = (ck["pooled"] if ds == "pooled" else ck["datasets"][ds])["max_col"]["cell_summary"]["max"]
        rows.append(["Pooled" if ds == "pooled" else NAMES[ds], rr["n_units"], rr["GAw_count"], rr["CRCK_count"], ga_s, ck_s])
    written.append(write_tsv("e23_tie_sensitivity.tsv",
                             ["Dataset", "Thinned_samples", "GAw_samples_above_0.05", "CKw_samples_above_0.05",
                              "GAw_largest_change", "CKw_largest_change"], rows))

    # Failure map with explicitly exact search (E25)
    e25 = load(E25)
    rows = [[r["k"], r["f"], r["nominal_weight"], r["guard_pass"], r["e_S"]["mean"], r["e_S"]["upper"], r["q"]["upper"],
             "yes" if r["pass_SP"] else "no", r["vs_e19"]["e_S_mean_diff"], r["vs_e19"]["q_upper_diff"],
             "yes" if (r["vs_e19"]["verdict_S_changed"] or r["vs_e19"]["verdict_P_changed"]) else "no"] for r in e25["grid"]]
    written.append(write_tsv("e25_exact_failure_map.tsv",
                             ["k", "f", "Weight", "Guard_of_20", "e_S_mean", "e_S_upper", "q_upper", "Rules_S_and_P",
                              "e_S_mean_minus_E19", "q_upper_minus_E19", "Verdict_changed"], rows))
    return written


# ------------------------------------------------------------------------------------------------ Additional file text
def figure_block(n: int, title: str, caption: str, note: str | None = None) -> list[str]:
    lines = ["", f"![Figure S{n}](figures/FigS{n}.pdf)", "", f"**Figure S{n}. {title}** {caption}"]
    if note:
        lines += ["", note]
    return lines


def figures() -> list[str]:
    e13 = load(E13_CHECK)["datasets"]
    lo_ds = min(e13, key=e13.get)
    hi_ds = max(e13, key=e13.get)
    e23 = load(E23)
    ver23 = load(E23_VERIFY)
    assert ver23["passed"] and ver23["n_units_passed"] == ver23["n_units_checked"]
    assert e23["e23b"]["integrity"]["max_gaw_exact_check_diff"] == 0.0 and e23["e23b"]["integrity"]["units_checked"] == 234
    rr = e23["reading_rule"]
    assert rr["verdict_CRCK_less_tie_sensitive"] and rr["n_datasets_CRCK_strictly_lower"] >= 4
    e18 = load(E18)
    allf = e18["settings"]["nominal"]["all_fates"]["across"]
    al = {ds: e18["settings"]["nominal"]["common_fates"]["datasets"][ds]["alignment"] for ds in ("cytokine", "ctm_lsk")}
    ver20 = load(E20)["verify"]
    assert ver20["passed"] and ver20["checked"] == ver20["expected"]
    g26, agree26 = load(E26_GATE3), load(E26_AGREE)
    assert g26["passed"] and len(g26["readings"]) == 12 and not load(E26)["pending"]
    assert len(agree26["datasets"]) == 6 and all(v["passed"] for d in agree26["datasets"].values() for v in d.values())
    agree_max = max(v["max_abs_diff"] for d in agree26["datasets"].values() for v in d.values())
    tubes = load(TUBES)
    lines = ["", "## Supplementary figures"]
    lines += figure_block(
        1, "Exploratory analyses E1–E17.",
        "(a) Residual shift e_S, (b) added noise q and (c) clonal skill loss K, mean (dot) and one-sided 95% upper limit "
        "(bar end) over the datasets that passed the guard, with exact neighbours: six datasets, five for the pseudotime "
        "kernel. Values beyond the axis are printed as mean [upper limit]; dashed lines mark the rule limits.",
        f"At weight 5 the weighted covariance (E13) and replication of each kept cell (E1) gave the same rule decisions on "
        f"every dataset; single-cell shares differed by at most {fmt(e13[lo_ds], 2 if e13[lo_ds] >= 0.01 else 5)} "
        f"({SHORT[lo_ds]}) to {fmt(e13[hi_ds], 3)} ({SHORT[hi_ds]}) (`results/prep/e13_check.json`). The two routes compute "
        "the same weighted components with different arithmetic, and their rounding can reorder neighbours whose "
        "distances nearly tie.")
    lines += figure_block(
        2, "Draws, clones and studies as sources of uncertainty.",
        "(a) Share (%) of the variance of each mean over datasets that comes from draws (dark grey; the mean jackknife "
        "variance within a dataset), clones (mid grey; the mean bootstrap variance, under 1%) and datasets (light grey; "
        "the remainder), at 6 and 24 draws per fate (E17). (b) Jackknife variance divided by the variance between disjoint "
        "blocks of 3, 6 or 12 draws: the median over the six datasets of the ratio of means over 200 random partitions; "
        "above 1 the jackknife is conservative. (c) Means over datasets (filled) and over studies (open) with one-sided "
        "95% upper limits, for the locked approximate search and for exact search on the same five datasets (three "
        "studies) and on all six (four studies); study means average the datasets of each study first.")
    lines += figure_block(
        3, "Single-cell error and sensitivity to near-ties (E23, post hoc).",
        "(a, b) Absolute difference between the thinned fate's share in one draw and its unthinned share, over all scored "
        "cells of the 234 thinned samples, for graph absorption (a; GA, GA-w with nominal and exact weights, uniform twin) "
        "and CellRank 2's connectivity kernel (b; CK, CK-w with nominal and exact weights, twin), each against its own "
        "unthinned graph. Boxes span the quartiles, ticks mark medians, whiskers reach the 95th percentile and dots the "
        "largest value; log axis, with values below 1.5 × 10⁻⁴ drawn at that floor; dashed line at 0.05. (c) Thinned "
        "samples in which some cell's share changed by more than 0.05 between nominal and exact weights, for GA-w (filled) "
        "and CK-w (open), with the counts. (d) Largest such change over cells.",
        f"E23 read the stored units of E1 and E16 and ran the connectivity kernel with exact weights on the same 234 draws. "
        f"{WORDS[ver23['n_units_checked']].capitalize()} nominal-weight kernel units reproduced the stored results bit for "
        f"bit, and the graph built with exact weights matched E16's in all 234 units (largest difference 0). The kernel was "
        f"to be called less sensitive to near-ties if its share of samples changed by more than 0.05 was lower than "
        f"GA-w's on at least four of the six datasets (`results/prep/E23/PLAN.md`).")
    lines += figure_block(
        4, "Full-size snapshots (E18, E24, E26) and joint thinning (E20).",
        "(a) e_S, q and K from 12,000 cells to the full snapshot for cord blood, CREST, LSK, cytokine, in vivo and iEP "
        "(cells in brackets; iEP from E26, post hoc), with nominal (solid line, filled) and exact weights (dashed line,"
        " open). (b–d) e_S, q and K, mean and one-sided 95% upper limit, when two end populations were thinned to 0.1 "
        "and 0.5 (the reading named in advance) or both to 0.2, the three largest to 0.1, 0.2 and 0.5 (five datasets "
        "with three or more end populations), or one population to 0.1, 0.2 or 0.5; nominal (filled) and exact weights "
        "(open) over the datasets that passed the guard, and the 20 planning simulations with true weights (grey; not "
        "scored for K). Dashed lines mark the rule limits.",
        f"E18 compared shares over the fates present at both sizes after renormalising over them; on the full cytokine and "
        f"LSK snapshots the added end populations took {100 * al['cytokine']['mean_added_mass_units']:.1f}% and "
        f"{100 * al['ctm_lsk']['mean_added_mass_units']:.1f}% of GA-w's share. Shares over all full-size fates gave e_S "
        f"{f3(allf['S']['mean'])} (upper limit {f3(allf['S']['upper'])}), q {f3(allf['P']['mean'])} "
        f"({f3(allf['P']['upper'])}) and K {f3(allf['K']['mean'])} ({f3(allf['K']['upper'])}) with nominal weights. "
        f"E26 solved the absorption by conjugate gradients preconditioned with smoothed-aggregation algebraic multigrid "
        f"(Methods); on the six 12,000-cell snapshots, with and without "
        f"weights, its absorption probabilities agreed with the sparse LU factorisation to within {sci(agree_max)}, and "
        f"it reproduced E24's in vivo e_S, q and K with both weightings to within "
        f"{sci(max(r['diff'] for r in g26['readings']))}. "
        f"In E20 a joint draw keeps the intersection of the single-population draws; all {ver20['checked']} acceptance "
        f"checks passed, among them that a pair with one retention set to 1 equals the single-population thinning bit for "
        f"bit.")
    lines += figure_block(
        5, "Clonal error of weighted GA and weighted TMD, the diagnostic by study, and the IV4 libraries.",
        "(a) Raw clonal Brier error with weights minus without, for GA (filled; 95% clone-bootstrap interval, and for the "
        "study mean a two-sided 95% t interval over four studies) and TMD (open), by dataset, for equal weighting of "
        "datasets or of studies, and with one study left out. (b) Squared-error difference, weighted GA minus weighted "
        "TMD, to the full GA graph (filled) and to the full TMD graph (open); negative values favour weighted GA. "
        "(c) Fates classified correctly by the re-thinning diagnostic (filled) and by always predicting benefit (open), "
        "with each study left out; ρ, rank correlation between predicted and measured ratios over n paired fates. "
        "(d) Cells of each day-9 IV4 library by expression annotation; blank cells hold none.",
        f"The public metadata of the in vivo day-9 IV4 harvest (GEO GSM4185643) list {tubes['harvest_rows']:,} cells in "
        f"six libraries. The source study reports harvest fractions (about 10% of Gr1+, 50% of Ter119+ and all other "
        f"cells), but neither GEO nor its supplement links each library to a gate, a tissue and a retention fraction "
        f"(metadata SHA-256 `{tubes['sha256'][:16]}`).")
    lines += figure_block(
        6, "Other estimators, the neighbour-list cut and moscot's readout.",
        "(a) e_S, q and K, mean and one-sided 95% upper limit over the datasets that passed the guard, with nominal "
        "(filled) and exact weights (open) in five other estimators (E19); arrowheads mark limits beyond the axis, and "
        "dashed lines the rule limits. (b) Simulations, of 20, in which a variant of the neighbour-list cut left less "
        "shift than the locked cut, by neighbour number k and retention f (E21). (c) e_S on the six datasets, mean and "
        "one-sided 95% upper limit, for the locked cut and the three variants at f = 0.02 (filled) and 0.05 (open), for "
        "description only. (d) moscot's e_S and q with the pull's default division by the target marginals and without "
        "it (E22). (e) Largest absolute difference at unit weights between moscot's two readouts by dataset (filled; "
        "open, 99th percentile), and between each wrapper with its weighted code forced to run and the unmodified "
        "estimator on cord blood (0, identical output).")
    return lines


def table_s1() -> list[str]:
    """Register of absent values."""
    diag = load(E7B)
    no_pred = [f"{SHORT[r['dataset']]} {r['fate']}" for r in diag["fates"] if r["q_hat"] is None]
    no_meas = [f"{SHORT[r['dataset']]} {r['fate']}" for r in diag["fates"] if r["q_draws_1_5"] is None]
    e19e = load(E19E)
    pal = e19e["tools"]["palantir"]["nominal"]
    pc = pal["datasets"]["crest"]
    assert pc["C_E"] == pc["C_Ew"] == pc["C_twin"] == 0.0 and pc["e_S"]["value"] is None and pc["q"]["value"] is None
    assert all(len(e19e["tools"]["palantir"][st]["counted"]) == len(pal["counted"]) for st in ("nominal", "exact"))
    e20 = load(E20)
    n_triple = len(e20["real"]["nominal"]["arms"]["triple"]["counted"])
    common = load(COMMON)
    assert "rodriguez" not in common["datasets"]

    def join(items):
        return ", ".join(items[:-1]) + " and " + items[-1] if len(items) > 1 else items[0]

    return [
        "",
        "## Absent values",
        "",
        "**Table S1. Absent values.** Values that a figure leads the reader to expect but does not show, with their "
        "cause and the record that holds the reason.",
        "",
        "| Where | Absent value | Cause | Record |",
        "|---|---|---|---|",
        "| Fig. 4c; Fig. S5a–b | Transplant dataset under weighted TMD | Not computed: the common-outcome comparison "
        "matched draws on the six longitudinal datasets; the transplant dataset is analysed separately | "
        f"`{rel(COMMON)}` |",
        f"| Fig. 5b | Predicted q̂ for {join(no_pred)}; measured q for {join(no_meas)} | Undefined: the estimated or "
        f"measured shift removed was not positive | `{rel(E7B)}` |",
        f"| Fig. 6a; Fig. S6a | Palantir means | No verdict: the guard held on {len(pal['counted'])} of 6 datasets, "
        f"and a mean needs 4 | `{rel(E19E)}` |",
        "| Fig. 6a | Palantir e_S and q on CREST | Undefined (0/0): thinning moved no Palantir share on CREST, so C of "
        f"GA, GA-w and the twin were all 0 | `{rel(E19E)}` |",
        f"| Fig. 3; Fig. S4b–d | Three end populations thinned on iEP | Not applicable: iEP has two end populations "
        f"({n_triple} datasets remain) | `{rel(E20)}` |",
    ]


def table_s2() -> list[str]:
    """Settings of the five estimators that took the design weights (E19, E22)."""
    return [
        "",
        "## Estimator settings",
        "",
        "**Table S2. Settings of the five estimators that took the design weights (E19, E22).** Each read the kept cells "
        "of a draw: the 50 principal components of the kept cells (ARPACK, seed 0) or their log1p expression on the "
        "snapshot's 2,000 genes. m is the design weight of a cell.",
        "",
        "| Estimator | Input | Settings | Where the weights enter |",
        "|---|---|---|---|",
        "| Palantir 1.4.6 | Principal components | Diffusion map with 10 components and 30 neighbours (α = 0) and its "
        "multiscale space; 1,200 waypoints, 30 neighbours, at most 25 iterations, seed 20; one terminal cell per end "
        "population | The affinity of each transition into waypoint j, multiplied by m_j before row normalisation |",
        "| Waddington-OT 1.0.8 | log1p expression | Local principal components (30); ε = 0.05, λ1 = 1, λ2 = 50, "
        "ε0 = 1, τ = 10,000; growth rate 1, one growth iteration; duality-gap solver, tolerance 10⁻⁸ | Source and target "
        "cell measures, and the measures of the cost scaling, local components and duality gap |",
        "| moscot 0.5.2 | log1p expression | Temporal problem on consecutive time points; local principal components "
        "(30); squared Euclidean cost scaled by its mean; ε = 10⁻³; τ_a = τ_b = 1 (balanced); full rank; default pull, "
        "which divides by the target marginals and renormalises at each time point | Source and target marginals, "
        "m_j / Σ_i m_i within each time point |",
        "| StationaryOT 0.0.14 | Principal components | Entropic transport on the squared Euclidean cost, ε = 0.025 × "
        "the mean cost; dt = 0.25; growth 1 outside and 0 in the end populations, which are sinks; at most 5,000 "
        "Sinkhorn iterations, tolerance 10⁻⁹ | Source mass g^dt m, a target measure proportional to m, and the mean cost "
        "that sets ε |",
        "| STEMNET 0.1 | log1p expression | Multinomial elastic net (glmnet, α = 0.1) on the end-state cells; λ, the "
        "largest within one standard error of the minimum 10-fold cross-validated misclassification; seed 1234 | "
        "Observation weights of the end-state cells in the fit and the cross-validation |",
    ]


def table_s3_s4() -> list[str]:
    plan = load(PLANNING_FIX)
    n_prov = sum(1 for _ in PROVENANCE.open(encoding="utf-8")) - 1
    n_prov1 = sum(1 for _ in PROVENANCE_FIG1.open(encoding="utf-8")) - 1
    n_supp = sum(sum(1 for _ in (FIG_DIR / f"FigS{i}.provenance.tsv").open(encoding="utf-8")) - 1 for i in range(1, 7))
    records = [
        ("Locked confirmation", CONFIRM, "Figs 1, 2"),
        ("Fixed protocol and code hashes", FIXED, "Methods"),
        ("Exploratory plan", PREP_PROTOCOL, "Methods"),
        ("Planning power, corrected interval", PLANNING_FIX, "Methods; Table S4"),
        ("Exploratory analyses E1–E15", PREP, "Figs 1–4, S1"),
        ("Re-thinning diagnostic, E7", E7B, "Figs 5b, S5c"),
        ("Clonal calibration, E10", E10, "Fig. 5a"),
        ("Absolute error and raw Brier, E14", E14, "Fig. S5a"),
        ("Exact inclusion probabilities, E16", E16, "Figs 3, S1"),
        ("Twenty-four draws per fate, E17", E17, "Figs S1, S2"),
        ("Full-size snapshots, E18", E18, "Fig. S4a"),
        ("Five other estimators, E19", E19E, "Figs 6a, S6a"),
        ("Unit-weight acceptance of the wrappers, E19", E19E_ACCEPT, "Methods"),
        ("Simulated failure map, E19", E19F, "Fig. 6b"),
        ("Joint thinning, E20", E20, "Figs 3, S4b–d"),
        ("Neighbour-list cut, E21", E21, "Figs 6c, S6b–c"),
        ("moscot readouts, E22", E22, "Fig. S6d–e"),
        ("Forced unit-weight check, E22", E22_FORCED, "Fig. S6e"),
        ("Single-cell error and near-ties, E23", E23, "Fig. S3"),
        ("Full-size in vivo and iEP, E24", E24, "Results; Fig. S4a"),
        ("Failure map with exact search, E25", E25, "Methods"),
        ("Full-size in vivo and iEP by conjugate gradients, E26", E26, "Results; Fig. S4a"),
        ("Thread dependence of the pseudotime kernel, E27", E27, "Results; Methods"),
        ("Weighted GA and TMD on common outcomes", COMMON, "Figs 4c, S5a–b"),
        ("IV4 day-9 libraries", TUBES, "Fig. S5d"),
        ("Sample-size grid", SKILL_GRID, "Fig. 5c"),
        (f"Figure values, Figs 2–6 ({n_prov:,} rows)", PROVENANCE, "Figs 2–6"),
        (f"Figure values, Fig. 1 ({n_prov1} rows)", PROVENANCE_FIG1, "Fig. 1"),
    ]
    lines = [
        "",
        "## Records, protocol and deviations",
        "",
        "**Table S3. Records.** The values in the article and in this file are read from these records, all in the "
        "attached archive; SHA-256 prefixes identify the versions.",
        "",
        "| Contents | Record | SHA-256 prefix | Used in |",
        "|---|---|---|---|",
    ]
    for label, path, used in records:
        lines.append(f"| {label} | `{rel(path)}` | `{sha(path)[:16]}` | {used} |")
    lines += [
        "",
        f"The values plotted in Figures S1–S6 ({n_supp:,} rows) are in `manuscript_bmc/figures/FigS<n>.provenance.tsv`. "
        "`PREP_PROTOCOL.md` is the plan of E1–E15; from E17 on, each record's folder also holds the plan written "
        "before its run (`PLAN.md`), its report and its run log. The code is under `code/`, and `CONTENTS.tsv` in the "
        "archive gives the SHA-256 of every file. `public_vignette.py` "
        "runs one controlled thinning on Scanpy's PBMC example, compares the four prediction matrices with "
        "`public_vignette_expected.json`, and recomputes the cord-blood value of Fig. 4c from the saved clonal Brier "
        "scores (`python -B manuscript_bmc/public_vignette.py --check`). `python manuscript_bmc/verify_numbers.py` "
        "recomputes the article's values from the records, and `python -B manuscript_bmc/build_additional_file.py` "
        "rebuilds this file.",
        "",
        "The confirmation protocol and code were fixed on 26 November 2026, before any weighting result on the "
        "confirmation data was computed. Although unweighted baseline behaviour on these public datasets had been "
        "observed previously, the estimands, thresholds and adapter mappings were fixed before scoring. The reserved "
        "quarter of each dataset's clones was never scored, but its cells stayed in the snapshots and entered the "
        "graphs. `FIXED.md`, `DEVIATIONS.md` and `PREP_PROTOCOL.md` are in the archive.",
        "",
        "**Table S4. Deviations from the confirmation protocol.** None changed the design, the estimators, the rules "
        "or the datasets.",
        "",
        "| Deviation | Scope | Change | Effect on the decision |",
        "|---|---|---|---|",
        "| D1 | Transplant design B | Not run: the prepared per-cell fields hold no HSC or Kit library; design A ran as "
        "fixed on the transplant dataset and on every longitudinal dataset | None |",
        "| D2 | Expression check | On CellTag-multi LSK and iEP the stored values are counts scaled per cell before "
        "log1p; the adapter's check accepts one scaling factor per cell (largest spread 8.5×10⁻⁷) | None; no value "
        "changed |",
        "| D3 | Truth code hashed at the run | Seven truth and scoring modules, each dataset's inputs and the adapter "
        "were hashed in `harness_pin.json` before the first unit; a later mismatch stops the run | None |",
        "| D4 | Fate names with a slash | LSK fates Baso/Eos and Ery/Meg map to nested unit paths; the four parent "
        "folders were created and the run resumed | None; no code or unit changed |",
        "",
        f"Planning correction. The locked planning script (`code/protocol_planning_run.py`) used the number of Monte "
        f"Carlo rows, not the number of datasets, as the size of its t interval, and so gave the joint rules a power of "
        f"{plan['locked']['joint_design_A'][0]['p_all_k4']:.2f} with four and "
        f"{plan['locked']['joint_design_A'][0]['p_all_k6']:.2f} with six datasets. With the number of datasets "
        f"(`code/protocol_planning_fix.py`) the power is {plan['fixed']['joint_design_A'][0]['p_all_k4']:.2f} and "
        f"{plan['fixed']['joint_design_A'][0]['p_all_k6']:.2f}, all of the loss coming from rule K.",
    ]
    return lines


def main():
    written = archive_tables()
    lines = [
        "# Additional file 1",
        "",
        "Figures S1–S6 and Tables S1–S4 support the article. The values plotted in each figure, the tabulations behind "
        f"the figures and the per-fate tables ({len(written)} files in `archived_tables/`) are in the attached "
        "`scRL3-supporting-records.zip`.",
    ]
    lines += figures()
    lines += table_s1()
    lines += table_s2()
    lines += table_s3_s4()
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    stale = sorted(p.name for p in ARCHIVE_DIR.glob("*.tsv") if p.name not in written)
    assert not stale, f"archived_tables/ holds files this builder does not write: {stale}"


if __name__ == "__main__":
    main()
