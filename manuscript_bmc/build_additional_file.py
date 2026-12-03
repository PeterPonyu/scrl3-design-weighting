#!/usr/bin/env python3
"""Build Additional file 1 from the fixed scRL3 result records."""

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
SUPP_URL = ("https://ftp.ebi.ac.uk/pub/databases/biostudies/S-EPMC/074/S-EPMC7608074/Files/"
            "NIHMS1633606-supplement-Supplmentary_Information.pdf")
OUT = ROOT / "manuscript_bmc/ADDITIONAL_FILE_1.md"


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


def rule_l_cell(item):
    if not item:
        return "—"
    return f"{fmt(item['value'])} [{fmt(item['ci95'][0])}, {fmt(item['ci95'][1])}] — {item['verdict']}"


def ratio(num, den):
    return num / den if den else None


def common_outcome_tables(names):
    data = json.loads(COMMON.read_text())
    rows = data["datasets"]
    lines = ["", "### A13. Paired comparison on a common clonal outcome and two graph targets", "",
             f"Six longitudinal cohorts contributed {sum(r['fates'] for r in rows.values())} fates and "
             f"{sum(r['matched_draws'] for r in rows.values())} paired draws. Both weighted methods had complete "
             f"graph predictions on {sum(r['common_graph_cell_fates'] for r in rows.values()):,} scored "
             "cell-by-thinned-fate combinations. The graph endpoint uses squared Euclidean distance over the fate "
             "probabilities. The clonal endpoint uses raw multivariate Brier error with equal clone weight within "
             "each fate and equal weight across thinned fates. Lower values indicate less error. Intervals are "
             "paired, pointwise clone-bootstrap intervals (2,000 resamples, seed 0), conditional on the thinning draws.",
             "", "| Cohort | Weighted GA − weighted TMD, raw Brier [95% interval] | Weighted − plain GA | "
             "Weighted − plain TMD | GA − TMD MSE to full GA | GA − TMD MSE to full TMD |",
             "|---|---:|---:|---:|---:|---:|"]
    for key, r in rows.items():
        lo, hi = r["paired_clone_ci95"]
        lines.append(f"| {names[key]} | {r['brier_GAw_minus_TMDw']:+.5f} [{lo:+.5f}, {hi:+.5f}] | "
                     f"{r['brier_weight_effect_GA']:+.5f} | {r['brier_weight_effect_TMD']:+.5f} | "
                     f"{r['difference_on_full_GA']:+.5f} | {r['difference_on_full_TMD']:+.5f} |")
    lines += ["", "The reference for each of the last two columns is common to both weighted methods. "
              "The ratios 0.041 (E1) and 0.238 (E15) in Fig. 4b each use their own family’s full graph, "
              "unweighted shift and uniform twin.", "",
              "| Averaging or omission | Weighted GA − weighted TMD | Weighted − plain GA | Weighted − plain TMD |",
              "|---|---:|---:|---:|"]
    for label, values in [("Equal datasets", data["equal_dataset_mean"]), ("Equal studies", data["equal_source_mean"]),
                          *((f"Without {name}", r) for name, r in data["leave_one_source_out"].items())]:
        lines.append(f"| {label} | {values['brier_GAw_minus_TMDw']:+.5f} | {values['brier_weight_effect_GA']:+.5f} | "
                     f"{values['brier_weight_effect_TMD']:+.5f} |")
    lines += ["", "Omission rows average the remaining datasets equally. Only five cohorts met the frozen "
              "confirmation guard. The confirmation skill-loss upper limit was 0.069 against a 0.02 margin. "
              "[Analysis](../review/2026-12-02-round3/common_outcomes.py) · "
              "[Absolute scores, intervals and graph targets](../review/2026-12-02-round3/common_outcomes.json)"]
    return lines


def tube_table():
    data = json.loads(TUBES.read_text())
    counts = data["annotations_by_library"]
    labels = sorted({label for row in counts.values() for label in row})
    lines = ["", "### A14. Day-9 IV4 library and expression annotations", "",
             f"The public metadata contain {data['harvest_rows']:,} rows for this mouse and time point. "
             "Columns are the expression annotations in the public file. Each cell contributes once to its recorded library.",
             "", "| Library | " + " | ".join(labels) + " | Total |", "|---|" + "---:|" * (len(labels) + 1)]
    for lib, counts_by_label in counts.items():
        values = [counts_by_label.get(name, 0) for name in labels]
        total = data["library_totals"][lib]
        assert sum(values) == total
        lines.append(f"| {lib} | " + " | ".join(str(n) for n in [*values, total]) + " |")
    lines += ["", "Weinreb et al. describe in Supplementary Methods §2.6 (PDF p. 5) the marrow and spleen "
              "harvest and approximate overall fractions of 10% for Gr1+, 50% for Ter119+ and 100% for other "
              "subsets. The GEO sample description agrees. Neither specifies the gate, tissue and inclusion fraction "
              "for each named IV4 library. Annotations and recovered cell counts alone do not identify those "
              "fractions. The original stated-design sensitivity remains a proxy comparison. "
              f"[Published methods]({SUPP_URL}) · [GEO sample](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4185643)",
              "", f"Public metadata SHA-256 `{data['sha256']}`. "
              "[Cross-tabulation](../review/2026-12-02-round3/library_concordance.py) · "
              "[Counts](../review/2026-12-02-round3/library_concordance.json)"]
    return lines


def study_intervals(confirmation, prep):
    """Average cohorts within study and apply Student intervals over independent study means."""
    common = json.loads(COMMON.read_text())
    exact = prep["analyses"]["E1|GA"]
    locked_ids = confirmation["across_design_A"]["datasets"]
    sources = {ds: row["source"] for ds, row in common["datasets"].items()}
    lines = ["", "### A15. Study-level uncertainty and the neighbour-search comparison", "",
             "Cohort rows give each qualifying cohort equal weight. For the post hoc study rows, average "
             "cohort effects within each study, then take the mean of those study means. The one-sided "
             "95% upper limit adds t(0.95, k−1) times their sample standard deviation divided by √k. "
             "The small number of studies limits precision. The locked decision used equal cohort weights.",
             "", "| Search and cohort set | Unit | n | Residual shift [upper] | Added noise [upper] | Skill loss [upper] |",
             "|---|---|---:|---:|---:|---:|"]
    locked = {ds: confirmation["datasets"][ds]["A"]["GA-w"] for ds in locked_ids}
    for label, ids, records in (("Locked approximate", locked_ids, locked),
                                ("Exact, same five", locked_ids, exact["datasets"]),
                                ("Exact, all qualifying", exact["counted"], exact["datasets"])):
        studies = sorted({sources[ds] for ds in ids})
        cohort_columns, study_columns = [], []
        for metric in ("e_S", "q", "loss"):
            values = {ds: records[ds][metric]["value"] for ds in ids}
            by_source = [mean(values[ds] for ds in ids if sources[ds] == study) for study in studies]
            if records is locked:
                for study, value in zip(studies, by_source):
                    assert math.isclose(value, confirmation["means_by_source"]["values"][study][metric])
            for estimates, columns in ((list(values.values()), cohort_columns), (by_source, study_columns)):
                n = len(estimates)
                m = mean(estimates)
                upper_bound = m + t.ppf(.95, n - 1) * stdev(estimates) / math.sqrt(n)
                columns.append(f"{m:.4f} [{upper_bound:.4f}]")
        for unit, n, columns in (("Cohort", len(ids), cohort_columns), ("Study", len(studies), study_columns)):
            lines.append(f"| {label} | {unit} | {n} | " + " | ".join(columns) + " |")
    lines += ["", "The locked five comprise two Weinreb cohorts, two Jindal cohorts and one Gao and Barile cohort. "
              "CREST adds the Xie study in the six-cohort exact analysis. Restricting exact search to the same "
              "five isolates the comparison of analysis pipelines from the change in eligible cohorts. "
              "The exact runs also used one numerical thread, while the locked runs used four.", "",
              "| Paired raw Brier contrast | Studies | Study mean | Two-sided 95% t interval |",
              "|---|---:|---:|---:|"]
    for title, key in (("Weighted GA minus weighted TMD", "brier_GAw_minus_TMDw"),
                       ("Weighted minus unweighted GA", "brier_weight_effect_GA")):
        v = [record[key] for record in common["by_source"].values()]
        half = t.ppf(.975, len(v) - 1) * stdev(v) / math.sqrt(len(v))
        m = mean(v)
        assert math.isclose(m, common["equal_source_mean"][key])
        lines.append(f"| {title} | {len(v)} | {m:+.5f} | [{m-half:+.5f}, {m+half:+.5f}] |")
    lines += ["", "| Study | Weighted GA minus weighted TMD | Weighted minus unweighted GA |",
              "|---|---:|---:|"]
    for study, row in common["by_source"].items():
        lines.append(f"| {study} | {row['brier_GAw_minus_TMDw']:+.5f} | {row['brier_weight_effect_GA']:+.5f} |")
    lines += ["", "The Brier intervals use four studies and three degrees of freedom. The 234 thinnings are "
              "repeated measurements within six cohorts. A13 gives the paired clone intervals by cohort "
              "and the study-omission estimates. [Locked results](../results/protocol/confirmation/analysis.json) · "
              "[Exact-neighbour analysis](../results/prep/analysis.json) · "
              "[Paired Brier results](../review/2026-12-02-round3/common_outcomes.json)"]
    return lines


def exploratory_detail_tables(names):
    prep_dir = ROOT / "results/prep"

    def read(name):
        return json.loads((prep_dir / name).read_text(), parse_constant=lambda _: None)

    diag = read("e7b.json")
    pairs = [r for r in diag["fates"] if r["q_hat"] is not None and r["q_draws_1_5"] is not None]
    correct = sum((r["q_hat"] >= 1) == (r["q_draws_1_5"] >= 1) for r in pairs)
    baseline = sum(r["q_draws_1_5"] < 1 for r in pairs)
    assert math.isclose(correct / len(pairs), diag["all"]["agreement"])
    assert math.isclose(baseline / len(pairs), diag["all"]["always_helps"])
    lines = ["", "### A6. Disjoint-draw diagnostic at the tested threshold", "",
             f"Among {len(pairs)} paired fates the diagnostic classified {correct} correctly and always predicting "
             f"benefit classified {baseline} correctly. Six of nine alarms were false. Of five measured adverse "
             "fates, three were detected, one was missed and one lacked a prediction. The first draw supplied "
             "the prediction, and the other five draws supplied the measured ratio. A ratio of at least one "
             "counts as adverse. A dash marks an undefined ratio.", "",
             "| Cohort | Thinned fate | Measured q | Predicted q | Decision |", "|---|---|---:|---:|---|"]
    for r in diag["fates"]:
        q, predicted = r["q_draws_1_5"], r["q_hat"]
        if q is None:
            outcome = "No measured ratio"
        elif predicted is None:
            outcome = "Abstained"
        elif (q >= 1) == (predicted >= 1):
            outcome = "Detected harm" if q >= 1 else "Correct benefit"
        else:
            outcome = "Missed harm" if q >= 1 else "False alarm"
        lines.append(f"| {names[r['dataset']]} | {r['fate']} | {fmt(q)} | {fmt(predicted)} | {outcome} |")
    lines += ["", "| Omitted study | Paired fates | Spearman ρ | Diagnostic accuracy | Always-benefit accuracy |",
              "|---|---:|---:|---:|---:|"]
    for name, r in [("None", diag["all"]), *diag["leave_one_source_out"].items()]:
        lines.append(f"| {name} | {r['n']} | {fmt(r['spearman'])} | {fmt(r['agreement'])} | {fmt(r['always_helps'])} |")
    lo, hi = diag["spearman_bootstrap_over_datasets"]
    lines += ["", f"The 95% interval for Spearman ρ from resampling datasets was {lo:.2f}–{hi:.2f}. "
              "The source record retains full precision. [Diagnostic record](../results/prep/e7b.json)", "",
              "### A7. Why clonal skill changes", "",
              "Observed share and prediction bias give each clone equal weight. Bias is the average predicted "
              "share minus the average observed share. The table also gives each outcome’s contribution to raw "
              "Brier error. The unthinned bias is common to the thinning conditions within each cohort.", "",
              "| Cohort | Thinned population | Scored outcome | Observed share | Bias, full GA | Bias, GA | "
              "Bias, weighted GA | Brier, GA | Brier, weighted GA |", "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    cal = read("e10.json")
    full = read("e10_full.json")
    for cohort, fates in cal.items():
        for fate, r in fates.items():
            for outcome, obs in r["observed_share_by_fate"].items():
                values = (obs, full[cohort]["bias_by_fate"][outcome], r["GA"]["bias_by_fate"][outcome],
                          r["GA-w"]["bias_by_fate"][outcome], r["GA"]["brier_by_fate"][outcome],
                          r["GA-w"]["brier_by_fate"][outcome])
                lines.append(f"| {names[cohort]} | {fate} | {outcome} | " + " | ".join(map(fmt, values)) + " |")
    lines += ["", "| Cohort | Thinned population | Corrected Brier, abundance | Corrected Brier, GA | "
              "Corrected Brier, weighted GA | Skill, full GA | Skill, GA | Skill, weighted GA |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for cohort, fates in cal.items():
        for fate, r in fates.items():
            values = (r["floor_corrected_brier"], r["GA"]["corrected_brier"], r["GA-w"]["corrected_brier"],
                      full[cohort]["skill"], r["skill"]["GA"], r["skill"]["GA-w"])
            lines.append(f"| {names[cohort]} | {fate} | " + " | ".join(map(fmt, values)) + " |")
    lines += ["", "[Thinned calibration](../results/prep/e10.json) · [Unthinned calibration](../results/prep/e10_full.json)",
              "", "### A8. Absolute graph-error and Brier comparisons", "",
              "These exact-neighbour E1 summaries give equal weight to thinned fates within cohort. "
              "Each graph-error column measures a single draw against the full graph. The twin retained the "
              "same number of cells under uniform sampling.", "",
              "| Cohort | TV, GA | TV, weighted GA | TV, twin | Squared change, GA | Squared change, weighted GA | "
              "Squared change, twin |", "|---|---:|---:|---:|---:|---:|---:|"]
    err = read("e14.json")["datasets"]
    for ds, r in err.items():
        vals = [r[k][method] for k in ("tv_one_draw", "sq_change_one_draw") for method in ("GA", "GA-w", "twin")]
        lines.append(f"| {names[ds]} | " + " | ".join(fmt(v, 5) for v in vals) + " |")
    lines += ["", "| Cohort | Raw Brier, GA | Raw Brier, weighted GA | Raw Brier, twin | Weighted minus GA [95% interval] |",
              "|---|---:|---:|---:|---:|"]
    for ds, r in err.items():
        vals = [r["raw_brier"][method] for method in ("GA", "GA-w", "twin")]
        lines.append(f"| {names[ds]} | " + " | ".join(fmt(v, 5) for v in vals) +
                     f" | {ci(r['raw_brier_GAw_minus_GA'])} |")
    lines += ["", "[Absolute errors and paired intervals](../results/prep/e14.json)", "",
              "### A9. Replication versus fractional-weight implementation", "",
              "Maximum absolute difference in a weighted fate share across read cells, fates and draws at the "
              "true weight of five. E13 used weighted covariance. E1 used integer replication.", "",
              "| Cohort | Maximum share difference |", "|---|---:|"]
    for ds, value in read("e13_check.json")["datasets"].items():
        lines.append(f"| {names[ds]} | {fmt(value, 6)} |")
    lines += ["", "[Implementation comparison](../results/prep/e13_check.json)"]
    return lines


def main():
    confirmation = json.loads(CONFIRM.read_text())
    prep = json.loads(PREP.read_text())
    counted = set(confirmation["across_design_A"]["datasets"])
    names = {
        "invivo": "In vivo (LARRY)",
        "cytokine": "Cytokine (LARRY)",
        "ctm_lsk": "CellTag-multi LSK",
        "ctm_iep": "CellTag-multi iEP",
        "crest": "CREST",
        "cordblood": "Cord blood",
        "rodriguez": "Transplant (reported beside)",
    }

    lines = [
        "# Additional file 1",
        "",
        "## Design, deviations, prior exposure and complete result audit",
        "",
        "The first sections reproduce the protocol-locked retrospective validation and subsequent analyses. "
        "A13–A15 give the paired comparisons, public library counts and study-level uncertainty. "
        "A dash or a nonfinite entry denotes an undefined estimate.",
        "",
        "### A1. Source records",
        "",
        f"- Confirmation analysis: `{CONFIRM.relative_to(ROOT)}`; SHA-256 `{sha(CONFIRM)}`.",
        f"- Preparation analysis: `{PREP.relative_to(ROOT)}`; SHA-256 `{sha(PREP)}`.",
        f"- Frozen protocol record: `{FIXED.relative_to(ROOT)}`; SHA-256 `{sha(FIXED)}`.",
        f"- Preparation protocol: `{PREP_PROTOCOL.relative_to(ROOT)}`; SHA-256 `{sha(PREP_PROTOCOL)}`.",
        f"- Paired outcomes, exploratory. `{COMMON.relative_to(ROOT)}`. SHA-256 `{sha(COMMON)}`.",
        f"- IV4 cross-tabulation. `{TUBES.relative_to(ROOT)}`. SHA-256 `{sha(TUBES)}`.",
        f"- Figure values: `manuscript_bmc/figures/provenance.tsv`.",
        "",
        "### A2. Protocol-locked retrospective validation by cohort",
        "",
        "| Dataset | Counted | Guard C(GA) | Guard C(twin) | Twin/GA | Guard | Shift left e_S [95% CI] | Noise q [95% CI] | Skill loss K [95% CI] |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for short, result in confirmation["datasets"].items():
        a = result["A"]
        guard = a["guard"]
        lines.append(
            f"| {names[short]} | {'yes' if short in counted else 'no'} | "
            f"{fmt(guard['C_GA'])} | {fmt(guard['C_twin'])} | "
            f"{fmt(ratio(guard['C_twin'], guard['C_GA']))} | "
            f"{'held' if guard['holds'] else 'FAILED'} | {ci(a['GA-w']['e_S'])} | "
            f"{ci(a['GA-w']['q'])} | {ci(a['GA-w']['loss'])} |"
        )
    across = confirmation["across_design_A"]
    lines += [
        "",
        f"The prespecified aggregate counted {len(across['datasets'])} datasets: "
        f"S = {upper(across['S'])}, P = {upper(across['P'])}, K = {upper(across['K'])}. "
        f"The joint protocol claim is **{'supported' if across['holds'] else 'not supported'}** because "
        "rule K is inconclusive.",
        "",
        "### A3. Per-dataset and per-fate values for the confirmatory design",
        "",
        "For each fate, `e_S` and `q` are reconstructed from the saved C and N estimands. `K` is the mean skill of",
        "GA minus GA-w (positive is a loss). Rule L compares the weighted graph with the twin and with GA on the",
        "same thinning. A zero denominator gives no ratio. Reading q as a noise cost requires positive shift removed. ",
        "In the E7b warning analysis a nonpositive shift removed instead gives an undefined diagnostic.",
        "",
        "| Dataset | Fate | Cells | e_S | q | K | Rule L vs twin | Rule L vs GA |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for short, result in confirmation["datasets"].items():
        a = result["A"]
        for fate, group in a["groups"].items():
            c_ga, c_w, c_t = group["GA"]["C"], group["GA-w"]["C"], group["twin"]["C"]
            n_ga, n_w = group["GA"]["N"], group["GA-w"]["N"]
            es = ratio(c_w - c_t, c_ga - c_t)
            q = ratio(n_w - n_ga, c_ga - c_w)
            skill = group.get("skill", {})
            k = None
            if "GA" in skill and "GA-w" in skill:
                k = float(skill["GA"]["mean"]) - float(skill["GA-w"]["mean"])
            decision = a["rule_L"].get(fate, {})
            lines.append(
                f"| {names[short]} | {md_escape(fate)} | {group['cells']} | {fmt(es)} | {fmt(q)} | {fmt(k)} | "
                f"{rule_l_cell(decision.get('against_twin'))} | {rule_l_cell(decision.get('against_GA'))} |"
            )

    lines += [
        "",
        "### A4. Confirmation guard failure",
        "",
        "CREST is the sole failed guard. Its twin/GA shift ratio is "
        f"{fmt(ratio(confirmation['datasets']['crest']['A']['guard']['C_twin'], confirmation['datasets']['crest']['A']['guard']['C_GA']))}, "
        "above the prespecified quarter; CREST is therefore excluded from the primary aggregate. In the exact-neighbour",
        "exploratory analysis the guard held, so that rerun is reported only as exploratory and does not change the frozen",
        "confirmation.",
        "",
        "### A5. Analyses performed after the confirmation (exploratory)",
        "",
        "| Analysis | Family | Counted | S (mean, upper) | P (mean, upper) | K (mean, upper) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for key, analysis in prep["analyses"].items():
        if "across" not in analysis:
            continue
        a = analysis["across"]
        lines.append(
            f"| {md_escape(key.rsplit('|', 1)[0])} | {key.rsplit('|', 1)[1]} | {len(a['datasets'])} | "
            f"{upper(a['S'])} | {upper(a['P'])} | {upper(a['K'])} |"
        )

    lines += exploratory_detail_tables(names)

    lines += [
        "",
        "### A10. Exploratory analysis specifications",
        "",
        PREP_PROTOCOL.read_text().strip(),
        "",
        "### A11. Protocol deviations and prior exposure",
        "",
        DEVIATIONS.read_text().strip(),
        "",
        "### A12. Reproduction and provenance",
        "",
        "- `manuscript_bmc/figures/provenance.tsv` maps every plotted value to its result file and JSON path.",
        "- The November 26 record pins the confirmation protocol and its code. The adapter and harness have separate "
        "pins. Preparation and subsequent comparisons used cohorts whose confirmation outcomes were known. "
        "[Protocol and code hashes](../results/protocol/FIXED.md) · "
        "[Harness pins](../results/protocol/confirmation/harness_pin.json)",
        "- The public vignette runs one controlled draw on a public example and verifies the predictions and the "
        "cord-blood Brier difference in Fig. 4c. [Instructions and expected output](PUBLIC_VIGNETTE.md)",
        "- Run `python -B manuscript_bmc/build_additional_file.py` from the project root in the documented "
        "Python environment with SciPy installed to rebuild this file.",
    ]
    lines += common_outcome_tables(names)
    lines += tube_table()
    lines += study_intervals(confirmation, prep)
    OUT.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
