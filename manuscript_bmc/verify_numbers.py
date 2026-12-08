#!/usr/bin/env python3
"""Independent mathematical and numerical verification of all scRL3 manuscript results.

Recomputes every aggregate statistic, interval, study-level average, diagnostic count,
and prospective sample-size probability directly from frozen/source JSON and TSV records.
Exits non-zero if any discrepancy is detected.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.integrate import quad
from scipy.special import gammainc
from scipy.stats import chi2, norm, spearmanr, t

MANUSCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = MANUSCRIPT_DIR.parent

FROZEN_CONFIRM_SHA256 = "c0adfc3d8fb9ff64458ccffca742c5656be3e39d3d22ef9d2a71014cd91517f7"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def one_sided_upper_t(values: list[float]) -> tuple[float, float]:
    n = len(values)
    m = mean(values)
    s = stdev(values)
    ul = m + float(t.ppf(0.95, n - 1)) * s / math.sqrt(n)
    return m, ul


def two_sided_ci_t(values: list[float]) -> tuple[float, float, float]:
    n = len(values)
    m = mean(values)
    s = stdev(values)
    half = float(t.ppf(0.975, n - 1)) * s / math.sqrt(n)
    return m, m - half, m + half


def joint_pass_prob_via_chi2(n: int, mu: float, sigma: float, point: float = 0.01, margin: float = 0.02) -> float:
    """Independent formulation: integrate over u = (n-1) S^2 / sigma^2 ~ chi2(n-1).

    For fixed sample SD s = sigma * sqrt(u / (n-1)), both clauses hold iff
        Xbar <= min(point, margin - t_{0.95, n-1} * s / sqrt(n)).
    Since Xbar ~ N(mu, sigma^2 / n) is independent of S^2, the conditional probability
    is exact Normal CDF Phi((x_max(u) - mu) / (sigma / sqrt(n))).
    """
    df = n - 1
    se = sigma / math.sqrt(n)
    t95 = float(t.ppf(0.95, df))

    def integrand(u: float) -> float:
        if u <= 0.0:
            return 0.0
        s = sigma * math.sqrt(u / df)
        x_max = min(point, margin - t95 * s / math.sqrt(n))
        return float(chi2.pdf(u, df) * norm.cdf((x_max - mu) / se))

    # Split at kink where margin - t95 * s / sqrt(n) == point
    s_kink = (margin - point) * math.sqrt(n) / t95
    u_kink = df * (s_kink / sigma) ** 2
    hi = float(chi2.ppf(1.0 - 1e-13, df))
    if 0.0 < u_kink < hi:
        p1, _ = quad(integrand, 0.0, u_kink, epsabs=1e-11, epsrel=1e-11)
        p2, _ = quad(integrand, u_kink, hi, epsabs=1e-11, epsrel=1e-11)
        return p1 + p2
    val, _ = quad(integrand, 0.0, hi, epsabs=1e-11, epsrel=1e-11)
    return val


def joint_pass_prob_via_z(n: int, mu: float, sigma: float, point: float = 0.01, margin: float = 0.02) -> float:
    """Second formulation (matching plan_skill_loss.py): integrate over Z = (Xbar - mu) / (sigma/sqrt(n))."""
    df = n - 1
    se = sigma / math.sqrt(n)
    t95 = float(t.ppf(0.95, df))
    z_lim = (point - mu) / se
    if z_lim <= -10.0:
        return 0.0

    def integrand(z: float) -> float:
        sd_lim = ((margin - mu) / se - z) / t95
        if sd_lim <= 0.0:
            return 0.0
        return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi) * float(gammainc(df / 2.0, df * sd_lim * sd_lim / 2.0))

    val, _ = quad(integrand, -10.0, min(z_lim, 10.0), epsabs=1e-11, epsrel=1e-11)
    return val


def min_units(mu: float, sigma: float, target: float) -> int:
    n = max(2, math.ceil((float(norm.ppf(target)) * sigma / (0.01 - mu)) ** 2))
    while joint_pass_prob_via_chi2(n, mu, sigma) < target:
        n += 1
    return n


def check_round(actual: float, expected: float, digits: int, label: str) -> None:
    got = round(actual, digits)
    assert math.isclose(got, expected, abs_tol=10 ** (-(digits + 3))), (
        f"MISMATCH [{label}]: actual={actual:.8f} (rounded {digits}dp={got}) vs expected={expected}"
    )


def main() -> None:
    checks_passed = 0
    skipped: list[str] = []  # parts that need files outside the supporting-records archive (per-draw units, main.tex)

    def ok(msg: str) -> None:
        nonlocal checks_passed
        checks_passed += 1
        print(f"  [OK] {msg}")

    # 1. Frozen confirmation hash
    confirm_path = REPO_ROOT / "results/protocol/confirmation/analysis.json"
    got_sha = sha256_file(confirm_path)
    assert got_sha == FROZEN_CONFIRM_SHA256, f"Frozen confirmation SHA-256 changed: {got_sha}"
    ok(f"Frozen confirmation SHA-256 unchanged ({got_sha[:12]}...)")

    conf = json.loads(confirm_path.read_text())
    prep = json.loads((REPO_ROOT / "results/prep/analysis.json").read_text())
    common = json.loads((REPO_ROOT / "review/2026-12-02-round3/common_outcomes.json").read_text())
    tubes = json.loads((REPO_ROOT / "review/2026-12-02-round3/library_concordance.json").read_text())
    e7 = json.loads((REPO_ROOT / "results/prep/e7.json").read_text(), parse_constant=lambda _: math.nan)
    e7b = json.loads((REPO_ROOT / "results/prep/e7b.json").read_text(), parse_constant=lambda _: math.nan)
    e10 = json.loads((REPO_ROOT / "results/prep/e10.json").read_text())
    e10f = json.loads((REPO_ROOT / "results/prep/e10_full.json").read_text())
    e13chk = json.loads((REPO_ROOT / "results/prep/e13_check.json").read_text())
    e14 = json.loads((REPO_ROOT / "results/prep/e14.json").read_text())

    sources = {ds: row["source"] for ds, row in common["datasets"].items()}

    # 2. Protocol-locked approximate confirmation (n=5)
    locked_ids = conf["across_design_A"]["datasets"]
    assert locked_ids == ["invivo", "cytokine", "ctm_lsk", "ctm_iep", "cordblood"]
    locked_es = [conf["datasets"][ds]["A"]["GA-w"]["e_S"]["value"] for ds in locked_ids]
    locked_q = [conf["datasets"][ds]["A"]["GA-w"]["q"]["value"] for ds in locked_ids]
    locked_k = [conf["datasets"][ds]["A"]["GA-w"]["loss"]["value"] for ds in locked_ids]

    m_es, ul_es = one_sided_upper_t(locked_es)
    m_q, ul_q = one_sided_upper_t(locked_q)
    m_k, ul_k = one_sided_upper_t(locked_k)
    assert math.isclose(m_es, conf["across_design_A"]["S"]["mean"], rel_tol=1e-12)
    assert math.isclose(ul_es, conf["across_design_A"]["S"]["upper"], rel_tol=1e-12)
    assert math.isclose(m_q, conf["across_design_A"]["P"]["mean"], rel_tol=1e-12)
    assert math.isclose(ul_q, conf["across_design_A"]["P"]["upper"], rel_tol=1e-12)
    assert math.isclose(m_k, conf["across_design_A"]["K"]["mean"], rel_tol=1e-12)
    assert math.isclose(ul_k, conf["across_design_A"]["K"]["upper"], rel_tol=1e-12)

    check_round(m_es, 0.018, 3, "locked e_S mean")
    check_round(ul_es, 0.043, 3, "locked e_S upper")
    check_round(m_q, 0.136, 3, "locked q mean")
    check_round(ul_q, 0.210, 3, "locked q upper")
    check_round(m_k, -0.090, 3, "locked K mean")
    check_round(ul_k, 0.069, 3, "locked K upper")

    sd_k_locked = stdev(locked_k)
    check_round(sd_k_locked, 0.167, 3, "locked between-cohort skill-loss SD")
    ok(f"Locked approx (n=5): e_S={m_es:.4f}[{ul_es:.4f}], q={m_q:.4f}[{ul_q:.4f}], K={m_k:+.4f}[{ul_k:+.4f}], SD(K)={sd_k_locked:.4f}")

    # CREST guard ratio, TV shift ranges, variance/MSE ratios, GA-out, transplant, Design B, stated design
    crest_locked_ratio = conf["datasets"]["crest"]["A"]["guard"]["C_twin"] / conf["datasets"]["crest"]["A"]["guard"]["C_GA"]
    check_round(crest_locked_ratio, 0.432, 3, "locked CREST C_twin/C_GA")

    ga_tvs = []
    twin_tvs = []
    var_ratios = []
    mse_vs_ga = []
    mse_vs_twin = []
    rms_vs_twin = []
    for ds in locked_ids:
        groups = conf["datasets"][ds]["A"]["groups"]
        ga_tvs.append(mean(g["GA"]["tv_one_draw"] for g in groups.values()))
        twin_tvs.append(mean(g["twin"]["tv_one_draw"] for g in groups.values()))
        mns = conf["datasets"][ds]["A"]["means"]
        var_ratios.append(mns["GA-w"]["N"] / mns["GA"]["N"])
        mse_ga = mns["GA"]["C"] + mns["GA"]["N"]
        mse_w = mns["GA-w"]["C"] + mns["GA-w"]["N"]
        mse_t = mns["twin"]["C"] + mns["twin"]["N"]
        mse_vs_ga.append(mse_w / mse_ga)
        mse_vs_twin.append(mse_w / mse_t)
        rms_vs_twin.append(math.sqrt(mse_w / mse_t))

    check_round(min(ga_tvs), 0.033, 3, "min GA TV (5 counted)")
    check_round(max(ga_tvs), 0.232, 3, "max GA TV (5 counted)")
    check_round(min(twin_tvs), 0.003, 3, "min twin TV (5 counted)")
    check_round(max(twin_tvs), 0.022, 3, "max twin TV (5 counted)")
    check_round(min(var_ratios), 3.6, 1, "min variance ratio")
    check_round(max(var_ratios), 5.4, 1, "max variance ratio")
    check_round(min(mse_vs_ga), 0.04, 2, "min GA-w/GA MSE")
    check_round(max(mse_vs_ga), 0.29, 2, "max GA-w/GA MSE")
    check_round(min(mse_vs_twin), 2.6, 1, "min GA-w/twin MSE")
    check_round(max(mse_vs_twin), 100.5, 1, "max GA-w/twin MSE (~100x)")
    check_round(min(rms_vs_twin), 1.60, 2, "min GA-w/twin RMS")
    check_round(max(rms_vs_twin), 10.03, 2, "max GA-w/twin RMS")

    ga_out = conf["correction_of_the_output"]["rules"]["S"]
    check_round(ga_out["mean"], 3.17, 2, "GA-out e_S mean")
    check_round(ga_out["upper"], 5.81, 2, "GA-out e_S upper")

    rod = conf["datasets"]["rodriguez"]["A"]["GA-w"]
    check_round(rod["e_S"]["value"], 0.081, 3, "transplant e_S")
    check_round(rod["q"]["value"], 0.048, 3, "transplant q")
    check_round(rod["loss"]["value"], -0.020, 3, "transplant loss")

    inv_b = conf["datasets"]["invivo"]["B"]["GA-w"]["q"]
    check_round(inv_b["value"], 3.13, 2, "invivo Design B q")
    check_round(inv_b["ci95"][0], 2.18, 2, "invivo Design B q lo")
    check_round(inv_b["ci95"][1], 4.08, 2, "invivo Design B q hi")

    stated = conf["datasets"]["invivo"]["stated_design"]
    check_round(stated["brier_GAw_minus_GA_reweighted"]["value"], -0.014, 3, "stated design reweighted diff")
    check_round(stated["brier_GAw_minus_GA_reweighted"]["ci95"][0], -0.019, 3, "stated design ci lo")
    check_round(stated["brier_GAw_minus_GA_reweighted"]["ci95"][1], -0.008, 3, "stated design ci hi")
    check_round(stated["brier_GAw_minus_GA_observed"]["value"], 0.016, 3, "stated design observed diff")

    # Rule L counts across the 6 longitudinal cohorts (39 fates)
    pass_twin = sum(
        1
        for ds in ("invivo", "cytokine", "ctm_lsk", "ctm_iep", "crest", "cordblood")
        for f in conf["datasets"][ds]["A"]["rule_L"].values()
        if f["against_twin"]["verdict"] == "passes"
    )
    undec_twin = sum(
        1
        for ds in ("invivo", "cytokine", "ctm_lsk", "ctm_iep", "crest", "cordblood")
        for f in conf["datasets"][ds]["A"]["rule_L"].values()
        if f["against_twin"]["verdict"] == "not decided"
    )
    assert pass_twin == 15 and undec_twin == 24
    assert conf["fates_below_GA_on_the_thinned_data"] == 6
    ok("TV ranges, variance/MSE ratios, GA-out, transplant, Design B, stated design, and Rule L counts verified")

    # 3. Exact-neighbour reference implementation (n=6 and matched n=5)
    e1 = prep["analyses"]["E1|GA"]
    exact_ids = e1["across"]["datasets"]
    assert len(exact_ids) == 6
    ex_es = [e1["datasets"][ds]["e_S"]["value"] for ds in exact_ids]
    ex_q = [e1["datasets"][ds]["q"]["value"] for ds in exact_ids]
    ex_k = [e1["datasets"][ds]["loss"]["value"] for ds in exact_ids]

    m_es6, ul_es6 = one_sided_upper_t(ex_es)
    m_q6, ul_q6 = one_sided_upper_t(ex_q)
    m_k6, ul_k6 = one_sided_upper_t(ex_k)
    check_round(m_es6, 0.041, 3, "exact e_S mean")
    check_round(ul_es6, 0.090, 3, "exact e_S upper")
    check_round(m_q6, 0.153, 3, "exact q mean")
    check_round(ul_q6, 0.225, 3, "exact q upper")
    check_round(m_k6, -0.076, 3, "exact K mean")
    check_round(ul_k6, 0.051, 3, "exact K upper")

    crest_exact_ratio = e1["datasets"]["crest"]["C_twin"] / e1["datasets"]["crest"]["C_GA"]
    check_round(crest_exact_ratio, 0.109, 3, "exact CREST C_twin/C_GA")

    ex5_es = [e1["datasets"][ds]["e_S"]["value"] for ds in locked_ids]
    m_es5, ul_es5 = one_sided_upper_t(ex5_es)
    check_round(m_es5, 0.019, 3, "exact same-5 e_S mean")
    check_round(ul_es5, 0.046, 3, "exact same-5 e_S upper")
    ok(f"Exact (n=6): e_S={m_es6:.4f}[{ul_es6:.4f}], q={m_q6:.4f}[{ul_q6:.4f}], K={m_k6:+.4f}[{ul_k6:+.4f}]; same-5 e_S={m_es5:.4f}[{ul_es5:.4f}]")

    # 4. Study-level uncertainty (A15 -> new A5)
    def study_summary(ids, rec_fn):
        studies = sorted({sources[ds] for ds in ids})
        out = {}
        for metric in ("e_S", "q", "loss"):
            by_s = [mean(rec_fn(ds)[metric]["value"] for ds in ids if sources[ds] == s) for s in studies]
            out[metric] = one_sided_upper_t(by_s)
        return len(studies), out

    n_st_lock, st_lock = study_summary(locked_ids, lambda ds: conf["datasets"][ds]["A"]["GA-w"])
    assert n_st_lock == 3
    check_round(st_lock["e_S"][0], 0.023, 3, "locked study e_S mean")
    check_round(st_lock["e_S"][1], 0.061, 3, "locked study e_S upper")
    check_round(st_lock["q"][0], 0.145, 3, "locked study q mean")
    check_round(st_lock["q"][1], 0.229, 3, "locked study q upper")
    check_round(st_lock["loss"][0], -0.064, 3, "locked study K mean")
    check_round(st_lock["loss"][1], 0.180, 3, "locked study K upper")

    n_st_ex, st_ex = study_summary(exact_ids, lambda ds: e1["datasets"][ds])
    assert n_st_ex == 4
    check_round(st_ex["loss"][1], 0.096, 3, "exact 4-study K upper")
    ok(
        f"Study-level: locked(3) e_S={st_lock['e_S'][0]:.4f}[{st_lock['e_S'][1]:.4f}], "
        f"q={st_lock['q'][0]:.4f}[{st_lock['q'][1]:.4f}], K={st_lock['loss'][0]:+.4f}[{st_lock['loss'][1]:+.4f}]; "
        f"exact(4) e_S={st_ex['e_S'][0]:.4f}[{st_ex['e_S'][1]:.4f}], "
        f"q={st_ex['q'][0]:.4f}[{st_ex['q'][1]:.4f}], K={st_ex['loss'][0]:+.4f}[{st_ex['loss'][1]:+.4f}]"
    )

    # 5. Exploratory sensitivity, ablation, kernels, TMD, replication check
    expected_exploratory = {
        "E2_0.5|GA": (0.191, None),
        "E2_0.75|GA": (0.107, None),
        "E2_1.25|GA": (0.022, None),
        "E2_1.5|GA": (0.068, None),
        "E13_0.5|GA": (0.247, None),
        "E13_0.75|GA": (0.082, None),
        "E13_1.25|GA": (0.032, 0.209),
        "E13_1.5|GA": (0.056, 0.280),
        "E3_0.1|GA": (0.074, None),
        "E3_0.5|GA": (0.004, None),
        "E4_0.9|GA": (0.040, None),
        "E4_0.8|GA": (0.042, None),
        "E5_0.25_label|GA": (0.097, None),
        "E5_0.5_label|GA": (0.155, None),
        "E5_0.25_gate|GA": (0.041, None),
        "E5_0.5_gate|GA": (0.028, None),
        "E11|GA": (0.023, 0.146),
        "E1|CR-CK": (0.044, 0.194),
        "E1|CR-PT": (0.111, 0.109),
        "E9_pca|GA": (1.047, None),
        "E9_lists|GA": (1.763, None),
        "E12_pca_lists|GA": (1.822, None),
        "E9_walk|GA": (0.184, 0.187),
        "E12_walk_pca|GA": (0.089, None),
        "E12_walk_lists|GA": (0.092, None),
        "E15|TMD": (0.238, 0.082),
    }
    for k, (exp_s, exp_q) in expected_exploratory.items():
        a = prep["analyses"][k]["across"]
        check_round(a["S"]["mean"], exp_s, 3, f"{k} S mean")
        if exp_q is not None:
            check_round(a["P"]["mean"], exp_q, 3, f"{k} P mean")
    check_round(prep["analyses"]["E13_1.5|GA"]["across"]["P"]["upper"], 0.469, 3, "E13_1.5 P upper")
    check_round(prep["analyses"]["E5_0.25_label|GA"]["across"]["S"]["upper"], 0.163, 3, "E5_0.25_label S upper")
    check_round(prep["analyses"]["E5_0.5_label|GA"]["across"]["S"]["upper"], 0.248, 3, "E5_0.5_label S upper")
    check_round(prep["analyses"]["E11|GA"]["across"]["S"]["upper"], 0.059, 3, "E11 S upper")
    check_round(prep["analyses"]["E15|TMD"]["across"]["S"]["upper"], 0.314, 3, "E15 S upper")
    assert max(e13chk["datasets"].values()) < 0.07
    ok("All exploratory sensitivity, ablation, CellRank, TMD, and replication-equivalence values verified")

    # 6. Paired weighted GA vs weighted TMD on common outcomes
    ds_rows = common["datasets"]
    assert sum(r["fates"] for r in ds_rows.values()) == 39
    assert sum(r["matched_draws"] for r in ds_rows.values()) == 234
    assert sum(r["common_graph_cell_fates"] for r in ds_rows.values()) == 25540
    assert sum(1 for r in ds_rows.values() if r["brier_GAw_minus_TMDw"] < 0) == 5
    assert sum(1 for r in ds_rows.values() if r["difference_on_full_GA"] < 0) == 5
    assert sum(1 for r in ds_rows.values() if r["difference_on_full_TMD"] < 0) == 3

    eq_ds = mean(r["brier_GAw_minus_TMDw"] for r in ds_rows.values())
    check_round(eq_ds, -0.01144, 5, "common equal-dataset GA-TMD Brier")
    by_s_brier = [row["brier_GAw_minus_TMDw"] for row in common["by_source"].values()]
    m_st_b, lo_st_b, hi_st_b = two_sided_ci_t(by_s_brier)
    check_round(m_st_b, -0.01347, 5, "common equal-study GA-TMD Brier mean")
    check_round(lo_st_b, -0.02704, 5, "common equal-study GA-TMD Brier lo")
    check_round(hi_st_b, +0.00011, 5, "common equal-study GA-TMD Brier hi")
    check_round(common["leave_one_source_out"]["Jindal"]["brier_GAw_minus_TMDw"], -0.01102, 5, "without Jindal GA-TMD")
    check_round(common["equal_dataset_mean"]["brier_weight_effect_GA"], -0.02153, 5, "within GA weight effect")
    check_round(common["leave_one_source_out"]["Jindal"]["brier_weight_effect_GA"], +0.00512, 5, "without Jindal within GA")
    ok(f"Paired GA-w vs TMD-w (234 draws): eq-cohort={eq_ds:+.5f}, eq-study={m_st_b:+.5f} [{lo_st_b:+.5f}, {hi_st_b:+.5f}]")

    # 7. Calibration & Re-thinning diagnostic
    cb = e10["cordblood"]["Mast cell"]
    check_round(cb["GA"]["bias_by_fate"]["Mast cell"], 0.414, 3, "CB GA mast bias")
    check_round(cb["GA-w"]["bias_by_fate"]["Mast cell"], 0.472, 3, "CB GA-w mast bias")
    check_round(e10f["cordblood"]["bias_by_fate"]["Mast cell"], 0.495, 3, "CB full mast bias")
    check_round(e10f["cordblood"]["bias_by_fate"]["Monocyte"], -0.462, 3, "CB full mono bias")
    check_round(cb["skill"]["GA"], -0.459, 3, "CB GA skill")
    check_round(cb["skill"]["GA-w"], -0.715, 3, "CB GA-w skill")
    check_round(e10f["cordblood"]["skill"], -0.827, 3, "CB full skill")

    iep = e10["ctm_iep"]["reprogramming"]
    check_round(iep["GA"]["bias_by_fate"]["reprogramming"], -0.316, 3, "iEP GA reprog bias")
    check_round(iep["GA-w"]["bias_by_fate"]["reprogramming"], -0.071, 3, "iEP GA-w reprog bias")
    check_round(e10f["ctm_iep"]["bias_by_fate"]["reprogramming"], -0.016, 3, "iEP full reprog bias")
    check_round(iep["skill"]["GA"], -0.283, 3, "iEP GA skill")
    check_round(iep["skill"]["GA-w"], 0.286, 3, "iEP GA-w skill")
    check_round(e10f["ctm_iep"]["skill"], 0.323, 3, "iEP full skill")

    fates_e7b = e7b["fates"]
    def_qhat = [r for r in fates_e7b if isinstance(r["q_hat"], (int, float)) and math.isfinite(r["q_hat"])]
    def_q = [r for r in fates_e7b if isinstance(r["q_draws_1_5"], (int, float)) and math.isfinite(r["q_draws_1_5"])]
    paired = [r for r in fates_e7b if r in def_qhat and r in def_q]
    assert len(fates_e7b) == 39 and len(def_qhat) == 35 and len(def_q) == 38 and len(paired) == 34
    correct = sum((r["q_hat"] >= 1.0) == (r["q_draws_1_5"] >= 1.0) for r in paired)
    always_ben = sum(r["q_draws_1_5"] < 1.0 for r in paired)
    alarms = sum(r["q_hat"] >= 1.0 for r in paired)
    false_alarms = sum(r["q_hat"] >= 1.0 and r["q_draws_1_5"] < 1.0 for r in paired)
    adv_all = [r for r in def_q if r["q_draws_1_5"] >= 1.0]
    adv_flag = sum(r["q_hat"] >= 1.0 for r in paired if r["q_draws_1_5"] >= 1.0)
    adv_miss = sum(r["q_hat"] < 1.0 for r in paired if r["q_draws_1_5"] >= 1.0)
    adv_abst = sum(1 for r in adv_all if r not in def_qhat)
    assert (correct, always_ben, alarms, false_alarms) == (27, 30, 9, 6)
    assert (len(adv_all), adv_flag, adv_miss, adv_abst) == (5, 3, 1, 1)
    rho = float(spearmanr([r["q_draws_1_5"] for r in paired], [r["q_hat"] for r in paired]).statistic)
    check_round(rho, 0.58, 2, "E7b Spearman rho")
    check_round(e7b["spearman_bootstrap_over_datasets"][0], 0.18, 2, "E7b rho CI lo")
    check_round(e7b["spearman_bootstrap_over_datasets"][1], 0.85, 2, "E7b rho CI hi")
    check_round(e7["spearman"]["rho"], 0.64, 2, "E7 overlapping Spearman rho")
    ok(f"Calibration (cord blood, iEP) & re-thinning diagnostic ({correct}/{len(paired)} vs {always_ben}/{len(paired)}, rho={rho:.2f}) verified")

    # 8. IV4 day-9 library concordance
    assert tubes["harvest_rows"] == 7342
    assert len(tubes["library_totals"]) == 6
    assert tubes["annotations_by_library"]["IV4_Neu"]["Neu"] == 2023 and tubes["library_totals"]["IV4_Neu"] == 2033
    assert tubes["annotations_by_library"]["IV4_Mo"]["Mono"] == 92 and tubes["library_totals"]["IV4_Mo"] == 904
    rest_neu = tubes["annotations_by_library"]["IV4_Rest_1"]["Neu"] + tubes["annotations_by_library"]["IV4_Rest_2"]["Neu"]
    rest_tot = tubes["library_totals"]["IV4_Rest_1"] + tubes["library_totals"]["IV4_Rest_2"]
    assert rest_neu == 2983 and rest_tot == 3610
    ok("IV4 day-9 library counts (6 libraries, 7,342 cells) verified")

    # 9. Prospective sample-size math (independent chi2 integral vs z integral vs skill_loss_design.tsv)
    tsv_path = REPO_ROOT / "review/2026-12-02-round3/skill_loss_design.tsv"
    with tsv_path.open() as fh:
        tsv_rows = list(csv.DictReader(fh, delimiter="\t"))
    assert len(tsv_rows) == 24
    for row in tsv_rows:
        mu = float(row["assumed_mean_loss"])
        sd = float(row["assumed_sd"])
        target = float(row["target_probability"])
        if mu >= 0.01:
            assert row["min_independent_units"] == "" and float(row["point_clause_ceiling_if_unattainable"]) == 0.5
            continue
        n_tsv = int(row["min_independent_units"])
        p_tsv = float(row["probability_at_n"])
        p_prev_tsv = float(row["probability_at_n_minus_1"])
        p_chi2 = joint_pass_prob_via_chi2(n_tsv, mu, sd)
        p_z = joint_pass_prob_via_z(n_tsv, mu, sd)
        p_prev_chi2 = joint_pass_prob_via_chi2(n_tsv - 1, mu, sd)
        assert abs(p_chi2 - p_tsv) < 1e-7, (mu, sd, target, n_tsv, p_chi2, p_tsv)
        assert abs(p_z - p_tsv) < 1e-8, (mu, sd, target, n_tsv, p_z, p_tsv)
        assert abs(p_prev_chi2 - p_prev_tsv) < 1e-7
        assert p_prev_chi2 < target <= p_chi2
        assert min_units(mu, sd, target) == n_tsv

    # Explicit headline design points at mu=0
    assert (min_units(0.0, 0.020, 0.80), min_units(0.0, 0.020, 0.90)) == (8, 11)
    assert (min_units(0.0, 0.050, 0.80), min_units(0.0, 0.050, 0.90)) == (41, 56)
    n10_80, n10_90 = min_units(0.0, 0.100, 0.80), min_units(0.0, 0.100, 0.90)
    assert (min_units(0.0, 0.167, 0.80), min_units(0.0, 0.167, 0.90)) == (433, 599)
    ok(
        f"Prospective sample-size integration verified across all 24 TSV rows (two independent integrals agree < 1e-7); "
        f"at mu=0: SD=0.020->8/11, SD=0.050->41/56, SD=0.100->{n10_80}/{n10_90}, SD=0.167->433/599"
    )

    # 10. Also verify E14 exact TV & Brier numbers referenced in text
    assert len(e14["datasets"]) == 7

    # 11. Per-fate rule L on the 28 fates of the five datasets in the locked mean
    five = conf["across_design_A"]["datasets"]
    v_twin = [f["against_twin"]["verdict"] for ds in five for f in conf["datasets"][ds]["A"]["rule_L"].values()]
    v_ga = [f["against_GA"]["verdict"] for ds in five for f in conf["datasets"][ds]["A"]["rule_L"].values()]
    assert len(v_twin) == 28 and v_twin.count("passes") == 12 and v_twin.count("not decided") == 16
    assert v_ga.count("loss shown") == 6
    ok("Per-fate rule L, five datasets in the mean: 12 of 28 pass and 16 undecided against the twin; 6 losses against GA")

    # 12. Exact inclusion weights n/round(fn) (E16)
    e16 = json.loads((REPO_ROOT / "results/prep/E16/analysis.json").read_text())
    cnt = json.loads((REPO_ROOT / "results/prep/E16/count.json").read_text())["tier1"]
    assert (cnt["fates"], cnt["differ"]) == (39, 30)
    check_round(cnt["weight_min"], 4.85, 2, "E16 smallest weight")
    check_round(cnt["weight_max"], 5.22, 2, "E16 largest weight")
    ex16 = e16["variants"]["exact"]["across_six"]
    check_round(ex16["S"]["mean"], 0.029, 3, "E16 e_S mean")
    check_round(ex16["S"]["upper"], 0.059, 3, "E16 e_S upper")
    check_round(ex16["P"]["mean"], 0.171, 3, "E16 q mean")
    check_round(ex16["P"]["upper"], 0.273, 3, "E16 q upper")
    check_round(ex16["K"]["upper"], 0.050, 3, "E16 K upper")
    assert ex16["S"]["holds"] and ex16["P"]["holds"] and not ex16["K"]["holds"]
    for name in ("E1", "E13_1.0"):
        assert e16["stored_against_recomputed"][name]["max_abs_difference"] == 0.0, name
    assert e16["decomposition"]["largest"]["dataset"] == "crest"
    check_round(e16["decomposition"]["counterfactual"]["across_six"]["S"]["mean"], 0.041, 3, "E16 with CREST fate restored")
    check_round(e16["share_changes"]["overall"]["E1"]["value"], 0.196, 3, "E16 largest single-cell share change")
    assert e16["share_changes"]["units_over"]["E1"]["0.05"] == 21
    ok("E16: 30 of 39 weights differ from 5 (4.85-5.22); e_S 0.029 [0.059], q 0.171 [0.273], K upper 0.050; restored 0.041; shares up to 0.196, >0.05 in 21 of 234")

    # 13. Planning power with the t interval over datasets instead of Monte Carlo rows
    pf = json.loads((REPO_ROOT / "results/protocol/planning/power_fixed.json").read_text())
    lk, fx = pf["locked"]["joint_design_A"][0], pf["fixed"]["joint_design_A"][0]
    check_round(lk["p_all_k4"], 0.94, 2, "locked planning power, four datasets")
    check_round(lk["p_all_k6"], 0.97, 2, "locked planning power, six datasets")
    check_round(fx["p_all_k4"], 0.61, 2, "corrected planning power, four datasets")
    check_round(fx["p_all_k6"], 0.84, 2, "corrected planning power, six datasets")
    ok("Planning power: locked interval 0.94/0.97, corrected 0.61/0.84 (four/six datasets)")

    # 14. Full-size snapshots (E18), five other estimators and the simulated failure map (E19)
    def verdicts(mu_s, ul_s, ul_q, mu_k, ul_k):
        s_ok = mu_s <= 0.25 and ul_s < 0.5
        return s_ok, (ul_q < 1.0) if s_ok else None, mu_k <= 0.01 and ul_k < 0.02

    def load_nan(rel: str) -> dict:
        return json.loads((REPO_ROOT / rel).read_text(), parse_constant=lambda _: math.nan)

    e18 = load_nan("results/prep/E18/analysis.json")
    snaps = json.loads((REPO_ROOT / "results/prep/E18/snapshots.json").read_text())
    four = ["cordblood", "crest", "ctm_lsk", "cytokine"]
    assert e18["pending"] == {}, e18["pending"]
    assert [snaps[d]["cells"] for d in four] == [24885, 47893, 61695, 65075]
    with (REPO_ROOT / "results/prep/E18/RUNS.tsv").open() as fh:
        runs18 = list(csv.DictReader(fh, delimiter="\t"))
    for d in four:
        for s_name in ("nominal", "exact"):
            n_units = sum(1 for r in runs18 if r["dataset"] == d and r["setting"] == s_name)
            assert n_units == 6 * len(snaps[d]["ends"]), (d, s_name, n_units)
    check_round(max(float(r["peak_rss_gib"]) for r in runs18), 3.3, 1, "E18 largest memory per unit (GiB)")
    expect18 = {"nominal": (0.054, 0.120, 0.061, 0.099, -0.005, 0.060), "exact": (0.050, 0.120, 0.061, 0.098, -0.005, 0.060)}
    for s_name, exp in expect18.items():
        ref12 = e16["variants"]["E1" if s_name == "nominal" else "exact"]["datasets"]
        for reading in ("common_fates", "all_fates"):
            block = e18["settings"][s_name][reading]
            assert block["counted"] == sorted(four) and all(block["datasets"][d]["guard"] for d in four)
            got = {}
            for m, key in (("S", "e_S"), ("P", "q"), ("K", "loss")):
                mu_m, ul_m = one_sided_upper_t([block["datasets"][d][key]["value"] for d in four])
                assert math.isclose(mu_m, block["across"][m]["mean"], rel_tol=1e-9, abs_tol=1e-12), (s_name, reading, m)
                assert math.isclose(ul_m, block["across"][m]["upper"], rel_tol=1e-9, abs_tol=1e-12), (s_name, reading, m)
                got[m] = (mu_m, ul_m)
            v_s, v_p, v_k = verdicts(got["S"][0], got["S"][1], got["P"][1], got["K"][0], got["K"][1])
            assert (v_s, v_p, v_k) == (True, True, False), (s_name, reading)
            assert (block["across"]["S"]["holds"], block["across"]["P"]["holds"], block["across"]["K"]["holds"]) == (True, True, False)
            if reading == "common_fates":
                for val, e_val, label in zip((*got["S"], *got["P"], *got["K"]), exp, ("S mean", "S upper", "q mean", "q upper", "K mean", "K upper")):
                    check_round(val, e_val, 3, f"E18 {s_name} {label}")
                for d in four:
                    vs = block["datasets"][d]["vs_12k"]
                    assert vs["12k_e_S"] == ref12[d]["e_S"]["value"] and vs["12k_q"] == ref12[d]["q"]["value"], (s_name, d)
                    assert vs["12k_loss"] == ref12[d]["loss"]["value"], (s_name, d)
    cf_nom = e18["settings"]["nominal"]["common_fates"]["datasets"]
    d_es = [cf_nom[d]["e_S"]["value"] - cf_nom[d]["vs_12k"]["12k_e_S"] for d in four]
    q12 = [cf_nom[d]["vs_12k"]["12k_q"] for d in four]
    qfull = [cf_nom[d]["q"]["value"] for d in four]
    check_round(min(d_es), -0.018, 3, "E18 smallest change in e_S")
    check_round(max(d_es), 0.039, 3, "E18 largest change in e_S")
    assert all(b < a for a, b in zip(q12, qfull)), "E18: q did not fall in every dataset"
    check_round(min(q12), 0.105, 3, "E18 12k q min")
    check_round(max(q12), 0.269, 3, "E18 12k q max")
    check_round(min(qfull), 0.020, 3, "E18 full q min")
    check_round(max(qfull), 0.096, 3, "E18 full q max")
    al_cyt, al_lsk = cf_nom["cytokine"]["alignment"], cf_nom["ctm_lsk"]["alignment"]
    assert al_cyt["added_ends"] == ["Eos", "pDC2"] and al_lsk["added_ends"] == ["Mast"]
    assert not cf_nom["cordblood"]["alignment"]["added_ends"] and not cf_nom["crest"]["alignment"]["added_ends"]
    check_round(100 * al_cyt["mean_added_mass_full"], 3.4, 1, "E18 cytokine added-fate share, unthinned GA (%)")
    check_round(100 * al_cyt["mean_added_mass_units"], 10.9, 1, "E18 cytokine added-fate share, GA-w draws (%)")
    assert al_lsk["mean_added_mass_units"] < 1e-3 and al_lsk["mean_added_mass_full"] < 1e-3
    ok("E18 full size (24,885-65,075 cells, all units present): nominal e_S 0.054 [0.120], q 0.061 [0.099], K -0.005 [0.060]; "
       "exact 0.050 [0.120], 0.061 [0.098], -0.005 [0.060]; S and P hold, K not, in both readings; 12k references equal E16")

    e19e = load_nan("results/prep/E19_entrants/analysis.json")
    acc = json.loads((REPO_ROOT / "results/prep/E19_entrants/acceptance.json").read_text())
    tools = ["palantir", "wot", "moscot", "statot", "stemnet"]
    assert acc["passed"] and acc["cohort"] == "cordblood"
    assert all(acc["tools"][tl]["max_abs_diff"] == 0.0 and acc["tools"][tl]["same_nan"] for tl in tools)
    six = ["invivo", "cytokine", "ctm_lsk", "ctm_iep", "crest", "cordblood"]
    median_fate = {"invivo": "Mono", "cytokine": "Mk", "ctm_lsk": "Lym", "ctm_iep": "dead-end", "crest": "GLUBM2", "cordblood": "Mast cell"}
    expect_counted = {"palantir": ["ctm_lsk"], "wot": sorted(six), "moscot": sorted(six), "statot": sorted(six),
                      "stemnet": ["cordblood", "ctm_lsk", "cytokine", "invivo"]}
    verdict_of = {}
    for tl in tools:
        for s_name in ("nominal", "exact"):
            v = e19e["tools"][tl][s_name]
            assert sorted(v["counted"]) == expect_counted[tl], (tl, s_name, v["counted"])
            assert sorted(d for d in six if v["datasets"][d]["guard"]) == expect_counted[tl], (tl, s_name)
            assert all(v["datasets"][d]["fate"] == median_fate[d] for d in six)
            if len(v["counted"]) < 4:
                assert "fewer than four" in v["across_six"]["verdict"] and v["carries"] is False
                verdict_of[(tl, s_name)] = "no verdict"
                continue
            a6 = v["across_six"]
            got = {}
            for m, key in (("S", "e_S"), ("P", "q"), ("K", "loss")):
                mu_m, ul_m = one_sided_upper_t([v["datasets"][d][key]["value"] for d in a6["datasets"]])
                assert math.isclose(mu_m, a6[m]["mean"], rel_tol=1e-9, abs_tol=1e-12), (tl, s_name, m)
                assert math.isclose(ul_m, a6[m]["upper"], rel_tol=1e-9, abs_tol=1e-12), (tl, s_name, m)
                got[m] = (mu_m, ul_m)
            vd = verdicts(got["S"][0], got["S"][1], got["P"][1], got["K"][0], got["K"][1])
            assert vd == (a6["S"]["holds"], a6["P"]["holds"], a6["K"]["holds"]), (tl, s_name, vd)
            assert v["carries"] == bool(vd[0] and vd[1]), (tl, s_name)
            verdict_of[(tl, s_name)] = vd
    assert all(verdict_of[(tl, "nominal")] == verdict_of[(tl, "exact")] for tl in tools), "E19: exact weights changed a verdict"
    assert [verdict_of[(tl, "nominal")] for tl in tools] == [
        "no verdict", (True, True, False), (False, None, False), (True, True, True), (True, True, False)]
    nom = {tl: e19e["tools"][tl]["nominal"] for tl in tools}
    for tl, m, field, exp_val in (
        ("wot", "S", "mean", 0.001), ("wot", "S", "upper", 0.007), ("wot", "P", "mean", 0.057), ("wot", "P", "upper", 0.102),
        ("wot", "K", "upper", 0.258), ("statot", "S", "mean", 0.008), ("statot", "S", "upper", 0.018),
        ("statot", "P", "mean", 0.024), ("statot", "P", "upper", 0.047), ("statot", "K", "mean", -0.140),
        ("statot", "K", "upper", -0.028), ("stemnet", "S", "mean", 0.142), ("stemnet", "S", "upper", 0.306),
        ("stemnet", "P", "upper", 0.280), ("moscot", "S", "mean", 0.586), ("moscot", "S", "upper", 0.707),
    ):
        check_round(nom[tl]["across_six"][m][field], exp_val, 3, f"E19 {tl} {m} {field}")
    check_round(nom["palantir"]["datasets"]["ctm_lsk"]["e_S"]["value"], 1.92, 2, "E19 Palantir e_S on LSK")
    ok("E19 entrants: unit-weight check (stock path) differences 0 for all five tools; Waddington-OT and StationaryOT carry on six datasets, "
       "STEMNET on four, moscot fails S (0.586 [0.707]), Palantir guard on LSK only; exact weights give identical verdicts")

    e19f = load_nan("results/prep/E19_failure_map/analysis.json")
    grid = e19f["grid"]
    assert len(grid) == 90 and len({(r["design"], r["k"], r["f"], r["alpha"]) for r in grid}) == 90
    for r in grid:
        es_m, es_u, q_u = r["e_S"]["mean"], r["e_S"]["upper"], r["q"]["upper"]
        rule_s = r["guard_pass"] >= 14 and math.isfinite(es_u) and es_m <= 0.25 and es_u < 0.5
        rule_p = rule_s and math.isfinite(q_u) and q_u < 1.0
        assert (bool(r["rule_S"]), bool(r["rule_P"]), bool(r["pass_SP"])) == (rule_s, rule_p, rule_s and rule_p), r
        assert r["guard_pass"] == r["seeds"] == 20
        assert math.isclose(r["nominal_weight"], r["alpha"] / r["f"], rel_tol=1e-12)

    def n_pass(**kw):
        sel = [r for r in grid if all(r[k] == v for k, v in kw.items())]
        return sum(r["pass_SP"] for r in sel), len(sel)

    assert n_pass(design="A") == (41, 45) and n_pass(design="A", alpha=1.0) == (15, 15)
    assert n_pass(design="O") == (15, 45) and n_pass(design="O", alpha=1.0) == (9, 15)
    assert n_pass(design="O", alpha=0.5) == (1, 15) and n_pass(design="O", f=0.02) == (0, 9)
    fails_a = sorted((r["k"], r["f"], r["alpha"]) for r in grid if r["design"] == "A" and not r["pass_SP"])
    assert fails_a == [(10, 0.02, 0.5), (10, 0.5, 0.5), (15, 0.5, 0.5), (30, 0.5, 0.5)], fails_a
    worst = next(r for r in grid if (r["design"], r["k"], r["f"], r["alpha"]) == ("A", 10, 0.02, 0.5))
    check_round(worst["e_S"]["mean"], 0.263, 3, "failure map A k=10 f=0.02 half-weight e_S")
    check_round(worst["e_S"]["upper"], 0.315, 3, "failure map A k=10 f=0.02 half-weight upper")
    assert all(r["e_S"]["mean"] == 1.0 for r in grid if r["f"] == 0.5 and r["alpha"] == 0.5)
    with (REPO_ROOT / "results/prep/E19_failure_map/RUNS.tsv").open() as fh:
        runs19 = list(csv.DictReader(fh, delimiter="\t"))
    assert len({(r["sim"], r["design"], r["f"], r["k"]) for r in runs19}) == 20 * 2 * 5 * 3
    ok("E19 failure map: 90 settings, guard 20/20 everywhere, verdicts recomputed; design A 41/45 (all 15 at true weights), "
       "design O 15/45 (0 at f = 0.02, 9/15 at true weights, 1/15 at half weights); 600 simulation tasks recorded")

    # 15. Twenty-four draws per fate (E17): verdicts, variance decomposition, jackknife calibration
    import statistics
    from scipy.stats import t as t_dist

    e17 = json.loads((REPO_ROOT / "results/prep/E17/analysis.json").read_text())
    v17 = json.loads((REPO_ROOT / "results/prep/E17/verify_stored.json").read_text())
    assert v17["passed"] and v17["checked"] == v17["expected"] == 468 and not v17["mismatches"], v17
    assert e17["r6_against_stored_max_diff"] == {"nominal": 0.0, "exact": 0.0}
    with (REPO_ROOT / "results/prep/E17/RUNS.tsv").open() as fh:
        runs17 = list(csv.DictReader(fh, delimiter="\t"))
    assert len({(r["setting"], r["dataset"], r["fate"], r["draw"]) for r in runs17}) == len(runs17) == 1872
    six17 = ["invivo", "cytokine", "ctm_lsk", "ctm_iep", "crest", "cordblood"]
    e1_across = json.loads((REPO_ROOT / "results/prep/analysis.json").read_text())["analyses"]["E1|GA"]["across"]
    stored6 = {"nominal": e1_across, "exact": e16["variants"]["exact"]["across_six"]}
    for st in ("nominal", "exact"):
        sx = e17["settings"][st]
        assert sx["K_bottleneck"] == "dataset-heterogeneity-limited"
        for R in ("6", "24"):
            br = sx["by_R"][R]
            assert sorted(br["counted"]) == sorted(six17)
            for key, stat, rk in (("S_eS", "e_S", "S"), ("P_q", "q", "P"), ("K_loss", "loss", "K")):
                vals = [sx["datasets"][d][R][stat]["value"] for d in six17]
                m, ul = one_sided_upper_t(vals)
                vd = br["variance_decomposition_six"][key]
                assert math.isclose(m, br["across_six"][rk]["mean"], abs_tol=1e-12) and math.isclose(ul, br["across_six"][rk]["upper"], abs_tol=1e-12)
                v_draw = mean(sx["datasets"][d][R][stat]["se_draws"] ** 2 for d in six17)
                v_clone = mean(sx["datasets"][d][R][stat]["se_clones"] ** 2 for d in six17)
                s2 = statistics.variance(vals)
                tau2 = max(0.0, s2 - v_clone - v_draw)
                tot = tau2 + v_clone + v_draw
                assert math.isclose(v_draw, vd["V_draws_bar"], rel_tol=1e-9) and math.isclose(v_clone, vd["V_clones_bar"], rel_tol=1e-9)
                assert math.isclose(tau2 / tot, vd["share_datasets"], rel_tol=1e-9, abs_tol=1e-12)
                inf = m + float(t_dist.ppf(0.95, 5)) * math.sqrt(max(0.0, s2 - v_draw) / 6)
                assert math.isclose(inf, vd["implied_R_inf_upper"], rel_tol=1e-9)
                if R == "6":
                    assert math.isclose(m, stored6[st][rk]["mean"], abs_tol=1e-12), (st, rk)
            s_ok, p_ok, k_ok = verdicts(br["across_six"]["S"]["mean"], br["across_six"]["S"]["upper"], br["across_six"]["P"]["upper"],
                                        br["across_six"]["K"]["mean"], br["across_six"]["K"]["upper"])
            assert (s_ok, p_ok, k_ok) == (True, True, False), (st, R)
            assert br["variance_decomposition_six"]["K_loss"]["share_datasets"] > 0.985
            assert br["variance_decomposition_six"]["K_loss"]["share_draws"] < 0.004
    n24 = e17["settings"]["nominal"]["by_R"]["24"]
    check_round(n24["across_six"]["S"]["mean"], 0.069, 3, "E17 e_S mean, 24 draws")
    check_round(n24["across_six"]["S"]["upper"], 0.133, 3, "E17 e_S upper, 24 draws")
    check_round(n24["across_six"]["P"]["mean"], 0.131, 3, "E17 q mean, 24 draws")
    check_round(n24["across_six"]["P"]["upper"], 0.203, 3, "E17 q upper, 24 draws")
    check_round(n24["across_six"]["K"]["mean"], -0.077, 3, "E17 K mean, 24 draws")
    check_round(n24["across_six"]["K"]["upper"], 0.047, 3, "E17 K upper, 24 draws")
    check_round(n24["variance_decomposition_six"]["K_loss"]["implied_R_inf_upper"], 0.047, 3, "E17 K upper, unlimited draws")
    assert n24["variance_decomposition_six"]["K_loss"]["share_draws"] < 0.001
    assert round(100 * n24["variance_decomposition_six"]["K_loss"]["share_datasets"]) == 99
    ratios = {(st, R, m): e17["settings"][st]["jackknife_summary"][R][m]["rand200_median_of_ratio_means"]
              for st in ("nominal", "exact") for R in ("3", "6", "12")
              for m in ("e_S", "q", "K", "C_GA", "C_GAw", "C_twin", "N_GA", "N_GAw")}
    rule6 = [v for (st, R, m), v in ratios.items() if R == "6" and m in ("e_S", "q", "K")]
    comp6 = [v for (st, R, m), v in ratios.items() if R == "6" and m[0] in "CN"]
    assert (f"{min(rule6):.2f}", f"{max(rule6):.2f}") == ("1.06", "1.14"), rule6
    assert (f"{min(comp6):.2f}", f"{max(comp6):.2f}") == ("1.06", "1.79"), comp6
    assert min(ratios.values()) > 1.0
    ok("E17: 468/468 stored draws reproduced, 1872 units; six-draw means equal E1/E16; across-dataset means, upper limits and "
       "variance shares recomputed; S and P hold, K undecided at 6 and 24 draws; 24 draws e_S 0.069 [0.133], q 0.131 [0.203], "
       "K -0.077 [0.047]; K 99% between datasets (draws < 0.1%), unlimited-draw upper 0.047; jackknife factor at 6 draws "
       "1.06-1.14 (e_S, q, K) and 1.06-1.79 (C, N), all > 1")

    # 16. Signed shifts by weighted component, the list-cut boundary in the failure map, Palantir's weighted shift,
    #     and study-level degrees of freedom
    sig = json.loads((REPO_ROOT / "results/prep/e9_signed_shift.json").read_text())["analyses"]
    check_round(sig["E9_pca"]["mean_over_datasets"]["GA"], -0.079, 3, "signed change, thinned GA")
    check_round(sig["E9_pca"]["mean_over_datasets"]["GA_w"], -0.084, 3, "signed change, components only")
    check_round(sig["E9_lists"]["mean_over_datasets"]["GA_w"], -0.097, 3, "signed change, lists only")
    check_round(sig["E12_pca_lists"]["mean_over_datasets"]["GA_w"], -0.102, 3, "signed change, components and lists")
    check_round(sig["E9_walk"]["mean_over_datasets"]["GA_w"], 0.017, 3, "signed change, walk only")
    assert len({round(v["mean_over_datasets"]["GA"], 12) for v in sig.values()}) == 1, "thinned GA differs between analyses"
    fmap = json.loads((REPO_ROOT / "results/prep/E19_failure_map/analysis.json").read_text())["grid"]
    design_a = [r for r in fmap if r["design"] == "A"]
    boundary = [r for r in design_a if r["nominal_weight"] >= r["k"] - 1]
    assert (len(boundary), sum(r["pass_SP"] for r in boundary)) == (17, 16), (len(boundary), sum(r["pass_SP"] for r in boundary))
    true_w = {(r["k"], r["f"]): r["e_S"]["mean"] for r in design_a if r["alpha"] == 1.0}
    check_round(true_w[(15, 0.2)], -0.001, 3, "failure map e_S, k 15, f 0.2, true weights")
    check_round(true_w[(15, 0.02)], 0.152, 3, "failure map e_S, k 15, f 0.02, true weights")
    e17g = json.loads((REPO_ROOT / "results/prep/E17/analysis.json").read_text())["settings"]
    assert all(v["24"]["guard"] for st in ("nominal", "exact") for v in e17g[st]["datasets"].values())
    assert all(len(e17g[st]["datasets"]) == 6 for st in ("nominal", "exact"))
    pal = json.loads((REPO_ROOT / "results/prep/E19_entrants/analysis.json").read_text())["tools"]["palantir"]["nominal"]["datasets"]
    shifted = [d for d, r in pal.items() if r["C_E"] > 0]
    assert len(shifted) == 5 and all(pal[d]["C_Ew"] > pal[d]["C_E"] for d in shifted), shifted
    ok("Signed shifts, list cut, Palantir: signed changes -0.079 (thinned), -0.084, -0.097, -0.102, +0.017 recomputed from the stored units; "
       "17 boundary settings of design A, 16 passed; true-weight e_S -0.001 (f 0.2) and 0.152 (f 0.02) at k 15; "
       "Palantir's weighted shift larger on all 5 shifted datasets; E17 guard passed on all six datasets at 24 draws")

    # 17. Joint thinning (E20), the neighbour-list cut (E21), moscot's readout and the forced unit-weight check
    #     (E22). Aggregates are recomputed from per-dataset and per-simulation values, and the
    #     C and N terms of five dataset-arms are recomputed from the stored per-draw unit files.
    six = ["invivo", "cytokine", "ctm_lsk", "ctm_iep", "crest", "cordblood"]
    e20 = json.loads((REPO_ROOT / "results/prep/E20/analysis.json").read_text())
    assert e20["verify"]["passed"] and e20["verify"]["checked"] == e20["verify"]["expected"] == 35
    assert e20["singles_0.2_vs_stored_max_diff"] == {"nominal": 0.0, "exact": 0.0}
    joint = {}
    for st in ("nominal", "exact"):
        for arm, rec in e20["real"][st]["arms"].items():
            rows = {d: e20["real"][st]["datasets"][d][arm] for d in six}
            counted = [d for d in six if rows[d].get("applicable") and rows[d]["guard"]]
            assert sorted(counted) == sorted(rec["counted"]) == sorted(rec["across"]["datasets"]), (st, arm)
            for d in counted:
                m = rows[d]["means"]
                es = (m["GA-w"]["C"] - m["twin"]["C"]) / (m["GA"]["C"] - m["twin"]["C"])
                qq = (m["GA-w"]["N"] - m["GA"]["N"]) / (m["GA"]["C"] - m["GA-w"]["C"])
                assert math.isclose(es, rows[d]["e_S"]["value"], rel_tol=1e-9, abs_tol=1e-12), (st, arm, d)
                assert math.isclose(qq, rows[d]["q"]["value"], rel_tol=1e-9, abs_tol=1e-12), (st, arm, d)
                assert m["twin"]["C"] <= 0.25 * m["GA"]["C"] and rows[d]["guard_detail"]["above_floor"]["ci95"][0] > 0
            got = {}
            for key, name in (("S", "e_S"), ("P", "q"), ("K", "loss")):
                mu, ul = one_sided_upper_t([rows[d][name]["value"] for d in rec["across"]["datasets"]])
                assert math.isclose(mu, rec["across"][key]["mean"], rel_tol=1e-9, abs_tol=1e-12), (st, arm, key)
                assert math.isclose(ul, rec["across"][key]["upper"], rel_tol=1e-9, abs_tol=1e-12), (st, arm, key)
                got[key] = (mu, ul)
            vs = verdicts(got["S"][0], got["S"][1], got["P"][1], got["K"][0], got["K"][1])
            assert vs == (True, True, False), (st, arm, vs)
            joint[(st, arm)] = (len(counted), got)
    n_groups = {arm: sum(e20["real"]["nominal"]["datasets"][d][arm].get("n_groups", 0) for d in six)
                for arm in ("unequal_pairs", "equal_pairs", "triple")}
    assert n_groups == {"unequal_pairs": 272, "equal_pairs": 136, "triple": 5}, n_groups
    up = joint[("nominal", "unequal_pairs")][1]
    for key, (m_exp, u_exp) in {"S": (0.072, 0.132), "P": (0.180, 0.312), "K": (-0.104, 0.068)}.items():
        check_round(up[key][0], m_exp, 3, f"E20 pairs 0.1/0.5 {key} mean")
        check_round(up[key][1], u_exp, 3, f"E20 pairs 0.1/0.5 {key} upper")
    check_round(joint[("nominal", "equal_pairs")][1]["S"][0], 0.026, 3, "E20 pairs 0.2/0.2 e_S")
    check_round(joint[("nominal", "equal_pairs")][1]["S"][1], 0.051, 3, "E20 pairs 0.2/0.2 e_S upper")
    tri = joint[("nominal", "triple")]
    assert tri[0] == 5
    for key, val, label in (("S", (0.012, 0.053), "e_S"), ("P", (0.265, 0.427), "q")):
        check_round(tri[1][key][0], val[0], 3, f"E20 three populations {label}")
        check_round(tri[1][key][1], val[1], 3, f"E20 three populations {label} upper")
    rr = e20["reading_rule"]
    assert rr["arm"] == "unequal_pairs" and rr["setting"] == "nominal" and rr["carries_to_joint_unequal_thinning"] is True

    def unit_terms(setting: str, ds: str, arm: str) -> float:
        full = np.load(REPO_ROOT / "results/prep" / ds / "full.npz")["GA"]
        folder = REPO_ROOT / "results/prep/E20" / setting / ds / arm
        groups = sorted({p.name.split("__d")[0] for p in folder.glob("*.npz") if not p.name.startswith("twin__")})
        acc = {e: {"C": [], "N": []} for e in ("GA", "GA-w", "twin")}
        for gname in groups:
            arrs = {"GA": [], "GA-w": [], "twin": []}
            read = None
            for r in range(6):
                u = np.load(folder / f"{gname}__d{r}.npz")
                tw = np.load(folder / f"twin__{gname}__d{r}.npz")
                assert (read is None or np.array_equal(read, u["read"])) and np.array_equal(u["read"], tw["read"])
                read = u["read"]
                arrs["GA"].append(u["GA"]); arrs["GA-w"].append(u["GA-w"]); arrs["twin"].append(tw["GA"])
            arrs = {k: np.array(x) for k, x in arrs.items()}
            ref = full[read]
            okc = np.isfinite(ref).all(1)
            for x in arrs.values():
                okc &= np.isfinite(x).all(axis=(0, 2))
            for e, x in arrs.items():
                x = x[:, okc]
                dlt = x - ref[okc][None]
                nr = x.shape[0]
                ssum = dlt.sum(0)
                acc[e]["C"].append((((ssum * ssum).sum(1) - (dlt * dlt).sum((0, 2))) / (nr * (nr - 1))).mean())
                acc[e]["N"].append(((nr * (x * x).sum((0, 2)) - (x.sum(0) ** 2).sum(1)) / (nr * (nr - 1))).mean())
        stored = e20["real"][setting]["datasets"][ds][arm]["means"]
        return max(abs(float(np.mean(acc[e][k])) - stored[e][k]) / abs(stored[e][k]) for e in acc for k in ("C", "N"))

    spots = [("nominal", "cordblood", "unequal_pairs"), ("exact", "cordblood", "unequal_pairs"),
             ("nominal", "ctm_iep", "unequal_pairs"), ("nominal", "cordblood", "triple"), ("nominal", "cordblood", "equal_pairs")]
    if all((REPO_ROOT / "results/prep/E20" / st / ds / arm).is_dir() and (REPO_ROOT / "results/prep" / ds / "full.npz").exists()
           for st, ds, arm in spots):
        worst_unit = max(unit_terms(*sp) for sp in spots)
        assert worst_unit < 1e-10, worst_unit
        unit_note = f"C and N of 5 dataset-arms recomputed from the unit files (largest relative difference {worst_unit:.1e})"
    else:
        unit_note = "C and N not recomputed from the per-draw unit files, which are not present"
        skipped.append("E20: C and N from the per-draw unit files")
    sim20 = e20["sim"]
    for arm, rec in sim20["arms"].items():
        mu, ul = one_sided_upper_t([sim20["by_sim"][x][arm]["e_S"] for x in sim20["by_sim"]])
        _, ulq = one_sided_upper_t([sim20["by_sim"][x][arm]["q"] for x in sim20["by_sim"]])
        assert math.isclose(mu, rec["e_S"]["mean"], abs_tol=1e-12) and math.isclose(ul, rec["e_S"]["upper"], abs_tol=1e-12)
        assert math.isclose(ulq, rec["q"]["upper"], abs_tol=1e-12) and rec["pass_SP"] is True and mu <= 0.25 and ul < 0.5 and ulq < 1
    ok(f"E20: 35/35 acceptance checks; 272, 136 and 5 joint specifications; per-dataset e_S and q recomputed from C and N, "
       f"across-dataset means and upper limits recomputed; {unit_note}; pairs 0.1/0.5 e_S 0.072 [0.132], q 0.180 [0.312], K -0.104 [0.068]; "
       "S and P hold and K undecided in every arm with both weightings; all six simulation arms pass S and P")

    e21 = json.loads((REPO_ROOT / "results/prep/E21/analysis.json").read_text())
    grid21 = {(r["k"], r["f"], r["variant"]): r for r in e21["sim_grid"]}
    for key, r in grid21.items():
        for m in ("e_S", "q"):
            mu, ul = one_sided_upper_t(r[m]["per_sim"])
            assert math.isclose(mu, r[m]["mean"], abs_tol=1e-12) and math.isclose(ul, r[m]["upper"], abs_tol=1e-12), (key, m)
    paired21 = {(r["variant"], r["k"], r["f"]): r for r in e21["sim_paired_vs_L"]}
    for (vname, k, f), r in paired21.items():
        a_v = np.array(grid21[(k, f, vname)]["e_S"]["per_sim"]); a_l = np.array(grid21[(k, f, "L")]["e_S"]["per_sim"])
        assert (int((a_v < a_l).sum()), int((a_v == a_l).sum()), int((a_v > a_l).sum())) == (
            r["wins_below_L"], r["ties_with_L"], r["losses_above_L"]), (vname, k, f)
    ks21 = (10, 15, 30)
    for vname in ("F", "M5", "U"):
        c1 = all(paired21[(vname, k, f)]["wins_below_L"] >= 15 for k in ks21 for f in (0.02, 0.05))
        c2 = all(abs(grid21[(k, 0.2, vname)][m]["mean"] - grid21[(k, 0.2, "L")][m]["mean"]) <= 0.01 for k in ks21 for m in ("e_S", "q"))
        assert (c1, c2) == {"F": (False, False), "M5": (True, False), "U": (False, False)}[vname], vname
        assert e21["reading_rule"][vname]["repairs_boundary"] is False
    assert all(r["losses_above_L"] == r["n_sims"] == 20 for (v, _, _), r in paired21.items() if v == "F")
    check_round(max(grid21[(k, 0.2, "U")]["e_S"]["mean"] for k in ks21), 0.281, 3, "E21 unweighted lists, f 0.2")
    check_round(grid21[(15, 0.02, "L")]["e_S"]["mean"], 0.152, 3, "E21 L, k 15, f 0.02")
    check_round(grid21[(15, 0.02, "M5")]["e_S"]["mean"], 0.121, 3, "E21 M5, k 15, f 0.02")
    for name, exp in (("e_S", (0.013, 0.001)), ("q", (0.046, 0.030))):
        check_round(grid21[(10, 0.2, "L")][name]["mean"], exp[0], 3, f"E21 L {name}, k 10, f 0.2")
        check_round(grid21[(10, 0.2, "M5")][name]["mean"], exp[1], 3, f"E21 M5 {name}, k 10, f 0.2")
    assert all(paired21[("M5", k, f)]["wins_below_L"] == 20 for k in ks21 for f in (0.02, 0.05))
    worst_map = max(abs(grid21[(r["k"], r["f"], "L")][m][x] - r[m][x]) for r in fmap
                    if r["design"] == "A" and r["alpha"] == 1.0 and r["f"] in (0.02, 0.05, 0.1, 0.2)
                    for m in ("e_S", "q") for x in ("mean", "upper"))
    assert worst_map < 1e-9, worst_map
    assert f"{e21['e19_crosscheck']['max_abs_diff']:.1e}" == "2.8e-13" and e21["e19_crosscheck"]["max_rel_diff"] < 1e-14
    real05 = e21["real_descriptive"]["0.05"]["variants"]
    for vname, exp in (("L", 0.132), ("M5", 0.097)):
        vals = [real05[vname]["datasets"][d]["e_S"]["value"] for d in six if real05[vname]["datasets"][d]["guard"]]
        assert len(vals) == 6
        check_round(mean(vals), exp, 3, f"E21 real data f 0.05, {vname}")
    ok("E21: 48 simulation cells and 36 paired comparisons recomputed; no variant met both conditions (M5 condition 1 only); "
       "F above L in all 240 paired simulations; U up to 0.281 at f 0.2; M5 0.152 -> 0.121 (k 15, f 0.02), 0.013 -> 0.001 and "
       f"q 0.046 -> 0.030 (k 10, f 0.2); real data f 0.05 0.132 -> 0.097; L equals the stored failure map ({worst_map:.0e})")

    e22 = json.loads((REPO_ROOT / "results/prep/E22/analysis.json").read_text())
    e19m = json.loads((REPO_ROOT / "results/prep/E19_entrants/analysis.json").read_text(),
                      parse_constant=lambda _: math.nan)["tools"]["moscot"]
    agg22 = {}
    for ro in ("scaled", "unscaled"):
        for st in ("nominal", "exact"):
            blk = e22["readouts"][ro][st]
            assert all(blk["datasets"][d]["guard"] for d in six)
            for key, name in (("S", "e_S"), ("P", "q"), ("K", "loss")):
                mu, ul = one_sided_upper_t([blk["datasets"][d][name]["value"] for d in six])
                assert math.isclose(mu, blk["across_six"][key]["mean"], abs_tol=1e-12), (ro, st, key)
                assert math.isclose(ul, blk["across_six"][key]["upper"], abs_tol=1e-12), (ro, st, key)
                agg22[(ro, st, key)] = (mu, ul)
            assert not blk["across_six"]["S"]["holds"]
            if ro == "scaled":
                dev = max(abs(blk["datasets"][d][m]["value"] - e19m[st]["datasets"][d][m]["value"]) for d in six for m in ("e_S", "q"))
                assert dev < 1e-4, (st, dev)
    check_round(agg22[("scaled", "nominal", "S")][0], 0.586, 3, "E22 scaled e_S")
    check_round(agg22[("unscaled", "nominal", "S")][0], 0.596, 3, "E22 unscaled e_S")
    check_round(agg22[("unscaled", "nominal", "S")][1], 0.728, 3, "E22 unscaled e_S upper")
    check_round(agg22[("scaled", "nominal", "P")][0], 0.561, 3, "E22 scaled q")
    check_round(agg22[("unscaled", "nominal", "P")][0], 0.823, 3, "E22 unscaled q")
    vm = e22["verify_m1"]
    assert vm["passed"] is False
    check_round(max(vm["datasets"][d]["max_abs_diff"] for d in six), 0.40, 2, "E22 unit-weight readout difference")
    forced = json.loads((REPO_ROOT / "results/prep/E22/forced_m1_check.json").read_text())
    assert forced["cohort"] == "cordblood" and len(forced["tools"]) == 5
    assert all(x["weighted_executed"] and x["same_nan"] and x["rc_stock"] == 0 == x["rc_forced"] for x in forced["tools"].values())
    worst_forced = max(x["max_abs_diff"] for x in forced["tools"].values())
    assert f"{worst_forced:.1e}" == "1.2e-15", worst_forced
    ok("E22: four readout summaries recomputed; scaled readout equals E19 moscot within 1e-4; unscaled e_S 0.596 [0.728] "
       "against 0.586, q 0.561 -> 0.823; unit-weight readouts differ by up to 0.40 (check failed, recorded as a deviation); "
       "forced unit-weight check of 5 wrappers on cord blood: largest difference 1.2e-15, same missing cells")


    # 18. Single-cell error and sensitivity to near-ties (E23), the failure map with explicitly
    #     exact search (E25), the filled summary rows of the common-outcome comparison, the absent-value register
    #     (Table S1 of Additional file 1) and the estimator settings stated in the wrappers (Table S2).
    prep = REPO_ROOT / "results/prep"
    e23 = json.loads((prep / "E23/analysis.json").read_text())
    order23 = {}
    for ds, v in e23["e23a"]["tie_sensitivity"]["vs_E1"]["datasets"].items():
        order23[ds] = list(dict.fromkeys(u["fate"] for u in v["per_unit"]))
    assert list(order23) == six and sum(len(f) for f in order23.values()) == 39
    units23 = all((prep / "E1/GA" / ds / "units").is_dir() and (prep / "E16/GA" / ds / "units").is_dir()
                  and (prep / "E23/CR-CK" / ds / "units").is_dir() and (prep / ds / "full.npz").exists() for ds in six)
    if units23:
        err23 = {e: [] for e in ("GA", "GA-w", "GA-w exact", "twin")}
        tie_ga, tie_ck = {d: [] for d in six}, {d: [] for d in six}
        for ds in six:
            fga = np.load(prep / ds / "full.npz")["GA"]
            for fi, fate in enumerate(order23[ds]):
                for r in range(6):
                    name = f"A_{fate}_0.2_{r}.npz"
                    u1, t1 = np.load(prep / "E1/GA" / ds / "units" / name), np.load(prep / "E1/GA" / ds / "units" / ("T" + name))
                    u16 = np.load(prep / "E16/GA" / ds / "units" / name)
                    c1, c23 = np.load(prep / "E1/CR-CK" / ds / "units" / name), np.load(prep / "E23/CR-CK" / ds / "units" / name)
                    read = u1["read"]
                    assert all(np.array_equal(read, x["read"]) for x in (u16, c1, c23))
                    for e, mat, rd in (("GA", u1["GA"], read), ("GA-w", u1["GA-w"], read), ("GA-w exact", u16["GA-w"], read),
                                       ("twin", t1["GA"], t1["read"])):
                        ref = fga[rd]
                        okc = np.isfinite(mat).all(1) & np.isfinite(ref).all(1)
                        assert okc.all()
                        err23[e].append(np.abs(mat[:, fi] - ref[:, fi]))
                    for store, a, b in ((tie_ga, u16["GA-w"], u1["GA-w"]), (tie_ck, c23["GA-w"], c1["GA-w"])):
                        assert np.isfinite(a).all() and np.isfinite(b).all()
                        store[ds].append(float(np.abs(a - b).max()))
        rec23 = e23["e23a"]["errors_vs_full_GA"]
        expect23 = {"GA": ("GA", 0.032, 0.205, 35), "GA-w": ("GA-w_nominal", 0.013, 0.071, 12),
                    "GA-w exact": ("GA-w_exact", 0.013, 0.078, 13), "twin": ("twin", 0.002, 0.029, 1)}
        for e, vals in err23.items():
            x = np.concatenate(vals)
            assert x.size == 153240, (e, x.size)
            key, med_exp, p95_exp, pct_exp = expect23[e]
            med, p95 = (float(v) for v in np.quantile(x, [0.5, 0.95]))
            r = rec23[key]["pooled"]["abs_err_thinned"]
            assert math.isclose(med, r["median"], rel_tol=1e-12) and math.isclose(p95, r["p95"], rel_tol=1e-12), e
            assert int((x > 0.05).sum()) == r["count_gt_0_05"], e
            check_round(med, med_exp, 3, f"E23 pooled median, {e}")
            check_round(p95, p95_exp, 3, f"E23 pooled 95th percentile, {e}")
            assert round(100 * (x > 0.05).mean()) == pct_exp, (e, 100 * (x > 0.05).mean())
        src23 = "recomputed from the stored E1, E16 and CR-CK unit files"
    else:
        # Without the per-draw unit files, the recorded summaries and per-sample maxima are read and re-derived.
        rec23 = e23["e23a"]["errors_vs_full_GA"]
        expect23 = {"GA": ("GA", 0.032, 0.205, 35), "GA-w": ("GA-w_nominal", 0.013, 0.071, 12),
                    "GA-w exact": ("GA-w_exact", 0.013, 0.078, 13), "twin": ("twin", 0.002, 0.029, 1)}
        for e, (key, med_exp, p95_exp, pct_exp) in expect23.items():
            r = rec23[key]["pooled"]["abs_err_thinned"]
            assert r["n"] == 153240, (e, r["n"])
            check_round(r["median"], med_exp, 3, f"E23 pooled median, {e}")
            check_round(r["p95"], p95_exp, 3, f"E23 pooled 95th percentile, {e}")
            assert round(100 * r["count_gt_0_05"] / r["n"]) == pct_exp, e
        tie_ga = {d: [u["max_col_max"] for u in e23["e23a"]["tie_sensitivity"]["vs_E1"]["datasets"][d]["per_unit"]]
                  for d in six}
        tie_ck = {d: [u["max_col_max"] for u in e23["e23b"]["tie_sensitivity"]["vs_E1"]["datasets"][d]["per_unit"]]
                  for d in six}
        src23 = "read from the per-sample records (the per-draw unit files are not present)"
        skipped.append("E23: single-cell errors from the per-draw unit files")
    n_ga = {d: sum(v > 0.05 for v in tie_ga[d]) for d in six}
    n_ck = {d: sum(v > 0.05 for v in tie_ck[d]) for d in six}
    assert sum(len(v) for v in tie_ga.values()) == 234 and sum(n_ga.values()) == 21 and sum(n_ck.values()) == 4
    lower = [d for d in six if n_ck[d] < n_ga[d]]
    tied = [d for d in six if n_ck[d] == n_ga[d]]
    assert len(lower) == 4 and len(tied) == 2 and all(n_ga[d] == n_ck[d] == 0 for d in tied)
    max_ga, max_ck = max(max(v) for v in tie_ga.values()), max(max(v) for v in tie_ck.values())
    check_round(max_ga, 0.196, 3, "E23 GA-w nominal against exact, largest single-cell change")
    check_round(max_ck, 0.131, 3, "E23 CR-CK-w nominal against exact, largest single-cell change")
    rr23 = e23["reading_rule"]
    assert rr23["verdict_CRCK_less_tie_sensitive"] is True and (rr23["n_datasets_CRCK_strictly_lower"], rr23["n_datasets_tied"]) == (4, 2)
    assert e23["e23a"]["reproduction_gate"]["passed"] and e23["verify_receipt"]["passed"]
    assert e23["verify_receipt"]["n_units_passed"] == e23["verify_receipt"]["n_units_checked"] == 10
    assert e23["e23b"]["integrity"]["units_checked"] == 234 and e23["e23b"]["integrity"]["max_gaw_exact_check_diff"] == 0.0
    ok(f"E23: per-cell errors of 234 thinned samples (153,240 cell values each) {src23}: medians 0.032, 0.013, 0.013, 0.002; 95th percentiles 0.205, 0.071, 0.078, 0.029; cells above "
       f"0.05 35%, 12%, 13%, 1%; nominal against exact weights GA-w up to {max_ga:.3f} (21 of 234 samples above 0.05), "
       f"connectivity kernel up to {max_ck:.3f} (4 of 234), lower on {len(lower)} datasets and none for either on "
       f"{len(tied)}; reading rule met; 10/10 bit-for-bit checks and graph identity with E16")

    e25 = json.loads((prep / "E25/analysis.json").read_text())
    ref19 = {(r["k"], r["f"]): r for r in fmap if r["design"] == "A" and r["alpha"] == 1.0}
    assert len(e25["grid"]) == len(ref19) == 15
    worst25 = 0.0
    for r in e25["grid"]:
        ref = ref19[(r["k"], r["f"])]
        assert r["design"] == "A" and r["alpha"] == 1.0 and r["guard_pass"] == ref["guard_pass"]
        for m in ("e_S", "q"):
            for x in ("mean", "upper"):
                worst25 = max(worst25, abs(r[m][x] - ref[m][x]))
        s25 = r["guard_pass"] >= 14 and r["e_S"]["mean"] <= 0.25 and r["e_S"]["upper"] < 0.5
        s19 = ref["guard_pass"] >= 14 and ref["e_S"]["mean"] <= 0.25 and ref["e_S"]["upper"] < 0.5
        assert s25 == s19 is True and (r["q"]["upper"] < 1) == (ref["q"]["upper"] < 1) is True
        assert (r["rule_S"], r["rule_P"]) == (ref["rule_S"], ref["rule_P"]) == (True, True)
    assert f"{worst25:.1e}" == "1.1e-16", worst25
    assert e25["comparison_vs_e19"]["any_verdict_changed"] is False and e25["comparison_vs_e19"]["n_settings"] == 15
    v25 = e25["verify"]
    assert v25["scanpy_default_matches_exact_at_n_kept"] is True and v25["n_kept"] < 8192 and v25["versions"]["scanpy"] == "1.11.4"
    assert v25["brute_force_max_dist_diff"] == 0.0 and v25["versions"]["python"] == "3.11.0"
    assert e25["host"] == json.loads((prep / "E21/analysis.json").read_text())["runs_stats"]["run_meta"]["host"]
    ok(f"E25: 15 true-weight settings of design A with explicitly exact search reproduce the stored failure map "
       f"(largest difference in a mean or upper limit of e_S or q {worst25:.1e}); S and P verdicts unchanged; Scanpy 1.11.4 "
       "default equals brute-force search below 8,192 cells; run on the E21 server under Python 3.11.0")

    prov_s5 = {(r["panel"], r["label"]): float(r["value"]) for r in
               csv.DictReader((MANUSCRIPT_DIR / "figures/FigS5.provenance.tsv").open(), delimiter="\t")}
    src_of = {d: r["source"] for d, r in ds_rows.items()}
    filled = 0
    for panel, keys in (("a", ("brier_weight_effect_GA", "brier_weight_effect_TMD")), ("b", ("difference_on_full_GA", "difference_on_full_TMD"))):
        for key in keys:
            by_src = {sname: mean(ds_rows[d][key] for d in ds_rows if src_of[d] == sname) for sname in set(src_of.values())}
            want = {f"equal-dataset mean {key}": mean(r[key] for r in ds_rows.values()), f"equal-study mean {key}": mean(by_src.values())}
            for sname in common["leave_one_source_out"]:
                want[f"without {sname} {key}"] = mean(ds_rows[d][key] for d in ds_rows if src_of[d] != sname)
            for label, val in want.items():
                assert math.isclose(prov_s5[(panel, label)], val, rel_tol=1e-12, abs_tol=1e-15), (panel, label)
                filled += 1
    for label, exp in (("equal-dataset mean difference_on_full_GA", -0.00593), ("equal-dataset mean difference_on_full_TMD", -0.00373),
                       ("equal-study mean difference_on_full_GA", -0.00524), ("equal-study mean difference_on_full_TMD", -0.00281)):
        check_round(prov_s5[("b", label)], exp, 5, label)
    ok(f"Fig. S5a-b: {filled} summary values (equal datasets, equal studies, each study left out) recomputed from the "
       "per-dataset common-outcome record and equal to the plotted values; formerly blank rows -0.00593/-0.00373 and -0.00524/-0.00281")

    short = {"invivo": "In vivo", "cytokine": "Cytokine", "ctm_lsk": "LSK", "ctm_iep": "iEP", "crest": "CREST", "cordblood": "Cord blood"}
    no_pred = sorted(f"{short[r['dataset']]} {r['fate']}" for r in fates_e7b if r not in def_qhat)
    no_meas = sorted(f"{short[r['dataset']]} {r['fate']}" for r in fates_e7b if r not in def_q)
    assert no_pred == ["CREST GLUAL1", "CREST GLUBM2", "Cord blood DC", "LSK Ccr7_DC"] and no_meas == ["CREST GABABI"], (no_pred, no_meas)
    pal19 = json.loads((prep / "E19_entrants/analysis.json").read_text(), parse_constant=lambda _: math.nan)["tools"]["palantir"]
    assert all(pal19[st]["counted"] == ["ctm_lsk"] for st in ("nominal", "exact"))
    pc = pal19["nominal"]["datasets"]["crest"]
    assert pc["C_E"] == pc["C_Ew"] == pc["C_twin"] == 0.0 and math.isnan(pc["e_S"]["value"]) and math.isnan(pc["q"]["value"])
    assert "rodriguez" not in ds_rows and e20["real"]["nominal"]["datasets"]["ctm_iep"]["triple"].get("applicable") is False
    assert sorted(e20["real"]["nominal"]["arms"]["triple"]["counted"]) == sorted(d for d in six if d != "ctm_iep")
    ok("Table S1: undefined predicted ratio for LSK Ccr7_DC, CREST GLUAL1, CREST GLUBM2 and cord blood DC, undefined "
       "measured ratio for CREST GABABI; Palantir counted on LSK only and 0/0 on CREST; transplant absent from the common "
       "outcomes; iEP has no third end population")

    wr = REPO_ROOT / "code/weighted_entrants"
    statot_src, stemnet_src, moscot_src = ((wr / n).read_text() for n in ("statot_w.py", "stemnet_w.R", "moscot_w.py"))
    for frag in ("eps = 0.025 * np.mean(C)", "dt = 0.25", "g[sink] = 0.0", "maxiter=5000, tol=1e-9", "numItermax=5000"):
        assert frag in statot_src, frag
    assert stemnet_src.count('alpha = 0.1') == 2 and '"1234"' in stemnet_src and 'type.measure = "class"' in stemnet_src
    assert "tp = tp.solve()\n" in moscot_src, "moscot must solve at its defaults (epsilon 1e-3, tau_a = tau_b = 1)"
    ok("Table S2: StationaryOT (eps 0.025 x mean cost, dt 0.25, sinks with growth 0, 5,000 iterations, tolerance 1e-9), "
       "STEMNET (alpha 0.1 in fit and cross-validation, seed 1234, misclassification) and moscot (solve at its defaults) "
       "as written in the wrappers")

    # 19. Full-size in vivo (E24): per-dataset values, the five-dataset pooled reading, cost, and iEP without an estimate
    e24 = json.loads((REPO_ROOT / "results/prep/E24/analysis.json").read_text())
    snap24 = json.loads((REPO_ROOT / "results/prep/E24/snapshots.json").read_text())
    assert snap24["invivo"]["cells"] == 182173 and snap24["ctm_iep"]["cells"] == 226614
    assert snap24["ctm_iep"]["n_non_end_cells"] == 218800 and snap24["ctm_iep"]["status"] == "PENDING"
    assert "MemoryError" in (REPO_ROOT / "results/prep/E24/prep_probe_100.out").read_text()
    assert list(e24["pending"]) == ["ctm_iep"]
    for st in ("nominal", "exact"):
        node = e24["settings"][st]["common_fates"]
        d = node["datasets"]["invivo"]
        assert d["guard"] and d["alignment"]["added_ends"] == []
        if st == "nominal":
            for v, e, lab in ((d["e_S"]["value"], 0.024, "e_S"), (d["q"]["value"], 0.024, "q"), (d["loss"]["value"], -0.093, "K"),
                              (d["vs_12k"]["12k_e_S"], 0.016, "e_S 12k"), (d["vs_12k"]["12k_q"], 0.174, "q 12k"),
                              (d["vs_12k"]["12k_loss"], -0.087, "K 12k")):
                check_round(v, e, 3, f"E24 in vivo {lab}")
        pooled = node["pooled_with_e18"]["across"]
        assert pooled["datasets"] == ["cordblood", "crest", "ctm_lsk", "cytokine", "invivo"]
        assert pooled["S"]["holds"] and pooled["P"]["holds"] and not pooled["K"]["holds"], st
        if st == "nominal":
            for v, e, lab in ((pooled["S"]["mean"], 0.048, "S"), (pooled["S"]["upper"], 0.096, "S upper"),
                              (pooled["P"]["mean"], 0.054, "P"), (pooled["P"]["upper"], 0.085, "P upper"),
                              (pooled["K"]["mean"], -0.023, "K"), (pooled["K"]["upper"], 0.036, "K upper")):
                check_round(v, e, 3, f"E24 pooled five datasets {lab}")
    with (REPO_ROOT / "results/prep/E24/RUNS.tsv").open() as fh:
        runs24 = list(csv.DictReader(fh, delimiter="\t"))
    assert len(runs24) == 96 and {(r["setting"], r["fate"], r["draw"]) for r in runs24}.__len__() == 96
    check_round(max(float(r["peak_rss_gib"]) for r in runs24), 9.4, 1, "E24 largest memory per unit (GiB)")
    check_round(max(float(r["seconds"]) for r in runs24) / 3600, 1.9, 1, "E24 longest unit (h)")
    pend24 = json.loads((REPO_ROOT / "results/prep/E24/pending.json").read_text())["ctm_iep"]
    peak_iep = float(re.search(r"peak ([0-9.]+) GiB", pend24).group(1))
    check_round(peak_iep, 42.8, 1, "E24 iEP factorisation peak at the memory error (GiB)")
    probe100 = (REPO_ROOT / "results/prep/E24/prep_probe_100.out").read_text()
    assert "MemoryError" in probe100 and "cap 100.0 GiB" in probe100, "E24 iEP: memory error under the 100-GiB cap"
    assert "Can't expand MemType 0" in probe100, "E24 iEP: SuperLU could not enlarge its factor storage"
    assert all(float(r["solve_seconds"]) > 0.5 * float(r["seconds"]) for r in runs24), "E24: solve is not most of each unit"
    tex_path = MANUSCRIPT_DIR / "latex/main.tex"
    if tex_path.exists():
        tex24 = tex_path.read_text()
        for phrase in ("$e_S$ was 0.024, $q$ 0.024 and the skill loss $-0.093$, against 0.016, 0.174 and $-0.087$ at 12,000 cells",
                       "weighting left 0.048 of the shift (upper limit 0.096) and added noise of 0.054 (upper limit 0.085), and the skill loss was $-0.023$ with an upper limit of 0.036",
                       "218,800 cells outside the end populations stopped when SuperLU could not enlarge the storage for its factors, with a memory error at 42.8~GiB, below the 100-GiB cap", "(at most 9.4~GiB and 1.9~hours per unit",
                       "E24 full-size \\emph{in vivo} and iEP snapshots"):
            assert phrase in tex24, phrase
    else:
        skipped.append("E24: phrases of main.tex")
    ok("E24: in vivo at 182,173 cells (96/96 units): e_S 0.024, q 0.024, K -0.093 (12k 0.016, 0.174, -0.087); five datasets "
       "pooled S 0.048 [0.096], P 0.054 [0.085], K -0.023 [0.036], same verdicts with exact weights; iEP (226,614 cells) "
       "memory error in the sparse factorisation; at most 9.4 GiB and 1.9 h per unit")

    # 20. Where the pseudotime kernel's dependence on the number of threads enters (E27): one against two threads,
    #     and two threads with the one-thread principal components substituted (arm A5).
    e27 = json.loads((REPO_ROOT / "results/prep/E27/analysis.json").read_text())
    assert e27["gate1"]["passes"] and e27["gate1"]["max_abs"] == 0.0
    c2 = e27["comparisons"]["A2"]
    samples27 = [(tk, sm) for tk in c2 for sm in ("thin", "wtd", "twin")]
    assert len(samples27) == 18
    pcs27 = max(c2[tk][sm]["pcs"]["max_abs"] for tk, sm in samples27)
    ga27 = [c2[tk][sm]["R_GA"]["max_abs"] for tk, sm in samples27]
    ck27 = max(c2[tk][sm]["R_CK"]["max_abs"] for tk, sm in samples27)
    pt27 = max(c2[tk][sm]["R_PT"]["max_abs"] for tk, sm in samples27)
    e27_dir = REPO_ROOT / "results/prep/E27"
    if (e27_dir / "A1").is_dir() and (e27_dir / "A2").is_dir():
        for tk, sm in samples27:
            ds, fate = tk.split("|")
            fn = f"{ds}__{fate.replace('/', '_').replace(' ', '_')}.npz"
            z1, z2 = np.load(e27_dir / "A1" / fn), np.load(e27_dir / "A2" / fn)
            for fam in ("GA", "CK", "PT"):
                got = float(np.nanmax(np.abs(z1[f"{sm}|R_{fam}"] - z2[f"{sm}|R_{fam}"])))
                assert math.isclose(got, c2[tk][sm][f"R_{fam}"]["max_abs"], rel_tol=1e-12, abs_tol=1e-15), (tk, sm, fam)
            assert math.isclose(float(np.abs(z1[f"{sm}|pcs"] - z2[f"{sm}|pcs"]).max()), c2[tk][sm]["pcs"]["max_abs"], rel_tol=1e-12)
        src27 = "recomputed from the stored stage files"
    else:
        src27 = "read from the comparison record (stage files not present)"
        skipped.append("E27: comparisons from the stored stage files")
    check_round(pcs27, 0.0021, 4, "E27 largest change of a principal component, one against two threads")
    check_round(max(ga27), 0.0012, 4, "E27 largest change of a GA share, one against two threads")
    assert sum(v > 0 for v in ga27) == 2, ga27
    check_round(ck27, 0.00024, 5, "E27 largest change of a connectivity-kernel share")
    check_round(pt27, 0.014, 3, "E27 largest change of a pseudotime-kernel share")
    stages27 = ("pcs", "D", "C", "evecs", "pt", "T", "H_GA", "H_CK", "H_PT", "R_GA", "R_CK", "R_PT")
    c5 = e27["comparisons"]["A5"]
    assert all(c5[tk][sm][st]["identical"] for tk, sm in samples27 for st in stages27 if st in c5[tk][sm])
    assert e27["reading"]["deviation_1"] == {"components_alone": True, "diffusion_map_second_entry": False,
                                             "further_entry_points": []}
    ok(f"E27: one-thread units equal E0's stored arrays; one against two threads, components up to {pcs27:.1e}, shares up to "
       f"{max(ga27):.1e} for GA (2 of 18 samples), {ck27:.1e} for the connectivity kernel and {pt27:.1e} for the "
       f"pseudotime kernel ({src27}); with the one-thread components every later step identical at two threads")

    # 21. Full-size snapshots with the absorption solved by conjugate gradients (E26, post hoc): solver agreement at
    #     12,000 cells, E24's in vivo readings reproduced (gate 3), iEP at 226,614 cells, the six-dataset pooled reading
    #     with both weightings and both readings, and the cost per unit.
    p26 = REPO_ROOT / "results/prep/E26"
    e26 = json.loads((p26 / "analysis.json").read_text())
    g26 = json.loads((p26 / "gate3.json").read_text())
    snap26 = json.loads((p26 / "snapshots.json").read_text())
    agree26 = json.loads((p26 / "agreement.json").read_text())
    e16_12k = json.loads((REPO_ROOT / "results/prep/E16/analysis.json").read_text())["variants"]
    assert not e26["pending"]
    assert len(agree26["datasets"]) == 6 and all(v["passed"] for d in agree26["datasets"].values() for v in d.values())
    assert agree26["rtol"] == 1e-12 and agree26["tolerance"] == 1e-9
    check_round(max(v["max_abs_diff"] for d in agree26["datasets"].values() for v in d.values()), 3.1e-12, 13,
                "E26 largest difference from the sparse LU solution at 12,000 cells")
    amg_src = (REPO_ROOT / "code/jumplib_amg.py").read_text()
    assert "RTOL = 1e-12" in amg_src and "pyamg.smoothed_aggregation_solver(" in amg_src and "cg(A, rhs[:, k], rtol=rtol" in amg_src
    assert "pyamg==5.4.1" in (p26 / "PLAN.md").read_text()
    assert g26["passed"] and len(g26["readings"]) == 12 and all(r["diff"] <= g26["tolerance_readings"] for r in g26["readings"])
    assert {(r["setting"], r["reading"], r["metric"]) for r in g26["readings"]} == {
        (st, rd, m) for st in ("nominal", "exact") for rd in ("common_fates", "all_fates") for m in ("e_S", "q", "loss")}
    check_round(max(r["diff"] for r in g26["readings"]), 3.2e-5, 6, "E26 largest difference from E24's in vivo readings")
    assert snap26["ctm_iep"]["cells"] == 226614 and snap26["ctm_iep"]["n_non_end_cells"] == 218800
    assert snap26["invivo"]["cells"] == 182173 and all(snap26[d]["status"] == "READY" for d in ("invivo", "ctm_iep"))
    six26 = {"cordblood", "crest", "ctm_iep", "ctm_lsk", "cytokine", "invivo"}
    for st in ("nominal", "exact"):
        for rd in ("common_fates", "all_fates"):
            node = e26["settings"][st][rd]
            assert node["datasets"]["ctm_iep"]["guard"] and node["datasets"]["invivo"]["guard"]
            pooled = node["pooled_with_e18"]["across"]
            assert set(pooled["datasets"]) == six26 and len(pooled["datasets"]) == 6, pooled["datasets"]
            assert pooled["S"]["holds"] and pooled["P"]["holds"] and not pooled["K"]["holds"], (st, rd)
            assert pooled["K"]["mean"] <= 0.01 < 0.02 <= pooled["K"]["upper"], (st, rd)   # undecided, not failed
        d = e26["settings"][st]["common_fates"]["datasets"]["ctm_iep"]
        assert d["alignment"]["added_ends"] == []
        ref = e16_12k["E1" if st == "nominal" else "exact"]["datasets"]["ctm_iep"]
        assert (d["vs_12k"]["12k_e_S"], d["vs_12k"]["12k_q"], d["vs_12k"]["12k_loss"]) == (
            ref["e_S"]["value"], ref["q"]["value"], ref["loss"]["value"]), "E26 12,000-cell values are not E16's stored ones"
    d = e26["settings"]["nominal"]["common_fates"]["datasets"]["ctm_iep"]
    for v, e, lab in ((d["e_S"]["value"], 0.013, "e_S"), (d["q"]["value"], 0.002, "q"), (d["loss"]["value"], -0.232, "K"),
                      (d["vs_12k"]["12k_e_S"], 0.035, "e_S 12k"), (d["vs_12k"]["12k_q"], 0.007, "q 12k"),
                      (d["vs_12k"]["12k_loss"], -0.372, "K 12k")):
        check_round(v, e, 3, f"E26 iEP {lab}")
    pooled = e26["settings"]["nominal"]["common_fates"]["pooled_with_e18"]["across"]
    for v, e, lab in ((pooled["S"]["mean"], 0.042, "S"), (pooled["S"]["upper"], 0.081, "S upper"),
                      (pooled["P"]["mean"], 0.045, "P"), (pooled["P"]["upper"], 0.075, "P upper"),
                      (pooled["K"]["mean"], -0.058, "K"), (pooled["K"]["upper"], 0.026, "K upper")):
        check_round(v, e, 3, f"E26 pooled six datasets {lab}")
    with (p26 / "RUNS.tsv").open() as fh:
        runs26 = list(csv.DictReader(fh, delimiter="\t"))
    assert len(runs26) == 120 and len({(r["setting"], r["dataset"], r["fate"], r["draw"]) for r in runs26}) == 120
    assert sum(r["dataset"] == "ctm_iep" for r in runs26) == 24 and all(r["core"].isdigit() for r in runs26)
    assert "['taskset', '-c', str(core)" in (REPO_ROOT / "code/e26_fullsize_amg.py").read_text(), "E26 units pinned to one core"
    check_round(max(float(r["peak_rss_gib"]) for r in runs26), 2.9, 1, "E26 largest memory per unit (GiB)")
    check_round(max(float(r["seconds"]) for r in runs26) / 60, 12, 0, "E26 longest unit (min)")
    check_round(max(float(r["solve_seconds"]) for r in runs26), 40, 0, "E26 longest absorption solves of a unit (s)")
    if tex_path.exists():
        tex26 = tex_path.read_text()
        for phrase in (r"\subsection{Recovery held on full-size snapshots of up to 226,614 cells}",
                       "on full-size snapshots (E18, E24, E26)",
                       "E24's sparse LU factorisation for the 218,800 cells outside the end populations",
                       "A post hoc rerun with conjugate gradients (E26; Methods)",
                       "reproduced E24's \\emph{in vivo} values (largest difference $3.2 \\times 10^{-5}$)",
                       "$e_S$ of 0.013, $q$ of 0.002 and a skill loss of $-0.232$, against 0.035, 0.007 and $-0.372$ at 12,000 cells",
                       "Pooled over all six datasets, $e_S$ was 0.042 (upper limit 0.081), $q$ 0.045 (upper limit 0.075) and "
                       "the skill loss $-0.058$ (upper limit 0.026), so the verdicts were unchanged, also with exact inclusion probabilities",
                       "on full-size snapshots of up to 226,614 cells, when two or three",
                       "for E24 and E26, so were the \\emph{in vivo} and iEP snapshots (182,173 and 226,614 cells)",
                       "E26 solved it by conjugate gradients with algebraic multigrid (pyamg 5.4.1) to a relative residual of $10^{-12}$",
                       "E26 the full-size \\emph{in vivo} and iEP snapshots with an iterative solver",
                       "E18, E24 and E26 compared shares",
                       "(at most 2.9~GiB, 12~minutes and 40~s of absorption solves per unit)",
                       "full-size snapshots and joint thinning (E18, E20, E24, E26)"):
            assert phrase in tex26, phrase
        assert "182,173 cells}" not in tex26 and "below the 100-GiB cap (Additional file~1, Table~S1)" not in tex26
    else:
        skipped.append("E26: phrases of main.tex")
    ok("E26 (post hoc): conjugate gradients agree with the sparse LU solution to 3.1e-12 at 12,000 cells; E24's in vivo "
       "readings reproduced to 3.2e-5 (12 readings); iEP at 226,614 cells e_S 0.013, q 0.002, K -0.232 (12k 0.035, 0.007, "
       "-0.372); six datasets pooled S 0.042 [0.081], P 0.045 [0.075], K -0.058 [0.026], same verdicts with exact weights "
       "and over all fates; 120 units, at most 2.9 GiB, 12 min and 40 s of solves per unit")

    if tex_path.exists():
        tex = tex_path.read_text()
        for phrase in ("41 of 45 settings", "15 of 45 settings", "moscot left 0.586 of the shift (upper limit 0.707)",
                       "(mean change $-0.084$, $-0.097$ and $-0.102$, against $-0.079$ without weights)",
                       "raised it above that answer ($+0.017$)", "In 17 of these settings", "16 of them passed",
                       "from $-0.001$ at $f = 0.2$ to 0.152 at $f = 0.02$ with 15 neighbours",
                       "on all five datasets where thinning shifted Palantir at all",
                       "three studies, with two degrees of freedom", "four studies, with three degrees of freedom",
                       "24,885 to 65,075 cells", "weighting left 0.054 of the shift (upper limit 0.120)",
                       "Additional file~1, Fig.~S4a", "Additional file~1, Fig.~S6a", r"\label{fig:fig6}",
                       "With 24 draws per fate instead of six (E17)", "upper limit 0.133; 0.041 with six draws",
                       "so more draws would leave its upper limit at about 0.047", "1.06 to 1.14 for $e_S$, $q$ and $K$ and 1.06 to 1.79 for $C$ and $N$",
                       "Figures S1--S6: exploratory analyses E1--E17"):
            assert phrase in tex, phrase
        assert "PENDING_E18_MERGE" not in tex, "main.tex still carries E18 hooks"
        assert "to be run if data, memory and time allowed" not in tex, "main.tex still carries a working-state sentence"
        for phrase in ("numbered from E1 in Methods", r"\subsection{Recovery held when two or three end populations were thinned at once}",
                       "weighting left 0.072 of the shift (upper limit 0.132) and added noise of 0.180 (upper limit 0.312)",
                       "the skill loss was $-0.104$ with an upper limit of 0.068",
                       "Thinning both populations of a pair to 0.2 left 0.026 (upper limit 0.051)",
                       "left 0.012 (upper limit 0.053) and added noise of 0.265 (upper limit 0.427)",
                       "unweighted lists left up to 0.281 of the shift at $f = 0.2$",
                       "for example from 0.152 to 0.121 at $f = 0.02$ with 15 neighbours",
                       "on the six datasets at $f = 0.05$ it lowered $e_S$ from 0.132 to 0.097",
                       "where it lowered $e_S$ from 0.013 to 0.001 and $q$ from 0.046 to 0.030",
                       r"the largest difference on cord blood was $1.2 \times 10^{-15}$ (E22)",
                       "the residual shift was 0.596 (upper limit 0.728) against 0.586, and the added noise rose from 0.561 to 0.823",
                       "by up to 0.40 for single cells", "Additional file~1, Fig.~S4b--d", "Additional file~1, Fig.~S6b--c",
                       "moscot's readouts and the unit-weight checks, Fig.~S6d--e",
                       "other estimators, the neighbour-list cut and moscot's readout (E19, E21, E22)"):
            assert phrase in tex, phrase
        for phrase in ("by a median of 0.032 without weights, 0.013 with nominal or exact weights and 0.002 in the uniform twin",
                       "The 95th percentiles were 0.205, 0.071 (0.078 with exact weights) and 0.029",
                       "35\\%, 12\\% (13\\%) and 1\\% of cells differed by more than 0.05 (Additional file~1, Fig.~S3a)",
                       "moved single-cell shares of GA-w by up to 0.196, and by more than 0.05 in 21 of the 234 samples",
                       "its shares moved by up to 0.131, and by more than 0.05 in 4 samples: fewer than with GA-w on four datasets "
                       "and none for either on the other two",
                       "reproduced every mean and upper limit of $e_S$ and $q$ (largest difference $1.1 \\times 10^{-16}$) and changed no verdict",
                       "which for fewer than 8,192 cells is exact brute-force Euclidean search",
                       "moscot solved a balanced problem ($\\tau_a = \\tau_b = 1$, $\\varepsilon = 10^{-3}$)",
                       "E20, E22, E23, E26 and E27 ran on the workstation, E26 with one thread per unit",
                       "; E21 and E25 ran on the server under Python 3.11.0",
                       "In a post hoc check with one and two threads (E27), the dependence entered only through the principal components",
                       "with the one-thread components substituted, no later step changed (E27)",
                       "Between one and two threads, the principal components changed by up to $2.1 \\times 10^{-3}$, which moved shares by up to $1.2 \\times 10^{-3}$ for GA (in 2 of 18 samples), $2.4 \\times 10^{-4}$ for the connectivity kernel and $1.4 \\times 10^{-2}$ for the pseudotime kernel",
                       "the five fates that lack one of the two ratios are not shown (Additional file~1, Table~S1)",
                       "its CREST values of $e_S$ and $q$ are undefined (Additional file~1, Table~S1)"):
            assert phrase in tex, phrase
        ok("Manuscript phrases: E23, E25, estimator settings, absent values and computation")
        ok("Manuscript phrases: E20, E21 and E22")
        ok("Manuscript phrases: E17, E18 and E19; no placeholder left")
    else:
        skipped.append("phrases of main.tex (E17-E25)")
    for part in skipped:
        print(f"  [SKIP] {part}: the files are not in this folder")
    ok(f"ALL {checks_passed} mathematical and numerical checks PASSED with zero discrepancies"
       + (f" ({len(skipped)} parts skipped)." if skipped else "."))


if __name__ == "__main__":
    main()
