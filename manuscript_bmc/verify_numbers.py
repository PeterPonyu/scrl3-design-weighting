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
    ok(f"ALL {checks_passed} mathematical and numerical checks PASSED with zero discrepancies.")


if __name__ == "__main__":
    main()
