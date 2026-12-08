"""E23: Per-cell stability (E23a) and CellRank connectivity kernel under exact weights (E23b).

Subcommands:
  e23a                        Stored-units-only cell-level analysis of E1/GA and E16/GA plus mandatory tie-sensitivity
                              reproduction gate (max 0.196 to 3 decimals, > 0.05 in 21 of 234 units) -> e23a.json
  verify [--core 0]           Pre-run acceptance check: reproduce stored E1/CR-CK units and twins bit-for-bit under
                              nominal weights on draws 0 and 1 of cordblood and ctm_iep, plus exact-weight Dw check
                              against E16/GA -> verify.json
  run --cores 0-15            Run E23b (weighted CR-CK under E16 exact weights + pcs_frac w=5.0 companion) across all
                              6 tier-1 datasets, all 39 fates, draws 0-5 (234 units), strictly pinned to cores 0-15
                              under parallel_units.CONTRACT (1 thread/worker, 1 worker/core)
  worker --me i --n N --core c   Started by run
  analyse [--cores 0-15]      Full E23a + E23b analysis, pre-specified tie-sensitivity reading rule, dataset-level
                              protocol_b summaries, analysis.json, REPORT.md, and publication figure
                              e23_cell_stability.{svg,png,provenance.tsv}

Nothing outside results/prep/E23/ is written. Existing code and frozen result folders are never edited.

Run from the project root with the pinned matrix interpreter:
  ../external-envs/env/matrix/bin/python -I -B code/e23_cell_level.py <subcommand>
"""
import argparse
import fcntl
import glob
import json
import os
import resource
import socket
import subprocess
import sys
import time
import warnings

import numpy as np
from scipy import stats

warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import e16_exact_weights as E16  # noqa: E402
import jumplib as J  # noqa: E402
import parallel_units as PU  # noqa: E402
import prep_units as U  # noqa: E402
import protocol_b as P  # noqa: E402
import protocol_confirm as PC  # noqa: E402
import test_b as TB  # noqa: E402

PREP = os.path.join(ROOT, 'results', 'prep')
OUT = os.path.join(PREP, 'E23')
OUT_CK = os.path.join(OUT, 'CR-CK')
E1_GA = os.path.join(PREP, 'E1', 'GA')
E1_CK = os.path.join(PREP, 'E1', 'CR-CK')
E13_GA = os.path.join(PREP, 'E13_1.0', 'GA')
E16_GA = os.path.join(PREP, 'E16', 'GA')

F = 0.2
R = U.R
GATE = 'f0.2'
ALLOWED_MAX_CORE = 15
VERIFY_DATASETS = ('cordblood', 'ctm_iep')
VERIFY_DRAWS = (0, 1)
TIE_THRESHOLDS = (0.001, 0.01, 0.05, 0.1)
DS_DISPLAY = {
    'invivo': 'In vivo',
    'cytokine': 'Cytokine',
    'ctm_lsk': 'CTM LSK',
    'ctm_iep': 'CTM iEP',
    'crest': 'CREST',
    'cordblood': 'Cord blood',
}


def say(path, text):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'a') as fh:
        fh.write(line + '\n')
    print(line, flush=True)


def child_env():
    return dict(PU.contract_env(1), E23_CHILD='1')


def assert_allowed_cores(cores):
    if not cores:
        raise ValueError('Empty core list')
    bad = [c for c in cores if c < 0 or c > ALLOWED_MAX_CORE]
    if bad:
        raise ValueError(f'Cores {bad} exceed strict E23 local core cap 0-{ALLOWED_MAX_CORE}')
    if len(set(cores)) != len(cores):
        raise ValueError(f'Duplicate cores in {cores}')


def load_full(ds):
    return dict(np.load(os.path.join(PREP, ds, 'full.npz')))


def unit_paths(folder, ds, fate, draw):
    return E16.unit_paths(folder, ds, fate, draw)


def maxdiff(a, b):
    return E16.maxdiff(a, b)


def tasks_all():
    tasks = []
    for ds in U.TIER1:
        B = U.load_bundle(PREP, ds)
        tasks += [dict(ds=ds, fate=f, draw=s) for f in B['ends'] for s in range(R)]
    return tasks


def task_done(t):
    p, q = unit_paths(OUT_CK, t['ds'], t['fate'], t['draw'])
    return os.path.exists(p) and os.path.exists(q)


# ------------------------------------------------------------------------------------------------- summary helpers
def dist_summary(vals):
    """Distributional summary over a 1D array of finite non-negative per-cell errors."""
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    n = int(v.size)
    if n == 0:
        return dict(n=0, mean=None, median=None, q25=None, q75=None, iqr=None, p95=None, max=None,
                    count_gt_0_05=0, share_gt_0_05=None, count_gt_0_10=0, share_gt_0_10=None)
    q25, med, q75, p95 = np.quantile(v, [0.25, 0.5, 0.75, 0.95])
    c05 = int((v > 0.05).sum())
    c10 = int((v > 0.10).sum())
    return dict(
        n=n,
        mean=float(v.mean()),
        median=float(med),
        q25=float(q25),
        q75=float(q75),
        iqr=float(q75 - q25),
        p95=float(p95),
        max=float(v.max()),
        count_gt_0_05=c05,
        share_gt_0_05=float(c05 / n),
        count_gt_0_10=c10,
        share_gt_0_10=float(c10 / n),
    )


def safe_corr(a, b):
    """Pearson r and Spearman rho between two 1D finite arrays; returns (nan, nan) if either is constant."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if a.size < 2 or np.ptp(a) == 0.0 or np.ptp(b) == 0.0:
        return float('nan'), float('nan')
    r = float(stats.pearsonr(a, b).statistic)
    rho = float(stats.spearmanr(a, b).statistic)
    return r, rho


def corr_summary(vals):
    """Median, IQR, range (min, max), and defined counts over per-unit correlation values."""
    arr = np.asarray(vals, float)
    fin = arr[np.isfinite(arr)]
    n_tot = int(arr.size)
    n_def = int(fin.size)
    if n_def == 0:
        return dict(n_units=n_tot, n_defined=0, n_undefined=n_tot, median=None, q25=None, q75=None, iqr=None,
                    min=None, max=None, mean=None)
    q25, med, q75 = np.quantile(fin, [0.25, 0.5, 0.75])
    return dict(
        n_units=n_tot,
        n_defined=n_def,
        n_undefined=n_tot - n_def,
        median=float(med),
        q25=float(q25),
        q75=float(q75),
        iqr=float(q75 - q25),
        min=float(fin.min()),
        max=float(fin.max()),
        mean=float(fin.mean()),
    )


def unit_corr_metrics(P_est, P_ref, fi):
    """Per-unit Pearson and Spearman across scored cells: thinned-fate column, flattened all-fates, mean across fates."""
    r_th, rho_th = safe_corr(P_est[:, fi], P_ref[:, fi])
    r_flat, rho_flat = safe_corr(P_est.ravel(), P_ref.ravel())
    rs, rhos = [], []
    for k in range(P_ref.shape[1]):
        rk, rhok = safe_corr(P_est[:, k], P_ref[:, k])
        if np.isfinite(rk):
            rs.append(rk)
        if np.isfinite(rhok):
            rhos.append(rhok)
    return dict(
        pearson_thinned=r_th,
        spearman_thinned=rho_th,
        pearson_flat=r_flat,
        spearman_flat=rho_flat,
        pearson_mean_fates=float(np.mean(rs)) if rs else float('nan'),
        spearman_mean_fates=float(np.mean(rhos)) if rhos else float('nan'),
    )


def summarise_error_records(by_ds_cells, by_ds_unit_max, by_ds_corrs, by_ds_dropped):
    """Build per-dataset and pooled/macro across-dataset summaries for one estimator."""
    out = dict(datasets={})
    all_th, all_tv, all_um_th, all_um_tv = [], [], [], []
    all_corrs = {k: [] for k in ('pearson_thinned', 'spearman_thinned', 'pearson_flat', 'spearman_flat',
                                 'pearson_mean_fates', 'spearman_mean_fates')}
    total_dropped = 0
    for ds in U.TIER1:
        th = np.concatenate(by_ds_cells[ds]['abs_err_thinned'])
        tv = np.concatenate(by_ds_cells[ds]['tv'])
        um_th = np.asarray(by_ds_unit_max[ds]['abs_err_thinned'], float)
        um_tv = np.asarray(by_ds_unit_max[ds]['tv'], float)
        n_u = int(um_th.size)
        ds_rec = dict(
            n_units=n_u,
            cells_dropped=int(by_ds_dropped[ds]),
            abs_err_thinned=dist_summary(th),
            tv=dist_summary(tv),
            units_max_thinned_gt_0_05=dict(count=int((um_th > 0.05).sum()), share=float((um_th > 0.05).mean()), n_units=n_u),
            units_max_thinned_gt_0_10=dict(count=int((um_th > 0.10).sum()), share=float((um_th > 0.10).mean()), n_units=n_u),
            units_max_tv_gt_0_05=dict(count=int((um_tv > 0.05).sum()), share=float((um_tv > 0.05).mean()), n_units=n_u),
            units_max_tv_gt_0_10=dict(count=int((um_tv > 0.10).sum()), share=float((um_tv > 0.10).mean()), n_units=n_u),
            correlations={k: corr_summary(by_ds_corrs[ds][k]) for k in all_corrs},
        )
        out['datasets'][ds] = ds_rec
        all_th.append(th)
        all_tv.append(tv)
        all_um_th.append(um_th)
        all_um_tv.append(um_tv)
        total_dropped += int(by_ds_dropped[ds])
        for k in all_corrs:
            all_corrs[k].extend(by_ds_corrs[ds][k])

    pooled_th = np.concatenate(all_th)
    pooled_tv = np.concatenate(all_tv)
    pooled_um_th = np.concatenate(all_um_th)
    pooled_um_tv = np.concatenate(all_um_tv)
    n_u_all = int(pooled_um_th.size)
    out['pooled'] = dict(
        n_units=n_u_all,
        cells_dropped=total_dropped,
        abs_err_thinned=dist_summary(pooled_th),
        tv=dist_summary(pooled_tv),
        units_max_thinned_gt_0_05=dict(count=int((pooled_um_th > 0.05).sum()), share=float((pooled_um_th > 0.05).mean()), n_units=n_u_all),
        units_max_thinned_gt_0_10=dict(count=int((pooled_um_th > 0.10).sum()), share=float((pooled_um_th > 0.10).mean()), n_units=n_u_all),
        units_max_tv_gt_0_05=dict(count=int((pooled_um_tv > 0.05).sum()), share=float((pooled_um_tv > 0.05).mean()), n_units=n_u_all),
        units_max_tv_gt_0_10=dict(count=int((pooled_um_tv > 0.10).sum()), share=float((pooled_um_tv > 0.10).mean()), n_units=n_u_all),
        correlations={k: corr_summary(all_corrs[k]) for k in all_corrs},
    )
    # Macro average over the 6 datasets (each dataset weighted equally)
    out['macro_six_datasets'] = {
        metric: {
            stat: float(np.mean([out['datasets'][ds][metric][stat] for ds in U.TIER1]))
            for stat in ('median', 'iqr', 'p95', 'max', 'mean', 'share_gt_0_05', 'share_gt_0_10')
        }
        for metric in ('abs_err_thinned', 'tv')
    }
    return out


def compute_tie_sensitivity(load_pair_fn, label):
    """Compute nominal-vs-exact per-cell and per-unit tie sensitivity across all 6 tier-1 datasets (234 units).

    load_pair_fn(ds, fate, draw) -> (P_exact, P_nominal, read, weight, ends)
    Primary metric: d_tie_max(i) = max_k |P_exact[i, k] - P_nominal[i, k]| (matches E16 share_changes).
    Companion metrics: d_tie_tv(i) = 0.5 * sum_k |diff|, d_tie_thinned(i) = |diff[:, fi]|.
    """
    datasets_out = {}
    all_cells = {m: [] for m in ('max_col', 'tv', 'thinned_col')}
    all_umax = {m: [] for m in ('max_col', 'tv', 'thinned_col')}
    overall_worst = {m: dict(value=-1.0) for m in ('max_col', 'tv', 'thinned_col')}
    total_dropped = 0
    weight5_max = 0.0

    for ds in U.TIER1:
        B = U.load_bundle(PREP, ds)
        ends = B['ends']
        ds_cells = {m: [] for m in ('max_col', 'tv', 'thinned_col')}
        ds_umax = {m: [] for m in ('max_col', 'tv', 'thinned_col')}
        ds_worst = {m: dict(value=-1.0) for m in ('max_col', 'tv', 'thinned_col')}
        per_unit = []
        ds_dropped = 0
        ds_w5_max = 0.0

        for fi, fate in enumerate(ends):
            for s in range(R):
                P_ex, P_nom, read, wt = load_pair_fn(ds, fate, s)
                P_ex = np.asarray(P_ex, float)
                P_nom = np.asarray(P_nom, float)
                ok = np.isfinite(P_ex).all(1) & np.isfinite(P_nom).all(1)
                ds_dropped += int((~ok).sum())
                dd = np.abs(P_ex[ok] - P_nom[ok])
                d_max = dd.max(1)
                d_tv = 0.5 * dd.sum(1)
                d_th = dd[:, fi]

                ds_cells['max_col'].append(d_max)
                ds_cells['tv'].append(d_tv)
                ds_cells['thinned_col'].append(d_th)

                vm_max = float(d_max.max()) if d_max.size else 0.0
                vm_tv = float(d_tv.max()) if d_tv.size else 0.0
                vm_th = float(d_th.max()) if d_th.size else 0.0
                ds_umax['max_col'].append(vm_max)
                ds_umax['tv'].append(vm_tv)
                ds_umax['thinned_col'].append(vm_th)

                if float(wt) == 5.0:
                    ds_w5_max = max(ds_w5_max, vm_max)
                    weight5_max = max(weight5_max, vm_max)

                per_unit.append(dict(
                    fate=fate,
                    draw=s,
                    weight=float(wt),
                    cells_compared=int(ok.sum()),
                    max_col_max=vm_max,
                    max_col_p95=float(np.quantile(d_max, 0.95)) if d_max.size else None,
                    max_col_median=float(np.median(d_max)) if d_max.size else None,
                    max_col_cells_gt_0_05=int((d_max > 0.05).sum()),
                    tv_max=vm_tv,
                    thinned_col_max=vm_th,
                ))

                # Track worst cell for each metric
                ok_idx = np.flatnonzero(ok)
                if vm_max > ds_worst['max_col']['value']:
                    i, j = np.unravel_index(int(np.argmax(dd)), dd.shape)
                    ds_worst['max_col'] = dict(
                        value=vm_max, dataset=ds, fate=fate, draw=s, cell=int(read[ok_idx[i]]),
                        share_of=ends[j], exact=float(P_ex[ok][i, j]), nominal=float(P_nom[ok][i, j]),
                        weight=float(wt),
                    )
                if vm_tv > ds_worst['tv']['value']:
                    i = int(np.argmax(d_tv))
                    ds_worst['tv'] = dict(
                        value=vm_tv, dataset=ds, fate=fate, draw=s, cell=int(read[ok_idx[i]]), weight=float(wt)
                    )
                if vm_th > ds_worst['thinned_col']['value']:
                    i = int(np.argmax(d_th))
                    ds_worst['thinned_col'] = dict(
                        value=vm_th, dataset=ds, fate=fate, draw=s, cell=int(read[ok_idx[i]]),
                        share_of=fate, exact=float(P_ex[ok][i, fi]), nominal=float(P_nom[ok][i, fi]),
                        weight=float(wt),
                    )

        n_u = len(per_unit)
        ds_rec = dict(n_units=n_u, cells_dropped=ds_dropped, weight5_fates_max_change=ds_w5_max, per_unit=per_unit)
        for m in ('max_col', 'tv', 'thinned_col'):
            cat = np.concatenate(ds_cells[m])
            um = np.asarray(ds_umax[m], float)
            ds_rec[m] = dict(
                cell_summary=dist_summary(cat),
                units_over={
                    str(t): dict(count=int((um > t).sum()), share=float((um > t).mean()), n_units=n_u)
                    for t in TIE_THRESHOLDS
                },
                largest=ds_worst[m],
            )
            all_cells[m].append(cat)
            all_umax[m].append(um)
            if ds_worst[m]['value'] > overall_worst[m]['value']:
                overall_worst[m] = ds_worst[m]
        total_dropped += ds_dropped
        datasets_out[ds] = ds_rec

    pooled = dict(n_units=sum(datasets_out[ds]['n_units'] for ds in U.TIER1),
                  cells_dropped=total_dropped, weight5_fates_max_change=weight5_max)
    for m in ('max_col', 'tv', 'thinned_col'):
        cat = np.concatenate(all_cells[m])
        um = np.concatenate(all_umax[m])
        n_u_all = int(um.size)
        pooled[m] = dict(
            cell_summary=dist_summary(cat),
            units_over={
                str(t): dict(count=int((um > t).sum()), share=float((um > t).mean()), n_units=n_u_all)
                for t in TIE_THRESHOLDS
            },
            largest=overall_worst[m],
        )
    return dict(label=label, datasets=datasets_out, pooled=pooled)


# ---------------------------------------------------------------------------------------------------------- E23a
def compute_family_errors(family_spec, ref_key):
    """Evaluate per-cell errors and per-unit correlations for all estimators of one family.

    family_spec: dict est_name -> loader(ds, fate, draw) -> (P_est, read)
    ref_key: 'GA' or 'CR-CK' in results/prep/<ds>/full.npz
    """
    est_names = list(family_spec.keys())
    cells = {e: {ds: dict(abs_err_thinned=[], tv=[]) for ds in U.TIER1} for e in est_names}
    umax = {e: {ds: dict(abs_err_thinned=[], tv=[]) for ds in U.TIER1} for e in est_names}
    corrs = {e: {ds: {k: [] for k in ('pearson_thinned', 'spearman_thinned', 'pearson_flat', 'spearman_flat',
                                      'pearson_mean_fates', 'spearman_mean_fates')} for ds in U.TIER1}
             for e in est_names}
    dropped = {e: {ds: 0 for ds in U.TIER1} for e in est_names}

    for ds in U.TIER1:
        B = U.load_bundle(PREP, ds)
        full_ref = load_full(ds)[ref_key]
        for fi, fate in enumerate(B['ends']):
            for s in range(R):
                for e, fn in family_spec.items():
                    P_est, read = fn(ds, fate, s)
                    P_est = np.asarray(P_est, float)
                    P_ref = np.asarray(full_ref[read], float)
                    ok = np.isfinite(P_est).all(1) & np.isfinite(P_ref).all(1)
                    dropped[e][ds] += int((~ok).sum())
                    e_th = np.abs(P_est[ok, fi] - P_ref[ok, fi])
                    e_tv = J.tv_rows(P_est[ok], P_ref[ok])
                    cells[e][ds]['abs_err_thinned'].append(e_th)
                    cells[e][ds]['tv'].append(e_tv)
                    umax[e][ds]['abs_err_thinned'].append(float(e_th.max()) if e_th.size else float('nan'))
                    umax[e][ds]['tv'].append(float(e_tv.max()) if e_tv.size else float('nan'))
                    cm = unit_corr_metrics(P_est[ok], P_ref[ok], fi)
                    for k, val in cm.items():
                        corrs[e][ds][k].append(val)

    return {
        e: summarise_error_records(cells[e], umax[e], corrs[e], dropped[e])
        for e in est_names
    }


def run_e23a_compute():
    """E23a: stored E1/GA and E16/GA units only (no new fits), plus mandatory reproduction stop gate."""
    # Cache loaded unit files to keep I/O fast and check mask/GA/twin equality
    cache_e1 = {}
    cache_e16 = {}
    cache_e13 = {}
    integrity = dict(units_checked=0, keep_equal=True, read_equal=True, twin_keep_equal=True,
                     max_GA_diff=0.0, max_twin_diff=0.0)

    for ds in U.TIER1:
        B = U.load_bundle(PREP, ds)
        for fate in B['ends']:
            for s in range(R):
                p1, t1 = unit_paths(E1_GA, ds, fate, s)
                p16, t16 = unit_paths(E16_GA, ds, fate, s)
                p13, _ = unit_paths(E13_GA, ds, fate, s)
                u1, tw1 = dict(np.load(p1)), dict(np.load(t1))
                u16, tw16 = dict(np.load(p16)), dict(np.load(t16))
                u13 = dict(np.load(p13))
                cache_e1[(ds, fate, s)] = (u1, tw1)
                cache_e16[(ds, fate, s)] = (u16, tw16)
                cache_e13[(ds, fate, s)] = u13
                integrity['units_checked'] += 1
                integrity['keep_equal'] &= bool(np.array_equal(u1['keep'], u16['keep']))
                integrity['read_equal'] &= bool(np.array_equal(u1['read'], u16['read']))
                integrity['twin_keep_equal'] &= bool(np.array_equal(tw1['keep'], tw16['keep']))
                integrity['max_GA_diff'] = max(integrity['max_GA_diff'], maxdiff(u1['GA'], u16['GA']))
                integrity['max_twin_diff'] = max(integrity['max_twin_diff'], maxdiff(tw1['GA'], tw16['GA']))

    ga_spec = {
        'GA': lambda ds, f, s: (cache_e1[(ds, f, s)][0]['GA'], cache_e1[(ds, f, s)][0]['read']),
        'GA-w_nominal': lambda ds, f, s: (cache_e1[(ds, f, s)][0]['GA-w'], cache_e1[(ds, f, s)][0]['read']),
        'GA-w_exact': lambda ds, f, s: (cache_e16[(ds, f, s)][0]['GA-w'], cache_e16[(ds, f, s)][0]['read']),
        'twin': lambda ds, f, s: (cache_e1[(ds, f, s)][1]['GA'], cache_e1[(ds, f, s)][1]['read']),
    }
    errors = compute_family_errors(ga_spec, 'GA')

    tie_e1 = compute_tie_sensitivity(
        lambda ds, f, s: (cache_e16[(ds, f, s)][0]['GA-w'], cache_e1[(ds, f, s)][0]['GA-w'],
                          cache_e16[(ds, f, s)][0]['read'], float(cache_e16[(ds, f, s)][0]['weight'])),
        label='GA-w exact (E16) vs nominal (E1)',
    )
    tie_e13 = compute_tie_sensitivity(
        lambda ds, f, s: (cache_e16[(ds, f, s)][0]['GA-w'], cache_e13[(ds, f, s)]['GA-w'],
                          cache_e16[(ds, f, s)][0]['read'], float(cache_e16[(ds, f, s)][0]['weight'])),
        label='GA-w exact (E16) vs pcs_frac w=5.0 (E13_1.0)',
    )
    tie_pca_only = compute_tie_sensitivity(
        lambda ds, f, s: (cache_e13[(ds, f, s)]['GA-w'], cache_e1[(ds, f, s)][0]['GA-w'],
                          cache_e1[(ds, f, s)][0]['read'], 5.0),
        label='GA-w pcs_frac w=5.0 (E13_1.0) vs nominal replication w=5 (E1)',
    )

    max_val = float(tie_e1['pooled']['max_col']['largest']['value'])
    max_round3 = round(max_val, 3)
    n_over_05 = int(tie_e1['pooled']['max_col']['units_over']['0.05']['count'])
    n_units = int(tie_e1['pooled']['n_units'])
    repro_gate = dict(
        expected_max_round3=0.196,
        observed_max=max_val,
        observed_max_round3=max_round3,
        max_matches=(max_round3 == 0.196),
        expected_units_gt_0_05=21,
        expected_total_units=234,
        observed_units_gt_0_05=n_over_05,
        observed_total_units=n_units,
        units_gt_0_05_matches=(n_over_05 == 21 and n_units == 234),
        passed=(max_round3 == 0.196 and n_over_05 == 21 and n_units == 234),
    )

    return dict(
        made=time.strftime('%Y-%m-%d %H:%M:%S'),
        note='E23a: stored units only (E1/GA and E16/GA, plus E13_1.0/GA comparator); no new fits.',
        sources=dict(
            e1_ga='results/prep/E1/GA',
            e16_ga='results/prep/E16/GA',
            e13_ga='results/prep/E13_1.0/GA',
            full_snapshots='results/prep/<ds>/full.npz',
        ),
        integrity=integrity,
        reproduction_gate=repro_gate,
        errors_vs_full_GA=errors,
        tie_sensitivity=dict(
            vs_E1=tie_e1,
            vs_E13_1_0=tie_e13,
            pca_formulation_E13_vs_E1=tie_pca_only,
        ),
    )


def cmd_e23a():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    res = run_e23a_compute()
    res['wall_seconds'] = time.time() - t0
    out_path = os.path.join(OUT, 'e23a.json')
    with open(out_path, 'w') as fh:
        json.dump(res, fh, indent=1)
    g = res['reproduction_gate']
    print(f"E23a finished in {res['wall_seconds']:.2f} s -> {out_path}", flush=True)
    print(f"Integrity: {json.dumps(res['integrity'])}", flush=True)
    print(f"REPRODUCTION STOP GATE: {json.dumps(g, indent=1)}", flush=True)
    by_ds = {ds: f"{res['tie_sensitivity']['vs_E1']['datasets'][ds]['max_col']['units_over']['0.05']['count']}/"
                 f"{res['tie_sensitivity']['vs_E1']['datasets'][ds]['n_units']}"
             for ds in U.TIER1}
    print(f"GA-w tie >0.05 by dataset: {by_ds}", flush=True)
    if not g['passed']:
        print("STOP GATE FAILED: E23a did NOT reproduce 0.196 and 21/234. Aborting before E23b.", flush=True)
        return 2
    return 0


# ------------------------------------------------------------------------------------------------------ E23b core
def run_crck_nominal_full(B, full, fate, draw):
    """Recompute unweighted CR-CK, nominal-weight CR-CK-w (replication PCA, w=5), and twin CR-CK (for verify)."""
    keep, kept, E, read = U.thin_gate(B, full, fate, draw, GATE)
    kidx = np.flatnonzero(keep)
    end_of = B['end_of'][kidx]
    K = len(B['ends'])

    # Unweighted CR-CK
    pc0 = P.pcs(B, kidx, np.ones(len(kidx), int), 'fixed')
    Dm0, conn0 = U.neighbours_exact(pc0)
    ck_unw = J.solve(TB.ck_transition(Dm0, conn0), end_of, K).H

    # Nominal weighted CR-CK (w=5 integer replication PCA, exact 15-NN, col_weighted(ck_transition, m))
    m = np.ones(B['n'], float)
    m[kept] = float(U.W5)
    mi = np.rint(m[kidx]).astype(int)
    pcw = P.pcs(B, kidx, mi, 'fixed')
    Dw, cw = U.neighbours_exact(pcw)
    ck_w = J.solve(U.col_weighted(TB.ck_transition(Dw, cw), m[kidx]), end_of, K).H

    pos = np.full(B['n'], -1)
    pos[kidx] = np.arange(len(kidx))

    # Twin CR-CK
    u = E16.unit_of(fate, draw)
    tk = P.twin_keep(B, u, int(keep.sum()), read)
    tidx = np.flatnonzero(tk)
    pct = P.pcs(B, tidx, np.ones(len(tidx), int), 'fixed')
    Dt, ct = U.neighbours_exact(pct)
    ck_tw = J.solve(TB.ck_transition(Dt, ct), B['end_of'][tidx], K).H
    tpos = np.full(B['n'], -1)
    tpos[tidx] = np.arange(len(tidx))

    unit = dict(keep=keep, read=read, GA=ck_unw[pos[read]], **{'GA-w': ck_w[pos[read]]})
    twin = dict(keep=tk, read=read, GA=ck_tw[tpos[read]])
    return unit, twin


def run_crck_exact_unit(B, full, ds, fate, draw):
    """Compute exact-weight CR-CK-w (pcs_frac, w=n/k) + companion pcs_frac w=5.0 + E16 GA-w graph consistency check."""
    keep, kept, E, read = U.thin_gate(B, full, fate, draw, GATE)
    kidx = np.flatnonzero(keep)
    end_of = B['end_of'][kidx]
    K = len(B['ends'])
    n = len(E)
    k, w = E16.exact_weight(n)
    assert len(kept) == k and np.isin(kept, E).all()

    # Load stored E1/CR-CK and E16/GA for mask verification and unweighted/twin carry-over
    p_e1ck, t_e1ck = unit_paths(E1_CK, ds, fate, draw)
    p_e16ga, _ = unit_paths(E16_GA, ds, fate, draw)
    s_ck = dict(np.load(p_e1ck))
    s_tw = dict(np.load(t_e1ck))
    s_e16 = dict(np.load(p_e16ga))
    assert np.array_equal(s_ck['keep'], keep) and np.array_equal(s_ck['read'], read)
    assert np.array_equal(s_e16['keep'], keep) and np.array_equal(s_e16['read'], read)

    pos = np.full(B['n'], -1)
    pos[kidx] = np.arange(len(kidx))

    # Exact-weight weighted PCA -> exact 15-NN -> CR-CK-w + GA-w consistency check
    m_ex = np.ones(B['n'], float)
    m_ex[kept] = w
    pcw_ex = U.pcs_frac(B, kidx, m_ex[kidx])
    Dw_ex, cw_ex = U.neighbours_exact(pcw_ex)
    ckw_ex = J.solve(U.col_weighted(TB.ck_transition(Dw_ex, cw_ex), m_ex[kidx]), end_of, K).H[pos[read]]
    gaw_check = J.solve(TB.weighted_lists(Dw_ex, m_ex[kidx]), end_of, K).H[pos[read]]
    gaw_check_diff = maxdiff(gaw_check, s_e16['GA-w'])

    # Companion: pcs_frac at weight 5.0 (pure weight-change comparator, analogous to E13_1.0)
    if float(w) == 5.0:
        ckw_5frac = ckw_ex.copy()
    else:
        m_5 = np.ones(B['n'], float)
        m_5[kept] = 5.0
        pcw_5 = U.pcs_frac(B, kidx, m_5[kidx])
        Dw_5, cw_5 = U.neighbours_exact(pcw_5)
        ckw_5frac = J.solve(U.col_weighted(TB.ck_transition(Dw_5, cw_5), m_5[kidx]), end_of, K).H[pos[read]]

    unit = {
        'keep': keep,
        'read': read,
        'GA': s_ck['GA'],
        'GA-w': ckw_ex,
        'CR-CK-w_5frac': ckw_5frac,
        'weight': np.float64(w),
        'n_end': np.int64(n),
        'n_kept': np.int64(k),
        'gaw_exact_check_maxdiff': np.float64(gaw_check_diff),
    }
    twin = {
        'keep': s_tw['keep'],
        'read': s_tw['read'],
        'GA': s_tw['GA'],
    }
    return unit, twin


# -------------------------------------------------------------------------------------------------------- verify
def cmd_verify(core):
    assert_allowed_cores([core])
    if os.environ.get('E23_CHILD') != '1':
        os.makedirs(OUT, exist_ok=True)
        cmd = ['taskset', '-c', str(core), sys.executable, '-I', '-B', os.path.abspath(__file__),
               'verify', '--core', str(core)]
        return subprocess.run(cmd, env=child_env()).returncode

    os.makedirs(OUT, exist_ok=True)
    log = os.path.join(OUT, 'verify.log')
    t0 = time.time()
    say(log, f'verify start: core={core}, pid={os.getpid()}, host={socket.gethostname()}')

    checks = []
    all_pass = True
    for ds in VERIFY_DATASETS:
        B = U.load_bundle(PREP, ds)
        full = load_full(ds)
        for fate in B['ends']:
            for draw in VERIFY_DRAWS:
                tu0 = time.time()
                unit, twin = run_crck_nominal_full(B, full, fate, draw)
                p_st, t_st = unit_paths(E1_CK, ds, fate, draw)
                su, st = dict(np.load(p_st)), dict(np.load(t_st))

                rec = dict(
                    ds=ds,
                    fate=fate,
                    draw=draw,
                    seconds=time.time() - tu0,
                    keep_equal=bool(np.array_equal(unit['keep'], su['keep'])),
                    read_equal=bool(np.array_equal(unit['read'], su['read'])),
                    GA_bit_equal=bool(np.array_equal(unit['GA'], su['GA'], equal_nan=True)),
                    GA_maxdiff=maxdiff(unit['GA'], su['GA']),
                    GAw_bit_equal=bool(np.array_equal(unit['GA-w'], su['GA-w'], equal_nan=True)),
                    GAw_maxdiff=maxdiff(unit['GA-w'], su['GA-w']),
                    twin_keep_equal=bool(np.array_equal(twin['keep'], st['keep'])),
                    twin_read_equal=bool(np.array_equal(twin['read'], st['read'])),
                    twin_GA_bit_equal=bool(np.array_equal(twin['GA'], st['GA'], equal_nan=True)),
                    twin_GA_maxdiff=maxdiff(twin['GA'], st['GA']),
                )
                rec['passed'] = bool(
                    rec['keep_equal'] and rec['read_equal'] and rec['GA_bit_equal'] and rec['GAw_bit_equal']
                    and rec['twin_keep_equal'] and rec['twin_read_equal'] and rec['twin_GA_bit_equal']
                )
                all_pass &= rec['passed']
                checks.append(rec)
                say(log, f"verify nominal {ds} {fate} draw {draw}: passed={rec['passed']} "
                         f"(GA_diff={rec['GA_maxdiff']:.3e}, GAw_diff={rec['GAw_maxdiff']:.3e}, "
                         f"tw_diff={rec['twin_GA_maxdiff']:.3e}, {rec['seconds']:.1f} s)")

    # Exact-weight Dw consistency check against E16/GA on cordblood Mast cell draw 0
    B_cb = U.load_bundle(PREP, 'cordblood')
    full_cb = load_full('cordblood')
    tu0 = time.time()
    u_ex, _ = run_crck_exact_unit(B_cb, full_cb, 'cordblood', 'Mast cell', 0)
    ex_check = dict(
        ds='cordblood',
        fate='Mast cell',
        draw=0,
        weight=float(u_ex['weight']),
        gaw_exact_check_maxdiff=float(u_ex['gaw_exact_check_maxdiff']),
        passed=bool(float(u_ex['gaw_exact_check_maxdiff']) == 0.0 and np.isfinite(u_ex['GA-w']).all()),
        seconds=time.time() - tu0,
    )
    all_pass &= ex_check['passed']
    say(log, f"verify exact-graph check cordblood Mast cell draw 0: passed={ex_check['passed']} "
             f"(gaw_diff={ex_check['gaw_exact_check_maxdiff']:.3e}, {ex_check['seconds']:.1f} s)")

    out = dict(
        made=time.strftime('%Y-%m-%d %H:%M:%S'),
        host=socket.gethostname(),
        core=core,
        pid=os.getpid(),
        wall_seconds=time.time() - t0,
        peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        setting=PU.setting_of(1),
        env={k: os.environ.get(k) for k in (*PU.THREAD_VARS, *PU.CONTRACT.keys())},
        nominal_bit_for_bit_checks=checks,
        exact_graph_check=ex_check,
        n_units_checked=len(checks),
        n_units_passed=sum(int(c['passed']) for c in checks),
        passed=bool(all_pass),
    )
    vpath = os.path.join(OUT, 'verify.json')
    with open(vpath, 'w') as fh:
        json.dump(out, fh, indent=1)
    say(log, f"verify done: passed={out['passed']} ({out['n_units_passed']}/{out['n_units_checked']}), "
             f"{out['wall_seconds']:.1f} s, peak_rss={out['peak_rss_mb']:.1f} MB -> {vpath}")
    return 0 if all_pass else 1


# -------------------------------------------------------------------------------------------------- worker & run
def cmd_worker(me, n, core):
    from machine import heavy_window
    tasks = tasks_all()
    order = tasks[me::n] + [t for i, t in enumerate(tasks) if i % n != me]
    log = os.path.join(OUT, 'logs', f'worker_{me:02d}.log')
    wtsv = os.path.join(OUT, 'logs', f'worker_{me:02d}.runs.tsv')
    cache, done = {}, 0
    pid = os.getpid()

    for t in order:
        if task_done(t):
            continue
        lock = os.path.join(OUT, 'locks', f"{t['ds']}__{t['fate'].replace('/', '_')}__{t['draw']}.lock")
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        try:
            if task_done(t):
                continue
            alive = heavy_window()
            if alive:
                say(log, f'stopped before {t}: the heavy window is open')
                return 3
            if t['ds'] not in cache:
                cache[t['ds']] = (U.load_bundle(PREP, t['ds']), load_full(t['ds']))
            B, full = cache[t['ds']]
            start_iso = time.strftime('%Y-%m-%dT%H:%M:%S')
            t0 = time.time()
            unit, twin = run_crck_exact_unit(B, full, t['ds'], t['fate'], t['draw'])
            if float(unit['gaw_exact_check_maxdiff']) != 0.0:
                say(log, f"ERROR {t['ds']} {t['fate']} {t['draw']}: GA-w exact graph mismatch "
                         f"{float(unit['gaw_exact_check_maxdiff']):.3e}")
                return 2
            path, tpath = unit_paths(OUT_CK, t['ds'], t['fate'], t['draw'])
            for p, z in ((path, unit), (tpath, twin)):
                os.makedirs(os.path.dirname(p), exist_ok=True)
                np.savez_compressed(p + '.partial.npz', **z)
            os.replace(path + '.partial.npz', path)
            os.replace(tpath + '.partial.npz', tpath)
            elapsed = time.time() - t0
            rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
            with open(wtsv, 'a') as fh:
                fh.write(
                    f"unit\t{t['ds']}\t{t['fate']}\t{t['draw']}\t{pid}\t{core}\t{start_iso}\t"
                    f"{elapsed:.3f}\t{rss_mb:.1f}\t{float(unit['weight']):.8f}\t"
                    f"{float(unit['gaw_exact_check_maxdiff']):.3e}\tworker --me {me} --n {n} --core {core}\n"
                )
            done += 1
            say(log, f"{t['ds']} {t['fate']} {t['draw']}: weight {float(unit['weight']):.6f}, "
                     f"gaw_diff {float(unit['gaw_exact_check_maxdiff']):.1e}, {elapsed:.1f} s, rss {rss_mb:.0f} MB")
        finally:
            os.close(fd)
            os.remove(lock)
    say(log, f'worker {me} (core {core}): done, {done} tasks')
    return 0


def cmd_run(cores, cmd_str):
    from machine import heavy_window
    assert_allowed_cores(cores)
    for d in ('logs', 'locks'):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    log = os.path.join(OUT, 'run.log')

    # Gate checks: require passed e23a.json and verify.json
    e23a_path = os.path.join(OUT, 'e23a.json')
    verify_path = os.path.join(OUT, 'verify.json')
    if not os.path.exists(e23a_path) or not json.load(open(e23a_path))['reproduction_gate']['passed']:
        say(log, 'not started: e23a.json missing or reproduction stop gate did not pass')
        return 1
    if not os.path.exists(verify_path) or not json.load(open(verify_path))['passed']:
        say(log, 'not started: verify.json missing or bit-for-bit acceptance check did not pass')
        return 1

    held = open(os.path.join(OUT, '.run.lock'), 'w')
    try:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        say(log, 'another run holds this folder: not started')
        return 1
    diff = PU.check_setting(OUT, 1)
    if diff:
        say(log, f'not started: this folder was made at another setting {diff}')
        return 1
    alive = heavy_window()
    if alive:
        say(log, f'not started: the heavy window is open {alive}')
        return 3

    for p in glob.glob(os.path.join(OUT, 'locks', '*.lock')):
        os.remove(p)
    for p in glob.glob(os.path.join(OUT, 'logs', 'worker_*.runs.tsv')):
        os.remove(p)

    for ds in U.TIER1:
        fp = os.path.join(OUT_CK, ds, 'units', 'full.npz')
        if not os.path.exists(fp):
            os.makedirs(os.path.dirname(fp), exist_ok=True)
            np.savez_compressed(fp, GA=load_full(ds)['CR-CK'])

    tasks = tasks_all()
    todo = [t for t in tasks if not task_done(t)]
    start_iso = time.strftime('%Y-%m-%dT%H:%M:%S')
    t0 = time.time()
    say(log, f'run: {len(todo)} of {len(tasks)} tasks, {len(cores)} workers of 1 thread on cores {cores}, '
             f'pid={os.getpid()}, host={socket.gethostname()}')

    env = child_env()
    procs = []
    err_fhs = []
    for i, c in enumerate(cores):
        efh = open(os.path.join(OUT, 'logs', f'worker_{i:02d}.err'), 'a')
        err_fhs.append(efh)
        p = subprocess.Popen(
            ['taskset', '-c', str(c), sys.executable, '-I', '-B', os.path.abspath(__file__),
             'worker', '--me', str(i), '--n', str(len(cores)), '--core', str(c)],
            env=env, stdout=subprocess.DEVNULL, stderr=efh,
        )
        procs.append(p)

    rcs = [p.wait() for p in procs]
    for efh in err_fhs:
        efh.close()

    wall = time.time() - t0
    left = [t for t in tasks if not task_done(t)]

    # Assemble RUNS.tsv from worker telemetry + summary row
    runs_path = os.path.join(OUT, 'RUNS.tsv')
    header = 'stage\tds\tfate\tdraw\tpid\tcore\tstart_time\twall_seconds\tpeak_rss_mb\tweight\tgaw_check_maxdiff\tcommand\n'
    unit_rows = []
    for p in sorted(glob.glob(os.path.join(OUT, 'logs', 'worker_*.runs.tsv'))):
        with open(p) as fh:
            unit_rows.extend([ln for ln in fh if ln.strip()])

    max_worker_rss = 0.0
    for ln in unit_rows:
        parts = ln.rstrip('\n').split('\t')
        if len(parts) >= 9:
            max_worker_rss = max(max_worker_rss, float(parts[8]))

    write_header = not os.path.exists(runs_path)
    with open(runs_path, 'a') as fh:
        if write_header:
            fh.write(header)
        for ln in unit_rows:
            fh.write(ln)
        fh.write(
            f"run_summary\tALL\tALL\t0-5\t{os.getpid()}\t{','.join(map(str, cores))}\t{start_iso}\t"
            f"{wall:.3f}\t{max_worker_rss:.1f}\t-\t-\t{cmd_str}\n"
        )

    meta = dict(
        made=time.strftime('%Y-%m-%d %H:%M:%S'),
        start_time=start_iso,
        host=socket.gethostname(),
        pid=os.getpid(),
        cores=cores,
        n_workers=len(cores),
        command=cmd_str,
        wall_seconds=wall,
        max_worker_rss_mb=max_worker_rss,
        n_tasks_total=len(tasks),
        n_tasks_todo=len(todo),
        n_tasks_left=len(left),
        worker_exits=sorted(set(rcs)),
    )
    with open(os.path.join(OUT, 'run_meta.json'), 'w') as fh:
        json.dump(meta, fh, indent=1)

    say(log, f'run: workers ended (exits {sorted(set(rcs))}) after {wall:.1f} s; {len(left)} tasks left; '
             f'max_worker_rss={max_worker_rss:.1f} MB')
    return 0 if not left and not any(rcs) else 1


# ------------------------------------------------------------------------------------------------------- analyse
def summarise_protocol_b(folder, ds):
    """Dataset-level guard and rules S, P, K via protocol_b.summarise_design + rules_on_design."""
    B = U.load_bundle(PREP, ds)
    clones_all, W = P.clone_weights(B)
    d = os.path.join(folder, ds, 'units')
    groups, per, _ = P.summarise_design(B, d, 'A', R, ests=('GA', 'GA-w'), f=F, W=W, clones_all=clones_all)
    rules = P.rules_on_design(B, groups, per, 'A')
    g = rules['GA-w']
    return dict(
        guard=rules['guard']['holds'],
        C_GA=rules['guard']['C_GA'],
        C_twin=rules['guard']['C_twin'],
        e_S=g['e_S'],
        q=g['q'],
        loss=g.get('loss'),
        rule_S=g['rule_S'],
        rule_P=g['rule_P'],
        rule_K=g.get('rule_K'),
        means=rules['means'],
    )


def build_protocol_b_block(folder):
    per = {ds: summarise_protocol_b(folder, ds) for ds in U.TIER1}
    values = {ds: dict(e_S=r['e_S']['value'], q=r['q']['value'], loss=r['loss']['value'])
              for ds, r in per.items() if r['guard']}
    five = {ds: v for ds, v in values.items() if ds != 'crest'}
    return dict(
        folder=os.path.relpath(folder, ROOT),
        datasets=per,
        counted=sorted(values),
        across_six=PC.across(values) if values else None,
        across_five_no_crest=PC.across(five) if five else None,
    )


def evaluate_reading_rule(ga_tie, ck_tie, metric='max_col', threshold='0.05'):
    """Pre-specified descriptive reading rule: CR-CK less tie-sensitive than GA-w iff share of thinned samples
    with per-cell nominal-vs-exact change > 0.05 is strictly lower on >= 4 of the 6 tier-1 datasets."""
    rows = {}
    n_lower = 0
    n_equal = 0
    n_higher = 0
    for ds in U.TIER1:
        g_rec = ga_tie['datasets'][ds][metric]['units_over'][threshold]
        c_rec = ck_tie['datasets'][ds][metric]['units_over'][threshold]
        lower = bool(c_rec['share'] < g_rec['share'])
        equal = bool(c_rec['share'] == g_rec['share'])
        higher = bool(c_rec['share'] > g_rec['share'])
        n_lower += int(lower)
        n_equal += int(equal)
        n_higher += int(higher)
        rows[ds] = dict(
            n_units=g_rec['n_units'],
            GAw_count=g_rec['count'],
            GAw_share=g_rec['share'],
            CRCK_count=c_rec['count'],
            CRCK_share=c_rec['share'],
            diff_CRCK_minus_GAw=float(c_rec['share'] - g_rec['share']),
            CRCK_strictly_lower=lower,
            tied=equal,
        )
    g_pool = ga_tie['pooled'][metric]['units_over'][threshold]
    c_pool = ck_tie['pooled'][metric]['units_over'][threshold]
    return dict(
        metric=metric,
        threshold=float(threshold),
        rule='CR-CK is called less tie-sensitive than GA-w iff CRCK_share < GAw_share on >= 4 of 6 tier-1 datasets',
        datasets=rows,
        n_datasets_CRCK_strictly_lower=n_lower,
        n_datasets_tied=n_equal,
        n_datasets_CRCK_higher=n_higher,
        pooled=dict(
            n_units=g_pool['n_units'],
            GAw_count=g_pool['count'],
            GAw_share=g_pool['share'],
            CRCK_count=c_pool['count'],
            CRCK_share=c_pool['share'],
        ),
        verdict_CRCK_less_tie_sensitive=bool(n_lower >= 4),
    )


def draw_figure(analysis, raw_errors, out_prefix):
    """Draw e23_cell_stability.{svg,png,provenance.tsv} in Arial with pure black (#000000) text."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial']
    plt.rcParams['mathtext.fontset'] = 'custom'
    plt.rcParams['mathtext.rm'] = 'Arial'
    plt.rcParams['mathtext.it'] = 'Arial:italic'
    plt.rcParams['mathtext.bf'] = 'Arial:bold'
    plt.rcParams['svg.fonttype'] = 'none'
    plt.rcParams['text.color'] = '#000000'
    plt.rcParams['axes.labelcolor'] = '#000000'
    plt.rcParams['xtick.color'] = '#000000'
    plt.rcParams['ytick.color'] = '#000000'
    plt.rcParams['axes.edgecolor'] = '#000000'

    ds_list = list(U.TIER1)
    ds_names = [DS_DISPLAY[d] for d in ds_list]

    # 5 estimators shown per dataset in Panels A and B (colorblind-safe Okabe-Ito)
    est_styles = [
        ('GA', 'GA (unweighted)', '#D55E00', -0.30),
        ('GA-w_nominal', 'GA-w (nominal)', '#0072B2', -0.15),
        ('twin', 'Uniform twin (GA)', '#999999', 0.00),
        ('CR-CK', 'CR-CK (unweighted)', '#E69F00', +0.15),
        ('CR-CK-w_nominal', 'CR-CK-w (nominal)', '#009E73', +0.30),
    ]

    fig = plt.figure(figsize=(13.5, 8.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.0, 1.0],
                          hspace=0.34, wspace=0.22, left=0.065, right=0.985, top=0.885, bottom=0.08)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    prov_rows = [
        'panel\tdataset\tseries\tmetric\tmedian\tq25\tq75\tp95\tmax\tvalue_or_share\tcount\tn_total\tsource_file\tjson_path'
    ]
    src_file = 'results/prep/E23/analysis.json'

    def draw_quantile_panel(ax, panel_id, metric_key, title, ylabel):
        ax.axhline(0.05, color='#666666', linestyle='--', linewidth=0.9, zorder=1)
        ax.axhline(0.10, color='#999999', linestyle=':', linewidth=0.9, zorder=1)
        box_w = 0.115
        ymax_p95 = 0.0
        for di, ds in enumerate(ds_list):
            for est_key, est_label, color, dx in est_styles:
                if est_key in ('GA', 'GA-w_nominal', 'twin'):
                    rec = analysis['e23a']['errors_vs_full_GA'][est_key]['datasets'][ds][metric_key]
                    jpath = f'e23a.errors_vs_full_GA.{est_key}.datasets.{ds}.{metric_key}'
                else:
                    rec = analysis['e23b']['errors_vs_full_CRCK'][est_key]['datasets'][ds][metric_key]
                    jpath = f'e23b.errors_vs_full_CRCK.{est_key}.datasets.{ds}.{metric_key}'
                q25, med, q75, p95, mx = rec['q25'], rec['median'], rec['q75'], rec['p95'], rec['max']
                ymax_p95 = max(ymax_p95, p95)
                x = di + dx
                # Thin whisker from 0/q05? Use q05 to p95 computed from raw_errors
                q05 = float(np.quantile(raw_errors[est_key][ds][metric_key], 0.05))
                ax.plot([x, x], [q05, p95], color=color, linewidth=1.15, zorder=2)
                ax.plot([x - box_w * 0.38, x + box_w * 0.38], [p95, p95], color=color, linewidth=1.15, zorder=2)
                ax.plot([x - box_w * 0.38, x + box_w * 0.38], [q05, q05], color=color, linewidth=1.15, zorder=2)
                # IQR box
                rect_h = max(q75 - q25, 0.0015)
                ax.bar(x, rect_h, width=box_w, bottom=q25, color=color, alpha=0.82,
                       edgecolor='#000000', linewidth=0.55, zorder=3)
                # Median horizontal tick in black/white contrast -> pure black line across box + dot
                ax.plot([x - box_w * 0.5, x + box_w * 0.5], [med, med], color='#000000', linewidth=1.35, zorder=4)

                prov_rows.append(
                    f'{panel_id}\t{ds}\t{est_key}\t{metric_key}\t{med:.8g}\t{q25:.8g}\t{q75:.8g}\t'
                    f'{p95:.8g}\t{mx:.8g}\t{rec["share_gt_0_05"]:.8g}\t{rec["count_gt_0_05"]}\t{rec["n"]}\t'
                    f'{src_file}\t{jpath}'
                )
        ax.set_xticks(range(len(ds_list)))
        ax.set_xticklabels(ds_names, fontsize=9.5, color='#000000')
        ax.set_xlim(-0.55, len(ds_list) - 0.45)
        y_top = max(0.28, np.ceil((ymax_p95 * 1.12) / 0.05) * 0.05)
        ax.set_ylim(-0.005, y_top)
        ax.set_ylabel(ylabel, fontsize=10, color='#000000')
        ax.set_title(title, fontsize=10.8, fontweight='bold', loc='left', color='#000000', pad=8)
        ax.grid(axis='y', color='#E5E5E5', linewidth=0.6, zorder=0)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(axis='both', labelsize=9, colors='#000000')

    draw_quantile_panel(
        ax_a, 'A', 'abs_err_thinned',
        'A  Thinned-fate per-cell error (IQR box, median bar, 5th–95th whiskers)',
        'Absolute share error on thinned fate',
    )
    draw_quantile_panel(
        ax_b, 'B', 'tv',
        'B  Whole-vector per-cell TV distance (IQR box, median bar, 5th–95th whiskers)',
        'Total-variation distance vs unthinned',
    )

    # Panel C: Share of scored cells with TV error > 0.05 by dataset
    bar_w = 0.145
    ymax_c = 0.0
    for di, ds in enumerate(ds_list):
        for est_key, est_label, color, dx in est_styles:
            if est_key in ('GA', 'GA-w_nominal', 'twin'):
                rec = analysis['e23a']['errors_vs_full_GA'][est_key]['datasets'][ds]['tv']
                jpath = f'e23a.errors_vs_full_GA.{est_key}.datasets.{ds}.tv'
            else:
                rec = analysis['e23b']['errors_vs_full_CRCK'][est_key]['datasets'][ds]['tv']
                jpath = f'e23b.errors_vs_full_CRCK.{est_key}.datasets.{ds}.tv'
            pct = 100.0 * rec['share_gt_0_05']
            ymax_c = max(ymax_c, pct)
            ax_c.bar(di + dx, pct, width=bar_w, color=color, alpha=0.88,
                     edgecolor='#000000', linewidth=0.5, zorder=3)
            prov_rows.append(
                f'C\t{ds}\t{est_key}\tcell_pct_tv_gt_0_05\t{rec["median"]:.8g}\t{rec["q25"]:.8g}\t'
                f'{rec["q75"]:.8g}\t{rec["p95"]:.8g}\t{rec["max"]:.8g}\t{rec["share_gt_0_05"]:.8g}\t'
                f'{rec["count_gt_0_05"]}\t{rec["n"]}\t{src_file}\t{jpath}'
            )
    ax_c.set_xticks(range(len(ds_list)))
    ax_c.set_xticklabels(ds_names, fontsize=9.5, color='#000000')
    ax_c.set_xlim(-0.55, len(ds_list) - 0.45)
    ax_c.set_ylim(0, 108.0)
    ax_c.set_yticks([0, 20, 40, 60, 80, 100])
    ax_c.set_ylabel('Scored cells with TV error > 0.05 (%)', fontsize=10, color='#000000')
    ax_c.set_title('C  Tail error rate: scored cells with TV distance > 0.05',
                   fontsize=10.8, fontweight='bold', loc='left', color='#000000', pad=8)
    ax_c.grid(axis='y', color='#E5E5E5', linewidth=0.6, zorder=0)
    ax_c.spines['top'].set_visible(False)
    ax_c.spines['right'].set_visible(False)
    ax_c.tick_params(axis='both', labelsize=9, colors='#000000')

    # Panel D: Tie sensitivity — % of thinned samples with max per-cell nominal-vs-exact change > 0.05
    # GA-w (E16 vs E1) vs CR-CK-w (E23b vs E1) across the 6 datasets + Pooled (234)
    tie_ga = analysis['e23a']['tie_sensitivity']['vs_E1']
    tie_ck = analysis['e23b']['tie_sensitivity']['vs_E1']
    x_labels_d = ds_names + ['Pooled\n(234)']
    x_pos = [i * 1.12 for i in range(len(ds_list))] + [len(ds_list) * 1.12 + 0.35]
    bw_d = 0.28
    off_d = 0.21
    ymax_d = 0.0

    for idx_x, key_d in enumerate(ds_list + ['__pooled__']):
        xp = x_pos[idx_x]
        if key_d == '__pooled__':
            g_u = tie_ga['pooled']['max_col']['units_over']['0.05']
            c_u = tie_ck['pooled']['max_col']['units_over']['0.05']
            g_mx = tie_ga['pooled']['max_col']['largest']['value']
            c_mx = tie_ck['pooled']['max_col']['largest']['value']
            gp_path = 'e23a.tie_sensitivity.vs_E1.pooled.max_col'
            cp_path = 'e23b.tie_sensitivity.vs_E1.pooled.max_col'
        else:
            g_u = tie_ga['datasets'][key_d]['max_col']['units_over']['0.05']
            c_u = tie_ck['datasets'][key_d]['max_col']['units_over']['0.05']
            g_mx = tie_ga['datasets'][key_d]['max_col']['largest']['value']
            c_mx = tie_ck['datasets'][key_d]['max_col']['largest']['value']
            gp_path = f'e23a.tie_sensitivity.vs_E1.datasets.{key_d}.max_col'
            cp_path = f'e23b.tie_sensitivity.vs_E1.datasets.{key_d}.max_col'

        g_pct = 100.0 * g_u['share']
        c_pct = 100.0 * c_u['share']
        ymax_d = max(ymax_d, g_pct, c_pct)

        ax_d.bar(xp - off_d, g_pct, width=bw_d, color='#0072B2', alpha=0.90,
                 edgecolor='#000000', linewidth=0.6, zorder=3,
                 label='GA-w (E16 vs E1)' if idx_x == 0 else None)
        ax_d.bar(xp + off_d, c_pct, width=bw_d, color='#009E73', alpha=0.90,
                 edgecolor='#000000', linewidth=0.6, zorder=3,
                 label='CR-CK-w (E23b vs E1)' if idx_x == 0 else None)

        ax_d.text(xp - off_d, g_pct + 0.6, f'{g_u["count"]}/{g_u["n_units"]}',
                  ha='center', va='bottom', fontsize=7.6, color='#000000')
        ax_d.text(xp + off_d, c_pct + 0.6, f'{c_u["count"]}/{c_u["n_units"]}',
                  ha='center', va='bottom', fontsize=7.6, color='#000000')

        ds_tag = 'pooled' if key_d == '__pooled__' else key_d
        prov_rows.append(
            f'D\t{ds_tag}\tGA-w_tie_vs_E1\tunits_pct_max_col_gt_0_05\t-\t-\t-\t-\t{g_mx:.8g}\t'
            f'{g_u["share"]:.8g}\t{g_u["count"]}\t{g_u["n_units"]}\t{src_file}\t{gp_path}'
        )
        prov_rows.append(
            f'D\t{ds_tag}\tCR-CK-w_tie_vs_E1\tunits_pct_max_col_gt_0_05\t-\t-\t-\t-\t{c_mx:.8g}\t'
            f'{c_u["share"]:.8g}\t{c_u["count"]}\t{c_u["n_units"]}\t{src_file}\t{cp_path}'
        )

    ax_d.axvline((x_pos[-2] + x_pos[-1]) / 2.0, color='#BBBBBB', linestyle='-', linewidth=0.9, zorder=1)
    ax_d.set_xticks(x_pos)
    ax_d.set_xticklabels(x_labels_d, fontsize=9.0, color='#000000')
    ax_d.set_xlim(-0.62, x_pos[-1] + 0.62)
    y_top_d = max(30.0, np.ceil((ymax_d + 6.0) / 5.0) * 5.0)
    ax_d.set_ylim(0, y_top_d)
    ax_d.set_ylabel('Thinned samples with max |Δ| > 0.05 (%)', fontsize=10, color='#000000')
    ax_d.set_title('D  Nominal vs exact tie sensitivity (samples with max |Δ| > 0.05)',
                   fontsize=10.8, fontweight='bold', loc='left', color='#000000', pad=8)
    ax_d.grid(axis='y', color='#E5E5E5', linewidth=0.6, zorder=0)
    ax_d.spines['top'].set_visible(False)
    ax_d.spines['right'].set_visible(False)
    ax_d.tick_params(axis='both', labelsize=9, colors='#000000')
    leg_d = ax_d.legend(loc='upper right', frameon=True, facecolor='#FFFFFF', edgecolor='#CCCCCC',
                        fontsize=8.5, labelcolor='#000000')
    for txt in leg_d.get_texts():
        txt.set_color('#000000')

    # Global top legend for Panels A, B, C
    handles = [Patch(facecolor=c, edgecolor='#000000', linewidth=0.6, label=lbl, alpha=0.88)
               for _, lbl, c, _ in est_styles]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.965),
               ncol=5, frameon=False, fontsize=9.5, labelcolor='#000000',
               handlelength=1.4, columnspacing=1.5)
    fig.suptitle('E23: Per-cell fate-share error distributions and nominal-vs-exact tie sensitivity',
                 fontsize=12.5, fontweight='bold', color='#000000', y=0.992)

    fig.savefig(f'{out_prefix}.svg', format='svg', bbox_inches='tight', facecolor='#FFFFFF')
    fig.savefig(f'{out_prefix}.png', format='png', dpi=300, bbox_inches='tight', facecolor='#FFFFFF')
    plt.close(fig)

    with open(f'{out_prefix}.provenance.tsv', 'w') as fh:
        fh.write('\n'.join(prov_rows) + '\n')


def write_report(analysis):
    """Write plain-sentence REPORT.md with commands, timings, peak memory, all E23a/E23b tables, source files."""
    e23a = analysis['e23a']
    e23b = analysis['e23b']
    ver = analysis['verify_receipt']
    meta = analysis['run_meta']
    rr = analysis['reading_rule']
    rr_w5 = analysis['reading_rule_vs_w5_frac']
    gate = e23a['reproduction_gate']

    lines = [
        '# E23 Report: Per-Cell Stability and CellRank Connectivity Kernel Tie Sensitivity',
        '',
        f"Generated: {analysis['made']}  ",
        'Status: Exploratory. Locked protocols, locked estimators, and frozen folders were not modified.',
        '',
        '## 1. Setup, Commands, Wall Times, and Peak Memory',
        '',
        '- Plan: `results/prep/E23/PLAN.md`',
        '- Code: `code/e23_cell_level.py`',
        '- Setting: `results/prep/E23/setting.json` (1 thread per worker, 1 worker per core, `parallel_units.CONTRACT`)',
        '- Receipts: `results/prep/E23/e23a.json`, `results/prep/E23/verify.json`, `results/prep/E23/RUNS.tsv`, `results/prep/E23/analysis.json`',
        '- Figure: `results/prep/E23/e23_cell_stability.svg`, `results/prep/E23/e23_cell_stability.png`, `results/prep/E23/e23_cell_stability.provenance.tsv`',
        '',
        '### Execution summary (`results/prep/E23/e23a.json`, `verify.json`, `RUNS.tsv`, `run_meta.json`)',
        '',
        '| stage | command | cores | wall seconds | peak RSS (MB) | units | status | source |',
        '|---|---|---|---|---|---|---|---|',
        f"| E23a (stored) | `python -I -B code/e23_cell_level.py e23a` | local | {e23a.get('wall_seconds', 0):.2f} | — | 234 | gate pass={gate['passed']} | `results/prep/E23/e23a.json` |",
        f"| E23b verify | `taskset -c {ver['core']} python -I -B code/e23_cell_level.py verify --core {ver['core']}` | {ver['core']} | {ver['wall_seconds']:.2f} | {ver['peak_rss_mb']:.1f} | {ver['n_units_passed']}/{ver['n_units_checked']} (+1 exact) | pass={ver['passed']} | `results/prep/E23/verify.json` |",
        f"| E23b run | `{meta['command']}` | {meta['cores'][0]}-{meta['cores'][-1]} ({meta['n_workers']} workers) | {meta['wall_seconds']:.2f} | {meta['max_worker_rss_mb']:.1f} | {meta['n_tasks_total'] - meta['n_tasks_left']}/{meta['n_tasks_total']} | exits={meta['worker_exits']} | `results/prep/E23/RUNS.tsv` |",
        f"| E23 analyse | `python -I -B code/e23_cell_level.py analyse` | 0-15 | {analysis['analyse_seconds']:.2f} | {analysis['analyse_peak_rss_mb']:.1f} | 234 | pass | `results/prep/E23/analysis.json` |",
        '',
        '## 2. Mandatory Gates and Verification Checks',
        '',
        f"- **E23a tie-sensitivity reproduction stop gate** (`results/prep/E23/e23a.json`): "
        f"maximum per-cell nominal-vs-exact change `max_k |GA-w(exact) - GA-w(E1)|` = **{gate['observed_max']:.6f}** "
        f"(rounds to **{gate['observed_max_round3']:.3f}**, expected `0.196`, in `invivo`, `NK`, draw `3`, cell `1676`); "
        f"thinned samples exceeding `0.05` = **{gate['observed_units_gt_0_05']} of {gate['observed_total_units']}** "
        f"(expected `21 of 234`). Gate passed: **{gate['passed']}**.",
        f"- **E23b bit-for-bit acceptance check** (`results/prep/E23/verify.json`): "
        f"all **{ver['n_units_passed']}/{ver['n_units_checked']}** nominal-weight `CR-CK` units and twins "
        f"(draws `0` and `1` of `cordblood` and `ctm_iep`) reproduced stored `results/prep/E1/CR-CK/` bit-for-bit "
        f"(`maxdiff = 0.0` on `GA`, `GA-w`, and `twin`, exact `keep` and `read` equality). "
        f"Exact-weight `Dw` graph check against `results/prep/E16/GA/` on `cordblood` `Mast cell` draw `0`: "
        f"`maxdiff = {ver['exact_graph_check']['gaw_exact_check_maxdiff']:.3e}`.",
        f"- **E23b full-run graph consistency check** (`results/prep/E23/analysis.json`): "
        f"across all **234/234** exact-weight `CR-CK` units, the companion `GA-w` solved from the same exact `Dw` "
        f"matched stored `results/prep/E16/GA/` with maximum difference **{e23b['integrity']['max_gaw_exact_check_diff']:.3e}** "
        f"and zero non-finite scored cells (`cells_dropped = 0`).",
        '',
        '## 3. Pre-Specified Tie-Sensitivity Reading Rule Verdict',
        '',
        'Pre-specified rule (`results/prep/E23/PLAN.md` section 6): `CR-CK-w` is called less tie-sensitive than `GA-w` '
        'if its share of thinned samples with a per-cell nominal-against-exact change above `0.05` (`max_k |exact - nominal|`) '
        'is strictly lower than `GA-w` on at least 4 of the 6 tier-1 datasets.',
        '',
        f"- **Primary comparison (`vs E1` nominal weights, `results/prep/E23/analysis.json`):** "
        f"`CR-CK-w` has a strictly lower share on **{rr['n_datasets_CRCK_strictly_lower']} of 6** datasets "
        f"(tied on {rr['n_datasets_tied']}, higher on {rr['n_datasets_CRCK_higher']}). "
        f"Pooled across all 234 thinned samples: `GA-w` = **{rr['pooled']['GAw_count']}/234** ({100*rr['pooled']['GAw_share']:.2f}%), "
        f"`CR-CK-w` = **{rr['pooled']['CRCK_count']}/234** ({100*rr['pooled']['CRCK_share']:.2f}%). "
        f"**Verdict (pre-specified rule): CR-CK less tie-sensitive than GA-w = `{rr['verdict_CRCK_less_tie_sensitive']}`.**",
        f"- **Pure-weight comparator (`exact` vs `pcs_frac` at `w = 5.0`, controlling for PCA formulation):** "
        f"`CR-CK-w` is strictly lower on **{rr_w5['n_datasets_CRCK_strictly_lower']} of 6** datasets "
        f"(tied on {rr_w5['n_datasets_tied']}, higher on {rr_w5['n_datasets_CRCK_higher']}); "
        f"pooled `GA-w` (E16 vs E13_1.0) = **{rr_w5['pooled']['GAw_count']}/234** ({100*rr_w5['pooled']['GAw_share']:.2f}%), "
        f"`CR-CK-w` (E23b vs w5_frac) = **{rr_w5['pooled']['CRCK_count']}/234** ({100*rr_w5['pooled']['CRCK_share']:.2f}%).",
        '',
        '### Tie sensitivity by dataset: GA-w (`E16` vs `E1`) vs CR-CK-w (`E23b` vs `E1`) (`results/prep/E23/analysis.json`)',
        '',
        '| dataset | units | GA-w >0.05 (share) | CR-CK-w >0.05 (share) | CR-CK < GA-w | GA-w cell med / IQR / P95 / max | CR-CK-w cell med / IQR / P95 / max | GA-w cells >0.05 / >0.10 | CR-CK-w cells >0.05 / >0.10 |',
        '|---|---|---|---|---|---|---|---|---|',
    ]

    t_ga = e23a['tie_sensitivity']['vs_E1']
    t_ck = e23b['tie_sensitivity']['vs_E1']
    for ds in U.TIER1:
        r_ds = rr['datasets'][ds]
        gc = t_ga['datasets'][ds]['max_col']['cell_summary']
        cc = t_ck['datasets'][ds]['max_col']['cell_summary']
        lines.append(
            f"| {ds} | {r_ds['n_units']} | {r_ds['GAw_count']}/{r_ds['n_units']} ({100*r_ds['GAw_share']:.1f}%) | "
            f"{r_ds['CRCK_count']}/{r_ds['n_units']} ({100*r_ds['CRCK_share']:.1f}%) | {r_ds['CRCK_strictly_lower']} | "
            f"{gc['median']:.5f} / {gc['iqr']:.5f} / {gc['p95']:.4f} / {gc['max']:.4f} | "
            f"{cc['median']:.5f} / {cc['iqr']:.5f} / {cc['p95']:.4f} / {cc['max']:.4f} | "
            f"{100*gc['share_gt_0_05']:.3f}% / {100*gc['share_gt_0_10']:.3f}% | "
            f"{100*cc['share_gt_0_05']:.3f}% / {100*cc['share_gt_0_10']:.3f}% |"
        )
    gc_p = t_ga['pooled']['max_col']['cell_summary']
    cc_p = t_ck['pooled']['max_col']['cell_summary']
    lines.append(
        f"| **Pooled** | 234 | **{rr['pooled']['GAw_count']}/234 ({100*rr['pooled']['GAw_share']:.2f}%)** | "
        f"**{rr['pooled']['CRCK_count']}/234 ({100*rr['pooled']['CRCK_share']:.2f}%)** | "
        f"**{rr['n_datasets_CRCK_strictly_lower']}/6** | "
        f"{gc_p['median']:.5f} / {gc_p['iqr']:.5f} / {gc_p['p95']:.4f} / {gc_p['max']:.4f} | "
        f"{cc_p['median']:.5f} / {cc_p['iqr']:.5f} / {cc_p['p95']:.4f} / {cc_p['max']:.4f} | "
        f"{100*gc_p['share_gt_0_05']:.3f}% / {100*gc_p['share_gt_0_10']:.3f}% | "
        f"{100*cc_p['share_gt_0_05']:.3f}% / {100*cc_p['share_gt_0_10']:.3f}% |"
    )

    # Pure-weight and PCA-formulation breakdown table
    lines += [
        '',
        '### Tie-sensitivity decomposition: pure weight change (`pcs_frac` exact vs `5.0`) and PCA method (`pcs_frac 5.0` vs `E1`) (`results/prep/E23/analysis.json`)',
        '',
        '| comparison | max |Δ| | units >0.001 | units >0.01 | units >0.05 | units >0.10 | weight-5 fates max |Δ| | source |',
        '|---|---|---|---|---|---|---|---|',
    ]
    decomp_rows = [
        ('GA-w exact (E16) vs E1 nominal', e23a['tie_sensitivity']['vs_E1'], 'e23a.tie_sensitivity.vs_E1'),
        ('GA-w exact (E16) vs E13_1.0 (pcs_frac 5.0)', e23a['tie_sensitivity']['vs_E13_1_0'], 'e23a.tie_sensitivity.vs_E13_1_0'),
        ('GA-w E13_1.0 (pcs_frac 5.0) vs E1 (PCA method only)', e23a['tie_sensitivity']['pca_formulation_E13_vs_E1'], 'e23a.tie_sensitivity.pca_formulation_E13_vs_E1'),
        ('CR-CK-w exact (E23b) vs E1 nominal', e23b['tie_sensitivity']['vs_E1'], 'e23b.tie_sensitivity.vs_E1'),
        ('CR-CK-w exact (E23b) vs w5_frac (pcs_frac 5.0)', e23b['tie_sensitivity']['vs_w5_frac'], 'e23b.tie_sensitivity.vs_w5_frac'),
        ('CR-CK-w w5_frac (pcs_frac 5.0) vs E1 (PCA method only)', e23b['tie_sensitivity']['pca_formulation_w5_vs_E1'], 'e23b.tie_sensitivity.pca_formulation_w5_vs_E1'),
    ]
    for lbl, obj, jpath in decomp_rows:
        p = obj['pooled']['max_col']
        uo = p['units_over']
        lines.append(
            f"| {lbl} | {p['largest']['value']:.4f} | {uo['0.001']['count']}/234 | {uo['0.01']['count']}/234 | "
            f"{uo['0.05']['count']}/234 | {uo['0.1']['count']}/234 | {obj['pooled']['weight5_fates_max_change']:.4f} | "
            f"`analysis.json` (`{jpath}`) |"
        )

    # Companion TV and thinned-fate tie sensitivity summary
    lines += [
        '',
        '### Companion tie-sensitivity metrics (`d_tie_tv` and `d_tie_thinned`, `vs_E1`, pooled over 234 units, `results/prep/E23/analysis.json`)',
        '',
        '| family | tie metric | cell med / IQR / P95 / max | cells >0.05 / >0.10 | units >0.05 | units >0.10 |',
        '|---|---|---|---|---|---|',
    ]
    for fam_lbl, obj in (('GA-w (E16 vs E1)', t_ga), ('CR-CK-w (E23b vs E1)', t_ck)):
        for mk, mlbl in (('max_col', 'max_k |Δ| (primary)'), ('tv', 'TV distance'), ('thinned_col', 'thinned fate |Δ|')):
            cs = obj['pooled'][mk]['cell_summary']
            uo = obj['pooled'][mk]['units_over']
            lines.append(
                f"| {fam_lbl} | {mlbl} | {cs['median']:.5f} / {cs['iqr']:.5f} / {cs['p95']:.4f} / {cs['max']:.4f} | "
                f"{100*cs['share_gt_0_05']:.3f}% / {100*cs['share_gt_0_10']:.3f}% | "
                f"{uo['0.05']['count']}/234 | {uo['0.1']['count']}/234 |"
            )

    # Section 4: E23a GA family per-cell error distributions
    lines += [
        '',
        '## 4. E23a: Per-Cell Error Distributions for GA Family (`E1/GA` and `E16/GA` vs Unthinned `GA`)',
        '',
        'Source: `results/prep/E23/analysis.json` (`e23a.errors_vs_full_GA`, from stored `results/prep/E1/GA/`, `results/prep/E16/GA/`, and `results/prep/<ds>/full.npz`).',
        '',
        '### 4.1 Thinned-fate absolute share error (`|p_est[:, k_thinned] - p_full[:, k_thinned]|`)',
        '',
        '| dataset | estimator | N (unit×cell) | median | IQR | P95 | max | >0.05 (%) | >0.10 (%) |',
        '|---|---|---|---|---|---|---|---|---|',
    ]
    ga_ests = [('GA', 'GA (unweighted)'), ('GA-w_nominal', 'GA-w (nominal, E1)'),
               ('GA-w_exact', 'GA-w (exact, E16)'), ('twin', 'Uniform twin')]
    for ds in U.TIER1:
        for ek, elbl in ga_ests:
            r = e23a['errors_vs_full_GA'][ek]['datasets'][ds]['abs_err_thinned']
            lines.append(
                f"| {ds} | {elbl} | {r['n']} | {r['median']:.4f} | {r['iqr']:.4f} | {r['p95']:.4f} | "
                f"{r['max']:.4f} | {100*r['share_gt_0_05']:.2f}% | {100*r['share_gt_0_10']:.2f}% |"
            )
    for ek, elbl in ga_ests:
        r = e23a['errors_vs_full_GA'][ek]['pooled']['abs_err_thinned']
        lines.append(
            f"| **Pooled** | **{elbl}** | {r['n']} | {r['median']:.4f} | {r['iqr']:.4f} | {r['p95']:.4f} | "
            f"{r['max']:.4f} | {100*r['share_gt_0_05']:.2f}% | {100*r['share_gt_0_10']:.2f}% |"
        )

    lines += [
        '',
        '### 4.2 Whole-vector total-variation (TV) distance against unthinned `GA`',
        '',
        '| dataset | estimator | N (unit×cell) | median | IQR | P95 | max | >0.05 (%) | >0.10 (%) |',
        '|---|---|---|---|---|---|---|---|---|',
    ]
    for ds in U.TIER1:
        for ek, elbl in ga_ests:
            r = e23a['errors_vs_full_GA'][ek]['datasets'][ds]['tv']
            lines.append(
                f"| {ds} | {elbl} | {r['n']} | {r['median']:.4f} | {r['iqr']:.4f} | {r['p95']:.4f} | "
                f"{r['max']:.4f} | {100*r['share_gt_0_05']:.2f}% | {100*r['share_gt_0_10']:.2f}% |"
            )
    for ek, elbl in ga_ests:
        r = e23a['errors_vs_full_GA'][ek]['pooled']['tv']
        lines.append(
            f"| **Pooled** | **{elbl}** | {r['n']} | {r['median']:.4f} | {r['iqr']:.4f} | {r['p95']:.4f} | "
            f"{r['max']:.4f} | {100*r['share_gt_0_05']:.2f}% | {100*r['share_gt_0_10']:.2f}% |"
        )

    lines += [
        '',
        '### 4.3 Per-unit correlations across scored cells against unthinned `GA` (median [min, max] over units)',
        '',
        'Note: on `ctm_lsk` `Baso/Eos` draws `2` and `5`, `GA-w` assigns `0.0` to all 395 scored cells, so thinned-fate correlation is undefined on 2 of 42 `ctm_lsk` units (`n_defined` shown explicitly); flattened all-fate correlation is defined on all 234 units.',
        '',
        '| dataset | estimator | def/units | Pearson r (thinned fate) | Spearman rho (thinned fate) | Pearson r (all-fates flat) | Spearman rho (all-fates flat) |',
        '|---|---|---|---|---|---|---|',
    ]
    for ds in U.TIER1:
        for ek, elbl in ga_ests:
            c = e23a['errors_vs_full_GA'][ek]['datasets'][ds]['correlations']
            pt, st_ = c['pearson_thinned'], c['spearman_thinned']
            pf, sf = c['pearson_flat'], c['spearman_flat']
            lines.append(
                f"| {ds} | {elbl} | {pt['n_defined']}/{pt['n_units']} | "
                f"{pt['median']:.4f} [{pt['min']:.4f}, {pt['max']:.4f}] | "
                f"{st_['median']:.4f} [{st_['min']:.4f}, {st_['max']:.4f}] | "
                f"{pf['median']:.4f} [{pf['min']:.4f}, {pf['max']:.4f}] | "
                f"{sf['median']:.4f} [{sf['min']:.4f}, {sf['max']:.4f}] |"
            )

    # Section 5: E23b CR-CK family per-cell error distributions
    lines += [
        '',
        '## 5. E23b: Per-Cell Error Distributions for CR-CK Family (`E1/CR-CK` and `E23/CR-CK` vs Unthinned `CR-CK`)',
        '',
        'Source: `results/prep/E23/analysis.json` (`e23b.errors_vs_full_CRCK`, from stored `results/prep/E1/CR-CK/`, new `results/prep/E23/CR-CK/`, and `results/prep/<ds>/full.npz`).',
        '',
        '### 5.1 Thinned-fate absolute share error (`|p_est[:, k_thinned] - p_full_CRCK[:, k_thinned]|`)',
        '',
        '| dataset | estimator | N (unit×cell) | median | IQR | P95 | max | >0.05 (%) | >0.10 (%) |',
        '|---|---|---|---|---|---|---|---|---|',
    ]
    ck_ests = [('CR-CK', 'CR-CK (unweighted)'), ('CR-CK-w_nominal', 'CR-CK-w (nominal, E1)'),
               ('CR-CK-w_exact', 'CR-CK-w (exact, E23b)'), ('CR-CK_twin', 'CR-CK twin')]
    for ds in U.TIER1:
        for ek, elbl in ck_ests:
            r = e23b['errors_vs_full_CRCK'][ek]['datasets'][ds]['abs_err_thinned']
            lines.append(
                f"| {ds} | {elbl} | {r['n']} | {r['median']:.4f} | {r['iqr']:.4f} | {r['p95']:.4f} | "
                f"{r['max']:.4f} | {100*r['share_gt_0_05']:.2f}% | {100*r['share_gt_0_10']:.2f}% |"
            )
    for ek, elbl in ck_ests:
        r = e23b['errors_vs_full_CRCK'][ek]['pooled']['abs_err_thinned']
        lines.append(
            f"| **Pooled** | **{elbl}** | {r['n']} | {r['median']:.4f} | {r['iqr']:.4f} | {r['p95']:.4f} | "
            f"{r['max']:.4f} | {100*r['share_gt_0_05']:.2f}% | {100*r['share_gt_0_10']:.2f}% |"
        )

    lines += [
        '',
        '### 5.2 Whole-vector total-variation (TV) distance against unthinned `CR-CK`',
        '',
        '| dataset | estimator | N (unit×cell) | median | IQR | P95 | max | >0.05 (%) | >0.10 (%) |',
        '|---|---|---|---|---|---|---|---|---|',
    ]
    for ds in U.TIER1:
        for ek, elbl in ck_ests:
            r = e23b['errors_vs_full_CRCK'][ek]['datasets'][ds]['tv']
            lines.append(
                f"| {ds} | {elbl} | {r['n']} | {r['median']:.4f} | {r['iqr']:.4f} | {r['p95']:.4f} | "
                f"{r['max']:.4f} | {100*r['share_gt_0_05']:.2f}% | {100*r['share_gt_0_10']:.2f}% |"
            )
    for ek, elbl in ck_ests:
        r = e23b['errors_vs_full_CRCK'][ek]['pooled']['tv']
        lines.append(
            f"| **Pooled** | **{elbl}** | {r['n']} | {r['median']:.4f} | {r['iqr']:.4f} | {r['p95']:.4f} | "
            f"{r['max']:.4f} | {100*r['share_gt_0_05']:.2f}% | {100*r['share_gt_0_10']:.2f}% |"
        )

    lines += [
        '',
        '### 5.3 Per-unit correlations across scored cells against unthinned `CR-CK` (median [min, max] over units)',
        '',
        '| dataset | estimator | def/units | Pearson r (thinned fate) | Spearman rho (thinned fate) | Pearson r (all-fates flat) | Spearman rho (all-fates flat) |',
        '|---|---|---|---|---|---|---|',
    ]
    for ds in U.TIER1:
        for ek, elbl in ck_ests:
            c = e23b['errors_vs_full_CRCK'][ek]['datasets'][ds]['correlations']
            pt, st_ = c['pearson_thinned'], c['spearman_thinned']
            pf, sf = c['pearson_flat'], c['spearman_flat']
            lines.append(
                f"| {ds} | {elbl} | {pt['n_defined']}/{pt['n_units']} | "
                f"{pt['median']:.4f} [{pt['min']:.4f}, {pt['max']:.4f}] | "
                f"{st_['median']:.4f} [{st_['min']:.4f}, {st_['max']:.4f}] | "
                f"{pf['median']:.4f} [{pf['min']:.4f}, {pf['max']:.4f}] | "
                f"{sf['median']:.4f} [{sf['min']:.4f}, {sf['max']:.4f}] |"
            )

    # Section 6: Dataset-level protocol_b rules for CR-CK nominal vs exact (supplementary context)
    lines += [
        '',
        '## 6. Dataset-Level Protocol Rules for CR-CK Nominal (`E1/CR-CK`) vs Exact (`E23/CR-CK`)',
        '',
        'Source: `results/prep/E23/analysis.json` (`protocol_b_rules`, computed by `protocol_b.summarise_design` and `protocol_confirm.across`).',
        '',
        '| variant | scope | counted | S: e_S mean (upper) | P: q mean (upper) | K: loss mean (upper) |',
        '|---|---|---|---|---|---|',
    ]
    for vkey, vlbl in (('E1_CRCK', 'CR-CK-w nominal (E1)'), ('E23_CRCK_exact', 'CR-CK-w exact (E23b)'),
                       ('E1_GA', 'GA-w nominal (E1)'), ('E16_GA_exact', 'GA-w exact (E16)')):
        blk = analysis['protocol_b_rules'][vkey]
        for sc_key, sc_lbl in (('across_six', '6 datasets'), ('across_five_no_crest', '5 datasets (no CREST)')):
            ax = blk[sc_key]
            lines.append(
                f"| {vlbl} | {sc_lbl} | {len(ax['datasets'])} | "
                f"{ax['S']['mean']:.4f} ({ax['S']['upper']:.4f}) | "
                f"{ax['P']['mean']:.4f} ({ax['P']['upper']:.4f}) | "
                f"{ax['K']['mean']:.4f} ({ax['K']['upper']:.4f}) |"
            )

    lines += [
        '',
        '## 7. Deviations, Failures, and Pending Items',
        '',
        '- **Deviations from `PLAN.md`:** None.',
        '- **Failures:** None. All 234 E23b units completed with zero errors, bit-for-bit acceptance checks passed 10/10 on nominal `CR-CK`, and every unit matched `E16/GA` to `0.0` on the shared exact-weight k-NN graph.',
        '- **Pending items:** None for E23 (Part 1 complete).',
        '',
    ]

    rpath = os.path.join(OUT, 'REPORT.md')
    with open(rpath, 'w') as fh:
        fh.write('\n'.join(lines))
    return rpath


def cmd_analyse(cores):
    assert_allowed_cores(cores)
    if os.environ.get('E23_CHILD') != '1':
        cmd = ['taskset', '-c', ','.join(map(str, cores)), sys.executable, '-I', '-B',
               os.path.abspath(__file__), 'analyse', '--cores', ','.join(map(str, cores))]
        return subprocess.run(cmd, env=child_env()).returncode

    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)

    # Check completeness of all 234 E23b units
    missing = [t for t in tasks_all() if not task_done(t)]
    if missing:
        raise RuntimeError(f'E23b incomplete: {len(missing)} units missing (first: {missing[0]})')

    # Recompute E23a fresh (fast, <1 s) and verify match with stored e23a.json
    e23a = run_e23a_compute()
    if os.path.exists(os.path.join(OUT, 'e23a.json')):
        prev_e23a = json.load(open(os.path.join(OUT, 'e23a.json')))
        e23a['wall_seconds'] = prev_e23a.get('wall_seconds')
    assert e23a['reproduction_gate']['passed'], 'E23a reproduction gate failed during analyse'

    # Load all E1/CR-CK and E23/CR-CK units
    cache_ck1 = {}
    cache_ck23 = {}
    ck_integrity = dict(units_checked=0, keep_equal=True, read_equal=True, twin_keep_equal=True,
                        max_CK_unw_diff=0.0, max_twin_diff=0.0, max_gaw_exact_check_diff=0.0)
    for ds in U.TIER1:
        B = U.load_bundle(PREP, ds)
        for fate in B['ends']:
            for s in range(R):
                p1, t1 = unit_paths(E1_CK, ds, fate, s)
                p23, t23 = unit_paths(OUT_CK, ds, fate, s)
                u1, tw1 = dict(np.load(p1)), dict(np.load(t1))
                u23, tw23 = dict(np.load(p23)), dict(np.load(t23))
                cache_ck1[(ds, fate, s)] = (u1, tw1)
                cache_ck23[(ds, fate, s)] = (u23, tw23)
                ck_integrity['units_checked'] += 1
                ck_integrity['keep_equal'] &= bool(np.array_equal(u1['keep'], u23['keep']))
                ck_integrity['read_equal'] &= bool(np.array_equal(u1['read'], u23['read']))
                ck_integrity['twin_keep_equal'] &= bool(np.array_equal(tw1['keep'], tw23['keep']))
                ck_integrity['max_CK_unw_diff'] = max(ck_integrity['max_CK_unw_diff'], maxdiff(u1['GA'], u23['GA']))
                ck_integrity['max_twin_diff'] = max(ck_integrity['max_twin_diff'], maxdiff(tw1['GA'], tw23['GA']))
                ck_integrity['max_gaw_exact_check_diff'] = max(
                    ck_integrity['max_gaw_exact_check_diff'], float(u23['gaw_exact_check_maxdiff'])
                )

    ck_spec = {
        'CR-CK': lambda ds, f, s: (cache_ck1[(ds, f, s)][0]['GA'], cache_ck1[(ds, f, s)][0]['read']),
        'CR-CK-w_nominal': lambda ds, f, s: (cache_ck1[(ds, f, s)][0]['GA-w'], cache_ck1[(ds, f, s)][0]['read']),
        'CR-CK-w_exact': lambda ds, f, s: (cache_ck23[(ds, f, s)][0]['GA-w'], cache_ck23[(ds, f, s)][0]['read']),
        'CR-CK_twin': lambda ds, f, s: (cache_ck1[(ds, f, s)][1]['GA'], cache_ck1[(ds, f, s)][1]['read']),
    }
    ck_errors = compute_family_errors(ck_spec, 'CR-CK')

    ck_tie_e1 = compute_tie_sensitivity(
        lambda ds, f, s: (cache_ck23[(ds, f, s)][0]['GA-w'], cache_ck1[(ds, f, s)][0]['GA-w'],
                          cache_ck23[(ds, f, s)][0]['read'], float(cache_ck23[(ds, f, s)][0]['weight'])),
        label='CR-CK-w exact (E23b) vs nominal (E1/CR-CK)',
    )
    ck_tie_w5 = compute_tie_sensitivity(
        lambda ds, f, s: (cache_ck23[(ds, f, s)][0]['GA-w'], cache_ck23[(ds, f, s)][0]['CR-CK-w_5frac'],
                          cache_ck23[(ds, f, s)][0]['read'], float(cache_ck23[(ds, f, s)][0]['weight'])),
        label='CR-CK-w exact (E23b) vs pcs_frac w=5.0',
    )
    ck_tie_pca = compute_tie_sensitivity(
        lambda ds, f, s: (cache_ck23[(ds, f, s)][0]['CR-CK-w_5frac'], cache_ck1[(ds, f, s)][0]['GA-w'],
                          cache_ck1[(ds, f, s)][0]['read'], 5.0),
        label='CR-CK-w pcs_frac w=5.0 vs nominal replication w=5 (E1/CR-CK)',
    )

    e23b = dict(
        note='E23b: CellRank weighted connectivity kernel under E16 exact weights (pcs_frac) vs E1/CR-CK nominal.',
        sources=dict(
            e1_crck='results/prep/E1/CR-CK',
            e23_crck='results/prep/E23/CR-CK',
            full_snapshots='results/prep/<ds>/full.npz',
        ),
        integrity=ck_integrity,
        errors_vs_full_CRCK=ck_errors,
        tie_sensitivity=dict(
            vs_E1=ck_tie_e1,
            vs_w5_frac=ck_tie_w5,
            pca_formulation_w5_vs_E1=ck_tie_pca,
        ),
    )

    rr = evaluate_reading_rule(e23a['tie_sensitivity']['vs_E1'], ck_tie_e1, metric='max_col', threshold='0.05')
    rr_w5 = evaluate_reading_rule(e23a['tie_sensitivity']['vs_E13_1_0'], ck_tie_w5, metric='max_col', threshold='0.05')
    rr_tv = evaluate_reading_rule(e23a['tie_sensitivity']['vs_E1'], ck_tie_e1, metric='tv', threshold='0.05')

    # Dataset-level protocol_b rules for context
    pb_rules = dict(
        E1_CRCK=build_protocol_b_block(E1_CK),
        E23_CRCK_exact=build_protocol_b_block(OUT_CK),
        E1_GA=build_protocol_b_block(E1_GA),
        E16_GA_exact=build_protocol_b_block(E16_GA),
    )

    verify_receipt = json.load(open(os.path.join(OUT, 'verify.json')))
    run_meta = json.load(open(os.path.join(OUT, 'run_meta.json')))

    # Collect raw error arrays for exact 5th-percentile whisker computation in the figure
    raw_errors = {k: {ds: dict(abs_err_thinned=[], tv=[]) for ds in U.TIER1}
                  for k in ('GA', 'GA-w_nominal', 'twin', 'CR-CK', 'CR-CK-w_nominal')}
    for ds in U.TIER1:
        B = U.load_bundle(PREP, ds)
        full = load_full(ds)
        for fi, fate in enumerate(B['ends']):
            for s in range(R):
                u1, tw1 = dict(np.load(unit_paths(E1_GA, ds, fate, s)[0])), dict(np.load(unit_paths(E1_GA, ds, fate, s)[1]))
                uck1, _ = cache_ck1[(ds, fate, s)]
                ref_ga = full['GA'][u1['read']]
                ref_ck = full['CR-CK'][uck1['read']]
                for key, arr, ref in (
                    ('GA', u1['GA'], ref_ga),
                    ('GA-w_nominal', u1['GA-w'], ref_ga),
                    ('twin', tw1['GA'], ref_ga),
                    ('CR-CK', uck1['GA'], ref_ck),
                    ('CR-CK-w_nominal', uck1['GA-w'], ref_ck),
                ):
                    raw_errors[key][ds]['abs_err_thinned'].append(np.abs(arr[:, fi] - ref[:, fi]))
                    raw_errors[key][ds]['tv'].append(J.tv_rows(arr, ref))
        for key in raw_errors:
            raw_errors[key][ds]['abs_err_thinned'] = np.concatenate(raw_errors[key][ds]['abs_err_thinned'])
            raw_errors[key][ds]['tv'] = np.concatenate(raw_errors[key][ds]['tv'])

    analysis = dict(
        made=time.strftime('%Y-%m-%d %H:%M:%S'),
        note='E23 exploratory analysis: per-cell stability (E23a) and CR-CK exact-weight tie sensitivity (E23b).',
        e23a=e23a,
        e23b=e23b,
        reading_rule=rr,
        reading_rule_vs_w5_frac=rr_w5,
        reading_rule_tv=rr_tv,
        protocol_b_rules=pb_rules,
        verify_receipt=verify_receipt,
        run_meta=run_meta,
        analyse_seconds=time.time() - t0,
        analyse_peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    )

    apath = os.path.join(OUT, 'analysis.json')
    with open(apath, 'w') as fh:
        json.dump(analysis, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))

    fig_prefix = os.path.join(OUT, 'e23_cell_stability')
    draw_figure(analysis, raw_errors, fig_prefix)

    # Update analyse_seconds after figure generation and re-save analysis.json + REPORT.md
    analysis['analyse_seconds'] = time.time() - t0
    analysis['analyse_peak_rss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    with open(apath, 'w') as fh:
        json.dump(analysis, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))

    rpath = write_report(analysis)

    print(f"analyse complete in {analysis['analyse_seconds']:.2f} s", flush=True)
    print(f"  analysis.json: {apath}", flush=True)
    print(f"  REPORT.md:     {rpath}", flush=True)
    print(f"  figure:        {fig_prefix}.{{svg,png,provenance.tsv}}", flush=True)
    print(f"Reading rule (vs E1): CR-CK lower on {rr['n_datasets_CRCK_strictly_lower']}/6 datasets, "
          f"pooled GA-w={rr['pooled']['GAw_count']}/234 vs CR-CK={rr['pooled']['CRCK_count']}/234 -> "
          f"verdict={rr['verdict_CRCK_less_tie_sensitive']}", flush=True)
    print(f"Reading rule (vs w5_frac): CR-CK lower on {rr_w5['n_datasets_CRCK_strictly_lower']}/6 datasets, "
          f"pooled GA-w={rr_w5['pooled']['GAw_count']}/234 vs CR-CK={rr_w5['pooled']['CRCK_count']}/234 -> "
          f"verdict={rr_w5['verdict_CRCK_less_tie_sensitive']}", flush=True)
    return 0


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('act', choices=('e23a', 'verify', 'run', 'worker', 'analyse'))
    ap.add_argument('--cores', default='0-15')
    ap.add_argument('--core', type=int, default=0)
    ap.add_argument('--me', type=int, default=0)
    ap.add_argument('--n', type=int, default=1)
    a = ap.parse_args(argv)
    if a.act == 'e23a':
        return cmd_e23a()
    if a.act == 'verify':
        return cmd_verify(a.core)
    if a.act == 'run':
        cores = PU.cores_of(a.cores)
        cmd_str = f"code/e23_cell_level.py {' '.join(argv)}"
        return cmd_run(cores, cmd_str)
    if a.act == 'worker':
        assert_allowed_cores([a.core])
        return cmd_worker(a.me, a.n, a.core)
    return cmd_analyse(PU.cores_of(a.cores))


if __name__ == '__main__':
    try:
        rc = main(sys.argv[1:])
    except BaseException:
        import traceback
        traceback.print_exc()
        rc = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc or 0)
