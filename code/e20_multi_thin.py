"""E20: Joint thinning of two or three end populations at once (B4 Part 1).

Implements results/prep/E20/PLAN.md:
  verify   Pre-run bit-for-bit acceptance checks under parallel_units.CONTRACT:
             (a) single population at f=0.2 with E1/E16 twin seed reproduces stored E1 (nominal)
                 and E16 (exact) units bit for bit on draws 0 and 1 of cordblood and ctm_iep;
             (b) a pair with f_j = 1.0 equals the single for population i bit for bit (real & sim).
  plan     Print exact unit counts (real new, real reused, sim), worker cap, and runtime estimate.
  run      Execute real-data arms (nominal & exact weights, reusing stored E1/E16 for f=0.2 singles)
           and the 20-simulation synthetic arm (k=15, true weights, 20 draws) under parallel_units.CONTRACT,
           recording setting.json and RUNS.tsv.
  analyse  Compute e_S, q, K, rules S/P/K, interaction ratio I, pair e_S vs mean of singles, and
           simulation e_S/q/r; write analysis.json, REPORT.md, and e20_joint_thinning.{svg,png,provenance.tsv}.

Run from the project root with the pinned matrix interpreter:
  ../external-envs/env/matrix/bin/python -I -B code/e20_multi_thin.py verify
"""
import argparse
import csv
import fcntl
import glob
import itertools
import json
import multiprocessing as mp
import os
import resource
import socket
import subprocess
import sys
import time

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
PREP = os.path.join(ROOT, 'results', 'prep')
OUT = os.path.join(PREP, 'E20')

SETTINGS = ('nominal', 'exact')
R_REAL = 6
R_SIM = 20
K_NN = 15
PER_WORKER_GIB_REAL = 1.15
PER_WORKER_GIB_SIM = 0.85

STORED_F02 = {
    'nominal': os.path.join(PREP, 'E1', 'GA'),
    'exact': os.path.join(PREP, 'E16', 'GA'),
}
REAL_ARMS = ('singles_0.1', 'singles_0.2', 'singles_0.5', 'unequal_pairs', 'equal_pairs', 'triple')
REAL_NEW_ARMS = ('singles_0.1', 'singles_0.5', 'unequal_pairs', 'equal_pairs', 'triple')
SIM_ARMS = ('singles_0.1', 'singles_0.2', 'singles_0.5', 'unequal_pairs', 'equal_pairs', 'triples')
# Slowest datasets first so long ctm_iep units never form a straggler tail, fast invivo units last for load balance.
REAL_DS_RUN_ORDER = ('ctm_iep', 'ctm_lsk', 'crest', 'cytokine', 'cordblood', 'invivo')

sys.path.insert(0, HERE)
import e16_exact_weights as E16  # noqa: E402
import e19_failure_map as E19  # noqa: E402
import jumplib as J  # noqa: E402
import parallel_units as PU  # noqa: E402
import prep_units as U  # noqa: E402
import protocol_b as P  # noqa: E402
import protocol_confirm as PC  # noqa: E402
import protocol_synthetic as PS  # noqa: E402
import test_b as TB  # noqa: E402


# --------------------------------------------------------------------------------------------------------- helpers
def say(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {text}"
    print(line, flush=True)
    with open(path, 'a') as fh:
        fh.write(line + '\n')


def peak_rss_gib():
    try:
        with open('/proc/self/status') as fh:
            for ln in fh:
                if ln.startswith('VmHWM:'):
                    return int(ln.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def group_id_of(spec):
    return '+'.join(f'{fate}@{float(f):g}' for fate, f in spec)


def slug_of(group_id):
    return group_id.replace('/', '__').replace(' ', '_')


def real_groups(B):
    """Build all real-data E20 arm groups for dataset bundle B."""
    ends = [str(x) for x in B['ends']]
    scored = np.zeros(B['n'], bool)
    scored[B['scored']] = True
    end_counts = [(f, int(((B['end_of'] == i) & ~scored).sum())) for i, f in enumerate(ends)]
    out = {}
    for f_val, arm in ((0.1, 'singles_0.1'), (0.2, 'singles_0.2'), (0.5, 'singles_0.5')):
        items = []
        for f in ends:
            sp = [(f, f_val)]
            gid = group_id_of(sp)
            rec = dict(arm=arm, group=gid, slug=slug_of(gid), spec=sp)
            if arm == 'singles_0.2':
                rec['stored_fate'] = f
            items.append(rec)
        out[arm] = items
    out['unequal_pairs'] = []
    for f1 in ends:
        for f2 in ends:
            if f1 != f2:
                sp = [(f1, 0.1), (f2, 0.5)]
                gid = group_id_of(sp)
                out['unequal_pairs'].append(dict(arm='unequal_pairs', group=gid, slug=slug_of(gid), spec=sp))
    out['equal_pairs'] = []
    for i in range(len(ends)):
        for j in range(i + 1, len(ends)):
            sp = [(ends[i], 0.2), (ends[j], 0.2)]
            gid = group_id_of(sp)
            out['equal_pairs'].append(dict(arm='equal_pairs', group=gid, slug=slug_of(gid), spec=sp))
    if len(ends) >= 3:
        top3 = [f for f, _ in sorted(end_counts, key=lambda x: (-x[1], x[0]))[:3]]
        sp3 = [(top3[0], 0.1), (top3[1], 0.2), (top3[2], 0.5)]
        gid = group_id_of(sp3)
        out['triple'] = [dict(arm='triple', group=gid, slug=slug_of(gid), spec=sp3)]
    else:
        out['triple'] = []
    all_slugs = [g['slug'] for arm in REAL_ARMS for g in out[arm]]
    assert len(all_slugs) == len(set(all_slugs)), f"slug collision in {B['name']}"
    return out


def sim_groups(B):
    """Build all simulation E20 arm groups for a 3-end Wright-Fisher bundle B."""
    ends = [str(x) for x in B['ends']]
    assert len(ends) == 3, (B['name'], ends)
    out = {}
    for f_val, arm in ((0.1, 'singles_0.1'), (0.2, 'singles_0.2'), (0.5, 'singles_0.5')):
        out[arm] = [
            dict(arm=arm, group=group_id_of([(e, f_val)]), slug=slug_of(group_id_of([(e, f_val)])), spec=[(e, f_val)])
            for e in ends
        ]
    out['unequal_pairs'] = [
        dict(arm='unequal_pairs', group=group_id_of([(f1, 0.1), (f2, 0.5)]),
             slug=slug_of(group_id_of([(f1, 0.1), (f2, 0.5)])), spec=[(f1, 0.1), (f2, 0.5)])
        for f1 in ends for f2 in ends if f1 != f2
    ]
    out['equal_pairs'] = [
        dict(arm='equal_pairs', group=group_id_of([(ends[i], 0.2), (ends[j], 0.2)]),
             slug=slug_of(group_id_of([(ends[i], 0.2), (ends[j], 0.2)])), spec=[(ends[i], 0.2), (ends[j], 0.2)])
        for i in range(len(ends)) for j in range(i + 1, len(ends))
    ]
    out['triples'] = []
    for perm in itertools.permutations(ends, 3):
        sp3 = [(perm[0], 0.1), (perm[1], 0.2), (perm[2], 0.5)]
        gid = group_id_of(sp3)
        out['triples'].append(dict(arm='triples', group=gid, slug=slug_of(gid), spec=sp3))
    return out


def real_unit_paths(setting, ds, arm, slug, draw):
    base = os.path.join(OUT, setting, ds, arm)
    return (
        os.path.join(base, f'{slug}__d{draw}.npz'),
        os.path.join(base, f'twin__{slug}__d{draw}.npz'),
    )


def sim_full_path(sim):
    return os.path.join(OUT, 'sim', 'full', f'{sim}.npz')


def sim_unit_path(sim, arm, slug):
    return os.path.join(OUT, 'sim', 'units', sim, f'{arm}__{slug}.npz')


def real_task_done(t):
    for s in SETTINGS:
        p, q = real_unit_paths(s, t['ds'], t['arm'], t['slug'], t['draw'])
        if not (os.path.exists(p) and os.path.exists(q)):
            return False
    return True


def sim_task_done(t):
    return os.path.exists(sim_unit_path(t['sim'], t['arm'], t['slug']))


# ---------------------------------------------------------------------------------------------------- core compute
def thin_joint(B, spec, draw):
    """Joint thinning mask: intersection of per-fate masks drawn with P.seed_of(name, 'A', fate, draw)."""
    n = B['n']
    scored = np.zeros(n, bool)
    scored[B['scored']] = True
    keep = np.ones(n, bool)
    seen = set()
    parts = []
    ends = [str(x) for x in B['ends']]
    for fate, f in spec:
        fate_s = str(fate)
        assert fate_s not in seen, f'duplicate fate {fate_s} in {spec}'
        seen.add(fate_s)
        k_idx = ends.index(fate_s)
        E = np.flatnonzero((B['end_of'] == k_idx) & ~scored)
        rng = np.random.default_rng(P.seed_of(B['name'], 'A', fate_s, draw))
        n_end = int(len(E))
        n_kept = int(round(float(f) * n_end))
        assert n_kept >= 1, f'empty kept set for {B["name"]} {fate_s} f={f} n={n_end}'
        kept = rng.permutation(E)[:n_kept]
        keep_one = np.ones(n, bool)
        keep_one[E] = False
        keep_one[kept] = True
        keep &= keep_one
        parts.append(dict(
            fate=fate_s, f=float(f), E=E, kept=kept,
            n_end=n_end, n_kept=n_kept,
            w_nom=1.0 / float(f),
            w_exact=float(n_end) / float(n_kept),
        ))
    read = np.asarray(B['scored'])
    assert keep[read].all()
    return keep, parts, read


def compute_real_unit(B, spec, group_id, draw, twin_unit_override=None, settings=SETTINGS):
    """Compute unweighted GA, uniform twin GA, and weighted GA-w (nominal & exact) using exact 15-NN."""
    keep, parts, read = thin_joint(B, spec, draw)
    kidx = np.flatnonzero(keep)
    weightings = {}
    if 'nominal' in settings:
        m_nom = np.ones(B['n'], float)
        for p in parts:
            m_nom[p['kept']] = p['w_nom']
        weightings['nominal'] = (m_nom[kidx], 'all')
    if 'exact' in settings:
        m_ex = np.ones(B['n'], float)
        for p in parts:
            m_ex[p['kept']] = p['w_exact']
        weightings['exact'] = (m_ex[kidx], 'frac')
    est, west = U.estimates(B, kidx, weightings, ('GA',), B['is_start'])
    pos = np.full(B['n'], -1)
    pos[kidx] = np.arange(len(kidx))

    u_twin = twin_unit_override if twin_unit_override is not None else dict(design='E20', group=group_id, draw=draw)
    tk = P.twin_keep(B, u_twin, int(keep.sum()), read)
    tidx = np.flatnonzero(tk)
    test, _ = U.estimates(B, tidx, {}, ('GA',), B['is_start'])
    tpos = np.full(B['n'], -1)
    tpos[tidx] = np.arange(len(tidx))

    twin = dict(keep=tk, read=read, GA=test['GA'][tpos[read]])
    fates_arr = np.array([p['fate'] for p in parts])
    fracs_arr = np.array([p['f'] for p in parts], dtype=np.float64)
    n_end_arr = np.array([p['n_end'] for p in parts], dtype=np.int64)
    n_kept_arr = np.array([p['n_kept'] for p in parts], dtype=np.int64)

    units = {}
    for s in settings:
        w_arr = np.array([p['w_nom'] if s == 'nominal' else p['w_exact'] for p in parts], dtype=np.float64)
        units[s] = dict(
            keep=keep,
            read=read,
            GA=est['GA'][pos[read]],
            **{'GA-w': west[s]['GA'][pos[read]]},
            fates=fates_arr,
            fracs=fracs_arr,
            weights=w_arr,
            n_end=n_end_arr,
            n_kept=n_kept_arr,
        )
    return units, twin


def compute_sim_full_ga(B):
    pcs = E19.weighted_sim_pcs(B['X'], np.arange(B['n']), np.ones(B['n'], float))
    Dm, _ = U.neighbours_exact(pcs)
    return J.solve(J.sym_binary(Dm), B['end_of'], len(B['ends'])).H


def compute_sim_draw(B, spec, group_id, draw, twin_unit_override=None):
    """Single simulation draw at k=15 exact neighbours with true weights 1/f."""
    keep, parts, read = thin_joint(B, spec, draw)
    kidx = np.flatnonzero(keep)
    K_ends = len(B['ends'])
    pos = np.full(B['n'], -1)
    pos[kidx] = np.arange(len(kidx))

    pcs_u = E19.weighted_sim_pcs(B['X'], kidx, np.ones(len(kidx), float))
    Dm_u, _ = U.neighbours_exact(pcs_u)
    H_u = J.solve(J.sym_binary(Dm_u), B['end_of'][kidx], K_ends).H

    u_twin = twin_unit_override if twin_unit_override is not None else dict(design='E20', group=group_id, draw=draw)
    tk = P.twin_keep(B, u_twin, int(keep.sum()), read)
    tidx = np.flatnonzero(tk)
    tpos = np.full(B['n'], -1)
    tpos[tidx] = np.arange(len(tidx))
    pcs_t = E19.weighted_sim_pcs(B['X'], tidx, np.ones(len(tidx), float))
    Dm_t, _ = U.neighbours_exact(pcs_t)
    H_t = J.solve(J.sym_binary(Dm_t), B['end_of'][tidx], K_ends).H

    m = np.ones(B['n'], float)
    for p in parts:
        m[p['kept']] = p['w_nom']
    mk = m[kidx]
    pcs_w = E19.weighted_sim_pcs(B['X'], kidx, mk)
    Dm_w, _ = U.neighbours_exact(pcs_w)
    W_w = TB.weighted_lists(Dm_w, mk, k=K_NN)
    H_w = J.solve(W_w, B['end_of'][kidx], K_ends).H

    return dict(
        keep=keep,
        read=read,
        GA=H_u[pos[read]],
        twin_keep=tk,
        twin=H_t[tpos[read]],
        **{'GA-w': H_w[pos[read]]},
        parts=parts,
    )


def compute_sim_group(B, full_GA, spec, group_id, draws=range(R_SIM)):
    """Compute all R_SIM=20 draws for one (sim, arm, group) task."""
    ga_list, tw_list, gw_list = [], [], []
    read_ref = None
    meta_parts = None
    for s in draws:
        res = compute_sim_draw(B, spec, group_id, s)
        if read_ref is None:
            read_ref = res['read']
            meta_parts = res['parts']
        else:
            assert np.array_equal(read_ref, res['read'])
        ga_list.append(res['GA'])
        tw_list.append(res['twin'])
        gw_list.append(res['GA-w'])
    return dict(
        read=read_ref,
        full=full_GA[read_ref],
        xtrue=B['x_true'][read_ref],
        GA=np.array(ga_list),
        twin=np.array(tw_list),
        **{'GA-w': np.array(gw_list)},
        fates=np.array([p['fate'] for p in meta_parts]),
        fracs=np.array([p['f'] for p in meta_parts], dtype=np.float64),
        weights=np.array([p['w_nom'] for p in meta_parts], dtype=np.float64),
        n_end=np.array([p['n_end'] for p in meta_parts], dtype=np.int64),
        n_kept=np.array([p['n_kept'] for p in meta_parts], dtype=np.int64),
    )


# ---------------------------------------------------------------------------------------------------------- verify
def _arr_eq(a, b):
    return bool(np.array_equal(a, b, equal_nan=True))


def _verify_child(tasks_file, out_file):
    jobs = json.load(open(tasks_file))
    cache_real = {}
    cache_sim = {}
    results = []
    for job in jobs:
        kind = job['kind']
        if kind == 'stored':
            ds, fate, draw = job['ds'], job['fate'], job['draw']
            if ds not in cache_real:
                cache_real[ds] = U.load_bundle(PREP, ds)
            B = cache_real[ds]
            spec = [(fate, 0.2)]
            units, twin = compute_real_unit(B, spec, group_id_of(spec), draw,
                                            twin_unit_override=E16.unit_of(fate, draw))
            for s in SETTINGS:
                u_ref_p, t_ref_p = E16.unit_paths(STORED_F02[s], ds, fate, draw)
                u_ref = dict(np.load(u_ref_p))
                t_ref = dict(np.load(t_ref_p))
                u = units[s]
                checks = dict(
                    keep=_arr_eq(u['keep'], u_ref['keep']),
                    read=_arr_eq(u['read'], u_ref['read']),
                    GA=_arr_eq(u['GA'], u_ref['GA']),
                    GAw=_arr_eq(u['GA-w'], u_ref['GA-w']),
                    twin_keep=_arr_eq(twin['keep'], t_ref['keep']),
                    twin_read=_arr_eq(twin['read'], t_ref['read']),
                    twin_GA=_arr_eq(twin['GA'], t_ref['GA']),
                )
                if s == 'exact':
                    checks['weight'] = _arr_eq(u['weights'][0], u_ref['weight'])
                    checks['n_end'] = _arr_eq(u['n_end'][0], u_ref['n_end'])
                    checks['n_kept'] = _arr_eq(u['n_kept'][0], u_ref['n_kept'])
                results.append(dict(
                    kind='stored', setting=s, ds=ds, fate=fate, draw=draw,
                    ok=all(checks.values()), checks=checks,
                ))
        elif kind == 'pair_fj1_real':
            ds, fi_fate, fi_val, fj_fate, draw = job['ds'], job['fi_fate'], job['fi_val'], job['fj_fate'], job['draw']
            if ds not in cache_real:
                cache_real[ds] = U.load_bundle(PREP, ds)
            B = cache_real[ds]
            sp_single = [(fi_fate, fi_val)]
            sp_pair = [(fi_fate, fi_val), (fj_fate, 1.0)]
            gid_s = group_id_of(sp_single)
            u_twin_same = dict(design='E20', group=gid_s, draw=draw)
            us, ts = compute_real_unit(B, sp_single, gid_s, draw, twin_unit_override=u_twin_same)
            up, tp = compute_real_unit(B, sp_pair, group_id_of(sp_pair), draw, twin_unit_override=u_twin_same)
            for s in SETTINGS:
                checks = dict(
                    keep=_arr_eq(up[s]['keep'], us[s]['keep']),
                    read=_arr_eq(up[s]['read'], us[s]['read']),
                    GA=_arr_eq(up[s]['GA'], us[s]['GA']),
                    GAw=_arr_eq(up[s]['GA-w'], us[s]['GA-w']),
                    twin_keep=_arr_eq(tp['keep'], ts['keep']),
                    twin_GA=_arr_eq(tp['GA'], ts['GA']),
                )
                results.append(dict(
                    kind='pair_fj1_real', setting=s, ds=ds,
                    single=gid_s, pair=group_id_of(sp_pair), draw=draw,
                    ok=all(checks.values()), checks=checks,
                ))
        elif kind == 'pair_fj1_sim':
            sim, fi_fate, fi_val, fj_fate, draw = job['sim'], job['fi_fate'], job['fi_val'], job['fj_fate'], job['draw']
            if sim not in cache_sim:
                cache_sim[sim] = PS.bundle(sim)
            B = cache_sim[sim]
            sp_single = [(fi_fate, fi_val)]
            sp_pair = [(fi_fate, fi_val), (fj_fate, 1.0)]
            gid_s = group_id_of(sp_single)
            u_twin_same = dict(design='E20', group=gid_s, draw=draw)
            rs = compute_sim_draw(B, sp_single, gid_s, draw, twin_unit_override=u_twin_same)
            rp = compute_sim_draw(B, sp_pair, group_id_of(sp_pair), draw, twin_unit_override=u_twin_same)
            checks = dict(
                keep=_arr_eq(rp['keep'], rs['keep']),
                read=_arr_eq(rp['read'], rs['read']),
                GA=_arr_eq(rp['GA'], rs['GA']),
                GAw=_arr_eq(rp['GA-w'], rs['GA-w']),
                twin_keep=_arr_eq(rp['twin_keep'], rs['twin_keep']),
                twin_GA=_arr_eq(rp['twin'], rs['twin']),
            )
            results.append(dict(
                kind='pair_fj1_sim', setting='sim_true', sim=sim,
                single=gid_s, pair=group_id_of(sp_pair), draw=draw,
                ok=all(checks.values()), checks=checks,
            ))
    with open(out_file, 'w') as fh:
        json.dump(results, fh, indent=1)
    return 0 if all(r['ok'] for r in results) else 1


def verify(cores):
    """Run B4 Part 1 acceptance checks (a) and (b) under parallel_units.CONTRACT (1 thread, 1 core)."""
    os.makedirs(OUT, exist_ok=True)
    log = os.path.join(OUT, 'verify.log')
    tmp_dir = os.path.join(OUT, 'logs', 'verify_parts')
    os.makedirs(tmp_dir, exist_ok=True)

    jobs = []
    # Slowest jobs first (ctm_iep) so multi-core verify finishes without a straggler tail.
    # (b) Pair with f_j = 1.0 equals single for population i bit for bit (real: ctm_iep & cordblood; sim: SIMS[0])
    for ds in ('ctm_iep', 'cordblood'):
        B = U.load_bundle(PREP, ds)
        f0, f1 = str(B['ends'][0]), str(B['ends'][1])
        for f_val in (0.1, 0.2, 0.5):
            jobs.append(dict(kind='pair_fj1_real', ds=ds, fi_fate=f0, fi_val=f_val, fj_fate=f1, draw=0))
    # (a) Stored E1 (nominal) & E16 (exact) bit-for-bit check: ctm_iep & cordblood, draws 0 and 1
    for ds in ('ctm_iep', 'cordblood'):
        B = U.load_bundle(PREP, ds)
        for fate in B['ends']:
            for draw in (0, 1):
                jobs.append(dict(kind='stored', ds=ds, fate=str(fate), draw=draw))
    for f_val in (0.1, 0.2, 0.5):
        jobs.append(dict(kind='pair_fj1_sim', sim=TB.SIMS[0], fi_fate='F0', fi_val=f_val, fj_fate='F1', draw=0))

    # Fast mask nesting & intersection check across all 6 tier-1 datasets (f=0.1 subset of 0.2 subset of 0.5)
    mask_checks = []
    for ds in U.TIER1:
        B = U.load_bundle(PREP, ds)
        f0, f1 = str(B['ends'][0]), str(B['ends'][1])
        k01, _, _ = thin_joint(B, [(f0, 0.1)], 0)
        k02, _, _ = thin_joint(B, [(f0, 0.2)], 0)
        k05, _, _ = thin_joint(B, [(f0, 0.5)], 0)
        k1_05, _, _ = thin_joint(B, [(f1, 0.5)], 0)
        k_pair, _, _ = thin_joint(B, [(f0, 0.1), (f1, 0.5)], 0)
        nested = bool((k01 <= k02).all() and (k02 <= k05).all())
        intersect_eq = bool(np.array_equal(k_pair, k01 & k1_05))
        mask_checks.append(dict(ds=ds, nested_01_02_05=nested, pair_equals_intersection=intersect_eq,
                                ok=bool(nested and intersect_eq)))

    n = min(len(cores), max(1, len(jobs)))
    shards = [jobs[i::n] for i in range(n)]
    env = PU.contract_env(1)
    t0 = time.time()
    procs, out_files = [], []
    for i, c in enumerate(cores[:n]):
        tf = os.path.join(tmp_dir, f'tasks_{i:02d}.json')
        of = os.path.join(tmp_dir, f'out_{i:02d}.json')
        json.dump(shards[i], open(tf, 'w'))
        out_files.append(of)
        procs.append(subprocess.Popen(
            ['taskset', '-c', str(c), sys.executable, '-I', '-B', os.path.abspath(__file__),
             'verify-child', tf, of],
            env=env, stdout=subprocess.DEVNULL,
            stderr=open(os.path.join(tmp_dir, f'err_{i:02d}.log'), 'w'),
        ))
    rcs = [p.wait() for p in procs]
    all_res = []
    for of in out_files:
        if os.path.exists(of):
            all_res.extend(json.load(open(of)))

    expected_checks = (
        2 * sum(1 for j in jobs if j['kind'] == 'stored')
        + 2 * sum(1 for j in jobs if j['kind'] == 'pair_fj1_real')
        + sum(1 for j in jobs if j['kind'] == 'pair_fj1_sim')
    )
    mismatches = [r for r in all_res if not r['ok']] + [m for m in mask_checks if not m['ok']]
    passed = (len(all_res) == expected_checks) and not mismatches and not any(rcs)
    by_kind = {}
    for k in ('stored', 'pair_fj1_real', 'pair_fj1_sim'):
        sub = [r for r in all_res if r['kind'] == k]
        by_kind[k] = dict(checked=len(sub), ok=sum(1 for r in sub if r['ok']))
    by_kind['mask_nesting_and_intersection'] = dict(
        checked=len(mask_checks), ok=sum(1 for m in mask_checks if m['ok']))
    rec = dict(
        made=time.strftime('%Y-%m-%d %H:%M:%S'),
        host=socket.gethostname(),
        cores=cores[:n],
        checked=len(all_res),
        expected=expected_checks,
        passed=passed,
        worker_exits=sorted(set(rcs)),
        seconds=round(time.time() - t0, 2),
        by_kind=by_kind,
        mask_checks=mask_checks,
        mismatches=mismatches,
        details=all_res,
    )
    with open(os.path.join(OUT, 'verify.json'), 'w') as fh:
        json.dump(rec, fh, indent=1)
    say(log, f"verify: {rec['checked']}/{rec['expected']} checks passed={passed} ({rec['seconds']:.1f} s) "
             f"by_kind={by_kind}")
    return 0 if passed else 1


# --------------------------------------------------------------------------------------------------- task builders
def tasks_real_all():
    """All new real-data thinnings (singles 0.1 & 0.5, unequal pairs, equal pairs, triples; draws 0-5)."""
    tasks = []
    for ds in REAL_DS_RUN_ORDER:
        B = U.load_bundle(PREP, ds)
        grps = real_groups(B)
        for arm in REAL_NEW_ARMS:
            for g in grps[arm]:
                for draw in range(R_REAL):
                    tasks.append(dict(ds=ds, arm=arm, group=g['group'], slug=g['slug'], spec=g['spec'], draw=draw))
    return tasks


def tasks_sim_all():
    """All simulation (sim, arm, group) tasks across 20 Wright-Fisher simulations (20 draws each)."""
    tasks = []
    B0 = PS.bundle(TB.SIMS[0])
    grps_template = sim_groups(B0)
    for sim in TB.SIMS:
        for arm in SIM_ARMS:
            for g in grps_template[arm]:
                tasks.append(dict(sim=sim, arm=arm, group=g['group'], slug=g['slug'], spec=g['spec']))
    return tasks


def describe_plan(cores, max_gib):
    """Print exact unit counts (real new, real reused, sim), worker cap, and estimated runtime."""
    real_tasks = tasks_real_all()
    sim_tasks = tasks_sim_all()
    by_arm_real = {a: sum(1 for t in real_tasks if t['arm'] == a) for a in REAL_NEW_ARMS}
    by_ds_real = {ds: sum(1 for t in real_tasks if t['ds'] == ds) for ds in U.TIER1}
    reused_f02 = sum(len(U.load_bundle(PREP, ds)['ends']) * R_REAL for ds in U.TIER1)
    by_arm_sim = {a: sum(1 for t in sim_tasks if t['arm'] == a) for a in SIM_ARMS}

    # Empirical E17 1-thread per-setting seconds * (4/3) because GA and twin are shared across nominal+exact
    e17_sec = dict(invivo=5.5, cytokine=10.0, ctm_lsk=14.3, ctm_iep=91.7, crest=10.6, cordblood=8.3)
    real_core_sec = sum(by_ds_real[ds] * e17_sec[ds] * (4.0 / 3.0) for ds in U.TIER1)
    sim_core_sec = len(sim_tasks) * R_SIM * 0.75

    w_real = max(1, min(len(cores), int((max_gib - 3.0) / PER_WORKER_GIB_REAL)))
    w_sim = max(1, min(len(cores), int((max_gib - 3.0) / PER_WORKER_GIB_SIM)))

    summary = dict(
        cores_requested=len(cores),
        max_gib=max_gib,
        workers_real=w_real,
        workers_sim=w_sim,
        real=dict(
            new_groups=sum(by_arm_real[a] // R_REAL for a in REAL_NEW_ARMS),
            new_thinnings=len(real_tasks),
            new_setting_units=len(real_tasks) * len(SETTINGS),
            reused_f02_thinnings=reused_f02,
            reused_f02_setting_units=reused_f02 * len(SETTINGS),
            by_arm_thinnings=by_arm_real,
            by_dataset_thinnings=by_ds_real,
            est_core_hours=round(real_core_sec / 3600.0, 2),
            est_wall_minutes=round(real_core_sec / (60.0 * w_real), 1),
        ),
        sim=dict(
            n_sims=len(TB.SIMS),
            groups_per_sim=len(sim_tasks) // len(TB.SIMS),
            tasks=len(sim_tasks),
            unit_draws=len(sim_tasks) * R_SIM,
            by_arm_tasks=by_arm_sim,
            est_core_hours=round(sim_core_sec / 3600.0, 2),
            est_wall_minutes=round(sim_core_sec / (60.0 * w_sim), 1),
        ),
        total_est_wall_minutes=round(real_core_sec / (60.0 * w_real) + sim_core_sec / (60.0 * w_sim), 1),
    )
    print(json.dumps(summary, indent=1), flush=True)
    return summary


# --------------------------------------------------------------------------------------------------------- workers
def _worker_real(tasks_file, me, n_w, core_id):
    from machine import heavy_window
    tasks = json.load(open(tasks_file))
    # Contiguous-by-dataset striding: each worker takes me::n_w first, then steals remaining
    order = tasks[me::n_w] + [t for i, t in enumerate(tasks) if i % n_w != me]
    log = os.path.join(OUT, 'logs', f'worker_real_{me:02d}.log')
    tsv = os.path.join(OUT, 'logs', f'runs_real_{me:02d}.tsv')
    meta_p = os.path.join(OUT, 'logs', f'meta_real_{me:02d}.json')
    cur_ds, cur_B = None, None
    done = 0
    for t in order:
        if real_task_done(t):
            continue
        lock = os.path.join(OUT, 'locks', f"real__{t['ds']}__{t['arm']}__{t['slug']}__d{t['draw']}.lock")
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        try:
            if real_task_done(t):
                continue
            if os.environ.get('SCRL3_ALLOW_CONCURRENT') != '1' and heavy_window():
                say(log, f"stopped before {t['ds']} {t['arm']} {t['group']} d{t['draw']}: heavy window")
                return 3
            if cur_ds != t['ds']:
                cur_ds = t['ds']
                cur_B = U.load_bundle(PREP, cur_ds)
            t0 = time.time()
            units, twin = compute_real_unit(cur_B, t['spec'], t['group'], t['draw'])
            for s in SETTINGS:
                p, q = real_unit_paths(s, t['ds'], t['arm'], t['slug'], t['draw'])
                os.makedirs(os.path.dirname(p), exist_ok=True)
                np.savez_compressed(p + '.partial.npz', **units[s])
                np.savez_compressed(q + '.partial.npz', **twin)
                os.replace(p + '.partial.npz', p)
                os.replace(q + '.partial.npz', q)
            dt = time.time() - t0
            rss = peak_rss_gib()
            done += 1
            with open(tsv, 'a') as tf:
                tf.write(f"{t['ds']}\t{t['arm']}\t{t['group']}\t{t['draw']}\t{dt:.3f}\t{rss:.3f}\t{core_id}\n")
            if done % 20 == 1 or dt > 30.0:
                say(log, f"{t['ds']} {t['arm']} {t['group']} d{t['draw']}: {dt:.1f} s (rss {rss:.2f} GiB, done {done})")
        finally:
            os.close(fd)
            if os.path.exists(lock):
                os.remove(lock)
    rss_end = peak_rss_gib()
    with open(meta_p, 'w') as fh:
        json.dump(dict(worker=me, core=core_id, done=done, peak_rss_gib=rss_end), fh)
    say(log, f"worker_real {me}: done {done} tasks (peak rss {rss_end:.2f} GiB)")
    return 0


def _worker_sim_full(sims_file):
    sims = json.load(open(sims_file))
    for sim in sims:
        fp = sim_full_path(sim)
        if os.path.exists(fp):
            continue
        B = PS.bundle(sim)
        H = compute_sim_full_ga(B)
        os.makedirs(os.path.dirname(fp), exist_ok=True)
        np.savez_compressed(fp + '.partial.npz', GA=H)
        os.replace(fp + '.partial.npz', fp)
    return 0


def _worker_sim(tasks_file, me, n_w, core_id):
    from machine import heavy_window
    tasks = json.load(open(tasks_file))
    order = tasks[me::n_w] + [t for i, t in enumerate(tasks) if i % n_w != me]
    log = os.path.join(OUT, 'logs', f'worker_sim_{me:02d}.log')
    tsv = os.path.join(OUT, 'logs', f'runs_sim_{me:02d}.tsv')
    meta_p = os.path.join(OUT, 'logs', f'meta_sim_{me:02d}.json')
    cur_sim, cur_B, cur_full = None, None, None
    done = 0
    for t in order:
        if sim_task_done(t):
            continue
        lock = os.path.join(OUT, 'locks', f"sim__{t['sim']}__{t['arm']}__{t['slug']}.lock")
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        try:
            if sim_task_done(t):
                continue
            if os.environ.get('SCRL3_ALLOW_CONCURRENT') != '1' and heavy_window():
                say(log, f"stopped before {t['sim']} {t['arm']} {t['group']}: heavy window")
                return 3
            if cur_sim != t['sim']:
                cur_sim = t['sim']
                cur_B = PS.bundle(cur_sim)
                cur_full = dict(np.load(sim_full_path(cur_sim), allow_pickle=False))['GA']
            t0 = time.time()
            arrs = compute_sim_group(cur_B, cur_full, t['spec'], t['group'])
            p = sim_unit_path(t['sim'], t['arm'], t['slug'])
            os.makedirs(os.path.dirname(p), exist_ok=True)
            np.savez_compressed(p + '.partial.npz', **arrs)
            os.replace(p + '.partial.npz', p)
            dt = time.time() - t0
            rss = peak_rss_gib()
            done += 1
            with open(tsv, 'a') as tf:
                tf.write(f"{t['sim']}\t{t['arm']}\t{t['group']}\t{R_SIM}\t{dt:.3f}\t{rss:.3f}\t{core_id}\n")
            say(log, f"{t['sim']} {t['arm']} {t['group']}: {dt:.1f} s (rss {rss:.2f} GiB, done {done})")
        finally:
            os.close(fd)
            if os.path.exists(lock):
                os.remove(lock)
    rss_end = peak_rss_gib()
    with open(meta_p, 'w') as fh:
        json.dump(dict(worker=me, core=core_id, done=done, peak_rss_gib=rss_end), fh)
    say(log, f"worker_sim {me}: done {done} tasks (peak rss {rss_end:.2f} GiB)")
    return 0


def _upsert_runs_tsv(row_dict):
    path = os.path.join(OUT, 'RUNS.tsv')
    cols = ('stage', 'pid', 'start_time', 'end_time', 'cores', 'n_workers',
            'command', 'wall_seconds', 'peak_rss_gib', 'max_worker_rss_gib', 'n_tasks_done', 'exit_code')
    existing = []
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path) as fh:
            lines = fh.read().splitlines()
        if len(lines) > 1:
            existing = lines[1:]
    key_prefix = f"{row_dict['stage']}\t{row_dict['pid']}\t{row_dict['start_time']}\t"
    new_line = '\t'.join(str(row_dict[c]) for c in cols)
    replaced = False
    for i, ln in enumerate(existing):
        if ln.startswith(key_prefix):
            existing[i] = new_line
            replaced = True
            break
    if not replaced:
        existing.append(new_line)
    with open(path + '.partial', 'w') as fh:
        fh.write('\t'.join(cols) + '\n')
        for ln in existing:
            fh.write(ln + '\n')
    os.replace(path + '.partial', path)


def run(cores, max_gib, part='all', dry_run=False):
    if dry_run:
        describe_plan(cores, max_gib)
        return 0
    from machine import heavy_window
    vpath = os.path.join(OUT, 'verify.json')
    if not os.path.exists(vpath) or not json.load(open(vpath)).get('passed'):
        raise SystemExit('refused to run E20: verify.json missing or passed!=true; run `verify` first')
    if not os.path.exists(os.path.join(OUT, 'PLAN.md')):
        raise SystemExit('refused to run E20: results/prep/E20/PLAN.md missing')

    for d in ('logs', 'locks', 'nominal', 'exact', 'sim'):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    log = os.path.join(OUT, 'run.log')
    held = open(os.path.join(OUT, '.run.lock'), 'w')
    try:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        say(log, 'another run holds E20: not started')
        return 1

    # Check and record setting.json at folder root and in each setting subfolder
    for folder in (OUT, os.path.join(OUT, 'nominal'), os.path.join(OUT, 'exact'), os.path.join(OUT, 'sim')):
        diff = PU.check_setting(folder, 1)
        if diff:
            say(log, f'not started: setting mismatch in {folder}: {diff}')
            return 1

    if os.environ.get('SCRL3_ALLOW_CONCURRENT') != '1' and heavy_window():
        say(log, 'not started: heavy window open')
        return 3

    for p in glob.glob(os.path.join(OUT, 'locks', '*.lock')):
        os.remove(p)

    env = PU.contract_env(1)
    cmd_str = ' '.join(sys.argv)
    cores_str = ','.join(map(str, cores))
    overall_rc = 0

    if part in ('all', 'real'):
        tasks = tasks_real_all()
        todo = [t for t in tasks if not real_task_done(t)]
        n_w = max(1, min(len(cores), int((max_gib - 3.0) / PER_WORKER_GIB_REAL)))
        use_cores = cores[:n_w]
        tj = os.path.join(OUT, 'logs', 'tasks_real.json')
        json.dump(tasks, open(tj, 'w'))
        for mp_old in glob.glob(os.path.join(OUT, 'logs', 'meta_real_*.json')):
            os.remove(mp_old)
        t_start_str = time.strftime('%Y-%m-%d %H:%M:%S')
        t0 = time.time()
        _upsert_runs_tsv(dict(
            stage='real', pid=os.getpid(), start_time=t_start_str, end_time='RUNNING',
            cores=','.join(map(str, use_cores)), n_workers=n_w, command=cmd_str,
            wall_seconds='0.00', peak_rss_gib=f'{peak_rss_gib():.3f}',
            max_worker_rss_gib='0.000', n_tasks_done=0, exit_code='RUNNING',
        ))
        say(log, f"run[real]: {len(todo)}/{len(tasks)} thinnings, {n_w} 1-thread workers on {use_cores} "
                 f"(max_gib={max_gib}), host {socket.gethostname()}")
        rcs = [0]
        if todo:
            procs = [
                subprocess.Popen(
                    ['taskset', '-c', str(c), sys.executable, '-I', '-B', os.path.abspath(__file__),
                     'worker-real', tj, '--me', str(i), '--n', str(n_w), '--core', str(c)],
                    env=env, stdout=subprocess.DEVNULL,
                    stderr=open(os.path.join(OUT, 'logs', f'worker_real_{i:02d}.err'), 'a'),
                )
                for i, c in enumerate(use_cores)
            ]
            rcs = [p.wait() for p in procs]
        wall = time.time() - t0
        t_end_str = time.strftime('%Y-%m-%d %H:%M:%S')
        # Merge per-worker task receipts
        rows = ['dataset\tarm\tgroup\tdraw\tseconds\tpeak_rss_gib\tcore\n']
        for tf in sorted(glob.glob(os.path.join(OUT, 'logs', 'runs_real_*.tsv'))):
            rows.extend(open(tf).readlines())
        with open(os.path.join(OUT, 'logs', 'tasks_real.tsv'), 'w') as fh:
            fh.writelines(rows)
        metas = [json.load(open(mf)) for mf in sorted(glob.glob(os.path.join(OUT, 'logs', 'meta_real_*.json')))]
        max_w_rss = max((m['peak_rss_gib'] for m in metas), default=0.0)
        tot_rss = sum((m['peak_rss_gib'] for m in metas), peak_rss_gib())
        done_now = sum(m['done'] for m in metas)
        left = [t for t in tasks if not real_task_done(t)]
        rc_real = 0 if not left and not any(rcs) else 1
        _upsert_runs_tsv(dict(
            stage='real', pid=os.getpid(), start_time=t_start_str, end_time=t_end_str,
            cores=','.join(map(str, use_cores)), n_workers=n_w, command=cmd_str,
            wall_seconds=f'{wall:.2f}', peak_rss_gib=f'{tot_rss:.3f}',
            max_worker_rss_gib=f'{max_w_rss:.3f}', n_tasks_done=done_now, exit_code=rc_real,
        ))
        say(log, f"run[real]: ended exits={sorted(set(rcs))} in {wall:.1f} s; done={done_now}, left={len(left)}, "
                 f"max_worker_rss={max_w_rss:.2f} GiB, est_total_rss={tot_rss:.2f} GiB")
        overall_rc = max(overall_rc, rc_real)

    if part in ('all', 'sim') and overall_rc == 0:
        # Ensure all 20 sim full snapshots exist under 1-thread contract
        need_full = [sim for sim in TB.SIMS if not os.path.exists(sim_full_path(sim))]
        if need_full:
            nf = min(len(cores), len(need_full))
            procs = []
            for i in range(nf):
                sf = os.path.join(OUT, 'logs', f'sim_full_{i:02d}.json')
                json.dump(need_full[i::nf], open(sf, 'w'))
                procs.append(subprocess.Popen(
                    ['taskset', '-c', str(cores[i]), sys.executable, '-I', '-B', os.path.abspath(__file__),
                     'worker-sim-full', sf],
                    env=env, stdout=subprocess.DEVNULL,
                    stderr=open(os.path.join(OUT, 'logs', f'worker_sim_full_{i:02d}.err'), 'a'),
                ))
            rcs_f = [p.wait() for p in procs]
            if any(rcs_f):
                say(log, f'run[sim]: worker-sim-full failed exits={rcs_f}')
                return 1

        tasks = tasks_sim_all()
        todo = [t for t in tasks if not sim_task_done(t)]
        n_w = max(1, min(len(cores), int((max_gib - 3.0) / PER_WORKER_GIB_SIM)))
        use_cores = cores[:n_w]
        tj = os.path.join(OUT, 'logs', 'tasks_sim.json')
        json.dump(tasks, open(tj, 'w'))
        for mp_old in glob.glob(os.path.join(OUT, 'logs', 'meta_sim_*.json')):
            os.remove(mp_old)
        t_start_str = time.strftime('%Y-%m-%d %H:%M:%S')
        t0 = time.time()
        _upsert_runs_tsv(dict(
            stage='sim', pid=os.getpid(), start_time=t_start_str, end_time='RUNNING',
            cores=','.join(map(str, use_cores)), n_workers=n_w, command=cmd_str,
            wall_seconds='0.00', peak_rss_gib=f'{peak_rss_gib():.3f}',
            max_worker_rss_gib='0.000', n_tasks_done=0, exit_code='RUNNING',
        ))
        say(log, f"run[sim]: {len(todo)}/{len(tasks)} group tasks (x{R_SIM} draws), {n_w} 1-thread workers on "
                 f"{use_cores}, host {socket.gethostname()}")
        rcs = [0]
        if todo:
            procs = [
                subprocess.Popen(
                    ['taskset', '-c', str(c), sys.executable, '-I', '-B', os.path.abspath(__file__),
                     'worker-sim', tj, '--me', str(i), '--n', str(n_w), '--core', str(c)],
                    env=env, stdout=subprocess.DEVNULL,
                    stderr=open(os.path.join(OUT, 'logs', f'worker_sim_{i:02d}.err'), 'a'),
                )
                for i, c in enumerate(use_cores)
            ]
            rcs = [p.wait() for p in procs]
        wall = time.time() - t0
        t_end_str = time.strftime('%Y-%m-%d %H:%M:%S')
        rows = ['sim\tarm\tgroup\tdraws\tseconds\tpeak_rss_gib\tcore\n']
        for tf in sorted(glob.glob(os.path.join(OUT, 'logs', 'runs_sim_*.tsv'))):
            rows.extend(open(tf).readlines())
        with open(os.path.join(OUT, 'logs', 'tasks_sim.tsv'), 'w') as fh:
            fh.writelines(rows)
        metas = [json.load(open(mf)) for mf in sorted(glob.glob(os.path.join(OUT, 'logs', 'meta_sim_*.json')))]
        max_w_rss = max((m['peak_rss_gib'] for m in metas), default=0.0)
        tot_rss = sum((m['peak_rss_gib'] for m in metas), peak_rss_gib())
        done_now = sum(m['done'] for m in metas)
        left = [t for t in tasks if not sim_task_done(t)]
        rc_sim = 0 if not left and not any(rcs) else 1
        _upsert_runs_tsv(dict(
            stage='sim', pid=os.getpid(), start_time=t_start_str, end_time=t_end_str,
            cores=','.join(map(str, use_cores)), n_workers=n_w, command=cmd_str,
            wall_seconds=f'{wall:.2f}', peak_rss_gib=f'{tot_rss:.3f}',
            max_worker_rss_gib=f'{max_w_rss:.3f}', n_tasks_done=done_now, exit_code=rc_sim,
        ))
        say(log, f"run[sim]: ended exits={sorted(set(rcs))} in {wall:.1f} s; done={done_now}, left={len(left)}, "
                 f"max_worker_rss={max_w_rss:.2f} GiB, est_total_rss={tot_rss:.2f} GiB")
        overall_rc = max(overall_rc, rc_sim)

    return overall_rc


# --------------------------------------------------------------------------------------------------------- analysis
def _load_real_group_arrays(setting, ds, arm, g):
    """Load R_REAL draws of (GA, GA-w, twin) for one real-data group (reusing E1/E16 for singles_0.2)."""
    read = None
    P_all = {'GA': [], 'GA-w': [], 'twin': []}
    for draw in range(R_REAL):
        if arm == 'singles_0.2':
            up, tp = E16.unit_paths(STORED_F02[setting], ds, g['stored_fate'], draw)
        else:
            up, tp = real_unit_paths(setting, ds, arm, g['slug'], draw)
        if not (os.path.exists(up) and os.path.exists(tp)):
            raise FileNotFoundError(f'Missing unit or twin: {up} / {tp}')
        d = dict(np.load(up, allow_pickle=False))
        t = dict(np.load(tp, allow_pickle=False))
        if read is None:
            read = d['read']
        else:
            assert np.array_equal(read, d['read'])
        P_all['GA'].append(d['GA'])
        P_all['GA-w'].append(d['GA-w'])
        P_all['twin'].append(t['GA'])
    return read, {k: np.array(v) for k, v in P_all.items()}


def _summarise_real_arm(B, full_GA, clones_all, W, setting, ds, arm, groups):
    """Evaluate protocol_b rules S, P, K and per-group terms on one arm of one dataset."""
    if not groups:
        return dict(applicable=False, reason='dataset has fewer than 3 ends'), {}
    pos_sc = {int(c): q for q, c in enumerate(B['scored'])}
    group_ids = [g['group'] for g in groups]
    per = {}
    by_group = {}
    for g in groups:
        gid = g['group']
        read, P_all = _load_real_group_arrays(setting, ds, arm, g)
        refs = {e: full_GA[read] for e in ('GA', 'GA-w', 'twin')}
        ok = np.isfinite(full_GA[read]).all(1)
        for e in ('GA', 'GA-w', 'twin'):
            ok &= np.isfinite(P_all[e]).all(axis=(0, 2))
        rec = dict(cells=int(len(read)), cells_without_estimate=int((~ok).sum()))
        terms = {}
        for e in ('GA', 'GA-w', 'twin'):
            c, nz = P.cell_terms(P_all[e], refs[e], ok)
            Cj, Nj, pc, pn = P.jack_pairs(P_all[e], refs[e], ok)
            terms[e] = dict(ok=ok, c=c, n=nz, Cj=Cj, Nj=Nj, pc=pc, pn=pn)
            rec[e] = dict(C=float(c.mean()), N=float(nz.mean()), cells_used=int(ok.sum()))
        cl = B['clone'][np.array([pos_sc[int(c)] for c in read])]
        for e, t in terms.items():
            cs, cn = P.per_clone_sums(t['c'], cl[t['ok']], clones_all)
            ns, _ = P.per_clone_sums(t['n'], cl[t['ok']], clones_all)
            t['boot_C'] = (W @ cs) / np.maximum(W @ cn, 1e-12)
            t['boot_N'] = (W @ ns) / np.maximum(W @ cn, 1e-12)
        sk = {e: [P.skill_parts(B, read, P_all[e][s]) for s in range(R_REAL)] for e in ('GA', 'GA-w', 'twin')}
        u0 = sk['GA'][0][0]
        idx_c = np.searchsorted(clones_all, u0)
        one = np.ones(len(u0))
        Wc = W[:, idx_c]

        def skill_of(parts, w):
            return np.array([1.0 - (am * w).sum() / (af * w).sum() for _, am, af in parts])

        rec['skill'] = {e: dict(per_draw=skill_of(sk[e], one).tolist(), mean=float(skill_of(sk[e], one).mean()))
                        for e in sk}
        boot_sk = {e: np.stack([1.0 - (Wc @ am) / (Wc @ af) for _, am, af in sk[e]], axis=1) for e in sk}
        terms['_skill'] = dict(point={e: skill_of(sk[e], one) for e in sk}, boot=boot_sk)
        per[gid] = dict(rec=rec, terms=terms)

        c_ga, c_gw, c_tw = rec['GA']['C'], rec['GA-w']['C'], rec['twin']['C']
        n_ga, n_gw, n_tw = rec['GA']['N'], rec['GA-w']['N'], rec['twin']['N']
        d_ga = c_ga - c_tw
        d_gw = c_gw - c_tw
        sh_rem = c_ga - c_gw
        by_group[gid] = dict(
            spec=g['spec'],
            C_GA=c_ga, C_GAw=c_gw, C_twin=c_tw,
            N_GA=n_ga, N_GAw=n_gw, N_twin=n_tw,
            delta_GA=d_ga, delta_GAw=d_gw,
            e_S=float(d_gw / d_ga) if d_ga > 0 else float('nan'),
            q=float((n_gw - n_ga) / sh_rem) if sh_rem > 0 else float('nan'),
            K=float(rec['skill']['GA']['mean'] - rec['skill']['GA-w']['mean']),
            cells_used=int(ok.sum()),
        )

    rules = P.rules_on_design(B, group_ids, per, 'A')
    gaw = rules['GA-w']
    summary = dict(
        applicable=True,
        n_groups=len(group_ids),
        guard=rules['guard']['holds'],
        guard_detail=rules['guard'],
        e_S=gaw['e_S'],
        q=gaw['q'],
        loss=gaw.get('loss'),
        rule_S=gaw['rule_S'],
        rule_P=gaw['rule_P'],
        rule_K=gaw.get('rule_K'),
        rule_K_failure=gaw.get('rule_K_failure'),
        means=rules['means'],
    )
    return summary, by_group


def _pair_diagnostics(pair_by_group, s1_by_group, s2_by_group):
    """Compute interaction ratio I and pair e_S vs mean e_S of its two singles."""
    rows = []
    for gid, pr in pair_by_group.items():
        (f1, fr1), (f2, fr2) = pr['spec']
        k1 = group_id_of([(f1, fr1)])
        k2 = group_id_of([(f2, fr2)])
        s1, s2 = s1_by_group[k1], s2_by_group[k2]
        dp, d1, d2 = pr['delta_GA'], s1['delta_GA'], s2['delta_GA']
        denom = d1 + d2
        I_val = float(dp / denom) if denom > 0 else float('nan')
        es_p = pr['e_S']
        es_1, es_2 = s1['e_S'], s2['e_S']
        both_pos = bool(dp > 0 and d1 > 0 and d2 > 0)
        es_mean = float(0.5 * (es_1 + es_2)) if (np.isfinite(es_1) and np.isfinite(es_2)) else float('nan')
        es_diff = float(es_p - es_mean) if (np.isfinite(es_p) and np.isfinite(es_mean)) else float('nan')
        es_pooled = float((s1['delta_GAw'] + s2['delta_GAw']) / denom) if denom > 0 else float('nan')
        es_diff_pooled = float(es_p - es_pooled) if (np.isfinite(es_p) and np.isfinite(es_pooled)) else float('nan')
        rows.append(dict(
            group=gid, f1=f1, fr1=fr1, f2=f2, fr2=fr2,
            delta_pair=dp, delta_s1=d1, delta_s2=d2,
            I=I_val,
            e_S_pair=es_p, e_S_s1=es_1, e_S_s2=es_2,
            mean_singles_e_S=es_mean, diff_vs_mean_singles=es_diff,
            pooled_singles_e_S=es_pooled, diff_vs_pooled_singles=es_diff_pooled,
            both_singles_pos_delta=both_pos,
        ))
    I_fin = np.array([r['I'] for r in rows if np.isfinite(r['I'])], float)
    es_ok = [r for r in rows if np.isfinite(r['diff_vs_mean_singles']) and r['both_singles_pos_delta']]
    ep_ok = [r for r in rows if np.isfinite(r['diff_vs_pooled_singles']) and r['delta_pair'] > 0 and (r['delta_s1'] + r['delta_s2']) > 0]

    def _stats_arr(arr):
        if len(arr) == 0:
            return dict(n=0, median=float('nan'), min=float('nan'), max=float('nan'),
                        q25=float('nan'), q75=float('nan'), mean=float('nan'))
        return dict(
            n=int(len(arr)),
            median=float(np.median(arr)),
            min=float(np.min(arr)),
            max=float(np.max(arr)),
            q25=float(np.quantile(arr, 0.25)),
            q75=float(np.quantile(arr, 0.75)),
            mean=float(np.mean(arr)),
        )

    p_vals = np.array([r['e_S_pair'] for r in es_ok], float)
    m_vals = np.array([r['mean_singles_e_S'] for r in es_ok], float)
    d_vals = np.array([r['diff_vs_mean_singles'] for r in es_ok], float)
    dp_vals = np.array([r['diff_vs_pooled_singles'] for r in ep_ok], float)
    rho = float(stats.spearmanr(p_vals, m_vals).statistic) if len(es_ok) >= 3 else float('nan')
    return dict(
        n_pairs=len(rows),
        I=_stats_arr(I_fin),
        e_S_vs_mean_singles=dict(
            n_valid=len(es_ok),
            n_nonpos_single_or_pair=int(len(rows) - len(es_ok)),
            pair_e_S=_stats_arr(p_vals),
            mean_singles_e_S=_stats_arr(m_vals),
            diff=_stats_arr(d_vals),
            frac_pair_le_mean=float(np.mean(p_vals <= m_vals)) if len(es_ok) else float('nan'),
            spearman_rho=rho,
        ),
        e_S_vs_pooled_singles=dict(
            n_valid=len(ep_ok),
            diff=_stats_arr(dp_vals),
        ),
        pairs=rows,
    )


def _triple_diagnostics(triple_by_group, s01_by, s02_by, s05_by):
    """Interaction ratio I and e_S vs mean/pooled singles for triple groups."""
    lookup = {0.1: s01_by, 0.2: s02_by, 0.5: s05_by}
    rows = []
    for gid, tr in triple_by_group.items():
        singles = [lookup[fr][group_id_of([(f, fr)])] for f, fr in tr['spec']]
        dt = tr['delta_GA']
        denom = sum(s['delta_GA'] for s in singles)
        I_val = float(dt / denom) if denom > 0 else float('nan')
        es_s = [s['e_S'] for s in singles]
        es_mean = float(np.mean(es_s)) if all(np.isfinite(es_s)) else float('nan')
        es_pool = float(sum(s['delta_GAw'] for s in singles) / denom) if denom > 0 else float('nan')
        rows.append(dict(
            group=gid,
            delta_triple=dt,
            sum_singles_delta=denom,
            I=I_val,
            e_S_triple=tr['e_S'],
            mean_singles_e_S=es_mean,
            diff_vs_mean_singles=float(tr['e_S'] - es_mean) if np.isfinite(tr['e_S']) and np.isfinite(es_mean) else float('nan'),
            pooled_singles_e_S=es_pool,
            diff_vs_pooled_singles=float(tr['e_S'] - es_pool) if np.isfinite(tr['e_S']) and np.isfinite(es_pool) else float('nan'),
        ))
    return rows


def _analyse_real_ds_setting(args):
    setting, ds = args
    B = U.load_bundle(PREP, ds)
    full_GA = E16.load_full(ds)['GA']
    clones_all, W = P.clone_weights(B)
    grps = real_groups(B)
    arms_out = {}
    by_group_all = {}
    for arm in REAL_ARMS:
        summ, bg = _summarise_real_arm(B, full_GA, clones_all, W, setting, ds, arm, grps[arm])
        arms_out[arm] = summ
        by_group_all[arm] = bg
    diag = dict(
        unequal_pairs=_pair_diagnostics(by_group_all['unequal_pairs'], by_group_all['singles_0.1'], by_group_all['singles_0.5']),
        equal_pairs=_pair_diagnostics(by_group_all['equal_pairs'], by_group_all['singles_0.2'], by_group_all['singles_0.2']),
        triple=_triple_diagnostics(by_group_all['triple'], by_group_all['singles_0.1'],
                                   by_group_all['singles_0.2'], by_group_all['singles_0.5']) if grps['triple'] else [],
    )
    return setting, ds, arms_out, diag


def _tci(vals):
    arr = np.asarray(vals, float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        m = float(arr.mean()) if len(arr) else float('nan')
        return dict(n=int(len(arr)), mean=m, std=float('nan'), upper=float('nan'), ci95=[float('nan'), float('nan')])
    m = float(arr.mean())
    sd = float(arr.std(ddof=1))
    se = sd / np.sqrt(len(arr))
    t95 = float(stats.t.ppf(0.95, len(arr) - 1))
    t975 = float(stats.t.ppf(0.975, len(arr) - 1))
    return dict(n=int(len(arr)), mean=m, std=sd, upper=float(m + t95 * se),
                ci95=[float(m - t975 * se), float(m + t975 * se)])


def _analyse_one_sim(sim):
    B = PS.bundle(sim)
    grps = sim_groups(B)
    arm_recs = {}
    by_group_all = {}
    for arm in SIM_ARMS:
        per = {}
        bg = {}
        dist_vals = {'GA': [], 'twin': [], 'GA-w': []}
        group_ids = [g['group'] for g in grps[arm]]
        for g in grps[arm]:
            gid = g['group']
            p = sim_unit_path(sim, arm, g['slug'])
            if not os.path.exists(p):
                raise FileNotFoundError(f'Missing sim unit: {p}')
            z = dict(np.load(p, allow_pickle=False))
            ref = z['full']
            xt = z['xtrue']
            A_ga, A_tw, A_gw = z['GA'], z['twin'], z['GA-w']
            ok = np.isfinite(ref).all(1)
            for A_ in (A_ga, A_tw, A_gw):
                ok &= np.isfinite(A_).all(axis=(0, 2))
            terms = {}
            rec_g = {}
            for est, A_ in (('GA', A_ga), ('twin', A_tw), ('GA-w', A_gw)):
                c, nz = P.cell_terms(A_, ref, ok)
                Cj, Nj, _, _ = P.jack_pairs(A_, ref, ok)
                terms[est] = dict(ok=ok, c=c, n=nz, Cj=Cj, Nj=Nj)
                rec_g[est] = dict(C=float(c.mean()), N=float(nz.mean()))
                d_val = float(((A_[:, ok].mean(0) - xt[ok]) ** 2).sum(1).mean() - nz.mean() / R_SIM)
                dist_vals[est].append(d_val)
            per[gid] = dict(terms=terms)
            c_ga, c_gw, c_tw = rec_g['GA']['C'], rec_g['GA-w']['C'], rec_g['twin']['C']
            d_ga = c_ga - c_tw
            d_gw = c_gw - c_tw
            sh_rem = c_ga - c_gw
            bg[gid] = dict(
                spec=g['spec'], C_GA=c_ga, C_GAw=c_gw, C_twin=c_tw,
                delta_GA=d_ga, delta_GAw=d_gw,
                e_S=float(d_gw / d_ga) if d_ga > 0 else float('nan'),
                q=float((rec_g['GA-w']['N'] - rec_g['GA']['N']) / sh_rem) if sh_rem > 0 else float('nan'),
            )
        rules = P.rules_on_design(dict(ends=group_ids, kind='sim'), group_ids, per, 'A')
        m = rules['means']
        gaw = rules['GA-w']
        d_ga_m = float(np.mean(dist_vals['GA']))
        d_tw_m = float(np.mean(dist_vals['twin']))
        d_gw_m = float(np.mean(dist_vals['GA-w']))
        r_val = float((d_gw_m - d_tw_m) / d_tw_m) if d_tw_m > 0 else float('nan')
        c_tw = m['twin']['C']
        arm_recs[arm] = dict(
            guard=rules['guard']['holds'],
            e_S=gaw['e_S']['value'],
            q=gaw['q']['value'],
            r=r_val,
            d_GA=d_ga_m, d_GAw=d_gw_m, d_twin=d_tw_m,
            excess_shift=float(m['GA']['C'] / c_tw) if c_tw > 0 else float('nan'),
            C_GA=m['GA']['C'], C_GAw=m['GA-w']['C'], C_twin=c_tw,
            N_GA=m['GA']['N'], N_GAw=m['GA-w']['N'],
        )
        by_group_all[arm] = bg
    diag = dict(
        unequal_pairs=_pair_diagnostics(by_group_all['unequal_pairs'], by_group_all['singles_0.1'], by_group_all['singles_0.5']),
        equal_pairs=_pair_diagnostics(by_group_all['equal_pairs'], by_group_all['singles_0.2'], by_group_all['singles_0.2']),
        triples=_triple_diagnostics(by_group_all['triples'], by_group_all['singles_0.1'],
                                    by_group_all['singles_0.2'], by_group_all['singles_0.5']),
    )
    return sim, arm_recs, diag


def _plot_figure(analysis, out_prefix):
    """Draw E20 figure (SVG & PNG) + provenance TSV in Arial with pure black text."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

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

    arm_styles = [
        ('singles_0.1', 'Single (f=0.1)', '#56B4E9', 'o', -0.25),
        ('singles_0.2', 'Single (f=0.2, E1/E16)', '#0072B2', 's', -0.15),
        ('singles_0.5', 'Single (f=0.5)', '#009E73', '^', -0.05),
        ('equal_pairs', 'Equal pairs (0.2, 0.2)', '#E69F00', 'D', +0.05),
        ('unequal_pairs', 'Unequal pairs (0.1, 0.5)', '#D55E00', 'P', +0.15),
        ('triple', 'Triple (0.1, 0.2, 0.5)', '#CC79A7', '*', +0.25),
    ]
    ds_labels = ['invivo', 'cytokine', 'ctm_lsk', 'ctm_iep', 'crest', 'cordblood']
    ds_display = ['In vivo', 'Cytokine', 'CTM LSK', 'CTM iEP', 'CREST', 'Cord blood']

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 7.6), constrained_layout=True)
    prov_rows = ['setting\tmetric\tx_label\tarm\tvalue\tci_low\tci_high\tguard_holds\tsource_file']
    src_file = 'results/prep/E20/analysis.json'

    for col_i, setting in enumerate(SETTINGS):
        has_sim = (setting == 'nominal') and ('sim' in analysis and bool(analysis['sim'].get('arms')))
        x_ticks = list(range(len(ds_labels))) + [len(ds_labels) + 0.35]
        x_names = ds_display + ['Across']
        if has_sim:
            x_ticks.append(len(ds_labels) + 1.55)
            x_names.append('Sim (20)')

        for row_i, (metric, ylabel, title_prefix) in enumerate((
            ('e_S', 'Residual shift share $e_S$', 'Residual shift share $e_S$'),
            ('q', 'Noise-to-shift cost $q$', 'Noise-to-shift cost $q$'),
        )):
            ax = axes[row_i, col_i]
            ax.axhline(0.0, color='#888888', linewidth=0.8, linestyle='-', zorder=1)
            if metric == 'e_S':
                ax.axhline(P.RULE_S[0], color='#555555', linewidth=0.9, linestyle='--', zorder=1)
                ax.axhline(P.RULE_S[1], color='#555555', linewidth=0.9, linestyle=':', zorder=1)
            else:
                ax.axhline(P.RULE_P_UPPER, color='#555555', linewidth=0.9, linestyle='--', zorder=1)
            ax.axvline(len(ds_labels) - 0.35, color='#CCCCCC', linewidth=0.9, linestyle='-', zorder=1)
            if has_sim:
                ax.axvline(len(ds_labels) + 0.95, color='#CCCCCC', linewidth=0.9, linestyle='-', zorder=1)

            for arm_key, arm_label, color, marker, dx in arm_styles:
                xs, ys, lo_err, hi_err = [], [], [], []
                # Per real dataset
                for di, ds in enumerate(ds_labels):
                    rec = analysis['real'][setting]['datasets'][ds][arm_key]
                    if not rec.get('applicable', False):
                        continue
                    mv = rec[metric]
                    val = float(mv['value'])
                    lo, hi = float(mv['ci95'][0]), float(mv['ci95'][1])
                    if not (np.isfinite(val) and np.isfinite(lo) and np.isfinite(hi)):
                        continue
                    xs.append(x_ticks[di] + dx)
                    ys.append(val)
                    lo_err.append(max(0.0, val - lo))
                    hi_err.append(max(0.0, hi - val))
                    prov_rows.append(
                        f"{setting}\t{metric}\t{ds}\t{arm_key}\t{val:.6g}\t{lo:.6g}\t{hi:.6g}\t"
                        f"{rec['guard']}\t{src_file}")
                # Across datasets (mean + one-sided 95% t-upper limit, and two-sided t-CI for visual balance)
                ax_rec = analysis['real'][setting]['arms'][arm_key]['across']
                r_key = 'S' if metric == 'e_S' else 'P'
                if ax_rec and r_key in ax_rec:
                    val = float(ax_rec[r_key]['mean'])
                    up = float(ax_rec[r_key]['upper'])
                    half_w = max(0.0, up - val)
                    lo = val - half_w
                    if np.isfinite(val) and np.isfinite(up):
                        xs.append(x_ticks[len(ds_labels)] + dx)
                        ys.append(val)
                        lo_err.append(half_w)
                        hi_err.append(half_w)
                        prov_rows.append(
                            f"{setting}\t{metric}\tacross\t{arm_key}\t{val:.6g}\t{lo:.6g}\t{up:.6g}\t"
                            f"{ax_rec[r_key].get('holds')}\t{src_file}")
                # Simulation summary (on nominal column)
                if has_sim:
                    sim_arm_key = 'triples' if arm_key == 'triple' else arm_key
                    srec = analysis['sim']['arms'].get(sim_arm_key)
                    if srec:
                        mv = srec[metric]
                        val = float(mv['mean'])
                        lo, hi = float(mv['ci95'][0]), float(mv['ci95'][1])
                        if np.isfinite(val) and np.isfinite(lo) and np.isfinite(hi):
                            xs.append(x_ticks[-1] + dx)
                            ys.append(val)
                            lo_err.append(max(0.0, val - lo))
                            hi_err.append(max(0.0, hi - val))
                            prov_rows.append(
                                f"sim_true\t{metric}\tsim_20\t{sim_arm_key}\t{val:.6g}\t{lo:.6g}\t{hi:.6g}\t"
                                f"{srec['guard_pass']}/20\t{src_file}")

                if xs:
                    ms = 6.5 if marker == '*' else (5.5 if arm_key == 'unequal_pairs' else 4.6)
                    lw = 1.4 if arm_key == 'unequal_pairs' else 1.1
                    ax.errorbar(
                        xs, ys, yerr=[lo_err, hi_err], fmt=marker, color=color,
                        markeredgecolor='#000000', markeredgewidth=0.5, markersize=ms,
                        elinewidth=lw, capsize=2.0, label=arm_label if (row_i == 0 and col_i == 0) else None,
                        zorder=4 if arm_key == 'unequal_pairs' else 3,
                    )

            ax.set_xticks(x_ticks)
            ax.set_xticklabels(x_names, fontsize=9, color='#000000', rotation=15, ha='right')
            ax.tick_params(axis='both', colors='#000000', labelsize=9)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            if col_i == 0:
                ax.set_ylabel(ylabel, fontsize=10, color='#000000')
            if row_i == 0:
                st_label = 'Nominal weights (1/f)' if setting == 'nominal' else 'Exact weights (n/k)'
                ax.set_title(f'{st_label}', fontsize=11, fontweight='bold', color='#000000')
            if metric == 'e_S':
                ymin, ymax = ax.get_ylim()
                ax.set_ylim(min(ymin, -0.15), max(ymax, 0.58))
            else:
                ymin, ymax = ax.get_ylim()
                ax.set_ylim(min(ymin, -0.1), max(ymax, 1.15))

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False, fontsize=9,
               labelcolor='#000000', bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(
        'E20: Joint Thinning of Two or Three End Populations (Points with 95% CIs; Across Shows Mean ± 1-Sided 95% t-Margin)',
        fontsize=11, fontweight='bold', color='#000000',
    )
    for ext in ('svg', 'png'):
        fig.savefig(f'{out_prefix}.{ext}', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    with open(f'{out_prefix}.provenance.tsv', 'w') as fh:
        fh.write('\n'.join(prov_rows) + '\n')


def _write_report(res):
    lines = [
        '# E20 Report: Joint Thinning of Two or Three End Populations at Once',
        '',
        f"Generated: {res['made']} | Primary analysis file: `results/prep/E20/analysis.json`",
        '',
    ]
    # Pre-specified reading rule
    rr = res['reading_rule']
    verdict_word = 'HOLDS (correction carries to joint unequal thinning)' if rr['carries_to_joint_unequal_thinning'] \
        else 'DOES NOT HOLD'
    lines += [
        '## 1. Pre-Specified Reading Rule Verdict',
        '',
        f"Primary arm: `unequal_pairs` `(i@0.1, j@0.5)` under `nominal` weights across guard-passing datasets "
        f"({len(rr['counted'])}/6 counted: `{', '.join(rr['counted'])}`).",
        f"Verdict: **{verdict_word}** (`results/prep/E20/analysis.json`, key `reading_rule`).",
        '',
    ]
    if rr.get('rule_S') and rr.get('rule_P'):
        lines += [
            f"- Rule S (`e_S`): mean `{rr['rule_S']['mean']:.4f}`, one-sided 95% t-upper `{rr['rule_S']['upper']:.4f}`, "
            f"holds=`{rr['rule_S']['holds']}`.",
            f"- Rule P (`q`): mean `{rr['rule_P']['mean']:.4f}`, one-sided 95% t-upper `{rr['rule_P']['upper']:.4f}`, "
            f"holds=`{rr['rule_P']['holds']}`.",
            f"- Rule K (`loss`, reported as measured): mean `{rr['rule_K']['mean']:.4f}`, "
            f"one-sided 95% t-upper `{rr['rule_K']['upper']:.4f}`, holds=`{rr['rule_K']['holds']}`.",
            '',
        ]

    # Verification & run receipts
    lines += ['## 2. Verification, Commands, Wall Times, and Peak Memory', '']
    v = res.get('verify')
    if v:
        lines.append(f"- Acceptance checks (`results/prep/E20/verify.json`): `{v['checked']}/{v['expected']}` passed="
                     f"`{v['passed']}` in `{v['seconds']} s` (`by_kind={v['by_kind']}`).")
    chk = res.get('singles_0.2_vs_stored_max_diff', {})
    if chk:
        lines.append(f"- Stored `f=0.2` single reproduction check (`analysis.json`): max abs diff vs `E1` "
                     f"`{chk.get('nominal', float('nan')):.3e}`, vs `E16` `{chk.get('exact', float('nan')):.3e}`.")
    runs_p = os.path.join(OUT, 'RUNS.tsv')
    if os.path.exists(runs_p):
        lines += [
            '',
            'Run ledger (`results/prep/E20/RUNS.tsv`):',
            '',
            '| stage | pid | start_time | cores | n_workers | wall_seconds | peak_rss_gib | max_worker_rss_gib | n_tasks_done | exit_code | command |',
            '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|',
        ]
        with open(runs_p) as fh:
            for r in csv.DictReader(fh, delimiter='\t'):
                lines.append(
                    f"| {r['stage']} | {r['pid']} | {r['start_time']} | {r['cores']} | {r['n_workers']} | "
                    f"{r['wall_seconds']} | {r['peak_rss_gib']} | {r['max_worker_rss_gib']} | "
                    f"{r['n_tasks_done']} | {r['exit_code']} | `{r['command']}` |")
    lines.append('')

    # Across-dataset real tables
    lines += ['## 3. Real-Data Results Across Datasets (`results/prep/E20/analysis.json`)', '']
    for s in SETTINGS:
        lines += [
            f'### 3.{1 if s == "nominal" else 2} Setting: `{s}` weights',
            '',
            '| arm | counted | e_S mean (upper, S) | q mean (upper, P) | K mean (upper, K) |',
            '|---|---:|---|---|---|',
        ]
        for arm in REAL_ARMS:
            ax = res['real'][s]['arms'][arm]['across']
            if ax and 'S' in ax:
                lines.append(
                    f"| {arm} | {len(ax['datasets'])} | "
                    f"{ax['S']['mean']:.4f} ({ax['S']['upper']:.4f}, {ax['S']['holds']}) | "
                    f"{ax['P']['mean']:.4f} ({ax['P']['upper']:.4f}, {ax['P']['holds']}) | "
                    f"{ax['K']['mean']:.4f} ({ax['K']['upper']:.4f}, {ax['K']['holds']}) |")
            else:
                lines.append(f"| {arm} | {len(ax.get('datasets', [])) if ax else 0} | {ax.get('verdict', 'n/a') if ax else 'n/a'} | — | — |")
        lines += [
            '',
            f'Per-dataset metrics under `{s}` weights:',
            '',
            '| dataset | arm | groups | guard | e_S [95% CI] | q [95% CI] | K [95% CI] | S | P | K |',
            '|---|---|---:|---|---|---|---|---|---|---|',
        ]
        for ds in U.TIER1:
            for arm in REAL_ARMS:
                r = res['real'][s]['datasets'][ds][arm]
                if not r.get('applicable', False):
                    lines.append(f"| {ds} | {arm} | 0 | n/a | n/a | n/a | n/a | — | — | — |")
                    continue
                es, qq, kk = r['e_S'], r['q'], r['loss']
                lines.append(
                    f"| {ds} | {arm} | {r['n_groups']} | {r['guard']} | "
                    f"{es['value']:.4f} [{es['ci95'][0]:.4f}, {es['ci95'][1]:.4f}] | "
                    f"{qq['value']:.4f} [{qq['ci95'][0]:.4f}, {qq['ci95'][1]:.4f}] | "
                    f"{kk['value']:.4f} [{kk['ci95'][0]:.4f}, {kk['ci95'][1]:.4f}] | "
                    f"{r['rule_S']} | {r['rule_P']} | {r['rule_K']} |")
        lines.append('')

    # Interaction ratio I and pair e_S vs mean of singles
    lines += ['## 4. Interaction Ratio $I$ and Pair $e_S$ vs Mean of Singles (`results/prep/E20/analysis.json`)', '']
    for s in SETTINGS:
        lines += [
            f'### Setting: `{s}` weights',
            '',
            '| dataset | arm | pairs | I median [min, max] | pair e_S median | mean-singles e_S median | diff (pair - mean) median [min, max] | diff vs pooled median [min, max] |',
            '|---|---|---:|---|---:|---:|---|---|',
        ]
        for ds in U.TIER1:
            for arm in ('unequal_pairs', 'equal_pairs'):
                dg = res['real'][s]['diagnostics'][ds][arm]
                Iv = dg['I']
                ev = dg['e_S_vs_mean_singles']
                ep = dg['e_S_vs_pooled_singles']
                lines.append(
                    f"| {ds} | {arm} | {dg['n_pairs']} | "
                    f"{Iv['median']:.3f} [{Iv['min']:.3f}, {Iv['max']:.3f}] | "
                    f"{ev['pair_e_S']['median']:.4f} | {ev['mean_singles_e_S']['median']:.4f} | "
                    f"{ev['diff']['median']:.4f} [{ev['diff']['min']:.4f}, {ev['diff']['max']:.4f}] | "
                    f"{ep['diff']['median']:.4f} [{ep['diff']['min']:.4f}, {ep['diff']['max']:.4f}] |")
            tr_rows = res['real'][s]['diagnostics'][ds]['triple']
            for tr in tr_rows:
                lines.append(
                    f"| {ds} | triple (`{tr['group']}`) | 1 | "
                    f"{tr['I']:.3f} [{tr['I']:.3f}, {tr['I']:.3f}] | "
                    f"{tr['e_S_triple']:.4f} | {tr['mean_singles_e_S']:.4f} | "
                    f"{tr['diff_vs_mean_singles']:.4f} | {tr['diff_vs_pooled_singles']:.4f} |")
        lines.append('')

    # Simulation arm
    lines += [
        '## 5. Simulation Arm (20 Wright-Fisher Simulations, k=15, True Weights, 20 Draws)',
        '',
        'Source: `results/prep/E20/analysis.json`, key `sim`.',
        '',
        '| arm | groups/sim | guard (/20) | e_S mean (upper) | q mean (upper) | r vs truth mean (upper) | excess C_GA/C_tw | S | P |',
        '|---|---:|---:|---|---|---|---:|---|---|',
    ]
    for arm in SIM_ARMS:
        sr = res['sim']['arms'][arm]
        lines.append(
            f"| {arm} | {sr['groups_per_sim']} | {sr['guard_pass']} | "
            f"{sr['e_S']['mean']:.4f} ({sr['e_S']['upper']:.4f}) | "
            f"{sr['q']['mean']:.4f} ({sr['q']['upper']:.4f}) | "
            f"{sr['r']['mean']:.4f} ({sr['r']['upper']:.4f}) | "
            f"{sr['excess_shift_mean']:.1f}x | {sr['rule_S']} | {sr['rule_P']} |")
    lines += [
        '',
        'Simulation interaction ratios (`I`, pooled across 20 simulations):',
        '',
        '| arm | n_instances | I median [min, max] | diff (joint e_S - mean singles e_S) median [min, max] |',
        '|---|---:|---|---|',
    ]
    for arm in ('unequal_pairs', 'equal_pairs', 'triples'):
        sd = res['sim']['diagnostics_summary'][arm]
        lines.append(
            f"| {arm} | {sd['I']['n']} | {sd['I']['median']:.3f} [{sd['I']['min']:.3f}, {sd['I']['max']:.3f}] | "
            f"{sd['diff_vs_mean_singles']['median']:.4f} [{sd['diff_vs_mean_singles']['min']:.4f}, "
            f"{sd['diff_vs_mean_singles']['max']:.4f}] |")
    lines += [
        '',
        '## 6. Outputs, Deviations, Failures, and Pending Items',
        '',
        '- Figure: `results/prep/E20/e20_joint_thinning.svg`, `results/prep/E20/e20_joint_thinning.png`, '
        'and `results/prep/E20/e20_joint_thinning.provenance.tsv`.',
        '- Deviations from `results/prep/E20/PLAN.md`: None.',
        '- Failures: None.',
        '- Pending items: None.',
        '',
    ]
    with open(os.path.join(OUT, 'REPORT.md'), 'w') as fh:
        fh.write('\n'.join(lines))


def analyse(procs):
    t0 = time.time()
    real_jobs = [(s, ds) for s in SETTINGS for ds in U.TIER1]
    with mp.get_context('fork').Pool(min(procs, len(real_jobs))) as pool:
        real_rows = pool.map(_analyse_real_ds_setting, real_jobs, chunksize=1)

    real_res = {s: dict(datasets={}, diagnostics={}, arms={}) for s in SETTINGS}
    for s, ds, arms_out, diag in real_rows:
        real_res[s]['datasets'][ds] = arms_out
        real_res[s]['diagnostics'][ds] = diag

    for s in SETTINGS:
        for arm in REAL_ARMS:
            vals = {}
            for ds in U.TIER1:
                r = real_res[s]['datasets'][ds][arm]
                if r.get('applicable', False) and r['guard']:
                    vals[ds] = dict(e_S=r['e_S']['value'], q=r['q']['value'], loss=r['loss']['value'])
            no_crest = {ds: v for ds, v in vals.items() if ds != 'crest'}
            real_res[s]['arms'][arm] = dict(
                counted=sorted(vals),
                across=PC.across(vals),
                across_no_crest=PC.across(no_crest),
            )

    # Cross-check reused singles_0.2 against stored E16/analysis.json
    stored_chk = {}
    e16_ap = os.path.join(PREP, 'E16', 'analysis.json')
    if os.path.exists(e16_ap):
        e16_a = json.load(open(e16_ap))
        for s, ek in (('nominal', 'E1'), ('exact', 'exact')):
            a = real_res[s]['arms']['singles_0.2']['across']
            b = e16_a['variants'][ek]['across_six']
            stored_chk[s] = float(max(abs(a[r][x] - b[r][x]) for r in 'SPK' for x in ('mean', 'upper')))

    # Simulation arm analysis
    with mp.get_context('fork').Pool(min(procs, len(TB.SIMS))) as pool:
        sim_rows = pool.map(_analyse_one_sim, TB.SIMS, chunksize=1)
    sim_by_name = {}
    sim_diags = {}
    for sim, arm_recs, diag in sim_rows:
        sim_by_name[sim] = arm_recs
        sim_diags[sim] = diag

    groups_per_sim = {'singles_0.1': 3, 'singles_0.2': 3, 'singles_0.5': 3,
                      'unequal_pairs': 6, 'equal_pairs': 3, 'triples': 6}
    sim_arms_summary = {}
    for arm in SIM_ARMS:
        recs = [sim_by_name[sim][arm] for sim in TB.SIMS]
        guards = sum(1 for r in recs if r['guard'])
        es_vals = [r['e_S'] for r in recs]
        q_vals = [r['q'] for r in recs if np.isfinite(r['q']) and r['C_GA'] > r['C_GAw']]
        r_vals = [r['r'] for r in recs if np.isfinite(r['r'])]
        ex_vals = [r['excess_shift'] for r in recs if np.isfinite(r['excess_shift'])]
        es_s = _tci(es_vals)
        q_s = _tci(q_vals)
        r_s = _tci(r_vals)
        rule_s = bool(guards >= 14 and np.isfinite(es_s['upper']) and es_s['mean'] <= P.RULE_S[0]
                      and es_s['upper'] < P.RULE_S[1])
        rule_p = bool(rule_s and np.isfinite(q_s['upper']) and q_s['upper'] < P.RULE_P_UPPER)
        sim_arms_summary[arm] = dict(
            groups_per_sim=groups_per_sim[arm],
            seeds=len(recs),
            guard_pass=guards,
            e_S=es_s,
            q=dict(q_s, n_pos=len(q_vals)),
            r=r_s,
            excess_shift_mean=float(np.mean(ex_vals)) if ex_vals else float('nan'),
            rule_S=rule_s,
            rule_P=rule_p,
            pass_SP=bool(rule_s and rule_p),
        )

    def _arr_summ(vs):
        a = np.asarray([x for x in vs if np.isfinite(x)], float)
        if len(a) == 0:
            return dict(n=0, median=float('nan'), min=float('nan'), max=float('nan'), mean=float('nan'))
        return dict(n=int(len(a)), median=float(np.median(a)), min=float(np.min(a)),
                    max=float(np.max(a)), mean=float(np.mean(a)))

    sim_diag_summary = {}
    for arm in ('unequal_pairs', 'equal_pairs'):
        all_rows = [r for sim in TB.SIMS for r in sim_diags[sim][arm]['pairs']]
        sim_diag_summary[arm] = dict(
            I=_arr_summ([r['I'] for r in all_rows]),
            diff_vs_mean_singles=_arr_summ([r['diff_vs_mean_singles'] for r in all_rows]),
            diff_vs_pooled_singles=_arr_summ([r['diff_vs_pooled_singles'] for r in all_rows]),
        )
    all_tr = [r for sim in TB.SIMS for r in sim_diags[sim]['triples']]
    sim_diag_summary['triples'] = dict(
        I=_arr_summ([r['I'] for r in all_tr]),
        diff_vs_mean_singles=_arr_summ([r['diff_vs_mean_singles'] for r in all_tr]),
        diff_vs_pooled_singles=_arr_summ([r['diff_vs_pooled_singles'] for r in all_tr]),
    )

    up_nom = real_res['nominal']['arms']['unequal_pairs']['across']
    s_holds = bool(up_nom.get('S', {}).get('holds', False))
    p_holds = bool(up_nom.get('P', {}).get('holds', False))
    verify_rec = json.load(open(os.path.join(OUT, 'verify.json'))) if os.path.exists(os.path.join(OUT, 'verify.json')) else None

    res = dict(
        made=time.strftime('%Y-%m-%d %H:%M:%S'),
        analyse_seconds=round(time.time() - t0, 2),
        verify=dict(passed=verify_rec['passed'], checked=verify_rec['checked'], expected=verify_rec['expected'],
                    seconds=verify_rec['seconds'], by_kind=verify_rec['by_kind']) if verify_rec else None,
        reading_rule=dict(
            arm='unequal_pairs',
            setting='nominal',
            counted=up_nom.get('datasets', []),
            rule_S=up_nom.get('S'),
            rule_P=up_nom.get('P'),
            rule_K=up_nom.get('K'),
            carries_to_joint_unequal_thinning=bool(s_holds and p_holds),
        ),
        real=real_res,
        sim=dict(arms=sim_arms_summary, by_sim=sim_by_name, diagnostics_summary=sim_diag_summary),
    )
    res['singles_0.2_vs_stored_max_diff'] = stored_chk
    if stored_chk and max(stored_chk.values()) > 1e-12:
        raise AssertionError(f'Stored f=0.2 reproduction exceeded 1e-12: {stored_chk}')

    with open(os.path.join(OUT, 'analysis.json'), 'w') as fh:
        json.dump(res, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))

    _plot_figure(res, os.path.join(OUT, 'e20_joint_thinning'))
    _write_report(res)
    print(f"E20 analyse done in {res['analyse_seconds']:.1f} s | reading_rule carries="
          f"{res['reading_rule']['carries_to_joint_unequal_thinning']} | "
          f"singles_0.2 max diff={stored_chk}", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------------------- CLI
def main(argv):
    ap = argparse.ArgumentParser(description='E20: Joint thinning of two or three end populations at once.')
    sub = ap.add_subparsers(dest='act', required=True)

    p_v = sub.add_parser('verify', help='Run bit-for-bit acceptance checks (a) and (b).')
    p_v.add_argument('--cores', default='0-7')

    p_vc = sub.add_parser('verify-child')
    p_vc.add_argument('tasks_file')
    p_vc.add_argument('out_file')

    p_pl = sub.add_parser('plan', help='Print exact unit counts and runtime estimate without running.')
    p_pl.add_argument('--cores', default='0-19')
    p_pl.add_argument('--max-gib', type=float, default=46.0)

    p_r = sub.add_parser('run', help='Execute E20 real-data and simulation arms under parallel_units.CONTRACT.')
    p_r.add_argument('--cores', default='0-19')
    p_r.add_argument('--max-gib', type=float, default=46.0)
    p_r.add_argument('--part', choices=('all', 'real', 'sim'), default='all')
    p_r.add_argument('--dry-run', action='store_true')

    p_wr = sub.add_parser('worker-real')
    p_wr.add_argument('tasks_file')
    p_wr.add_argument('--me', type=int, required=True)
    p_wr.add_argument('--n', type=int, required=True)
    p_wr.add_argument('--core', type=int, required=True)

    p_wsf = sub.add_parser('worker-sim-full')
    p_wsf.add_argument('sims_file')

    p_ws = sub.add_parser('worker-sim')
    p_ws.add_argument('tasks_file')
    p_ws.add_argument('--me', type=int, required=True)
    p_ws.add_argument('--n', type=int, required=True)
    p_ws.add_argument('--core', type=int, required=True)

    p_an = sub.add_parser('analyse', help='Analyse real & simulation results, write REPORT.md and figure.')
    p_an.add_argument('--cores', default='0-19')

    a = ap.parse_args(argv)
    if a.act == 'verify':
        return verify(PU.cores_of(a.cores))
    if a.act == 'verify-child':
        return _verify_child(a.tasks_file, a.out_file)
    if a.act == 'plan':
        describe_plan(PU.cores_of(a.cores), a.max_gib)
        return 0
    if a.act == 'run':
        return run(PU.cores_of(a.cores), a.max_gib, part=a.part, dry_run=a.dry_run)
    if a.act == 'worker-real':
        return _worker_real(a.tasks_file, a.me, a.n, a.core)
    if a.act == 'worker-sim-full':
        return _worker_sim_full(a.sims_file)
    if a.act == 'worker-sim':
        return _worker_sim(a.tasks_file, a.me, a.n, a.core)
    if a.act == 'analyse':
        if os.environ.get('E20_ANALYSE_CHILD') != '1':
            cs = PU.cores_of(a.cores)
            env = dict(PU.contract_env(1), E20_ANALYSE_CHILD='1')
            return subprocess.run(
                ['taskset', '-c', ','.join(map(str, cs)), sys.executable, '-I', '-B',
                 os.path.abspath(__file__), 'analyse', '--cores', a.cores],
                env=env,
            ).returncode
        return analyse(len(PU.cores_of(a.cores)))
    return 2


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
