"""E17: 24 thinning draws at 12,000 cells (nominal w=5 and exact w=n/k).

Implements PLAN.md under results/prep/E17/:
  verify-stored  Check draws 0-5 across all six tier-1 datasets against stored E1 and E16 bit-for-bit.
  run            Compute draws 0-23 under separate nominal and exact settings (48 x 1-thread workers).
  analyse        R=6 vs R=24 rules, three-component variance decomposition (draws, clones, datasets),
                 and delete-one-draw jackknife vs empirical block variance at R in {3, 6, 12}.
"""
import argparse
import fcntl
import glob
import json
import multiprocessing as mp
import os
import socket
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
PREP = os.path.join(ROOT, 'results', 'prep')
OUT = os.path.join(PREP, 'E17')
SETTINGS = ('nominal', 'exact')
R_STORED = 6
R_FULL = 24
F = 0.2
GATE = 'f0.2'
STORED_DIRS = {
    'nominal': os.path.join(PREP, 'E1', 'GA'),
    'exact': os.path.join(PREP, 'E16', 'GA'),
}
JACK_BLOCK_RS = (3, 6, 12)
RAND_PARTITIONS = 200

sys.path.insert(0, HERE)
import e16_exact_weights as E16  # noqa: E402
import parallel_units as PU  # noqa: E402
import prep_units as U  # noqa: E402
import protocol_b as P  # noqa: E402
import protocol_confirm as PC  # noqa: E402


def say(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {text}"
    print(line, flush=True)
    with open(path, 'a') as fh:
        fh.write(line + '\n')


def setting_dir(setting):
    return os.path.join(OUT, setting)


def unit_paths(setting, ds, fate, draw):
    base = os.path.join(setting_dir(setting), ds, 'units')
    u = E16.unit_of(fate, draw)
    return (os.path.join(base, P.unit_name(u) + '.npz'),
            os.path.join(base, P.unit_name(u, twin=True) + '.npz'))


def load_full(ds):
    return E16.load_full(ds)


def compute_unit(B, full, setting, fate, draw):
    """Exact unit + twin computation matching E1 ('nominal') or E16 ('exact')."""
    if setting == 'exact':
        unit, twin, _ = E16.run_exact(B, full, fate, draw, with_w5=False)
        return unit, twin
    keep, kept, E, read = U.thin_gate(B, full, fate, draw, GATE)
    kidx = np.flatnonzero(keep)
    inE = np.isin(kept, E)
    m = np.ones(B['n'], float)
    m[kept[inE]] = 5.0
    est, west = U.estimates(B, kidx, {'E1': (m[kidx], 'all')}, ('GA',), B['is_start'])
    pos = np.full(B['n'], -1)
    pos[kidx] = np.arange(len(kidx))
    tk = P.twin_keep(B, E16.unit_of(fate, draw), int(keep.sum()), read)
    tidx = np.flatnonzero(tk)
    test, _ = U.estimates(B, tidx, {}, ('GA',), B['is_start'])
    tpos = np.full(B['n'], -1)
    tpos[tidx] = np.arange(len(tidx))
    unit = dict(keep=keep, read=read, GA=est['GA'][pos[read]], **{'GA-w': west['E1']['GA'][pos[read]]})
    twin = dict(keep=tk, read=read, GA=test['GA'][tpos[read]])
    return unit, twin


def compare_arrays(a, b, keys):
    out = {}
    for k in keys:
        if k not in a or k not in b:
            out[k] = dict(present_a=(k in a), present_b=(k in b), equal=False)
        else:
            eq = bool(np.array_equal(a[k], b[k], equal_nan=True))
            out[k] = dict(equal=eq)
    return out


# --------------------------------------------------------------------------------------------------- verify-stored
def _verify_worker(args):
    tasks = args
    cache = {}
    results = []
    for setting, ds, fate, draw in tasks:
        if ds not in cache:
            cache[ds] = (U.load_bundle(PREP, ds), load_full(ds))
        B, full = cache[ds]
        unit, twin = compute_unit(B, full, setting, fate, draw)
        u_ref_path = os.path.join(STORED_DIRS[setting], ds, 'units', P.unit_name(E16.unit_of(fate, draw)) + '.npz')
        t_ref_path = os.path.join(STORED_DIRS[setting], ds, 'units', P.unit_name(E16.unit_of(fate, draw), twin=True) + '.npz')
        u_ref = dict(np.load(u_ref_path))
        t_ref = dict(np.load(t_ref_path))
        ukeys = ('keep', 'read', 'GA', 'GA-w') + (('weight', 'n_end', 'n_kept') if setting == 'exact' else ())
        uc = compare_arrays(unit, u_ref, ukeys)
        tc = compare_arrays(twin, t_ref, ('keep', 'read', 'GA'))
        ok = all(v['equal'] for v in uc.values()) and all(v['equal'] for v in tc.values())
        results.append(dict(setting=setting, ds=ds, fate=fate, draw=draw, ok=ok, unit=uc, twin=tc))
    return results


def _verify_child(tasks_file, out_file):
    tasks = [tuple(x) for x in json.load(open(tasks_file))]
    res = _verify_worker(tasks)
    with open(out_file, 'w') as fh:
        json.dump(res, fh)
    return 0 if all(r['ok'] for r in res) else 1


def verify_stored(cores, save=False, datasets=None, draws=None):
    os.makedirs(OUT, exist_ok=True)
    log = os.path.join(OUT, 'verify_stored.log')
    ds_list = datasets or list(U.TIER1)
    draw_list = draws if draws is not None else list(range(R_STORED))
    bundles = {ds: U.load_bundle(PREP, ds) for ds in ds_list}
    tasks = [(s, ds, f, d) for s in SETTINGS for ds in ds_list for f in bundles[ds]['ends'] for d in draw_list]
    tmp_dir = os.path.join(OUT, 'logs', 'verify_parts')
    os.makedirs(tmp_dir, exist_ok=True)
    n = min(len(cores), max(1, len(tasks)))
    shards = [tasks[i::n] for i in range(n)]
    env = PU.contract_env(1)
    t0 = time.time()
    procs = []
    out_files = []
    for i, c in enumerate(cores[:n]):
        tf = os.path.join(tmp_dir, f'tasks_{i:02d}.json')
        of = os.path.join(tmp_dir, f'out_{i:02d}.json')
        json.dump(shards[i], open(tf, 'w'))
        out_files.append(of)
        procs.append(subprocess.Popen(
            ['taskset', '-c', str(c), sys.executable, '-I', '-B', os.path.abspath(__file__),
             'verify-child', tf, of],
            env=env, stdout=subprocess.DEVNULL, stderr=open(os.path.join(tmp_dir, f'err_{i:02d}.log'), 'w')))
    rcs = [p.wait() for p in procs]
    all_res = []
    for of in out_files:
        if os.path.exists(of):
            all_res.extend(json.load(open(of)))
    mismatches = [r for r in all_res if not r['ok']]
    passed = (len(all_res) == len(tasks)) and not mismatches and not any(rcs)
    rec = dict(
        checked=len(all_res),
        expected=len(tasks),
        passed=passed,
        worker_exits=sorted(set(rcs)),
        seconds=round(time.time() - t0, 2),
        mismatches=mismatches[:20],
        by_setting={s: dict(checked=sum(1 for r in all_res if r['setting'] == s),
                            ok=sum(1 for r in all_res if r['setting'] == s and r['ok'])) for s in SETTINGS},
    )
    if save:
        with open(os.path.join(OUT, 'verify_stored.json'), 'w') as fh:
            json.dump(rec, fh, indent=1)
    say(log, f"verify-stored: {rec['checked']}/{rec['expected']} passed={passed} ({rec['seconds']:.1f} s)")
    return 0 if passed else 1


# --------------------------------------------------------------------------------------------------------- workers
def tasks_all():
    out = []
    for s in SETTINGS:
        for ds in U.TIER1:
            B = U.load_bundle(PREP, ds)
            for fate in B['ends']:
                for draw in range(R_FULL):
                    out.append(dict(setting=s, ds=ds, fate=fate, draw=draw))
    return out


def task_done(t):
    p, q = unit_paths(t['setting'], t['ds'], t['fate'], t['draw'])
    return os.path.exists(p) and os.path.exists(q)


def worker(me, n, core_id):
    from machine import heavy_window
    tasks = tasks_all()
    order = tasks[me::n] + [t for i, t in enumerate(tasks) if i % n != me]
    log = os.path.join(OUT, 'logs', f'worker_{me:02d}.log')
    tsv = os.path.join(OUT, 'logs', f'runs_{me:02d}.tsv')
    cache, fulls, done = {}, {}, 0
    for t in order:
        if task_done(t):
            continue
        lock = os.path.join(
            OUT, 'locks', f"{t['setting']}__{t['ds']}__{t['fate'].replace('/', '_')}__{t['draw']}.lock")
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        try:
            if task_done(t):
                continue
            alive = () if os.environ.get('SCRL3_ALLOW_CONCURRENT') == '1' else heavy_window()
            if alive:
                say(log, f"stopped before {t['setting']} {t['ds']} {t['fate']} {t['draw']}: heavy window")
                return 3
            ds = t['ds']
            if ds not in cache:
                cache[ds] = U.load_bundle(PREP, ds)
                fulls[ds] = load_full(ds)
            t0 = time.time()
            unit, twin = compute_unit(cache[ds], fulls[ds], t['setting'], t['fate'], t['draw'])
            p, q = unit_paths(t['setting'], ds, t['fate'], t['draw'])
            os.makedirs(os.path.dirname(p), exist_ok=True)
            os.makedirs(os.path.dirname(q), exist_ok=True)
            np.savez_compressed(p + '.partial.npz', **unit)
            np.savez_compressed(q + '.partial.npz', **twin)
            os.replace(p + '.partial.npz', p)
            os.replace(q + '.partial.npz', q)
            dt = time.time() - t0
            done += 1
            wt = float(unit['weight']) if 'weight' in unit else 5.0
            with open(tsv, 'a') as tf:
                tf.write(f"{t['setting']}\t{ds}\t{t['fate']}\t{t['draw']}\t{wt:.6f}\t{dt:.3f}\t{core_id}\n")
            say(log, f"{t['setting']} {ds} {t['fate']} {t['draw']}: {dt:.1f} s")
        finally:
            os.close(fd)
            if os.path.exists(lock):
                os.remove(lock)
    say(log, f"worker {me}: done, {done} tasks")
    return 0


def run(cores):
    from machine import heavy_window
    vpath = os.path.join(OUT, 'verify_stored.json')
    if not os.path.exists(vpath) or not json.load(open(vpath)).get('passed'):
        raise SystemExit('refused to run E17: verify_stored.json missing or passed!=true; run verify-stored --save first')
    for d in ('logs', 'locks'):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    log = os.path.join(OUT, 'run.log')
    held = open(os.path.join(OUT, '.run.lock'), 'w')
    try:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        say(log, 'another run holds this folder: not started')
        return 1
    for s in SETTINGS:
        sd = setting_dir(s)
        os.makedirs(sd, exist_ok=True)
        diff = PU.check_setting(sd, 1)
        if diff:
            say(log, f'not started: {s} setting mismatch {diff}')
            return 1
        for ds in U.TIER1:
            fp = os.path.join(sd, ds, 'units', 'full.npz')
            if not os.path.exists(fp):
                os.makedirs(os.path.dirname(fp), exist_ok=True)
                np.savez_compressed(fp, GA=load_full(ds)['GA'])
    alive = () if os.environ.get('SCRL3_ALLOW_CONCURRENT') == '1' else heavy_window()
    if alive:
        say(log, f'not started: heavy window open {alive}')
        return 3
    for p in glob.glob(os.path.join(OUT, 'locks', '*.lock')):
        os.remove(p)
    tasks = tasks_all()
    todo = [t for t in tasks if not task_done(t)]
    say(log, f"run: {len(todo)} of {len(tasks)} tasks, {len(cores)} 1-thread workers on {cores}, host {socket.gethostname()}")
    t0 = time.time()
    env = PU.contract_env(1)
    procs = [
        subprocess.Popen(
            ['taskset', '-c', str(c), sys.executable, '-I', '-B', os.path.abspath(__file__),
             'worker', '--me', str(i), '--n', str(len(cores)), '--core', str(c)],
            env=env, stdout=subprocess.DEVNULL,
            stderr=open(os.path.join(OUT, 'logs', f'worker_{i:02d}.err'), 'a'))
        for i, c in enumerate(cores)
    ]
    rcs = [p.wait() for p in procs]
    # Merge per-worker TSV receipts into RUNS.tsv
    tsv_rows = ['setting\tdataset\tfate\tdraw\tweight\tseconds\tcore\n']
    for tf in sorted(glob.glob(os.path.join(OUT, 'logs', 'runs_*.tsv'))):
        tsv_rows.extend(open(tf).readlines())
    with open(os.path.join(OUT, 'RUNS.tsv'), 'w') as fh:
        fh.writelines(tsv_rows)
    left = [t for t in tasks if not task_done(t)]
    say(log, f"run: workers ended (exits {sorted(set(rcs))}) after {time.time() - t0:.0f} s; {len(left)} left")
    return 0 if not left and not any(rcs) else 1


# --------------------------------------------------------------------------------------------------------- analysis
def _summarise_subset(B, groups, full_GA, loaded, indices, clones_all, W):
    """Evaluate protocol_b design-A metrics on an arbitrary sequence of draw indices without reloading files."""
    idx = list(indices)
    R = len(idx)
    pos_sc = {c: q for q, c in enumerate(B['scored'])}
    per = {}
    for g in groups:
        read, P_all, ok_base, refs = loaded[g]
        P_sub = {e: P_all[e][idx] for e in ('GA', 'GA-w', 'twin')}
        ok = ok_base.copy()
        for e in ('GA', 'GA-w', 'twin'):
            ok &= np.isfinite(P_sub[e]).all(axis=(0, 2))
        rec = dict(cells=int(len(read)), cells_without_estimate=int((~ok).sum()))
        terms = {}
        for e in ('GA', 'GA-w', 'twin'):
            c, nz = P.cell_terms(P_sub[e], refs[e], ok)
            Cj, Nj, pc, pn = P.jack_pairs(P_sub[e], refs[e], ok)
            terms[e] = dict(ok=ok, c=c, n=nz, Cj=Cj, Nj=Nj, pc=pc, pn=pn)
            rec[e] = dict(C=float(c.mean()), N=float(nz.mean()), cells_used=int(ok.sum()))
        cl = B['clone'][np.array([pos_sc[c] for c in read])]
        for e, t in terms.items():
            cs, cn = P.per_clone_sums(t['c'], cl[t['ok']], clones_all)
            ns, _ = P.per_clone_sums(t['n'], cl[t['ok']], clones_all)
            t['boot_C'] = (W @ cs) / np.maximum(W @ cn, 1e-12)
            t['boot_N'] = (W @ ns) / np.maximum(W @ cn, 1e-12)
        sk = {e: [P.skill_parts(B, read, P_sub[e][s]) for s in range(R)] for e in ('GA', 'GA-w', 'twin')}
        u0 = sk['GA'][0][0]
        idx_c = np.searchsorted(clones_all, u0)
        one = np.ones(len(u0))
        Wc = W[:, idx_c]

        def skill_of(parts, w):
            return np.array([1 - (am * w).sum() / (af * w).sum() for _, am, af in parts])

        rec['skill'] = {e: dict(per_draw=skill_of(sk[e], one).tolist(), mean=float(skill_of(sk[e], one).mean()))
                        for e in sk}
        boot_sk = {e: np.stack([1 - (Wc @ am) / (Wc @ af) for _, am, af in sk[e]], axis=1) for e in sk}
        terms['_skill'] = dict(point={e: skill_of(sk[e], one) for e in sk}, boot=boot_sk)
        per[g] = dict(rec=rec, terms=terms)
    rules = P.rules_on_design(B, groups, per, 'A')
    return per, rules


def _load_dataset(setting, ds):
    B = U.load_bundle(PREP, ds)
    clones_all, W = P.clone_weights(B)
    d = os.path.join(setting_dir(setting), ds, 'units')
    full_GA = dict(np.load(os.path.join(d, 'full.npz')))['GA']
    groups = P.design_groups(B, 'A')
    loaded = {}
    for g in groups:
        read, P_all = P.load_group(B, d, 'A', g, R_FULL, ('GA', 'GA-w'), f=F)
        refs = {e: full_GA[read] for e in ('GA', 'GA-w', 'twin')}
        ok_base = np.isfinite(full_GA[read]).all(1)
        loaded[g] = (read, P_all, ok_base, refs)
    return B, clones_all, W, full_GA, groups, loaded


def _jackknife_calibration(B, groups, loaded, clones_all, W):
    """Delete-one-draw jackknife V_jack(R) vs empirical between-block V_emp(R) at R in {3, 6, 12}."""
    seq_partitions = {R: [list(range(i * R, (i + 1) * R)) for i in range(R_FULL // R)] for R in JACK_BLOCK_RS}
    rng = np.random.default_rng(0)
    rand_perms = [rng.permutation(R_FULL).tolist() for _ in range(RAND_PARTITIONS)]

    def eval_block(blk):
        per_blk, rules = _summarise_subset(B, groups, None, loaded, blk, clones_all, W)
        g = rules['GA-w']
        m = rules['means']
        pts = dict(
            e_S=g['e_S']['value'],
            q=g['q']['value'],
            K=g['loss']['value'],
            C_GA=m['GA']['C'],
            C_GAw=m['GA-w']['C'],
            C_twin=m['twin']['C'],
            N_GA=m['GA']['N'],
            N_GAw=m['GA-w']['N'],
        )
        v_jack = dict(
            e_S=g['e_S']['se_draws'] ** 2,
            q=g['q']['se_draws'] ** 2,
            K=g['loss']['se_draws'] ** 2,
        )
        for est, tag in (('GA', 'GA'), ('GA-w', 'GAw'), ('twin', 'twin')):
            v_jack[f'C_{tag}'] = P.linear_stats(groups, per_blk, lambda t, m_, e_=est: P.getter(e_, 'C')(t, m_), False)[2]
            if est != 'twin':
                v_jack[f'N_{tag}'] = P.linear_stats(groups, per_blk, lambda t, m_, e_=est: P.getter(e_, 'N')(t, m_), False)[2]
        return pts, v_jack

    metrics = ('e_S', 'q', 'K', 'C_GA', 'C_GAw', 'C_twin', 'N_GA', 'N_GAw')
    out = {}
    for R in JACK_BLOCK_RS:
        B_blocks = R_FULL // R
        # Cache block tuples? No, each block key is sorted tuple(blk) because subset summaries are order-invariant!
        block_cache = {}

        def get_blk(blk):
            k = tuple(sorted(blk))
            if k not in block_cache:
                block_cache[k] = eval_block(k)
            return block_cache[k]

        def summarise_partition(blocks):
            evals = [get_blk(b) for b in blocks]
            res_p = {}
            for m_ in metrics:
                vals = np.array([e[0][m_] for e in evals], float)
                vj = np.array([e[1][m_] for e in evals], float)
                v_emp = float(np.var(vals, ddof=1)) if len(vals) > 1 else float('nan')
                mvj = float(np.mean(vj))
                ratio = float(mvj / v_emp) if v_emp > 0 else float('nan')
                res_p[m_] = dict(v_emp=v_emp, mean_v_jack=mvj, ratio=ratio, block_values=vals.tolist())
            return res_p

        seq = summarise_partition(seq_partitions[R])
        rand_list = [summarise_partition([perm[i * R:(i + 1) * R] for i in range(B_blocks)]) for perm in rand_perms]
        rand_summary = {}
        for m_ in metrics:
            ve = np.array([r[m_]['v_emp'] for r in rand_list], float)
            vj = np.array([r[m_]['mean_v_jack'] for r in rand_list], float)
            rt = vj / np.where(ve > 0, ve, np.nan)
            rand_summary[m_] = dict(
                mean_v_emp=float(np.nanmean(ve)),
                mean_v_jack=float(np.nanmean(vj)),
                mean_ratio=float(np.nanmean(rt)),
                median_ratio=float(np.nanmedian(rt)),
                ratio_of_means=float(np.nanmean(vj) / np.nanmean(ve)) if np.nanmean(ve) > 0 else float('nan'),
            )
        out[str(R)] = dict(R=R, n_blocks=B_blocks, sequential=seq, random_200=rand_summary)
    return out


def _summarise_ds_setting(args):
    setting, ds = args
    B, clones_all, W, full_GA, groups, loaded = _load_dataset(setting, ds)
    d_units = os.path.join(setting_dir(setting), ds, 'units')
    res_R = {}
    for R in (R_STORED, R_FULL):
        # Verify R=6/R=24 matches protocol_b.summarise_design directly
        groups_p, per_p, _ = P.summarise_design(B, d_units, 'A', R, ests=('GA', 'GA-w'), f=F, W=W, clones_all=clones_all)
        rules = P.rules_on_design(B, groups_p, per_p, 'A')
        g = rules['GA-w']
        res_R[str(R)] = dict(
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
    jack = _jackknife_calibration(B, groups, loaded, clones_all, W)
    return setting, ds, res_R, jack


def _variance_decomposition(per_ds, counted, R_str):
    from scipy.stats import t as student_t
    D = len(counted)
    out = {}
    for metric, key in (('S_eS', 'e_S'), ('P_q', 'q'), ('K_loss', 'loss')):
        thetas = np.array([per_ds[d][R_str][key]['value'] for d in counted], float)
        vc = np.array([per_ds[d][R_str][key]['se_clones'] ** 2 for d in counted], float)
        vd = np.array([per_ds[d][R_str][key]['se_draws'] ** 2 for d in counted], float)
        s_obs_sq = float(np.var(thetas, ddof=1)) if D > 1 else float('nan')
        vc_bar = float(np.mean(vc))
        vd_bar = float(np.mean(vd))
        tau_raw = float(s_obs_sq - vc_bar - vd_bar) if np.isfinite(s_obs_sq) else float('nan')
        tau_sq = max(0.0, tau_raw) if np.isfinite(tau_raw) else float('nan')
        v_tot = tau_sq + vc_bar + vd_bar if np.isfinite(tau_sq) else float('nan')
        crit = float(student_t.ppf(0.95, D - 1)) if D > 1 else float('nan')
        mean_th = float(np.mean(thetas))
        se_obs = float(np.sqrt(s_obs_sq / D)) if D > 1 else float('nan')
        upper = mean_th + crit * se_obs if np.isfinite(crit) else float('nan')
        r_inf_var = max(0.0, s_obs_sq - vd_bar) if np.isfinite(s_obs_sq) else float('nan')
        upper_r_inf = mean_th + crit * float(np.sqrt(r_inf_var / D)) if np.isfinite(crit) else float('nan')
        out[metric] = dict(
            D=D,
            mean=mean_th,
            upper_t95=upper,
            S_obs_sq=s_obs_sq,
            V_clones_bar=vc_bar,
            V_draws_bar=vd_bar,
            tau_sq_raw=tau_raw,
            tau_sq=tau_sq,
            V_tot=v_tot,
            share_draws=float(vd_bar / v_tot) if v_tot > 0 else float('nan'),
            share_clones=float(vc_bar / v_tot) if v_tot > 0 else float('nan'),
            share_datasets=float(tau_sq / v_tot) if v_tot > 0 else float('nan'),
            implied_R_inf_upper=upper_r_inf,
        )
    return out


def analyse(procs):
    jobs = [(s, ds) for s in SETTINGS for ds in U.TIER1]
    with mp.get_context('fork').Pool(min(procs, len(jobs))) as pool:
        rows = pool.map(_summarise_ds_setting, jobs, chunksize=1)
    per = {s: {} for s in SETTINGS}
    jack = {s: {} for s in SETTINGS}
    for s, ds, res_R, jk in rows:
        per[s][ds] = res_R
        jack[s][ds] = jk

    res = dict(made=time.strftime('%Y-%m-%d %H:%M:%S'), settings={}, jackknife=jack)
    for s in SETTINGS:
        r_blocks = {}
        for R in (R_STORED, R_FULL):
            Rk = str(R)
            vals = {ds: dict(e_S=per[s][ds][Rk]['e_S']['value'], q=per[s][ds][Rk]['q']['value'],
                             loss=per[s][ds][Rk]['loss']['value'])
                    for ds in U.TIER1 if per[s][ds][Rk]['guard']}
            five = {ds: v for ds, v in vals.items() if ds != 'crest'}
            r_blocks[Rk] = dict(
                counted=sorted(vals),
                across_six=PC.across(vals),
                across_five_no_crest=PC.across(five),
                variance_decomposition_six=_variance_decomposition(per[s], sorted(vals), Rk),
                variance_decomposition_five=_variance_decomposition(per[s], sorted(five), Rk),
            )
        # Bottleneck classification for K per PLAN.md
        vd6 = r_blocks['6']['variance_decomposition_six']['K_loss']
        vd24 = r_blocks['24']['variance_decomposition_six']['K_loss']
        if vd24['share_datasets'] > 0.50 and vd24['implied_R_inf_upper'] >= P.RULE_K[1]:
            verdict = 'dataset-heterogeneity-limited'
        elif (max(vd6['share_draws'], vd6['share_clones'], vd6['share_datasets']) == vd6['share_draws']
              and (r_blocks['24']['across_six']['K']['upper'] < P.RULE_K[1]
                   or (r_blocks['6']['across_six']['K']['upper'] - r_blocks['24']['across_six']['K']['upper'] > 0.01
                       and vd24['share_draws'] >= max(vd24['share_clones'], vd24['share_datasets'])))):
            verdict = 'draw-limited'
        else:
            verdict = 'mixed'
        # Aggregate jackknife ratios across all 6 datasets
        jk_summary = {}
        for Rk in ('3', '6', '12'):
            jk_summary[Rk] = {}
            for m_ in ('e_S', 'q', 'K', 'C_GA', 'C_GAw', 'C_twin', 'N_GA', 'N_GAw'):
                seq_r = [jack[s][ds][Rk]['sequential'][m_]['ratio'] for ds in U.TIER1]
                rnd_r = [jack[s][ds][Rk]['random_200'][m_]['median_ratio'] for ds in U.TIER1]
                rnd_m = [jack[s][ds][Rk]['random_200'][m_]['ratio_of_means'] for ds in U.TIER1]
                jk_summary[Rk][m_] = dict(
                    seq_median=float(np.nanmedian(seq_r)),
                    seq_per_ds={ds: jack[s][ds][Rk]['sequential'][m_]['ratio'] for ds in U.TIER1},
                    rand200_median_of_medians=float(np.nanmedian(rnd_r)),
                    rand200_median_of_ratio_means=float(np.nanmedian(rnd_m)),
                )
        res['settings'][s] = dict(datasets=per[s], by_R=r_blocks, K_bottleneck=verdict, jackknife_summary=jk_summary)

    # Check R=6 against stored E1 / E16
    e16_stored = json.load(open(os.path.join(PREP, 'E16', 'analysis.json')))
    checks = {}
    for s, ek in (('nominal', 'E1'), ('exact', 'exact')):
        a = res['settings'][s]['by_R']['6']['across_six']
        b = e16_stored['variants'][ek]['across_six']
        checks[s] = max(abs(a[r][x] - b[r][x]) for r in 'SPK' for x in ('mean', 'upper'))
    res['r6_against_stored_max_diff'] = checks

    with open(os.path.join(OUT, 'analysis.json'), 'w') as fh:
        json.dump(res, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))

    lines = ['# E17 Report: 24 Thinning Draws at 12,000 Cells', '',
             f"Generated: {res['made']} | R=6 vs stored E1/E16 max diff: "
             f"nominal `{checks['nominal']:.3e}`, exact `{checks['exact']:.3e}`", '']
    for s in SETTINGS:
        st = res['settings'][s]
        lines += [f"## Setting: `{s}` (K bottleneck: **{st['K_bottleneck']}**)", '',
                  '| R | counted | S mean (upper, holds) | P mean (upper, holds) | K mean (upper, holds) |',
                  '|---|---|---|---|---|']
        for Rk in ('6', '24'):
            ax = st['by_R'][Rk]['across_six']
            lines.append(
                f"| {Rk} | {len(ax['datasets'])} | "
                f"{ax['S']['mean']:.4f} ({ax['S']['upper']:.4f}, {ax['S']['holds']}) | "
                f"{ax['P']['mean']:.4f} ({ax['P']['upper']:.4f}, {ax['P']['holds']}) | "
                f"{ax['K']['mean']:.4f} ({ax['K']['upper']:.4f}, {ax['K']['holds']}) |")
        lines += ['', '### Variance decomposition across the six datasets', '',
                  '| R | metric | S_obs^2 | V_clones_bar | V_draws_bar | tau^2 (raw) | shares (draws / clones / datasets) | implied R->inf upper |',
                  '|---|---|---|---|---|---|---|---|']
        for Rk in ('6', '24'):
            vd = st['by_R'][Rk]['variance_decomposition_six']
            for mk, label in (('S_eS', 'e_S'), ('P_q', 'q'), ('K_loss', 'K')):
                x = vd[mk]
                lines.append(
                    f"| {Rk} | {label} | {x['S_obs_sq']:.3e} | {x['V_clones_bar']:.3e} | {x['V_draws_bar']:.3e} | "
                    f"{x['tau_sq']:.3e} ({x['tau_sq_raw']:.3e}) | "
                    f"{100*x['share_draws']:.1f}% / {100*x['share_clones']:.1f}% / {100*x['share_datasets']:.1f}% | "
                    f"{x['implied_R_inf_upper']:.4f} |")
        lines += ['', '### Delete-one-draw jackknife vs empirical block variance (`V_jack / V_emp`)', '',
                  '| R | metric | sequential median across 6 ds | 200-partition median of ratio-of-means |',
                  '|---|---|---|---|']
        for Rk in ('3', '6', '12'):
            for mk in ('e_S', 'q', 'K', 'C_GAw', 'N_GAw'):
                js = st['jackknife_summary'][Rk][mk]
                lines.append(f"| {Rk} | {mk} | {js['seq_median']:.3f} | {js['rand200_median_of_ratio_means']:.3f} |")
        lines.append('')
    with open(os.path.join(OUT, 'REPORT.md'), 'w') as fh:
        fh.write('\n'.join(lines))
    print(open(os.path.join(OUT, 'REPORT.md')).read(), flush=True)
    return 0


def main(argv):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='act', required=True)
    p_vs = sub.add_parser('verify-stored')
    p_vs.add_argument('--cores', default='48-95')
    p_vs.add_argument('--save', action='store_true')
    p_vs.add_argument('--datasets', default='')
    p_vs.add_argument('--draws', default='')
    p_vc = sub.add_parser('verify-child')
    p_vc.add_argument('tasks_file')
    p_vc.add_argument('out_file')
    p_run = sub.add_parser('run')
    p_run.add_argument('--cores', default='48-95')
    p_wk = sub.add_parser('worker')
    p_wk.add_argument('--me', type=int, required=True)
    p_wk.add_argument('--n', type=int, required=True)
    p_wk.add_argument('--core', type=int, required=True)
    p_an = sub.add_parser('analyse')
    p_an.add_argument('--cores', default='48-95')
    a = ap.parse_args(argv)
    if a.act == 'verify-stored':
        ds = [x for x in a.datasets.split(',') if x] or None
        dr = [int(x) for x in a.draws.split(',') if x] if a.draws else None
        return verify_stored(PU.cores_of(a.cores), save=a.save, datasets=ds, draws=dr)
    if a.act == 'verify-child':
        return _verify_child(a.tasks_file, a.out_file)
    if a.act == 'run':
        return run(PU.cores_of(a.cores))
    if a.act == 'worker':
        return worker(a.me, a.n, a.core)
    if a.act == 'analyse':
        return analyse(min(48, len(PU.cores_of(a.cores))))
    return 2


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
