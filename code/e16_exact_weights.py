"""E16: GA-w with the exact inverse inclusion probability as the design weight.

protocol_b.thin (and prep_units.thin_gate) keeps k = int(round(0.2 n)) of the n unscored cells of the thinned end
population; E1 gives each kept cell the weight int(round(1 / 0.2)) = 5. Under simple random sampling without
replacement the inclusion probability is k / n, so the Horvitz-Thompson weight is n / k, which is 5 only when 5 divides n.

  count                     n, k and n / k for every fate (tier-1 and rodriguez), k checked against the stored
                            E1 masks -> results/prep/E16/count.json
  unit <ds> <fate> <draw>   one unit at the exact weight, timed under the contract (one thread, one core), compared
                            with the stored E1 and E13_1.0 files; also GA-w at weight 5.0 by the weighted covariance,
                            which must equal E13_1.0's GA-w -> results/prep/E16/timing_<ds>_<fate>_<draw>.json
  run --cores 0-17          one worker per core at one thread under parallel_units.CONTRACT; waits for all
  worker --me i --n N       started by run
  analyse [--procs 18]      the three rules at the exact weight; E1 and E13_1.0 recomputed from their stored units;
                            the largest share changes; and where the change from E1 comes from (each fate's part of
                            the change in e_S; the exact run with the largest part put back to E1's)
                            -> results/prep/E16/analysis.json
  fate <ds> <fate>          one fate per draw: share changes against E1, shift and noise per pair of draws, and the
                            edges of the weighted graph that differ between weight 5 and n / k
                            -> results/prep/E16/fate_<ds>_<fate>.json

The weighted estimate is prep_units.estimates in E13's mode 'frac' (components from the weighted covariance by
pcs_frac, exact neighbours, lists cut where the summed weight reaches k - 1, walk weights W_ij = A_ij m_j) with
m = n / k on the kept cells of the thinned population and 1 elsewhere. The masks are prep_units.thin_gate's for gate
'f0.2' (E1's and E13's: the same seeds, kept cells and twins); GA and the twin are recomputed as run_task computes them.
Units are written in protocol_b's layout under results/prep/E16/GA/<ds>/units/ (unit keys keep, read, GA, GA-w, plus
weight, n_end, n_kept; the twin's TA_... keys keep, read, GA), with full.npz holding the full snapshot's GA from
results/prep/<ds>/full.npz, so protocol_b.summarise_design and rules_on_design apply unchanged. The analysis is
prep_units.analyse's (clone bootstrap + delete-one-draw jackknife; protocol_confirm.across for the six-dataset mean and
one-sided 95% t upper limit), applied to this folder and, recomputed from their stored units, to E1 and E13_1.0.
Nothing outside results/prep/E16 is written.

Run from the project root with the matrix interpreter:
  <scrl2-paper>/env/matrix/bin/python -B code/e16_exact_weights.py count
"""
import argparse
import fcntl
import glob
import json
import os
import socket
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CODE = os.path.join(ROOT, 'code')
sys.path.insert(0, CODE)
import prep_units as U  # noqa: E402
import protocol_b as P  # noqa: E402

PREP = os.path.join(ROOT, 'results', 'prep')
OUT = os.path.join(ROOT, 'results', 'prep', 'E16')
F = 0.2
R = U.R
GATE = 'f0.2'
STORED = {'E1': os.path.join(PREP, 'E1', 'GA'), 'E13_1.0': os.path.join(PREP, 'E13_1.0', 'GA')}
VARIANTS = {'exact': os.path.join(OUT, 'GA'), **STORED}


def say(path, text):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'a') as fh:
        fh.write(line + '\n')
    print(line, flush=True)


def unit_of(fate, draw):
    return dict(design='A', group=fate, f=F, draw=draw)


def unit_paths(folder, ds, fate, draw):
    d = os.path.join(folder, ds, 'units')
    u = unit_of(fate, draw)
    return os.path.join(d, P.unit_name(u) + '.npz'), os.path.join(d, P.unit_name(u, twin=True) + '.npz')


def load_full(ds):
    return dict(np.load(os.path.join(PREP, ds, 'full.npz')))


# ---------------------------------------------------------------------------------------------------------- count
def exact_weight(n):
    k = int(round(F * n))
    return k, n / k


def count():
    res = dict(note='n = unscored cells of the fate\'s end population (prep_units.gate_cells), k = int(round(0.2 n)) '
                    'kept (checked against every stored E1 mask), exact weight n / k; E1 uses 5', datasets={})
    for ds in U.DATASETS:
        B = U.load_bundle(PREP, ds)
        rows = {}
        for fate in B['ends']:
            E, _ = U.gate_cells(B, None, fate, None)
            n = len(E)
            k, w = exact_weight(n)
            kept_stored = []
            for s in range(R):
                z = np.load(unit_paths(STORED['E1'], ds, fate, s)[0])
                kept_stored.append(int(z['keep'][E].sum()))
            assert all(x == k for x in kept_stored), (ds, fate, k, kept_stored)
            rows[fate] = dict(n=n, k=k, weight=w, differs=bool(w != 5.0), relative_deviation=w / 5 - 1)
        res['datasets'][ds] = rows

    def summary(dss):
        fates = [(ds, f, r) for ds in dss for f, r in res['datasets'][ds].items()]
        ws = [r['weight'] for _, _, r in fates]
        worst = max(fates, key=lambda x: abs(x[2]['relative_deviation']))
        return dict(fates=len(fates), differ=int(sum(r['differs'] for _, _, r in fates)),
                    weight_min=float(min(ws)), weight_max=float(max(ws)),
                    above_5=int(sum(w > 5 for w in ws)), below_5=int(sum(w < 5 for w in ws)),
                    largest_relative_deviation=dict(dataset=worst[0], fate=worst[1], **worst[2]),
                    mean_abs_relative_deviation=float(np.mean([abs(r['relative_deviation']) for _, _, r in fates])))
    res['tier1'] = summary(U.TIER1)
    res['rodriguez'] = summary(('rodriguez',))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'count.json'), 'w') as fh:
        json.dump(res, fh, indent=1)
    for ds in U.DATASETS:
        print(ds, ', '.join(f"{f} {r['k']}/{r['n']} ({r['weight']:.4f})" for f, r in res['datasets'][ds].items()))
    print(json.dumps({k: res[k] for k in ('tier1', 'rodriguez')}, indent=1))
    return 0


# ------------------------------------------------------------------------------------------------------------ units
def run_exact(B, full, fate, draw, with_w5=False):
    """prep_units.run_task for gate f0.2 with one weighting: mode 'frac' at m = n / k on the kept cells."""
    keep, kept, E, read = U.thin_gate(B, full, fate, draw, GATE)
    kidx = np.flatnonzero(keep)
    n = len(E)
    k, w = exact_weight(n)
    assert len(kept) == k and np.isin(kept, E).all()
    weightings = {}
    for name, wt in (('exact', w),) + ((('w5', 5.0),) if with_w5 else ()):
        m = np.ones(B['n'], float)
        m[kept] = wt
        weightings[name] = (m[kidx], 'frac')
    est, west = U.estimates(B, kidx, weightings, ('GA',), B['is_start'])
    pos = np.full(B['n'], -1)
    pos[kidx] = np.arange(len(kidx))
    tk = P.twin_keep(B, unit_of(fate, draw), int(keep.sum()), read)
    tidx = np.flatnonzero(tk)
    test, _ = U.estimates(B, tidx, {}, ('GA',), B['is_start'])
    tpos = np.full(B['n'], -1)
    tpos[tidx] = np.arange(len(tidx))
    unit = dict(keep=keep, read=read, GA=est['GA'][pos[read]], **{'GA-w': west['exact']['GA'][pos[read]]},
                weight=np.float64(w), n_end=np.int64(n), n_kept=np.int64(k))
    twin = dict(keep=tk, read=read, GA=test['GA'][tpos[read]])
    extra = {'GA-w_5': west['w5']['GA'][pos[read]]} if with_w5 else {}
    return unit, twin, extra


def maxdiff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        return float('inf')
    ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    same_nan = np.array_equal(np.isfinite(a).all(1), np.isfinite(b).all(1))
    d = float(np.abs(a[ok] - b[ok]).max()) if ok.any() else 0.0
    return d if same_nan else float('inf')


def compare_stored(ds, fate, draw, unit, twin, extra=None):
    out = {}
    for name, folder in STORED.items():
        p, q = unit_paths(folder, ds, fate, draw)
        s, t = dict(np.load(p)), dict(np.load(q))
        rec = dict(keep_equal=bool(np.array_equal(s['keep'], unit['keep'])),
                   read_equal=bool(np.array_equal(s['read'], unit['read'])),
                   twin_keep_equal=bool(np.array_equal(t['keep'], twin['keep'])),
                   GA=maxdiff(s['GA'], unit['GA']), twin_GA=maxdiff(t['GA'], twin['GA']),
                   GAw_exact_vs_stored_GAw=maxdiff(s['GA-w'], unit['GA-w']))
        if extra:
            rec['GAw_w5_vs_stored_GAw'] = maxdiff(s['GA-w'], extra['GA-w_5'])
        out[name] = rec
    return out


def child_env():
    import parallel_units as PU
    return dict(PU.contract_env(1), EXACT_WEIGHTS_CHILD='1')


def one_unit(ds, fate, draw, core):
    """Under the contract (re-executed in a child at one thread on one core): one unit, timed and compared."""
    if os.environ.get('EXACT_WEIGHTS_CHILD') != '1':
        return subprocess.run(['taskset', '-c', str(core), sys.executable, '-I', '-B', os.path.abspath(__file__),
                               'unit', ds, fate, str(draw), '--core', str(core)], env=child_env()).returncode
    import resource
    B = U.load_bundle(PREP, ds)
    full = load_full(ds)
    t0 = time.time()
    unit, twin, _ = run_exact(B, full, fate, draw)
    t_exact = time.time() - t0
    t0 = time.time()
    _, _, extra = run_exact(B, full, fate, draw, with_w5=True)
    t_both = time.time() - t0
    rec = dict(ds=ds, fate=fate, draw=draw, core=core, weight=float(unit['weight']), n_end=int(unit['n_end']),
               n_kept=int(unit['n_kept']), seconds_unit=t_exact, seconds_unit_plus_w5=t_both,
               max_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
               env={k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OPENBLAS_CORETYPE',
                                                    'NUMBA_CPU_NAME', 'NUMBA_CPU_FEATURES', 'NPY_DISABLE_CPU_FEATURES')},
               compare=compare_stored(ds, fate, draw, unit, twin, extra))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"timing_{ds}_{fate.replace('/', '_')}_{draw}.json"), 'w') as fh:
        json.dump(rec, fh, indent=1)
    print(json.dumps(rec, indent=1), flush=True)
    return 0


def tasks_all():
    tasks = []
    for ds in U.TIER1:
        B = U.load_bundle(PREP, ds)
        tasks += [dict(ds=ds, fate=f, draw=s) for f in B['ends'] for s in range(R)]
    return tasks


def task_done(t):
    return all(os.path.exists(p) for p in unit_paths(VARIANTS['exact'], t['ds'], t['fate'], t['draw']))


def worker(me, n):
    from machine import heavy_window
    tasks = tasks_all()
    order = tasks[me::n] + [t for i, t in enumerate(tasks) if i % n != me]
    log = os.path.join(OUT, 'logs', f'worker_{me:02d}.log')
    cache, done = {}, 0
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
            t0 = time.time()
            unit, twin, _ = run_exact(B, full, t['fate'], t['draw'])
            path, tpath = unit_paths(VARIANTS['exact'], t['ds'], t['fate'], t['draw'])
            for p, z in ((path, unit), (tpath, twin)):
                os.makedirs(os.path.dirname(p), exist_ok=True)
                np.savez_compressed(p + '.partial.npz', **z)
            os.replace(path + '.partial.npz', path)
            os.replace(tpath + '.partial.npz', tpath)
            done += 1
            say(log, f"{t['ds']} {t['fate']} {t['draw']}: weight {float(unit['weight']):.6f}, "
                     f"{time.time() - t0:.1f} s")
        finally:
            os.close(fd)
            os.remove(lock)
    say(log, f'worker {me}: done, {done} tasks')
    return 0


def run(cores):
    import parallel_units as PU
    from machine import heavy_window
    for d in ('logs', 'locks'):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    log = os.path.join(OUT, 'run.log')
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
    for ds in U.TIER1:
        fp = os.path.join(VARIANTS['exact'], ds, 'units', 'full.npz')
        if not os.path.exists(fp):
            os.makedirs(os.path.dirname(fp), exist_ok=True)
            np.savez_compressed(fp, GA=load_full(ds)['GA'])
    tasks = tasks_all()
    todo = [t for t in tasks if not task_done(t)]
    say(log, f'run: {len(todo)} of {len(tasks)} tasks, {len(cores)} workers of 1 thread on cores {cores}, '
             f'host {socket.gethostname()}')
    t0 = time.time()
    env = child_env()
    procs = [subprocess.Popen(['taskset', '-c', str(c), sys.executable, '-I', '-B', os.path.abspath(__file__),
                               'worker', '--me', str(i), '--n', str(len(cores))],
                              env=env, stdout=subprocess.DEVNULL,
                              stderr=open(os.path.join(OUT, 'logs', f'worker_{i:02d}.err'), 'a'))
             for i, c in enumerate(cores)]
    rcs = [p.wait() for p in procs]
    left = [t for t in tasks if not task_done(t)]
    say(log, f'run: workers ended (exits {sorted(set(rcs))}) after {time.time() - t0:.0f} s; {len(left)} tasks left')
    return 0 if not left and not any(rcs) else 1


# ---------------------------------------------------------------------------------------------------------- analyse
def summarise_one(args):
    """prep_units.analyse for one folder and dataset: the guard and rules S, P, K for GA-w."""
    variant, ds = args
    B = U.load_bundle(PREP, ds)
    clones_all, W = P.clone_weights(B)
    d = os.path.join(VARIANTS[variant], ds, 'units')
    groups, per, _ = P.summarise_design(B, d, 'A', R, ests=('GA', 'GA-w'), f=F, W=W, clones_all=clones_all)
    rules = P.rules_on_design(B, groups, per, 'A')
    g = rules['GA-w']
    by_fate = {x: dict(**{f'{w}_{e}': per[x]['rec'][e][w] for e in ('GA', 'GA-w', 'twin') for w in 'CN'},
                       skill_GA=per[x]['rec']['skill']['GA']['mean'], skill_GAw=per[x]['rec']['skill']['GA-w']['mean'])
               for x in groups}
    return variant, ds, dict(guard=rules['guard']['holds'], C_GA=rules['guard']['C_GA'],
                             C_twin=rules['guard']['C_twin'], e_S=g['e_S'], q=g['q'], loss=g.get('loss'),
                             rule_S=g['rule_S'], rule_P=g['rule_P'], rule_K=g.get('rule_K'), means=rules['means'],
                             by_fate=by_fate)


def points(by_fate):
    """The point values of e_S, q and the loss from the per-fate terms (protocol_b.ratio_stats, rules_on_design)."""
    s = {k: sum(v[k] for v in by_fate.values()) for k in next(iter(by_fate.values()))}
    return dict(e_S=(s['C_GA-w'] - s['C_twin']) / (s['C_GA'] - s['C_twin']),
                q=(s['N_GA-w'] - s['N_GA']) / (s['C_GA'] - s['C_GA-w']),
                loss=(s['skill_GA'] - s['skill_GAw']) / len(by_fate))


def share_changes(ds, B):
    """Per fate and draw: the largest |GA-w(exact) - GA-w(comparator)| over read cells and fate columns (cells with a
    finite estimate in both); also GA and the twin against both stored folders (the same computation: expected 0)."""
    worst = {c: dict(value=-1.0) for c in STORED}
    same = {c: dict(GA=0.0, twin=0.0, keep_equal=True, twin_keep_equal=True) for c in STORED}
    weight5 = {c: 0.0 for c in STORED}
    per_fate, per_draw = {}, {}
    for fate in B['ends']:
        pf = {c: 0.0 for c in STORED}
        per_draw[fate] = {c: [] for c in (*STORED, 'E13_1.0_vs_E1')}
        for s in range(R):
            p, q = unit_paths(VARIANTS['exact'], ds, fate, s)
            a, at = dict(np.load(p)), dict(np.load(q))
            x0 = dict(np.load(unit_paths(STORED['E1'], ds, fate, s)[0]))['GA-w']        # the component method alone
            y0 = dict(np.load(unit_paths(STORED['E13_1.0'], ds, fate, s)[0]))['GA-w']
            ok0 = np.isfinite(x0).all(1) & np.isfinite(y0).all(1)
            per_draw[fate]['E13_1.0_vs_E1'].append(float(np.abs(x0[ok0] - y0[ok0]).max()) if ok0.any() else 0.0)
            for c, folder in STORED.items():
                sp_, sq_ = unit_paths(folder, ds, fate, s)
                b, bt = dict(np.load(sp_)), dict(np.load(sq_))
                assert np.array_equal(a['read'], b['read'])
                same[c]['keep_equal'] &= bool(np.array_equal(a['keep'], b['keep']))
                same[c]['twin_keep_equal'] &= bool(np.array_equal(at['keep'], bt['keep']))
                same[c]['GA'] = max(same[c]['GA'], maxdiff(a['GA'], b['GA']))
                same[c]['twin'] = max(same[c]['twin'], maxdiff(at['GA'], bt['GA']))
                x, y = np.asarray(a['GA-w'], float), np.asarray(b['GA-w'], float)
                ok = np.isfinite(x).all(1) & np.isfinite(y).all(1)
                if not ok.any():
                    continue
                dd = np.abs(x[ok] - y[ok])
                v = float(dd.max())
                pf[c] = max(pf[c], v)
                per_draw[fate][c].append(v)
                if float(a['weight']) == 5.0:
                    weight5[c] = max(weight5[c], v)
                if v > worst[c]['value']:
                    i, j = np.unravel_index(int(np.argmax(dd)), dd.shape)
                    cell = int(a['read'][np.flatnonzero(ok)[i]])
                    worst[c] = dict(value=v, fate=fate, draw=s, cell=cell, share_of=B['ends'][j],
                                    exact=float(x[ok][i, j]), comparator=float(y[ok][i, j]), weight=float(a['weight']),
                                    cells_compared=int(ok.sum()), cells_read=int(len(ok)))
        per_fate[fate] = pf
    return dict(largest=worst, per_fate=per_fate, per_fate_draw=per_draw, weight5_fates_max_change=weight5,
                same_masks_and_GA=same)


def analyse(procs):
    import multiprocessing as mp
    import protocol_confirm as PC
    t0 = time.time()
    jobs = [(v, ds) for v in VARIANTS for ds in U.TIER1]
    with mp.get_context('fork').Pool(min(procs, len(jobs))) as pool:
        out = pool.map(summarise_one, jobs, chunksize=1)
    per = {v: {} for v in VARIANTS}
    for v, ds, rec in out:
        per[v][ds] = rec
    res = dict(made=time.strftime('%Y-%m-%d %H:%M:%S'), note='exploratory; E1 and E13_1.0 recomputed from their stored '
               'units with the same functions as prep_units.analyse', variants={})
    for v in VARIANTS:
        values = {ds: dict(e_S=r['e_S']['value'], q=r['q']['value'], loss=r['loss']['value'])
                  for ds, r in per[v].items() if r['guard']}
        five = {ds: x for ds, x in values.items() if ds != 'crest'}
        res['variants'][v] = dict(folder=os.path.relpath(VARIANTS[v], ROOT), datasets=per[v], counted=sorted(values),
                                  across_six=PC.across(values), across_five_no_crest=PC.across(five),
                                  means_five_no_crest={m: float(np.mean([x[m] for x in five.values()]))
                                                       for m in ('e_S', 'q', 'loss')})
    stored = json.load(open(os.path.join(PREP, 'analysis.json')))['analyses']
    b3 = {}
    for v in STORED:
        a, b = stored[f'{v}|GA']['across'], res['variants'][v]['across_six']
        b3[v] = dict(stored={r: dict(mean=a[r]['mean'], upper=a[r]['upper']) for r in 'SPK'},
                     recomputed={r: dict(mean=b[r]['mean'], upper=b[r]['upper']) for r in 'SPK'},
                     max_abs_difference=max(abs(a[r][x] - b[r][x]) for r in 'SPK' for x in ('mean', 'upper')))
    res['stored_against_recomputed'] = b3
    # where the change from E1 comes from: each fate's share of the change in its dataset's e_S (the denominator,
    # C(GA) - C(twin), is the same in both); then the exact run with the largest single fate's GA-w terms put back to
    # E1's, read across datasets as protocol_confirm.across reads the point values
    for v in VARIANTS:
        for ds, r in per[v].items():
            pt = points(r['by_fate'])
            assert all(abs(pt[m] - r[m]['value']) < 1e-12 for m in pt), (v, ds, pt)
    contrib = {}
    for ds in U.TIER1:
        ex, e1 = per['exact'][ds]['by_fate'], per['E1'][ds]['by_fate']
        den = sum(x['C_GA'] - x['C_twin'] for x in e1.values())
        contrib[ds] = {g: (ex[g]['C_GA-w'] - e1[g]['C_GA-w']) / den for g in e1}
    top_ds, top_g = max(((d, g) for d in contrib for g in contrib[d]), key=lambda x: abs(contrib[x[0]][x[1]]))
    mixed = {d: dict(per['exact'][d]['by_fate']) for d in U.TIER1}
    mixed[top_ds][top_g] = per['E1'][top_ds]['by_fate'][top_g]
    cf = {d: points(mixed[d]) for d in U.TIER1}
    res['decomposition'] = dict(
        note='contribution of each fate to e_S(exact) - e_S(E1) of its dataset: (C_g(GA-w, exact) - C_g(GA-w, E1)) / '
             'sum_g (C_g(GA) - C_g(twin)); counterfactual: the exact run with the largest contributor\'s GA-w terms '
             'taken from E1 (point values; across = protocol_confirm.across on them)',
        e_S_change_by_fate=contrib, largest=dict(dataset=top_ds, fate=top_g, contribution=contrib[top_ds][top_g]),
        counterfactual=dict(datasets=cf, across_six=PC.across(cf),
                            across_five_no_crest=PC.across({d: x for d, x in cf.items() if d != 'crest'})))
    ch = {}
    for ds in U.TIER1:
        ch[ds] = share_changes(ds, U.load_bundle(PREP, ds))
    overall = {}
    for c in STORED:
        best = max(U.TIER1, key=lambda d: ch[d]['largest'][c]['value'])
        overall[c] = dict(dataset=best, **ch[best]['largest'][c],
                          by_dataset={d: ch[d]['largest'][c]['value'] for d in U.TIER1},
                          weight5_fates_max_change=max(ch[d]['weight5_fates_max_change'][c] for d in U.TIER1))
    units = {c: [v for d in U.TIER1 for f in ch[d]['per_fate_draw'].values() for v in f[c]]
             for c in (*STORED, 'E13_1.0_vs_E1')}
    res['share_changes'] = dict(note='max |GA-w(exact) - GA-w(comparator)| over read cells (finite in both), fate '
                                     'columns, fates and draws; units_over: of the 234 units, how many move some share '
                                     'by more than the threshold (E13_1.0_vs_E1: the component method alone, weight 5)',
                                overall=overall, by_dataset=ch,
                                units_over={c: {str(t): int(sum(v > t for v in vs)) for t in (0.001, 0.01, 0.05, 0.1)}
                                            for c, vs in units.items()})
    logs = sorted(glob.glob(os.path.join(OUT, 'logs', 'worker_*.log')))
    secs = []
    for p in logs:
        with open(p) as fh:
            secs += [float(ln.rsplit(',', 1)[1].strip().split()[0]) for ln in fh if ln.rstrip().endswith(' s')
                     and 'weight' in ln]
    res['unit_seconds'] = dict(n=len(secs), mean=float(np.mean(secs)) if secs else None,
                               min=float(np.min(secs)) if secs else None, max=float(np.max(secs)) if secs else None)
    res['analyse_seconds'] = time.time() - t0
    with open(os.path.join(OUT, 'analysis.json'), 'w') as fh:
        json.dump(res, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    for v in VARIANTS:
        x, y = res['variants'][v]['across_six'], res['variants'][v]['across_five_no_crest']
        print(f"{v:8s} six: S {x['S']['mean']:.4f} ({x['S']['upper']:.4f}) P {x['P']['mean']:.4f} "
              f"({x['P']['upper']:.4f}) K {x['K']['mean']:.4f} ({x['K']['upper']:.4f}) | five: S {y['S']['mean']:.4f} "
              f"({y['S']['upper']:.4f}) P {y['P']['mean']:.4f} ({y['P']['upper']:.4f}) K {y['K']['mean']:.4f} "
              f"({y['K']['upper']:.4f})", flush=True)
    print(json.dumps(b3, indent=1))
    print(json.dumps({c: {k: v for k, v in o.items() if k != 'by_dataset'} for c, o in overall.items()}, indent=1))
    print('units moving some share by more than t:', json.dumps(res['share_changes']['units_over']), flush=True)
    dc = res['decomposition']
    x = dc['counterfactual']['across_six']
    print(f"largest contributor {dc['largest']}; counterfactual six: S {x['S']['mean']:.4f} ({x['S']['upper']:.4f}) "
          f"P {x['P']['mean']:.4f} ({x['P']['upper']:.4f}) K {x['K']['mean']:.4f} ({x['K']['upper']:.4f})", flush=True)
    return 0


def fate_detail(ds, fate, core):
    """One fate, per draw: how far the exact weight moves GA-w from E1 (read cells, shares), the draw's shift and noise
    pairs, and the weighted graph itself (pcs_frac at 5.0 and at n / k, exact neighbours: edges of the 15-NN lists
    and of the lists cut by weight that differ). Under the contract, in a child; -> results/prep/E16/fate_<ds>_<fate>.json"""
    if os.environ.get('EXACT_WEIGHTS_CHILD') != '1':
        return subprocess.run(['taskset', '-c', str(core), sys.executable, '-I', '-B', os.path.abspath(__file__),
                               'fate', ds, fate, '--core', str(core)], env=child_env()).returncode
    import itertools
    import test_b as TB
    B = U.load_bundle(PREP, ds)
    full = load_full(ds)
    ref = full['GA']
    rows = []
    A = {v: [] for v in ('E1', 'exact')}
    for s in range(R):
        a = dict(np.load(unit_paths(VARIANTS['exact'], ds, fate, s)[0]))
        b = dict(np.load(unit_paths(STORED['E1'], ds, fate, s)[0]))
        A['exact'].append(a['GA-w'])
        A['E1'].append(b['GA-w'])
        ok = np.isfinite(a['GA-w']).all(1) & np.isfinite(b['GA-w']).all(1)
        d = np.abs(a['GA-w'][ok] - b['GA-w'][ok]).max(1)
        keep, kept, E, read = U.thin_gate(B, full, fate, s, GATE)
        kidx = np.flatnonzero(keep)
        graphs = {}
        for name, wt in (('w5', 5.0), ('exact', float(a['weight']))):
            m = np.ones(B['n'], float)
            m[kept] = wt
            Dw, _ = U.neighbours_exact(U.pcs_frac(B, kidx, m[kidx]))
            graphs[name] = (Dw, TB.weighted_lists(Dw, m[kidx]))
        e5, ex = ((graphs[k][0] > 0).astype(np.int8) for k in ('w5', 'exact'))
        l5, lx = ((graphs[k][1] > 0).astype(np.int8) for k in ('w5', 'exact'))
        rows.append(dict(draw=s, weight=float(a['weight']), read_cells=int(ok.sum()),
                         max_share_change=float(d.max()), cells_changed_over_0_01=int((d > 0.01).sum()),
                         cells_changed_over_0_05=int((d > 0.05).sum()),
                         knn_edges=int(e5.nnz), knn_edges_differing=int((e5 != ex).count_nonzero()),
                         cut_list_edges=int(l5.nnz), cut_list_edges_differing=int((l5 != lx).count_nonzero())))
    read = dict(np.load(unit_paths(VARIANTS['exact'], ds, fate, 0)[0]))['read']
    pairs = {}
    for v in A:
        X_ = np.array(A[v])
        ok = np.isfinite(X_).all(axis=(0, 2)) & np.isfinite(ref[read]).all(1)
        dev = X_[:, ok] - ref[read][ok][None]
        pairs[v] = {f'{i}-{j}': dict(C=float((dev[i] * dev[j]).sum(1).mean()),
                                     N=float(0.5 * ((X_[i, ok] - X_[j, ok]) ** 2).sum(1).mean()))
                    for i, j in itertools.combinations(range(R), 2)}
    rec = dict(ds=ds, fate=fate, draws=rows, pairs=pairs)
    with open(os.path.join(OUT, f"fate_{ds}_{fate.replace('/', '_')}.json"), 'w') as fh:
        json.dump(rec, fh, indent=1)
    for r in rows:
        print(json.dumps(r), flush=True)
    return 0


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('act', choices=('count', 'unit', 'run', 'worker', 'analyse', 'fate'))
    ap.add_argument('rest', nargs='*')
    ap.add_argument('--cores', default='0-17')
    ap.add_argument('--core', type=int, default=0)
    ap.add_argument('--me', type=int, default=0)
    ap.add_argument('--n', type=int, default=1)
    ap.add_argument('--procs', type=int, default=18)
    a = ap.parse_args(argv)
    if a.act == 'count':
        return count()
    if a.act == 'unit':
        ds, fate, draw = a.rest
        return one_unit(ds, fate, int(draw), a.core)
    if a.act == 'run':
        import parallel_units as PU
        return run(PU.cores_of(a.cores))
    if a.act == 'worker':
        return worker(a.me, a.n)
    if a.act == 'fate':
        ds, fate = a.rest
        return fate_detail(ds, fate, a.core)
    if os.environ.get('EXACT_WEIGHTS_CHILD') != '1':                   # the analysis, too, at one thread per process
        import parallel_units as PU
        return subprocess.run(['taskset', '-c', ','.join(map(str, PU.cores_of(a.cores))), sys.executable, '-I', '-B',
                               os.path.abspath(__file__), 'analyse', '--procs', str(a.procs)],
                              env=child_env()).returncode
    return analyse(a.procs)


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
