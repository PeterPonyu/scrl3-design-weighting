"""E18: Full-size snapshots without the 12,000-cell cap (nominal w=5 and exact w=n/k).

Implements PLAN.md under results/prep/E18/:
  prepare   Locate or build true-size snapshots (asserting reserved-clone exclusion & truth checks),
            assemble full-size bundles via protocol_adapter logic, and build 1-thread full.npz.
  probe     Measure 1-thread wall time and VmHWM peak RSS on draw 0, first fate per dataset.
  run       Run F=0.2, R=6 units under separate nominal/ and exact/ settings with memory-aware W_d.
  analyse   Evaluate common-fate projected+renormalised primary reading vs 12k E1/E16 and
            all-fate secondary reading, plus PC.across across qualifying datasets.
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

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
PREP = os.path.join(ROOT, 'results', 'prep')
OUT = os.path.join(PREP, 'E18')
SETTINGS = ('nominal', 'exact')
CORE_DATASETS = ('cordblood', 'crest', 'ctm_lsk', 'cytokine')
OPTIONAL_DATASETS = ('invivo', 'ctm_iep')
ID = {'invivo': 'C1', 'cytokine': 'C2', 'ctm_lsk': 'C3', 'ctm_iep': 'C4', 'crest': 'C5', 'cordblood': 'C8'}
R = 6
F = 0.2

sys.path.insert(0, HERE)
import e16_exact_weights as E16  # noqa: E402
import parallel_units as PU  # noqa: E402
import prep_units as U  # noqa: E402
import protocol_adapter as PA  # noqa: E402
import protocol_b as P  # noqa: E402
import protocol_confirm as PC  # noqa: E402
import test_b as TB  # noqa: E402


def say(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {text}"
    print(line, flush=True)
    with open(path, 'a') as fh:
        fh.write(line + '\n')


def _add_bench_paths():
    for p in (os.path.join(PA.HARNESS, 'benchmark'),
              os.path.join(PA.HARNESS, 'benchmark', 'confirm')):
        if p not in sys.path:
            sys.path.insert(0, p)


def _peak_rss_gib():
    try:
        with open('/proc/self/status') as fh:
            for ln in fh:
                if ln.startswith('VmHWM:'):
                    kb = int(ln.split()[1])
                    return kb / (1024.0 * 1024.0)
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def _find_or_build_snapshot(ds, allow_build=True):
    """Find an existing true-size snapshot (A1 truesize or confirm full-size) or build it via inputs.py."""
    _add_bench_paths()
    import meta as META  # noqa: E402
    import inputs as INP  # noqa: E402

    code = ID[ds]
    try:
        m = META.READERS[ds]()
    except FileNotFoundError as exc:
        return None, f'PENDING: missing raw data ({exc})'
    n_full = int(m['cells'])
    search_roots = [
        os.path.join(PA.HARNESS, 'results', 'benchmark', 'beside', 'truesize', 'inputs'),
        os.path.join(PA.HARNESS, 'results', 'benchmark', 'confirm', 'inputs'),
        os.path.join(OUT, 'snapshots'),
    ]
    candidates = []
    for root in search_roots:
        if os.path.isdir(root):
            candidates.extend(sorted(glob.glob(os.path.join(root, f'{code}_*'))))
    # Also exact name OUT/snapshots/<ds>_full
    candidates.append(os.path.join(OUT, 'snapshots', f'{code}_{n_full}'))
    for cand in candidates:
        man_p = os.path.join(cand, 'manifest.json')
        obs_p = os.path.join(cand, 'obs.csv')
        pca_p = os.path.join(cand, 'pca50.npy')
        if os.path.exists(man_p) and os.path.exists(obs_p) and os.path.exists(pca_p):
            man = json.load(open(man_p))
            if (man.get('dataset') == ds and int(man.get('cells', -1)) == n_full
                    and int(man.get('limit', -1)) >= n_full):
                return cand, None
    if not allow_build:
        return None, f'PENDING: full-size snapshot for {ds} ({n_full} cells) not found'
    dest = os.path.join(OUT, 'snapshots', f'{code}_{n_full}')
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    INP.build(ds, n_full, dest)
    return dest, None


def _assemble_full_bundle(ds, snap_dir):
    """Assemble and validate full-size bundle via protocol_adapter, asserting reserved-clone exclusion."""
    _add_bench_paths()
    import score as SC  # noqa: E402

    inp = PA.read_inputs(snap_dir)
    man = inp['man']
    assert man.get('dataset') == ds and int(man['cells']) <= int(man['limit']), (ds, man.get('cells'), man.get('limit'))
    absent = [c for c in PA.OBS_COLUMNS if c not in inp['obs']]
    assert not absent, f'{snap_dir}: missing obs columns {absent}'
    obs = inp['obs']
    scored_b = obs['scored'].astype(str).isin(['True', 'true']).to_numpy()
    aside_b = obs['set_aside'].astype(str).isin(['True', 'true']).to_numpy()
    if (scored_b & aside_b).any():
        raise AssertionError(f'{ds}: RESERVED CLONE BREACH in {snap_dir}: scored & set_aside non-empty!')
    PA.check_expression(snap_dir, inp['X'], man)
    code = ID[ds]
    t = SC.truth(code, SC.PRIMARY, inputs=snap_dir)
    B = PA.assemble(ds, inp, t, population=PA.POPULATION.get(ds), b_groups=PA.B_GROUPS.get(ds),
                    c_groups=PA.C_GROUPS.get(ds))
    B['is_start'] = obs['is_start'].astype(str).str.lower().isin(('1', 'true')).to_numpy()
    B['day'] = obs['day'].astype(str).to_numpy() if 'day' in obs else np.full(B['n'], '')
    B['full_cell'] = obs['full_cell'].to_numpy().astype(np.int64)
    # Cross-check against 12,000-cell bundle on biological cell identity, clones, and common-fate truth counts
    B12 = U.load_bundle(PREP, ds)
    common = [e for e in B12['ends'] if e in B['ends']]
    if len(common) != len(B12['ends']):
        raise AssertionError(f'{ds}: 12k fates {B12["ends"]} not subset of full fates {B["ends"]}')
    if len(B['scored']) != len(B12['scored']) or not np.array_equal(B['clone'], B12['clone']):
        raise AssertionError(f'{ds}: full-size scored cells/clones differ from 12k bundle!')
    idx_f = [B['ends'].index(e) for e in common]
    if not np.array_equal(B['counts'][:, idx_f], B12['counts']):
        raise AssertionError(f'{ds}: common-fate truth counts differ from 12k bundle!')
    return B


def bundle_dir(ds):
    return os.path.join(OUT, 'bundles', ds)


def load_full_bundle(ds):
    """Load cached lightweight full-size bundle from E18/bundles/<ds>/bundle.pkl (preserving CSR X)."""
    import pickle

    with open(os.path.join(bundle_dir(ds), 'bundle.pkl'), 'rb') as fh:
        return pickle.load(fh)


def _save_full_bundle(ds, B, snap_dir):
    import pickle

    bd = bundle_dir(ds)
    os.makedirs(bd, exist_ok=True)
    p = os.path.join(bd, 'bundle.pkl')
    with open(p + '.partial', 'wb') as fh:
        pickle.dump(B, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(p + '.partial', p)
    meta = dict(
        name=B['name'], kind=B['kind'], n=int(B['n']), ends=list(B['ends']),
        snapshot=snap_dir, scored_cells=int(len(B['scored'])),
        scored_clones=int(len(np.unique(B['clone']))),
    )
    with open(os.path.join(bd, 'meta.json'), 'w') as fh:
        json.dump(meta, fh, indent=1)
    return meta


def _prep_full_child(ds):
    t0 = time.time()
    B = load_full_bundle(ds)
    full_path = os.path.join(bundle_dir(ds), 'full.npz')
    pcs = P.pcs(B, np.arange(B['n']), np.ones(B['n'], int), 'fixed')
    Dm, _ = U.neighbours_exact(pcs)
    W = P.J.sym_binary(Dm)
    P_ga = P.J.solve(W, B['end_of'], len(B['ends'])).H
    np.savez_compressed(full_path + '.partial.npz', pcs=pcs.astype(np.float32), GA=P_ga)
    os.replace(full_path + '.partial.npz', full_path)
    dt = time.time() - t0
    rec = dict(ds=ds, n=B['n'], ends=B['ends'], seconds=round(dt, 2), peak_rss_gib=round(_peak_rss_gib(), 3))
    with open(os.path.join(bundle_dir(ds), 'full_receipt.json'), 'w') as fh:
        json.dump(rec, fh, indent=1)
    return 0


def prepare(datasets, cores):
    os.makedirs(OUT, exist_ok=True)
    log = os.path.join(OUT, 'prepare.log')
    snap_map = {}
    ready = []
    for ds in datasets:
        snap_dir, err = _find_or_build_snapshot(ds, allow_build=True)
        if err:
            snap_map[ds] = dict(status='PENDING', reason=err)
            say(log, f'{ds}: {err}')
            continue
        t0 = time.time()
        B = _assemble_full_bundle(ds, snap_dir)
        meta = _save_full_bundle(ds, B, snap_dir)
        snap_map[ds] = dict(status='READY', snapshot=snap_dir, cells=meta['n'], ends=meta['ends'],
                            scored_cells=meta['scored_cells'], scored_clones=meta['scored_clones'],
                            prepare_seconds=round(time.time() - t0, 2))
        ready.append(ds)
        say(log, f"{ds}: validated snapshot {snap_dir} ({meta['n']} cells, {len(meta['ends'])} fates)")
    with open(os.path.join(OUT, 'snapshots.json'), 'w') as fh:
        json.dump(snap_map, fh, indent=1)

    # Compute 1-thread full.npz in parallel across ready datasets lacking full.npz
    need_full = [ds for ds in ready if not os.path.exists(os.path.join(bundle_dir(ds), 'full.npz'))]
    if need_full:
        env = PU.contract_env(1)
        procs = []
        for i, ds in enumerate(need_full):
            c = cores[i % len(cores)]
            procs.append((ds, subprocess.Popen(
                ['taskset', '-c', str(c), sys.executable, '-I', '-B', os.path.abspath(__file__), 'prep-full', ds],
                env=env)))
        for ds, p in procs:
            rc = p.wait()
            if rc != 0:
                raise SystemExit(f'prep-full failed for {ds} (rc={rc})')
    for s in SETTINGS:
        sd = os.path.join(OUT, s)
        os.makedirs(sd, exist_ok=True)
        diff = PU.check_setting(sd, 1)
        if diff:
            raise SystemExit(f'{s} setting mismatch: {diff}')
        for ds in ready:
            dst = os.path.join(sd, ds, 'units', 'full.npz')
            if not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                ga = np.load(os.path.join(bundle_dir(ds), 'full.npz'))['GA']
                np.savez_compressed(dst, GA=ga)
    say(log, f'prepare done: ready={ready}')
    return 0


# --------------------------------------------------------------------------------------------------------- units
def unit_paths(setting, ds, fate, draw):
    base = os.path.join(OUT, setting, ds, 'units')
    u = dict(design='A', group=fate, f=F, draw=draw)
    return (os.path.join(base, P.unit_name(u) + '.npz'),
            os.path.join(base, P.unit_name(u, twin=True) + '.npz'))


def _read_and_keep(B, full, fate, draw):
    return U.thin_gate(B, full, fate, draw, 'f0.2')


def compute_unit(B, full, setting, fate, draw):
    keep, kept, E, read = _read_and_keep(B, full, fate, draw)
    kidx = np.flatnonzero(keep)
    start = B['is_start']
    u = dict(design='A', group=fate, f=F, draw=draw)
    pos = np.full(B['n'], -1)
    pos[kidx] = np.arange(len(kidx))
    if setting == 'nominal':
        inE = np.isin(kept, E)
        m = np.ones(B['n'], float)
        m[kept[inE]] = 5.0
        est, west = U.estimates(B, kidx, {'E1': (m[kidx], 'all')}, ('GA',), start)
        wt, n_end, n_kept = 5.0, int(len(E)), int(inE.sum())
        ga_w = west['E1']['GA'][pos[read]]
    else:
        n_end = int(len(E))
        n_kept, wt = E16.exact_weight(n_end)
        assert len(kept) == n_kept and np.isin(kept, E).all()
        m = np.ones(B['n'], float)
        m[kept] = wt
        est, west = U.estimates(B, kidx, {'exact': (m[kidx], 'frac')}, ('GA',), start)
        ga_w = west['exact']['GA'][pos[read]]
    tk = P.twin_keep(B, u, int(keep.sum()), read)
    tidx = np.flatnonzero(tk)
    test, _ = U.estimates(B, tidx, {}, ('GA',), start)
    tpos = np.full(B['n'], -1)
    tpos[tidx] = np.arange(len(tidx))
    unit = dict(keep=keep, read=read, GA=est['GA'][pos[read]], **{'GA-w': ga_w},
                weight=np.float64(wt), n_end=np.int64(n_end), n_kept=np.int64(n_kept))
    twin = dict(keep=tk, read=read, GA=test['GA'][tpos[read]])
    return unit, twin


def _probe_child(setting, ds, fate, draw, out_json):
    t0 = time.time()
    B = load_full_bundle(ds)
    full = dict(np.load(os.path.join(bundle_dir(ds), 'full.npz')))
    unit, twin = compute_unit(B, full, setting, fate, draw)
    dt = time.time() - t0
    rec = dict(setting=setting, ds=ds, n=B['n'], fate=fate, draw=draw,
               seconds=round(dt, 2), peak_rss_gib=round(_peak_rss_gib(), 3),
               kept_cells=int(unit['keep'].sum()), read_cells=int(len(unit['read'])),
               weight=float(unit['weight']))
    with open(out_json, 'w') as fh:
        json.dump(rec, fh, indent=1)
    return 0


def probe(datasets, core):
    os.makedirs(os.path.join(OUT, 'logs', 'probe'), exist_ok=True)
    snap_map = json.load(open(os.path.join(OUT, 'snapshots.json')))
    env = PU.contract_env(1)
    out = {}
    for ds in datasets:
        if snap_map.get(ds, {}).get('status') != 'READY':
            out[ds] = dict(status='PENDING', reason=snap_map.get(ds, {}).get('reason', 'not prepared'))
            continue
        B = load_full_bundle(ds)
        fate0 = B['ends'][0]
        per_s = {}
        for s in SETTINGS:
            oj = os.path.join(OUT, 'logs', 'probe', f'{s}_{ds}.json')
            subprocess.run(['taskset', '-c', str(core), sys.executable, '-I', '-B',
                            os.path.abspath(__file__), 'probe-child', s, ds, fate0, '0', oj],
                           env=env, check=True)
            per_s[s] = json.load(open(oj))
        out[ds] = dict(
            status='PROBED',
            n=B['n'],
            n_fates=len(B['ends']),
            total_units=2 * len(B['ends']) * R,
            peak_rss_gib=max(per_s[s]['peak_rss_gib'] for s in SETTINGS),
            max_unit_seconds=max(per_s[s]['seconds'] for s in SETTINGS),
            by_setting=per_s,
        )
        print(f"probe {ds} ({B['n']} cells): peak_rss={out[ds]['peak_rss_gib']:.2f} GiB, "
              f"unit_s={out[ds]['max_unit_seconds']:.1f}s", flush=True)
    with open(os.path.join(OUT, 'probe.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    return 0


def _worker(ds, tasks_json, me, n_w, core_id, out_tsv):
    from machine import heavy_window
    tasks = json.load(open(tasks_json))
    order = tasks[me::n_w] + [t for i, t in enumerate(tasks) if i % n_w != me]
    log = os.path.join(OUT, 'logs', f'worker_{ds}_{me:02d}.log')
    B = load_full_bundle(ds)
    full = dict(np.load(os.path.join(bundle_dir(ds), 'full.npz')))
    done = 0
    for t in order:
        p, q = unit_paths(t['setting'], ds, t['fate'], t['draw'])
        if os.path.exists(p) and os.path.exists(q):
            continue
        lock = os.path.join(
            OUT, 'locks', f"{t['setting']}__{ds}__{t['fate'].replace('/', '_')}__{t['draw']}.lock")
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        try:
            if os.path.exists(p) and os.path.exists(q):
                continue
            if os.environ.get('SCRL3_ALLOW_CONCURRENT') != '1' and heavy_window():
                say(log, 'stopped: heavy window open')
                return 3
            t0 = time.time()
            unit, twin = compute_unit(B, full, t['setting'], t['fate'], t['draw'])
            os.makedirs(os.path.dirname(p), exist_ok=True)
            os.makedirs(os.path.dirname(q), exist_ok=True)
            np.savez_compressed(p + '.partial.npz', **unit)
            np.savez_compressed(q + '.partial.npz', **twin)
            os.replace(p + '.partial.npz', p)
            os.replace(q + '.partial.npz', q)
            dt = time.time() - t0
            done += 1
            with open(out_tsv, 'a') as tf:
                tf.write(f"{t['setting']}\t{ds}\t{t['fate']}\t{t['draw']}\t{float(unit['weight']):.6f}\t"
                         f"{dt:.3f}\t{_peak_rss_gib():.3f}\t{core_id}\n")
            say(log, f"{t['setting']} {ds} {t['fate']} {t['draw']}: {dt:.1f} s (rss {_peak_rss_gib():.2f} GiB)")
        finally:
            os.close(fd)
            if os.path.exists(lock):
                os.remove(lock)
    say(log, f'worker {me}: done {done}')
    return 0


def run(datasets, cores, max_gib):
    from machine import heavy_window
    for d in ('logs', 'locks'):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    log = os.path.join(OUT, 'run.log')
    held = open(os.path.join(OUT, '.run.lock'), 'w')
    try:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        say(log, 'another run holds E18: not started')
        return 1
    for s in SETTINGS:
        diff = PU.check_setting(os.path.join(OUT, s), 1)
        if diff:
            say(log, f'setting mismatch in {s}: {diff}')
            return 1
    if os.environ.get('SCRL3_ALLOW_CONCURRENT') != '1' and heavy_window():
        say(log, 'not started: heavy window open')
        return 3
    probe_data = json.load(open(os.path.join(OUT, 'probe.json')))
    for p in glob.glob(os.path.join(OUT, 'locks', '*.lock')):
        os.remove(p)

    pending = {}
    env = PU.contract_env(1)
    tsv_lines = ['setting\tdataset\tfate\tdraw\tweight\tseconds\tpeak_rss_gib\tcore\n']
    for ds in datasets:
        pr = probe_data.get(ds, {})
        if pr.get('status') != 'PROBED':
            pending[ds] = pr.get('reason', 'not probed')
            say(log, f'{ds}: PENDING ({pending[ds]})')
            continue
        rss = float(pr['peak_rss_gib'])
        if rss * 1.15 > max_gib - 4.0:
            pending[ds] = f'estimated single-worker RSS {rss*1.15:.2f} GiB exceeds {max_gib - 4.0:.1f} GiB cap'
            say(log, f'{ds}: PENDING ({pending[ds]})')
            continue
        w_d = max(1, min(len(cores), int((max_gib - 4.0) / (1.25 * max(rss, 0.2)))))
        B = load_full_bundle(ds)
        tasks = [dict(setting=s, ds=ds, fate=f, draw=d) for s in SETTINGS for f in B['ends'] for d in range(R)]
        todo = [t for t in tasks if not (os.path.exists(unit_paths(t['setting'], ds, t['fate'], t['draw'])[0])
                                         and os.path.exists(unit_paths(t['setting'], ds, t['fate'], t['draw'])[1]))]
        say(log, f"{ds}: {len(todo)}/{len(tasks)} tasks, probe RSS {rss:.2f} GiB -> W_d={w_d} workers on {cores[:w_d]}")
        if todo:
            tj = os.path.join(OUT, 'logs', f'tasks_{ds}.json')
            json.dump(tasks, open(tj, 'w'))
            procs = []
            for i in range(w_d):
                tf = os.path.join(OUT, 'logs', f'runs_{ds}_{i:02d}.tsv')
                procs.append(subprocess.Popen(
                    ['taskset', '-c', str(cores[i]), sys.executable, '-I', '-B', os.path.abspath(__file__),
                     'worker', ds, tj, str(i), str(w_d), str(cores[i]), tf],
                    env=env, stdout=subprocess.DEVNULL,
                    stderr=open(os.path.join(OUT, 'logs', f'worker_{ds}_{i:02d}.err'), 'a')))
            rcs = [p.wait() for p in procs]
            if any(rcs):
                say(log, f'{ds}: worker failure exits={rcs}')
                return 1
        for tf in sorted(glob.glob(os.path.join(OUT, 'logs', f'runs_{ds}_*.tsv'))):
            tsv_lines.extend(open(tf).readlines())
    with open(os.path.join(OUT, 'RUNS.tsv'), 'w') as fh:
        fh.writelines(tsv_lines)
    with open(os.path.join(OUT, 'pending.json'), 'w') as fh:
        json.dump(pending, fh, indent=1)
    return 0


# -------------------------------------------------------------------------------------------------------- analysis
def _project_shares(P_mat, idx_common):
    P_mat = np.asarray(P_mat, float)
    sub = P_mat[:, idx_common]
    added_idx = [j for j in range(P_mat.shape[1]) if j not in set(idx_common)]
    added_mass = np.nansum(P_mat[:, added_idx], axis=1) if added_idx else np.zeros(P_mat.shape[0])
    s = np.sum(sub, axis=1)
    ok = np.all(np.isfinite(sub), axis=1) & (s > 0)
    out = np.full_like(sub, np.nan)
    out[ok] = sub[ok] / s[ok, None]
    return out, added_mass[ok]


def _summarise_projected(B_full, B12, full_GA, d_units):
    """Primary E18 reading: project shares onto common_ends and row-renormalise."""
    common = list(B12['ends'])
    idx_c = [B_full['ends'].index(e) for e in common]
    # Build B_common matching 12k fate list cleanly
    B_common = dict(B_full)
    B_common['ends'] = common
    remap = {old_i: new_i for new_i, old_i in enumerate(idx_c)}
    B_common['end_of'] = np.array([remap.get(int(v), -1) for v in B_full['end_of']], dtype=np.int64)
    B_common['counts'] = B_full['counts'][:, idx_c]
    B_common['end_cells'] = B_full['end_cells'][idx_c]
    B_common['strata'] = {k: v[:, idx_c] for k, v in B_full['strata'].items()}
    clones_all, W = P.clone_weights(B_common)
    pos_sc = {c: q for q, c in enumerate(B_common['scored'])}

    full_proj, full_added = _project_shares(full_GA, idx_c)
    groups = common
    per = {}
    added_masses = []
    for g in groups:
        read, P_all = P.load_group(B_full, d_units, 'A', g, R, ('GA', 'GA-w'), f=F)
        P_proj = {}
        for e in ('GA', 'GA-w', 'twin'):
            arr = []
            for s in range(R):
                pr, am = _project_shares(P_all[e][s], idx_c)
                arr.append(pr)
                if e == 'GA-w' and len(am):
                    added_masses.append(float(am.mean()))
            P_proj[e] = np.array(arr)
        refs = {e: full_proj[read] for e in ('GA', 'GA-w', 'twin')}
        ok = np.ones(len(read), bool)
        for e in ('GA', 'GA-w', 'twin'):
            ok &= np.isfinite(P_proj[e]).all(axis=(0, 2)) & np.isfinite(refs[e]).all(1)
        rec = dict(cells=int(len(read)), cells_without_estimate=int((~ok).sum()))
        terms = {}
        for e in ('GA', 'GA-w', 'twin'):
            c, nz = P.cell_terms(P_proj[e], refs[e], ok)
            Cj, Nj, pc, pn = P.jack_pairs(P_proj[e], refs[e], ok)
            terms[e] = dict(ok=ok, c=c, n=nz, Cj=Cj, Nj=Nj, pc=pc, pn=pn)
            rec[e] = dict(C=float(c.mean()), N=float(nz.mean()), cells_used=int(ok.sum()))
        cl = B_common['clone'][np.array([pos_sc[c] for c in read])]
        for e, t in terms.items():
            cs, cn = P.per_clone_sums(t['c'], cl[t['ok']], clones_all)
            ns, _ = P.per_clone_sums(t['n'], cl[t['ok']], clones_all)
            t['boot_C'] = (W @ cs) / np.maximum(W @ cn, 1e-12)
            t['boot_N'] = (W @ ns) / np.maximum(W @ cn, 1e-12)
        sk = {e: [P.skill_parts(B_common, read, P_proj[e][s]) for s in range(R)] for e in ('GA', 'GA-w', 'twin')}
        u0 = sk['GA'][0][0]
        idx_cl = np.searchsorted(clones_all, u0)
        one = np.ones(len(u0))
        Wc = W[:, idx_cl]

        def skill_of(parts, w):
            return np.array([1 - (am * w).sum() / (af * w).sum() for _, am, af in parts])

        rec['skill'] = {e: dict(per_draw=skill_of(sk[e], one).tolist(), mean=float(skill_of(sk[e], one).mean()))
                        for e in sk}
        boot_sk = {e: np.stack([1 - (Wc @ am) / (Wc @ af) for _, am, af in sk[e]], axis=1) for e in sk}
        terms['_skill'] = dict(point={e: skill_of(sk[e], one) for e in sk}, boot=boot_sk)
        per[g] = dict(rec=rec, terms=terms)
    rules = P.rules_on_design(B_common, groups, per, 'A')
    added = [e for e in B_full['ends'] if e not in common]
    extra = dict(common_ends=common, added_ends=added,
                 mean_added_mass_full=float(full_added.mean()) if added else 0.0,
                 mean_added_mass_units=float(np.mean(added_masses)) if added and added_masses else 0.0)
    return rules, extra


def _extract_rule_summary(rules):
    g = rules['GA-w']
    return dict(guard=rules['guard']['holds'], C_GA=rules['guard']['C_GA'], C_twin=rules['guard']['C_twin'],
                e_S=g['e_S'], q=g['q'], loss=g.get('loss'),
                rule_S=g['rule_S'], rule_P=g['rule_P'], rule_K=g.get('rule_K'), means=rules['means'])


def analyse(datasets):
    snap_map = json.load(open(os.path.join(OUT, 'snapshots.json')))
    e16_stored = json.load(open(os.path.join(PREP, 'E16', 'analysis.json')))
    probe_data = json.load(open(os.path.join(OUT, 'probe.json'))) if os.path.exists(os.path.join(OUT, 'probe.json')) else {}
    pending = json.load(open(os.path.join(OUT, 'pending.json'))) if os.path.exists(os.path.join(OUT, 'pending.json')) else {}

    res = dict(made=time.strftime('%Y-%m-%d %H:%M:%S'), settings={}, pending=pending, probe=probe_data)
    for s in SETTINGS:
        ek_12k = 'E1' if s == 'nominal' else 'exact'
        stored_12k = e16_stored['variants'][ek_12k]['datasets']
        per_common, per_all, vals_common, vals_all = {}, {}, {}, {}
        for ds in datasets:
            if snap_map.get(ds, {}).get('status') != 'READY' or ds in pending:
                continue
            d_units = os.path.join(OUT, s, ds, 'units')
            B_full = load_full_bundle(ds)
            B12 = U.load_bundle(PREP, ds)
            need = [unit_paths(s, ds, f, d)[w] for f in B_full['ends'] for d in range(R) for w in (0, 1)]
            if not all(os.path.exists(p) for p in need):
                pending[ds] = f'incomplete units for {s}'
                continue
            full_GA = np.load(os.path.join(d_units, 'full.npz'))['GA']
            # Primary: common fates projected & renormalised
            r_com, extra = _summarise_projected(B_full, B12, full_GA, d_units)
            sum_com = _extract_rule_summary(r_com)
            ref12 = stored_12k[ds]
            sum_com['vs_12k'] = {
                'e_S_diff': sum_com['e_S']['value'] - ref12['e_S']['value'],
                'q_diff': sum_com['q']['value'] - ref12['q']['value'],
                'loss_diff': sum_com['loss']['value'] - ref12['loss']['value'],
                '12k_e_S': ref12['e_S']['value'],
                '12k_q': ref12['q']['value'],
                '12k_loss': ref12['loss']['value'],
            }
            sum_com['alignment'] = extra
            per_common[ds] = sum_com
            if sum_com['guard']:
                vals_common[ds] = dict(e_S=sum_com['e_S']['value'], q=sum_com['q']['value'],
                                       loss=sum_com['loss']['value'])
            # Secondary: all full-size fates without renormalisation
            clones_all, W = P.clone_weights(B_full)
            groups, per_p, _ = P.summarise_design(B_full, d_units, 'A', R, ests=('GA', 'GA-w'), f=F,
                                                  W=W, clones_all=clones_all)
            r_all = P.rules_on_design(B_full, groups, per_p, 'A')
            sum_all = _extract_rule_summary(r_all)
            per_all[ds] = sum_all
            if sum_all['guard']:
                vals_all[ds] = dict(e_S=sum_all['e_S']['value'], q=sum_all['q']['value'],
                                    loss=sum_all['loss']['value'])
        res['settings'][s] = dict(
            common_fates=dict(datasets=per_common, counted=sorted(vals_common),
                              across=PC.across(vals_common) if vals_common else None),
            all_fates=dict(datasets=per_all, counted=sorted(vals_all),
                           across=PC.across(vals_all) if vals_all else None),
        )

    with open(os.path.join(OUT, 'analysis.json'), 'w') as fh:
        json.dump(res, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))

    lines = ['# E18 Report: Full-Size Snapshots Without the 12,000-Cell Cap', '',
             f"Generated: {res['made']}", '']
    if pending:
        lines += ['## Pending / Skipped', ''] + [f'- `{k}`: {v}' for k, v in pending.items()] + ['']
    for s in SETTINGS:
        st = res['settings'][s]
        lines += [f"## Setting: `{s}` (Primary: Common Fates Projected & Renormalised)", '',
                  '| dataset | full cells | added fates (added mass) | e_S (12k -> full) | q (12k -> full) | K loss (12k -> full) | S/P/K |',
                  '|---|---|---|---|---|---|---|']
        for ds, r in st['common_fates']['datasets'].items():
            al = r['alignment']
            df = r['vs_12k']
            n_cells = snap_map[ds]['cells']
            added_str = f"{', '.join(al['added_ends']) or 'none'} ({100*al['mean_added_mass_units']:.2f}%)"
            lines.append(
                f"| {ds} ({ID[ds]}) | {n_cells} | {added_str} | "
                f"{df['12k_e_S']:.4f} -> {r['e_S']['value']:.4f} | "
                f"{df['12k_q']:.4f} -> {r['q']['value']:.4f} | "
                f"{df['12k_loss']:.4f} -> {r['loss']['value']:.4f} | "
                f"{r['rule_S']}/{r['rule_P']}/{r['rule_K']} |")
        ax = st['common_fates']['across'] or {}
        if 'S' in ax:
            lines += ['', f"**Across {len(ax['datasets'])} datasets (`common_fates`):** "
                          f"S {ax['S']['mean']:.4f} (upper {ax['S']['upper']:.4f}, {ax['S']['holds']}), "
                          f"P {ax['P']['mean']:.4f} (upper {ax['P']['upper']:.4f}, {ax['P']['holds']}), "
                          f"K {ax['K']['mean']:.4f} (upper {ax['K']['upper']:.4f}, {ax['K']['holds']})."]
        elif ax:
            lines += ['', f"**Across (`common_fates`):** {ax.get('verdict')}"]
        lines += ['', f"### Secondary (`all_fates` without renormalisation, `{s}`)", '',
                  '| dataset | e_S | q | K loss | S/P/K |', '|---|---|---|---|---|']
        for ds, r in st['all_fates']['datasets'].items():
            lines.append(
                f"| {ds} ({ID[ds]}) | {r['e_S']['value']:.4f} | {r['q']['value']:.4f} | "
                f"{r['loss']['value']:.4f} | {r['rule_S']}/{r['rule_P']}/{r['rule_K']} |")
        lines.append('')
    with open(os.path.join(OUT, 'REPORT.md'), 'w') as fh:
        fh.write('\n'.join(lines))
    print(open(os.path.join(OUT, 'REPORT.md')).read(), flush=True)
    return 0


def main(argv):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='act', required=True)
    for name in ('prepare', 'probe', 'run', 'analyse'):
        p = sub.add_parser(name)
        p.add_argument('--datasets', default=','.join(CORE_DATASETS))
        p.add_argument('--cores', default='48-95')
        if name == 'run':
            p.add_argument('--max-gib', type=float, default=200.0)
    pf = sub.add_parser('prep-full')
    pf.add_argument('ds')
    pc = sub.add_parser('probe-child')
    pc.add_argument('setting')
    pc.add_argument('ds')
    pc.add_argument('fate')
    pc.add_argument('draw', type=int)
    pc.add_argument('out_json')
    pw = sub.add_parser('worker')
    pw.add_argument('ds')
    pw.add_argument('tasks_json')
    pw.add_argument('me', type=int)
    pw.add_argument('n_w', type=int)
    pw.add_argument('core_id', type=int)
    pw.add_argument('out_tsv')

    a = ap.parse_args(argv)
    if a.act == 'prep-full':
        return _prep_full_child(a.ds)
    if a.act == 'probe-child':
        return _probe_child(a.setting, a.ds, a.fate, a.draw, a.out_json)
    if a.act == 'worker':
        return _worker(a.ds, a.tasks_json, a.me, a.n_w, a.core_id, a.out_tsv)
    ds_list = [x for x in a.datasets.split(',') if x]
    if a.act == 'prepare':
        return prepare(ds_list, PU.cores_of(a.cores))
    if a.act == 'probe':
        return probe(ds_list, PU.cores_of(a.cores)[0])
    if a.act == 'run':
        return run(ds_list, PU.cores_of(a.cores), a.max_gib)
    if a.act == 'analyse':
        return analyse(ds_list)
    return 2


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
