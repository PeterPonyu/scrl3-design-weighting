"""Stage B, include-tool check: the shared CellTag inputs read as plain files, and one way to write a tool's shares.

Every entrant gets the same inputs (results/benchmark/gate1b/inputs/celltag/, and the shared partition of
results/benchmark/stageb/include/inputs/partition.csv). The clone column of obs.csv is never read: only the columns in
KEEP are kept from each row. No truth is read and no score is computed. Written for Python 3.8 and later (StationaryOT's
environment is Python 3.8).
"""
import csv
import json
import os
import platform
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
# The dataset is chosen by BENCH_DATASET (default 'celltag', the include check); outputs go under BENCH_OUT (default
# results/benchmark/stageb/include, the include check; the dry run sets results/benchmark/stageb/dryrun/<dataset>).
DATASETS = {
    'celltag': dict(inputs='results/benchmark/gate1b/inputs/celltag',
                    partition='results/benchmark/stageb/include/inputs/partition.csv'),
    'larry': dict(inputs='results/benchmark/stageb/inputs/larry',
                  partition='results/benchmark/stageb/inputs/larry/partition.csv'),
    # A simulated dataset (benchmark/sims/): its folder is always given by BENCH_INPUTS_DIR.
    'sim': dict(inputs='results/benchmark/sims', partition='results/benchmark/sims/partition.csv'),
}
DATASET = os.environ.get('BENCH_DATASET', 'celltag')
if os.environ.get('BENCH_INPUTS_DIR'):
    # The folder alone names the inputs: a perturbed run's (benchmark/stageb/data/prepare.py), a simulated member's, or
    # a confirmation dataset's (benchmark/confirm/inputs.py), whose name is not in DATASETS.
    INP = os.environ['BENCH_INPUTS_DIR']
    PART = os.path.join(INP, 'partition.csv')
else:
    INP = os.path.join(ROOT, DATASETS[DATASET]['inputs'])
    PART = os.path.join(ROOT, DATASETS[DATASET]['partition'])
OUT_ROOT = os.environ.get('BENCH_OUT', os.path.join(ROOT, 'results', 'benchmark', 'stageb', 'include'))
KEEP = ('cell', 'day', 'is_start', 'end', 'is_root')          # never 'clone'
T0 = time.time()
with open(os.path.join(INP, 'manifest.json')) as _fh:
    FATES = tuple(json.load(_fh)['ends'])


def stamp(*msg):
    print('[%7.1f s]' % (time.time() - T0), *msg, flush=True)


def obs():
    with open(os.path.join(INP, 'obs.csv'), newline='') as fh:
        rd = csv.reader(fh)
        head = next(rd)
        idx = [head.index(k) for k in KEEP]
        rows = [[r[i] for i in idx] for r in rd]
    out = dict(cell=np.array([int(r[0]) for r in rows]), day=np.array([float(r[1]) for r in rows]),
               is_start=np.array([r[2] == 'True' for r in rows]), end=np.array([r[3] for r in rows], dtype=object),
               is_root=np.array([r[4] == 'True' for r in rows]))
    assert np.array_equal(out['cell'], np.arange(len(rows)))
    return out


def full_expression(expressed_only=True):
    """For the native arm: the dataset's expression as stored in its source file, for this input's cells in their order
    (a perturbed input's cells by its full_cell column). Returns (X as CSR float32, gene names). The discovery files
    store normalised expression, not counts; a native pipeline applies its own steps to it.
    expressed_only: keep the genes expressed in at least one of these cells. The files keep genes expressed in no cell
    (CellTag 8,719 of 28,001, LARRY 1,694 of 25,289); the inputs the tools' documentation starts from have none, and
    with them scanpy's 'cell_ranger' selection of variable genes stops on tied bins (Palantir's first native run).
    A confirmation dataset's snapshot holds that matrix itself (benchmark/confirm/inputs.py): X_expressed_stored.npz,
    the snapshot's expression as section 2.5 hands it on (its files may be several, or need a step of the rule), every
    gene expressed in at least one of its cells, in the order of its cells, with genes_expressed.txt. It is read as it
    is; it holds no gene expressed in none of the cells, so expressed_only changes nothing there."""
    import scipy.sparse as sp
    stored = os.path.join(INP, 'X_expressed_stored.npz')
    if os.path.exists(stored):
        X = sp.csr_matrix(sp.load_npz(stored), dtype=np.float32)
        with open(os.path.join(INP, 'genes_expressed.txt')) as fh:
            genes = np.array([g.rstrip('\n') for g in fh])
        with open(os.path.join(INP, 'obs.csv'), newline='') as fh:
            n = sum(1 for _ in csv.reader(fh)) - 1
        assert X.shape == (n, len(genes)), 'the expression does not match the inputs'
        return X, genes
    import anndata
    with open(os.path.join(INP, 'manifest.json')) as fh:
        man = json.load(fh)
    with open(os.path.join(INP, 'obs.csv'), newline='') as fh:
        rd = csv.reader(fh)
        head = next(rd)
        j = head.index('full_cell') if 'full_cell' in head else head.index('cell')
        rows = np.array([int(r[j]) for r in rd])
    a = anndata.read_h5ad(man['source'])
    assert a.n_obs == int(man.get('cells_full', man['cells'])), 'the source file does not match the inputs'
    X = sp.csr_matrix(a.X, dtype=np.float32)[rows]
    genes = np.asarray(a.var_names).astype(str)
    if expressed_only:
        keep = np.asarray((X > 0).sum(0)).ravel() > 0
        X, genes = X[:, keep], genes[keep]
    return X, genes


TIME_TIER_DAYS = 'time_tier_days.csv'


def time_tier_days(o):
    """The time tier's days, for moscot, Waddington-OT and PRESCIENT only (notes/benchmark/DEVIATIONS.md, deviation 3
    and correction C3): a LineageSim member's own file of them (benchmark/sims/time_tier_days.py), in obs.csv's order;
    anywhere else obs.csv's 'day' (o['day']) as it is. A LineageSim member without the file stops the run."""
    path = os.path.join(INP, TIME_TIER_DAYS)
    if not os.path.exists(path):
        if 'lineagesim' in str(manifest().get('generator', '')).lower():
            raise RuntimeError('a LineageSim member without its time-tier days (correction C3): ' + INP)
        return o['day']
    with open(path, newline='') as fh:
        rd = csv.reader(fh)
        assert next(rd) == ['cell', 'day'], path
        rows = [(int(r[0]), float(r[1])) for r in rd]
    assert np.array_equal(np.array([c for c, _ in rows]), o['cell']), 'the time-tier days do not follow obs.csv'
    return np.array([d for _, d in rows])


def partition():
    with open(PART, newline='') as fh:
        rd = csv.reader(fh)
        head = next(rd)
        rows = list(rd)
    assert head == ['cell', 'leiden', 'group']
    assert [int(r[0]) for r in rows] == list(range(len(rows)))
    return np.array([r[2] for r in rows], dtype=object)


def manifest():
    with open(os.path.join(INP, 'manifest.json')) as fh:
        return json.load(fh)


def pca():
    return np.load(os.path.join(INP, 'pca50.npy'))


def umap():
    return np.load(os.path.join(INP, 'umap2d.npy'))


def umap3d():
    return np.load(os.path.join(INP, 'umap3d.npy'))


def dpt():
    return np.load(os.path.join(INP, 'dpt.npy'))


def graph():
    import scipy.sparse as sp                  # imported where used: env/bench-pba has numpy only
    return (sp.load_npz(os.path.join(INP, 'knn15_connectivities.npz')).tocsr(),
            sp.load_npz(os.path.join(INP, 'knn15_distances.npz')).tocsr())


def x_log1p():
    import scipy.sparse as sp
    return sp.load_npz(os.path.join(INP, 'X_hvg_log1p.npz')).tocsr()


def genes():
    with open(os.path.join(INP, 'genes_hvg.txt')) as fh:
        return [g.strip() for g in fh if g.strip()]


# ---------------------------------------------------------------------------------------------- the settings grid
# notes/benchmark/SETTINGS_GRID.md, section 2: BENCH_SETTING=<id> selects one setting of the runner's grid. Each runner
# holds its table (id -> {call: {argument: value}}), copied from that file; setting 1, the defaults, comes first and
# changes nothing. Every call that a setting may change takes its keyword arguments from call(), which adds the
# setting's changes to the runner's fixed arguments and records them; summary.json holds the setting and every call's
# arguments. BENCH_SETTING_PLAN=<file> writes them to the file and stops the run before any input but the manifest is
# read (benchmark/tests/test_settings_grid.py: each setting differs from the defaults in its argument and value only).
SETTING = os.environ.get('BENCH_SETTING', '')
_SETTING = dict(id=None, changes={})
_CALLS = {}


def setting(table):
    """The setting BENCH_SETTING names in the runner's table, or setting 1 (the defaults) where it is unset. Refused: an
    id not in the table; setting 1 named (it is the primary arm's run, made with BENCH_SETTING unset); a setting with a
    BENCH_*_NATIVE switch set (every setting belongs to the matched-input arm). Returns the id."""
    ids = list(table)
    assert table[ids[0]] == {}, 'setting 1 is the defaults and changes nothing'
    if SETTING:
        if SETTING not in table:
            sys.exit('BENCH_SETTING=%s: not a setting of this runner (%s)' % (SETTING, ', '.join(ids)))
        if SETTING == ids[0]:
            sys.exit('BENCH_SETTING=%s is setting 1, the defaults: the primary arm\'s run, made with BENCH_SETTING '
                     'unset' % SETTING)
        native = sorted(k for k, v in os.environ.items() if k.startswith('BENCH_') and k.endswith('_NATIVE')
                        and v not in ('', '0'))
        if native:
            sys.exit('BENCH_SETTING=%s with %s: every setting belongs to the matched-input arm'
                     % (SETTING, ', '.join(native)))
    _SETTING.update(id=SETTING or ids[0], changes=table[SETTING or ids[0]])
    return _SETTING['id']


def call(name, fixed=None):
    """The keyword arguments of one call: the runner's fixed ones (a remedy of rule 1, a seed, the values the arm
    passes explicitly; never a shared input) with the setting's changes to that call, recorded."""
    kw = dict(fixed or {})
    kw.update(_SETTING['changes'].get(name, {}))
    _CALLS[name] = dict(kw)
    return kw


def plan():
    """BENCH_SETTING_PLAN=<file>: the setting and the arguments of every call recorded so far written to the file, and
    the run stopped (exit 0) before it reads any input but the manifest."""
    path = os.environ.get('BENCH_SETTING_PLAN')
    if path:
        with open(path, 'w') as fh:
            json.dump(dict(setting=_SETTING['id'], changes=_SETTING['changes'], calls=_CALLS), fh, indent=1,
                      default=str)
        sys.exit(0)


def out_dir(tool):
    """The run's output folder, $BENCH_OUT/<tool>. A run with the method's own seed set (BENCH_SEED, a stability
    source) writes to <tool>_seed<k>, the folder that benchmark/stageb/dryrun_perturbed.sh names for it and where the
    capped wrapper records its status. Without the suffix, a seeded run overwrote the shares of the run at the
    defaults in the same folder (found in stage C, 2026-11-25). A setting of the grid other than the defaults writes
    to <tool>_<id> (<tool>_<id>_seed<k> with a seed); a runner without a table refuses BENCH_SETTING."""
    if SETTING and _SETTING['id'] is None:
        sys.exit('BENCH_SETTING=%s: this runner has no settings grid' % SETTING)
    seed = os.environ.get('BENCH_SEED', '')
    name = tool + ('_%s' % SETTING if SETTING else '') + ('_seed%s' % seed if seed else '')
    d = os.path.join(OUT_ROOT, name)
    os.makedirs(d, exist_ok=True)
    return d


def save_shares(tool, shares, note, versions, settings, raw=None):
    """shares: cells x len(FATES) (rows that have no estimate are NaN). Writes shares.npz and summary.json."""
    shares = np.asarray(shares, dtype=float)
    n = shares.shape[0]
    est = np.all(np.isfinite(shares), axis=1)
    s = shares[est].sum(1) if est.any() else np.array([])
    summary = dict(tool=tool, dataset=DATASET, cells=int(n), shape=list(shares.shape), fates=list(FATES),
                   cells_with_estimate=int(est.sum()), cells_without_estimate=int(n - est.sum()),
                   row_sum_min=float(s.min()) if s.size else None, row_sum_max=float(s.max()) if s.size else None,
                   mean_shares={f: float(shares[est, j].mean()) for j, f in enumerate(FATES)} if est.any() else None,
                   note=note, versions=versions, settings=settings, python=platform.python_version(),
                   seconds_in_script=round(time.time() - T0, 1))
    if _SETTING['id'] is not None:                   # the settings grid: the setting and every call's arguments
        summary.update(setting=_SETTING['id'], setting_changes=_SETTING['changes'], calls=_CALLS)
    d = out_dir(tool)
    np.savez_compressed(os.path.join(d, 'shares.npz'), shares=shares, fates=np.array(FATES),
                        **({} if raw is None else raw))
    with open(os.path.join(d, 'summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=1, default=str)
    stamp('saved', json.dumps({k: summary[k] for k in ('shape', 'cells_with_estimate', 'cells_without_estimate',
                                                       'row_sum_min', 'row_sum_max')}))
    return summary


def renorm(S):
    """Rows renormalised over the given fates; rows whose mass over them is not positive become NaN."""
    S = np.clip(np.asarray(S, dtype=float), 0, None)
    tot = S.sum(1, keepdims=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(tot > 0, S / tot, np.nan)
