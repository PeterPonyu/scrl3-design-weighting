"""Section 4.6, point 7.4 of DESIGN_STUDY.md: the adapter. It fills the bundle of code/protocol_b.py (the contract is
that module's docstring) from the inputs that the harness prepared for its matrix and from the benchmark's confirmation
truth. It maps fields only: it computes no estimate (no graph absorption, no score, no principal components).
code/protocol_confirm.py calls bundle(ds).

The inputs (benchmark/confirm/inputs.py, in the discovery layout): <harness>/results/benchmark/confirm/inputs/<id>_12000/
with obs.csv (cell, full_cell, state, day, clone, cohort, is_start, end, is_root, scored, set_aside), manifest.json,
X_hvg_log1p.npz, X_hvg_stored.npz and genes_hvg.txt. The truth: benchmark/confirm/score.py's truth(<id>) at its
default, the primary minimum; it runs the snapshot's rules again on the full file and stops on any difference.
The protocol's datasets and the benchmark's ids: invivo C1, cytokine C2, ctm_lsk C3, ctm_iep C4, crest C5, cordblood C8,
rodriguez B1.

The bundle:
  name, kind            the protocol's name; 'expr'
  n                     the snapshot's cells (obs.csv's rows)
  X, genes              X_hvg_log1p.npz as stored (CSR, float32): the log1p expression on the snapshot's 2,000 variable
                        genes, never recomputed; checked to be log1p of X_hvg_stored.npz within float tolerance, or,
                        where the manifest records each cell scaled to one total first (normalize_total; CellTag-multi
                        stores counts), log1p of the stored row times one factor per cell; genes_hvg.txt, its columns
  labels                obs state
  ends                  the manifest's ends, in order, checked to be the truth's
  end_of                each cell's index in ends of its obs end; -1 where end is blank
  scored                the truth's rows (the full file's numbering) mapped to the snapshot by obs full_cell, in the
                        truth's order; checked: each is in the snapshot with obs scored true and set_aside false, and obs
                        scored holds no other cell
  clone, counts, strata the truth's clone_of_row, counts and strata_counts
  end_cells             the snapshot's end populations, in the ends' order (the manifest's end_cells)
  cohort                obs cohort, '' where there is none
  pop, b_groups         design B: in vivo only
  c_groups              design C, the negative control: in vivo, iEP and CREST
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp

HARNESS = '/home/zeyufu/Desktop/labs/active/scrl2-paper'
INPUTS = os.path.join(HARNESS, 'results', 'benchmark', 'confirm', 'inputs')
L = 12000
ID = dict(invivo='C1', cytokine='C2', ctm_lsk='C3', ctm_iep='C4', crest='C5', cordblood='C8', rodriguez='B1')
OBS_COLUMNS = ('full_cell', 'state', 'end', 'cohort', 'scored', 'set_aside')
X_TOL = 1e-5                # float32 rounding of log1p is about 1e-6 at the largest values stored

# Design B (section 4.6, point 2): each cell's starting population, read from its cohort. In vivo the cohort LK is
# exactly the Lin-Kit population (benchmark/confirm/meta.py asserts it on the file) and the cultures A and B are
# Lin-Kit+Sca1hi; the Lin-Kit population is the one thinned. Rodriguez-Fraticelli et al.: the HSC or Kit library is not
# among the prepared per-cell fields (point 7.4 foresaw it), so that bundle has no pop and no b_groups.
POPULATION = dict(invivo={'LK': 'Lin-Kit', 'A': 'Lin-Kit+Sca1hi', 'B': 'Lin-Kit+Sca1hi'})
B_GROUPS = dict(invivo=['Lin-Kit'])
# Design C, the negative control (section 4.6, point 2): in vivo the two cultures of one population, A and B (LK is
# design B's population); iEP and CREST, their cohorts that hold scored cells (two cultures, three embryos).
SCORED_COHORTS = 'the cohorts that hold scored cells'
C_GROUPS = dict(invivo=['A', 'B'], ctm_iep=SCORED_COHORTS, crest=SCORED_COHORTS)


def folder_of(ds):
    return os.path.join(INPUTS, f'{ID[ds]}_{L}')


def confirmation_truth(ds):
    """benchmark/confirm/score.py's truth(<id>) at its default minimum, the module imported as its own tests import it
    (benchmark/tests/test_confirm_score.py), with <harness>/benchmark and <harness>/benchmark/confirm on the path."""
    for p in (os.path.join(HARNESS, 'benchmark'), os.path.join(HARNESS, 'benchmark', 'confirm')):
        if p not in sys.path:
            sys.path.insert(0, p)
    import score as SC
    assert os.path.samefile(SC.__file__, os.path.join(HARNESS, 'benchmark', 'confirm', 'score.py')), SC.__file__
    return SC.truth(ID[ds])


def read_inputs(folder):
    """The snapshot's files as the harness wrote them."""
    obs = pd.read_csv(os.path.join(folder, 'obs.csv'), keep_default_na=False,
                      dtype={c: str for c in ('state', 'end', 'cohort', 'clone')})
    with open(os.path.join(folder, 'manifest.json')) as fh:
        man = json.load(fh)
    X = sp.load_npz(os.path.join(folder, 'X_hvg_log1p.npz'))
    with open(os.path.join(folder, 'genes_hvg.txt')) as fh:
        genes = [g.strip() for g in fh]
    return dict(folder=folder, obs=obs, man=man, X=X, genes=genes)


def flag(col):
    return col.astype(str).isin(['True', 'true']).to_numpy()


X_RATIO_TOL = 1e-5          # expm1(X) / stored: one number per cell where the harness scaled each cell (float32)


def check_expression(folder, X, man):
    """X is taken as the harness stored it, never recomputed; this checks that it is the harness's log1p expression on
    the stored values of the same genes. Where the manifest's 'expression' takes the stored values as they are, X is
    log1p of them within float tolerance. Where it says each cell was scaled to one total (normalize_total) before log1p
    (CellTag-multi's two datasets store counts), expm1(X) is the stored row times one factor per cell: the same nonzero
    pattern, and the ratio constant within each cell. Returns (the form found, the largest deviation)."""
    S = sp.load_npz(os.path.join(folder, 'X_hvg_stored.npz')).tocsr()
    assert S.shape == X.shape, (S.shape, X.shape)
    D = X - S.astype(np.float32).log1p()
    dev = float(abs(D).max()) if D.nnz else 0.0
    if dev <= X_TOL:
        return 'log1p of the stored values', dev
    assert 'normalize_total' in str(man.get('expression', '')), (
        f'{folder}: X_hvg_log1p is not log1p of X_hvg_stored (largest difference {dev:.4g}), and the manifest records '
        f'no scaling per cell')
    S = S.astype(np.float64)
    E = X.astype(np.float64).expm1().tocsr()
    S.eliminate_zeros()
    E.eliminate_zeros()
    S.sort_indices()
    E.sort_indices()
    assert np.array_equal(S.indptr, E.indptr) and np.array_equal(S.indices, E.indices), (
        f'{folder}: expm1(X_hvg_log1p) and X_hvg_stored differ in their nonzero pattern')
    ratio = E.data / S.data
    worst = 0.0
    for i in range(S.shape[0]):
        r = ratio[S.indptr[i]:S.indptr[i + 1]]
        if len(r):
            worst = max(worst, float((r.max() - r.min()) / r.mean()))
    assert worst <= X_RATIO_TOL, (f'{folder}: expm1(X_hvg_log1p) is not the stored row times one factor per cell '
                                  f'(largest relative spread of the ratio within a cell {worst:.3g})')
    return 'log1p of the stored values scaled per cell (normalize_total)', worst


def assemble(name, inp, truth, end_cells=None, population=None, b_groups=None, c_groups=None):
    """The bundle from one snapshot's inputs (read_inputs) and its truth (rows, counts, clone_of_row, strata_counts,
    ends). end_cells: None takes the snapshot's end populations from the manifest."""
    obs, man, X, genes = inp['obs'], inp['man'], inp['X'], inp['genes']
    n = len(obs)
    assert X.format == 'csr' and X.dtype == np.float32 and X.shape == (n, len(genes)), (X.format, X.dtype, X.shape)
    assert int(man['cells']) == n, (man['cells'], n)
    ends = list(man['ends'])
    assert ends == list(truth['ends']), (ends, list(truth['ends']))
    K = len(ends)
    end = obs['end'].to_numpy().astype(str)
    assert set(end.tolist()) <= set(ends) | {''}, sorted(set(end.tolist()) - set(ends) - {''})
    index = {e: k for k, e in enumerate(ends)}
    end_of = np.array([index.get(e, -1) for e in end.tolist()], dtype=np.int64)
    full = obs['full_cell'].to_numpy().astype(np.int64)
    assert len(np.unique(full)) == n
    at = dict(zip(full.tolist(), range(n)))
    rows = np.asarray(truth['rows'], dtype=np.int64).tolist()
    missing = [r for r in rows if r not in at]
    assert not missing, f"{len(missing)} of the truth's rows are not in the snapshot"
    scored = np.array([at[r] for r in rows], dtype=np.int64)
    assert len(np.unique(scored)) == len(scored)
    if 'scored' in obs:
        s = flag(obs['scored'])
        assert s[scored].all(), "a row of the truth is not scored in obs.csv"
        assert int(s.sum()) == len(scored), f"obs.csv scores {int(s.sum())} cells, the truth {len(scored)}"
    if 'set_aside' in obs:
        assert not flag(obs['set_aside'])[scored].any(), 'a scored cell is set aside'
    clone = np.asarray(truth['clone_of_row'])
    counts = np.asarray(truth['counts'], dtype=float)
    strata = {str(k): np.asarray(v, dtype=float) for k, v in truth['strata_counts'].items()}
    assert clone.shape == (len(scored),) and counts.shape == (len(scored), K)
    assert all(v.shape == (len(scored), K) for v in strata.values())
    if end_cells is None:
        # The snapshot's end populations: the manifest's end_cells in the ends' order (obs end counted over the fates).
        # This is what the benchmark's confirmation floor takes (benchmark/confirm/score.py, Snapshot.floor), and
        # code/protocol_b.py's skill reads its floor from end_cells.
        end_cells = np.array([man['end_cells'][e] for e in ends], dtype=float)
        assert np.array_equal(end_cells, [(end == e).sum() for e in ends]), 'end_cells differ from obs end'
    cohort = obs['cohort'].to_numpy().astype(str) if 'cohort' in obs else np.full(n, '')
    B = dict(name=name, kind='expr', n=n, X=X, genes=list(genes), labels=obs['state'].to_numpy().astype(str), ends=ends,
             end_of=end_of, scored=scored, clone=clone, counts=counts, strata=strata,
             end_cells=np.asarray(end_cells, dtype=float), cohort=cohort)
    if population is not None:
        B['pop'] = np.array([population.get(c, '') for c in cohort.tolist()], dtype=str)
        B['b_groups'] = list(b_groups)
        assert set(B['b_groups']) <= set(B['pop'].tolist()), (B['b_groups'], sorted(set(B['pop'].tolist())))
    if c_groups is not None:
        if c_groups == SCORED_COHORTS:
            c_groups = sorted(set(cohort[scored].tolist()) - {''})
        B['c_groups'] = list(c_groups)
        assert all((cohort[scored] == g).any() for g in B['c_groups']), 'a cohort of design C holds no scored cell'
    return B


def bundle(ds):
    """The bundle of a confirmation dataset, named as the protocol names it (invivo, cytokine, ctm_lsk, ctm_iep, crest,
    cordblood, rodriguez)."""
    folder = folder_of(ds)
    inp = read_inputs(folder)
    assert inp['man'].get('dataset') == ds and int(inp['man']['limit']) == L, (inp['man'].get('dataset'), ds)
    absent = [c for c in OBS_COLUMNS if c not in inp['obs']]
    assert not absent, f'{folder}: obs.csv has no column {absent}'
    check_expression(folder, inp['X'], inp['man'])
    t = confirmation_truth(ds)
    assert os.path.samefile(t['inputs'], folder), (t['inputs'], folder)
    return assemble(ds, inp, t, population=POPULATION.get(ds), b_groups=B_GROUPS.get(ds), c_groups=C_GROUPS.get(ds))
