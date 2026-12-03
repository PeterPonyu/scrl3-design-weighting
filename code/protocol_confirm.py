"""Section 4.6: the run on the confirmation data. It runs once, after the benchmark's matrix has finished, on a release
written for it (results/protocol/release.json, {"released": true, "by": ..., "date": ...}), and only if every SHA-256
recorded in results/protocol/FIXED.md still matches: section 4.6 of DESIGN_STUDY.md and each code file, the adapter
included. It reads only the inputs that the harness prepared, through the adapter (code/protocol_adapter.py, written
when those inputs exist, before any confirmation result is read; it fills the bundle of code/protocol_b.py and
computes no estimate).

The claim is for designs that act on end populations, carried by design A (section 4.6, narrowed by the ruling of
section 13 of REVIEW_COORDINATOR_2026-11-24.md after the synthetic check failed on a fate-biased intermediate design).
Datasets and designs (f = 0.2; R_A and R_B as FIXED.md records them):
  tier 1      invivo, cytokine, ctm_lsk, ctm_iep, crest, cordblood: design A at R_A draws (the claim)
  beside      invivo: design B (the Lin-Kit population thinned, Lin-Kit+Sca1hi read) at R_B draws, deciding nothing,
              read against its expectation written in advance: the guard fails, or q is above 1
              the negative control, thinning by cohort, at R_A draws: invivo (A, B), ctm_iep (its two cultures), crest
              (its three embryos)
              rodriguez (tier 1b): design A at 3 draws; design B (the Kit library thinned, the HSC library read) at R_B
              invivo: GA-w with the record's weights (Neu and Mono 10, Ery 2, from the annotation) against GA
Analysis: section 4.6, points 4 and 6: per dataset the guard and rules S, P (where S holds), K and L; across the tier-1
datasets where design A's guard holds (at least four), rules S, P and K on the mean and the upper limit of its one-sided
95% t-interval; one source left out at a time and the means by source beside; the kinds of lineage and the number of
fates where GA-w is below GA on the thinned data; GA-out's rules S and K across datasets (a correction of the output);
beside: design B against its expectation, the negative control's guard, loss of skill and added noise, the stated
design's size and consistency.
Usage  OMP_NUM_THREADS=4 MATRIX_THREADS=4 <scrl2-paper>/env/matrix/bin/python -I -B code/protocol_confirm.py
           run <dataset>   |   analyse"""
import hashlib
import json
import os
import re
import subprocess
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import protocol_b as P  # noqa: E402
import test_b as TB  # noqa: E402

OUT = os.path.join(P.FOLDER, 'results', 'protocol', 'confirmation')
FIXED = os.path.join(P.FOLDER, 'results', 'protocol', 'FIXED.md')
RELEASE = os.path.join(P.FOLDER, 'results', 'protocol', 'release.json')
STUDY = os.path.join(P.FOLDER, 'DESIGN_STUDY.md')
TIER1 = ('invivo', 'cytokine', 'ctm_lsk', 'ctm_iep', 'crest', 'cordblood')
TIER1B = ('rodriguez',)
SOURCES = dict(invivo='Weinreb', cytokine='Weinreb', ctm_lsk='Jindal', ctm_iep='Jindal', crest='Xie',
               cordblood='Gao and Barile')
DESIGN_B = dict(invivo=['Lin-Kit'], rodriguez=['Kit'])
CONTROL = ('invivo', 'ctm_iep', 'crest')
STATED = dict(invivo={'Neu': 10, 'Mono': 10, 'Ery': 2})
KINDS = {
    'neutrophil': [('invivo', 'Neu'), ('cytokine', 'Neu'), ('ctm_lsk', 'Neutro'), ('rodriguez', 'GM')],
    'monocyte': [('invivo', 'Mono'), ('cytokine', 'Mo'), ('ctm_lsk', 'Mono'), ('cordblood', 'Monocyte')],
    'erythroid and megakaryocyte': [('invivo', 'Ery'), ('cytokine', 'Er'), ('cytokine', 'Mk'), ('ctm_lsk', 'Ery/Meg'),
                                    ('rodriguez', 'Mk'), ('rodriguez', 'Ery')],
    'mast cell, basophil, eosinophil': [('invivo', 'Baso'), ('cytokine', 'Ba'), ('cytokine', 'Ma'),
                                        ('ctm_lsk', 'Baso/Eos'), ('cordblood', 'Mast cell'), ('rodriguez', 'Ba')],
    'dendritic': [('invivo', 'DC'), ('cytokine', 'cDC'), ('cytokine', 'pDC1'), ('ctm_lsk', 'Ccr7_DC'),
                  ('ctm_lsk', 'pDC'), ('cordblood', 'DC'), ('rodriguez', 'preDC')],
    'lymphoid': [('invivo', 'B'), ('invivo', 'NK'), ('invivo', 'T'), ('ctm_lsk', 'Lym'), ('rodriguez', 'preB')],
    'reprogramming outcome': [('ctm_iep', 'reprogramming'), ('ctm_iep', 'dead-end')],
    'dopaminergic neuron': [('crest', 'DA')],
    'GABAergic neuron': [('crest', x) for x in ('GABABI', 'GABABL1', 'GABABL2', 'GABABL4', 'GABAUnk')],
    'glutamatergic neuron': [('crest', x) for x in ('GLUAL1', 'GLUBM1', 'GLUBM2', 'GLUFP', 'GLUMHB1')],
}
BESIDE = ('GA', 'GA-w', 'GA-out', 'DN', 'CR-CK')
ESTIMATORS_BESIDE = P.ESTIMATORS_BESIDE


def section_46(path=STUDY):
    with open(path, encoding='utf-8') as fh:
        lines = fh.read().split('\n')
    start = next(i for i, ln in enumerate(lines) if ln.startswith('### 4.6 '))
    end = next((i for i in range(start + 1, len(lines)) if re.match(r'#{2,3} ', lines[i])), len(lines))
    return '\n'.join(lines[start:end]).rstrip('\n') + '\n'


def sha256_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def sha256_file(path):
    with open(path, 'rb') as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def fixed_record():
    """The JSON block of FIXED.md, every hash checked; raises if anything changed or is missing."""
    with open(FIXED, encoding='utf-8') as fh:
        text = fh.read()
    rec = json.loads(re.search(r'```json\n(.*?)\n```', text, re.S).group(1))
    if sha256_text(section_46()) != rec['section_4_6_sha256']:
        raise SystemExit('section 4.6 has changed since it was fixed')
    for rel, h in rec['code_sha256'].items():
        if sha256_file(os.path.join(P.FOLDER, rel)) != h:
            raise SystemExit(f'{rel} has changed since it was fixed')
    if 'code/protocol_adapter.py' not in rec['code_sha256']:
        raise SystemExit('the adapter is not yet recorded in FIXED.md')
    changed = harness_changes(rec)
    if changed:
        raise SystemExit(f'harness functions this code calls changed since the fixed commit: {changed}')
    return rec


def harness_changes(rec):
    """The harness functions listed in FIXED.md whose definition differs between the fixed commit and the files read
    now (compared as parsed code, so comments and spacing do not count)."""
    import ast

    def defs(src):
        return {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(src).body
                if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    out = []
    for rel, names in rec['harness_functions_used'].items():
        old = defs(subprocess.run(['git', '-C', TB.BENCH, 'show', f"{rec['harness_commit']}:{rel}"],
                                  capture_output=True, text=True, check=True).stdout)
        with open(os.path.join(TB.BENCH, rel), encoding='utf-8') as fh:
            new = defs(fh.read())
        out += [f'{rel}:{n}' for n in names if old.get(n) != new.get(n)]
    return out


def released():
    if not os.path.exists(RELEASE):
        raise SystemExit('no release: the run on the confirmation data waits for results/protocol/release.json')
    with open(RELEASE) as fh:
        r = json.load(fh)
    if not r.get('released'):
        raise SystemExit('the release file does not release the run')
    return r


def plan(ds, rec):
    RA, RB = int(rec['R_A']), int(rec['R_B'])
    p = []
    if ds in TIER1:
        p.append(('A', RA))
    if ds == 'rodriguez':
        p.append(('A', 3))
    if ds in DESIGN_B:
        p.append(('B', RB))
    if ds in CONTROL:
        p.append(('C', RA))
    return p


def run(ds):
    rec = fixed_record()
    released()
    import protocol_adapter as AD
    B = AD.bundle(ds)
    out_dir = os.path.join(OUT, ds, 'units')
    for design, R in plan(ds, rec):
        which = BESIDE if design == 'A' else ('GA', 'GA-w')
        rc = P.run_units(B, P.units_of(B, design, R), out_dir, which, log=lambda s: print(s, flush=True))
        if rc:
            return rc
    if ds in STATED:
        path = os.path.join(out_dir, 'stated_design.npz')
        if not os.path.exists(path):
            w = STATED[ds]
            m = np.array([w.get(x, 1) for x in B['labels']], int)
            idx = np.arange(B['n'])
            Pst = P.estimators(B, idx, m, ('GA', 'GA-w'))
            np.savez_compressed(path, GA=Pst['GA'][B['scored']], **{'GA-w': Pst['GA-w'][B['scored']]})
    return 0


def t_upper(x):
    x = np.asarray(x, float)
    return float(x.mean() + stats.t.ppf(0.95, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def across(values):
    """Rules S, P and K across the counted datasets: values maps a dataset to its e_S, q and loss (GA-w)."""
    ks = list(values)
    if len(ks) < 4:
        return dict(datasets=ks, verdict='estimates and no verdict: fewer than four datasets count')
    eS = np.array([values[d]['e_S'] for d in ks])
    q = np.array([values[d]['q'] for d in ks])
    loss = np.array([values[d]['loss'] for d in ks])
    S = dict(mean=float(eS.mean()), upper=t_upper(eS))
    S['holds'] = bool(S['mean'] <= P.RULE_S[0] and S['upper'] < P.RULE_S[1])
    Pq = dict(mean=float(q.mean()), upper=t_upper(q))
    Pq['holds'] = bool(S['holds'] and Pq['upper'] < P.RULE_P_UPPER) if S['holds'] else None
    K = dict(mean=float(loss.mean()), upper=t_upper(loss))
    K['holds'] = bool(K['mean'] <= P.RULE_K[0] and K['upper'] < P.RULE_K[1])
    return dict(datasets=ks, S=S, P=Pq, K=K, holds=bool(S['holds'] and Pq['holds'] and K['holds']))


def stated_reading(B, out_dir, ds):
    import scores as S
    d = dict(np.load(os.path.join(out_dir, 'stated_design.npz')))
    w = STATED[ds]
    fw = np.array([w.get(e, 1) for e in B['ends']], float)
    y_obs = B['counts'] / B['counts'].sum(1, keepdims=True)
    cw = B['counts'] * fw[None, :]
    y_rw = cw / cw.sum(1, keepdims=True)
    clones_all, W = P.clone_weights(B)
    import jumplib as J
    res = dict(tv_GAw_GA=float(J.tv_rows(d['GA-w'], d['GA']).mean()))
    res['mean_signed_change'] = {e: float((d['GA-w'][:, k] - d['GA'][:, k]).mean()) for k, e in enumerate(B['ends'])
                                 if e in w}
    briers = {}
    for est in ('GA', 'GA-w'):
        for name, y in (('observed', y_obs), ('reweighted', y_rw)):
            b = S.brier(np.nan_to_num(d[est], nan=0.0), y)
            u, am = S.by_clone(b, B['clone'])
            briers[(est, name)] = (np.asarray(u), np.asarray(am, float))
    idx = np.searchsorted(clones_all, briers[('GA', 'observed')][0])
    for name in ('observed', 'reweighted'):
        diff = briers[('GA-w', name)][1] - briers[('GA', name)][1]
        boot = (W[:, idx] @ diff) / W[:, idx].sum(1)
        res[f'brier_GAw_minus_GA_{name}'] = dict(value=float(diff.mean()), ci95=[float(np.quantile(boot, 0.025)),
                                                                                  float(np.quantile(boot, 0.975))])
    res['consistent'] = bool(res['brier_GAw_minus_GA_reweighted']['value'] < 0 <
                             res['brier_GAw_minus_GA_observed']['value'])
    return res


def analyse():
    rec = fixed_record()
    import protocol_adapter as AD
    res = dict(fixed=rec, harness_commit=subprocess.run(['git', '-C', TB.BENCH, 'rev-parse', '--short', 'HEAD'],
                                                        capture_output=True, text=True).stdout.strip(), datasets={})
    values, counted, values_out = {}, {}, {}
    fate_verdicts = []
    for ds in TIER1 + TIER1B:
        B = AD.bundle(ds)
        out_dir = os.path.join(OUT, ds, 'units')
        clones_all, W = P.clone_weights(B)
        dres = {}
        for design, R in plan(ds, rec):
            ests = BESIDE if design == 'A' else ('GA', 'GA-w')
            groups, per, _ = P.summarise_design(B, out_dir, design, R, ests=ests, W=W, clones_all=clones_all)
            rules = P.rules_on_design(B, groups, per, design,
                                      estimators_read=('GA-w',) + (ESTIMATORS_BESIDE if design == 'A' else ()))
            rules['groups'] = {g: per[g]['rec'] for g in groups}
            if design == 'C':
                rules['added_noise'] = rules['means']['GA-w']['N'] - rules['means']['GA']['N']
            if design == 'B':                       # beside, deciding nothing: its expectation written in advance
                q = rules['GA-w']['q']['value']
                rules['expectation'] = 'the guard fails, or q is above 1'
                rules['expectation_met'] = bool((not rules['guard']['holds']) or q > 1)
            dres[design] = rules
            if design == 'A' and ds in TIER1 and rules['guard']['holds']:
                counted[ds] = True
                g = rules['GA-w']
                values[ds] = dict(e_S=g['e_S']['value'], q=g['q']['value'], loss=g['loss']['value'])
                go = rules.get('GA-out')
                if go:
                    values_out[ds] = dict(e_S=go['e_S']['value'], q=go['q']['value'], loss=go['loss']['value'])
            if design == 'A':
                for fate, v in rules.get('rule_L', {}).items():
                    fate_verdicts.append(dict(dataset=ds, fate=fate, against_twin=v['against_twin']['verdict'],
                                              against_GA=v['against_GA']['verdict']))
        if ds in STATED:
            dres['stated_design'] = stated_reading(B, out_dir, ds)
        res['datasets'][ds] = dres
    res['claim'] = 'designs that act on end populations, carried by design A (section 4.6)'
    res['across_design_A'] = across(values)
    out_rules = across(values_out) if len(values_out) >= 4 else dict(verdict='fewer than four datasets')
    res['correction_of_the_output'] = dict(rules=out_rules, suffices=bool(out_rules.get('S', {}).get('holds') and
                                                                          out_rules.get('K', {}).get('holds')))
    res['leave_one_source_out'] = {s: across({d: v for d, v in values.items() if SOURCES[d] != s})
                                   for s in sorted(set(SOURCES.values()))}
    by_source = {}
    for d, v in values.items():
        by_source.setdefault(SOURCES[d], []).append(v)
    src_means = {s: {k: float(np.mean([x[k] for x in vs])) for k in ('e_S', 'q', 'loss')} for s, vs in by_source.items()}
    res['means_by_source'] = dict(values=src_means, rules=across(src_means))
    if res['across_design_A'].get('holds') and not res['means_by_source']['rules'].get('holds'):
        res['across_design_A']['not_robust_to_the_unit'] = True
    kinds = {}
    for kind, members in KINDS.items():
        vs = [f for f in fate_verdicts if (f['dataset'], f['fate']) in members and f['dataset'] in TIER1]
        ends = any(f['against_twin'] == 'loss shown' for f in vs)
        kinds[kind] = dict(fates=vs, verdict='ends' if ends else
                           'supported' if any(f['against_twin'] == 'passes' for f in vs) else 'not decided')
    res['kinds_of_lineage'] = kinds
    res['fates_below_GA_on_the_thinned_data'] = sum(f['against_GA'] == 'loss shown' for f in fate_verdicts
                                                    if f['dataset'] in TIER1)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'analysis.json'), 'w') as fh:
        json.dump(res, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    print(json.dumps(dict(across=res['across_design_A'], kinds={k: v['verdict'] for k, v in kinds.items()}),
                     indent=1), flush=True)
    return 0


if __name__ == '__main__':
    act = sys.argv[1] if len(sys.argv) > 1 else ''
    if act == 'run':
        sys.exit(run(sys.argv[2]))
    sys.exit(analyse() if act == 'analyse' else 2)
