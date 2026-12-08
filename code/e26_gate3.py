"""E26 gate 3 (box): E26's full-size in vivo units against E24's stored units, and E24's in vivo readings reproduced.

Pass: E26's in vivo e_S, q and K (both settings, common_fates and all_fates) equal E24's to 1e-3 (printed precision);
and, where E24's unit files survive, every one of the 96 units and its twin agrees array by array (GA, GA-w and the
twin's GA within 1e-9, other arrays identical). E24's unit files were wiped with the box run that made them
(PLAN.md, revision 2026-12-07); without them the readings are the gate. Writes results/prep/E26/gate3.json; exit 1 on any failure.
Run after `e26_fullsize_amg.py run --datasets invivo` and `analyse --datasets invivo`.
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PREP = os.path.abspath(os.path.join(HERE, '..', 'results', 'prep'))
TOL, TOL_READ = 1e-9, 1e-3
FLOAT_KEYS = ('GA', 'GA-w')


def compare_units():
    out, ok = {}, True
    for setting in ('nominal', 'exact'):
        ref = sorted(glob.glob(os.path.join(PREP, 'E24', setting, 'invivo', 'units', '*.npz')))
        new_dir = os.path.join(PREP, 'E26', setting, 'invivo', 'units')
        worst, n = 0.0, 0
        for p in ref:
            q = os.path.join(new_dir, os.path.basename(p))
            if not os.path.exists(q):
                out.setdefault('missing', []).append(q)
                ok = False
                continue
            a, b = np.load(p, allow_pickle=False), np.load(q, allow_pickle=False)
            if set(a.files) != set(b.files):
                ok = False
                out.setdefault('key_mismatch', []).append(os.path.basename(p))
                continue
            for k in a.files:
                x, y = a[k], b[k]
                if k in FLOAT_KEYS:
                    fin = np.isfinite(x)
                    if not np.array_equal(fin, np.isfinite(y)):
                        ok = False
                        out.setdefault('nan_mismatch', []).append(f'{os.path.basename(p)}:{k}')
                        continue
                    d = float(np.abs(x[fin] - y[fin]).max()) if fin.any() else 0.0
                    worst = max(worst, d)
                    if d > TOL:
                        ok = False
                        out.setdefault('over_tol', []).append(f'{os.path.basename(p)}:{k}:{d:.3g}')
                elif not np.array_equal(x, y):
                    ok = False
                    out.setdefault('array_differs', []).append(f'{os.path.basename(p)}:{k}')
            n += 1
        out[setting] = dict(files_compared=n, files_expected=len(ref), max_abs_diff=worst)
        out[setting]['e24_units_present'] = bool(ref)
        if ref:
            ok &= n == len(ref) == 192          # 96 units and 96 twins per setting
    return out, ok


def compare_readings():
    a = json.load(open(os.path.join(PREP, 'E24', 'analysis.json')))['settings']
    b = json.load(open(os.path.join(PREP, 'E26', 'analysis.json')))['settings']
    rows, ok = [], True
    for s in ('nominal', 'exact'):
        for reading in ('common_fates', 'all_fates'):
            x, y = a[s][reading]['datasets']['invivo'], b[s][reading]['datasets']['invivo']
            for m in ('e_S', 'q', 'loss'):
                if m not in x:
                    continue
                vx, vy = x[m]['value'], y[m]['value']
                d = abs(vx - vy) if vx is not None and vy is not None else (0.0 if vx == vy else float('inf'))
                rows.append(dict(setting=s, reading=reading, metric=m, e24=vx, e26=vy, diff=d))
                ok &= d <= TOL_READ
    return rows, ok


def main():
    units, ok_u = compare_units()
    reads, ok_r = compare_readings()
    rec = dict(tolerance_arrays=TOL, tolerance_readings=TOL_READ, units=units, readings=reads,
               passed=bool(ok_u and ok_r))
    with open(os.path.join(PREP, 'E26', 'gate3.json'), 'w') as fh:
        json.dump(rec, fh, indent=1)
    print(json.dumps(dict(passed=rec['passed'], units={k: v for k, v in units.items() if k in ('nominal', 'exact')}),
                     indent=1))
    return 0 if rec['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
