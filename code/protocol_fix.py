"""Fix the protocol for confirmation data (DESIGN_STUDY.md, section 4.6, point 7): write results/protocol/FIXED.md
with the date, the numbers of draws R_A and R_B, the harness commit and the harness functions the code calls, and the
SHA-256 of section 4.6 and of each code file. code/protocol_confirm.py checks every hash before it runs.
The synthetic check failed on design O (results/protocol/synthetic/analysis.json). By the ruling of section 13 of
REVIEW_COORDINATOR_2026-11-24.md the claim is narrowed to designs that act on end populations (design A), and the
protocol is fixed on design A. So this script refuses unless the check's conditions of recovery (1 to 3) hold on design
A, the planning run did not send its numbers back (results/protocol/planning/analysis.json), and FIXED.md does not
exist yet. FIXED.md records that the check failed, where, and the ruling.
  python -I -B code/protocol_fix.py            fix (once)
  python -I -B code/protocol_fix.py --adapter  add the adapter's SHA-256 (once, when code/protocol_adapter.py exists)"""
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import protocol_confirm as PC  # noqa: E402

CODE = ['code/protocol_b.py', 'code/protocol_synthetic.py', 'code/protocol_planning_run.py', 'code/protocol_confirm.py',
        'code/protocol_fix.py', 'code/run_protocol_point5.sh', 'code/test_b.py', 'code/jumplib.py', 'code/machine.py']
HARNESS_USED = {'benchmark/scores.py': ['brier', 'by_clone', 'correction_strata_plugin'],
                'benchmark/truth.py': ['fill_missing', 'load', 'read_obs', 'manifest', 'cohort_clones']}


def main(argv):
    fixed = PC.FIXED
    if '--adapter' in argv:
        with open(fixed, encoding='utf-8') as fh:
            text = fh.read()
        rec = json.loads(re.search(r'```json\n(.*?)\n```', text, re.S).group(1))
        if 'code/protocol_adapter.py' in rec['code_sha256']:
            raise SystemExit('the adapter is already recorded')
        rec['code_sha256']['code/protocol_adapter.py'] = PC.sha256_file(os.path.join(FOLDER, 'code/protocol_adapter.py'))
        rec['adapter_added'] = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        text = re.sub(r'```json\n.*?\n```', '```json\n' + json.dumps(rec, indent=1) + '\n```', text, flags=re.S)
        with open(fixed, 'w', encoding='utf-8') as fh:
            fh.write(text)
        print('adapter recorded', rec['code_sha256']['code/protocol_adapter.py'])
        return 0
    if os.path.exists(fixed):
        raise SystemExit('the protocol is fixed already: ' + fixed)
    with open(os.path.join(FOLDER, 'results', 'protocol', 'synthetic', 'analysis.json')) as fh:
        syn = json.load(fh)
    with open(os.path.join(FOLDER, 'results', 'protocol', 'planning', 'analysis.json')) as fh:
        plan = json.load(fh)
    vA = syn['verdict']['A']
    if not (vA['condition_1'] and vA['condition_2'] and vA['condition_3']):
        raise SystemExit("the synthetic check's conditions of recovery do not hold on design A: the protocol is not fixed")
    failed = [f"design {d}: condition {i}" for d, v in syn['verdict'].items() for i in (1, 2, 3, 4)
              if not v[f'condition_{i}']]
    if plan.get('comes_back_on_power') or plan['gene_set'].get('comes_back'):
        raise SystemExit('the planning run sends its numbers back: the protocol is not fixed')
    R_A, R_B = plan['draws']['R_A'], plan['draws']['R_B']
    if R_A is None or R_B is None:
        raise SystemExit('no number of draws meets its target: the protocol is not fixed')
    commit = subprocess.run(['git', '-C', PC.TB.BENCH, 'rev-parse', 'HEAD'], capture_output=True,
                            text=True).stdout.strip()
    rec = dict(fixed=datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), R_A=int(R_A), R_B=int(R_B),
               claim='designs that act on end populations, carried by design A on the six tier-1 datasets (rules S, '
                     'P, K and L); design B on the in-vivo experiment beside, deciding nothing, with its expectation: '
                     'the guard fails or q is above 1',
               synthetic_check=dict(passes=bool(syn['passes']), failed=failed,
                                    design_A_conditions_of_recovery_hold=True,
                                    ruling='section 13 of REVIEW_COORDINATOR_2026-11-24.md: the verdict stands (failed '
                                           'on design O); the claim narrowed to designs on end populations; fixed on '
                                           'design A; the jackknife stays at R_A = 6 (it overstates the draws\' part '
                                           'by about 1.8 there)'),
               harness_commit=commit, harness_functions_used=HARNESS_USED,
               section_4_6_sha256=PC.sha256_text(PC.section_46()),
               code_sha256={c: PC.sha256_file(os.path.join(FOLDER, c)) for c in CODE},
               point5_results_sha256={p: PC.sha256_file(os.path.join(FOLDER, p)) for p in
                                      ('results/protocol/synthetic/analysis.json',
                                       'results/protocol/planning/analysis.json')})
    text = (f"# The protocol for confirmation data: fixed\n\nFixed on {rec['fixed']} (section 4.6 of DESIGN_STUDY.md, "
            f"point 7). Section 4.6 and the code below may not change from here on; code/protocol_confirm.py checks "
            f"every hash before it runs, and that the harness functions listed are those of the commit recorded. The "
            f"adapter's hash is added once it exists (code/protocol_fix.py --adapter), before any confirmation result "
            f"is read.\n\n```json\n{json.dumps(rec, indent=1)}\n```\n")
    with open(fixed, 'w', encoding='utf-8') as fh:
        fh.write(text)
    print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
