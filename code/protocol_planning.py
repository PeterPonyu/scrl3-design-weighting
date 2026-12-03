"""Planning numbers for the protocol for confirmation data (DESIGN_STUDY.md, section 4.6), from the culture's saved
units of the test of (b) as code/test_b_draws.py reads them (results/test_b/draws.json). Discovery data only; nothing
is run on any other data.

The two estimands of the protocol, read on a design's lineages or populations g, in squared distance (the sum over
fates of squared differences of shares, averaged over the scored cells):
  shift  C(X) = the mean over pairs of distinct draws of the product of their two changes from the full data's shares;
         its expectation is the squared change of X's expected shares, whatever the number of draws R;
  noise  N(X) = half the mean squared distance between two draws.
  e_S = (C(GA-w) - C(twin)) / (C(GA) - C(twin))      the share of the design's squared shift that GA-w leaves
  q   = (N(GA-w) - N(GA)) / (C(GA) - C(GA-w))        the noise the weights add over the squared shift they remove
Each is a ratio of sums over g. Its variance over the draws is taken by the delete-one-draw jackknife within each g
(draws are independent across g; the design's draw s and its twin's draw s are left out together), linearised:
Var = sum_g Var_g(A_g - r B_g) / (sum_g B_g)^2. With three draws, leaving one out leaves one pair.

Projection to R draws per g. The variation of C between draws enters through single draws (its terms in one draw's
change, which fall as 1/R) and through pairs (the product of two draws' noise, which falls as 1/(R(R-1))). Three draws
cannot separate the two, so the projection gives both: Var(R) = Var(3) x 3/R (all through single draws: the upper
bound) and Var(3) x 6/(R(R-1)) (all through pairs: the lower bound).

Writes results/protocol/planning_from_discovery.json.
Usage  <scrl2-paper>/env/matrix/bin/python -I -B code/protocol_planning.py"""
import itertools
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.dirname(HERE)
SRC = os.path.join(FOLDER, 'results', 'test_b', 'draws.json')
OUT = os.path.join(FOLDER, 'results', 'protocol', 'planning_from_discovery.json')
R0 = 3
PAIRS = list(itertools.combinations(range(R0), 2))
RS = (3, 4, 6, 8, 10, 12, 15, 20, 30)


def pair_mean(vals, leave=None):
    return float(np.mean([v for (i, j), v in zip(PAIRS, vals) if leave is None or leave not in (i, j)]))


def ratio_jackknife(groups, num, den):
    """num(g, leave) and den(g, leave): a group's numerator and denominator with draw `leave` left out (None: all)."""
    A = np.array([num(g, None) for g in groups])
    B = np.array([den(g, None) for g in groups])
    r = A.sum() / B.sum()
    var = 0.0
    per = {}
    for q, g in enumerate(groups):
        z = np.array([num(g, s) - r * den(g, s) for s in range(R0)])
        v = (R0 - 1) / R0 * ((z - z.mean()) ** 2).sum()
        per[g] = float(v)
        var += v
    return float(r), float(var / B.sum() ** 2), per, float(B.sum())


def project(var3):
    return {str(R): dict(se_upper=float(np.sqrt(var3 * R0 / R)),
                         se_lower=float(np.sqrt(var3 * R0 * (R0 - 1) / (R * (R - 1))))) for R in RS}


def smallest_R(var3, target_se):
    out = {}
    for name, scale in (('upper', lambda R: R0 / R), ('lower', lambda R: R0 * (R0 - 1) / (R * (R - 1)))):
        R = 2
        while np.sqrt(var3 * scale(R)) > target_se and R < 1000:
            R += 1
        out[name] = R
    return out


def main():
    with open(SRC) as fh:
        src = json.load(fh)
    res = dict(note='planning numbers from the discovery data (the culture, all scored clones at 2); they decide '
                    'nothing', source=os.path.relpath(SRC, FOLDER), draws_in_discovery=R0)
    for key in ('A_0.2', 'B_0.2', 'A_0.5', 'B_0.5'):
        G = src[key]['groups']
        groups = list(G)

        def C(g, X, leave):
            return pair_mean(G[g]['draws'][X]['shift_sq'], leave)

        def N(g, X, leave):
            return pair_mean(G[g]['draws'][X]['noise_sq'], leave)

        def single(g, X, leave):
            v = G[g]['draws'][X]['single']
            return float(np.mean([x for s, x in enumerate(v) if s != leave]))

        eS, vS, perS, denS = ratio_jackknife(groups, lambda g, s: C(g, 'GA-w', s) - C(g, 'twin', s),
                                             lambda g, s: C(g, 'GA', s) - C(g, 'twin', s))
        q, vq, perq, denq = ratio_jackknife(groups, lambda g, s: N(g, 'GA-w', s) - N(g, 'GA', s),
                                            lambda g, s: C(g, 'GA', s) - C(g, 'GA-w', s))
        e1, v1, _, _ = ratio_jackknife(groups, lambda g, s: single(g, 'GA-w', s) - single(g, 'twin', s),
                                       lambda g, s: single(g, 'GA', s) - single(g, 'twin', s))
        rec = dict(groups=groups,
                   shift_sq={X: float(np.mean([C(g, X, None) for g in groups])) for X in ('GA', 'GA-w', 'twin')},
                   noise_sq={X: float(np.mean([N(g, X, None) for g in groups])) for X in ('GA', 'GA-w', 'twin')},
                   e_S=eS, e_S_se_draws_at_3=float(np.sqrt(vS)), e_S_projection=project(vS),
                   e_S_R_for_se_0p10=smallest_R(vS, 0.10), e_S_R_for_se_0p05=smallest_R(vS, 0.05),
                   q=q, q_se_draws_at_3=float(np.sqrt(vq)), q_projection=project(vq),
                   q_R_for_se_0p10=smallest_R(vq, 0.10),
                   e_one_draw=e1, e_one_draw_se_draws_at_3=float(np.sqrt(v1)),
                   jackknife_variance_by_group=dict(e_S=perS, q=perq))
        res[key] = rec
        print(key, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()
                               if k in ('e_S', 'e_S_se_draws_at_3', 'e_S_R_for_se_0p10', 'e_S_R_for_se_0p05', 'q',
                                        'q_se_draws_at_3', 'q_R_for_se_0p10', 'e_one_draw',
                                        'e_one_draw_se_draws_at_3')}))
        print('   e_S se at R (upper, lower):', {R: (round(v['se_upper'], 3), round(v['se_lower'], 3))
                                                  for R, v in rec['e_S_projection'].items()})
        print('   q   se at R (upper, lower):', {R: (round(v['se_upper'], 3), round(v['se_lower'], 3))
                                                  for R, v in rec['q_projection'].items()})
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w') as fh:
        json.dump(res, fh, indent=1)
    print('written', OUT)


if __name__ == '__main__':
    main()
