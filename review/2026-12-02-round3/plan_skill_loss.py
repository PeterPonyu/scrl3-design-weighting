"""Print prospective sample sizes for both clauses of the scRL3 skill-loss rule.

Assume independent, equally weighted Normal specimen-level paired losses with
unknown common variance. The grid uses design assumptions, not pilot estimates.
Run with Python, NumPy and SciPy. No study outcomes are read.
"""
import csv
import math
import sys
from functools import lru_cache

from scipy.integrate import quad
from scipy.special import gammainc, ndtri
from scipy.stats import t

POINT = 0.01
MARGIN = 0.02
SDS = (0.02, 0.05, 0.167)
MEANS = (-0.01, 0.0, 0.005, 0.01)
TARGETS = (0.80, 0.90)


@lru_cache(maxsize=None)
def critical(n):
    return t.ppf(0.95, n - 1)


def pass_probability(n, mu, sigma):
    """Integrate over the standardized mean, using the independent sample variance."""
    se = sigma / math.sqrt(n)
    z_limit = (POINT - mu) / se
    if z_limit <= -10:
        return 0.0  # omitted normal tail is below 8e-24
    df = n - 1
    t95 = critical(n)

    def integrand(z):
        sd_limit = ((MARGIN - mu) / se - z) / t95
        allowed_variance = gammainc(df / 2, df * sd_limit ** 2 / 2)
        return math.exp(-z ** 2 / 2) * allowed_variance / math.sqrt(2 * math.pi)

    return quad(integrand, -10, min(z_limit, 10), epsabs=1e-11, epsrel=1e-11)[0]


def minimum_units(mu, sigma, target):
    if mu >= POINT:
        return None  # the point-estimate clause alone has probability at most 1/2
    # Smaller n cannot reach the target even if the upper-limit clause always passes.
    first_possible = max(2, math.ceil((ndtri(target) * sigma / (POINT - mu)) ** 2))
    n = first_possible
    while pass_probability(n, mu, sigma) < target:
        n += 1
    return n


def main():
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(["assumed_mean_loss", "assumed_sd", "target_probability", "min_independent_units",
                     "probability_at_n_minus_1", "probability_at_n", "point_clause_ceiling_if_unattainable"])
    for mu in MEANS:
        for sd in SDS:
            for target in TARGETS:
                n = minimum_units(mu, sd, target)
                if n is None:
                    writer.writerow([mu, sd, target, "", "", "", 0.5])
                else:
                    previous = f"{pass_probability(n - 1, mu, sd):.9f}" if n > 2 else ""
                    writer.writerow([mu, sd, target, n, previous, f"{pass_probability(n, mu, sd):.9f}", ""])


if __name__ == "__main__":
    main()
