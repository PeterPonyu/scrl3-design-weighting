# Reproduce one graph-absorption unit on a public input

This example applies the paper’s exact-neighbour estimator to one controlled thinning of a public blood-cell expression matrix. It also checks a value from Figure 4c against the two raw clonal Brier scores used to calculate it. The public example has cell-type labels and its endpoint is graph recovery. The figure check uses the study’s saved clonal results. [Example code](public_vignette.py) · [Expected output in file order](public_vignette_expected.json) · [Scanpy public dataset](https://scanpy.readthedocs.io/en/stable/generated/scanpy.datasets.pbmc68k_reduced.html)

## Run from the project root

A fresh Linux x86-64 environment with Python 3.13.7 was used to test these commands. Scanpy 1.11.4 ships the input H5AD in its wheel. Installation uses the accompanying pinned dependencies. The estimator reads the project’s `code/` modules relative to this vignette. The command can run outside the lab workspace. [Dependency versions](vignette-requirements.txt)

```sh
uv venv --python 3.13.7 .venv-vignette
uv pip install --python .venv-vignette/bin/python --no-deps -r manuscript_bmc/vignette-requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export OPENBLAS_CORETYPE=Haswell
.venv-vignette/bin/python -I manuscript_bmc/public_vignette.py --check
```

The last line prints `Verified 13 rows in four prediction matrices and Fig. 4c (-0.01617).` Running the same command without `--check` prints the cell identifiers, column order, probabilities and summary measures as JSON.

## Input, thinning and ordering

The input has 700 cells and 765 genes. The script uses the expression matrix stored in `adata.raw.X` and preserves the input order of both rows and genes. It assigns the absorption columns in the order CD19+ B, CD14+ Monocyte, and reads predictions on all 13 CD34+ rows in file order. The SHA-256 of the H5AD is checked before the estimator runs.

For draw 0 of design A, 19 of the 95 CD19+ B cells are retained. Each retained B cell receives weight 5. Every other cell remains with weight 1. The thinned graph has 624 cells. The uniform twin retains the same number including all 13 read cells. The full, thinned, weighted and twin graphs each use their own components and exact neighbour lists. Row-to-subset indices are matched before comparing predictions. [Design and seed functions](../code/protocol_b.py) · [Exact-neighbour estimators](../code/prep_units.py)

| Graph | B probability on the first read cell | Mean total variation from the full graph across 13 cells |
|---|---:|---:|
| Full | 0.831984 | 0 |
| Thinned | 0.825986 | 0.006801 |
| Weighted | 0.994507 | 0.173563 |
| Uniform twin | 0.817224 | 0.016069 |

Weighting increased error on this draw. One draw gives a distance to the full graph. The shift and variance estimands in the paper require repeated draws. The check compares both probability columns for all 13 cells in all four graphs with absolute tolerance 10⁻⁶. It separately subtracts the two saved weighted Brier scores on cord blood and verifies the provenance entry for the corresponding plotted point to 10⁻¹². [Paired scores](../review/2026-12-02-round3/common_outcomes.json) · [Figure provenance](figures/provenance.tsv)
