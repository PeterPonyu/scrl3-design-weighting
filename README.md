# scRL3 Design-Weighted Graph Absorption

Reproducible code, frozen protocols, public-input vignette, independent numerical verification, vector figures, and LaTeX manuscript sources for:

> **Recovering graph-based cell-fate predictions after random thinning of terminal populations**  
> Zeyu Fu (ORCID: 0009-0001-8329-0108), Army Medical University

## Overview

Under controlled 20% random thinning of terminal populations across longitudinal single-cell cohorts, inverse-probability weighting (`1/f`) inside principal components, weight-cut kNN neighbour lists, and the transition walk recovers nearly all of the unthinned graph absorption shift (`e_S = 0.018`, 95% UL `0.043` locked; `0.041`, UL `0.090` exact) while keeping added variance modest (`q` UL `0.210–0.225`) and extending cleanly to CellRank 2 kernels. Clonal noninferiority remains unresolved (`K` UL `0.069` locked, `0.051` exact vs `0.02` margin), and we quantify the specimen sample sizes needed to test clonal noninferiority under physical sorting.

## Archives & DOIs

Raw single-cell datasets (`*.h5ad`) and full per-draw result matrices (`results/`, ~2.9 GB) are excluded from the Git repository and linked externally:

- **GitHub (code, vignette & LaTeX sources):** https://github.com/PeterPonyu/scrl3-design-weighting
- **Zenodo (archived code, protocols & vector figure bundle):** https://doi.org/10.5281/zenodo.24774349
- **Figshare (source data archive `scRL3-supporting-records.zip` & workbook `Supplementary_Source_Data.xlsx`):** https://doi.org/10.6084/m9.figshare.35203708

## Repository structure

- `code/` — Design-weighted graph absorption, CellRank 2 and target-measure diffusion comparisons, confirmation harness, and exploratory unit scripts.
- `PREP_PROTOCOL.md`, `results/protocol/FIXED.md`, `results/protocol/DEVIATIONS.md` — Frozen confirmation and exploratory protocol records.
- `manuscript_bmc/` — Manuscript text (`DRAFT_v1.md`), public-input vignette (`PUBLIC_VIGNETTE.md`, `public_vignette.py`), Additional file 1 builder (`build_additional_file.py`, sections `A1–A9`), numerical verifier (`verify_numbers.py`), standalone vector SVGs and interactive HTML viewers (`figures/*.svg`, `figures/Fig1_schematic_overview.html`, `figures/scRL3-figures.html`), and canonical LaTeX builder (`build_latex.py`).
- `DATA_RECORD.md` — Public accessions (GEO, Figshare, scLTdb) for all seven cohorts.

## Quick verification

```sh
python3 manuscript_bmc/verify_numbers.py
python3 -B manuscript_bmc/public_vignette.py --check
python3 manuscript_bmc/build_latex.py
```

## License

Code is released under the MIT License (`LICENSE`).
