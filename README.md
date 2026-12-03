# scRL3 Design-Weighted Graph Absorption

Code, frozen protocols, public-input vignette, and LaTeX manuscript sources for:

> **Recovering graph-based cell-fate predictions after random thinning of terminal populations**  
> Zeyu Fu (ORCID: 0009-0001-8329-0108), Army Medical University

## Repository scope (code only)

Raw single-cell datasets (`*.h5ad`) and large per-draw result matrices (`results/`, ~2.9 GB) are **not** stored in this code repository:

- **GitHub (code, vignette & LaTeX sources):** https://github.com/PeterPonyu/scrl3-design-weighting
- **Zenodo (archived code & protocol scripts):** https://doi.org/10.5281/zenodo.24774349
- **Figshare (source data, numerical result tables & supporting records):** https://doi.org/10.6084/m9.figshare.35203708

## Contents

- `code/` — Design-weighted graph absorption, CellRank/TMD comparisons, confirmation harness, and exploratory unit scripts.
- `PREP_PROTOCOL.md`, `results/protocol/FIXED.md`, `results/protocol/DEVIATIONS.md` — Frozen confirmation and exploratory protocol records.
- `manuscript_bmc/` — Manuscript text (`DRAFT_v1.md`), public-input vignette (`PUBLIC_VIGNETTE.md`, `public_vignette.py`), Additional file 1 builder (`build_additional_file.py`), figure generator (`figures/make_figures.py`), schematic overview (`figures/Fig1_schematic_overview.svg`, `Fig1_schematic_overview.html`), and canonical LaTeX builder (`build_latex.py`).
- `DATA_RECORD.md` — Public accession list (GEO, Figshare, scLTdb) for all seven cohorts.

## License

Code is released under the MIT License (`LICENSE`).
