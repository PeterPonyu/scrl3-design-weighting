# Design-Weighted Graph Absorption

Code, locked protocols, public-input example, verification scripts, figures, and LaTeX manuscript sources for:

> **Inverse-probability weights in the graph walk recover cell-fate predictions after thinning of terminal populations**  
> Zeyu Fu (ORCID: 0009-0001-8329-0108), Army Medical University

## Summary

Under 20% random retention of terminal populations across longitudinal single-cell cohorts, inverse-probability weighting (`1/f`) in weighted principal components, weight-cut neighbour lists, and graph transition probabilities removes nearly all excess squared shift beyond uniform subsampling (`e_S = 0.018`, 95% UL `0.043` locked; `0.041`, UL `0.090` exact) while keeping added draw variance modest (`q` UL `0.210-0.225`). Recovery extends to CellRank 2 kernels, Waddington-OT, StationaryOT, and STEMNET, joint multi-population thinning, and full-size snapshots up to 226,614 cells (`e_S` UL `0.081`, `q` UL `0.075` pooled across all six datasets). Clonal noninferiority remains undecided (`K` UL `0.069` locked, `0.051` exact vs `0.02` margin), and prospective sample-size tables quantify the specimens required to test it under physical sorting.

## Repositories and archives

Raw single-cell expression files (`*.h5ad`) and per-draw matrix outputs (`results/`, ~2.9 GB) are stored outside Git:

- GitHub (code, public example, figures, and LaTeX sources): https://github.com/PeterPonyu/scrl3-design-weighting
- Zenodo (archived code release): https://doi.org/10.5281/zenodo.24774349
- Figshare (`scRL3-supporting-records.zip` and `Supplementary_Source_Data.xlsx`): https://doi.org/10.6084/m9.figshare.35203708

## Layout

- `code/`: Design-weighted graph absorption, AMG conjugate-gradient solver, CellRank 2 and target-measure diffusion comparisons, confirmation harness, and exploratory scripts.
- `PREP_PROTOCOL.md`, `results/protocol/FIXED.md`, `results/protocol/DEVIATIONS.md`: Locked confirmation and exploratory protocol records.
- `manuscript_bmc/`: Public-input example (`PUBLIC_VIGNETTE.md`, `public_vignette.py`), Additional file 1 builder (`build_additional_file.py`), numerical verifier (`verify_numbers.py`), figure SVGs and HTML viewers (`figures/`), and manuscript builder (`build_latex.py`).
- `DATA_RECORD.md`: Public accessions (GEO, Figshare, scLTdb) for all seven cohorts.

## Verification and build

Run the standalone public-input example directly from a fresh clone (see `manuscript_bmc/PUBLIC_VIGNETTE.md` for pinned dependencies):

```sh
python3 -B manuscript_bmc/public_vignette.py --check
```

To verify all manuscript numbers and rebuild the PDFs (requires unpacking `scRL3-supporting-records.zip` from Figshare into the repository root):

```sh
python3 manuscript_bmc/verify_numbers.py
python3 manuscript_bmc/build_latex.py
```

## License

MIT License (`LICENSE`).
