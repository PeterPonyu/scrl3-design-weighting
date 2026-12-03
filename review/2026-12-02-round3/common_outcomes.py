"""Compare saved E1 GA and E15 diffusion outputs on the same cells, masks and outcomes.

Run with ../scrl2-paper/env/matrix/bin/python -B review/2026-12-02-round3/common_outcomes.py.
Lower Brier score or squared graph error is better. Differences are GA minus TMD.
If the preferred model changes with the graph target or among sources, report that
dependence. The raw clonal Brier endpoint is identical for both families.
"""
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PREP = ROOT / "results/prep"
FAMILIES = {"GA": ("E1", "GA"), "TMD": ("E15", "TMD")}
SOURCES = {"invivo": "Weinreb", "cytokine": "Weinreb", "ctm_lsk": "Jindal",
           "ctm_iep": "Jindal", "crest": "Xie", "cordblood": "Gao and Barile"}


def loaded_unit(path):
    with np.load(path, allow_pickle=False) as unit:
        return {key: unit[key] for key in ("read", "keep", "GA", "GA-w")}


def dataset_result(ds, e14):
    with (PREP / "bundles" / f"{ds}.pkl").open("rb") as stream:
        bundle = pickle.load(stream)
    folders = {name: PREP / group / family / ds / "units" for name, (group, family) in FAMILIES.items()}
    refs = {}
    for name, folder in folders.items():
        with np.load(folder / "full.npz", allow_pickle=False) as full:
            refs[name] = full["GA"]
    groups = list(bundle["ends"])
    assert len(groups) == len(set(groups))
    scored = np.asarray(bundle["scored"])
    row_of = {int(c): i for i, c in enumerate(scored)}
    floor = bundle["end_cells"] / bundle["end_cells"].sum()
    briers = {k: [] for k in ("GA_plain", "GA_weighted", "TMD_plain", "TMD_weighted")}
    graph = {k: [] for k in ("GA_to_GA", "TMD_to_GA", "GA_to_TMD", "TMD_to_TMD")}
    clone_contrasts = []
    all_clones = np.unique(bundle["clone"])
    eligible_cells, total_cells, complete_groups = 0, 0, 0
    missing = {k: 0 for k in briers}
    for group in groups:
        predictions = {k: [] for k in briers}
        read = None
        for draw in range(6):
            name = f"A_{group}_0.2_{draw}.npz"
            units = {k: loaded_unit(folder / name) for k, folder in folders.items()}
            np.testing.assert_array_equal(units["GA"]["keep"], units["TMD"]["keep"])
            for family, unit in units.items():
                if read is None:
                    read = unit["read"]
                np.testing.assert_array_equal(read, unit["read"])
                predictions[family + "_plain"].append(unit["GA"])
                predictions[family + "_weighted"].append(unit["GA-w"])
        idx = np.array([row_of[int(cell)] for cell in read])
        truth = bundle["counts"][idx] / bundle["counts"][idx].sum(axis=1, keepdims=True)
        unique, inverse, counts = np.unique(bundle["clone"][idx], return_inverse=True, return_counts=True)
        np.testing.assert_array_equal(unique, all_clones)
        weighted_clone_errors = {}
        for k, draws in predictions.items():
            arr = np.stack(draws)
            valid = np.isfinite(arr).all(axis=2)
            missing[k] += int((~valid).sum())
            filled = np.where(valid[:, :, None], arr, floor)
            per_cell = ((filled - truth) ** 2).sum(axis=2).mean(axis=0)
            by_clone = np.bincount(inverse, weights=per_cell, minlength=len(unique)) / counts
            if k in ("GA_weighted", "TMD_weighted"):
                weighted_clone_errors[k] = by_clone
            briers[k].append(float(by_clone.mean()))
            predictions[k] = arr
        clone_contrasts.append(weighted_clone_errors["GA_weighted"] - weighted_clone_errors["TMD_weighted"])
        # Common cell support across both full targets and all weighted predictions on all draws.
        ok = np.logical_and.reduce([np.isfinite(ref[read]).all(axis=1) for ref in refs.values()] +
                                   [np.isfinite(predictions[k + "_weighted"]).all(axis=(0, 2)) for k in FAMILIES])
        total_cells += len(read)
        eligible_cells += int(ok.sum())
        if ok.any():
            complete_groups += 1
            for target, ref in refs.items():
                for family in FAMILIES:
                    delta = predictions[family + "_weighted"][:, ok] - ref[read[ok]]
                    graph[f"{family}_to_{target}"].append(float(np.square(delta).sum(axis=2).mean()))
    assert complete_groups == len(groups)
    briers = {k: float(np.mean(v)) for k, v in briers.items()}
    graph = {k: float(np.mean(v)) for k, v in graph.items()}
    for key, old in [("GA_plain", "GA"), ("GA_weighted", "GA-w")]:
        np.testing.assert_allclose(briers[key], e14["raw_brier"][old], rtol=0, atol=1e-11)
    difference = np.mean(clone_contrasts, axis=0)
    np.testing.assert_allclose(difference.mean(), briers["GA_weighted"]-briers["TMD_weighted"], atol=1e-12)
    boot = np.random.default_rng(0).integers(len(all_clones), size=(2000, len(all_clones)))
    ci = np.quantile(difference[boot].mean(axis=1), [0.025, 0.975]).tolist()
    return dict(source=SOURCES[ds], fates=len(groups), matched_draws=6 * len(groups), scored_cells=len(scored),
                clones=len(all_clones), common_graph_cell_fates=eligible_cells,
                possible_graph_cell_fates=total_cells, floor_fills_across_draws=missing,
                raw_brier=briers, brier_GAw_minus_TMDw=briers["GA_weighted"]-briers["TMD_weighted"],
                paired_clone_ci95=ci,
                brier_weight_effect_GA=briers["GA_weighted"]-briers["GA_plain"],
                brier_weight_effect_TMD=briers["TMD_weighted"]-briers["TMD_plain"], graph_mse=graph,
                difference_on_full_GA=graph["GA_to_GA"]-graph["TMD_to_GA"],
                difference_on_full_TMD=graph["GA_to_TMD"]-graph["TMD_to_TMD"])


def summarize(values):
    keys = ("brier_GAw_minus_TMDw", "brier_weight_effect_GA", "brier_weight_effect_TMD",
            "difference_on_full_GA", "difference_on_full_TMD")
    return {k: float(np.mean([row[k] for row in values])) for k in keys}


def main():
    e14_file = PREP / "e14.json"
    e14 = json.loads(e14_file.read_text())["datasets"]
    analysis = json.loads((PREP / "analysis.json").read_text())["analyses"]
    for key in ("E1|GA", "E15|TMD"):
        assert set(analysis[key]["counted"]) == set(SOURCES)
    results = {ds: dataset_result(ds, e14[ds]) for ds in SOURCES}
    sources = {s: summarize([r for r in results.values() if r["source"] == s])
               for s in sorted(set(SOURCES.values()))}
    out = dict(label="Exploratory reanalysis of paired terminal-thinning draws at retention 0.2.",
               units="Mean over draws then cells and fates for graph MSE. Equal clones within fate for raw Brier.",
               datasets=results, equal_dataset_mean=summarize(results.values()), by_source=sources,
               equal_source_mean=summarize(sources.values()),
               leave_one_source_out={s: summarize([r for r in results.values() if r["source"] != s])
                                     for s in sources},
               supporting_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in (e14_file, PREP / "analysis.json")})
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
