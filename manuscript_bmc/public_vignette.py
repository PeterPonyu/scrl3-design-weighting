"""One controlled thinning on the public PBMC example distributed with Scanpy."""

import argparse
import csv
import hashlib
import json
import sys
from importlib.resources import files
from pathlib import Path

import numpy as np
import scanpy as sc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "code"))
import prep_units
import protocol_b


def public_unit():
    source = files("scanpy.datasets").joinpath("10x_pbmc68k_reduced.h5ad")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != "e71d41e737c941559b7c57c9243bdb3d2c889c2adfdf00e3422ac6b46783676f":
        raise ValueError("The bundled PBMC input differs from the Scanpy 1.11.4 example")
    adata = sc.datasets.pbmc68k_reduced()
    labels = adata.obs["bulk_labels"].to_numpy()
    ends = ["CD19+ B", "CD14+ Monocyte"]
    end_of = np.full(adata.n_obs, -1)
    for index, label in enumerate(ends):
        end_of[labels == label] = index
    read = np.flatnonzero(labels == "CD34+")
    bundle = dict(name="pbmc68k_reduced", n=adata.n_obs, kind="normalised", X=adata.raw.X,
                  scored=read, ends=ends, end_of=end_of)
    design = dict(design="A", group=ends[0], f=0.2, draw=0)
    keep, retained, _ = protocol_b.thin(bundle, design)
    twin = protocol_b.twin_keep(bundle, design, int(keep.sum()), read)
    start = labels == "CD34+"
    all_rows = np.arange(adata.n_obs)
    kept_rows = all_rows[keep]
    twin_rows = all_rows[twin]
    weights = np.where(end_of[kept_rows] == 0, 1 / design["f"], 1)
    full, _ = prep_units.estimates(bundle, all_rows, {}, ["GA"], start)
    thinned, weighted = prep_units.estimates(bundle, kept_rows, {"design": (weights, "all")}, ["GA"], start)
    uniform, _ = prep_units.estimates(bundle, twin_rows, {}, ["GA"], start)

    # All row maps are in increasing original file order. Both samples retain every read cell.
    assert keep[read].all() and twin[read].all() and keep.sum() == twin.sum()
    pred = dict(full=full["GA"][read], thinned=thinned["GA"][np.searchsorted(kept_rows, read)],
                weighted=weighted["design"]["GA"][np.searchsorted(kept_rows, read)],
                twin=uniform["GA"][np.searchsorted(twin_rows, read)])
    for values in pred.values():
        assert np.isfinite(values).all() and (values >= 0).all()
        np.testing.assert_allclose(values.sum(axis=1), 1.0, atol=1e-10)
    tv = {name: float(0.5 * np.abs(values - pred["full"]).sum(axis=1).mean())
          for name, values in pred.items() if name != "full"}
    return dict(input_sha256=digest, full_cells=adata.n_obs, features=adata.raw.n_vars,
                target_cells=int((end_of == 0).sum()), retained_target_cells=len(retained),
                retained_cells=len(kept_rows), retention=design["f"], fate_order=ends,
                scored_ids=adata.obs_names[read].tolist(), probabilities={k: v.tolist() for k, v in pred.items()},
                mean_total_variation_from_full=tv)


def check_figure():
    record = ROOT / "review/2026-12-02-round3/common_outcomes.json"
    cohort = json.loads(record.read_text())["datasets"]["cordblood"]
    scores = cohort["raw_brier"]
    delta = scores["GA_weighted"] - scores["TMD_weighted"]
    with (HERE / "figures/provenance.tsv").open() as handle:
        marks = [row for row in csv.DictReader(handle, delimiter="\t") if row["figure"] == "Fig4"
                 and row["panel"] == "c" and row["json_path"] == "datasets.cordblood.brier_GAw_minus_TMDw"]
    assert len(marks) == 1 and marks[0]["file"] == str(record.relative_to(ROOT))
    np.testing.assert_allclose(delta, float(marks[0]["value"]), rtol=0, atol=1e-12)
    return delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare all predictions with the reference and check Fig. 4c")
    args = parser.parse_args()
    result = public_unit()
    if args.check:
        expected = json.loads((HERE / "public_vignette_expected.json").read_text())
        for key in result.keys() - {"probabilities", "mean_total_variation_from_full"}:
            assert result[key] == expected[key], key
        for key, values in result["probabilities"].items():
            np.testing.assert_allclose(values, expected["probabilities"][key], atol=1e-6, rtol=0)
        for key, value in result["mean_total_variation_from_full"].items():
            np.testing.assert_allclose(value, expected["mean_total_variation_from_full"][key], atol=1e-6, rtol=0)
        print(f"Verified {len(result['scored_ids'])} rows in four prediction matrices and Fig. 4c ({check_figure():+.5f}).")
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
