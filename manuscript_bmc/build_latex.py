#!/usr/bin/env python3
"""Canonical LaTeX build and packaging entrypoint for the scRL3 BMC Bioinformatics paper."""

from __future__ import annotations

import csv
import hashlib
import io
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import fitz  # PyMuPDF

MANUSCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = MANUSCRIPT_DIR.parent
LATEX_DIR = MANUSCRIPT_DIR / "latex"
FIGURES_DIR = MANUSCRIPT_DIR / "figures"
BUILD_DIR = MANUSCRIPT_DIR / "build"
OUTPUT_DIR = MANUSCRIPT_DIR / "output"

FROZEN_CONFIRM_SHA256 = "c0adfc3d8fb9ff64458ccffca742c5656be3e39d3d22ef9d2a71014cd91517f7"
EXPECTED_ADDFILE_BYTES = 44927

SUPPORT_RECORDS = [
    "PREP_PROTOCOL.md",
    "results/protocol/FIXED.md",
    "results/protocol/DEVIATIONS.md",
    "results/protocol/confirmation/analysis.json",
    "results/protocol/confirmation/harness_pin.json",
    "results/prep/analysis.json",
    "results/prep/SUMMARY.md",
    "code/jumplib.py",
    "code/prep_units.py",
    "code/protocol_b.py",
    "code/test_b.py",
    "manuscript_bmc/figures/provenance.tsv",
    "manuscript_bmc/figures/make_figures.py",
    "manuscript_bmc/build_additional_file.py",
    "manuscript_bmc/ADDITIONAL_FILE_1.md",
    "manuscript_bmc/PUBLIC_VIGNETTE.md",
    "manuscript_bmc/public_vignette.py",
    "manuscript_bmc/public_vignette_expected.json",
    "manuscript_bmc/vignette-requirements.txt",
    *(f"results/prep/{name}.json" for name in ("e7", "e7b", "e10", "e10_full", "e13_check", "e14")),
    *(
        f"review/2026-12-02-round3/{name}"
        for name in (
            "common_outcomes.json",
            "common_outcomes.py",
            "library_concordance.json",
            "library_concordance.py",
        )
    ),
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run_cmd(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc


def verify_frozen_inputs() -> None:
    confirm_path = REPO_ROOT / "results/protocol/confirmation/analysis.json"
    got = sha256_bytes(confirm_path.read_bytes())
    assert got == FROZEN_CONFIRM_SHA256, f"Frozen confirmation hash mismatch: {got}"

    for idx in range(1, 6):
        fig = FIGURES_DIR / f"Fig{idx}.pdf"
        if not fig.exists():
            raise FileNotFoundError(f"Missing vector figure: {fig}")

    add_md = MANUSCRIPT_DIR / "ADDITIONAL_FILE_1.md"
    before_bytes = add_md.read_bytes()
    assert len(before_bytes) == EXPECTED_ADDFILE_BYTES, (
        f"ADDITIONAL_FILE_1.md byte length {len(before_bytes)} != {EXPECTED_ADDFILE_BYTES}"
    )
    run_cmd([sys.executable, "-B", "manuscript_bmc/build_additional_file.py"], cwd=REPO_ROOT)
    after_bytes = add_md.read_bytes()
    assert after_bytes == before_bytes, "build_additional_file.py did not reproduce ADDITIONAL_FILE_1.md byte for byte"


def build_and_verify_support_zip(zip_path: Path) -> None:
    record_set = set(SUPPORT_RECORDS)
    for md_path in (MANUSCRIPT_DIR / "DRAFT_v1.md", MANUSCRIPT_DIR / "ADDITIONAL_FILE_1.md"):
        for link in re.findall(r"\]\(([^()]*)\)", md_path.read_text()):
            if link.startswith(("https://", "http://")):
                continue
            rel = str((md_path.parent / link).resolve().relative_to(REPO_ROOT))
            assert rel in record_set, f"Link {link!r} in {md_path.name} missing from SUPPORT_RECORDS"

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_rows = ["archive_path\tbytes\tsha256"]
    with zipfile.ZipFile(zip_path, "w") as zf:
        for rel in sorted(SUPPORT_RECORDS):
            data = (REPO_ROOT / rel).read_bytes()
            zf.writestr(zipfile.ZipInfo(rel, (2026, 12, 2, 0, 0, 0)), data, compress_type=zipfile.ZIP_DEFLATED)
            manifest_rows.append(f"{rel}\t{len(data)}\t{sha256_bytes(data)}")
        zf.writestr(
            zipfile.ZipInfo("CONTENTS.tsv", (2026, 12, 2, 0, 0, 0)),
            ("\n".join(manifest_rows) + "\n").encode(),
            compress_type=zipfile.ZIP_DEFLATED,
        )

    with zipfile.ZipFile(zip_path) as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupt member in {zip_path}: {bad}"
        names = zf.namelist()
        rows = list(csv.DictReader(io.StringIO(zf.read("CONTENTS.tsv").decode()), delimiter="\t"))
        assert len(names) == len(rows) + 1 == len(set(names))
        assert set(names) == {"CONTENTS.tsv", *(r["archive_path"] for r in rows)}
        for row in rows:
            ap = row["archive_path"]
            data = zf.read(ap)
            assert data == (REPO_ROOT / ap).read_bytes()
            assert int(row["bytes"]) == len(data)
            assert row["sha256"] == sha256_bytes(data)


def check_latex_log(log_path: Path) -> None:
    text = log_path.read_text(errors="replace")
    for pat in (
        r"^! ",
        r"LaTeX Warning: Reference .* undefined",
        r"LaTeX Warning: There were undefined citations",
        r"Citation .* undefined",
        r"^Overfull \\hbox.*$",
    ):
        matches = re.findall(pat, text, flags=re.M)
        assert not matches, f"LaTeX log {log_path.name} matched {pat!r}: {matches[:5]}"


def compile_latex() -> None:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    run_cmd([sys.executable, str(FIGURES_DIR / "make_schematic_overview.py")], cwd=FIGURES_DIR)
    run_cmd([sys.executable, str(LATEX_DIR / "gen_additional_file_tex.py")], cwd=LATEX_DIR)
    for stem in ("main", "additional_file_1"):
        run_cmd(
            ["latexmk", "-pdf", "-interaction=nonstopmode", f"-outdir={BUILD_DIR}", f"{stem}.tex"],
            cwd=LATEX_DIR,
        )
        check_latex_log(BUILD_DIR / f"{stem}.log")


def embed_zip_and_package(zip_path: Path) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    main_out = OUTPUT_DIR / "scRL3-manuscript.pdf"
    add_out = OUTPUT_DIR / "scRL3-additional-file-1.pdf"
    shutil.copy2(BUILD_DIR / "main.pdf", main_out)
    for fig_asset in ("Fig1_schematic_overview.svg", "Fig1_schematic_overview.html"):
        shutil.copy2(FIGURES_DIR / fig_asset, OUTPUT_DIR / fig_asset)

    zip_bytes = zip_path.read_bytes()
    doc = fitz.open(BUILD_DIR / "additional_file_1.pdf")
    assert doc.page_count > 0
    assert doc.get_toc(), "Additional file 1 PDF is missing outline bookmarks"
    doc.embfile_add(
        zip_path.name,
        zip_bytes,
        filename=zip_path.name,
        ufilename=zip_path.name,
        desc="Supporting protocol records, analysis JSONs, provenance table, vignette and SHA-256 index",
    )
    doc.save(add_out, garbage=3, deflate=True)
    doc.close()

    with fitz.open(main_out) as dm:
        assert dm.page_count > 0
        assert dm.get_toc(), "Main manuscript PDF is missing outline bookmarks"
        assert "pdfTeX" in (dm.metadata.get("producer") or "")
    with fitz.open(add_out) as da:
        assert da.page_count > 0
        assert da.get_toc(), "Saved Additional file 1 PDF lost outline bookmarks"
        assert da.embfile_count() == 1
        assert da.embfile_get(0) == zip_bytes, "Embedded ZIP payload mismatch"
        assert "pdfTeX" in (da.metadata.get("producer") or "")


def write_manifest() -> None:
    deliverables = [
        "scRL3-manuscript.pdf",
        "scRL3-additional-file-1.pdf",
        "scRL3-supporting-records.zip",
        "Fig1_schematic_overview.svg",
        "Fig1_schematic_overview.html",
    ]
    lines = [f"{sha256_bytes((OUTPUT_DIR / name).read_bytes())}  {name}" for name in deliverables]
    (OUTPUT_DIR / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")


def main() -> None:
    verify_frozen_inputs()
    zip_path = OUTPUT_DIR / "scRL3-supporting-records.zip"
    build_and_verify_support_zip(zip_path)
    compile_latex()
    embed_zip_and_package(zip_path)
    write_manifest()
    print("Built scRL3 LaTeX deliverables successfully:")
    print((OUTPUT_DIR / "MANIFEST.sha256").read_text().strip())


if __name__ == "__main__":
    main()
