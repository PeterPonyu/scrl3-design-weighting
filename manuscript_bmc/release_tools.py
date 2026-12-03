#!/usr/bin/env python3
"""Stage and sync lean GitHub/Zenodo code releases and Figshare source-data deposits for scRL3.

Never publishes Zenodo or Figshare records; creates private drafts with reserved DOIs and private links.
Tokens are read from ~/.zenodo_token and ~/.figshare_token and are never printed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import openpyxl
import requests

MANUSCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = MANUSCRIPT_DIR.parent
RELEASE_DIR = MANUSCRIPT_DIR / "release"
GH_DIR = RELEASE_DIR / "github_repo"
ZENODO_DIR = RELEASE_DIR / "zenodo"
FIGSHARE_DIR = RELEASE_DIR / "figshare"
ZENODO_STATE = RELEASE_DIR / "zenodo_draft_state.json"
FIGSHARE_STATE = RELEASE_DIR / "figshare_state.json"

GITHUB_REPO = "PeterPonyu/scrl3-design-weighting"
GITHUB_URL = f"https://github.com/{GITHUB_REPO}"
ZENODO_API = "https://zenodo.org/api"
FIGSHARE_API = "https://api.figshare.com/v2"

MIT_LICENSE = """MIT License

Copyright (c) 2026 Zeyu Fu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_saved_dois() -> dict[str, str]:
    info: dict[str, str] = {"github": GITHUB_URL, "zenodo_doi": "", "figshare_doi": "", "figshare_link": ""}
    if ZENODO_STATE.exists():
        info["zenodo_doi"] = json.loads(ZENODO_STATE.read_text()).get("doi", "")
    if FIGSHARE_STATE.exists():
        fs = json.loads(FIGSHARE_STATE.read_text())
        info["figshare_doi"] = fs.get("reserved_doi") or fs.get("doi", "")
        info["figshare_link"] = fs.get("private_link", "")
    return info


def copy_clean_tree(src: Path, dst: Path, exclude_exts: tuple[str, ...] = (".pyc", ".pyo", ".png"), max_bytes: int = 500_000) -> None:
    for root, dirs, files in os.walk(src):
        dirs[:] = sorted(
            d for d in dirs
            if d not in ("__pycache__", ".pytest_cache", ".omc", ".omx", ".git", "generated", "build", "output", "release")
        )
        rel_root = Path(root).relative_to(src)
        for fn in sorted(files):
            if fn.endswith(exclude_exts) or fn.startswith(".DS_Store"):
                continue
            p = Path(root) / fn
            if p.stat().st_size > max_bytes:
                continue
            out = dst / rel_root / fn
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, out)


def build_excel_from_additional_file(xlsx_path: Path) -> None:
    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    ws0 = wb.create_sheet("README")
    ws0.append(["Item", "Description"])
    ws0.append(["Study", "Recovering graph-based cell-fate predictions after random thinning of terminal populations"])
    ws0.append(["Author", "Zeyu Fu (ORCID: 0009-0001-8329-0108), Army Medical University"])
    ws0.append(["Contents", "Concise verification summary (A1-A9), full multi-page per-fate TSVs, figure provenance (882 rows), and skill-loss design grid."])
    ws0.append(["Companion archive", "scRL3-supporting-records.zip holds the verified protocol, analysis, archived TSV, provenance, and vignette files + CONTENTS.tsv."])

    lines = (MANUSCRIPT_DIR / "ADDITIONAL_FILE_1.md").read_text().splitlines()
    sec = "Intro"
    tbl_num = 0
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if line.startswith("### "):
            sec = line[4:].strip()
            tbl_num = 0
            i += 1
            continue
        if line.strip().startswith("|") and i + 1 < len(lines) and "---" in lines[i + 1]:
            tbl_num += 1
            m = re.match(r"(A\d+)\.", sec)
            base = f"Table_{m.group(1)}" if m else f"Sec_{len(wb.sheetnames)}"
            sheet_name = f"{base}_{tbl_num}" if tbl_num > 1 else base
            ws = wb.create_sheet(sheet_name[:31])
            ws.append([c.strip() for c in line.strip().strip("|").split("|")])
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                ws.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            continue
        i += 1

    for sname, p in [
        ("Archived_Per_Fate_Confirm", MANUSCRIPT_DIR / "archived_tables" / "per_fate_confirmation.tsv"),
        ("Archived_Diagnostic_39Fates", MANUSCRIPT_DIR / "archived_tables" / "diagnostic_39fates.tsv"),
        ("Archived_Calibration_ByFate", MANUSCRIPT_DIR / "archived_tables" / "calibration_by_fate.tsv"),
        ("Figure_Provenance", MANUSCRIPT_DIR / "figures" / "provenance.tsv"),
        ("Skill_Loss_Design", REPO_ROOT / "review" / "2026-12-02-round3" / "skill_loss_design.tsv"),
    ]:
        if p.exists():
            ws = wb.create_sheet(sname[:31])
            with p.open("r", encoding="utf-8", errors="replace") as fh:
                for row in csv.reader(fh, delimiter="\t"):
                    ws.append(row)

    xlsx_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(xlsx_path)


def stage() -> None:
    dois = load_saved_dois()
    if GH_DIR.exists():
        git_backup = RELEASE_DIR / "_tmp_git_backup"
        if (GH_DIR / ".git").exists():
            if git_backup.exists():
                shutil.rmtree(git_backup)
            shutil.move(str(GH_DIR / ".git"), str(git_backup))
        shutil.rmtree(GH_DIR)
        GH_DIR.mkdir(parents=True, exist_ok=True)
        if git_backup.exists():
            shutil.move(str(git_backup), str(GH_DIR / ".git"))
    else:
        GH_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Lean analysis code
    copy_clean_tree(REPO_ROOT / "code", GH_DIR / "code")

    # 2. Protocols & review scripts (no GB-scale results/*.npz!)
    for rel in (
        "PREP_PROTOCOL.md",
        "results/protocol/FIXED.md",
        "results/protocol/DEVIATIONS.md",
        "review/2026-12-02-round3/common_outcomes.py",
        "review/2026-12-02-round3/library_concordance.py",
        "review/2026-12-02-round3/plan_skill_loss.py",
    ):
        src = REPO_ROOT / rel
        if src.exists():
            dst = GH_DIR / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    # 3. Manuscript BMC scripts, vignette, archived TSVs, LaTeX, and vector figures (exclude PNGs)
    mb_dst = GH_DIR / "manuscript_bmc"
    mb_dst.mkdir(parents=True, exist_ok=True)
    for fn in (
        "DRAFT_v1.md",
        "ADDITIONAL_FILE_1.md",
        "NUMBER_SOURCES.md",
        "PUBLIC_VIGNETTE.md",
        "public_vignette.py",
        "public_vignette_expected.json",
        "vignette-requirements.txt",
        "build_additional_file.py",
        "build_latex.py",
        "verify_numbers.py",
        "CURRENT.md",
        "release_tools.py",
    ):
        p = MANUSCRIPT_DIR / fn
        if p.exists():
            shutil.copy2(p, mb_dst / fn)

    copy_clean_tree(MANUSCRIPT_DIR / "archived_tables", mb_dst / "archived_tables")
    copy_clean_tree(MANUSCRIPT_DIR / "figures", mb_dst / "figures", exclude_exts=(".pyc", ".png"))
    copy_clean_tree(MANUSCRIPT_DIR / "latex", mb_dst / "latex", exclude_exts=(".pyc", ".png"))

    src_zip = MANUSCRIPT_DIR / "output" / "scRL3-supporting-records.zip"
    assert src_zip.exists(), f"Missing {src_zip}; run build_latex.py first"
    with zipfile.ZipFile(src_zip) as zf:
        n_src_files = sum(1 for n in zf.namelist() if n != "CONTENTS.tsv")

    z_doi = dois["zenodo_doi"] or "(reserved on deposit)"
    f_doi = dois["figshare_doi"] or "(reserved on deposit)"

    readme_text = f"""# scRL3 Design-Weighted Graph Absorption

Reproducible code, frozen protocols, public-input vignette, independent numerical verification, vector figures, and LaTeX manuscript sources for:

> **Recovering graph-based cell-fate predictions after random thinning of terminal populations**  
> Zeyu Fu (ORCID: 0009-0001-8329-0108), Army Medical University

## Overview

Under controlled 20% random thinning of terminal populations across longitudinal single-cell cohorts, inverse-probability weighting (`1/f`) inside principal components, weight-cut kNN neighbour lists, and the transition walk recovers nearly all of the unthinned graph absorption shift (`e_S = 0.018`, 95% UL `0.043` locked; `0.041`, UL `0.090` exact) while keeping added variance modest (`q` UL `0.210–0.225`) and extending cleanly to CellRank 2 kernels. Clonal noninferiority remains unresolved (`K` UL `0.069` locked, `0.051` exact vs `0.02` margin), and we quantify the specimen sample sizes needed to test clonal noninferiority under physical sorting.

## Archives & DOIs

Raw single-cell datasets (`*.h5ad`) and full per-draw result matrices (`results/`, ~2.9 GB) are excluded from the Git repository and linked externally:

- **GitHub (code, vignette & LaTeX sources):** {GITHUB_URL}
- **Zenodo (archived code, protocols & vector figure bundle):** https://doi.org/{z_doi}
- **Figshare (source data archive `scRL3-supporting-records.zip` & workbook `Supplementary_Source_Data.xlsx`):** https://doi.org/{f_doi}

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
"""

    data_record = f"""# Public Data Record — scRL3 Design-Weighted Graph Absorption

All seven public single-cell lineage-tracing cohorts analysed in this study are obtained from public repositories:

| Cohort | System | Public Source |
|---|---|---|
| In vivo (LARRY) | Mouse haematopoiesis, transplant | GEO GSM4185643 |
| Cytokine (LARRY) | Mouse haematopoiesis, culture | GEO GSM4185644 |
| CellTag-multi LSK | Mouse haematopoiesis, culture | scLTdb (doi:10.5281/zenodo.12176634) |
| CellTag-multi iEP | Mouse fibroblast-to-iEP reprogramming | scLTdb (doi:10.5281/zenodo.12176634) |
| CREST | Mouse ventral midbrain | scLTdb (doi:10.5281/zenodo.12176634) |
| Cord blood | Human cord-blood CD34+ cells | GEO GSE276896; Figshare 27908142 |
| Transplant (non-longitudinal) | Mouse haematopoiesis, LT-HSC transplant | scLTdb (doi:10.5281/zenodo.12176634) |

Derived numerical result records, archived per-fate TSVs ({n_src_files} files plus `CONTENTS.tsv` in `scRL3-supporting-records.zip`), mark-level figure provenance, and `Supplementary_Source_Data.xlsx` are deposited on Figshare (`doi:{f_doi}`).
"""

    (GH_DIR / "README.md").write_text(readme_text)
    (GH_DIR / "DATA_RECORD.md").write_text(data_record)
    (GH_DIR / "LICENSE").write_text(MIT_LICENSE)
    (GH_DIR / ".gitignore").write_text("__pycache__/\n*.pyc\nresults/prep/\nresults/test_b/\nresults/protocol/confirmation/*.npz\nmanuscript_bmc/build/\nmanuscript_bmc/latex/generated/\nmanuscript_bmc/output/\nmanuscript_bmc/release/\n")

    all_gh_files = [p for p in GH_DIR.rglob("*") if p.is_file() and ".git" not in p.parts]
    total_bytes = sum(p.stat().st_size for p in all_gh_files)
    max_file = max(all_gh_files, key=lambda p: p.stat().st_size)
    assert total_bytes < 10_000_000, f"GitHub repo too large: {total_bytes} bytes"
    assert max_file.stat().st_size < 550_000, f"Single file too large for code repo: {max_file}"

    # 4. Stage Zenodo code deposit
    if ZENODO_DIR.exists():
        shutil.rmtree(ZENODO_DIR)
    ZENODO_DIR.mkdir(parents=True, exist_ok=True)
    code_zip = ZENODO_DIR / "scrl3_design_code.zip"
    with zipfile.ZipFile(code_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(all_gh_files):
            rel = p.relative_to(GH_DIR).as_posix()
            zf.writestr(zipfile.ZipInfo(rel, (2026, 12, 3, 0, 0, 0)), p.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    (ZENODO_DIR / "README.md").write_text(readme_text)
    (ZENODO_DIR / "DATA_RECORD.md").write_text(data_record)
    z_sums = [f"{sha256_file(ZENODO_DIR / fn)}  {fn}" for fn in ("scrl3_design_code.zip", "README.md", "DATA_RECORD.md")]
    (ZENODO_DIR / "SHA256SUMS").write_text("\n".join(z_sums) + "\n")

    # 5. Stage Figshare source-data deposit
    if FIGSHARE_DIR.exists():
        shutil.rmtree(FIGSHARE_DIR)
    FIGSHARE_DIR.mkdir(parents=True, exist_ok=True)
    src_zip = MANUSCRIPT_DIR / "output" / "scRL3-supporting-records.zip"
    assert src_zip.exists(), f"Missing {src_zip}; run build_latex.py first"
    shutil.copy2(src_zip, FIGSHARE_DIR / "scRL3-supporting-records.zip")
    build_excel_from_additional_file(FIGSHARE_DIR / "Supplementary_Source_Data.xlsx")
    fig_readme = f"""# Source Data and Supporting Records — scRL3 Design-Weighted Graph Absorption

Source data package for:
**Recovering graph-based cell-fate predictions after random thinning of terminal populations**  
Author: Zeyu Fu (ORCID: 0009-0001-8329-0108), Army Medical University

## Files

- `scRL3-supporting-records.zip` — Verified {n_src_files}-file archive of frozen confirmation records, exploratory JSONs, archived multi-page per-fate TSVs, deviations, figure provenance (`882` rows), sample-size planning grid, and public-input vignette with `CONTENTS.tsv`.
- `Supplementary_Source_Data.xlsx` — Multi-sheet spreadsheet containing Additional file 1 tables `A1–A9`, archived per-fate confirmation, diagnostic and calibration TSVs, mark-level figure provenance, and the skill-loss sample-size grid.
- `MANIFEST.tsv` — Byte sizes, MD5, and SHA-256 checksums for this deposit.

Code, vignette, standalone vector SVGs (`Fig*.svg`, `scRL3-figures.html`), and LaTeX manuscript sources are hosted separately on GitHub ({GITHUB_URL}) and Zenodo (doi:{z_doi}).
"""
    (FIGSHARE_DIR / "README.md").write_text(fig_readme)
    m_rows = ["filename\tbytes\tmd5\tsha256"]
    for fn in ("scRL3-supporting-records.zip", "Supplementary_Source_Data.xlsx", "README.md"):
        fp = FIGSHARE_DIR / fn
        m_rows.append(f"{fn}\t{fp.stat().st_size}\t{md5_file(fp)}\t{sha256_file(fp)}")
    (FIGSHARE_DIR / "MANIFEST.tsv").write_text("\n".join(m_rows) + "\n")

    print(
        f"Staged scRL3 release:\n"
        f"  github_repo: {len(all_gh_files)} files, {total_bytes/1e6:.2f} MB (max {max_file.name}: {max_file.stat().st_size/1e3:.1f} KB)\n"
        f"  zenodo zip : {code_zip.stat().st_size/1e6:.2f} MB\n"
        f"  figshare   : scRL3-supporting-records.zip ({(FIGSHARE_DIR/'scRL3-supporting-records.zip').stat().st_size/1e3:.1f} KB), "
        f"Supplementary_Source_Data.xlsx ({(FIGSHARE_DIR/'Supplementary_Source_Data.xlsx').stat().st_size/1e3:.1f} KB)"
    )


def _req(method: str, url: str, headers: dict[str, str] | None = None, **kw) -> requests.Response:
    kw.setdefault("timeout", 120)
    for attempt in range(5):
        try:
            r = requests.request(method, url, headers=headers, **kw)
            if r.status_code >= 500:
                raise IOError(f"HTTP {r.status_code}")
            if not r.ok:
                raise RuntimeError(f"{method} {url}: {r.status_code} {r.text[:300]}")
            return r
        except (requests.RequestException, IOError):
            if attempt == 4:
                raise
            time.sleep(3 * (attempt + 1))
    raise RuntimeError("unreachable")


def sync_zenodo_draft() -> str:
    tok = Path("~/.zenodo_token").expanduser().read_text().strip()
    headers = {"Authorization": f"Bearer {tok}", "User-Agent": "scRL-release/1.0 (mailto:fuzeyu09@gmail.com)"}
    state = json.loads(ZENODO_STATE.read_text()) if ZENODO_STATE.exists() else {}

    meta = {
        "metadata": {
            "upload_type": "software",
            "title": "Code, frozen protocols, and public vignette for: Recovering graph-based cell-fate predictions after random thinning of terminal populations",
            "creators": [{"name": "Fu, Zeyu", "affiliation": "Army Medical University", "orcid": "0009-0001-8329-0108"}],
            "description": (
                "<p>Implementation of design-weighted graph absorption, CellRank 2 and target-measure diffusion "
                "comparisons, frozen confirmation and exploratory protocols, public-input vignette, independent "
                "numerical verification scripts, standalone vector figures (SVG and self-contained HTML), and LaTeX "
                "manuscript sources. Derived numerical source tables, archived multi-page per-fate TSVs, and "
                "multi-sheet source workbooks are deposited separately on Figshare.</p>"
            ),
            "access_right": "open",
            "license": "mit",
            "version": "1.0.0",
            "keywords": [
                "single-cell RNA sequencing",
                "graph absorption",
                "cell fate",
                "inverse-probability weighting",
                "cell sorting",
                "lineage tracing",
            ],
            "related_identifiers": [
                {"identifier": GITHUB_URL, "relation": "isSupplementTo", "resource_type": "software"},
            ],
            "prereserve_doi": True,
        }
    }

    if "id" not in state:
        d = _req("POST", f"{ZENODO_API}/deposit/depositions", headers=headers, json=meta).json()
        state = {
            "id": d["id"],
            "bucket": d["links"]["bucket"],
            "html": d["links"]["html"],
            "doi": d["metadata"]["prereserve_doi"]["doi"],
            "published": False,
            "uploaded": {},
        }
        ZENODO_STATE.write_text(json.dumps(state, indent=2) + "\n")
        print(f"Created Zenodo draft {state['id']} (reserved DOI: {state['doi']})")
    else:
        cur = _req("GET", f"{ZENODO_API}/deposit/depositions/{state['id']}", headers=headers).json()
        assert not cur.get("submitted"), f"Zenodo record {state['id']} is already published!"
        if FIGSHARE_STATE.exists():
            fdoi = json.loads(FIGSHARE_STATE.read_text()).get("reserved_doi")
            if fdoi:
                meta["metadata"]["related_identifiers"].append(
                    {"identifier": fdoi, "relation": "isDocumentedBy", "resource_type": "dataset"}
                )
        _req("PUT", f"{ZENODO_API}/deposit/depositions/{state['id']}", headers=headers, json=meta)

    for fn in ("scrl3_design_code.zip", "README.md", "DATA_RECORD.md", "SHA256SUMS"):
        p = ZENODO_DIR / fn
        m = md5_file(p)
        if state["uploaded"].get(fn) == m:
            continue
        payload = p.read_bytes()
        resp = _req("PUT", f"{state['bucket']}/{fn}", headers=headers, data=payload, timeout=600).json()
        got = resp.get("checksum", "").replace("md5:", "")
        assert got == m, f"Zenodo MD5 mismatch for {fn}: {got} vs {m}"
        state["uploaded"][fn] = m
        ZENODO_STATE.write_text(json.dumps(state, indent=2) + "\n")
        print(f"  Zenodo uploaded {fn} ({p.stat().st_size} bytes, md5 ok)")

    return state["doi"]


def sync_figshare_private() -> tuple[str, str]:
    tok = Path("~/.figshare_token").expanduser().read_text().strip()
    headers = {"Authorization": f"token {tok}"}
    state = json.loads(FIGSHARE_STATE.read_text()) if FIGSHARE_STATE.exists() else {}

    src_zip = MANUSCRIPT_DIR / "output" / "scRL3-supporting-records.zip"
    with zipfile.ZipFile(src_zip) as zf:
        n_src_files = sum(1 for n in zf.namelist() if n != "CONTENTS.tsv")

    title = "Source data and supporting records for: Recovering graph-based cell-fate predictions after random thinning of terminal populations"
    desc = (
        f"<p>Verified supporting records package ({n_src_files} files plus CONTENTS.tsv SHA-256 manifest in "
        "<code>scRL3-supporting-records.zip</code>) and <code>Supplementary_Source_Data.xlsx</code> "
        "(Additional file 1 verification tables A1–A9, archived multi-page per-fate confirmation/diagnostic/"
        "calibration TSVs, 882-row figure provenance, and prospective specimen sample-size grid) "
        "for design-weighted graph absorption under terminal population thinning.</p>"
        f"<p>Analysis code, protocols, public vignette, standalone vector figures, and LaTeX manuscript sources "
        f'are hosted at <a href="{GITHUB_URL}">{GITHUB_URL}</a>.</p>'
    )

    if "id" not in state:
        r = _req(
            "POST",
            f"{FIGSHARE_API}/account/articles",
            headers=headers,
            json={"title": title, "description": desc, "defined_type": "dataset"},
        ).json()
        aid = int(r["location"].rstrip("/").split("/")[-1])
        doi_resp = _req("POST", f"{FIGSHARE_API}/account/articles/{aid}/reserve_doi", headers=headers, json={}).json()
        state = {
            "id": aid,
            "title": title,
            "reserved_doi": doi_resp["doi"],
            "published": False,
            "files": {},
        }
        FIGSHARE_STATE.write_text(json.dumps(state, indent=2) + "\n")
        print(f"Created Figshare private item {aid} (reserved DOI: {state['reserved_doi']})")
    else:
        art_chk = _req("GET", f"{FIGSHARE_API}/account/articles/{state['id']}", headers=headers).json()
        assert not art_chk.get("is_public") and art_chk.get("status") != "public", "Figshare item is already public!"
        _req(
            "PUT",
            f"{FIGSHARE_API}/account/articles/{state['id']}",
            headers=headers,
            json={"title": title, "description": desc},
        )
        state["title"] = title
        FIGSHARE_STATE.write_text(json.dumps(state, indent=2) + "\n")

    art = _req("GET", f"{FIGSHARE_API}/account/articles/{state['id']}", headers=headers).json()
    assert not art.get("is_public") and art.get("status") != "public", "Figshare item is already public!"
    remote = {f["name"]: f for f in art.get("files", [])}

    for fn in ("scRL3-supporting-records.zip", "Supplementary_Source_Data.xlsx", "README.md", "MANIFEST.tsv"):
        p = FIGSHARE_DIR / fn
        m = md5_file(p)
        sz = p.stat().st_size
        if fn in remote and remote[fn].get("computed_md5") == m:
            continue
        if fn in remote:
            _req("DELETE", f"{FIGSHARE_API}/account/articles/{state['id']}/files/{remote[fn]['id']}", headers=headers)
        loc = _req(
            "POST",
            f"{FIGSHARE_API}/account/articles/{state['id']}/files",
            headers=headers,
            json={"name": fn, "md5": m, "size": sz},
        ).json()["location"]
        info = _req("GET", loc, headers=headers).json()
        parts = _req("GET", info["upload_url"]).json()["parts"]
        with p.open("rb") as fh:
            for part in parts:
                fh.seek(part["startOffset"])
                chunk = fh.read(part["endOffset"] - part["startOffset"] + 1)
                _req("PUT", f"{info['upload_url']}/{part['partNo']}", data=chunk, timeout=600)
        _req("POST", f"{FIGSHARE_API}/account/articles/{state['id']}/files/{info['id']}", headers=headers)
        got = {}
        for _ in range(30):
            got = _req("GET", f"{FIGSHARE_API}/account/articles/{state['id']}/files/{info['id']}", headers=headers).json()
            if got.get("status") == "available":
                break
            time.sleep(2)
        assert got.get("computed_md5") == m, f"Figshare MD5 mismatch for {fn}"
        state["files"][fn] = {"id": info["id"], "size": sz, "md5": m, "md5_ok": True}
        FIGSHARE_STATE.write_text(json.dumps(state, indent=2) + "\n")
        print(f"  Figshare uploaded {fn} ({sz} bytes, md5 ok)")

    links = [l for l in _req("GET", f"{FIGSHARE_API}/account/articles/{state['id']}/private_links", headers=headers).json() if l.get("is_active")]
    if not links:
        requests.post(f"{FIGSHARE_API}/account/articles/{state['id']}/private_links", headers=headers, json={}, timeout=60)
        links = [l for l in _req("GET", f"{FIGSHARE_API}/account/articles/{state['id']}/private_links", headers=headers).json() if l.get("is_active")]
    if links:
        state["private_link"] = links[0]["html_location"]
        state["private_link_expires"] = links[0].get("expires_date")
        FIGSHARE_STATE.write_text(json.dumps(state, indent=2) + "\n")

    return state["reserved_doi"], state.get("private_link", "")


def push_github(commit_msg: str) -> None:
    repo_desc = "Reproducible code, frozen protocols, public vignette, vector figures, verification scripts, and LaTeX sources for scRL3 design-weighted graph absorption"
    chk = subprocess.run(["gh", "repo", "view", GITHUB_REPO], text=True, capture_output=True)
    if chk.returncode != 0:
        subprocess.run(
            ["gh", "repo", "create", GITHUB_REPO, "--public", "--description", repo_desc],
            check=True,
        )
        print(f"Created public GitHub repo {GITHUB_URL}")
    else:
        subprocess.run(["gh", "repo", "edit", GITHUB_REPO, "--description", repo_desc], check=True)

    if not (GH_DIR / ".git").exists():
        subprocess.run(["git", "init", "-b", "main"], cwd=GH_DIR, check=True)
        subprocess.run(["git", "remote", "add", "origin", f"{GITHUB_URL}.git"], cwd=GH_DIR, check=True)

    subprocess.run(["git", "add", "-A"], cwd=GH_DIR, check=True)
    diff = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=GH_DIR)
    if diff.returncode != 0:
        subprocess.run(["git", "commit", "-m", commit_msg], cwd=GH_DIR, check=True)
    subprocess.run(["git", "push", "-u", "origin", "main"], cwd=GH_DIR, check=True)
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=GH_DIR, text=True, capture_output=True, check=True).stdout.strip()
    print(f"Pushed {GITHUB_URL} @ {rev}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("stage", "draft-deposit", "push-github", "all"))
    ap.add_argument("--message", default="Update lean scRL3 design-weighting code, vector figures, verification scripts, and manuscript sources")
    args = ap.parse_args()

    if args.cmd in ("stage", "all"):
        stage()
    if args.cmd in ("draft-deposit", "all"):
        fdoi, flink = sync_figshare_private()
        zdoi = sync_zenodo_draft()
        print(f"scRL3 DOIs -> Zenodo draft: {zdoi} | Figshare private: {fdoi} ({flink})")
    if args.cmd in ("push-github", "all"):
        push_github(args.message)


if __name__ == "__main__":
    main()
