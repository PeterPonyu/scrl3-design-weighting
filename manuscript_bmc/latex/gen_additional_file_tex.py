#!/usr/bin/env python3
"""Generate LaTeX body for scRL3 Additional file 1 directly from ADDITIONAL_FILE_1.md."""

from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
MANUSCRIPT_DIR = HERE.parent
SRC_MD = MANUSCRIPT_DIR / "ADDITIONAL_FILE_1.md"
OUT_TEX = HERE / "generated" / "addfile_body.tex"

MATH_REPLACEMENTS = [
    ("q\u0302", r"$\hat{q}$"),
    ("T′_ij ∝ T_ij m_j", r"$T'_{ij} \propto T_{ij} m_j$"),
    ("T′_ij ∝ A_ij m_j", r"$T'_{ij} \propto A_{ij} m_j$"),
    ("q_j = Σ_i K_ij", r"$q_j = \sum_i K_{ij}$"),
    ("K_ij q_j^(−1/2)", r"$K_{ij} q_j^{-1/2}$"),
    ("K_ij m_j^(1/2) q_j^(−1/2)", r"$K_{ij} m_j^{1/2} q_j^{-1/2}$"),
    ("2.1 × 10⁻⁷", r"$2.1 \times 10^{-7}$"),
    ("2.3 × 10⁻⁶", r"$2.3 \times 10^{-6}$"),
    ("1.3 × 10⁻²", r"$1.3 \times 10^{-2}$"),
    ("0.25|E|", r"$0.25|E|$"),
    ("0.5|E|", r"$0.5|E|$"),
    ("|E|(1 − p)/p", r"$|E|(1 - p)/p$"),
    ("t(0.95, k−1)", r"$t(0.95, k - 1)$"),
    ("√k", r"$\sqrt{k}$"),
    ("f₂", r"$f_2$"),
    ("e_S", r"$e_S$"),
    ("R_A", r"$R_A$"),
    ("R_B", r"$R_B$"),
    ("Spearman ρ", r"Spearman $\rho$"),
    ("Rule L vs twin", r"Rule L vs twin"),
]


def _escape_code(inner: str) -> str:
    if re.fullmatch(r"[0-9a-f]{40,64}", inner):
        return r"{\footnotesize\ttfamily\seqsplit{" + inner + "}}"
    if " " not in inner and len(inner) >= 24 and re.search(r"[/_.\-]", inner):
        return r"\nolinkurl{" + inner + "}"
    esc = (
        inner.replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
        .replace("$", r"\$")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("~", r"\textasciitilde{}")
        .replace("^", r"\textasciicircum{}")
        .replace("--", r"-{}-")
    )
    return r"\texttt{" + esc + "}"


def tex_escape(text: str, allow_math: bool = True) -> str:
    """Convert Markdown text with inline code, links, emphasis and symbols to safe LaTeX."""
    text = re.sub(r'"([^"\n]+)"', "\x01LQ\x01\\1\x01RQ\x01", text)
    parts = re.split(r"(`[^`]+`)", text)
    out = []
    for part in parts:
        if part.startswith("`") and part.endswith("`"):
            out.append(_escape_code(part[1:-1]))
            continue

        def repl_link(m):
            label, url = m.group(1), m.group(2)
            if url.startswith(("http://", "https://")):
                return r"\href{" + url + "}{" + tex_escape(label, allow_math=allow_math) + "}"
            rel = url[3:] if url.startswith("../") else url
            return tex_escape(label, allow_math=allow_math) + r" (\nolinkurl{" + rel + "})"

        part = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", repl_link, part)
        bold_segs = re.split(r"(\*\*[^*]+\*\*)", part)
        seg_out = []
        for seg in bold_segs:
            is_bold = seg.startswith("**") and seg.endswith("**")
            s = seg[2:-2] if is_bold else seg

            protected: list[str] = []

            def stash(val: str) -> str:
                idx = len(protected)
                protected.append(val)
                return f"\x00P{idx}\x00"

            s = re.sub(r"\\href\{[^}]*\}\{[^}]*\}", lambda m: stash(m.group(0)), s)
            s = re.sub(r"\\nolinkurl\{[^}]*\}", lambda m: stash(m.group(0)), s)
            s = re.sub(r"\\texttt\{[^}]*\}", lambda m: stash(m.group(0)), s)
            s = re.sub(r"\{\\footnotesize\\ttfamily\\seqsplit\{[^}]*\}\}", lambda m: stash(m.group(0)), s)
            s = re.sub(r"\{\\footnotesize\\ttfamily [^}]*\}", lambda m: stash(m.group(0)), s)

            for src, rep in MATH_REPLACEMENTS:
                if src in s:
                    s = s.replace(src, stash(rep))

            s = s.replace("\\", r"\textbackslash{}")
            s = s.replace("&", r"\&")
            s = s.replace("%", r"\%")
            s = s.replace("$", r"\$")
            s = s.replace("#", r"\#")
            s = s.replace("_", r"\_")
            s = s.replace("{", r"\{")
            s = s.replace("}", r"\}")
            s = s.replace("~", r"\textasciitilde{}")
            s = s.replace("^", r"\textasciicircum{}")
            s = s.replace("§", r"\S{}")
            s = s.replace("—", "---")
            s = s.replace("–", "--")
            s = s.replace("’", "'").replace("‘", "`")
            s = s.replace("“", "``").replace("”", "''")
            s = s.replace("·", r"$\cdot$")
            s = s.replace("×", r"$\times$")
            s = s.replace("≥", r"$\ge$")
            s = s.replace("≤", r"$\le$")
            s = s.replace("²", r"$^{2}$")
            s = s.replace("−∞", r"$-\infty$")
            s = s.replace("+∞", r"$+\infty$")
            s = s.replace("∞", r"$\infty$")
            s = s.replace("−", r"$-$")
            s = s.replace("∝", r"$\propto$")
            s = s.replace("ρ", r"$\rho$")
            s = s.replace("′", r"$'$")
            s = re.sub(r"\b([0-9a-f]{64})\b", lambda m: r"{\footnotesize\ttfamily\seqsplit{" + m.group(1) + "}}", s)
            if allow_math:
                s = re.sub(r"(?<![A-Za-z0-9\\-])-(\d)", r"$-\1$", s)
            s = s.replace("—", "---")
            s = s.replace("–", "--")

            for idx, val in enumerate(protected):
                s = s.replace(f"\x00P{idx}\x00", val)
            s = s.replace("\x01LQ\x01", "``").replace("\x01RQ\x01", "''")

            if is_bold:
                s = r"\textbf{" + s + "}"
            seg_out.append(s)
        out.append("".join(seg_out))
    return "".join(out).replace("\x01LQ\x01", "``").replace("\x01RQ\x01", "''")


def fmt_cell(val: str) -> str:
    val = val.strip()
    if val in ("—", "---", "--"):
        return "---"
    s = tex_escape(val, allow_math=False)
    s = re.sub(r"(^|[\s\[])(-)(\d)", r"\1$-$\3", s)
    s = re.sub(r"(^|[\s\[])(\+)(\d)", r"\1$+$\3", s)
    return s


def parse_table(lines, idx):
    rows = []
    while idx < len(lines) and lines[idx].strip().startswith("|"):
        cells = [c.strip() for c in lines[idx].strip().strip("|").split("|")]
        rows.append(cells)
        idx += 1
    assert len(rows) >= 2
    return rows[0], rows[1], rows[2:], idx


def emit_table(
    headers,
    aligns,
    body,
    use_longtable: bool = False,
    wide: bool = False,
    col_spec_override: str | None = None,
    tabcolsep: str | None = None,
) -> list[str]:
    ncols = len(headers)
    spec = col_spec_override or "".join("r" if a.strip().endswith(":") else "l" for a in aligns)
    out = []
    header_tex = " & ".join(r"\textbf{" + fmt_cell(h) + "}" for h in headers) + r" \\"

    if use_longtable:
        font = r"\scriptsize" if wide else r"\footnotesize"
        sep = tabcolsep or ("2.5pt" if wide else "4pt")
        out.append("{")
        out.append(font)
        out.append(rf"\setlength{{\tabcolsep}}{{{sep}}}")
        out.append(r"\begin{longtable}{" + spec + "}")
        out.append(r"\toprule")
        out.append(header_tex)
        out.append(r"\midrule")
        out.append(r"\endfirsthead")
        out.append(r"\toprule")
        out.append(header_tex)
        out.append(r"\midrule")
        out.append(r"\endhead")
        out.append(r"\midrule")
        out.append(r"\multicolumn{" + str(ncols) + r"}{r}{\emph{Continued on next page}} \\")
        out.append(r"\endfoot")
        out.append(r"\bottomrule")
        out.append(r"\endlastfoot")
        for r in body:
            out.append(" & ".join(fmt_cell(c) for c in r) + r" \\")
        out.append(r"\end{longtable}")
        out.append("}")
        out.append(r"\FloatBarrier")
    else:
        use_tabx = "X" in spec
        env = "tabularx" if use_tabx else "tabular"
        width_arg = r"{\textwidth}" if use_tabx else ""
        font = r"\scriptsize" if wide else r"\footnotesize"
        sep = tabcolsep or ("2.5pt" if (wide or ncols >= 7) else "4pt")
        out.append(r"\begin{table}[!htbp]")
        out.append(r"\centering")
        out.append(font)
        out.append(rf"\setlength{{\tabcolsep}}{{{sep}}}")
        out.append(rf"\begin{{{env}}}{width_arg}{{{spec}}}")
        out.append(r"\toprule")
        out.append(header_tex)
        out.append(r"\midrule")
        for r in body:
            out.append(" & ".join(fmt_cell(c) for c in r) + r" \\")
        out.append(r"\bottomrule")
        out.append(rf"\end{{{env}}}")
        out.append(r"\end{table}")
        out.append(r"\FloatBarrier")
    out.append("")
    return out


def table_layout(section_tag: str, tbl_idx: int, ncols: int, nrows: int):
    use_long = False
    wide = False
    tabcolsep = None
    override = None

    if section_tag == "A2":
        wide = True
        tabcolsep = "3pt"
        override = (
            r">{\raggedright\arraybackslash}p{1.85cm}"
            r"rrrrl"
            r">{\raggedright\arraybackslash}X"
            r">{\raggedright\arraybackslash}X"
            r">{\raggedright\arraybackslash}X"
        )
    elif section_tag == "A3":
        use_long = True
        wide = True
        tabcolsep = "2.5pt"
        override = (
            r">{\raggedright\arraybackslash}p{1.90cm}"
            r"lrrrr"
            r">{\raggedright\arraybackslash}p{4.45cm}"
            r">{\raggedright\arraybackslash}p{4.45cm}"
        )
    elif section_tag == "A5":
        use_long = True
        tabcolsep = "5pt"
        override = r"llrrrr"
    elif section_tag == "A6":
        if tbl_idx == 1:
            use_long = True
            tabcolsep = "5pt"
            override = r"llrrl"
        else:
            override = r"lrrrr"
    elif section_tag == "A7":
        wide = True
        tabcolsep = "2.5pt"
        if tbl_idx == 1:
            override = (
                r">{\raggedright\arraybackslash}p{1.40cm}"
                r">{\raggedright\arraybackslash}p{1.98cm}"
                r">{\raggedright\arraybackslash}p{1.98cm}"
                r"rrr"
                r">{\raggedleft\arraybackslash}X"
                r"r"
                r">{\raggedleft\arraybackslash}X"
            )
        else:
            override = (
                r">{\raggedright\arraybackslash}p{1.70cm}"
                r">{\raggedright\arraybackslash}p{1.95cm}"
                r">{\raggedleft\arraybackslash}p{2.25cm}"
                r">{\raggedleft\arraybackslash}p{1.80cm}"
                r">{\raggedleft\arraybackslash}X"
                r"rrr"
            )
    elif section_tag == "A8":
        if tbl_idx == 1:
            wide = True
            tabcolsep = "3pt"
            override = (
                r">{\raggedright\arraybackslash}p{2.65cm}"
                r">{\raggedleft\arraybackslash}p{1.15cm}"
                r">{\raggedleft\arraybackslash}p{2.00cm}"
                r">{\raggedleft\arraybackslash}p{1.30cm}"
                r">{\raggedleft\arraybackslash}X"
                r">{\raggedleft\arraybackslash}X"
                r">{\raggedleft\arraybackslash}X"
            )
        else:
            override = (
                r">{\raggedright\arraybackslash}p{2.90cm}"
                r">{\raggedleft\arraybackslash}p{2.10cm}"
                r">{\raggedleft\arraybackslash}p{2.30cm}"
                r">{\raggedleft\arraybackslash}p{2.10cm}"
                r">{\raggedleft\arraybackslash}X"
            )
    elif section_tag == "A9":
        override = r"lr"
    elif section_tag == "A10":
        if tbl_idx == 1:
            override = r"rrr"
        else:
            override = r">{\raggedright\arraybackslash}p{1.5cm}>{\raggedright\arraybackslash}X"
    elif section_tag == "A13":
        wide = True
        tabcolsep = "2.5pt"
        if tbl_idx == 1:
            override = (
                r">{\raggedright\arraybackslash}p{2.25cm}"
                r">{\raggedleft\arraybackslash}p{4.30cm}"
                r">{\raggedleft\arraybackslash}X"
                r">{\raggedleft\arraybackslash}X"
                r">{\raggedleft\arraybackslash}X"
                r">{\raggedleft\arraybackslash}X"
            )
        else:
            override = (
                r">{\raggedright\arraybackslash}p{3.20cm}"
                r">{\raggedleft\arraybackslash}X"
                r">{\raggedleft\arraybackslash}X"
                r">{\raggedleft\arraybackslash}X"
            )
    elif section_tag == "A14":
        wide = True
        tabcolsep = "2.5pt"
        override = (
            r">{\raggedright\arraybackslash}p{1.95cm}"
            + r">{\raggedleft\arraybackslash}X" * 9
            + r">{\raggedleft\arraybackslash}p{2.35cm}"
            + r">{\raggedleft\arraybackslash}p{1.05cm}"
        )
    elif section_tag == "A15":
        wide = True
        tabcolsep = "3pt"
        if tbl_idx == 1:
            override = (
                r">{\raggedright\arraybackslash}p{3.80cm}"
                r">{\raggedright\arraybackslash}p{1.35cm}"
                r">{\raggedleft\arraybackslash}p{0.60cm}"
                r">{\raggedleft\arraybackslash}X"
                r">{\raggedleft\arraybackslash}X"
                r">{\raggedleft\arraybackslash}X"
            )
        elif tbl_idx == 2:
            override = (
                r">{\raggedright\arraybackslash}p{4.50cm}"
                r">{\raggedleft\arraybackslash}p{1.40cm}"
                r">{\raggedleft\arraybackslash}p{2.00cm}"
                r">{\raggedleft\arraybackslash}X"
            )
        else:
            override = (
                r">{\raggedright\arraybackslash}p{2.80cm}"
                r">{\raggedleft\arraybackslash}X"
                r">{\raggedleft\arraybackslash}X"
            )
    return use_long, wide, tabcolsep, override


def close_lists(list_stack: list[int], out: list[str], target_indent: int | None = None):
    while list_stack and (target_indent is None or list_stack[-1] > target_indent):
        out.append(r"\end{itemize}")
        list_stack.pop()


def main():
    lines = SRC_MD.read_text().splitlines()
    out: list[str] = []
    list_stack: list[int] = []
    in_embedded_doc = False
    section_tag = ""
    tbl_counter = 0

    i = 0
    while i < len(lines):
        raw = lines[i].rstrip()
        stripped = raw.strip()

        if i == 0 and stripped == "# Additional file 1":
            i += 1
            continue
        if i <= 3 and stripped.startswith("## Design, deviations"):
            i += 1
            continue

        if raw.startswith("### "):
            close_lists(list_stack, out)
            title = raw[4:].strip()
            m = re.match(r"^(A\d+)\.", title)
            section_tag = m.group(1) if m else ""
            tbl_counter = 0
            in_embedded_doc = section_tag in ("A10", "A11")
            esc = tex_escape(title, allow_math=False)
            out.append(rf"\section*{{{esc}}}")
            out.append(rf"\addcontentsline{{toc}}{{section}}{{{esc}}}")
            out.append("")
            i += 1
            continue

        if raw.startswith("# ") and not raw.startswith("## "):
            close_lists(list_stack, out)
            title = raw[2:].strip()
            esc = tex_escape(title, allow_math=False)
            if in_embedded_doc:
                out.append(rf"\subsection*{{{esc}}}")
                out.append(rf"\addcontentsline{{toc}}{{subsection}}{{{esc}}}")
            else:
                out.append(rf"\section*{{{esc}}}")
                out.append(rf"\addcontentsline{{toc}}{{section}}{{{esc}}}")
            out.append("")
            i += 1
            continue

        if raw.startswith("## "):
            close_lists(list_stack, out)
            title = raw[3:].strip()
            esc = tex_escape(title, allow_math=False)
            if in_embedded_doc:
                out.append(rf"\subsubsection*{{{esc}}}")
            else:
                out.append(rf"\subsection*{{{esc}}}")
            out.append("")
            i += 1
            continue

        if stripped.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|") and "---" in lines[i + 1]:
            close_lists(list_stack, out)
            headers, aligns, body, i = parse_table(lines, i)
            tbl_counter += 1
            use_long, wide, sep, override = table_layout(section_tag, tbl_counter, len(headers), len(body))
            out.extend(emit_table(headers, aligns, body, use_longtable=use_long, wide=wide, col_spec_override=override, tabcolsep=sep))
            continue

        bullet_m = re.match(r"^( *)-\s+(.*)$", raw)
        if bullet_m:
            indent = len(bullet_m.group(1))
            if not list_stack or indent > list_stack[-1]:
                out.append(r"\begin{itemize}")
                list_stack.append(indent)
            elif indent < list_stack[-1]:
                close_lists(list_stack, out, target_indent=indent)
                if not list_stack or list_stack[-1] != indent:
                    out.append(r"\begin{itemize}")
                    list_stack.append(indent)

            item_lines = [bullet_m.group(2).strip()]
            i += 1
            while i < len(lines):
                nxt = lines[i].rstrip()
                nxts = nxt.strip()
                if not nxts or nxts.startswith(("#", "|")) or re.match(r"^ *-\s+", nxt):
                    break
                if len(nxt) - len(nxt.lstrip()) >= indent + 2:
                    item_lines.append(nxts)
                    i += 1
                else:
                    break
            out.append(r"\item " + tex_escape(" ".join(item_lines), allow_math=True))
            continue

        if not stripped:
            # Look ahead: if we are inside a list and the next non-blank line is an indented continuation or bullet, keep list open
            if list_stack:
                j = i + 1
                while j < len(lines) and not lines[j].strip():
                    j += 1
                if j < len(lines):
                    nxt = lines[j].rstrip()
                    if re.match(r"^ *-\s+", nxt):
                        out.append("")
                        i += 1
                        continue
                    if len(nxt) - len(nxt.lstrip()) >= list_stack[-1] + 2 and not nxt.strip().startswith(("#", "|")):
                        out.append("")
                        i += 1
                        continue
                close_lists(list_stack, out)
            out.append("")
            i += 1
            continue

        # Continuation paragraph inside a list item vs normal paragraph
        lead_spaces = len(raw) - len(raw.lstrip())
        if list_stack and lead_spaces >= list_stack[-1] + 2:
            para = [stripped]
            i += 1
            while i < len(lines):
                nxt = lines[i].rstrip()
                nxts = nxt.strip()
                if not nxts or nxts.startswith(("#", "|")) or re.match(r"^ *-\s+", nxt):
                    break
                if len(nxt) - len(nxt.lstrip()) >= list_stack[-1] + 2:
                    para.append(nxts)
                    i += 1
                else:
                    break
            out.append(tex_escape(" ".join(para), allow_math=True))
            out.append("")
            continue

        close_lists(list_stack, out)
        para = [stripped]
        i += 1
        while i < len(lines):
            nxt = lines[i].rstrip()
            nxts = nxt.strip()
            if not nxts or nxts.startswith(("#", "|")) or re.match(r"^ *-\s+", nxt):
                break
            para.append(nxts)
            i += 1
        out.append(tex_escape(" ".join(para), allow_math=True))
        out.append("")

    close_lists(list_stack, out)
    OUT_TEX.parent.mkdir(parents=True, exist_ok=True)
    OUT_TEX.write_text("\n".join(out) + "\n")
    print(f"Wrote {OUT_TEX} ({len(out)} lines)")


if __name__ == "__main__":
    main()
