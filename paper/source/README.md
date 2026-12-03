# Paper sources

These are the LaTeX sources of the research paper ([`../XAI_IDS_Research_Paper.pdf`](../XAI_IDS_Research_Paper.pdf)) and its supplementary material ([`../Supplementary_Material.pdf`](../Supplementary_Material.pdf)), together with the script that checks the paper's numbers against the stored results.

| File | Content |
|---|---|
| `preamble.tex` | Document class, packages and layout |
| `main_body.tex` | Title, abstract and Sections 1–8 |
| `bibliography.tex` | References |
| `fig_workflow.tex`, `fig_p1.tex`, `fig_outcomes.tex` | Figures 1–3 (TikZ/pgfplots) |
| `tab_design.tex` | Table 2, the experimental design |
| `supplement_header.tex`, `supplement_body.tex`, `supplement_s6.tex`, `supplement_s7.tex`, `supplement_s8.tex` | Supplementary Material S1–S8 |
| `build_paper.sh` | Builds both PDFs with pdfLaTeX |
| `verify_claims.py` | Read-only check of the paper's numbers against `results/` and `docs/` (78 checks) |
| `checks/carried_over_tables.tex` | Reference copies of eight tables, used by check C4 |

```bash
sh paper/source/build_paper.sh            # writes paper/source/build/ (not tracked by Git)
python paper/source/verify_claims.py      # exits 0 when all checks pass
```

**Published PDFs:** the files in `paper/` are the verified originals. A rebuild produces the same text. The PDF bytes can differ, for example in timestamps embedded by pdfLaTeX.

**File locations named in the paper:** Section 8 lists files under their names in the authors' development repository. In this repository:
- the paper sources are in this folder;
- the claim checker is `paper/source/verify_claims.py`;
- `experiments/`, `src/`, `tests/`, `results/` and `docs/` are where Section 8 says.
