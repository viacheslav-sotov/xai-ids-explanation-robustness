# Paper sources

These are the LaTeX sources of the research paper ([`../XAI_IDS_Research_Paper.pdf`](../XAI_IDS_Research_Paper.pdf)) and its supplementary material ([`../Supplementary_Material.pdf`](../Supplementary_Material.pdf)), together with the script that checks the paper's numbers against the stored results.

| File | Content |
|---|---|
| `XAI_IDS_Research_Paper.tex` | The complete paper: title, abstract, Sections I–VIII, the eight figures with their captions, and the 24 references |
| `figures/fig1.png` … `figures/fig8.png` | Figures 1–8 |
| `preamble.tex` | Document class, packages and layout of the supplementary material |
| `supplement_header.tex`, `supplement_body.tex`, `supplement_s6.tex`, `supplement_s7.tex`, `supplement_s8.tex` | Supplementary Material S1–S8 |
| `bibliography.tex` | The main paper's 24 references, repeated at the end of the supplementary material |
| `build_paper.sh` | Builds the paper (XeLaTeX) and the supplementary material (pdfLaTeX) |
| `verify_claims.py` | Read-only check of the paper's numbers, figures and citations against `results/` and `docs/` |

```bash
sh paper/source/build_paper.sh            # writes paper/source/build/ (not tracked by Git)
python paper/source/verify_claims.py      # exits 0 when all checks pass
```

**Requirements:** the paper needs XeLaTeX and the Latin Modern OpenType fonts, which TeX Live and MiKTeX include (on Linux the fonts must be visible to fontconfig, for example through the `fonts-lmodern` package). The supplementary material needs pdfLaTeX with the TeX Gyre Pagella, TikZ and pgfplots packages.

**Published PDFs:** the files in `paper/` are the approved originals. A rebuild produces the same text, citations, figures and page layout (11 pages). The PDF bytes differ, for example in font subset tags and timestamps.

