#!/bin/sh
# Build the research paper and its supplementary material from the LaTeX sources in this folder.
#   sh paper/source/build_paper.sh [out_dir]        default out_dir: paper/source/build (not tracked by Git)
# The paper needs XeLaTeX with the Latin Modern OpenType fonts (included in TeX Live and MiKTeX);
# the supplement needs pdfLaTeX. The published PDFs in paper/ are the approved originals; this script
# rebuilds equivalent PDFs for checking.
set -e
cd "$(dirname "$0")"
OUT=${1:-build}
mkdir -p "$OUT/figures"
cp XAI_IDS_Research_Paper.tex "$OUT/"
cp figures/fig*.png "$OUT/figures/"
P=preamble.tex
{ cat $P supplement_header.tex
  sed -e '/^\\clearpage$/d' -e 's/^\\section\*{Supplementary Material}\\label{sec:supp}$/\\label{sec:supp}/' supplement_body.tex
  cat supplement_s6.tex supplement_s7.tex supplement_s8.tex
  printf '\\clearpage\n'
  cat bibliography.tex
  printf '\n\\end{document}\n'; } > "$OUT/Supplementary_Material.tex"
cd "$OUT"
for i in 1 2; do xelatex -interaction=nonstopmode XAI_IDS_Research_Paper.tex >/dev/null 2>&1 || true; done
for i in 1 2 3; do pdflatex -interaction=nonstopmode Supplementary_Material.tex >/dev/null 2>&1 || true; done
echo "built: $(pwd)/XAI_IDS_Research_Paper.pdf and Supplementary_Material.pdf"
