#!/bin/sh
# Build the research paper and its supplementary material from the LaTeX sources in this folder (pdfLaTeX).
#   sh paper/source/build_paper.sh [out_dir]        default out_dir: paper/source/build (not tracked by Git)
# The published PDFs in paper/ are the verified originals; this script rebuilds equivalent PDFs for checking.
set -e
cd "$(dirname "$0")"
OUT=${1:-build}
mkdir -p "$OUT"
P=preamble.tex
{ cat $P main_body.tex bibliography.tex; printf '\n\\end{document}\n'; } > "$OUT/XAI_IDS_Research_Paper.tex"
{ cat $P supplement_header.tex
  sed -e '/^\\clearpage$/d' -e 's/^\\section\*{Supplementary Material}\\label{sec:supp}$/\\label{sec:supp}/' supplement_body.tex
  cat supplement_s6.tex supplement_s7.tex supplement_s8.tex
  printf '\\clearpage\n'
  cat bibliography.tex
  printf '\n\\end{document}\n'; } > "$OUT/Supplementary_Material.tex"
cp fig_workflow.tex fig_outcomes.tex fig_p1.tex tab_design.tex "$OUT/"
cd "$OUT"
for f in XAI_IDS_Research_Paper Supplementary_Material; do
  for i in 1 2 3; do pdflatex -interaction=nonstopmode $f.tex >/dev/null 2>&1 || true; done
done
echo "built: $(pwd)/XAI_IDS_Research_Paper.pdf and Supplementary_Material.pdf"
