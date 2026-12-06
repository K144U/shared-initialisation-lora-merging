#!/usr/bin/env bash
# Build the JIIS paper (paper/jiis.pdf) and its supplement (paper/jiis_supplement.pdf).
#   bash paper/jiis/build.sh
# pdfLaTeX + BibTeX (spbasic, natbib author-year). Runs from paper/, because the
# roots resolve \input and \includegraphics against the working directory.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PAPER="$(dirname "$HERE")"
if ! command -v pdflatex >/dev/null 2>&1; then
  for d in "/d/texlive/2026/bin/windows" "/d/texlive/2026/bin/win32"; do
    [ -d "$d" ] && PATH="$d:$PATH" && break
  done
fi
export PATH
cd "$PAPER"
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) SEP=";" ;; *) SEP=":" ;; esac
export TEXINPUTS=".${SEP}./jiis//${SEP}"
export BSTINPUTS=".${SEP}./jiis//${SEP}"

run() {  # run <root>
  pdflatex -interaction=nonstopmode -halt-on-error "$1" >/dev/null || {
    echo "pdflatex failed on $1; see paper/$1.log" >&2
    grep -n -A3 "^!" "$1.log" | head -20 >&2; exit 1; }
}
roots="jiis"
[ -f jiis_supplement.tex ] && roots="jiis jiis_supplement"
for r in $roots; do run "$r"; done
for r in $roots; do  # a root that cites nothing (the supplement) has no bibliography
  grep -q '\\citation' "$r.aux" || continue
  bibtex "$r" >/dev/null || { echo "bibtex failed on $r" >&2; exit 1; }
done
for pass in 1 2; do for r in $roots; do run "$r"; done; done

for r in $roots; do
  pages=$(grep -oE "Output written on .*\(([0-9]+) pages" "$r.log" | grep -oE "[0-9]+ pages")
  echo "PDF: $PAPER/$r.pdf ($pages)"
  printf '  undefined refs/cites: %s\n' "$(grep -cE 'undefined' "$r.log" || true)"
  printf '  overfull boxes:       %s\n' "$(grep -c 'Overfull' "$r.log" || true)"
done
