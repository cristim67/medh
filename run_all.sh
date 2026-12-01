#!/usr/bin/env bash
# Reface toate rapoartele și figurile din datele deja descărcate (data/interim). Pașii 01–04 descarcă
# datele și cer acces (Earth Engine, export EM-DAT); se rulează separat, vezi README.
set -euo pipefail
cd "$(dirname "$0")"
for s in 05_align 06_matrix 07_text 08_explore 09_relations 10_representations 11_structures 12_interpret; do
  echo "== $s"
  uv run python "pipeline/$s.py"
done
