#!/bin/bash
# Runs every analysis step, then every figure, then the supplementary tables.
# Stops at the first failure.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
for s in analysis/[0-9]*.py figures/fig*.py tables/supplementary_tables.py; do
  echo "=== $s"
  $PY "$s"
done
