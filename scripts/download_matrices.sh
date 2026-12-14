#!/bin/bash
# Download the seven SuiteSparse matrices used in the paper (Tables 13 and 14) into data/.
#   scripts/download_matrices.sh            (run from the repository root; about 600 MB unpacked)
set -eu
cd "$(dirname "$0")/.."
mkdir -p data
for gm in SNAP/web-Google SNAP/roadNet-CA SNAP/wiki-Talk SNAP/com-Youtube \
          SNAP/as-Skitter SNAP/cit-Patents Boeing/pwtk; do
  m=${gm#*/}
  [ -f "data/$m.mtx" ] && { echo "have $m"; continue; }
  echo "fetching $m"
  curl -fsSL "https://sparse.tamu.edu/MM/$gm.tar.gz" | tar -xz -C data
  mv "data/$m/$m.mtx" "data/$m.mtx"
  rm -rf "data/$m"
done
ls -la data
