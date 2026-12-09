#!/usr/bin/env bash
# Compare relative conformer energies: SPICE 2.0.1 vs OMol25-recomputed SPICE (OpenFF HF release).
# Usage: ./run.sh            (downloads and standard tables are reused if present)
#        FORCE=1 ./run.sh    (rebuild the standard tables too)
set -eo pipefail
cd "$(dirname "$0")"
rm -rf logs results
mkdir -p logs data/standard results/spice

# 1. Raw data (skipped if already downloaded)
if [ ! -f data/raw/spice_orig/SPICE-2.0.1.hdf5 ]; then
  ./scripts/download_spice_orig.sh > logs/download_spice_orig.log 2>&1
fi
if [ ! -f data/raw/omol_spice/REVISION ]; then
  ./scripts/download_omol_hf.sh openforcefield/descent-format-spice df0c8e3448e0bb9245e92cc0493d8be03417194d \
    data/raw/omol_spice > logs/download_omol_spice.log 2>&1
fi

# 2. Standard per-conformer tables (omolcmp.schema)
if [ -n "$FORCE" ] || [ ! -f data/standard/spice.parquet ]; then
  pixi run python -m omolcmp.loaders.spice_hdf5 data/raw/spice_orig/SPICE-2.0.1.hdf5 data/standard/spice.parquet \
    > logs/load_spice.log 2>&1
fi
if [ -n "$FORCE" ] || [ ! -f data/standard/omol_spice.parquet ]; then
  pixi run python -m omolcmp.loaders.omol_descent data/raw/omol_spice data/standard/omol_spice.parquet \
    --label omol25_spice > logs/load_omol_spice.log 2>&1
fi

# 3. Match conformers by coordinates
pixi run python -m omolcmp.direct_match --ref data/standard/spice.parquet --query data/standard/omol_spice.parquet \
  --out results/spice/mapping.parquet > logs/direct_match_spice.log 2>&1

# 4. Relative conformer energies: statistics and figures
pixi run python -m omolcmp.relative_energies --ref data/standard/spice.parquet \
  --query data/standard/omol_spice.parquet --mapping results/spice/mapping.parquet --outdir results/spice \
  --label "SPICE 2.0.1 ωB97M-D3BJ/def2-TZVPPD" > logs/relative_energies_spice.log 2>&1

cat results/spice/mapping.summary.json results/spice/stats.json
