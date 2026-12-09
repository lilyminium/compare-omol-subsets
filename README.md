# compare-omol-subsets

Compare **relative conformer energies** between an original community dataset and its OMol25 recomputation.
Currently: SPICE 2.0.1 vs the OpenFF Hugging Face release of OMol25-recomputed SPICE.

> **Disclaimer.** This code was largely vibecoded (written with Claude) and has been only lightly
> reviewed by quickly skimming over and going "yup looks ok".
> Would recommend putting slightly more thought into it for any real study.

## What it compares

| | Original | OMol25 recomputation |
|---|---|---|
| Data | SPICE 2.0.1 HDF5, [Zenodo 10975225](https://zenodo.org/records/10975225) | [openforcefield/descent-format-spice](https://huggingface.co/datasets/openforcefield/descent-format-spice) @ `df0c8e3` |
| Level of theory | ωB97M-D3(BJ)/def2-TZVPPD (Psi4) | ωB97M-V/def2-TZVPD (ORCA 6) |

1. Conformers are matched by **direct coordinate comparison**: same charge, same atomic-number sequence, every
   coordinate within 1e-4 Å. OMol25 kept SPICE's atom order and frame, so no alignment is needed. Ambiguous
   matches, where SPICE stores the same geometry twice, are dropped.
2. For each molecule with at least 2 matched conformers, each method's energies are centred on that molecule's
   mean: `rel = E − mean(E)`.
3. `Δ = rel_OMol25 − rel_SPICE`. The pipeline reports MAE, RMSE, median |Δ|, the count of conformers with
   |Δ| > 1 kcal/mol, and bounds on the MAE allowing for the float32 storage of the OMol25 energies, overall and
   per SPICE subset.

## How to run

Requires [pixi](https://pixi.sh). About 40 GB of downloads on the first run (SPICE HDF5 ≈ 35 GiB).

```bash
pixi install
./run.sh            # downloads (if missing), standard tables (if missing), matching, comparison
FORCE=1 ./run.sh    # also rebuild the standard tables
pixi run test       # unit tests
```

`run.sh` clears and recreates `logs/` and `results/` on every run. Matching takes about 10 minutes and ~2 GB RAM.

## Where things live

| Path | What |
|---|---|
| `run.sh` | The whole pipeline, in order |
| `scripts/download_spice_orig.sh` | Download SPICE 2.0.1 from Zenodo (aria2c) and check its md5 |
| `scripts/download_omol_hf.sh` | Download an OpenFF descent-format HF dataset at a pinned commit |
| `src/omolcmp/schema.py` | The shared per-conformer table both loaders write |
| `src/omolcmp/loaders/spice_hdf5.py` | SPICE HDF5 → table (bohr→Å, hartree→kcal/mol, charge from SMILES via openff-toolkit) |
| `src/omolcmp/loaders/omol_descent.py` | OpenFF HF parquet → table (atomic numbers from mapped SMILES via openff-toolkit) |
| `src/omolcmp/direct_match.py` | Coordinate matching |
| `src/omolcmp/relative_energies.py` | Relative energies, statistics, figures |
| `tests/test_simple.py` | Unit tests |
| `data/raw/` | Downloads |
| `data/standard/` | Standard tables (`spice.parquet`, `omol_spice.parquet`) |
| `results/spice/` | `mapping.parquet`, `relative_energies.parquet`, `stats.json`, `stats_by_subset.csv`, figures (png + pdf) |
| `logs/` | Logs from the last run |
| `STATUS.md` | Lab notebook: every step, command and result, including decisions and reviews |

## Known limitations

- OMol25 energies in the OpenFF release are float32, so small differences are limited by rounding. The reported
  MAE bounds account for this.
- 40,058 SPICE conformers have no counterpart in the OpenFF release, including all water clusters. Coverage is
  for that release, not necessarily for OMol25 itself.
- The functional, basis set and code all differ between the two datasets, so differences can't be attributed to
  any one of them.
- Another dataset, such as ANI-2x, needs its own loader. Check that its release also matches by direct coordinate
  comparison (the `unmatched_queries` count in `mapping.summary.json`) before trusting the comparison.
