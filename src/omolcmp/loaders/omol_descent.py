"""Load an OpenFF "descent-format" OMol25 subset (Hugging Face parquet) into the standard table (omolcmp.schema).

The release has descent_data/*.parquet (mapped SMILES, coords Å, energy kcal/mol as float32, forces) and
metadata/*.parquet (charge, ...), with the same rows in the same global order but different shard counts.
Atom k of each row is map index k+1 of its mapped SMILES (the converter builds the SMILES from the atoms in order).

Usage: python -m omolcmp.loaders.omol_descent <dataset root> out.parquet --label omol25_spice
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import warnings

from openff.toolkit import Molecule

# Dimers/complexes are multi-component SMILES; we only read atomic numbers and total charge, which is fine for them.
warnings.filterwarnings("ignore", message=".*consists of more than one molecule.*")

from omolcmp.schema import SCHEMA


def atomic_numbers(mapped_smiles: str) -> np.ndarray:
    """Atomic numbers in map order (atom k = map index k+1), via the OpenFF toolkit."""
    mol = Molecule.from_mapped_smiles(mapped_smiles, allow_undefined_stereo=True)
    return np.array([a.atomic_number for a in mol.atoms], dtype=np.int8)


def load(root, out_path, label):
    """Write one row per OMol25 conformer: Z from the mapped SMILES, charge from the metadata table.

    Metadata is the calculation's charge; it differs from the SMILES formal charge in 315 rows of the SPICE
    release, so it is the one to use. Returns a small stats dict.
    """
    root = Path(root)
    meta = pa.concat_tables(
        [
            pq.read_table(p, columns=["smiles", "charge"])
            for p in sorted((root / "metadata").glob("*.parquet"))
        ]
    )
    z_cache: dict[str, np.ndarray] = {}
    writer = pq.ParquetWriter(out_path, SCHEMA, compression="zstd")
    row = 0
    for shard in sorted((root / "descent_data").glob("*.parquet")):
        t = pq.read_table(shard, columns=["smiles", "coords", "energy"])
        m = meta.slice(row, t.num_rows)
        assert m.column("smiles").equals(
            t.column("smiles")
        ), f"descent/metadata rows misaligned in {shard.name}"
        smiles = t.column("smiles").to_pylist()
        for s in set(smiles) - z_cache.keys():
            z_cache[s] = atomic_numbers(s)
        batch = {
            "conf_id": np.arange(row, row + t.num_rows),
            "group_id": smiles,
            "subset": [label] * t.num_rows,
            "charge": m.column("charge"),
            "Z": [z_cache[s] for s in smiles],
            "coords": t.column("coords"),
            "energy": [
                e[0] for e in t.column("energy").to_pylist()
            ],  # one float32 per row, widened exactly
        }
        writer.write_table(pa.table(batch, schema=SCHEMA))
        row += t.num_rows
    writer.close()
    assert row == meta.num_rows, (row, meta.num_rows)
    return {"rows": row, "unique_smiles": len(z_cache)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "root", help="downloaded HF dataset root containing descent_data/ and metadata/"
    )
    ap.add_argument("out")
    ap.add_argument("--label", default="omol25")
    a = ap.parse_args(argv)
    stats = load(a.root, a.out, a.label)
    Path(a.out).with_suffix(".stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
