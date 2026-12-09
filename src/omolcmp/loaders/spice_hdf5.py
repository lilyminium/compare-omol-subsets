"""Load the original SPICE HDF5 (Zenodo 10975225) into the standard per-conformer table (omolcmp.schema).

Usage: python -m omolcmp.loaders.spice_hdf5 SPICE-2.0.1.hdf5 out.parquet
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import warnings

from openff.toolkit import Molecule

# Dimers/complexes are multi-component SMILES; we only read atomic numbers and total charge, which is fine for them.
warnings.filterwarnings("ignore", message=".*consists of more than one molecule.*")

from omolcmp.schema import BOHR_TO_ANGSTROM, HARTREE_TO_KCAL_PER_MOL, SCHEMA

EXPECTED_UNITS = {"conformations": "bohr", "dft_total_energy": "hartree"}


def text(ds) -> str:
    """First element of a string dataset (h5py returns bytes or str depending on how it was written)."""
    v = ds[0]
    return v.decode() if isinstance(v, bytes) else str(v)


def total_charge(mapped_smiles: str, stats: dict) -> int:
    """Net charge of a SPICE molecule from its mapped SMILES (the HDF5 has no charge field).

    Uses the OpenFF toolkit; if it rejects the SMILES (e.g. hypervalent atoms that fail sanitisation), falls back
    to summing RDKit formal charges without sanitising, and counts the fallback in stats.
    """
    try:
        return int(Molecule.from_mapped_smiles(mapped_smiles, allow_undefined_stereo=True).total_charge.m)
    except Exception:  # noqa: BLE001
        from rdkit import Chem

        p = Chem.SmilesParserParams()
        p.sanitize = False
        p.removeHs = False
        stats["charge_fallback_rdkit"] = stats.get("charge_fallback_rdkit", 0) + 1
        return sum(a.GetFormalCharge() for a in Chem.MolFromSmiles(mapped_smiles, p).GetAtoms())


def load(h5_path, out_path):
    """Write one row per conformer of every SPICE group, converting bohr→Å and hartree→kcal/mol.

    Groups with no conformers are skipped; the HDF5 `units` attributes are asserted, not assumed.
    Returns a small stats dict.
    """
    writer = pq.ParquetWriter(out_path, SCHEMA, compression="zstd")
    stats = {"groups": 0, "conformers": 0, "skipped_empty_groups": []}
    conf_id = 0
    with h5py.File(h5_path, "r") as f:
        for name, g in f.items():
            if g["conformations"].shape[0] == 0:
                stats["skipped_empty_groups"].append(name)
                continue
            for key, unit in EXPECTED_UNITS.items():
                assert g[key].attrs["units"] == unit, (name, key, g[key].attrs["units"])
            X = g["conformations"][()].astype(np.float64) * BOHR_TO_ANGSTROM  # (n_conf, n_atoms, 3)
            E = g["dft_total_energy"][()] * HARTREE_TO_KCAL_PER_MOL  # float64
            n = len(E)
            batch = {
                "conf_id": np.arange(conf_id, conf_id + n),
                "group_id": [name] * n,
                "subset": [text(g["subset"])] * n,
                "charge": [total_charge(text(g["smiles"]), stats)] * n,
                "Z": [g["atomic_numbers"][()].astype(np.int8)] * n,
                "coords": [x.astype(np.float32).ravel() for x in X],
                "energy": E,
            }
            writer.write_table(pa.table(batch, schema=SCHEMA))
            conf_id += n
            stats["groups"] += 1
    writer.close()
    stats["conformers"] = conf_id
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("h5")
    ap.add_argument("out")
    a = ap.parse_args(argv)
    stats = load(a.h5, a.out)
    Path(a.out).with_suffix(".stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
