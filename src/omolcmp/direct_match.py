"""Match conformers between two standard tables by direct coordinate comparison.

OMol25 kept SPICE's atom order and Cartesian frame (largest coordinate difference over all matches under 1e-5 Å,
i.e. float32 rounding), so no alignment or atom permutation is needed.

Usage: python -m omolcmp.direct_match --ref spice.parquet --query omol.parquet --out mapping.parquet
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl


def load_groups(path) -> dict:
    """Group a standard table's conformers by (charge, atomic-number sequence).

    Returns {key: (conf_ids, coords)} with coords an (n_conformers, 3 * n_atoms) float32 array.
    Only conformers sharing a key can be the same structure.
    """
    t = pl.read_parquet(path, columns=["conf_id", "charge", "Z", "coords"])
    ids, xs = defaultdict(list), defaultdict(list)
    for cid, q, Z, X in t.iter_rows():
        key = (q, bytes(np.asarray(Z, np.int8)))
        ids[key].append(cid)
        xs[key].append(X)
    return {k: (ids[k], np.asarray(xs[k], np.float32)) for k in ids}


def match(ref_path, query_path, tol=1e-4, chunk=256):
    """Pair each query conformer with the reference conformer whose coordinates agree within `tol` Å.

    Within each (charge, atomic numbers) group, every query is compared with every reference by the maximum
    absolute coordinate difference; the closest reference wins. Queries are processed `chunk` at a time so the
    largest SPICE group (4,805 x 4,805 conformers) fits in memory.
    Ambiguous pairs are dropped: a query with more than one reference within `tol` (SPICE stores some DES370K
    geometries twice) or a reference claimed by more than one query.
    Returns (mapping DataFrame [query_conf_id, ref_conf_id, max_dx], stats dict).
    """
    ref, qry = load_groups(ref_path), load_groups(query_path)
    rows = []
    for key, (qids, Q) in qry.items():
        if key not in ref:
            continue
        rids, R = ref[key]
        for s in range(0, len(Q), chunk):
            d = np.abs(Q[s : s + chunk, None, :] - R[None, :, :]).max(
                axis=-1
            )  # (chunk, n_ref)
            best = d.argmin(axis=1)
            n_hits = (d <= tol).sum(axis=1)
            for i in np.flatnonzero(n_hits):
                rows.append(
                    (qids[s + i], rids[best[i]], float(d[i, best[i]]), int(n_hits[i]))
                )
    m = pl.DataFrame(
        rows,
        orient="row",
        schema={
            "query_conf_id": pl.Int64,
            "ref_conf_id": pl.Int64,
            "max_dx": pl.Float64,
            "n_hits": pl.Int64,
        },
    )
    unique = m.filter(
        (pl.col("n_hits") == 1) & (pl.len().over("ref_conf_id") == 1)
    ).drop("n_hits")
    n_query = sum(len(v[0]) for v in qry.values())
    stats = {
        "n_query": n_query,
        "tol_A": tol,
        "matched_unique": unique.height,
        "ambiguous_dropped": m.height - unique.height,
        "unmatched_queries": n_query - m.height,
        "max_dx_A": unique["max_dx"].max(),
    }
    return unique, stats


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--ref", required=True, help="standard table of the original dataset"
    )
    ap.add_argument(
        "--query", required=True, help="standard table of the OMol25 recomputation"
    )
    ap.add_argument("--out", required=True, help="mapping parquet to write")
    ap.add_argument(
        "--tol", type=float, default=1e-4, help="max per-coordinate difference, Å"
    )
    a = ap.parse_args(argv)
    m, stats = match(a.ref, a.query, a.tol)
    m.write_parquet(a.out)
    Path(a.out).with_suffix(".summary.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
