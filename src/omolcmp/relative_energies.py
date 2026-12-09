"""Compare relative conformer energies between an original dataset and its OMol25 recomputation.

rel = E − mean(E over the molecule's matched conformers), per method; Δ = rel_OMol − rel_ref.
Molecules need ≥ 2 matched conformers. OMol25 energies were stored as float32, so each carries a rounding error
of at most half its float32 spacing; MAE bounds under that rounding are reported (reference energies are float64).

Usage: python -m omolcmp.relative_energies --ref spice.parquet --query omol.parquet --mapping mapping.parquet
       --outdir results/spice --label "SPICE 2.0.1 ωB97M-D3BJ/def2-TZVPPD"
Writes relative_energies.parquet, stats.json, stats_by_subset.csv and three figures (png + pdf).
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402

CMAP = LinearSegmentedColormap.from_list("blue", ["#84b9f3", "#257de0", "#0e3d7e"])


def build(ref_path, query_path, mapping_path, group_source="ref") -> pl.DataFrame:
    """Join matched pairs with their energies and compute relative energies per molecule.

    A molecule is the reference table's group_id (group_source="ref", e.g. a SPICE group) or the query's.
    Adds rel_ref, rel_omol, delta, and round_bound = the largest change float32 rounding of the OMol25 energies
    can make to delta_i: h_i (1 − 1/n) + (Σ_mol h − h_i)/n with h = half the float32 spacing, n = conformers.
    """
    ref = pl.read_parquet(
        ref_path, columns=["conf_id", "group_id", "subset", "energy"]
    ).rename({"conf_id": "ref_conf_id", "group_id": "ref_group", "energy": "E_ref"})
    qry = pl.read_parquet(query_path, columns=["conf_id", "group_id", "energy"]).rename(
        {"conf_id": "query_conf_id", "group_id": "query_group", "energy": "E_omol"}
    )
    m = pl.read_parquet(mapping_path, columns=["query_conf_id", "ref_conf_id"])
    df = m.join(ref, on="ref_conf_id").join(qry, on="query_conf_id")
    half_ulp = (
        np.spacing(np.abs(df["E_omol"].to_numpy().astype(np.float32))).astype(
            np.float64
        )
        / 2
    )
    mol, n = pl.col("molecule"), pl.len().over("molecule")
    return (
        df.with_columns(
            pl.col(f"{group_source}_group").alias("molecule"), pl.Series("h", half_ulp)
        )
        .filter(n >= 2)
        .with_columns(
            (pl.col("E_ref") - pl.col("E_ref").mean().over(mol)).alias("rel_ref"),
            (pl.col("E_omol") - pl.col("E_omol").mean().over(mol)).alias("rel_omol"),
            (
                pl.col("h") * (1 - 1 / n)
                + (pl.col("h").sum().over(mol) - pl.col("h")) / n
            ).alias("round_bound"),
        )
        .with_columns((pl.col("rel_omol") - pl.col("rel_ref")).alias("delta"))
    )


def stats(d: pl.DataFrame) -> dict:
    """Agreement statistics (kcal/mol) for a set of conformers from build().

    MAE_round_lo/hi bound the MAE under float32 rounding: per conformer |true Δ| ∈ [max(0, |Δ| − b), |Δ| + b].
    pct_error = Σ|Δ| / Σ|rel_ref| (None when the reference energies have no spread).
    """
    if d.height == 0:
        return {"n_conformers": 0}
    r, b, x = (
        d["delta"].abs().to_numpy(),
        d["round_bound"].to_numpy(),
        d["rel_ref"].abs().to_numpy(),
    )
    return {
        "n_conformers": d.height,
        "n_molecules": d["molecule"].n_unique(),
        "MAE": r.mean(),
        "MAE_round_lo": np.maximum(0, r - b).mean(),
        "MAE_round_hi": (r + b).mean(),
        "RMSE": float(np.sqrt((r**2).mean())),
        "median_abs": float(np.median(r)),
        "max_abs": r.max(),
        "n_abs_gt_1": int((r > 1.0).sum()),  # conformers with |Δ| > 1 kcal/mol
        "pct_abs_gt_1": 100 * float((r > 1.0).mean()),
        "mean_abs_rel_ref": x.mean(),
        "pct_error": 100 * r.sum() / x.sum() if x.sum() > 0 else None,
    }


def hexbin(ax, x, y, xlabel, ylabel, title, identity=False, note=None, gridsize=150):
    """Density plot (log colour) with a y = x line (identity=True) or a zero line."""
    hb = ax.hexbin(
        x, y, gridsize=gridsize, cmap=CMAP, norm=LogNorm(), mincnt=1, linewidths=0
    )
    if identity:
        lim = [min(x.min(), y.min()), max(x.max(), y.max())]
        ax.plot(lim, lim, ls="--", lw=1, color="#999999")
    else:
        ax.axhline(0, ls="--", lw=1, color="#999999")
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.set_title(title, loc="left")
    if note:
        ax.text(
            0.03,
            0.97,
            note,
            transform=ax.transAxes,
            va="top",
            fontsize=8,
            bbox=dict(boxstyle="round", fc="white", ec="#dddddd"),
        )
    plt.colorbar(hb, ax=ax, label="conformers per bin")


def save(fig, path: Path):
    """Save a figure as png and pdf."""
    fig.tight_layout()
    for ext in (".png", ".pdf"):
        fig.savefig(path.with_suffix(ext), dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--ref", required=True)
    ap.add_argument("--query", required=True)
    ap.add_argument("--mapping", required=True, help="direct_match output")
    ap.add_argument("--outdir", required=True)
    ap.add_argument(
        "--label",
        default="reference",
        help="axis label for the original level of theory",
    )
    ap.add_argument("--query-label", default="OMol25 ωB97M-V/def2-TZVPD",
                    help="axis label for the OMol25 level of theory")
    ap.add_argument(
        "--group-source",
        choices=["ref", "query"],
        default="ref",
        help="whose group_id defines a molecule (ref for SPICE)",
    )
    a = ap.parse_args(argv)
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    df = build(a.ref, a.query, a.mapping, a.group_source)
    df.write_parquet(out / "relative_energies.parquet")
    overall = stats(df)
    (out / "stats.json").write_text(json.dumps(overall, indent=1, default=float))
    print(json.dumps(overall, indent=1, default=float))
    if df.height == 0:
        return
    subsets = sorted(df["subset"].unique().to_list())
    by_sub = pl.DataFrame(
        [{"subset": s, **stats(df.filter(pl.col("subset") == s))} for s in subsets]
    )
    n_ref = pl.read_parquet(a.ref, columns=["subset"]).group_by("subset").len("n_ref")
    by_sub = by_sub.join(n_ref, on="subset", how="left").sort("MAE", descending=True)
    by_sub.write_csv(out / "stats_by_subset.csv")

    x, y, r = (
        df["rel_ref"].to_numpy(),
        df["rel_omol"].to_numpy(),
        df["delta"].to_numpy(),
    )
    note = (
        f"n = {overall['n_conformers']:,}, {overall['n_molecules']:,} molecules\n"
        f"MAE = {overall['MAE']:.3f}, median |Δ| = {overall['median_abs']:.3f}\nRMSE = {overall['RMSE']:.3f}"
        " kcal/mol\n"
        f"|Δ| > 1 kcal/mol: {overall['n_abs_gt_1']:,} ({overall['pct_abs_gt_1']:.2f}%)"
    )
    xl = f"{a.label} relative energy (kcal/mol)"
    for name, yv, yl, ident in (
        ("relative_energy_parity", y, f"{a.query_label} relative energy (kcal/mol)", True),
        ("relative_energy_error", r, f"Δ relative energy (kcal/mol)\n{a.query_label} − reference", False),
    ):
        fig, ax = plt.subplots(figsize=(5.8, 4.8))
        hexbin(
            ax, x, yv, xl, yl, "Relative conformer energies", identity=ident, note=note
        )
        save(fig, out / name)
    nc, nr = 3, -(-len(subsets) // 3)
    fig, axes = plt.subplots(nr, nc, figsize=(4.4 * nc, 3.6 * nr), squeeze=False)
    for ax, row in zip(axes.flat, by_sub.iter_rows(named=True)):
        d = df.filter(pl.col("subset") == row["subset"])
        hexbin(
            ax,
            d["rel_ref"].to_numpy(),
            d["delta"].to_numpy(),
            "reference relative E (kcal/mol)",
            f"Δ relative E (kcal/mol)\n{a.query_label} − ref",
            row["subset"][:46],
            gridsize=70,
            note=f"n={row['n_conformers']:,}  MAE={row['MAE']:.3f}\n"
            f"|Δ| > 1: {row['n_abs_gt_1']:,} ({row['pct_abs_gt_1']:.2f}%)",
        )
    for ax in axes.flat[len(subsets) :]:
        ax.set_visible(False)
    save(fig, out / "relative_energy_error_by_subset")


if __name__ == "__main__":
    main()
