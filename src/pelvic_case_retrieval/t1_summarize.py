"""Summarise T1 reader-agreement pairs into tables and one number-only figure.

Usage:
    python -m pelvic_case_retrieval.t1_summarize --pairs <pairs.csv> --out <out dir> --seed 20261113

Confidence intervals are bootstrap intervals over cases (a case contributes all its pairs),
because pairs from one case are not independent.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CLASS_LABEL = {"rad": "radiologist", "radres": "radiology resident", "urores": "urology resident",
               "medstudent": "medical student"}
CLASS_ORDER = ["rad", "radres", "urores", "medstudent"]
METRICS = [("dice", "Dice overlap"), ("hd95_mm", "HD95, mm"), ("msd_mm", "mean surface distance, mm")]


def pair_label(a: str, b: str) -> str:
    a, b = sorted([a, b], key=CLASS_ORDER.index)
    return f"{CLASS_LABEL[a]} vs {CLASS_LABEL[b]}"


def bootstrap_median_ci(df: pd.DataFrame, column: str, rng: np.random.Generator, n_boot: int) -> tuple[float, float]:
    groups = [g[column].dropna().to_numpy() for _, g in df.groupby("case")]
    groups = [g for g in groups if len(g)]
    if len(groups) < 2:
        return float("nan"), float("nan")
    meds = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        meds[i] = np.median(np.concatenate([groups[j] for j in pick]))
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def summarise(df: pd.DataFrame, by: list[str], rng: np.random.Generator, n_boot: int) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key))
        row["cases"] = g["case"].nunique()
        row["pairs"] = len(g)
        for col, _ in METRICS:
            v = g[col].dropna()
            lo, hi = bootstrap_median_ci(g, col, rng, n_boot)
            row[f"{col}_median"] = round(float(v.median()), 3)
            row[f"{col}_q1"] = round(float(v.quantile(0.25)), 3)
            row[f"{col}_q3"] = round(float(v.quantile(0.75)), 3)
            row[f"{col}_ci_lo"] = round(lo, 3)
            row[f"{col}_ci_hi"] = round(hi, 3)
        rows.append(row)
    return pd.DataFrame(rows)


def plot_dice_by_pair(df: pd.DataFrame, out_png: Path) -> dict[str, list[tuple[str, float]]]:
    """Draw Dice by reader-class pair, one panel per structure.

    Returns, per structure, the panel's tick labels top to bottom with the median of the box
    drawn at that row, so a test can check that labels and data belong together.
    """
    # No shared y axis: each panel has its own category order and labels. A shared axis made
    # the second panel's labels overwrite the first's and cancelled the y inversion (2026-11-13).
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), sharey=False)
    shown: dict[str, list[tuple[str, float]]] = {}
    for ax, structure in zip(axes, ["prostate", "urethra"]):
        sub = df[df["structure"] == structure]
        order = sub.groupby("class_pair")["dice"].median().sort_values(ascending=False).index.tolist()
        data = [sub[sub["class_pair"] == p]["dice"].dropna().to_numpy() for p in order]
        bp = ax.boxplot(data, vert=False, showfliers=True, flierprops={"markersize": 2, "alpha": 0.4})
        ax.set_yticks(range(1, len(order) + 1))
        ax.set_yticklabels([f"{p}  (n={len(d)})" for p, d in zip(order, data)], fontsize=8)
        ax.set_xlabel("Overlap of two readers on one case (Dice, 1 = identical)")
        ax.set_title(f"{structure.capitalize()}: {sub['case'].nunique()} cases, {len(sub)} reader pairs")
        ax.set_xlim(0, 1)
        ax.grid(axis="x", alpha=0.3)
        ax.invert_yaxis()
        fig.canvas.draw()
        tick_y = {t.get_text(): y for t, y in zip(ax.get_yticklabels(), ax.get_yticks())}
        medians_by_y = {float(m.get_ydata().mean()): float(m.get_xdata()[0]) for m in bp["medians"]}
        rows = sorted(tick_y.items(), key=lambda kv: kv[1])  # ascending y = top first after inversion
        shown[structure] = [(label, medians_by_y[float(y)]) for label, y in rows]
    fig.suptitle("EURO-PROBE: how much two readers agree, by who the readers are (box = middle half of pairs)")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    return shown


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.pairs)
    n_all = len(df)
    mism = int(df["shape_mismatch"].sum())
    df = df[df["shape_mismatch"] == 0].copy()
    empty = int(df["dice"].isna().sum())
    df["class_pair"] = [pair_label(a, b) for a, b in zip(df["class_a"], df["class_b"])]
    df["same_class"] = df["class_a"] == df["class_b"]
    df["volume_ratio"] = df[["volume_a_ml", "volume_b_ml"]].max(axis=1) / df[["volume_a_ml", "volume_b_ml"]].min(axis=1)

    overall = summarise(df, ["structure"], rng, args.n_boot)
    by_pair = summarise(df, ["structure", "class_pair"], rng, args.n_boot)
    overall.to_csv(args.out / "summary_overall.csv", index=False)
    by_pair.to_csv(args.out / "summary_by_class_pair.csv", index=False)

    readers_per_case = (pd.concat([df[["case", "reader_a"]].rename(columns={"reader_a": "r"}),
                                   df[["case", "reader_b"]].rename(columns={"reader_b": "r"})])
                        .drop_duplicates().groupby("case").size())
    volumes = (pd.concat([df[["case", "structure", "reader_a", "volume_a_ml"]].set_axis(["case", "structure", "r", "ml"], axis=1),
                          df[["case", "structure", "reader_b", "volume_b_ml"]].set_axis(["case", "structure", "r", "ml"], axis=1)])
               .drop_duplicates(["case", "structure", "r"]))
    volumes["cls"] = volumes["r"].str.rsplit("_", n=1).str[0].map(CLASS_LABEL)
    vol_by_class = volumes.groupby(["structure", "cls"])["ml"].describe()[["count", "25%", "50%", "75%"]].round(2)
    vol_by_class.to_csv(args.out / "volume_by_reader_class.csv")

    print(f"pairs total {n_all}; shape mismatch {mism}; pairs with an empty mask on both sides {empty}")
    print(f"cases with pairs {df['case'].nunique()}; readers per case: {readers_per_case.value_counts().sort_index().to_dict()}")
    print(f"voxel volume mm3: {sorted(df['voxel_mm3'].round(3).unique())[:6]}")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    cols = ["cases", "pairs", "dice_median", "dice_q1", "dice_q3", "dice_ci_lo", "dice_ci_hi", "hd95_mm_median",
            "hd95_mm_q1", "hd95_mm_q3", "msd_mm_median"]
    print(overall[["structure"] + cols].to_string(index=False))
    print(by_pair[["structure", "class_pair"] + cols].to_string(index=False))
    print(vol_by_class.to_string())
    print("volume ratio (larger/smaller) median by structure:",
          df.groupby("structure")["volume_ratio"].median().round(2).to_dict())
    low = df[df["structure"] == "prostate"]["dice"]
    print(f"prostate pairs with Dice < 0.7: {int((low < 0.7).sum())} of {int(low.notna().sum())}")

    plot_dice_by_pair(df, args.out / "dice_by_reader_pair.png")
    print(f"wrote tables and figure to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
