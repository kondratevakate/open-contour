"""Regression test: each panel of the T1 figure must carry its own labels next to its own boxes.

Bug 2026-11-13: with sharey=True the urethra panel's tick labels overwrote the prostate
panel's, so prostate boxes were shown under urethra category names.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pelvic_case_retrieval.t1_summarize import pair_label, plot_dice_by_pair  # noqa: E402

# Opposite orderings in the two structures, so labels taken from the wrong panel are caught.
MEANS = {
    "prostate": {("rad", "rad"): 0.9, ("rad", "medstudent"): 0.75, ("medstudent", "medstudent"): 0.6},
    "urethra": {("rad", "rad"): 0.2, ("rad", "medstudent"): 0.35, ("medstudent", "medstudent"): 0.5},
}


def synthetic_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for case in range(12):
        for structure, means in MEANS.items():
            for (ca, cb), mu in means.items():
                rows.append({"case": f"c{case}", "structure": structure, "class_a": ca, "class_b": cb,
                             "dice": float(np.clip(mu + rng.normal(0, 0.01), 0, 1))})
    df = pd.DataFrame(rows)
    df["class_pair"] = [pair_label(a, b) for a, b in zip(df["class_a"], df["class_b"])]
    return df


def test_each_label_sits_next_to_its_own_box(tmp_path):
    shown = plot_dice_by_pair(synthetic_df(), tmp_path / "fig.png")
    for structure, means in MEANS.items():
        expected = {pair_label(a, b): mu for (a, b), mu in means.items()}
        assert len(shown[structure]) == len(expected)
        for label, median in shown[structure]:
            name = label.split("  (n=")[0]
            assert abs(median - expected[name]) < 0.05, f"{structure}: '{name}' drawn next to a box with median {median}"
        medians = [m for _, m in shown[structure]]
        assert medians == sorted(medians, reverse=True), f"{structure}: rows not ordered from highest median down"
    assert (tmp_path / "fig.png").exists()
