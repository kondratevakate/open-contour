"""QC sheet for T1: outlines of two readers on the same case (masks only, no MRI).

Shows, for a few cases, the axial, coronal and sagittal slice through the centre of the
prostate with both readers' prostate and urethra outlines. Output is patient-derived and
must stay outside git.

Usage:
    python -m pelvic_case_retrieval.t1_qc_sheet --raw <raw dir> --out <png> --n-cases 6 [--limit N]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pelvic_case_retrieval.t1_reader_agreement import READER_CLASS_LABEL, crop_to_union, dice, find_cases, load_mask

COLOURS = {"a": "#1f77b4", "b": "#d62728"}
PLANES = (("axial", 2), ("coronal", 1), ("sagittal", 0))


def reader_label(reader: str) -> str:
    cls, number = reader.rsplit("_", 1)
    return f"{READER_CLASS_LABEL[cls]} {number}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-cases", type=int, required=True)
    ap.add_argument("--limit", type=int, default=None, help="look only at the first N cases")
    args = ap.parse_args(argv)

    cases = find_cases(args.raw)
    case_dirs = list(cases)[: args.limit] if args.limit else list(cases)
    chosen = [c for c in case_dirs if len(cases[c].get("prostate", {})) >= 2][: args.n_cases]
    if not chosen:
        raise SystemExit("no case with two prostate readers in the selection")

    fig, axes = plt.subplots(len(chosen), 3, figsize=(13.5, 3.4 * len(chosen)), squeeze=False)
    for row, case_dir in enumerate(chosen):
        readers = sorted(cases[case_dir]["prostate"])[:2]
        pa, spacing = load_mask(cases[case_dir]["prostate"][readers[0]])
        pb, _ = load_mask(cases[case_dir]["prostate"][readers[1]])
        ua = load_mask(cases[case_dir]["urethra"][readers[0]])[0] if readers[0] in cases[case_dir].get("urethra", {}) else None
        ub = load_mask(cases[case_dir]["urethra"][readers[1]])[0] if readers[1] in cases[case_dir].get("urethra", {}) else None
        d = dice(*crop_to_union(pa, pb))
        centre = np.round(np.argwhere(pa | pb).mean(axis=0)).astype(int)
        lo = np.maximum(np.argwhere(pa | pb).min(axis=0) - 10, 0)
        hi = np.minimum(np.argwhere(pa | pb).max(axis=0) + 11, pa.shape)
        for col, (plane, axis) in enumerate(PLANES):
            ax = axes[row][col]
            keep = [i for i in range(3) if i != axis]
            sl = [slice(lo[i], hi[i]) for i in range(3)]
            sl[axis] = int(centre[axis])
            extent_mm = [0, (hi[keep[0]] - lo[keep[0]]) * spacing[keep[0]], 0, (hi[keep[1]] - lo[keep[1]]) * spacing[keep[1]]]
            for key, prostate, urethra in (("a", pa, ua), ("b", pb, ub)):
                ax.contour(prostate[tuple(sl)].T.astype(float), levels=[0.5], colors=COLOURS[key], linewidths=1.6,
                           extent=extent_mm)
                if urethra is not None and urethra[tuple(sl)].any():
                    ax.contour(urethra[tuple(sl)].T.astype(float), levels=[0.5], colors=COLOURS[key], linewidths=1.0,
                               linestyles="dashed", extent=extent_mm)
            ax.set_aspect("equal")
            ax.set_xlabel("mm")
            ax.set_ylabel("mm")
            ax.set_title(f"case {row + 1}, {plane} slice through prostate centre\nprostate overlap (Dice) {d:.2f}",
                         fontsize=9)
        handles = [plt.Line2D([], [], color=COLOURS["a"], lw=1.6, label=f"{reader_label(readers[0])}: prostate"),
                   plt.Line2D([], [], color=COLOURS["b"], lw=1.6, label=f"{reader_label(readers[1])}: prostate"),
                   plt.Line2D([], [], color="grey", lw=1.0, ls="dashed", label="urethra (same colours)")]
        axes[row][2].legend(handles=handles, fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.suptitle("EURO-PROBE: two readers' outlines on the same case (masks only, no MRI shown)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(f"wrote {args.out} with {len(chosen)} cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
