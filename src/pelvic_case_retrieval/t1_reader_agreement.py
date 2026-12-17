"""T1 (exploratory): inter-reader agreement on EURO-PROBE segmentations.

Reads only the segmentation masks (no MRI). For every case and structure it compares
every pair of readers who contoured that case and writes one row per pair.

Usage:
    python -m pelvic_case_retrieval.t1_reader_agreement --raw <raw dir> --out <out dir> [--limit N]

Per-pair rows carry a salted hash of the case folder name, never the name itself.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import re
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

MASK_RE = re.compile(r"^mask_(prostate|urethra)_(rad|radres|urores|medstudent)_(\d+)\.nii\.gz$")
READER_CLASS_LABEL = {
    "rad": "radiologist",
    "radres": "radiology resident",
    "urores": "urology resident",
    "medstudent": "medical student",
}


def dice(a: np.ndarray, b: np.ndarray) -> float:
    total = a.sum() + b.sum()
    if total == 0:
        return float("nan")
    return float(2.0 * np.logical_and(a, b).sum() / total)


def surface(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndimage.binary_erosion(mask)


def hd95_and_mean_surface_distance(a: np.ndarray, b: np.ndarray, spacing: tuple[float, ...]) -> tuple[float, float]:
    """Symmetric 95th-percentile Hausdorff and mean surface distance, in mm."""
    if not a.any() or not b.any():
        return float("nan"), float("nan")
    sa, sb = surface(a), surface(b)
    dist_to_b = ndimage.distance_transform_edt(~sb, sampling=spacing)
    dist_to_a = ndimage.distance_transform_edt(~sa, sampling=spacing)
    d_ab, d_ba = dist_to_b[sa], dist_to_a[sb]
    both = np.concatenate([d_ab, d_ba])
    return float(np.percentile(both, 95)), float(both.mean())


def load_mask(path: Path) -> tuple[np.ndarray, tuple[float, ...]]:
    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj) > 0
    return data, tuple(float(z) for z in img.header.get_zooms()[:3])


def crop_to_union(a: np.ndarray, b: np.ndarray, margin: int = 2) -> tuple[np.ndarray, np.ndarray]:
    union = a | b
    if not union.any():
        return a, b
    idx = np.argwhere(union)
    lo = np.maximum(idx.min(axis=0) - margin, 0)
    hi = np.minimum(idx.max(axis=0) + margin + 1, union.shape)
    sl = tuple(slice(l, h) for l, h in zip(lo, hi))
    return a[sl], b[sl]


def find_cases(raw: Path) -> dict[Path, dict[str, dict[str, Path]]]:
    """{case_dir: {structure: {reader: mask_path}}}"""
    cases: dict[Path, dict[str, dict[str, Path]]] = {}
    for path in sorted(raw.rglob("mask_*.nii.gz")):
        m = MASK_RE.match(path.name)
        if not m:
            raise ValueError(f"unexpected mask file name pattern: {MASK_RE.pattern}")
        structure, reader_class, number = m.groups()
        cases.setdefault(path.parent, {}).setdefault(structure, {})[f"{reader_class}_{number}"] = path
    return cases


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--salt", required=True, help="salt for hashing case identifiers (kept out of git)")
    ap.add_argument("--limit", type=int, default=None, help="process only the first N cases (smoke test)")
    args = ap.parse_args(argv)

    cases = find_cases(args.raw)
    case_dirs = list(cases)[: args.limit] if args.limit else list(cases)
    args.out.mkdir(parents=True, exist_ok=True)
    out_csv = args.out / "pairs.csv"
    fields = ["case", "part", "structure", "reader_a", "reader_b", "class_a", "class_b", "voxel_mm3",
              "volume_a_ml", "volume_b_ml", "dice", "hd95_mm", "msd_mm", "shape_mismatch"]
    start = time.time()
    n_pairs = 0
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, case_dir in enumerate(case_dirs, 1):
            rel = case_dir.relative_to(args.raw).as_posix()
            case_hash = hashlib.sha256((args.salt + rel).encode()).hexdigest()[:12]
            part = next((p for p in case_dir.parts if p in ("basePart", "extendedPart")), "unknown")
            for structure, readers in cases[case_dir].items():
                loaded = {r: load_mask(p) for r, p in readers.items()}
                for ra, rb in itertools.combinations(sorted(loaded), 2):
                    (a, spacing), (b, spacing_b) = loaded[ra], loaded[rb]
                    row = {"case": case_hash, "part": part, "structure": structure, "reader_a": ra, "reader_b": rb,
                           "class_a": ra.rsplit("_", 1)[0], "class_b": rb.rsplit("_", 1)[0],
                           "voxel_mm3": round(float(np.prod(spacing)), 4), "shape_mismatch": 0}
                    if a.shape != b.shape or not np.allclose(spacing, spacing_b, atol=1e-3):
                        row["shape_mismatch"] = 1
                        writer.writerow(row)
                        n_pairs += 1
                        continue
                    voxel_ml = float(np.prod(spacing)) / 1000.0
                    row["volume_a_ml"] = round(float(a.sum()) * voxel_ml, 3)
                    row["volume_b_ml"] = round(float(b.sum()) * voxel_ml, 3)
                    ca, cb = crop_to_union(a, b)
                    row["dice"] = round(dice(ca, cb), 4)
                    hd95, msd = hd95_and_mean_surface_distance(ca, cb, spacing)
                    row["hd95_mm"], row["msd_mm"] = round(hd95, 3), round(msd, 3)
                    writer.writerow(row)
                    n_pairs += 1
            if i % 25 == 0 or i == len(case_dirs):
                elapsed = time.time() - start
                eta = elapsed / i * (len(case_dirs) - i)
                print(f"{i}/{len(case_dirs)} cases, {n_pairs} pairs, {elapsed:.0f}s elapsed, ETA {eta:.0f}s", flush=True)
    print(f"wrote {out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
