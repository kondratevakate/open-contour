"""Check that TotalSegmentator --roi_subset gives the same masks as the full --task total run.

Usage: python -I check_roi_subset.py <full_dir> <subset_dir> <rtstruct_dir>
Prints expert ROI names (structure names only, no identifiers) and voxel agreement per class.
"""
import glob
import json
import sys

import nibabel as nib
import numpy as np
import pydicom

full_dir, sub_dir, rs_dir = sys.argv[1:4]

rs = pydicom.dcmread(glob.glob(f"{rs_dir}/**/*.dcm", recursive=True)[0])
out = {"expert_rois": [r.ROIName for r in rs.StructureSetROISequence], "classes": {}}
for name in ("prostate", "urinary_bladder", "colon"):
    a = np.asarray(nib.load(f"{full_dir}/{name}.nii.gz").dataobj) > 0
    b = np.asarray(nib.load(f"{sub_dir}/{name}.nii.gz").dataobj) > 0
    if a.shape != b.shape:
        out["classes"][name] = {"error": f"shape {a.shape} vs {b.shape}"}
        continue
    inter = int((a & b).sum())
    dice = 2 * inter / max(int(a.sum()) + int(b.sum()), 1)
    out["classes"][name] = {"dice_full_vs_subset": round(dice, 5), "voxels_differ": int((a ^ b).sum())}
print(json.dumps(out, indent=1))
