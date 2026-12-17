#!/usr/bin/env bash
# One-off check: rerun case01 with --roi_subset and compare with the full --task total run.
set -u
B=/mnt/c/Projects/data
RAW="$B/datasets/imaging/prostate-anatomical-edge-cases/version-unverified/raw/case01"
OUT="$B/projects/open-contour/pilot-edgecases-ts2.18.0/case01"
. "$HOME/venvs/ts218/bin/activate"
rm -rf "$OUT/ts_roi"
s=$(date +%s)
TotalSegmentator -i "$RAW/CT" -o "$OUT/ts_roi" --task total --roi_subset prostate urinary_bladder colon > "$OUT/run_roi.log" 2>&1
rc=$?
echo "exit=$rc seconds=$(( $(date +%s) - s ))" | tee -a "$OUT/run_roi.log"
python -I "$(dirname "$0")/check_roi_subset.py" "$OUT/ts_total" "$OUT/ts_roi" "$RAW/RTSTRUCT"
exit $rc
