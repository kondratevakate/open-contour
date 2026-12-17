#!/usr/bin/env bash
# Run TotalSegmentator 2.18.0 (task total) on one WORD image and build its QC sheet.
# Usage: run_word_case.sh <split: imagesTs|imagesVal|imagesTr> <case id, e.g. word_0014>   (both required)
set -u
split="${1:?split required}"
case_id="${2:?case id required}"
source ~/venvs/ts218/bin/activate
ds=/mnt/c/Projects/data/datasets/imaging/word-abdominal-organ/v0.1.0/raw
img="$ds/WORD-V0.1.0/$split/$case_id.nii.gz"
case "$split" in
  imagesTs) lab="$ds/labelsTs/$case_id.nii.gz" ;;
  imagesVal) lab="$ds/WORD-V0.1.0/labelsVal/$case_id.nii.gz" ;;
  imagesTr) lab="$ds/WORD-V0.1.0/labelsTr/$case_id.nii.gz" ;;
  *) echo "unknown split $split"; exit 2 ;;
esac
[ -f "$img" ] && [ -f "$lab" ] || { echo "missing image or label for $case_id"; exit 2; }
out="/mnt/c/Projects/data/projects/open-contour/word-ts2.18.0-full/$case_id"
mkdir -p "$out"
t0=$(date +%s)
if [ ! -f "$out/ts/colon.nii.gz" ]; then
  TotalSegmentator -i "$img" -o "$out/ts" --task total > "$out/ts.log" 2>&1
  rc=$?
  echo "segmentation_exit=$rc seconds=$(( $(date +%s) - t0 ))"
  [ $rc -eq 0 ] || { tail -5 "$out/ts.log"; exit $rc; }
fi
python -I "$(dirname "$0")/qc_word_case.py" "$case_id" "$img" "$lab" "$out/ts" "$out/qc.png"
rc=$?
echo "qc_exit=$rc total_seconds=$(( $(date +%s) - t0 ))"
exit $rc
