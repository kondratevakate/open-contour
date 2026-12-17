#!/usr/bin/env bash
# Run TotalSegmentator 2.18.0 (task total, CPU) on one Edge-Cases CT series and log exit code and wall time.
set -u
CASE="${1:?case id required, e.g. case01}"
B=/mnt/c/Projects/data
IN="$B/datasets/imaging/prostate-anatomical-edge-cases/version-unverified/raw/$CASE/CT"
OUT="$B/projects/open-contour/pilot-edgecases-ts2.18.0/$CASE"
mkdir -p "$OUT"
rm -rf "$OUT/ts_total"
. "$HOME/venvs/ts218/bin/activate"
s=$(date +%s)
TotalSegmentator -i "$IN" -o "$OUT/ts_total" --task total > "$OUT/run_wsl.log" 2>&1
rc=$?
echo "exit=$rc seconds=$(( $(date +%s) - s )) threads=$(nproc)" | tee -a "$OUT/run_wsl.log"
exit $rc
