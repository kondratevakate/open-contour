#!/usr/bin/env bash
# Plan-on-model dose for every patient with a non-empty clinical prostate (method dose-plan-on-model-v1),
# one after another, then the three dose-pilot-v1 patients that were skipped for memory on 2026-11-26.
# Selection rule, fixed before any result: all patients in ID order whose public clinical prostate contour
# is non-empty (metrics v2 files). Resumable: a patient with dose_metrics.json is skipped.
# Memory: as in run_dose_pilot.sh (13 GB for a 1024 x 1024 CT, 5 GB for 512 x 512); a patient that does not
# fit is deferred, waits up to 10 hours in total for memory (another batch may be running), then is
# skipped and logged, never run into an out-of-memory state.
# Usage (WSL): bash run_plan_on_model.sh [script] [output folder name]
#   defaults: dose_plan_on_model_v1.py dose-plan-on-model-v1
#   marker follow-up: bash run_plan_on_model.sh dose_plan_on_model_markers_v1.py dose-plan-on-model-markers-v1
set -u
PY=$HOME/venvs/pyradplan/bin/python
HERE=/mnt/c/Projects/02_academia/studies/pelvic-case-retrieval/pilot
V2=/mnt/c/Projects/data/projects/open-contour/edgecases-ts2.18.0-full-metrics-v2
DL=/mnt/c/Projects/data/datasets/imaging/prostate-anatomical-edge-cases/version-unverified/downloads
SCRIPT=${1:-dose_plan_on_model_v1.py}
OUT=/mnt/c/Projects/data/projects/open-contour/${2:-dose-plan-on-model-v1}
V1OUT=/mnt/c/Projects/data/projects/open-contour/dose-pilot-v1
LOG=$OUT/run_$(date +%Y%m%d_%H%M).log
mkdir -p "$OUT"
mapfile -t PIDS < <("$PY" -I -c "
import json, glob, os
for f in sorted(glob.glob('$V2/Prostate-AEC-*.json')):
    m = json.load(open(f))
    if m['prostate']['clinical_ml'] > 0 and m['prostate']['model_ml'] > 0:
        print(os.path.basename(f)[:-5])")
TOTAL=${#PIDS[@]}
echo "$(date -Is) selected $TOTAL" | tee -a "$LOG"

need_gb() {
  local rows
  rows=$("$PY" -I -c "
import zipfile, io, pydicom
z = zipfile.ZipFile('$DL/$1_CT.zip')
n = [x for x in z.namelist() if x.endswith('.dcm')][0]
print(pydicom.dcmread(io.BytesIO(z.read(n)), stop_before_pixels=True).Rows)")
  [ "${rows:-1024}" -ge 1024 ] && echo 13 || echo 5
}
avail_gb() { free -g | awk '/Mem:/{print $7}'; }

ran=0; fail=0; t0=$(date +%s); DEFERRED=(); SKIPPED=()
run_one() {  # script, out folder, patient
  local s rc el
  s=$(date +%s)
  "$PY" -I "$HERE/$1" "$3" > "$2/$3.stdout" 2>&1; rc=$?
  ran=$((ran+1)); [ $rc -ne 0 ] && fail=$((fail+1))
  el=$(( $(date +%s) - t0 ))
  echo "$(date -Is) [$ran] $1 $3 exit=$rc $(( $(date +%s) - s ))s failures=$fail elapsed $((el/60)) min $(grep -o '"plan_usable": [a-z]*' "$2/$3/dose_metrics.json" 2>/dev/null | head -1)" | tee -a "$LOG"
}

for pid in "${PIDS[@]}"; do
  [ -f "$OUT/$pid/dose_metrics.json" ] && continue
  need=$(need_gb "$pid")
  if [ "$(avail_gb)" -ge "$need" ]; then run_one "$SCRIPT" "$OUT" "$pid"
  else echo "$(date -Is) $pid deferred: needs ${need} GB, $(avail_gb) GB available" | tee -a "$LOG"; DEFERRED+=("$pid"); fi
done
WAITED=0
wait_mem() {  # need GB; shares one 10-hour budget across all deferred patients
  while [ "$(avail_gb)" -lt "$1" ] && [ $WAITED -lt 600 ]; do sleep 60; WAITED=$((WAITED+1)); done
  [ "$(avail_gb)" -ge "$1" ]
}
for pid in "${DEFERRED[@]}"; do
  need=$(need_gb "$pid")
  if wait_mem "$need"; then run_one "$SCRIPT" "$OUT" "$pid"
  else echo "$(date -Is) $pid skipped: under ${need} GB after waiting" | tee -a "$LOG"; SKIPPED+=("$pid"); fi
done
for pid in Prostate-AEC-085 Prostate-AEC-106 Prostate-AEC-107; do
  [ -f "$V1OUT/$pid/dose_metrics.json" ] && continue
  need=$(need_gb "$pid")
  if wait_mem "$need"; then run_one dose_pilot_v1.py "$V1OUT" "$pid"
  else echo "$(date -Is) dose-pilot-v1 $pid skipped: under ${need} GB after waiting" | tee -a "$LOG"; SKIPPED+=("v1:$pid"); fi
done
echo "$(date -Is) finished: $TOTAL selected, $ran run, $fail failed, ${#SKIPPED[@]} skipped for memory: ${SKIPPED[*]:-none}" | tee -a "$LOG"
[ $fail -eq 0 ] && exit 0 || exit 1
