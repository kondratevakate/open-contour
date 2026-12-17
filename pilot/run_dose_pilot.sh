#!/usr/bin/env bash
# Dose pilot on a fixed set of patients, one after another (method dose-pilot-v1).
# Selection rule, fixed before any result: the first N patients in ID order, after Prostate-AEC-001,
# whose public clinical prostate, rectum and bladder contours are all non-empty (metrics v2 files).
# Resumable: a patient with dose_metrics.json is skipped.
# Memory: a 1024 x 1024 CT peaked at 12.4 GB, a 512 x 512 CT needs about a quarter. Before each patient
# the runner checks that WSL has enough memory available (13 or 5 GB). If not, the patient is deferred
# to a second pass; a patient that still does not fit after waiting up to 60 min is skipped and logged,
# never run into an out-of-memory state that could kill other jobs on this machine.
# Usage (WSL): bash run_dose_pilot.sh <N>
set -u
N=${1:?usage: run_dose_pilot.sh N}
PY=$HOME/venvs/pyradplan/bin/python
SRC=/mnt/c/Projects/02_academia/studies/pelvic-case-retrieval/pilot/dose_pilot_v1.py
V2=/mnt/c/Projects/data/projects/open-contour/edgecases-ts2.18.0-full-metrics-v2
DL=/mnt/c/Projects/data/datasets/imaging/prostate-anatomical-edge-cases/version-unverified/downloads
OUT=/mnt/c/Projects/data/projects/open-contour/dose-pilot-v1
LOG=$OUT/run_$(date +%Y%m%d_%H%M).log
mkdir -p "$OUT"
mapfile -t PIDS < <("$PY" -I -c "
import json, glob, os
ok = []
for f in sorted(glob.glob('$V2/Prostate-AEC-*.json')):
    m = json.load(open(f)); p = os.path.basename(f)[:-5]
    if p != 'Prostate-AEC-001' and m['prostate']['clinical_ml'] > 0 and 'rectum_docslices' in m and m['bladder']['clinical_ml'] > 0:
        ok.append(p)
print('\n'.join(ok[:$N]))")
TOTAL=${#PIDS[@]}
echo "$(date -Is) selected $TOTAL: ${PIDS[*]}" | tee -a "$LOG"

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
run_one() {
  local pid=$1 s rc usable el eta
  s=$(date +%s)
  "$PY" -I "$SRC" "$pid" > "$OUT/${pid}.stdout" 2>&1; rc=$?
  ran=$((ran+1)); [ $rc -ne 0 ] && fail=$((fail+1))
  el=$(( $(date +%s) - t0 )); eta=$(( el / ran * (TOTAL - ran) / 60 ))
  usable=$(grep -o '"plan_usable": [a-z]*' "$OUT/$pid/dose_metrics.json" 2>/dev/null | head -1)
  echo "$(date -Is) [$ran/$TOTAL] $pid exit=$rc $(( $(date +%s) - s ))s failures=$fail ETA ${eta} min ${usable}" | tee -a "$LOG"
}

for pid in "${PIDS[@]}"; do
  if [ -f "$OUT/$pid/dose_metrics.json" ]; then ran=$((ran+1)); echo "$pid already done" | tee -a "$LOG"; continue; fi
  need=$(need_gb "$pid")
  if [ "$(avail_gb)" -ge "$need" ]; then run_one "$pid"
  else echo "$(date -Is) $pid deferred: needs ${need} GB, $(avail_gb) GB available" | tee -a "$LOG"; DEFERRED+=("$pid"); fi
done
for pid in "${DEFERRED[@]}"; do
  need=$(need_gb "$pid"); ok=0
  for i in $(seq 1 60); do [ "$(avail_gb)" -ge "$need" ] && { ok=1; break; }; sleep 60; done
  if [ $ok -eq 1 ]; then run_one "$pid"
  else echo "$(date -Is) $pid skipped: still under ${need} GB available after 60 min" | tee -a "$LOG"; SKIPPED+=("$pid"); fi
done
echo "$(date -Is) finished: $TOTAL selected, $fail failed, ${#SKIPPED[@]} skipped for memory: ${SKIPPED[*]:-none}" | tee -a "$LOG"
[ $fail -eq $TOTAL ] && exit 1 || exit 0
