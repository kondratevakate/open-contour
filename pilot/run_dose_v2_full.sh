#!/usr/bin/env bash
# Full run of the v2 dose methods (body contour added), one patient after another:
#   pass 1: dose_plan_on_model_v2.py -> dose-plan-on-model-v2 (frozen primary measure: D98 of the doctor's prostate)
#   pass 2: dose_pilot_v2.py         -> dose-pilot-v2
# Selection rules are those of the v1 runs, fixed before any result (metrics v2 files):
#   pass 1: clinical and model prostate both non-empty;
#   pass 2: clinical prostate, rectum and bladder all non-empty.
# Patients without a rectum contour exit non-zero in pass 1 by design (no plan can be made); they are counted
# as failures in the log and listed by the summary, not hidden.
# Resumable: a patient with dose_metrics.json is skipped. The v1 folders are never written.
# Memory (measured 2026-11-29 with the body contour): 10.2 GB peak for a 1024 x 1024 CT, 4.5 GB for 512 x 512.
# Before each patient the runner waits up to 10 min for 11 GB (1024) or 5 GB (512) to be available ("available"
# lags after a big process exits); a patient that still does not fit is skipped and logged.
# Usage (WSL): bash run_dose_v2_full.sh
set -u
PY=$HOME/venvs/pyradplan/bin/python
HERE=/mnt/c/Projects/02_academia/studies/pelvic-case-retrieval/pilot
ROOT=/mnt/c/Projects/data/projects/open-contour
V2=$ROOT/edgecases-ts2.18.0-full-metrics-v2
DL=/mnt/c/Projects/data/datasets/imaging/prostate-anatomical-edge-cases/version-unverified/downloads
LOG=$ROOT/dose-v2-full_$(date +%Y%m%d_%H%M).log

select_pids() {  # $1 = plan | pilot
  "$PY" -I -c "
import json, glob, os
for f in sorted(glob.glob('$V2/Prostate-AEC-*.json')):
    m = json.load(open(f))
    if '$1' == 'plan':
        ok = m['prostate']['clinical_ml'] > 0 and m['prostate']['model_ml'] > 0
    else:
        ok = m['prostate']['clinical_ml'] > 0 and 'rectum_docslices' in m and m['bladder']['clinical_ml'] > 0
    if ok:
        print(os.path.basename(f)[:-5])"
}
need_gb() {
  local rows
  rows=$("$PY" -I -c "
import zipfile, io, pydicom
z = zipfile.ZipFile('$DL/$1_CT.zip')
n = [x for x in z.namelist() if x.endswith('.dcm')][0]
print(pydicom.dcmread(io.BytesIO(z.read(n)), stop_before_pixels=True).Rows)")
  [ "${rows:-1024}" -ge 1024 ] && echo 11 || echo 5
}
avail_gb() { free -g | awk '/Mem:/{print $7}'; }

mapfile -t PLAN < <(select_pids plan)
mapfile -t PILOT < <(select_pids pilot)
TOTAL=$(( ${#PLAN[@]} + ${#PILOT[@]} ))
echo "$(date -Is) selected: ${#PLAN[@]} plan-on-model, ${#PILOT[@]} dose-pilot, $TOTAL runs" | tee -a "$LOG"

n=0; ran=0; fail=0; skipped=0; t0=$(date +%s)
run_pass() {  # script, folder, patients...
  local script=$1 out=$ROOT/$2 pid need i s rc el eta
  shift 2; mkdir -p "$out"
  for pid in "$@"; do
    n=$((n+1))
    [ -f "$out/$pid/dose_metrics.json" ] && continue
    need=$(need_gb "$pid")
    for i in $(seq 1 60); do [ "$(avail_gb)" -ge "$need" ] && break; sleep 10; done
    if [ "$(avail_gb)" -lt "$need" ]; then
      skipped=$((skipped+1))
      echo "$(date -Is) [$n/$TOTAL] $script $pid skipped: under ${need} GB available after 10 min" | tee -a "$LOG"; continue
    fi
    s=$(date +%s)
    /usr/bin/time -f "peak_kb=%M" "$PY" -I "$HERE/$script" "$pid" > "$out/$pid.stdout" 2>&1; rc=$?
    ran=$((ran+1)); [ $rc -ne 0 ] && fail=$((fail+1))
    el=$(( $(date +%s) - t0 )); eta=$(( el / ran * (TOTAL - n) / 60 ))
    echo "$(date -Is) [$n/$TOTAL] $script $pid exit=$rc $(( $(date +%s) - s ))s $(grep -o 'peak_kb=[0-9]*' "$out/$pid.stdout") failures=$fail skipped=$skipped ETA ${eta} min" | tee -a "$LOG"
  done
}
run_pass dose_plan_on_model_v2.py dose-plan-on-model-v2 "${PLAN[@]}"
run_pass dose_pilot_v2.py dose-pilot-v2 "${PILOT[@]}"
echo "$(date -Is) finished: $TOTAL selected, $ran run, $fail failed, $skipped skipped for memory" | tee -a "$LOG"
[ $fail -eq 0 ] && [ $skipped -eq 0 ]
