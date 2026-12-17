#!/usr/bin/env bash
# Smoke test of the v2 dose methods (body contour added) on a few patients, one run after another.
# Prostate-AEC-101 is the control: the only patient whose RTSTRUCT already holds a BODY structure.
# Measured peak with the body contour: 10.2 GB for a 1024 x 1024 CT, 4.5 GB for 512 x 512. A run is skipped
# and logged if less than 11 GB is available.
# Usage (WSL): bash run_dose_v2_smoke.sh Prostate-AEC-101 Prostate-AEC-002 ...
set -u
PY=$HOME/venvs/pyradplan/bin/python
HERE=/mnt/c/Projects/02_academia/studies/pelvic-case-retrieval/pilot
ROOT=/mnt/c/Projects/data/projects/open-contour
LOG=$ROOT/dose-v2-smoke_$(date +%Y%m%d_%H%M).log
fail=0; n=0; total=$(( $# * 2 ))
for pid in "$@"; do
  for pair in "dose_plan_on_model_v2.py dose-plan-on-model-v2" "dose_pilot_v2.py dose-pilot-v2"; do
    read -r script folder <<< "$pair"; out=$ROOT/$folder
    n=$((n+1)); mkdir -p "$out"
    if [ "$(free -g | awk '/Mem:/{print $7}')" -lt 11 ]; then
      echo "$(date -Is) [$n/$total] $script $pid skipped: under 11 GB available" | tee -a "$LOG"; fail=$((fail+1)); continue
    fi
    s=$(date +%s)
    /usr/bin/time -f "peak_kb=%M" "$PY" -I "$HERE/$script" "$pid" > "$out/$pid.stdout" 2>&1; rc=$?
    [ $rc -ne 0 ] && fail=$((fail+1))
    echo "$(date -Is) [$n/$total] $script $pid exit=$rc $(( $(date +%s) - s ))s $(grep -o 'peak_kb=[0-9]*' "$out/$pid.stdout") failures=$fail" | tee -a "$LOG"
  done
done
echo "$(date -Is) finished: $n runs, $fail failed or skipped" | tee -a "$LOG"
[ $fail -eq 0 ]
