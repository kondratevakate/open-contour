#!/usr/bin/env bash
# Run one rectum rule on every case of the full run that already has metrics.json.
# Usage: run_rectum_rule_done.sh <bone-v1|prostate-v1> <label>     (both arguments required)
set -u
rule="${1:?rule name required}"
label="${2:?output label required}"
source ~/venvs/ts218/bin/activate
base=/mnt/c/Projects/data/projects/open-contour
cd "$base/edgecases-ts2.18.0-full" || exit 2
pids=$(ls -d Prostate-AEC-*/metrics.json | cut -d/ -f1)
[ -n "$pids" ] || { echo "no finished cases found"; exit 2; }
python -I "$(dirname "$0")/qc_rectum_rule.py" "$rule" "$base/edgecases-ts2.18.0-full-rectum-$rule/$label" $pids
rc=$?
echo "worker_exit=$rc"
exit $rc
