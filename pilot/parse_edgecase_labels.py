"""Per-patient anatomical-variant labels for Prostate-Anatomical-Edge-Cases.

Source: Supplementary Table 2 of Kanwar et al., Phys Imaging Radiat Oncol 2023;25:100413
(doi:10.1016/j.phro.2023.100413), file mmc1.pdf from the Europe PMC supplementary files of PMC9922913.
The table lists ID, cohort label(s) and the clinical prostate, bladder and rectum volumes (cc).
Table IDs run 1..131 without gaps while TCIA patient numbers skip some values (no AEC-021, 032, ...).
Table row k is the k-th patient of the sorted TCIA patient list. The mapping is checked against our own
clinical masks: a row is accepted when at least two of prostate (2 ml), bladder (5 ml) and rectum
(3 ml) agree; otherwise mapping_ok = 0 and the label is not used.

Usage: python -I parse_edgecase_labels.py <mmc1.pdf> <tcia_series_manifest.json> <out.csv> <metrics_dir>
"""
import csv
import json
import re
import sys
from pathlib import Path

import fitz

pdf, manifest, out, metrics_dir = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
doc = fitz.open(pdf)
lines = []
started = False
for page in doc:
    t = page.get_text()
    if not started and "Cohort (2)" not in t:
        continue
    started = True
    lines += [s.strip() for s in t.splitlines() if s.strip()]
num = re.compile(r"^\d+(\.\d+)?$")
rows, i = [], 0
while i < len(lines):
    m = re.match(r"^(\d{1,3})\s+(.*)$", lines[i])
    if m and not num.match(lines[i]) and 1 <= int(m.group(1)) <= 131:
        pid, labels, j = int(m.group(1)), [m.group(2)], i + 1
        while j < len(lines) and not num.match(lines[j]):
            labels.append(lines[j])
            j += 1
        vals = []
        while j < len(lines) and num.match(lines[j]) and len(vals) < 3:
            vals.append(float(lines[j]))
            j += 1
        if len(vals) == 3:
            rows.append({"table_id": pid, "patient": "", "labels": "; ".join(labels),
                         "normal": int(labels[0].lower().startswith("normal")),
                         "prostate_cc": vals[0], "bladder_cc": vals[1], "rectum_cc": vals[2]})
            i = j
            continue
    i += 1
ids = [r["table_id"] for r in rows]
if len(set(ids)) != len(ids):
    raise SystemExit("duplicate IDs parsed; table layout not understood")
print(f"parsed {len(rows)} patients, normal {sum(r['normal'] for r in rows)}")
pids = sorted({s["PatientID"] for s in json.loads(manifest.read_text())})
if len(pids) != len(rows):
    raise SystemExit(f"{len(pids)} patients in the manifest vs {len(rows)} table rows")
rows.sort(key=lambda r: r["table_id"])
for pid, r in zip(pids, rows):
    r["patient"] = pid
checked, bad = 0, []
for r in rows:
    r["mapping_ok"] = ""
    f = metrics_dir / r["patient"] / "metrics.json"
    if f.exists():
        m = json.loads(f.read_text())
        checked += 1
        agree = [abs(m["prostate"]["expert_ml"] - r["prostate_cc"]) <= 2, abs(m["bladder"]["expert_ml"] - r["bladder_cc"]) <= 5,
                 "rectum" in m and abs(m["rectum"]["expert_ml"] - r["rectum_cc"]) <= 3]
        r["mapping_ok"] = int(sum(agree) >= 2)
        if sum(agree) < 3:
            bad.append((r["patient"], sum(agree)))
print(f"mapping checked on {checked} patients; not all three volumes agree: {bad}")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(out)
