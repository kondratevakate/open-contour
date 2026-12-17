"""Further numbers for the AIinRT 2027 abstract, version 5 (controls asked for by the 2026-11-30 audit).

Adds to numbers_v2.tex and numbers_v4.tex; built only from saved run artifacts (read-only):
  open-models-v1           TotalSegmentator: markers within N mm of the contour (saved signed distance of the
                           marker center <= N; the contour is not re-rasterized)
  ...-markers-v3           markers inside VISTA3D after closing holes of 5 mm (post hoc)
  margin-sweep-v1          volume ratio of the TotalSegmentator contour grown by 5 mm
  clinical-rule-v1         guideline-style rule on TotalSegmentator; 3 mm rim alone on CADS
  open-models-v1           Dice with the clinical contour by the same group column (post hoc)
  prostate-spatial-v1      median cranial and caudal difference; dose-plan-on-model-v2 median share at 57 Gy or more
  dose-plan-on-model-v2    D98 by the group column of prostate-spatial-v1; Spearman of D98 with the cranial difference
  dose-pilot-v2            control: the same plan on the clinical contour plus 7 mm, D98 of the clinical prostate
  margin-sweep-v1, margin-aniso-v1  repeated 5-fold cross-validation (200 repeats, seed 0): the margin is chosen by
                           the training median Dice and scored on held-out patients; mean of the held-out medians
Output: numbers_v5.tex, numbers_v5.json. Run in the WSL venv: python -I make_numbers_v5.py
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

OC = Path("/mnt/c/Projects/data/projects/open-contour")
OUT = Path(__file__).resolve().parent
read = lambda p: json.loads(p.read_text())  # noqa: E731

om = [read(f) for f in sorted((OC / "edgecases-open-models-v1").glob("Prostate-AEC-*.json"))]
met = [r for r in om if "models" in r and r["metal_objects"] >= 2 and not r["seed_patient"]]
d = np.array([x for r in met for x in r["models"]["totalsegmentator"]["v2_object_signed_dist_mm"]], float)
v3 = read(OC / "edgecases-open-models-v1-markers-v3/summary.json")["markers_excluding_seeds"]["contours"]
sweep = read(OC / "edgecases-ts2.18.0-full-prostate-margin-sweep-v1/summary.json")["grow_model"]
rule = read(OC / "edgecases-clinical-rule-v1/summary.json")
sp = {r["patient"]: r for r in csv.DictReader(open(OC / "edgecases-ts2.18.0-full-prostate-spatial-v1/per_patient.csv"))
      if r["superior_extent_difference_mm"] not in ("", "nan")}
dose = {f.parent.name: read(f)["clinical_prostate_coverage"] for f in (OC / "dose-plan-on-model-v2").glob("Prostate-AEC-*/dose_metrics.json")}
ps = sorted(p for p in dose if p in sp)
grp = lambda g: np.array([dose[p]["d98_gy"] for p in ps if sp[p]["group"] == g])  # noqa: E731
rho = spearmanr([float(sp[p]["superior_extent_difference_mm"]) for p in ps], [dose[p]["d98_gy"] for p in ps])
S = {"ts_missed": int((d > 0).sum()), "ts_missed_within_5mm_share": float(((d > 0) & (d <= 5)).sum() / (d > 0).sum()),
     "ts_grown5_markers_share": float((d <= 5).mean()), "ts_grown5_volume_ratio": sweep["median_volume_ratio_by_mm"]["5"],
     "ts_closed_share": v3["totalsegmentator"]["pooled_object_share"],
     "vista_closed_share": v3["vista3d"]["pooled_object_share"], "rule_ts_estro": rule["ts"]["presets"]["estro_intermediate"]["median"],
     "rim_only_cads": rule["cads"]["median_dice_by_rule_L_R"]["0,3"], "n_normal": int(grp("normal").size), "n_variant": int(grp("variant").size),
     "d98_normal": float(np.median(grp("normal"))), "d98_variant": float(np.median(grp("variant"))), "rho_up_d98": float(rho[0])}
dice_by = lambda g: [float(np.median([r["models"][m]["dice"] for r in om if r["patient"] in sp and sp[r["patient"]]["group"] == g]))  # noqa: E731
                     for m in ("totalsegmentator", "cads", "vista3d")]
S |= {"dice_normal": dice_by("normal"), "dice_variant": dice_by("variant"),
      "n_dice_normal": sum(r["patient"] in sp and sp[r["patient"]]["group"] == "normal" for r in om),
      "n_dice_variant": sum(r["patient"] in sp and sp[r["patient"]]["group"] == "variant" for r in om),
      "up_median": float(np.median([float(r["superior_extent_difference_mm"]) for r in sp.values()])),
      "down_median": float(np.median([float(r["inferior_extent_difference_mm"]) for r in sp.values()])),
      "share57_median": float(np.median([dose[p]["share_at_or_above_57gy_pct"] for p in ps]))}
ctl = [read(f)["structures"]["clinical_prostate"]["d98_gy"] for f in (OC / "dose-pilot-v2").glob("Prostate-AEC-*/dose_metrics.json")]
if len(ctl) != len(dose):
    raise SystemExit("control and model plans cover different numbers of patients: do not report")
S |= {"control_d98_median": float(np.median(ctl)), "control_d98_min": float(min(ctl)), "n_control": len(ctl)}


def cross_validated(folder, key, dice_of):
    rows = [r[key] for r in map(read, sorted((OC / folder).glob("Prostate-AEC-*.json"))) if r.get(key)]  # no entry: empty contour
    if len(rows) != 130:
        raise SystemExit(f"{folder}: expected 130 patients with a clinical contour, got {len(rows)}")
    margins = sorted(set.intersection(*[set(r) for r in rows]))
    m = np.array([[dice_of(r[k]) for k in margins] for r in rows], float)
    rng, medians = np.random.default_rng(0), []
    for _ in range(200):
        order, held_out = rng.permutation(len(m)), np.empty(len(m))
        for test in np.array_split(order, 5):
            train = np.setdiff1d(order, test)
            held_out[test] = m[test, int(np.argmax(np.median(m[train], axis=0)))]
        medians.append(float(np.median(held_out)))
    return {"n": len(m), "mean": float(np.mean(medians)), "min": min(medians), "max": max(medians)}


S["cv_one_margin"] = cross_validated("edgecases-ts2.18.0-full-prostate-margin-sweep-v1", "grow_model", lambda x: x["dice"])
S["cv_separate_margins"] = cross_validated("edgecases-ts2.18.0-full-prostate-margin-aniso-v1", "dice", float)
(OUT / "numbers_v5.json").write_text(json.dumps(S, indent=1))
mac = {"MissedWithinFive": f"{100 * S['ts_missed_within_5mm_share']:.0f}", "MarkersGrownFive": f"{100 * S['ts_grown5_markers_share']:.0f}",
       "MarkersTSClosed": f"{100 * S['ts_closed_share']:.0f}",
       "MarkersVistaClosed": f"{100 * S['vista_closed_share']:.0f}", "RuleTS": f"{S['rule_ts_estro']:.2f}", "RimCADS": f"{S['rim_only_cads']:.2f}",
       "Nnormaldose": str(S["n_normal"]), "Nvariantdose": str(S["n_variant"]), "DNormal": f"{S['d98_normal']:.0f}", "DVariant": f"{S['d98_variant']:.0f}",
       "RhoDninety": f"{S['rho_up_d98']:.2f}".replace("-", "$-$"),
       "DiceNormal": f"{min(S['dice_normal']):.2f} to {max(S['dice_normal']):.2f}", "DiceVariant": f"{min(S['dice_variant']):.2f} to {max(S['dice_variant']):.2f}",
       "NdiceNormal": str(S["n_dice_normal"]), "NdiceVariant": str(S["n_dice_variant"]),
       "UpMedian": f"{S['up_median']:.0f}", "DownMedian": f"{S['down_median']:.0f}", "ShareMedian": f"{S['share57_median']:.0f}",
       "ControlDNinetyEight": f"{S['control_d98_median']:.1f}",
       "CVOneMargin": f"{S['cv_one_margin']['mean']:.2f}", "CVSeparateMargins": f"{S['cv_separate_margins']['mean']:.2f}"}
bs = chr(92)
(OUT / "numbers_v5.tex").write_text("% generated by make_numbers_v5.py; do not edit by hand\n" + "".join(f"{bs}newcommand{{{bs}{k}}}{{{v}}}\n" for k, v in mac.items()))
print(json.dumps(S))
