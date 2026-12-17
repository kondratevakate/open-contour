"""Additional numbers for the AIinRT 2027 abstract, version 4 (storyline: markers, dose, seminal vesicles, rule).

Adds to numbers_v2.tex (make_numbers_and_figure_v2.py); built only from saved run artifacts (read-only):
  open-models-v1 per-patient files   implanted markers: metal objects (connected components of CT voxels of
                                     2000 HU or more near the prostate), an object is inside a contour when its
                                     centroid voxel is; patients with at least 2 objects, seed patients excluded
  dose-plan-on-model-v2              share of the clinical prostate at 57 Gy or more, D98
  prostate-spatial-v1 per_patient    model prostate volume, hypertrophy label
  body-size-proxy-v1, muscle-proxy-v1  body and muscle cross-section
  clinical-rule-v1 summary           seminal vesicles inside the clinical contour; guideline-style rule
Output: numbers_v4.tex, numbers_v4.json. Run in the WSL venv: python -I make_numbers_v4.py
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

OC = Path("/mnt/c/Projects/data/projects/open-contour")
OUT = Path(__file__).resolve().parent

om = [json.loads(f.read_text()) for f in sorted((OC / "edgecases-open-models-v1").glob("Prostate-AEC-*.json"))]
met = [r for r in om if "models" in r and r["metal_objects"] >= 2 and not r["seed_patient"]]
inside = {m: [x for r in met for x in r["models"][m]["v2_object_inside"]] for m in ("clinical", "totalsegmentator", "vista3d", "voxtell")}
ts_out = np.array([x for r in met for x in r["models"]["totalsegmentator"]["v2_object_signed_dist_mm"] if x is not None and x > 0])
all_in = {m: sum(all(r["models"][m]["v2_object_inside"]) for r in met) for m in inside}

sp = {r["patient"]: r for r in csv.DictReader(open(OC / "edgecases-ts2.18.0-full-prostate-spatial-v1/per_patient.csv"))
      if r["superior_extent_difference_mm"] not in ("", "nan")}
dose = {d["patient"]: d for d in (json.loads(f.read_text()) for f in sorted((OC / "dose-plan-on-model-v2").glob("Prostate-AEC-*/dose_metrics.json")))}
body = {p.stem: json.loads(p.read_text()) for p in (OC / "edgecases-body-size-proxy-v1").glob("Prostate-AEC-*.json")}
musc = {p.stem: json.loads(p.read_text()) for p in (OC / "edgecases-muscle-proxy-v1").glob("Prostate-AEC-*.json")}
dp = sorted(p for p in dose if p in sp and "body_area_cm2" in body.get(p, {}) and "muscle_area_cm2" in musc.get(p, {}))
share = np.array([dose[p]["clinical_prostate_coverage"]["share_at_or_above_57gy_pct"] for p in dp])
d98 = np.array([dose[p]["clinical_prostate_coverage"]["d98_gy"] for p in dp])
vol = np.array([float(sp[p]["model_ml"]) for p in dp])
hyp = np.array(["Prostate hypertrophy" in sp[p]["variant_classes"] for p in dp])
rho_vol = spearmanr(vol, share)
rho_body = spearmanr([body[p]["body_area_cm2"] for p in dp], share)
rho_musc = spearmanr([musc[p]["muscle_area_cm2"] for p in dp], share)

rule = json.loads((OC / "edgecases-clinical-rule-v1/summary.json").read_text())
v, c = rule["vesicles"], rule["cads"]

S = {"markers": {"n_patients": len(met), "n_objects": len(inside["clinical"]),
                 "pooled_share_inside": {m: float(np.mean(x)) for m, x in inside.items()},
                 "patients_with_all_inside": all_in,
                 "ts_missed_objects": int(ts_out.size), "ts_missed_distance_mm_median_q1_q3": [float(np.percentile(ts_out, q)) for q in (50, 25, 75)]},
     "dose": {"n": len(dp), "spearman_model_volume_vs_share57": [float(x) for x in rho_vol],
              "spearman_body_area_vs_share57": [float(x) for x in rho_body], "spearman_muscle_area_vs_share57": [float(x) for x in rho_musc],
              "d98_hypertrophy_vs_rest_median": [float(np.median(d98[hyp])), float(np.median(d98[~hyp]))], "n_hypertrophy": int(hyp.sum())},
     "vesicles": v, "rule_on_cads": {"gland_only": c["gland_only"]["median"], "presets": {k: x["median"] for k, x in c["presets"].items()},
                                     "best": c["best_rule"], "oracle_median": c["oracle_per_patient"]["median"]}}
(OUT / "numbers_v4.json").write_text(json.dumps(S, indent=1))
pct = lambda x: f"{100 * x:.0f}"  # noqa: E731
iq = lambda d, n=0: f"{d['median']:.{n}f} ({d['q1']:.{n}f} to {d['q3']:.{n}f})"  # noqa: E731
minus = lambda x: f"{x:.2f}".replace("-", "$-$")  # noqa: E731
mac = {
    "NmarkerPatients": str(len(met)), "NmarkerObjects": str(len(inside["clinical"])),
    "MarkersInClinical": pct(np.mean(inside["clinical"])), "MarkersInTS": pct(np.mean(inside["totalsegmentator"])),
    "MarkersInVista": pct(np.mean(inside["vista3d"])), "MarkersInVoxtell": pct(np.mean(inside["voxtell"])),
    "AllMarkersClinical": str(all_in["clinical"]), "AllMarkersTS": str(all_in["totalsegmentator"]),
    "MissedDistance": f"{np.median(ts_out):.0f} ({np.percentile(ts_out, 25):.0f} to {np.percentile(ts_out, 75):.0f})",
    "RhoVolDose": minus(rho_vol[0]), "RhoBodyDoseMax": f"{max(abs(rho_body[0]), abs(rho_musc[0])):.2f}",
    "DNinetyEightHyper": f"{np.median(d98[hyp]):.0f}", "DNinetyEightRest": f"{np.median(d98[~hyp]):.0f}",
    "SVLength": iq(v["sv_length_mm"]), "SVCovered": iq(v["sv_covered_length_mm"]),
    "SVShare": f"{100 * v['sv_share_inside_clinical']['median']:.0f}",
    "RuleGland": f"{c['gland_only']['median']:.2f}", "RuleRTOG": f"{c['presets']['rtog_10mm']['median']:.2f}",
    "RuleESTRO": f"{c['presets']['estro_intermediate']['median']:.2f}", "RuleESTROHigh": f"{c['presets']['estro_high']['median']:.2f}",
    "RuleOracle": f"{c['oracle_per_patient']['median']:.2f}",
}
bs = chr(92)
(OUT / "numbers_v4.tex").write_text("% generated by make_numbers_v4.py; do not edit by hand\n"
                                    + "".join(f"{bs}newcommand{{{bs}{k}}}{{{val}}}\n" for k, val in mac.items()))
print(json.dumps(S, indent=0))
print(open(OUT / "numbers_v4.tex").read())
