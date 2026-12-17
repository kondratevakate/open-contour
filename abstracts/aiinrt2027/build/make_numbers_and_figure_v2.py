"""Numbers and Figure 1 (panels b, c) for the AIinRT 2027 abstract, version 2 (title "Is Dice enough? ...").

Built only from saved run artifacts (read-only); the first version (make_numbers_and_figure.py, numbers.tex,
figure1.png) is left untouched.
  INTER   intermodel-agreement-v1: pairwise Dice and upper/lower end differences, doctor and four models
  SPATIAL prostate-spatial-v1 per_patient.csv: extent and surface differences, doctor vs TotalSegmentator
  SWEEP   prostate-margin-sweep-v1: uniform margin; ANISO prostate-margin-aniso-v1: direction-dependent margin
  BODY    body-size-proxy-v1 and muscle-proxy-v1 summaries (Spearman with the upward difference)
  DOSE    dose-plan-on-model-v2: plan on TotalSegmentator prostate + 7 mm, dose read in the clinical prostate
Medians of per-patient values come with quartiles; the D98 median also with a 95% bootstrap CI
(2000 resamples, seed 0). Outputs: numbers_v2.tex, numbers_v2.json, figure2.png.
Run in the WSL venv: python -I make_numbers_and_figure_v2.py
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

OC = Path("/mnt/c/Projects/data/projects/open-contour")
INTER = OC / "edgecases-intermodel-agreement-v1"
SPATIAL = OC / "edgecases-ts2.18.0-full-prostate-spatial-v1/per_patient.csv"
SWEEP = OC / "edgecases-ts2.18.0-full-prostate-margin-sweep-v1/summary.json"
ANISO = OC / "edgecases-ts2.18.0-full-prostate-margin-aniso-v1/summary.json"
DOSE = OC / "dose-plan-on-model-v2"
OUT = Path(__file__).resolve().parent
RNG = np.random.default_rng(0)
RX_MIN_GY = 57.0  # 95% of the prescribed 60 Gy

inter = [json.loads(f.read_text()) for f in sorted(INTER.glob("Prostate-AEC-*.json"))]
sp = {r["patient"]: r for r in csv.DictReader(open(SPATIAL)) if r["superior_extent_difference_mm"] not in ("", "nan")}
sweep, aniso = json.loads(SWEEP.read_text()), json.loads(ANISO.read_text())
dose = {d["patient"]: d for d in (json.loads(f.read_text()) for f in sorted(DOSE.glob("Prostate-AEC-*/dose_metrics.json")))}
if not all(d["plan"]["plan_usable"] and d["plan"]["zero_dose_share_near_target"] == 0 for d in dose.values()):
    raise SystemExit("a v2 plan is not usable or has zero dose near the target: do not report")


def pair(a, b, key="dice"):
    return np.array([r["pairs"][f"{a}|{b}"][key] for r in inter if f"{a}|{b}" in r["pairs"] and r["pairs"][f"{a}|{b}"][key] is not None], float)


def med(v, d=2):
    return f"{np.median(v):.{d}f}"


def iqr(v, d=0):
    return f"{np.median(v):.{d}f} ({np.percentile(v, 25):.{d}f} to {np.percentile(v, 75):.{d}f})"


pids = sorted(sp)
up = np.array([float(sp[p]["superior_extent_difference_mm"]) for p in pids])
down = np.array([float(sp[p]["inferior_extent_difference_mm"]) for p in pids])
inplane = np.array([np.mean([float(sp[p][f"{d}_surface_median_mm"]) for d in ("anterior", "posterior", "left", "right")]) for p in pids])
ts_ml = np.array([float(sp[p]["model_ml"]) for p in pids])
ratio = np.array([float(sp[p]["clinical_ml"]) / float(sp[p]["model_ml"]) for p in pids])
hyper = np.array(["Prostate hypertrophy" in sp[p]["variant_classes"] for p in pids])
rho_size = spearmanr(ts_ml, up)

dp = sorted(set(dose) & set(sp))
d98 = np.array([dose[p]["clinical_prostate_coverage"]["d98_gy"] for p in dp])
share = np.array([dose[p]["clinical_prostate_coverage"]["share_at_or_above_57gy_pct"] for p in dp])
up_d = np.array([float(sp[p]["superior_extent_difference_mm"]) for p in dp])
rho_dose = spearmanr(up_d, share)
boot = np.median(RNG.choice(d98, size=(2000, d98.size), replace=True), axis=1)
m2m = [pair("totalsegmentator", "cads"), pair("totalsegmentator", "vista3d"), pair("cads", "vista3d")]
m2d = [pair("doctor", m) for m in ("totalsegmentator", "cads", "vista3d")]

S = {
    "n_prostate": len(pids), "n_dose": len(dp),
    "dice_doctor_vs_open_models_medians": [float(np.median(v)) for v in m2d],
    "dice_between_open_models_medians": [float(np.median(v)) for v in m2m],
    "dice_doctor_vs_voxtell_median": float(np.median(pair("doctor", "voxtell"))),
    "volume_ratio_clinical_over_ts": [float(np.percentile(ratio, q)) for q in (50, 25, 75)],
    "up_mm": [float(np.percentile(up, q)) for q in (50, 25, 75, 0, 100)],
    "down_mm": [float(np.percentile(down, q)) for q in (50, 25, 75, 0, 100)],
    "in_plane_surface_mm_median": float(np.median(inplane)),
    "doctor_top_above_cads_gland_mm": float(np.median(pair("doctor", "cads", "upper_end_mm"))),
    "doctor_top_below_cads_gland_plus_sv_mm": float(-np.median(pair("doctor", "cads_sv", "upper_end_mm"))),
    "uniform_margin_best": sweep["grow_model"]["one_margin_for_all"],
    "direction_margin_best": aniso["one_rule_for_all"], "direction_margin_oracle": aniso["oracle_per_patient_median_q1_q3"],
    "spearman_ts_volume_vs_up": [float(rho_size[0]), float(rho_size[1])],
    "up_mm_hypertrophy_vs_rest": [float(np.median(up[hyper])), float(np.median(up[~hyper])), int(hyper.sum()),
                                  float(mannwhitneyu(up[hyper], up[~hyper]).pvalue)],
    "d98_gy": [float(np.percentile(d98, q)) for q in (50, 25, 75, 0, 100)],
    "d98_gy_median_ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
    "n_d98_at_or_above_57": int((d98 >= RX_MIN_GY).sum()),
    "share_at_or_above_57_pct": [float(np.percentile(share, q)) for q in (50, 25, 75)],
    "spearman_up_vs_share_57": [float(rho_dose[0]), float(rho_dose[1])],
}
# Body size and muscle (body-size-proxy-v1, muscle-proxy-v1): largest absolute Spearman rho with the upward difference.
body = json.loads((OC / "edgecases-body-size-proxy-v1/summary.json").read_text())["spearman"]
musc = json.loads((OC / "edgecases-muscle-proxy-v1/summary.json").read_text())["spearman_rho_p"]
S["max_abs_rho_body_or_muscle_vs_up"] = max([abs(v["up_extent_mm"]["all"][0]) for v in body.values()]
                                            + [abs(v["up_extent_mm"][0]) for v in musc.values()])
(OUT / "numbers_v2.json").write_text(json.dumps(S, indent=1))
rng2 = lambda vs: f"{min(np.median(v) for v in vs):.2f} to {max(np.median(v) for v in vs):.2f}"  # noqa: E731
mac = {
    "Nprostate": str(len(pids)), "Ndose": str(len(dp)),
    "DiceDoctorOpen": rng2(m2d), "DiceBetweenOpen": rng2(m2m), "DiceDoctorVoxtell": med(pair("doctor", "voxtell")),
    "VolumeRatio": f"{np.median(ratio):.1f} ({np.percentile(ratio, 25):.1f} to {np.percentile(ratio, 75):.1f})",
    "UpMm": iqr(up), "DownMm": iqr(down), "InPlaneMm": med(inplane, 0),
    "TopAboveGland": med(pair("doctor", "cads", "upper_end_mm"), 0), "TopBelowSV": med(-pair("doctor", "cads_sv", "upper_end_mm"), 0),
    "UniformMm": str(S["uniform_margin_best"]["mm"]), "UniformDice": f"{S['uniform_margin_best']['median_dice']:.2f}",
    "DirectionDice": f"{S['direction_margin_best']['median_q1_q3'][0]:.2f}",
    "RhoSize": f"{rho_size[0]:.2f}", "RhoBodyMax": f"{S['max_abs_rho_body_or_muscle_vs_up']:.2f}", "UpHyper": med(up[hyper], 0), "UpRest": med(up[~hyper], 0),
    "DNinetyEight": f"{np.median(d98):.1f}\\,Gy (95\\% CI~{S['d98_gy_median_ci'][0]:.1f} to {S['d98_gy_median_ci'][1]:.1f})",
    "NcoveredDose": str(S["n_d98_at_or_above_57"]), "ShareCovered": iqr(share), "RhoDose": f"{rho_dose[0]:.2f}".replace("-", "$-$"),
}
(OUT / "numbers_v2.tex").write_text("% generated by make_numbers_and_figure_v2.py; do not edit by hand\n"
                                    + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))

# ---- Figure panels b and c (panel a, the example patient, is example_panel.png of make_example_panel.py).
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(1, 2, figsize=(4.9, 1.95), gridspec_kw={"width_ratios": [1.15, 1]})
DOT = "#555555"
groups = [("TS", m2d[0]), ("CADS", m2d[1]), ("VISTA", m2d[2]), ("TS\nCADS", m2m[0]), ("TS\nVISTA", m2m[1]), ("CADS\nVISTA", m2m[2])]
for i, (_, v) in enumerate(groups):
    ax[0].boxplot(v, positions=[i], widths=0.55, showfliers=False, medianprops={"color": "black"})
    ax[0].scatter(i + RNG.uniform(-0.17, 0.17, v.size), v, s=3, alpha=0.35, color=DOT, lw=0)
ax[0].axvline(2.5, color="grey", lw=0.6, ls=":")
ax[0].set_xticks(range(6), [g for g, _ in groups], fontsize=6)
ax[0].text(1.0, 0.04, "model vs clinician", ha="center", fontsize=6.5)
ax[0].text(4.0, 0.04, "model vs model", ha="center", fontsize=6.5)
ax[0].set_ylim(0, 1)
ax[0].set_ylabel("Prostate Dice")
ax[0].set_title("b  Agreement", loc="left", fontweight="bold", fontsize=8)
ax[1].scatter(up_d, d98, s=7, c=DOT, alpha=0.7, lw=0)
ax[1].axhline(RX_MIN_GY, color="#C00000", lw=0.8, ls=":")
ax[1].text(up_d.max(), RX_MIN_GY + 1.5, "57 Gy", color="#C00000", fontsize=6.5, ha="right")
ax[1].set_ylim(0, 64)
ax[1].set_xlabel("Clinical contour above model (mm)")
ax[1].set_ylabel("Clinical prostate D98 (Gy)")
ax[1].set_title("c  Dose", loc="left", fontweight="bold", fontsize=8)
fig.tight_layout(pad=0.4, w_pad=1.0)
fig.savefig(OUT / "figure2.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
print(json.dumps(S, indent=0))
print(open(OUT / "numbers_v2.tex").read())
