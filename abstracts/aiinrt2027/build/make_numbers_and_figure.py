"""Numbers and Figure 1 for the AIinRT 2027 abstract, built only from saved run artifacts.

Inputs (read-only):
  V2   = metrics v2 per patient (pilot/case_metrics_v2.py): Dice, HD95, volumes, both rectum rules
  LAB  = per-patient variant labels (pilot/parse_edgecase_labels.py, from Kanwar 2023 Supplementary Table 2)
  RS   = Edge-Cases RTSTRUCT zips (clinical contour extents)
  WORD = WORD label geometry (all 150 label volumes): rectum_geometry.json
Medians come with a 95% bootstrap CI over patients (2000 resamples, seed 0).
Outputs: numbers.tex (LaTeX macros used by main.tex), numbers.json (same values, with n), figure1.png.
Run in the WSL venv: python -I make_numbers_and_figure.py
"""
import csv
import json
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA = Path("/mnt/c/Projects/data")
V2 = DATA / "projects/open-contour/edgecases-ts2.18.0-full-metrics-v2"
LAB = DATA / "datasets/imaging/prostate-anatomical-edge-cases/version-unverified/metadata/edge_case_labels_kanwar2023.csv"
RS = DATA / "datasets/imaging/prostate-anatomical-edge-cases/version-unverified/downloads"
WORD = DATA / "datasets/imaging/word-abdominal-organ/v0.1.0/derived/label-geometry-v1/rectum_geometry.json"
OUT = Path(__file__).resolve().parent
RNG = np.random.default_rng(0)


def q(v):
    v = [x for x in v if x is not None]
    a = st.quantiles(v, n=4)
    boot = np.median(RNG.choice(np.array(v), size=(2000, len(v)), replace=True), axis=1)
    return {"n": len(v), "median": a[1], "q1": a[0], "q3": a[2], "min": min(v), "max": max(v),
            "ci_lo": float(np.percentile(boot, 2.5)), "ci_hi": float(np.percentile(boot, 97.5))}


# ---- Edge-Cases cohort: every patient with metrics v2
cases = sorted(p.stem for p in V2.glob("Prostate-AEC-*.json"))
M = {c: json.loads((V2 / f"{c}.json").read_text()) for c in cases}
lab = {r["patient"]: r for r in csv.DictReader(open(LAB, encoding="utf-8")) if r["patient"]}
group = {c: ("normal" if lab[c]["normal"] == "1" else "variant") for c in cases
         if c in lab and lab[c]["mapping_ok"] == "1"}
rect = [c for c in cases if "rectum_docslices" in M[c]]
# public cases with an empty clinical prostate contour count for bladder and rectum only
pros = [c for c in cases if M[c]["prostate"]["clinical_ml"] > 0]
get = lambda k, f, cs: [M[c][k][f] for c in cs]
S = {"ec_cases": len(cases), "ec_cases_with_rectum": len(rect), "ec_cases_with_prostate": len(pros),
     "n_normal": sum(g == "normal" for g in group.values()), "n_variant": sum(g == "variant" for g in group.values()),
     "n_unlabelled": len(cases) - len(group)}
for k, cs_ in (("bladder", cases), ("prostate", pros)):
    S[f"dice_{k}"] = q(get(k, "dice", cs_))
    S[f"hd95_{k}"] = q(get(k, "hd95_mm", cs_))
for k in ("rectum_docslices", "rectum_prostate_v1"):
    S[f"dice_{k}"] = q(get(k, "dice", rect))
    S[f"hd95_{k}"] = q(get(k, "hd95_mm", rect))
S["prostate_ratio"] = q([M[c]["prostate"]["clinical_ml"] / M[c]["prostate"]["model_ml"] for c in pros])
for g in ("normal", "variant"):
    cs = [c for c in pros if group.get(c) == g]
    S[f"dice_prostate_{g}"] = q(get("prostate", "dice", cs))
    S[f"prostate_ratio_{g}"] = q([M[c]["prostate"]["clinical_ml"] / M[c]["prostate"]["model_ml"] for c in cs])
    S[f"dice_rectum_docslices_{g}"] = q(get("rectum_docslices", "dice", [c for c in cs if c in rect]))
S["ec_clinical_rectum_length_mm"] = q([M[c]["rectum_clinical_length_mm"] for c in rect])
word = [r for r in json.loads(WORD.read_text()) if "len_mm" in r]
S["word_clinical_rectum_length_mm"] = q([r["len_mm"] for r in word])
S["word_cases_with_rectum"] = len(word)
(OUT / "numbers.json").write_text(json.dumps(S, indent=1))


def ci(s, d=2):
    return f"{s['median']:.{d}f} (95\\% CI~{s['ci_lo']:.{d}f} to {s['ci_hi']:.{d}f})"


def iqr(s, d=0):
    return f"{s['median']:.{d}f} ({s['q1']:.{d}f} to {s['q3']:.{d}f})"


mac = {
    "NcasesEC": str(S["ec_cases"]), "NrectumEC": str(S["ec_cases_with_rectum"]), "NprostateEC": str(S["ec_cases_with_prostate"]),
    "Nnormal": str(S["n_normal"]), "Nvariant": str(S["n_variant"]),
    "DiceBladder": ci(S["dice_bladder"]), "HDBladder": f"{S['hd95_bladder']['median']:.1f}",
    "DiceProstate": ci(S["dice_prostate"]), "HDProstate": f"{S['hd95_prostate']['median']:.1f}",
    "DiceRectumDoc": ci(S["dice_rectum_docslices"]), "HDRectumDoc": f"{S['hd95_rectum_docslices']['median']:.1f}",
    "DiceRectumOwn": ci(S["dice_rectum_prostate_v1"]), "HDRectumOwn": f"{S['hd95_rectum_prostate_v1']['median']:.1f}",
    "ProstateRatio": f"{S['prostate_ratio']['median']:.1f} ({S['prostate_ratio']['q1']:.1f} to {S['prostate_ratio']['q3']:.1f})",
    "RatioNormal": f"{S['prostate_ratio_normal']['median']:.1f}", "RatioVariant": f"{S['prostate_ratio_variant']['median']:.1f}",
    "DiceProstateNormal": f"{S['dice_prostate_normal']['median']:.2f}", "DiceProstateVariant": f"{S['dice_prostate_variant']['median']:.2f}",
    "DiceRectumNormal": f"{S['dice_rectum_docslices_normal']['median']:.2f}", "DiceRectumVariant": f"{S['dice_rectum_docslices_variant']['median']:.2f}",
    "LenECdoc": iqr(S["ec_clinical_rectum_length_mm"]), "LenWORD": iqr(S["word_clinical_rectum_length_mm"]),
    "NlenWORD": str(S["word_cases_with_rectum"]),
}
# ---- Published commercial deep learning tool on the same patients (Kanwar 2023, supplement), paired with ours.
# Saved artifact of pilot/external_comparator_v1.py (journal-version branch), run on all 131 patients of 2026-11-23 (journal branch a5b6fe1); n is its own.
COMP = DATA / "projects/open-contour/edgecases-ts2.18.0-full-external-comparator-v1-131/summary.json"
paired = json.loads(COMP.read_text())["paired"]


def pair(key, d=2):
    p = paired[key]
    f = lambda t: f"{t[0]:.{d}f} (95\\% CI~{t[1]:.{d}f} to {t[2]:.{d}f})"
    return str(p["n"]), f(p["ours_median_ci"]), f(p["published_median_ci"])


n_dl, ts_p, dl_p = pair("TS prostate vs DL prostate / dice")
_, ts_b, dl_b = pair("TS bladder vs DL bladder / dice")
# Medians only in the one-page abstract; the intervals stay in numbers.json.
mac.update({"NpairedDL": n_dl, "DiceProstatePairedOpen": ts_p.split(" (")[0], "DiceProstatePairedDL": dl_p.split(" (")[0],
            "DiceBladderPairedOpen": ts_b.split(" (")[0], "DiceBladderPairedDL": dl_b.split(" (")[0]})
S["paired_with_published_dl_tool"] = {k: paired[k] for k in ("TS prostate vs DL prostate / dice", "TS bladder vs DL bladder / dice")}
(OUT / "numbers.json").write_text(json.dumps(S, indent=1))
(OUT / "numbers.tex").write_text("% generated by make_numbers_and_figure.py; do not edit by hand\n"
                                 + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
ext_rect = [M[c]["rectum_clinical_length_mm"] for c in rect]
word_len = [r["len_mm"] for r in word]
dice = {"bladder": get("bladder", "dice", cases), "prostate": get("prostate", "dice", cases),
        "rectum": get("rectum_docslices", "dice", rect)}
dice_cases = {"bladder": cases, "prostate": cases, "rectum": rect}

# ---- Figure 1 panels b and c (panel a, one example patient, is make_example_panel.py):
# (b) prostate volume clinical vs model, (c) rectum length in planning vs RTOG-based contours.
# Dots are neutral grey: orange and blue are reserved for clinical and model contours in panel a.
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(1, 2, figsize=(4.6, 1.95))
rng = np.random.default_rng(0)
DOT = "#555555"
ev = np.array([M[c]["prostate"]["clinical_ml"] for c in pros])
tv = np.array([M[c]["prostate"]["model_ml"] for c in pros])
lim = max(ev.max(), tv.max()) * 1.05
ax[0].scatter(tv, ev, s=8, c=DOT, alpha=0.7, lw=0)
xs = np.array([0, lim])
ax[0].plot(xs, xs, color="grey", lw=0.8, ls="--")
ax[0].plot(xs / 2, xs, color="#C00000", lw=0.8, ls=":")
ax[0].text(lim * 0.48, lim * 0.30, "same volume\n(clinical = model)", color="grey", fontsize=6.5)
ax[0].text(lim * 0.53, lim * 0.99, "clinical =\n2 x model", color="#C00000", fontsize=6.5, va="top")
ax[0].set_xlim(0, lim)
ax[0].set_ylim(0, lim)
ax[0].set_xlabel("Model prostate (ml)")
ax[0].set_ylabel("Clinical prostate (ml)")
ax[0].set_title("b  Prostate volume", loc="left", fontweight="bold", fontsize=8)

for i, v in enumerate((ext_rect, word_len)):
    v = np.array(v)
    ax[1].boxplot(v, positions=[i], widths=0.5, showfliers=False, medianprops={"color": "black"})
    ax[1].scatter(i + rng.uniform(-0.15, 0.15, v.size), v, s=6, alpha=0.5, color=DOT, lw=0)
ax[1].set_xticks([0, 1], [f"planning\nn={len(ext_rect)}", f"RTOG\nn={len(word_len)}"])
ax[1].set_ylabel("Rectum length (mm)")
ax[1].set_ylim(0, 160)
ax[1].set_title("c  Rectum length", loc="left", fontweight="bold", fontsize=8)
fig.tight_layout(pad=0.4, w_pad=1.0)
fig.savefig(OUT / "figure1.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
print(json.dumps({k: (v if not isinstance(v, dict) else {kk: round(vv, 3) for kk, vv in v.items() if isinstance(vv, (int, float))}) for k, v in S.items()}, indent=0))
