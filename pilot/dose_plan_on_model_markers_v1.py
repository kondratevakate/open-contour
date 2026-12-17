"""Do the implanted markers get the prescribed dose when the plan is made on the model's prostate?
(method dose-plan-on-model-markers-v1)

Why: dose-plan-on-model-v1 showed that a plan made on the model prostate + 7 mm leaves part of the DOCTOR's
prostate below 57 Gy. That alone does not say the gland is under-dosed, because it is not established
whose contour is closer to the gland. Markers and seeds sit inside the gland, so their dose is a check
that depends on neither contour.

Rules fixed on 2026-11-29, before any result was seen:
  - the plan is exactly that of dose-plan-on-model-v1 (its main() is called unchanged);
  - marker voxels are defined exactly as in prostate-markers-v1: CT voxels of 2000 HU or more within the
    clinical prostate grown by 7 mm or within the model prostate grown by 7 mm;
  - per patient: number of marker voxels and the share of them at 57 Gy or more (95% of 60 Gy);
    patients with fewer than 5 marker voxels are counted and left out of the shares;
  - primary measure: the per-patient share of marker voxels at 57 Gy or more (median, and the number of
    patients below 100% and below 90%); the pooled share over all marker voxels is secondary;
  - reference: under the doctor's own plan the doctor's prostate is at 57 Gy or more in 100% of its volume
    in every patient (dose-pilot-v1), so markers inside the doctor's contour are covered there by
    construction; markers outside it are reported separately;
  - limits carried over: the threshold also passes dense calcifications and prosthesis artefacts; CORRECTION
    2026-11-29: this run has no body contour, so pyRadPlan computed dose only inside the drawn structures
    and the target (everything else is exactly 0 Gy, audit finding F1). A marker outside all structures is
    therefore "below 57 Gy" by construction; the dose results of this method are invalid and are replaced
    by dose-plan-on-model-v2. The marker counts inside each contour are geometry and stay valid.
Also stored for later checks: the dose in a box around both contours (dose_crop.npz, float16, with the
box origin), since the first run kept metrics only.

Output: <DATA>/projects/open-contour/dose-plan-on-model-markers-v1/<pid>/ dose_metrics.json (with a
"markers" block), dose_crop.npz, qc.png, qc_markers.png.
Run in the pyRadPlan venv (WSL): python -I dose_plan_on_model_markers_v1.py Prostate-AEC-002
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves the script folder off sys.path
import dose_plan_on_model_v1 as P  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

OUT = P.V1.DATA / "projects/open-contour/dose-plan-on-model-markers-v1"
HU_MIN, MARGIN_MM, COVER_GY, BOX_MM = 2000.0, P.MARGIN_MM, P.COVER_GY, 25.0


def markers(ctx):
    dose, hu, e, t, sp = ctx["dose"], ctx["ct_hu"], ctx["clinical"], ctx["model"], np.array(ctx["spacing"])
    idx = np.argwhere(e | t)
    pad = np.ceil(BOX_MM / sp).astype(int)
    lo, hi = np.maximum(idx.min(0) - pad, 0), np.minimum(idx.max(0) + pad + 1, e.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    d, h, e, t = dose[sl], hu[sl], e[sl], t[sl]
    region = (ndimage.distance_transform_edt(~e, sampling=sp) <= MARGIN_MM) | \
             (ndimage.distance_transform_edt(~t, sampling=sp) <= MARGIN_MM)
    mk = (h >= HU_MIN) & region
    n = int(mk.sum())
    hot = d >= COVER_GY
    np.savez_compressed(ctx["out"] / "dose_crop.npz", dose=d.astype(np.float16), origin_zyx=lo, spacing_zyx_mm=sp)
    block = {"hu_min": HU_MIN, "marker_voxels": n, "at_or_above_57gy": int((mk & hot).sum()),
             "in_clinical": int((mk & e).sum()), "in_model": int((mk & t).sum()),
             "in_clinical_at_or_above_57gy": int((mk & e & hot).sum()),
             "outside_clinical_at_or_above_57gy": int((mk & ~e & hot).sum()),
             "share_at_or_above_57gy_pct": round(100 * float((mk & hot).sum()) / n, 2) if n else None,
             "min_dose_gy": round(float(d[mk].min()), 2) if n else None}
    if n:
        z = int(np.bincount(np.argwhere(mk)[:, 0]).argmax())
        cy, cx = (int(v) for v in np.argwhere(e | t).mean(0)[1:])
        fig, ax = plt.subplots(figsize=(5.2, 5))
        ax.imshow(h[z], cmap="gray", vmin=-200, vmax=300)
        for m, col in ((e[z], "orange"), (t[z], "#1f77b4")):
            if m.any():
                ax.contour(m, [0.5], colors=col, linewidths=1.1)
        ax.contour(d[z], [COVER_GY], colors="white", linewidths=0.9, linestyles="--")
        yy, xx = np.nonzero(mk[z])
        ok = hot[z][yy, xx]
        ax.scatter(xx[ok], yy[ok], s=14, c="lime", marker="s", linewidths=0)
        ax.scatter(xx[~ok], yy[~ok], s=14, c="red", marker="s", linewidths=0)
        ax.set_xlim(cx - 70, cx + 70)
        ax.set_ylim(cy + 70, cy - 70)
        ax.axis("off")
        ax.set_title(f"{ctx['pid']}: slice with most marker voxels\norange doctor, blue program, dashed 57 Gy; marker voxels "
                     f"green = 57 Gy or more, red = below\nall slices: {block['at_or_above_57gy']} of {n} at 57 Gy or more", fontsize=8)
        fig.tight_layout()
        fig.savefig(ctx["out"] / "qc_markers.png", dpi=120)
        plt.close(fig)
    return {"markers": block, "method_followup": "dose-plan-on-model-markers-v1"}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: dose_plan_on_model_markers_v1.py <patient id>")
    P.main(sys.argv[1], body=False, out_root=OUT, method="dose-plan-on-model-v1", extra=markers)
