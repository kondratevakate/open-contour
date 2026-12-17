"""QC panels for prostate-clinical-style-v1: one row per patient, the same layout for everyone.

Per patient: the axial slice and the sagittal plane through the centre of the clinical prostate, with
  orange solid  = clinical "Prostate",
  blue solid    = model prostate as is,
  blue dashed   = model prostate grown by 7 mm.
The title gives Dice as is and with the margin, and the two volumes. Panels are saved one PNG per patient
and joined into sheets of 12 patients. Order: patient ID. A patient whose panel fails is listed, not dropped.

Usage (WSL venv): python -I qc_prostate_clinical_style.py            all patients, resumable
                  python -I qc_prostate_clinical_style.py <pid> ...  selected patients, one sheet "selected"
"""
import json
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves the script folder off sys.path
import prostate_clinical_style_v1 as M  # noqa: E402

QC = M.OUT / "qc"
QC.mkdir(parents=True, exist_ok=True)
PER_SHEET = 12


def panel(pid):
    keep = {}
    r = M.one_case(pid, keep=keep)
    if "skipped" in r:
        return r["skipped"]
    ct, e, t, g, sp = keep["ct"], keep["clinical"], keep["model"], keep["grown"], keep["spacing"]
    zc, rc, cc = (int(round(v)) for v in np.argwhere(e).mean(0))
    fig, ax = plt.subplots(1, 2, figsize=(5.2, 2.7))
    views = ((ct[zc], e[zc], t[zc], g[zc], sp[1] / sp[2], "axial"),
             (ct[:, :, cc][::-1], e[:, :, cc][::-1], t[:, :, cc][::-1], g[:, :, cc][::-1], sp[0] / sp[1], "sagittal"))
    for a, (im, me, mt, mg, aspect, name) in zip(ax, views):
        a.imshow(im, cmap="gray", vmin=-160, vmax=240, aspect=aspect)
        for m, col, ls in ((me, "#FF8C00", "-"), (mt, "#1E6FD9", "-"), (mg, "#1E6FD9", "--")):
            if m.any():
                a.contour(m, levels=[0.5], colors=[col], linewidths=1.1, linestyles=ls)
        a.set_title(name, fontsize=7)
        a.axis("off")
    fig.suptitle(f"{pid[-7:]}  Dice as is {r['raw']['dice']:.2f}, +7 mm {r['margin7']['dice']:.2f}   "
                 f"doctor {r['clinical_ml']:.0f} ml, model {r['raw']['model_ml']:.0f} ml", fontsize=7.5, y=0.99)
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.93))
    fig.savefig(QC / f"{pid}.png", dpi=110)
    plt.close(fig)
    return None


def sheet(pids, name):
    have = [p for p in pids if (QC / f"{p}.png").exists()]
    if not have:
        return
    rows = int(np.ceil(len(have) / 3))
    fig, ax = plt.subplots(rows, 3, figsize=(15.6, 2.75 * rows), squeeze=False)
    for a in ax.ravel():
        a.axis("off")
    for a, p in zip(ax.ravel(), have):
        a.imshow(plt.imread(QC / f"{p}.png"))
    fig.suptitle("Prostate: orange = doctor, blue = model as is, dashed blue = model + 7 mm", fontsize=11)
    fig.tight_layout(pad=0.2, rect=(0, 0, 1, 0.98))
    fig.savefig(QC / f"sheet_{name}.png", dpi=110)
    plt.close(fig)
    print("sheet", QC / f"sheet_{name}.png", len(have), "patients", flush=True)


if __name__ == "__main__":
    sel = sys.argv[1:]
    pids = sel or sorted(p.stem for p in M.OUT.glob("Prostate-AEC-*.json"))
    todo = [p for p in pids if sel or not (QC / f"{p}.png").exists()]
    notes, t0 = {}, time.time()
    for i, pid in enumerate(todo, 1):
        try:
            why = panel(pid)
        except Exception as ex:  # listed, run continues
            why = f"FAILED: {ex}"
        if why:
            notes[pid] = why
        eta = (time.time() - t0) / i * (len(todo) - i) / 60
        print(f"[{i}/{len(todo)}] {pid} ETA {eta:.0f} min {why or ''}", flush=True)
    if sel:
        sheet(pids, "selected")
    else:
        for k in range(0, len(pids), PER_SHEET):
            sheet(pids[k:k + PER_SHEET], f"{k // PER_SHEET + 1:02d}")
    (QC / ("notes_selected.json" if sel else "notes.json")).write_text(json.dumps(notes, indent=1))
    print("finished; no panel for:", notes or "none", flush=True)
