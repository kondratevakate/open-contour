"""Batch run of TotalSegmentator 2.18.0 on all Prostate-Anatomical-Edge-Cases patients (TCIA, CC BY 4.0).

Run inside the WSL venv (~/venvs/ts218):
    python -I run_batch.py [--full] [--limit N]

Per patient: download the CT and RTSTRUCT series zips from the TCIA NBIA v1 API into downloads/
(kept, SHA256 logged), extract to a local temp folder, run TotalSegmentator, build the QC sheet and
metrics with qc_case.py, delete the extracted copy. Resumable: patients with a metrics file are skipped.
Progress (done/total, ETA, exit codes) is printed and appended to progress.tsv in the output folder.
Default is --roi_subset prostate urinary_bladder colon; --full runs the whole "total" task.
"""
import argparse
import hashlib
import json
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# A stalled TCIA connection must fail and be retried, not hang (the run stalled for 9 h on 2026-11-19).
socket.setdefaulttimeout(120)

DATA = Path("/mnt/c/Projects/data")
DS = DATA / "datasets/imaging/prostate-anatomical-edge-cases/version-unverified"
API = "https://services.cancerimagingarchive.net/nbia-api/services/v1/getImage?SeriesInstanceUID="
HERE = Path(__file__).resolve().parent
TMP = Path("/tmp/open-contour-edgecases")

ap = argparse.ArgumentParser()
ap.add_argument("--full", action="store_true")
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()

OUT = DATA / "projects/open-contour" / ("edgecases-ts2.18.0-full" if args.full else "edgecases-ts2.18.0-roi")
OUT.mkdir(parents=True, exist_ok=True)
DL = DS / "downloads"
DL.mkdir(exist_ok=True)

manifest = json.loads((DS / "metadata/tcia_series_manifest.json").read_text())
patients = {}
for s in manifest:
    patients.setdefault(s["PatientID"], {})[s["Modality"]] = s
pids = sorted(patients)
if args.limit:
    pids = pids[: args.limit]


def fetch(pid):
    """Download and verify both zips for one patient; return their paths or raise."""
    paths = {}
    for mod in ("CT", "RTSTRUCT"):
        s = patients[pid][mod]
        z = DL / f"{pid}_{mod}.zip"
        if not (z.exists() and zipfile.is_zipfile(z) and zipfile.ZipFile(z).testzip() is None):
            part = z.with_suffix(".part")
            for attempt in range(3):
                try:
                    urllib.request.urlretrieve(API + s["SeriesInstanceUID"], part)
                    if zipfile.ZipFile(part).testzip() is not None:
                        raise IOError("corrupt zip")
                    part.replace(z)
                    break
                except Exception as e:  # retried, then raised with context
                    if attempt == 2:
                        raise RuntimeError(f"{pid} {mod} download failed: {e}") from e
                    time.sleep(10)
            h = hashlib.sha256(z.read_bytes()).hexdigest()
            with open(DL / "SHA256SUMS.txt", "a") as f:
                f.write(f"{h}  {z.name}\n")
        n = sum(1 for i in zipfile.ZipFile(z).namelist() if i.endswith(".dcm"))
        if mod == "CT" and n != s["ImageCount"]:
            raise RuntimeError(f"{pid} CT has {n} files, manifest says {s['ImageCount']}")
        paths[mod] = z
    return paths


def segmented(p):
    """Segmentation finished earlier (the QC step failed, e.g. a clinical ROI is missing): do not segment again."""
    log = OUT / p / "ts.log"
    return log.exists() and "Saved in" in log.read_text(errors="ignore")


no_metrics = [p for p in pids if not (OUT / p / "metrics.json").exists()]
qc_failed = [p for p in no_metrics if segmented(p)]
todo = [p for p in no_metrics if p not in qc_failed]
print(f"{len(pids) - len(no_metrics)} of {len(pids)} already done; {len(todo)} to run; "
      f"{len(qc_failed)} segmented without metrics (QC step failed, see progress.tsv): {qc_failed}; output {OUT}", flush=True)
prog = OUT / "progress.tsv"
if not prog.exists():
    prog.write_text("patient\tstep\texit\tseconds\tnote\n")

pool = ThreadPoolExecutor(max_workers=1)  # prefetch the next patient while the current one runs
futures = {todo[0]: pool.submit(fetch, todo[0])} if todo else {}
t_start, n_done, n_fail = time.time(), 0, 0
for i, pid in enumerate(todo):
    if i + 1 < len(todo):
        futures[todo[i + 1]] = pool.submit(fetch, todo[i + 1])
    t0 = time.time()
    step, rc, note = "download", 1, ""
    try:
        zips = futures.pop(pid).result()
        work = TMP / pid
        shutil.rmtree(work, ignore_errors=True)
        for mod, z in zips.items():
            zipfile.ZipFile(z).extractall(work / mod)
        case_out = OUT / pid
        case_out.mkdir(exist_ok=True)
        step = "totalsegmentator"
        cmd = ["TotalSegmentator", "-i", str(work / "CT"), "-o", str(case_out / "ts"), "--task", "total"]
        if not args.full:
            cmd += ["--roi_subset", "prostate", "urinary_bladder", "colon"]
        with open(case_out / "ts.log", "w") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
        if rc == 0:
            step = "qc"
            r = subprocess.run([sys.executable, "-I", str(HERE / "qc_case.py"), pid, str(work / "CT"),
                                str(work / "RTSTRUCT"), str(case_out / "ts"), str(case_out / "qc.png")],
                               capture_output=True, text=True)
            rc = r.returncode
            if rc == 0:
                metrics = json.loads(r.stdout[: r.stdout.rindex("}") + 1])
                (case_out / "metrics.json").write_text(json.dumps(metrics, indent=1))
            else:
                note = (r.stderr or r.stdout).strip().splitlines()[-1][:200] if (r.stderr or r.stdout) else ""
    except Exception as e:
        note = str(e)[:200]
    finally:
        shutil.rmtree(TMP / pid, ignore_errors=True)
    secs = int(time.time() - t0)
    n_done += 1
    n_fail += rc != 0
    with open(prog, "a") as f:
        f.write(f"{pid}\t{step}\t{rc}\t{secs}\t{note}\n")
    per = (time.time() - t_start) / n_done
    eta_h = per * (len(todo) - n_done) / 3600
    print(f"[{n_done}/{len(todo)}] {pid} step={step} exit={rc} {secs}s failures={n_fail} ETA {eta_h:.1f} h", flush=True)

pool.shutdown()
print(f"finished: {n_done} run, {n_fail} failed; see {prog}", flush=True)
sys.exit(1 if n_fail else 0)
