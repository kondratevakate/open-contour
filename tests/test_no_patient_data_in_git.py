"""Guard: patient images, contours, doses, embeddings and weights must never be tracked."""
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FORBIDDEN = (".nii", ".nii.gz", ".nrrd", ".mha", ".dcm", ".npy", ".npz", ".pt", ".pth",
             ".ckpt", ".safetensors", ".h5", ".pkl")


def _tracked_files():
    out = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True)
    return out.stdout.splitlines()


def test_no_forbidden_extensions_tracked():
    bad = [f for f in _tracked_files() if f.lower().endswith(FORBIDDEN)]
    assert not bad, f"patient data or weights tracked in git: {bad}"


def test_gitignore_blocks_dicom_and_nifti():
    for name in ("scan.nii.gz", "slice.dcm", "emb.npy", "weights.safetensors", "data/x.txt"):
        res = subprocess.run(["git", "check-ignore", "-q", name], cwd=REPO)
        assert res.returncode == 0, f"{name} is not ignored"
