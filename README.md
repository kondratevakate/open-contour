# open-contour

How open auto-contouring models differ from clinical contours in radiotherapy.
The first study is the prostate; other treatment sites will follow.

## Prostate: AIinRT 2027 abstract (online poster)

> How open auto-contouring models differ from the clinical prostate contour: edge cases,
> implanted markers and dose coverage.

The abstract is in [`abstracts/aiinrt2027/main.pdf`](abstracts/aiinrt2027/main.pdf), with its
LaTeX source and the scripts that produce its numbers, table and figure in
[`abstracts/aiinrt2027/build/`](abstracts/aiinrt2027/build/).

## What is here

| Path | What |
|---|---|
| `pilot/` | Running the open models, metrics, implanted-marker check, margin rules, dose re-planning |
| `src/pelvic_case_retrieval/` | Shared helpers |
| `tests/` | Tests (`pytest tests/`), including a guard that no patient data is committed |
| `abstracts/aiinrt2027/` | Abstract source, PDF and build scripts |

## Data

No images, contours or doses are in this repository. The CT scans and clinical contours come
from the public dataset described in Kanwar A et al., Phys Imaging Radiat Oncol 2023;25:100413
(doi:10.1016/j.phro.2023.100413), shared under CC BY 4.0. Download it from its original
source. Scripts read it from the folder given in the `OC_DATA_ROOT` environment variable;
some build scripts still have the original local path written in and need editing.

## Models and tools

TotalSegmentator 2.18.0, CADS, VISTA3D and VoxTell (control) were run without retraining.
Dose plans used pyRadPlan 0.9.0. Versions and references are in the abstract.

## Status

Research code as used for the abstract, not a packaged tool.
