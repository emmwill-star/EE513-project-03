# EE 513 Project 3: Industrial Inspection

## Problem

This project detects defective metal nuts in the MVTec AD `metal_nut` image
dataset. It compares classical image-difference and PatchCore-style detectors,
with an experimental Gaussian-kernel detector using random Fourier features
(RFF). All methods learn only from good nuts; the test set measures how well
they identify unseen defects.

## Methods

- **Historical classical baseline:** Euclidean ECC plus an averaged template,
  absolute differences, and largest-component area.
- **Revised classical variants:** a frozen reference plus coarse rotation search,
  accepted-fit robust median/MAD statistics, continuous standardized patch
  scoring, and strict holdout calibration. Legacy area scoring remains
  available for comparison. The implementation also reports registration
  failures instead of silently omitting them.
- **PatchCore-style detector:** extract frozen ImageNet-pretrained Wide
  ResNet-50-2 layer 2/3 features from 256 x 256 RGB images. A seeded uniform
  sample of up to 10,000 patches from good training images forms a memory bank.
  Each test patch is scored by its nearest memory descriptor; the maximum
  distance is the image score.

The PatchCore implementation is an approximation, not an exact reproduction:
it uses uniform patch sampling rather than a greedy coreset and omits
neighborhood reweighting. See the [classical](utils/classical.py),
[feature](utils/features.py), and [PatchCore](utils/patchcore.py)
implementations.

## Results

### Historical baseline

The dataset has 220 good training images. With seed 0, 180 fit the detectors
and 40 separate good images select the operating thresholds. The official
test set has 22 good and 93 defective images. The target holdout false-positive
rate is 5%; it was 2/40 for each method. Test-set rates below are image-level
estimates with 95% Wilson confidence intervals. The thresholds are in different
score units, so compare rates and AUC—not the threshold magnitudes.

| Method | Test threshold | Test FPR (95% CI) | Test FNR (95% CI) | ROC AUC |
|---|---:|---:|---:|---:|
| Classical template | `>= 7401` | 2/22 = 9.1% (2.5–27.8%) | 82/93 = 88.2% (80.1–93.3%) | 0.509 |
| PatchCore-style | `> 2.3348` | 0/22 = 0.0% (0.0–14.9%) | 3/93 = 3.2% (1.1–9.1%) | 0.992 |

PatchCore performed substantially better on this split. The small test set
means the false-positive interval is wide; a zero observed false-positive
count does not establish a zero future rate. The held-out threshold likewise
does not guarantee the same false-positive rate on new images. Results and
ranked failures are saved to `outputs\mvtec\results.yml`.

### Revised classical comparison

The revised implementation exposes `legacy`, `registration`, and `robust`
variants while preserving the historical result above. Registration failures
and per-category metrics are reported separately. A frozen-seed diagnostic run
on this official test split measured:

| Variant | Test FPR | Test FNR | ROC AUC |
|---|---:|---:|---:|
| Legacy area | 1/22 (4.5%) | 90/93 (96.8%) | 0.555 |
| Registration repair | 2/22 (9.1%) | 76/93 (81.7%) | 0.613 |
| Registration + robust scoring | 2/22 (9.1%) | 39/93 (41.9%) | 0.771 |

These are diagnostic comparisons on the already-inspected test set, not
independent generalization claims.


## Pipeline

```mermaid
flowchart LR
    A[220 good training images] --> B[Seeded split: 180 fit and 40 holdout]
    B --> C[Fit classical template]
    B --> D[Fit PatchCore patch memory]
    B --> E[Score holdout and set 5 percent FPR thresholds]
    C --> F[Classical test scores]
    D --> G[PatchCore test scores]
    E --> F
    E --> G
    T[Official test: 22 good and 93 defective] --> F
    T --> G
    F --> H[Image-level rates and ROC AUC]
    G --> H
```

## Reproduce the evaluation

Download MVTec AD under its [CC BY-NC-SA 4.0
license](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) and extract
the `metal_nut` category to `images\metal_nut`. The dataset and generated
artifacts are not committed to Git. With Python 3.12 or 3.13 and `uv` installed,
run these commands from this project directory:

```powershell
uv run --group learning python -m utils.reproduce
```

This command fits PatchCore on the 180 good fit images, calibrates it on the 40
good holdouts, evaluates both methods on the official test set, and writes the
checkpoint and results under `outputs\mvtec`. The first run downloads the
pretrained backbone weights if they are not cached. This is a full CPU fit and
test evaluation and may take several minutes. Re-running replaces the local
PatchCore checkpoint and the `classicalEvaluation` and
`patchcoreEvaluation` result keys. Use `--data-root`, `--checkpoint`, or
`--output` to change the default paths.

The evaluator can also run one method at a time with
`uv run --group learning python -m utils.evaluate classical` or
`uv run --group learning python -m utils.evaluate patchcore`.

## Tests and project files

Run the automated tests from this directory:

```powershell
uv run --group test python -m pytest tests
```

The focused classical test inserts a known synthetic defect and checks that
the detector marks it and raises an anomaly decision. Other tests cover the
dataset split, evaluation metrics, PatchCore scoring, checkpoint handling,
and ONNX export. Tests do not require the MVTec dataset or downloaded weights.

The ordered notebooks provide visual and experimental walkthroughs:

1. [Classical baseline](notebooks/01_classical_baseline.ipynb)
2. [PatchCore baseline](notebooks/02_patchcore_baseline.ipynb)
3. [Throughput and reporting utilities](notebooks/03_throughput_and_reporting.ipynb)
4. [RFF kernel comparison](notebooks/04_rff_kernel_comparison.ipynb)

The current [project report](docs/project_deliverables.pdf) includes examples
of successful detections and one failure case. No real-data speed or physical
dimension measurement is claimed in this reduced-scope project.

