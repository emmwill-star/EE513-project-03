# EE513 Project 3: Industrial Inspection

This project detects defects in the MVTec AD `metal_nut` category. The first
implemented detector is a classical golden-template baseline: register good
parts, average them into a template, register each inspected part, threshold
the absolute difference, clean the binary mask with morphology, and measure
connected regions. Its image score is the area of its largest region.

## Example notebooks: start here

Open the notebooks in order using the course Python 3.12 environment:

1. [Classical baseline](notebooks/01_classical_baseline.ipynb): fit a template,
   select an area threshold from good holdouts, view intermediate images and
   region properties, and optionally record the configuration/split.
2. [Learned baseline](notebooks/02_patchcore_baseline.ipynb): RGB preprocessing,
   a known nearest-neighbor example, opt-in pretrained fitting, anomaly maps,
   and checkpoint/YAML saving.
3. [Throughput and reporting](notebooks/03_throughput_and_reporting.ipynb):
   independent classical timing, optional learned checkpoint timing, measured
   hardware/image sizes, and new YAML keys plus LaTeX export.

Each notebook has an **ADD YOUR DATA HERE** section and a configuration cell.
They run without MVTec using explicitly labeled synthetic data by default.
The learned fit is intentionally skipped until `RUN_PRETRAINED = True`; no
random-feature stand-in or fabricated learned result is substituted.

Once downloaded, put the category under `data\mvtec_ad\metal_nut`, with
`train\good\*.png` immediately below it, or set `DATA_ROOT` to an external
category folder. Then set `USE_SYNTHETIC_DATA = False`. Use the same seed,
image size, and holdout count in all notebooks. With 220 good training images,
the seeded split has 180 fit and 40 holdout images. A missing real dataset
raises an error rather than falling back to synthetic images.

Default previews use a good holdout, keeping official test images unread.
Only explicitly select a test preview after freezing settings. Tutorial
loading/synthetic fixtures are shared in
[`utils/example_data.py`](utils/example_data.py); they are not a full test-set
evaluation harness.

File writing is also opt-in (`SAVE_OUTPUTS = True`). Generated synthetic and
real artifacts go to separate ignored directories, `outputs\synthetic` and
`outputs\mvtec`. No synthetic values are automatically written into the report's
default results file. The raw dataset directory is ignored as well.

To launch JupyterLab from the project directory:

```powershell
uv run --project ..\.. --group learning jupyter lab notebooks
```

## Classical baseline

Reusable implementation is in [`utils/classical.py`](utils/classical.py).
Images passed as arrays should be grayscale, BGR, or BGRA; `uint8` and `uint16`
images are normalized by their dtype range and floating-point images must be
`float32` or `float64` values in `[0, 1]`.
Tune the registration, difference threshold, morphology, component filtering,
and anomaly-area threshold on held-out good images only. The detector returns
the aligned image, difference image, anomaly mask, region properties, score,
and decision for inspection.

```python
from utils.classical import ClassicalConfig, ClassicalTemplateDetector

detector = ClassicalTemplateDetector(ClassicalConfig()).fit(good_images)
result = detector.predict(image)
print(result.score, result.is_anomaly)
```

## Learned baseline: PatchCore-style feature memory

[`utils/features.py`](utils/features.py) provides shared frozen features, and
[`utils/patchcore.py`](utils/patchcore.py) implements the detector. No defective
training data or network training is needed:

1. Resize the **entire RGB image** to 256 x 256 without a center crop and apply
   ImageNet normalization.
2. Extract frozen Wide ResNet-50-2 `IMAGENET1K_V1` layer2/layer3 features.
   Average-pool each 3 x 3 neighborhood and align/concatenate the feature grids.
3. Keep up to 10,000 good patch descriptors using a seeded uniform sample.
4. Score each new patch by its nearest stored descriptor's Euclidean distance.
   The maximum raw patch distance is the image score.

This is a **PatchCore-style baseline**, not an exact reproduction: uniform
sampling replaces the paper's greedy coreset, and neighborhood reweighting is
not implemented. Uniform sampling can miss rare normal appearances; increasing
the memory trades storage and runtime for coverage. Memory and query distances
are processed in bounded chunks on CPU. At default settings the float32 memory
is about 59 MiB; fitting and
scoring require additional working memory.

```python
from utils.patchcore import PatchCoreDetector

# Iterables of RGB arrays; fit and holdout must be disjoint.
# OpenCV loads BGR: convert with cv2.cvtColor(image, cv2.COLOR_BGR2RGB).
detector = PatchCoreDetector().fit(good_fit_images)
detector.calibrate(good_holdout_images, targetFpr=0.05)
result = detector.predict(rgb_image)
print(result.score, result.isAnomaly)
detector.save("patchcore.npz")
restored = PatchCoreDetector.load("patchcore.npz")
```

Inputs must be H x W x 3 RGB `uint8` or `float32`/`float64` in `[0, 1]`.
Unlike the classical utility, learned inputs are **not BGR**. Predictions
include raw `patchScores`, an `anomalyMap` bilinearly resized to the original
image dimensions, and `isAnomaly` (`None` until calibrated). The image threshold
is not a separately validated pixel-segmentation threshold.

Calibration uses only held-out good image scores and a strict `score > threshold`
decision. It permits at most `floor(targetFpr * count)` holdout false positives,
conservatively handling ties. This is not a guarantee of test-set FPR or defect
sensitivity. Keep official test images untouched until the settings are frozen.
MVTec results and threshold tuning are pending data acquisition.

The first fit/prediction downloads pretrained weights if not cached. Checkpoints
store the feature configuration, weight identifier, sampled memory, and calibrated
threshold, not a copy of the backbone. Reloaded prediction therefore also needs
the cached weights or internet access. Keep the same environment and image
iteration order for reproducible fitting.

## CPU throughput measurement

[`utils/benchmark.py`](utils/benchmark.py) provides `ThroughputMeter`, shared by
both detectors. Pass an already fitted detector and representative preloaded
images of identical shape and dtype. Each image represents one part/frame.

```python
from utils.benchmark import ThroughputMeter

measurement = ThroughputMeter(repeats=20).measure(
    detector.predict,
    benchmarkImages,  # e.g. preloaded 256 x 256 RGB arrays for PatchCore
    pipelineName="PatchCore CPU",
    timingBoundary=(
        "Preloaded RGB -> resize, normalization, backbone, nearest-neighbor "
        "scoring and output map; excludes disk I/O, fitting and calibration"
    ),
)
print(measurement.summary())
measurement.save("results.yml")  # Creates or updates the "throughput" key.
```

The first full pass is discarded as warm-up. Each subsequent pass processes
all supplied images serially. The report includes mean parts/second and sample
standard deviation across repeated passes, mean milliseconds/part and its
spread across pass averages, actual input shape/dtype, CPU identity, logical CPU
count, OS, Python version, timing boundaries, and raw per-pass durations.
Parts/second is also frames/second when one frame is one part.

Use the same image sequence and size for method comparisons. Image dimensions
refer to the actual input arrays, not an assumed internal resize. For the
planned 256 x 256 comparison, supply 256 x 256 inputs to both pipelines; perform
any necessary decoding/resizing inside the timed callable if you want those
costs included, and state this in `timingBoundary`. Automatic hardware discovery
may provide a generic CPU identifier; pass `hardwareDescription="actual CPU model"`
to record a more specific verified description. Close competing workloads and
record detector configuration/thread settings alongside published results.

This utility supports synchronous CPU execution, not asynchronous GPU timing.
No real-data throughput result is claimed yet; synthetic correctness tests do
not establish deployment speed.

## YAML results and LaTeX report

No results template is required. [`utils/results.py`](utils/results.py) creates
a YAML file on the first write and adds new top-level keys without deleting
unrelated results:

```python
from utils.results import write_result

write_result("results.yml", "dataset", {"fitCount": 180, "holdoutCount": 40})
measurement.save("results.yml", key="throughput")
# Other methods can be stored in the same file under different keys.
classicalMeasurement.save("results.yml", key="classicalThroughput")
write_result("results.yml", "notes", "Dataset counts still need verification.")
```

Writing an existing key replaces that key's value; it does not merge its nested
fields. YAML comments and hand formatting are not preserved. Values can include
nested mappings/lists, NumPy scalars/arrays, finite numbers, booleans, strings,
and `None` for unavailable measurements. Malformed files are rejected rather
than overwritten.

The [report template](docs/project_deliverables.tex) now uses YAML-derived
values rather than JSON. Generate its small TeX values file from the project
root, then compile from the documentation directory:

```powershell
uv run --project ..\.. --group learning python -m utils.results results.yml --latex results_values.tex
Push-Location docs
pdflatex -interaction=nonstopmode -halt-on-error project_deliverables.tex
Pop-Location
```

Rerun the export after changing the YAML. This explicit conversion keeps regular
pdfLaTeX compatible without enabling shell escape. Use `\ResultValue{path}` for
escaped text, `\ResultNum{path}` for a number, and `\ResultPair{path}` for a
two-element `[mean, spread]` list. Paths use dots for nested mappings and `[0]`,
`[1]`, etc. for list elements, for example
`\ResultNum{throughput.meanPartsPerSecond}` or
`\ResultNum{throughput.imageShape[0]}`. Numeric `null` values render as an em dash;
missing keys raise a LaTeX error rather than inventing a value. Keys exported to
LaTeX must use only letters, digits, underscores, or hyphens. The default table
reads the `throughput` key and shows an explicit pending status if it is absent.

PyYAML is declared in the shared course environment. The JSON metadata inside
PatchCore's binary NPZ checkpoint is unchanged; it is not the report results
file.

## Verification

Run both baselines' tests from this directory, retaining the learning group:

```powershell
uv run --project ..\.. --group learning python -m pytest tests
```

Tests need no dataset or weight download. They check the real backbone
architecture with random weights for the feature contract, then use synthetic
descriptors for known distances, defect localization, memory sampling,
holdout calibration, and checkpoint round trips. These tests establish
implementation behavior, not pretrained detection accuracy.

The MVTec AD data and pretrained model weights are not stored in Git. Follow
[`docs/project_software_plan.md`](docs/project_software_plan.md) for dataset
acquisition, licensing, and the planned evaluation protocol.
