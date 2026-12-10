"""Fit PatchCore and evaluate both detectors on the MVTec metal-nut dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

from .data import discover_metal_nut
from .evaluate import classical_evaluation, patchcore_evaluation, read_rgb
from .patchcore import PatchCoreDetector
from .results import write_result

SEED = 0
HOLDOUT_COUNT = 40
IMAGE_SIZE = 256
TARGET_FPR = 0.05


def run_reproduction(
    dataRoot: Path,
    checkpointPath: Path,
    outputPath: Path,
) -> None:
    """Fit/calibrate PatchCore, then evaluate both frozen methods."""
    if checkpointPath.resolve() == outputPath.resolve():
        raise ValueError("Checkpoint and results paths must be different")

    discovery = discover_metal_nut(
        dataRoot, holdoutCount=HOLDOUT_COUNT, seed=SEED
    )
    detector = PatchCoreDetector().fit(
        read_rgb(path, IMAGE_SIZE) for path in discovery.fitPaths
    )
    detector.calibrate(
        (read_rgb(path, IMAGE_SIZE) for path in discovery.holdoutPaths),
        targetFpr=TARGET_FPR,
    )

    checkpointPath.parent.mkdir(parents=True, exist_ok=True)
    detector.save(checkpointPath)

    classicalResults = {}
    for variant in ("legacy", "registration", "robust"):
        classicalResults[variant] = classical_evaluation(
            dataRoot,
            seed=SEED,
            holdoutCount=HOLDOUT_COUNT,
            imageSize=IMAGE_SIZE,
            targetFpr=TARGET_FPR,
            variant=variant,
        )
    patchcoreResult = patchcore_evaluation(
        dataRoot,
        checkpointPath,
        seed=SEED,
        holdoutCount=HOLDOUT_COUNT,
        imageSize=IMAGE_SIZE,
        recalibrate=False,
    )

    outputPath.parent.mkdir(parents=True, exist_ok=True)
    for variant, result in classicalResults.items():
        write_result(
            outputPath,
            f"classical{variant.capitalize()}Evaluation",
            result,
        )
    write_result(outputPath, "patchcoreEvaluation", patchcoreResult)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("images") / "metal_nut",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs") / "mvtec" / "patchcore.npz",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs") / "mvtec" / "results.yml",
    )
    args = parser.parse_args()

    run_reproduction(args.data_root, args.checkpoint, args.output)
    print(f"Wrote both evaluations to {args.output}")


if __name__ == "__main__":
    main()
