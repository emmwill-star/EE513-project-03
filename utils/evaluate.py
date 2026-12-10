"""Evaluate a frozen Project 3 detector against the MVTec metal_nut test set."""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from .classical import (
    ClassicalConfig,
    ClassicalTemplateDetector,
    RegistrationError,
    classical_config,
)
from .data import discover_metal_nut
from .evaluation import (
    ScoredTestImage,
    evaluate_scores,
    operating_threshold,
    rank_failures,
    roc_curve,
)
from .patchcore import PatchCoreDetector
from .results import write_result


def read_rgb(path: Path, imageSize: int) -> np.ndarray:
    """Read and resize one RGB image for the learned pipeline."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    image = cv2.resize(image, (imageSize, imageSize), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def read_gray(path: Path, imageSize: int) -> np.ndarray:
    """Read and resize one grayscale image for the classical pipeline."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return cv2.resize(image, (imageSize, imageSize), interpolation=cv2.INTER_AREA)


def score_test_records(
    testImages,
    scoreImage,
    threshold: float,
    *,
    decision: str,
) -> tuple[list[ScoredTestImage], list[float], list[bool]]:
    """Score official test images and return records, scores, and labels."""
    records: list[ScoredTestImage] = []
    scores: list[float] = []
    labels: list[bool] = []
    for testImage in testImages:
        score = float(scoreImage(testImage.path))
        predicted = (
            score > threshold
            if decision == "strict"
            else score >= threshold
        )
        records.append(
            ScoredTestImage(
                path=testImage.path,
                label=testImage.label,
                isDefect=testImage.isDefect,
                score=score,
                predictedAnomaly=predicted,
                maskPath=testImage.maskPath,
            )
        )
        scores.append(score)
        labels.append(testImage.isDefect)
    return records, scores, labels


def classical_evaluation(
    dataRoot: Path,
    *,
    seed: int,
    holdoutCount: int,
    imageSize: int,
    targetFpr: float,
    variant: str = "legacy",
) -> dict:
    """Fit/calibrate the classical baseline and evaluate the official test set."""
    discovery = discover_metal_nut(
        dataRoot, holdoutCount=holdoutCount, seed=seed
    )
    fitImages = [read_gray(path, imageSize) for path in discovery.fitPaths]
    holdoutImages = [read_gray(path, imageSize) for path in discovery.holdoutPaths]
    config = classical_config(variant)
    detector = ClassicalTemplateDetector(config).fit(fitImages)

    holdoutScores = [detector.predict(image).score for image in holdoutImages]
    threshold, empiricalHoldoutFpr = operating_threshold(
        holdoutScores, targetFpr
    )
    records: list[ScoredTestImage] = []
    scores: list[float] = []
    labels: list[bool] = []
    registrationFailures = []
    testRecords = []
    for testImage in discovery.testImages:
        try:
            result = detector.predict(read_gray(testImage.path, imageSize))
            score = float(result.score)
            predicted = score > threshold
            registrationStatus = "ok"
        except RegistrationError as error:
            score = float("nan")
            predicted = False
            registrationStatus = f"failed: {error}"
            registrationFailures.append({
                "path": str(testImage.path),
                "category": testImage.label,
                "error": registrationStatus,
            })
        records.append(
            ScoredTestImage(
                path=testImage.path,
                label=testImage.label,
                isDefect=testImage.isDefect,
                score=score,
                predictedAnomaly=predicted,
                maskPath=testImage.maskPath,
            )
        )
        testRecords.append({
            "path": str(testImage.path),
            "category": testImage.label,
            "score": None if not math.isfinite(score) else score,
            "decision": "anomaly" if predicted else "normal",
            "registrationStatus": registrationStatus,
        })
        if math.isfinite(score):
            scores.append(score)
            labels.append(testImage.isDefect)
    evaluation = evaluate_scores(
        scores, labels, threshold, decision="strict"
    )
    roc = roc_curve(scores, labels)
    falsePositives, falseNegatives = rank_failures(
        records, threshold=threshold, decision="strict"
    )
    categoryMetrics = {}
    for category in sorted({record.label for record in records}):
        categoryRecords = [record for record in records if record.label == category]
        categoryDefects = [record for record in categoryRecords if record.isDefect]
        detected = sum(
            record.predictedAnomaly
            for record in categoryDefects
        )
        metrics = {
            "defectCount": len(categoryDefects),
            "detected": detected,
            "recall": detected / len(categoryDefects) if categoryDefects else None,
        }
        if category != "good" and categoryDefects:
            aucRecords = [
                record for record in records
                if not record.isDefect or record.label == category
            ]
            aucScores = [
                record.score for record in aucRecords
                if math.isfinite(record.score)
            ]
            aucLabels = [
                record.isDefect for record in aucRecords
                if math.isfinite(record.score)
            ]
            if aucLabels and any(aucLabels) and not all(aucLabels):
                metrics["auc"] = roc_curve(aucScores, aucLabels).auc
        categoryMetrics[category] = metrics
    return {
        "source": "MVTec AD metal_nut",
        "classicalVariant": variant,
        "classicalConfig": asdict(config),
        "seed": seed,
        "holdoutCount": holdoutCount,
        "imageSize": imageSize,
        "targetFpr": targetFpr,
        "holdoutThreshold": threshold,
        "holdoutEmpiricalFpr": empiricalHoldoutFpr,
        "fitCount": len(discovery.fitPaths),
        "testCount": len(records),
        "scoredTestCount": len(scores),
        "registrationFailureCount": len(registrationFailures),
        "registrationFailures": registrationFailures,
        "categoryMetrics": categoryMetrics,
        "testRecords": testRecords,
        "test": asdict(evaluation),
        "rocAuc": roc.auc,
        "rocPoints": [
            {
                "threshold": None if not math.isfinite(point.threshold) else point.threshold,
                "fpr": point.fpr,
                "fnr": point.fnr,
                "tpr": point.tpr,
            }
            for point in roc.points
        ],
        "falsePositives": [
            {"path": str(record.path), "score": record.score}
            for record in falsePositives
        ],
        "falseNegatives": [
            {"path": str(record.path), "score": record.score}
            for record in falseNegatives
        ],
    }


def patchcore_evaluation(
    dataRoot: Path,
    checkpointPath: Path,
    *,
    seed: int,
    holdoutCount: int,
    imageSize: int,
    recalibrate: bool,
) -> dict:
    """Load a PatchCore checkpoint and evaluate the official test set."""
    discovery = discover_metal_nut(
        dataRoot, holdoutCount=holdoutCount, seed=seed
    )
    detector = PatchCoreDetector.load(checkpointPath)
    if detector.featureConfig.imageSize != imageSize:
        raise ValueError(
            f"Checkpoint image size {detector.featureConfig.imageSize} "
            f"differs from requested size {imageSize}"
        )

    holdoutScores: list[float] = []
    for holdoutPath in discovery.holdoutPaths:
        holdoutScores.append(
            detector.predict(read_rgb(holdoutPath, imageSize)).score
        )

    if recalibrate:
        threshold, empiricalHoldoutFpr = operating_threshold(
            holdoutScores, targetFpr=0.05
        )
    else:
        if detector.threshold_ is None:
            raise ValueError(
                "Checkpoint is not calibrated; use --recalibrate"
            )
        threshold = detector.threshold_
        empiricalHoldoutFpr = (
            sum(score > threshold for score in holdoutScores)
            / len(holdoutScores)
        )

    records, scores, labels = score_test_records(
        discovery.testImages,
        lambda path: detector.predict(read_rgb(path, imageSize)).score,
        threshold,
        decision="strict",
    )
    evaluation = evaluate_scores(scores, labels, threshold, decision="strict")
    roc = roc_curve(scores, labels)
    falsePositives, falseNegatives = rank_failures(
        records, threshold=threshold, decision="strict"
    )
    return {
        "source": "MVTec AD metal_nut",
        "seed": seed,
        "holdoutCount": holdoutCount,
        "imageSize": imageSize,
        "holdoutThreshold": threshold,
        "holdoutEmpiricalFpr": empiricalHoldoutFpr,
        "fitCount": len(discovery.fitPaths),
        "testCount": len(records),
        "test": asdict(evaluation),
        "rocAuc": roc.auc,
        "rocPoints": [
            {
                "threshold": None if not math.isfinite(point.threshold) else point.threshold,
                "fpr": point.fpr,
                "fnr": point.fnr,
                "tpr": point.tpr,
            }
            for point in roc.points
        ],
        "falsePositives": [
            {"path": str(record.path), "score": record.score}
            for record in falsePositives
        ],
        "falseNegatives": [
            {"path": str(record.path), "score": record.score}
            for record in falseNegatives
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("classical", "patchcore"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--key", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--holdout-count", type=int, default=40)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--target-fpr", type=float, default=0.05)
    parser.add_argument("--recalibrate", action="store_true")
    parser.add_argument(
        "--variant",
        choices=("legacy", "registration", "robust"),
        default="legacy",
    )
    args = parser.parse_args()

    if args.method == "classical":
        result = classical_evaluation(
            args.data_root,
            seed=args.seed,
            holdoutCount=args.holdout_count,
            imageSize=args.image_size,
            targetFpr=args.target_fpr,
            variant=args.variant,
        )
        key = args.key or f"classical{args.variant.capitalize()}Evaluation"
    else:
        if args.checkpoint is None:
            parser.error("--checkpoint is required for PatchCore")
        result = patchcore_evaluation(
            args.data_root,
            args.checkpoint,
            seed=args.seed,
            holdoutCount=args.holdout_count,
            imageSize=args.image_size,
            recalibrate=args.recalibrate,
        )
        key = args.key or "patchcoreEvaluation"

    write_result(args.output, key, result)
    print(f"Wrote {args.method} evaluation to {args.output}")


if __name__ == "__main__":
    main()
