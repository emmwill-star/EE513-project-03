"""Operating-point, uncertainty, ROC, and failure evaluation utilities."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal

import numpy as np
from scipy.special import ndtri


@dataclass(frozen=True)
class RateInterval:
    """Empirical rate with an exact Wilson 95% confidence interval."""

    rate: float
    lower: float
    upper: float
    successes: int
    total: int


@dataclass(frozen=True)
class EvaluationResult:
    """Confusion counts and uncertainty-bounded rates at one threshold."""

    threshold: float
    decision: Literal["strict", "inclusive"]
    trueNegatives: int
    falsePositives: int
    falseNegatives: int
    truePositives: int
    fpr: RateInterval
    fnr: RateInterval
    accuracy: float


@dataclass(frozen=True)
class RocPoint:
    """One ROC point and its threshold."""

    threshold: float
    fpr: float
    fnr: float
    tpr: float


@dataclass(frozen=True)
class RocResult:
    """ROC curve and trapezoidal area under the curve."""

    points: tuple[RocPoint, ...]
    auc: float


@dataclass(frozen=True)
class ScoredTestImage:
    """A test image scored after its settings have been frozen."""

    path: Path
    label: str
    isDefect: bool
    score: float
    predictedAnomaly: bool
    maskPath: Path | None


def wilson_interval(successes: int, total: int, confidence: float = 0.95) -> RateInterval:
    """Calculate a Wilson score interval for a binomial proportion."""
    if isinstance(successes, bool) or not isinstance(successes, int):
        raise TypeError("successes must be an integer")
    if isinstance(total, bool) or not isinstance(total, int):
        raise TypeError("total must be an integer")
    if total <= 0:
        raise ValueError("total must be positive")
    if successes < 0 or successes > total:
        raise ValueError("successes must be in [0, total]")
    if not math.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError("confidence must be finite and in (0, 1)")

    z = ndtri(1 - (1 - confidence) / 2)
    zSquared = z * z
    proportion = successes / total
    denominator = 1 + zSquared / total
    center = (proportion + zSquared / (2 * total)) / denominator
    margin = (
        zSquared
        * proportion
        * (1 - proportion)
        / total
        + zSquared**2 / (4 * total**2)
    ) ** 0.5 / denominator
    return RateInterval(
        rate=proportion,
        lower=max(0.0, center - margin),
        upper=min(1.0, center + margin),
        successes=successes,
        total=total,
    )

def operating_threshold(
    goodScores: Iterable[float],
    targetFpr: float = 0.05,
) -> tuple[float, float]:
    """Select a strict-threshold bound for held-out good scores.

    Returns ``(threshold, empirical_holdout_fpr)``. At most
    ``floor(targetFpr * count)`` held-out good images are false positives,
    including when good scores tie.
    """
    scores = sorted(float(score) for score in goodScores)
    if not scores:
        raise ValueError("At least one held-out good score is required")
    if not all(math.isfinite(score) for score in scores):
        raise ValueError("Good scores must be finite")
    if not math.isfinite(targetFpr) or not 0 <= targetFpr < 1:
        raise ValueError("targetFpr must be finite and in [0, 1)")

    allowed = math.floor(targetFpr * len(scores))
    descendingScores = sorted(scores, reverse=True)
    threshold = descendingScores[allowed]
    empiricalFpr = sum(score > threshold for score in scores) / len(scores)
    return threshold, empiricalFpr


def evaluate_scores(
    scores: Iterable[float],
    labels: Iterable[bool],
    threshold: float,
    *,
    decision: Literal["strict", "inclusive"] = "strict",
    confidence: float = 0.95,
) -> EvaluationResult:
    """Calculate confusion counts, FPR, FNR, uncertainty, and accuracy."""
    scoreArray = np.asarray(list(scores), dtype=np.float64)
    labelArray = np.asarray(list(labels), dtype=bool)
    if scoreArray.ndim != 1 or scoreArray.size == 0:
        raise ValueError("Scores must be a nonempty 1D iterable")
    if labelArray.ndim != 1 or len(labelArray) != len(scoreArray):
        raise ValueError("Labels must match scores")
    if not np.isfinite(scoreArray).all():
        raise ValueError("Scores must contain only finite values")
    if not math.isfinite(threshold):
        raise ValueError("threshold must be finite")
    if decision not in ("strict", "inclusive"):
        raise ValueError("decision must be 'strict' or 'inclusive'")

    predicted = (
        scoreArray > threshold
        if decision == "strict"
        else scoreArray >= threshold
    )
    trueNegatives = int(np.sum((~predicted) & (~labelArray)))
    falsePositives = int(np.sum(predicted & (labelArray == False)))
    falseNegatives = int(np.sum((~predicted) & labelArray))
    truePositives = int(np.sum(predicted & labelArray))

    negativeCount = trueNegatives + falsePositives
    positiveCount = truePositives + falseNegatives
    fpr = wilson_interval(falsePositives, negativeCount, confidence)
    fnr = wilson_interval(falseNegatives, positiveCount, confidence)
    accuracy = (truePositives + trueNegatives) / len(scoreArray)
    return EvaluationResult(
        threshold=threshold,
        decision=decision,
        trueNegatives=trueNegatives,
        falsePositives=falsePositives,
        falseNegatives=falseNegatives,
        truePositives=truePositives,
        fpr=fpr,
        fnr=fnr,
        accuracy=accuracy,
    )


def roc_curve(
    scores: Iterable[float],
    labels: Iterable[bool],
) -> RocResult:
    """Calculate a ROC curve with a trapezoidal AUC."""
    scoreArray = np.asarray(list(scores), dtype=np.float64)
    labelArray = np.asarray(list(labels), dtype=bool)
    if scoreArray.ndim != 1 or scoreArray.size == 0:
        raise ValueError("Scores must be a nonempty 1D iterable")
    if len(labelArray) != len(scoreArray):
        raise ValueError("Labels must match scores")
    if not np.isfinite(scoreArray).all():
        raise ValueError("Scores must contain only finite values")

    positiveCount = int(np.sum(labelArray))
    negativeCount = len(labelArray) - positiveCount
    if positiveCount == 0 or negativeCount == 0:
        raise ValueError("ROC curves require both good and defective examples")

    uniqueScores = np.unique(scoreArray)[::-1]
    thresholds = np.concatenate(([np.inf], uniqueScores, [np.nextafter(scoreArray.min(), -np.inf)]))
    points: list[RocPoint] = []
    for threshold in thresholds:
        predicted = scoreArray > threshold
        falsePositives = int(np.sum(predicted & (~labelArray)))
        truePositives = int(np.sum(predicted & labelArray))
        fpr = falsePositives / negativeCount
        tpr = truePositives / positiveCount
        points.append(
            RocPoint(
                threshold=float(threshold),
                fpr=fpr,
                fnr=1 - tpr,
                tpr=tpr,
            )
        )

    fprValues = np.array([point.fpr for point in points])
    tprValues = np.array([point.tpr for point in points])
    auc = float(np.sum(np.diff(fprValues) * (tprValues[:-1] + tprValues[1:]) / 2))
    return RocResult(points=tuple(points), auc=auc)


def rank_failures(
    records: Iterable[ScoredTestImage],
    *,
    threshold: float,
    decision: Literal["strict", "inclusive"] = "strict",
    count: int = 3,
) -> tuple[list[ScoredTestImage], list[ScoredTestImage]]:
    """Return worst false-positive and false-negative records for crop analysis."""
    if count < 1:
        raise ValueError("count must be positive")
    records = list(records)
    falsePositives: list[ScoredTestImage] = []
    falseNegatives: list[ScoredTestImage] = []
    for record in records:
        predicted = (
            record.score > threshold
            if decision == "strict"
            else record.score >= threshold
        )
        if predicted and not record.isDefect:
            falsePositives.append(record)
        elif not predicted and record.isDefect:
            falseNegatives.append(record)
    falsePositives.sort(key=lambda record: record.score, reverse=True)
    falseNegatives.sort(key=lambda record: record.score)
    return falsePositives[:count], falseNegatives[:count]
