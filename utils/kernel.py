"""Gaussian-kernel anomaly scoring with random Fourier feature mean embeddings."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from numbers import Real
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial.distance import cdist

from .evaluation import operating_threshold

FloatArray = NDArray[np.float32]


def _matrix(values: ArrayLike, name: str) -> FloatArray:
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 2 or not all(array.shape) or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a nonempty finite 2D array")
    return np.ascontiguousarray(array)


@dataclass(frozen=True)
class RFFConfig:
    """Reproducible Gaussian RFF parameters."""

    sigma: float
    dimensions: int = 512
    seed: int = 11
    batch_size: int = 256

    def __post_init__(self) -> None:
        if not math.isfinite(self.sigma) or self.sigma <= 0:
            raise ValueError("sigma must be finite and positive")
        for name in ("dimensions", "batch_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")


class ExactGaussianBank:
    """Chunked reference for average Gaussian-kernel similarity."""

    def __init__(
        self,
        bank: ArrayLike,
        sigma: float,
        query_batch_size: int = 32,
        bank_batch_size: int = 1024,
    ) -> None:
        if not math.isfinite(sigma) or sigma <= 0:
            raise ValueError("sigma must be finite and positive")
        for name, value in (
            ("query_batch_size", query_batch_size),
            ("bank_batch_size", bank_batch_size),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self.bank = _matrix(bank, "bank")
        self.sigma = float(sigma)
        self.queryBatchSize = query_batch_size
        self.bankBatchSize = bank_batch_size

    def similarity(self, queries: ArrayLike) -> FloatArray:
        """Return the mean kernel value for each query, in [0, 1]."""
        queryArray = _matrix(queries, "queries")
        if queryArray.shape[1] != self.bank.shape[1]:
            raise ValueError("Query and bank feature dimensions must match")
        scores = np.empty(len(queryArray), dtype=np.float32)
        for queryStart in range(0, len(queryArray), self.queryBatchSize):
            queryBatch = queryArray[queryStart:queryStart + self.queryBatchSize]
            totals = np.zeros(len(queryBatch), dtype=np.float64)
            for bankStart in range(0, len(self.bank), self.bankBatchSize):
                bankBatch = self.bank[bankStart:bankStart + self.bankBatchSize]
                squaredDistances = cdist(
                    queryBatch, bankBatch, metric="sqeuclidean"
                )
                totals += np.exp(-squaredDistances / self.sigma**2).sum(axis=1)
            scores[queryStart:queryStart + len(queryBatch)] = (
                totals / len(self.bank)
            ).astype(np.float32)
        return scores


class RFFMeanEmbedding:
    """Streaming approximation of average Gaussian-kernel similarity."""

    def __init__(self, config: RFFConfig) -> None:
        self.config = config
        self.frequencies_: FloatArray | None = None
        self.phases_: FloatArray | None = None
        self.mean_: FloatArray | None = None

    def fit(self, bank: ArrayLike) -> RFFMeanEmbedding:
        """Fit random Fourier frequencies and the good-patch mean embedding."""
        bankArray = _matrix(bank, "bank")
        frequencySeed, phaseSeed = np.random.SeedSequence(
            self.config.seed
        ).spawn(2)
        frequencies = np.random.default_rng(frequencySeed).normal(
            0,
            np.sqrt(2) / self.config.sigma,
            (self.config.dimensions, bankArray.shape[1]),
        ).astype(np.float32)
        phases = np.random.default_rng(phaseSeed).uniform(
            0, 2 * np.pi, self.config.dimensions
        ).astype(np.float32)
        self.frequencies_ = frequencies
        self.phases_ = phases
        mean = np.zeros(self.config.dimensions, dtype=np.float64)
        for start in range(0, len(bankArray), self.config.batch_size):
            mean += self.transform(bankArray[start:start + self.config.batch_size]).sum(
                axis=0, dtype=np.float64
            )
        self.mean_ = (mean / len(bankArray)).astype(np.float32)
        return self

    def transform(self, values: ArrayLike) -> FloatArray:
        """Project descriptors into the fitted explicit cosine feature map."""
        if self.frequencies_ is None or self.phases_ is None:
            raise RuntimeError("Call fit before transform")
        array = _matrix(values, "values")
        if array.shape[1] != self.frequencies_.shape[1]:
            raise ValueError("Input and fitted feature dimensions must match")
        scale = np.float32(np.sqrt(2 / self.config.dimensions))
        return scale * np.cos(
            array @ self.frequencies_.T + self.phases_
        ).astype(np.float32)

    def similarity(self, queries: ArrayLike) -> FloatArray:
        """Return signed approximate average-kernel similarities."""
        if self.mean_ is None:
            raise RuntimeError("Call fit before similarity")
        queryArray = _matrix(queries, "queries")
        if queryArray.shape[1] != self.frequencies_.shape[1]:
            raise ValueError("Query and fitted feature dimensions must match")
        scores = np.empty(len(queryArray), dtype=np.float32)
        for start in range(0, len(queryArray), self.config.batch_size):
            queryBatch = queryArray[start:start + self.config.batch_size]
            scores[start:start + len(queryBatch)] = (
                self.transform(queryBatch) @ self.mean_
            )
        return scores

    @property
    def state_bytes(self) -> int:
        """Number of bytes retained for frequencies, phases, and mean embedding."""
        if (
            self.frequencies_ is None
            or self.phases_ is None
            or self.mean_ is None
        ):
            raise RuntimeError("Call fit before measuring fitted state")
        return (
            self.frequencies_.nbytes
            + self.phases_.nbytes
            + self.mean_.nbytes
        )

    def save(self, path: str | Path) -> None:
        """Persist fitted state as non-pickled NumPy arrays and JSON metadata."""
        if self.mean_ is None or self.frequencies_ is None or self.phases_ is None:
            raise RuntimeError("Call fit before saving")
        metadata = {"version": 1, "config": asdict(self.config)}
        with Path(path).open("wb") as file:
            np.savez_compressed(
                file,
                frequencies=self.frequencies_,
                phases=self.phases_,
                mean=self.mean_,
                metadata=json.dumps(metadata),
            )

    @classmethod
    def load(cls, path: str | Path) -> RFFMeanEmbedding:
        """Restore fitted state without pickle or regenerating random features."""
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"].item()))
            frequencies = archive["frequencies"].copy()
            phases = archive["phases"].copy()
            mean = archive["mean"].copy()
        if metadata.get("version") != 1:
            raise ValueError("Unsupported RFF checkpoint version")
        model = cls(RFFConfig(**metadata["config"]))
        if (
            frequencies.dtype != np.float32
            or frequencies.ndim != 2
            or frequencies.shape[0] != model.config.dimensions
            or phases.dtype != np.float32
            or phases.shape != (model.config.dimensions,)
            or mean.dtype != np.float32
            or mean.shape != (model.config.dimensions,)
            or not np.isfinite(frequencies).all()
            or not np.isfinite(phases).all()
            or not np.isfinite(mean).all()
        ):
            raise ValueError("RFF checkpoint arrays have invalid shapes or values")
        model.frequencies_ = frequencies
        model.phases_ = phases
        model.mean_ = mean
        return model


@dataclass(frozen=True)
class RFFImageResult:
    """Anomaly score and maps for one feature tensor."""

    score: float
    patchScores: FloatArray
    anomalyMap: FloatArray
    isAnomaly: bool | None


class RFFKernelDetector:
    """Fit on good patch descriptors and score feature maps by negative similarity."""

    def __init__(self, config: RFFConfig, *, top_fraction: float = 0.0) -> None:
        if (
            isinstance(top_fraction, bool)
            or not isinstance(top_fraction, Real)
            or not math.isfinite(top_fraction)
            or not 0 <= top_fraction <= 1
        ):
            raise ValueError("top_fraction must be finite and in [0, 1]")
        self.config = config
        self.top_fraction = float(top_fraction)
        self.embedding_: RFFMeanEmbedding | None = None
        self.threshold_: float | None = None
        self.location_: FloatArray | None = None
        self.scale_: FloatArray | None = None

    def fit(self, goodPatchBank: ArrayLike) -> RFFKernelDetector:
        """Fit an RFF approximation using a bank containing good patches only."""
        self.embedding_ = RFFMeanEmbedding(self.config).fit(goodPatchBank)
        self.location_ = None
        self.scale_ = None
        self.threshold_ = None
        return self

    def fit_score_normalization(
        self,
        goodFeatureMaps: Iterable[ArrayLike],
        *,
        scale_floor: float = 0.1,
    ) -> RFFKernelDetector:
        """Fit streaming position-wise statistics of raw negative similarities.

        Population standard deviations use all good training maps. The global
        population deviation includes every raw patch value, including variation
        between positions. Scales are floored by its scaled value and float32 eps.
        """
        if self.embedding_ is None:
            raise RuntimeError("Detector must be fitted before normalization")
        if (
            isinstance(scale_floor, bool)
            or not isinstance(scale_floor, Real)
            or not math.isfinite(scale_floor)
            or scale_floor <= 0
        ):
            raise ValueError("scale_floor must be finite and positive")
        count = 0
        location = None
        squaredDeviations = None
        for featureMap in goodFeatureMaps:
            rawScores = self._raw_patch_scores(featureMap).astype(np.float64)
            if location is None:
                location = np.zeros_like(rawScores)
                squaredDeviations = np.zeros_like(rawScores)
            elif rawScores.shape != location.shape:
                raise ValueError("Good feature maps must have the same shape")
            count += 1
            delta = rawScores - location
            location += delta / count
            squaredDeviations += delta * (rawScores - location)
        if count < 2:
            raise ValueError("At least two good feature maps are required")
        variance = np.maximum(squaredDeviations / count, 0)
        # Total variance = mean within-position variance + between-position variance.
        globalStd = np.sqrt(variance.mean() + location.var())
        floor = max(float(scale_floor) * globalStd, np.finfo(np.float32).eps)
        if not math.isfinite(floor) or floor > np.finfo(np.float32).max:
            raise ValueError("scale_floor produces an unrepresentable scale")
        self.location_ = location.astype(np.float32)
        self.scale_ = np.maximum(np.sqrt(variance), floor).astype(np.float32)
        self.threshold_ = None
        return self

    def _raw_patch_scores(self, featureMap: ArrayLike) -> FloatArray:
        """Validate a feature map and score it without normalization."""
        if self.embedding_ is None:
            raise RuntimeError("Detector must be fitted before scoring")
        features = np.asarray(featureMap, dtype=np.float32)
        if (
            features.ndim != 3
            or min(features.shape) == 0
            or not np.isfinite(features).all()
        ):
            raise ValueError("featureMap must be a nonempty finite CxHxW array")
        channels, height, width = features.shape
        patches = np.ascontiguousarray(
            features.transpose(1, 2, 0).reshape(-1, channels)
        )
        return -self.embedding_.similarity(patches).reshape(height, width)

    def score_features(
        self,
        featureMap: ArrayLike,
        outputSize: tuple[int, int] | None = None,
    ) -> RFFImageResult:
        """Score a CxHxW map using the max or mean of its largest patch scores."""
        patchScores = self._raw_patch_scores(featureMap)
        if self.location_ is not None:
            if patchScores.shape != self.location_.shape:
                raise ValueError("Feature map shape must match fitted normalization")
            patchScores = (patchScores - self.location_) / self.scale_
        if self.top_fraction == 0:
            score = float(patchScores.max())
        else:
            scores = patchScores.ravel()
            count = math.ceil(self.top_fraction * scores.size)
            score = float(np.partition(scores, scores.size - count)[-count:].mean())
        if outputSize is None:
            anomalyMap = patchScores.copy()
        else:
            outputWidth, outputHeight = outputSize
            if outputWidth <= 0 or outputHeight <= 0:
                raise ValueError("outputSize dimensions must be positive")
            anomalyMap = cv2.resize(
                patchScores, (outputWidth, outputHeight), interpolation=cv2.INTER_LINEAR
            )
        isAnomaly = (
            None if self.threshold_ is None else score > self.threshold_
        )
        return RFFImageResult(score, patchScores, anomalyMap, isAnomaly)

    def calibrate(
        self,
        goodFeatureMaps: Iterable[ArrayLike],
        targetFpr: float = 0.05,
    ) -> float:
        """Select a strict image-score threshold using separate good holdouts."""
        scores = [
            self.score_features(featureMap).score
            for featureMap in goodFeatureMaps
        ]
        threshold, _ = operating_threshold(scores, targetFpr)
        self.threshold_ = threshold
        return threshold

    @property
    def state_bytes(self) -> int:
        """Bytes retained in embedding and optional normalization arrays."""
        if self.embedding_ is None:
            raise RuntimeError("Call fit before measuring fitted state")
        return self.embedding_.state_bytes + sum(
            array.nbytes
            for array in (self.location_, self.scale_)
            if array is not None
        )

    def save(self, path: str | Path) -> None:
        """Save complete detector state without changing embedding checkpoints."""
        if self.embedding_ is None:
            raise RuntimeError("Call fit before saving")
        metadata = {
            "version": 1,
            "kind": "RFFKernelDetector",
            "config": asdict(self.config),
            "top_fraction": self.top_fraction,
            "threshold": self.threshold_,
        }
        with Path(path).open("wb") as file:
            np.savez_compressed(
                file,
                frequencies=self.embedding_.frequencies_,
                phases=self.embedding_.phases_,
                mean=self.embedding_.mean_,
                location=(
                    np.empty(0, dtype=np.float32)
                    if self.location_ is None else self.location_
                ),
                scale=(
                    np.empty(0, dtype=np.float32)
                    if self.scale_ is None else self.scale_
                ),
                metadata=json.dumps(metadata),
            )

    @classmethod
    def load(cls, path: str | Path) -> RFFKernelDetector:
        """Restore aggregation, normalization, calibration, and Fourier state."""
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"].item()))
            if (
                metadata.get("version") != 1
                or metadata.get("kind") != "RFFKernelDetector"
            ):
                raise ValueError("Unsupported detector checkpoint")
            location = archive["location"].copy()
            scale = archive["scale"].copy()
        detector = cls(
            RFFConfig(**metadata["config"]),
            top_fraction=metadata["top_fraction"],
        )
        threshold = metadata["threshold"]
        if threshold is not None and (
            isinstance(threshold, bool)
            or not isinstance(threshold, Real)
            or not math.isfinite(threshold)
        ):
            raise ValueError("Detector checkpoint threshold must be finite or None")
        unnormalized = location.shape == (0,) and scale.shape == (0,)
        if (
            location.dtype != np.float32
            or scale.dtype != np.float32
            or (not unnormalized and (
                location.ndim != 2
                or not all(location.shape)
                or scale.shape != location.shape
            ))
            or not np.isfinite(location).all()
            or not np.isfinite(scale).all()
            or (scale <= 0).any()
        ):
            raise ValueError("Detector checkpoint normalization arrays are invalid")
        detector.embedding_ = RFFMeanEmbedding.load(path)
        if detector.embedding_.frequencies_.shape[1] == 0:
            raise ValueError("Detector checkpoint feature dimensions must be positive")
        if not unnormalized:
            detector.location_ = location
            detector.scale_ = scale
        detector.threshold_ = threshold
        return detector
