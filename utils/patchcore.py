"""PatchCore-style good-patch memory and nearest-neighbor anomaly scoring."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.nn import functional as F

from .features import BACKBONE_WEIGHTS, FEATURE_LAYERS, FeatureConfig, FrozenFeatureExtractor


@dataclass(frozen=True)
class PatchCoreConfig:
    """Bound memory and distance workspaces; seed controls uniform patch sampling."""

    maxMemoryPatches: int = 10_000
    seed: int = 0
    queryChunkSize: int = 256
    memoryChunkSize: int = 1024

    def __post_init__(self) -> None:
        for name in ("maxMemoryPatches", "queryChunkSize", "memoryChunkSize"):
            value = getattr(self, name)
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")


@dataclass(frozen=True)
class PatchCoreResult:
    """Raw patch distances, input-sized map, and maximum-patch image score."""

    score: float
    anomalyMap: NDArray[np.float32]
    patchScores: NDArray[np.float32]
    isAnomaly: bool | None


def nearest_neighbor_distances(
    queries: Tensor,
    memory: Tensor,
    queryChunkSize: int = 256,
    memoryChunkSize: int = 1024,
) -> Tensor:
    """Compute each query's exact minimum Euclidean distance using bounded blocks."""
    for name, value in (("queries", queries), ("memory", memory)):
        if value.ndim != 2 or value.shape[0] == 0 or value.shape[1] == 0:
            raise ValueError(f"{name} must be a nonempty 2D tensor")
        if value.dtype != torch.float32 or value.device.type != "cpu":
            raise ValueError(f"{name} must be a CPU float32 tensor")
        if not torch.isfinite(value).all():
            raise ValueError(f"{name} must contain only finite values")
    if queries.shape[1] != memory.shape[1]:
        raise ValueError("Query and memory feature dimensions must match")
    if queryChunkSize <= 0 or memoryChunkSize <= 0:
        raise ValueError("Distance chunk sizes must be positive")

    distances = torch.empty(queries.shape[0], dtype=torch.float32)
    with torch.inference_mode():
        for start in range(0, queries.shape[0], queryChunkSize):
            queryBlock = queries[start:start + queryChunkSize]
            best = torch.full((len(queryBlock),), float("inf"))
            for memoryStart in range(0, memory.shape[0], memoryChunkSize):
                memoryBlock = memory[memoryStart:memoryStart + memoryChunkSize]
                blockDistances = torch.cdist(
                    queryBlock, memoryBlock, compute_mode="donot_use_mm_for_euclid_dist"
                )
                best = torch.minimum(best, blockDistances.min(dim=1).values)
            distances[start:start + len(queryBlock)] = best
    return distances


class PatchCoreDetector:
    """Fit on good RGB images only; score novel patches using frozen CNN features.

    The bounded memory is a seeded uniform sample, not the paper's greedy
    coreset. Scores use plain 1-NN distance without neighborhood reweighting.
    The pretrained extractor is initialized lazily on the first fit/predict.
    """

    def __init__(
        self,
        config: PatchCoreConfig = PatchCoreConfig(),
        featureConfig: FeatureConfig = FeatureConfig(),
    ) -> None:
        self.config = config
        self.featureConfig = featureConfig
        self.memory_: Tensor | None = None
        self.threshold_: float | None = None
        self._extractor: FrozenFeatureExtractor | None = None

    def _extract(self, image: NDArray) -> Tensor:
        if self._extractor is None:
            self._extractor = FrozenFeatureExtractor(self.featureConfig)
        return self._extractor(image)

    def fit(self, goodImages: Iterable[NDArray]) -> PatchCoreDetector:
        """Stream good images into a reproducible uniform sample of patch features.

        Input iteration order must be stable for reproducibility. A successful
        refit clears any previously calibrated threshold.
        """
        rng = np.random.default_rng(self.config.seed)
        memory: Tensor | None = None
        priorities = np.empty(0)
        for image in goodImages:
            features = self._extract(image)
            patches = features.permute(1, 2, 0).reshape(-1, features.shape[0]).clone()
            memory = patches if memory is None else torch.cat((memory, patches))
            priorities = np.concatenate((priorities, rng.random(len(patches))))
            if len(priorities) > self.config.maxMemoryPatches:
                keep = np.argpartition(priorities, self.config.maxMemoryPatches - 1)[
                    :self.config.maxMemoryPatches
                ]
                memory = memory[torch.from_numpy(keep.copy())]
                priorities = priorities[keep]

        if memory is None:
            raise ValueError("At least one good training image is required")
        self.memory_ = memory.contiguous()
        self.threshold_ = None
        return self

    def predict(self, image: NDArray) -> PatchCoreResult:
        """Score one RGB image; isAnomaly is None until holdout calibration."""
        if self.memory_ is None:
            raise RuntimeError("Detector must be fitted before prediction")
        features = self._extract(image)
        channels, height, width = features.shape
        patches = features.permute(1, 2, 0).reshape(-1, channels)
        distances = nearest_neighbor_distances(
            patches, self.memory_, self.config.queryChunkSize, self.config.memoryChunkSize
        )
        patchScores = distances.reshape(height, width)
        anomalyMap = F.interpolate(
            patchScores[None, None],
            size=np.asarray(image).shape[:2],
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        score = float(distances.max())
        return PatchCoreResult(
            score=score,
            anomalyMap=anomalyMap.numpy().copy(),
            patchScores=patchScores.numpy().copy(),
            isAnomaly=None if self.threshold_ is None else score > self.threshold_,
        )

    def calibrate(self, goodImages: Iterable[NDArray], targetFpr: float = 0.05) -> float:
        """Choose a conservative empirical threshold on separate held-out good images.

        Decisions use score > threshold, so ties cannot inflate the observed FPR.
        This bounds holdout FPR, not the unknown future/test FPR.
        """
        if not math.isfinite(targetFpr) or not 0 <= targetFpr < 1:
            raise ValueError("targetFpr must be finite and in [0, 1)")
        scores = sorted(self.predict(image).score for image in goodImages)
        if not scores:
            raise ValueError("At least one held-out good image is required")
        allowed = math.floor(targetFpr * len(scores))
        self.threshold_ = scores[len(scores) - allowed - 1]
        return self.threshold_

    def save(self, path: str | Path) -> None:
        """Save the CPU memory, threshold, and feature/scorer configuration as NPZ."""
        if self.memory_ is None:
            raise RuntimeError("Detector must be fitted before saving")
        metadata = {
            "version": 1,
            "weights": BACKBONE_WEIGHTS,
            "layers": list(FEATURE_LAYERS),
            "config": asdict(self.config),
            "featureConfig": asdict(self.featureConfig),
            "threshold": self.threshold_,
        }
        with Path(path).open("wb") as file:
            np.savez_compressed(
                file, memory=self.memory_.numpy(), metadata=json.dumps(metadata)
            )

    @classmethod
    def load(cls, path: str | Path) -> PatchCoreDetector:
        """Restore fitted state without pickle or downloading backbone weights yet."""
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"].item()))
            memory = archive["memory"].copy()
        if (
            metadata["version"] != 1
            or metadata["weights"] != BACKBONE_WEIGHTS
            or metadata["layers"] != list(FEATURE_LAYERS)
        ):
            raise ValueError("Unsupported PatchCore checkpoint or feature definition")
        detector = cls(
            PatchCoreConfig(**metadata["config"]), FeatureConfig(**metadata["featureConfig"])
        )
        if (
            memory.dtype != np.float32
            or memory.ndim != 2
            or min(memory.shape) == 0
            or memory.shape[0] > detector.config.maxMemoryPatches
            or not np.isfinite(memory).all()
        ):
            raise ValueError("Checkpoint memory must be a finite nonempty float32 matrix")
        threshold = metadata["threshold"]
        if threshold is not None and (
            not isinstance(threshold, (int, float))
            or not math.isfinite(threshold)
            or threshold < 0
        ):
            raise ValueError("Checkpoint threshold must be finite and nonnegative")
        detector.memory_ = torch.from_numpy(memory)
        detector.threshold_ = threshold
        return detector
