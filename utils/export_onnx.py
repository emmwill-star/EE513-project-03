"""Export a fitted PatchCore detector, including its memory, to ONNX."""

import argparse
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.nn import functional as F

from .features import FrozenFeatureExtractor, combine_patch_features
from .patchcore import PatchCoreDetector


def prepare_onnx_input(image: NDArray, imageSize: int) -> NDArray[np.float32]:
    """Normalize one already-resized square uint8 RGB image for ONNX inference."""
    imageArray = np.asarray(image)
    if imageArray.dtype != np.uint8 or imageArray.shape != (imageSize, imageSize, 3):
        raise ValueError(f"Expected a {imageSize} x {imageSize} uint8 RGB image")
    imageFloat = imageArray.astype(np.float32) / np.float32(255)
    mean = np.array((0.485, 0.456, 0.406), dtype=np.float32)
    std = np.array((0.229, 0.224, 0.225), dtype=np.float32)
    normalized = (imageFloat - mean) / std
    return np.ascontiguousarray(normalized.transpose(2, 0, 1)[None])


class _OnnxPatchCore(nn.Module):
    """Frozen CNN plus the calibrated good-patch nearest-neighbor memory."""

    def __init__(
        self, backbone: nn.Module, memory: Tensor, threshold: float, imageSize: int
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.register_buffer("memory", memory.detach().clone())
        self.register_buffer("threshold", torch.tensor(threshold, dtype=torch.float32))
        self.imageSize = imageSize

    def forward(self, normalizedRgb: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        features = combine_patch_features(self.backbone(normalizedRgb))
        patches = features.permute(0, 2, 3, 1).reshape(-1, features.shape[1])
        squaredDistances = (
            (patches * patches).sum(dim=1, keepdim=True)
            + (self.memory * self.memory).sum(dim=1).unsqueeze(0)
            - 2 * torch.matmul(patches, self.memory.T)
        )
        distances = squaredDistances.clamp(min=0).min(dim=1).values.sqrt()
        patchScores = distances.reshape(1, 1, features.shape[2], features.shape[3])
        anomalyMap = F.interpolate(
            patchScores, size=(self.imageSize, self.imageSize),
            mode="bilinear", align_corners=False,
        )
        score = distances.max()
        return score, patchScores, anomalyMap, score > self.threshold


def export_patchcore_onnx(detector: PatchCoreDetector, path: str | Path) -> None:
    """Export a calibrated detector as a single ONNX file, without refitting.

    Input is normalized float32 RGB with shape 1x3ximageSize x imageSize,
    as returned by prepare_onnx_input. Outputs are image score, patch scores
    (1x1xHxW), input-sized anomaly map (1x1ximageSize x imageSize), and a
    boolean decision. The memory and threshold are embedded. The detector
    must already be fitted and calibrated; pretrained weights must be cached
    or downloadable. Float32 matrix-based distances can differ slightly from
    the direct PyTorch implementation near the decision boundary.
    """
    if detector.memory_ is None or detector.threshold_ is None:
        raise ValueError("Detector must be fitted and calibrated before ONNX export")
    outputPath = Path(path)
    if outputPath.exists():
        raise FileExistsError(f"Refusing to overwrite ONNX file: {outputPath}")
    extractor = detector._extractor or FrozenFeatureExtractor(detector.featureConfig)
    imageSize = detector.featureConfig.imageSize
    model = _OnnxPatchCore(
        extractor.model, detector.memory_, detector.threshold_, imageSize
    ).eval()
    example = torch.zeros((1, 3, imageSize, imageSize), dtype=torch.float32)
    with torch.inference_mode():
        torch.onnx.export(
            model,
            (example,),
            str(outputPath),
            input_names=["normalized_rgb"],
            output_names=["score", "patch_scores", "anomaly_map", "is_anomaly"],
            opset_version=17,
            dynamo=False,
        )


def main() -> None:
    """Export an existing calibrated checkpoint without fitting."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Fitted and calibrated NPZ checkpoint")
    parser.add_argument("output", type=Path, help="New ONNX output path")
    args = parser.parse_args()
    detector = PatchCoreDetector.load(args.checkpoint)
    export_patchcore_onnx(detector, args.output)
    print(f"Exported fitted detector to {args.output}")


if __name__ == "__main__":
    main()
