"""Shared frozen ImageNet features for the learned inspection methods."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2
from torchvision.models.feature_extraction import create_feature_extractor

BACKBONE_WEIGHTS = "Wide_ResNet50_2_Weights.IMAGENET1K_V1"
FEATURE_LAYERS = ("layer2", "layer3")


@dataclass(frozen=True)
class FeatureConfig:
    """Resize the entire RGB image to imageSize squared, without a center crop."""

    imageSize: int = 256

    def __post_init__(self) -> None:
        if not isinstance(self.imageSize, int) or self.imageSize < 32:
            raise ValueError("imageSize must be an integer of at least 32")


def combine_patch_features(features: Mapping[str, Tensor]) -> Tensor:
    """Pool and spatially align backbone features into concatenated descriptors."""
    lowFeatures = F.avg_pool2d(features["layer2"], 3, stride=1, padding=1)
    highFeatures = F.avg_pool2d(features["layer3"], 3, stride=1, padding=1)
    highFeatures = F.interpolate(
        highFeatures, size=lowFeatures.shape[-2:], mode="bilinear", align_corners=False
    )
    return torch.cat((lowFeatures, highFeatures), dim=1)


def preprocess_rgb(image: NDArray, config: FeatureConfig = FeatureConfig()) -> Tensor:
    """Return normalized 1x3xHxW CPU input from HxWx3 RGB uint8 or [0, 1] floats.

    Raises ValueError for invalid shapes/ranges and TypeError for other dtypes.
    OpenCV callers must convert BGR to RGB before calling this function.
    """
    imageArray = np.asarray(image)
    if imageArray.ndim != 3 or imageArray.shape[2] != 3 or imageArray.size == 0:
        raise ValueError("Expected a nonempty HxWx3 RGB image")
    if imageArray.dtype == np.uint8:
        imageArray = imageArray.astype(np.float32) / 255.0
    elif imageArray.dtype in (np.float32, np.float64):
        if not np.isfinite(imageArray).all() or imageArray.min() < 0 or imageArray.max() > 1:
            raise ValueError("Floating-point RGB images must be finite and in [0, 1]")
        imageArray = imageArray.astype(np.float32)
    else:
        raise TypeError("RGB images must use uint8, float32, or float64")

    imageTensor = torch.from_numpy(np.ascontiguousarray(imageArray)).permute(2, 0, 1)[None]
    imageTensor = F.interpolate(
        imageTensor,
        size=(config.imageSize, config.imageSize),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    mean = imageTensor.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
    std = imageTensor.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
    return (imageTensor - mean) / std


class FrozenFeatureExtractor:
    """Extract pooled layer2/layer3 patch descriptors using a frozen CPU backbone.

    Construction downloads the named pretrained weights if not already cached.
    Calling returns a CxHxW CPU float32 tensor (1536x32x32 for 256x256 input).
    """

    def __init__(self, config: FeatureConfig = FeatureConfig()) -> None:
        self.config = config
        backbone = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1)
        self.model: nn.Module = create_feature_extractor(
            backbone, return_nodes={name: name for name in FEATURE_LAYERS}
        ).eval()
        self.model.requires_grad_(False)

    @torch.inference_mode()
    def __call__(self, image: NDArray) -> Tensor:
        """Return spatially aligned, concatenated descriptors for one RGB image."""
        self.model.eval()
        features = self.model(preprocess_rgb(image, self.config))
        return combine_patch_features(features)[0].contiguous()
