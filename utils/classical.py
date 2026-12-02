"""Classical template-registration baseline for metal-nut inspection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from skimage.measure import label, regionprops

Image = NDArray[np.generic]
MotionModel = Literal["translation", "euclidean", "affine"]

_MOTION_MODELS = {
    "translation": cv2.MOTION_TRANSLATION,
    "euclidean": cv2.MOTION_EUCLIDEAN,
    "affine": cv2.MOTION_AFFINE,
}


@dataclass(frozen=True)
class ClassicalConfig:
    """Parameters for registration, difference segmentation, and scoring."""

    motion_model: MotionModel = "euclidean"
    registration_iterations: int = 100
    registration_epsilon: float = 1e-6
    min_registration_correlation: float = 0.0
    difference_threshold: float = 0.12
    morphology_kernel_size: int = 3
    min_component_area: int = 4
    anomaly_area_threshold: int = 20

    def __post_init__(self) -> None:
        if self.motion_model not in _MOTION_MODELS:
            raise ValueError(f"Unsupported motion model: {self.motion_model}")
        if self.registration_iterations <= 0:
            raise ValueError("registration_iterations must be positive")
        if self.registration_epsilon <= 0:
            raise ValueError("registration_epsilon must be positive")
        if not -1.0 <= self.min_registration_correlation <= 1.0:
            raise ValueError("min_registration_correlation must be in [-1, 1]")
        if not 0.0 <= self.difference_threshold <= 1.0:
            raise ValueError("difference_threshold must be in [0, 1]")
        if self.morphology_kernel_size <= 0 or self.morphology_kernel_size % 2 == 0:
            raise ValueError("morphology_kernel_size must be a positive odd number")
        if self.min_component_area <= 0 or self.anomaly_area_threshold <= 0:
            raise ValueError("component area thresholds must be positive")


@dataclass(frozen=True)
class RegionMeasurement:
    """Stable, serializable subset of a connected region's properties."""

    label: int
    area: int
    bbox: tuple[int, int, int, int]
    centroid: tuple[float, float]
    eccentricity: float
    major_axis_length: float
    minor_axis_length: float
    solidity: float


@dataclass(frozen=True)
class ClassicalResult:
    """Intermediate images and region measurements for one inspected image."""

    aligned_image: Image
    difference_image: NDArray[np.float32]
    valid_mask: NDArray[np.bool_]
    anomaly_mask: NDArray[np.bool_]
    regions: tuple[RegionMeasurement, ...]
    score: int
    is_anomaly: bool


def _gray_float(image: Image) -> NDArray[np.float32]:
    """Convert uint images or normalized float images to grayscale in [0, 1]."""
    image_array = np.asarray(image)
    if image_array.size == 0:
        raise ValueError("Images must not be empty")
    supported_dtypes = (np.uint8, np.uint16, np.float32, np.float64)
    if image_array.dtype not in supported_dtypes:
        raise TypeError("Images must use uint8, uint16, float32, or float64")

    if image_array.dtype.kind == "f":
        image_array = image_array.astype(np.float32)
        if not np.isfinite(image_array).all():
            raise ValueError("Images must contain only finite pixel values")
        if image_array.min() < 0.0 or image_array.max() > 1.0:
            raise ValueError("Floating-point images must be normalized to [0, 1]")

    if image_array.ndim == 3:
        if image_array.shape[2] == 3:
            image_array = cv2.cvtColor(image_array, cv2.COLOR_BGR2GRAY)
        elif image_array.shape[2] == 4:
            image_array = cv2.cvtColor(image_array, cv2.COLOR_BGRA2GRAY)
        else:
            raise ValueError("Color images must have 3 (BGR) or 4 (BGRA) channels")
    elif image_array.ndim != 2:
        raise ValueError("Images must be 2D grayscale or 3D color arrays")

    if image_array.dtype.kind == "u":
        image_float = image_array.astype(np.float32) / np.iinfo(image_array.dtype).max
    else:
        image_float = image_array.astype(np.float32)

    return image_float


def _validate_pair(
    image: Image, reference: Image
) -> tuple[Image, NDArray[np.float32], NDArray[np.float32]]:
    image_array = np.asarray(image)
    reference_array = np.asarray(reference)
    image_gray = _gray_float(image_array)
    reference_gray = _gray_float(reference_array)
    if image_gray.shape != reference_gray.shape:
        raise ValueError("Image and reference must have matching spatial dimensions")
    return image_array, image_gray, reference_gray


def _register(
    image: Image,
    image_gray: NDArray[np.float32],
    reference_gray: NDArray[np.float32],
    config: ClassicalConfig,
) -> tuple[Image, float, NDArray[np.bool_]]:
    height, width = reference_gray.shape
    warp_matrix = np.eye(2, 3, dtype=np.float32)
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        config.registration_iterations,
        config.registration_epsilon,
    )
    try:
        correlation, warp_matrix = cv2.findTransformECC(
            reference_gray,
            image_gray,
            warp_matrix,
            _MOTION_MODELS[config.motion_model],
            criteria,
        )
    except cv2.error as error:
        raise RuntimeError("ECC image registration failed to converge") from error

    correlation = float(np.clip(correlation, -1.0, 1.0))
    if correlation < config.min_registration_correlation:
        raise RuntimeError(
            f"Registration correlation {correlation:.4f} is below the "
            f"minimum {config.min_registration_correlation:.4f}"
        )

    aligned = cv2.warpAffine(
        image,
        warp_matrix,
        (width, height),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    valid_mask = cv2.warpAffine(
        np.ones((height, width), dtype=np.uint8),
        warp_matrix,
        (width, height),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    return aligned, correlation, valid_mask


def register_image(
    image: Image,
    reference: Image,
    config: ClassicalConfig = ClassicalConfig(),
) -> tuple[Image, float]:
    """Register an image to a reference with ECC and return (aligned, correlation)."""
    image_array, image_gray, reference_gray = _validate_pair(image, reference)
    aligned, correlation, _ = _register(
        image_array, image_gray, reference_gray, config
    )
    return aligned, correlation


class ClassicalTemplateDetector:
    """Fit a good-part template and score anomalies by largest difference region."""

    def __init__(self, config: ClassicalConfig = ClassicalConfig()) -> None:
        self.config = config
        self.template_: NDArray[np.float32] | None = None

    def fit(self, good_images: Iterable[Image]) -> ClassicalTemplateDetector:
        """Register good images to the first image and average their grayscale values."""
        images = [np.asarray(image) for image in good_images]
        if not images:
            raise ValueError("At least one good training image is required")

        reference = images[0]
        reference_gray = _gray_float(reference)
        height, width = reference_gray.shape
        image_sum = reference_gray.copy()
        support = np.ones((height, width), dtype=np.uint32)
        for image in images[1:]:
            image_array, image_gray, _ = _validate_pair(image, reference)
            aligned, _, valid_mask = _register(
                image_array, image_gray, reference_gray, self.config
            )
            aligned_gray = _gray_float(aligned)
            image_sum[valid_mask] += aligned_gray[valid_mask]
            support[valid_mask] += 1

        self.template_ = np.zeros_like(image_sum)
        np.divide(image_sum, support, out=self.template_, where=support > 0)
        return self

    def predict(self, image: Image) -> ClassicalResult:
        """Register and segment an image, returning its largest-region area score."""
        if self.template_ is None:
            raise RuntimeError("Detector must be fitted before prediction")

        image_array, image_gray, template = _validate_pair(image, self.template_)
        aligned, _, valid_mask = _register(
            image_array, image_gray, template, self.config
        )
        aligned_gray = _gray_float(aligned)
        difference = np.where(valid_mask, np.abs(aligned_gray - template), 0.0)
        mask = (difference >= self.config.difference_threshold).astype(np.uint8)
        kernel_size = self.config.morphology_kernel_size
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask[~valid_mask] = 0

        labeled = label(mask, connectivity=2)
        all_regions = regionprops(labeled)
        regions = tuple(
            RegionMeasurement(
                label=region.label,
                area=int(region.area),
                bbox=tuple(int(value) for value in region.bbox),
                centroid=tuple(float(value) for value in region.centroid),
                eccentricity=float(region.eccentricity),
                major_axis_length=float(region.axis_major_length),
                minor_axis_length=float(region.axis_minor_length),
                solidity=float(region.solidity),
            )
            for region in all_regions
            if region.area >= self.config.min_component_area
        )
        kept_labels = {region.label for region in regions}
        anomaly_mask = np.isin(labeled, tuple(kept_labels))
        score = max((int(region.area) for region in regions), default=0)

        return ClassicalResult(
            aligned_image=aligned,
            difference_image=difference.astype(np.float32, copy=False),
            valid_mask=valid_mask,
            anomaly_mask=anomaly_mask,
            regions=regions,
            score=score,
            is_anomaly=score >= self.config.anomaly_area_threshold,
        )
