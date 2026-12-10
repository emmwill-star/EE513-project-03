"""Classical template-registration baseline for metal-nut inspection."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

from .evaluation import operating_threshold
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

    rotation_search: bool = False
    rotation_step_degrees: int = 30
    registration_size: int = 96
    refinement_candidates: int = 2
    min_valid_fraction: float = 0.0
    min_fit_fraction: float = 0.8
    min_support_fraction: float = 0.8
    score_mode: Literal["area", "standardized_patch"] = "area"
    variability_floor: float = 0.02
    standardized_threshold: float = 3.0
    patch_size: int = 9
    apply_opening: bool = True

    def __post_init__(self) -> None:
        if self.score_mode not in ("area", "standardized_patch"):
            raise ValueError("Unsupported score mode")
        if self.rotation_search and self.motion_model != "euclidean":
            raise ValueError("Rotation search requires euclidean motion")
        if self.rotation_step_degrees <= 0 or 360 % self.rotation_step_degrees:
            raise ValueError("rotation_step_degrees must divide 360")
        if self.registration_size < 16 or self.refinement_candidates < 1:
            raise ValueError("Invalid rotation-search resolution or candidate count")
        for value in (self.min_fit_fraction, self.min_support_fraction):
            if not 0 < value <= 1:
                raise ValueError("Fit and support fractions must be in (0, 1]")
        if not 0 <= self.min_valid_fraction <= 1:
            raise ValueError("min_valid_fraction must be in [0, 1]")
        if not math.isfinite(self.variability_floor) or self.variability_floor <= 0:
            raise ValueError("variability_floor must be finite and positive")
        if not math.isfinite(self.standardized_threshold) or self.standardized_threshold <= 0:
            raise ValueError("standardized_threshold must be finite and positive")
        if self.patch_size <= 0 or self.patch_size % 2 == 0:
            raise ValueError("patch_size must be a positive odd number")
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


def classical_config(variant: str = "robust") -> ClassicalConfig:
    """Return one of the prespecified baseline/registration/robust variants."""
    if variant == "legacy":
        return ClassicalConfig()
    if variant not in ("registration", "robust"):
        raise ValueError(f"Unknown classical variant: {variant}")
    config = ClassicalConfig(
        rotation_search=True, min_registration_correlation=0.5,
        min_valid_fraction=0.7,
    )
    if variant == "robust":
        config = replace(config, score_mode="standardized_patch", apply_opening=False)
    return config


class RegistrationError(RuntimeError):
    """An image could not be registered with sufficient quality/support."""


@dataclass(frozen=True)
class RegistrationDiagnostics:
    correlation: float
    warp_matrix: NDArray[np.float32]
    valid_fraction: float
    initial_angle: float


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
    score: float
    is_anomaly: bool | None
    registration: RegistrationDiagnostics
    standardized_residual: NDArray[np.float32]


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


def _warp_support(shape, warp, *, conservative: bool) -> NDArray[np.bool_]:
    height, width = shape
    support = cv2.warpAffine(
        np.ones(shape, dtype=np.float32), warp, (width, height),
        flags=(cv2.INTER_LINEAR if conservative else cv2.INTER_NEAREST)
        | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT,
    )
    return support >= 1.0 - 1e-6


def _register(
    image: Image,
    image_gray: NDArray[np.float32],
    reference_gray: NDArray[np.float32],
    config: ClassicalConfig,
) -> tuple[Image, RegistrationDiagnostics, NDArray[np.bool_]]:
    height, width = reference_gray.shape
    if float(reference_gray.std()) < 1e-6 or float(image_gray.std()) < 1e-6:
        identity = np.eye(2, 3, dtype=np.float32)
        aligned = cv2.warpAffine(
            image,
            identity,
            (width, height),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        valid_mask = np.ones((height, width), dtype=np.bool_)
        diagnostics = RegistrationDiagnostics(1.0, identity.copy(), 1.0, 0.0)
        return aligned, diagnostics, valid_mask
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        config.registration_iterations, config.registration_epsilon,
    )

    def refine(reference, moving, initial, angle):
        try:
            correlation, warp = cv2.findTransformECC(
                reference, moving, initial.copy(),
                _MOTION_MODELS[config.motion_model], criteria,
            )
        except cv2.error:
            return None
        if not np.isfinite(correlation) or not np.isfinite(warp).all():
            return None
        if np.linalg.det(warp[:, :2]) <= 1e-6:
            return None
        valid = _warp_support(reference.shape, warp, conservative=config.rotation_search)
        if valid.mean() < config.min_valid_fraction:
            return None
        return float(np.clip(correlation, -1, 1)), warp, angle, valid

    starts = [(np.eye(2, 3, dtype=np.float32), 0.0)]
    if config.rotation_search:
        scale = min(1.0, config.registration_size / max(height, width))
        small_width, small_height = max(1, round(width * scale)), max(1, round(height * scale))
        reference_small = cv2.resize(reference_gray, (small_width, small_height), interpolation=cv2.INTER_AREA)
        image_small = cv2.resize(image_gray, (small_width, small_height), interpolation=cv2.INTER_AREA)
        candidates = []
        for angle in range(0, 360, config.rotation_step_degrees):
            initial = cv2.getRotationMatrix2D(
                ((small_width - 1) / 2, (small_height - 1) / 2), angle, 1,
            ).astype(np.float32)
            candidate = refine(reference_small, image_small, initial, angle)
            if candidate is not None:
                candidates.append(candidate)
        candidates.sort(key=lambda candidate: candidate[0], reverse=True)
        starts = []
        # Resize uses pixel-center coordinates, not simply scaled translations.
        scale_x, scale_y = small_width / width, small_height / height
        resize_transform = np.array([
            [scale_x, 0, (scale_x - 1) / 2],
            [0, scale_y, (scale_y - 1) / 2], [0, 0, 1],
        ])
        for _, warp, angle, _ in candidates[:config.refinement_candidates]:
            homogeneous = np.vstack((warp, [0, 0, 1]))
            full_warp = np.linalg.inv(resize_transform) @ homogeneous @ resize_transform
            starts.append((full_warp[:2].astype(np.float32), angle))

    refined = [candidate for initial, angle in starts
               if (candidate := refine(reference_gray, image_gray, initial, angle)) is not None]
    if not refined:
        raise RegistrationError("ECC registration failed: no valid converged candidate")
    correlation, warp_matrix, angle, valid_mask = max(refined, key=lambda candidate: candidate[0])
    if correlation < config.min_registration_correlation:
        raise RegistrationError(
            f"Registration correlation {correlation:.4f} is below the "
            f"minimum {config.min_registration_correlation:.4f}"
        )
    aligned = cv2.warpAffine(
        image, warp_matrix, (width, height),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    diagnostics = RegistrationDiagnostics(correlation, warp_matrix.copy(), float(valid_mask.mean()), angle)
    return aligned, diagnostics, valid_mask


def register_image(
    image: Image,
    reference: Image,
    config: ClassicalConfig = ClassicalConfig(),
) -> tuple[Image, float]:
    """Register an image to a reference with ECC and return (aligned, correlation)."""
    image_array, image_gray, reference_gray = _validate_pair(image, reference)
    aligned, diagnostics, _ = _register(
        image_array, image_gray, reference_gray, config
    )
    return aligned, diagnostics.correlation


class ClassicalTemplateDetector:
    """Register good parts and model their normal spatial appearance variation."""

    def __init__(self, config: ClassicalConfig = ClassicalConfig()) -> None:
        self.config = config
        self.template_: NDArray[np.float32] | None = None
        self.reference_: NDArray[np.float32] | None = None
        self.variability_: NDArray[np.float32] | None = None
        self.support_mask_: NDArray[np.bool_] | None = None
        self.threshold_: float | None = None
        self.holdout_scores_: tuple[float, ...] = ()
        self.fit_diagnostics_: list[dict] = []

    def fit(self, good_images: Iterable[Image]) -> ClassicalTemplateDetector:
        """Fit supported mean/median statistics without silently accepting failures."""
        self.template_ = None
        self.threshold_ = None
        self.holdout_scores_ = ()
        self.fit_diagnostics_ = []
        images = [np.asarray(image) for image in good_images]
        if not images:
            raise ValueError("At least one good training image is required")
        reference = images[0]
        reference_gray = _gray_float(reference)
        self.reference_ = reference_gray.copy()
        stack = [reference_gray.copy()]
        support = np.ones(reference_gray.shape, dtype=np.uint32)
        image_sum = reference_gray.copy()
        self.fit_diagnostics_.append({"index": 0, "accepted": True, "reference": True})
        for index, image in enumerate(images[1:], start=1):
            image_array, image_gray, _ = _validate_pair(image, reference)
            try:
                aligned, diagnostics, valid_mask = _register(
                    image_array, image_gray, reference_gray, self.config
                )
            except RegistrationError as error:
                self.fit_diagnostics_.append({"index": index, "accepted": False, "error": str(error)})
                if not self.config.rotation_search:
                    raise
                continue
            aligned_gray = _gray_float(aligned)
            image_sum[valid_mask] += aligned_gray[valid_mask]
            support[valid_mask] += 1
            stack.append(np.where(valid_mask, aligned_gray, np.nan))
            self.fit_diagnostics_.append({
                "index": index, "accepted": True,
                "correlation": diagnostics.correlation,
                "validFraction": diagnostics.valid_fraction,
                "initialAngle": diagnostics.initial_angle,
                "warpMatrix": diagnostics.warp_matrix.tolist(),
            })
        if len(stack) < math.ceil(self.config.min_fit_fraction * len(images)):
            raise RegistrationError(f"Only {len(stack)}/{len(images)} fit images registered acceptably")
        robust = self.config.score_mode == "standardized_patch"
        aligned_stack = np.stack(stack)
        median = np.nanmedian(aligned_stack, axis=0)
        variability = 1.4826 * np.nanmedian(np.abs(aligned_stack - median), axis=0)
        self.variability_ = np.maximum(variability, self.config.variability_floor).astype(np.float32)
        self.support_mask_ = support >= math.ceil(self.config.min_support_fraction * len(stack))
        if not self.support_mask_.any():
            raise RegistrationError("No sufficiently supported template pixels")
        template = median if robust else image_sum / support
        self.template_ = template.astype(np.float32)
        return self

    def calibrate(self, good_images: Iterable[Image], *, target_fpr: float = 0.05) -> float:
        """Calibrate strict score > threshold decisions; failures abort calibration."""
        self.threshold_ = None
        self.holdout_scores_ = ()
        scores = tuple(float(self.predict(image).score) for image in good_images)
        threshold, _ = operating_threshold(scores, target_fpr)
        self.holdout_scores_ = scores
        self.threshold_ = threshold
        return threshold

    def predict(self, image: Image) -> ClassicalResult:
        """Register and score an image against the fitted normal template."""
        if self.template_ is None:
            raise RuntimeError("Detector must be fitted before prediction")

        image_array, image_gray, template = _validate_pair(image, self.template_)
        if self.reference_ is None:
            raise RuntimeError("Detector reference is unavailable")
        reference_gray = _gray_float(self.reference_)
        aligned, registration, valid_mask = _register(
            image_array, image_gray, reference_gray, self.config
        )
        aligned_gray = _gray_float(aligned)
        difference = np.where(valid_mask, np.abs(aligned_gray - template), 0.0)
        standardized = np.zeros_like(difference)
        if self.variability_ is not None:
            variability = np.where(
                valid_mask & (self.support_mask_ if self.support_mask_ is not None else valid_mask),
                self.variability_,
                np.inf,
            )
            standardized = np.divide(
                difference,
                variability,
                out=np.zeros_like(difference),
                where=np.isfinite(variability) & (variability > 0),
            )

        if self.config.score_mode == "standardized_patch":
            patch_radius = self.config.patch_size // 2
            kernel = np.ones((self.config.patch_size, self.config.patch_size), np.float32)
            kernel /= kernel.size
            patch_average = cv2.filter2D(
                standardized.astype(np.float32),
                -1,
                kernel,
                borderType=cv2.BORDER_CONSTANT,
            )
            patch_average[~valid_mask] = 0
            patch_average[~self.support_mask_] = 0
            standardized_mask = (
                patch_average >= self.config.standardized_threshold
            ).astype(np.uint8)
            mask = cv2.dilate(
                standardized_mask,
                cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE,
                    (patch_radius * 2 + 1, patch_radius * 2 + 1),
                ),
            )
            score = float(np.max(patch_average, initial=0))
            is_anomaly = score > self.config.standardized_threshold
        else:
            mask = (difference >= self.config.difference_threshold).astype(np.uint8)
            kernel_size = self.config.morphology_kernel_size
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
            )
            if self.config.apply_opening:
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            score = 0.0
            is_anomaly = False
        if not self.config.apply_opening and self.config.score_mode == "standardized_patch":
            pass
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
        if self.config.score_mode == "area":
            score = float(max((int(region.area) for region in regions), default=0))
            is_anomaly = score >= self.config.anomaly_area_threshold

        return ClassicalResult(
            aligned_image=aligned,
            difference_image=difference.astype(np.float32, copy=False),
            valid_mask=valid_mask,
            anomaly_mask=anomaly_mask,
            regions=regions,
            score=score,
            is_anomaly=is_anomaly,
            registration=registration,
            standardized_residual=standardized.astype(np.float32, copy=False),
        )
