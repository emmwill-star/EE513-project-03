import cv2
import numpy as np
import pytest

from utils.classical import (
    ClassicalConfig,
    ClassicalTemplateDetector,
    register_image,
)


def _fixture_image() -> np.ndarray:
    image = np.zeros((96, 96), dtype=np.uint8)
    cv2.rectangle(image, (22, 24), (72, 70), 150, thickness=-1)
    cv2.circle(image, (47, 47), 12, 240, thickness=-1)
    return image


def _translate(image: np.ndarray, x: float, y: float) -> np.ndarray:
    transform = np.float32([[1, 0, x], [0, 1, y]])
    return cv2.warpAffine(image, transform, (image.shape[1], image.shape[0]))


def test_registration_aligns_known_translation() -> None:
    reference = _fixture_image()
    shifted = _translate(reference, 4, -3)

    aligned, correlation = register_image(shifted, reference)

    assert correlation > 0.9
    assert np.mean(np.abs(aligned.astype(float) - reference)) < 2.0


def test_detector_reports_inserted_region_and_components() -> None:
    base = _fixture_image()
    detector = ClassicalTemplateDetector(
        ClassicalConfig(
            difference_threshold=0.08,
            min_component_area=5,
            anomaly_area_threshold=15,
        )
    ).fit([base, base.copy()])
    defective = base.copy()
    cv2.rectangle(defective, (38, 38), (44, 44), 0, thickness=-1)

    result = detector.predict(defective)

    assert result.difference_image.shape == base.shape
    assert result.anomaly_mask.dtype == np.bool_
    assert result.score >= 15
    assert result.is_anomaly
    assert result.regions
    assert result.anomaly_mask[41, 41]


def test_registration_borders_are_excluded_from_anomaly_score() -> None:
    base = _fixture_image()
    detector = ClassicalTemplateDetector(
        ClassicalConfig(
            difference_threshold=0.08,
            min_component_area=5,
            anomaly_area_threshold=15,
        )
    ).fit([base, _translate(base, 4, -3)])

    result = detector.predict(_translate(base, 4, -3))

    assert not result.is_anomaly
    assert np.count_nonzero(result.valid_mask) < base.size
    assert np.all(result.anomaly_mask[~result.valid_mask] == 0)


def test_fit_rejects_empty_training_data() -> None:
    with pytest.raises(ValueError, match="At least one"):
        ClassicalTemplateDetector().fit([])


def test_prediction_requires_a_fitted_detector() -> None:
    with pytest.raises(RuntimeError, match="must be fitted"):
        ClassicalTemplateDetector().predict(_fixture_image())


def test_config_rejects_even_morphology_kernel() -> None:
    with pytest.raises(ValueError, match="positive odd"):
        ClassicalConfig(morphology_kernel_size=2)
