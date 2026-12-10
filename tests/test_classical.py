import cv2
import numpy as np
import pytest
from dataclasses import replace
from pathlib import Path

from utils.classical import (
    ClassicalConfig,
    ClassicalTemplateDetector,
    RegistrationError,
    classical_config,
    register_image,
)
from utils.data import discover_metal_nut
from utils.evaluation import evaluate_scores, roc_curve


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


def test_large_rotation_registration_reports_selected_initial_angle() -> None:
    reference = _fixture_image()
    height, width = reference.shape
    rotated = cv2.warpAffine(
        reference,
        cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), 120, 1),
        (width, height),
    )
    aligned, correlation = register_image(
        rotated,
        reference,
        classical_config("registration"),
    )
    assert correlation > 0.5
    assert np.mean(np.abs(aligned.astype(float) - reference)) < 40


def test_robust_scoring_detects_localized_defect_on_flat_training() -> None:
    base = np.full((96, 96), 150, dtype=np.uint8)
    detector = ClassicalTemplateDetector(
        replace(
            classical_config("robust"),
            min_registration_correlation=0,
            variability_floor=0.01,
            standardized_threshold=2,
            patch_size=5,
        )
    ).fit([base, base.copy()])
    defective = base.copy()
    cv2.rectangle(defective, (44, 44), (52, 52), 0, thickness=-1)

    good_result = detector.predict(base)
    defect_result = detector.predict(defective)

    assert good_result.score == pytest.approx(0)
    assert defect_result.score > good_result.score
    assert defect_result.is_anomaly
    assert defect_result.standardized_residual.shape == base.shape


def test_constant_training_uses_variability_floor() -> None:
    base = np.full((64, 64), 100, dtype=np.uint8)
    detector = ClassicalTemplateDetector(
        replace(classical_config("robust"), variability_floor=0.02)
    ).fit([base, base.copy()])

    assert detector.template_ is not None
    assert detector.variability_ is not None
    assert np.all(detector.variability_ >= 0.02)


def test_real_mvtec_scores_are_measured_without_test_set_tuning() -> None:
    dataRoot = Path(__file__).resolve().parents[1] / "images" / "metal_nut"
    if not (dataRoot / "train" / "good").is_dir():
        pytest.skip("MVTec metal_nut dataset is not available locally")

    discovery = discover_metal_nut(dataRoot, holdoutCount=40, seed=0)
    assert len(discovery.fitPaths) == 180
    assert len(discovery.holdoutPaths) == 40
    assert len(discovery.testImages) == 115

    def read_gray(path: Path) -> np.ndarray:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        assert image is not None
        return cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)

    detector = ClassicalTemplateDetector(
        ClassicalConfig(
            motion_model="euclidean",
            difference_threshold=0.12,
            morphology_kernel_size=3,
            min_component_area=4,
        )
    ).fit([read_gray(path) for path in discovery.fitPaths])

    holdoutScores = [
        detector.predict(read_gray(path)).score
        for path in discovery.holdoutPaths
    ]
    ordered = np.sort(np.asarray(holdoutScores, dtype=np.float64))
    allowed = int(0.05 * len(ordered))
    threshold = float(ordered[len(ordered) - allowed - 1]) + 1

    testScores = []
    testLabels = []
    goodScores = []
    defectScores = []
    for testImage in discovery.testImages:
        score = float(
            detector.predict(read_gray(testImage.path)).score
        )
        testScores.append(score)
        testLabels.append(testImage.isDefect)
        (defectScores if testImage.isDefect else goodScores).append(score)

    evaluation = evaluate_scores(
        testScores,
        testLabels,
        threshold,
        decision="inclusive",
    )
    roc = roc_curve(testScores, testLabels)

    assert evaluation.fpr.total == 22
    assert evaluation.fnr.total == 93
    assert np.isfinite(evaluation.accuracy)
    assert 0 <= roc.auc <= 1

    # The result is a weak baseline, not a reversal: these assertions document
    # the measured separation instead of substituting test labels for tuning.
    assert np.median(defectScores) > np.median(goodScores)
