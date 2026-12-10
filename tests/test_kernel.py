import json

import numpy as np
import pytest

from utils.kernel import (
    ExactGaussianBank,
    RFFConfig,
    RFFKernelDetector,
    RFFMeanEmbedding,
)


def test_rff_mean_matches_direct_feature_mean_and_is_deterministic() -> None:
    rng = np.random.default_rng(12)
    bank = rng.normal(size=(25, 4)).astype(np.float32)
    queries = rng.normal(size=(9, 4)).astype(np.float32)
    config = RFFConfig(sigma=1.1, dimensions=128, seed=3, batch_size=7)
    model = RFFMeanEmbedding(config).fit(bank)
    repeated = RFFMeanEmbedding(config).fit(bank)

    expected = model.transform(queries) @ model.transform(bank).mean(axis=0)

    np.testing.assert_array_equal(model.frequencies_, repeated.frequencies_)
    np.testing.assert_array_equal(model.mean_, repeated.mean_)
    np.testing.assert_allclose(model.similarity(queries), expected, atol=1e-6)


def test_rff_approximates_exact_gaussian_similarity() -> None:
    rng = np.random.default_rng(7)
    bank = rng.normal(size=(21, 3)).astype(np.float32)
    queries = rng.normal(size=(8, 3)).astype(np.float32)
    sigma = 0.9
    exact = ExactGaussianBank(bank, sigma, query_batch_size=3).similarity(queries)
    approximate = RFFMeanEmbedding(
        RFFConfig(sigma=sigma, dimensions=20_000, seed=19)
    ).fit(bank).similarity(queries)

    np.testing.assert_allclose(approximate, exact, atol=0.02)


def test_detector_aggregates_patch_scores_and_calibrates_strictly() -> None:
    bank = np.zeros((8, 2), dtype=np.float32)
    detector = RFFKernelDetector(
        RFFConfig(sigma=0.5, dimensions=4096, seed=8)
    ).fit(bank)
    normal = np.zeros((2, 2, 2), dtype=np.float32)
    unusual = np.full((2, 2, 2), 3, dtype=np.float32)

    threshold = detector.calibrate([normal, normal.copy()], targetFpr=0.05)
    normalResult = detector.score_features(normal, outputSize=(8, 8))
    unusualResult = detector.score_features(unusual)

    assert threshold == pytest.approx(normalResult.score)
    assert normalResult.isAnomaly is False
    assert unusualResult.score > threshold
    assert unusualResult.isAnomaly is True
    assert normalResult.anomalyMap.shape == (8, 8)


def test_rff_checkpoint_round_trip_and_invalid_shapes(tmp_path) -> None:
    bank = np.arange(30, dtype=np.float32).reshape(10, 3)
    model = RFFMeanEmbedding(RFFConfig(sigma=2, dimensions=16, seed=4)).fit(bank)
    path = tmp_path / "rff.npz"
    model.save(path)
    restored = RFFMeanEmbedding.load(path)

    np.testing.assert_array_equal(
        model.similarity(bank), restored.similarity(bank)
    )
    with pytest.raises(ValueError, match="feature dimensions"):
        restored.similarity(np.ones((2, 4), dtype=np.float32))
    with pytest.raises(RuntimeError, match="before saving"):
        RFFMeanEmbedding(RFFConfig(sigma=1)).save(path)


@pytest.mark.parametrize("fraction", [0.0, 0.01, 0.4, 1.0])
def test_detector_aggregation_on_heterogeneous_map(fraction) -> None:
    detector = RFFKernelDetector(
        RFFConfig(sigma=1, dimensions=256), top_fraction=fraction
    ).fit(np.zeros((4, 1), dtype=np.float32))
    featureMap = np.array([[[0, 0.2, 0.6], [1, 2, 3]]], dtype=np.float32)
    raw = -detector.embedding_.similarity(featureMap.reshape(-1, 1)).reshape(2, 3)
    result = detector.score_features(featureMap)
    count = max(1, int(np.ceil(fraction * raw.size)))

    assert np.unique(raw).size == raw.size
    np.testing.assert_array_equal(result.patchScores, raw)
    np.testing.assert_array_equal(result.anomalyMap, raw)
    assert result.score == pytest.approx(np.sort(raw.ravel())[-count:].mean())
    assert result.isAnomaly is None
    if fraction == 0:
        assert result.score == float(raw.max())


@pytest.mark.parametrize("fraction", [-0.1, 1.01, np.nan, np.inf, -np.inf, True, "0.5", None])
def test_detector_rejects_invalid_top_fraction(fraction) -> None:
    with pytest.raises(ValueError, match="top_fraction"):
        RFFKernelDetector(RFFConfig(sigma=1), top_fraction=fraction)


@pytest.mark.parametrize("scaleFloor", [0, -1, np.nan, np.inf, True, "0.1", None])
def test_detector_rejects_invalid_scale_floor(scaleFloor) -> None:
    detector = RFFKernelDetector(RFFConfig(sigma=1)).fit(np.zeros((2, 1)))
    with pytest.raises(ValueError, match="scale_floor"):
        detector.fit_score_normalization([], scale_floor=scaleFloor)


@pytest.mark.parametrize("scaleFloor", [0.1, 2.0])
def test_streaming_normalization_matches_raw_population_statistics(scaleFloor) -> None:
    detector = RFFKernelDetector(RFFConfig(sigma=1, dimensions=256)).fit(
        np.zeros((4, 1), dtype=np.float32)
    )
    maps = [
        np.array([[[0, 0.2 + shift], [1 + shift, 3]]], dtype=np.float32)
        for shift in (0, 0.1, 0.3)
    ]
    raw = np.stack([detector.score_features(featureMap).patchScores for featureMap in maps])
    raw = raw.astype(np.float64)
    expectedLocation = raw.mean(axis=0)
    expectedScale = np.maximum(
        raw.std(axis=0), max(scaleFloor * raw.std(), np.finfo(np.float32).eps)
    )

    assert detector.fit_score_normalization(iter(maps), scale_floor=scaleFloor) is detector
    np.testing.assert_allclose(detector.location_, expectedLocation, atol=1e-7)
    np.testing.assert_allclose(detector.scale_, expectedScale, rtol=1e-6)
    result = detector.score_features(maps[0], outputSize=(8, 6))
    np.testing.assert_allclose(
        result.patchScores, (raw[0] - expectedLocation) / expectedScale, atol=1e-5
    )
    assert result.anomalyMap.shape == (6, 8)
    assert result.anomalyMap[0, 0] == result.patchScores[0, 0]
    assert result.anomalyMap[-1, -1] == result.patchScores[-1, -1]
    assert result.score == float(result.patchScores.max())
    assert detector.state_bytes == (
        detector.embedding_.state_bytes + detector.location_.nbytes + detector.scale_.nbytes
    )

    # Refit must use raw scores, not the previous normalizer's output.
    detector.calibrate(maps)
    detector.fit_score_normalization(iter(maps), scale_floor=scaleFloor)
    assert detector.threshold_ is None
    np.testing.assert_allclose(detector.location_, expectedLocation, atol=1e-7)
    np.testing.assert_allclose(detector.scale_, expectedScale, rtol=1e-6)


def test_constant_normalization_and_local_anomaly_direction() -> None:
    detector = RFFKernelDetector(
        RFFConfig(sigma=0.5, dimensions=4096, seed=8), top_fraction=0.5
    ).fit(np.zeros((8, 2), dtype=np.float32))
    normal = np.zeros((2, 2, 2), dtype=np.float32)
    detector.fit_score_normalization([normal, normal.copy()])
    detector.calibrate([normal, normal.copy()])
    unusual = normal.copy()
    unusual[:, 0, 1] = 3
    normalResult = detector.score_features(normal)
    unusualResult = detector.score_features(unusual)

    assert np.isfinite(detector.scale_).all()
    assert (detector.scale_ > 0).all()
    assert np.isfinite(unusualResult.patchScores).all()
    np.testing.assert_array_equal(normalResult.patchScores, np.zeros((2, 2)))
    assert normalResult.isAnomaly is False
    assert unusualResult.isAnomaly is True
    assert unusualResult.score > normalResult.score
    assert np.argmax(unusualResult.patchScores) == 1
    assert unusualResult.score == pytest.approx(
        np.sort(unusualResult.patchScores.ravel())[-2:].mean()
    )
    np.testing.assert_array_equal(unusualResult.patchScores[[0, 1, 1], [0, 0, 1]], 0)


def test_detector_normalization_validation_and_refit_reset() -> None:
    detector = RFFKernelDetector(RFFConfig(sigma=1, dimensions=32))
    normal = np.zeros((2, 2, 3), dtype=np.float32)
    with pytest.raises(RuntimeError, match="before normalization"):
        detector.fit_score_normalization([normal, normal])
    detector.fit(np.zeros((4, 2), dtype=np.float32))
    assert detector.state_bytes == detector.embedding_.state_bytes
    for maps in ([], [normal]):
        with pytest.raises(ValueError, match="At least two"):
            detector.fit_score_normalization(iter(maps))
    with pytest.raises(ValueError, match="same shape"):
        detector.fit_score_normalization([normal, np.zeros((2, 3, 2))])
    with pytest.raises(ValueError, match="feature dimensions"):
        detector.fit_score_normalization([normal, np.zeros((3, 2, 3))])
    for invalid in (np.zeros((2, 0, 3)), np.zeros((2, 3)), np.full((2, 2, 3), np.nan)):
        with pytest.raises(ValueError, match="finite CxHxW"):
            detector.fit_score_normalization([normal, invalid])

    detector.fit_score_normalization([normal, normal])
    with pytest.raises(ValueError, match="match fitted normalization"):
        detector.score_features(np.zeros((2, 3, 2)))
    detector.calibrate([normal, normal])
    assert detector.fit(np.ones((4, 2), dtype=np.float32)) is detector
    assert detector.location_ is None
    assert detector.scale_ is None
    assert detector.threshold_ is None
    assert detector.state_bytes == detector.embedding_.state_bytes
    assert detector.score_features(np.zeros((2, 3, 2))).isAnomaly is None


@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize("calibrated", [False, True])
def test_detector_checkpoint_preserves_scores_and_decisions(tmp_path, normalized, calibrated) -> None:
    config = RFFConfig(sigma=0.5, dimensions=1024, seed=8, batch_size=3)
    detector = RFFKernelDetector(config, top_fraction=0.4).fit(np.zeros((8, 2)))
    normal = np.zeros((2, 2, 3), dtype=np.float32)
    if normalized:
        detector.fit_score_normalization([normal, normal + 0.01])
    if calibrated:
        detector.calibrate([normal, normal + 0.01])
    unusual = normal.copy()
    unusual[:, 0, 1] = 3
    path = tmp_path / "detector.npz"
    detector.save(path)
    restored = RFFKernelDetector.load(path)

    assert restored.config == config
    assert restored.top_fraction == detector.top_fraction
    assert restored.threshold_ == detector.threshold_
    assert restored.state_bytes == detector.state_bytes
    for name in ("frequencies_", "phases_", "mean_"):
        np.testing.assert_array_equal(
            getattr(restored.embedding_, name), getattr(detector.embedding_, name)
        )
    for name in ("location_", "scale_"):
        if normalized:
            np.testing.assert_array_equal(getattr(restored, name), getattr(detector, name))
        else:
            assert getattr(restored, name) is None
    for featureMap in (normal, unusual):
        before = detector.score_features(featureMap, outputSize=(9, 7))
        after = restored.score_features(featureMap, outputSize=(9, 7))
        assert before.score == after.score
        assert before.isAnomaly is after.isAnomaly
        np.testing.assert_array_equal(before.patchScores, after.patchScores)
        np.testing.assert_array_equal(before.anomalyMap, after.anomalyMap)
    if calibrated:
        assert restored.score_features(normal).isAnomaly is False
        assert restored.score_features(unusual).isAnomaly is True


def test_unfitted_detector_state_and_embedding_checkpoint_separation(tmp_path) -> None:
    detector = RFFKernelDetector(RFFConfig(sigma=1, dimensions=16))
    path = tmp_path / "checkpoint.npz"
    with pytest.raises(RuntimeError, match="before saving"):
        detector.save(path)
    with pytest.raises(RuntimeError, match="before measuring"):
        _ = detector.state_bytes
    detector.fit(np.zeros((2, 1)))
    detector.embedding_.save(path)
    with np.load(path, allow_pickle=False) as archive:
        assert set(archive.files) == {"frequencies", "phases", "mean", "metadata"}
    with pytest.raises(ValueError, match="Unsupported detector checkpoint"):
        RFFKernelDetector.load(path)


@pytest.mark.parametrize("field,value", [
    ("scale", np.zeros((2, 3), dtype=np.float32)),
    ("scale", np.ones((3, 2), dtype=np.float32)),
    ("location", np.full((2, 3), np.nan, dtype=np.float32)),
    ("threshold", float("nan")),
    ("top_fraction", 2.0),
    ("version", 99),
    ("mean", np.zeros(3, dtype=np.float32)),
])
def test_detector_rejects_invalid_checkpoint_state(tmp_path, field, value) -> None:
    detector = RFFKernelDetector(RFFConfig(sigma=1, dimensions=16)).fit(np.zeros((2, 1)))
    normal = np.zeros((1, 2, 3), dtype=np.float32)
    detector.fit_score_normalization([normal, normal])
    path = tmp_path / "invalid.npz"
    detector.save(path)
    with np.load(path, allow_pickle=False) as archive:
        state = {name: archive[name].copy() for name in archive.files}
    if field in ("threshold", "top_fraction", "version"):
        metadata = json.loads(str(state["metadata"].item()))
        metadata[field] = value
        state["metadata"] = json.dumps(metadata)
    else:
        state[field] = value
    np.savez_compressed(path, **state)
    with pytest.raises(ValueError):
        RFFKernelDetector.load(path)
