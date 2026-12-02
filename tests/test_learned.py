import numpy as np
import pytest
import torch
from torchvision.models import Wide_ResNet50_2_Weights

from utils import features, patchcore
from utils.features import FeatureConfig, FrozenFeatureExtractor, preprocess_rgb
from utils.patchcore import PatchCoreConfig, PatchCoreDetector, nearest_neighbor_distances


class PixelExtractor:
    """Use RGB pixels as descriptors to test scoring without a network or download."""

    def __init__(self, config: FeatureConfig) -> None:
        self.config = config

    def __call__(self, image: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(image.astype(np.float32)).permute(2, 0, 1)


@pytest.fixture
def pixel_features(monkeypatch):
    monkeypatch.setattr(patchcore, "FrozenFeatureExtractor", PixelExtractor)


def test_rgb_preprocessing_normalizes_channels_and_resizes_without_crop() -> None:
    image = np.zeros((8, 16, 3), dtype=np.uint8)
    image[:, :8, 0] = 255
    image[:, 8:, 2] = 255
    result = preprocess_rgb(image, FeatureConfig(imageSize=32))

    assert result.shape == (1, 3, 32, 32)
    torch.testing.assert_close(
        result[0, :, 16, 0], torch.tensor([(1 - 0.485) / 0.229, -0.456 / 0.224, -0.406 / 0.225])
    )
    torch.testing.assert_close(
        result[0, :, 16, -1],
        torch.tensor([-0.485 / 0.229, -0.456 / 0.224, (1 - 0.406) / 0.225]),
    )
    torch.testing.assert_close(
        result, preprocess_rgb(image.astype(np.float64) / 255, FeatureConfig(imageSize=32))
    )


@pytest.mark.parametrize(
    "image, error",
    [
        (np.zeros((4, 4), dtype=np.uint8), ValueError),
        (np.full((4, 4, 3), np.nan, dtype=np.float32), ValueError),
        (np.full((4, 4, 3), 1.1, dtype=np.float32), ValueError),
        (np.zeros((4, 4, 3), dtype=np.uint16), TypeError),
    ],
)
def test_preprocessing_rejects_invalid_images(image, error) -> None:
    with pytest.raises(error):
        preprocess_rgb(image)


def test_backbone_is_frozen_and_emits_deterministic_multiscale_features(
    monkeypatch, tmp_path
) -> None:
    originalFactory = features.wide_resnet50_2
    requestedWeights = []

    def offline_backbone(*, weights):
        requestedWeights.append(weights)
        return originalFactory(weights=None)

    monkeypatch.setattr(features, "wide_resnet50_2", offline_backbone)
    extractor = FrozenFeatureExtractor(FeatureConfig(imageSize=32))
    image = np.zeros((40, 48, 3), dtype=np.uint8)
    first = extractor(image)
    second = extractor(image)

    assert requestedWeights == [Wide_ResNet50_2_Weights.IMAGENET1K_V1]
    assert first.shape == (1536, 4, 4)
    assert not first.requires_grad
    assert not extractor.model.training
    assert all(not parameter.requires_grad for parameter in extractor.model.parameters())
    assert torch.isfinite(first).all()
    torch.testing.assert_close(first, second, rtol=0, atol=0)

    monkeypatch.setattr(patchcore, "FrozenFeatureExtractor", lambda config: extractor)
    detector = PatchCoreDetector(
        PatchCoreConfig(maxMemoryPatches=16), FeatureConfig(imageSize=32)
    ).fit([image])
    result = detector.predict(image)
    assert result.score == 0
    assert result.anomalyMap.shape == image.shape[:2]
    assert np.all(result.anomalyMap == 0)
    checkpoint = tmp_path / "backbone_memory.npz"
    detector.save(checkpoint)
    assert PatchCoreDetector.load(checkpoint).predict(image).score == 0


def test_chunked_nearest_neighbors_match_known_euclidean_distances() -> None:
    queries = torch.tensor([[0.0, 0.0], [3.0, 4.0], [6.0, 8.0]])
    memory = torch.tensor([[0.0, 0.0], [6.0, 4.0]])
    result = nearest_neighbor_distances(queries, memory, queryChunkSize=2, memoryChunkSize=1)
    torch.testing.assert_close(result, torch.tensor([0.0, 3.0, 4.0]))


def test_fit_predict_calibration_and_save_round_trip(pixel_features, tmp_path) -> None:
    good = np.zeros((2, 2, 3), dtype=np.float32)
    detector = PatchCoreDetector(PatchCoreConfig(maxMemoryPatches=16)).fit([good])
    defective = good.copy()
    defective[0, 1] = (0.3, 0.4, 0.0)
    result = detector.predict(defective)

    assert result.score == pytest.approx(0.5)
    assert result.isAnomaly is None
    assert result.anomalyMap.shape == good.shape[:2]
    assert result.anomalyMap.dtype == np.float32
    assert result.patchScores[0, 1] == pytest.approx(0.5)
    assert np.count_nonzero(result.patchScores) == 1

    holdout = []
    for index in range(1, 41):
        image = good.copy()
        image[0, 0, 0] = index / 100
        holdout.append(image)
    assert detector.calibrate(holdout) == pytest.approx(0.38)
    assert sum(detector.predict(image).isAnomaly for image in holdout) == 2
    assert detector.predict(defective).isAnomaly

    checkpoint = tmp_path / "detector.npz"
    detector.save(checkpoint)
    restored = PatchCoreDetector.load(checkpoint)
    restoredResult = restored.predict(defective)
    assert restored.config == detector.config
    assert restored.featureConfig == detector.featureConfig
    assert restored.threshold_ == detector.threshold_
    np.testing.assert_array_equal(restoredResult.anomalyMap, result.anomalyMap)
    assert restoredResult.score == result.score
    assert restoredResult.isAnomaly

    detector.fit([good])
    assert detector.threshold_ is None


def test_memory_sampling_is_bounded_seeded_and_streams_all_images(pixel_features) -> None:
    images = [np.full((2, 2, 3), index / 20, dtype=np.float32) for index in range(20)]
    config = PatchCoreConfig(maxMemoryPatches=7, seed=13)
    first = PatchCoreDetector(config).fit(iter(images))
    second = PatchCoreDetector(config).fit(iter(images))
    assert first.memory_.shape == (7, 3)
    torch.testing.assert_close(first.memory_, second.memory_, rtol=0, atol=0)
    assert torch.any(first.memory_ > 0.5)


def test_tied_holdout_scores_do_not_create_false_positives(pixel_features) -> None:
    good = np.zeros((2, 2, 3), dtype=np.float32)
    detector = PatchCoreDetector().fit([good])
    assert detector.calibrate([good] * 40) == 0
    assert not detector.predict(good).isAnomaly


def test_detector_reports_unfitted_and_empty_input_errors(pixel_features) -> None:
    detector = PatchCoreDetector()
    with pytest.raises(RuntimeError, match="fitted"):
        detector.predict(np.zeros((2, 2, 3), dtype=np.float32))
    with pytest.raises(RuntimeError, match="fitted"):
        detector.save("unused.npz")
    with pytest.raises(ValueError, match="training"):
        detector.fit([])
    with pytest.raises(ValueError, match="held-out"):
        detector.calibrate([])
    with pytest.raises(ValueError, match="targetFpr"):
        detector.calibrate([], targetFpr=1)
