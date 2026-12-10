import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from utils.export_onnx import export_patchcore_onnx, prepare_onnx_input
from utils.features import FeatureConfig, combine_patch_features, preprocess_rgb
from utils.patchcore import PatchCoreConfig, PatchCoreDetector


class TinyBackbone(nn.Module):
    def forward(self, image):
        return {
            "layer2": F.avg_pool2d(image, 8),
            "layer3": F.avg_pool2d(image, 16),
        }


class TinyExtractor:
    def __init__(self):
        self.model = TinyBackbone().eval()
        self.config = FeatureConfig(imageSize=32)

    def __call__(self, image):
        with torch.inference_mode():
            return combine_patch_features(self.model(preprocess_rgb(image, self.config)))[0]


def test_onnx_export_preserves_memory_scores_and_decisions(tmp_path) -> None:
    rng = np.random.default_rng(42)
    images = [rng.integers(0, 256, (32, 32, 3), dtype=np.uint8) for _ in range(5)]
    detector = PatchCoreDetector(
        PatchCoreConfig(maxMemoryPatches=50), FeatureConfig(imageSize=32)
    )
    detector._extractor = TinyExtractor()
    detector.fit(images[:2])
    detector.calibrate(images[2:4], targetFpr=0)
    detector.threshold_ += 0.1
    expected = detector.predict(images[4])

    torch.testing.assert_close(
        torch.from_numpy(prepare_onnx_input(images[4], 32)),
        preprocess_rgb(images[4], FeatureConfig(imageSize=32)),
    )
    output = tmp_path / "patchcore.onnx"
    export_patchcore_onnx(detector, output)
    onnx.checker.check_model(str(output))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(output), sess_options=options, providers=["CPUExecutionProvider"])
    score, patchScores, anomalyMap, isAnomaly = session.run(
        None, {"normalized_rgb": prepare_onnx_input(images[4], 32)}
    )

    assert score == pytest.approx(expected.score, abs=1e-4)
    np.testing.assert_allclose(patchScores[0, 0], expected.patchScores, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(anomalyMap[0, 0], expected.anomalyMap, atol=1e-4, rtol=1e-4)
    assert bool(isAnomaly) == expected.isAnomaly

    with pytest.raises(FileExistsError):
        export_patchcore_onnx(detector, output)


def test_export_requires_calibrated_memory(tmp_path) -> None:
    with pytest.raises(ValueError, match="fitted and calibrated"):
        export_patchcore_onnx(PatchCoreDetector(), tmp_path / "missing.onnx")


def test_preparation_rejects_non_square_or_non_rgb_uint8() -> None:
    with pytest.raises(ValueError, match="uint8 RGB"):
        prepare_onnx_input(np.zeros((32, 32, 3), dtype=np.float32), 32)
    with pytest.raises(ValueError, match="uint8 RGB"):
        prepare_onnx_input(np.zeros((16, 32, 3), dtype=np.uint8), 32)
