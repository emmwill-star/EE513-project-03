import cv2
import numpy as np
import pytest

from utils.example_data import load_mvtec_examples, make_synthetic_examples


def test_mvtec_examples_split_reproducibly_without_reading_test_set(tmp_path) -> None:
    goodDir = tmp_path / "metal_nut" / "train" / "good"
    goodDir.mkdir(parents=True)
    for index in range(6):
        image = np.full((40, 50, 3), (10, 20, 30 + index), dtype=np.uint8)
        assert cv2.imwrite(str(goodDir / f"{index:03}.png"), image)

    first = load_mvtec_examples(goodDir.parents[1], holdoutCount=2, seed=7, imageSize=32)
    second = load_mvtec_examples(goodDir.parents[1], holdoutCount=2, seed=7, imageSize=32)
    assert first.paths == second.paths
    assert len(first.fitImages) == 4
    assert len(first.holdoutImages) == 2
    assert set(first.paths["fit"]).isdisjoint(first.paths["holdout"])
    assert first.paths["inspection"] == first.paths["holdout"][:1]
    assert first.fitImages[0].shape == (32, 32, 3)
    assert first.fitImages[0][0, 0, 0] >= 30
    assert first.fitImages[0][0, 0, 2] == 10
    assert first.inspectionMask is None


def test_missing_real_data_raises_instead_of_using_synthetic_data(tmp_path) -> None:
    with pytest.raises(ValueError, match="found 0"):
        load_mvtec_examples(tmp_path)


def test_explicit_preview_loads_its_binary_mask(tmp_path) -> None:
    goodDir = tmp_path / "train" / "good"
    goodDir.mkdir(parents=True)
    for index in range(3):
        assert cv2.imwrite(str(goodDir / f"{index}.png"), np.zeros((40, 40, 3), np.uint8))
    preview = tmp_path / "preview.png"
    maskPath = tmp_path / "preview_mask.png"
    image = np.zeros((40, 40, 3), np.uint8)
    image[10:30, 10:30, 2] = 255
    mask = np.zeros((40, 40), np.uint8)
    mask[10:30, 10:30] = 255
    assert cv2.imwrite(str(preview), image)
    assert cv2.imwrite(str(maskPath), mask)

    data = load_mvtec_examples(
        tmp_path, holdoutCount=1, imageSize=32, inspectionPath=preview, maskPath=maskPath
    )
    assert data.inspectionMask.dtype == np.bool_
    assert data.inspectionMask.shape == (32, 32)
    assert data.inspectionMask[16, 16]
    assert data.inspectionImage[16, 16, 0] == 255
    assert not data.inspectionMask[0, 0]


def test_synthetic_examples_have_a_known_defect_and_disjoint_sources() -> None:
    data = make_synthetic_examples(imageSize=64)
    assert data.inspectionMask.any()
    assert np.all(data.inspectionImage[data.inspectionMask] == 5)
    assert len(data.fitImages) == 6
    assert len(data.holdoutImages) == 4
    assert set(data.paths["fit"]).isdisjoint(data.paths["holdout"])
