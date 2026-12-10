import cv2
import numpy as np

from utils.data import discover_metal_nut


def _write_image(path, image=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if image is None:
        image = np.zeros((8, 8, 3), dtype=np.uint8)
    assert cv2.imwrite(str(path), image)


def test_discovery_creates_reproducible_split_and_preserves_test(tmp_path) -> None:
    root = tmp_path / "metal_nut"
    for index in range(220):
        _write_image(root / "train" / "good" / f"{index:03}.png")
    for index in range(22):
        _write_image(root / "test" / "good" / f"{index:03}.png")
    for index in range(93):
        label = "scratch"
        imagePath = root / "test" / label / f"{index:03}.png"
        _write_image(imagePath)
        _write_image(root / "ground_truth" / label / f"{index:03}_mask.png")

    first = discover_metal_nut(root, holdoutCount=40, seed=0)
    second = discover_metal_nut(root, holdoutCount=40, seed=0)

    assert first.fitPaths == second.fitPaths
    assert first.holdoutPaths == second.holdoutPaths
    assert len(first.fitPaths) == 180
    assert len(first.holdoutPaths) == 40
    assert len(first.testImages) == 115
    assert sum(record.isDefect for record in first.testImages) == 93
    assert sum(not record.isDefect for record in first.testImages) == 22
    assert all(record.path.is_file() for record in first.testImages)
    assert all(record.maskPath is not None for record in first.testImages if record.isDefect)


def test_discovery_rejects_missing_or_too_small_training_data(tmp_path) -> None:
    root = tmp_path / "metal_nut"
    try:
        discover_metal_nut(root)
    except ValueError as error:
        assert "found 0" in str(error)
    else:
        raise AssertionError("Missing dataset should raise")
