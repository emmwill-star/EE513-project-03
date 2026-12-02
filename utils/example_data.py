"""Shared, explicit data setup for the example notebooks, not test-set evaluation."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class ExampleData:
    """RGB examples and recorded source paths, separated into fit and holdout."""

    source: str
    fitImages: tuple[NDArray[np.uint8], ...]
    holdoutImages: tuple[NDArray[np.uint8], ...]
    inspectionImage: NDArray[np.uint8]
    inspectionMask: NDArray[np.bool_] | None
    paths: dict[str, list[str]]


def _read_image(path: Path, imageSize: int, *, mask: bool = False) -> NDArray:
    mode = cv2.IMREAD_GRAYSCALE if mask else cv2.IMREAD_COLOR
    image = cv2.imread(str(path), mode)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    interpolation = cv2.INTER_NEAREST if mask else cv2.INTER_AREA
    image = cv2.resize(image, (imageSize, imageSize), interpolation=interpolation)
    return image > 0 if mask else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def load_mvtec_examples(
    dataRoot: str | Path,
    *,
    holdoutCount: int = 40,
    seed: int = 0,
    imageSize: int = 256,
    inspectionPath: str | Path | None = None,
    maskPath: str | Path | None = None,
) -> ExampleData:
    """Load a seeded good-only split and an optional explicitly selected preview.

    dataRoot is the metal_nut directory containing train/good/*.png. Without
    inspectionPath, preview the first held-out good image; do not read test/.
    These small tutorial loaders resize to a square and are not an evaluation
    harness. Invalid/missing data raises instead of falling back to synthetic.
    """
    if imageSize < 32 or holdoutCount < 1:
        raise ValueError("imageSize must be at least 32 and holdoutCount must be positive")
    if maskPath is not None and inspectionPath is None:
        raise ValueError("Provide inspectionPath when providing maskPath")
    root = Path(dataRoot).resolve()
    goodPaths = sorted((root / "train" / "good").glob("*.png"))
    if len(goodPaths) <= holdoutCount:
        raise ValueError(
            f"Need more than {holdoutCount} PNGs in {root / 'train' / 'good'}; "
            f"found {len(goodPaths)}. Check DATA_ROOT or reduce HOLDOUT_COUNT."
        )
    order = np.random.default_rng(seed).permutation(len(goodPaths))
    holdoutPaths = sorted(goodPaths[index] for index in order[:holdoutCount])
    fitPaths = sorted(goodPaths[index] for index in order[holdoutCount:])
    previewPath = Path(inspectionPath).resolve() if inspectionPath is not None else holdoutPaths[0]
    previewMask = _read_image(Path(maskPath), imageSize, mask=True) if maskPath is not None else None
    return ExampleData(
        source="MVTec AD metal_nut",
        fitImages=tuple(_read_image(path, imageSize) for path in fitPaths),
        holdoutImages=tuple(_read_image(path, imageSize) for path in holdoutPaths),
        inspectionImage=_read_image(previewPath, imageSize),
        inspectionMask=previewMask,
        paths={
            "fit": [str(path) for path in fitPaths],
            "holdout": [str(path) for path in holdoutPaths],
            "inspection": [str(previewPath)],
            "mask": [] if maskPath is None else [str(Path(maskPath).resolve())],
        },
    )


def make_synthetic_examples(imageSize: int = 256, seed: int = 0) -> ExampleData:
    """Create six good fit images, four good holdouts, and one known fake defect."""
    if imageSize < 32:
        raise ValueError("imageSize must be at least 32")
    rng = np.random.default_rng(seed)
    base = np.full((imageSize, imageSize, 3), 20, dtype=np.uint8)
    vertices = np.rint(np.array([
        [0.26, 0.23], [0.74, 0.23], [0.86, 0.5],
        [0.74, 0.77], [0.26, 0.77], [0.14, 0.5],
    ]) * (imageSize - 1)).astype(np.int32)
    cv2.fillPoly(base, [vertices], (150, 150, 150))
    cv2.circle(base, (imageSize // 2, imageSize // 2), imageSize // 9, (20, 20, 20), -1)
    cv2.circle(base, (imageSize // 3, imageSize // 3), imageSize // 30, (190, 170, 140), -1)
    goodImages = []
    for _ in range(10):
        x, y = rng.integers(-2, 3, size=2)
        transform = np.float32([[1, 0, x], [0, 1, y]])
        goodImages.append(cv2.warpAffine(
            base, transform, (imageSize, imageSize), borderValue=(20, 20, 20)
        ))
    defect = base.copy()
    mask = np.zeros((imageSize, imageSize), dtype=bool)
    start, stop = int(imageSize * 0.32), int(imageSize * 0.40)
    mask[start:stop, start:stop] = True
    defect[mask] = (5, 5, 5)
    return ExampleData(
        source="SYNTHETIC tutorial only, not MVTec results",
        fitImages=tuple(goodImages[:6]),
        holdoutImages=tuple(goodImages[6:]),
        inspectionImage=defect,
        inspectionMask=mask,
        paths={
            "fit": [f"synthetic-fit-{index}" for index in range(6)],
            "holdout": [f"synthetic-holdout-{index}" for index in range(4)],
            "inspection": ["synthetic-known-defect"],
            "mask": ["synthetic-known-defect-mask"],
        },
    )
