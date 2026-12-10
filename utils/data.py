"""MVTec AD dataset discovery and reproducible good-image splits."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class TestImage:
    """One official test image, label, and optional mask path."""

    path: Path
    label: str
    isDefect: bool
    maskPath: Path | None


@dataclass(frozen=True)
class DatasetDiscovery:
    """Paths and counts discovered without reading test images."""

    root: Path
    fitPaths: tuple[Path, ...]
    holdoutPaths: tuple[Path, ...]
    testImages: tuple[TestImage, ...]
    splitConfig: dict[str, int | str]


def _png_paths(directory: Path) -> tuple[Path, ...]:
    if not directory.is_dir():
        return ()
    return tuple(sorted(path for path in directory.glob("*.png") if path.is_file()))


def _find_mask(maskDirectory: Path, imagePath: Path) -> Path | None:
    if not maskDirectory.is_dir():
        return None
    exact = maskDirectory / f"{imagePath.stem}.png"
    if exact.is_file():
        return exact
    for maskPath in sorted(maskDirectory.glob("*_mask.png")):
        if maskPath.stem.startswith(f"{imagePath.stem}_"):
            return maskPath
    return None


def discover_metal_nut(
    dataRoot: str | Path,
    *,
    holdoutCount: int = 40,
    seed: int = 0,
) -> DatasetDiscovery:
    """Discover MVTec metal-nut paths and create the 180/40 good-image split.

    Test images are listed but not opened. Defective test labels are inferred
    from subdirectories other than ``good``. Mask matching is filename-based.
    """
    if isinstance(holdoutCount, bool) or not isinstance(holdoutCount, int):
        raise TypeError("holdoutCount must be an integer")
    if holdoutCount < 1:
        raise ValueError("holdoutCount must be positive")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")

    root = Path(dataRoot).resolve()
    goodPaths = _png_paths(root / "train" / "good")
    if len(goodPaths) <= holdoutCount:
        raise ValueError(
            f"Need more than {holdoutCount} good train PNGs in "
            f"{root / 'train' / 'good'}; found {len(goodPaths)}"
        )

    order = np.random.default_rng(seed).permutation(len(goodPaths))
    holdoutPaths = tuple(sorted(goodPaths[index] for index in order[:holdoutCount]))
    fitPaths = tuple(sorted(goodPaths[index] for index in order[holdoutCount:]))

    testRoot = root / "test"
    testImages: list[TestImage] = []
    if not testRoot.is_dir():
        raise ValueError(f"Missing test directory: {testRoot}")
    for labelDirectory in sorted(
        path for path in testRoot.iterdir() if path.is_dir()
    ):
        label = labelDirectory.name
        isDefect = label != "good"
        maskDirectory = root / "ground_truth" / label
        for imagePath in _png_paths(labelDirectory):
            maskPath = _find_mask(maskDirectory, imagePath) if isDefect else None
            testImages.append(
                TestImage(
                    path=imagePath,
                    label=label,
                    isDefect=isDefect,
                    maskPath=maskPath,
                )
            )

    if not testImages:
        raise ValueError(f"No test PNGs found under {testRoot}")
    splitConfig: dict[str, int | str] = {
        "seed": seed,
        "holdoutCount": holdoutCount,
        "fitCount": len(fitPaths),
    }
    return DatasetDiscovery(
        root=root,
        fitPaths=fitPaths,
        holdoutPaths=holdoutPaths,
        testImages=tuple(testImages),
        splitConfig=splitConfig,
    )
