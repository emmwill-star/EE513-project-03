from pathlib import Path
from types import SimpleNamespace

from utils import reproduce


def test_run_reproduction_fits_and_calibrates_before_writing_results(
    tmp_path, monkeypatch
) -> None:
    discovery = SimpleNamespace(
        fitPaths=(Path("fit.png"),),
        holdoutPaths=(Path("holdout.png"),),
    )
    calls = []
    savedResults = []

    class FakeDetector:
        def fit(self, images):
            calls.append(("fit", list(images)))
            return self

        def calibrate(self, images, *, targetFpr):
            calls.append(("calibrate", list(images), targetFpr))
            return 1.0

        def save(self, path):
            calls.append(("save", path))

    monkeypatch.setattr(
        reproduce, "discover_metal_nut",
        lambda dataRoot, *, holdoutCount, seed: discovery,
    )
    monkeypatch.setattr(
        reproduce, "read_rgb", lambda path, imageSize: (path.name, imageSize)
    )
    monkeypatch.setattr(reproduce, "PatchCoreDetector", FakeDetector)
    monkeypatch.setattr(
        reproduce, "classical_evaluation", lambda *args, **kwargs: {"method": "classical"}
    )
    monkeypatch.setattr(
        reproduce, "patchcore_evaluation", lambda *args, **kwargs: {"method": "patchcore"}
    )
    monkeypatch.setattr(
        reproduce, "write_result",
        lambda path, key, value: savedResults.append((path, key, value)),
    )

    checkpointPath = tmp_path / "models" / "patchcore.npz"
    outputPath = tmp_path / "reports" / "results.yml"
    reproduce.run_reproduction(tmp_path / "dataset", checkpointPath, outputPath)

    assert calls == [
        ("fit", [("fit.png", 256)]),
        ("calibrate", [("holdout.png", 256)], 0.05),
        ("save", checkpointPath),
    ]
    assert [row[1:] for row in savedResults] == [
        ("classicalLegacyEvaluation", {"method": "classical"}),
        ("classicalRegistrationEvaluation", {"method": "classical"}),
        ("classicalRobustEvaluation", {"method": "classical"}),
        ("patchcoreEvaluation", {"method": "patchcore"}),
    ]
