import math

import numpy as np
import pytest
import yaml

from utils import benchmark
from utils.benchmark import ThroughputMeter


def test_throughput_discards_warmup_and_records_statistics_and_context(
    monkeypatch, tmp_path
) -> None:
    ticks = iter([0, 5_000_000_000, 10_000_000_000, 12_000_000_000,
                  20_000_000_000, 24_000_000_000])
    monkeypatch.setattr(benchmark, "perf_counter_ns", lambda: next(ticks))
    monkeypatch.setattr(benchmark.platform, "processor", lambda: "Fixture CPU")
    images = [np.zeros((256, 256, 3), dtype=np.uint8) for _ in range(2)]
    calls = []

    result = ThroughputMeter(repeats=2).measure(
        calls.append,
        iter(images),
        pipelineName="Synthetic pipeline",
        timingBoundary="Preloaded RGB -> completed prediction; no disk I/O",
    )

    assert len(calls) == 6
    assert all(image is images[index % 2] for index, image in enumerate(calls))
    assert result.elapsedSeconds == (2.0, 4.0)
    assert result.meanPartsPerSecond == pytest.approx(0.75)
    assert result.stdPartsPerSecond == pytest.approx(math.sqrt(0.125))
    assert result.meanLatencyMs == pytest.approx(1500)
    assert result.stdLatencyMs == pytest.approx(math.sqrt(500_000))
    assert result.imageShape == (256, 256, 3)
    assert result.hardware.cpu == "Fixture CPU"
    assert "256 x 256 x 3" in result.summary()
    assert result.timingBoundary in result.summary()

    path = tmp_path / "results.yml"
    result.save(path)
    saved = yaml.safe_load(path.read_text())["throughput"]
    assert saved["elapsedSeconds"] == [2.0, 4.0]
    assert saved["imageShape"] == [256, 256, 3]
    assert saved["hardware"]["cpu"] == "Fixture CPU"
    assert saved["meanPartsPerSecond"] == result.meanPartsPerSecond
    result.save(path, key="classicalThroughput")
    allResults = yaml.safe_load(path.read_text())
    assert allResults["throughput"] == saved
    assert allResults["classicalThroughput"] == saved


@pytest.mark.parametrize(
    "images",
    [
        [],
        [np.zeros((0, 4))],
        [np.zeros((4, 4)), np.zeros((8, 8))],
        [np.zeros((4, 4), dtype=np.uint8), np.zeros((4, 4), dtype=np.float32)],
    ],
)
def test_invalid_images_are_rejected_before_timing(images) -> None:
    def should_not_run(image):
        pytest.fail("Invalid benchmark input reached the pipeline")

    with pytest.raises(ValueError):
        ThroughputMeter(repeats=2).measure(
            should_not_run, images, pipelineName="Invalid", timingBoundary="Prediction"
        )


def test_pipeline_failures_propagate() -> None:
    def failing_pipeline(image):
        raise RuntimeError("Inference failed")

    with pytest.raises(RuntimeError, match="Inference failed"):
        ThroughputMeter(repeats=2, hardwareDescription="Fixture CPU").measure(
            failing_pipeline,
            [np.zeros((4, 4))],
            pipelineName="Failing",
            timingBoundary="Prediction",
        )


def test_nonpositive_clock_duration_is_rejected(monkeypatch) -> None:
    monkeypatch.setattr(benchmark, "perf_counter_ns", lambda: 10)
    with pytest.raises(RuntimeError, match="duration must be positive"):
        ThroughputMeter(repeats=2, hardwareDescription="Fixture CPU").measure(
            lambda image: None,
            [np.zeros((4, 4))],
            pipelineName="Clock check",
            timingBoundary="No work",
        )


@pytest.mark.parametrize("repeats", [0, 1, 2.5, True])
def test_requires_multiple_measured_runs(repeats) -> None:
    with pytest.raises(ValueError, match="at least 2"):
        ThroughputMeter(repeats=repeats)
