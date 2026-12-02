"""Repeatable CPU throughput measurements for synchronous inspection pipelines."""

import os
import platform
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter_ns

import numpy as np
from numpy.typing import NDArray

from .results import write_result


@dataclass(frozen=True)
class HardwareInfo:
    """CPU and runtime identity recorded outside the timed section."""

    cpu: str
    logicalCpuCount: int | None
    operatingSystem: str
    pythonVersion: str


@dataclass(frozen=True)
class ThroughputResult:
    """Repeated-run statistics; latency spread is across run-average latencies."""

    pipelineName: str
    imageShape: tuple[int, ...]
    imageDtype: str
    hardware: HardwareInfo
    timingBoundary: str
    partsPerRun: int
    measuredRuns: int
    warmupRuns: int
    elapsedSeconds: tuple[float, ...]
    meanPartsPerSecond: float
    stdPartsPerSecond: float
    meanLatencyMs: float
    stdLatencyMs: float

    def summary(self) -> str:
        """Format mean +/- sample standard deviation with measurement context."""
        shape = " x ".join(str(size) for size in self.imageShape)
        return (
            f"{self.pipelineName}: {self.meanPartsPerSecond:.2f} +/- "
            f"{self.stdPartsPerSecond:.2f} parts/s; "
            f"{self.meanLatencyMs:.2f} +/- {self.stdLatencyMs:.2f} ms/part "
            f"(run averages). Input: {shape}, {self.imageDtype}. "
            f"CPU: {self.hardware.cpu}; logical CPUs: {self.hardware.logicalCpuCount}; "
            f"OS: {self.hardware.operatingSystem}; Python: {self.hardware.pythonVersion}. "
            f"{self.measuredRuns} measured runs of {self.partsPerRun} parts, "
            f"{self.warmupRuns} warm-up run discarded. Timing: {self.timingBoundary}"
        )

    def save(self, path: str | Path, key: str = "throughput") -> None:
        """Create/update a named YAML result without removing unrelated keys."""
        write_result(path, key, asdict(self))


class ThroughputMeter:
    """Measure a fitted synchronous CPU pipeline, one input image per part/frame.

    Each run processes the entire supplied image sequence serially. The first
    complete run is discarded; subsequent runs yield parts/second and average
    milliseconds/part, summarized with sample standard deviations (ddof=1).
    Input materialization, validation, and hardware discovery are not timed.
    Disk I/O is excluded unless explicitly performed inside the callable.
    Asynchronous/GPU execution is not supported: the callable must finish all
    work before returning.
    """

    def __init__(self, repeats: int = 20, hardwareDescription: str | None = None) -> None:
        if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 2:
            raise ValueError("repeats must be an integer of at least 2")
        if hardwareDescription is not None and not hardwareDescription.strip():
            raise ValueError("hardwareDescription must not be blank")
        self.repeats = repeats
        self.hardwareDescription = hardwareDescription

    def measure(
        self,
        process: Callable[[NDArray], object],
        images: Iterable[NDArray],
        *,
        pipelineName: str,
        timingBoundary: str,
    ) -> ThroughputResult:
        """Benchmark a callable on same-shaped/dtyped, preloaded image arrays.

        Name the timed stages explicitly (including any resize). Hardware can
        be supplied at construction if automatic CPU identification is absent
        or too generic. Pipeline exceptions propagate; failed runs are not
        skipped or reported as successes.
        """
        if not pipelineName.strip() or not timingBoundary.strip():
            raise ValueError("pipelineName and timingBoundary must not be blank")
        imageSequence = tuple(images)
        if not imageSequence:
            raise ValueError("At least one benchmark image is required")
        for image in imageSequence:
            if not isinstance(image, np.ndarray) or image.ndim not in (2, 3) or image.size == 0:
                raise ValueError("Benchmark images must be nonempty 2D or 3D NumPy arrays")
            if image.shape != imageSequence[0].shape or image.dtype != imageSequence[0].dtype:
                raise ValueError("Benchmark images must have identical shapes and dtypes")

        cpu = (
            self.hardwareDescription
            or platform.processor().strip()
            or os.environ.get("PROCESSOR_IDENTIFIER", "").strip()
        )
        if not cpu:
            raise RuntimeError("CPU identity unavailable; provide hardwareDescription")
        hardware = HardwareInfo(
            cpu=cpu,
            logicalCpuCount=os.cpu_count(),
            operatingSystem=platform.platform(),
            pythonVersion=platform.python_version(),
        )

        elapsedSeconds = []
        for run in range(self.repeats + 1):
            start = perf_counter_ns()
            for image in imageSequence:
                process(image)
            duration = (perf_counter_ns() - start) / 1e9
            if duration <= 0:
                raise RuntimeError("Benchmark duration must be positive; check the timing clock")
            if run > 0:
                elapsedSeconds.append(duration)

        partsPerRun = len(imageSequence)
        rates = [partsPerRun / duration for duration in elapsedSeconds]
        latencies = [duration * 1000 / partsPerRun for duration in elapsedSeconds]
        return ThroughputResult(
            pipelineName=pipelineName,
            imageShape=imageSequence[0].shape,
            imageDtype=str(imageSequence[0].dtype),
            hardware=hardware,
            timingBoundary=timingBoundary,
            partsPerRun=partsPerRun,
            measuredRuns=self.repeats,
            warmupRuns=1,
            elapsedSeconds=tuple(elapsedSeconds),
            meanPartsPerSecond=mean(rates),
            stdPartsPerSecond=stdev(rates),
            meanLatencyMs=mean(latencies),
            stdLatencyMs=stdev(latencies),
        )
