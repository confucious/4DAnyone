"""Stage-local wall-time and device-memory measurements for generation."""

from __future__ import annotations

import time
from contextlib import contextmanager


class GenerationMetrics:
    """Measure independent stages while preserving an end-to-end device peak."""

    def __init__(self, device: str) -> None:
        self.device = device
        self.elapsed_seconds: dict[str, float] = {}
        self.stage_peak_vram_bytes: dict[str, dict[str, int]] = {}
        self._active_stage: str | None = None

    @contextmanager
    def stage(self, name: str):
        """Measure one non-overlapping stage."""

        from fdanyone.device import peak_memory_bytes, reset_peak_memory_stats, synchronize

        if self._active_stage is not None:
            raise RuntimeError(f"Cannot start stage {name!r} while {self._active_stage!r} is active.")
        if name in self.elapsed_seconds:
            raise RuntimeError(f"Generation stage {name!r} was measured more than once.")

        self._active_stage = name
        synchronize(self.device)
        reset_peak_memory_stats(self.device)
        started = time.monotonic()
        try:
            yield
        finally:
            synchronize(self.device)
            self.elapsed_seconds[name] = time.monotonic() - started
            allocated, reserved = peak_memory_bytes(self.device)
            self.merge_peak(
                name,
                allocated_bytes=allocated,
                reserved_bytes=reserved,
            )
            self._active_stage = None

    def merge_cuda_peak(self, name: str, *, allocated_bytes: int, reserved_bytes: int) -> None:
        """Merge a child-process/device measurement into a named stage."""

        self.merge_peak(name, allocated_bytes=allocated_bytes, reserved_bytes=reserved_bytes)

    def merge_peak(self, name: str, *, allocated_bytes: int, reserved_bytes: int) -> None:
        """Merge a device measurement into a named stage."""

        if allocated_bytes < 0 or reserved_bytes < 0:
            raise ValueError("Device memory measurements cannot be negative.")
        previous = self.stage_peak_vram_bytes.get(name, {})
        self.stage_peak_vram_bytes[name] = {
            "allocated": max(allocated_bytes, previous.get("allocated", 0)),
            "reserved": max(reserved_bytes, previous.get("reserved", 0)),
        }

    @property
    def peak_vram_allocated_bytes(self) -> int:
        return max((record["allocated"] for record in self.stage_peak_vram_bytes.values()), default=0)

    @property
    def peak_vram_reserved_bytes(self) -> int:
        return max((record["reserved"] for record in self.stage_peak_vram_bytes.values()), default=0)
