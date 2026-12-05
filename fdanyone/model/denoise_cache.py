"""Latent checkpoints that let an interrupted run resume at its last step.

Denoising is deterministic in the step index, so a run that was killed between
steps can continue from the latents it had already produced. A checkpoint is
advisory: anything that does not match the current request is ignored rather
than repaired, because guessing would silently mix two different runs.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("fdanyone")

FORMAT = 1
METADATA = "metadata.json"
_STEP = "step-{:02d}.safetensors"


def request_fingerprint(payload: dict[str, Any]) -> str:
    """Stable short digest of everything that must not change across a resume."""

    canonical = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


class LatentCheckpoint:
    """The most recent completed denoising step, tagged with its provenance."""

    def __init__(self, directory: str | Path, fingerprint: str, num_steps: int) -> None:
        self.directory = Path(directory)
        self.fingerprint = fingerprint
        self.num_steps = num_steps

    def restore(self):  # noqa: ANN202 - returns a tensor without importing torch here
        """Return ``(latents, completed_steps)`` or ``None`` when nothing is usable."""

        from safetensors.torch import load_file

        try:
            metadata = json.loads((self.directory / METADATA).read_text())
        except (OSError, ValueError):
            return None
        if metadata.get("format") != FORMAT or metadata.get("fingerprint") != self.fingerprint:
            LOGGER.info("Ignoring a denoising checkpoint written for a different request")
            return None
        completed = int(metadata.get("completed_steps") or 0)
        if not 1 <= completed <= self.num_steps:
            return None
        path = self.directory / _STEP.format(completed - 1)
        try:
            stored = load_file(str(path))["latents"]
        except (OSError, KeyError, ValueError) as exc:
            LOGGER.info("Ignoring an unreadable denoising checkpoint %s: %s", path, exc)
            return None
        if list(stored.shape) != metadata.get("shape") or str(stored.dtype) != metadata.get("dtype"):
            return None
        LOGGER.info("Resuming target denoising after %d of %d steps", completed, self.num_steps)
        return stored, completed

    def record(self, latents, completed_steps: int) -> None:  # noqa: ANN001 - torch tensor
        """Publish the state after ``completed_steps``, replacing older steps."""

        from safetensors.torch import save_file

        # The caller keeps writing into its own buffer, so the copy is required.
        tensor = latents.detach().to("cpu").contiguous().clone()
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / _STEP.format(completed_steps - 1)
        staged = path.with_name(path.name + ".tmp")
        save_file({"latents": tensor}, str(staged))
        os.replace(staged, path)
        metadata = {
            "format": FORMAT,
            "fingerprint": self.fingerprint,
            "num_steps": self.num_steps,
            "completed_steps": completed_steps,
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
        }
        staged_metadata = self.directory / (METADATA + ".tmp")
        staged_metadata.write_text(json.dumps(metadata, indent=2) + "\n")
        os.replace(staged_metadata, self.directory / METADATA)
        # The metadata is written last, so a bare step file is never trusted.
        for stale in self.directory.glob("step-*.safetensors"):
            if stale.name != path.name:
                stale.unlink(missing_ok=True)

    def discard(self) -> None:
        shutil.rmtree(self.directory, ignore_errors=True)
