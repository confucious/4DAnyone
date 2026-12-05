"""Inspect the logical accelerator devices in a short-lived process.

CUDA keeps its ordering/masking rules; Metal exposes one device. Running the
probe out of process releases any accelerator context when it exits.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def available_gpus() -> list[str]:
    """Return the display names of the devices this build can use."""
    result = subprocess.run(
        [sys.executable, "-m", "fdanyone.space.gpus"],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return json.loads(result.stdout)


def main() -> None:
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        names = []
    else:
        from fdanyone.device import device_name, mps_available

        if torch.cuda.is_available():
            names = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
        elif mps_available():
            names = [device_name("mps")]
        else:
            names = []
    print(json.dumps(names))


if __name__ == "__main__":
    main()
