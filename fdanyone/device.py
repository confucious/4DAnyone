"""Accelerator selection and device policy shared by pipeline and workers.

4DAnyone prefers CUDA and falls back to Apple Metal (``mps``) on Apple Silicon.
Every module asks this file for the device string, the compute dtype, and the
memory/synchronization helpers instead of reaching into ``torch.cuda``; that
keeps one place to audit when a backend only implements part of the CUDA API.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
from collections.abc import MutableMapping, Sequence
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING

from fdanyone.errors import ConfigurationError

if TYPE_CHECKING:
    import torch

    DeviceLike = torch.device | str

CUDA_ALLOCATOR_CONF = "PYTORCH_CUDA_ALLOC_CONF"
CUDA_MAX_SPLIT_SIZE_MB = 4096
LOW_MEMORY_GPU_MAX_BYTES = 24 * 1024**3
# ``mps`` is a single logical device. Anything larger than this that used to be
# sized for a 24 GiB GPU is staged in smaller chunks when it is memory bound.
ACCELERATORS = ("cuda", "mps")
MPS_DTYPE_OVERRIDE = "FDANYONE_MPS_DTYPE"


def _visible_gpu_identifiers(environment: MutableMapping[str, str]) -> tuple[str, ...] | None:
    """Return CUDA-visible NVIDIA identifiers without initializing CUDA."""

    raw = environment.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        raw = environment.get("NVIDIA_VISIBLE_DEVICES")
    if raw is None or raw.strip().lower() == "all":
        return None
    if raw.strip().lower() in {"", "-1", "none", "void"}:
        return ()
    return tuple(identifier.strip() for identifier in raw.split(",") if identifier.strip())


def _selected_gpu_identifiers(
    gpu_ids: Sequence[int] | None,
    environment: MutableMapping[str, str],
) -> tuple[str, ...] | None:
    """Map CUDA-visible indices to identifiers accepted by ``nvidia-smi``."""

    visible = _visible_gpu_identifiers(environment)
    if gpu_ids is None:
        return visible
    if (
        isinstance(gpu_ids, (str, bytes))
        or not isinstance(gpu_ids, Sequence)
        or not gpu_ids
        or any(isinstance(gpu_id, bool) or not isinstance(gpu_id, int) or gpu_id < 0 for gpu_id in gpu_ids)
    ):
        return ()
    if visible is None:
        return tuple(str(gpu_id) for gpu_id in gpu_ids)
    if any(gpu_id >= len(visible) for gpu_id in gpu_ids):
        return ()
    return tuple(visible[gpu_id] for gpu_id in gpu_ids)


def _query_total_memory_bytes(identifiers: tuple[str, ...] | None) -> tuple[int, ...]:
    """Query selected GPU capacities through the driver utility, before PyTorch."""

    if identifiers == ():
        return ()
    command = ["nvidia-smi"]
    if identifiers is not None:
        command.append(f"--id={','.join(identifiers)}")
    command.extend(("--query-gpu=memory.total", "--format=csv,noheader,nounits"))
    try:
        completed = subprocess.run(command, check=True, capture_output=True, text=True, timeout=5)
        totals_mib = tuple(int(line.strip()) for line in completed.stdout.splitlines() if line.strip())
    except (FileNotFoundError, subprocess.SubprocessError, ValueError):
        return ()
    return tuple(total_mib * 1024**2 for total_mib in totals_mib)


def has_low_memory_gpu(
    gpu_ids: Sequence[int] | None,
    environment: MutableMapping[str, str] | None = None,
) -> bool:
    """Return whether any selected GPU has at most 24 GiB of device memory."""

    environment = os.environ if environment is None else environment
    identifiers = _selected_gpu_identifiers(gpu_ids, environment)
    totals = _query_total_memory_bytes(identifiers)
    return any(total <= LOW_MEMORY_GPU_MAX_BYTES for total in totals)


def configure_inference_cuda_allocator(
    environment: MutableMapping[str, str] | None = None,
    *,
    use_expandable_segments: bool = False,
) -> None:
    """Configure the long-lived DiT allocator before the first PyTorch import."""

    environment = os.environ if environment is None else environment
    current = environment.get(CUDA_ALLOCATOR_CONF, "").strip()
    options = tuple(option.strip() for option in current.split(",") if option.strip())
    keys = {option.partition(":")[0] for option in options}
    backend = next((option.partition(":")[2] for option in options if option.partition(":")[0] == "backend"), None)
    if backend not in {None, "native"}:
        return
    additions: list[str] = []
    if use_expandable_segments and "expandable_segments" not in keys:
        additions.append("expandable_segments:True")
    if "max_split_size_mb" not in keys:
        additions.append(f"max_split_size_mb:{CUDA_MAX_SPLIT_SIZE_MB}")
    if additions:
        environment[CUDA_ALLOCATOR_CONF] = ",".join((*options, *additions))


def cuda_available() -> bool:
    """Report whether this PyTorch build sees a CUDA device."""

    import torch

    return torch.cuda.is_available()


def mps_available() -> bool:
    """Report whether this PyTorch build sees an Apple Metal device."""

    import torch

    return bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available()


def device_count() -> int:
    """Number of accelerator devices this build can address."""

    import torch

    if torch.cuda.is_available():
        return torch.cuda.device_count()
    return 1 if mps_available() else 0


def device_type(device: "DeviceLike") -> str:
    """Return the ``torch.device`` type string for a device or device name."""

    import torch

    return torch.device(device).type if not isinstance(device, torch.device) else device.type


def device_index(device: "DeviceLike") -> int:
    """Return the ordinal used by ``torch.cuda``-style APIs; 0 when unindexed."""

    import torch

    resolved = device if isinstance(device, torch.device) else torch.device(device)
    if resolved.index is not None:
        return resolved.index
    if resolved.type == "cuda":
        return torch.cuda.current_device()
    return 0


def is_accelerated(device: "DeviceLike") -> bool:
    """Whether kernels for this device run on a GPU-class accelerator."""

    return device_type(device) in ACCELERATORS


def set_device(device: "DeviceLike") -> None:
    """Make ``device`` current for the calling thread, when the backend allows it."""

    import torch

    resolved = device if isinstance(device, torch.device) else torch.device(device)
    if resolved.type != "cuda":
        return
    torch.cuda.set_device(resolved)


def validate_gpu_ids(gpu_ids: Sequence[int] | None, available: int) -> tuple[int, ...]:
    """Validate logical indices without initializing CUDA or selecting a device."""

    if available <= 0:
        raise ConfigurationError("4DAnyone requires at least one available accelerator device.")
    if gpu_ids is None:
        selected = tuple(range(available))
    else:
        if isinstance(gpu_ids, (str, bytes)) or not isinstance(gpu_ids, Sequence) or not gpu_ids:
            raise ConfigurationError("gpu_ids must be a non-empty list of visible device IDs.")
        selected = tuple(gpu_ids)
        invalid = [gpu_id for gpu_id in selected if isinstance(gpu_id, bool) or not isinstance(gpu_id, int)]
        if invalid:
            raise ConfigurationError(f"gpu_ids must contain only integers, got {invalid!r}.")
        if len(set(selected)) != len(selected):
            raise ConfigurationError(f"gpu_ids must not contain duplicates, got {list(selected)!r}.")

    unavailable = [gpu_id for gpu_id in selected if gpu_id < 0 or gpu_id >= available]
    if unavailable:
        raise ConfigurationError(
            f"gpu_ids contains unavailable device IDs {unavailable}; visible device count is {available}."
        )
    return selected


def _normalize_device_name(device: str) -> str:
    """Accept a bare accelerator type and return the canonical device string."""

    import torch

    try:
        requested = torch.device(device)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ConfigurationError(f"Invalid device {device!r}.") from exc
    if requested.type == "cuda":
        if not torch.cuda.is_available():
            raise ConfigurationError(f"Cannot use {device!r}: CUDA is not available in this PyTorch build.")
        index = torch.cuda.current_device() if requested.index is None else requested.index
        if index < 0 or index >= torch.cuda.device_count():
            raise ConfigurationError(
                f"CUDA device index {index} is unavailable; visible device count is {torch.cuda.device_count()}."
            )
        torch.cuda.set_device(index)
        return f"cuda:{index}"
    if requested.type == "mps":
        if not mps_available():
            raise ConfigurationError(
                f"Cannot use {device!r}: Metal Performance Shaders is not available in this PyTorch build."
            )
        return "mps"
    if requested.type == "cpu":
        return "cpu"
    raise ConfigurationError(f"4DAnyone supports cuda, mps and cpu devices, got {device!r}.")


def select_device(device: str) -> tuple[str, int]:
    """Validate, select, and normalize one accelerator device."""

    resolved = _normalize_device_name(device)
    return resolved, device_index(resolved)


# Kept for callers that still describe the CUDA-only era of this helper.
select_cuda_device = select_device


def select_devices(gpu_ids: Sequence[int] | None = None) -> tuple[str, ...]:
    """Select an ordered set of devices for one inference run.

    CUDA exposes every visible GPU; Metal exposes exactly one, so ``gpu_ids``
    may only name device ``0`` there.
    """

    import torch

    if torch.cuda.is_available():
        selected = validate_gpu_ids(gpu_ids, torch.cuda.device_count())
        torch.cuda.set_device(selected[0])
        return tuple(f"cuda:{gpu_id}" for gpu_id in selected)
    if mps_available():
        if gpu_ids is not None:
            validate_gpu_ids(gpu_ids, 1)
            if tuple(gpu_ids) != (0,):
                raise ConfigurationError(
                    f"Metal exposes one device; gpu_ids must be omitted or [0], got {list(gpu_ids)!r}."
                )
        return ("mps",)
    raise ConfigurationError(
        "4DAnyone requires an accelerator device. Install a CUDA PyTorch build on an NVIDIA GPU, "
        "or run on macOS 13+ with Metal-enabled PyTorch (torch.backends.mps.is_available())."
    )


# Backwards-compatible alias for the previous public name.
select_cuda_devices = select_devices


def resolve_device(device: "DeviceLike | None") -> str:
    """Resolve an explicit device name, or the first accelerator when unset."""

    if device is None or str(device).strip().lower() in {"", "auto"}:
        return select_devices()[0]
    return select_device(str(device))[0]


def synchronize(device: "DeviceLike") -> None:
    """Wait for queued work on ``device`` to finish."""

    import torch

    kind = device_type(device)
    if kind == "cuda":
        torch.cuda.synchronize(device_index(device))
    elif kind == "mps":
        torch.mps.synchronize()


def empty_cache() -> None:
    """Release cached accelerator memory; safe on every backend."""

    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if mps_available():
        torch.mps.empty_cache()


def reset_peak_memory_stats(device: "DeviceLike") -> None:
    """Start a fresh peak-memory window for ``device`` where the backend tracks it."""

    import torch

    if device_type(device) == "cuda":
        torch.cuda.reset_peak_memory_stats(device_index(device))


def peak_memory_bytes(device: "DeviceLike") -> tuple[int, int]:
    """Return ``(allocated, reserved)`` device-memory measurements.

    PyTorch exposes a true high-water mark only for CUDA. Metal reports
    instantaneous usage, so both values are sampled at the call site.
    """

    import torch

    kind = device_type(device)
    if kind == "cuda":
        index = device_index(device)
        return int(torch.cuda.max_memory_allocated(index)), int(torch.cuda.max_memory_reserved(index))
    if kind == "mps":
        allocated = int(torch.mps.current_allocated_memory())
        return allocated, int(torch.mps.driver_allocated_memory())
    return 0, 0


def device_name(device: "DeviceLike") -> str:
    """Human-readable name of the selected accelerator."""

    import torch

    kind = device_type(device)
    if kind == "cuda":
        return torch.cuda.get_device_name(device_index(device))
    if kind == "mps":
        return "Apple Silicon GPU (Metal)"
    return "CPU"


def device_total_memory_bytes(device: "DeviceLike") -> int:
    """Total memory of the selected accelerator, or 0 when unknown."""

    import torch

    kind = device_type(device)
    if kind == "cuda":
        return int(torch.cuda.get_device_properties(device_index(device)).total_memory)
    if kind == "mps":
        return int(torch.mps.recommended_max_memory())
    return 0


def supports_bfloat16(device: "DeviceLike") -> bool:
    """Whether ``device`` evaluates bfloat16 at all.

    Metal stores and computes bfloat16 elementwise, but several kernels
    (3D convolution, bilinear resampling) have no bfloat16 implementation, so
    :func:`compute_dtype` still prefers float16 there.
    """

    import torch

    if device_type(device) == "cuda":
        return torch.cuda.is_bf16_supported(including_emulation=False)
    return True


def compute_dtype(device: "DeviceLike") -> "torch.dtype":
    """The weight and activation dtype used for model execution on ``device``.

    CUDA keeps the released bfloat16 recipe. Metal evaluates float16 by
    default because several Metal kernels (3D convolutions, bilinear
    resampling) have no bfloat16 implementation; ``FDANYONE_MPS_DTYPE`` can
    select bfloat16 or float32 for experiments.
    """

    import torch

    kind = device_type(device)
    if kind == "cuda":
        return torch.bfloat16
    if kind == "mps":
        requested = os.environ.get(MPS_DTYPE_OVERRIDE, "").strip().lower()
        if requested in {"bfloat16", "bf16"}:
            return torch.bfloat16
        if requested in {"float32", "fp32"}:
            return torch.float32
        return torch.float16
    return torch.float32


def autocast_dtype(device: "DeviceLike") -> "torch.dtype | None":
    """Autocast dtype for ``device``; ``None`` disables autocast."""

    import torch

    kind = device_type(device)
    if kind == "cuda":
        return torch.bfloat16
    if kind == "mps":
        return compute_dtype(device)
    return None


def autocast(device: "DeviceLike", *, enabled: bool = True) -> AbstractContextManager:
    """Mixed-precision context appropriate for ``device``.

    ``torch.autocast`` rejects ``cpu`` and does not accept an ``mps`` context
    on builds without Metal, so both cases collapse to a no-op.
    """

    import torch

    kind = device_type(device)
    if not enabled or kind not in ACCELERATORS:
        return contextlib.nullcontext()
    dtype = autocast_dtype(device)
    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=kind, dtype=dtype)


def manual_seed(seed: int, device: "DeviceLike") -> None:
    """Seed the CPU generator and the selected accelerator's generator."""

    import torch

    torch.manual_seed(seed)
    kind = device_type(device)
    if kind == "cuda":
        torch.cuda.manual_seed(seed)
    elif kind == "mps":
        torch.mps.manual_seed(seed)


def rng_state(device: "DeviceLike") -> "torch.Tensor":
    """Snapshot the accelerator generator for a resumable checkpoint."""

    import torch

    kind = device_type(device)
    if kind == "cuda":
        return torch.cuda.get_rng_state(device_index(device))
    if kind == "mps":
        return torch.mps.get_rng_state()
    return torch.empty(0, dtype=torch.uint8)


def set_rng_state(state: "object", device: "DeviceLike") -> None:
    """Restore a snapshot produced by :func:`rng_state`."""

    import torch

    kind = device_type(device)
    if kind == "cuda":
        torch.cuda.set_rng_state(state.cpu(), device_index(device))
    elif kind == "mps" and getattr(state, "numel", lambda: 0)() > 0:
        torch.mps.set_rng_state(state.cpu())


def restore_rng_state(state: "object", device: "DeviceLike") -> None:
    """Alias kept for symmetry with :func:`rng_state` call sites."""

    set_rng_state(state, device)


def describe_device(device: "DeviceLike") -> dict:
    """Serializable accelerator description for run metadata."""

    import torch

    kind = device_type(device)
    description: dict = {
        "type": kind,
        "name": device_name(device),
        "torch_version": torch.__version__,
    }
    if kind == "cuda":
        description["index"] = device_index(device)
        description["capability"] = list(torch.cuda.get_device_capability(device_index(device)))
        description["total_memory_bytes"] = device_total_memory_bytes(device)
        description["torch_cuda"] = torch.version.cuda
        description["allocator_config"] = os.environ.get(CUDA_ALLOCATOR_CONF)
    elif kind == "mps":
        description["index"] = 0
        description["total_memory_bytes"] = device_total_memory_bytes(device)
        description["compute_dtype"] = str(compute_dtype(device)).removeprefix("torch.")
    return description
