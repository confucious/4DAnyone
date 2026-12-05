"""Redirect GVHMR's unconditional ``.cuda()`` calls to the selected accelerator.

GVHMR's preprocessing and demo modules move tensors and modules to CUDA without
asking, so a Metal or CPU run fails at the first ``.cuda()``. The motion stage
executes in its own subprocess, and this context manager restores the originals
on exit, so the redirect cannot leak into the generation stack.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager


def _move_tensor(tensor, device: str):
    # Metal's conv2d requires contiguous input; GVHMR slices tensors and then
    # moves them, which CUDA tolerates and Metal rejects with "view size is not
    # compatible with input tensor's size and stride".
    return tensor.to(device).contiguous()


def _move_module(module, device: str):
    return module.to(device)


@contextmanager
def redirect_cuda(device: str) -> Iterator[None]:
    """Make ``.cuda()`` and the CUDA sync/cache helpers follow ``device``."""

    import torch

    if torch.device(device).type == "cuda":
        yield
        return

    from fdanyone.device import empty_cache, synchronize

    saved_tensor_cuda, saved_module_cuda = torch.Tensor.cuda, torch.nn.Module.cuda
    saved_synchronize, saved_empty_cache = torch.cuda.synchronize, torch.cuda.empty_cache
    lightning_module = _lightning_module_class()
    saved_lightning_cuda = None if lightning_module is None else lightning_module.cuda
    try:
        torch.Tensor.cuda = lambda self, *_a, **_k: _move_tensor(self, device)  # type: ignore[method-assign]
        torch.nn.Module.cuda = lambda self, *_a, **_k: _move_module(self, device)  # type: ignore[method-assign]
        torch.cuda.synchronize = lambda *_a, **_k: synchronize(device)  # type: ignore[assignment]
        torch.cuda.empty_cache = lambda *_a, **_k: empty_cache()  # type: ignore[assignment]
        if lightning_module is not None:
            # Lightning's mixin resolves ``torch.cuda.current_device()`` before
            # delegating to ``nn.Module.cuda``, so it needs its own redirect.
            lightning_module.cuda = lambda self, _device=None: _move_module(self, device)  # type: ignore[method-assign]
        yield
    finally:
        torch.Tensor.cuda = saved_tensor_cuda  # type: ignore[method-assign]
        torch.nn.Module.cuda = saved_module_cuda  # type: ignore[method-assign]
        torch.cuda.synchronize = saved_synchronize  # type: ignore[assignment]
        torch.cuda.empty_cache = saved_empty_cache  # type: ignore[assignment]
        if lightning_module is not None:
            lightning_module.cuda = saved_lightning_cuda  # type: ignore[method-assign]


def _lightning_module_class():
    """The Lightning mixin that overrides ``cuda``, when Lightning is installed.

    Lightning renames this class between releases (``_DeviceDtypeModuleMixin``
    in 2.6), so it is looked up by shape rather than by name.
    """

    try:
        from lightning_fabric.utilities import device_dtype_mixin as mixin_module
    except ImportError:
        return None
    for name in ("DeviceDtypeModuleMixin", "_DeviceDtypeModuleMixin"):
        candidate = getattr(mixin_module, name, None)
        if candidate is not None and "cuda" in vars(candidate):
            return candidate
    return None
