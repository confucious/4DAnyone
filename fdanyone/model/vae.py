"""Per-view VAE execution and publication for generation stages."""

from __future__ import annotations

import gc
import logging
import os
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from threading import BoundedSemaphore, Event
from typing import TYPE_CHECKING, TypeVar

import numpy as np

from fdanyone.config import INFERENCE
from fdanyone.device import (
    autocast,
    compute_dtype,
    empty_cache,
    peak_memory_bytes,
    reset_peak_memory_stats,
    set_device,
    synchronize,
)
from fdanyone.errors import FourDAnyoneError
from fdanyone.video import write_video

if TYPE_CHECKING:
    from torch import Tensor

    from fdanyone.vendor.diffsynth.models.wan_video_vae import WanVideoVAE38

LOGGER = logging.getLogger("fdanyone")

Output = TypeVar("Output")


def _bf16_autocast(device: str):
    return autocast(device)


def _rgb_frames(video: Tensor) -> tuple[np.ndarray, ...]:
    """Freeze the released CUDA scaling boundary before CPU publication."""

    scaled = video.detach().float().add_(1.0).mul_(127.5).clamp_(0.0, 255.0).to(device="cpu")
    return tuple(
        scaled[:, frame_index].permute(1, 2, 0).numpy().astype(np.uint8) for frame_index in range(scaled.shape[1])
    )


class VaeExecutor:
    """Run independent views on an ordered accelerator device pool.

    Each worker owns one model replica and processes a deterministic strided
    subset of camera indices. Models return to CPU between stages so the same
    replicas can be reused without competing with the DiT for device memory.
    """

    def __init__(self, model: WanVideoVAE38, devices: tuple[str, ...]) -> None:
        if not devices:
            raise FourDAnyoneError("VAE execution requires at least one accelerator device.")
        self.devices = devices
        self.dtype = compute_dtype(devices[0])
        self._models = [model]
        self.last_peak_vram_bytes: dict[str, dict[str, int]] = {}

    @classmethod
    def load(cls, path: str | Path, devices: tuple[str, ...]) -> VaeExecutor:
        from fdanyone.model.loader import load_vae

        return cls(load_vae(path, compute_dtype(devices[0]) if devices else None), devices)

    @property
    def latent_channels(self) -> int:
        return int(self._models[0].model.z_dim)

    @property
    def upsampling_factor(self) -> int:
        return int(self._models[0].upsampling_factor)

    def _ensure_models(self, count: int) -> None:
        while len(self._models) < count:
            self._models.append(deepcopy(self._models[0]))

    @staticmethod
    def _worker_count(num_views: int, num_devices: int) -> int:
        if num_views <= 0:
            raise FourDAnyoneError("VAE execution requires at least one view.")
        return min(num_views, num_devices)

    @staticmethod
    def _worker_indices(num_views: int, worker_index: int, worker_count: int) -> tuple[int, ...]:
        return tuple(range(worker_index, num_views, worker_count))

    def _run_workers(
        self,
        *,
        num_views: int,
        operation: Callable[[WanVideoVAE38, str, tuple[int, ...], Event], None],
        stopped: Event | None = None,
    ) -> None:
        worker_count = self._worker_count(num_views, len(self.devices))
        self._ensure_models(worker_count)
        stopped = Event() if stopped is None else stopped
        peaks: dict[str, dict[str, int]] = {}

        def run(worker_index: int) -> None:
            device = self.devices[worker_index]
            model = self._models[worker_index]
            indices = self._worker_indices(num_views, worker_index, worker_count)
            set_device(device)
            reset_peak_memory_stats(device)
            try:
                model.to(device)
                operation(model, device, indices, stopped)
                synchronize(device)
                allocated, reserved = peak_memory_bytes(device)
                peaks[device] = {"allocated": allocated, "reserved": reserved}
            except BaseException:
                stopped.set()
                raise
            finally:
                model.to("cpu")

        with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="vae") as pool:
            futures = [pool.submit(run, worker_index) for worker_index in range(worker_count)]
            try:
                for future in as_completed(futures):
                    future.result()
            except BaseException:
                stopped.set()
                for future in futures:
                    future.cancel()
                raise
        # Do not let a completed worker release cached mappings while a peer is
        # still executing.  This raced with expandable segments in low-memory
        # multi-GPU inference.  Join every worker before serial cache cleanup.
        empty_cache()
        self.last_peak_vram_bytes = peaks

    @staticmethod
    def _encode_view(model: WanVideoVAE38, video: Tensor, device: str) -> Tensor:
        if INFERENCE.tiled_vae:
            tile_size = tuple(size * model.upsampling_factor for size in INFERENCE.vae_tile_size)
            tile_stride = tuple(stride * model.upsampling_factor for stride in INFERENCE.vae_tile_stride)
            batched = video.unsqueeze(0).to(dtype=compute_dtype(device), device="cpu")
            return model.tiled_encode(batched, device, tile_size, tile_stride)
        batched = video.unsqueeze(0).to(dtype=compute_dtype(device), device=device)
        return model.encode_view(batched)

    @staticmethod
    def _decode_view(model: WanVideoVAE38, latent: Tensor, device: str) -> Tensor:
        if INFERENCE.tiled_vae:
            batched = latent.unsqueeze(0).to(dtype=compute_dtype(device), device="cpu")
            return model.tiled_decode(
                batched,
                device,
                INFERENCE.vae_tile_size,
                INFERENCE.vae_tile_stride,
            )
        batched = latent.unsqueeze(0).to(dtype=compute_dtype(device), device=device)
        return model.decode_view(batched)

    def encode(self, videos: Tensor) -> Tensor:
        """Encode CPU-resident views and gather latents by input index."""

        import torch

        if videos.ndim != 5 or videos.device.type != "cpu":
            raise FourDAnyoneError(f"VAE input must be CPU [V,C,F,H,W], got {tuple(videos.shape)} on {videos.device}.")
        outputs: list[Tensor | None] = [None] * videos.shape[0]

        def operation(model: WanVideoVAE38, device: str, indices: tuple[int, ...], stopped: Event) -> None:
            with torch.inference_mode(), _bf16_autocast(device):
                for index in indices:
                    if stopped.is_set():
                        return
                    encoded = self._encode_view(model, videos[index], device)
                    outputs[index] = encoded[0].detach().to(device="cpu").contiguous()
                    del encoded

        self._run_workers(num_views=videos.shape[0], operation=operation)
        if any(output is None for output in outputs):
            raise RuntimeError("VAE encode completed without every canonical view.")
        return torch.stack(outputs)  # type: ignore[arg-type]

    def _decode_and_publish(
        self,
        latents: Tensor,
        sink: Callable[[int, tuple[np.ndarray, ...]], Output],
        reused: dict[int, Output] | None = None,
    ) -> tuple[Output, ...]:
        import torch

        if latents.ndim != 5 or latents.device.type != "cpu":
            raise FourDAnyoneError(
                f"VAE latents must be CPU [V,C,F,H,W], got {tuple(latents.shape)} on {latents.device}."
            )
        num_views = int(latents.shape[0])
        keep = dict(reused or {})
        if any(index < 0 or index >= num_views for index in keep):
            raise FourDAnyoneError("Reused view indices fall outside the latent batch.")
        worker_count = self._worker_count(num_views, len(self.devices))
        slots = BoundedSemaphore(worker_count)
        sink_futures: list[Future[Output] | None] = [None] * num_views
        stopped = Event()

        with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="video-codec") as codec_pool:

            def release_slot(future: Future[Output]) -> None:
                if future.exception() is not None:
                    stopped.set()
                slots.release()

            def operation(
                model: WanVideoVAE38,
                device: str,
                indices: tuple[int, ...],
                worker_stop: Event,
            ) -> None:
                with torch.inference_mode(), _bf16_autocast(device):
                    for index in indices:
                        if worker_stop.is_set():
                            return
                        if index in keep:
                            continue
                        slots.acquire()
                        try:
                            decoded = self._decode_view(model, latents[index], device)
                            device_video = decoded[0].detach()
                            rgb_frames = _rgb_frames(device_video)
                            del decoded, device_video
                            future = codec_pool.submit(
                                sink,
                                index,
                                rgb_frames,
                            )
                            del rgb_frames
                            future.add_done_callback(release_slot)
                            sink_futures[index] = future
                        except BaseException:
                            slots.release()
                            stopped.set()
                            raise

            self._run_workers(num_views=num_views, operation=operation, stopped=stopped)
            for future in sink_futures:
                if future is not None and future.done() and future.exception() is not None:
                    future.result()
            missing = [
                index for index, future in enumerate(sink_futures) if future is None and index not in keep
            ]
            if missing:
                raise RuntimeError("VAE decode completed without every canonical view.")
            return tuple(
                keep[index] if index in keep else sink_futures[index].result()  # type: ignore[union-attr]
                for index in range(num_views)
            )

    def publish_targets(
        self,
        latents: Tensor,
        output_dir: Path,
        fps: Fraction,
        *,
        reuse: bool = False,
    ) -> tuple[Path, ...]:
        video_root = output_dir / "videos"
        video_root.mkdir(parents=True, exist_ok=reuse)
        existing: dict[int, Path] = {}
        if reuse:
            for camera_id in range(int(latents.shape[0])):
                path = video_root / f"{camera_id:02d}.mp4"
                if path.is_file() and path.stat().st_size > 0:
                    existing[camera_id] = path
            if existing:
                LOGGER.info("Reusing %d already decoded target views", len(existing))

        def publish(camera_id: int, rgb_frames: tuple[np.ndarray, ...]) -> Path:
            path = video_root / f"{camera_id:02d}.mp4"
            # A view only counts as done once its file has been renamed into place.
            staged = video_root / f"{camera_id:02d}.part.mp4"
            write_video(
                iter(rgb_frames),
                staged,
                fps,
                crf=INFERENCE.target_h264_crf,
                preset=INFERENCE.h264_preset,
            )
            os.replace(staged, path)
            LOGGER.info("Publishing target camera %02d", camera_id)
            return path

        return self._decode_and_publish(latents, publish, existing)

    def release_replicas(self) -> None:
        """Keep one CPU model while releasing stage-local parallel replicas."""

        del self._models[1:]
        gc.collect()

    def close(self) -> None:
        """Release all CPU replicas after the final VAE stage."""

        self._models.clear()
        gc.collect()
