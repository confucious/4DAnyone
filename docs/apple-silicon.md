# Apple Silicon (MPS)

4DAnyone runs on Apple Silicon by targeting PyTorch's Metal backend (`mps`)
instead of CUDA. The generation stack, the 4DGS reconstruction, and the web
viewer all work; the parts that are CUDA-only by construction are listed under
[Limitations](#limitations).

## Requirements

- Apple Silicon Mac (M1 or newer) on macOS 13 or later.
- Python 3.11 or 3.12. Python 3.13+ has no PyTorch 2.8 wheels yet.
- At least 32 GB of unified memory for the released checkpoints. The DiT alone
  is ~6 B parameters and the Wan VAE adds 705 M.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements-4dgs.txt` and `requirements-gui.txt` are also supported; the
`gsplat` and `ninja` pins carry a `sys_platform != "darwin"` marker, because
gsplat only ships CUDA kernels. On macOS the reconstruction uses the built-in
pure-PyTorch rasterizer instead (see [4DGS](4dgs.md)).

## Device selection

Nothing needs to be configured. `fdanyone.device` probes the accelerators in
CUDA → MPS order:

```bash
python -c "from fdanyone.device import select_devices; print(select_devices())"
# ('mps',)
```

- `gpu_ids` accepts only `[0]` (or nothing) on Metal, because MPS exposes a
  single logical device.
- Explicit `device=` arguments default to the first accelerator, so
  `reconstruct.py`, `render`, and `view` need no flags on a Mac.
- Multi-GPU target denoising is CUDA-only (it needs NCCL). Target views are
  denoised sequentially on Metal.

## Execution policy

| Concern | CUDA | Metal |
| --- | --- | --- |
| Model dtype | `bfloat16` | `float16` |
| Autocast | `torch.autocast("cuda", bfloat16)` | `torch.autocast("mps", float16)` |
| Attention | FlashAttention-3 / SageAttention / SDPA | block-streamed SDPA |
| RoPE + timestep embedding | FP64 then cast | FP32 (Metal has no FP64) |
| 4DGS rasterizer | gsplat CUDA kernels | `fdanyone/reconstruction/splatting.py` |
| Covariance + Adam kernels | compiled CUDA extension | eager PyTorch fallback |
| Memory telemetry | allocator high-water mark | instantaneous usage sample |

Set `FDANYONE_MPS_DTYPE=bfloat16` or `float32` to override the Metal compute
dtype. `float16` is the default because several Metal kernels (3D
convolutions, bilinear resampling) have no `bfloat16` implementation.

## Limitations

- **GVHMR needs its own dependencies installed by hand.** `third_party/GVHMR`
  is checked out and its checkpoints come from
  `python scripts/download_model.py`, but its `requirements.txt` pins
  `torch==2.3.0+cu121`, so install only the pure-Python pieces this build
  needs: `ultralytics==8.3.253`, `pytorch-lightning`, `timm==0.9.12`,
  `hydra-zen`, `smplx==0.1.28` and `transformers`. `hmr4d` calls `.cuda()`
  unconditionally, which `fdanyone/motion/cuda_compat.py` redirects to the
  selected device for the duration of the call; the motion stage runs on Metal
  (38.5 s per 121-frame clip, cold, including tracker, ViTPose and HMR2
  features) and on CPU.
- **Generation is compute-bound, and the VAE decoder is the peak.** PyTorch's
  Metal SDPA materializes the full score matrix, and a 1280x704 clip makes the
  DiT attend over 27,280 tokens per view (31x40x22 after the 1x2x2 patch). `attention()` therefore
  streams keys in 2048-token blocks with an online softmax, which keeps memory
  linear and is numerically identical to SDPA. Measured end to end on an
  M-series GPU with the released weights:

  | Stage (1280x704, 121 frames) | Time | Peak driver memory |
  | --- | ---: | ---: |
  | VAE encode of the source | 163 s | 95 GB |
  | Pose features, 6 views | 29 s | 26 GB |
  | Denoising step, 1 view | 191 s | 57 GB |
  | Denoising step, 6 views | 888 s | 94 GB |
  | VAE decode, 1 view | 939 s | 128 GB |
  | VAE decode, 1 view, tiled | 1,676 s | 84 GB |

  A six-view Turbo clip (four RCP plus four target steps) therefore lands near
  three hours, more than half of it decoding: views decode one at a time
  because Metal exposes one device. The untiled decoder peak exceeds the
  device's own budget, so `FDANYONE_TILED_VAE=1` trades roughly twice the
  decode time for a peak that fits. Use Metal for validation, small view
  counts, and reconstruction rather than production rendering.
- **No FP64 and no complex tensors.** Any new code that needs them must compute
  on the CPU, as the RoPE and timestep embeddings now do.
- **Stride-0 matmul inputs crash Metal.** `torch.nn.Linear` on a tensor produced
  by `Tensor.expand` aborts the process inside `MPSNDArray` instead of raising.
  Materialise broadcast operands with `.contiguous()` first;
  `CrossAttention` already does this for the shared prompt context.
- **The eager rasterizer is slower.** Expect roughly one to two orders of
  magnitude below the gsplat CUDA kernels at the same resolution, so training
  on a Mac is practical for inspection and small scenes rather than full runs.
- `torch.linalg.svd` in the hull initializer falls back to the CPU and prints a
  warning. It is correct, just slower.
- `opencv-python` and `av` bundle different FFmpeg builds, so macOS prints
  `Class AVFFrameReceiver is implemented in both ...` when both load. Harmless.

## Verified on this machine

The following were executed on Metal (M-series, macOS 27, torch 2.8.0):

- `rope_apply` / `sinusoidal_embedding_1d` against a float64 reference
  (1.8e-3 max error in fp16, 2.4e-7 in fp32).
- `chunked_attention` against `scaled_dot_product_attention`: 3.9e-7 in fp32,
  5.5e-3 in fp16.
- One full `DiTBlock` (self, multiview and cross attention + FFN), `Head`,
  `patch_embedding`, and `ViewPackEmbedding` at production widths.
- Wan VAE (704.7 M parameters) `encode_view`, `decode_view`, and the tiled
  variants in fp16.
- The released checkpoint (`4danyone/model.safetensors`, 12.3 GB) with the
  Turbo LoRA fused: resident on Metal at 13.5 GB, and one denoising step
  produces finite latents. The released VAE weights round-trip a 17-frame
  clip (`encode` → `decode`, output in [-1, 1]).
- The pure-PyTorch rasterizer against an independent dense compositor:
  exact in float64, 3e-7 in float32, 3e-3 in fp16, with gradients for every
  Gaussian parameter.
- `carve` → `initialize` → `train` (2 steps) → checkpoint → `render_video`
  on a synthetic 6-camera, 4-frame scene, producing `rgb.mp4` and alpha frames.
- The canonical clip contract: `decode_canonical_clip` and the lossless
  `write_gvhmr_video` round trip with the bundled PyAV/libx264 build.
- The full motion stage on Metal and on CPU, cold, from a bundled example clip:
  tracker, ViTPose, HMR2 features and the GVHMR transformer, producing a saved
  `MotionResult` for all 121 frames.
- The skeleton/conditioning stage on Metal: BiRefNet masks, SMPL-X body
  geometry and six target skeleton videos for a six-view plan.

