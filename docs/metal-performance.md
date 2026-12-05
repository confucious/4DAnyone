# Metal generation performance

Measured costs of the generation stages on Apple Silicon, the failure that set
the current configuration, and the levers worth pulling. Numbers are from the
released weights, not from synthetic tensors.

## Test conditions

- Apple Silicon host, 107.5 GiB unified memory, macOS 27.2, torch 2.8.0, fp16.
- Input: `data/source/pexels/2785536-uhd_2160_3840_25fps.mp4`, the released
  121-frame, 1280x704 contract.
- Layout: one pitch layer at 15 degrees, six target views — the minimum valid
  layout, because the view count must be divisible by the denoising group.
- Weights: `model.safetensors` (12.3 GB) with the Turbo LoRA fused, Wan2.2 VAE
  (704.7 M parameters).
- Timings are wall-clock, read after `torch.mps.synchronize()`. Memory is
  `torch.mps.driver_allocated_memory()`, which is an instantaneous reading:
  Metal exposes no high-water-mark counter, so a stage that peaks between
  samples reads low.

## Measured stages

| Stage | Time | Peak driver memory |
| --- | ---: | ---: |
| VAE load | 0.6 s | — |
| Source encode, 121 x 1280 x 704 | 132–163 s | 95 GB |
| Pose features, 6 views | 29 s | 26 GB |
| Denoiser load + LoRA fuse | 6 s | 39 GB (12.3 GB weights) |
| Denoising step, 1 view | 191 s | 57 GB |
| Denoising step, 6 views | 888 s | 94 GB |
| VAE decode, 1 view | 939 s | 128 GB |
| VAE decode, 1 view, tiled | 1,676 s | 84 GB |

Marginal cost of an extra view in one denoising step: **139 s**. Six views cost
4.6x a single view, so batching does buy some efficiency, but the per-view work
still dominates.

Two asymmetries are worth remembering. Decoding is 6x slower than encoding the
same frames, and its untiled peak (128 GB) is above the device's own 115 GB
budget, which is why it runs into compression and swap. The decoder, not the
DiT, is the memory peak of a finished clip.

## The six-view run that did not survive

A full six-view pipeline run reached the target denoising stage and then:

```
Generate 6 target views: 25%|██▌| 1/4 [45:44<2:17:12, 2744.02s/it]
EXC_BAD_ACCESS (SIGSEGV), KERN_INVALID_ADDRESS at 0x0b24
```

The step took 2,744 s — 3.1x the 888 s measured in isolation — and the process
segfaulted inside Metal one minute into the second step, leaving no traceback;
the pipeline's exit status looked clean because `tee` was the last process in
the shell pipeline. The crash report is under
`~/Library/Logs/DiagnosticReports/python3.12-*.ips`.

The faulting thread is `metal gpu stream`, and its stack names the culprit:

```
objc_retain
-[MPSNDArrayMultiaryKernel encodeToCommandEncoder:commandBuffer:source...]
at::native::mps::tiled_bmm_out_mps_impl
at::native::structured_bmm_out_mps::impl
at::native::_matmul_impl -> at::native::matmul
```

That is a use-after-free inside PyTorch's **tiled** batched-matmul path — the
implementation Metal falls back to when one operand is too large for a single
command buffer — reached from the streamed attention's score computation. It is
a driver-side fault, not an out-of-memory error, which is why nothing raises,
and why the 3x slowdown beforehand is the only warning.

All three failed attempts died at the same boundary — the end of a denoising
wave, where the previous wave's score buffers are released and the next wave
allocates its own: 6 views at step 2, six proposals at RCP step 0, three views
at the end of step 1.

Narrowing the key block keeps the score tensor out of the tiled path, and that
is enough to make the same shapes survive. Measured on one step each, quiet
machine:

| Targets | Key block | Wave time | Driver peak | Result |
| ---: | ---: | ---: | ---: | --- |
| 6 | 2048 | 888 s | 94 GB | segfault |
| 3 | 2048 | — | — | segfault |
| 3 | 512 | 398–400 s | 57.6 GB | clean |
| 6 | 512 | 752 s | 76.8 GB | clean |

Per-view time is 133 s at both block widths, so the width costs nothing
measurable — the 512 block is also 136 s faster than 2048 at six views, which is
within run-to-run noise but certainly not slower. Six views at 512 leaves ~30 GB
of headroom on this host, so the released single-wave layout is usable and the
split into groups of three is not needed.

## Current configuration

`FDANYONE_ATTENTION_KEY_BLOCK=512` and `FDANYONE_TILED_VAE=1`, with the default
group of six. The block keeps each score GEMM below the size where PyTorch picks
the faulty tiled path, which takes the six-view peak from 94 GB to 76.8 GB and
the step from 888 s to 752 s; tiling bounds the encode (95 GB untiled) and the
decode (128 GB untiled) peaks, which happen before and after the denoiser is
resident. Nothing else deviates from the released recipe — all six views attend
to each other in one forward, and RCP stays off because six targets do not
exceed a group of six.

Those sum to roughly 50 GB with the 12.3 GB of weights, against a measured
94 GB peak at six views. The gap is allocator behaviour — cached blocks from
transients that are not released — not a term I have accounted for, and it is
the reason shrinking the group did not by itself make the step survive.

Projected total for one clip: denoising ~60–75 min (two waves of four steps),
decode ~168 min, encode and pose ~3 min, so roughly four hours. The decode stage
is now more than half the run.

The group switch does not bound the proposal stage. RCP activates on
`enable_rcp and total_views > VIEWS_PER_GROUP`, so shrinking the group to three
turns RCP *on* for the same six targets, and RCP denoises every proposal view in
one forward regardless of the group size. The first attempt with three views
therefore died at `RCP 1-to-6` step 0 with the same SIGSEGV, ten minutes in. The
working configuration passes `--enable_rcp False`, which is what the released
recipe uses for a six-view single-group layout anyway.

Splitting the targets into two groups is a quality deviation, not only a
memory trade: the DiT's multiview attention rearranges views into the token
axis, so all views in one forward attend to each other. Two groups of three
never attend across the split. TCR rotates group membership between the four
steps, which recovers some of that coupling, but a result from this
configuration should not be compared numerically against a single-group
reference.

## Recommendations, in the order I would take them

1. **Shrink the attention key block** (`FDANYONE_ATTENTION_KEY_BLOCK`, default
   2048). The score tensor is `heads x tokens x block x 2 bytes` = 2.7 GB per
   view at 2048, and the softmax weights are a second copy of the same size, so
   six views carry ~32 GB of score buffers per call — the largest allocation in
   a step, ahead of the FFN (0.78 GB per view). A 512-wide block cuts that to
   ~8 GB, keeps each GEMM below the size where PyTorch switches to the buggy
   tiled path, and costs iterations rather than flops.
2. **Group size** (`FDANYONE_VIEWS_PER_GROUP`, implemented). Scales every
   activation term linearly; three views per group already fits with headroom.
   Note that shrinking the group re-enables RCP (see above).
3. **Tiled VAE** (`FDANYONE_TILED_VAE`, implemented) for hosts whose decoder peak
   exceeds the budget: 84 GB instead of 128 GB, at ~1.8x the decode time.
4. **Chunk the FFN over tokens.** Smaller than it looks with the correct token
   count: `_feed_forward` materialises 6 views x 27,280 tokens x 14,336 dims x
   2 bytes = 4.7 GB, so slicing it saves ~4 GB rather than the 17 GB an earlier
   miscount suggested.
5. **FP16 output accumulator** in `chunked_attention`, with FP32 softmax
   statistics. Saves ~1 GB per view and some memory traffic; precision risk is
   low because the running max and sum stay in FP32.
6. **Contiguous key operand.** An isolated measurement of the score GEMM reached
   ~10 TFLOPS at every block width, while a full step averages ~4 TFLOPS, so the
   matmul itself is not obviously miscompiled. Treat this as an experiment, not
   a fix.

## Why quantization is not the answer here

Weight-only quantization targets the small term. Weights are 12.3 GB of a 94 GB
peak; int8 would take the peak to ~88 GB and int4 to ~85 GB, neither of which is
the difference between fitting and thrashing, because the activation peak is
unchanged. The tooling is also thin on Metal: bitsandbytes ships CUDA kernels
only, torchao's int8 weight-only path is CPU-oriented with experimental Metal
work, and PyTorch has no quantized `Linear` for MPS. The coherent way to get
quantization *and* speed on Apple silicon is MLX, which has int4/int8 Metal
kernels and fused attention — a second port, not a configuration change.

Quantization would also add an unverified numerical axis to a port whose
end-to-end output has not been compared against a CUDA reference yet.

## For production

None of this changes the comparison to a discrete GPU: the published benchmark
is 27 s per 121-frame clip on an RTX 4090, against roughly four hours here. Metal
is the right target for development, validation, and reconstruction work; a
final production render belongs on CUDA, or on an MLX port if the goal is to
stay on the Mac.

## Re-measuring

The stages can be timed independently of a full run: load a `Conditioning`
directory, encode its source with `VaeExecutor`, build the pose feature cache,
then call `denoise_group` once with a latent group of the size under test,
reading `fdanyone.device.peak_memory_bytes("mps")` around each stage. Decode is
`VaeExecutor._decode_view` for the untiled path and `WanVideoVAE38.tiled_decode`
for the tiled one. Run each configuration on a quiet machine — a busy desktop
changes the numbers by a factor of three, as the failed run shows.
