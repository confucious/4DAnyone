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

Interpretation: the 94 GB peak was measured on an idle machine. With ordinary
desktop memory in use, the same step does not fit, thrashes, and then the
driver faults. The 3x slowdown is the warning sign; the segfault is the
consequence.

## Current configuration

`FDANYONE_VIEWS_PER_GROUP=3` denoises the six targets as two waves of three,
which roughly halves every activation term: the FFN hidden state drops from
19 GB to 9 GB, the projection tensors from ~16 GB to ~8 GB, the attention score
blocks from 2.7 GB to 1.4 GB. `FDANYONE_TILED_VAE=1` keeps the decoder under the
device budget.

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

1. **Chunk the FFN over tokens.** `_feed_forward` materialises the entire hidden
   state: 6 views x 109k tokens x 14,336 dims x 2 bytes = 19 GB, the largest
   single allocation in the step. Processing 16k-token slices keeps it near 2 GB
   with identical arithmetic. This is the only lever here that is exact,
   device-local, and large; it would have prevented the crash that started this.
2. **Group size** (`FDANYONE_VIEWS_PER_GROUP`, implemented). Trade time for peak
   memory. Three views per group already fits with headroom.
3. **Tiled VAE** (`FDANYONE_TILED_VAE`, implemented) for hosts whose decoder peak
   exceeds the budget: 84 GB instead of 128 GB, at ~1.8x the decode time.
4. **Attention key block** (`ATTENTION_KEY_BLOCK`, currently 2048). Halving it
   saves ~1.4 GB of score buffer per step. Time impact unmeasured; the earlier
   2048-to-4096 comparison moved 59 s to 56 s, so the block size is not a large
   performance knob.
5. **FP16 output accumulator** in `chunked_attention`, with FP32 softmax
   statistics. Saves ~1 GB and some memory traffic; the precision risk is low
   because the running max and sum stay in FP32.
6. **Contiguous key operand.** `torch.matmul(q, keys.transpose(-1, -2))` hands
   Metal a strided operand. Materialising the transpose once per call is a
   two-line experiment with unknown payoff — worth measuring before believing,
   since the throughput implied by the end-to-end step (~28 TFLOPS) is already
   near this class of GPU's fp16 peak, unlike the inflated single-call figure.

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
