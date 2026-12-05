# channellast

ONNX fixes Conv, pooling, BatchNorm/InstanceNorm/GroupNorm, DepthToSpace/SpaceToDepth, GridSample and RoiAlign to NCHW. TensorRT runs
them channels-last inside anyway, but when such an op sits next to a last-axis op (LayerNorm over channels, a Linear as MatMul, softmax
over channels) the graph carries a Transpose on each side, and TensorRT does not remove them: ConvNeXt-T spends about a quarter of its
time moving data around its 18 depthwise convs.

`channellast` rewrites the ONNX graph so those ops run on NHWC tensors:

- **standard ONNX ops** wherever an equivalent exists and is not slower (1x1 and patchify convs as MatMul, global pools as Reduce,
  BatchNorm as Mul/Add over the last axis, DepthToSpace as inner-axis Reshape/Transpose);
- **NHWC CUDA kernels** as TensorRT AOT Python plugins where no standard form exists or it was clearly slower (depthwise conv, pools,
  Instance/GroupNorm, GridSample, RoiAlign). The PTX is stored inside the engine: the engine runs on plain TensorRT (`trtexec`, C++), no `.so` to ship.

Layout is chosen per connected region of the graph to minimise the bytes moved by transposes, so all-conv networks (ResNet, MobileNet)
are left exactly as they are, and ConvNeXt-like ones go NHWC end to end.

## Use

```bash
pip install channellast                      # or pip install -e . in a clone; [bench] adds torch, timm, onnxruntime for the benchmarks
channellast build model.onnx model.engine --shapes x:1x3x224x224,8x3x224x224,64x3x224x224 [--opt-level 3] [--check]
trtexec --loadEngine=model.engine            # runs on plain TensorRT: no plugin library (DeepStream model-engine-file too)

channellast convert model.onnx model.cl.onnx [--no-flat]               # only the rewritten ONNX
channellast bench model.onnx --input x --shape 3x224x224 [--both]      # original vs rewritten engine: ms at batch 1/8/64, profile, cos
channellast bench-ops [--only dwconv]                                  # per-op table: each lowering vs the original op (below)
```

`channellast build` rewrites the ONNX and builds the engine on this GPU; `--check` also builds the original and prints the output cos.
Needs TensorRT with AOT Python plugins (`tensorrt.plugin.aot_impl`, recent 10.x and 11), `cuda-core` and NVRTC, and `cuda_fp16.h`
(found in `$CUDA_HOME`, `/usr/local/cuda` or the pip `nvidia-cuda-runtime` package; `CHANNELLAST_CUDA_INCLUDE` overrides). `python -m
channellast` works too.

```python
import onnx
from channellast import rewrite
from channellast.engine import build
model, stats = rewrite(onnx.load("model.onnx"), io="keep", conv="keep")   # flat=True is the default
build(model, "model.engine", {"x": ((1, 3, 224, 224), (8, 3, 224, 224), (64, 3, 224, 224))})
```

`trtexec --onnx` cannot build the rewritten ONNX: the plugins are registered from Python while building, so build with `channellast
build` (or `channellast.engine.build`) and hand the engine to trtexec / DeepStream / your runtime. Engines are tied to the GPU and
TensorRT version, so on a Jetson build on the Jetson (NVRTC compiles for the GPU it runs on; `CHANNELLAST_ARCH=87` forces an
architecture). Where the Jetson has no Python or a TensorRT without AOT plugins, `cross/` builds the same plugins as a C++ plugin
library cross-compiled on the PC (`trtexec --onnx=model.cl.onnx --dynamicPlugins=libchannellast_plugins.so`); not part of the pip
package, tested on x86 only.

By default (flat) the channels-last region also runs on 2D [N*H*W, C] tensors where H and W are fixed: every op that only works on
the channel axis (elementwise, Q/DQ, LayerNorm, Softmax, last-axis Reduce, MatMul, the depthwise and norm plugins), with one Reshape in
and one out where an op needs H and W. Equal or faster everywhere measured (below), and it is what makes opt level 5 work. Where H or W is
dynamic the region stays 4D (no error); `--no-flat` (`flat=False`) keeps it 4D everywhere. All-conv nets are not affected either way.

## Ops

Feature maps of rank 3-5 ([N, C, L], [N, C, H, W], [N, C, D, H, W]) go channels-last ([N, *spatial, C]); every lowering is written
once for 1D / 2D / 3D, and the plugins are 3D kernels where 1D / 2D run with unit leading dimensions (compile-time constants, no cost).

| Group (file) | Op | Channels-last form |
|---|---|---|
| conv | Conv 1x1 (any stride) | [strided Slice] + MatMul |
| conv | Conv kernel == stride, no pad (patchify, downsample) | strided Slices + Concat + MatMul |
| conv | Conv depthwise (any kernel, stride, pads, dilation) | plugin `nhwc::dwconv` |
| conv | other group-1 Conv | left to TensorRT (stays NCHW: the layout choice keeps it in an original-layout region) |
| conv | ConvTranspose kernel == stride | MatMul + pixel shuffle |
| pool | GlobalAveragePool / GlobalMaxPool | ReduceMean / ReduceMax over the spatial axes |
| pool | Max/AveragePool (any kernel, stride, pads, dilation, ceil_mode, count_include_pad) | plugin `nhwc::pool` |
| norm | BatchNormalization (inference) | Mul + Add |
| norm | InstanceNormalization, GroupNormalization (opset 18 and 21) | plugin `nhwc::group_norm` (InstanceNorm: groups = C) |
| space | DepthToSpace (DCR, CRD), SpaceToDepth (4D only, as in ONNX) | Reshape + inner-axis Transpose + Reshape |
| sample | GridSample 2D (linear / nearest; zeros / border / reflection) | plugin `nhwc::grid_sample` |
| sample | RoiAlign (avg / max, half_pixel / output_half_pixel) | plugin `nhwc::roi_align` |

Layout-free ops follow their inputs with axes remapped: elementwise (with constant or scalar broadcast operands), Q/DQ, Concat, Split,
Slice, Pad, Resize, Reduce*, ArgMax/Min, Softmax, Expand, Tile, Shape (re-gathered to logical order). Anything else (Reshape, MatMul on
feature maps, LayerNormalization over the last axis...) keeps the original layout, with a Transpose in front only if the cost model
wants one. Not handled: LRN, LpPool, Col2Im, DeformConv, GridSample cubic / 3D.

### Q/DQ (INT8) graphs

- Per-tensor activation Q/DQ is layout-free; per-channel Q/DQ gets its axis remapped; per-channel weight scales follow the weight
  (Conv axis 0 -> MatMul axis 1; ConvTranspose scales repeated per kernel tap).
- A per-tensor Q/DQ in front of a lowering that moves data (strided Slice of a 1x1 stride-s conv, patchify Slices + Concat)
  is re-applied after the data movement, so TensorRT still sees DequantizeLinear -> MatMul and runs the GEMM in INT8.
- A conv lowered to MatMul leaves TensorRT's Cask convs (scales multiplied in FP32) for Myelin GEMMs, which multiply act scale x weight
  scale in FP16. When that product falls below the FP16 normal range (6.1e-5) the weight scales are raised by 2^n and the output
  multiplied by 2^-n (test: 45% error without, 0.2% with).
- Depthwise convs become the plugin: with a symmetric per-tensor Q/DQ in front it reads the INT8 tensor (the scale folded into its
  weights), and when its only consumer is such a Q it writes INT8 (the Q done in its store). TensorRT cannot fuse a Q or DQ into a
  plugin, so each one left next to it would be its own kernel (~0.35 ms each at ConvNeXt stage-1 size, batch 64).

## Results (RTX 3050 Ti Laptop, TensorRT 11.5, GPU time per batch, `channellast bench`)

DINOv3 ConvNeXt-T (ModelTemplate Classifier backbone, uint8 NHWC image in, resized to 224 inside the graph), batch 1 / 8 / 64 in ms,
all rows measured in one session (2026-12-05, driver 621.47):

| Graph | opt level 3 | opt level 5 | transposes + reformats at 64 (o3 / o5) |
|---|---|---|---|
| FP16, original (36 transposes) | 3.10 / 9.11 / 65.46 | 2.76 / 8.67 / 60.08 | 15.4 / 12.7 ms |
| FP16, channellast `--no-flat` | 2.13 / 7.05 / 49.99 | 2.93 / 9.09 / 62.32 | 0 / 6.7 ms |
| FP16, channellast (flat) | **2.08 / 6.19 / 39.71** | 2.21 / 6.38 / 40.40 | 0 / 1.1 ms |
| INT8 Q/DQ, original | 2.27 / 6.50 / 42.33 | 2.11 / 6.29 / 40.40 | 12.0 / 12.0 ms |
| INT8 Q/DQ, channellast `--no-flat` | 1.73 / 4.74 / 30.42 | 2.56 / 6.83 / 42.94 | 0 / 6.5 ms |
| INT8 Q/DQ, channellast (flat) | **1.61 / 4.31 / 28.07** | 1.63 / 4.77 / 30.00 | 0 / 0.9 ms |

The INT8 graph is ModelTemplate's mixed INT8 one before its channels-last rewrite (Q/DQ on the stem / downsample and pointwise
MatMuls; depthwise convs, LayerNorm and GELU in FP16). Outputs against the original engine: cos 0.99999 (FP16) and 0.9995 mean / 0.9991
min (INT8, both rewrites alike). The 0.9-1.1 ms left at opt level 5 is a Reformat on each side of the first depthwise conv.

timm ConvNeXt-T FP16 at 224 (same session):

| Graph | opt level 3 | opt level 5 |
|---|---|---|
| original (46 transposes) | 2.90 / 8.87 / 63.30 | 2.35 / 7.55 / 53.56 |
| channellast `--no-flat` | 2.18 / 7.08 / 49.95 | 3.09 / 9.08 / 62.39 |
| channellast (flat) | **2.09 / 5.87 / 37.13** | 2.11 / 5.95 / 38.58 |

Opt level 5 with `--no-flat` is slower: TensorRT stores Myelin's 4D tensors as NHWC8, which for an [N, H, W, C] tensor treats H as the
channel axis, and puts a Reformat on each side of every plugin (plugins are LINEAR only). 2D tensors can only be LINEAR, so on the
flattened graph there is nothing left to reformat.

`dwconv`: a thread computes a tile of output pixels for 2 channels, loading each input row of the tile once (one 4-byte load per input
pixel). FP16 input runs half2 math: each input row's taps are summed in half2 and added to an FP32 accumulator (error about 2x the FP16
output rounding: 1e-3 of max |y| vs 5e-4 before). TensorRT picks per layer among 4 tile shapes (plugin tactics: 2x8, 3x8, 1x14, 2x16;
FP32 / INT8 input keeps the FP32-math kernel with 4x4, 3x4, 1x4 x 4 channels, 4x8 x 1 channel). The 18 ConvNeXt-T depthwise layers at
batch 64 take 3.6-3.7 ms (4.7 ms with the FP32-math kernel, same session; a plain copy of the same tensors takes 3.1 ms). Tried and
dropped: a shared-memory input tile with halo per block (5.05-5.9 ms in a standalone harness, vs 4.5 ms for the FP32-math kernel and
3.5 ms for half2). ResNet18 and MobileNetV3-Small come out unchanged (0 plugins, 0 transposes, the same graph flat or not).

`channellast bench model.onnx --both` reproduces a row (original, `--no-flat`, flat).

### Per op

`channellast bench-ops [--only dwconv] [--batches 1,64]` builds each lowering on its own (single-op graph, FP16, realistic sizes) and
compares, on TensorRT at opt level 3: the original op (NCHW in and out), the original op with the NHWC <-> NCHW transposes a
channels-last neighbour needs, and the rewrite with NHWC I/O (flat where it changes the graph, else `--no-flat`). Errors are max
|out - ref| / max |ref| and cosine against onnxruntime FP32 on the original graph. `cache/bench_ops.md` marks a row as a regression
when ours is more than 3% slower than the original op alone, or its error is more than 1.5x the original's. Batch 64 in ms, plus
ours vs original at batch 1 (all rows, flat and not, in `cache/bench_ops.md`; one session, 2026-12-05):

| Op | Shape | Original | Original + T | Ours | vs original | vs original + T | Original err / cos | Ours err / cos | vs original, batch 1 |
|---|---|---|---|---|---|---|---|---|---|
| Conv 1x1 | 256->64 @56 | 2.116 | 3.328 | 0.699 | 3.03x | 4.76x | 1.5e-03 / 1.00000 | 2.2e-03 / 1.00000 | 0.93x (0.063 / 0.068 ms) |
| Conv 1x1 stride 2 | 256->512 @56 | 2.225 | 3.508 | 0.814 | 2.73x | 4.31x | 2.3e-03 / 1.00000 | 2.3e-03 / 1.00000 | 1.18x (0.065 / 0.055 ms) |
| Conv patchify 4x4/4 (stem) | 3->96 @224 | 1.039 | 1.409 | 1.086 | 0.96x | 1.30x | 1.2e-03 / 1.00000 | 9.8e-04 / 1.00000 | 1.39x (0.052 / 0.037 ms) |
| Conv 2x2/2 (downsample) | 96->192 @56 | 0.994 | 1.494 | 0.987 | 1.01x | 1.51x | 2.6e-03 / 1.00000 | 3.0e-03 / 1.00000 | 1.09x (0.042 / 0.038 ms) |
| Conv depthwise 7x7 | 96 @56 | 1.509 | 1.815 | 0.475 | 3.18x | 3.82x | 2.7e-03 / 1.00000 | 7.8e-04 / 1.00000 | 0.46x (0.022 / 0.047 ms) |
| Conv depthwise 7x7 | 384 @14 | 0.769 | 0.658 | 0.117 | 6.56x | 5.62x | 2.5e-03 / 1.00000 | 8.4e-04 / 1.00000 | 1.01x (0.028 / 0.027 ms) |
| Conv depthwise 3x3 | 144 @56 | 1.975 | 2.005 | 0.679 | 2.91x | 2.95x | 1.4e-03 / 1.00000 | 7.6e-04 / 1.00000 | 1.60x (0.058 / 0.036 ms) |
| Conv depthwise 3x3 stride 2 | 144 @56 | 1.194 | 1.271 | 0.445 | 2.68x | 2.86x | 4.3e-04 / 1.00000 | 6.7e-04 / 1.00000 | 0.66x (0.014 / 0.021 ms) |
| INT8 Conv 1x1 | 256->64 @56 | 1.596 | 3.135 | 1.847 | 0.86x | 1.70x | 9.0e-04 / 1.00000 | 3.9e-03 / 1.00000 | 0.98x (0.059 / 0.061 ms) |
| INT8 Conv 2x2/2 (downsample) | 96->192 @56 | 0.762 | 1.458 | 0.963 | 0.79x | 1.51x | 1.2e-03 / 1.00000 | 3.8e-03 / 1.00000 | 1.63x (0.067 / 0.041 ms) |
| INT8 Conv depthwise 7x7 (INT8 in) | 96 @56 | 1.727 | 2.320 | 0.901 | 1.92x | 2.58x | 2.2e-03 / 1.00000 | 3.5e-03 / 1.00000 | 1.09x (0.037 / 0.034 ms) |
| INT8 Conv depthwise 7x7 (INT8 in, out) | 96 @56 | 1.957 | 2.758 | 1.248 | 1.57x | 2.21x | 1.6e-02 / 0.99983 | 1.6e-02 / 0.99983 | 0.84x (0.069 / 0.082 ms) |
| ConvTranspose 2x2/2 | 256->128 @28 | 1.717 | 2.160 | 1.099 | 1.56x | 1.96x | 1.7e-03 / 1.00000 | 1.7e-03 / 1.00000 | 0.88x (0.042 / 0.048 ms) |
| GlobalAveragePool | 768 @7 | 0.072 | 0.122 | 0.070 | 1.03x | 1.73x | 4.2e-04 / 1.00000 | 4.2e-04 / 1.00000 | 0.60x (0.010 / 0.017 ms) |
| GlobalMaxPool | 768 @7 | 0.268 | 0.269 | 0.039 | 6.81x | 6.82x | 0.0e+00 / 1.00000 | 0.0e+00 / 1.00000 | 0.99x (0.019 / 0.020 ms) |
| MaxPool 2x2/2 | 64 @112 | 2.115 | 2.277 | 0.697 | 3.04x | 3.27x | 0.0e+00 / 1.00000 | 0.0e+00 / 1.00000 | 1.42x (0.022 / 0.015 ms) |
| AveragePool 2x2/2 | 64 @112 | 0.700 | 2.280 | 0.696 | 1.01x | 3.27x | 3.7e-04 / 1.00000 | 3.7e-04 / 1.00000 | 0.95x (0.014 / 0.015 ms) |
| MaxPool 3x3/2 pad 1 (plugin) | 64 @112 | 0.804 | 2.372 | 0.697 | 1.15x | 3.40x | 0.0e+00 / 1.00000 | 0.0e+00 / 1.00000 | 0.80x (0.018 / 0.023 ms) |
| AveragePool 3x3/1 pad 1 (plugin) | 64 @56 | 0.856 | 1.263 | 0.287 | 2.99x | 4.40x | 3.5e-04 / 1.00000 | 3.5e-04 / 1.00000 | 0.96x (0.015 / 0.016 ms) |
| BatchNormalization | 64 @112 | 1.142 | 3.544 | 1.145 | 1.00x | 3.09x | 6.0e-04 / 1.00000 | 6.0e-04 / 1.00000 | 0.87x (0.020 / 0.022 ms) |
| InstanceNormalization | 64 @56 | 0.289 | 0.857 | 0.288 | 1.00x | 2.97x | 6.8e-04 / 1.00000 | 5.5e-04 / 1.00000 | 0.27x (0.014 / 0.054 ms) |
| GroupNormalization 32 groups | 128 @56 | 0.580 | 1.710 | 0.576 | 1.01x | 2.97x | 6.7e-04 / 1.00000 | 3.6e-04 / 1.00000 | 0.32x (0.013 / 0.041 ms) |
| DepthToSpace 2 (DCR) | 256 @28 | 0.465 | 1.114 | 0.467 | 1.00x | 2.39x | 0.0e+00 / 1.00000 | 0.0e+00 / 1.00000 | 0.91x (0.014 / 0.016 ms) |
| SpaceToDepth 2 | 64 @56 | 0.469 | 1.064 | 0.465 | 1.01x | 2.29x | 0.0e+00 / 1.00000 | 0.0e+00 / 1.00000 | 0.88x (0.014 / 0.016 ms) |
| GridSample bilinear | 64 @56, grid 56x56 | 0.475 | 0.287 | 0.301 | 1.58x | 0.95x | 4.2e-04 / 1.00000 | 4.2e-04 / 1.00000 | 0.33x (0.013 / 0.041 ms) |
| RoiAlign avg 7x7 | 256 @56, 64 rois / image | 8.183 | 11.059 | 6.013 | 1.36x | 1.84x | 3.6e-01 / 0.99985 | 2.6e-04 / 1.00000 | 1.38x (0.130 / 0.095 ms) |

Only ops the rewrite lowers are listed. Dense convs other than 1x1 / patchify are not lowered: the layout choice leaves them in an
original-layout region, so a graph pays exactly what it paid before for them (a single-op table row would only time TensorRT's conv
plus the transposes the forced NHWC I/O adds). An im2col lowering (Pad + k*k Slices + Concat + MatMul) was an option until
2026-12-05 and is removed: the im2col tensor is k*k times the input, so the 3x3 64->64 @56 conv took 3.1-3.4 ms against TensorRT's
1.1 ms (0.37x; 0.49x at 128->128 @28, 0.68x at 256->256 @14). Shift-and-accumulate without the im2col tensor (Pad, then per tap a
shifted Slice, MatMul by W[kh, kw] and an Add chain / balanced Add tree / Sum, 4D or flat [N*H*W, C]) is worse: TensorRT materializes
every slice and partial product, 0.21x / 0.28x / 0.41x at batch 64 and 0.07-0.24x at batch 1 on the same three shapes. One MatMul to
9 x Co followed by a shifted Sum (3.2 ms) and 3 W-tap Concat + 3 MatMuls (4.0 ms) were no better either.

Read as: against the op alone (an NCHW graph with nothing to gain) every lowering is at 0.96x or better at batch 64 except the INT8 1x1
/ patchify MatMuls (0.86x, 0.79x; TensorRT's INT8 convs vary 0.76-0.80 ms between sessions on the 2x2/2 case), which also carry 3x the
error of TensorRT's INT8 convs (still cos 1.00000); the layout choice leaves such ops alone unless they sit next to last-axis ops,
where the "original + T" column is the one that counts (1.5-1.7x there). Changes on 2026-12-05:
- InstanceNorm / GroupNorm: plugin `nhwc::group_norm` instead of Reduce / Sub / Mul / Div (2.26 / 1.33 ms before, 0.29 / 0.58 now,
  equal to TensorRT's own). A block takes one image x 2-16+ channels (whole groups), reads its pixels once into registers while summing
  shifted x and x^2 per channel in FP32, combines per group through shared memory, and writes x * a + b from the registers; tactics
  pick channels per block / per thread and 256-1024 threads. Error is half of TensorRT's.
- Pools: every Max/AveragePool is the plugin, which now loads 2-8 channels per thread (tactics); the crop + Reshape + Reduce form of
  kernel == stride was 2x slower (AveragePool 2x2/2: 1.38 ms before, 0.70 now). Global pools reshape to [N, H*W, C] before the Reduce
  (0.050 -> 0.036 ms in isolation).
- GridSample: 2-8 channels per thread with one grid read and one set of taps per thread (0.76 ms before, 0.30 now, 1.6x faster than
  TensorRT's GridSample).

At batch 1 the plugins that reduce or sample per image are slower than TensorRT's op alone: InstanceNorm / GroupNorm (a block per image
and channel slice leaves most of the GPU idle at 3136 pixels: 0.04-0.05 vs 0.013 ms), GridSample (0.041 vs 0.013 ms), the depthwise
plugin on some shapes (too few tiles to fill the GPU); they still beat "original + T" except GridSample (and GlobalAveragePool,
0.017 vs 0.013 ms). Batch-1 times of 0.01-0.06 ms
move by 30-50% between runs. TensorRT's own ROIAlign plugin (original RoiAlign column) does not match onnxruntime here (3.6e-1 error).

## Tests

`python -m pytest -q tests`: every lowering against onnxruntime (FP32 tight, FP16 loose) with NHWC graph I/O, INT8 depthwise I/O, plus
ConvNeXt-atto, ResNet18, MobileNetV3 and a 1D ConvNeXt-style TCN exported from PyTorch (random weights) rewritten with the original I/O,
flat (opt level 3 and 5) and `--no-flat`, and a dynamic-H/W graph where flat falls back to 4D.

## License

Apache-2.0, see [LICENSE](LICENSE).

## AI Disclosure

Written with Claude Code (Anthropic); design decisions and review by the author.
