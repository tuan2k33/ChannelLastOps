# channellast

ONNX fixes Conv, pooling, BatchNorm/InstanceNorm/GroupNorm, DepthToSpace/SpaceToDepth, GridSample and RoiAlign to NCHW. TensorRT runs
them channels-last inside anyway, but when such an op sits next to a last-axis op (LayerNorm over channels, a Linear as MatMul, softmax
over channels) the graph carries a Transpose on each side, and TensorRT does not remove them: ConvNeXt-T spends about a quarter of its
time moving data around its 18 depthwise convs.

`channellast` rewrites the ONNX graph so those ops run on NHWC tensors:

- **standard ONNX ops** wherever an equivalent exists (1x1 and patchify convs as MatMul, pools with kernel == stride as Reshape + Reduce,
  norms as Reduce/Mul/Add over the last axis, DepthToSpace as inner-axis Reshape/Transpose);
- **NHWC CUDA kernels** as TensorRT AOT Python plugins only where no standard form exists (depthwise conv, overlapping pools,
  GridSample, RoiAlign). The PTX is stored inside the engine: the engine runs on plain TensorRT (`trtexec`, C++), no `.so` to ship.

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
the channel axis (elementwise, Q/DQ, LayerNorm, Softmax, last-axis Reduce, MatMul, the depthwise plugin), with one Reshape in and one
out where an op needs H and W. Equal or faster everywhere measured (below), and it is what makes opt level 5 work. Where H or W is
dynamic the region stays 4D (no error); `--no-flat` (`flat=False`) keeps it 4D everywhere. All-conv nets are not affected either way.

## Ops

Feature maps of rank 3-5 ([N, C, L], [N, C, H, W], [N, C, D, H, W]) go channels-last ([N, *spatial, C]); every lowering is written
once for 1D / 2D / 3D, and the plugins are 3D kernels where 1D / 2D run with unit leading dimensions (compile-time constants, no cost).

| Group (file) | Op | Channels-last form |
|---|---|---|
| conv | Conv 1x1 (any stride) | [strided Slice] + MatMul |
| conv | Conv kernel == stride, no pad (patchify, downsample) | strided Slices + Concat + MatMul |
| conv | Conv depthwise (any kernel, stride, pads, dilation) | plugin `nhwc::dwconv` |
| conv | other group-1 Conv | left to TensorRT, or im2col (Pad + Slices + Concat + MatMul) with `--conv im2col` |
| conv | ConvTranspose kernel == stride | MatMul + pixel shuffle |
| pool | GlobalAveragePool / GlobalMaxPool | ReduceMean / ReduceMax over the spatial axes |
| pool | Max/AveragePool kernel == stride, no pad | crop + Reshape + ReduceMax / ReduceMean |
| pool | other Max/AveragePool (pads, overlap, dilation, ceil_mode, count_include_pad) | plugin `nhwc::pool` |
| norm | BatchNormalization (inference) | Mul + Add |
| norm | InstanceNormalization, GroupNormalization (opset 18 and 21) | Reduce / Sub / Mul / Div over the last axes |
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
- A per-tensor Q/DQ in front of a lowering that moves data (strided Slice of a 1x1 stride-s conv, patchify / im2col Slices + Concat)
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
|out - ref| / max |ref| and cosine against onnxruntime FP32 on the original graph. A row is a regression when ours is more than 3%
slower than the original op alone, or its error is more than 1.5x the original's. Batch 64 in ms (all rows and batch 1 go to
`cache/bench_ops.md`; one session, 2026-12-05):

| Op | Shape | Original | Original + T | Ours | vs original | vs original + T | Original err / cos | Ours err / cos | |
|---|---|---|---|---|---|---|---|---|---|
| Conv 1x1 | 256->64 @56 | 2.116 | 3.328 | 0.699 | 3.03x | 4.76x | 1.5e-03 / 1.00000 | 2.2e-03 / 1.00000 |  |
| Conv 1x1 stride 2 | 256->512 @56 | 2.228 | 3.507 | 0.814 | 2.74x | 4.31x | 2.3e-03 / 1.00000 | 2.3e-03 / 1.00000 |  |
| Conv patchify 4x4/4 (stem) | 3->96 @224 | 1.038 | 1.408 | 1.086 | 0.96x | 1.30x | 1.2e-03 / 1.00000 | 9.8e-04 / 1.00000 | **regression** (time) |
| Conv 2x2/2 (downsample) | 96->192 @56 | 0.995 | 1.492 | 0.987 | 1.01x | 1.51x | 2.6e-03 / 1.00000 | 3.0e-03 / 1.00000 |  |
| Conv depthwise 7x7 | 96 @56 | 1.509 | 1.814 | 0.471 | 3.20x | 3.85x | 2.7e-03 / 1.00000 | 7.8e-04 / 1.00000 |  |
| Conv depthwise 7x7 | 384 @14 | 0.511 | 0.657 | 0.117 | 4.36x | 5.61x | 2.5e-03 / 1.00000 | 8.4e-04 / 1.00000 |  |
| Conv depthwise 3x3 | 144 @56 | 0.662 | 2.004 | 0.679 | 0.97x | 2.95x | 1.4e-03 / 1.00000 | 7.6e-04 / 1.00000 |  |
| Conv depthwise 3x3 stride 2 | 144 @56 | 1.194 | 1.270 | 0.445 | 2.68x | 2.85x | 4.3e-04 / 1.00000 | 6.7e-04 / 1.00000 |  |
| Conv 3x3 dense (left to TensorRT) | 64->64 @56 | 1.160 | 1.583 | 1.582 | 0.73x | 1.00x | 3.3e-03 / 1.00000 | 3.3e-03 / 1.00000 | **regression** (time) |
| Conv 3x3 dense, --conv im2col | 64->64 @56 | 1.113 | 1.581 | 3.415 | 0.33x | 0.46x | 2.6e-03 / 1.00000 | 2.4e-03 / 1.00000 | **regression** (time) |
| INT8 Conv 1x1 | 256->64 @56 | 1.597 | 3.133 | 1.848 | 0.86x | 1.70x | 1.0e-03 / 1.00000 | 4.5e-03 / 1.00000 | **regression** (time) (error) |
| INT8 Conv 2x2/2 (downsample) | 96->192 @56 | 0.797 | 1.459 | 0.963 | 0.83x | 1.51x | 1.1e-03 / 1.00000 | 3.4e-03 / 1.00000 | **regression** (time) (error) |
| INT8 Conv depthwise 7x7 (INT8 in) | 96 @56 | 1.731 | 2.324 | 0.905 | 1.91x | 2.57x | 4.4e-03 / 1.00000 | 3.9e-03 / 1.00000 |  |
| INT8 Conv depthwise 7x7 (INT8 in, out) | 96 @56 | 1.953 | 2.757 | 1.248 | 1.57x | 2.21x | 8.4e-03 / 0.99985 | 8.4e-03 / 0.99985 |  |
| ConvTranspose 2x2/2 | 256->128 @28 | 1.717 | 2.173 | 1.101 | 1.56x | 1.97x | 1.5e-03 / 1.00000 | 1.5e-03 / 1.00000 |  |
| GlobalAveragePool | 768 @7 | 0.264 | 0.270 | 0.255 | 1.04x | 1.06x | 3.5e-04 / 1.00000 | 3.5e-04 / 1.00000 |  |
| GlobalMaxPool | 768 @7 | 0.282 | 0.272 | 0.269 | 1.05x | 1.01x | 0.0e+00 / 1.00000 | 0.0e+00 / 1.00000 |  |
| MaxPool 2x2/2 | 64 @112 | 2.115 | 2.271 | 1.356 | 1.56x | 1.67x | 0.0e+00 / 1.00000 | 0.0e+00 / 1.00000 |  |
| AveragePool 2x2/2 | 64 @112 | 0.714 | 2.276 | 1.377 | 0.52x | 1.65x | 3.5e-04 / 1.00000 | 3.5e-04 / 1.00000 | **regression** (time) |
| MaxPool 3x3/2 pad 1 (plugin) | 64 @112 | 2.116 | 2.372 | 0.908 | 2.33x | 2.61x | 0.0e+00 / 1.00000 | 0.0e+00 / 1.00000 |  |
| AveragePool 3x3/1 pad 1 (plugin) | 64 @56 | 0.857 | 1.263 | 0.924 | 0.93x | 1.37x | 2.4e-04 / 1.00000 | 2.4e-04 / 1.00000 | **regression** (time) |
| BatchNormalization | 64 @112 | 1.142 | 3.544 | 1.145 | 1.00x | 3.10x | 4.2e-04 / 1.00000 | 4.1e-04 / 1.00000 |  |
| InstanceNormalization | 64 @56 | 0.289 | 0.857 | 2.257 | 0.13x | 0.38x | 6.5e-04 / 1.00000 | 9.4e-04 / 1.00000 | **regression** (time) |
| GroupNormalization 32 groups | 128 @56 | 0.580 | 1.711 | 1.329 | 0.44x | 1.29x | 6.4e-04 / 1.00000 | 1.2e-03 / 1.00000 | **regression** (time) (error) |
| DepthToSpace 2 (DCR) | 256 @28 | 0.873 | 1.113 | 0.467 | 1.87x | 2.39x | 0.0e+00 / 1.00000 | 0.0e+00 / 1.00000 |  |
| SpaceToDepth 2 | 64 @56 | 0.470 | 1.063 | 0.467 | 1.01x | 2.28x | 0.0e+00 / 1.00000 | 0.0e+00 / 1.00000 |  |
| GridSample bilinear | 64 @56, grid 56x56 | 0.476 | 0.287 | 0.763 | 0.62x | 0.38x | 2.9e-04 / 1.00000 | 2.9e-04 / 1.00000 | **regression** (time) |
| RoiAlign avg 7x7 | 256 @56, 64 rois / image | 8.163 | 11.033 | 5.995 | 1.36x | 1.84x | 3.9e-01 / 0.99983 | 2.5e-04 / 1.00000 |  |

Read as: inside a channels-last graph the comparison that counts is the "original + T" column, since without the rewrite the op pays
for its two transposes. There, ours loses on InstanceNormalization (Reduce / Sub / Mul / Div is 2.6x slower than TensorRT's fused
norm plus transposes), GridSample (the plugin is 2.7x slower than TensorRT's own GridSample with transposes), `--conv im2col` (2.2x,
which is why it is opt-in), and the 3x3 dense conv left to TensorRT is equal by construction. Against the op alone (an NCHW graph
with nothing to gain), the standard-op lowerings of AveragePool k == s, Instance/GroupNorm and INT8 1x1 / patchify MatMuls are slower,
and the INT8 MatMuls carry 3-4.5x the error of TensorRT's INT8 convs (still cos 1.00000), which the layout choice avoids by leaving such
ops alone unless they sit next to last-axis ops. At batch 1 the depthwise plugin is slower than TensorRT's NCHW conv on the alone
column (0.033 vs 0.026 ms at 96 @56, 0.038 vs 0.012 ms for 3x3 stride 2: the tiles leave too few threads to fill the GPU), but faster
than original + T. TensorRT's own ROIAlign plugin (original RoiAlign column) does not match onnxruntime here (3.9e-1 error).

## Tests

`python -m pytest -q tests`: every lowering against onnxruntime (FP32 tight, FP16 loose) with NHWC graph I/O, INT8 depthwise I/O, plus
ConvNeXt-atto, ResNet18, MobileNetV3 and a 1D ConvNeXt-style TCN exported from PyTorch (random weights) rewritten with the original I/O,
flat (opt level 3 and 5) and `--no-flat`, and a dynamic-H/W graph where flat falls back to 4D.

## License

Apache-2.0, see [LICENSE](LICENSE).

## AI Disclosure

Written with Claude Code (Anthropic); design decisions and review by the author.
