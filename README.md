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
| conv | Conv 1x1 (any stride) | [strided Slice] + MatMul; with Q/DQ and `--no-flat`: Reshape to [N*spatial, C, 1, 1] + Conv 1x1 + Reshape back |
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
  (Conv axis 0 -> MatMul axis 1 for patchify; ConvTranspose scales repeated per kernel tap).
- A per-tensor Q/DQ in front of a lowering that moves data (strided Slice and Reshape of a 1x1 conv, patchify Slices + Concat)
  is re-applied after the data movement, so TensorRT still sees DequantizeLinear -> Conv / MatMul and runs it in INT8.
- An NHWC tensor [N, H, W, C] has the memory of an NCHW [N*H*W, C, 1, 1], so with `--no-flat` an INT8 1x1 conv stays a standard
  Conv: TensorRT runs its own INT8 conv kernel (faster and closer to FP32 than the Myelin GEMM a MatMul becomes, which adds a
  separate output Cast kernel). Flat graphs keep the MatMul: TensorRT 11.5 fails to build them at opt level 3 (a fusePattern
  assertion) when the Conv's [M, Co, 1, 1] output feeds a 2D elementwise op.
- When act scale x weight scale falls below the FP16 normal range (6.1e-5) the weight scales are raised by 2^n and the output
  multiplied by 2^-n: TensorRT multiplies the two in FP16, in Myelin GEMMs and in its own conv alike (test: 25-45% error without,
  TensorRT's NCHW conv included; 0.2% with).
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
| Conv 1x1 | 256->64 @56 | 2.408 | 3.731 | 0.770 | 3.13x | 4.84x | 1.5e-03 / 1.00000 | 2.2e-03 / 1.00000 | 4.30x (0.083 / 0.019 ms) |
| Conv 1x1 stride 2 | 256->512 @56 | 2.406 | 3.956 | 0.967 | 2.49x | 4.09x | 2.3e-03 / 1.00000 | 2.3e-03 / 1.00000 | 1.22x (0.075 / 0.061 ms) |
| Conv patchify 4x4/4 (stem) | 3->96 @224 | 1.397 | 1.572 | 1.208 | 1.16x | 1.30x | 1.2e-03 / 1.00000 | 9.8e-04 / 1.00000 | 1.22x (0.044 / 0.036 ms) |
| Conv 2x2/2 (downsample) | 96->192 @56 | 1.121 | 1.673 | 1.056 | 1.06x | 1.58x | 2.6e-03 / 1.00000 | 3.0e-03 / 1.00000 | 1.41x (0.046 / 0.033 ms) |
| Conv depthwise 7x7 | 96 @56 | 1.684 | 2.022 | 0.530 | 3.18x | 3.82x | 2.7e-03 / 1.00000 | 7.8e-04 / 1.00000 | 1.89x (0.032 / 0.017 ms) |
| Conv depthwise 7x7 | 384 @14 | 0.554 | 0.737 | 0.141 | 3.93x | 5.22x | 2.5e-03 / 1.00000 | 8.4e-04 / 1.00000 | 0.78x (0.017 / 0.022 ms) |
| Conv depthwise 3x3 | 144 @56 | 0.755 | 2.464 | 0.753 | 1.00x | 3.27x | 1.4e-03 / 1.00000 | 7.6e-04 / 1.00000 | 0.84x (0.017 / 0.021 ms) |
| Conv depthwise 3x3 stride 2 | 144 @56 | 0.442 | 1.422 | 0.495 | 0.89x | 2.87x | 1.2e-03 / 1.00000 | 6.7e-04 / 1.00000 | 1.91x (0.055 / 0.029 ms) |
| INT8 Conv 1x1 | 256->64 @56 | 1.935 | 3.804 | 2.053 | 0.94x | 1.85x | 9.0e-04 / 1.00000 | 3.9e-03 / 1.00000 | 1.50x (0.071 / 0.047 ms) |
| INT8 Conv 1x1 `--no-flat` (Conv form) | 256->64 @56 | 1.935 | 3.804 | 1.750 | 1.11x | 2.17x | 9.0e-04 / 1.00000 | 2.3e-03 / 1.00000 | 1.64x (0.071 / 0.043 ms) |
| INT8 Conv 2x2/2 (downsample) | 96->192 @56 | 0.866 | 1.687 | 1.094 | 0.79x | 1.54x | 1.2e-03 / 1.00000 | 3.8e-03 / 1.00000 | 0.99x (0.052 / 0.053 ms) |
| INT8 Conv depthwise 7x7 (INT8 in) | 96 @56 | 1.939 | 2.658 | 1.073 | 1.81x | 2.48x | 3.5e-03 / 1.00000 | 3.5e-03 / 1.00000 | 0.93x (0.046 / 0.050 ms) |
| INT8 Conv depthwise 7x7 (INT8 in, out) | 96 @56 | 2.220 | 3.416 | 1.404 | 1.58x | 2.43x | 1.6e-02 / 0.99983 | 1.6e-02 / 0.99983 | 1.31x (0.086 / 0.066 ms) |
| ConvTranspose 2x2/2 | 256->128 @28 | 2.000 | 2.479 | 1.233 | 1.62x | 2.01x | 1.7e-03 / 1.00000 | 1.7e-03 / 1.00000 | 1.12x (0.051 / 0.046 ms) |
| GlobalAveragePool | 768 @7 | 0.062 | 0.073 | 0.038 | 1.63x | 1.92x | 4.2e-04 / 1.00000 | 4.2e-04 / 1.00000 | 0.41x (0.012 / 0.030 ms) |
| GlobalMaxPool | 768 @7 | 0.058 | 0.077 | 0.045 | 1.30x | 1.71x | 0.0e+00 / 1.00000 | 0.0e+00 / 1.00000 | 0.98x (0.014 / 0.014 ms) |
| MaxPool 2x2/2 | 64 @112 | 0.788 | 2.579 | 0.783 | 1.01x | 3.29x | 0.0e+00 / 1.00000 | 0.0e+00 / 1.00000 | 0.93x (0.015 / 0.016 ms) |
| AveragePool 2x2/2 | 64 @112 | 2.375 | 2.557 | 0.780 | 3.04x | 3.28x | 3.7e-04 / 1.00000 | 3.7e-04 / 1.00000 | 0.69x (0.016 / 0.024 ms) |
| MaxPool 3x3/2 pad 1 (plugin) | 64 @112 | 2.298 | 2.934 | 0.870 | 2.64x | 3.37x | 0.0e+00 / 1.00000 | 0.0e+00 / 1.00000 | 1.35x (0.020 / 0.015 ms) |
| AveragePool 3x3/1 pad 1 (plugin) | 64 @56 | 0.777 | 1.469 | 0.325 | 2.39x | 4.52x | 3.5e-04 / 1.00000 | 3.5e-04 / 1.00000 | 1.41x (0.029 / 0.021 ms) |
| BatchNormalization | 64 @112 | 1.282 | 3.984 | 1.274 | 1.01x | 3.13x | 6.0e-04 / 1.00000 | 6.0e-04 / 1.00000 | 1.08x (0.021 / 0.019 ms) |
| InstanceNormalization | 64 @56 | 0.345 | 0.963 | 0.323 | 1.07x | 2.98x | 6.8e-04 / 1.00000 | 5.5e-04 / 1.00000 | 0.83x (0.019 / 0.023 ms) |
| GroupNormalization 32 groups | 128 @56 | 0.652 | 1.912 | 0.654 | 1.00x | 2.93x | 6.7e-04 / 1.00000 | 3.6e-04 / 1.00000 | 0.35x (0.011 / 0.033 ms) |
| DepthToSpace 2 (DCR) | 256 @28 | 0.521 | 1.295 | 0.517 | 1.01x | 2.50x | 0.0e+00 / 1.00000 | 0.0e+00 / 1.00000 | 1.32x (0.018 / 0.014 ms) |
| SpaceToDepth 2 | 64 @56 | 0.523 | 1.191 | 0.522 | 1.00x | 2.28x | 0.0e+00 / 1.00000 | 0.0e+00 / 1.00000 | 1.74x (0.032 / 0.018 ms) |
| GridSample bilinear | 64 @56, grid 56x56 | 0.511 | 0.320 | 0.334 | 1.53x | 0.96x | 4.2e-04 / 1.00000 | 4.2e-04 / 1.00000 | 0.49x (0.014 / 0.028 ms) |
| RoiAlign avg 7x7 | 256 @56, 64 rois / image | 9.080 | 12.186 | 6.787 | 1.34x | 1.80x | 3.6e-01 / 0.99985 | 2.6e-04 / 1.00000 | 1.41x (0.143 / 0.102 ms) |

Only ops the rewrite lowers are listed. Dense convs other than 1x1 / patchify are not lowered: the layout choice leaves them in an
original-layout region, so a graph pays exactly what it paid before for them (a single-op table row would only time TensorRT's conv
plus the transposes the forced NHWC I/O adds). An im2col lowering (Pad + k*k Slices + Concat + MatMul) was an option until
2026-12-05 and is removed: the im2col tensor is k*k times the input, so the 3x3 64->64 @56 conv took 3.1-3.4 ms against TensorRT's
1.1 ms (0.37x; 0.49x at 128->128 @28, 0.68x at 256->256 @14). Shift-and-accumulate without the im2col tensor (Pad, then per tap a
shifted Slice, MatMul by W[kh, kw] and an Add chain / balanced Add tree / Sum, 4D or flat [N*H*W, C]) is worse: TensorRT materializes
every slice and partial product, 0.21x / 0.28x / 0.41x at batch 64 and 0.07-0.24x at batch 1 on the same three shapes. One MatMul to
9 x Co followed by a shifted Sum (3.2 ms) and 3 W-tap Concat + 3 MatMuls (4.0 ms) were no better either.

Read as: against the op alone (an NCHW graph with nothing to gain) every lowering is at 0.89x or better at batch 64 except the INT8
2x2/2 downsample (0.79x here, 0.80-0.92x in the two other runs of the day; error 3x TensorRT's INT8 conv, cos still 1.00000), and the
INT8 1x1 MatMul of flat graphs, which reads 0.86-0.94x (error 4x). The layout choice leaves such ops alone unless they sit next to
last-axis ops, where the "original + T" column is the one that counts (1.5-1.9x). TensorRT's own times move between sessions (INT8
Conv 2x2/2: 0.76-1.00 ms; depthwise 3x3 stride 2: 1.19 ms in one session, 0.44 in the next three), so a row near 0.8x can read either
side of it. Changes on 2026-12-05:
- INT8 Conv 1x1 with `--no-flat`: Reshape of the NHWC tensor to [N*H*W, C, 1, 1] (the same memory) + Q/DQ + a standard Conv 1x1 +
  Reshape back, instead of MatMul. TensorRT runs its own INT8 conv kernel: 256->64 @56 at batch 64 1.41-1.79 ms and 2.3-2.6e-3 error
  across runs (1.1-1.4x the original op; TensorRT's NCHW INT8 conv: 0.9-1.1e-3 error), against 1.85 ms and 3.9e-3 for MatMul (0.86x).
  The bias is an Add after the Reshape back (1.41 vs 1.77 ms inside the Conv, same run). Flat (the default) keeps the MatMul: with the
  Conv form TensorRT 11.5 fails to build at opt level 3 (fusePattern assertion) once the Conv's [M, Co, 1, 1] output reaches a 2D
  elementwise op (bias in or out of the Conv, a 4D bias Add, a 2D Reshape, a 1D Conv: all fail on a Q/DQ ConvNeXt-atto or the single
  op), so the INT8 1x1 flat row stays at 0.86-0.94x. FP16 keeps MatMul everywhere: the Conv form equals the flat MatMul on the single op
  (0.70 ms) but is slower on a whole ConvNeXt-atto (conv_mlp, all MLPs Conv 1x1; 15.2-16.4 vs 13.0-14.2 ms at batch 64, same run). The
  FP16-subnormal scale shift applies to the Conv form too: TensorRT's own NCHW INT8 conv has the same ~25% error there (test).
- INT8 Conv 2x2/2 (and patchify) stays strided Slices + Concat + Q/DQ + MatMul. Profile at batch 64: the 4 Slices with the re-applied
  Q, the GEMM and a separate Cast kernel (Myelin GEMMs multiply the scales in FP16 and cast in another kernel) against TensorRT's Q +
  INT8 conv + reformat. Tried and dropped (0.48-0.75x of the 0.76 ms original in the same runs): Conv 1x1 on the Slices + Concat
  output (1.02 vs 0.96 ms MatMul, error 2.0e-3 vs 3.4e-3: the Slices run as 4 separate kernels plus 4 Q copies), space-to-depth by
  Reshape + 5D / 6D Transpose before a Conv 1x1 (1.44-1.6 ms: the Transpose is a 0.9 ms shuffle), 2 Slices on the outer axes only
  (1.10 ms), Q before the Slices (TensorRT refuses a Q in front of Slice), Q/DQ before the Slices (the Conv then runs in FP16, 1.9
  ms), MatMul without bias (the Cast kernel stays). The FP16 2x2/2 is faster as Conv 1x1 (0.84 vs 0.99 ms at batch 64) but slower at
  batch 1 (0.065 vs 0.038 ms), and the Cin = 3 stem is slower both ways (1.65 vs 1.08 ms), so patchify keeps MatMul in FP16 too.
- DINOv3 ConvNeXt-T is unchanged by this: its pointwise layers are MatMul (Linear) in the ONNX and only the stem and 3 downsamples are
  Convs, so the flat graph is the same as before (final run, o3 flat, batch 1 / 8 / 64: FP16 2.31 / 6.71 / 47.90 ms vs original 2.60 /
  10.34 / 76.51; INT8 1.71 / 5.11 / 34.41 vs 2.31 / 7.63 / 50.82, in a slower-clocked session than the table above; cos 0.99999 and
  0.99948 mean / 0.99911 min as before).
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
