# TensorRT-nhwcOps

ONNX fixes Conv, pooling, BatchNorm/InstanceNorm/GroupNorm, DepthToSpace/SpaceToDepth, GridSample and RoiAlign to NCHW. TensorRT runs
them channels-last inside anyway, but when such an op sits next to a last-axis op (LayerNorm over channels, a Linear as MatMul, softmax
over channels) the graph carries a Transpose on each side, and TensorRT does not remove them: ConvNeXt-T spends about a quarter of its
time moving data around its 18 depthwise convs.

`nhwcops` rewrites the ONNX graph so those ops run on NHWC tensors:

- **standard ONNX ops** wherever an equivalent exists (1x1 and patchify convs as MatMul, pools with kernel == stride as Reshape + Reduce,
  norms as Reduce/Mul/Add over the last axis, DepthToSpace as inner-axis Reshape/Transpose);
- **NHWC CUDA kernels** as TensorRT AOT Python plugins only where no standard form exists (depthwise conv, overlapping pools,
  GridSample, RoiAlign). The PTX is stored inside the engine: the engine runs on plain TensorRT (`trtexec`, C++), no `.so` to ship.

Layout is chosen per connected region of the graph to minimise the bytes moved by transposes, so all-conv networks (ResNet, MobileNet)
are left exactly as they are, and ConvNeXt-like ones go NHWC end to end.

## Use

```bash
python convert.py model.onnx model.nhwc.onnx                       # rewritten ONNX (needs this package to build)
python convert.py model.onnx model.nhwc.onnx --engine model.engine --shapes x:1x3x224x224,8x3x224x224,64x3x224x224
trtexec --loadEngine=model.engine                                   # no plugin library needed at run time
```

```python
import onnx
from nhwcops import rewrite
model, stats = rewrite(onnx.load("model.onnx"), io="keep", conv="keep")
```

Engines are tied to the GPU and TensorRT version: on a Jetson, run `convert.py` on the Jetson (NVRTC compiles for the GPU it runs on;
`NHWCOPS_ARCH=87` forces an architecture).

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
- Depthwise convs become the FP16/FP32 plugin: same result as DequantizeLinear -> conv, not yet INT8 in/out.

## Results (RTX 3050 Ti Laptop, TensorRT 11.5, opt level 3, GPU time per batch)

| Model | Graph | batch 1 / 8 / 64 (ms) | transposes + reformats at 64 | cos vs original |
|---|---|---|---|---|
| timm ConvNeXt-T, FP16, 224 | original | 3.36 / 9.66 / 69.24 | 16.6 ms | |
| | nhwcops | **2.65 / 8.28 / 60.51** | 0.2 ms | 0.99999 |
| DINOv3 ConvNeXt-T INT8 Q/DQ (ModelTemplate Classifier, uint8 NHWC image in) | original | 2.81 / 7.04 / 46.04 | 14.2 ms | |
| | nhwcops | **1.91 / 5.54 / 36.11** | 0 ms | 0.99946 |

`dwconv`: a thread computes a 4x4 output tile for 2 channels (one 4-byte load per input pixel, each input row loaded once per tile);
TensorRT picks per layer among 4 tile shapes (plugin tactics). The 18 ConvNeXt-T depthwise layers take 4.8 ms at batch 64 (9.6 ms
with one channel x 4 pixels per thread; ~3.4 ms is the bandwidth bound of this GPU). The timm FP16 row was measured with the old kernel.

Build at opt level 3 (default): 0 transposes and 0 reformats in the engine. At opt level 5 TensorRT stores Myelin's 4D tensors as
NHWC8, which for an [N, H, W, C] tensor treats H as the channel axis, and puts a Reformat on each side of every plugin (plugins are
LINEAR only): 55.4 vs 45.1 ms for the original. `--flat` hands the plugins [N*H*W, C] tensors (2D tensors can only be LINEAR) and removes
36 of the 38 reformats, but Myelin then does the same conversion inside its own kernels (47.2 vs 44.4 ms); TensorRT has no API to pick
Myelin's internal formats. At opt level 3 `--flat` costs ~4%, hence off by default.

ResNet18 and MobileNetV3-Small come out unchanged (0 plugins, 0 transposes). `python bench.py ...` reproduces a row.

## Tests

`python -m pytest -q tests`: every lowering against onnxruntime (FP32 tight, FP16 loose) with NHWC graph I/O, plus ConvNeXt-atto,
ResNet18 and MobileNetV3 exported from PyTorch (random weights) rewritten with the original I/O.

## AI Disclosure

Written with Claude Code (Anthropic); design decisions and review by the author.
