# ChannelLastOps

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
pip install git+https://github.com/tuan2k33/ChannelLastOps          # or pip install -e . in a clone; needs tensorrt, cuda-core, onnx
python convert.py model.onnx model.cl.onnx [--flat]                  # rewritten ONNX (this package is needed to build it)
python convert.py model.onnx model.cl.onnx --flat --engine model.engine --shapes x:1x3x224x224,8x3x224x224,64x3x224x224
trtexec --loadEngine=model.engine                                    # no plugin library needed at run time (DeepStream nvinfer too)
```

```python
import onnx
from channellast import rewrite
from channellast.engine import build
model, stats = rewrite(onnx.load("model.onnx"), io="keep", conv="keep", flat=True)
build(model, "model.engine", {"x": ((1, 3, 224, 224), (8, 3, 224, 224), (64, 3, 224, 224))})
```

`trtexec --onnx` cannot build the rewritten ONNX: the plugins are registered from Python while building. Engines are tied to the GPU and
TensorRT version, so on a Jetson build on the Jetson (NVRTC compiles for the GPU it runs on; `CHANNELLAST_ARCH=87` forces an
architecture). `jetson/` has the scripts for that (not tested yet).

`--flat` (recommended for ConvNeXt-like graphs, needs fixed spatial sizes) also runs the channels-last region on 2D [N*H*W, C] tensors:
every op that only works on the channel axis (elementwise, Q/DQ, LayerNorm, Softmax, last-axis Reduce, MatMul, the depthwise plugin),
with one Reshape in and one out where an op needs H and W. Equal or faster at opt level 3, and it is what makes opt level 5 work (below).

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

## Results (RTX 3050 Ti Laptop, TensorRT 11.5, GPU time per batch, `bench.py`)

DINOv3 ConvNeXt-T (ModelTemplate Classifier backbone, uint8 NHWC image in, resized to 224 inside the graph), batch 1 / 8 / 64 in ms:

| Graph | opt level 3 | opt level 5 | transposes + reformats at 64 (o3 / o5) |
|---|---|---|---|
| FP16, original (36 transposes) | 3.36 / 9.93 / 71.30 | 3.45 / 9.28 / 64.82 | 17.1 / 15.4 ms |
| FP16, channellast | 2.74 / 7.78 / 55.75 | 3.58 / 9.85 / 69.07 | 0 / 7.3 ms |
| FP16, channellast `--flat` | **2.53 / 7.87 / 51.23** | **2.94 / 7.99 / 54.95** | 0 / 1.4 ms |
| INT8 Q/DQ, original | 2.81 / 7.18 / 47.91 | 2.55 / 6.85 / 43.38 | 16.6 / 13.3 ms |
| INT8 Q/DQ, channellast | 1.98 / 5.19 / 34.11 | 2.83 / 7.71 / 48.21 | 0 / 7.6 ms |
| INT8 Q/DQ, channellast `--flat` | **1.97 / 5.23 / 33.60** | **1.91 / 5.28 / 33.14** | 0 / 0.9 ms |

Outputs: cos 0.99999 (FP16) and 0.9995 (INT8) against the original engine. timm ConvNeXt-T FP16 at 224 (opt level 3, older kernel,
no `--flat`): 3.36 / 9.66 / 69.24 -> 2.65 / 8.28 / 60.51 ms.

Opt level 5 without `--flat` is slower: TensorRT stores Myelin's 4D tensors as NHWC8, which for an [N, H, W, C] tensor treats H as the
channel axis, and puts a Reformat on each side of every plugin (plugins are LINEAR only). 2D tensors can only be LINEAR, so on the
flattened graph there is nothing left to reformat.

`dwconv`: a thread computes a 4x4 output tile for 2 channels (one 4-byte load per input pixel, each input row loaded once per tile);
TensorRT picks per layer among 4 tile shapes (plugin tactics). The 18 ConvNeXt-T depthwise layers take ~4.8 ms at batch 64 (9.6 ms with
one channel x 4 pixels per thread; ~3.4 ms is the bandwidth bound of this GPU). It is not bandwidth-bound at these sizes: INT8 in/out
gives the same kernel time (0.66-0.69 ms for 96 channels at 56x56, batch 64); its gain is the Q/DQ kernels it removes.

ResNet18 and MobileNetV3-Small come out unchanged (0 plugins, 0 transposes). `python bench.py ...` reproduces a row.

## Tests

`python -m pytest -q tests`: every lowering against onnxruntime (FP32 tight, FP16 loose) with NHWC graph I/O, INT8 depthwise I/O, plus
ConvNeXt-atto, ResNet18, MobileNetV3 and a 1D ConvNeXt-style TCN exported from PyTorch (random weights) rewritten with the original I/O,
with and without `--flat` (opt level 3 and 5).

## License

Apache-2.0, see [LICENSE](LICENSE).

## AI Disclosure

Written with Claude Code (Anthropic); design decisions and review by the author.
