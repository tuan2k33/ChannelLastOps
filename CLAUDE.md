# CLAUDE.md

## Goal

Make the ops ONNX fixes to NCHW (Conv, ConvTranspose, pools, BatchNorm / InstanceNorm / GroupNorm, DepthToSpace / SpaceToDepth,
GridSample, RoiAlign) run channels-last on TensorRT, so graphs that mix them with last-axis ops (ConvNeXt-style depthwise + LayerNorm)
lose the transposes around them. Standard ONNX ops wherever an equivalent exists; NHWC CUDA kernels as TensorRT AOT Python plugins
(NVRTC, PTX stored in the engine) only where none does. Started 2026-12-03 from ModelTemplate/Classifier, where the 36 transposes
around DINOv3 ConvNeXt-T's depthwise convs were the cost left.

## Commands

Run from the repo root with `.venv/bin/python` (env = the shared base env: TensorRT 11.5, cuda.core, onnx, onnxruntime, torch, timm).

```bash
python -m pytest -q tests                     # every op vs onnxruntime (FP32 + FP16) and whole models (~4 min)
python -m pytest -q tests/test_ops.py -k dw   # one group
python convert.py in.onnx out.onnx [--engine e.engine --shapes x:1x3x224x224,8x3x224x224,64x3x224x224]
python bench.py timm:convnext_tiny            # original vs rewritten: ms at batch 1/8/64, transpose time, cosine
```

## Rules

- One file per op group in `nhwcops/` (conv, pool, norm, space, sample); a group exposes `OPS = {op_type: Lower(can, emit)}`. Write
  lowerings once for rank 3-5 (`core.perm(r)`, `core.ax(a, r)`), plugins as 3D kernels with unit leading dims for 1D / 2D. Layout-free
  ops live in `flex.py`, the layout choice in `rewrite.py`, graph helpers in `core.py`, NVRTC/plugin plumbing in `plugin.py`.
- Prefer a standard-op lowering; a plugin only when no standard-op form exists or it is clearly slower.
- Every new lowering gets a test in `tests/test_ops.py` against onnxruntime FP32 (onnxruntime with its graph optimizations is fine here:
  the reference is the original graph, not a Q/DQ fusion).
- Always check outputs (cos) after building an engine: TensorRT has built wrong engines on some opt levels / tiling settings.
- Outputs (exported ONNX, engines, profiles) go to `cache/` (git-ignored).

## Lessons

- tensorrt.plugin `aot_impl` needs full type hints including the return annotation; ShapeExpr arithmetic needs the ShapeExpr on the left.
- A custom ONNX domain (`nhwc`) with `plugin_namespace` + `aot=1` attributes is picked up by the TensorRT ONNX parser.
- Layout choice is per component and weighted by tensor size: an all-conv net (ResNet, MobileNet) is left untouched because TensorRT
  already runs it channels-last internally; the gain is only where NCHW ops meet last-axis ops.
- Tensor formats show in the engine inspector only with an execution context attached (`inspector.execution_context = ctx`); without
  it every format reads "not available due to dynamic shapes".
- TensorRT's vectorized formats (NHWC8, CHW32...) take dim 1 as the channel axis whatever the graph means: on an NHWC tensor that is H.
  2D tensors are always LINEAR.
