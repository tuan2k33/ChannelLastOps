# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Goal

ONNX fixes some ops to NCHW: Conv, ConvTranspose, pools, BatchNorm / InstanceNorm / GroupNorm, DepthToSpace / SpaceToDepth, GridSample
and RoiAlign. This repo makes them run channels-last on TensorRT, so graphs that mix them with last-axis ops (ConvNeXt-style depthwise +
LayerNorm) lose the transposes around them.

- Use standard ONNX ops wherever an equivalent exists.
- Write NHWC CUDA kernels only where none does. They ship as TensorRT AOT Python plugins: NVRTC compiles them and the PTX is stored in
  the engine.
- Origin: started 2026-12-03 from ModelTemplate/Classifier, where the 36 transposes around DINOv3 ConvNeXt-T's depthwise convs were the
  cost left. The repo was named TensorRT-nhwcOps until the same day, ChannelLastOps until 2026-12-05 (renamed `channellast`, the
  pip / package / command name, the user's decision).
- Public on GitHub (github.com/tuan2k33/channellast, Apache-2.0, the user's decision 2026-12-03); ModelTemplate's HF model card links it.
- Shipped as a pure-Python pip package `channellast` (PyPI, the user's decision 2026-12-05): Python AOT plugins only. Engines are
  built with `channellast build` and then run anywhere (trtexec --loadEngine, DeepStream model-engine-file) without the package; the
  C++ plugin library in `cross/` is not in the package (only for a Jetson without Python / AOT plugins).
- Consumer: ModelTemplate/Classifier installs this package (`pip install -e`, `--no-deps`) and builds its ConvNeXt backbone with
  `channellast.engine.build`.

## Commands

Run from the repo root with `.venv/bin/python`. The venv is a `mkproj` venv that sees the shared base env (TensorRT 11.5, cuda.core,
onnx, onnxruntime, torch, timm). `pyproject.toml` only makes the package installable elsewhere.

```bash
python -m pytest -q tests                                   # every op vs onnxruntime (FP32 + FP16) + whole models (~6 min)
python -m pytest -q tests/test_ops.py -k "depthwise"        # one group / one test by name
python -m pytest -q tests/test_models.py -k convnext_atto   # one whole model
python -m channellast convert in.onnx out.onnx [--no-flat]  # the `channellast` command once installed (pip install -e .)
python -m channellast build in.onnx e.engine --shapes x:1x3x224x224,8x3x224x224,64x3x224x224 [--opt-level 3] [--check]
python -m channellast bench timm:convnext_tiny [--both] [--opt-level 5]   # original vs rewritten (--both: also --no-flat): ms, profile, cos
python -m channellast bench model.onnx --input image --shape 224x224x3 --dtype uint8
python -m channellast bench-ops [--only dwconv]              # per-op table vs the original op on TensorRT (cache/bench_ops.md)
```

The CLI is `channellast/cli.py`; `bench.py` / `bench_ops.py` live in the package and write to `./cache`. There is no linter or build
step for the package. `cross/` (parked, aarch64 part untested): `make -C cross` builds a C++ TensorRT plugin library of the same
plugins (NVRTC at engine build, PTX serialized), `make -C cross cross SYSROOT=...` cross-compiles it for a Jetson, `python
cross/check.py` checks the x86 build against the Python plugins, `cross/pack.sh model.onnx` packs for the device. `cross/gen.py`
generates the kernel header from `channellast/*.py` and fails when Python code that `cross/plugins.cpp` mirrors changes (fingerprints);
after changing a plugin's defines, shapes, launch or kernel signature, update `plugins.cpp` and run `python cross/gen.py --fingerprints`.

Release: bump `version` in pyproject.toml, `python -m build` (sdist + pure wheel), check the wheel in a clean venv, the user uploads
with twine (the token is theirs).

## Architecture

`rewrite(model, io, skip, flat)` in `channellast/rewrite.py` runs these steps:

1. **`core.Ctx`** runs ONNX shape inference (data_prop) and holds the graph facts: shapes, constants, producer and consumer maps. It
   also holds what is being built: the new nodes, `phys[(tensor, L)]` (physical name of a logical tensor in layout L: 0 = original,
   1 = channels-last), the stats, and `fused` (original nodes a lowering already absorbed).
2. **`classify`** gives each node a kind and joins tensors into components with union-find:
   - `const`.
   - `lower`: some group's `Lower.can` accepts it. Its data in and out join one component.
   - `transpose`: cuts a component.
   - `flex` / `sink`: decided by `flex.kind`. Layout-free ops join their feature-map operands.
   - `opaque`: needs the original layout.
3. **`choose`** labels every component all-original or all-channels-last. It flips greedily to minimise the transpose bytes coming
   from graph I/O, opaque ops and the graph's own Transposes (those cost 0 if they become identity).
4. **Emit**, in node order:
   - Lowered nodes call `handler.emit`.
   - Existing Transposes are recomputed, and aliased away when they become identity.
   - Flex nodes go through `flex.emit`, which remaps axis attributes, axes inputs and per-axis vectors.
   - Opaque nodes are copied.
   - `ctx.get(t, L)` inserts a Transpose (or permutes a constant) on demand.
   - Shapes of new channels-last outputs are recorded as value_info, because plugin outputs are opaque to shape inference.
5. **`finish`** runs dead-code elimination, permutes the I/O dims when `io="nhwc"`, and adds the `nhwc` opset import if plugins were used.
6. **`flatten.flatten`** (`flat=True`, the default since 2026-12-05) runs every last-axis-only op of a channels-last region on 2D `[N*spatial, C]`: elementwise,
   Q/DQ, LayerNorm, Softmax, last-axis Reduce, MatMul by a 2D weight, and the dwconv plugin (via its `fd/fh/fw` attributes). A Reshape goes
   in where a region starts and out where an op needs the spatial axes. It needs static spatial dims.

Op groups (`conv`, `pool`, `norm`, `space`, `sample`) each expose `OPS = {op_type: Lower(can, emit, data_in, data_out, fixed)}`. Plugins
(`dwconv`, `pool`, `group_norm`, `grid_sample`, `roi_align`) live in the same file as their lowering:
- `@trtp.register` gives the output shape.
- `@trtp.autotune` gives the types, formats and tactics.
- `@trtp.aot_impl` returns the PTX from `plugin.ptx(CUDA_SOURCE, **defines)`, with constants baked in as `#define`s, plus the launch
  grid and SymInt extra args.

The ONNX node is created by `plugin.node` (domain `nhwc`, `plugin_namespace`, `aot=1`). Importing `channellast.conv/pool/norm/sample`
registers the plugins: `engine.py` does it, and so must any builder of such an ONNX.

INT8 in `conv.py`:
- A per-tensor Q/DQ in front of Slice/Concat lowerings is re-applied after them.
- When act scale x weight scale falls in the FP16 subnormal range, the weight scales get a 2^n shift (patchify MatMul and the INT8
  1x1 Conv form; TensorRT's own NCHW INT8 conv has the same ~25% error there).
- INT8 1x1 with `--no-flat`: Reshape to [N*H*W, C, 1, 1] -> Q/DQ -> standard Conv 1x1 (weight DQ axis 0) -> Reshape back, bias as a
  separate Add (faster than inside the Conv). Flat keeps DQ -> MatMul: TensorRT 11.5 opt 3 asserts in `fusePattern` whenever the
  Conv output reaches a 2D elementwise op (every variant tried fails; `test_model_qdq[flat]` guards it).
- FP16 1x1 and patchify / 2x2/2 stay MatMul / Slices + Concat + MatMul: the Conv form loses on whole models (Myelin fusion) and at
  batch 1. INT8 2x2/2 stays ~0.79x: Conv 1x1 after the Slices, space-to-depth Transpose, outer-axis Slices, Q before Slice all slower.
- `dwconv` reads INT8 when its input is a symmetric per-tensor Q/DQ (the scale is folded into the weights).
- `dwconv` writes INT8 when its only consumer is such a Q. That Q goes into `ctx.fused` and is not emitted.

## Rules

- One file per op group in `channellast/`. Write lowerings once for rank 3-5 (`core.perm(r)`, `core.ax(a, r)`). Write plugins as 3D
  kernels with unit leading dims for 1D / 2D.
- Prefer a standard-op lowering. Use a plugin only when no standard-op form exists or it is clearly slower.
- Every new lowering gets a test in `tests/test_ops.py` against onnxruntime FP32 (`tests/util.py: check/run`, NHWC I/O by default).
  onnxruntime with its graph optimizations is fine as the reference here, because the reference is the original graph, not a Q/DQ fusion.
- Always check outputs (cos) after building an engine: TensorRT has built wrong engines on some opt levels / tiling settings.
- Timing on this laptop GPU drifts with clocks: compare variants in the same run (`bench.py` does), and use trtexec per-kernel profiles
  for single layers.
- Outputs (exported ONNX, engines, profiles, scratch scripts) go to `cache/` (git-ignored).

## Lessons

- tensorrt.plugin `aot_impl` needs full type hints, including the return annotation.
- ShapeExpr arithmetic needs the ShapeExpr on the left: use `plugin.mul` / `plugin.cdiv`.
- NVRTC has no `INFINITY` and no `sizeof` in `#if`: pass types and vector types in as defines.
- A custom ONNX domain (`nhwc`) with `plugin_namespace` + `aot=1` attributes is picked up by the TensorRT ONNX parser.
- trtexec cannot build such an ONNX, because the plugins are registered from Python. The built engine runs anywhere without them.
- Layout choice is per component and weighted by tensor size. An all-conv net (ResNet, MobileNet) is left untouched, because TensorRT
  already runs it channels-last internally. The gain is only where NCHW ops meet last-axis ops.
- Tensor formats show in the engine inspector only with an execution context attached (`inspector.execution_context = ctx`). Without it,
  every format reads "not available due to dynamic shapes".
- TensorRT's vectorized formats (NHWC8, CHW32...) take dim 1 as the channel axis whatever the graph means: on an NHWC tensor that is H.
  2D tensors are always LINEAR. This is why opt level 5 put reformats around the LINEAR-only plugins, and why `--flat` fixes it.
- TensorRT does not fuse Q/DQ across a plugin boundary: each Q or DQ next to a plugin is its own kernel (~0.35 ms at ConvNeXt stage-1
  size). Fold them into the plugin instead.
- The dwconv kernel is near the bandwidth bound at ConvNeXt sizes since the half2 kernel (2026-12-05: 3.7 ms for the 18 layers at
  batch 64, a plain copy of the same tensors 3.1 ms); INT8 input or output does not make the kernel itself faster. A shared-memory
  input tile with halo was slower (5.0-7.9 ms) than register tiles; ncu needs root here (ERR_NVGPUCTRPERM).
- NVRTC needs `cuda_fp16.h` on an include path (`plugin.include()` looks in CHANNELLAST_CUDA_INCLUDE, $CUDA_HOME, /usr/local/cuda,
  then the pip nvidia/cu*/include).
- Every Max/AveragePool goes to the pool plugin and Instance/GroupNorm to `nhwc::group_norm` (2026-12-05): the standard-op forms
  (crop + Reshape + ReduceMean, Reduce/Sub/Mul/Div) made poor TensorRT kernels (AvgPool 0.52x, InstanceNorm 0.13x vs the op alone).
  Dense convs have no lowering: im2col (0.37-0.68x) and shift-and-accumulate (0.21-0.41x, TensorRT materializes every slice and
  partial sum) both lost to TensorRT's implicit-GEMM conv, so they stay NCHW. Per-op target (user): ours >= 0.8x the original op
  alone at batch 64 (`channellast bench-ops`).
