# SPRINT (2026-12-03)

## Doing
- First version done: rewrite + plugins (dwconv, pool2d, grid_sample, roi_align), 53 tests vs onnxruntime, bench on ConvNeXt-T.
  Next command: `python bench.py <onnx> ...` on more models.

## Next
- Opt level 5 regression (INT8 ConvNeXt 55.4 vs 39.5 ms at o3): non-LINEAR formats between Myelin regions -> Reformat before each
  plugin. Try advertising the formats TensorRT picks (autotune with HWC8 / CHW32?) or find which format it is (engine inspector).
- dwconv kernel: vectorize (half2 / 8-byte loads), shared-memory input tile; ncu profile first. It now takes the depthwise time TensorRT took.
- Q/DQ: let dwconv read int8 / write int8 (fuse the Q after it), the ModelTemplate dwln idea without the LayerNorm.
- Myelin INT8 GEMM FP16-subnormal scale product (act x weight scale < 6e-5) on lowered MatMuls: port `unsubnormal` from ModelTemplate if a model hits it.
- Transpose of [N, C, 1, 1] tensors -> Reshape (free); stem input transpose cost model (3-channel input kept NCHW today).
- Try on Jetson (build there), and on detection/seg necks (GridSample / RoiAlign / DepthToSpace users).
- License for the repo (not chosen yet), GitHub only through /push.

## Stuck
