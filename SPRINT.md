# SPRINT (2026-12-03)

## Doing
- First version done: rewrite + plugins (dwconv, pool2d, grid_sample, roi_align), 53 tests vs onnxruntime, bench on ConvNeXt-T.
  Next command: `python bench.py <onnx> ...` on more models.

## Next
- Opt level 5: Myelin picks NHWC8 (H as channel) for its 4D tensors; `--flat` removes the reformats around plugins but Myelin converts
  inside its kernels (47.2 vs 44.4 ms original). Idea left: flatten the whole NHWC region to [N*H*W, C] (LN, MatMul, Add, GELU are
  happy in 2D; only plugins / patchify need H, W), so no 4D tensor is left for Myelin to vectorize.
- dwconv kernel: vectorize (half2 / 8-byte loads), shared-memory input tile; ncu profile first. It now takes the depthwise time TensorRT took.
- Q/DQ: let dwconv read int8 / write int8 (fuse the Q after it), the ModelTemplate dwln idea without the LayerNorm.
- Myelin INT8 GEMM FP16-subnormal scale product (act x weight scale < 6e-5) on lowered MatMuls: port `unsubnormal` from ModelTemplate if a model hits it.
- Transpose of [N, C, 1, 1] tensors -> Reshape (free); stem input transpose cost model (3-channel input kept NCHW today).
- Try on Jetson (build there), and on detection/seg necks (GridSample / RoiAlign / DepthToSpace users).
- License for the repo (not chosen yet), GitHub only through /push.

## Stuck
