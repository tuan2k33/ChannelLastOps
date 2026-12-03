# SPRINT (2026-12-03)

## Doing
- Renamed TensorRT-nhwcOps -> ChannelLastOps (package `channellast`). ModelTemplate's ConvNeXt backbone on HF is now the `--flat`
  rewrite, built through `channellast.engine.build`.
  Next command: `python bench.py <onnx> --flat ...` on more models (detection / seg necks: GridSample, RoiAlign, DepthToSpace users).

## Next
- dwconv kernel: shared-memory input tile, ncu profile (4.8 ms / 18 layers, bound ~3.4 ms; not bandwidth-bound yet).
- `--flat` as the default once more models are checked (equal or faster everywhere measured so far).
- Transpose of [N, C, 1, 1] tensors -> Reshape (free); stem input transpose cost model (3-channel input kept NCHW today).
- Jetson: `jetson/` scripts written, not run. Check whether the JetPack's TensorRT has `tensorrt.plugin.aot_impl`.
- Old venv `~/.dev/venvs/TensorRT-nhwcOps` is unused since the rename (the user can delete it).
- Public on GitHub (Apache-2.0, user 2026-12-03) through /push: the ModelTemplate HF card and README link it, pip install git+https.

## Stuck
