# SPRINT (2026-12-03)

## Doing
- Paused 2026-12-03 23:30 (/wrap). Public on GitHub. `--flat` fixed (MatMul with an initializer weight was left out): DINOv3 FP16 o3
  73.4 -> 42.6 ms at batch 64. Opt level 5 FP16 rows of the README table not re-measured after the fix.
  Next command: `python bench.py cache/dinov3-convnext-tiny-fp16.onnx --input image --shape 224x224x3 --dtype uint8 --opt-level 5 --flat`
  (and the INT8 rows again, they were measured before the fix).
- ModelTemplate side (not done): `export.py convnext` -> check engine vs check.npz -> `export.py push convnext`.

## Next
- dwconv kernel: shared-memory input tile, ncu profile (4.8 ms / 18 layers, bound ~3.4 ms; not bandwidth-bound yet).
- `--flat` as the default once more models are checked (equal or faster everywhere measured so far).
- Transpose of [N, C, 1, 1] tensors -> Reshape (free); stem input transpose cost model (3-channel input kept NCHW today).
- Jetson: `jetson/` scripts written, not run. Check whether the JetPack's TensorRT has `tensorrt.plugin.aot_impl`.
- Old venv `~/.dev/venvs/TensorRT-nhwcOps` is unused since the rename (the user can delete it).
- Public on GitHub (Apache-2.0, user 2026-12-03) through /push: the ModelTemplate HF card and README link it, pip install git+https.

## Stuck
