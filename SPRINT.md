# SPRINT (2026-12-05)

## Doing
- Package and rename (user, 2026-12-05): pure-Python pip package `channellast` with the `channellast` command (convert / build /
  bench / bench-ops), repo renamed ChannelLastOps -> channellast, PyPI upload by the user (twine, their token). ModelTemplate links
  and install line follow the rename.
- `cross/` (was `jetson/`): C++ plugin library of the same plugins, cross-compile for Jetson, parked (x86 checked, aarch64 untested;
  not in the pip package).

## Done 2026-12-05
- INT8 1x1 Conv form under `--no-flat` (0.86x -> 1.11x), flat blocked by a TensorRT build bug; 122 tests.
- Per-op fixes: `nhwc::group_norm` plugin (InstanceNorm 0.13x -> 1.00x, GroupNorm 0.44x -> 1.01x), all pools on the plugin
  (AvgPool 2x2 0.52x -> 1.01x), GridSample 0.62x -> 1.58x; im2col removed; 109 tests; cross/ mirrors the new plugins.
- dwconv half2 kernel (18 ConvNeXt-T layers 4.7 -> 3.7 ms at batch 64; copy bound 3.1 ms), flat by default (`--no-flat`), README
  table re-measured on driver 621.47, per-op table (`channellast bench-ops`), 99 tests pass.

## Next
- Per-op (user target >= 0.8x vs the original op alone at batch 64): all rows pass except INT8 Conv 2x2/2 (0.79-0.92x across runs,
  TensorRT's own time varies 0.76-1.00 ms). INT8 1x1: flat 0.94x (MatMul, ~4x TensorRT's error), `--no-flat` Conv form 1.11x. Batch 1: norm plugin and GridSample 0.27-0.33x (one block
  per image; a cross-block split of the spatial reduction would fix it, also for GroupNorm with few large groups).
- flat with dynamic H/W (Reshape from Shape at run time, H/W into the plugin at run time instead of fh/fw attributes): for detectors
  that run at the native image size.
- ONNX schema for the `nhwc` ops (onnx.defs.register_schema) so checker / shape inference / netron understand the rewritten graph:
  only if a tool needs it.
- Jetson: try `channellast build` on a Jetson with Python first; `cross/` only if its TensorRT lacks `tensorrt.plugin.aot_impl`.
- Old venv `~/.dev/venvs/TensorRT-nhwcOps` is unused since the first rename (the user can delete it).

## Stuck
