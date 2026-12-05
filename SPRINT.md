# SPRINT (2026-12-05)

## Doing
- Package and rename (user, 2026-12-05): pure-Python pip package `channellast` with the `channellast` command (convert / build /
  bench / bench-ops), repo renamed ChannelLastOps -> channellast, PyPI upload by the user (twine, their token). ModelTemplate links
  and install line follow the rename.
- `cross/` (was `jetson/`): C++ plugin library of the same plugins, cross-compile for Jetson, parked (x86 checked, aarch64 untested;
  not in the pip package).

## Done 2026-12-05
- dwconv half2 kernel (18 ConvNeXt-T layers 4.7 -> 3.7 ms at batch 64; copy bound 3.1 ms), flat by default (`--no-flat`), README
  table re-measured on driver 621.47, per-op table (`channellast bench-ops`), 99 tests pass.

## Next
- Per-op regressions found by bench-ops (only matter if a model hits them): InstanceNorm and GridSample slower than TensorRT's own op
  even with its transposes (2.6x, 2.7x); AveragePool k == s and GroupNorm slower than the op alone; INT8 1x1 / patchify MatMuls slower
  with 3-4.5x the error of TensorRT's INT8 convs; dwconv at batch 1 slower than the NCHW conv alone (grid too small).
- flat with dynamic H/W (Reshape from Shape at run time, H/W into the plugin at run time instead of fh/fw attributes): for detectors
  that run at the native image size.
- ONNX schema for the `nhwc` ops (onnx.defs.register_schema) so checker / shape inference / netron understand the rewritten graph:
  only if a tool needs it.
- Jetson: try `channellast build` on a Jetson with Python first; `cross/` only if its TensorRT lacks `tensorrt.plugin.aot_impl`.
- Old venv `~/.dev/venvs/TensorRT-nhwcOps` is unused since the first rename (the user can delete it).

## Stuck
