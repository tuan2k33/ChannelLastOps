# Jetson (not tested yet)

Parked here until there is a Jetson to try it on. Nothing in this folder has been run.

TensorRT engines are tied to the GPU and the TensorRT version, and TensorRT does not build Jetson engines on an x86 PC. So the split is:

| Where | Step | Needs |
|---|---|---|
| PC | `jetson/prepare.sh model.onnx` rewrites the ONNX (pure ONNX, no GPU-specific content) and packs it with `channellast/` and `build.py` into `cache/jetson/<name>.tar.gz` | this repo's env |
| Jetson | `python build.py <name>.nhwc.onnx --shapes ...` builds the engine; the plugins' PTX is compiled there by NVRTC for the Jetson's own arch (sm_87 on Orin) and stored in the engine | `tensorrt` (Python, with `tensorrt.plugin.aot_impl`), `cuda-core` (NVRTC), `onnx`, `numpy`; no torch |
| Jetson | `trtexec --loadEngine=...` or DeepStream `nvinfer` | plain TensorRT, no plugin `.so` |

To check:
- TensorRT version on the JetPack in use: AOT Python plugins (`tensorrt.plugin.aot_impl`) only exist in recent TensorRT 10.x releases.
  The TensorRT that ships with older JetPacks may not have them. If it doesn't, the fallback is a C++ plugin `.so` built from the same
  CUDA sources.
- `CHANNELLAST_ARCH=87` forces the PTX arch, but it is only needed if NVRTC on the device reports something else.
- Use `build.py --check` to compare the outputs against the original ONNX's engine. trtexec has to be on PATH; on JetPack it is in
  `/usr/src/tensorrt/bin`.
