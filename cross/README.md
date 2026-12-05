# C++ plugin library, cross-compiled for Jetson (aarch64 part not tested yet)

Parked until there is a Jetson to try it on. The x86_64 build is tested on the PC (below); the aarch64 build and the Jetson run are not.

The main flow builds engines from Python: the plugins are TensorRT AOT Python plugins (`tensorrt.plugin.aot_impl`), which need a
recent TensorRT and Python on the machine that builds the engine. The TensorRT of a JetPack may not have them, and a Jetson often has
no Python env. This folder builds the same five plugins as a C++ library, so on the Jetson only TensorRT is needed:

```bash
trtexec --onnx=model.nhwc.onnx --dynamicPlugins=./libchannellast_plugins.so --saveEngine=model.engine
```

Engines still have to be built on the Jetson: an engine is tied to the GPU and the TensorRT version, and TensorRT does not build Jetson
engines on an x86 PC. What the PC does is rewrite the ONNX (pure ONNX, nothing GPU-specific) and cross-compile the library.

## How it works

- `plugins.cpp`: `nhwc::dwconv`, `nhwc::pool`, `nhwc::group_norm`, `nhwc::grid_sample`, `nhwc::roi_align` as `IPluginV3` plugins with the names,
  namespace (`nhwc`), version (`1`) and attributes of the ONNX nodes the rewrite emits, the same output shapes (dwconv's flat
  [N*spatial, C] form via `fd/fh/fw` and group_norm's via `s/flat` included), types (dwconv FP16 / FP32 / INT8 in and out via `ot`,
  `qo`), LINEAR format and the same kernels and tactics (dwconv: the half2 kernel and its tiles for FP16 input with even C, the
  generic kernel otherwise; pool / grid_sample: channels per thread; group_norm: channels per block, per thread and threads per
  block), timed by TensorRT per layer.
- The kernels are the CUDA sources of `channellast/*.py`, compiled the same way as there: the layer's constants (channels, kernel,
  stride, pads, tile, types, quantization scale) go in as `#define`s and NVRTC compiles the source to PTX for the GPU building the
  engine (`CHANNELLAST_ARCH=87` forces an arch). The PTX is serialized into the engine, so running it needs no NVRTC.
  Precompiling with nvcc was not an option: every layer is its own instance (C, kernel, scale baked in), so the set is only known
  per model.
- `gen.py` (run by `make`) writes `kernels.h` from the Python modules: the CUDA sources, the NVRTC header, the tactic tables of
  every plugin and the vector / weight-load type tables flow through unchanged, so kernel changes need only a rebuild. What `plugins.cpp` re-implements (the `#define`
  sets, shapes, tile config, grid, kernel arguments, node attributes) is fingerprinted: if that Python code or a kernel signature
  changes, `gen.py` stops with the list of what changed, until `plugins.cpp` is updated and the fingerprints refreshed
  (`python cross/gen.py --fingerprints`).
- Two libraries from the same source: `libchannellast_plugins.so` for `IPluginRegistry::loadLibrary` (trtexec `--dynamicPlugins`,
  or an application calling it), and `libchannellast_plugins_static.so`, which registers its plugins when it is `dlopen`ed
  (DeepStream nvinfer `custom-lib-path`, trtexec `--staticPlugins`). `loadLibrary` refuses a library whose plugins are already
  registered, so one library cannot do both.
- Unlike the Python AOT engines, these engines need the library at run time as well (trtexec `--dynamicPlugins` / nvinfer
  `custom-lib-path`), or trtexec `--setPluginsToSerialize=./libchannellast_plugins.so` at build time to store it in the engine.

## Steps

PC:

```bash
make -C cross                                   # x86_64 library -> cache/cross/x86_64/ (also writes cache/cross/gen/kernels.h)
python cross/check.py                           # x86_64 check (below)
make -C cross kernels ARCH=87                   # nvcc compiles one instance of every kernel for sm_87: a compile check only
make -C cross cross SYSROOT=/opt/jetson-sysroot # aarch64 library -> cache/cross/aarch64/
cross/pack.sh model.onnx                        # rewritten ONNX + original + aarch64 libraries -> cache/cross/pack/model.tar.gz
```

Jetson:

```bash
tar xzf model.tar.gz && cd model
trtexec --onnx=model.nhwc.onnx --dynamicPlugins=./libchannellast_plugins.so --saveEngine=model.nhwc.engine [--shapes=x:8x3x224x224]
trtexec --onnx=model.onnx --saveEngine=model.engine                    # original, to compare
trtexec --loadEngine=model.nhwc.engine --dynamicPlugins=./libchannellast_plugins.so --loadInputs=x:x.bin --exportOutput=nhwc.json
```

Then compare `nhwc.json` with the original engine's output on the same input (cos). On TensorRT 10.x add `--stronglyTyped` (TensorRT
11 has it on by default): the rewritten graph carries its own FP16 / INT8 types. DeepStream: `custom-lib-path=libchannellast_plugins_static.so`
in the nvinfer config.

## Requirements

On the PC, to cross-compile (none of it is installed here):
- `g++-aarch64-linux-gnu` (or any aarch64 g++ with a C++17 libstdc++ not newer than the Jetson's; `CROSS=` sets the prefix).
- A sysroot copied from the Jetson (`SYSROOT=`), with `/usr/include/aarch64-linux-gnu` (TensorRT headers, `NvInfer*.h`),
  `/usr/lib/aarch64-linux-gnu` (`libnvinfer.so` and what it links, glibc), and `/usr/local/cuda` (`cuda.h`, `nvrtc.h`,
  `libnvrtc.so`, `libcuda.so` stub). Copy e.g. with `rsync -a jetson:/usr/include jetson:/usr/lib jetson:/lib jetson:/usr/local/cuda* sysroot/`
  (keep the symlinks). Instead of the sysroot's CUDA, `cuda-cross-aarch64-<ver>` (same CUDA version as the JetPack) can be used:
  `JCUDA=/usr/local/cuda/targets/aarch64-linux`.
- No nvcc is needed for the library itself (the kernels are compiled by NVRTC on the device); `make kernels` uses the PC's nvcc.

On the Jetson:
- TensorRT 10 or newer (`IPluginV3`): JetPack 6.x (TensorRT 10.3) or 7. JetPack 5 (TensorRT 8.5) is not covered; it would need an
  `IPluginV2DynamicExt` version of `plugins.cpp`.
- At engine build: `libnvrtc` and the CUDA headers with `cuda_fp16.h`, both part of the JetPack CUDA install. Searched as in
  `plugin.include`: `CHANNELLAST_CUDA_INCLUDE`, `$CUDA_HOME/include`, `$CUDA_PATH/include`, `/usr/local/cuda/include`. At run time: `libnvrtc` (linked) and the driver; no compile.
- `trtexec` is in `/usr/src/tensorrt/bin` on JetPack.

## Tested on the PC (RTX 3050 Ti, TensorRT 11.5, CUDA 13.5)

`python cross/check.py`: small graphs for every plugin (dwconv 2D k7 / stride 2 / dilated asymmetric pads / odd channels / 1D / 3D,
INT8 in, INT8 in+out, float in + INT8 out, flat and 4D; pool avg ceil+count_include_pad / max 3D / avg 1D / max 2x2; group_norm as
InstanceNorm 4D and flat, GroupNorm flat / opset 18 / C=15 G=5 / G=1 3D / 1D longer than the register cache; grid_sample; roi_align
avg / max), each FP32 and FP16, plus ConvNeXt-atto FP32 and ConvNeXt-T FP16 (`cache/convnext_tiny-fp16.onnx`, batch 2 at 224), flat
and 4D. trtexec builds and runs the engine with only the library (no Python plugins in that process); the run gets a bad
`CHANNELLAST_ARCH`, so NVRTC cannot compile and what runs is the PTX serialized in the engine. The output is compared with onnxruntime
on the original graph and with trtexec on the engine of the Python plugins (same rewritten ONNX).

Result (2026-12-05, after the group_norm plugin and the vectorized pool / grid_sample: every op case at cos 1.0000000 against the
Python-plugin engine, 0 difference except group_norm, where TensorRT may time a different tactic in each build and the reduction order
changes: at most 1 FP16 ulp, 4.9e-4; worst cos overall 0.9999995, ConvNeXt-T FP16 flat). Earlier result (`channellast/` at ae7fe5f,
half2 dwconv): cos against the Python-plugin engine >= 0.9999949 everywhere, and
1.0000000 with 0 difference on every op case, FP32 and FP16 (the FP16 engines run the half2 kernel: `fma.rn.f16x2` in their PTX; odd
C falls back to the generic one). ConvNeXt-atto FP32 cos 1.000000 against onnxruntime (4D and flat), ConvNeXt-T FP16 0.999995 (4D
and flat; 0.9999949 / 0.9999995 against the Python-plugin engine, TensorRT's choices around the plugins differ between builds). INT8
out cases are at cos 0.9997-0.99999 against onnxruntime FP32, as with the Python plugins (one INT8 step). An engine built with
`--staticPlugins=libchannellast_plugins_static.so` gave the same output on the earlier kernel and builds ConvNeXt-T FP16 flat on this one. On TensorRT 11.5 the static
library also loads with `--dynamicPlugins`; that is not relied on.

Not tested: the aarch64 build (no toolchain or sysroot here), the Jetson run, TensorRT 10.x, DeepStream. `make kernels ARCH=87`
compiles every kernel (generic, half2, INT8 out) for Orin with the PC's nvcc, which says nothing about JetPack's NVRTC.
