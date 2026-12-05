"""Shared plumbing of the NHWC plugins: CUDA source -> PTX with NVRTC (constants baked in as #defines) and the ONNX node that calls one.
Plugins are TensorRT AOT Python plugins: the PTX is stored inside the engine, so the engine runs on plain TensorRT (trtexec, C++)
with no .so and no Python. Python + this package are only needed while building."""
import os
from functools import cache

import tensorrt as trt

NS = "nhwc"  # plugin namespace and ONNX domain
HEADER = "#include <cuda_fp16.h>\n#define LD(p) ((float)(p))\n"


@cache
def arch():
    """compute_XY of the GPU that builds the engine (TensorRT engines are tied to it anyway); CHANNELLAST_ARCH=87 overrides."""
    if os.environ.get("CHANNELLAST_ARCH"):
        return f"compute_{os.environ['CHANNELLAST_ARCH']}"
    from cuda.core import Device
    return "compute_" + "".join(map(str, Device().compute_capability))


@cache
def include():
    """Folder with cuda_fp16.h for NVRTC: CHANNELLAST_CUDA_INCLUDE, $CUDA_HOME / $CUDA_PATH, /usr/local/cuda, or the pip CUDA runtime
    (nvidia-cuda-runtime: site-packages/nvidia/cu*/include)."""
    import glob, sys
    dirs = [os.environ.get("CHANNELLAST_CUDA_INCLUDE")] + [os.path.join(os.environ[k], "include") for k in ("CUDA_HOME", "CUDA_PATH")
                                                           if os.environ.get(k)] + ["/usr/local/cuda/include"]
    dirs += [d for p in sys.path for d in sorted(glob.glob(os.path.join(p, "nvidia", "cu*", "include")), reverse=True)]
    for d in filter(None, dirs):
        if os.path.exists(os.path.join(d, "cuda_fp16.h")):
            return d
    raise RuntimeError("cuda_fp16.h not found for NVRTC: install a CUDA toolkit or `pip install nvidia-cuda-runtime`, "
                       "or set CHANNELLAST_CUDA_INCLUDE")


@cache
def ptx(src, **defines):
    from cuda.core import Program, ProgramOptions
    head = "".join(f"#define {k} {v}\n" for k, v in defines.items())
    opts = ProgramOptions(arch=arch(), std="c++17", include_path=[include()])
    return Program(head + HEADER + src, "c++", opts).compile("ptx").code


VT = {1: "unsigned char", 2: "unsigned short", 4: "unsigned int", 8: "uint2", 16: "uint4"}  # vector type of n bytes
SIZE = {trt.int8: 1, trt.float16: 2, trt.float32: 4}


def ctype(dt):
    return {trt.float16: "__half", trt.float32: "float", trt.int8: "signed char"}[dt]


def const(e):
    """Value of a ShapeExpr that must be known at build time (channels, kernel sizes)."""
    return int(e) if not hasattr(e, "is_constant") else e.constant_value()


def node(ctx, op, inputs, outputs, **attrs):
    """ONNX node of plugin `op` (domain nhwc, AOT)."""
    ctx.uses_plugins = True
    return ctx.add(op, inputs, outputs=outputs, domain=NS, plugin_namespace=NS, aot=1, **attrs)


def mul(*xs):
    """Product of ints and ShapeExprs (ShapeExpr arithmetic needs the ShapeExpr on the left)."""
    c, e = 1, None
    for v in xs:
        if isinstance(v, int):
            c *= v
        else:
            e = v if e is None else e * v
    return c if e is None else (e * c if c != 1 else e)


def cdiv(a, b):
    import tensorrt.plugin as trtp
    return -(-a // b) if isinstance(a, int) else trtp.cdiv(a, b)
