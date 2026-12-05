"""ONNX -> NHWC-rewritten ONNX, and optionally the TensorRT engine (built here, on the GPU that will run it).
    python convert.py model.onnx model.nhwc.onnx [--io keep|nhwc] [--conv keep|im2col] [--skip MaxPool,...] [--no-flat]
    python convert.py model.onnx model.nhwc.onnx --engine model.engine --shapes x:1x3x224x224,8x3x224x224,64x3x224x224 [--opt-level 3]
The engine needs this package only while building (the plugins' PTX is stored inside it): trtexec --loadEngine runs it as is.
On a Jetson, run convert.py there (engines are tied to the GPU and the TensorRT version)."""
import argparse

import onnx

from channellast import rewrite


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--io", default="keep", choices=["keep", "nhwc"], help="nhwc: rank-4 graph inputs/outputs become channels-last too")
    ap.add_argument("--conv", default="keep", choices=["keep", "im2col"], help="im2col: dense overlapping convs as Slices + MatMul")
    ap.add_argument("--skip", default="", help="op types never lowered, comma separated")
    ap.add_argument("--no-flat", dest="flat", action="store_false",
                    help="keep the channels-last region 4D (default: [N*H*W, C] where H, W are fixed; dynamic H, W stay 4D anyway)")
    ap.add_argument("--engine")
    ap.add_argument("--shapes", help="input:min,opt,max  (each NxCxHxW-style, x-separated); several inputs with ';'")
    ap.add_argument("--opt-level", type=int, default=3)
    a = ap.parse_args()
    m, st = rewrite(onnx.load(a.src), io=a.io, conv=a.conv, skip=tuple(s for s in a.skip.split(",") if s), flat=a.flat)
    onnx.save(m, a.dst)
    print(a.dst, st)
    if a.engine:
        from channellast.engine import build
        shapes = {}
        for item in filter(None, (a.shapes or "").split(";")):
            name, dims = item.split(":")
            shapes[name] = tuple(tuple(int(v) for v in d.split("x")) for d in dims.split(","))
        build(m, a.engine, shapes or None, a.opt_level)
        print(f"{a.engine}: built in {build.seconds:.0f} s")


if __name__ == "__main__":
    main()
