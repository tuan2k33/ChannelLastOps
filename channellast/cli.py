"""channellast command line.
    channellast convert model.onnx model.cl.onnx [--no-flat] [--io keep|nhwc] [--conv keep|im2col] [--skip MaxPool,...]
    channellast build model.onnx model.engine [--shapes x:1x3x224x224,8x3x224x224,64x3x224x224] [--opt-level 3] [--check]
    channellast bench timm:convnext_tiny [--both]           # original vs rewritten engine: ms, profile, cos (needs torch, timm)
    channellast bench-ops [--only dwconv]                  # per-op table: each lowering vs the original op on TensorRT
build rewrites (unless the ONNX is already rewritten) and builds the engine here, on the GPU that will run it. The plugins' PTX is stored
in the engine, so `trtexec --loadEngine=model.engine`, DeepStream (model-engine-file) or any TensorRT runtime runs it without this package."""
import argparse, sys

import onnx


def rewrite_args(ap):
    ap.add_argument("--io", default="keep", choices=["keep", "nhwc"], help="nhwc: rank-4 graph inputs/outputs become channels-last too")
    ap.add_argument("--conv", default="keep", choices=["keep", "im2col"], help="im2col: dense overlapping convs as Slices + MatMul")
    ap.add_argument("--skip", default="", help="op types never lowered, comma separated")
    ap.add_argument("--no-flat", dest="flat", action="store_false",
                    help="keep the channels-last region 4D (default: [N*H*W, C] where H, W are fixed; dynamic H, W stay 4D anyway)")


def do_rewrite(m, a):
    from . import rewrite
    if any(o.domain == "nhwc" for o in m.opset_import):
        print("already rewritten, kept as is")
        return m
    m, st = rewrite(m, io=a.io, conv=a.conv, skip=tuple(s for s in a.skip.split(",") if s), flat=a.flat)
    print(st)
    return m


def parse_shapes(text):
    """'x:1x3x224x224,8x3x224x224,64x3x224x224;y:...' -> {name: (min, opt, max)}."""
    shapes = {}
    for item in filter(None, (text or "").split(";")):
        name, dims = item.rsplit(":", 1)
        v = [tuple(int(d) for d in s.split("x")) for s in dims.split(",")]
        shapes[name] = tuple(v) if len(v) == 3 else (v[0],) * 3
    return shapes or None


def convert(argv):
    ap = argparse.ArgumentParser(prog="channellast convert", description="ONNX -> channels-last ONNX (needs this package to build)")
    ap.add_argument("src")
    ap.add_argument("dst")
    rewrite_args(ap)
    a = ap.parse_args(argv)
    onnx.save(do_rewrite(onnx.load(a.src), a), a.dst)
    print(a.dst)


def check(orig, plan, shapes):
    """cos between the original model's engine and the rewritten one, on one random input at the opt shapes."""
    import numpy as np
    from .engine import Engine, build
    e2, e1 = Engine(plan), Engine(build(orig, None, shapes))
    xs = []
    for i in orig.graph.input:
        dt = onnx.helper.tensor_dtype_to_np_dtype(i.type.tensor_type.elem_type)
        shp = shapes[i.name][1] if shapes and i.name in shapes else tuple(d.dim_value for d in i.type.tensor_type.shape.dim)
        rng = np.random.default_rng(0)
        xs.append(rng.integers(0, 256, shp).astype(dt) if np.issubdtype(dt, np.integer) else rng.standard_normal(shp).astype(dt))
    for n, o, r in zip(e1.outputs, e1(*xs), e2(*xs)):
        o, r = o.astype(np.float64).ravel(), r.astype(np.float64).ravel()
        print(f"check {n}: cos {o @ r / (np.linalg.norm(o) * np.linalg.norm(r) + 1e-30):.6f}")


def build_cmd(argv):
    ap = argparse.ArgumentParser(prog="channellast build", description="ONNX -> rewritten ONNX -> TensorRT engine, on this GPU")
    ap.add_argument("src")
    ap.add_argument("engine")
    ap.add_argument("--shapes", help="input:min,opt,max (dims x-separated, or one shape for all three); several inputs with ';'")
    ap.add_argument("--opt-level", type=int, default=3)
    ap.add_argument("--save-onnx", help="also write the rewritten ONNX here")
    ap.add_argument("--check", action="store_true", help="also build the original ONNX and print the output cos (needs torch)")
    rewrite_args(ap)
    a = ap.parse_args(argv)
    from .engine import build
    src = onnx.load(a.src)
    m = do_rewrite(src, a)
    if a.save_onnx:
        onnx.save(m, a.save_onnx)
    shapes = parse_shapes(a.shapes)
    plan = build(m, a.engine, shapes, a.opt_level)
    print(f"{a.engine}: built in {build.seconds:.0f} s")
    if a.check:
        assert a.io == "keep", "--check compares outputs with the same I/O layout: use it without --io nhwc"
        check(src, plan, shapes)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    cmds = {"convert": convert, "build": build_cmd}
    if argv[:1] == ["bench"]:
        from .bench import main as run
    elif argv[:1] == ["bench-ops"]:
        from .bench_ops import main as run
    elif argv[:1] and argv[0] in cmds:
        run = cmds[argv[0]]
    else:
        print(__doc__)
        return 0 if argv[:1] in ([], ["-h"], ["--help"]) else 2
    return run(argv[1:])


if __name__ == "__main__":
    sys.exit(main())
