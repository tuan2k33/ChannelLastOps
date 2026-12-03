"""Jetson side (no torch needed): build the engine of a rewritten ONNX here, the plugins' PTX compiled for this GPU.
    python build.py model.nhwc.onnx --shapes image:1x224x224x3,8x224x224x3,8x224x224x3 [--opt-level 3] [--check]
--check also builds the original model.onnx and compares the outputs of the two engines on the same random input (trtexec)."""
import argparse, subprocess, sys
from pathlib import Path

import numpy as np, tensorrt as trt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from channellast import conv, pool, sample  # noqa: F401,E402  (registers the plugins)

LOG = trt.Logger(trt.Logger.WARNING)


def build(onnx_path, engine_path, shapes, opt_level):
    builder = trt.Builder(LOG)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(net, LOG)
    assert parser.parse(Path(onnx_path).read_bytes()), "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
    cfg = builder.create_builder_config()
    cfg.builder_optimization_level = opt_level
    if shapes:
        prof = builder.create_optimization_profile()
        for name, (lo, opt, hi) in shapes.items():
            prof.set_shape(name, lo, opt, hi)
        cfg.add_optimization_profile(prof)
    plan = builder.build_serialized_network(net, cfg)
    assert plan is not None, "build failed"
    Path(engine_path).write_bytes(bytes(plan))
    print(engine_path)


def trtexec(engine, shapes, inputs, out_json):
    opt = ",".join(f"{k}:{'x'.join(map(str, v[1]))}" for k, v in shapes.items())
    cmd = ["trtexec", f"--loadEngine={engine}", f"--shapes={opt}", f"--loadInputs={inputs}", f"--exportOutput={out_json}", "--warmUp=500",
           "--iterations=100"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(engine, next((l for l in r.stdout.splitlines() if "GPU Compute Time" in l), r.stdout[-500:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx")
    ap.add_argument("--shapes", default="", help="input:min,opt,max (dims x-separated); several inputs with ';'")
    ap.add_argument("--opt-level", type=int, default=3)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    shapes = {}
    for item in filter(None, a.shapes.split(";")):
        name, dims = item.split(":")
        shapes[name] = tuple(tuple(int(v) for v in d.split("x")) for d in dims.split(","))
    nhwc = Path(a.onnx)
    build(nhwc, nhwc.with_suffix(".engine"), shapes, a.opt_level)
    if not a.check:
        return
    orig = nhwc.with_name(nhwc.name.replace(".nhwc.onnx", ".onnx"))
    build(orig, orig.with_suffix(".engine"), shapes, a.opt_level)
    import json, onnx
    g = onnx.load(orig, load_external_data=False).graph
    types = {i.name: onnx.helper.tensor_dtype_to_np_dtype(i.type.tensor_type.elem_type) for i in g.input}
    rng, files = np.random.default_rng(0), []
    for k, v in shapes.items():
        x = rng.integers(0, 256, v[1]) if np.issubdtype(types[k], np.integer) else rng.standard_normal(v[1])
        f = nhwc.parent / f"in_{k}.bin"
        x.astype(types[k]).tofile(f)
        files.append(f"{k}:{f}")
    outs = []
    for e in (orig.with_suffix(".engine"), nhwc.with_suffix(".engine")):
        j = e.with_suffix(".out.json")
        trtexec(e, shapes, ",".join(files), j)
        outs.append(np.array(json.load(open(j))[0]["values"], np.float64))
    o, n = outs
    print(f"cos(original, nhwc) {o @ n / np.linalg.norm(o) / np.linalg.norm(n):.5f}")


if __name__ == "__main__":
    main()
