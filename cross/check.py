"""PC check of the C++ plugin library (x86_64 build): every plugin and whole ConvNeXts, built and run by trtexec with only the .so
(no Python plugins in that process), against onnxruntime on the original graph and against the Python-plugin engine.
    make -C cross && python cross/check.py [--lib cache/cross/x86_64/libchannellast_plugins.so] [-k dwconv]
Outputs in cache/cross/check/. Short correctness runs only (one inference per engine)."""
import argparse, json, os, subprocess, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "cache/cross/check"


import onnx, onnxruntime as ort  # noqa: E402
from onnx import helper as h  # noqa: E402

sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from channellast import rewrite  # noqa: E402
from channellast.core import RANKS, perm, pinv  # noqa: E402
from channellast.engine import build  # noqa: E402
from test_ops import C, H, N, SHAPES, W, _qdw, conv_model, nd_conv  # noqa: E402
from util import half, model, randn  # noqa: E402


def pool_model(op, nd, k, s, p, ceil=0, cip=0):
    a = dict(kernel_shape=[k] * nd, strides=[s] * nd, pads=[p] * 2 * nd, ceil_mode=ceil) | ({"count_include_pad": cip} if op == "AveragePool" else {})
    shape = [N, C, H, W] if nd == 2 else SHAPES[nd]
    return model([h.make_node(op, ["x"], ["y"], **a)], {"x": shape}, ["y"]), {"x": randn(*shape)}


def gn_model(c, g, opset=21, shape=None):
    """GroupNormalization (InstanceNormalization when g == 0)."""
    shape = shape or [N, c, H, W]
    if g:
        m = model([h.make_node("GroupNormalization", ["x", "g", "b"], ["y"], num_groups=g)], {"x": shape}, ["y"], {"g": randn(c), "b": randn(c)},
                  opset=21)
        if opset == 18:  # per-group scale / bias (onnx.checker refuses the deprecated GroupNormalization-18)
            m.opset_import[0].version = 18
            for i, t in enumerate(m.graph.initializer):
                m.graph.initializer[i].CopyFrom(onnx.numpy_helper.from_array(randn(g), t.name))
    else:
        m = model([h.make_node("InstanceNormalization", ["x", "g", "b"], ["y"])], {"x": shape}, ["y"], {"g": randn(c), "b": randn(c)})
    return m, {"x": randn(*shape) * 3 + 5}


def gs_model(mode, pad, align):
    m = model([h.make_node("GridSample", ["x", "g"], ["y"], mode=mode, padding_mode=pad, align_corners=align)],
              {"x": [N, C, H, W], "g": [N, 7, 9, 2]}, ["y"])
    g = np.random.default_rng(1).uniform(-1.3, 1.3, (N, 7, 9, 2)).astype(np.float16).astype(np.float32)
    return m, {"x": randn(N, C, H, W), "g": g}


def ra_model(mode, ctm, sr):
    rois = np.array([[0, 0, 9, 7], [2.5, 1.2, 10.4, 12.9], [-2, -1, 3, 4], [5, 5, 5.5, 6]], np.float32)
    m = model([h.make_node("RoiAlign", ["x", "r", "i"], ["y"], mode=mode, coordinate_transformation_mode=ctm, sampling_ratio=sr, output_height=3,
                           output_width=4, spatial_scale=0.9)], {"x": [N, C, H, W], "r": [4, 4]}, ["y"], {"i": np.array([0, 1, 1, 0], np.int64)})
    return m, {"x": randn(N, C, H, W), "r": rois}


def dw_q_out():
    """FP16/FP32 in, INT8 out: the Q after the depthwise conv is folded into the plugin's store (the half2 kernel in FP16)."""
    nodes = [h.make_node("Conv", ["x", "w", "b"], ["c"], kernel_shape=[7, 7], pads=[3] * 4, group=C),
             h.make_node("QuantizeLinear", ["c", "s2", "z"], ["q2"]), h.make_node("DequantizeLinear", ["q2", "s2", "z"], ["y"])]
    m = model(nodes, {"x": [N, C, H, W]}, ["y"], {"s2": np.array(4 / 127, np.float32), "z": np.array(0, np.int8),
                                                  "w": randn(C, 1, 7, 7, scale=0.1), "b": randn(C, scale=0.1)})
    return m, {"x": randn(N, C, H, W)}


def convnext(name, hw):
    """timm ConvNeXt exported by tests/test_models.py (FP32, atto) or bench.py (FP16, tiny): tests/util.half does not convert
    Constant nodes, so the FP16 run uses an FP16 export."""
    x = np.random.default_rng(2).standard_normal((2, 3, hw, hw)).astype(np.float32)
    return onnx.load(ROOT / f"cache/{name}.onnx"), {"x": x}


# name -> (model, feeds), flat; every case runs in FP32 and FP16
CASES = {
    "dwconv_k7": (lambda: (conv_model(7, 1, (3,) * 4, 1, group=C), {"x": randn(N, C, H, W)}), False),
    "dwconv_k7_flat": (lambda: (conv_model(7, 1, (3,) * 4, 1, group=C), {"x": randn(N, C, H, W)}), True),
    "dwconv_s2": (lambda: (conv_model(3, 2, (1,) * 4, 1, group=C), {"x": randn(N, C, H, W)}), False),
    "dwconv_dil_asym_flat": (lambda: (conv_model(5, 1, (1, 2, 3, 0), 1, group=C), {"x": randn(N, C, H, W)}), True),
    "dwconv_c15": (lambda: (conv_model(7, 1, (3,) * 4, 1, group=15, cin=15, cout=15), {"x": randn(N, 15, H, W)}), False),
    "dwconv_1d": (lambda: (nd_conv(1, 5, 1, 2, 1, C), {"x": randn(*SHAPES[1])}), False),
    "dwconv_3d": (lambda: (nd_conv(3, 3, 2, 2, 2, C), {"x": randn(*SHAPES[3])}), False),
    "dwconv_int8_in": (lambda: (_qdw(False), {"x": randn(N, C, H, W)}), False),
    "dwconv_int8_in_out": (lambda: (_qdw(True), {"x": randn(N, C, H, W)}), False),
    "dwconv_int8_in_out_flat": (lambda: (_qdw(True), {"x": randn(N, C, H, W)}), True),
    "dwconv_int8_out_flat": (dw_q_out, True),
    "dwconv_int8_1d": (lambda: (_qdw(True, nd=1), {"x": randn(*SHAPES[1])}), False),
    "pool_avg_ceil_cip": (lambda: pool_model("AveragePool", 2, 3, 2, 1, ceil=1, cip=1), False),
    "pool_max_3d": (lambda: pool_model("MaxPool", 3, 3, 1, 1), False),
    "pool_avg_1d": (lambda: pool_model("AveragePool", 1, 3, 2, 1), False),
    "pool_max_2x2": (lambda: pool_model("MaxPool", 2, 2, 2, 0), False),
    "instance_norm": (lambda: gn_model(C, 0), False),
    "instance_norm_flat": (lambda: gn_model(C, 0), True),
    "group_norm_flat": (lambda: gn_model(C, 4), True),
    "group_norm_opset18": (lambda: gn_model(C, 4, 18), False),
    "group_norm_c15_g5": (lambda: gn_model(15, 5), False),
    "group_norm_g1_3d": (lambda: gn_model(C, 1, shape=SHAPES[3]), False),
    "group_norm_long_1d": (lambda: gn_model(8, 2, shape=[2, 8, 40000]), False),
    "grid_sample_linear_reflection": (lambda: gs_model("linear", "reflection", 0), False),
    "grid_sample_nearest_border_align": (lambda: gs_model("nearest", "border", 1), False),
    "roi_align_avg_half": (lambda: ra_model("avg", "half_pixel", 0), False),
    "roi_align_max_outhalf": (lambda: ra_model("max", "output_half_pixel", 2), False),
    "convnext_atto": (lambda: convnext("convnext_atto", 96), False),
    "convnext_atto_flat": (lambda: convnext("convnext_atto", 96), True),
    "convnext_tiny-fp16": (lambda: convnext("convnext_tiny-fp16", 224), False),
    "convnext_tiny-fp16_flat": (lambda: convnext("convnext_tiny-fp16", 224), True),
}


def trtexec(args, log, env=None):
    r = subprocess.run(["trtexec", *args], capture_output=True, text=True, env=env)
    log.write_text(r.stdout + r.stderr)
    if r.returncode or "PASSED" not in r.stdout or "[E]" in r.stdout:
        raise RuntimeError(f"trtexec failed, see {log}")


def output(f):
    o = json.load(open(f))[0]
    return np.array(o["values"], np.float64).reshape([int(v) for v in o["dimensions"].split("x")])


def cos(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def run_case(name, make, flat, fp16, lib):
    m, feeds = make()
    native16 = m.graph.input[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT16
    if native16:
        feeds = {k: v.astype(np.float16) for k, v in feeds.items()}
    ref = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, feeds)[0].astype(np.float32)
    src = half(m) if fp16 and not native16 else m
    io = "keep" if name.startswith("convnext") else "nhwc"  # one-op graphs: NHWC I/O, else the cost model leaves them alone
    m2, st = rewrite(src, io=io, flat=flat)
    assert st.get("plugin nodes", 0) > 0, st
    tag = f"{name}_{'fp16' if fp16 else 'fp32'}"
    d = OUT / tag
    d.mkdir(parents=True, exist_ok=True)
    onnx.save(m2, d / "model.nhwc.onnx")
    types = {i.name: onnx.helper.tensor_dtype_to_np_dtype(i.type.tensor_type.elem_type) for i in m2.graph.input}
    spec, shapes, prof = [], [], {}
    for i in m2.graph.input:
        x = feeds[i.name]
        x = (x.transpose(perm(x.ndim)) if io == "nhwc" and x.ndim in RANKS else x).astype(types[i.name])
        x.tofile(d / f"{i.name}.bin")
        if any(v.dim_param for v in i.type.tensor_type.shape.dim):
            shapes.append(f"--shapes={i.name}:{'x'.join(map(str, x.shape))}")
            prof[i.name] = (x.shape,) * 3
        spec.append(f"{i.name}:{d / (i.name + '.bin')}")
    # C++ plugins: trtexec builds and runs the engine with only the .so registered. The run gets a bad CHANNELLAST_ARCH, so any
    # NVRTC compile would fail: what runs is the PTX serialized in the engine.
    eng = d / "cpp.engine"
    trtexec([f"--onnx={d / 'model.nhwc.onnx'}", f"--dynamicPlugins={lib}", f"--saveEngine={eng}", "--skipInference", *shapes], d / "build.log")
    build(m2, d / "py.engine", prof or None)  # Python plugins (this process), for comparison
    run = [f"--loadInputs={','.join(spec)}", "--iterations=1", "--warmUp=0", "--duration=0", "--avgRuns=1", *shapes]
    trtexec([f"--loadEngine={eng}", f"--dynamicPlugins={lib}", f"--exportOutput={d / 'cpp.json'}", *run], d / "run_cpp.log",
            dict(os.environ, CHANNELLAST_ARCH="00"))
    trtexec([f"--loadEngine={d / 'py.engine'}", f"--exportOutput={d / 'py.json'}", *run], d / "run_py.log")
    py, cpp = (output(d / f) for f in ("py.json", "cpp.json"))
    if io == "nhwc" and py.ndim in RANKS:
        py, cpp = py.transpose(pinv(py.ndim)), cpp.transpose(pinv(cpp.ndim))
    mag = float(np.abs(ref).max())
    return dict(case=tag, cos_ref=cos(cpp, ref), err_ref=float(np.abs(cpp - ref).max()) / max(mag, 1.0), cos_py=cos(cpp, py),
                err_py=float(np.abs(cpp - py).max()) / max(mag, 1.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default=str(ROOT / "cache/cross/x86_64/libchannellast_plugins.so"))
    ap.add_argument("-k", default="", help="only cases whose name contains this")
    a = ap.parse_args()
    rows = []
    for name, (make, flat) in CASES.items():
        if a.k not in name:
            continue
        for fp16 in ((True,) if "fp16" in name else (False,) if name.startswith("convnext") else (False, True)):
            r = run_case(name, make, flat, fp16, a.lib)
            rows.append(r)
            print(f"{r['case']:42s} cos(ref) {r['cos_ref']:.6f}  err(ref) {r['err_ref']:.2e}  cos(py) {r['cos_py']:.7f}  err(py) {r['err_py']:.2e}",
                  flush=True)
    (OUT / "results.json").write_text(json.dumps(rows, indent=1))
    worst = min(r["cos_py"] for r in rows)
    print(f"worst cos(C++ plugin engine, Python plugin engine) {worst:.7f}")
    sys.exit(0 if worst > 0.9999 else 1)


if __name__ == "__main__":
    main()
