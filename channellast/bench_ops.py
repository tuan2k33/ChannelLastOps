"""Per-op regression table: each lowering / plugin on its own at realistic sizes, against the original ONNX op on TensorRT.
    channellast bench-ops [--only dwconv] [--batches 1,64] [--opt-level 3]       # markdown table on stdout and in cache/bench_ops.md
Per case and batch size:
- original: the single-op graph as it is (NCHW in and out), TensorRT;
- original + T: the same with the NHWC <-> NCHW transposes a channels-last neighbour needs (NHWC in and out), TensorRT;
- ours: the channellast rewrite with NHWC I/O, `--no-flat`, and with flat (the default) where that changes the graph.
Errors: max |out - ref| / max |ref| and cosine against onnxruntime FP32 on the original graph (same input), at the largest batch.
A row is marked REGRESSION when ours is more than 3% slower than the original op alone, or its error is more than 1.5x the original's."""
import argparse, sys
from pathlib import Path

import numpy as np, onnx, onnxruntime as ort, tensorrt as trt
from onnx import TensorProto as TP, helper as h, numpy_helper as nh

from . import rewrite
from .core import perm, pinv
from .engine import LOG, Engine, build

trt.init_libnvinfer_plugins(LOG, "")  # TensorRT's own ROIAlign plugin, for the original RoiAlign graph

CACHE = Path("cache")  # in the working directory
rng = np.random.default_rng(0)


def randn(*s, scale=1.0):
    return (rng.standard_normal(s) * scale).astype(np.float32)


def graph(nodes, inputs, out_rank, inits, opset=20):
    """inputs: {name: shape} with the batch dim as 'N' (FP32); one output 'y' of rank out_rank."""
    g = h.make_graph(nodes, "op", [h.make_tensor_value_info(k, TP.FLOAT, v) for k, v in inputs.items()],
                     [h.make_tensor_value_info("y", TP.FLOAT, [None] * out_rank)], [nh.from_array(v, k) for k, v in inits.items()])
    return h.make_model(g, opset_imports=[h.make_opsetid("", opset)])


def half(m):
    m = onnx.load_from_string(m.SerializeToString())
    for v in list(m.graph.input) + list(m.graph.output):
        if v.type.tensor_type.elem_type == TP.FLOAT:
            v.type.tensor_type.elem_type = TP.FLOAT16
    for i, t in enumerate(m.graph.initializer):
        if t.data_type == TP.FLOAT:
            m.graph.initializer[i].CopyFrom(nh.from_array(nh.to_array(t).astype(np.float16), t.name))
    return m


def with_transposes(m):
    """NHWC in/out around the NCHW graph: Transpose on the feature-map input 'x' and on a rank-4 output."""
    m = onnx.load_from_string(m.SerializeToString())
    g = m.graph
    x = next(v for v in g.input if v.name == "x")
    d = list(x.type.tensor_type.shape.dim)
    del x.type.tensor_type.shape.dim[:]
    x.type.tensor_type.shape.dim.extend([d[i] for i in perm(4)])
    for n in g.node:
        n.input[:] = ["x__nchw" if t == "x" else t for t in n.input]
        n.output[:] = ["y__nchw" if t == "y" else t for t in n.output]
    nodes = [h.make_node("Transpose", ["x"], ["x__nchw"], perm=list(pinv(4)))] + list(g.node) + \
            [h.make_node("Transpose", ["y__nchw"], ["y"], perm=list(perm(4)))]
    del g.node[:]; g.node.extend(nodes)
    return m


def qdq(x, scale, nodes):
    """Per-tensor symmetric INT8 Q/DQ of tensor x -> name of the dequantized tensor."""
    nodes += [h.make_node("QuantizeLinear", [x, scale, "z"], [x + "_q"]), h.make_node("DequantizeLinear", [x + "_q", scale, "z"], [x + "_dq"])]
    return x + "_dq"


def conv_case(cin, cout, hw, k, s=1, p=0, group=1, int8=False, out_q=False):
    w = randn(cout, cin // group, k, k, scale=1 / np.sqrt(cin // group * k * k))
    nodes, inits = [], {"b": randn(cout, scale=0.1)}
    x = "x"
    if int8:
        inits.update(s=np.array(4 / 127, np.float32), z=np.array(0, np.int8))
        x = qdq("x", "s", nodes)
        if group == 1:
            ax = (0,)
            ws = (np.abs(w).reshape(cout, -1).max(1) / 127).astype(np.float32)
            inits.update(wq=np.clip(np.round(w / ws[:, None, None, None]), -127, 127).astype(np.int8), ws=ws)
            nodes.append(h.make_node("DequantizeLinear", ["wq", "ws"], ["w"], axis=ax[0]))
        else:
            inits["w"] = w
    else:
        inits["w"] = w
    nodes.append(h.make_node("Conv", [x, "w", "b"], ["c" if out_q else "y"], kernel_shape=[k, k], strides=[s, s], pads=[p] * 4, group=group))
    if out_q:
        inits["s2"] = np.array(6 / 127, np.float32)
        nodes += [h.make_node("QuantizeLinear", ["c", "s2", "z"], ["cq"]), h.make_node("DequantizeLinear", ["cq", "s2", "z"], ["y"])]
    return graph(nodes, {"x": ["N", cin, hw, hw]}, 4, inits), {"x": (cin, hw, hw)}


def op_case(op, c, hw, inits=None, opset=20, **kw):
    return graph([h.make_node(op, ["x"] + list(inits or {}), ["y"], **kw)], {"x": ["N", c, hw, hw]}, 4, dict(inits or {}), opset), {"x": (c, hw, hw)}


def cases():
    C = lambda *a, **k: conv_case(*a, **k)
    yield "Conv 1x1", "256->64 @56", "conv", lambda: C(256, 64, 56, 1)
    yield "Conv 1x1 stride 2", "256->512 @56", "conv", lambda: C(256, 512, 56, 1, 2)
    yield "Conv patchify 4x4/4 (stem)", "3->96 @224", "conv", lambda: C(3, 96, 224, 4, 4)
    yield "Conv 2x2/2 (downsample)", "96->192 @56", "conv", lambda: C(96, 192, 56, 2, 2)
    yield "Conv depthwise 7x7", "96 @56", "dwconv", lambda: C(96, 96, 56, 7, 1, 3, 96)
    yield "Conv depthwise 7x7", "384 @14", "dwconv", lambda: C(384, 384, 14, 7, 1, 3, 384)
    yield "Conv depthwise 3x3", "144 @56", "dwconv", lambda: C(144, 144, 56, 3, 1, 1, 144)
    yield "Conv depthwise 3x3 stride 2", "144 @56", "dwconv", lambda: C(144, 144, 56, 3, 2, 1, 144)
    yield "Conv 3x3 dense (left to TensorRT)", "64->64 @56", "conv", lambda: C(64, 64, 56, 3, 1, 1)
    yield "Conv 3x3 dense, --conv im2col", "64->64 @56", "im2col", lambda: C(64, 64, 56, 3, 1, 1)
    yield "INT8 Conv 1x1", "256->64 @56", "conv", lambda: C(256, 64, 56, 1, int8=True)
    yield "INT8 Conv 2x2/2 (downsample)", "96->192 @56", "conv", lambda: C(96, 192, 56, 2, 2, int8=True)
    yield "INT8 Conv depthwise 7x7 (INT8 in)", "96 @56", "dwconv", lambda: C(96, 96, 56, 7, 1, 3, 96, int8=True)
    yield "INT8 Conv depthwise 7x7 (INT8 in, out)", "96 @56", "dwconv", lambda: C(96, 96, 56, 7, 1, 3, 96, int8=True, out_q=True)
    yield "ConvTranspose 2x2/2", "256->128 @28", "conv", lambda: op_case("ConvTranspose", 256, 28, {"w": randn(256, 128, 2, 2, scale=0.06), "b": randn(128)},
                                                                         kernel_shape=[2, 2], strides=[2, 2])
    yield "GlobalAveragePool", "768 @7", "pool", lambda: op_case("GlobalAveragePool", 768, 7)
    yield "GlobalMaxPool", "768 @7", "pool", lambda: op_case("GlobalMaxPool", 768, 7)
    yield "MaxPool 2x2/2", "64 @112", "pool", lambda: op_case("MaxPool", 64, 112, kernel_shape=[2, 2], strides=[2, 2])
    yield "AveragePool 2x2/2", "64 @112", "pool", lambda: op_case("AveragePool", 64, 112, kernel_shape=[2, 2], strides=[2, 2])
    yield "MaxPool 3x3/2 pad 1 (plugin)", "64 @112", "pool", lambda: op_case("MaxPool", 64, 112, kernel_shape=[3, 3], strides=[2, 2], pads=[1] * 4)
    yield "AveragePool 3x3/1 pad 1 (plugin)", "64 @56", "pool", lambda: op_case("AveragePool", 64, 56, kernel_shape=[3, 3], strides=[1, 1], pads=[1] * 4)
    yield "BatchNormalization", "64 @112", "norm", lambda: op_case("BatchNormalization", 64, 112, {"g": randn(64), "bb": randn(64), "m": randn(64),
                                                                                                 "v": np.abs(randn(64)) + 0.5})
    yield "InstanceNormalization", "64 @56", "norm", lambda: op_case("InstanceNormalization", 64, 56, {"g": randn(64), "bb": randn(64)})
    yield "GroupNormalization 32 groups", "128 @56", "norm", lambda: op_case("GroupNormalization", 128, 56, {"g": randn(128), "bb": randn(128)},
                                                                              opset=21, num_groups=32)
    yield "DepthToSpace 2 (DCR)", "256 @28", "space", lambda: op_case("DepthToSpace", 256, 28, blocksize=2, mode="DCR")
    yield "SpaceToDepth 2", "64 @56", "space", lambda: op_case("SpaceToDepth", 64, 56, blocksize=2)
    yield "GridSample bilinear", "64 @56, grid 56x56", "sample", grid_case
    yield "RoiAlign avg 7x7", "256 @56, 64 rois / image", "sample", roi_case


def grid_case():
    m = graph([h.make_node("GridSample", ["x", "grid"], ["y"], mode="linear", padding_mode="zeros", align_corners=0)],
              {"x": ["N", 64, 56, 56], "grid": ["N", 56, 56, 2]}, 4, {})
    return m, {"x": (64, 56, 56), "grid": (56, 56, 2)}


def roi_case():
    m = graph([h.make_node("RoiAlign", ["x", "rois", "bi"], ["y"], mode="avg", output_height=7, output_width=7, sampling_ratio=2,
                           spatial_scale=0.25)], {"x": ["N", 256, 56, 56], "rois": ["R", 4], "bi": ["R"]}, 4, {})
    m.graph.input[2].type.tensor_type.elem_type = TP.INT64
    return m, {"x": (256, 56, 56), "rois": (64, 4), "bi": (64,)}


def feeds(spec, b):
    out = {}
    for k, s in spec.items():
        if k == "grid":
            out[k] = rng.uniform(-1.1, 1.1, (b, *s)).astype(np.float16).astype(np.float32)
        elif k == "rois":
            xy = rng.uniform(0, 180, (b * s[0], 2)); wh = rng.uniform(8, 64, (b * s[0], 2))
            out[k] = np.concatenate([xy, xy + wh], 1).astype(np.float16).astype(np.float32)
        elif k == "bi":
            out[k] = np.repeat(np.arange(b), s[0]).astype(np.int64)
        else:
            out[k] = randn(b, *s).astype(np.float16).astype(np.float32)
    return out


def shapes(f):
    return {k: (v.shape,) * 3 for k, v in f.items()}


def trt_run(m, f, nhwc, opt, all4=False):
    """Build for exactly these input shapes; (ms, output in NCHW float32). nhwc: x is fed channels-last (all4: every rank-4 input, as
    the rewrite with io="nhwc" declares them, e.g. GridSample's grid)."""
    f2 = {k: (v.transpose(perm(4)) if nhwc and (k == "x" or all4 and v.ndim == 4) else v) for k, v in f.items()}
    f2 = {k: v.astype(np.float16) if v.dtype == np.float32 else v for k, v in f2.items()}
    names = [i.name for i in m.graph.input]
    e = Engine(build(m, None, shapes(f2), opt))
    xs = [f2[n] for n in names]
    y = e(*xs)[0].astype(np.float32)
    return e.time(*xs), (y.transpose(pinv(4)) if nhwc else y)


def err(y, ref):
    d = float(np.abs(y - ref).max()) / max(float(np.abs(ref).max()), 1e-12)
    a, b = y.reshape(-1).astype(np.float64), ref.reshape(-1).astype(np.float64)
    return d, float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="channellast bench-ops", description=__doc__.split(chr(10))[0])
    ap.add_argument("--only", default="", help="comma-separated groups or name substrings")
    ap.add_argument("--batches", default="1,64")
    ap.add_argument("--opt-level", type=int, default=3)
    a = ap.parse_args(argv)
    bs = [int(b) for b in a.batches.split(",")]
    keys = [k for k in a.only.split(",") if k]
    rows = ["| Op | Shape (C @ HxW) | Batch | Original ms | Original + T ms | Ours ms | vs original | vs original + T | "
            "Orig. err / cos | Ours err / cos | |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    print("\n".join(rows), flush=True)
    CACHE.mkdir(exist_ok=True)
    for name, shape, group, make in cases():
        if keys and not any(k == group or k.lower() in name.lower() for k in keys):
            continue
        m32, spec = make()
        conv = "im2col" if group == "im2col" else "keep"
        m16 = half(m32)
        ours, st = rewrite(m16, io="nhwc", conv=conv, flat=False)
        flat, stf = rewrite(m16, io="nhwc", conv=conv, flat=True)
        variants = [("ours", ours)] + ([("ours --flat", flat)] if stf.get("flat ops") else [])
        for b in bs:
            f = feeds(spec, b)
            ref = ort.InferenceSession(m32.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, f)[0] if b == bs[-1] else None
            t0, y0 = trt_run(m16, f, False, a.opt_level)
            t1, _ = trt_run(with_transposes(m16), f, True, a.opt_level)
            e0 = err(y0, ref) if ref is not None else None
            for tag, mv in variants:
                t2, y2 = trt_run(mv, f, True, a.opt_level, all4=True)
                e2 = err(y2, ref) if ref is not None else None
                slow = t2 > 1.03 * t0
                worse = e2 is not None and e2[0] > 1.5 * e0[0] and e2[0] > 1e-3
                mark = "REGRESSION" + (" (time)" if slow else "") + (" (error)" if worse else "") if slow or worse else ""
                es = lambda e: f"{e[0]:.1e} / {e[1]:.5f}" if e else ""
                label = name + (" (flat)" if tag != "ours" else "")
                row = (f"| {label} | {shape} | {b} | {t0:.3f} | {t1:.3f} | {t2:.3f} | {t0 / t2:.2f}x | {t1 / t2:.2f}x | {es(e0)} | {es(e2)} | "
                       f"{mark} |")
                rows.append(row)
                print(row, flush=True)
                (CACHE / "bench_ops.md").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
