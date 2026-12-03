"""One-op (or small) ONNX graphs: onnxruntime FP32 on the original graph vs TensorRT on the rewritten one (FP32, and FP16 when asked)."""
import numpy as np, onnx, onnxruntime as ort
from onnx import TensorProto as TP, helper as h, numpy_helper as nh

from channellast import rewrite
from channellast.core import RANKS, perm, pinv
from channellast.engine import Engine, build

rng = np.random.default_rng(0)


def model(nodes, inputs, outputs, inits=(), opset=20):
    """inputs/outputs: {name: shape} (FP32), inits: {name: array}."""
    g = h.make_graph(nodes, "t", [h.make_tensor_value_info(k, TP.FLOAT, v) for k, v in inputs.items()],
                     [h.make_tensor_value_info(k, TP.FLOAT, [None] * len(next(iter(inputs.values())))) for k in outputs], [nh.from_array(v, k) for k, v in dict(inits).items()])
    m = h.make_model(g, opset_imports=[h.make_opsetid("", opset)])
    onnx.checker.check_model(m)
    return m


def half(m):
    """FP32 test graph -> FP16 graph (float inputs, outputs and initializers)."""
    m = onnx.load_from_string(m.SerializeToString())
    for v in list(m.graph.input) + list(m.graph.output):
        if v.type.tensor_type.elem_type == TP.FLOAT:
            v.type.tensor_type.elem_type = TP.FLOAT16
    for i, t in enumerate(m.graph.initializer):
        if t.data_type == TP.FLOAT:
            m.graph.initializer[i].CopyFrom(nh.from_array(nh.to_array(t).astype(np.float16), t.name))
    return m


def run(m, feeds, io="nhwc", conv="keep", fp16=False, expect=None, plugins=None, flat=False):
    """Returns (max abs error vs onnxruntime FP32, max |ref|, stats)."""
    ref = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, feeds)
    m2, st = rewrite(half(m) if fp16 else m, io=io, conv=conv, flat=flat)
    if expect:
        for k in expect:
            assert st.get(f"{k} -> NHWC", 0) > 0, f"{k} not lowered: {st}"
    if plugins is not None:
        assert st.get("plugin nodes", 0) == plugins, st
    eng = Engine(build(m2))
    names = [i.name for i in m.graph.input if i.name not in {x.name for x in m.graph.initializer}]
    xs = []
    for n in names:
        x = feeds[n]
        if io == "nhwc" and x.ndim in RANKS:
            x = x.transpose(perm(x.ndim))
        xs.append(x.astype(np.float16) if fp16 and x.dtype == np.float32 else x)
    got = eng(*xs)
    err, mag = 0.0, 0.0
    for r, g in zip(ref, got):
        g = g.astype(np.float32)
        if io == "nhwc" and g.ndim in RANKS:
            g = g.transpose(pinv(g.ndim))
        assert g.shape == r.shape, (g.shape, r.shape)
        err, mag = max(err, float(np.abs(g - r).max())), max(mag, float(np.abs(r).max()))
    return err, mag, st


def check(m, feeds, tol=1e-4, tol16=2e-2, **kw):
    """FP32 within tol (relative to max |ref|), FP16 within tol16."""
    err, mag, st = run(m, feeds, **kw)
    assert err <= tol * max(1.0, mag), f"fp32 err {err} (|ref| {mag}) {st}"
    err16, mag, _ = run(m, feeds, fp16=True, **kw)
    assert err16 <= tol16 * max(1.0, mag), f"fp16 err {err16} (|ref| {mag}) {st}"
    return st


def randn(*s, scale=1.0):
    return (rng.standard_normal(s) * scale).astype(np.float32)
