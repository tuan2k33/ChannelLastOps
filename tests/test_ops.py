"""Every lowered op against onnxruntime: graph in/out NHWC (io="nhwc") so the op itself is the only thing between them.
    pytest -q tests/test_ops.py"""
import numpy as np, pytest
from onnx import helper as h, numpy_helper as nh

from util import check, model, randn

N, C, H, W = 2, 16, 13, 11


def conv_model(k, s=1, p=(0, 0, 0, 0), d=1, group=1, cin=C, cout=C, bias=True, opset=20):
    w = randn(cout, cin // group, k, k, scale=0.3)
    ins = ["x", "w"] + (["b"] if bias else [])
    inits = {"w": w, **({"b": randn(cout)} if bias else {})}
    node = h.make_node("Conv", ins, ["y"], kernel_shape=[k, k], strides=[s, s], pads=list(p), dilations=[d, d], group=group)
    return model([node], {"x": [N, cin, H, W]}, ["y"], inits, opset)


@pytest.mark.parametrize("k,s,p,d", [(1, 1, (0,) * 4, 1), (1, 2, (0,) * 4, 1), (4, 4, (0,) * 4, 1), (2, 2, (0,) * 4, 1)])
def test_conv_pointwise_patch(k, s, p, d):
    check(conv_model(k, s, p, d), {"x": randn(N, C, H, W)}, expect=["Conv"], plugins=0, tol=1e-3)


@pytest.mark.parametrize("flat", [False, True])
@pytest.mark.parametrize("k,s,p,d", [(7, 1, (3,) * 4, 1), (3, 2, (1,) * 4, 1), (3, 1, (2,) * 4, 2), (5, 1, (1, 2, 3, 0), 1), (3, 1, (0,) * 4, 1)])
def test_conv_depthwise(k, s, p, d, flat):
    check(conv_model(k, s, p, d, group=C), {"x": randn(N, C, H, W)}, expect=["Conv"], plugins=1, flat=flat)


def test_conv_dense_left_to_tensorrt():
    st = check(conv_model(3, 1, (1,) * 4), {"x": randn(N, C, H, W)}, plugins=0, tol=1e-3)
    assert "Conv -> NHWC" not in st


def test_conv_qdq_patchify():
    w = randn(32, C, 2, 2, scale=0.3)
    ws = np.abs(w).reshape(32, -1).max(1) / 127
    wq = np.clip(np.round(w / ws[:, None, None, None]), -127, 127).astype(np.int8)
    nodes = [h.make_node("QuantizeLinear", ["x", "s", "z"], ["q"]), h.make_node("DequantizeLinear", ["q", "s", "z"], ["dq"]),
             h.make_node("DequantizeLinear", ["wq", "ws"], ["wd"], axis=0), h.make_node("Conv", ["dq", "wd", "b"], ["y"], kernel_shape=[2, 2], strides=[2, 2])]
    m = model(nodes, {"x": [N, C, 12, 10]}, ["y"], {"s": np.array(4 / 127, np.float32), "z": np.array(0, np.int8), "wq": wq, "ws": ws.astype(np.float32),
                                                   "b": randn(32)})
    check(m, {"x": randn(N, C, 12, 10)}, expect=["Conv"], tol=2e-3, tol16=3e-2)


def test_conv_transpose():
    m = model([h.make_node("ConvTranspose", ["x", "w", "b"], ["y"], kernel_shape=[2, 2], strides=[2, 2])], {"x": [N, C, H, W]}, ["y"],
              {"w": randn(C, 8, 2, 2, scale=0.3), "b": randn(8)})
    check(m, {"x": randn(N, C, H, W)}, expect=["ConvTranspose"], tol=1e-3)


def pool(op, **kw):
    return model([h.make_node(op, ["x"], ["y"], **kw)], {"x": [N, C, H, W]}, ["y"])


@pytest.mark.parametrize("op,kw,plugins", [
    ("GlobalAveragePool", {}, 0), ("GlobalMaxPool", {}, 0),
    ("MaxPool", dict(kernel_shape=[2, 2], strides=[2, 2]), 1), ("AveragePool", dict(kernel_shape=[3, 3], strides=[3, 3]), 1),
    ("MaxPool", dict(kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]), 1),
    ("MaxPool", dict(kernel_shape=[3, 3], strides=[2, 2], ceil_mode=1), 1),
    ("MaxPool", dict(kernel_shape=[3, 3], strides=[1, 1], dilations=[2, 2], pads=[2, 2, 2, 2]), 1),
    ("AveragePool", dict(kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1]), 1),
    ("AveragePool", dict(kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1], count_include_pad=1), 1),
    ("AveragePool", dict(kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1], ceil_mode=1, count_include_pad=1), 1),
    ("AveragePool", dict(kernel_shape=[2, 2], strides=[2, 2], ceil_mode=1), 1),
])
def test_pool(op, kw, plugins):
    check(pool(op, **kw), {"x": randn(N, C, H, W)}, expect=[op], plugins=plugins)


@pytest.mark.parametrize("c", [6, 15])
def test_pool_odd_channels(c):
    """Fewer channels per thread when C is not a multiple of the tactic's vector."""
    m = model([h.make_node("AveragePool", ["x"], ["y"], kernel_shape=[2, 2], strides=[2, 2])], {"x": [N, c, H, W]}, ["y"])
    check(m, {"x": randn(N, c, H, W)}, expect=["AveragePool"], plugins=1)


def test_batchnorm():
    m = model([h.make_node("BatchNormalization", ["x", "g", "b", "m", "v"], ["y"])], {"x": [N, C, H, W]}, ["y"],
              {"g": randn(C), "b": randn(C), "m": randn(C), "v": np.abs(randn(C)) + 0.5})
    check(m, {"x": randn(N, C, H, W)}, expect=["BatchNormalization"])


@pytest.mark.parametrize("flat", [False, True])
def test_instancenorm(flat):
    m = model([h.make_node("InstanceNormalization", ["x", "g", "b"], ["y"])], {"x": [N, C, H, W]}, ["y"], {"g": randn(C), "b": randn(C)})
    st = check(m, {"x": randn(N, C, H, W) + 1}, expect=["InstanceNormalization"], plugins=1, tol=1e-3, tol16=3e-2, flat=flat)
    assert st.get("flat ops", 0) == flat, st


@pytest.mark.parametrize("flat", [False, True])
@pytest.mark.parametrize("c,g,opset", [(16, 4, 21), (16, 4, 18), (15, 5, 21), (16, 1, 21), (64, 2, 21)])
def test_groupnorm(c, g, opset, flat):
    """opset 18: scale / bias per group; C/G = 3: one channel a thread; G = 1 and C/G = 32: one group per block."""
    m = model([h.make_node("GroupNormalization", ["x", "g", "b"], ["y"], num_groups=g)], {"x": [N, c, H, W]}, ["y"],
              {"g": randn(c), "b": randn(c)}, opset=21)
    if opset == 18:  # onnx.checker refuses the deprecated GroupNormalization-18
        m.opset_import[0].version = 18
        for i, t in enumerate(m.graph.initializer):
            m.graph.initializer[i].CopyFrom(nh.from_array(randn(g), t.name))
    st = check(m, {"x": randn(N, c, H, W) * 3 + 5}, expect=["GroupNormalization"], plugins=1, tol=1e-3, tol16=3e-2, flat=flat)
    assert st.get("flat ops", 0) == flat, st


def test_groupnorm_long():
    """More pixels than the registers cache (read again in the second pass), 1D."""
    m = model([h.make_node("GroupNormalization", ["x", "g", "b"], ["y"], num_groups=2)], {"x": [2, 8, 40000]}, ["y"],
              {"g": randn(8), "b": randn(8)}, opset=21)
    check(m, {"x": randn(2, 8, 40000) + 1}, expect=["GroupNormalization"], plugins=1, tol=1e-3, tol16=3e-2)


@pytest.mark.parametrize("mode", ["DCR", "CRD"])
def test_depth_to_space(mode):
    m = model([h.make_node("DepthToSpace", ["x"], ["y"], blocksize=2, mode=mode)], {"x": [N, C, H, W]}, ["y"])
    check(m, {"x": randn(N, C, H, W)}, expect=["DepthToSpace"])


def test_space_to_depth():
    m = model([h.make_node("SpaceToDepth", ["x"], ["y"], blocksize=2)], {"x": [N, C, 12, 10]}, ["y"])
    check(m, {"x": randn(N, C, 12, 10)}, expect=["SpaceToDepth"])


@pytest.mark.parametrize("mode", ["linear", "nearest"])
@pytest.mark.parametrize("pad", ["zeros", "border", "reflection"])
@pytest.mark.parametrize("align", [0, 1])
def test_grid_sample(mode, pad, align):
    m = model([h.make_node("GridSample", ["x", "g"], ["y"], mode=mode, padding_mode=pad, align_corners=align)],
              {"x": [N, C, H, W], "g": [N, 7, 9, 2]}, ["y"])
    g = np.random.default_rng(1).uniform(-1.3, 1.3, (N, 7, 9, 2)).astype(np.float16).astype(np.float32)  # same grid for the FP16 run
    check(m, {"x": randn(N, C, H, W), "g": g}, expect=["GridSample"], plugins=1, tol=1e-4, tol16=3e-2)


@pytest.mark.parametrize("mode", ["avg", "max"])
@pytest.mark.parametrize("ctm", ["half_pixel", "output_half_pixel"])
@pytest.mark.parametrize("sr", [0, 2])
def test_roi_align(mode, ctm, sr):
    rois = np.array([[0, 0, 9, 7], [2.5, 1.2, 10.4, 12.9], [-2, -1, 3, 4], [5, 5, 5.5, 6]], np.float32)
    bi = np.array([0, 1, 1, 0], np.int64)
    m = model([h.make_node("RoiAlign", ["x", "r", "i"], ["y"], mode=mode, coordinate_transformation_mode=ctm, sampling_ratio=sr,
                           output_height=3, output_width=4, spatial_scale=0.9)], {"x": [N, C, H, W], "r": [4, 4]}, ["y"], {"i": bi})
    check(m, {"x": randn(N, C, H, W), "r": rois}, expect=["RoiAlign"], plugins=1, tol=1e-4, tol16=3e-2)


@pytest.mark.parametrize("c", [15, 18])
def test_conv_depthwise_odd_channels(c):
    """C not a multiple of the per-thread channel count: narrower vector loads."""
    check(conv_model(7, 1, (3,) * 4, 1, group=c, cin=c, cout=c), {"x": randn(N, c, H, W)}, expect=["Conv"], plugins=1)


# ---- 1D / 3D: same lowerings, rank 3 [N, C, L] and rank 5 [N, C, D, H, W]
SHAPES = {1: [N, C, 23], 3: [N, C, 5, 9, 7]}


def nd_conv(nd, k, s=1, p=0, d=1, group=1, cout=C):
    w = randn(cout, C // group, *([k] * nd), scale=0.3)
    node = h.make_node("Conv", ["x", "w", "b"], ["y"], kernel_shape=[k] * nd, strides=[s] * nd, pads=[p] * 2 * nd, dilations=[d] * nd, group=group)
    return model([node], {"x": SHAPES[nd]}, ["y"], {"w": w, "b": randn(cout)})


@pytest.mark.parametrize("nd", [1, 3])
@pytest.mark.parametrize("k,s,p,d,group,plugins", [(1, 1, 0, 1, 1, 0), (1, 2, 0, 1, 1, 0), (2, 2, 0, 1, 1, 0), (3, 1, 1, 1, C, 1), (3, 2, 2, 2, C, 1),
                                                  (5, 1, 2, 1, C, 1)])
def test_conv_nd(nd, k, s, p, d, group, plugins):
    check(nd_conv(nd, k, s, p, d, group), {"x": randn(*SHAPES[nd])}, expect=["Conv"], plugins=plugins, tol=1e-3)


@pytest.mark.parametrize("nd", [1, 3])
def test_conv_transpose_nd(nd):
    m = model([h.make_node("ConvTranspose", ["x", "w", "b"], ["y"], kernel_shape=[2] * nd, strides=[2] * nd)], {"x": SHAPES[nd]}, ["y"],
              {"w": randn(C, 8, *([2] * nd), scale=0.3), "b": randn(8)})
    check(m, {"x": randn(*SHAPES[nd])}, expect=["ConvTranspose"], tol=1e-3)


@pytest.mark.parametrize("nd", [1, 3])
@pytest.mark.parametrize("op,kw,plugins", [("GlobalAveragePool", {}, 0), ("MaxPool", dict(k=2, s=2), 1), ("AveragePool", dict(k=3, s=2, p=1), 1),
                                           ("MaxPool", dict(k=3, s=1, p=1), 1), ("AveragePool", dict(k=3, s=2, p=1, ceil=1, cip=1), 1)])
def test_pool_nd(nd, op, kw, plugins):
    a = {} if not kw else dict(kernel_shape=[kw["k"]] * nd, strides=[kw["s"]] * nd, pads=[kw.get("p", 0)] * 2 * nd, ceil_mode=kw.get("ceil", 0),
                              **({"count_include_pad": kw["cip"]} if "cip" in kw else {}))
    m = model([h.make_node(op, ["x"], ["y"], **a)], {"x": SHAPES[nd]}, ["y"])
    check(m, {"x": randn(*SHAPES[nd])}, expect=[op], plugins=plugins)


@pytest.mark.parametrize("nd", [1, 3])
def test_norms_nd(nd):
    nodes = [h.make_node("BatchNormalization", ["x", "g", "b", "m", "v"], ["y1"]), h.make_node("InstanceNormalization", ["y1", "g", "b"], ["y2"]),
             h.make_node("GroupNormalization", ["y2", "g", "b"], ["y"], num_groups=4)]
    m = model(nodes, {"x": SHAPES[nd]}, ["y"], {"g": randn(C), "b": randn(C), "m": randn(C), "v": np.abs(randn(C)) + 0.5}, opset=21)
    check(m, {"x": randn(*SHAPES[nd]) + 1}, expect=["BatchNormalization", "InstanceNormalization", "GroupNormalization"], tol=1e-3, tol16=3e-2)


# ---- Q/DQ
def _qconv(k, s, act_scale, w_scale_mult=1.0, cout=32, bias=1.0):
    w = randn(cout, C, k, k, scale=0.3)
    ws = (np.abs(w).reshape(cout, -1).max(1) / 127).astype(np.float32)
    wq = np.clip(np.round(w / ws[:, None, None, None]), -127, 127).astype(np.int8)
    nodes = [h.make_node("QuantizeLinear", ["x", "s", "z"], ["q"]), h.make_node("DequantizeLinear", ["q", "s", "z"], ["dq"]),
             h.make_node("DequantizeLinear", ["wq", "ws"], ["wd"], axis=0), h.make_node("Conv", ["dq", "wd", "b"], ["y"], kernel_shape=[k, k], strides=[s, s])]
    return model(nodes, {"x": [N, C, 12, 10]}, ["y"], {"s": np.array(act_scale, np.float32), "z": np.array(0, np.int8), "wq": wq,
                                                      "ws": ws * w_scale_mult, "b": randn(cout) * bias})


@pytest.mark.parametrize("flat", [False, True])
@pytest.mark.parametrize("s", [1, 2])
def test_qdq_pointwise(s, flat):
    """INT8 1x1: the Q/DQ goes after the [strided Slice +] Reshape to [N*H*W, C, 1, 1], so TensorRT still sees DequantizeLinear -> Conv
    (flat: DequantizeLinear -> MatMul)."""
    check(_qconv(1, s, 4 / 127), {"x": randn(N, C, 12, 10)}, expect=["Conv"], tol=2e-3, tol16=3e-2, flat=flat)


@pytest.mark.parametrize("flat", [False, True])
@pytest.mark.parametrize("case", ["1x1", "2x2/2", "int8 1x1"])
def test_conv_pointwise_patch_dynamic_batch(case, flat):
    """1x1 (MatMul, or INT8 --no-flat: Reshape to [N*H*W, C, 1, 1] + Conv) and patchify Slices with a dynamic batch: batch 1 and 2N."""
    import onnxruntime as ort
    from channellast import rewrite
    from channellast.engine import Engine, build
    m = _qconv(1, 1, 4 / 127) if case == "int8 1x1" else conv_model(int(case[0]), int(case[0]))
    hw = [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim[2:]]
    m.graph.input[0].type.tensor_type.shape.dim[0].dim_param = "N"
    m2, st = rewrite(m, io="nhwc", flat=flat)
    assert st.get("Conv -> NHWC") == 1, st
    e = Engine(build(m2, shapes={"x": ((1, *hw, C), (N, *hw, C), (2 * N, *hw, C))}))
    for b in (1, 2 * N):
        x = randn(b, C, *hw)
        ref = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
        got = e(x.transpose(0, 2, 3, 1))[0].transpose(0, 3, 1, 2)
        assert np.abs(got - ref).max() <= 2e-3 * max(1.0, np.abs(ref).max())


@pytest.mark.parametrize("k,bias", [(2, 0.0), (1, 0.0), (1, 1.0)])
def test_qdq_fp16_subnormal_scales(k, bias):
    """act scale x weight scale below the FP16 normal range: weight scales x 2^n, output x 2^-n (checked in FP16). Patchify MatMul and
    INT8 1x1 Conv (where TensorRT's own NCHW conv has the same ~25% error)."""
    m = _qconv(k, k, 2e-3, w_scale_mult=0.01, bias=bias)
    x = randn(N, C, 12, 10, scale=0.2)
    from util import run
    err, mag, st = run(m, {"x": x}, fp16=True, expect=["Conv"])
    assert st.get("INT8 scales unsubnormalized", 0) == 1, st
    assert err <= 0.02 * mag, (err, mag)  # without the fix: ~25-45% of |ref|


def _qdw(out_q, k=7, nd=2):
    """Q/DQ -> depthwise conv [-> Q/DQ]: the plugin reads (and writes) INT8."""
    shape = [N, C, H, W] if nd == 2 else SHAPES[nd]
    nodes = [h.make_node("QuantizeLinear", ["x", "s", "z"], ["q"]), h.make_node("DequantizeLinear", ["q", "s", "z"], ["dq"]),
             h.make_node("Conv", ["dq", "w", "b"], ["c" if out_q else "y"], kernel_shape=[k] * nd, pads=[k // 2] * 2 * nd, group=C)]
    if out_q:
        nodes += [h.make_node("QuantizeLinear", ["c", "s2", "z"], ["q2"]), h.make_node("DequantizeLinear", ["q2", "s2", "z"], ["y"])]
    return model(nodes, {"x": shape}, ["y"], {"s": np.array(3 / 127, np.float32), "s2": np.array(4 / 127, np.float32),
                                              "z": np.array(0, np.int8), "w": randn(C, 1, *([k] * nd), scale=0.1), "b": randn(C, scale=0.1)})


@pytest.mark.parametrize("out_q", [False, True])
@pytest.mark.parametrize("nd", [1, 2])
def test_qdq_depthwise_int8_io(out_q, nd):
    x = randn(*([N, C, H, W] if nd == 2 else SHAPES[nd]))
    for fp16 in (False, True):
        from util import run
        err, mag, st = run(_qdw(out_q, nd=nd), {"x": x}, fp16=fp16, plugins=1)
        assert st.get("DQ folded into dwconv") == 1 and st.get("Q folded into dwconv", 0) == int(out_q), st
        assert err <= (4 / 127 + 2e-3 * mag if out_q else 3e-2 * mag), (fp16, err, mag)  # one INT8 step (+ FP16 rounding of the DQ)


def test_flat_dynamic_spatial():
    """flat needs static spatial dims: with dynamic H, W the region stays 4D (no flat ops) and the graph still builds and runs."""
    import onnxruntime as ort
    from channellast import rewrite
    from channellast.engine import Engine, build
    w = randn(C, 1, 7, 7, scale=0.3)
    m = model([h.make_node("Conv", ["x", "w", "b"], ["c"], kernel_shape=[7, 7], pads=[3] * 4, group=C), h.make_node("Relu", ["c"], ["y"])],
              {"x": ["N", C, "H", "W"]}, ["y"], {"w": w, "b": randn(C)})
    m2, st = rewrite(m, io="nhwc", flat=True)
    assert st["plugin nodes"] == 1 and not st.get("flat ops"), st
    e = Engine(build(m2, shapes={"x": ((1, 5, 5, C), (N, H, W, C), (N, 2 * H, 2 * W, C))}))
    for hw in ((H, W), (2 * H, 2 * W - 3)):
        x = randn(N, C, *hw)
        ref = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
        got = e(x.transpose(0, 2, 3, 1))[0].transpose(0, 3, 1, 2)
        assert np.abs(got - ref).max() <= 1e-4 * max(1.0, np.abs(ref).max())
