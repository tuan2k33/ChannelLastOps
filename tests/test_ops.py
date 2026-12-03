"""Every lowered op against onnxruntime: graph in/out NHWC (io="nhwc") so the op itself is the only thing between them.
    pytest -q tests/test_ops.py"""
import numpy as np, pytest
from onnx import helper as h

from util import check, model, randn

N, C, H, W = 2, 16, 13, 11


def conv_model(k, s=1, p=(0, 0, 0, 0), d=1, group=1, cin=C, cout=C, bias=True, opset=20):
    w = randn(cout, cin // group, k, k, scale=0.3)
    ins = ["x", "w"] + (["b"] if bias else [])
    inits = {"w": w, **({"b": randn(cout)} if bias else {})}
    node = h.make_node("Conv", ins, ["y"], kernel_shape=[k, k], strides=[s, s], pads=list(p), dilations=[d, d], group=group)
    return model([node], {"x": [N, cin, H, W]}, ["y"], inits, opset)


@pytest.mark.parametrize("k,s,p,d", [(1, 1, (0,) * 4, 1), (1, 2, (0,) * 4, 1), (4, 4, (0,) * 4, 1), (2, 2, (0,) * 4, 1)])
def test_conv_matmul(k, s, p, d):
    check(conv_model(k, s, p, d), {"x": randn(N, C, H, W)}, expect=["Conv"], plugins=0, tol=1e-3)


@pytest.mark.parametrize("flat", [False, True])
@pytest.mark.parametrize("k,s,p,d", [(7, 1, (3,) * 4, 1), (3, 2, (1,) * 4, 1), (3, 1, (2,) * 4, 2), (5, 1, (1, 2, 3, 0), 1), (3, 1, (0,) * 4, 1)])
def test_conv_depthwise(k, s, p, d, flat):
    check(conv_model(k, s, p, d, group=C), {"x": randn(N, C, H, W)}, expect=["Conv"], plugins=1, flat=flat)


def test_conv_im2col():
    check(conv_model(3, 1, (1,) * 4, 1, cout=24), {"x": randn(N, C, H, W)}, conv="im2col", expect=["Conv"], plugins=0, tol=1e-3)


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
    ("MaxPool", dict(kernel_shape=[2, 2], strides=[2, 2]), 0), ("AveragePool", dict(kernel_shape=[3, 3], strides=[3, 3]), 0),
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


def test_batchnorm():
    m = model([h.make_node("BatchNormalization", ["x", "g", "b", "m", "v"], ["y"])], {"x": [N, C, H, W]}, ["y"],
              {"g": randn(C), "b": randn(C), "m": randn(C), "v": np.abs(randn(C)) + 0.5})
    check(m, {"x": randn(N, C, H, W)}, expect=["BatchNormalization"])


def test_instancenorm():
    m = model([h.make_node("InstanceNormalization", ["x", "g", "b"], ["y"])], {"x": [N, C, H, W]}, ["y"], {"g": randn(C), "b": randn(C)})
    check(m, {"x": randn(N, C, H, W) + 1}, expect=["InstanceNormalization"], tol=1e-3, tol16=3e-2)


def test_groupnorm():
    m = model([h.make_node("GroupNormalization", ["x", "g", "b"], ["y"], num_groups=4)], {"x": [N, C, H, W]}, ["y"],
              {"g": randn(C), "b": randn(C)}, opset=21)
    check(m, {"x": randn(N, C, H, W) + 1}, expect=["GroupNormalization"], tol=1e-3, tol16=3e-2)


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
