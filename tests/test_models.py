"""Whole models exported from PyTorch (random weights), rewritten with io="keep": same outputs as onnxruntime, and the layout choice
does what it should (ConvNeXt: NHWC end to end, no transposes; all-conv nets: left alone).
    pytest -q tests/test_models.py"""
from pathlib import Path

import numpy as np, onnx, onnxruntime as ort, pytest, torch

from channellast import rewrite
from channellast.engine import Engine, build

OUT = Path(__file__).resolve().parent.parent / "cache"


def export(name, net):
    OUT.mkdir(exist_ok=True)
    p = OUT / f"{name}.onnx"
    if not p.exists():
        x = torch.randn(*SHAPE.get(name, (2, 3, 96, 96)))
        torch.onnx.export(net.eval(), (x,), p, input_names=["x"], output_names=["y"], dynamo=True, opset_version=20, external_data=False)
    return onnx.load(p)


class TCN(torch.nn.Module):
    """1D ConvNeXt-style blocks (depthwise Conv1d -> LayerNorm over channels -> MLP), as temporal models use them."""

    def __init__(self, c=64, blocks=3):
        super().__init__()
        self.stem = torch.nn.Conv1d(3, c, 4, 4)
        self.dw = torch.nn.ModuleList(torch.nn.Conv1d(c, c, 7, padding=3, groups=c) for _ in range(blocks))
        self.ln = torch.nn.ModuleList(torch.nn.LayerNorm(c) for _ in range(blocks))
        self.mlp = torch.nn.ModuleList(torch.nn.Sequential(torch.nn.Linear(c, 4 * c), torch.nn.GELU(), torch.nn.Linear(4 * c, c)) for _ in range(blocks))

    def forward(self, x):
        x = self.stem(x)
        for dw, ln, mlp in zip(self.dw, self.ln, self.mlp):
            x = x + mlp(ln(dw(x).transpose(1, 2))).transpose(1, 2)
        return x.mean(2)


def nets():
    import timm, torchvision
    torch.manual_seed(0)
    return {"convnext_atto": lambda: timm.create_model("convnext_atto", pretrained=False),
            "resnet18": lambda: torchvision.models.resnet18(),
            "mobilenetv3": lambda: torchvision.models.mobilenet_v3_small(),
            "tcn1d": lambda: TCN()}


SHAPE = {"tcn1d": (2, 3, 256)}


@pytest.mark.parametrize("name", ["convnext_atto", "resnet18", "mobilenetv3", "tcn1d"])
def test_model(name):
    """--no-flat: the channels-last region stays 4D."""
    m = export(name, nets()[name]())
    x = np.random.default_rng(0).standard_normal(SHAPE.get(name, (2, 3, 96, 96))).astype(np.float32)
    ref = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    m2, st = rewrite(m, flat=False)
    got = Engine(build(m2))(x)[0]
    cos = float((ref * got).sum() / np.linalg.norm(ref) / np.linalg.norm(got))
    print(name, st, f"cos {cos:.6f}")
    assert cos > 0.9999, cos
    if name == "convnext_atto":
        # 12 blocks: every depthwise is a plugin; left: the stem input (3 channels, cheaper to keep) and two [N, C, 1, 1] ones in the head
        assert st["plugin nodes"] == 12 and st["graph transposes removed"] >= 30 and st["transposes after"] <= 4, st
    elif name == "tcn1d":
        assert st["plugin nodes"] == 3 and st["transposes after"] <= 1, st
    else:
        assert st.get("plugin nodes", 0) == 0 and st.get("transposes after", 0) == 0, st


@pytest.mark.parametrize("name", ["convnext_atto", "tcn1d", "resnet18"])
def test_model_flat(name):
    """flat (the default): the channels-last region on [N*spatial, C]; all-conv nets have no such region and stay as they are."""
    m = export(name, nets()[name]())
    x = np.random.default_rng(0).standard_normal(SHAPE.get(name, (2, 3, 96, 96))).astype(np.float32)
    ref = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    m2, st = rewrite(m)
    for o in (3, 5):
        got = Engine(build(m2, opt_level=o))(x)[0]
        cos = float((ref * got).sum() / np.linalg.norm(ref) / np.linalg.norm(got))
        print(name, o, st, f"cos {cos:.6f}")
        assert cos > 0.9999, (o, cos)
    if name == "resnet18":
        assert not st.get("flat ops"), st
    else:
        assert st["flat ops"] > 10 * st["flat reshapes"], st



def qdq(m, act_scale=0.05):
    """Per-tensor Q/DQ on the input of every group-1 Conv and per-channel INT8 weights (DQ on axis 0), as a QAT export has them."""
    from onnx import helper as h, numpy_helper as nh
    g, w = m.graph, {i.name: i for i in m.graph.initializer}
    g.initializer.extend([nh.from_array(np.array(act_scale, np.float32), "qs"), nh.from_array(np.array(0, np.int8), "qz")])
    nodes = []
    for n in g.node:
        group = next((a.i for a in n.attribute if a.name == "group"), 1)
        if n.op_type == "Conv" and group == 1 and n.input[1] in w:
            x, wt = n.input[0], nh.to_array(w[n.input[1]])
            ws = (np.abs(wt).reshape(len(wt), -1).max(1) / 127).astype(np.float32)
            g.initializer.extend([nh.from_array(np.clip(np.round(wt / ws.reshape(-1, *[1] * (wt.ndim - 1))), -127, 127).astype(np.int8),
                                                n.input[1] + "_q"), nh.from_array(ws, n.input[1] + "_s")])
            nodes += [h.make_node("QuantizeLinear", [x, "qs", "qz"], [x + "_q"]), h.make_node("DequantizeLinear", [x + "_q", "qs", "qz"], [x + "_dq"]),
                      h.make_node("DequantizeLinear", [n.input[1] + "_q", n.input[1] + "_s"], [n.input[1] + "_dq"], axis=0)]
            n.input[0], n.input[1] = x + "_dq", n.input[1] + "_dq"
        nodes.append(n)
    del g.node[:]; g.node.extend(nodes)
    return m


@pytest.mark.parametrize("flat", [False, True])
def test_model_qdq(flat):
    """ConvNeXt-atto (conv_mlp: its MLPs are Conv 1x1) with Q/DQ convs at opt levels 3 and 5, against onnxruntime on the same graph."""
    m = qdq(export("convnext_atto", nets()["convnext_atto"]()))
    x = np.random.default_rng(0).standard_normal((2, 3, 96, 96)).astype(np.float32)
    ref = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    m2, st = rewrite(m, flat=flat)
    assert st["Conv -> NHWC"] >= 24 + 12, st
    for o in (3, 5):
        got = Engine(build(m2, opt_level=o))(x)[0]
        cos = float((ref * got).sum() / np.linalg.norm(ref) / np.linalg.norm(got))
        print(flat, o, st, f"cos {cos:.6f}")
        assert cos > 0.999, (o, cos)
