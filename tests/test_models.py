"""Whole models exported from PyTorch (random weights), rewritten with io="keep": same outputs as onnxruntime, and the layout choice
does what it should (ConvNeXt: NHWC end to end, no transposes; all-conv nets: left alone).
    pytest -q tests/test_models.py"""
from pathlib import Path

import numpy as np, onnx, onnxruntime as ort, pytest, torch

from nhwcops import rewrite
from nhwcops.engine import Engine, build

OUT = Path(__file__).resolve().parent.parent / "cache"


def export(name, net, size=96):
    OUT.mkdir(exist_ok=True)
    p = OUT / f"{name}.onnx"
    if not p.exists():
        x = torch.randn(2, 3, size, size)
        torch.onnx.export(net.eval(), (x,), p, input_names=["x"], output_names=["y"], dynamo=True, opset_version=20, external_data=False)
    return onnx.load(p)


def nets():
    import timm, torchvision
    torch.manual_seed(0)
    return {"convnext_atto": lambda: timm.create_model("convnext_atto", pretrained=False),
            "resnet18": lambda: torchvision.models.resnet18(),
            "mobilenetv3": lambda: torchvision.models.mobilenet_v3_small()}


@pytest.mark.parametrize("name", ["convnext_atto", "resnet18", "mobilenetv3"])
def test_model(name):
    m = export(name, nets()[name]())
    x = np.random.default_rng(0).standard_normal((2, 3, 96, 96)).astype(np.float32)
    ref = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    m2, st = rewrite(m)
    got = Engine(build(m2))(x)[0]
    cos = float((ref * got).sum() / np.linalg.norm(ref) / np.linalg.norm(got))
    print(name, st, f"cos {cos:.6f}")
    assert cos > 0.9999, cos
    if name == "convnext_atto":
        # 12 blocks: every depthwise is a plugin; left: the stem input (3 channels, cheaper to keep) and two [N, C, 1, 1] ones in the head
        assert st["plugin nodes"] == 12 and st["graph transposes removed"] >= 30 and st["transposes after"] <= 4, st
    else:
        assert st.get("plugin nodes", 0) == 0 and st.get("transposes after", 0) == 0, st
