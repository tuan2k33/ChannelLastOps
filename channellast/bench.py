"""Original vs NHWC-rewritten ONNX on TensorRT: GPU time per batch size, output cosine, and where the time goes (trtexec per-kernel profile:
transposes / reformats vs the rest).
    channellast bench timm:convnext_tiny                      # exported FP16, dynamic batch, 224x224 (cache/); original vs rewritten
    channellast bench timm:convnext_tiny --both               # original vs rewritten with --no-flat vs rewritten (flat, the default)
    channellast bench model.onnx --input x --shape 3x224x224  # any ONNX with a dynamic batch axis (shape without the batch)
    channellast bench model.onnx --input image --shape 224x224x3 --dtype uint8   # e.g. an NHWC uint8 image input"""
import argparse, json, re, subprocess
from pathlib import Path

import numpy as np, onnx, torch

from . import rewrite
from .engine import Engine, build

CACHE = Path("cache")  # in the working directory


def export_timm(name):
    import timm
    p = CACHE / f"{name}-fp16.onnx"
    if not p.exists():
        CACHE.mkdir(exist_ok=True)
        net = timm.create_model(name, pretrained=False).eval().cuda().half()
        x = torch.randn(2, 3, 224, 224, device="cuda", dtype=torch.float16)
        torch.onnx.export(net, (x,), p, input_names=["x"], output_names=["y"], dynamo=True, opset_version=20, external_data=False,
                          dynamic_shapes={"x": {0: torch.export.Dim("N", min=1, max=64)}})
    return p


def profile(engine_path, inp, shape):
    js = Path(str(engine_path) + ".profile.json")
    subprocess.run(["trtexec", f"--loadEngine={engine_path}", f"--shapes={inp}:{shape}", "--warmUp=300", "--iterations=50",
                    "--separateProfileRun", f"--exportProfile={js}"], capture_output=True)
    rows = [r for r in json.load(open(js)) if "name" in r]
    move = sum(r["averageMs"] for r in rows if re.search(r"(?i)reformat|transpose|tran[A-Z_]|copy|shuffle", r["name"]))
    return len(rows), move, sum(r["averageMs"] for r in rows)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="channellast bench", description=__doc__.split(chr(10))[0])
    ap.add_argument("model")
    ap.add_argument("--input", default="x")
    ap.add_argument("--shape", default="3x224x224")
    ap.add_argument("--batches", default="1,8,64")
    ap.add_argument("--opt-level", type=int, default=3)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--no-flat", action="store_true", help="the rewrite with --no-flat (channels-last region kept 4D) instead of flat")
    ap.add_argument("--both", action="store_true", help="both rewrites: --no-flat and flat")
    a = ap.parse_args(argv)
    path = export_timm(a.model.split(":", 1)[1]) if a.model.startswith("timm:") else Path(a.model)
    m = onnx.load(path)
    variants = [("original", m)]
    for flat, tag in ((False, "nhwc"), (True, "nhwc-flat")):
        if a.both or flat != a.no_flat:
            m2, st = rewrite(m, flat=flat)
            print(tag, {k: v for k, v in st.items()})
            variants.append((tag, m2))
    rest = tuple(int(v) for v in a.shape.split("x"))
    bs = [int(b) for b in a.batches.split(",")]
    shapes = {a.input: ((1,) + rest, (bs[-1],) + rest, (bs[-1],) + rest)}
    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, (bs[-1],) + rest).astype(a.dtype) if a.dtype == "uint8" else rng.standard_normal((bs[-1],) + rest).astype(a.dtype)
    outs = {}
    CACHE.mkdir(exist_ok=True)
    for tag, model in variants:
        eng_path = CACHE / f"{path.stem}-{tag}-o{a.opt_level}.engine"
        build(model, eng_path, shapes, a.opt_level)
        e = Engine(eng_path)
        outs[tag] = e(x)[0].astype(np.float32).reshape(len(x), -1)
        ms = [e.time(x[:b]) for b in bs]
        k, move, tot = profile(eng_path, a.input, f"{bs[-1]}x" + "x".join(map(str, rest)))
        print(f"{tag:9s} batch {'/'.join(map(str, bs))}: {' / '.join(f'{t:.2f}' for t in ms)} ms | profile at {bs[-1]}: {k} kernels, "
              f"{move:.2f} of {tot:.2f} ms in transposes/reformats/copies", flush=True)
    o = outs["original"]
    for tag in list(outs)[1:]:
        n = outs[tag]
        cos = (o * n).sum(1) / np.linalg.norm(o, axis=1) / np.linalg.norm(n, axis=1)
        print(f"cos(original, {tag}) mean {cos.mean():.5f} min {cos.min():.5f}")


if __name__ == "__main__":
    main()
