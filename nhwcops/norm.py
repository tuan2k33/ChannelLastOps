"""Normalizations ONNX fixes to the channel axis 1, channels-last (1D, 2D, 3D) with standard ops (TensorRT fuses them into one Myelin kernel).
  BatchNormalization (inference)  -> Mul + Add by per-channel constants (last axis)
  InstanceNormalization           -> mean / variance over the spatial axes per channel
  GroupNormalization (opset 18/21)-> Reshape [N, *S, G, C/G], mean / variance over S and C/G, Reshape back, per-channel affine
LRN is left to TensorRT."""
import numpy as np

from .core import Lower


def bn_can(ctx, n):
    return ctx.isL(n.input[0]) and len([o for o in n.output if o]) == 1 and not ctx.attr(n, "training_mode", 0) \
        and all(ctx.const(t) is not None for t in n.input[1:5])


def bn_emit(ctx, n):
    sc, b, m, v = (ctx.const(t).astype(np.float64) for t in n.input[1:5])
    a = sc / np.sqrt(v + ctx.attr(n, "epsilon", 1e-5))
    dt = ctx.np_dtype(n.input[0])
    y = ctx.add("Mul", [ctx.get(n.input[0], 1), ctx.init(a.astype(dt), "bn_scale")])
    ctx.add("Add", [y, ctx.init((b - m * a).astype(dt), "bn_shift")], outputs=[ctx.out(n.output[0], 1)])


def _normalize(ctx, x, axes, eps, dt):
    """(x - mean) / sqrt(var + eps) over axes, statistics in the data type (as TensorRT's own normalization)."""
    d = ctx.add("Sub", [x, ctx.reduce("ReduceMean", x, axes, 1)])
    var = ctx.reduce("ReduceMean", ctx.add("Mul", [d, d]), axes, 1)
    return ctx.add("Div", [d, ctx.add("Sqrt", [ctx.add("Add", [var, ctx.init(np.array(eps, dt), "eps")])])])


def in_can(ctx, n):
    return ctx.isL(n.input[0]) and ctx.const(n.input[1]) is not None and ctx.const(n.input[2]) is not None


def in_emit(ctx, n):
    dt = ctx.np_dtype(n.input[0])
    r = ctx.rank(n.input[0])
    y = _normalize(ctx, ctx.get(n.input[0], 1), list(range(1, r - 1)), ctx.attr(n, "epsilon", 1e-5), dt)
    y = ctx.add("Mul", [y, ctx.init(ctx.const(n.input[1]).astype(dt), "in_scale")])
    ctx.add("Add", [y, ctx.init(ctx.const(n.input[2]).astype(dt), "in_bias")], outputs=[ctx.out(n.output[0], 1)])


def gn_can(ctx, n):
    if not ctx.isL(n.input[0]) or ctx.const(n.input[1]) is None or ctx.const(n.input[2]) is None:
        return False
    s = ctx.shape(n.input[0])
    G = ctx.attr(n, "num_groups")
    C = s[1] if s and s[1] else (len(ctx.const(n.input[1])) if ctx.opset >= 21 else None)
    return C is not None and C % G == 0


def gn_emit(ctx, n):
    dt = ctx.np_dtype(n.input[0])
    G = ctx.attr(n, "num_groups")
    s = ctx.shape(n.input[0])
    sc, b = ctx.const(n.input[1]), ctx.const(n.input[2])
    C = s[1] if s and s[1] else len(sc)
    if len(sc) == G and C != G:  # opset 18: one scale / bias per group
        sc, b = np.repeat(sc, C // G), np.repeat(b, C // G)
    x = ctx.get(n.input[0], 1)
    r = ctx.rank(n.input[0])
    y = ctx.add("Reshape", [x, ctx.i64([0] * (r - 1) + [G, C // G])])
    y = _normalize(ctx, y, list(range(1, r - 1)) + [r], ctx.attr(n, "epsilon", 1e-5), dt)
    y = ctx.add("Reshape", [y, ctx.add("Shape", [x])])
    y = ctx.add("Mul", [y, ctx.init(sc.astype(dt), "gn_scale")])
    ctx.add("Add", [y, ctx.init(b.astype(dt), "gn_bias")], outputs=[ctx.out(n.output[0], 1)])


OPS = {"BatchNormalization": Lower(bn_can, bn_emit), "InstanceNormalization": Lower(in_can, in_emit),
       "GroupNormalization": Lower(gn_can, gn_emit)}
