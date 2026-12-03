"""Layout-free ops: they run in whatever layout their feature-map inputs come in, with axis attributes / axis inputs / per-axis vectors
remapped when that layout is channels-last. kind() says how an op behaves, emit() writes it in layout L."""
import onnx

from .core import ax, perm

UNARY = {"Relu", "Sigmoid", "Tanh", "Gelu", "Erf", "Sqrt", "Exp", "Log", "Abs", "Neg", "Reciprocal", "Floor", "Ceil", "Round", "Sign",
         "Not", "Identity", "Cast", "LeakyRelu", "Elu", "Selu", "Celu", "HardSigmoid", "HardSwish", "Mish", "Softplus", "Softsign",
         "ThresholdedRelu", "Sin", "Cos", "IsNaN", "IsInf", "Dropout", "Clip", "CastLike", "Swish"}
BINARY = {"Add", "Sub", "Mul", "Div", "Pow", "Max", "Min", "Mean", "Sum", "PRelu", "Where", "Equal", "Greater", "GreaterOrEqual",
          "Less", "LessOrEqual", "And", "Or", "Xor", "Mod", "BitShift"}
REDUCE = {"ReduceMean", "ReduceMax", "ReduceMin", "ReduceSum", "ReduceProd", "ReduceL1", "ReduceL2", "ReduceLogSum", "ReduceLogSumExp",
          "ReduceSumSquare"}
ELEMENTWISE = UNARY | BINARY | {"QuantizeLinear", "DequantizeLinear", "Concat", "Split"}
# inputs kept as they are (scalars, scales, zero points, sizes of splits, starts/ends/steps)
KEEP = {"Clip": {1, 2}, "Dropout": {1, 2}, "CastLike": {1}, "QuantizeLinear": {1, 2}, "DequantizeLinear": {1, 2}, "Split": {1},
        "Slice": {1, 2, 4}, "Pad": {2}}


def data_rank(ctx, n):
    """Rank of the feature-map inputs of n (None if none, or if they disagree)."""
    rs = {ctx.rank(t) for j, t in enumerate(n.input) if j not in KEEP.get(n.op_type, set()) and ctx.isL(t)}
    return rs.pop() if len(rs) == 1 else None


def _order_kept(axes, keepdims, r):
    """With keepdims=0 the result has no feature-map layout; it is the same tensor in both layouts only if the kept axes keep their order."""
    if keepdims:
        return True
    kept = [a for a in range(r) if a not in {x % r for x in axes}]
    return [ax(a, r) for a in kept] == sorted(ax(a, r) for a in kept)


def kind(ctx, n):
    """'flex' (feature-map inputs/outputs share one layout), 'sink' (feature-map input in any layout, output not a feature map),
    or None (needs the original layout)."""
    op = n.op_type
    if n.domain not in ("", "ai.onnx"):
        return None
    r = data_rank(ctx, n)
    if r is None:
        return None
    if op in ("Shape", "Size"):
        return "sink"
    if op in ELEMENTWISE:
        if op in ("QuantizeLinear", "DequantizeLinear") and not ctx.isL(n.input[0]):
            return None
        keep = KEEP.get(op, set())
        for j, t in enumerate(n.input):
            if not t or j in keep or ctx.isL(t) or ctx.const(t) is not None:
                continue
            s = ctx.shape(t)
            if s is None or any(d != 1 for d in s):  # runtime operand that broadcasts over some axis: layout-dependent
                return None
        if any(o and ctx.rank(o) != r for o in n.output[:1 if op == "Dropout" else None]):
            return None
        return "flex"
    if op in ("Softmax", "LogSoftmax", "Hardmax"):
        return "flex" if ctx.opset >= 13 else None
    if op in REDUCE or op in ("ArgMax", "ArgMin"):
        if op in REDUCE:
            axes = ctx.attr(n, "axes")
            if len(n.input) > 1 and n.input[1]:
                c = ctx.const(n.input[1])
                if c is None:
                    return None
                axes = c.reshape(-1).tolist()
            if not axes:
                axes = [] if ctx.attr(n, "noop_with_empty_axes", 0) else list(range(r))
        else:
            axes = [ctx.attr(n, "axis", 0)]
        keep = ctx.attr(n, "keepdims", 1)
        if not _order_kept(axes, keep, r):
            return None
        return "flex" if keep else "sink"
    if op == "Slice":
        if ctx.opset < 10 or (len(n.input) > 3 and n.input[3] and ctx.const(n.input[3]) is None):
            return None
        return "flex"
    if op == "Pad":
        if ctx.opset < 11 or ctx.const(n.input[1]) is None or (len(n.input) > 3 and n.input[3] and ctx.const(n.input[3]) is None):
            return None
        return "flex"
    if op == "Resize":
        roi = ctx.const(n.input[1]) if len(n.input) > 1 and n.input[1] else None
        if ctx.opset < 11 or (roi is not None and roi.size) or (len(n.input) > 1 and n.input[1] and roi is None):
            return None
        return "flex"
    if op in ("Expand", "Tile"):
        return "flex" if ctx.shape(n.input[1]) == [r] else None
    if op in ("LpNormalization", "MeanVarianceNormalization"):
        return "flex"
    return None


def emit(ctx, n, L):
    op = n.op_type
    if L == 0 or op == "Size":
        ins = [ctx.get(t, 0) for t in n.input]
        new = onnx.NodeProto(); new.CopyFrom(n)
        del new.input[:]; new.input.extend(ins)
        del new.output[:]; new.output.extend([ctx.out(o, 0) if o else o for o in n.output])
        ctx.nodes.append(new)
        return
    r = data_rank(ctx, n)
    keep = KEEP.get(op, set())
    ins, attrs = list(n.input), {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
    for j, t in enumerate(ins):
        if not t:
            continue
        if j in keep:
            ins[j] = ctx.get(t, 0)
        elif op in ELEMENTWISE or j == 0:
            ins[j] = ctx.bcast(t, 1, r)
    if op == "Shape":
        start, end = attrs.pop("start", 0), attrs.pop("end", None)
        idx = list(range(r))[start:end]
        full = ctx.add("Shape", [ins[0]])
        ctx.add("Gather", [full, ctx.i64([ax(a, r) for a in idx])], outputs=[ctx.out(n.output[0], 0)], axis=0)
        return
    if op in ("Concat", "Split", "Softmax", "LogSoftmax", "Hardmax", "LpNormalization"):
        attrs["axis"] = ax(attrs.get("axis", -1 if op in ("Softmax", "LogSoftmax", "Hardmax", "LpNormalization") else 0), r)
    if op in ("QuantizeLinear", "DequantizeLinear"):
        s = ctx.const(n.input[1])
        if s is None or s.size > 1:
            attrs["axis"] = ax(attrs.get("axis", 1), r)
    if op in ("ArgMax", "ArgMin"):
        attrs["axis"] = ax(attrs.get("axis", 0), r)
    if op == "MeanVarianceNormalization":
        attrs["axes"] = [ax(a, r) for a in attrs.get("axes", [0, 2, 3])]
    if op in REDUCE:
        if len(ins) > 1 and ins[1]:
            ins[1] = ctx.axes(n.input[1], r)
        elif "axes" in attrs:
            attrs["axes"] = [ax(a, r) for a in attrs["axes"]]
    if op == "Slice":
        if len(ins) > 3 and ins[3]:
            ins[3] = ctx.axes(n.input[3], r)
        else:
            c = ctx.const(n.input[1])
            m = len(c.reshape(-1)) if c is not None else (ctx.shape(n.input[1]) or [r])[0]
            ins = ins[:3] + [ctx.i64([ax(a, r) for a in range(m)], "axes")] + ins[4:]
    if op == "Pad":
        if len(ins) > 3 and ins[3]:
            ins[3] = ctx.axes(n.input[3], r)
        else:
            p = ctx.const(n.input[1]).reshape(-1)
            ins[1] = ctx.i64([p[i] for i in perm(r)] + [p[r + i] for i in perm(r)], "pads")
    if op == "Resize":
        if "axes" in attrs:
            attrs["axes"] = [ax(a, r) for a in attrs["axes"]]
        else:
            for j in (2, 3):
                if len(ins) > j and ins[j]:
                    ins[j] = ctx.vec(n.input[j], r)
    if op in ("Expand", "Tile"):
        ins[1] = ctx.vec(n.input[1], r)
    outs = [ctx.out(o, 1 if ctx.rank(o) == r else 0) if o else o for o in n.output]
    ctx.add(op, ins, outputs=outs, domain=n.domain, name=n.name or None, **attrs)
