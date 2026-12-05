"""--flat: the channels-last region on 2D [N*spatial, C] tensors (opt level 5).

At opt level 5 Myelin stores its 4D tensors NHWC8-vectorized, taking dim 1 as the channel axis (H on a channels-last tensor), and puts
reformats around LINEAR-only plugins. A 2D tensor can only be LINEAR, so this pass runs every op of the channels-last region that works on
the last axis alone (elementwise, Q/DQ, LayerNorm, Softmax, last-axis Reduce, MatMul by a 2D weight, the dwconv and group_norm plugins)
on [N*spatial, C]: one Reshape into 2D where the region starts and one back to [N, *spatial, C] where an op needs the spatial axes
(patchify Slices, spatial pools, graph outputs). Needs static spatial dims; the batch dim may be dynamic."""
from collections import defaultdict

import numpy as np, onnx
from onnx import helper, numpy_helper

from .core import RANKS
from .flex import BINARY, REDUCE, UNARY

LAST = {"LayerNormalization", "Softmax", "LogSoftmax"}


class UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def flatten(model, seeds, stats):
    """seeds: tensors stored channels-last by the rewrite; only regions that contain one are flattened."""
    m = onnx.shape_inference.infer_shapes(model)
    g = m.graph
    shape = {}
    for v in list(g.value_info) + list(g.input) + list(g.output):
        t = v.type.tensor_type
        if t.HasField("shape"):
            s = [d.dim_value if d.HasField("dim_value") else None for d in t.shape.dim]
            known = lambda s: sum(d is not None for d in s)
            if v.name not in shape or known(s) > known(shape[v.name]):  # a graph output declared [None, ...] keeps the inferred shape
                shape[v.name] = s
    const = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    for n in g.node:
        if n.op_type == "Constant" and n.attribute[0].name == "value":
            const[n.output[0]] = numpy_helper.to_array(n.attribute[0].t)
    attr = lambda n, k, d=None: next((helper.get_attribute_value(a) for a in n.attribute if a.name == k), d)

    def feat(t):
        s = shape.get(t)
        return t and t not in const and s is not None and len(s) in RANKS and all(s[1:])

    def last_only(c, C):
        """Constant operand that only varies along the last axis (or is a scalar)."""
        return c.size == 1 or (c.ndim >= 1 and c.shape[-1] == C and c.size == C)

    def data(n):
        """Feature tensors of n if n can run on [N*spatial, C], else None."""
        outs = [o for o in n.output if o]
        if len(outs) != 1 or not feat(outs[0]):
            return None
        o = outs[0]
        r, C = len(shape[o]), shape[o][-1]
        x = n.input[0]
        if n.domain == "nhwc":
            ok = n.op_type == "dwconv" and not attr(n, "fh") or n.op_type == "group_norm" and not attr(n, "flat")
            return [x, o] if ok and feat(x) else None
        if n.domain not in ("", "ai.onnx"):
            return None
        if n.op_type in ("QuantizeLinear", "DequantizeLinear"):
            s = const.get(n.input[1])
            ok = s is not None and (s.size == 1 or attr(n, "axis", 1) % r == r - 1) and not attr(n, "block_size")
            return [x, o] if ok and feat(x) and shape[x] == shape[o] else None
        if n.op_type in UNARY:
            ok = feat(x) and shape[x] == shape[o] and all(const.get(t) is not None and const[t].size == 1 for t in n.input[1:] if t)
            return [x, o] if ok else None
        if n.op_type in BINARY:
            ts = []
            for t in n.input:
                if feat(t) and shape[t] == shape[o]:
                    ts.append(t)
                elif not (t in const and last_only(const[t], C)):
                    return None
            return ts + [o] if ts else None
        if n.op_type in LAST:
            ok = feat(x) and shape[x] == shape[o] and attr(n, "axis", -1) % r == r - 1
            return [x, o] if ok and len([t for t in n.output if t]) == 1 else None
        if n.op_type in REDUCE:
            axes = attr(n, "axes")
            if len(n.input) > 1 and n.input[1]:
                axes = const[n.input[1]].reshape(-1).tolist() if n.input[1] in const else None
            ok = axes is not None and [a % r for a in axes] == [r - 1] and attr(n, "keepdims", 1)
            return [x, o] if ok and feat(x) else None
        if n.op_type == "MatMul":
            w = n.input[1]
            ok = feat(x) and len(const[w].shape if w in const else shape.get(w) or []) == 2
            return [x, o] if ok else None
        return None

    uf, d = UF(), {}
    for i, n in enumerate(g.node):
        ts = data(n)
        if ts:
            d[i] = ts
            for t in ts:
                uf.union(t, ts[0])
    hot = {uf.find(t) for t in seeds if t in uf.p}
    F = {t for ts in d.values() for t in ts if uf.find(t) in hot}
    if not F:
        return model
    done = {i for i, ts in d.items() if ts[0] in F}
    prod = {o: i for i, n in enumerate(g.node) for o in n.output}
    cons = defaultdict(set)
    for i, n in enumerate(g.node):
        for t in n.input:
            cons[t].add(i)
    outs = {o.name for o in g.output}
    two = {t: t + "__2d" for t in F}
    inits, k = list(g.initializer), [0]

    def i64(v):
        k[0] += 1
        name = f"flat__{k[0]}"
        inits.append(numpy_helper.from_array(np.array(v, np.int64), name))
        return name

    def edges(t):
        """Reshapes between the 4D tensor t and its 2D twin, placed where t is produced."""
        s = shape[t]
        if prod.get(t) not in done:
            stats["flat reshapes"] += 1
            return [helper.make_node("Reshape", [t, i64([-1, s[-1]])], [two[t]])]
        if t in outs or cons[t] - done:
            stats["flat reshapes"] += 1
            return [helper.make_node("Reshape", [two[t], i64([-1, *s[1:]])], [t])]
        return []

    nodes = [r for t in F if t not in prod for r in edges(t)]
    for i, n in enumerate(g.node):
        if i in done:
            new = onnx.NodeProto(); new.CopyFrom(n)
            r = len(shape[d[i][-1]])
            for j, t in enumerate(n.input):
                if t in F:
                    new.input[j] = two[t]
                elif t in const and n.op_type in BINARY and const[t].ndim > 1:
                    k[0] += 1
                    new.input[j] = f"flat__{k[0]}"
                    inits.append(numpy_helper.from_array(const[t].reshape(-1), new.input[j]))
            new.output[0] = two[n.output[0]]
            for a in new.attribute:
                if a.name == "axis" and n.op_type not in BINARY:
                    a.i = -1
                if a.name == "axes":
                    del a.ints[:]; a.ints.append(-1)
            if n.op_type in REDUCE and len(n.input) > 1 and n.input[1]:
                new.input[1] = i64([-1])
            if n.domain == "nhwc":
                s = shape[n.input[0]][1:-1]
                fd, fh, fw = [1] * (3 - len(s)) + s
                for a in new.attribute:
                    if a.name in ("fd", "fh", "fw"):
                        a.i = {"fd": fd, "fh": fh, "fw": fw}[a.name]
                    if a.name == "flat":
                        a.i = 1
            nodes.append(new)
            stats["flat ops"] += 1
        else:
            nodes.append(n)
        nodes += [e for o in n.output if o in F for e in edges(o)]
    del g.node[:]; g.node.extend(nodes)
    del g.initializer[:]; g.initializer.extend(inits)
    del g.value_info[:]
    return m
