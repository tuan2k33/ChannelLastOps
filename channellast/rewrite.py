"""Driver: classify nodes, choose a layout per component, emit the new graph (see core.py for the idea)."""
from collections import defaultdict

import onnx
from onnx import helper

from . import conv, flex, norm, pool, sample, space
from .core import Ctx, compose, perm, pinv
from .flatten import flatten

LOWER = {**conv.OPS, **pool.OPS, **norm.OPS, **space.OPS, **sample.OPS}


class UF:
    def __init__(self):
        self.p = {}

    def find(self, a):
        self.p.setdefault(a, a)
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def t_perm(q, a, b):
    """Physical perm of Transpose(perm q) when its input is in layout a and its output in layout b."""
    r = len(q)
    ident = tuple(range(r))
    return compose(compose(pinv(r) if a else ident, q), perm(r) if b else ident)


def is_ident(q):
    return tuple(q) == tuple(range(len(q)))


def classify(ctx, skip=()):
    kinds, uf = {}, UF()
    for i, n in enumerate(ctx.g.node):
        h = LOWER.get(n.op_type) if n.domain in ("", "ai.onnx") and n.op_type not in skip else None
        if n.op_type == "Constant":
            kinds[i] = ("const",)
        elif h is not None and h.can(ctx, n):
            kinds[i] = ("lower", h)
            ts = [n.input[j] for j in h.data_in if j < len(n.input) and ctx.isL(n.input[j])] + [n.output[j] for j in h.data_out]
            for t in ts:
                uf.union(t, ts[0])
        elif n.op_type == "Transpose" and ctx.isL(n.input[0]) and len(ctx.attr(n, "perm", [])) == ctx.rank(n.input[0]):
            kinds[i] = ("transpose",)
            uf.find(n.input[0]); uf.find(n.output[0])
        else:
            k = flex.kind(ctx, n)
            if k == "flex":
                keep = flex.KEEP.get(n.op_type, set())
                r = flex.data_rank(ctx, n)
                ts = [t for j, t in enumerate(n.input) if j not in keep and ctx.isL(t)] + [o for o in n.output if o and ctx.rank(o) == r]
                for t in ts:
                    uf.union(t, ts[0])
            kinds[i] = (k,) if k else ("opaque",)
    return kinds, uf


def choose(ctx, kinds, uf):
    """Component -> layout (0 orig, 1 NHWC), greedy from all-orig: flip a component when that lowers the bytes moved by transposes."""
    reqs, trans = defaultdict(list), []
    comp = lambda t: uf.find(t)
    for t in ctx.graph_in:
        if ctx.isL(t):
            reqs[comp(t)].append((ctx.io_layout(t), ctx.numel(t)))
    for t in ctx.graph_out:
        if ctx.isL(t):
            reqs[comp(t)].append((ctx.io_layout(t), ctx.numel(t)))
    for i, n in enumerate(ctx.g.node):
        k = kinds[i]
        if k[0] == "opaque":
            for t in list(n.input) + list(n.output):
                if ctx.isL(t):
                    reqs[comp(t)].append((0, ctx.numel(t)))
        elif k[0] == "lower":
            for j in k[1].fixed:
                if j < len(n.input) and ctx.isL(n.input[j]):
                    reqs[comp(n.input[j])].append((0, ctx.numel(n.input[j])))
        elif k[0] == "transpose":
            trans.append((comp(n.input[0]), comp(n.output[0]), tuple(ctx.attr(n, "perm")), ctx.numel(n.input[0])))
    comps = set(reqs) | {a for a, *_ in trans} | {b for _, b, *_ in trans}
    tby = defaultdict(list)
    for e in trans:
        tby[e[0]].append(e); tby[e[1]].append(e)
    lab = {c: 0 for c in comps}

    def cost(c, l):
        s = sum(w for L, w in reqs[c] if L != l)
        for a, b, q, w in tby[c]:
            la, lb = (l if a == c else lab[a]), (l if b == c else lab[b])
            s += w * (not is_ident(t_perm(q, la, lb)))
        return s
    for _ in range(50):
        changed = False
        for c in comps:
            c0, c1 = cost(c, 0), cost(c, 1)
            want = 1 if c1 < c0 else 0 if c0 < c1 else lab[c]
            if want != lab[c]:
                lab[c], changed = want, True
        if not changed:
            break
    return lambda t: lab.get(comp(t), 0) if ctx.isL(t) else 0


def copy(ctx, n):
    new = onnx.NodeProto(); new.CopyFrom(n)
    del new.input[:]; new.input.extend([ctx.get(t, 0) for t in n.input])
    del new.output[:]; new.output.extend([ctx.out(o, 0) if o else o for o in n.output])
    ctx.nodes.append(new)


def rewrite(model, io="keep", conv="keep", skip=(), flat=True):
    """ONNX model -> (NHWC-rewritten model, stats). io: 'keep' (graph inputs/outputs as they were) or 'nhwc' (rank-4 inputs/outputs
    channels-last); conv: 'keep' (dense convs left to TensorRT) or 'im2col'; skip: op types never lowered; flat (default): the
    channels-last region on [N*spatial, C] tensors where the spatial dims are fixed (flatten.py); where they are dynamic it stays 4D."""
    ctx = Ctx(model, io, conv, flat)
    kinds, uf = classify(ctx, skip)
    layout = choose(ctx, kinds, uf)
    for t in ctx.graph_in:
        ctx.phys[(t, ctx.io_layout(t))] = t
    for i, n in enumerate(ctx.g.node):
        k = kinds[i]
        if id(n) in ctx.fused:
            continue
        if k[0] == "lower" and layout(n.output[k[1].data_out[0]]) == 1:
            before = set(ctx.phys)
            k[1].emit(ctx, n)
            for t, L in set(ctx.phys) - before:  # shapes of the new channels-last outputs (plugin outputs are opaque to shape inference)
                if L == 1 and ctx.shape(t) is not None and ctx.elem(t):
                    s = ctx.shape(t)
                    ctx.new_vi.append(helper.make_tensor_value_info(ctx.phys[(t, 1)], ctx.elem(t), [s[i] for i in perm(len(s))]))
            ctx.stats[f"{n.op_type} -> NHWC"] += 1
        elif k[0] == "transpose":
            a = 1 if (n.input[0], 1) in ctx.phys and is_ident(t_perm(tuple(ctx.attr(n, "perm")), 1, layout(n.output[0]))) \
                else 0 if (n.input[0], 0) in ctx.phys else 1
            b = layout(n.output[0])
            q = t_perm(tuple(ctx.attr(n, "perm")), a, b)
            src = ctx.get(n.input[0], a)
            if is_ident(q):
                if n.output[0] in ctx.graph_out and b == ctx.io_layout(n.output[0]):
                    ctx.add("Identity", [src], outputs=[n.output[0]])
                    ctx.phys[(n.output[0], b)] = n.output[0]
                else:
                    ctx.phys[(n.output[0], b)] = src
                ctx.stats["graph transposes removed"] += 1
            else:
                ctx.add("Transpose", [src], outputs=[ctx.out(n.output[0], b)], perm=list(q), name=n.name or None)
        elif k[0] in ("flex", "sink"):
            data = [t for t in n.input if ctx.isL(t)]
            flex.emit(ctx, n, layout(data[0]))
        else:
            copy(ctx, n)
    for t in ctx.graph_out:
        L = ctx.io_layout(t)
        if ctx.phys.get((t, L)) != t:
            src = ctx.phys.get((t, L))
            if src is not None:
                ctx.add("Identity", [src], outputs=[t])
            else:
                r = ctx.rank(t)
                ctx.add("Transpose", [ctx.phys[(t, 1 - L)]], outputs=[t], perm=list(perm(r) if L else pinv(r)))
    out = finish(ctx)
    if flat:
        out = flatten(out, {v for (t, L), v in ctx.phys.items() if L == 1}, ctx.stats)
    return out, dict(ctx.stats)


def finish(ctx):
    g, m = ctx.g, ctx.model
    need, keep = set(ctx.graph_out), []
    for n in reversed(ctx.nodes):
        if any(o in need for o in n.output):
            keep.append(n)
            need.update(t for t in n.input if t)
    keep.reverse()
    inits = [i for i in list(g.initializer) + ctx.new_inits if i.name in need]
    inputs = []
    for v in g.input:
        if v.name in ctx.inits and v.name not in need:
            continue
        v2 = onnx.ValueInfoProto(); v2.CopyFrom(v)
        if ctx.io_layout(v.name) == 1:
            d = list(v.type.tensor_type.shape.dim)
            del v2.type.tensor_type.shape.dim[:]
            v2.type.tensor_type.shape.dim.extend([d[i] for i in perm(len(d))])
        inputs.append(v2)
    outputs = []
    for v in g.output:
        v2 = onnx.ValueInfoProto(); v2.CopyFrom(v)
        if ctx.io_layout(v.name) == 1:
            d = list(v.type.tensor_type.shape.dim)
            del v2.type.tensor_type.shape.dim[:]
            v2.type.tensor_type.shape.dim.extend([d[i] for i in perm(len(d))])
        outputs.append(v2)
    made = {o for n in keep for o in n.output}
    ng = helper.make_graph(keep, g.name, inputs, outputs, inits, value_info=[v for v in ctx.new_vi if v.name in made])
    ops = [o for o in m.opset_import if o.domain != "nhwc"]
    if ctx.uses_plugins:
        ops.append(helper.make_opsetid("nhwc", 1))
    out = helper.make_model(ng, opset_imports=ops, ir_version=m.ir_version, producer_name="channellast")
    for p in m.metadata_props:
        out.metadata_props.add(key=p.key, value=p.value)
    ctx.stats["transposes before"] = sum(n.op_type == "Transpose" for n in g.node)
    ctx.stats["transposes after"] = sum(n.op_type == "Transpose" for n in keep)
    ctx.stats["plugin nodes"] = sum(n.domain == "nhwc" for n in keep)
    return out
