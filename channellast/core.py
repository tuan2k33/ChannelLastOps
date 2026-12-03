"""Layout rewrite of an ONNX graph: feature maps (rank 3-5: [N, C, *spatial]) are stored either as in the original graph ("orig", L=0) or
channels-last (L=1: physical = Transpose(logical, perm(rank)) = [N, *spatial, C]). Ops ONNX fixes to NCHW (Conv, pools, norms, DepthToSpace, GridSample, RoiAlign...) are lowered to
NHWC versions (standard ops where possible, else an NHWC plugin, see the group modules); layout-free ops (elementwise, Concat, Slice,
Reduce, Resize, Q/DQ...) follow their inputs with axes remapped; existing Transposes are recomputed and vanish when they become identity.

Layout choice: tensors joined by layout-free ops or by a lowerable op form one component; each component is all-orig or all-NHWC,
chosen to minimise the bytes moved by transposes (graph inputs/outputs, ops that need the original layout such as Reshape, MatMul or a
last-axis LayerNorm, and the graph's own Transposes). An all-conv network therefore stays as it is (TensorRT already runs it channels-last);
a ConvNeXt-like one, with transposes around its depthwise convs, goes NHWC end to end."""
from collections import defaultdict

import numpy as np, onnx
from onnx import TensorProto, helper, numpy_helper

RANKS = (3, 4, 5)     # 1D, 2D, 3D feature maps
P = (0, 2, 3, 1)      # rank 4: physical NHWC = Transpose(logical NCHW, P)
PINV = (0, 3, 1, 2)   # rank 4: logical = Transpose(physical, PINV)
NP = {TensorProto.FLOAT: np.float32, TensorProto.FLOAT16: np.float16, TensorProto.DOUBLE: np.float64, TensorProto.BFLOAT16: np.float32,
      TensorProto.INT64: np.int64, TensorProto.INT32: np.int32, TensorProto.INT8: np.int8, TensorProto.UINT8: np.uint8, TensorProto.BOOL: np.bool_}


def perm(r):
    """Channels-last permutation of a rank-r [N, C, *spatial] tensor."""
    return (0,) + tuple(range(2, r)) + (1,)


def pinv(r):
    """Inverse of perm(r); also: logical axis a sits at physical index pinv(r)[a]."""
    return (0, r - 1) + tuple(range(1, r - 1))


def ax(a, r=4):
    return pinv(r)[a % r]


def compose(a, b):
    """Transpose(Transpose(t, a), b) == Transpose(t, compose(a, b))."""
    return tuple(a[i] for i in b)


class Ctx:
    def __init__(self, model, io="keep", conv="keep", flat=False):
        try:
            model = onnx.shape_inference.infer_shapes(model, data_prop=True)
        except Exception:
            pass
        self.model, self.g, self.io, self.conv_mode, self.flat = model, model.graph, io, conv, flat
        self.opset = next((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), 13)
        self.inits = {i.name: i for i in self.g.initializer}
        self.vi = {}
        for v in list(self.g.value_info) + list(self.g.input) + list(self.g.output):
            t = v.type.tensor_type
            if t.HasField("shape"):
                self.vi[v.name] = ([d.dim_value if d.HasField("dim_value") else None for d in t.shape.dim], t.elem_type)
            elif t.elem_type:
                self.vi.setdefault(v.name, (None, t.elem_type))
        for i in self.g.initializer:
            self.vi[i.name] = (list(i.dims), i.data_type)
        self.prod, self.cons = {}, defaultdict(list)
        for n in self.g.node:
            for o in n.output:
                self.prod[o] = n
            for j, i in enumerate(n.input):
                if i:
                    self.cons[i].append((n, j))
        self.graph_in = {i.name for i in self.g.input} - set(self.inits)
        self.graph_out = [o.name for o in self.g.output]
        self.nodes, self.new_inits, self.phys, self.k, self.uses_plugins = [], [], {}, 0, False
        self.new_vi = []
        self.fused = set()  # ids of original nodes already emitted as part of a lowering (a Q folded into a plugin)
        self.stats = defaultdict(int)

    # ---- facts about the original graph
    def shape(self, t):
        return self.vi.get(t, (None, None))[0]

    def rank(self, t):
        s = self.shape(t)
        if s is None and t in self.prod and self.prod[t].op_type == "Constant":
            c = self.const(t)
            return None if c is None else c.ndim
        return None if s is None else len(s)

    def elem(self, t):
        e = self.vi.get(t, (None, None))[1]
        if e is None and self.const(t) is not None:
            return helper.np_dtype_to_tensor_dtype(self.const(t).dtype)
        return e

    def np_dtype(self, t):
        return NP.get(self.elem(t), np.float32)

    def const(self, t):
        if t in self.inits:
            return numpy_helper.to_array(self.inits[t])
        n = self.prod.get(t)
        if n is not None and n.op_type == "Constant":
            a = n.attribute[0]
            if a.name == "value":
                return numpy_helper.to_array(a.t)
            if a.name in ("value_float", "value_int"):
                return np.array(a.f if a.name == "value_float" else a.i, np.float32 if a.name == "value_float" else np.int64)
            if a.name in ("value_floats", "value_ints"):
                return np.array(a.floats if a.name == "value_floats" else a.ints, np.float32 if a.name == "value_floats" else np.int64)
        return None

    def is4(self, t):
        return bool(t) and self.rank(t) == 4 and self.const(t) is None

    def isL(self, t):
        """A runtime feature map (rank 3-5) whose layout this package chooses."""
        return bool(t) and self.rank(t) in RANKS and self.const(t) is None

    def numel(self, t):
        s = self.shape(t) or [1]
        return float(np.prod([d if d else 1 for d in s]))

    def attr(self, node, name, default=None):
        for a in node.attribute:
            if a.name == name:
                return helper.get_attribute_value(a)
        return default

    def weight(self, t):
        """A weight input: ("f", array) for a constant, ("q", int8 array, scale, zero point, axis) for DequantizeLinear of constants."""
        c = self.const(t)
        if c is not None:
            return ("f", c)
        n = self.prod.get(t)
        if n is not None and n.op_type == "DequantizeLinear":
            q, s = self.const(n.input[0]), self.const(n.input[1])
            z = self.const(n.input[2]) if len(n.input) > 2 and n.input[2] else None
            if q is not None and s is not None and self.attr(n, "block_size", 0) == 0:
                return ("q", q, s, z, self.attr(n, "axis", 1))
        return None

    def qdq_source(self, t):
        """t = DequantizeLinear(QuantizeLinear(src, s, z), s, z), per-tensor: returns (src, Q node, DQ node), else None."""
        dq = self.prod.get(t)
        if dq is None or dq.op_type != "DequantizeLinear":
            return None
        q = self.prod.get(dq.input[0])
        if q is None or q.op_type != "QuantizeLinear" or q.input[1] != dq.input[1]:
            return None
        s = self.const(q.input[1])
        if s is None or s.size != 1:
            return None
        return q.input[0], q, dq

    # ---- building the new graph
    def fresh(self, hint):
        self.k += 1
        return f"{hint}__nhwc{self.k}"

    def init(self, arr, hint):
        name = self.fresh(hint)
        self.new_inits.append(numpy_helper.from_array(np.asarray(arr), name))
        return name

    def add(self, op, inputs, outputs=None, n_out=1, domain="", name=None, **attrs):
        outputs = list(outputs) if outputs is not None else [self.fresh(op) for _ in range(n_out)]
        self.nodes.append(helper.make_node(op, list(inputs), outputs, name=name or self.fresh(op + "_node"), domain=domain, **attrs))
        return outputs[0] if len(outputs) == 1 else outputs

    def i64(self, v, hint="c"):
        return self.init(np.asarray(v, np.int64), hint)

    def dim(self, x, axis):
        """[1] int64 tensor holding dim `axis` of x (physical)."""
        if self.opset >= 15:
            return self.add("Shape", [x], start=axis, end=axis + 1)
        return self.add("Gather", [self.add("Shape", [x]), self.i64([axis])], axis=0)

    def reduce(self, op, x, axes, keepdims=1):
        if self.opset >= 18 or (op == "ReduceSum" and self.opset >= 13):
            return self.add(op, [x, self.i64(axes, "axes")], keepdims=keepdims)
        return self.add(op, [x], axes=list(axes), keepdims=keepdims)

    def wconst(self, w, f, axis, dtype, hint):
        """Weight after the transform f of its array: plain constant (cast to dtype), or DequantizeLinear of the transformed int8 array
        with per-channel scales now on `axis` (the output-channel axis after f)."""
        if w[0] == "f":
            return self.init(f(w[1]).astype(dtype), hint)
        _, q, s, z, _ = w
        ins = [self.init(f(q), hint + "_q"), self.init(s, hint + "_s")] + ([self.init(z, hint + "_z")] if z is not None else [])
        return self.add("DequantizeLinear", ins, **({"axis": axis} if s.size > 1 else {}))

    def float_weight(self, w):
        """Dequantized float32 array of a weight."""
        if w[0] == "f":
            return w[1].astype(np.float32)
        _, q, s, z, axis = w
        shp = [1] * q.ndim
        if s.size > 1:
            shp[axis] = -1
        return (q.astype(np.float32) - (0 if z is None else z.astype(np.float32).reshape(shp))) * s.astype(np.float32).reshape(shp)

    # ---- physical tensors
    def out(self, t, L):
        """Name to write logical t in layout L (graph outputs keep their name only in their I/O layout)."""
        name = t if t not in self.graph_out or L == self.io_layout(t) else self.fresh(t)
        self.phys[(t, L)] = name
        return name

    def io_layout(self, t):
        return 1 if self.io == "nhwc" and self.rank(t) in RANKS else 0

    def get(self, t, L):
        if not t:
            return t
        if (t, L) in self.phys:
            return self.phys[(t, L)]
        c = self.const(t)
        if c is not None:
            if L == 0:
                return t
            name = self.init(c.transpose(perm(c.ndim)), t)
        else:
            src = self.phys.get((t, 1 - L))
            assert src is not None, f"tensor {t} not produced yet"
            r = self.rank(t)
            name = self.add("Transpose", [src], perm=list(perm(r) if L else pinv(r)))
            self.stats["transposes inserted"] += 1
        self.phys[(t, L)] = name
        return name

    def bcast(self, t, L, r):
        """Operand of an elementwise op whose rank-r operands are in layout L: rank-r runtime -> get; constants of lower rank are
        unsqueezed to rank r then permuted; scalars as they are."""
        if L == 0 or not t:
            return self.get(t, 0) if t else t
        c = self.const(t)
        if c is not None:
            if c.ndim == 0 or c.size == 1 and c.ndim < r:
                return t
            c = c.reshape((1,) * (r - c.ndim) + c.shape)
            return self.init(c.transpose(perm(r)), t)
        if self.rank(t) == r:
            return self.get(t, 1)
        return self.get(t, 0)  # scalar-like runtime tensor (checked by flex.kind)

    def vec(self, t, r):
        """A length-r vector in logical axis order (sizes, scales, repeats, shape) -> physical order."""
        c = self.const(t)
        if c is not None:
            return self.init(c[list(perm(r))], t)
        return self.add("Gather", [self.get(t, 0), self.i64(list(perm(r)))], axis=0)

    def axes(self, t, r):
        c = self.const(t)
        return self.i64([ax(int(a), r) for a in c.reshape(-1)], "axes")


class Lower:
    """An op ONNX fixes to channels-first that this package can run channels-last. can(ctx, node) -> bool; emit(ctx, node) writes the
    channels-last version (feature-map inputs `data_in` read with ctx.get(t, 1), outputs `data_out` written with ctx.out(t, 1)).
    Inputs in `fixed` are rank 3-5 tensors that are not feature maps (GridSample's grid) and stay in the original layout."""

    def __init__(self, can, emit, data_in=(0,), data_out=(0,), fixed=()):
        self.can, self.emit, self.data_in, self.data_out, self.fixed = can, emit, data_in, data_out, fixed


def window(ctx, n, k):
    """Strides, dilations and pads (begins, ends) of a conv / pool node with kernel k (tuple), auto_pad resolved; None when SAME_* needs
    a spatial size that is not known."""
    nd = len(k)
    s = tuple(ctx.attr(n, "strides", [1] * nd))
    d = tuple(ctx.attr(n, "dilations", [1] * nd))
    p = list(ctx.attr(n, "pads", [0] * 2 * nd))
    ap = ctx.attr(n, "auto_pad", b"NOTSET")
    ap = ap.decode() if isinstance(ap, bytes) else ap
    if ap in ("SAME_UPPER", "SAME_LOWER"):
        shp = ctx.shape(n.input[0])
        if shp is None or any(v is None for v in shp[2:]):
            return None
        b, e = [], []
        for i, size in enumerate(shp[2:]):
            out = -(-size // s[i])
            tot = max(0, (out - 1) * s[i] + (k[i] - 1) * d[i] + 1 - size)
            lo = tot // 2 if ap == "SAME_UPPER" else tot - tot // 2
            b.append(lo); e.append(tot - lo)
        p = b + e
    elif ap == "VALID":
        p = [0] * 2 * nd
    return s, d, (tuple(p[:nd]), tuple(p[nd:]))
