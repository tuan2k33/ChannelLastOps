"""Conv / ConvTranspose (1D, 2D, 3D) channels-last.
  1x1 (any stride)                  -> [strided Slice] + MatMul over the channel axis; with a Q/DQ input and --no-flat: Reshape
                                       to [N*S, C, 1, 1] + Q/DQ + Conv 1x1 + Reshape back (TensorRT's own INT8 conv)
  kernel == stride, no pad (patchify)-> prod(k) strided Slices + Concat + MatMul
  depthwise (group == C, any kernel / stride / pad / dilation) -> plugin nhwc::dwconv
  other group-1 convs               -> left to TensorRT (an im2col MatMul was 2.8x slower: the im2col tensor is k*k times the input)
  ConvTranspose kernel == stride    -> MatMul + pixel shuffle (Reshape / Transpose of inner axes / Reshape)
INT8: a per-tensor Q/DQ in front of a Slice/Concat/Reshape is re-applied after it (TensorRT then still sees DequantizeLinear -> Conv or
MatMul). When act scale x weight scale falls in the FP16 subnormal range (TensorRT multiplies the two in FP16, its own NCHW conv
included: ~25% error) the weight scales are raised by 2^n and the output multiplied by 2^-n. The depthwise plugin reads INT8 when its input is a
per-tensor symmetric Q/DQ (the scale folded into the weights) and writes INT8 when its only consumer is one (the Q folded into the store)."""
import itertools
from typing import List, Tuple, Union

import numpy as np, tensorrt as trt, tensorrt.plugin as trtp

from onnx import TensorProto

from . import plugin
from .core import RANKS, Lower, window

BIG = 2**62
FP16_NORMAL = 6.2e-5


def info(ctx, n):
    if not ctx.isL(n.input[0]):
        return None
    w = ctx.weight(n.input[1])
    if w is None or w[1].ndim != ctx.rank(n.input[0]):
        return None
    co, cig, *k = w[1].shape
    win = window(ctx, n, tuple(k))
    if win is None:
        return None
    s, d, p = win
    return dict(group=ctx.attr(n, "group", 1), k=tuple(k), s=s, d=d, p=p, w=w, co=co, cig=cig, nd=len(k))


def conv_kind(ctx, n):
    a = info(ctx, n)
    if a is None:
        return None, None
    nopad = not any(a["p"][0] + a["p"][1])
    ones = (1,) * a["nd"]
    if a["group"] == 1 and a["k"] == ones and nopad:
        return "pw", a
    if a["group"] == 1 and a["k"] == a["s"] and nopad and a["d"] == ones:
        return "patch", a
    if a["group"] > 1 and a["group"] == a["co"] and a["cig"] == 1 and a["nd"] <= 3:
        b = n.input[2] if len(n.input) > 2 else ""
        return ("dw", a) if not b or ctx.const(b) is not None else (None, None)
    return None, None


def can(ctx, n):
    return conv_kind(ctx, n)[0] is not None


def _qdq_input(ctx, n):
    """(source tensor channels-last, (scale, zero point) or None): with a per-tensor Q/DQ in front, data movement (Slice/Concat/Pad)
    is done on the float source and the Q/DQ re-applied after it."""
    q = ctx.qdq_source(n.input[0])
    if q is None:
        return ctx.get(n.input[0], 1), None
    src, qn, _ = q
    return ctx.get(src, 1), (ctx.get(qn.input[1], 0), ctx.get(qn.input[2], 0) if len(qn.input) > 2 else "")


def _requant(ctx, x, sz):
    if sz is None:
        return x
    s, z = sz
    return ctx.add("DequantizeLinear", [ctx.add("QuantizeLinear", [x, s] + ([z] if z else [])), s] + ([z] if z else []))


def _act_scale(ctx, n, sz):
    """Per-tensor activation scale of the conv input (FP16 only), for the subnormal check."""
    if sz is not None:
        s = ctx.const(sz[0])
    else:
        dq = ctx.prod.get(n.input[0])
        s = ctx.const(dq.input[1]) if dq is not None and dq.op_type == "DequantizeLinear" else None
    return float(s) if s is not None and s.size == 1 and s.dtype == np.float16 else None


def _shift(ctx, n, w, act_s):
    """(weight, n): weight scales x 2^n when act scale x weight scale falls in the FP16 subnormal range, else n = 0."""
    if w[0] == "q" and act_s is not None and w[2].size >= 1:
        lo = float(np.min(w[2].astype(np.float32))) * act_s
        if 0 < lo < FP16_NORMAL:
            sh = int(np.ceil(np.log2(FP16_NORMAL / lo)))
            ctx.stats["INT8 scales unsubnormalized"] += 1
            return ("q", w[1], (w[2].astype(np.float32) * 2.0 ** sh).astype(w[2].dtype), w[3], w[4]), sh
    return w, 0


def _unshift(ctx, n, y, sh):
    return ctx.add("Mul", [y, ctx.init(np.array(2.0 ** -sh, ctx.np_dtype(n.input[0])), "unshift")]) if sh else y


def _matmul(ctx, n, x, f, a, act_s=None):
    """x [..., K] @ (weight transformed by f to [K, Co])."""
    w, sh = _shift(ctx, n, a["w"], act_s)
    return _unshift(ctx, n, ctx.add("MatMul", [x, ctx.wconst(w, f, 1, ctx.np_dtype(n.input[0]), n.input[1])]), sh)


def _bias(ctx, n, y, out):
    if len(n.input) > 2 and n.input[2]:
        return ctx.add("Add", [y, ctx.get(n.input[2], 0)], outputs=[out])
    return ctx.add("Identity", [y], outputs=[out])


def _taps(ctx, x, a, ends):
    """prod(k) strided Slices of x [N, *S, C] (tap t starts at t), concatenated on the channel axis in (taps..., c) order."""
    nd = a["nd"]
    axes, steps = ctx.i64(list(range(1, nd + 1))), ctx.i64(list(a["s"]))
    parts = []
    for tap in itertools.product(*(range(k) for k in a["k"])):
        parts.append(ctx.add("Slice", [x, ctx.i64(list(tap)), ctx.add("Add", [ends, ctx.i64(list(tap))]), axes, steps]))
    return parts[0] if len(parts) == 1 else ctx.add("Concat", parts, axis=-1)


def emit(ctx, n):
    kind, a = conv_kind(ctx, n)
    out, nd = ctx.out(n.output[0], 1), a["nd"]
    if kind == "dw":
        return _emit_dw(ctx, n, a, out)
    x, sz = _qdq_input(ctx, n)
    if kind == "pw":
        if a["s"] != (1,) * nd:
            x = ctx.add("Slice", [x, ctx.i64([0] * nd), ctx.i64([BIG] * nd), ctx.i64(list(range(1, nd + 1))), ctx.i64(list(a["s"]))])
        if sz is not None and not ctx.flat:
            return _conv1x1(ctx, n, x, sz, a, out)
        f = lambda w: w.reshape(w.shape[0], w.shape[1]).T
        return _bias(ctx, n, _matmul(ctx, n, _requant(ctx, x, sz), f, a, _act_scale(ctx, n, sz)), out)
    # patch: last tap start + 1 per axis, so every tap yields exactly the output size: (size - k) // s * s + 1
    keff = ctx.i64(list(a["k"]))
    size = ctx.add("Slice", [ctx.add("Shape", [x]), ctx.i64([1]), ctx.i64([nd + 1])])
    st = ctx.i64(list(a["s"]))
    ends = ctx.add("Add", [ctx.add("Mul", [ctx.add("Div", [ctx.add("Sub", [size, keff]), st]), st]), ctx.i64([1] * nd)])
    x = _taps(ctx, x, a, ends)
    f = lambda w: w.transpose(*range(2, w.ndim), 1, 0).reshape(-1, w.shape[0])
    x = _requant(ctx, x, sz)
    _bias(ctx, n, _matmul(ctx, n, x, f, a, _act_scale(ctx, n, sz)), out)


def _conv1x1(ctx, n, x, sz, a, out):
    """INT8 1x1: x [N, *S, K] has the memory of an NCHW [N*S, K, 1, 1], so Reshape -> Q/DQ -> standard Conv 1x1 -> Reshape back runs
    as TensorRT's own INT8 conv: 1.1-1.4x the original op at 256->64 @56, batch 64, error 2.5x TensorRT's NCHW conv (MatMul: 0.86x, 4x).
    The bias is an Add after the Reshape back (1.41 vs 1.77 ms inside the Conv). Not with --flat: TensorRT 11.5 fails to build (opt
    level 3, fusePattern assertion) when the Conv's [M, Co, 1, 1] output reaches a 2D elementwise op, whatever the bias / Reshape / 1D
    form. FP16 keeps MatMul (equal flat, faster on a whole ConvNeXt-atto: 13.0-14.2 vs 15.2-16.4 ms)."""
    co = a["co"]
    y = _requant(ctx, ctx.add("Reshape", [x, ctx.i64([-1, a["cig"], 1, 1])]), sz)
    w, sh = _shift(ctx, n, a["w"], _act_scale(ctx, n, sz))
    y = ctx.add("Conv", [y, ctx.wconst(w, lambda t: t.reshape(co, -1, 1, 1), 0, ctx.np_dtype(n.input[0]), n.input[1])], kernel_shape=[1, 1])
    sp = (ctx.shape(n.output[0]) or [None] * (a["nd"] + 2))[2:]
    if all(isinstance(d, int) and d > 0 for d in sp):
        shape = ctx.i64([-1, *sp, co])
    else:
        shape = ctx.add("Concat", [ctx.add("Shape", [x], end=-1), ctx.i64([co])], axis=0)
    _bias(ctx, n, _unshift(ctx, n, ctx.add("Reshape", [y, shape]), sh), out)


def _int8_q(ctx, q, dq=None):
    """Scale of a per-tensor symmetric INT8 QuantizeLinear (and its DequantizeLinear), else None."""
    s = ctx.const(q.input[1])
    if s is None or s.size != 1 or ctx.elem(q.output[0]) != TensorProto.INT8:
        return None
    for nd in (q, dq):
        if nd is not None and len(nd.input) > 2 and nd.input[2]:
            z = ctx.const(nd.input[2])
            if z is None or np.any(z):
                return None
    return float(s)


def _emit_dw(ctx, n, a, out):
    nd, C = a["nd"], a["co"]
    pad3 = lambda v, fill: (fill,) * (3 - nd) + tuple(v)
    k, s, d = pad3(a["k"], 1), pad3(a["s"], 1), pad3(a["d"], 1)
    b, e = pad3(a["p"][0], 0), pad3(a["p"][1], 0)
    wf = np.moveaxis(ctx.float_weight(a["w"])[:, 0], 0, -1).reshape(*k, C)   # [kd, kh, kw, C]
    bias = ctx.const(n.input[2]).astype(np.float32) if len(n.input) > 2 and n.input[2] else np.zeros(C, np.float32)
    ot, qo = 0, 0.0  # output type: 0 as the input, 1 FP16, 2 FP32, 3 INT8 (scale qo)
    src = ctx.qdq_source(n.input[0])
    qi = _int8_q(ctx, src[1], src[2]) if src else None
    if qi is not None:  # read the INT8 tensor, the scale goes into the weights
        x = ctx.get(src[1].output[0], 1)
        wf = wf * qi
        ot = {TensorProto.FLOAT16: 1, TensorProto.FLOAT: 2}.get(ctx.elem(n.input[0]), 1)
    else:
        x = ctx.get(n.input[0], 1)
    cs = ctx.cons.get(n.output[0], [])
    if len(cs) == 1 and cs[0][0].op_type == "QuantizeLinear" and cs[0][1] == 0 and n.output[0] not in ctx.graph_out:
        qn = cs[0][0]
        so = _int8_q(ctx, qn)
        if so is not None:  # write INT8: the Q is done in the store and not emitted
            ctx.fused.add(id(qn))
            out, ot, qo = ctx.out(qn.output[0], 1), 3, 1.0 / so
            ctx.stats["Q folded into dwconv"] += 1
    if qi is not None:
        ctx.stats["DQ folded into dwconv"] += 1
    plugin.node(ctx, "dwconv", [x, ctx.init(wf.astype(np.float32), n.input[1]), ctx.init(bias, "bias")], [out],
                nd=nd, kd=k[0], kh=k[1], kw=k[2], sd=s[0], sh=s[1], sw=s[2], pd0=b[0], ph0=b[1], pw0=b[2], pd1=e[0], ph1=e[1], pw1=e[2],
                dd=d[0], dh=d[1], dw=d[2], fd=0, fh=0, fw=0, ot=ot, qo=qo)  # fd, fh, fw: set by flatten.py for [N*D*H*W, C] I/O


# ---- ConvTranspose with kernel == stride: each input pixel writes its own k-patch
def ct_info(ctx, n):
    if not ctx.isL(n.input[0]) or ctx.attr(n, "group", 1) != 1 or ctx.attr(n, "output_shape"):
        return None
    w = ctx.weight(n.input[1])
    if w is None or w[1].ndim != ctx.rank(n.input[0]):
        return None
    ci, co, *k = w[1].shape
    nd = len(k)
    if tuple(ctx.attr(n, "strides", [1] * nd)) != tuple(k) or any(ctx.attr(n, "pads", [0] * 2 * nd)) \
            or tuple(ctx.attr(n, "dilations", [1] * nd)) != (1,) * nd or any(ctx.attr(n, "output_padding", [0] * nd)):
        return None
    ap = ctx.attr(n, "auto_pad", b"NOTSET")
    if (ap.decode() if isinstance(ap, bytes) else ap) not in ("NOTSET", "VALID"):
        return None
    if w[0] == "q" and w[2].size > 1 and w[4] % w[1].ndim != 1:
        return None
    return dict(w=w, k=tuple(k), co=co, nd=nd)


def ct_emit(ctx, n):
    a = ct_info(ctx, n)
    k, co, w, nd = a["k"], a["co"], a["w"], a["nd"]
    kk = int(np.prod(k))
    x = ctx.get(n.input[0], 1)
    f = lambda t: t.transpose(0, *range(2, t.ndim), 1).reshape(t.shape[0], -1)  # [Ci, (taps..., co)]
    if w[0] == "q" and w[2].size > 1:
        w = ("q", w[1], np.tile(w[2], kk), None if w[3] is None else np.tile(w[3], kk), 1)
    y = ctx.add("MatMul", [x, ctx.wconst(w, f, 1, ctx.np_dtype(n.input[0]), n.input[1])])
    if len(n.input) > 2 and n.input[2]:
        y = ctx.add("Add", [y, ctx.init(np.tile(ctx.const(n.input[2]), kk), "bias")])
    y = ctx.add("Reshape", [y, ctx.i64([0] * (nd + 1) + list(k) + [co])])           # [N, S1..Snd, k1..knd, Co]
    y = ctx.add("Transpose", [y], perm=[0] + [v for i in range(nd) for v in (1 + i, 1 + nd + i)] + [2 * nd + 1])  # [N, S1, k1, ..., Co]
    dims = [ctx.dim(x, 0)] + [ctx.add("Mul", [ctx.dim(x, 1 + i), ctx.i64([k[i]])]) for i in range(nd)] + [ctx.i64([co])]
    ctx.add("Reshape", [y, ctx.add("Concat", dims, axis=0)], outputs=[ctx.out(n.output[0], 1)])


OPS = {"Conv": Lower(can, emit), "ConvTranspose": Lower(lambda c, n: ct_info(c, n) is not None, ct_emit)}


# ---- plugin nhwc::dwconv: y[n,od,oh,ow,c] = b[c] + sum_{a,i,j} x[n, od*sd-pd+a*dd, oh*sh-ph+i*dh, ow*sw-pw+j*dw, c] * w[a,i,j,c]
# 1D / 2D run as 3D with D (and H) = 1: the extra loops are compile-time single iterations.
CUDA = r"""
// a thread = VEC consecutive channels of a TH x TW tile of output pixels (one output depth); for every filter depth it walks the RH
// input rows of the tile once, each loaded as RW pixels x VEC channels (one VEC-wide load per pixel), and adds every row into the
// output rows it belongs to. Consecutive threads = consecutive channel groups (coalesced).
// H2 (FP16 input, 2 channels a thread): half2 math, each input row's KW taps summed in half2 and added to an FP32 accumulator.
template <typename E, typename V> union Pack { V v; E e[VEC]; };
__device__ __forceinline__ TO store(float a) {
#if OUT_I8
    return (TO)fminf(fmaxf(rintf(a * QO), -128.f), 127.f);  // QuantizeLinear: round half to even, saturate
#else
    return (TO)a;
#endif
}
#if H2
extern "C" __global__ void __launch_bounds__(256) dwconv(const T* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
        int N, int D, int H, int W, int OD, int OH, int OW, TO* __restrict__ y) {
    constexpr int CV = C / 2;
    constexpr int RW = (TW - 1) * SW + (KW - 1) * DW + 1, RH = (TH - 1) * SH + (KH - 1) * DH + 1;
    const int tilesW = (OW + TW - 1) / TW, tilesH = (OH + TH - 1) / TH;
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int cv = t % CV; t /= CV;
    const int twi = t % tilesW; t /= tilesW;
    const int thi = t % tilesH; t /= tilesH;
    const int od = t % OD; const int n = t / OD;
    if (n >= N) return;
    const int c0 = cv * 2, oh0 = thi * TH, ow0 = twi * TW, ih0 = oh0 * SH - PH, iw0 = ow0 * SW - PW;
    float2 acc[TH][TW];
    const float2 bv = *reinterpret_cast<const float2*>(b + c0);
    #pragma unroll
    for (int o = 0; o < TH; o++)
        #pragma unroll
        for (int q = 0; q < TW; q++) acc[o][q] = bv;
    #pragma unroll
    for (int a = 0; a < KD; a++) {
        const int id = od * SD - PD + a * DD;
        if (id < 0 || id >= D) continue;
        const T* xp = x + ((size_t)n * D + id) * H * W * C + c0;
        #pragma unroll
        for (int r = 0; r < RH; r++) {
            const int ih = ih0 + r;
            if (ih < 0 || ih >= H) continue;
            __half2 row[RW];
            #pragma unroll
            for (int k = 0; k < RW; k++) {
                const int iw = iw0 + k;
                row[k] = (iw >= 0 && iw < W) ? *reinterpret_cast<const __half2*>(xp + ((size_t)ih * W + iw) * C) : __float2half2_rn(0.f);
            }
            #pragma unroll
            for (int o = 0; o < TH; o++) {
                const int di = r - o * SH;
                if (di < 0 || di % DH != 0 || di / DH >= KH) continue;
                const int i = di / DH;
                __half2 part[TW];
                #pragma unroll
                for (int q = 0; q < TW; q++) part[q] = __float2half2_rn(0.f);
                #pragma unroll
                for (int j = 0; j < KW; j++) {
                    const __half2 wv = __float22half2_rn(__ldg(reinterpret_cast<const float2*>(w + ((a * KH + i) * KW + j) * C + c0)));
                    #pragma unroll
                    for (int q = 0; q < TW; q++) part[q] = __hfma2(row[q * SW + j * DW], wv, part[q]);
                }
                #pragma unroll
                for (int q = 0; q < TW; q++) {
                    const float2 f = __half22float2(part[q]);
                    acc[o][q].x += f.x;
                    acc[o][q].y += f.y;
                }
            }
        }
    }
    #pragma unroll
    for (int o = 0; o < TH; o++) {
        if (oh0 + o >= OH) continue;
        #pragma unroll
        for (int q = 0; q < TW; q++) {
            if (ow0 + q >= OW) continue;
            Pack<TO, VTO> p;
            p.e[0] = store(acc[o][q].x);
            p.e[1] = store(acc[o][q].y);
            *reinterpret_cast<VTO*>(y + ((((size_t)n * OD + od) * OH + oh0 + o) * OW + ow0 + q) * C + c0) = p.v;
        }
    }
}
#else
extern "C" __global__ void __launch_bounds__(256) dwconv(const T* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
        int N, int D, int H, int W, int OD, int OH, int OW, TO* __restrict__ y) {
    constexpr int CV = C / VEC;
    constexpr int RW = (TW - 1) * SW + (KW - 1) * DW + 1, RH = (TH - 1) * SH + (KH - 1) * DH + 1;
    const int tilesW = (OW + TW - 1) / TW, tilesH = (OH + TH - 1) / TH;
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int cv = t % CV; t /= CV;
    const int twi = t % tilesW; t /= tilesW;
    const int thi = t % tilesH; t /= tilesH;
    const int od = t % OD; const int n = t / OD;
    if (n >= N) return;
    const int c0 = cv * VEC, oh0 = thi * TH, ow0 = twi * TW, ih0 = oh0 * SH - PH, iw0 = ow0 * SW - PW;
    float acc[TH][TW][VEC];
    #pragma unroll
    for (int v = 0; v < VEC; v++) {
        const float bv = b[c0 + v];
        #pragma unroll
        for (int o = 0; o < TH; o++)
            #pragma unroll
            for (int q = 0; q < TW; q++) acc[o][q][v] = bv;
    }
    #pragma unroll
    for (int a = 0; a < KD; a++) {
        const int id = od * SD - PD + a * DD;
        if (id < 0 || id >= D) continue;
        const T* xp = x + ((size_t)n * D + id) * H * W * C + c0;
        #pragma unroll
        for (int r = 0; r < RH; r++) {
            const int ih = ih0 + r;
            if (ih < 0 || ih >= H) continue;
            float row[RW][VEC];
            #pragma unroll
            for (int k = 0; k < RW; k++) {
                const int iw = iw0 + k;
                Pack<T, VT> p;
                if (iw >= 0 && iw < W) p.v = *reinterpret_cast<const VT*>(xp + ((size_t)ih * W + iw) * C);
                #pragma unroll
                for (int v = 0; v < VEC; v++) row[k][v] = (iw >= 0 && iw < W) ? LD(p.e[v]) : 0.f;
            }
            #pragma unroll
            for (int o = 0; o < TH; o++) {
                const int di = r - o * SH;
                if (di < 0 || di % DH != 0 || di / DH >= KH) continue;
                const int i = di / DH;
                #pragma unroll
                for (int j = 0; j < KW; j++) {
                    Pack<float, WV> wv;
                    wv.v = __ldg(reinterpret_cast<const WV*>(w + ((a * KH + i) * KW + j) * C + c0));
                    #pragma unroll
                    for (int q = 0; q < TW; q++)
                        #pragma unroll
                        for (int v = 0; v < VEC; v++) acc[o][q][v] += row[q * SW + j * DW][v] * wv.e[v];
                }
            }
        }
    }
    #pragma unroll
    for (int o = 0; o < TH; o++) {
        if (oh0 + o >= OH) continue;
        #pragma unroll
        for (int q = 0; q < TW; q++) {
            if (ow0 + q >= OW) continue;
            Pack<TO, VTO> p;
            #pragma unroll
            for (int v = 0; v < VEC; v++) p.e[v] = store(acc[o][q][v]);
            *reinterpret_cast<VTO*>(y + ((((size_t)n * OD + od) * OH + oh0 + o) * OW + ow0 + q) * C + c0) = p.v;
        }
    }
}
#endif
"""
# tactic -> (TH, TW, VEC): output tile per thread and channels per thread; TensorRT times them per layer. Larger tiles spill registers.
# 1D convs use TH = 1. FP16 input with an even channel count runs the half2 kernel (H2_TACTICS, 2 channels a thread): on the 18
# ConvNeXt-T layers at batch 64 (RTX 3050 Ti) 4.7 -> 3.6 ms, 2x8 / 3x8 win the large stages and 1x14 / 2x16 the small ones.
TACTICS = {1: (4, 4, 2), 2: (3, 4, 2), 3: (1, 4, 4), 4: (4, 8, 1)}
H2_TACTICS = {1: (2, 8, 2), 2: (3, 8, 2), 3: (1, 14, 2), 4: (2, 16, 2)}
VT, SIZE = plugin.VT, plugin.SIZE
WV = {1: "float", 2: "float2", 4: "float4"}
OT = {1: trt.float16, 2: trt.float32, 3: trt.int8}


def _config(tactic, C, dt, odt, oned):
    h2 = dt == trt.float16 and C % 2 == 0
    th, tw, vec = (H2_TACTICS if h2 else TACTICS).get(tactic, (H2_TACTICS if h2 else TACTICS)[1])
    if oned:
        th, tw = 1, th * tw
    while C % vec:
        vec //= 2
    return th, tw, vec, VT[vec * SIZE[dt]], VT[vec * SIZE[odt]], h2


def _dims(x, nd, fd, fh, fw):
    """(N, D, H, W, C) of the input: [N, *spatial, C] with missing leading spatial dims = 1, or 2D [N*D*H*W, C] with fixed D, H, W."""
    s = x.shape_expr
    if fh:
        return s[0] // (fd * fh * fw), fd, fh, fw, s[1]
    sp = [s[1 + i] for i in range(nd)]
    return (s[0], *([1] * (3 - nd)), *sp, s[nd + 1])


def _out(size, k, s, p0, p1, d):
    if isinstance(size, int):
        return (size + p0 + p1 - d * (k - 1) - 1) // s + 1
    return (size + (p0 + p1 - d * (k - 1) - 1)) // s + 1


def _out3(D, H, W, kd, kh, kw, sd, sh, sw, pd0, ph0, pw0, pd1, ph1, pw1, dd, dh, dw):
    return _out(D, kd, sd, pd0, pd1, dd), _out(H, kh, sh, ph0, ph1, dh), _out(W, kw, sw, pw0, pw1, dw)


@trtp.register("nhwc::dwconv")
def dwconv_desc(x: trtp.TensorDesc, w: trtp.TensorDesc, b: trtp.TensorDesc, nd: int, kd: int, kh: int, kw: int, sd: int, sh: int, sw: int,
                pd0: int, ph0: int, pw0: int, pd1: int, ph1: int, pw1: int, dd: int, dh: int, dw: int, fd: int, fh: int, fw: int,
                ot: int, qo: float) -> trtp.TensorDesc:
    N, D, H, W, C = _dims(x, nd, fd, fh, fw)
    o = _out3(D, H, W, kd, kh, kw, sd, sh, sw, pd0, ph0, pw0, pd1, ph1, pw1, dd, dh, dw)
    dt = OT.get(ot, x.dtype)
    if fh:
        return trtp.from_shape_expr((plugin.mul(N, *o), C), dt)
    return trtp.from_shape_expr((N, *o[3 - nd:], C), dt)


@trtp.autotune("nhwc::dwconv")
def dwconv_tune(x: trtp.TensorDesc, w: trtp.TensorDesc, b: trtp.TensorDesc, outputs: Tuple[trtp.TensorDesc]) -> List[trtp.AutoTuneCombination]:
    ts = ("FP16", "FP32", "INT8")
    return [trtp.AutoTuneCombination(f"{i}, FP32, FP32, {o}", "LINEAR", list(H2_TACTICS if i == "FP16" else TACTICS)) for i in ts for o in ts]


@trtp.aot_impl("nhwc::dwconv")
def dwconv_aot(x: trtp.TensorDesc, w: trtp.TensorDesc, b: trtp.TensorDesc, nd: int, kd: int, kh: int, kw: int, sd: int, sh: int, sw: int,
               pd0: int, ph0: int, pw0: int, pd1: int, ph1: int, pw1: int, dd: int, dh: int, dw: int, fd: int, fh: int, fw: int,
               ot: int, qo: float, outputs: Tuple[trtp.TensorDesc], tactic: int
               ) -> Tuple[Union[str, bytes], Union[str, bytes], trtp.KernelLaunchParams, trtp.SymExprs]:
    N, D, H, W, C = _dims(x, nd, fd, fh, fw)
    C = plugin.const(C)
    odt = outputs[0].dtype
    th, tw, vec, vt, vto, h2 = _config(tactic, C, x.dtype, odt, nd == 1)
    code = plugin.ptx(CUDA, T=plugin.ctype(x.dtype), TO=plugin.ctype(odt), C=C, KD=kd, KH=kh, KW=kw, SD=sd, SH=sh, SW=sw, PD=pd0, PH=ph0,
                      PW=pw0, DD=dd, DH=dh, DW=dw, TH=th, TW=tw, VEC=vec, VT=vt, VTO=vto, WV=WV[vec], H2=int(h2), OUT_I8=int(odt == trt.int8),
                      QO=f"{float(qo)!r}f")
    od, oh, ow = _out3(D, H, W, kd, kh, kw, sd, sh, sw, pd0, ph0, pw0, pd1, ph1, pw1, dd, dh, dw)
    grid = plugin.mul(N, od, plugin.cdiv(oh, th), plugin.cdiv(ow, tw), C // vec)
    p = trtp.KernelLaunchParams()
    p.grid_x = trtp.cdiv(grid, 256)
    p.block_x = 256
    e = trtp.SymIntExprs(7)
    for i, v in enumerate((N, D, H, W, od, oh, ow)):
        e[i] = trtp.SymInt32(v)
    return "dwconv", code, p, e
