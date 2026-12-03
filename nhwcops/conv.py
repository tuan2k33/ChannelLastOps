"""Conv / ConvTranspose on NHWC.
  1x1 (any stride)                  -> [strided Slice] + MatMul over the channel axis
  kernel == stride, no pad (patchify)-> k*k strided Slices + Concat + MatMul (Q/DQ moved after the Concat so the MatMul stays int8)
  depthwise (group == C, any k/stride/pad/dilation) -> plugin nhwc::dwconv
  other group-1 convs               -> Pad + k*k Slices + Concat + MatMul (im2col) only with conv="im2col", else left to TensorRT
  ConvTranspose kernel == stride    -> MatMul + pixel shuffle (Reshape / Transpose of inner axes / Reshape)"""
from typing import List, Tuple, Union

import numpy as np, tensorrt as trt, tensorrt.plugin as trtp

from . import plugin
from .core import Lower

BIG = 2**62


def info(ctx, n):
    if not ctx.is4(n.input[0]):
        return None
    w = ctx.weight(n.input[1])
    if w is None or w[1].ndim != 4:
        return None
    co, cig, kh, kw = w[1].shape
    a = dict(group=ctx.attr(n, "group", 1), k=(kh, kw), s=tuple(ctx.attr(n, "strides", [1, 1])), d=tuple(ctx.attr(n, "dilations", [1, 1])),
             p=list(ctx.attr(n, "pads", [0, 0, 0, 0])), w=w, co=co, cig=cig)
    ap = ctx.attr(n, "auto_pad", b"NOTSET")
    ap = ap.decode() if isinstance(ap, bytes) else ap
    if ap in ("SAME_UPPER", "SAME_LOWER"):
        s = ctx.shape(n.input[0])
        if s is None or s[2] is None or s[3] is None:
            return None
        p = []
        for i, size in enumerate(s[2:]):
            out = -(-size // a["s"][i])
            tot = max(0, (out - 1) * a["s"][i] + (a["k"][i] - 1) * a["d"][i] + 1 - size)
            p.append((tot // 2, tot - tot // 2) if ap == "SAME_UPPER" else (tot - tot // 2, tot // 2))
        a["p"] = [p[0][0], p[1][0], p[0][1], p[1][1]]
    elif ap == "VALID":
        a["p"] = [0, 0, 0, 0]
    return a


def conv_kind(ctx, n):
    a = info(ctx, n)
    if a is None:
        return None, None
    nopad = not any(a["p"])
    if a["group"] == 1 and a["k"] == (1, 1) and nopad:
        return "pw", a
    if a["group"] == 1 and a["k"] == a["s"] and nopad and a["d"] == (1, 1):
        return "patch", a
    if a["group"] > 1 and a["group"] == a["co"] and a["cig"] == 1:
        return "dw", a
    if a["group"] == 1 and ctx.conv_mode == "im2col":
        return "im2col", a
    return None, None


def can(ctx, n):
    return conv_kind(ctx, n)[0] is not None


def _bias(ctx, n, y, out):
    if len(n.input) > 2 and n.input[2]:
        return ctx.add("Add", [y, ctx.get(n.input[2], 0)], outputs=[out])
    return ctx.add("Identity", [y], outputs=[out])


def _qdq_input(ctx, n):
    """(source tensor NHWC, (scale, zero point) or None): with a per-tensor Q/DQ in front, data movement (Slice/Concat/Pad) is done
    on the float source and the Q/DQ re-applied after it, so TensorRT still sees DequantizeLinear -> MatMul."""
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


def _matmul(ctx, n, x, f, a):
    """x [..., K] @ weight transformed by f to [K, Co*extra], dtype of the data."""
    dt = ctx.np_dtype(n.input[0])
    return ctx.add("MatMul", [x, ctx.wconst(a["w"], f, 1, dt, n.input[1])])


def _taps(ctx, x, a, ends=None):
    """k*k strided Slices of x [N,H,W,C] (tap (i, j) starts at (i*dh, j*dw)), concatenated on the channel axis in (i, j, c) order."""
    (kh, kw), (sh, sw), (dh, dw) = a["k"], a["s"], a["d"]
    axes, steps = ctx.i64([1, 2]), ctx.i64([sh, sw])
    parts = []
    for i in range(kh):
        for j in range(kw):
            e = ctx.i64([BIG, BIG]) if ends is None else ctx.add("Add", [ends, ctx.i64([i * dh, j * dw])])
            parts.append(ctx.add("Slice", [x, ctx.i64([i * dh, j * dw]), e, axes, steps]))
    return parts[0] if len(parts) == 1 else ctx.add("Concat", parts, axis=-1)


def emit(ctx, n):
    kind, a = conv_kind(ctx, n)
    out = ctx.out(n.output[0], 1)
    (kh, kw), (sh, sw) = a["k"], a["s"]
    if kind == "pw":
        x = ctx.get(n.input[0], 1)
        if (sh, sw) != (1, 1):
            x = ctx.add("Slice", [x, ctx.i64([0, 0]), ctx.i64([BIG, BIG]), ctx.i64([1, 2]), ctx.i64([sh, sw])])
        y = _matmul(ctx, n, x, lambda w: w[:, :, 0, 0].T, a)
    elif kind in ("patch", "im2col"):
        x, sz = _qdq_input(ctx, n)
        pt, pl, pb, pr = a["p"]
        if any(a["p"]):
            x = ctx.add("Pad", [x, ctx.i64([0, pt, pl, 0, 0, pb, pr, 0])])
        # last start + 1 per axis, so every tap yields exactly the output size: (size - k_eff) // s * s + 1
        keff = ctx.i64([(kh - 1) * a["d"][0] + 1, (kw - 1) * a["d"][1] + 1])
        hw = ctx.add("Slice", [ctx.add("Shape", [x]), ctx.i64([1]), ctx.i64([3])])
        st = ctx.i64([sh, sw])
        ends = ctx.add("Add", [ctx.add("Mul", [ctx.add("Div", [ctx.add("Sub", [hw, keff]), st]), st]), ctx.i64([1, 1])])
        x = _requant(ctx, _taps(ctx, x, a, ends), sz)
        y = _matmul(ctx, n, x, lambda w: w.transpose(2, 3, 1, 0).reshape(-1, w.shape[0]), a)
    else:  # dw
        wf = ctx.float_weight(a["w"])[:, 0].transpose(1, 2, 0)  # [kh, kw, C]
        b = ctx.const(n.input[2]).astype(np.float32) if len(n.input) > 2 and n.input[2] else np.zeros(a["co"], np.float32)
        pt, pl, pb, pr = a["p"]
        dh, dw = a["d"]
        x = ctx.get(n.input[0], 1)
        s = ctx.shape(n.input[0]) or [None] * 4
        H, W, C = s[2], s[3], a["co"]
        flat = bool(H and W) and ctx.flat
        if flat:  # [N*H*W, C] at the plugin: a 2D tensor can only be LINEAR, so TensorRT cannot put NHWC8 / CHW32 next to it
            x = ctx.add("Reshape", [x, ctx.i64([-1, C])])
            oh, ow = (H + pt + pb - dh * (kh - 1) - 1) // sh + 1, (W + pl + pr - dw * (kw - 1) - 1) // sw + 1
        y = plugin.node(ctx, "dwconv", [x, ctx.init(wf.astype(np.float32), n.input[1]), ctx.init(b, "bias")], [ctx.fresh("dw") if flat else out],
                        kh=kh, kw=kw, sh=sh, sw=sw, pt=pt, pl=pl, pb=pb, pr=pr, dh=dh, dw=dw, fh=H if flat else 0, fw=W if flat else 0)
        if flat:
            ctx.add("Reshape", [y, ctx.i64([-1, oh, ow, C])], outputs=[out])
        return
    _bias(ctx, n, y, out)


def can_bias_dw(ctx, n):
    if not can(ctx, n):
        return False
    kind, _ = conv_kind(ctx, n)
    return kind != "dw" or len(n.input) < 3 or not n.input[2] or ctx.const(n.input[2]) is not None


# ---- ConvTranspose with kernel == stride: each input pixel writes its own kh x kw output patch
def ct_info(ctx, n):
    if not ctx.is4(n.input[0]) or ctx.attr(n, "group", 1) != 1 or ctx.attr(n, "output_shape") or any(ctx.attr(n, "output_padding", [0, 0])):
        return None
    w = ctx.weight(n.input[1])
    if w is None or w[1].ndim != 4:
        return None
    ci, co, kh, kw = w[1].shape
    if tuple(ctx.attr(n, "strides", [1, 1])) != (kh, kw) or any(ctx.attr(n, "pads", [0] * 4)) or tuple(ctx.attr(n, "dilations", [1, 1])) != (1, 1):
        return None
    ap = ctx.attr(n, "auto_pad", b"NOTSET")
    if (ap.decode() if isinstance(ap, bytes) else ap) not in ("NOTSET", "VALID"):
        return None
    if w[0] == "q" and w[2].size > 1 and w[4] % 4 != 1:
        return None
    return dict(w=w, k=(kh, kw), co=co)


def ct_emit(ctx, n):
    a = ct_info(ctx, n)
    (kh, kw), co, w = a["k"], a["co"], a["w"]
    x = ctx.get(n.input[0], 1)
    f = lambda t: t.transpose(0, 2, 3, 1).reshape(t.shape[0], -1)  # [Ci, (i, j, co)]
    if w[0] == "q" and w[2].size > 1:
        w = ("q", w[1], np.tile(w[2], kh * kw), None if w[3] is None else np.tile(w[3], kh * kw), 1)
    y = ctx.add("MatMul", [x, ctx.wconst(w, f, 1, ctx.np_dtype(n.input[0]), n.input[1])])
    if len(n.input) > 2 and n.input[2]:
        b = ctx.const(n.input[2])
        y = ctx.add("Add", [y, ctx.init(np.tile(b, kh * kw), "bias")])
    y = ctx.add("Reshape", [y, ctx.i64([0, 0, 0, kh, kw, co])])
    y = ctx.add("Transpose", [y], perm=[0, 1, 3, 2, 4, 5])
    nn, hh, ww = (ctx.dim(x, i) for i in range(3))
    shape = ctx.add("Concat", [nn, ctx.add("Mul", [hh, ctx.i64([kh])]), ctx.add("Mul", [ww, ctx.i64([kw])]), ctx.i64([co])], axis=0)
    ctx.add("Reshape", [y, shape], outputs=[ctx.out(n.output[0], 1)])


OPS = {"Conv": Lower(can_bias_dw, emit), "ConvTranspose": Lower(lambda c, n: ct_info(c, n) is not None, ct_emit)}


# ---- plugin nhwc::dwconv: y[n,oh,ow,c] = b[c] + sum_ij x[n, oh*sh-pt+i*dh, ow*sw-pl+j*dw, c] * w[i,j,c]
CUDA = r"""
// a thread = VEC consecutive channels of a TH x TW tile of output pixels; it walks the RH input rows of the tile once, each loaded
// as RW pixels x VEC channels (one VEC-wide load per pixel), and adds every row into the output rows it belongs to.
// consecutive threads = consecutive channel groups (coalesced).
union Pack { VT v; T e[VEC]; };
extern "C" __global__ void __launch_bounds__(256) dwconv(const T* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
        int N, int H, int W, int OH, int OW, T* __restrict__ y) {
    constexpr int CV = C / VEC;
    constexpr int RW = (TW - 1) * SW + (KW - 1) * DW + 1, RH = (TH - 1) * SH + (KH - 1) * DH + 1;
    const int tilesW = (OW + TW - 1) / TW, tilesH = (OH + TH - 1) / TH;
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int cv = t % CV; t /= CV;
    const int twi = t % tilesW; t /= tilesW;
    const int thi = t % tilesH; const int n = t / tilesH;
    if (n >= N) return;
    const int c0 = cv * VEC, oh0 = thi * TH, ow0 = twi * TW, ih0 = oh0 * SH - PT, iw0 = ow0 * SW - PL;
    float acc[TH][TW][VEC];
    #pragma unroll
    for (int v = 0; v < VEC; v++) {
        const float bv = b[c0 + v];
        #pragma unroll
        for (int o = 0; o < TH; o++)
            #pragma unroll
            for (int q = 0; q < TW; q++) acc[o][q][v] = bv;
    }
    const T* xn = x + (size_t)n * H * W * C + c0;
    #pragma unroll
    for (int r = 0; r < RH; r++) {
        const int ih = ih0 + r;
        if (ih < 0 || ih >= H) continue;
        float row[RW][VEC];
        #pragma unroll
        for (int k = 0; k < RW; k++) {
            const int iw = iw0 + k;
            Pack p;
            if (iw >= 0 && iw < W) p.v = *reinterpret_cast<const VT*>(xn + ((size_t)ih * W + iw) * C);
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
                float wv[VEC];
                #pragma unroll
                for (int v = 0; v < VEC; v++) wv[v] = __ldg(w + (i * KW + j) * C + c0 + v);
                #pragma unroll
                for (int q = 0; q < TW; q++)
                    #pragma unroll
                    for (int v = 0; v < VEC; v++) acc[o][q][v] += row[q * SW + j * DW][v] * wv[v];
            }
        }
    }
    #pragma unroll
    for (int o = 0; o < TH; o++) {
        if (oh0 + o >= OH) continue;
        #pragma unroll
        for (int q = 0; q < TW; q++) {
            if (ow0 + q >= OW) continue;
            Pack p;
            #pragma unroll
            for (int v = 0; v < VEC; v++) p.e[v] = (T)acc[o][q][v];
            *reinterpret_cast<VT*>(y + (((size_t)n * OH + oh0 + o) * OW + ow0 + q) * C + c0) = p.v;
        }
    }
}
"""
# tactic -> (TH, TW, VEC): output tile per thread and channels per thread (one VEC-wide load per pixel). 4x4 / 2 channels was the best
# on every ConvNeXt-T stage (RTX 3050 Ti, batch 64: 18 layers 4.7 ms vs 9.4 ms for one channel x 4 pixels per thread); TensorRT times
# the others per layer. Larger tiles spill registers.
TACTICS = {1: (4, 4, 2), 2: (3, 4, 2), 3: (1, 4, 4), 4: (4, 8, 1)}
VT = {2: "unsigned short", 4: "unsigned int", 8: "uint2", 16: "uint4"}


def _config(tactic, C, dt):
    th, tw, vec = TACTICS.get(tactic, TACTICS[1])
    while C % vec:
        vec //= 2
    return th, tw, vec, VT[vec * (2 if dt == trt.float16 else 4)]


def _dims(x, fh, fw):
    """(N, H, W, C) of the input: 4D NHWC, or 2D [N*H*W, C] with H, W fixed (fh, fw)."""
    s = x.shape_expr
    return (s[0], s[1], s[2], s[3]) if not fh else (s[0] // (fh * fw), fh, fw, s[1])


def _out_hw(H, W, kh, kw, sh, sw, pt, pl, pb, pr, dh, dw):
    o = lambda size, k, s, p0, p1, d: (size + (p0 + p1 - d * (k - 1) - 1)) // s + 1
    return o(H, kh, sh, pt, pb, dh), o(W, kw, sw, pl, pr, dw)


@trtp.register("nhwc::dwconv")
def dwconv_desc(x: trtp.TensorDesc, w: trtp.TensorDesc, b: trtp.TensorDesc, kh: int, kw: int, sh: int, sw: int, pt: int, pl: int, pb: int, pr: int,
                dh: int, dw: int, fh: int, fw: int) -> trtp.TensorDesc:
    N, H, W, C = _dims(x, fh, fw)
    if fh:
        oh, ow = _out_hw(fh, fw, kh, kw, sh, sw, pt, pl, pb, pr, dh, dw)
        return trtp.from_shape_expr((N * (oh * ow), C), x.dtype)
    oh, ow = _out_hw(H, W, kh, kw, sh, sw, pt, pl, pb, pr, dh, dw)
    return trtp.from_shape_expr((N, oh, ow, C), x.dtype)


@trtp.autotune("nhwc::dwconv")
def dwconv_tune(x: trtp.TensorDesc, w: trtp.TensorDesc, b: trtp.TensorDesc, outputs: Tuple[trtp.TensorDesc]) -> List[trtp.AutoTuneCombination]:
    return [trtp.AutoTuneCombination("FP16|FP32, FP32|FP32, FP32|FP32, FP16|FP32", "LINEAR", list(TACTICS))]


@trtp.aot_impl("nhwc::dwconv")
def dwconv_aot(x: trtp.TensorDesc, w: trtp.TensorDesc, b: trtp.TensorDesc, kh: int, kw: int, sh: int, sw: int, pt: int, pl: int, pb: int, pr: int,
               dh: int, dw: int, fh: int, fw: int, outputs: Tuple[trtp.TensorDesc], tactic: int
               ) -> Tuple[Union[str, bytes], Union[str, bytes], trtp.KernelLaunchParams, trtp.SymExprs]:
    N, H, W, C = _dims(x, fh, fw)
    C = plugin.const(C)
    th, tw, vec, vt = _config(tactic, C, x.dtype)
    code = plugin.ptx(CUDA, T=plugin.ctype(x.dtype), C=C, KH=kh, KW=kw, SH=sh, SW=sw, PT=pt, PL=pl, DH=dh, DW=dw, TH=th, TW=tw, VEC=vec, VT=vt)
    if fh:
        oh, ow = _out_hw(fh, fw, kh, kw, sh, sw, pt, pl, pb, pr, dh, dw)
        grid = N * (-(-oh // th) * -(-ow // tw) * (C // vec))
    else:
        oh, ow = _out_hw(H, W, kh, kw, sh, sw, pt, pl, pb, pr, dh, dw)
        grid = N * trtp.cdiv(oh, th) * trtp.cdiv(ow, tw) * (C // vec)
    p = trtp.KernelLaunchParams()
    p.grid_x = trtp.cdiv(grid, 256)
    p.block_x = 256
    e = trtp.SymIntExprs(5)
    for i, v in enumerate((N, H, W, oh, ow)):
        e[i] = trtp.SymInt32(v)
    return "dwconv", code, p, e
