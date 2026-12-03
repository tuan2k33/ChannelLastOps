"""Pooling on NHWC.
  GlobalAveragePool / GlobalMaxPool          -> ReduceMean / ReduceMax over H, W
  Max/AveragePool, kernel == stride, no pad  -> crop + Reshape [N, H/k, k, W/k, k, C] + ReduceMax / ReduceMean
  other Max/AveragePool (overlapping, pads, dilation, ceil_mode) -> plugin nhwc::pool2d"""
from typing import Tuple, Union

import tensorrt as trt, tensorrt.plugin as trtp

from . import plugin
from .core import Lower


def glob_emit(ctx, n):
    op = "ReduceMean" if n.op_type == "GlobalAveragePool" else "ReduceMax"
    y = ctx.reduce(op, ctx.get(n.input[0], 1), [1, 2], 1)
    ctx.add("Identity", [y], outputs=[ctx.out(n.output[0], 1)])


def info(ctx, n):
    if not ctx.is4(n.input[0]) or len([o for o in n.output if o]) != 1:
        return None
    k = tuple(ctx.attr(n, "kernel_shape"))
    if len(k) != 2:
        return None
    a = dict(k=k, s=tuple(ctx.attr(n, "strides", [1, 1])), p=list(ctx.attr(n, "pads", [0] * 4)), d=tuple(ctx.attr(n, "dilations", [1, 1])),
             ceil=ctx.attr(n, "ceil_mode", 0), cip=ctx.attr(n, "count_include_pad", 0), max=n.op_type == "MaxPool")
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
    if ctx.np_dtype(n.input[0]).__name__ not in ("float16", "float32"):
        return None
    return a


def emit(ctx, n):
    a = info(ctx, n)
    x, out = ctx.get(n.input[0], 1), ctx.out(n.output[0], 1)
    (kh, kw), (sh, sw) = a["k"], a["s"]
    if a["k"] == a["s"] and not any(a["p"]) and a["d"] == (1, 1) and not a["ceil"]:
        nn, hh, ww, cc = (ctx.dim(x, i) for i in range(4))
        oh, ow = ctx.add("Div", [hh, ctx.i64([kh])]), ctx.add("Div", [ww, ctx.i64([kw])])
        ends = ctx.add("Concat", [ctx.add("Mul", [oh, ctx.i64([kh])]), ctx.add("Mul", [ow, ctx.i64([kw])])], axis=0)
        x = ctx.add("Slice", [x, ctx.i64([0, 0]), ends, ctx.i64([1, 2])])
        x = ctx.add("Reshape", [x, ctx.add("Concat", [nn, oh, ctx.i64([kh]), ow, ctx.i64([kw]), cc], axis=0)])
        y = ctx.reduce("ReduceMax" if a["max"] else "ReduceMean", x, [2, 4], 0)
        ctx.add("Identity", [y], outputs=[out])
        return
    pt, pl, pb, pr = a["p"]
    plugin.node(ctx, "pool2d", [x], [out], kh=kh, kw=kw, sh=sh, sw=sw, pt=pt, pl=pl, pb=pb, pr=pr, dh=a["d"][0], dw=a["d"][1],
                mode=0 if a["max"] else 1, cip=a["cip"], ceil=a["ceil"])


OPS = {"GlobalAveragePool": Lower(lambda c, n: c.is4(n.input[0]), glob_emit), "GlobalMaxPool": Lower(lambda c, n: c.is4(n.input[0]), glob_emit),
       "MaxPool": Lower(lambda c, n: info(c, n) is not None, emit), "AveragePool": Lower(lambda c, n: info(c, n) is not None, emit)}


CUDA = r"""
// a thread = one output element; consecutive threads = consecutive channels (coalesced). MODE 0 max, 1 average.
extern "C" __global__ void __launch_bounds__(256) pool2d(const T* __restrict__ x, int N, int H, int W, int OH, int OW, T* __restrict__ y) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int c = t % C; t /= C;
    const int ow = t % OW; t /= OW;
    const int oh = t % OH; const int n = t / OH;
    if (n >= N) return;
    const int hs = oh * SH - PT, ws = ow * SW - PL;
    const T* xn = x + (size_t)n * H * W * C + c;
    float acc = MODE == 0 ? -__int_as_float(0x7f800000) : 0.f;
    int cnt = 0;
    #pragma unroll
    for (int i = 0; i < KH; i++) {
        const int ih = hs + i * DH;
        if (ih < 0 || ih >= H) continue;
        #pragma unroll
        for (int j = 0; j < KW; j++) {
            const int iw = ws + j * DW;
            if (iw < 0 || iw >= W) continue;
            const float v = LD(xn[((size_t)ih * W + iw) * C]);
            acc = MODE == 0 ? fmaxf(acc, v) : acc + v;
            cnt++;
        }
    }
    if (MODE == 1) {
        if (CIP) {  // window clipped to the padded input (PyTorch / onnxruntime)
            const int he = min(hs + KH, H + PB), we = min(ws + KW, W + PR);
            cnt = (he - hs) * (we - ws);
        }
        acc = cnt ? acc / cnt : 0.f;
    }
    y[(((size_t)n * OH + oh) * OW + ow) * C + c] = (T)acc;
}
"""


def _out_hw(x, kh, kw, sh, sw, pt, pl, pb, pr, dh, dw, ceil):
    def one(size, k, s, p0, p1, d):
        span = size + (p0 + p1 - d * (k - 1) - 1)
        if not ceil:
            return span // s + 1
        return trtp.min(trtp.cdiv(span, s) + 1, (size + (p0 - 1)) // s + 1)  # last window must start inside the input or left pad
    return one(x.shape_expr[1], kh, sh, pt, pb, dh), one(x.shape_expr[2], kw, sw, pl, pr, dw)


@trtp.register("nhwc::pool2d")
def pool2d_desc(x: trtp.TensorDesc, kh: int, kw: int, sh: int, sw: int, pt: int, pl: int, pb: int, pr: int, dh: int, dw: int, mode: int, cip: int,
                ceil: int) -> trtp.TensorDesc:
    oh, ow = _out_hw(x, kh, kw, sh, sw, pt, pl, pb, pr, dh, dw, ceil)
    return trtp.from_shape_expr((x.shape_expr[0], oh, ow, x.shape_expr[3]), x.dtype)


@trtp.aot_impl("nhwc::pool2d")
def pool2d_aot(x: trtp.TensorDesc, kh: int, kw: int, sh: int, sw: int, pt: int, pl: int, pb: int, pr: int, dh: int, dw: int, mode: int, cip: int,
               ceil: int, outputs: Tuple[trtp.TensorDesc], tactic: int
               ) -> Tuple[Union[str, bytes], Union[str, bytes], trtp.KernelLaunchParams, trtp.SymExprs]:
    C = plugin.const(x.shape_expr[3])
    code = plugin.ptx(CUDA, T=plugin.ctype(x.dtype), C=C, KH=kh, KW=kw, SH=sh, SW=sw, PT=pt, PL=pl, PB=pb, PR=pr, DH=dh, DW=dw, MODE=mode, CIP=cip)
    oh, ow = _out_hw(x, kh, kw, sh, sw, pt, pl, pb, pr, dh, dw, ceil)
    p = trtp.KernelLaunchParams()
    p.grid_x = trtp.cdiv(x.shape_expr[0] * oh * ow * C, 256)
    p.block_x = 256
    e = trtp.SymIntExprs(5)
    for i, v in enumerate((x.shape_expr[0], x.shape_expr[1], x.shape_expr[2], oh, ow)):
        e[i] = trtp.SymInt32(v)
    return "pool2d", code, p, e
