"""Pooling (1D, 2D, 3D) channels-last.
  GlobalAveragePool / GlobalMaxPool          -> ReduceMean / ReduceMax over the spatial axes
  Max/AveragePool, kernel == stride, no pad  -> crop + Reshape [N, o1, k1, o2, k2, ..., C] + ReduceMax / ReduceMean over the k axes
  other Max/AveragePool (overlapping, pads, dilation, ceil_mode) -> plugin nhwc::pool (3D kernel, 1D / 2D with unit leading dims)"""
from typing import Tuple, Union

import tensorrt.plugin as trtp

from . import plugin
from .core import Lower, window


def glob_emit(ctx, n):
    op = "ReduceMean" if n.op_type == "GlobalAveragePool" else "ReduceMax"
    r = ctx.rank(n.input[0])
    y = ctx.reduce(op, ctx.get(n.input[0], 1), list(range(1, r - 1)), 1)
    ctx.add("Identity", [y], outputs=[ctx.out(n.output[0], 1)])


def info(ctx, n):
    if not ctx.isL(n.input[0]) or len([o for o in n.output if o]) != 1:
        return None
    k = tuple(ctx.attr(n, "kernel_shape"))
    if len(k) != ctx.rank(n.input[0]) - 2 or len(k) > 3 or ctx.np_dtype(n.input[0]).__name__ not in ("float16", "float32"):
        return None
    win = window(ctx, n, k)
    if win is None:
        return None
    s, d, p = win
    return dict(k=k, s=s, d=d, p=p, nd=len(k), ceil=ctx.attr(n, "ceil_mode", 0), cip=ctx.attr(n, "count_include_pad", 0),
                max=n.op_type == "MaxPool")


def emit(ctx, n):
    a = info(ctx, n)
    x, out, nd, k = ctx.get(n.input[0], 1), ctx.out(n.output[0], 1), a["nd"], a["k"]
    if k == a["s"] and not any(a["p"][0] + a["p"][1]) and a["d"] == (1,) * nd and not a["ceil"]:
        o = [ctx.add("Div", [ctx.dim(x, 1 + i), ctx.i64([k[i]])]) for i in range(nd)]
        ends = ctx.add("Concat", [ctx.add("Mul", [o[i], ctx.i64([k[i]])]) for i in range(nd)], axis=0)
        x = ctx.add("Slice", [x, ctx.i64([0] * nd), ends, ctx.i64(list(range(1, nd + 1)))])
        shape = [ctx.dim(x, 0)] + [v for i in range(nd) for v in (o[i], ctx.i64([k[i]]))] + [ctx.dim(x, nd + 1)]
        x = ctx.add("Reshape", [x, ctx.add("Concat", shape, axis=0)])
        y = ctx.reduce("ReduceMax" if a["max"] else "ReduceMean", x, [2 + 2 * i for i in range(nd)], 0)
        ctx.add("Identity", [y], outputs=[out])
        return
    pad3 = lambda v, fill: (fill,) * (3 - nd) + tuple(v)
    (kd, kh, kw), (sd, sh, sw), (dd, dh, dw) = pad3(k, 1), pad3(a["s"], 1), pad3(a["d"], 1)
    (pd0, ph0, pw0), (pd1, ph1, pw1) = pad3(a["p"][0], 0), pad3(a["p"][1], 0)
    plugin.node(ctx, "pool", [x], [out], nd=nd, kd=kd, kh=kh, kw=kw, sd=sd, sh=sh, sw=sw, pd0=pd0, ph0=ph0, pw0=pw0, pd1=pd1, ph1=ph1, pw1=pw1,
                dd=dd, dh=dh, dw=dw, mode=0 if a["max"] else 1, cip=a["cip"], ceil=a["ceil"])


OPS = {"GlobalAveragePool": Lower(lambda c, n: c.isL(n.input[0]), glob_emit), "GlobalMaxPool": Lower(lambda c, n: c.isL(n.input[0]), glob_emit),
       "MaxPool": Lower(lambda c, n: info(c, n) is not None, emit), "AveragePool": Lower(lambda c, n: info(c, n) is not None, emit)}


CUDA = r"""
// a thread = one output element; consecutive threads = consecutive channels (coalesced). MODE 0 max, 1 average.
extern "C" __global__ void __launch_bounds__(256) pool(const T* __restrict__ x, int N, int D, int H, int W, int OD, int OH, int OW,
                                                        T* __restrict__ y) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int c = t % C; t /= C;
    const int ow = t % OW; t /= OW;
    const int oh = t % OH; t /= OH;
    const int od = t % OD; const int n = t / OD;
    if (n >= N) return;
    const int ds = od * SD - PD, hs = oh * SH - PH, ws = ow * SW - PW;
    const T* xn = x + (size_t)n * D * H * W * C + c;
    float acc = MODE == 0 ? -__int_as_float(0x7f800000) : 0.f;
    int cnt = 0;
    #pragma unroll
    for (int a = 0; a < KD; a++) {
        const int id = ds + a * DD;
        if (id < 0 || id >= D) continue;
        #pragma unroll
        for (int i = 0; i < KH; i++) {
            const int ih = hs + i * DH;
            if (ih < 0 || ih >= H) continue;
            #pragma unroll
            for (int j = 0; j < KW; j++) {
                const int iw = ws + j * DW;
                if (iw < 0 || iw >= W) continue;
                const float v = LD(xn[(((size_t)id * H + ih) * W + iw) * C]);
                acc = MODE == 0 ? fmaxf(acc, v) : acc + v;
                cnt++;
            }
        }
    }
    if (MODE == 1) {
        if (CIP) {  // window clipped to the padded input (PyTorch / onnxruntime)
            const int de = min(ds + KD, D + PD1), he = min(hs + KH, H + PH1), we = min(ws + KW, W + PW1);
            cnt = (de - ds) * (he - hs) * (we - ws);
        }
        acc = cnt ? acc / cnt : 0.f;
    }
    y[((((size_t)n * OD + od) * OH + oh) * OW + ow) * C + c] = (T)acc;
}
"""


def _one(size, k, s, p0, p1, d, ceil):
    if isinstance(size, int):
        span = size + p0 + p1 - d * (k - 1) - 1
        if not ceil:
            return span // s + 1
        return min(-(-span // s) + 1, (size + p0 - 1) // s + 1)
    span = size + (p0 + p1 - d * (k - 1) - 1)
    if not ceil:
        return span // s + 1
    return trtp.min(trtp.cdiv(span, s) + 1, (size + (p0 - 1)) // s + 1)  # last window must start inside the input or left pad


def _dims(x, nd):
    s = x.shape_expr
    return (s[0], *([1] * (3 - nd)), *[s[1 + i] for i in range(nd)], s[nd + 1])


@trtp.register("nhwc::pool")
def pool_desc(x: trtp.TensorDesc, nd: int, kd: int, kh: int, kw: int, sd: int, sh: int, sw: int, pd0: int, ph0: int, pw0: int, pd1: int, ph1: int,
              pw1: int, dd: int, dh: int, dw: int, mode: int, cip: int, ceil: int) -> trtp.TensorDesc:
    N, D, H, W, C = _dims(x, nd)
    o = (_one(D, kd, sd, pd0, pd1, dd, ceil), _one(H, kh, sh, ph0, ph1, dh, ceil), _one(W, kw, sw, pw0, pw1, dw, ceil))
    return trtp.from_shape_expr((N, *o[3 - nd:], C), x.dtype)


@trtp.aot_impl("nhwc::pool")
def pool_aot(x: trtp.TensorDesc, nd: int, kd: int, kh: int, kw: int, sd: int, sh: int, sw: int, pd0: int, ph0: int, pw0: int, pd1: int, ph1: int,
             pw1: int, dd: int, dh: int, dw: int, mode: int, cip: int, ceil: int, outputs: Tuple[trtp.TensorDesc], tactic: int
             ) -> Tuple[Union[str, bytes], Union[str, bytes], trtp.KernelLaunchParams, trtp.SymExprs]:
    N, D, H, W, C = _dims(x, nd)
    C = plugin.const(C)
    code = plugin.ptx(CUDA, T=plugin.ctype(x.dtype), C=C, KD=kd, KH=kh, KW=kw, SD=sd, SH=sh, SW=sw, PD=pd0, PH=ph0, PW=pw0, PD1=pd1, PH1=ph1,
                      PW1=pw1, DD=dd, DH=dh, DW=dw, MODE=mode, CIP=cip)
    o = (_one(D, kd, sd, pd0, pd1, dd, ceil), _one(H, kh, sh, ph0, ph1, dh, ceil), _one(W, kw, sw, pw0, pw1, dw, ceil))
    p = trtp.KernelLaunchParams()
    p.grid_x = trtp.cdiv(plugin.mul(N, *o, C), 256)
    p.block_x = 256
    e = trtp.SymIntExprs(7)
    for i, v in enumerate((N, D, H, W, *o)):
        e[i] = trtp.SymInt32(v)
    return "pool", code, p, e
