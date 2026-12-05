"""Normalizations ONNX fixes to the channel axis 1, channels-last (1D, 2D, 3D).
  BatchNormalization (inference)  -> Mul + Add by per-channel constants (last axis; TensorRT fuses them into one kernel)
  InstanceNormalization           -> plugin nhwc::group_norm with groups == C
  GroupNormalization (opset 18/21)-> plugin nhwc::group_norm (opset 18's per-group scale / bias repeated per channel)
The standard-op form (Reduce / Sub / Mul / Div over the spatial axes and C/G) was 2.3-7.8x slower than TensorRT's own normalization
(InstanceNorm 64 @56, batch 64: 2.26 vs 0.29 ms): Myelin runs the reductions over the strided spatial axes as separate kernels.
LRN is left to TensorRT."""
from typing import List, Tuple, Union

import numpy as np, tensorrt as trt, tensorrt.plugin as trtp

from . import plugin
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


def in_can(ctx, n):
    return ctx.isL(n.input[0]) and ctx.const(n.input[1]) is not None and ctx.const(n.input[2]) is not None and _float(ctx, n)


def _float(ctx, n):
    return ctx.np_dtype(n.input[0]).__name__ in ("float16", "float32")


def _emit(ctx, n, G, sc, b):
    s = ctx.shape(n.input[0])
    if s is not None:  # same shape as x (ONNX shape inference does not know GroupNormalization-21)
        ctx.vi[n.output[0]] = (s, ctx.elem(n.input[0]))
    S = int(np.prod(s[2:])) if s is not None and all(s[2:]) else 0
    plugin.node(ctx, "group_norm", [ctx.get(n.input[0], 1), ctx.init(sc.astype(np.float32), "norm_scale"), ctx.init(b.astype(np.float32), "norm_bias")],
                [ctx.out(n.output[0], 1)], groups=int(G), eps=float(ctx.attr(n, "epsilon", 1e-5)), s=S, flat=0)  # flat: set by flatten.py


def in_emit(ctx, n):
    sc = ctx.const(n.input[1])
    _emit(ctx, n, len(sc), sc, ctx.const(n.input[2]))


def gn_can(ctx, n):
    if not ctx.isL(n.input[0]) or ctx.const(n.input[1]) is None or ctx.const(n.input[2]) is None or not _float(ctx, n):
        return False
    s = ctx.shape(n.input[0])
    G = ctx.attr(n, "num_groups")
    C = s[1] if s and s[1] else (len(ctx.const(n.input[1])) if ctx.opset >= 21 else None)
    return C is not None and C % G == 0 and C // G <= MAX_CG


def gn_emit(ctx, n):
    G = ctx.attr(n, "num_groups")
    s = ctx.shape(n.input[0])
    sc, b = ctx.const(n.input[1]), ctx.const(n.input[2])
    C = s[1] if s and s[1] else len(sc)
    if len(sc) == G and C != G:  # opset 18: one scale / bias per group
        sc, b = np.repeat(sc, C // G), np.repeat(b, C // G)
    _emit(ctx, n, G, sc, b)


OPS = {"BatchNormalization": Lower(bn_can, bn_emit), "InstanceNormalization": Lower(in_can, in_emit),
       "GroupNormalization": Lower(gn_can, gn_emit)}


# ---- plugin nhwc::group_norm: x [N, *S, C] (or [N*S, C] with fs = S), per (n, group of C/G channels) mean / variance over S x C/G
CUDA = r"""
// a block = one image x CB channels (whole groups); its NT threads = CL channel lanes (VEC channels each) x PL pixel lanes (the CL * PL
// first are used). Pass 1: each thread reads its pixels (pl, pl + PL, ...), keeps the first R in registers and sums x - k
// and (x - k)^2 per channel in FP32 (k = the channel's value at pixel 0: shifted sums, no cancellation when |mean| >> std). The sums go
// through shared memory to per-channel mean / M2, combined per group (equal counts) into a = rstd * scale, b = bias - mean * a.
// Pass 2: y = x * a + b, from the registers (pixels past R are read again).
template <typename E, typename V> union Pack { V v; E e[VEC]; };
extern "C" __global__ void __launch_bounds__(NT) group_norm(const T* __restrict__ x, const float* __restrict__ scale,
                                                               const float* __restrict__ bias, int N, int S, T* __restrict__ y) {
    constexpr int CL = CB / VEC, PL = NT / CL, M = NT / CB;  // M: partial sums per channel after the first reduction step
    __shared__ float rs[PL * CB], rq[PL * CB], ks[CB], fa[CB], fb[CB];
    const int cl = threadIdx.x % CL, pl = threadIdx.x / CL;
    const int n = blockIdx.x / (C / CB), cb = blockIdx.x % (C / CB) * CB;
    if (n >= N) return;
    const bool on = pl < PL;
    const T* xp = x + (size_t)n * S * C + cb + cl * VEC;
    T* yp = y + (size_t)n * S * C + cb + cl * VEC;
    float k[VEC], s[VEC], q[VEC];
    {
        Pack<T, VT> p;
        p.v = *reinterpret_cast<const VT*>(xp);
        #pragma unroll
        for (int v = 0; v < VEC; v++) k[v] = LD(p.e[v]), s[v] = 0.f, q[v] = 0.f;
    }
    VT cache[R];
    #pragma unroll
    for (int r = 0; r < R; r++) {
        const int px = pl + r * PL;
        if (on && px < S) {
            Pack<T, VT> p;
            p.v = cache[r] = *reinterpret_cast<const VT*>(xp + (size_t)px * C);
            #pragma unroll
            for (int v = 0; v < VEC; v++) {
                const float d = LD(p.e[v]) - k[v];
                s[v] += d, q[v] += d * d;
            }
        }
    }
    if (on)
        for (int px = pl + R * PL; px < S; px += PL) {
            Pack<T, VT> p;
            p.v = *reinterpret_cast<const VT*>(xp + (size_t)px * C);
            #pragma unroll
            for (int v = 0; v < VEC; v++) {
                const float d = LD(p.e[v]) - k[v];
                s[v] += d, q[v] += d * d;
            }
        }
    if (on) {
        #pragma unroll
        for (int v = 0; v < VEC; v++) rs[pl * CB + cl * VEC + v] = s[v], rq[pl * CB + cl * VEC + v] = q[v];
        if (pl == 0) {
            #pragma unroll
            for (int v = 0; v < VEC; v++) ks[cl * VEC + v] = k[v];
        }
    }
    __syncthreads();
    // M > 1: channel j = t % CB sums rows t / CB, + M, ... into row t / CB; then a thread per group sums ROWS rows of its channels
    constexpr int ROWS = M > 1 ? M : PL;
    if (M > 1) {
        const int j = threadIdx.x % CB, r0 = threadIdx.x / CB;
        float a = 0.f, b = 0.f;
        if (r0 < M)
            for (int r = r0; r < PL; r += M) a += rs[r * CB + j], b += rq[r * CB + j];
        __syncthreads();
        if (r0 < M) rs[r0 * CB + j] = a, rq[r0 * CB + j] = b;
        __syncthreads();
    }
    for (int g0 = threadIdx.x * CG; g0 < CB; g0 += NT * CG) {
        float gm = 0.f, m2 = 0.f;
        for (int c = 0; c < CG; c++) {
            float a = 0.f, b = 0.f;
            for (int r = 0; r < ROWS; r++) a += rs[r * CB + g0 + c], b += rq[r * CB + g0 + c];
            m2 += b - a * (a / S);  // M2 of the channel
            fa[g0 + c] = a / S + ks[g0 + c];  // mean of the channel
            gm += fa[g0 + c];
        }
        gm /= CG;
        for (int c = 0; c < CG; c++) m2 += (float)S * (fa[g0 + c] - gm) * (fa[g0 + c] - gm);
        const float rstd = rsqrtf(fmaxf(m2, 0.f) / ((float)S * CG) + EPS);
        for (int c = 0; c < CG; c++) {
            const float a = rstd * scale[cb + g0 + c];
            fa[g0 + c] = a, fb[g0 + c] = bias[cb + g0 + c] - gm * a;
        }
    }
    __syncthreads();
    if (!on) return;
    float A[VEC], B[VEC];
    #pragma unroll
    for (int v = 0; v < VEC; v++) A[v] = fa[cl * VEC + v], B[v] = fb[cl * VEC + v];
    #pragma unroll
    for (int r = 0; r < R; r++) {
        const int px = pl + r * PL;
        if (px < S) {
            Pack<T, VT> p, o;
            p.v = cache[r];
            #pragma unroll
            for (int v = 0; v < VEC; v++) o.e[v] = (T)(LD(p.e[v]) * A[v] + B[v]);
            *reinterpret_cast<VT*>(yp + (size_t)px * C) = o.v;
        }
    }
    for (int px = pl + R * PL; px < S; px += PL) {
        Pack<T, VT> p, o;
        p.v = *reinterpret_cast<const VT*>(xp + (size_t)px * C);
        #pragma unroll
        for (int v = 0; v < VEC; v++) o.e[v] = (T)(LD(p.e[v]) * A[v] + B[v]);
        *reinterpret_cast<VT*>(yp + (size_t)px * C) = o.v;
    }
}
"""
# tactic -> (channels per block, at least: rounded up to whole groups dividing C; channels per thread: at most 16 bytes, halved until it
# divides the block's channels; threads per block, doubled while the channels need more lanes). Cached pixels per thread: up to CACHE
# bytes of registers (s: spatial size from the graph, 0 if dynamic). Batch 64 (RTX 3050 Ti):
# InstanceNorm 64 @56 0.29 ms with 16 x 4 x 1024 (8 x 4 x 256: 0.36), GroupNorm 32 x 4 @56 0.58 ms; batch 1 wants small blocks (2 x 2 x 256).
MAX_CG = 1024  # channels per group a block handles (shared memory: 2 x 4 x NT x VEC + 3 x 4 x CB bytes <= 44 KB)
TACTICS = {1: (16, 4, 1024), 2: (16, 2, 1024), 3: (8, 4, 512), 4: (8, 4, 256), 5: (4, 2, 512), 6: (2, 2, 256)}
CACHE = 256


def _config(tactic, C, G, dt, S):
    cg = C // G
    cbt, vec, nt = TACTICS.get(tactic, TACTICS[1])
    m = next((m for m in range(max(1, -(-cbt // cg)), min(G, MAX_CG // cg) + 1) if G % m == 0), 1)
    cb = cg * m
    while vec > 1 and (cb % vec or vec * plugin.SIZE[dt] > 16 or nt * vec > 4096):  # 2 x 4 nt * vec bytes of shared memory
        vec //= 2
    while cb // vec > nt:  # cb <= MAX_CG: fits in 1024 threads of 1 or more channels
        nt *= 2
    pl = nt // (cb // vec)
    rmax = CACHE // (vec * plugin.SIZE[dt])
    r = min(rmax, -(-S // pl)) if S else rmax
    return cb, vec, nt, max(r, 1)


def _dims(x, s, flat):
    """(N, S, C): [N, *spatial, C], or 2D [N*s, C] (flat)."""
    e = x.shape_expr
    if flat:
        return e[0] // s, s, e[1]
    return e[0], plugin.mul(*[e[i] for i in range(1, len(e) - 1)]), e[len(e) - 1]


@trtp.register("nhwc::group_norm")
def gn_desc(x: trtp.TensorDesc, scale: trtp.TensorDesc, bias: trtp.TensorDesc, groups: int, eps: float, s: int, flat: int) -> trtp.TensorDesc:
    return x.like()


@trtp.autotune("nhwc::group_norm")
def gn_tune(x: trtp.TensorDesc, scale: trtp.TensorDesc, bias: trtp.TensorDesc, outputs: Tuple[trtp.TensorDesc]) -> List[trtp.AutoTuneCombination]:
    return [trtp.AutoTuneCombination(f"{t}, FP32, FP32, {t}", "LINEAR", list(TACTICS)) for t in ("FP16", "FP32")]


@trtp.aot_impl("nhwc::group_norm")
def gn_aot(x: trtp.TensorDesc, scale: trtp.TensorDesc, bias: trtp.TensorDesc, groups: int, eps: float, s: int, flat: int,
           outputs: Tuple[trtp.TensorDesc], tactic: int) -> Tuple[Union[str, bytes], Union[str, bytes], trtp.KernelLaunchParams, trtp.SymExprs]:
    N, S, C = _dims(x, s, flat)
    C = plugin.const(C)
    cb, vec, nt, r = _config(tactic, C, groups, x.dtype, s)
    code = plugin.ptx(CUDA, T=plugin.ctype(x.dtype), C=C, CG=C // groups, CB=cb, VEC=vec, VT=plugin.VT[vec * plugin.SIZE[x.dtype]], R=r, NT=nt,
                      EPS=f"{float(np.float32(eps)):.9g}f")
    p = trtp.KernelLaunchParams()
    p.grid_x = plugin.mul(N, C // cb)
    p.block_x = nt
    e = trtp.SymIntExprs(2)
    e[0], e[1] = trtp.SymInt32(N), trtp.SymInt32(S)
    return "group_norm", code, p, e
