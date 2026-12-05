"""Sampling ops on NHWC feature maps, as plugins (no cheap standard-op form):
  GridSample (2D; linear/bilinear or nearest; zeros / border / reflection padding) -> nhwc::grid_sample, output [N, Ho, Wo, C]
  RoiAlign (avg / max, half_pixel / output_half_pixel)                             -> nhwc::roi_align,  output [R, oh, ow, C]
Consecutive threads take consecutive channels, so every tap is one coalesced read (GridSample: VEC channels a thread, RoiAlign: one)."""
from typing import List, Tuple, Union

import numpy as np, tensorrt as trt, tensorrt.plugin as trtp
from onnx import TensorProto

from . import plugin
from .core import Lower


def _s(v):
    return v.decode() if isinstance(v, bytes) else v


def gs_can(ctx, n):
    mode = _s(ctx.attr(n, "mode", "linear" if ctx.opset >= 20 else "bilinear"))
    return ctx.is4(n.input[0]) and ctx.rank(n.input[1]) == 4 and mode in ("linear", "bilinear", "nearest") \
        and ctx.np_dtype(n.input[0]).__name__ in ("float16", "float32")


def gs_emit(ctx, n):
    mode = _s(ctx.attr(n, "mode", "linear" if ctx.opset >= 20 else "bilinear"))
    pad = {"zeros": 0, "border": 1, "reflection": 2}[_s(ctx.attr(n, "padding_mode", "zeros"))]
    plugin.node(ctx, "grid_sample", [ctx.get(n.input[0], 1), ctx.get(n.input[1], 0)], [ctx.out(n.output[0], 1)],
                nearest=int(mode == "nearest"), pad=pad, align=ctx.attr(n, "align_corners", 0))


def ra_can(ctx, n):
    return ctx.is4(n.input[0]) and ctx.np_dtype(n.input[0]).__name__ in ("float16", "float32")


def ra_emit(ctx, n):
    half = _s(ctx.attr(n, "coordinate_transformation_mode", "half_pixel" if ctx.opset >= 16 else "output_half_pixel")) == "half_pixel"
    bi = ctx.add("Cast", [ctx.get(n.input[2], 0)], to=TensorProto.INT32)
    plugin.node(ctx, "roi_align", [ctx.get(n.input[0], 1), ctx.get(n.input[1], 0), bi], [ctx.out(n.output[0], 1)],
                oh=ctx.attr(n, "output_height", 1), ow=ctx.attr(n, "output_width", 1), sr=ctx.attr(n, "sampling_ratio", 0),
                scale=float(ctx.attr(n, "spatial_scale", 1.0)), half=int(half), avg=int(_s(ctx.attr(n, "mode", "avg")) == "avg"))


OPS = {"GridSample": Lower(gs_can, gs_emit, fixed=(1,)), "RoiAlign": Lower(ra_can, ra_emit)}


GS = r"""
__device__ __forceinline__ float reflect(float v, float lo2, float hi2) {  // PyTorch reflect_coordinates
    if (lo2 == hi2) return 0.f;
    const float mn = lo2 / 2, span = (hi2 - lo2) / 2;
    v = fabsf(v - mn);
    const float extra = fmodf(v, span);
    const int flips = (int)floorf(v / span);
    return (flips % 2 == 0) ? extra + mn : span - extra + mn;
}
__device__ __forceinline__ float coord(float g, int size) {
    float v = ALIGN ? (g + 1.f) * 0.5f * (size - 1) : ((g + 1.f) * size - 1.f) * 0.5f;
    if (PAD == 2) v = ALIGN ? reflect(v, 0.f, 2.f * (size - 1)) : reflect(v, -1.f, 2.f * size - 1.f);
    if (PAD >= 1) v = fminf(fmaxf(v, 0.f), (float)(size - 1));
    return v;
}
template <typename E, typename V> union Pack { V v; E e[VEC]; };
// a thread = VEC consecutive channels of one output pixel: the grid point is read and the taps computed once per VEC channels, each tap
// one VEC-wide load
extern "C" __global__ void __launch_bounds__(256) grid_sample(const T* __restrict__ x, const TG* __restrict__ grid, int N, int H, int W, int HO, int WO,
                                                                T* __restrict__ y) {
    constexpr int CV = C / VEC;
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int cv = t % CV; t /= CV;
    const int wo = t % WO; t /= WO;
    const int ho = t % HO; const int n = t / HO;
    if (n >= N) return;
    const TG* g = grid + (((size_t)n * HO + ho) * WO + wo) * 2;
    const float ix = coord(LD(g[0]), W), iy = coord(LD(g[1]), H);
    const T* xn = x + (size_t)n * H * W * C + cv * VEC;
    float v[VEC];
    #pragma unroll
    for (int k = 0; k < VEC; k++) v[k] = 0.f;
    if (NEAREST) {
        const int xi = (int)rintf(ix), yi = (int)rintf(iy);
        if (xi >= 0 && xi < W && yi >= 0 && yi < H) {
            Pack<T, VT> p;
            p.v = *reinterpret_cast<const VT*>(xn + ((size_t)yi * W + xi) * C);
            #pragma unroll
            for (int k = 0; k < VEC; k++) v[k] = LD(p.e[k]);
        }
    } else {
        const int x0 = (int)floorf(ix), y0 = (int)floorf(iy);
        const float lx = ix - x0, ly = iy - y0;
        #pragma unroll
        for (int dy = 0; dy < 2; dy++)
            #pragma unroll
            for (int dx = 0; dx < 2; dx++) {
                const int xi = x0 + dx, yi = y0 + dy;
                if (xi >= 0 && xi < W && yi >= 0 && yi < H) {
                    const float wt = (dx ? lx : 1.f - lx) * (dy ? ly : 1.f - ly);
                    Pack<T, VT> p;
                    p.v = *reinterpret_cast<const VT*>(xn + ((size_t)yi * W + xi) * C);
                    #pragma unroll
                    for (int k = 0; k < VEC; k++) v[k] += wt * LD(p.e[k]);
                }
            }
    }
    Pack<T, VT> o;
    #pragma unroll
    for (int k = 0; k < VEC; k++) o.e[k] = (T)v[k];
    *reinterpret_cast<VT*>(y + (((size_t)n * HO + ho) * WO + wo) * C + cv * VEC) = o.v;
}
"""


@trtp.register("nhwc::grid_sample")
def gs_desc(x: trtp.TensorDesc, grid: trtp.TensorDesc, nearest: int, pad: int, align: int) -> trtp.TensorDesc:
    return trtp.from_shape_expr((x.shape_expr[0], grid.shape_expr[1], grid.shape_expr[2], x.shape_expr[3]), x.dtype)


# tactic -> channels per thread (one load of VEC * element size bytes, at most 16; halved until it divides C)
GS_TACTICS = {1: 8, 2: 4, 3: 2, 4: 1}


def _vec(tactic, C, dt):
    vec = GS_TACTICS.get(tactic, GS_TACTICS[1])
    while C % vec or vec * plugin.SIZE[dt] > 16:
        vec //= 2
    return vec


@trtp.autotune("nhwc::grid_sample")
def gs_tune(x: trtp.TensorDesc, grid: trtp.TensorDesc, outputs: Tuple[trtp.TensorDesc]) -> List[trtp.AutoTuneCombination]:
    ts = ("FP16", "FP32")
    return [trtp.AutoTuneCombination(f"{t}, {g}, {t}", "LINEAR", list(GS_TACTICS)) for t in ts for g in ts]


@trtp.aot_impl("nhwc::grid_sample")
def gs_aot(x: trtp.TensorDesc, grid: trtp.TensorDesc, nearest: int, pad: int, align: int, outputs: Tuple[trtp.TensorDesc], tactic: int
           ) -> Tuple[Union[str, bytes], Union[str, bytes], trtp.KernelLaunchParams, trtp.SymExprs]:
    C = plugin.const(x.shape_expr[3])
    vec = _vec(tactic, C, x.dtype)
    code = plugin.ptx(GS, T=plugin.ctype(x.dtype), TG=plugin.ctype(grid.dtype), C=C, VEC=vec, VT=plugin.VT[vec * plugin.SIZE[x.dtype]],
                      NEAREST=nearest, PAD=pad, ALIGN=align)
    s, gs = x.shape_expr, grid.shape_expr
    p = trtp.KernelLaunchParams()
    p.grid_x = trtp.cdiv(s[0] * gs[1] * gs[2] * (C // vec), 256)
    p.block_x = 256
    e = trtp.SymIntExprs(5)
    for i, v in enumerate((s[0], s[1], s[2], gs[1], gs[2])):
        e[i] = trtp.SymInt32(v)
    return "grid_sample", code, p, e


RA = r"""
// onnxruntime's RoiAlign: bilinear samples on a (gh x gw) grid per bin, avg = mean of samples, max = max over samples of the largest
// weighted corner (w1*v1, ..., w4*v4), as onnxruntime computes it.
extern "C" __global__ void __launch_bounds__(256) roi_align(const T* __restrict__ x, const T* __restrict__ rois, const int* __restrict__ bidx,
                                                              int R, int H, int W, T* __restrict__ y) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int c = t % C; t /= C;
    const int pw = t % OW; t /= OW;
    const int ph = t % OH; const int r = t / OH;
    if (r >= R) return;
    const T* roi = rois + (size_t)r * 4;
    const float off = HALF ? 0.5f : 0.f;
    const float x1 = LD(roi[0]) * SCALE - off, y1 = LD(roi[1]) * SCALE - off;
    float rw = LD(roi[2]) * SCALE - off - x1, rh = LD(roi[3]) * SCALE - off - y1;
    if (!HALF) { rw = fmaxf(rw, 1.f); rh = fmaxf(rh, 1.f); }
    const float bh = rh / OH, bw = rw / OW;
    const int gh = SR > 0 ? SR : (int)ceilf(rh / OH), gw = SR > 0 ? SR : (int)ceilf(rw / OW);
    const T* xn = x + (size_t)bidx[r] * H * W * C + c;
    float acc = 0.f;
    bool first = true;
    for (int iy = 0; iy < gh; iy++) {
        float yy = y1 + ph * bh + (iy + .5f) * bh / gh;
        for (int ix = 0; ix < gw; ix++) {
            float xx = x1 + pw * bw + (ix + .5f) * bw / gw;
            float val = 0.f;
            if (!(yy < -1.f || yy > H || xx < -1.f || xx > W)) {
                float sy = fmaxf(yy, 0.f), sx = fmaxf(xx, 0.f);
                int yl = (int)sy, xl = (int)sx, yh, xh;
                if (yl >= H - 1) { yh = yl = H - 1; sy = (float)yl; } else yh = yl + 1;
                if (xl >= W - 1) { xh = xl = W - 1; sx = (float)xl; } else xh = xl + 1;
                const float ly = sy - yl, lx = sx - xl, hy = 1.f - ly, hx = 1.f - lx;
                const float v1 = hy * hx * LD(xn[((size_t)yl * W + xl) * C]), v2 = hy * lx * LD(xn[((size_t)yl * W + xh) * C]);
                const float v3 = ly * hx * LD(xn[((size_t)yh * W + xl) * C]), v4 = ly * lx * LD(xn[((size_t)yh * W + xh) * C]);
                val = AVG ? v1 + v2 + v3 + v4 : fmaxf(fmaxf(v1, v2), fmaxf(v3, v4));
            }
            if (AVG) acc += val; else { acc = first ? val : fmaxf(acc, val); first = false; }
        }
    }
    if (AVG) acc /= (float)max(gh * gw, 1);
    y[(((size_t)r * OH + ph) * OW + pw) * C + c] = (T)acc;
}
"""


@trtp.register("nhwc::roi_align")
def ra_desc(x: trtp.TensorDesc, rois: trtp.TensorDesc, bidx: trtp.TensorDesc, oh: int, ow: int, sr: int, scale: float, half: int, avg: int
            ) -> trtp.TensorDesc:
    return trtp.from_shape_expr((rois.shape_expr[0], oh, ow, x.shape_expr[3]), x.dtype)


@trtp.aot_impl("nhwc::roi_align")
def ra_aot(x: trtp.TensorDesc, rois: trtp.TensorDesc, bidx: trtp.TensorDesc, oh: int, ow: int, sr: int, scale: float, half: int, avg: int,
           outputs: Tuple[trtp.TensorDesc], tactic: int) -> Tuple[Union[str, bytes], Union[str, bytes], trtp.KernelLaunchParams, trtp.SymExprs]:
    C = plugin.const(x.shape_expr[3])
    code = plugin.ptx(RA, T=plugin.ctype(x.dtype), C=C, OH=oh, OW=ow, SR=sr, SCALE=f"{float(np.float32(scale)):.9g}f",
                      HALF=half, AVG=avg)
    p = trtp.KernelLaunchParams()
    p.grid_x = trtp.cdiv(rois.shape_expr[0] * (oh * ow * C), 256)
    p.block_x = 256
    e = trtp.SymIntExprs(3)
    for i, v in enumerate((rois.shape_expr[0], x.shape_expr[1], x.shape_expr[2])):
        e[i] = trtp.SymInt32(v)
    return "roi_align", code, p, e
