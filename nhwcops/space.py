"""DepthToSpace / SpaceToDepth on NHWC: Reshape + Transpose of the inner axes + Reshape (the channel axis stays last).
DepthToSpace DCR: c = (i*b + j)*C' + c'   CRD: c = c'*b*b + i*b + j   SpaceToDepth: c_out = (i*b + j)*C + c."""
from .core import Lower


def can(ctx, n):
    return ctx.is4(n.input[0])


def d2s_emit(ctx, n):
    b = ctx.attr(n, "blocksize")
    mode = ctx.attr(n, "mode", b"DCR")
    mode = mode.decode() if isinstance(mode, bytes) else mode
    x = ctx.get(n.input[0], 1)
    nn, hh, ww, cc = (ctx.dim(x, i) for i in range(4))
    c2 = ctx.add("Div", [cc, ctx.i64([b * b])])
    if mode == "DCR":
        y = ctx.add("Reshape", [x, ctx.add("Concat", [nn, hh, ww, ctx.i64([b, b]), c2], axis=0)])   # [N,H,W,i,j,C']
        y = ctx.add("Transpose", [y], perm=[0, 1, 3, 2, 4, 5])
    else:
        y = ctx.add("Reshape", [x, ctx.add("Concat", [nn, hh, ww, c2, ctx.i64([b, b])], axis=0)])   # [N,H,W,C',i,j]
        y = ctx.add("Transpose", [y], perm=[0, 1, 4, 2, 5, 3])
    shape = ctx.add("Concat", [nn, ctx.add("Mul", [hh, ctx.i64([b])]), ctx.add("Mul", [ww, ctx.i64([b])]), c2], axis=0)
    ctx.add("Reshape", [y, shape], outputs=[ctx.out(n.output[0], 1)])


def s2d_emit(ctx, n):
    b = ctx.attr(n, "blocksize")
    x = ctx.get(n.input[0], 1)
    nn, hh, ww, cc = (ctx.dim(x, i) for i in range(4))
    h2, w2 = ctx.add("Div", [hh, ctx.i64([b])]), ctx.add("Div", [ww, ctx.i64([b])])
    y = ctx.add("Reshape", [x, ctx.add("Concat", [nn, h2, ctx.i64([b]), w2, ctx.i64([b]), cc], axis=0)])  # [N,H',i,W',j,C]
    y = ctx.add("Transpose", [y], perm=[0, 1, 3, 2, 4, 5])
    shape = ctx.add("Concat", [nn, h2, w2, ctx.add("Mul", [cc, ctx.i64([b * b])])], axis=0)
    ctx.add("Reshape", [y, shape], outputs=[ctx.out(n.output[0], 1)])


OPS = {"DepthToSpace": Lower(can, d2s_emit), "SpaceToDepth": Lower(can, s2d_emit)}
