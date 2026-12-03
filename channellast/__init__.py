"""channellast: rewrite an ONNX graph so the ops ONNX fixes to NCHW run channels-last on TensorRT, without transposes around them.
    from channellast import rewrite; model, stats = rewrite(onnx.load("m.onnx"))
Importing the package registers the NHWC TensorRT plugins (needed while building the engine, not to run it)."""
from .rewrite import rewrite

__all__ = ["rewrite"]
