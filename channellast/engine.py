"""Build a TensorRT engine from ONNX (strongly typed: the ONNX types decide FP16 / FP32 / INT8) and run it on torch CUDA tensors."""
import time
from pathlib import Path

import tensorrt as trt

from . import conv, norm, pool, sample  # noqa: F401  (registers the plugins)

LOG = trt.Logger(trt.Logger.WARNING)


def build(onnx_model, engine_path=None, shapes=None, opt_level=3, verbose_layers=False):
    """onnx_model: path or ModelProto. shapes: {input: (min, opt, max)} for dynamic inputs. Returns the serialized engine (bytes)."""
    builder = trt.Builder(LOG)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(net, LOG)
    data = Path(onnx_model).read_bytes() if isinstance(onnx_model, (str, Path)) else onnx_model.SerializeToString()
    assert parser.parse(data), "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
    cfg = builder.create_builder_config()
    cfg.builder_optimization_level = opt_level
    if verbose_layers:
        cfg.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    if shapes:
        prof = builder.create_optimization_profile()
        for name, (lo, opt, hi) in shapes.items():
            prof.set_shape(name, lo, opt, hi)
        cfg.add_optimization_profile(prof)
    t = time.perf_counter()
    plan = builder.build_serialized_network(net, cfg)
    assert plan is not None, "build failed"
    plan = bytes(plan)
    if engine_path:
        Path(engine_path).write_bytes(plan)
    build.seconds = time.perf_counter() - t
    return plan


class Engine:
    """Runs a built engine on torch CUDA tensors (torch is only needed here, not to build)."""

    def __init__(self, plan):
        global torch
        import torch
        self.dt = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int8: torch.int8, trt.int32: torch.int32,
                   trt.int64: torch.int64, trt.bool: torch.bool, trt.uint8: torch.uint8, trt.bfloat16: torch.bfloat16}
        plan = Path(plan).read_bytes() if isinstance(plan, (str, Path)) else plan
        self.engine = trt.Runtime(LOG).deserialize_cuda_engine(plan)
        self.ctx = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.outputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        self.stream = torch.cuda.Stream()

    def bind(self, *xs):
        """Set inputs (numpy or torch), allocate outputs; returns the output tensors (filled by run())."""
        self.keep = []
        for n, x in zip(self.inputs, xs):
            x = torch.as_tensor(x).cuda().contiguous()
            x = x.to(self.dt[self.engine.get_tensor_dtype(n)])
            self.keep.append(x)
            self.ctx.set_input_shape(n, tuple(x.shape))
            self.ctx.set_tensor_address(n, x.data_ptr())
        outs = []
        for n in self.outputs:
            o = torch.empty(tuple(self.ctx.get_tensor_shape(n)), dtype=self.dt[self.engine.get_tensor_dtype(n)], device="cuda")
            self.ctx.set_tensor_address(n, o.data_ptr())
            outs.append(o)
        self.outs = outs
        return outs

    def run(self):
        self.ctx.execute_async_v3(self.stream.cuda_stream)

    def __call__(self, *xs):
        outs = self.bind(*xs)
        self.run()
        self.stream.synchronize()
        return [o.cpu().numpy() for o in outs]

    def time(self, *xs, iters=100, warmup=20):
        """Mean ms per run (CUDA events on the engine's stream), best of 3 rounds (the laptop GPU clock moves)."""
        self.bind(*xs)
        best = 1e9
        for _ in range(3):
            for _ in range(warmup):
                self.run()
            a, b = torch.cuda.Event(True), torch.cuda.Event(True)
            a.record(self.stream)
            for _ in range(iters):
                self.run()
            b.record(self.stream)
            b.synchronize()
            best = min(best, a.elapsed_time(b) / iters)
        return best


def layer_kinds(plan):
    """Layer names / types of a built engine (needs verbose_layers=True at build)."""
    e = trt.Runtime(LOG).deserialize_cuda_engine(plan)
    insp = e.create_engine_inspector()
    import json
    info = json.loads(insp.get_engine_information(trt.LayerInformationFormat.JSON))
    return [l if isinstance(l, str) else l.get("Name", "") + " | " + l.get("LayerType", "") for l in info["Layers"]]
