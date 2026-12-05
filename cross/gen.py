"""Generate the C++ plugins' kernel header from channellast/*.py, so the CUDA sources stay single-sourced.
    python cross/gen.py OUT_DIR          -> OUT_DIR/kernels.h (CUDA sources, NVRTC header, tactic and vector-type tables)
                                            + OUT_DIR/kernels/*.cu (one instance of each kernel, for `make kernels` with nvcc)
    python cross/gen.py --fingerprints   -> print the current fingerprints (paste into MIRRORED after updating plugins.cpp)
The kernels' text and the dwconv tactic table flow through as they are. The Python code that plugins.cpp re-implements in C++ (the
#define sets, output shapes, tile config, launch grid, kernel arguments) is fingerprinted: if it changes, this script fails until
plugins.cpp is updated to match and the fingerprints below are refreshed."""
import hashlib, inspect, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from channellast import conv, norm, plugin, pool, sample  # noqa: E402

# function -> sha256[:12] of its source, as mirrored in plugins.cpp
MIRRORED = {
    "plugin.ptx": "c9a86e196694",
    "plugin.ctype": "9eff55820116",
    "plugin.node": "3eedd6b3f581",
    "conv._config": "86b5c9c0d20d",
    "conv._dims": "d464e6732890",
    "conv._out": "51473b6549b5",
    "conv._out3": "24313a900c47",
    "conv.dwconv_desc": "35dec28598a3",
    "conv.dwconv_tune": "a76678a957c5",
    "conv.dwconv_aot": "366267bfe86e",
    "conv._emit_dw": "a631ce14113c",
    "pool._one": "e1372ba12866",
    "pool._dims": "f101a32b9d8a",
    "pool.pool_desc": "10697ebb081e",
    "pool.pool_aot": "a1182c97aa1d",
    "pool.emit": "9467aa410530",
    "pool._vec": "fdd978e1b245",
    "pool.pool_tune": "6eca4d608a4c",
    "sample.gs_desc": "76f99c216a8b",
    "sample.gs_aot": "a8c541b1ab7f",
    "sample.gs_emit": "9cc806369c82",
    "sample._vec": "85fdf8755fe1",
    "sample.gs_tune": "e6f5fdce7530",
    "sample.ra_desc": "109f43a7589d",
    "sample.ra_aot": "0784c5b426f8",
    "sample.ra_emit": "e1e406a30a3e",
    "norm._emit": "8857aa8e4d6d",
    "norm._config": "fe427e9abe13",
    "norm._dims": "5dcd6cc28813",
    "norm.gn_desc": "a909051e46a4",
    "norm.gn_tune": "3413c2565dbc",
    "norm.gn_aot": "09285780bdeb",
}
# kernel name -> (Python source string, signature plugins.cpp launches with)
KERNELS = {
    "dwconv": (conv.CUDA, " | ".join(["extern \"C\" __global__ void __launch_bounds__(256) dwconv(const T* __restrict__ x, const float* __restrict__ w, "
                          "const float* __restrict__ b, int N, int D, int H, int W, int OD, int OH, int OW, TO* __restrict__ y)"] * 2)),
    "pool": (pool.CUDA, "extern \"C\" __global__ void __launch_bounds__(256) pool(const T* __restrict__ x, int N, int D, int H, int W, "
             "int OD, int OH, int OW, T* __restrict__ y)"),
    "grid_sample": (sample.GS, "extern \"C\" __global__ void __launch_bounds__(256) grid_sample(const T* __restrict__ x, "
                    "const TG* __restrict__ grid, int N, int H, int W, int HO, int WO, T* __restrict__ y)"),
    "group_norm": (norm.CUDA, "extern \"C\" __global__ void __launch_bounds__(NT) group_norm(const T* __restrict__ x, "
                   "const float* __restrict__ scale, const float* __restrict__ bias, int N, int S, T* __restrict__ y)"),
    "roi_align": (sample.RA, "extern \"C\" __global__ void __launch_bounds__(256) roi_align(const T* __restrict__ x, "
                  "const T* __restrict__ rois, const int* __restrict__ bidx, int R, int H, int W, T* __restrict__ y)"),
}
# one instance per kernel for the nvcc compile check (defines as plugins.cpp would pass them)
SAMPLES = {
    "dwconv": dict(T="__half", TO="__half", C=96, KD=1, KH=7, KW=7, SD=1, SH=1, SW=1, PD=0, PH=3, PW=3, DD=1, DH=1, DW=1, TH=4, TW=4, VEC=2,
                   VT="unsigned int", VTO="unsigned int", WV="float2", H2=0, OUT_I8=0, QO="0.0f"),
    "dwconv_h2": dict(T="__half", TO="__half", C=96, KD=1, KH=7, KW=7, SD=1, SH=1, SW=1, PD=0, PH=3, PW=3, DD=1, DH=1, DW=1, TH=2, TW=8, VEC=2,
                      VT="unsigned int", VTO="unsigned int", WV="float2", H2=1, OUT_I8=0, QO="0.0f"),
    "dwconv_i8": dict(T="signed char", TO="signed char", C=96, KD=1, KH=7, KW=7, SD=1, SH=1, SW=1, PD=0, PH=3, PW=3, DD=1, DH=1, DW=1, TH=4,
                      TW=4, VEC=2, VT="unsigned short", VTO="unsigned short", WV="float2", H2=0, OUT_I8=1, QO="12.5f"),
    "pool": dict(T="__half", C=64, VEC=8, VT="uint4", KD=1, KH=3, KW=3, SD=1, SH=2, SW=2, PD=0, PH=1, PW=1, PD1=0, PH1=1, PW1=1, DD=1, DH=1, DW=1, MODE=0, CIP=0),
    "grid_sample": dict(T="__half", TG="__half", C=64, VEC=8, VT="uint4", NEAREST=0, PAD=0, ALIGN=0),
    "group_norm": dict(T="__half", C=64, CG=1, CB=16, VEC=4, VT="uint2", R=13, NT=1024, EPS="1e-05f"),
    "roi_align": dict(T="__half", C=64, OH=7, OW=7, SR=2, SCALE="0.25f", HALF=1, AVG=1),
}


def fingerprints():
    mods = {"plugin": plugin, "conv": conv, "norm": norm, "pool": pool, "sample": sample}
    out = {}
    for k in MIRRORED:
        m, f = k.split(".")
        out[k] = hashlib.sha256(inspect.getsource(getattr(mods[m], f)).encode()).hexdigest()[:12]
    return out


def check():
    errs = [f"  {k}: {MIRRORED[k] or '-'} -> {v}" for k, v in fingerprints().items() if MIRRORED[k] != v]
    for name, (src, sig) in KERNELS.items():
        got = " | ".join(" ".join(m.split()) for m in re.findall(r'extern "C" __global__[^{]*\)', src)) or "(no kernel found)"
        if got != sig:
            errs.append(f"  kernel {name} signature changed:\n    was {sig}\n    now {got}")
        if ')CL"' in src:
            errs.append(f"  kernel {name} contains the raw-string delimiter )CL\"")
    if errs:
        sys.exit("cross/gen.py: the Python side of the plugins changed; update cross/plugins.cpp to match, then the fingerprints in "
                 "MIRRORED (python cross/gen.py --fingerprints) / the signatures in KERNELS:\n" + "\n".join(errs))


def main():
    if sys.argv[1:] == ["--fingerprints"]:
        for k, v in fingerprints().items():
            print(f'    "{k}": "{v}",')
        return
    check()
    out = Path(sys.argv[1])
    (out / "kernels").mkdir(parents=True, exist_ok=True)
    lit = lambda s: f'R"CL({s})CL"'
    tac = lambda d: ", ".join(f"{{{t}, {th}, {tw}, {vec}}}" for t, (th, tw, vec) in d.items())
    vtac = lambda d: ", ".join(f"{{{t}, {v}}}" for t, v in d.items())
    ntac = lambda d: ", ".join(f"{{{t}, {cb}, {v}, {nt}}}" for t, (cb, v, nt) in d.items())
    names = lambda d: ", ".join(f'{{{n}, "{t}"}}' for n, t in d.items())
    h = ["// Generated by cross/gen.py from channellast/*.py. Do not edit.", "#pragma once", "namespace gen {",
         f"static const char* const HEADER = {lit(plugin.HEADER)};"]
    h += [f"static const char* const {name.upper()} = {lit(src)};" for name, (src, _) in KERNELS.items()]
    h += ["struct Tactic { int id, th, tw, vec; };", f"static const Tactic DW_TACTICS[] = {{{tac(conv.TACTICS)}}};",
          f"static const Tactic DW_H2_TACTICS[] = {{{tac(conv.H2_TACTICS)}}};",
          "struct VecTactic { int id, vec; };  // pool / grid_sample: channels per thread",
          f"static const VecTactic POOL_TACTICS[] = {{{vtac(pool.TACTICS)}}};", f"static const VecTactic GS_TACTICS[] = {{{vtac(sample.GS_TACTICS)}}};",
          "struct NormTactic { int id, cb, vec, nt; };  // group_norm: channels per block (at least), per thread, threads per block",
          f"static const NormTactic GN_TACTICS[] = {{{ntac(norm.TACTICS)}}};", f"static const int GN_CACHE = {norm.CACHE}, GN_MAX_CG = {norm.MAX_CG};",
          "struct VecType { int bytes; const char* name; };  // bytes: of the vector (VT), channels per weight load (WV)",
          f"static const VecType VT[] = {{{names(conv.VT)}}};", f"static const VecType WV[] = {{{names(conv.WV)}}};", "}  // namespace gen", ""]
    p = out / "kernels.h"
    text = "\n".join(h)
    if not p.exists() or p.read_text() != text:
        p.write_text(text)
    for name, defs in SAMPLES.items():
        src = KERNELS[name.split("_i8")[0].split("_h2")[0]][0]
        (out / "kernels" / f"{name}.cu").write_text("".join(f"#define {k} {v}\n" for k, v in defs.items()) + plugin.HEADER + src)
    print(p)


if __name__ == "__main__":
    main()
