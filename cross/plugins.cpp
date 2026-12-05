// nhwc::dwconv, nhwc::pool, nhwc::group_norm, nhwc::grid_sample, nhwc::roi_align as C++ TensorRT plugins (IPluginV3), for building engines of a rewritten
// ONNX without Python: trtexec --onnx=model.nhwc.onnx --dynamicPlugins=libchannellast_plugins.so
// Same as the Python AOT plugins in channellast/*.py: the CUDA source (generated kernels.h) gets the layer's constants as #defines and
// NVRTC compiles it to PTX for the GPU building the engine; the PTX is serialized into the engine, so running it needs no NVRTC.
// Everything here that mirrors Python code is fingerprinted by gen.py.
#include <NvInferRuntime.h>
#include <cuda.h>
#include <nvrtc.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "kernels.h"

#ifndef CUDA_INCLUDE
#define CUDA_INCLUDE "/usr/local/cuda/include"
#endif

using namespace nvinfer1;

namespace {

ILoggerFinder* gLoggerFinder = nullptr;

void log(ILogger::Severity s, std::string const& msg) {
    ILogger* l = gLoggerFinder ? gLoggerFinder->findLogger() : nullptr;
    std::string m = "[channellast] " + msg;
    if (l)
        l->log(s, m.c_str());
    else if (s <= ILogger::Severity::kWARNING)
        fprintf(stderr, "%s\n", m.c_str());
}

// ---- NVRTC: source -> PTX for compute_XY of the current GPU (CHANNELLAST_ARCH=87 overrides), cached like plugin.ptx
std::string arch() {
    if (char const* a = getenv("CHANNELLAST_ARCH")) return std::string("compute_") + a;
    cuInit(0);
    CUdevice d = 0;
    if (cuCtxGetDevice(&d) != CUDA_SUCCESS) cuDeviceGet(&d, 0);
    int ma = 0, mi = 0;
    cuDeviceGetAttribute(&ma, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, d);
    cuDeviceGetAttribute(&mi, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, d);
    return "compute_" + std::to_string(ma) + std::to_string(mi);
}

// plugin.include: the first of CHANNELLAST_CUDA_INCLUDE, $CUDA_HOME/include, $CUDA_PATH/include, the CUDA of the build (CUDA_INCLUDE,
// /usr/local/cuda/include on a Jetson) that has cuda_fp16.h
std::string include() {
    std::vector<std::string> dirs;
    if (char const* d = getenv("CHANNELLAST_CUDA_INCLUDE")) dirs.push_back(d);
    for (char const* k : {"CUDA_HOME", "CUDA_PATH"})
        if (char const* d = getenv(k)) dirs.push_back(std::string(d) + "/include");
    dirs.push_back(CUDA_INCLUDE);
    dirs.push_back("/usr/local/cuda/include");
    for (auto const& d : dirs)
        if (FILE* f = fopen((d + "/cuda_fp16.h").c_str(), "r")) {
            fclose(f);
            return d;
        }
    log(ILogger::Severity::kERROR, "cuda_fp16.h not found for NVRTC: set CHANNELLAST_CUDA_INCLUDE");
    return CUDA_INCLUDE;
}

std::string compile(std::string const& src) {
    static std::mutex mu;
    static std::map<std::string, std::string> cache;
    std::lock_guard<std::mutex> lock(mu);
    std::string const a = arch(), key = a + "\n" + src;
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    std::string const inc = include();
    std::string const oa = "--gpu-architecture=" + a, oi = "--include-path=" + inc;
    char const* opts[] = {oa.c_str(), "--std=c++17", oi.c_str()};
    nvrtcProgram p;
    if (nvrtcCreateProgram(&p, src.c_str(), "channellast", 0, nullptr, nullptr) != NVRTC_SUCCESS) return "";
    nvrtcResult r = nvrtcCompileProgram(p, 3, opts);
    std::string ptx;
    if (r != NVRTC_SUCCESS) {
        size_t n = 0;
        nvrtcGetProgramLogSize(p, &n);
        std::string msg(n, '\0');
        nvrtcGetProgramLog(p, &msg[0]);
        log(ILogger::Severity::kERROR, "NVRTC (" + a + ", include " + inc + "): " + msg);
    } else {
        size_t n = 0;
        nvrtcGetPTXSize(p, &n);
        ptx.resize(n);
        nvrtcGetPTX(p, &ptx[0]);
    }
    nvrtcDestroyProgram(&p);
    if (!ptx.empty()) cache[key] = ptx;
    return ptx;
}

char const* ctype(DataType t) {  // plugin.ctype
    switch (t) {
    case DataType::kHALF: return "__half";
    case DataType::kFLOAT: return "float";
    case DataType::kINT8: return "signed char";
    default: return "?";
    }
}

int size(DataType t) { return t == DataType::kINT8 ? 1 : t == DataType::kHALF ? 2 : 4; }

std::string num(double v, char const* fmt) {
    char b[64];
    snprintf(b, sizeof b, fmt, v);
    return b;
}

using Defines = std::vector<std::pair<char const*, std::string>>;

std::string source(Defines const& d, char const* kernel) {
    std::string s;
    for (auto const& kv : d) s += std::string("#define ") + kv.first + " " + kv.second + "\n";
    return s + gen::HEADER + kernel;
}

int64_t cdiv(int64_t a, int64_t b) { return (a + b - 1) / b; }

// ---- what a plugin type defines: attributes, types, shapes, the kernel source and its launch
struct Layer {  // runtime facts the kernel config depends on
    DataType in[3]{}, out{};
    int64_t c = 0;
    int tactic = 0;
    bool operator==(Layer const& o) const {
        return in[0] == o.in[0] && in[1] == o.in[1] && in[2] == o.in[2] && out == o.out && c == o.c && tactic == o.tactic;
    }
};

struct Launch {
    int64_t threads = 0;
    std::vector<int> ints;  // the kernel's int arguments, between the input and output pointers
    int block = 256;        // threads per block (threads is a multiple of it)
};

struct Op {
    char const* name;
    int nbInputs;
    std::vector<char const*> ints, floats;  // ONNX attributes (the node's other attributes, plugin_namespace / aot, are not used)
    std::vector<int> (*tactics)(DataType in);  // nullptr: one default tactic
    DataType (*outType)(DataType const* in, std::map<std::string, double> const& a);
    bool (*supports)(int pos, PluginTensorDesc const* io, std::map<std::string, double> const& a);
    int (*shape)(DimsExprs const* in, DimsExprs& out, IExprBuilder& e, std::map<std::string, double> const& a);
    std::string (*code)(Layer const& l, std::map<std::string, double> const& a);  // full source with the #defines
    Launch (*launch)(PluginTensorDesc const* in, Layer const& l, std::map<std::string, double> const& a);
};

using A = std::map<std::string, double>;
int I(A const& a, char const* k) { return (int) a.at(k); }

IDimensionExpr const* K(IExprBuilder& e, int64_t v) { return e.constant(v); }
IDimensionExpr const* op(IExprBuilder& e, DimensionOperation o, IDimensionExpr const* x, IDimensionExpr const* y) {
    return e.operation(o, *x, *y);
}

// conv._out: (size + p0 + p1 - d (k - 1) - 1) // s + 1
int64_t outLen(int64_t n, int k, int s, int p0, int p1, int d) { return (n + p0 + p1 - d * (k - 1) - 1) / s + 1; }
IDimensionExpr const* outLen(IExprBuilder& e, IDimensionExpr const* n, int k, int s, int p0, int p1, int d) {
    auto x = op(e, DimensionOperation::kSUM, n, K(e, p0 + p1 - d * (k - 1) - 1));
    return op(e, DimensionOperation::kSUM, op(e, DimensionOperation::kFLOOR_DIV, x, K(e, s)), K(e, 1));
}

// ======== nhwc::dwconv (conv.py)
char const* const AX[3] = {"d", "h", "w"};
int at(A const& a, char const* p, int i, char const* q = "") { return I(a, (std::string(p) + AX[i] + q).c_str()); }

// conv._dims as numbers: (N, D, H, W, C) of [N, *spatial, C], or of [N*D*H*W, C] when fh != 0
void dwDims(Dims const& x, A const& a, int64_t v[5]) {
    int nd = I(a, "nd"), fd = I(a, "fd"), fh = I(a, "fh"), fw = I(a, "fw");
    if (fh) {
        v[0] = x.d[0] / ((int64_t) fd * fh * fw), v[1] = fd, v[2] = fh, v[3] = fw, v[4] = x.d[1];
        return;
    }
    v[0] = x.d[0];
    for (int i = 0; i < 3; i++) v[1 + i] = i < 3 - nd ? 1 : x.d[1 + i - (3 - nd)];
    v[4] = x.d[nd + 1];
}

DataType dwOutType(DataType const* in, A const& a) {
    switch (I(a, "ot")) {
    case 1: return DataType::kHALF;
    case 2: return DataType::kFLOAT;
    case 3: return DataType::kINT8;
    default: return in[0];
    }
}

bool dwSupports(int pos, PluginTensorDesc const* io, A const& a) {
    DataType t = io[pos].type;
    if (pos == 0) return t == DataType::kHALF || t == DataType::kFLOAT || t == DataType::kINT8;
    if (pos < 3) return t == DataType::kFLOAT;
    return t == dwOutType(&io[0].type, a);
}

int dwShape(DimsExprs const* in, DimsExprs& out, IExprBuilder& e, A const& a) {
    int nd = I(a, "nd"), fd = I(a, "fd"), fh = I(a, "fh"), fw = I(a, "fw");
    DimsExprs const& x = in[0];
    if (fh) {
        int64_t o = 1, f[3] = {fd, fh, fw};
        for (int i = 0; i < 3; i++)
            o *= outLen(f[i], at(a, "k", i), at(a, "s", i), at(a, "p", i, "0"), at(a, "p", i, "1"), at(a, "d", i));
        out.nbDims = 2;
        out.d[0] = op(e, DimensionOperation::kPROD, op(e, DimensionOperation::kFLOOR_DIV, x.d[0], K(e, (int64_t) fd * fh * fw)), K(e, o));
        out.d[1] = x.d[1];
        return 0;
    }
    out.nbDims = nd + 2;
    out.d[0] = x.d[0];
    for (int j = 0; j < nd; j++) {
        int i = 3 - nd + j;
        out.d[1 + j] = outLen(e, x.d[1 + j], at(a, "k", i), at(a, "s", i), at(a, "p", i, "0"), at(a, "p", i, "1"), at(a, "d", i));
    }
    out.d[nd + 1] = x.d[nd + 1];
    return 0;
}

// conv._config: (TH, TW, VEC, H2) of the tactic: the half2 kernel and its tile table for FP16 input with even C, else the generic
// kernel; unknown ids take the table's id 1; 1D: one row of TH*TW; VEC halved until it divides C
template <size_t K> gen::Tactic find(gen::Tactic const (&table)[K], int id) {
    gen::Tactic t = table[0];
    for (auto const& x : table)
        if (x.id == 1) t = x;
    for (auto const& x : table)
        if (x.id == id) t = x;
    return t;
}

void dwConfig(Layer const& l, A const& a, int& th, int& tw, int& vec, bool& h2) {
    h2 = l.in[0] == DataType::kHALF && l.c % 2 == 0;
    gen::Tactic t = h2 ? find(gen::DW_H2_TACTICS, l.tactic) : find(gen::DW_TACTICS, l.tactic);
    th = t.th, tw = t.tw, vec = t.vec;
    if (I(a, "nd") == 1) tw = th * tw, th = 1;
    while (l.c % vec) vec /= 2;
}

std::string wv(int vec) {
    for (auto const& v : gen::WV)
        if (v.bytes == vec) return v.name;
    return "?";
}

std::string vt(int bytes) {
    for (auto const& v : gen::VT)
        if (v.bytes == bytes) return v.name;
    return "?";
}

std::string dwCode(Layer const& l, A const& a) {
    int th, tw, vec;
    bool h2;
    dwConfig(l, a, th, tw, vec, h2);
    auto s = [&](char const* k) { return std::to_string(I(a, k)); };
    Defines d = {{"T", ctype(l.in[0])}, {"TO", ctype(l.out)}, {"C", std::to_string(l.c)}, {"KD", s("kd")}, {"KH", s("kh")}, {"KW", s("kw")},
                 {"SD", s("sd")}, {"SH", s("sh")}, {"SW", s("sw")}, {"PD", s("pd0")}, {"PH", s("ph0")}, {"PW", s("pw0")}, {"DD", s("dd")},
                 {"DH", s("dh")}, {"DW", s("dw")}, {"TH", std::to_string(th)}, {"TW", std::to_string(tw)}, {"VEC", std::to_string(vec)},
                 {"VT", vt(vec * size(l.in[0]))}, {"VTO", vt(vec * size(l.out))}, {"WV", wv(vec)},
                 {"H2", h2 ? "1" : "0"}, {"OUT_I8", l.out == DataType::kINT8 ? "1" : "0"},
                 {"QO", num((double) (float) a.at("qo"), "%.17g") + "f"}};
    return source(d, gen::DWCONV);
}

Launch dwLaunch(PluginTensorDesc const* in, Layer const& l, A const& a) {
    int64_t v[5];
    dwDims(in[0].dims, a, v);
    int64_t o[3];
    for (int i = 0; i < 3; i++) o[i] = outLen(v[1 + i], at(a, "k", i), at(a, "s", i), at(a, "p", i, "0"), at(a, "p", i, "1"), at(a, "d", i));
    int th, tw, vec;
    bool h2;
    dwConfig(l, a, th, tw, vec, h2);
    return {v[0] * o[0] * cdiv(o[1], th) * cdiv(o[2], tw) * (l.c / vec),
            {(int) v[0], (int) v[1], (int) v[2], (int) v[3], (int) o[0], (int) o[1], (int) o[2]}};
}

// ======== nhwc::pool (pool.py)
// pool._one: output length, with ceil_mode the last window must start inside the input or the left pad
int64_t poolLen(int64_t n, int k, int s, int p0, int p1, int d, int ceil) {
    int64_t span = n + p0 + p1 - d * (k - 1) - 1;
    if (!ceil) return span / s + 1;
    int64_t a = (span + s - 1) / s + 1, b = (n + p0 - 1) / s + 1;
    return a < b ? a : b;
}

IDimensionExpr const* poolLen(IExprBuilder& e, IDimensionExpr const* n, int k, int s, int p0, int p1, int d, int ceil) {
    auto span = op(e, DimensionOperation::kSUM, n, K(e, p0 + p1 - d * (k - 1) - 1));
    if (!ceil) return op(e, DimensionOperation::kSUM, op(e, DimensionOperation::kFLOOR_DIV, span, K(e, s)), K(e, 1));
    auto x = op(e, DimensionOperation::kSUM, op(e, DimensionOperation::kCEIL_DIV, span, K(e, s)), K(e, 1));
    auto y = op(e, DimensionOperation::kSUM,
                op(e, DimensionOperation::kFLOOR_DIV, op(e, DimensionOperation::kSUM, n, K(e, p0 - 1)), K(e, s)), K(e, 1));
    return op(e, DimensionOperation::kMIN, x, y);
}

DataType sameType(DataType const* in, A const&) { return in[0]; }

bool floatTypes(DataType t) { return t == DataType::kHALF || t == DataType::kFLOAT; }

bool poolSupports(int pos, PluginTensorDesc const* io, A const&) {
    return pos == 0 ? floatTypes(io[0].type) : io[pos].type == io[0].type;
}

int poolShape(DimsExprs const* in, DimsExprs& out, IExprBuilder& e, A const& a) {
    int nd = I(a, "nd"), ceil = I(a, "ceil");
    out.nbDims = nd + 2;
    out.d[0] = in[0].d[0];
    for (int j = 0; j < nd; j++) {
        int i = 3 - nd + j;
        out.d[1 + j] = poolLen(e, in[0].d[1 + j], at(a, "k", i), at(a, "s", i), at(a, "p", i, "0"), at(a, "p", i, "1"), at(a, "d", i), ceil);
    }
    out.d[nd + 1] = in[0].d[nd + 1];
    return 0;
}

// pool._vec / sample._vec: channels per thread of the tactic (unknown ids take id 1), halved until it divides C and the load is <= 16 bytes
template <size_t K> int vecOf(gen::VecTactic const (&table)[K], int id, int64_t c, DataType t) {
    int vec = table[0].vec;
    for (auto const& x : table)
        if (x.id == 1) vec = x.vec;
    for (auto const& x : table)
        if (x.id == id) vec = x.vec;
    while (c % vec || vec * size(t) > 16) vec /= 2;
    return vec;
}

std::string poolCode(Layer const& l, A const& a) {
    auto s = [&](char const* k) { return std::to_string(I(a, k)); };
    int vec = vecOf(gen::POOL_TACTICS, l.tactic, l.c, l.in[0]);
    Defines d = {{"T", ctype(l.in[0])}, {"C", std::to_string(l.c)}, {"VEC", std::to_string(vec)}, {"VT", vt(vec * size(l.in[0]))}, {"KD", s("kd")}, {"KH", s("kh")}, {"KW", s("kw")}, {"SD", s("sd")},
                 {"SH", s("sh")}, {"SW", s("sw")}, {"PD", s("pd0")}, {"PH", s("ph0")}, {"PW", s("pw0")}, {"PD1", s("pd1")}, {"PH1", s("ph1")},
                 {"PW1", s("pw1")}, {"DD", s("dd")}, {"DH", s("dh")}, {"DW", s("dw")}, {"MODE", s("mode")}, {"CIP", s("cip")}};
    return source(d, gen::POOL);
}

Launch poolLaunch(PluginTensorDesc const* in, Layer const& l, A const& a) {
    int nd = I(a, "nd");
    Dims const& x = in[0].dims;
    int64_t v[4] = {x.d[0], 1, 1, 1}, o[3];
    for (int j = 0; j < nd; j++) v[1 + 3 - nd + j] = x.d[1 + j];
    for (int i = 0; i < 3; i++)
        o[i] = poolLen(v[1 + i], at(a, "k", i), at(a, "s", i), at(a, "p", i, "0"), at(a, "p", i, "1"), at(a, "d", i), I(a, "ceil"));
    int vec = vecOf(gen::POOL_TACTICS, l.tactic, l.c, l.in[0]);
    return {v[0] * o[0] * o[1] * o[2] * (l.c / vec), {(int) v[0], (int) v[1], (int) v[2], (int) v[3], (int) o[0], (int) o[1], (int) o[2]}};
}

// ======== nhwc::grid_sample (sample.py): x [N, H, W, C], grid [N, Ho, Wo, 2] -> [N, Ho, Wo, C]
bool gsSupports(int pos, PluginTensorDesc const* io, A const&) {
    return pos == 1 ? floatTypes(io[1].type) : pos == 0 ? floatTypes(io[0].type) : io[pos].type == io[0].type;
}

int gsShape(DimsExprs const* in, DimsExprs& out, IExprBuilder&, A const&) {
    out.nbDims = 4;
    out.d[0] = in[0].d[0], out.d[1] = in[1].d[1], out.d[2] = in[1].d[2], out.d[3] = in[0].d[3];
    return 0;
}

std::string gsCode(Layer const& l, A const& a) {
    int vec = vecOf(gen::GS_TACTICS, l.tactic, l.c, l.in[0]);
    Defines d = {{"T", ctype(l.in[0])}, {"TG", ctype(l.in[1])}, {"C", std::to_string(l.c)}, {"VEC", std::to_string(vec)},
                 {"VT", vt(vec * size(l.in[0]))}, {"NEAREST", std::to_string(I(a, "nearest"))},
                 {"PAD", std::to_string(I(a, "pad"))}, {"ALIGN", std::to_string(I(a, "align"))}};
    return source(d, gen::GRID_SAMPLE);
}

Launch gsLaunch(PluginTensorDesc const* in, Layer const& l, A const&) {
    Dims const &x = in[0].dims, &g = in[1].dims;
    int vec = vecOf(gen::GS_TACTICS, l.tactic, l.c, l.in[0]);
    return {x.d[0] * g.d[1] * g.d[2] * (l.c / vec), {(int) x.d[0], (int) x.d[1], (int) x.d[2], (int) g.d[1], (int) g.d[2]}};
}

// ======== nhwc::group_norm (norm.py): x [N, *S, C] (or [N*s, C] when flat), scale / bias [C] FP32 -> like x
bool gnSupports(int pos, PluginTensorDesc const* io, A const&) {
    if (pos == 0) return floatTypes(io[0].type);
    if (pos < 3) return io[pos].type == DataType::kFLOAT;
    return io[pos].type == io[0].type;
}

int gnShape(DimsExprs const* in, DimsExprs& out, IExprBuilder&, A const&) {
    out = in[0];
    return 0;
}

// norm._config: (CB, VEC, NT, R) of the tactic
void gnConfig(Layer const& l, A const& a, int& cb, int& vec, int& nt, int& r) {
    int G = I(a, "groups"), cg = (int) l.c / G, S = I(a, "s");
    gen::NormTactic t = gen::GN_TACTICS[0];
    for (auto const& x : gen::GN_TACTICS)
        if (x.id == 1) t = x;
    for (auto const& x : gen::GN_TACTICS)
        if (x.id == l.tactic) t = x;
    int m = 1, hi = G < gen::GN_MAX_CG / cg ? G : gen::GN_MAX_CG / cg;
    for (int k = (t.cb + cg - 1) / cg > 1 ? (t.cb + cg - 1) / cg : 1; k <= hi; k++)
        if (G % k == 0) {
            m = k;
            break;
        }
    cb = cg * m, vec = t.vec, nt = t.nt;
    while (vec > 1 && (cb % vec || vec * size(l.in[0]) > 16 || nt * vec > 4096)) vec /= 2;
    while (cb / vec > nt) nt *= 2;
    int pl = nt / (cb / vec), rmax = gen::GN_CACHE / (vec * size(l.in[0]));
    r = S ? (int) (rmax < (S + pl - 1) / pl ? rmax : (S + pl - 1) / pl) : rmax;
    if (r < 1) r = 1;
}

std::string gnCode(Layer const& l, A const& a) {
    int cb, vec, nt, r;
    gnConfig(l, a, cb, vec, nt, r);
    Defines d = {{"T", ctype(l.in[0])}, {"C", std::to_string(l.c)}, {"CG", std::to_string(l.c / I(a, "groups"))}, {"CB", std::to_string(cb)},
                 {"VEC", std::to_string(vec)}, {"VT", vt(vec * size(l.in[0]))}, {"R", std::to_string(r)}, {"NT", std::to_string(nt)},
                 {"EPS", num((double) (float) a.at("eps"), "%.9g") + "f"}};
    return source(d, gen::GROUP_NORM);
}

// norm._dims: (N, S) of [N, *spatial, C], or of [N*s, C] when flat
Launch gnLaunch(PluginTensorDesc const* in, Layer const& l, A const& a) {
    Dims const& x = in[0].dims;
    int64_t n = x.d[0], s = 1;
    if (I(a, "flat"))
        s = I(a, "s"), n = x.d[0] / s;
    else
        for (int i = 1; i < x.nbDims - 1; i++) s *= x.d[i];
    int cb, vec, nt, r;
    gnConfig(l, a, cb, vec, nt, r);
    Launch L{n * (l.c / cb) * nt, {(int) n, (int) s}};
    L.block = nt;
    return L;
}

// ======== nhwc::roi_align (sample.py): x [N, H, W, C], rois [R, 4], batch index [R] int32 -> [R, oh, ow, C]
bool raSupports(int pos, PluginTensorDesc const* io, A const&) {
    if (pos == 0) return floatTypes(io[0].type);
    if (pos == 2) return io[2].type == DataType::kINT32;
    return io[pos].type == io[0].type;
}

int raShape(DimsExprs const* in, DimsExprs& out, IExprBuilder& e, A const& a) {
    out.nbDims = 4;
    out.d[0] = in[1].d[0], out.d[1] = K(e, I(a, "oh")), out.d[2] = K(e, I(a, "ow")), out.d[3] = in[0].d[3];
    return 0;
}

std::string raCode(Layer const& l, A const& a) {
    auto s = [&](char const* k) { return std::to_string(I(a, k)); };
    Defines d = {{"T", ctype(l.in[0])}, {"C", std::to_string(l.c)}, {"OH", s("oh")}, {"OW", s("ow")}, {"SR", s("sr")},
                 {"SCALE", num((double) (float) a.at("scale"), "%.9g") + "f"}, {"HALF", s("half")}, {"AVG", s("avg")}};
    return source(d, gen::ROI_ALIGN);
}

Launch raLaunch(PluginTensorDesc const* in, Layer const& l, A const& a) {
    int64_t r = in[1].dims.d[0];
    return {r * I(a, "oh") * I(a, "ow") * l.c, {(int) r, (int) in[0].dims.d[1], (int) in[0].dims.d[2]}};
}

// conv.dwconv_tune: FP16 input times the half2 tiles, the others the generic ones
std::vector<int> dwTactics(DataType in) {
    std::vector<int> t;
    if (in == DataType::kHALF)
        for (auto const& x : gen::DW_H2_TACTICS) t.push_back(x.id);
    else
        for (auto const& x : gen::DW_TACTICS) t.push_back(x.id);
    return t;
}

// pool.pool_tune / sample.gs_tune / norm.gn_tune: every tactic for FP16 and FP32
std::vector<int> poolTactics(DataType) {
    std::vector<int> t;
    for (auto const& x : gen::POOL_TACTICS) t.push_back(x.id);
    return t;
}

std::vector<int> gsTactics(DataType) {
    std::vector<int> t;
    for (auto const& x : gen::GS_TACTICS) t.push_back(x.id);
    return t;
}

std::vector<int> gnTactics(DataType) {
    std::vector<int> t;
    for (auto const& x : gen::GN_TACTICS) t.push_back(x.id);
    return t;
}

Op const OPS[] = {
    {"dwconv", 3, {"nd", "kd", "kh", "kw", "sd", "sh", "sw", "pd0", "ph0", "pw0", "pd1", "ph1", "pw1", "dd", "dh", "dw", "fd", "fh", "fw", "ot"},
     {"qo"}, dwTactics, dwOutType, dwSupports, dwShape, dwCode, dwLaunch},
    {"pool", 1, {"nd", "kd", "kh", "kw", "sd", "sh", "sw", "pd0", "ph0", "pw0", "pd1", "ph1", "pw1", "dd", "dh", "dw", "mode", "cip", "ceil"},
     {}, poolTactics, sameType, poolSupports, poolShape, poolCode, poolLaunch},
    {"group_norm", 3, {"groups", "s", "flat"}, {"eps"}, gnTactics, sameType, gnSupports, gnShape, gnCode, gnLaunch},
    {"grid_sample", 2, {"nearest", "pad", "align"}, {}, gsTactics, sameType, gsSupports, gsShape, gsCode, gsLaunch},
    {"roi_align", 3, {"oh", "ow", "sr", "half", "avg"}, {"scale"}, nullptr, sameType, raSupports, raShape, raCode, raLaunch},
};

char const* const NS = "nhwc";
char const* const VERSION = "1";

// ======== the IPluginV3 shared by the five ops
class Plugin : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
public:
    Plugin(Op const& op, A attrs) : mOp(op), mA(std::move(attrs)) {}
    Plugin(Plugin const& o) : mOp(o.mOp), mA(o.mA), mLayer(o.mLayer), mPtxLayer(o.mPtxLayer), mKnown(o.mKnown), mPtx(o.mPtx) {}
    ~Plugin() override {
        if (mModule) cuModuleUnload(mModule);
    }

    // IPluginV3
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        return static_cast<IPluginV3OneRuntime*>(this);
    }
    IPluginV3* clone() noexcept override { return new Plugin(*this); }

    // core
    char const* getPluginName() const noexcept override { return mOp.name; }
    char const* getPluginVersion() const noexcept override { return VERSION; }
    char const* getPluginNamespace() const noexcept override { return NS; }

    // build
    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t getOutputDataTypes(DataType* out, int32_t, DataType const* in, int32_t) const noexcept override {
        out[0] = mOp.outType(in, mA);
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t, DimsExprs const*, int32_t, DimsExprs* out, int32_t, IExprBuilder& e) noexcept override {
        return mOp.shape(in, out[0], e, mA);
    }
    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* io, int32_t nIn, int32_t nOut) noexcept override {
        if (io[pos].desc.format != TensorFormat::kLINEAR) return false;
        std::vector<PluginTensorDesc> d(nIn + nOut);
        for (int i = 0; i <= pos; i++) d[i] = io[i].desc;
        return mOp.supports(pos, d.data(), mA);
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t nIn, DynamicPluginTensorDesc const* out, int32_t) noexcept override {
        std::vector<PluginTensorDesc> d(nIn);
        for (int i = 0; i < nIn; i++) d[i] = in[i].desc;
        remember(d.data(), nIn, out[0].desc);
        return 0;
    }
    int32_t getNbTactics() noexcept override { return mOp.tactics ? (int32_t) mOp.tactics(mLayer.in[0]).size() : 0; }
    int32_t getValidTactics(int32_t* t, int32_t n) noexcept override {  // after configurePlugin: mLayer has the input type
        std::vector<int> v = mOp.tactics ? mOp.tactics(mLayer.in[0]) : std::vector<int>();
        for (int i = 0; i < n && i < (int) v.size(); i++) t[i] = v[i];
        return 0;
    }

    // runtime
    int32_t setTactic(int32_t t) noexcept override {
        mLayer.tactic = t;
        return 0;
    }
    int32_t onShapeChange(PluginTensorDesc const* in, int32_t nIn, PluginTensorDesc const* out, int32_t) noexcept override {
        remember(in, nIn, out[0]);
        return 0;
    }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }

    int32_t enqueue(PluginTensorDesc const* in, PluginTensorDesc const* out, void const* const* inputs, void* const* outputs, void*,
                    cudaStream_t stream) noexcept override {
        remember(in, mOp.nbInputs, out[0]);
        if (!load()) return 1;
        Launch l = mOp.launch(in, mLayer, mA);
        if (l.threads <= 0) return 0;
        std::vector<void*> args;
        for (int i = 0; i < mOp.nbInputs; i++) args.push_back(const_cast<void**>(&inputs[i]));
        for (int& v : l.ints) args.push_back(&v);
        args.push_back(const_cast<void**>(&outputs[0]));
        CUresult r = cuLaunchKernel(mFunc, (unsigned) cdiv(l.threads, l.block), 1, 1, (unsigned) l.block, 1, 1, 0, (CUstream) stream, args.data(),
                                    nullptr);
        if (r != CUDA_SUCCESS) {
            log(ILogger::Severity::kERROR, std::string(mOp.name) + ": cuLaunchKernel failed " + std::to_string(r));
            return 1;
        }
        return 0;
    }

    PluginFieldCollection const* getFieldsToSerialize() noexcept override {
        if (mKnown && !(mPtxLayer == mLayer)) {
            mPtx = compile(mOp.code(mLayer, mA));
            mPtxLayer = mLayer;
        }
        mState = {(int32_t) mLayer.in[0], (int32_t) mLayer.in[1], (int32_t) mLayer.in[2], (int32_t) mLayer.out, (int32_t) mLayer.c,
                  mLayer.tactic, (int32_t) mKnown};
        mFields.clear();
        for (auto const& kv : mA) mFields.emplace_back(kv.first.c_str(), &kv.second, PluginFieldType::kFLOAT64, 1);
        mFields.emplace_back("_layer", mState.data(), PluginFieldType::kINT32, (int32_t) mState.size());
        if (mKnown && mPtxLayer == mLayer && !mPtx.empty())
            mFields.emplace_back("_ptx", mPtx.data(), PluginFieldType::kCHAR, (int32_t) mPtx.size());
        mFc.nbFields = (int32_t) mFields.size();
        mFc.fields = mFields.data();
        return &mFc;
    }

    // deserialization: the layer facts and the PTX built for them
    void restore(std::vector<int32_t> const& s, std::string ptx) {
        if (s.size() < 7) return;
        mLayer.in[0] = (DataType) s[0], mLayer.in[1] = (DataType) s[1], mLayer.in[2] = (DataType) s[2], mLayer.out = (DataType) s[3];
        mLayer.c = s[4], mLayer.tactic = s[5], mKnown = s[6] != 0;
        if (mKnown && !ptx.empty()) mPtx = std::move(ptx), mPtxLayer = mLayer;
    }

private:
    void remember(PluginTensorDesc const* in, int nIn, PluginTensorDesc const& out) {
        for (int i = 0; i < 3; i++) mLayer.in[i] = i < nIn ? in[i].type : DataType::kFLOAT;
        mLayer.out = out.type;
        mLayer.c = in[0].dims.d[in[0].dims.nbDims - 1];  // channels: last axis, fixed at build time
        mKnown = mLayer.c > 0;
    }

    bool load() {
        if (mModule && mModuleLayer == mLayer) return true;
        if (!(mPtxLayer == mLayer) || mPtx.empty()) {
            mPtx = compile(mOp.code(mLayer, mA));
            mPtxLayer = mLayer;
            if (mPtx.empty()) return false;
        }
        if (mModule) cuModuleUnload(mModule), mModule = nullptr;
        CUresult r = cuModuleLoadData(&mModule, mPtx.c_str());
        if (r == CUDA_SUCCESS) r = cuModuleGetFunction(&mFunc, mModule, mOp.name);
        if (r != CUDA_SUCCESS) {
            log(ILogger::Severity::kERROR, std::string(mOp.name) + ": loading the PTX failed " + std::to_string(r));
            return false;
        }
        mModuleLayer = mLayer;
        return true;
    }

    Op const& mOp;
    A mA;
    Layer mLayer, mPtxLayer, mModuleLayer;
    bool mKnown = false;
    std::string mPtx;
    CUmodule mModule = nullptr;
    CUfunction mFunc = nullptr;
    std::vector<int32_t> mState;
    std::vector<PluginField> mFields;
    PluginFieldCollection mFc{};
};

class Creator : public IPluginCreatorV3One {
public:
    explicit Creator(Op const& op) : mOp(op) {
        for (auto n : op.ints) mFields.emplace_back(n, nullptr, PluginFieldType::kINT32, 1);
        for (auto n : op.floats) mFields.emplace_back(n, nullptr, PluginFieldType::kFLOAT32, 1);
        mFc.nbFields = (int32_t) mFields.size();
        mFc.fields = mFields.data();
    }
    char const* getPluginName() const noexcept override { return mOp.name; }
    char const* getPluginVersion() const noexcept override { return VERSION; }
    char const* getPluginNamespace() const noexcept override { return NS; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &mFc; }

    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        A a;
        std::vector<int32_t> state;
        std::string ptx;
        for (int i = 0; fc && i < fc->nbFields; i++) {
            PluginField const& f = fc->fields[i];
            std::string n = f.name ? f.name : "";
            if (n == "_layer" && f.type == PluginFieldType::kINT32)
                state.assign((int32_t const*) f.data, (int32_t const*) f.data + f.length);
            else if (n == "_ptx")
                ptx.assign((char const*) f.data, f.length);
            else if (f.length >= 1 && f.data) {
                switch (f.type) {
                case PluginFieldType::kINT32: a[n] = *(int32_t const*) f.data; break;
                case PluginFieldType::kINT64: a[n] = (double) *(int64_t const*) f.data; break;
                case PluginFieldType::kINT16: a[n] = *(int16_t const*) f.data; break;
                case PluginFieldType::kINT8: a[n] = *(int8_t const*) f.data; break;
                case PluginFieldType::kFLOAT32: a[n] = *(float const*) f.data; break;
                case PluginFieldType::kFLOAT64: a[n] = *(double const*) f.data; break;
                default: break;
                }
            }
        }
        A known;
        for (auto lists : {&mOp.ints, &mOp.floats})
            for (auto n : *lists) {
                if (!a.count(n)) {
                    log(ILogger::Severity::kERROR, std::string(mOp.name) + ": missing attribute " + n);
                    return nullptr;
                }
                known[n] = a[n];
            }
        auto p = new Plugin(mOp, known);
        p->restore(state, std::move(ptx));
        return p;
    }

private:
    Op const& mOp;
    std::vector<PluginField> mFields;
    PluginFieldCollection mFc{};
};

std::vector<std::unique_ptr<Creator>>& creators() {
    static std::vector<std::unique_ptr<Creator>> c;
    if (c.empty())
        for (auto const& op : OPS) c.emplace_back(new Creator(op));
    return c;
}

}  // namespace

// IPluginRegistry::loadLibrary (trtexec --dynamicPlugins, IPluginRegistry::loadLibrary in an application) calls these two.
extern "C" __attribute__((visibility("default"))) void setLoggerFinder(ILoggerFinder* finder) { gLoggerFinder = finder; }

extern "C" __attribute__((visibility("default"))) IPluginCreatorInterface* const* getCreators(int32_t& n) {
    static std::vector<IPluginCreatorInterface*> list;
    if (list.empty())
        for (auto& c : creators()) list.push_back(c.get());
    n = (int32_t) list.size();
    return list.data();
}

// Plain dlopen (DeepStream nvinfer custom-lib-path, trtexec --staticPlugins): build with STATIC_REGISTER=1 so the creators register
// themselves when the library loads (loadLibrary refuses a library whose plugins are already registered, so not both).
#ifdef STATIC_REGISTER
namespace {
struct Registrar {
    Registrar() {
        for (auto& c : creators()) getPluginRegistry()->registerCreator(*c, NS);
    }
} const gRegistrar;
}  // namespace
#endif
