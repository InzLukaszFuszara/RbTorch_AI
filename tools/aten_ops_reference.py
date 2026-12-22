"""Generate LibTorch CPU results for the 1.4 dispatcher bindings.

Every case calls the declaration through a C++ pointer whose type comes
from audit/aten-implemented*.tsv, so the overload is fixed by the AST type.
Inputs are deterministic float64 tensors and fixed scalar values. The
program records results and every tensor argument after the call (mutation),
or the fact that LibTorch rejected the inputs. Usage:

    python3 -B tools/aten_ops_reference.py "$RBTORCH_ATEN_OPS_REFERENCE"

The folder receives reference.cpp, cases.json and expected.jsonl.
"""
import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from libtorch import cxx_standard

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ("aten-implemented.tsv", "aten-implemented-2.tsv", "aten-implemented-3.tsv")
# Values are skipped for random draws, uninitialized memory and reads past the input
# (_compute_linear_combination with 3 coefficients for 2 rows). Shapes are still compared.
RANDOM = re.compile(r"rand|dropout|bernoulli|normal|uniform|multinomial|empty|random|poisson|"
                    r"exponential|cauchy|geometric|fused_moving_avg|choose_qparams|sobol|gamma|dirichlet|"
                    r"_make_dep_token|_compute_linear_combination")
# Cases that terminate the process instead of raising c10::Error on CPU.
UNSAFE = re.compile(r"cudnn|miopen|mps|_nnpack|_cufft|_cudnn|xpu|_has_same_storage_numel|"
                    r"_test_|_fused_sdp_choice|_jagged|_nested|_amp_update_scale|"
                    r"_assert|_print|_local_scalar_dense|_sparse|_values|_indices|"
                    r"_fbgemm|_mkldnn|mkldnn|_weight_int|_dyn_quant|_resize_output|_reshape_alias|"
                    r"_make_per|_make_dual|_unsafe|_unpack_dual|_functional|_propagate_xla|"
                    r"_chunk_cat|_foreach_copy|_cslt|_mixed_dtypes|_scaled|_int_mm|_triton|"
                    r"_efficient_attention|_flash_attention|_cummax|_cummin|_lazy_clone|"
                    r"_conv_depthwise|_sobol|_batch_norm_no_update|_native_batch_norm_legit|"
                    r"_upsample|_safe_softmax|_masked|_index_put_impl|_coalesce|_to_dense|"
                    r"_nested_|_copy_from|_ctc_loss|_cdist|_embedding_bag|_histogramdd|"
                    r"_linalg|_lstm_mps|_pad_packed|_pack_padded|_thnn|_weight_norm|"
                    r"_segment_reduce|_spdiags|_dimI|_dimV|_nnz|_new_zeros_with_same|"
                    r"_neg_view|_conj|_reshape_copy|_fw_primal|_validate|_addmm_activation")


def split(params):
    result, depth, current = [], 0, ""
    for char in params:
        depth += char in "<(" and 1 or 0
        depth -= char in ">)" and 1 or 0
        if char == "," and depth == 0:
            result.append(current.strip())
            current = ""
        else:
            current += char
    return result + ([current.strip()] if current.strip() else [])


def signature(text):
    head, params = text.split("(", 1)
    params, _, tail = params.rpartition(")")
    return head.strip(), split(params), tail.strip()


def value(param, index, symint):
    """Return (C++ expression, Ruby argument spec) or None for unsupported types."""
    if param in ("at::OptionalScalarRef", "at::OptionalTensorRef"):
        return f"{param}()", None
    if param.startswith("::std::optional<") or param.startswith("const ::std::optional<") \
            or param.startswith("at::Optional"):
        return "::std::nullopt", None
    table = {
        "const at::Tensor &": (f"t({index})", ["tensor", index]),
        "at::Tensor &": ("at::empty({0}, at::kDouble)", ["out"]),
        "at::TensorList": (f"std::vector<at::Tensor>{{t({index}), t({index + 1})}}", ["list", index]),
        "bool": ("false", False), "int64_t": ("1", 1), "double": ("0.5", 0.5),
        "const at::Scalar &": ("at::Scalar(2.0)", 2.0),
        "at::IntArrayRef": ("std::vector<int64_t>{1}", [1]),
        "c10::SymIntArrayRef": ("std::vector<c10::SymInt>{c10::SymInt(1)}", [1]),
        "c10::SymInt": ("c10::SymInt(1)", 1),
        "at::ScalarType": ("at::kDouble", "float64"),
        "at::Device": ("at::Device(at::kCPU)", "cpu"),
        "at::ArrayRef<at::Scalar>": ("std::vector<at::Scalar>{2.0, 2.0}", [2.0, 2.0]),
    }
    if param in table:
        return table[param]
    match = re.fullmatch(r"::std::array<bool, (\d)>", param)
    if match:
        count = int(match.group(1))
        return "std::array<bool, %d>{%s}" % (count, ", ".join(["true"] * count)), [True] * count
    return None


def cases():
    for filename in MANIFESTS:
        with (ROOT / "audit" / filename).open(encoding="utf-8") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                name = row["cpp"].rsplit("::", 1)[1]
                if UNSAFE.search(name) or "TensorOptions" in row["type"]:
                    continue
                result, params, tail = signature(row["type"])
                args = [value(param, index, "Sym" in row["type"]) for index, param in enumerate(params)]
                if None in args:
                    continue
                yield row, result, params, tail, args


def pointer(row, result, params, tail):
    joined = ", ".join(params)
    cpp = row["cpp"]
    if cpp.startswith("at::Tensor::"):
        return f"static_cast<{result} (at::Tensor::*)({joined}) {tail}>(&{cpp})"
    if cpp.startswith("at::symint::"):
        kind = "c10::SymInt" if "Sym" in row["type"] else "int64_t"
        return f"static_cast<{result} (*)({joined})>(&{cpp}<{kind}>)"
    return f"static_cast<{result} (*)({joined})>(&{cpp})"


PRELUDE = r'''#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <cmath>
#include <cstdio>
#include <tuple>
#include <string>
#include <sys/wait.h>
#include <type_traits>
#include <unistd.h>

static std::string out;
template <class... A>
static void put(const char* format, A... args) {
    char buffer[64];
    std::snprintf(buffer, sizeof buffer, format, args...);
    out += buffer;
}

static at::Tensor t(int i) {
    return at::arange(1, 7, at::kDouble).reshape({2, 3}).div(8).add(i * 0.25);
}

static void number(double v) {
    if (std::isnan(v)) put("\"nan\"");
    else if (std::isinf(v)) put(v > 0 ? "\"inf\"" : "\"-inf\"");
    else put("%.17g", v);
}

static void emit(const at::Tensor& x, bool values) {
    if (!x.defined()) { put("null"); return; }
    put("{\"dtype\":\"%s\",\"sizes\":[", c10::toString(x.scalar_type()));
    for (size_t i = 0; i < x.sizes().size(); ++i) put(i ? ",%lld" : "%lld", (long long)x.sizes()[i]);
    put("],\"strides\":[");
    if (x.layout() == at::kStrided)
        for (size_t i = 0; i < x.strides().size(); ++i) put(i ? ",%lld" : "%lld", (long long)x.strides()[i]);
    put("],\"values\":[");
    if (values && x.layout() == at::kStrided && !x.is_quantized() && x.numel() < 4096) {
        auto flat = (x.is_complex() ? at::view_as_real(x.resolve_conj()) : x)
                        .to(at::kDouble).contiguous().reshape(-1);
        for (int64_t i = 0; i < flat.numel(); ++i) { if (i) put(","); number(flat[i].item<double>()); }
    }
    put("]}");
}

static void emit(const std::vector<at::Tensor>& xs, bool values) {
    put("[");
    for (size_t i = 0; i < xs.size(); ++i) { if (i) put(","); emit(xs[i], values); }
    put("]");
}
static void emit(at::TensorList xs, bool values) { emit(xs.vec(), values); }
static void emit(bool v, bool) { put(v ? "true" : "false"); }
static void emit(int64_t v, bool) { put("%lld", (long long)v); }
static void emit(double v, bool) { number(v); }
static void emit(const c10::SymInt& v, bool) { put("%lld", (long long)v.expect_int()); }
static void emit(const at::Scalar& v, bool) { number(v.toDouble()); }
static void emit(at::ScalarType v, bool) { put("\"%s\"", c10::toString(v)); }
static void emit(at::QScheme v, bool) { put("\"%s\"", c10::toString(v).c_str()); }
template <class... T>
static void emit(const std::tuple<T...>& items, bool values) {
    put("[");
    std::apply([&](const auto&... item) { size_t n = 0; ((put(n++ ? "," : ""), emit(item, values)), ...); }, items);
    put("]");
}

template <class F, class... A>
static void run(int index, bool values, F call, A&&... args) {
    put("{\"case\":%d,", index);
    using R = std::invoke_result_t<F, A&...>;
    if constexpr (std::is_void_v<R>) {
        call(args...);
        put("\"result\":null");
    } else {
        auto&& result = call(args...);
        put("\"result\":");
        try {
            emit(result, values);
        } catch (const std::exception&) {
            // The call succeeded, but the result has no strides or values to read.
            out = "{\"case\":" + std::to_string(index) + ",\"unrecorded\":true}\n";
            return;
        }
    }
    put(",\"arguments\":[");
    size_t n = 0;
    auto arg = [&](const auto& item) {
        using T = std::decay_t<decltype(item)>;
        if constexpr (std::is_same_v<T, at::Tensor> || std::is_same_v<T, std::vector<at::Tensor>>) {
            put(n++ ? "," : "");
            emit(item, values);
        }
    };
    (arg(args), ...);
    put("]}\n");
}

using Case = void (*)(int);
'''


# Each case runs in a forked child: an abort or a crash does not stop the others.
MAIN = r'''
int main() {
    at::set_num_threads(1);
    const Case cases[] = {%s};
    for (int i = 0; i < static_cast<int>(sizeof cases / sizeof *cases); ++i) {
        std::fflush(stdout);
        pid_t child = fork();
        if (child == 0) {
            at::manual_seed(0);
            try {
                cases[i](i);
            } catch (const std::exception&) {
                out = "{\"case\":" + std::to_string(i) + ",\"error\":true}\n";
            }
            std::fputs(out.c_str(), stdout);
            std::fflush(stdout);
            _exit(0);
        }
        int status = 0;
        waitpid(child, &status, 0);
        if (!WIFEXITED(status)) std::printf("{\"case\":%%d,\"crash\":true}\n", i);
    }
    return 0;
}
'''


def generate(folder):
    source, entries = [PRELUDE], []
    for index, (row, result, params, tail, args) in enumerate(cases()):
        name = row["cpp"].rsplit("::", 1)[1]
        method = row["cpp"].startswith("at::Tensor::")
        values = "false" if RANDOM.search(name) else "true"
        exprs = [expr for expr, _ in args]
        call = pointer(row, result, params, tail)
        names = [f"a{i}" for i in range(len(exprs))]
        decls = "".join(f" auto {n} = {e};" for n, e in zip(names, exprs))
        if method:
            decls += " auto self = t(9);"
            names = ["self"] + names
            lam = f"[&](auto&, auto&... v) -> decltype(auto) {{ return (self.*{call})(v...); }}"
        else:
            lam = f"[&](auto&... v) -> decltype(auto) {{ return {call}(v...); }}"
        source.append(f"static void case_{len(entries)}(int i) {{{decls} run(i, {values}, {lam}, {', '.join(names)}); }}")
        entries.append({"id": row["id"], "cpp": row["cpp"], "type": row["type"], "values": values == "true",
                        "args": [spec for _, spec in args]})
    source.append(MAIN % ", ".join(f"case_{i}" for i in range(len(entries))))
    (folder / "reference.cpp").write_text("\n".join(source) + "\n", encoding="utf-8")
    (folder / "cases.json").write_text(json.dumps(entries), encoding="utf-8")
    return entries


if __name__ == "__main__":
    libtorch = Path(os.environ["LIBTORCH"]).resolve()
    directory = Path(sys.argv[1]).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    generate(directory)
    subprocess.run([os.environ.get("CXX", "c++"), f"-std={cxx_standard()}", "-O0", "-w", f"-I{libtorch}/include",
                    str(directory / "reference.cpp"), f"-L{libtorch}/lib", f"-Wl,-rpath,{libtorch}/lib",
                    "-ltorch_cpu", "-lc10", "-o", str(directory / "reference")], check=True)
    with (directory / "expected.jsonl").open("w", encoding="utf-8") as output:
        subprocess.run([directory / "reference"], stdout=output, check=True)
