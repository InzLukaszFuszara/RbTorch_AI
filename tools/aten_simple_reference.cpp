// LibTorch CPU results for test/aten_simple_test.rb (batch 5 of stage 1.4).
// Each line holds a case name and the value in Ruby inspect notation.
#include <ATen/ATen.h>
#include <ATen/Context.h>
#include <ATen/ExpandUtils.h>
#include <ATen/NamedTensorUtils.h>
#include <ATen/Parallel.h>
#include <ATen/SavedTensorHooks.h>
#include <ATen/TensorGeometry.h>
#include <ATen/Version.h>
#include <ATen/WrapDimUtils.h>
#include <iostream>
#include <string>
#include <vector>

template <class T>
std::string show(const std::vector<T>& items) {
    std::string text = "[";
    for (size_t i = 0; i < items.size(); ++i) text += (i ? ", " : "") + std::to_string(items[i]);
    return text + "]";
}
std::string show(at::IntArrayRef items) { return show(items.vec()); }
std::string show(bool value) { return value ? "true" : "false"; }
std::string show(const std::string& value) {
    std::string text = "\"";
    for (char c : value) {
        if (c == '\n') text += "\\n";
        else if (c == '"' || c == '\\') text += std::string("\\") + c;
        else text += c;
    }
    return text + "\"";
}
template <class T, std::enable_if_t<std::is_integral_v<T> && !std::is_same_v<T, bool>, int> = 0>
std::string show(T value) { return std::to_string(value); }

#define CASE(name, expr) std::cout << name << '\t' << show(expr) << '\n'

int main() {
    auto x = at::arange(6, at::kDouble).reshape({2, 3});
    auto& context = at::globalContext();
    CASE("divup", at::divup(7, 2));
    CASE("infer_size", at::infer_size({2, 1}, {3}));
    CASE("infer_size_dimvector", at::IntArrayRef(at::infer_size_dimvector({4, 1}, {1, 5})));
    CASE("infer_dense_strides", at::infer_dense_strides({2, 3}, {1, 2}));
    CASE("are_expandable", at::are_expandable({2, 1}, {3}));
    CASE("are_expandable_false", at::are_expandable({2}, {3}));
    CASE("is_expandable_to", at::is_expandable_to(at::IntArrayRef{3}, at::IntArrayRef{2, 3}));
    CASE("geometry_is_contiguous", at::geometry_is_contiguous({2, 3}, {1, 2}));
    CASE("maybe_wrap_dim", at::maybe_wrap_dim(-1, std::vector<at::Tensor>{x}));
    CASE("numel", at::numel(x));
    CASE("is_complex", at::is_complex(x));
    CASE("is_signed", at::is_signed(x));
    CASE("is_floating_point", at::is_floating_point(x));
    CASE("is_conj", at::is_conj(x.conj()));
    CASE("is_neg", at::is_neg(x));
    CASE("is_inference", at::is_inference(x));
    CASE("is_zerotensor", at::_is_zerotensor(x));
    CASE("has_lapack", at::hasLAPACK());
    CASE("has_mkl", at::hasMKL());
    CASE("has_mkldnn", at::hasMKLDNN());
    CASE("has_openmp", at::hasOpenMP());
    CASE("has_cuda", at::hasCUDA());
    CASE("has_xpu", at::hasXPU());
    CASE("get_num_gpus", at::getNumGPUs());
    CASE("get_mkl_version", at::get_mkl_version());
    CASE("get_mkldnn_version", at::get_mkldnn_version());
    CASE("get_openmp_version", at::get_openmp_version());
    CASE("get_cxx_flags", at::get_cxx_flags());
    CASE("get_cpu_capability", at::get_cpu_capability());
    CASE("show_config", at::show_config());
    CASE("tensor_double_sizes", at::tensor(2.5).sizes());
    CASE("tensor_list_numel", at::tensor(at::ArrayRef<int64_t>{1, 2, 3}).numel());
    CASE("deterministic_algorithms", context.deterministicAlgorithms());
    CASE("allow_tf32_cublas", context.allowTF32CuBLAS());
    CASE("allow_fp16_reduction_cpu", context.allowFP16ReductionCPU());
    CASE("user_enabled_mkldnn", context.userEnabledMkldnn());
    CASE("user_enabled_nnpack", context.userEnabledNNPACK());
    CASE("benchmark_limit_cudnn", context.benchmarkLimitCuDNN());
    CASE("check_sparse_tensor_invariants", context.checkSparseTensorInvariants());
    CASE("blas_preferred_backend", at::BlasBackendToString(context.blasPreferredBackend()));
    CASE("linalg_preferred_backend", at::LinalgBackendToString(context.linalgPreferredBackend()));
    CASE("has_lapack_static", at::Context::hasLAPACK());
    CASE("version_after_add", (x.add_(1), x._version()));
    CASE("to_string", x.toString());
    CASE("saved_hooks_enabled", at::SavedTensorDefaultHooks::is_enabled());
    CASE("names_mode", at::NamesMode::is_enabled());
    return 0;
}
