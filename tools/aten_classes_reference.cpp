// LibTorch CPU results for test/aten_classes_test.rb (batch 6 of stage 1.4).
// Each line holds a case name and the value in Ruby inspect notation.
#include <ATen/ATen.h>
#include <ATen/CPUGeneratorImpl.h>
#include <ATen/ExpandUtils.h>
#include <ATen/TensorUtils.h>
#include <ATen/TensorGeometry.h>
#include <ATen/TensorIterator.h>
#include <iostream>
#include <string>
#include <vector>

std::string show(at::IntArrayRef items) {
    std::string text = "[";
    for (size_t i = 0; i < items.size(); ++i) text += (i ? ", " : "") + std::to_string(items[i]);
    return text + "]";
}
template <class... T>
std::string show(const std::tuple<T...>& items);
std::string show(const c10::MaybeOwned<at::Tensor>& value) { return show(value->sizes()); }
std::string show(bool value) { return value ? "true" : "false"; }
std::string show(const std::string& value) { return "\"" + value + "\""; }
std::string show(at::ScalarType value) { return value == at::kDouble ? ":float64" : ":other"; }
template <class T, std::enable_if_t<std::is_integral_v<T> && !std::is_same_v<T, bool>, int> = 0>
std::string show(T value) { return std::to_string(value); }

template <class... T>
std::string show(const std::tuple<T...>& items) {
    std::string text = "[";
    std::apply([&](const auto&... item) { size_t i = 0; ((text += (i++ ? ", " : "") + show(item)), ...); }, items);
    return text + "]";
}
std::string strides(const c10::MaybeOwned<at::Tensor>& value) { return show(value->strides()); }

#define CASE(name, expr) std::cout << name << '\t' << show(expr) << '\n'

int main() {
    auto x = at::arange(6, at::kDouble).reshape({2, 3});
    auto y = at::ones({3}, at::kDouble);
    at::TensorGeometry geometry(x);
    CASE("geometry_sizes", geometry.sizes());
    CASE("geometry_strides", geometry.strides());
    CASE("geometry_numel", geometry.numel());
    CASE("geometry_dim", geometry.dim());
    CASE("geometry_size", geometry.size(1));
    CASE("geometry_stride", geometry.stride(0));
    CASE("geometry_offset", geometry.storage_offset());
    CASE("geometry_contiguous", geometry.is_contiguous());
    CASE("transpose_strides", geometry.transpose(0, 1).strides());
    CASE("transpose_contiguous", geometry.transpose(0, 1).is_contiguous());
    auto out = at::empty({0}, at::kDouble);
    at::TensorIteratorConfig config;
    auto iter = config.add_output(out).add_const_input(x).add_const_input(y).build();
    CASE("iter_ndim", iter.ndim());
    CASE("iter_numel", iter.numel());
    CASE("iter_ntensors", iter.ntensors());
    CASE("iter_ninputs", iter.ninputs());
    CASE("iter_noutputs", iter.noutputs());
    CASE("iter_shape", iter.shape());
    CASE("iter_common_dtype", iter.common_dtype());
    CASE("iter_output_sizes", iter.output(0).sizes());
    CASE("iter_contiguous", iter.is_contiguous());
    CASE("iter_trivial_1d", iter.is_trivial_1d());
    CASE("iter_32bit", iter.can_use_32bit_indexing());
    CASE("iter_output_elements", iter.num_output_elements());
    CASE("iter_element_size", iter.element_size(1));
    CASE("iter_is_scalar", iter.is_scalar(1));
    CASE("iter_strides", at::IntArrayRef(iter.get_strides()));
    CASE("iter_inner_strides", at::IntArrayRef(iter.get_inner_strides()));
    CASE("iter_first_dim", iter.has_contiguous_first_dim());
    CASE("iter_dim_to_split", iter.get_dim_to_split());
    CASE("iter_operand_defined", iter.operand(0).is_type_defined());
    auto binary = at::TensorIterator::binary_op(out, x, y);
    CASE("binary_shape", binary.shape());
    CASE("binary_ninputs", binary.ninputs());
    auto& type = at::CPU(at::kDouble);
    CASE("type_string", type.toString());
    CASE("type_is_cuda", type.is_cuda());
    CASE("type_is_sparse", type.is_sparse());
    CASE("type_scalar", type.scalarType());
    CASE("tensor_type", x.type().toString());
    at::CPUGeneratorImpl generator(42);
    CASE("generator_seed", generator.current_seed());
    CASE("generator_random", generator.random());
    CASE("generator_random64", generator.random64());
    CASE("expand_size", at::expand_size(y, {2, 3}));
    std::cout << "expand_size_api\t" << strides(at::expand_size(y, {2, 3}, "api")) << '\n';
    CASE("expand_inplace", at::expand_inplace(x, y));
    auto column = at::ones({2, 1}, at::kDouble);
    CASE("expand_inplace_pair", at::expand_inplace(x, y, column));
    CASE("expand_outplace", at::expand_outplace(y, column));
    auto triple = at::expand_outplace(y, column, x);
    std::cout << "expand_outplace_triple\t[" << strides(std::get<0>(triple)) << ", " << strides(std::get<1>(triple))
              << ", " << strides(std::get<2>(triple)) << "]\n";
    auto transposed = x.transpose(0, 1);
    CASE("expect_contiguous", transposed.expect_contiguous()->strides());
    std::cout << "borrow_optional\t" << (at::borrow_from_optional_tensor(std::optional<at::Tensor>())->defined() ? "tensor" : "nil") << '\n';
    at::checkDim("api", x, "x", 1, 2);
    std::cout << "check_dim\tnil\n";
    return 0;
}
