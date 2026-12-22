// Stage 2.7: raw memory exchange with other array libraries (Numo::NArray, later Arrow).
// Nothing here depends on those libraries: Ruby code passes binary Strings, sizes and a dtype.
#include <c10/core/GradMode.h>
#include <c10/util/safe_numerics.h>
#include <algorithm>
#include <cstring>
#include "api.hpp"

namespace rbtorch {
namespace {
at::ScalarType dtype_of(VALUE v) { return argument(v, c10::ScalarTypeType::get()).toScalarType(); }

std::vector<int64_t> sizes_of(VALUE v) {
    if (!RB_TYPE_P(v, T_ARRAY)) throw Mismatch{};
    std::vector<int64_t> sizes;
    for (long i = 0; i < RARRAY_LEN(v); ++i) {
        sizes.push_back(integer(rb_ary_entry(v, i)));
        TORCH_CHECK(sizes.back() >= 0, "Negative dimension ", sizes.back());
    }
    return sizes;
}

// Bytes needed for the elements (packed when element_bits is 1), checked for overflow.
uint64_t byte_count(at::IntArrayRef sizes, uint64_t element_bits) {
    uint64_t count = 1, bits = 0;
    bool overflow = false;
    if (std::find(sizes.begin(), sizes.end(), 0) != sizes.end()) return 0;
    for (auto size : sizes) overflow |= c10::mul_overflows(count, static_cast<uint64_t>(size), &count);
    overflow |= c10::mul_overflows(count, element_bits, &bits);
    TORCH_CHECK(!overflow && bits <= static_cast<uint64_t>(INT64_MAX) - 7, "Tensor data is too large");
    return (bits + 7) / 8;
}

void check_length(VALUE data, uint64_t expected) {
    if (!RB_TYPE_P(data, T_STRING)) throw Mismatch{};
    auto actual = static_cast<uint64_t>(RSTRING_LEN(data));
    TORCH_CHECK(actual == expected, "Expected ", expected, " bytes of data, got ", actual);
}

VALUE converted(at::Tensor result, VALUE dtype, VALUE device) {
    auto options = result.options();
    if (!NIL_P(dtype)) options = options.dtype(dtype_of(dtype));
    if (!NIL_P(device)) options = options.device(as_device(device));
    return wrap_tensor(result.to(options));
}

// _tensor_from_bytes(data, sizes, source dtype, dtype or nil, device or nil)
VALUE from_bytes(VALUE, VALUE data, VALUE sizes, VALUE source, VALUE dtype, VALUE device) {
    return checked([&] {
        auto shape = sizes_of(sizes);
        auto type = dtype_of(source);
        check_length(data, byte_count(shape, 8 * c10::elementSize(type)));
        auto result = at::empty(shape, type);
        if (auto n = RSTRING_LEN(data)) std::memcpy(result.mutable_data_ptr(), RSTRING_PTR(data), n);
        return converted(result, dtype, device);
    });
}

// _tensor_from_bits(data, sizes, dtype or nil, device or nil): bool from bits, least significant first
VALUE from_bits(VALUE, VALUE data, VALUE sizes, VALUE dtype, VALUE device) {
    return checked([&] {
        auto shape = sizes_of(sizes);
        check_length(data, byte_count(shape, 1));
        auto result = at::empty(shape, at::kBool);
        auto* in = reinterpret_cast<const uint8_t*>(RSTRING_PTR(data));
        auto* out = result.mutable_data_ptr<bool>();
        for (int64_t i = 0, n = result.numel(); i < n; ++i) out[i] = (in[i / 8] >> (i % 8)) & 1;
        return converted(result, dtype, device);
    });
}

// Dense CPU values in row-major order without lazy conjugation and negation.
at::Tensor plain(VALUE self) {
    auto input = require_tensor(self);
    TORCH_CHECK(input.defined() && input.layout() == at::kStrided && input.device().is_cpu(),
                "Expected a dense CPU tensor");
    c10::NoGradGuard guard;
    return input.resolve_conj().resolve_neg().contiguous();
}

VALUE binary(uint64_t length) {
    auto make = [&] { return rb_str_new(nullptr, static_cast<long>(length)); };
    return protect(make);
}

VALUE to_bytes(VALUE, VALUE self) {
    return checked([&] {
        auto input = plain(self);
        VALUE result = binary(input.nbytes());
        if (input.nbytes()) std::memcpy(RSTRING_PTR(result), input.data_ptr(), input.nbytes());
        return result;
    });
}

VALUE to_bits(VALUE, VALUE self) {
    return checked([&] {
        auto input = plain(self);
        TORCH_CHECK(input.scalar_type() == at::kBool, "Expected a bool tensor");
        auto length = byte_count(input.sizes(), 1);
        VALUE result = binary(length);
        auto* out = reinterpret_cast<uint8_t*>(RSTRING_PTR(result));
        std::memset(out, 0, length);
        auto* in = input.data_ptr<bool>();
        for (int64_t i = 0, n = input.numel(); i < n; ++i) out[i / 8] |= static_cast<uint8_t>(in[i]) << (i % 8);
        return result;
    });
}
}

void register_interop(VALUE mod) {
    VALUE target = rb_singleton_class(mod);
    rb_define_private_method(target, "_tensor_from_bytes", RUBY_METHOD_FUNC(from_bytes), 5);
    rb_define_private_method(target, "_tensor_from_bits", RUBY_METHOD_FUNC(from_bits), 4);
    rb_define_private_method(target, "_tensor_to_bytes", RUBY_METHOD_FUNC(to_bytes), 1);
    rb_define_private_method(target, "_tensor_to_bits", RUBY_METHOD_FUNC(to_bits), 1);
}
}
