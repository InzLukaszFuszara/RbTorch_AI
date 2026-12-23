#include <torch/types.h>
#include <ATen/TensorOperators.h>
#include "api.hpp"

namespace rbtorch {
VALUE reverse_number(VALUE, VALUE);
namespace {
using Shape = std::vector<int64_t>;

struct Input {
    std::vector<at::Scalar> values;

    Shape append(const at::Scalar& scalar) {
        TORCH_CHECK(values.empty() || values.front().type() == scalar.type(), "Expected homogeneous tensor data");
        values.push_back(scalar);
        return {};
    }

    Shape read(VALUE value, int depth = 0) {
        if (!RB_TYPE_P(value, T_ARRAY)) {
            if (RB_FLOAT_TYPE_P(value)) return append(RFLOAT_VALUE(value));
            if (FIXNUM_P(value)) return append(static_cast<int64_t>(FIX2LONG(value)));
            auto scalar = argument(value, c10::NumberType::get()).toScalar();
            return append(scalar);
        }
        TORCH_CHECK(depth < 64, "Too many dimensions or circular array");
        long count = RARRAY_LEN(value);
        Shape shape;
        if (!depth) values.reserve(count);
        for (long i = 0; i < count; ++i) {
            auto child = read(rb_ary_entry(value, i), depth + 1);
            if (!i) shape = std::move(child);
            else TORCH_CHECK(child == shape, "Expected rectangular tensor data");
        }
        shape.insert(shape.begin(), count);
        return shape;
    }

    template<class T>
    at::Tensor build(at::TensorOptions options) const {
        auto buffer = std::make_unique<T[]>(values.size());
        for (size_t i = 0; i < values.size(); ++i) buffer[i] = values[i].to<T>();
        return torch::tensor(at::ArrayRef<T>(buffer.get(), values.size()), options);
    }

    at::Tensor convert(at::TensorOptions options) const {
        if (values.empty()) return torch::tensor(torch::detail::TensorDataContainer(), options);
        auto& first = values.front();
        if (first.isBoolean()) return build<bool>(options);
        if (first.isComplex()) return build<c10::complex<double>>(options);
        if (first.isFloatingPoint()) return build<double>(options);
        return build<int64_t>(options);
    }
};

VALUE make_tensor(VALUE, VALUE data, VALUE dtype, VALUE device, VALUE grad) {
    return wrap([&] {
        at::TensorOptions options;
        if (!NIL_P(dtype)) options = options.dtype(argument(dtype, c10::ScalarTypeType::get()).toScalarType());
        if (!NIL_P(device)) options = options.device(as_device(device));
        Input input;
        auto shape = input.read(data);
        auto result = input.convert(options).reshape(shape);
        // A new tensor, as at::tensor gives: not an autograd view of the flat buffer (1.5).
        if (result.is_view()) result = result.clone();
        result.set_requires_grad(boolean(grad));
        return result;
    });
}

VALUE left_operand(VALUE self, VALUE other) {
    if (!rb_typeddata_is_kind_of(other, &type_descriptor))
        return reverse_number(rb_iv_get(self, "@value"), other);
    ID id = rb_frame_this_func();
    return wrap([&]() -> at::Tensor {
        auto x = argument(rb_iv_get(self, "@value"), c10::NumberType::get()).toScalar();
        auto& y = tensor(other);
        TORCH_CHECK(y.defined(), "Undefined tensor");
#define OP(symbol) if (id == rb_intern(#symbol)) return x symbol y
        OP(+); OP(-); OP(*); OP(/); OP(%);
        OP(&); OP(|); OP(^); OP(<); OP(>); OP(<=); OP(>=);
#undef OP
        if (id == rb_intern("eq")) return x == y;
        if (id == rb_intern("ne")) return x != y;
        throw Mismatch{};
    });
}
}

void register_inputs(VALUE mod, VALUE scalar) {
    rb_define_private_method(rb_singleton_class(mod), "_tensor", RUBY_METHOD_FUNC(make_tensor), 4);
    for (auto op : {"+", "-", "*", "/", "%", "&", "|", "^", "<", ">", "<=", ">=", "eq", "ne"})
        rb_define_method(scalar, op, RUBY_METHOD_FUNC(left_operand), 1);
}
}
