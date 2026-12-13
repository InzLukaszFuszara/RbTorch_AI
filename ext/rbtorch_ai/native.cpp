#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ruby.h>

namespace {
VALUE tensor_class;

void release(void* ptr) { delete static_cast<at::Tensor*>(ptr); }

const rb_data_type_t type_descriptor = {
    "RbTorchAI::Tensor", {nullptr, release}, nullptr, nullptr,
    RUBY_TYPED_FREE_IMMEDIATELY
};

at::Tensor& tensor(VALUE value) {
    at::Tensor* ptr;
    TypedData_Get_Struct(value, at::Tensor, &type_descriptor, ptr);
    return *ptr;
}

struct Mismatch {};
struct RubyError { int state; };

// Raise only after C++ exception objects have been destroyed.
template<class F>
VALUE checked(F call) {
    int state = 0;
    bool mismatch = false;
    char message[2048];
    try {
        return call();
    } catch (const RubyError& error) {
        state = error.state;
    } catch (const Mismatch&) {
        mismatch = true;
    } catch (const std::exception& error) {
        snprintf(message, sizeof(message), "%s", error.what());
    } catch (...) {
        snprintf(message, sizeof(message), "Unknown LibTorch exception");
    }
    if (state) rb_jump_tag(state);
    if (mismatch) rb_raise(rb_eTypeError, "Invalid arguments for %s", rb_id2name(rb_frame_this_func()));
    rb_raise(rb_eRuntimeError, "%s", message);
}

template<class F>
VALUE wrap(F operation) {
    VALUE result = TypedData_Wrap_Struct(tensor_class, &type_descriptor, nullptr);
    return checked([&] {
        RTYPEDDATA_DATA(result) = new at::Tensor(operation());
        return result;
    });
}

#include "dispatch.hpp"
#include "blob.hpp"

VALUE sizes(VALUE self) {
    auto& input = tensor(self);
    return checked([&] {
        VALUE result = rb_ary_new();
        for (auto size : input.sizes()) rb_ary_push(result, LL2NUM(size));
        return result;
    });
}

VALUE item(VALUE self) {
    auto& input = tensor(self);
    return checked([&] {
        auto scalar = input.item();
        auto convert = [&]() -> VALUE {
            if (scalar.isBoolean()) return scalar.toBool() ? Qtrue : Qfalse;
            if (scalar.isIntegral(false)) return LL2NUM(scalar.toLong());
            if (scalar.isComplex()) {
                auto value = scalar.toComplexDouble();
                return rb_complex_new(DBL2NUM(value.real()), DBL2NUM(value.imag()));
            }
            return DBL2NUM(scalar.toDouble());
        };
        return protect(convert);
    });
}

#define UNARY(name) VALUE tensor_##name(VALUE self) { \
    auto& input = tensor(self); \
    return wrap([&] { return input.name(); }); \
}
#define BINARY(name) VALUE tensor_##name(VALUE self, VALUE other) { \
    auto& input = tensor(self); \
    auto& rhs = tensor(other); \
    return wrap([&] { return input.name(rhs); }); \
}
UNARY(sum)
UNARY(mean)
UNARY(abs)
UNARY(neg)
UNARY(sqrt)
UNARY(square)
UNARY(exp)
UNARY(log)
UNARY(sin)
UNARY(cos)
UNARY(tan)
UNARY(tanh)
UNARY(sigmoid)
UNARY(relu)
UNARY(floor)
UNARY(ceil)
UNARY(round)
UNARY(reciprocal)
UNARY(rsqrt)
UNARY(sign)
UNARY(clone)
UNARY(detach)
UNARY(squeeze)
UNARY(flatten)
UNARY(prod)
UNARY(max)
UNARY(min)
BINARY(add)
BINARY(sub)
BINARY(mul)
BINARY(div)
BINARY(matmul)
BINARY(pow)
BINARY(maximum)
BINARY(minimum)
}

extern "C" void Init_native() {
    VALUE mod = rb_define_module("RbTorchAI");
    tensor_class = rb_define_class_under(mod, "Tensor", rb_cObject);
    rb_global_variable(&tensor_class);
    rb_undef_alloc_func(tensor_class);
    register_blobs(mod);
    checked([&] { register_operators(mod); return Qnil; });
    rb_define_method(tensor_class, "sizes", RUBY_METHOD_FUNC(sizes), 0);
    rb_define_method(tensor_class, "item", RUBY_METHOD_FUNC(item), 0);
    rb_define_method(tensor_class, "sum", RUBY_METHOD_FUNC(tensor_sum), 0);
    rb_define_method(tensor_class, "mean", RUBY_METHOD_FUNC(tensor_mean), 0);
    rb_define_method(tensor_class, "abs", RUBY_METHOD_FUNC(tensor_abs), 0);
    rb_define_method(tensor_class, "neg", RUBY_METHOD_FUNC(tensor_neg), 0);
    rb_define_method(tensor_class, "sqrt", RUBY_METHOD_FUNC(tensor_sqrt), 0);
    rb_define_method(tensor_class, "square", RUBY_METHOD_FUNC(tensor_square), 0);
    rb_define_method(tensor_class, "exp", RUBY_METHOD_FUNC(tensor_exp), 0);
    rb_define_method(tensor_class, "log", RUBY_METHOD_FUNC(tensor_log), 0);
    rb_define_method(tensor_class, "sin", RUBY_METHOD_FUNC(tensor_sin), 0);
    rb_define_method(tensor_class, "cos", RUBY_METHOD_FUNC(tensor_cos), 0);
    rb_define_method(tensor_class, "tan", RUBY_METHOD_FUNC(tensor_tan), 0);
    rb_define_method(tensor_class, "tanh", RUBY_METHOD_FUNC(tensor_tanh), 0);
    rb_define_method(tensor_class, "sigmoid", RUBY_METHOD_FUNC(tensor_sigmoid), 0);
    rb_define_method(tensor_class, "relu", RUBY_METHOD_FUNC(tensor_relu), 0);
    rb_define_method(tensor_class, "floor", RUBY_METHOD_FUNC(tensor_floor), 0);
    rb_define_method(tensor_class, "ceil", RUBY_METHOD_FUNC(tensor_ceil), 0);
    rb_define_method(tensor_class, "round", RUBY_METHOD_FUNC(tensor_round), 0);
    rb_define_method(tensor_class, "reciprocal", RUBY_METHOD_FUNC(tensor_reciprocal), 0);
    rb_define_method(tensor_class, "rsqrt", RUBY_METHOD_FUNC(tensor_rsqrt), 0);
    rb_define_method(tensor_class, "sign", RUBY_METHOD_FUNC(tensor_sign), 0);
    rb_define_method(tensor_class, "clone", RUBY_METHOD_FUNC(tensor_clone), 0);
    rb_define_method(tensor_class, "detach", RUBY_METHOD_FUNC(tensor_detach), 0);
    rb_define_method(tensor_class, "squeeze", RUBY_METHOD_FUNC(tensor_squeeze), 0);
    rb_define_method(tensor_class, "flatten", RUBY_METHOD_FUNC(tensor_flatten), 0);
    rb_define_method(tensor_class, "prod", RUBY_METHOD_FUNC(tensor_prod), 0);
    rb_define_method(tensor_class, "max", RUBY_METHOD_FUNC(tensor_max), 0);
    rb_define_method(tensor_class, "min", RUBY_METHOD_FUNC(tensor_min), 0);
    rb_define_method(tensor_class, "add", RUBY_METHOD_FUNC(tensor_add), 1);
    rb_define_method(tensor_class, "sub", RUBY_METHOD_FUNC(tensor_sub), 1);
    rb_define_method(tensor_class, "mul", RUBY_METHOD_FUNC(tensor_mul), 1);
    rb_define_method(tensor_class, "div", RUBY_METHOD_FUNC(tensor_div), 1);
    rb_define_method(tensor_class, "matmul", RUBY_METHOD_FUNC(tensor_matmul), 1);
    rb_define_method(tensor_class, "pow", RUBY_METHOD_FUNC(tensor_pow), 1);
    rb_define_method(tensor_class, "maximum", RUBY_METHOD_FUNC(tensor_maximum), 1);
    rb_define_method(tensor_class, "minimum", RUBY_METHOD_FUNC(tensor_minimum), 1);
}
