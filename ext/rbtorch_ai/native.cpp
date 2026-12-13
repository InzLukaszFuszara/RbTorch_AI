#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/csrc/autograd/autograd.h>
#include <torch/csrc/autograd/custom_function.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/StreamGuard.h>
#include <torch/nn/functional.h>
#include <torch/nn/functional/activation.h>
#include <ruby.h>

namespace {
VALUE tensor_class;

struct Handle {
    explicit Handle(at::Tensor input) : value(std::move(input)) {}
    at::Tensor value;
    std::vector<std::shared_ptr<VALUE>> hooks;
};

void mark(void* ptr) {
    for (const auto& proc : static_cast<Handle*>(ptr)->hooks) rb_gc_mark(*proc);
}

void release(void* ptr) { delete static_cast<Handle*>(ptr); }

const rb_data_type_t type_descriptor = {
    "RbTorchAI::Tensor", {mark, release}, nullptr, nullptr,
    RUBY_TYPED_FREE_IMMEDIATELY
};

Handle& handle(VALUE value) {
    Handle* ptr;
    TypedData_Get_Struct(value, Handle, &type_descriptor, ptr);
    return *ptr;
}

at::Tensor& tensor(VALUE value) { return handle(value).value; }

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
        RTYPEDDATA_DATA(result) = new Handle(operation());
        return result;
    });
}

VALUE device_class, scalar_class, half_class, options_class, array_class, optional_array_class;
c10::Device& device_ref(VALUE obj);
#include "dispatch.hpp"
#include "blob.hpp"
#include "metadata.hpp"
#include "autograd.hpp"
#include "types.hpp"
#include "guards.hpp"
#include "functional.hpp"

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

}

extern "C" void Init_native() {
    VALUE mod = rb_define_module("RbTorchAI");
    tensor_class = rb_define_class_under(mod, "Tensor", rb_cObject);
    rb_global_variable(&tensor_class);
    rb_undef_alloc_func(tensor_class);
    register_blobs(mod);
    register_metadata();
    register_autograd(mod);
    VALUE core = rb_define_module_under(mod, "C10");
    register_values(mod, core);
    register_scopes(mod, core);
    functional::register_functions(mod);
    checked([&] { register_operators(mod); return Qnil; });
    rb_define_method(tensor_class, "sizes", RUBY_METHOD_FUNC(sizes), 0);
    rb_define_method(tensor_class, "item", RUBY_METHOD_FUNC(item), 0);
}
