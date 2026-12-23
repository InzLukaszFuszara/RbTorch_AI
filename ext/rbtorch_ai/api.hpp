#pragma once
#include <ATen/core/Tensor.h>
#include <ATen/core/function_schema.h>
#include <ATen/core/ivalue.h>
#include <ATen/core/jit_type.h>
#include <torch/expanding_array.h>
#include <torch/enum.h>
#include "ruby_headers.hpp"
#include "bridge.hpp"

namespace rbtorch {
VALUE wrap_device(c10::Device);
VALUE unpack(const c10::IValue&);
using Stack9 = std::vector<c10::IValue>;
VALUE results(const Stack9&, const c10::FunctionSchema&, const Writes&);

template<class T>
struct Owned {
    static const rb_data_type_t type;
    // Keep the finalizer symbol specific to T even under MSVC COMDAT folding.
    static void release_owned(void* p) { delete static_cast<T*>(p); }

    static T& get(VALUE obj) {
        if (!rb_typeddata_is_kind_of(obj, &type)) throw Mismatch{};
        auto p = static_cast<T*>(RTYPEDDATA_DATA(obj));
        TORCH_CHECK(p, "Closed or moved object");
        return *p;
    }

    template<class... Args>
    static VALUE create(VALUE klass, Args&&... args) {
        auto alloc = [&] { return TypedData_Wrap_Struct(klass, &type, nullptr); };
        VALUE obj = protect(alloc);
        RTYPEDDATA_DATA(obj) = new T(std::forward<Args>(args)...);
        return obj;
    }

    static VALUE close(VALUE self) {
        delete static_cast<T*>(RTYPEDDATA_DATA(self));
        RTYPEDDATA_DATA(self) = nullptr;
        return Qnil;
    }

    static VALUE move(VALUE self, VALUE other) {
        return checked([&] {
            get(other);
            if (self != other) {
                close(self);
                RTYPEDDATA_DATA(self) = std::exchange(RTYPEDDATA_DATA(other), nullptr);
            }
            return self;
        });
    }
};

template<class T>
const rb_data_type_t Owned<T>::type = {
    "RbTorchAI::Native", {nullptr, Owned<T>::release_owned},
    nullptr, nullptr, RUBY_TYPED_FREE_IMMEDIATELY
};

inline VALUE ruby_string(std::string_view value) {
    auto convert = [&] { return rb_utf8_str_new(value.data(), value.size()); };
    return protect(convert);
}

inline at::Tensor require_tensor(VALUE obj) {
    if (!rb_typeddata_is_kind_of(obj, &type_descriptor)) throw Mismatch{};
    return tensor(obj);
}

extern VALUE generator_class;
void register_python(VALUE);
void register_custom(VALUE, VALUE);
}
