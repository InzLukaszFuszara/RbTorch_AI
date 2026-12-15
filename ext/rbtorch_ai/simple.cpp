// Typed bindings of ATen declarations without a dispatcher schema (stage 1.4).
// tools/aten_simple.py generates one wrapper per declaration ID in simple.inc.
// Wrappers of one Ruby method are tried in order; a conversion mismatch moves
// to the next overload, as in the dispatcher bindings.
#include <ATen/ATen.h>
#include <ATen/BlasBackend.h>
#include <ATen/Context.h>
#include <ATen/LinalgBackend.h>
#include <ATen/ROCmFABackend.h>
#include <ATen/CPUGeneratorImpl.h>
#include <ATen/TensorGeometry.h>
#include <ATen/TensorIterator.h>
#include <ATen/core/DeprecatedTypeProperties.h>
#include <unordered_map>
#include <ruby.h>
#include "api.hpp"

namespace rbtorch {
extern VALUE tensor_class, options_class;
namespace functions { VALUE dtype_name(at::ScalarType); }
namespace simple {

template <class T, class = void>
struct In;

template <class T>
struct In<T, std::enable_if_t<std::is_integral_v<T> && !std::is_same_v<T, bool>>> {
    T value;
    explicit In(VALUE v) {
        if (!RB_INTEGER_TYPE_P(v)) throw Mismatch{};
        if constexpr (std::is_unsigned_v<T>) {
            unsigned long long raw = 0;
            auto convert = [&]() -> VALUE { raw = NUM2ULL(v); return Qnil; };
            protect(convert);
            value = c10::checked_convert<T>(raw, "integer");
        } else {
            value = c10::checked_convert<T>(integer(v), "integer");
        }
    }
    T get() const { return value; }
};
template <>
struct In<bool> {
    bool value;
    explicit In(VALUE v) {
        if (v != Qtrue && v != Qfalse) throw Mismatch{};
        value = v == Qtrue;
    }
    bool get() const { return value; }
};
template <>
struct In<double> {
    double value;
    explicit In(VALUE v) {
        if (RB_FLOAT_TYPE_P(v)) value = RFLOAT_VALUE(v);
        else value = static_cast<double>(In<int64_t>(v).get());
    }
    double get() const { return value; }
};
template <>
struct In<std::string> {
    std::string value;
    explicit In(VALUE v) : value(string_arg(v)) {}
    const std::string& get() const { return value; }
};
struct Text : In<std::string> {
    using In<std::string>::In;
    const char* get() const { return value.c_str(); }
};
template <>
struct In<at::Tensor> {
    at::Tensor* value;
    explicit In(VALUE v) {
        if (!rb_typeddata_is_kind_of(v, &type_descriptor)) throw Mismatch{};
        value = &tensor(v);
    }
    at::Tensor& get() const { return *value; }
};
// Rvalue parameters receive a new handle; the Ruby tensor keeps its own.
struct Moved {
    at::Tensor value;
    explicit Moved(VALUE v) : value(In<at::Tensor>(v).get()) {}
    at::Tensor get() const { return value; }
};
template <>
struct In<std::optional<at::Tensor>> {
    std::optional<at::Tensor> value;
    explicit In(VALUE v) {
        if (!NIL_P(v)) value = In<at::Tensor>(v).get();
    }
    const std::optional<at::Tensor>& get() const { return value; }
};
template <class T>
struct List {
    std::vector<T> value;
    explicit List(VALUE v) {
        if (!RB_TYPE_P(v, T_ARRAY)) throw Mismatch{};
        for (long i = 0; i < RARRAY_LEN(v); ++i) {
            if constexpr (std::is_same_v<T, c10::SymInt>) value.emplace_back(In<int64_t>(rb_ary_entry(v, i)).get());
            else value.push_back(In<T>(rb_ary_entry(v, i)).get());
        }
    }
    c10::ArrayRef<T> get() const { return value; }
};
template <>
struct In<at::ScalarType> {
    at::ScalarType value;
    explicit In(VALUE v) : value(argument(v, c10::ScalarTypeType::get()).toScalarType()) {}
    at::ScalarType get() const { return value; }
};
template <>
struct In<at::Scalar> {
    at::Scalar value;
    explicit In(VALUE v) : value(argument(v, c10::NumberType::get()).toScalar()) {}
    const at::Scalar& get() const { return value; }
};
template <>
struct In<at::MemoryFormat> {
    at::MemoryFormat value;
    explicit In(VALUE v) : value(argument(v, c10::MemoryFormatType::get()).toMemoryFormat()) {}
    at::MemoryFormat get() const { return value; }
};
template <>
struct In<at::Device> {
    at::Device value;
    explicit In(VALUE v) : value(as_device(v)) {}
    at::Device get() const { return value; }
};
template <>
struct In<at::DeviceType> {
    at::DeviceType value;
    explicit In(VALUE v) : value(as_device(v).type()) {}
    at::DeviceType get() const { return value; }
};
template <>
struct In<at::TensorOptions> {
    at::TensorOptions value;
    explicit In(VALUE v) {
        if (!rb_obj_is_kind_of(v, options_class)) throw Mismatch{};
        value = Owned<at::TensorOptions>::get(v);
    }
    const at::TensorOptions& get() const { return value; }
};
template <class T>
struct In<std::optional<T>, std::enable_if_t<!std::is_same_v<T, at::Tensor>>> {
    std::optional<T> value;
    explicit In(VALUE v) {
        if (!NIL_P(v)) value = In<T>(v).get();
    }
    std::optional<T> get() const { return value; }
};

template <>
struct In<float> {
    float value;
    explicit In(VALUE v) : value(static_cast<float>(In<double>(v).get())) {}
    float get() const { return value; }
};
template <>
struct In<c10::SymInt> {
    c10::SymInt value;
    explicit In(VALUE v) : value(In<int64_t>(v).get()) {}
    const c10::SymInt& get() const { return value; }
};
template <class T>
struct Vector : List<T> {
    using List<T>::List;
    std::vector<T> get() const { return this->value; }
};

// Objects of ATen classes: owned through shared_ptr or borrowed from an owner.
template <class T>
struct Ref {
    T* pointer;
    std::shared_ptr<T> owned;
};
template <class T>
VALUE object_class = Qnil;

template <class T>
T& object(VALUE value) {
    auto& ref = Owned<Ref<T>>::get(value);
    return *ref.pointer;
}
template <class T>
struct Obj {
    T* value;
    explicit Obj(VALUE v) : value(&object<T>(v)) {}
    T& get() const { return *value; }
};
template <class T>
VALUE wrap_shared(std::shared_ptr<T> value) {
    T* pointer = value.get();
    return Owned<Ref<T>>::create(object_class<T>, Ref<T>{pointer, std::move(value)});
}
template <class T>
VALUE wrap_owned(T value) {
    return wrap_shared(std::make_shared<T>(std::move(value)));
}
// A borrowed result keeps its owner alive through @owner.
template <class T>
VALUE wrap_borrowed(T& value, VALUE self) {
    if (rb_typeddata_is_kind_of(self, &Owned<Ref<T>>::type) && &object<T>(self) == &value) return self;
    VALUE result = Owned<Ref<T>>::create(object_class<T>, Ref<T>{&value, nullptr});
    auto keep = [&] { return rb_iv_set(result, "@owner", self); };
    protect(keep);
    return result;
}

// Enumerations are passed by the name returned by their ToString function.
template <class E, int N, std::string (*name)(E)>
struct Named {
    E value;
    explicit Named(VALUE v) {
        auto text = string_arg(v);
        for (int i = 0; i < N; ++i)
            if (name(static_cast<E>(i)) == text) { value = static_cast<E>(i); return; }
        throw Mismatch{};
    }
    E get() const { return value; }
};
std::string blas_name(at::BlasBackend e) { return at::BlasBackendToString(e); }
std::string linalg_name(at::LinalgBackend e) { return at::LinalgBackendToString(e); }
std::string rocm_name(at::ROCmFABackend e) { return at::ROCmFABackendToString(e); }
std::string backend_name(c10::Backend e) { return c10::toString(e); }
using BlasIn = Named<at::BlasBackend, 4, blas_name>;
using LinalgIn = Named<at::LinalgBackend, 3, linalg_name>;
using RocmIn = Named<at::ROCmFABackend, 3, rocm_name>;
using BackendIn = Named<c10::Backend, static_cast<int>(c10::Backend::NumOptions), backend_name>;

VALUE symbol(const std::string& text) {
    auto make = [&] { return ID2SYM(rb_intern(text.c_str())); };
    return protect(make);
}

// Results that alias an argument return the same Ruby object.
struct Out {
    VALUE self;
    int argc;
    VALUE* argv;

    VALUE operator()(const at::TensorBase& value) const {
        if (!value.defined()) return Qnil;
        if (rb_typeddata_is_kind_of(self, &type_descriptor) && tensor(self).is_same(value)) return self;
        for (int i = 0; i < argc; ++i)
            if (rb_typeddata_is_kind_of(argv[i], &type_descriptor) && tensor(argv[i]).is_same(value)) return argv[i];
        return wrap_tensor(at::Tensor(value));
    }
    VALUE operator()(bool value) const { return value ? Qtrue : Qfalse; }
    VALUE operator()(double value) const { return DBL2NUM(value); }
    VALUE operator()(float value) const { return DBL2NUM(value); }
    VALUE operator()(const std::string& value) const { return ruby_string(value); }
    VALUE operator()(const char* value) const { return ruby_string(value); }
    VALUE operator()(at::ScalarType value) const { return functions::dtype_name(value); }
    VALUE operator()(caffe2::TypeMeta value) const { return functions::dtype_name(value.toScalarType()); }
    VALUE operator()(at::Device value) const { return wrap_device(value); }
    VALUE operator()(at::DeviceType value) const {
        return symbol(c10::DeviceTypeName(value, true));
    }
    VALUE operator()(at::Layout value) const {
        std::ostringstream text;
        text << value;
        auto name = text.str();
        std::transform(name.begin(), name.end(), name.begin(), ::tolower);
        return symbol(name);
    }
    VALUE operator()(c10::Backend value) const { return symbol(c10::toString(value)); }
    VALUE operator()(at::BlasBackend value) const { return symbol(at::BlasBackendToString(value)); }
    VALUE operator()(at::LinalgBackend value) const { return symbol(at::LinalgBackendToString(value)); }
    VALUE operator()(at::ROCmFABackend value) const { return symbol(at::ROCmFABackendToString(value)); }
    VALUE operator()(const at::TensorOptions& value) const { return Owned<at::TensorOptions>::create(options_class, value); }
    VALUE operator()(const c10::SymInt& value) const { return unpack(c10::IValue(value)); }
    template <class T, std::enable_if_t<std::is_integral_v<T>, int> = 0>
    VALUE operator()(T value) const {
        if constexpr (std::is_unsigned_v<T>) return ULL2NUM(value);
        else return LL2NUM(value);
    }
    template <class T>
    VALUE operator()(const std::optional<T>& value) const { return value ? (*this)(*value) : Qnil; }
    template <class T>
    VALUE operator()(c10::ArrayRef<T> value) const {
        VALUE result = rb_ary_new();
        for (const auto& item : value) rb_ary_push(result, (*this)(item));
        return result;
    }
    template <class T>
    VALUE operator()(const std::vector<T>& value) const { return (*this)(c10::ArrayRef<T>(value)); }
    template <class T>
    VALUE operator()(const c10::MaybeOwned<T>& value) const { return (*this)(*value); }
    template <class... A>
    VALUE operator()(const std::tuple<A...>& value) const {
        VALUE result = rb_ary_new();
        std::apply([&](const auto&... item) { (rb_ary_push(result, (*this)(item)), ...); }, value);
        return result;
    }
    template <class T, unsigned N>
    VALUE operator()(const c10::SmallVector<T, N>& value) const { return (*this)(c10::ArrayRef<T>(value)); }
};

// A borrowed or owned at::Context.
struct ContextRef {
    at::Context* context;
    std::unique_ptr<at::Context> owned;
};
VALUE context_class;
at::Context& context(VALUE self) {
    auto& ref = Owned<ContextRef>::get(self);
    return *ref.context;
}
VALUE wrap_context(at::Context& value) {
    return Owned<ContextRef>::create(context_class, ContextRef{&value, nullptr});
}
VALUE context_new(VALUE klass) {
    return checked([&] {
        auto owned = std::make_unique<at::Context>();
        auto pointer = owned.get();
        return Owned<ContextRef>::create(klass, ContextRef{pointer, std::move(owned)});
    });
}

using Wrapper = VALUE (*)(VALUE, int, VALUE*);
std::unordered_map<ID, std::vector<Wrapper>> table[32];

template <int Owner>
VALUE entry(int argc, VALUE* argv, VALUE self) {
    ID id = rb_frame_this_func();
    return checked([&]() -> VALUE {
        for (auto wrapper : table[Owner].at(id)) {
            try {
                return wrapper(self, argc, argv);
            } catch (const Mismatch&) {
            }
        }
        throw Mismatch{};
    });
}

void define(int owner, VALUE target, const char* name, bool instance, VALUE (*function)(int, VALUE*, VALUE),
            Wrapper wrapper) {
    ID id = rb_intern(name);
    auto& overloads = table[owner][id];
    if (overloads.empty()) {
        // Only gem methods conflict; methods inherited from Object, Kernel or Class may be replaced.
        bool bound = instance ? rb_method_boundp(target, id, 1) && !rb_method_boundp(rb_cObject, id, 1)
                              : rb_obj_respond_to(target, id, FALSE) && !rb_obj_respond_to(rb_cObject, id, FALSE);
        if (bound) rb_raise(rb_eNameError, "Method %s is already defined", name);
        if (instance) rb_define_method(target, name, RUBY_METHOD_FUNC(function), -1);
        else rb_define_singleton_method(target, name, RUBY_METHOD_FUNC(function), -1);
    }
    overloads.push_back(wrapper);
}

}  // namespace simple
}  // namespace rbtorch

// Generated by tools/aten_simple.py: headers, wrappers and registration.
#include "simple.inc"
