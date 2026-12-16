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
#include <ATen/MemoryOverlap.h>
#include <ATen/SDPBackend.h>
#include <ATen/record_function.h>
#include <ATen/NamedTensorUtils.h>
#include <array>
#include <bitset>
#include <unordered_map>
#include <unordered_set>
#include <mutex>
#include <ruby.h>
#include "api.hpp"

namespace rbtorch {
extern VALUE tensor_class, options_class, storage_class;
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

// Values with an IValue form use the conversions of the dispatcher bindings.
template <>
struct In<at::Generator> {
    at::Generator value;
    explicit In(VALUE v) : value(Owned<at::Generator>::get(v)) {}
    const at::Generator& get() const { return value; }
};
template <>
struct In<c10::Storage> {
    c10::Storage* value;
    explicit In(VALUE v) : value(&Owned<c10::Storage>::get(v)) {}
    c10::Storage& get() const { return *value; }
};
template <>
struct In<c10::Stream> {
    c10::Stream value;
    explicit In(VALUE v) : value(argument(v, c10::StreamObjType::get()).toStream()) {}
    c10::Stream get() const { return value; }
};
template <>
struct In<at::Layout> {
    at::Layout value;
    explicit In(VALUE v) : value(argument(v, c10::LayoutType::get()).toLayout()) {}
    at::Layout get() const { return value; }
};
// Reduced-precision and complex numbers go through at::Scalar like c10::Scalar::to<T>.
template <class T>
struct In<T, std::enable_if_t<std::is_same_v<T, at::Half> || std::is_same_v<T, at::BFloat16> ||
                              std::is_same_v<T, c10::complex<float>> || std::is_same_v<T, c10::complex<double>>>> {
    T value;
    explicit In(VALUE v) : value(In<at::Scalar>(v).get().template to<T>()) {}
    T get() const { return value; }
};
// TensorImpl pointers are taken from Ruby tensors; raw addresses are not accepted.
struct Impl {
    c10::TensorImpl* value;
    explicit Impl(VALUE v) : value(In<at::Tensor>(v).get().unsafeGetTensorImpl()) {}
    c10::TensorImpl* get() const { return value; }
};
template <class T>
VALUE object_class = Qnil;
template <class T>
struct Ref;
template <class T>
T& object(VALUE value);
using ImplHandle = c10::intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl>;
// TensorImpl handles come from Ruby tensors or RbTorchAI::C10::TensorImpl objects.
struct ImplPtr {
    ImplHandle value;
    explicit ImplPtr(VALUE v) {
        if (rb_typeddata_is_kind_of(v, &Owned<ImplHandle>::type)) value = Owned<ImplHandle>::get(v);
        else value = In<at::Tensor>(v).get().getIntrusivePtr();
    }
    ImplHandle get() const { return value; }
};
struct ImplRef : ImplPtr {
    using ImplPtr::ImplPtr;
    const c10::TensorImpl& get() const { return *value; }
};
VALUE wrap_impl(c10::TensorImpl* impl) {
    if (!impl) return Qnil;
    return Owned<ImplHandle>::create(rb_path2class("RbTorchAI::C10::TensorImpl"),
                                     ImplHandle::reclaim_copy(impl));
}
template <>
struct In<at::TensorBase> : In<at::Tensor> {
    using In<at::Tensor>::In;
};
template <>
struct In<std::optional<at::TensorBase>> {
    std::optional<at::TensorBase> value;
    explicit In(VALUE v) {
        if (!NIL_P(v)) value = In<at::Tensor>(v).get();
    }
    const std::optional<at::TensorBase>& get() const { return value; }
};
template <>
struct In<c10::Symbol> {
    c10::Symbol value;
    explicit In(VALUE v) : value(Owned<c10::Symbol>::get(v)) {}
    c10::Symbol get() const { return value; }
};
template <>
struct In<c10::OperatorName> {
    const c10::OperatorName* value;
    explicit In(VALUE v) : value(&Owned<c10::OperatorName>::get(v)) {}
    const c10::OperatorName& get() const { return *value; }
};
template <>
struct In<c10::IValue> {
    c10::IValue value;
    explicit In(VALUE v) : value(argument(v, c10::AnyType::get())) {}
    const c10::IValue& get() const { return value; }
};
// MaybeOwned<TensorBase> arguments own a new handle of the Ruby tensor.
struct OwnedBase {
    at::Tensor value;
    explicit OwnedBase(VALUE v) : value(In<at::Tensor>(v).get()) {}
    c10::MaybeOwned<at::TensorBase> get() const { return c10::MaybeOwned<at::TensorBase>::owned(at::TensorBase(value)); }
};
struct Materialized {
    std::vector<at::Tensor> tensors;
    at::MaterializedITensorListRef value;
    explicit Materialized(VALUE v) : tensors(List<at::Tensor>(v).value) {
        for (const auto& t : tensors) value.emplace_back(t);
    }
    const at::MaterializedITensorListRef& get() const { return value; }
};
struct Bits {
    std::bitset<at::dim_bitset_size> value;
    explicit Bits(VALUE v) {
        if (!RB_TYPE_P(v, T_ARRAY)) throw Mismatch{};
        TORCH_CHECK(RARRAY_LEN(v) <= static_cast<long>(at::dim_bitset_size), "Too many bits");
        for (long i = 0; i < RARRAY_LEN(v); ++i) value[i] = In<bool>(rb_ary_entry(v, i)).get();
    }
    std::bitset<at::dim_bitset_size> get() const { return value; }
};
template <>
struct In<c10::intrusive_ptr<at::Quantizer>> {
    c10::intrusive_ptr<at::Quantizer> value;
    explicit In(VALUE v) : value(Owned<c10::intrusive_ptr<at::Quantizer>>::get(v)) {}
    c10::intrusive_ptr<at::Quantizer> get() const { return value; }
};
// GeneratorImpl handles are the Generator objects of earlier stages (RbTorchAI::C10::GeneratorImpl).
struct GeneratorImplPtr {
    c10::intrusive_ptr<c10::GeneratorImpl> value;
    explicit GeneratorImplPtr(VALUE v) : value(Owned<at::Generator>::get(v).getIntrusivePtr()) {}
    c10::intrusive_ptr<c10::GeneratorImpl> get() const { return value; }
};
struct Nothing {
    explicit Nothing(VALUE v) {
        if (!NIL_P(v)) throw Mismatch{};
    }
    std::nullopt_t get() const { return std::nullopt; }
};
// Data pointers are taken from Ruby tensors; raw addresses are not accepted.
struct Address {
    void* value;
    explicit Address(VALUE v) : value(In<at::Tensor>(v).get().data_ptr()) {}
    void* get() const { return value; }
};
// th_pointer arguments of unsafeTensorFromTH and unsafeStorageFromTH.
struct TensorTh {
    void* value;
    explicit TensorTh(VALUE v) : value(In<at::Tensor>(v).get().unsafeGetTensorImpl()) {}
    void* get() const { return value; }
};
struct StorageTh {
    void* value;
    explicit StorageTh(VALUE v) : value(In<c10::Storage>(v).get().unsafeGetStorageImpl()) {}
    void* get() const { return value; }
};
// Dimnames are given as String, Symbol or RbTorchAI::Dimname.
template <>
struct In<at::Dimname> {
    at::Dimname value = at::Dimname::wildcard();
    explicit In(VALUE v) {
        if (!NIL_P(object_class<at::Dimname>) && rb_obj_is_kind_of(v, object_class<at::Dimname>)) {
            value = object<at::Dimname>(v);
            return;
        }
        if (!RB_TYPE_P(v, T_STRING) && !SYMBOL_P(v)) throw Mismatch{};
        auto name = string_arg(SYMBOL_P(v) ? rb_sym2str(v) : v);
        value = name == "*" ? at::Dimname::wildcard() : at::Dimname::fromSymbol(c10::Symbol::dimname(name));
    }
    at::Dimname get() const { return value; }
};

// Enumerations without ToString use lower-case symbols with C++ order.
template <class E>
struct Names {
    static constexpr bool known = false;
};
template <>
struct Names<c10::QEngine> {
    static constexpr bool known = true;
    static constexpr int first = 0;
    static constexpr std::array<const char*, 5> names{"no_qengine", "fbgemm", "qnnpack", "onednn", "x86"};
};
template <>
struct Names<at::Float32MatmulPrecision> {
    static constexpr bool known = true;
    static constexpr int first = 0;
    static constexpr std::array<const char*, 3> names{"highest", "high", "medium"};
};
template <>
struct Names<at::MemOverlap> {
    static constexpr bool known = true;
    static constexpr int first = 0;
    static constexpr std::array<const char*, 3> names{"no", "yes", "too_hard"};
};
template <>
struct Names<at::MemOverlapStatus> {
    static constexpr bool known = true;
    static constexpr int first = 0;
    static constexpr std::array<const char*, 4> names{"full", "partial", "no", "too_hard"};
};
template <>
struct Names<at::SDPBackend> {
    static constexpr bool known = true;
    static constexpr int first = -1;
    static constexpr std::array<const char*, 6> names{"error", "math", "flash_attention", "efficient_attention",
                                                      "cudnn_attention", "overrideable"};
};
template <>
struct Names<at::RecordScope> {
    static constexpr bool known = true;
    static constexpr int first = 0;
    static constexpr std::array<const char*, 10> names{
        "function", "backward_function", "torchscript_function", "kernel_function_dtype", "custom_class",
        "build_feature", "lite_interpreter", "user_scope", "static_runtime_op", "static_runtime_model"};
};
template <>
struct Names<at::NamedTensorMeta::HAS_NON_WILDCARD> {
    static constexpr bool known = true;
    static constexpr int first = 0;
    static constexpr std::array<const char*, 1> names{"has_non_wildcard"};
};
template <>
struct Names<at::NameType> {
    static constexpr bool known = true;
    static constexpr int first = 0;
    static constexpr std::array<const char*, 2> names{"basic", "wildcard"};
};
template <class E>
struct Enum {
    E value;
    explicit Enum(VALUE v) {
        if (!SYMBOL_P(v) && !RB_TYPE_P(v, T_STRING)) throw Mismatch{};
        auto text = string_arg(SYMBOL_P(v) ? rb_sym2str(v) : v);
        const auto& names = Names<E>::names;
        for (size_t i = 0; i < names.size(); ++i)
            if (text == names[i]) { value = static_cast<E>(static_cast<int>(i) + Names<E>::first); return; }
        throw Mismatch{};
    }
    E get() const { return value; }
};
struct Scopes {
    std::unordered_set<at::RecordScope, std::hash<at::RecordScope>> value;
    explicit Scopes(VALUE v) {
        if (!RB_TYPE_P(v, T_ARRAY)) throw Mismatch{};
        for (long i = 0; i < RARRAY_LEN(v); ++i) value.insert(Enum<at::RecordScope>(rb_ary_entry(v, i)).get());
    }
    const std::unordered_set<at::RecordScope, std::hash<at::RecordScope>>& get() const { return value; }
};
template <class E>
VALUE enum_symbol(E value) {
    auto index = static_cast<int>(value) - Names<E>::first;
    TORCH_CHECK(index >= 0 && index < static_cast<int>(Names<E>::names.size()), "Unknown enumeration value");
    auto make = [&] { return ID2SYM(rb_intern(Names<E>::names[index])); };
    return protect(make);
}

// Objects of ATen classes: owned through shared_ptr or borrowed from an owner.
template <class T>
struct Ref {
    T* pointer;
    std::shared_ptr<T> owned;
    std::shared_ptr<void> keep;
};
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
VALUE wrap_constructed(std::shared_ptr<T> value, std::shared_ptr<void> keep, int argc, VALUE* argv) {
    T* pointer = value.get();
    VALUE result = Owned<Ref<T>>::create(object_class<T>, Ref<T>{pointer, std::move(value), std::move(keep)});
    auto hold = [&] { return rb_iv_set(result, "@arguments", rb_ary_new_from_values(argc, argv)); };
    protect(hold);
    return result;
}
template <class T>
VALUE wrap_owned(T value) {
    return wrap_shared(std::make_shared<T>(std::move(value)));
}
// Move constructors: the Ruby source object is left moved-from, as in C++.
template <class T>
struct MovedObj {
    T* value;
    explicit MovedObj(VALUE v) : value(&object<T>(v)) {}
    T&& get() const { return std::move(*value); }
};
template <class T>
VALUE wrap_unique(std::unique_ptr<T> value) {
    if (!value) return Qnil;
    return wrap_shared(std::shared_ptr<T>(std::move(value)));
}
template <class T>
VALUE wrap_optional(std::optional<T> value) {
    return value ? wrap_owned(std::move(*value)) : Qnil;
}
// Several objects, copied: ArrayRef<TensorArg> and ArrayRef<TensorIndex>.
template <class T>
struct Objects {
    std::vector<T> value;
    explicit Objects(VALUE v) {
        if (!RB_TYPE_P(v, T_ARRAY)) throw Mismatch{};
        for (long i = 0; i < RARRAY_LEN(v); ++i) value.push_back(Obj<T>(rb_ary_entry(v, i)).get());
    }
    c10::ArrayRef<T> get() const { return value; }
};
// An object passed by value or as an rvalue receives a copy.
template <class T>
struct Copy {
    T value;
    explicit Copy(VALUE v) : value(Obj<T>(v).get()) {}
    T get() const { return value; }
};
template <class T>
struct OptionalList {
    std::optional<std::vector<T>> value;
    explicit OptionalList(VALUE v) {
        if (!NIL_P(v)) value = List<T>(v).value;
    }
    std::optional<c10::ArrayRef<T>> get() const {
        if (!value) return std::nullopt;
        return c10::ArrayRef<T>(*value);
    }
};
template <>
struct In<std::optional<std::vector<int64_t>>> : OptionalList<int64_t> {
    using OptionalList<int64_t>::OptionalList;
};
template <class T>
struct Nested {
    std::vector<std::vector<T>> value;
    explicit Nested(VALUE v) {
        if (!RB_TYPE_P(v, T_ARRAY)) throw Mismatch{};
        for (long i = 0; i < RARRAY_LEN(v); ++i) value.push_back(List<T>(rb_ary_entry(v, i)).value);
    }
    const std::vector<std::vector<T>>& get() const { return value; }
};

// A borrowed result keeps its owner alive through @owner.
template <class T>
VALUE wrap_borrowed(T& value, VALUE self) {
    if (rb_typeddata_is_kind_of(self, &Owned<Ref<T>>::type) && &object<T>(self) == &value) return self;
    VALUE result = Owned<Ref<T>>::create(object_class<T>, Ref<T>{&value, nullptr});
    auto keep = [&] { return rb_iv_set(result, "@owner", self); };
    protect(keep);
    return result;
}

// An owned result that refers to its receiver, e.g. SplitUntil32Bit and its iterator.
template <class T>
VALUE wrap_kept(T value, VALUE self) {
    VALUE result = wrap_owned(std::move(value));
    auto keep = [&] { return rb_iv_set(result, "@owner", self); };
    protect(keep);
    return result;
}
template <class T>
VALUE wrap_pointer(T* value, VALUE self) {
    return value ? wrap_borrowed(*value, self) : Qnil;
}
// close releases this handle: an owned object is destroyed, a borrowed one stays with its owner.
template <class T>
VALUE close_object(VALUE self) {
    Owned<Ref<T>>::get(self);
    return Owned<Ref<T>>::close(self);
}
template <class T>
VALUE define_object(VALUE mod, const std::string& path) {
    VALUE scope = mod;
    size_t start = 0;
    for (size_t end; (end = path.find("::", start)) != std::string::npos; start = end + 2) {
        auto name = path.substr(start, end - start);
        ID id = rb_intern(name.c_str());
        scope = rb_const_defined_at(scope, id) ? rb_const_get_at(scope, id) : rb_define_module_under(scope, name.c_str());
    }
    VALUE klass = rb_define_class_under(scope, path.substr(start).c_str(), rb_cObject);
    rb_undef_alloc_func(klass);
    rb_define_method(klass, "close", RUBY_METHOD_FUNC(close_object<T>), 0);
    return klass;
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
    VALUE operator()(const char* value) const { return value ? ruby_string(value) : Qnil; }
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
    VALUE operator()(const at::Generator& value) const { return unpack(c10::IValue(value)); }
    VALUE operator()(const c10::Storage& value) const { return unpack(c10::IValue(value)); }
    VALUE operator()(c10::Stream value) const { return unpack(c10::IValue(value)); }
    VALUE operator()(at::MemoryFormat value) const { return unpack(c10::IValue(value)); }
    VALUE operator()(at::QScheme value) const { return symbol(c10::toString(value)); }
    VALUE operator()(c10::DispatchKey value) const { return symbol(c10::toString(value)); }
    VALUE operator()(at::Half value) const { return DBL2NUM(static_cast<float>(value)); }
    VALUE operator()(at::BFloat16 value) const { return DBL2NUM(static_cast<float>(value)); }
    template <class T>
    VALUE operator()(c10::complex<T> value) const { return unpack(c10::IValue(c10::complex<double>(value))); }
    VALUE operator()(const at::Dimname& value) const;
    VALUE operator()(c10::TensorImpl* value) const { return wrap_impl(value); }
    VALUE operator()(const ImplHandle& value) const { return wrap_impl(value.get()); }
    VALUE operator()(const c10::intrusive_ptr<c10::TensorImpl>& value) const { return wrap_impl(value.get()); }
    VALUE operator()(const c10::intrusive_ptr<at::Quantizer>& value) const {
        if (!value) return Qnil;
        return Owned<c10::intrusive_ptr<at::Quantizer>>::create(rb_path2class("RbTorchAI::C10::Quantizer"), value);
    }
    VALUE operator()(c10::Allocator* value) const {
        if (!value) return Qnil;
        return Owned<c10::Allocator*>::create(rb_path2class("RbTorchAI::C10::Allocator"), value);
    }
    VALUE operator()(const c10::IValue& value) const { return unpack(value); }
    VALUE operator()(const c10::intrusive_ptr<c10::StorageImpl>& value) const { return unpack(c10::IValue(c10::Storage(value))); }
    VALUE operator()(c10::GeneratorImpl* value) const {
        if (!value) return Qnil;
        return unpack(c10::IValue(at::Generator(c10::intrusive_ptr<c10::GeneratorImpl>::reclaim_copy(value))));
    }
    VALUE operator()(const c10::intrusive_ptr<c10::GeneratorImpl>& value) const {
        if (!value) return Qnil;
        return unpack(c10::IValue(at::Generator(value)));
    }
    VALUE operator()(void* value) const { return value ? ULL2NUM(reinterpret_cast<uintptr_t>(value)) : Qnil; }
    VALUE operator()(char* value) const { return (*this)(static_cast<void*>(value)); }
    VALUE operator()(const std::unordered_map<std::string, c10::IValue>& value) const {
        VALUE result = rb_hash_new();
        for (const auto& [key, item] : value) rb_hash_aset(result, ruby_string(key), unpack(item));
        return result;
    }
    VALUE operator()(c10::DispatchKeySet value) const {
        return Owned<c10::DispatchKeySet>::create(rb_path2class("RbTorchAI::C10::DispatchKeySet"), value);
    }
    VALUE operator()(c10::Symbol value) const {
        return Owned<c10::Symbol>::create(rb_path2class("RbTorchAI::C10::Symbol"), value);
    }
    template <size_t N>
    VALUE operator()(const std::bitset<N>& value) const {
        VALUE result = rb_ary_new();
        for (size_t i = 0; i < N; ++i) rb_ary_push(result, value[i] ? Qtrue : Qfalse);
        return result;
    }
    template <class E, std::enable_if_t<std::is_enum_v<E> && Names<E>::known, int> = 0>
    VALUE operator()(E value) const { return enum_symbol(value); }
    template <class T, size_t N>
    VALUE operator()(const std::array<T, N>& value) const { return (*this)(c10::ArrayRef<T>(value.data(), N)); }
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

VALUE Out::operator()(const at::Dimname& value) const { return wrap_owned(value); }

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

// Declarations without exported symbols in libtorch_cpu.so 2.8.0, following the LibTorch 2.8.0 sources
// (NamedTensor.cpp, NamedTensorUtils.cpp, MemoryOverlap.cpp, TensorIterator.cpp).
namespace reimpl {
at::DimnameList default_names(size_t len) {
    static std::vector<at::Dimname> all_unnamed(at::kMaxNamedTensorDim, at::Dimname::wildcard());
    TORCH_INTERNAL_ASSERT(len <= at::kMaxNamedTensorDim, "Only tensors with up to ", at::kMaxNamedTensorDim,
                          " are supported.");
    return at::DimnameList(&all_unnamed.front(), len);
}
void check_names_valid_for(size_t tensor_dim, at::DimnameList names) {
    TORCH_CHECK(tensor_dim <= at::kMaxNamedTensorDim, "Named tensors only support up to ", at::kMaxNamedTensorDim,
                " dims: Attempted to create a tensor with dim ", tensor_dim, " with names ", names);
    TORCH_CHECK(tensor_dim == names.size(), "Number of names (", names.size(), ") and number of dimensions in tensor (",
                tensor_dim, ") do not match. Attempted to create a tensor with names ", names);
    for (auto it = names.begin(); it != names.end(); ++it) {
        if (it->isWildcard()) continue;
        TORCH_CHECK(std::find(it + 1, names.end(), *it) == names.end(),
                    "Cannot construct a tensor with duplicate names. Got names: ", names, ".");
    }
}
void check_names_valid_for(const at::TensorBase& tensor, at::DimnameList names) {
    reimpl::check_names_valid_for(static_cast<size_t>(tensor.dim()), names);
}
std::vector<at::Dimname> compute_diagonal_outnames(const at::Tensor& tensor, int64_t dim1, int64_t dim2) {
    if (!tensor.has_names()) return {};
    std::vector<at::Dimname> outnames;
    auto tensor_names = tensor.names();
    for (const auto d : c10::irange(tensor.dim())) {
        if (d == dim1 || d == dim2) continue;
        outnames.push_back(tensor_names[d]);
    }
    outnames.push_back(at::Dimname::wildcard());
    return outnames;
}
const at::Tensor& propagate_names_if_present_and_nonempty(const at::Tensor& result,
                                                           std::optional<at::DimnameList> maybe_names,
                                                           bool validate_names = true) {
    auto names = maybe_names.value_or(at::ArrayRef<at::Dimname>{});
    at::namedinference::propagate_names_if_nonempty(result.unsafeGetTensorImpl(), names, validate_names);
    return result;
}
void assert_no_partial_overlap(c10::TensorImpl* a, c10::TensorImpl* b) {
    TORCH_CHECK(at::get_overlap_status(a, b) != at::MemOverlapStatus::Partial,
                "unsupported operation: some elements of the input tensor and the written-to tensor refer to a single "
                "memory location. Please clone() the tensor before performing the operation.");
}
// perm_ and has_coalesced_dimensions_ are protected members of TensorIteratorBase.
struct Peek : at::TensorIteratorBase {
    static const at::DimVector& perm(const at::TensorIteratorBase& iter) { return iter.*(&Peek::perm_); }
    static bool coalesced(const at::TensorIteratorBase& iter) { return iter.*(&Peek::has_coalesced_dimensions_); }
};
at::DimVector apply_perm_and_mul(const at::TensorIteratorBase& iter, at::IntArrayRef input, int mul) {
    TORCH_INTERNAL_ASSERT(!Peek::coalesced(iter));
    auto res = at::DimVector(input.size(), 0);
    for (const auto i : c10::irange(input.size())) res[i] = input[Peek::perm(iter)[i]] * mul;
    return res;
}
// The Ruby object keeps its reference, so retain=false receives one of its own.
at::Tensor unsafeTensorFromTH(void* th_pointer, bool retain) {
    if (!retain) c10::raw::intrusive_ptr::incref(static_cast<c10::TensorImpl*>(th_pointer));
    return at::unsafeTensorFromTH(th_pointer, retain);
}
at::Tensor unsafeTensorFromTH(const at::DeprecatedTypeProperties& type, void* th_pointer, bool retain) {
    if (!retain) c10::raw::intrusive_ptr::incref(static_cast<c10::TensorImpl*>(th_pointer));
    return type.unsafeTensorFromTH(th_pointer, retain);
}
at::Storage unsafeStorageFromTH(void* th_pointer, bool retain) {
    if (!retain) c10::raw::intrusive_ptr::incref(static_cast<c10::StorageImpl*>(th_pointer));
    return at::unsafeStorageFromTH(th_pointer, retain);
}
at::Storage unsafeStorageFromTH(const at::DeprecatedTypeProperties& type, void* th_pointer, bool retain) {
    if (!retain) c10::raw::intrusive_ptr::incref(static_cast<c10::StorageImpl*>(th_pointer));
    return type.unsafeStorageFromTH(th_pointer, retain);
}
// RecordFunction keeps the name pointer of before(const char*): names are interned.
const char* interned(const char* name) {
    static std::mutex lock;
    static std::unordered_set<std::string> names;
    std::lock_guard<std::mutex> guard(lock);
    return names.insert(name).first->c_str();
}
void before(at::RecordFunction& record, const char* name, int64_t sequence_nr = -1) {
    record.before(interned(name), sequence_nr);
}
void before(at::RecordFunction& record, std::string name, int64_t sequence_nr = -1) {
    record.before(std::move(name), sequence_nr);
}
at::Generator unsafeReleaseGeneratorImpl(at::Generator& generator) {
    return at::Generator(c10::intrusive_ptr<c10::GeneratorImpl>::reclaim(generator.unsafeReleaseGeneratorImpl()));
}
std::unique_ptr<at::NamedTensorMeta> clone(const at::NamedTensorMeta& meta) {
    return std::unique_ptr<at::NamedTensorMeta>(static_cast<at::NamedTensorMeta*>(meta.clone().release()));
}
// The released reference is adopted by the returned handle instead of being copied.
ImplHandle unsafeReleaseTensorImpl(at::Tensor& tensor) {
    return ImplHandle::reclaim(tensor.unsafeReleaseTensorImpl());
}
}  // namespace reimpl

using Wrapper = VALUE (*)(VALUE, int, VALUE*);
std::unordered_map<ID, std::vector<Wrapper>> table[128];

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

// Hand-written bindings for declarations that need a Ruby-specific form.
#include "rest.hpp"

// Stage 1.5: torch::autograd.
#include "autograd_api.hpp"
