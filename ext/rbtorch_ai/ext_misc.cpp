// Stage 1.9: public utilities of the C++ frontend outside the earlier stages: enumtype values,
// ExpandingArray, variadic counters, SchemaInfo, IMethod, TorchDispatchMode guards, MPS,
// pickle_save/pickle_load and stable::Tensor handles.
#include <torch/csrc/api/include/torch/imethod.h>
#include <torch/csrc/api/include/torch/mps.h>
#include <torch/csrc/api/include/torch/serialize.h>
#include <torch/csrc/api/include/torch/utils.h>
#include <torch/csrc/utils/schema_info.h>
#include <torch/csrc/utils/torch_dispatch_mode.h>
#include <torch/csrc/utils/variadic.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/custom_class.h>
#include "ext_common.hpp"

namespace rbtorch {
namespace value_types { VALUE wrap_type(const c10::TypePtr&); }
VALUE wrap_device(c10::Device);
namespace ext {

VALUE under(const char* path) { return rb_path2class((std::string("RbTorchAI::") + path).c_str()); }
static VALUE parent_of(std::string& name) {
    VALUE owner = rb_path2class("RbTorchAI");
    size_t pos;
    while ((pos = name.find("::")) != std::string::npos) {
        auto part = name.substr(0, pos);
        owner = rb_const_defined_at(owner, rb_intern(part.c_str())) ? rb_const_get_at(owner, rb_intern(part.c_str()))
                                                                     : rb_define_module_under(owner, part.c_str());
        name = name.substr(pos + 2);
    }
    return owner;
}
VALUE define_module(const char* path) {
    std::string name(path);
    VALUE owner = parent_of(name);
    return rb_define_module_under(owner, name.c_str());
}
VALUE define_class(const char* path, VALUE super) {
    std::string name(path);
    VALUE owner = parent_of(name);
    VALUE k = rb_define_class_under(owner, name.c_str(), super);
    rb_undef_alloc_func(k);
    return k;
}
std::vector<uint8_t> byte_vector(VALUE v) {
    if (RB_TYPE_P(v, T_STRING)) {
        auto p = reinterpret_cast<const uint8_t*>(RSTRING_PTR(v));
        return std::vector<uint8_t>(p, p + RSTRING_LEN(v));
    }
    if (!RB_TYPE_P(v, T_ARRAY)) throw Mismatch{};
    std::vector<uint8_t> out;
    for (long i = 0; i < RARRAY_LEN(v); ++i) {
        auto n = integer(rb_ary_entry(v, i));
        TORCH_CHECK(n >= 0 && n <= 255, "Byte out of range");
        out.push_back(static_cast<uint8_t>(n));
    }
    return out;
}
VALUE bytes_value(const std::vector<uint8_t>& v) {
    return jit::bytes(reinterpret_cast<const char*>(v.data()), v.size());
}
VALUE symbol(const char* name) { return ID2SYM(rb_intern(name)); }
bool is_symbol(VALUE v, const char* name) { return SYMBOL_P(v) && SYM2ID(v) == rb_intern(name); }
c10::Device device(VALUE v) { return as_device(v); }
c10::DeviceType device_type(VALUE v) {
    if (SYMBOL_P(v) || RB_TYPE_P(v, T_STRING)) {
        auto name = SYMBOL_P(v) ? std::string(rb_id2name(SYM2ID(v))) : str(v);
        for (int i = 0; i < static_cast<int>(c10::DeviceType::COMPILE_TIME_MAX_DEVICE_TYPES); ++i) {
            auto t = static_cast<c10::DeviceType>(i);
            if (c10::isValidDeviceType(t) && name == c10::DeviceTypeName(t, true)) return t;
        }
        TORCH_CHECK(false, "Unknown device type: ", name);
    }
    return as_device(v).type();
}
VALUE wrap_device_type(c10::DeviceType t) { return symbol(c10::DeviceTypeName(t, true).c_str()); }
c10::DispatchKey dispatch_key(VALUE v) {
    return c10::parseDispatchKey(SYMBOL_P(v) ? std::string(rb_id2name(SYM2ID(v))) : str(v));
}
VALUE wrap_generator(const at::Generator& g) {
    return Owned<at::Generator>::create(generator_class, g);
}
at::Generator generator_arg(VALUE v) { return Owned<at::Generator>::get(v); }
c10::SchemaArgument& schema_argument(VALUE v) { return Owned<c10::SchemaArgument>::get(v); }
VALUE call(VALUE callable, std::initializer_list<VALUE> args) {
    return jit::call_proc(callable, static_cast<int>(args.size()), args.begin());
}

// ------------------------------------------------------------------------------------------
// torch::enumtype: one Ruby class per kName struct; the value is its index in ENUMS.
#define RBTORCH_ENUMS(X)                                                                         \
    X(Linear) X(Conv1D) X(Conv2D) X(Conv3D) X(ConvTranspose1D) X(ConvTranspose2D) X(ConvTranspose3D) \
    X(Sigmoid) X(Tanh) X(ReLU) X(GELU) X(SiLU) X(Mish) X(LeakyReLU) X(FanIn) X(FanOut) X(Constant)  \
    X(Reflect) X(Replicate) X(Circular) X(Nearest) X(Bilinear) X(Bicubic) X(Trilinear) X(Area)      \
    X(NearestExact) X(Sum) X(Mean) X(Max) X(None) X(BatchMean) X(Zeros) X(Border) X(Reflection)    \
    X(RNN_TANH) X(RNN_RELU) X(LSTM) X(GRU) X(Valid) X(Same)
#define RBTORCH_ENUM_TYPE(name) torch::enumtype::k##name,
using AnyEnum = std::variant<RBTORCH_ENUMS(RBTORCH_ENUM_TYPE) std::monostate>;
#undef RBTORCH_ENUM_TYPE
using EnumH = Owned<AnyEnum>;
static VALUE enum_classes = Qnil;  // Array of the Ruby classes in variant order

template <size_t I = 0>
AnyEnum enum_at(size_t index) {
    if constexpr (I + 1 < std::variant_size_v<AnyEnum>) {
        if (index == I) return AnyEnum(std::in_place_index<I>);
        return enum_at<I + 1>(index);
    } else {
        TORCH_CHECK(false, "Invalid enum value");
    }
}
AnyEnum& enum_arg(VALUE v) {
    if (SYMBOL_P(v)) {  // :kSum or :sum
        std::string name = rb_id2name(SYM2ID(v));
        for (long i = 0; i < RARRAY_LEN(enum_classes); ++i) {
            std::string k = rb_class2name(rb_ary_entry(enum_classes, i));
            k = k.substr(k.rfind(':') + 1);  // KSum
            std::string bare = k.substr(1);
            std::string lower;
            for (char c : bare) lower += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (name == "k" + bare || name == lower) {
                static thread_local AnyEnum scratch;
                scratch = enum_at(static_cast<size_t>(i));
                return scratch;
            }
        }
        TORCH_CHECK(false, "Unknown torch::enumtype value: ", name);
    }
    return EnumH::get(v);
}
VALUE enum_name(const AnyEnum& e) {
    TORCH_CHECK(e.index() + 1 < std::variant_size_v<AnyEnum>, "Empty enum value");
    return std::visit([](const auto& k) -> VALUE {
        if constexpr (std::is_same_v<std::decay_t<decltype(k)>, std::monostate>) return Qnil;
        else return rstr(torch::enumtype::_compute_enum_name{}(k));
    }, e);
}
VALUE enum_reduction(const AnyEnum& e) {
    return std::visit([](const auto& k) -> VALUE {
        using K = std::decay_t<decltype(k)>;
        if constexpr (std::is_same_v<K, torch::enumtype::kNone> || std::is_same_v<K, torch::enumtype::kMean> ||
                      std::is_same_v<K, torch::enumtype::kSum>) {
            using R = std::variant<torch::enumtype::kNone, torch::enumtype::kMean, torch::enumtype::kSum>;
            return rint(static_cast<int64_t>(torch::enumtype::reduction_get_enum(R(k))));
        } else {
            TORCH_CHECK(false, "reduction_get_enum accepts only kNone, kMean and kSum");
        }
    }, e);
}

void register_enums(VALUE mod) {
    VALUE ns = rb_define_module_under(mod, "Enumtype");
    VALUE base = define_class("Enumtype::Value");
    enum_classes = rb_ary_new();
    rb_gc_register_mark_object(enum_classes);
#define RBTORCH_ENUM_CLASS(name) rb_ary_push(enum_classes, rb_define_class_under(ns, "K" #name, base));
    RBTORCH_ENUMS(RBTORCH_ENUM_CLASS)
#undef RBTORCH_ENUM_CLASS
    // kName.new: the default constructor of the C++ struct.
    rb_define_singleton_method(base, "new", rbtorch::Method0([](VALUE klass) -> VALUE {
        return checked([&] {
            VALUE pos = rb_funcall(enum_classes, rb_intern("index"), 1, klass);
            TORCH_CHECK(!NIL_P(pos), "Abstract enum value class");
            auto i = NUM2LONG(pos);
            return EnumH::create(klass, enum_at(static_cast<size_t>(i)));
        });
    }), 0);
    XDEF(base, "name", 0, 0, return enum_name(EnumH::get(self)););
    XDEF(base, "==", 1, 1, return flag(rb_obj_class(argv[0]) == rb_obj_class(self)););
    XSDEF(ns, "get_enum_name", 1, 1, return enum_name(enum_arg(argv[0])););
    XSDEF(ns, "reduction_get_enum", 1, 1, return enum_reduction(enum_arg(argv[0])););
    VALUE computer = define_class("Enumtype::ComputeEnumName");
    rb_define_singleton_method(computer, "new", rbtorch::Method0([](VALUE klass) -> VALUE {
        return checked([&] { return Owned<torch::enumtype::_compute_enum_name>::create(klass); });
    }), 0);
    XDEF(computer, "call", 1, 1, Owned<torch::enumtype::_compute_enum_name>::get(self); return enum_name(enum_arg(argv[0])););
}

// ------------------------------------------------------------------------------------------
// ExpandingArray<D, T> for D = 1..3 and T = int64_t or double (the instantiations of torch::nn).
template <size_t D, class T>
using EA = torch::ExpandingArray<D, T>;
template <size_t D, class T>
using EAO = torch::ExpandingArrayWithOptionalElem<D, T>;
using AnyArray = std::variant<EA<1, int64_t>, EA<2, int64_t>, EA<3, int64_t>, EA<1, double>, EA<2, double>,
                              EA<3, double>, EAO<1, int64_t>, EAO<2, int64_t>, EAO<3, int64_t>, EAO<1, double>,
                              EAO<2, double>, EAO<3, double>>;
using ArrayH = Owned<AnyArray>;

template <class T>
T element(VALUE v) {
    if constexpr (std::is_same_v<T, double>) return NUM2DBL(rb_to_float(v));
    else return integer(v);
}
template <class T>
VALUE element_value(const T& v) {
    if constexpr (std::is_same_v<T, double>) return DBL2NUM(v);
    else if constexpr (std::is_same_v<T, int64_t>) return LL2NUM(v);
    else return v ? element_value(*v) : Qnil;
}
template <size_t D, class T, bool Optional>
AnyArray make_array(VALUE values) {
    using Opt = std::optional<T>;
    if constexpr (Optional) {
        if (!RB_TYPE_P(values, T_ARRAY)) {
            if (NIL_P(values)) return EAO<D, T>(c10::ArrayRef<Opt>(std::vector<Opt>(D)));  // inherited ArrayRef form
            return EAO<D, T>(element<T>(values));
        }
        std::vector<Opt> items;
        bool any_nil = false;
        for (long i = 0; i < RARRAY_LEN(values); ++i) {
            VALUE x = rb_ary_entry(values, i);
            any_nil |= NIL_P(x);
            items.push_back(NIL_P(x) ? Opt() : Opt(element<T>(x)));
        }
        if (any_nil) return EAO<D, T>(c10::ArrayRef<Opt>(items));
        std::vector<T> plain;
        for (auto& x : items) plain.push_back(*x);
        return EAO<D, T>(plain);
    } else {
        if (!RB_TYPE_P(values, T_ARRAY)) return EA<D, T>(element<T>(values));
        std::vector<T> items;
        for (long i = 0; i < RARRAY_LEN(values); ++i) items.push_back(element<T>(rb_ary_entry(values, i)));
        return EA<D, T>(items);
    }
}
template <class T, bool Optional>
AnyArray make_dim(size_t d, VALUE values) {
    if (d == 1) return make_array<1, T, Optional>(values);
    if (d == 2) return make_array<2, T, Optional>(values);
    TORCH_CHECK(d == 3, "ExpandingArray is bound for D = 1, 2 and 3");
    return make_array<3, T, Optional>(values);
}
VALUE array_new(int argc, VALUE* argv, VALUE klass, bool optional) {
    rb_check_arity(argc, 2, 3);
    return checked([&] {
        auto d = size_arg(argv[0]);
        bool real = argc == 3 && (is_symbol(argv[2], "double") || is_symbol(argv[2], "float"));
        TORCH_CHECK(argc < 3 || real || is_symbol(argv[2], "int64"), "Element type must be :int64 or :double");
        auto value = optional ? (real ? make_dim<double, true>(d, argv[1]) : make_dim<int64_t, true>(d, argv[1]))
                              : (real ? make_dim<double, false>(d, argv[1]) : make_dim<int64_t, false>(d, argv[1]));
        return ArrayH::create(klass, std::move(value));
    });
}
VALUE array_values(VALUE self) {
    return std::visit([](auto& a) {
        VALUE out = array();
        for (const auto& x : *a) push(out, element_value(x));  // operator* (std::array)
        return out;
    }, ArrayH::get(self));
}

void register_arrays(VALUE mod) {
    VALUE k = rb_define_class_under(mod, "ExpandingArray", rb_cObject);
    rb_undef_alloc_func(k);
    VALUE ko = rb_define_class_under(mod, "ExpandingArrayWithOptionalElem", k);
    rb_define_singleton_method(k, "new", rbtorch::MethodArgs([](int c, VALUE* v, VALUE klass) {
        return array_new(c, v, klass, false); }), -1);
    rb_define_singleton_method(ko, "new", rbtorch::MethodArgs([](int c, VALUE* v, VALUE klass) {
        return array_new(c, v, klass, true); }), -1);
    XDEF(k, "size", 0, 0, return std::visit([](auto& a) { return SIZET2NUM(a.size()); }, ArrayH::get(self)););
    // operator ArrayRef<T>
    XDEF(k, "to_a", 0, 0, return std::visit([](auto& a) {
        auto ref = static_cast<c10::ArrayRef<typename std::decay_t<decltype(*a)>::value_type>>(a);
        VALUE out = array();
        for (const auto& x : ref) push(out, element_value(x));
        return out;
    }, ArrayH::get(self)););
    XDEF(k, "deref", 0, 0, return array_values(self););  // operator*
    XDEF(k, "get", 0, 0, return array_values(self););    // operator->
    // Writes one element through the non-const operator*.
    XDEF(k, "[]=", 2, 2, return std::visit([&](auto& a) -> VALUE {
        auto i = size_arg(argv[0]);
        TORCH_CHECK(i < a.size(), "Index out of range");
        using V = typename std::decay_t<decltype(*a)>::value_type;
        if constexpr (std::is_same_v<V, int64_t> || std::is_same_v<V, double>) (*a)[i] = element<V>(argv[1]);
        else (*a)[i] = NIL_P(argv[1]) ? V() : V(element<typename V::value_type>(argv[1]));
        return argv[1];
    }, ArrayH::get(self)););
    XDEF(k, "to_s", 0, 0, return std::visit([](auto& a) {
        std::ostringstream out;
        out << a;
        return rstr(out.str());
    }, ArrayH::get(self)););
}

// ------------------------------------------------------------------------------------------
// torch::CountTensors and CountVariables (torch/csrc/utils/variadic.h).
template <class Counter>
void count_one(Counter& c, VALUE v) {
    if (NIL_P(v)) {
        if constexpr (std::is_same_v<Counter, torch::CountTensors>) c(std::optional<at::Tensor>());
        else throw Mismatch{};
    } else if (RB_TYPE_P(v, T_ARRAY)) {
        auto list = jit::tensors(v);
        if constexpr (std::is_same_v<Counter, torch::CountVariables>) c(at::ArrayRef<torch::autograd::Variable>(list));
        else c(at::ArrayRef<at::Tensor>(list));
    } else if (rb_typeddata_is_kind_of(v, &type_descriptor)) {
        c(tensor(v));
    } else {
        throw Mismatch{};  // no operator() overload for other types
    }
}
void register_variadic(VALUE mod) {
    for (auto name : {"CountTensors", "CountVariables"}) {
        VALUE k = rb_define_class_under(mod, name, rb_cObject);
        rb_undef_alloc_func(k);
        bool tensors = std::string(name) == "CountTensors";
        if (tensors) {
            rb_define_singleton_method(k, "new", rbtorch::Method0([](VALUE klass) {
                return checked([&] { return Owned<torch::CountTensors>::create(klass); }); }), 0);
            XDEF(k, "call", 1, 1, count_one(Owned<torch::CountTensors>::get(self), argv[0]); return self;);
            XDEF(k, "out", 0, 0, return SIZET2NUM(Owned<torch::CountTensors>::get(self).out););
        } else {
            rb_define_singleton_method(k, "new", rbtorch::Method0([](VALUE klass) {
                return checked([&] { return Owned<torch::CountVariables>::create(klass); }); }), 0);
            XDEF(k, "call", 1, 1, count_one(Owned<torch::CountVariables>::get(self), argv[0]); return self;);
            XDEF(k, "out", 0, 0, return SIZET2NUM(Owned<torch::CountVariables>::get(self).out););
        }
    }
    // torch::count_tensors / count_variables: the functor of the header applied to each argument.
    rb_define_singleton_method(mod, "count_tensors", rbtorch::MethodArgs([](int argc, VALUE* argv, VALUE) {
        return checked([&] {
            torch::CountTensors c;
            for (int i = 0; i < argc; ++i) count_one(c, argv[i]);
            return SIZET2NUM(c.out);
        });
    }), -1);
    rb_define_singleton_method(mod, "count_variables", rbtorch::MethodArgs([](int argc, VALUE* argv, VALUE) {
        return checked([&] {
            torch::CountVariables c;
            for (int i = 0; i < argc; ++i) count_one(c, argv[i]);
            return SIZET2NUM(c.out);
        });
    }), -1);
}

// ------------------------------------------------------------------------------------------
// torch::utils::SchemaInfo.
using SchemaInfoH = Owned<torch::utils::SchemaInfo>;
void register_schema_info(VALUE mod) {
    VALUE k = define_class("Utils::SchemaInfo");
    XSDEF(k, "new", 1, 1, {
        if (RB_TYPE_P(argv[0], T_STRING)) return SchemaInfoH::create(self, str(argv[0]).c_str());
        return SchemaInfoH::create(self, jit::schema_arg(argv[0]));
    });
    XDEF(k, "is_mutable", 0, 1, {
        auto& s = SchemaInfoH::get(self);
        if (argc == 0) return flag(s.is_mutable());
        if (RB_TYPE_P(argv[0], T_STRING) || SYMBOL_P(argv[0])) {
            auto name = SYMBOL_P(argv[0]) ? std::string(rb_id2name(SYM2ID(argv[0]))) : str(argv[0]);
            return flag(s.is_mutable(std::string_view(name)));
        }
        return flag(s.is_mutable(schema_argument(argv[0])));
    });
    XDEF(k, "has_argument", 1, 1, auto name = str(argv[0]); return flag(SchemaInfoH::get(self).has_argument(name)););
    XDEF(k, "is_nondeterministic", 0, 0, return flag(SchemaInfoH::get(self).is_nondeterministic()););
    XDEF(k, "may_alias", 2, 2,
         return flag(SchemaInfoH::get(self).may_alias(schema_argument(argv[0]), schema_argument(argv[1]))););
    XDEF(k, "may_contain_alias", 2, 3, {
        bool both = argc < 3 || boolean(argv[2]);
        return flag(SchemaInfoH::get(self).may_contain_alias(schema_argument(argv[0]), schema_argument(argv[1]), both));
    });
    XDEF(k, "add_argument_value", 2, 2, {
        SchemaInfoH::get(self).addArgumentValue(str(argv[0]), jit::ivalue(argv[1]));
        return self;
    });
    // Hash name => value, or Array of values (nil = no value) in argument order.
    XDEF(k, "add_argument_values", 1, 1, {
        auto& s = SchemaInfoH::get(self);
        if (RB_TYPE_P(argv[0], T_HASH)) {
            std::unordered_map<std::string, at::IValue> values;
            VALUE keys = rb_funcall(argv[0], rb_intern("keys"), 0);
            for (long i = 0; i < RARRAY_LEN(keys); ++i) {
                VALUE key = rb_ary_entry(keys, i);
                values.emplace(SYMBOL_P(key) ? rb_id2name(SYM2ID(key)) : str(key),
                               jit::ivalue(rb_hash_aref(argv[0], key)));
            }
            s.addArgumentValues(values);
        } else {
            if (!RB_TYPE_P(argv[0], T_ARRAY)) throw Mismatch{};
            std::vector<std::optional<at::IValue>> values;
            for (long i = 0; i < RARRAY_LEN(argv[0]); ++i) {
                VALUE x = rb_ary_entry(argv[0], i);
                values.push_back(NIL_P(x) ? std::nullopt : std::optional<at::IValue>(jit::ivalue(x)));
            }
            s.addArgumentValues(values);
        }
        return self;
    });
    XDEF(k, "has_input_argument_named", 1, 1, return flag(SchemaInfoH::get(self).hasInputArgumentNamed(str(argv[0]))););
}

// ------------------------------------------------------------------------------------------
// torch::IMethod: abstract interface; a Ruby subclass defines call(args, kwargs), name and
// set_argument_names(names) (returns the Array of names).
struct RubyIMethod final : torch::IMethod {
    VALUE self = Qnil;
    mutable std::string cached_name;
    c10::IValue operator()(std::vector<c10::IValue> args, const IValueMap& kwargs) const override {
        VALUE list = array();
        for (auto& a : args) push(list, jit::wrap_ivalue(a));
        VALUE hash = rb_hash_new();
        for (auto& [k, v] : kwargs) rb_hash_aset(hash, rstr(k), jit::wrap_ivalue(v));
        return jit::ivalue(rb_funcall(self, rb_intern("call"), 2, list, hash));
    }
    const std::string& name() const override {
        cached_name = str(rb_funcall(self, rb_intern("name"), 0));
        return cached_name;
    }
 protected:
    void setArgumentNames(std::vector<std::string>& names) const override {
        names = jit::strings(rb_funcall(self, rb_intern("set_argument_names"), 0));
    }
};
const rb_data_type_t imethod_type = {
    "RbTorchAI::IMethod", {nullptr, [](void* p) { delete static_cast<RubyIMethod*>(p); }},
    nullptr, nullptr, RUBY_TYPED_FREE_IMMEDIATELY};
RubyIMethod& imethod(VALUE v) {
    if (!rb_typeddata_is_kind_of(v, &imethod_type)) throw Mismatch{};
    auto p = static_cast<RubyIMethod*>(RTYPEDDATA_DATA(v));
    TORCH_CHECK(p, "Closed IMethod");
    return *p;
}
void register_imethod(VALUE mod) {
    VALUE k = rb_define_class_under(mod, "IMethod", rb_cObject);
    rb_define_alloc_func(k, +[](VALUE klass) {
        auto obj = TypedData_Wrap_Struct(klass, &imethod_type, nullptr);
        auto m = new RubyIMethod();  // IMethod() default constructor
        m->self = obj;
        RTYPEDDATA_DATA(obj) = m;
        return obj;
    });
    // IMethod(const IMethod&) / IMethod(IMethod&&) / operator=: copy the cached argument names.
    XDEF(k, "initialize_copy", 1, 1, {
        auto& src = imethod(argv[0]);
        auto& dst = imethod(self);
        static_cast<torch::IMethod&>(dst) = static_cast<const torch::IMethod&>(src);
        return self;
    });
    XDEF(k, "assign", 1, 1, {
        auto& dst = imethod(self);
        static_cast<torch::IMethod&>(dst) = static_cast<const torch::IMethod&>(imethod(argv[0]));
        return self;
    });
    XDEF(k, "close", 0, 0, {
        delete &imethod(self);
        RTYPEDDATA_DATA(self) = nullptr;
        return Qnil;
    });
    // Non-virtual members of IMethod reached through the C++ object.
    XDEF(k, "get_argument_names", 0, 0, return jit::strings_value(imethod(self).getArgumentNames()););
    XDEF(k, "invoke", 1, 2, {
        auto& m = imethod(self);
        auto args = jit::ivalues(argv[0]);
        torch::IMethod::IValueMap kwargs;
        if (argc == 2 && !NIL_P(argv[1])) {
            VALUE keys = rb_funcall(argv[1], rb_intern("keys"), 0);
            for (long i = 0; i < RARRAY_LEN(keys); ++i) {
                VALUE key = rb_ary_entry(keys, i);
                kwargs.emplace(SYMBOL_P(key) ? rb_id2name(SYM2ID(key)) : str(key), jit::ivalue(rb_hash_aref(argv[1], key)));
            }
        }
        const torch::IMethod& base = m;
        return jit::wrap_ivalue(jit::with_callbacks([&] { return base(std::move(args), kwargs); }));
    });
    XDEF(k, "method_name", 0, 0, const torch::IMethod& base = imethod(self); return rstr(base.name()););
}

// ------------------------------------------------------------------------------------------
// TorchDispatchMode guards: the constructor stashes the modes, close (or the end of the block)
// runs the destructor.
template <class G>
void register_guard(VALUE k) {
    rb_define_singleton_method(k, "new", rbtorch::Method0([](VALUE klass) -> VALUE {
        VALUE obj = checked([&] { return Owned<G>::create(klass); });
        if (!rb_block_given_p()) return obj;
        return rb_ensure(RUBY_METHOD_FUNC(rb_yield), obj, rbtorch::Method0([](VALUE o) {
            return Owned<G>::close(o); }), obj);
    }), 0);
    rb_define_method(k, "close", rbtorch::Method0([](VALUE self) { return checked([&] { return Owned<G>::close(self); }); }), 0);
}
void register_dispatch_mode(VALUE mod) {
    VALUE mode = define_class("TorchDispatchMode::StashTorchDispatchModeGuard");
    VALUE stack = define_class("TorchDispatchMode::StashTorchDispatchStackGuard");
    register_guard<torch::torch_dispatch_mode::StashTorchDispatchModeGuard>(mode);
    register_guard<torch::torch_dispatch_mode::StashTorchDispatchStackGuard>(stack);
    // The saved mode is a CPython object; without Python only its presence is reported.
    XDEF(mode, "get_cur_mode", 0, 0, {
        auto& m = Owned<torch::torch_dispatch_mode::StashTorchDispatchModeGuard>::get(self).get_cur_mode();
        return m ? address(m.get()) : Qnil;
    });
    (void)mod;
}

// ------------------------------------------------------------------------------------------
// torch::mps, pickle, equal_if_defined, isCustomClass.
void register_functions(VALUE mod) {
    VALUE mps = rb_define_module_under(mod, "Mps");
    XSDEF(mps, "is_available", 0, 0, return flag(torch::mps::is_available()););
    XSDEF(mps, "manual_seed", 1, 1, torch::mps::manual_seed(NUM2ULL(argv[0])); return Qnil;);
    XSDEF(mps, "synchronize", 0, 0, torch::mps::synchronize(); return Qnil;);
    XSDEF(mps, "commit", 0, 0, torch::mps::commit(); return Qnil;);
    XSDEF(mps, "get_command_buffer", 0, 0, return address(torch::mps::get_command_buffer()););
    XSDEF(mps, "get_dispatch_queue", 0, 0, return address(torch::mps::get_dispatch_queue()););
    // torch::pickle_save / pickle_load (torch/serialize.h): binary String.
    XSDEF(mod, "pickle_save", 1, 1, {
        auto data = torch::pickle_save(jit::ivalue(argv[0]));
        return jit::bytes(data.data(), data.size());
    });
    XSDEF(mod, "pickle_load", 1, 1, {
        auto text = str(argv[0]);
        return jit::wrap_ivalue(torch::pickle_load(std::vector<char>(text.begin(), text.end())));
    });
    XSDEF(mod, "equal_if_defined", 2, 2, {
        auto a = NIL_P(argv[0]) ? at::Tensor() : jit::tensor_arg(argv[0]);
        auto b = NIL_P(argv[1]) ? at::Tensor() : jit::tensor_arg(argv[1]);
        return flag(torch::equal_if_defined(a, b));
    });
    XSDEF(mod, "is_custom_class", 1, 1, return flag(torch::isCustomClass(jit::ivalue(argv[0]))););
}

void register_misc(VALUE mod) {
    register_enums(mod);
    register_arrays(mod);
    register_variadic(mod);
    register_schema_info(mod);
    register_imethod(mod);
    register_dispatch_mode(mod);
    register_functions(mod);
}
}  // namespace ext
}  // namespace rbtorch
