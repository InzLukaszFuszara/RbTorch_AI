// Compiled autograd (torch/csrc/dynamo/compiled_autograd.h, stage 1.9): cache keys, node calls,
// tensor and lifted IValue arguments, IValuePacker/PackedArgs, CompiledNodeArgs::collect,
// SwapSavedVariables::before/after and PyCompilerInterface. Included by simple.cpp after the other
// autograd headers. Values whose address matters (SwapSavedVariables stashes by address) live in
// Dynamo::Autograd::Slot objects; autograd objects (SavedVariable, Edge, InputMetadata, ...) are
// used in place.
namespace rbtorch {
#ifdef RBTORCH_PYTHON
namespace python {
c10::SafePyObject safe_object(VALUE);
PyObject* borrowed(VALUE);
VALUE wrap_borrowed(PyObject*);
}  // namespace python
#endif
namespace value_types { VALUE wrap_type(const c10::TypePtr&); }
namespace simple {
namespace dyn = torch::dynamo::autograd;

#define DY_DEF(klass, name, lo, hi, ...)                                                              \
    rb_define_method(klass, name, rbtorch::MethodArgs([](int argc, VALUE* argv, VALUE self) -> VALUE { \
        rb_check_arity(argc, lo, hi);                                                                \
        (void)argv; (void)self;                                                                      \
        return run([&]() -> VALUE { __VA_ARGS__ });                                                  \
    }), -1)
#define DY_SDEF(klass, name, lo, hi, ...)                                                             \
    rb_define_singleton_method(klass, name, rbtorch::MethodArgs([](int argc, VALUE* argv, VALUE self) -> VALUE { \
        rb_check_arity(argc, lo, hi);                                                                \
        (void)argv; (void)self;                                                                      \
        return run([&]() -> VALUE { __VA_ARGS__ });                                                  \
    }), -1)

VALUE size_input_class, cache_key_buffer_class, cache_key_class, node_call_class, node_calls_class, tensor_arg_class,
    tensor_args_class, lifted_arg_class, lifted_args_class, trace_state_class, packed_args_class, slot_class,
    py_interface_class, py_guard_class, functional_apply_class;

// ---------------------------------------------------------------------------------------------
// Python objects. Without --enable-python only nil (nullptr) is accepted.
c10::SafePyObject safe_py(VALUE value) {
#ifdef RBTORCH_PYTHON
    return python::safe_object(value);
#else
    (void)value;
    TORCH_CHECK(false, "c10::SafePyObject needs a Python interpreter (build with --enable-python)");
#endif
}
PyObject* py_compiler_arg(VALUE value) {
    if (NIL_P(value)) return nullptr;
#ifdef RBTORCH_PYTHON
    return python::borrowed(value);
#else
    TORCH_CHECK(false, "py_compiler must be nil without a Python interpreter (build with --enable-python)");
#endif
}
VALUE py_value(PyObject* object) {
    if (!object) return Qnil;
#ifdef RBTORCH_PYTHON
    return python::wrap_borrowed(object);
#else
    TORCH_CHECK(false, "PyObject without a Python interpreter");
#endif
}

dyn::SizeInput::DynType dyn_type(VALUE value) {
    if (SYMBOL_P(value)) {
        ID id = SYM2ID(value);
        if (id == rb_intern("static")) return dyn::SizeInput::STATIC;
        if (id == rb_intern("dynamic")) return dyn::SizeInput::DYNAMIC;
    }
    if (RB_INTEGER_TYPE_P(value)) return static_cast<dyn::SizeInput::DynType>(NUM2INT(value));
    rb_raise(rb_eArgError, "Expected :static or :dynamic");
}
VALUE dyn_type_value(dyn::SizeInput::DynType type) { return symbol(type == dyn::SizeInput::DYNAMIC ? "dynamic" : "static"); }

// ---------------------------------------------------------------------------------------------
// Conversions between Ruby values and the C++ types used by compiled autograd.
template <class T, class = void>
struct Conv {
    static T from(VALUE v) { return In<T>(v).get(); }
    static VALUE to(const T& v) { return Out{Qnil, 0, nullptr}(v); }
};
template <>
struct Conv<caffe2::TypeMeta> {
    static caffe2::TypeMeta from(VALUE v) { return caffe2::TypeMeta::fromScalarType(In<at::ScalarType>(v).get()); }
    static VALUE to(const caffe2::TypeMeta& v) { return Out{Qnil, 0, nullptr}(v); }
};
template <>
struct Conv<ag::VariableInfo> {
    static ag::VariableInfo from(VALUE v) { return object<ag::VariableInfo>(v); }
    static VALUE to(const ag::VariableInfo& v) { return wrap_shared_as(variable_info_class, std::make_shared<ag::VariableInfo>(v)); }
};
template <>
struct Conv<ag::InputMetadata> {
    static ag::InputMetadata from(VALUE v) { return object<ag::InputMetadata>(v); }
    static VALUE to(const ag::InputMetadata& v) { return wrap_shared_as(input_metadata_class, std::make_shared<ag::InputMetadata>(v)); }
};
template <>
struct Conv<ag::TypeAndSize> {
    static ag::TypeAndSize from(VALUE v) { return object<ag::TypeAndSize>(v); }
    static VALUE to(const ag::TypeAndSize& v) { return wrap_shared_as(type_and_size_class, std::make_shared<ag::TypeAndSize>(v)); }
};
template <>
struct Conv<at::TensorGeometry> {
    static at::TensorGeometry from(VALUE v) { return object<at::TensorGeometry>(v); }
    static VALUE to(const at::TensorGeometry& v) { return wrap_shared(std::make_shared<at::TensorGeometry>(v)); }
};
template <>
struct Conv<ag::Edge> {
    static ag::Edge from(VALUE v) { return edge_of(v); }
    static VALUE to(const ag::Edge& v) { return edge_value(v); }
};
template <>
struct Conv<NodePtr> {
    static NodePtr from(VALUE v) { return NIL_P(v) ? nullptr : node_ptr(v); }
    static VALUE to(const NodePtr& v) { return wrap_node(v); }
};
template <>
struct Conv<dyn::TensorArg> {
    static dyn::TensorArg from(VALUE v) { return object<dyn::TensorArg>(v); }
    static VALUE to(const dyn::TensorArg& v) { return wrap_shared_as(tensor_arg_class, std::make_shared<dyn::TensorArg>(v)); }
};
template <>
struct Conv<dyn::NodeCall> {
    static dyn::NodeCall from(VALUE v) { return object<dyn::NodeCall>(v); }
    static VALUE to(const dyn::NodeCall& v) { return wrap_shared_as(node_call_class, std::make_shared<dyn::NodeCall>(v)); }
};
template <class T>
struct Conv<std::vector<T>> {
    static std::vector<T> from(VALUE v) {
        if (!RB_TYPE_P(v, T_ARRAY)) throw Mismatch{};
        std::vector<T> out;
        for (long i = 0; i < RARRAY_LEN(v); ++i) out.push_back(Conv<T>::from(rb_ary_entry(v, i)));
        return out;
    }
    static VALUE to(const std::vector<T>& v) {
        VALUE out = rb_ary_new();
        for (const auto& item : v) rb_ary_push(out, Conv<T>::to(item));
        return out;
    }
};
template <class T, unsigned N>
struct Conv<c10::SmallVector<T, N>> {
    static c10::SmallVector<T, N> from(VALUE v) {
        auto items = Conv<std::vector<T>>::from(v);
        return c10::SmallVector<T, N>(items.begin(), items.end());
    }
    static VALUE to(const c10::SmallVector<T, N>& v) { return Conv<std::vector<T>>::to(std::vector<T>(v.begin(), v.end())); }
};
template <class T>
struct Conv<std::optional<T>> {
    static std::optional<T> from(VALUE v) {
        if (NIL_P(v)) return std::nullopt;
        return Conv<T>::from(v);
    }
    static VALUE to(const std::optional<T>& v) { return v ? Conv<T>::to(*v) : Qnil; }
};
template <class T>
struct Conv<c10::List<T>> {
    static c10::List<T> from(VALUE v) {
        c10::List<T> out;
        for (const auto& item : Conv<std::vector<T>>::from(v)) out.push_back(static_cast<T>(item));
        return out;
    }
    static VALUE to(const c10::List<T>& v) {
        VALUE out = rb_ary_new();
        for (size_t i = 0; i < v.size(); ++i) rb_ary_push(out, Conv<T>::to(v.get(i)));
        return out;
    }
};
template <class T>
struct Conv<c10::OptionalArray<T>> {
    static c10::OptionalArray<T> from(VALUE v) {
        if (NIL_P(v)) return c10::OptionalArray<T>();
        return c10::OptionalArray<T>(Conv<std::vector<T>>::from(v));
    }
    static VALUE to(const c10::OptionalArray<T>& v) { return Conv<std::optional<std::vector<T>>>::to(v.list); }
};
template <size_t N>
struct Conv<std::array<bool, N>> {
    static std::array<bool, N> from(VALUE v) {
        auto items = Conv<std::vector<bool>>::from(v);
        TORCH_CHECK(items.size() == N, "Expected ", N, " booleans");
        std::array<bool, N> out{};
        for (size_t i = 0; i < N; ++i) out[i] = items[i];
        return out;
    }
    static VALUE to(const std::array<bool, N>& v) { return Conv<std::vector<bool>>::to(std::vector<bool>(v.begin(), v.end())); }
};
template <class A, class B>
struct Conv<std::pair<A, B>> {
    static std::pair<A, B> from(VALUE v) {
        if (!RB_TYPE_P(v, T_ARRAY) || RARRAY_LEN(v) != 2) throw Mismatch{};
        return {Conv<A>::from(rb_ary_entry(v, 0)), Conv<B>::from(rb_ary_entry(v, 1))};
    }
    static VALUE to(const std::pair<A, B>& v) { return rb_assoc_new(Conv<A>::to(v.first), Conv<B>::to(v.second)); }
};
template <class V>
struct Conv<ska::flat_hash_map<std::string, V>> {
    static ska::flat_hash_map<std::string, V> from(VALUE v) {
        if (!RB_TYPE_P(v, T_HASH)) throw Mismatch{};
        ska::flat_hash_map<std::string, V> out;
        VALUE keys = rb_funcall(v, rb_intern("keys"), 0);
        for (long i = 0; i < RARRAY_LEN(keys); ++i) {
            VALUE k = rb_ary_entry(keys, i);
            out.emplace(string_arg(k), Conv<V>::from(rb_hash_aref(v, k)));
        }
        return out;
    }
    static VALUE to(const ska::flat_hash_map<std::string, V>& v) {
        std::vector<std::string> keys;
        for (const auto& [k, value] : v) keys.push_back(k);
        std::sort(keys.begin(), keys.end());
        VALUE out = rb_hash_new();
        for (const auto& k : keys) rb_hash_aset(out, ruby_string(k), Conv<V>::to(v.at(k)));
        return out;
    }
};

// ---------------------------------------------------------------------------------------------
// Kinds: Ruby names of the C++ types (Symbol, or [container, element] Arrays).
template <class T>
struct Tag {
    using type = T;
};
#define DY_KIND(N, ...)                              \
    struct K_##N {                                   \
        using type = __VA_ARGS__;                    \
        static constexpr const char* name = #N;      \
    };
DY_KIND(tensor, at::Tensor)
DY_KIND(int64, int64_t)
DY_KIND(sym_int, c10::SymInt)
DY_KIND(bool, bool)
DY_KIND(double, double)
DY_KIND(layout, c10::Layout)
DY_KIND(string, std::string)
DY_KIND(device, c10::Device)
DY_KIND(scalar, c10::Scalar)
DY_KIND(memory_format, c10::MemoryFormat)
DY_KIND(scalar_type, c10::ScalarType)
DY_KIND(size_t, size_t)
DY_KIND(type_meta, caffe2::TypeMeta)
DY_KIND(variable_info, ag::VariableInfo)
DY_KIND(input_metadata, ag::InputMetadata)
DY_KIND(type_and_size, ag::TypeAndSize)
DY_KIND(tensor_geometry, at::TensorGeometry)
DY_KIND(tensor_options, at::TensorOptions)
DY_KIND(ivalue, c10::IValue)
DY_KIND(sym_ints, std::vector<c10::SymInt>)
DY_KIND(int8, int8_t)
DY_KIND(int16, int16_t)
DY_KIND(int32, int32_t)
DY_KIND(uint8, uint8_t)
DY_KIND(uint16, uint16_t)
DY_KIND(uint32, uint32_t)
DY_KIND(float, float)
DY_KIND(device_type, c10::DeviceType)
DY_KIND(edge, ag::Edge)
DY_KIND(node, NodePtr)
DY_KIND(node_call, dyn::NodeCall)
DY_KIND(tensor_arg, dyn::TensorArg)
#undef DY_KIND
template <class... K>
struct Kinds {};
using BasicKinds = Kinds<K_tensor, K_int64, K_sym_int, K_bool, K_double, K_layout, K_string, K_device, K_scalar,
                         K_memory_format, K_scalar_type>;
using ExtraKinds = Kinds<K_size_t, K_type_meta, K_variable_info, K_input_metadata, K_type_and_size, K_tensor_geometry,
                         K_tensor_options, K_ivalue, K_sym_ints>;
using CollectKinds = Kinds<K_int8, K_int16, K_int32, K_uint8, K_uint16, K_uint32, K_float, K_device_type, K_edge,
                           K_node, K_node_call, K_tensor_arg>;
using PairKinds = Kinds<K_int64, K_bool, K_double, K_string, K_tensor, K_sym_int>;
using NumberKinds = Kinds<K_int64, K_double, K_sym_int>;

template <class... K, class F>
bool pick(Kinds<K...>, ID id, F& f) {
    return ((id == (rb_intern)(K::name) ? (f(Tag<typename K::type>{}), true) : false) || ...);
}
template <class F>
bool pick_element(VALUE kind, bool collect, F& f) {
    if (!SYMBOL_P(kind)) return false;
    ID id = SYM2ID(kind);
    return pick(BasicKinds{}, id, f) || pick(ExtraKinds{}, id, f) || (collect && pick(CollectKinds{}, id, f));
}
[[noreturn]] void unknown_kind(VALUE kind) {
    VALUE text = rb_inspect(kind);
    rb_raise(rb_eArgError, "Unknown compiled autograd kind %s", StringValueCStr(text));
}
// Calls f(Tag<T>{}) for the C++ type T named by kind. collect enables the CompiledNodeArgs-only kinds.
template <class F>
void with_kind(VALUE kind, bool collect, F&& f) {
    if (pick_element(kind, collect, f)) return;
    if (RB_TYPE_P(kind, T_ARRAY) && RARRAY_LEN(kind) >= 2 && SYMBOL_P(rb_ary_entry(kind, 0))) {
        ID c = SYM2ID(rb_ary_entry(kind, 0));
        VALUE inner = rb_ary_entry(kind, 1);
        bool found = false;
        auto as = [&](auto wrap) {
            return [&, wrap](auto tag) {
                using T = typename decltype(tag)::type;
                f(Tag<typename decltype(wrap(tag))::type>{});
                (void)sizeof(T);
            };
        };
        if (c == rb_intern("vector")) {
            auto g = as([](auto tag) { return Tag<std::vector<typename decltype(tag)::type>>{}; });
            found = pick_element(inner, collect, g);
        } else if (c == rb_intern("optional")) {
            auto g = as([](auto tag) { return Tag<std::optional<typename decltype(tag)::type>>{}; });
            found = pick_element(inner, collect, g);
        } else if (c == rb_intern("small_vector")) {
            auto g = as([](auto tag) { return Tag<c10::SmallVector<typename decltype(tag)::type, c10::kDimVectorStaticSize>>{}; });
            found = SYMBOL_P(inner) && pick(BasicKinds{}, SYM2ID(inner), g);
        } else if (c == rb_intern("list") && SYMBOL_P(inner)) {
            auto g = as([](auto tag) { return Tag<c10::List<typename decltype(tag)::type>>{}; });
            found = pick(BasicKinds{}, SYM2ID(inner), g);
        } else if (c == rb_intern("optional_array") && SYMBOL_P(inner)) {
            auto g = as([](auto tag) { return Tag<c10::OptionalArray<typename decltype(tag)::type>>{}; });
            found = pick(NumberKinds{}, SYM2ID(inner), g);
        } else if (c == rb_intern("map") && SYMBOL_P(inner)) {
            auto g = as([](auto tag) { return Tag<ska::flat_hash_map<std::string, typename decltype(tag)::type>>{}; });
            found = pick(BasicKinds{}, SYM2ID(inner), g) || (SYM2ID(inner) == rb_intern("ivalue") && (g(Tag<c10::IValue>{}), true));
        } else if (c == rb_intern("bools") && RB_INTEGER_TYPE_P(inner)) {
            switch (NUM2INT(inner)) {
                case 1: f(Tag<std::array<bool, 1>>{}); found = true; break;
                case 2: f(Tag<std::array<bool, 2>>{}); found = true; break;
                case 3: f(Tag<std::array<bool, 3>>{}); found = true; break;
                case 4: f(Tag<std::array<bool, 4>>{}); found = true; break;
                default: break;
            }
        } else if (collect && c == rb_intern("pair") && RARRAY_LEN(kind) == 3 && SYMBOL_P(inner) &&
                   SYMBOL_P(rb_ary_entry(kind, 2))) {
            ID second = SYM2ID(rb_ary_entry(kind, 2));
            auto g = [&](auto first) {
                using A = typename decltype(first)::type;
                auto h = [&](auto tag) { f(Tag<std::pair<A, typename decltype(tag)::type>>{}); };
                found = pick(PairKinds{}, second, h);
            };
            pick(PairKinds{}, SYM2ID(inner), g);
        }
        if (found) return;
    }
    unknown_kind(kind);
}

// Traits: which operations a type supports (containers follow their elements).
template <class T>
struct Elem {
    using type = T;
    static constexpr bool container = false;
};
template <class T>
struct Elem<std::vector<T>> { using type = T; static constexpr bool container = true; };
template <class T>
struct Elem<std::optional<T>> { using type = T; static constexpr bool container = true; };
template <class T, unsigned N>
struct Elem<c10::SmallVector<T, N>> { using type = T; static constexpr bool container = true; };
template <class T>
struct Elem<c10::List<T>> { using type = T; static constexpr bool container = true; };
template <class T>
struct Elem<c10::OptionalArray<T>> { using type = T; static constexpr bool container = true; };
template <class T>
struct Elem<ska::flat_hash_map<std::string, T>> { using type = T; static constexpr bool container = true; };

template <class T, class... U>
constexpr bool one_of = (std::is_same_v<T, U> || ...);

// SwapSavedVariables::before/after overloads (compiled_autograd.h).
template <class T>
constexpr bool swappable() {
    if constexpr (std::is_same_v<T, c10::SymInt>) return true;
    else if constexpr (std::is_same_v<T, std::vector<c10::SymInt>>) return true;
    else if constexpr (one_of<T, std::vector<bool>, c10::SmallVector<bool, c10::kDimVectorStaticSize>>) return false;
    else if constexpr (Elem<T>::container) {
        using E = typename Elem<T>::type;
        if constexpr (one_of<T, c10::List<E>>) return false;
        else if constexpr (one_of<T, ska::flat_hash_map<std::string, E>>) return std::is_same_v<E, c10::IValue> || swappable<E>();
        else return swappable<E>();
    } else
        return one_of<T, at::Tensor, c10::IValue, ag::Edge, ag::InputMetadata, at::TensorGeometry, ag::TypeAndSize,
                      ag::VariableInfo, bool, c10::Device, c10::DeviceType, c10::Layout, c10::MemoryFormat, c10::Scalar,
                      c10::ScalarType, c10::TensorOptions, caffe2::TypeMeta, double, int64_t, std::string>;
}
// IValuePacker specializations and IValue-constructible generic types.
template <class T>
constexpr bool packable() {
    if constexpr (std::is_same_v<T, std::vector<c10::SymInt>>) return true;
    else if constexpr (one_of<T, std::vector<c10::IValue>, std::vector<bool>, std::optional<std::vector<bool>>, c10::List<bool>>) return false;
    else if constexpr (one_of<T, std::array<bool, 1>, std::array<bool, 2>, std::array<bool, 3>, std::array<bool, 4>>) return true;
    else if constexpr (Elem<T>::container) {
        using E = typename Elem<T>::type;
        if constexpr (one_of<T, ska::flat_hash_map<std::string, E>>) return false;
        else if constexpr (one_of<T, c10::SmallVector<E, c10::kDimVectorStaticSize>>) return false;
        else return packable<E>();
    } else
        return one_of<T, at::Tensor, int64_t, c10::SymInt, bool, double, c10::Layout, std::string, c10::Device, c10::Scalar,
                      c10::MemoryFormat, c10::ScalarType, size_t, caffe2::TypeMeta, ag::VariableInfo, ag::InputMetadata,
                      ag::TypeAndSize, at::TensorGeometry, at::TensorOptions, c10::IValue>;
}
template <class T>
constexpr bool collectable() {
    if constexpr (one_of<T, c10::List<typename Elem<T>::type>, c10::SmallVector<typename Elem<T>::type, c10::kDimVectorStaticSize>>)
        return false;
    else if constexpr (Elem<T>::container) return collectable<typename Elem<T>::type>();
    else return !one_of<T, std::array<bool, 1>, std::array<bool, 2>, std::array<bool, 3>, std::array<bool, 4>>;
}

// ---------------------------------------------------------------------------------------------
// Slot: a C++ value of a named kind with a stable address.
struct Slot {
    std::shared_ptr<void> data;
};
VALUE slot_new(VALUE klass, VALUE value, VALUE kind) {
    Slot slot;
    with_kind(kind, true, [&](auto tag) {
        using T = typename decltype(tag)::type;
        slot.data = std::make_shared<T>(Conv<T>::from(value));
    });
    VALUE obj = Owned<Slot>::create(klass, std::move(slot));
    rb_iv_set(obj, "@kind", kind);
    return obj;
}
bool is_slot(VALUE v) { return rb_typeddata_is_kind_of(v, &Owned<Slot>::type); }
template <class T>
T& slot_value(VALUE slot) {
    auto& s = Owned<Slot>::get(slot);
    TORCH_CHECK(s.data, "Empty Slot");
    return *static_cast<T*>(s.data.get());
}
VALUE slot_kind(VALUE slot) { return rb_iv_get(slot, "@kind"); }
VALUE slot_read(VALUE slot) {
    VALUE result = Qnil;
    with_kind(slot_kind(slot), true, [&](auto tag) {
        using T = typename decltype(tag)::type;
        result = Conv<T>::to(slot_value<T>(slot));
    });
    return result;
}

// ---------------------------------------------------------------------------------------------
// Holders for objects that keep references to constructor arguments.
struct TensorArgsHolder {
    std::optional<size_t> index;
    dyn::TensorArgs args{index};
    explicit TensorArgsHolder(std::optional<size_t> i) : index(i) {}
};
struct LiftedArgsHolder {
    std::optional<size_t> index;
    dyn::LiftedIValueArgs args{index};
    explicit LiftedArgsHolder(std::optional<size_t> i) : index(i) {}
};
struct LiftedArgHolder {
    c10::IValue actual;
    dyn::LiftedIValueArg arg{&actual};
};
struct KeyHolder {
    std::string bytes;
    std::string type_name;
    std::unique_ptr<dyn::CacheKey> key;
};
std::optional<size_t> optional_index(int argc, VALUE* argv, int i) {
    if (argc <= i || NIL_P(argv[i])) return std::nullopt;
    return In<size_t>(argv[i]).get();
}
CompilerCall& compiler_of(VALUE v) { return *Owned<std::shared_ptr<CompilerCall>>::get(v); }

std::shared_ptr<dyn::NodeCall> node_call_arg(VALUE value) {
    if (rb_obj_is_kind_of(value, node_call_class)) {
        auto& ref = Owned<Ref<dyn::NodeCall>>::get(value);
        if (ref.owned) return ref.owned;
        return std::shared_ptr<dyn::NodeCall>(ref.pointer, [](dyn::NodeCall*) {});  // the caller keeps the owner
    }
    return std::make_shared<dyn::NodeCall>(0, node_ptr(value));
}
std::shared_ptr<dyn::TraceState> trace_state_arg(VALUE value) {
    auto& ref = Owned<Ref<dyn::TraceState>>::get(value);
    TORCH_CHECK(ref.owned, "TraceState must be owned");
    return ref.owned;
}

// ---------------------------------------------------------------------------------------------
// PyCompilerInterface subclasses written in Ruby.
using FunctionalApply = dyn::functional_apply_t;
bool overridden(VALUE self, const char* name) {
    VALUE method = rb_obj_method(self, ID2SYM(rb_intern(name)));
    return rb_funcall(method, rb_intern("owner"), 0) != py_interface_class;
}
VALUE tensors_value(const ag::variable_list& v) { return vars_value(v); }
struct RubyCompiler final : dyn::PyCompilerInterface {
    VALUE self = Qnil;
    template <class R, class F>
    R forward(const char* name, F base, std::initializer_list<VALUE> args, R (*convert)(VALUE)) const {
        if (!overridden(self, name)) return base();
        return gvl::callback([&]() -> R { return convert(call_ruby(self, name, args)); });
    }
    std::string bind_function(PyObject* py, const std::string& fn_name, FunctionalApply fn,
                              std::vector<at::TypePtr> schema, bool is_custom, bool is_traceable) const override {
        return gvl::callback([&]() -> std::string {
            if (!overridden(self, "bind_function"))
                return dyn::PyCompilerInterface::bind_function(py, fn_name, fn, schema, is_custom, is_traceable);
            VALUE types = rb_ary_new();
            for (auto& t : schema) rb_ary_push(types, value_types::wrap_type(t));
            VALUE apply = Owned<FunctionalApply>::create(functional_apply_class, fn);
            return string_arg(call_ruby(self, "bind_function",
                                        {py_value(py), ruby_string(fn_name), apply, types, flag(is_custom), flag(is_traceable)}));
        });
    }
    ag::variable_list call_function(PyObject* py, const char* method, const std::string& fn_name, const ag::variable_list& inputs,
                                    const dyn::ivalue_list& packed, const c10::IValue& meta) const override {
        return gvl::callback([&]() -> ag::variable_list {
            if (!overridden(self, "call_function"))
                return dyn::PyCompilerInterface::call_function(py, method, fn_name, inputs, packed, meta);
            return vars(call_ruby(self, "call_function", {py_value(py), ruby_string(method), ruby_string(fn_name),
                                                          vars_value(inputs), Conv<std::vector<c10::IValue>>::to(packed),
                                                          Conv<c10::IValue>::to(meta)}));
        });
    }
    ag::variable_list call_copy_slices_prologue(PyObject* py, const ag::variable_list& inputs, const at::TensorGeometry& base,
                                                const at::TensorGeometry& view) const override {
        return gvl::callback([&]() -> ag::variable_list {
            if (!overridden(self, "call_copy_slices_prologue"))
                return dyn::PyCompilerInterface::call_copy_slices_prologue(py, inputs, base, view);
            return vars(call_ruby(self, "call_copy_slices_prologue",
                                  {py_value(py), vars_value(inputs), Conv<at::TensorGeometry>::to(base), Conv<at::TensorGeometry>::to(view)}));
        });
    }
    ag::variable_list call_copy_slices_epilogue(PyObject* py, const std::vector<bool>& needs, const at::Tensor& result,
                                                const ag::variable_list& res, const at::Tensor& grad_slice) const override {
        return gvl::callback([&]() -> ag::variable_list {
            if (!overridden(self, "call_copy_slices_epilogue"))
                return dyn::PyCompilerInterface::call_copy_slices_epilogue(py, needs, result, res, grad_slice);
            return vars(call_ruby(self, "call_copy_slices_epilogue",
                                  {py_value(py), bools_value(needs), tensor_or_nil(result), vars_value(res), tensor_or_nil(grad_slice)}));
        });
    }
    at::Tensor call_unpack(PyObject* py, std::optional<size_t> hook_id, size_t input_id) const override {
        return gvl::callback([&]() -> at::Tensor {
            if (!overridden(self, "call_unpack")) return dyn::PyCompilerInterface::call_unpack(py, hook_id, input_id);
            VALUE r = call_ruby(self, "call_unpack", {py_value(py), hook_id ? ULL2NUM(*hook_id) : Qnil, ULL2NUM(input_id)});
            return NIL_P(r) ? at::Tensor() : In<at::Tensor>(r).get();
        });
    }
    at::Tensor call_accumulate_grad(PyObject* py, const at::Tensor& variable, const at::Tensor& variable_grad,
                                    const at::Tensor& grad, bool post) const override {
        return gvl::callback([&]() -> at::Tensor {
            if (!overridden(self, "call_accumulate_grad"))
                return dyn::PyCompilerInterface::call_accumulate_grad(py, variable, variable_grad, grad, post);
            VALUE r = call_ruby(self, "call_accumulate_grad",
                                {py_value(py), tensor_or_nil(variable), tensor_or_nil(variable_grad), tensor_or_nil(grad), flag(post)});
            return NIL_P(r) ? at::Tensor() : In<at::Tensor>(r).get();
        });
    }
};
using InterfaceP = std::unique_ptr<dyn::PyCompilerInterface>;
dyn::PyCompilerInterface& interface_of(VALUE v) {
    if (rb_typeddata_is_kind_of(v, &Owned<const dyn::PyCompilerInterface*>::type)) {
        auto p = Owned<const dyn::PyCompilerInterface*>::get(v);
        TORCH_CHECK(p, "Closed PyCompilerInterface");
        return *const_cast<dyn::PyCompilerInterface*>(p);
    }
    auto& p = Owned<InterfaceP>::get(v);
    TORCH_CHECK(p, "PyCompilerInterface was moved into a PyCompilerGuard");
    return *p;
}
VALUE interface_alloc(VALUE klass) {
    auto impl = std::make_unique<RubyCompiler>();
    auto* raw = impl.get();
    VALUE obj = Owned<InterfaceP>::create(klass, std::move(impl));
    raw->self = obj;
    return obj;
}
struct DyGuardBox {
    std::unique_ptr<dyn::PyCompilerGuard> guard;
};

// ---------------------------------------------------------------------------------------------
// CompiledNodeArgs::collect and SwapSavedVariables::before/after.
template <class T>
void collect_value(CompiledArgs& args, T& value, VALUE flag_value) {
    if constexpr (std::is_same_v<T, c10::IValue>) args.collect(value, RTEST(flag_value));
    else if constexpr (std::is_same_v<T, ag::Edge> || std::is_same_v<T, dyn::NodeCall> || std::is_same_v<T, dyn::TensorArg>)
        args.collect(static_cast<const T&>(value));
    else if constexpr (collectable<T>()) args.collect(value);
    else TORCH_CHECK(false, "CompiledNodeArgs::collect does not take this kind");
}
template <class T>
void swap_value(SwapSaved& swap, T& value, bool before) {
    if constexpr (swappable<T>()) {
        if (before) swap.before(value);
        else swap.after(value);
    } else {
        TORCH_CHECK(false, "SwapSavedVariables::before/after does not take this kind");
    }
}
// Objects that are used in place: SavedVariable, Edge, InputMetadata, TensorGeometry, TypeAndSize, VariableInfo.
template <class F>
bool with_object(VALUE v, F&& f) {
    if (rb_obj_is_kind_of(v, saved_variable_class)) return f(saved_of(v)), true;
    if (rb_obj_is_kind_of(v, edge_class)) return f(edge_of(v)), true;
    if (rb_obj_is_kind_of(v, input_metadata_class)) return f(object<ag::InputMetadata>(v)), true;
    if (rb_obj_is_kind_of(v, type_and_size_class)) return f(object<ag::TypeAndSize>(v)), true;
    if (rb_obj_is_kind_of(v, variable_info_class)) return f(object<ag::VariableInfo>(v)), true;
    if (rb_obj_is_kind_of(v, object_class<at::TensorGeometry>)) return f(object<at::TensorGeometry>(v)), true;
    return false;
}
VALUE swap_call(VALUE self, VALUE target, bool before) {
    auto& swap = swap_saved(self);
    if (is_slot(target)) {
        with_kind(slot_kind(target), false, [&](auto tag) {
            using T = typename decltype(tag)::type;
            swap_value(swap, slot_value<T>(target), before);
        });
        return target;
    }
    bool done = with_object(target, [&](auto& value) {
        if (before) swap.before(value);
        else swap.after(value);
    });
    if (!done) throw Mismatch{};
    return target;
}

// IValuePacker<T>.
template <class T>
VALUE pack_value(VALUE value) {
    if constexpr (packable<T>()) {
        if (is_slot(value)) return Conv<c10::IValue>::to(dyn::IValuePacker<T>::pack(slot_value<T>(value)));
        return Conv<c10::IValue>::to(dyn::IValuePacker<T>::pack(Conv<T>::from(value)));
    } else {
        TORCH_CHECK(false, "IValuePacker does not take this kind");
    }
}
template <class T>
c10::TypePtr packed_type_of() {
    if constexpr (packable<T>()) return dyn::IValuePacker<T>::packed_type();
    else TORCH_CHECK(false, "IValuePacker does not take this kind");
}
template <class T>
VALUE unpack_value(const c10::IValue& value) {
    if constexpr (packable<T>()) return Conv<T>::to(dyn::IValuePacker<T>::unpack(value));
    else TORCH_CHECK(false, "IValuePacker does not take this kind");
}
template <class T>
c10::IValue ivalue_for(VALUE value) {
    if (rb_typeddata_is_kind_of(value, &Owned<c10::IValue>::type)) return Owned<c10::IValue>::get(value);
    return argument(value, packed_type_of<T>());
}

void register_dynamo(VALUE mod) {
    VALUE m = rb_define_module_under(rb_define_module_under(mod, "Dynamo"), "Autograd");

    // SizeInput(DynType, int64_t).
    size_input_class = define_class<dyn::SizeInput>(m, "SizeInput");
    DY_SDEF(size_input_class, "new", 2, 2,
            return wrap_shared_as(self, std::make_shared<dyn::SizeInput>(dyn_type(argv[0]), In<int64_t>(argv[1]).get())););
    DY_DEF(size_input_class, "dyn_type", 0, 0, return dyn_type_value(object<dyn::SizeInput>(self).dyn_type););
    DY_DEF(size_input_class, "value", 0, 0, return LL2NUM(object<dyn::SizeInput>(self).value););

    // CacheKeyBuffer(const uint8_t*, uint16_t): the bytes of a Ruby String.
    cache_key_buffer_class = subclass(m, "CacheKeyBuffer", rb_cObject);
    DY_SDEF(cache_key_buffer_class, "new", 1, 1, {
        std::string bytes = string_arg(argv[0]);
        TORCH_CHECK(bytes.size() <= UINT16_MAX, "CacheKeyBuffer is limited to 65535 bytes");
        auto len = static_cast<uint16_t>(bytes.size());
        VALUE obj = Owned<std::pair<std::unique_ptr<dyn::CacheKeyBuffer>, uint16_t>>::create(
            self, std::make_unique<dyn::CacheKeyBuffer>(reinterpret_cast<const uint8_t*>(bytes.data()), len), len);
        return obj;
    });
    DY_DEF(cache_key_buffer_class, "get", 0, 0, {
        auto& p = Owned<std::pair<std::unique_ptr<dyn::CacheKeyBuffer>, uint16_t>>::get(self);
        return rb_str_new(reinterpret_cast<const char*>(p.first->get()), p.second);
    });

    // CacheKey(type_index of a Node (or void for nil), bytes).
    cache_key_class = subclass(m, "CacheKey", rb_cObject);
    DY_SDEF(cache_key_class, "new", 2, 2, {
        KeyHolder h;
        h.bytes = string_arg(argv[1]);
        TORCH_CHECK(h.bytes.size() <= UINT16_MAX, "CacheKey is limited to 65535 bytes");
        std::type_index type = typeid(void);
        if (!NIL_P(argv[0])) {
            auto& node = node_of(argv[0]);
            type = typeid(node);
        }
        h.type_name = c10::demangle(type.name());
        h.key = std::make_unique<dyn::CacheKey>(type, reinterpret_cast<const uint8_t*>(h.bytes.data()),
                                                static_cast<uint16_t>(h.bytes.size()));
        return Owned<KeyHolder>::create(self, std::move(h));
    });
    DY_DEF(cache_key_class, "hash", 0, 0, return ULL2NUM(Owned<KeyHolder>::get(self).key->hash()););
    DY_DEF(cache_key_class, "<", 1, 1, return flag(*Owned<KeyHolder>::get(self).key < *Owned<KeyHolder>::get(argv[0]).key););
    DY_DEF(cache_key_class, "==", 1, 1, {
        if (!rb_typeddata_is_kind_of(argv[0], &Owned<KeyHolder>::type)) return Qfalse;
        return flag(*Owned<KeyHolder>::get(self).key == *Owned<KeyHolder>::get(argv[0]).key);
    });
    rb_define_alias(cache_key_class, "eql?", "==");
    DY_DEF(cache_key_class, "node_type", 0, 0, return ruby_string(Owned<KeyHolder>::get(self).type_name););
    DY_DEF(cache_key_class, "key_size", 0, 0, return UINT2NUM(Owned<KeyHolder>::get(self).key->key_size););
    DY_DEF(cache_key_class, "key", 0, 0, return rb_str_new(Owned<KeyHolder>::get(self).bytes.data(), Owned<KeyHolder>::get(self).bytes.size()););

    // NodeCall(uint32_t, shared_ptr<Node>).
    node_call_class = define_class<dyn::NodeCall>(m, "NodeCall");
    DY_SDEF(node_call_class, "new", 2, 2,
            return wrap_shared_as(self, std::make_shared<dyn::NodeCall>(In<uint32_t>(argv[0]).get(), node_ptr(argv[1]))););
    DY_DEF(node_call_class, "id", 0, 0, return UINT2NUM(object<dyn::NodeCall>(self).id););
    DY_DEF(node_call_class, "node", 0, 0, return wrap_node(object<dyn::NodeCall>(self).node););
    DY_DEF(node_call_class, "mark_output", 2, 2, object<dyn::NodeCall>(self).mark_output(NUM2INT(argv[0]), NUM2INT(argv[1])); return Qnil;);
    DY_DEF(node_call_class, "graph_output", 0, 0, return Conv<std::vector<std::pair<int64_t, int64_t>>>::to(
        std::vector<std::pair<int64_t, int64_t>>(object<dyn::NodeCall>(self).graph_output.begin(), object<dyn::NodeCall>(self).graph_output.end())););
    DY_DEF(node_call_class, "tensor_pre_hooks", 0, 0, {
        auto& v = object<dyn::NodeCall>(self).tensor_pre_hooks;
        return Conv<std::vector<std::pair<int64_t, int64_t>>>::to(std::vector<std::pair<int64_t, int64_t>>(v.begin(), v.end()));
    });
    DY_DEF(node_call_class, "cpp_tensor_pre_hooks", 0, 0, {
        auto& v = object<dyn::NodeCall>(self).cpp_tensor_pre_hooks;
        return Conv<std::vector<std::pair<int64_t, int64_t>>>::to(std::vector<std::pair<int64_t, int64_t>>(v.begin(), v.end()));
    });
    DY_DEF(node_call_class, "pre_hooks", 0, 0, return Out{Qnil, 0, nullptr}(object<dyn::NodeCall>(self).pre_hooks););
    DY_DEF(node_call_class, "post_hooks", 0, 0, return Out{Qnil, 0, nullptr}(object<dyn::NodeCall>(self).post_hooks););
    DY_DEF(node_call_class, "post_acc_grad_hooks", 0, 0, return Out{Qnil, 0, nullptr}(object<dyn::NodeCall>(self).post_acc_grad_hooks););
    DY_DEF(node_call_class, "needed", 0, 0, return flag(object<dyn::NodeCall>(self).needed););
    DY_DEF(node_call_class, "needed=", 1, 1, object<dyn::NodeCall>(self).needed = RTEST(argv[0]); return argv[0];);

    // NodeCalls: lookup(node) creates the call, lookup(id) finds it, clear.
    node_calls_class = define_class<dyn::NodeCalls>(m, "NodeCalls");
    DY_SDEF(node_calls_class, "new", 0, 0, return wrap_shared_as(self, std::make_shared<dyn::NodeCalls>()););
    DY_DEF(node_calls_class, "lookup", 1, 1, {
        auto& calls = object<dyn::NodeCalls>(self);
        if (RB_INTEGER_TYPE_P(argv[0]))
            return wrap_borrowed_as(node_call_class, const_cast<dyn::NodeCall&>(std::as_const(calls).lookup(In<uint32_t>(argv[0]).get())), self);
        return wrap_borrowed_as(node_call_class, calls.lookup(node_ptr(argv[0])), self);
    });
    DY_DEF(node_calls_class, "clear", 0, 0, object<dyn::NodeCalls>(self).clear(); return Qnil;);
    DY_DEF(node_calls_class, "size", 0, 0, return ULL2NUM(object<dyn::NodeCalls>(self).size()););

    // TensorArg(uint32_t = 0).
    tensor_arg_class = define_class<dyn::TensorArg>(m, "TensorArg");
    DY_SDEF(tensor_arg_class, "new", 0, 1,
            return wrap_shared_as(self, std::make_shared<dyn::TensorArg>(argc ? In<uint32_t>(argv[0]).get() : 0)););
    DY_DEF(tensor_arg_class, "index", 0, 0, return UINT2NUM(object<dyn::TensorArg>(self).index()););
    DY_DEF(tensor_arg_class, "defined", 0, 0, return flag(object<dyn::TensorArg>(self).defined()););
    rb_define_alias(tensor_arg_class, "defined?", "defined");
    DY_DEF(tensor_arg_class, "id", 0, 0, return UINT2NUM(object<dyn::TensorArg>(self).id););
    DY_DEF(tensor_arg_class, "proxy_tensor", 0, 0, return tensor_or_nil(object<dyn::TensorArg>(self).proxy_tensor););
    DY_DEF(tensor_arg_class, "proxy_tensor=", 1, 1, {
        object<dyn::TensorArg>(self).proxy_tensor = NIL_P(argv[0]) ? at::Tensor() : In<at::Tensor>(argv[0]).get();
        return argv[0];
    });

    // TensorArgs(optional<size_t> active node call index).
    tensor_args_class = define_class<dyn::TensorArgs>(m, "TensorArgs");
    DY_SDEF(tensor_args_class, "new", 0, 1, {
        auto holder = std::make_shared<TensorArgsHolder>(optional_index(argc, argv, 0));
        auto* raw = &holder->args;
        return Owned<Ref<dyn::TensorArgs>>::create(self, Ref<dyn::TensorArgs>{raw, nullptr, holder});
    });
    DY_DEF(tensor_args_class, "add", 1, 2, {
        auto& a = object<dyn::TensorArgs>(self);
        if (argc == 2) return wrap_borrowed_as(tensor_arg_class, a.add(saved_of(argv[0]), node_ptr(argv[1])), self);
        return wrap_borrowed_as(tensor_arg_class, a.add(In<at::Tensor>(argv[0]).get()), self);
    });
    DY_DEF(tensor_args_class, "lookup", 1, 2, {
        auto& a = object<dyn::TensorArgs>(self);
        if (rb_obj_is_kind_of(argv[0], saved_variable_class)) {
            rb_check_arity(argc, 1, 1);
            return wrap_borrowed_as(tensor_arg_class, a.lookup(saved_of(argv[0])), self);
        }
        at::Tensor t = NIL_P(argv[0]) ? at::Tensor() : In<at::Tensor>(argv[0]).get();
        return wrap_borrowed_as(tensor_arg_class, a.lookup(t, argc > 1 && RTEST(argv[1])), self);
    });
    DY_DEF(tensor_args_class, "inputs", 0, 0, return vars_value(object<dyn::TensorArgs>(self).inputs););
    DY_DEF(tensor_args_class, "input_origins", 0, 0, return Out{Qnil, 0, nullptr}(object<dyn::TensorArgs>(self).input_origins););

    // LiftedIValueArg(const IValue*): the actual value lives in the Ruby object.
    lifted_arg_class = subclass(m, "LiftedIValueArg", rb_cObject);
    DY_SDEF(lifted_arg_class, "new", 1, 1, {
        auto holder = std::make_unique<LiftedArgHolder>();
        holder->actual = In<c10::IValue>(argv[0]).get();
        return Owned<std::unique_ptr<LiftedArgHolder>>::create(self, std::move(holder));
    });
    DY_DEF(lifted_arg_class, "actual", 0, 0, return Conv<c10::IValue>::to(*Owned<std::unique_ptr<LiftedArgHolder>>::get(self)->arg.actual_ptr););
    DY_DEF(lifted_arg_class, "proxy", 0, 0, {
        auto& p = Owned<std::unique_ptr<LiftedArgHolder>>::get(self)->arg.proxy;
        return p.isNone() || p.isTensor() || p.isInt() || p.isDouble() || p.isBool() || p.isString() || p.isSymInt() ? Conv<c10::IValue>::to(p) : Qnil;
    });
    DY_DEF(lifted_arg_class, "proxy=", 1, 1, Owned<std::unique_ptr<LiftedArgHolder>>::get(self)->arg.proxy = In<c10::IValue>(argv[0]).get(); return argv[0];);

    // LiftedIValueArgs(optional<size_t>): add/next_proxy take :ivalue Slots (their address is the key).
    lifted_args_class = define_class<dyn::LiftedIValueArgs>(m, "LiftedIValueArgs");
    DY_SDEF(lifted_args_class, "new", 0, 1, {
        auto holder = std::make_shared<LiftedArgsHolder>(optional_index(argc, argv, 0));
        auto* raw = &holder->args;
        return Owned<Ref<dyn::LiftedIValueArgs>>::create(self, Ref<dyn::LiftedIValueArgs>{raw, nullptr, holder});
    });
    DY_DEF(lifted_args_class, "add", 1, 1, {
        TORCH_CHECK(is_slot(argv[0]), "LiftedIValueArgs#add takes a Slot of kind :ivalue");
        object<dyn::LiftedIValueArgs>(self).add(&slot_value<c10::IValue>(argv[0]));
        VALUE kept = rb_iv_get(self, "@values");
        if (NIL_P(kept)) rb_iv_set(self, "@values", kept = rb_ary_new());
        rb_ary_push(kept, argv[0]);
        return Qnil;
    });
    DY_DEF(lifted_args_class, "next_proxy", 1, 1, {
        TORCH_CHECK(is_slot(argv[0]), "LiftedIValueArgs#next_proxy takes a Slot of kind :ivalue");
        auto& proxy = object<dyn::LiftedIValueArgs>(self).next_proxy(&slot_value<c10::IValue>(argv[0]));
        return Conv<c10::IValue>::to(proxy);
    });
    DY_DEF(lifted_args_class, "set_proxy", 2, 2, {
        auto& a = object<dyn::LiftedIValueArgs>(self);
        a.args.at(In<size_t>(argv[0]).get()).proxy = In<c10::IValue>(argv[1]).get();
        return Qnil;
    });
    DY_DEF(lifted_args_class, "size", 0, 0, return ULL2NUM(object<dyn::LiftedIValueArgs>(self).args.size()););
    DY_DEF(lifted_args_class, "next", 0, 0, return ULL2NUM(object<dyn::LiftedIValueArgs>(self).next););
    DY_DEF(lifted_args_class, "args_origins", 0, 0, return Out{Qnil, 0, nullptr}(object<dyn::LiftedIValueArgs>(self).args_origins););

    // AutogradCompilerCall members.
    DY_DEF(compiler_class, "add_size_input", 1, 1, compiler_of(self).add_size_input(In<c10::SymInt>(argv[0]).get()); return Qnil;);
    DY_DEF(compiler_class, "emplace_hook", 1, 1, return ULL2NUM(compiler_of(self).emplace_hook(safe_py(argv[0]))););
    DY_DEF(compiler_class, "emplace_packed_input", 1, 1, return ULL2NUM(compiler_of(self).emplace_packed_input(safe_py(argv[0]))););
    DY_DEF(compiler_class, "emplace_cpp_tensor_pre_hook", 0, 1, {
        VALUE proc = argc ? argv[0] : rb_block_proc();
        return ULL2NUM(compiler_of(self).emplace_cpp_tensor_pre_hook(tensor_hook(proc)));
    });
    DY_DEF(compiler_class, "call_cpp_tensor_pre_hook", 2, 2, {
        auto& hooks = compiler_of(self).cpp_tensor_pre_hooks;
        auto i = In<size_t>(argv[0]).get();
        TORCH_CHECK(i < hooks.size(), "Invalid hook index");
        return tensor_or_nil(hooks[i](In<at::Tensor>(argv[1]).get()));
    });
    DY_DEF(compiler_class, "set_active_node_call_idx", 1, 1, compiler_of(self).set_active_node_call_idx(In<size_t>(argv[0]).get()); return Qnil;);
    DY_DEF(compiler_class, "active_node_call_idx", 0, 0, return Out{Qnil, 0, nullptr}(compiler_of(self).active_node_call_idx););
    DY_DEF(compiler_class, "tensor_args", 0, 0, return wrap_borrowed_as(tensor_args_class, compiler_of(self).tensor_args, self););
    DY_DEF(compiler_class, "lifted_ivalue_args", 0, 0, return wrap_borrowed_as(lifted_args_class, compiler_of(self).lifted_ivalue_args, self););
    DY_DEF(compiler_class, "node_calls", 0, 0, return wrap_borrowed_as(node_calls_class, compiler_of(self).node_calls, self););
    DY_DEF(compiler_class, "all_size_inputs", 0, 0, {
        VALUE out = rb_ary_new();
        for (auto& s : compiler_of(self).all_size_inputs) rb_ary_push(out, wrap_shared_as(size_input_class, std::make_shared<dyn::SizeInput>(s)));
        return out;
    });
    DY_DEF(compiler_class, "size_input_origins", 0, 0, return Out{Qnil, 0, nullptr}(compiler_of(self).size_input_origins););
    DY_DEF(compiler_class, "default_dyn_type", 0, 0, return dyn_type_value(compiler_of(self).default_dyn_type););
    DY_DEF(compiler_class, "hooks_size", 0, 0, return ULL2NUM(compiler_of(self).hooks.size()););
    DY_DEF(compiler_class, "packed_inputs_size", 0, 0, return ULL2NUM(compiler_of(self).packed_inputs.size()););

    // CompiledNodeArgs members. collect(value_or_slot, kind = nil, flag = nil): flag is is_output for
    // SavedVariable lists and nested for IValues. Autograd objects are collected without a kind.
    DY_DEF(compiled_args_class, "collect", 1, 3, {
        auto& args = compiled_args(self);
        VALUE target = argv[0];
        VALUE kind = argc > 1 ? argv[1] : Qnil;
        VALUE extra = argc > 2 ? argv[2] : Qnil;
        if (NIL_P(kind) && is_slot(target)) kind = slot_kind(target);
        if (NIL_P(kind)) {
            if (rb_obj_is_kind_of(target, saved_variable_class)) args.collect(saved_of(target), RTEST(extra));
            else if (rb_obj_is_kind_of(target, edge_class)) args.collect(edge_of(target));
            else if (rb_obj_is_kind_of(target, node_call_class)) args.collect(object<dyn::NodeCall>(target));
            else if (rb_obj_is_kind_of(target, tensor_arg_class)) args.collect(object<dyn::TensorArg>(target));
            else if (rb_obj_is_kind_of(target, node_class)) args.collect(node_ptr(target));
            else if (!with_object(target, [&](auto& value) {
                         if constexpr (!std::is_same_v<std::decay_t<decltype(value)>, ag::SavedVariable>) args.collect(value);
                     }))
                throw Mismatch{};
            return Qnil;
        }
        if (kind == ID2SYM(rb_intern("saved_variables")) || kind == ID2SYM(rb_intern("saved_variable_array"))) {
            if (!RB_TYPE_P(target, T_ARRAY)) throw Mismatch{};
            std::vector<ag::SavedVariable*> items;
            for (long i = 0; i < RARRAY_LEN(target); ++i) items.push_back(&saved_of(rb_ary_entry(target, i)));
            for (auto* sv : items) args.collect(*sv, RTEST(extra));  // collect(vector<SavedVariable>/ArrayRef, is_output)
            return Qnil;
        }
        if (kind == ID2SYM(rb_intern("array_ref")) || (RB_TYPE_P(kind, T_ARRAY) && rb_ary_entry(kind, 0) == ID2SYM(rb_intern("array_ref")))) {
            VALUE inner = RB_TYPE_P(kind, T_ARRAY) ? rb_ary_entry(kind, 1) : Qnil;
            with_kind(rb_assoc_new(ID2SYM(rb_intern("vector")), inner), true, [&](auto tag) {
                using V = typename decltype(tag)::type;
                if constexpr (Elem<V>::container && collectable<V>()) {
                    using E = typename Elem<V>::type;
                    if constexpr (std::is_same_v<V, std::vector<E>> && !std::is_same_v<E, bool>) {
                        auto items = is_slot(target) ? slot_value<V>(target) : Conv<V>::from(target);
                        args.collect(c10::ArrayRef<E>(items));
                    } else {
                        TORCH_CHECK(false, "array_ref does not take this kind");
                    }
                } else {
                    TORCH_CHECK(false, "array_ref does not take this kind");
                }
            });
            return Qnil;
        }
        with_kind(kind, true, [&](auto tag) {
            using T = typename decltype(tag)::type;
            if (is_slot(target)) {
                collect_value(args, slot_value<T>(target), extra);
            } else {
                T value = Conv<T>::from(target);
                collect_value(args, value, extra);
            }
        });
        return Qnil;
    });
    DY_DEF(compiled_args_class, "collect_size", 1, 2, {
        auto& args = compiled_args(self);
        ID k = argc > 1 ? SYM2ID(argv[1]) : rb_intern("size_t");
        if (k == rb_intern("uint8")) args.collect_size(In<uint8_t>(argv[0]).get());
        else if (k == rb_intern("uint16")) args.collect_size(In<uint16_t>(argv[0]).get());
        else if (k == rb_intern("uint32")) args.collect_size(In<uint32_t>(argv[0]).get());
        else args.collect_size(In<size_t>(argv[0]).get());
        return Qnil;
    });
    DY_DEF(compiled_args_class, "cond", 1, 1, return flag(compiled_args(self).cond(RTEST(argv[0]))););
    DY_DEF(compiled_args_class, "collect_hooks_from", 1, 1, compiled_args(self).collect_hooks_from(&node_of(argv[0])); return Qnil;);
    DY_DEF(compiled_args_class, "add_tensor_pre_hook", 2, 2, compiled_args(self).add_tensor_pre_hook(safe_py(argv[0]), NUM2INT(argv[1])); return Qnil;);
    DY_DEF(compiled_args_class, "add_pre_hook", 1, 1, compiled_args(self).add_pre_hook(safe_py(argv[0])); return Qnil;);
    DY_DEF(compiled_args_class, "add_post_hook", 1, 1, compiled_args(self).add_post_hook(safe_py(argv[0])); return Qnil;);
    DY_DEF(compiled_args_class, "add_post_acc_grad_hook", 1, 1, compiled_args(self).add_post_acc_grad_hook(safe_py(argv[0])); return Qnil;);
    DY_DEF(compiled_args_class, "add_cpp_single_tensor_pre_hook", 1, 2, {
        VALUE proc = argc > 1 ? argv[1] : rb_block_proc();
        compiled_args(self).add_cpp_single_tensor_pre_hook(tensor_hook(proc), In<size_t>(argv[0]).get());
        return Qnil;
    });
    // collect_pynode_objs(node, bwd, bwd_state = nil, opaque_objs = []).
    DY_DEF(compiled_args_class, "collect_pynode_objs", 2, 4, {
        auto obj = safe_py(argv[1]);
        std::optional<c10::SafePyObject> extra;
        if (argc > 2 && !NIL_P(argv[2])) extra.emplace(safe_py(argv[2]));
        std::vector<c10::SafePyObject> opaque;
        if (argc > 3 && !NIL_P(argv[3]))
            for (long i = 0; i < RARRAY_LEN(argv[3]); ++i) opaque.push_back(safe_py(rb_ary_entry(argv[3], i)));
        compiled_args(self).collect_pynode_objs(&node_of(argv[0]), std::move(obj), std::move(extra), std::move(opaque));
        return Qnil;
    });
    DY_DEF(compiled_args_class, "set_default_dyn_type", 1, 1, return dyn_type_value(compiled_args(self).set_default_dyn_type(dyn_type(argv[0]))););
    rb_define_method(compiled_args_class, "close", RUBY_METHOD_FUNC(Owned<CompiledHolder>::close), 0);  // ~CompiledNodeArgs

    // SwapSavedVariables members.
    DY_DEF(swap_saved_class, "before", 1, 1, return swap_call(self, argv[0], true););
    DY_DEF(swap_saved_class, "after", 1, 1, return swap_call(self, argv[0], false););
    DY_DEF(swap_saved_class, "debug_asserts", 0, 0, swap_saved(self).debug_asserts(); return Qnil;);
    DY_DEF(swap_saved_class, "get_curr_node_call", 0, 0,
           return wrap_borrowed_as(node_call_class, const_cast<dyn::NodeCall&>(swap_saved(self).get_curr_node_call()), self););
    DY_DEF(swap_saved_class, "get_py_compiler", 0, 0, return py_value(swap_saved(self).get_py_compiler()););
    DY_DEF(swap_saved_class, "retrieve_pynode_objs", 1, 1, {
        // [bwd_idx, bwd_state_idx or nil, opaque indices] since LibTorch 2.15.0.
        const auto& [bwd, state, opaque] = swap_saved(self).retrieve_pynode_objs(&node_of(argv[0]));
        VALUE indices = rb_ary_new();
        for (auto index : opaque) rb_ary_push(indices, ULL2NUM(index));
        return rb_ary_new_from_args(3, ULL2NUM(bwd), state ? ULL2NUM(*state) : Qnil, indices);
    });
    rb_define_method(swap_saved_class, "close", RUBY_METHOD_FUNC(Owned<SwapHolder>::close), 0);

    // TraceState(vector<optional<SymInt>>, size_t num_outputs).
    trace_state_class = define_class<dyn::TraceState>(m, "TraceState");
    DY_SDEF(trace_state_class, "new", 2, 2, {
        auto sizes = Conv<std::vector<std::optional<c10::SymInt>>>::from(argv[0]);
        return wrap_shared_as(self, std::make_shared<dyn::TraceState>(std::move(sizes), In<size_t>(argv[1]).get()));
    });
    DY_DEF(trace_state_class, "debug_asserts", 0, 0, object<dyn::TraceState>(self).debug_asserts(); return Qnil;);
    DY_DEF(trace_state_class, "next_sym_size", 0, 0, return Conv<std::optional<c10::SymInt>>::to(object<dyn::TraceState>(self).next_sym_size()););
    DY_DEF(trace_state_class, "sym_sizes_index", 0, 0, return ULL2NUM(object<dyn::TraceState>(self).sym_sizes_index););
    DY_DEF(trace_state_class, "outputs", 0, 0, return vars_value(object<dyn::TraceState>(self).outputs););

    // Slot(value, kind).
    slot_class = subclass(m, "Slot", rb_cObject);
    DY_SDEF(slot_class, "new", 2, 2, return slot_new(self, argv[0], argv[1]););
    DY_DEF(slot_class, "value", 0, 0, return slot_read(self););
    DY_DEF(slot_class, "kind", 0, 0, return slot_kind(self););

    // IValuePacker<T>::pack/unpack/packed_type with T named by kind.
    VALUE packer = rb_define_module_under(m, "IValuePacker");
    DY_SDEF(packer, "pack", 2, 2, {
        VALUE out = Qnil;
        with_kind(argv[1], false, [&](auto tag) { out = pack_value<typename decltype(tag)::type>(argv[0]); });
        return out;
    });
    DY_SDEF(packer, "unpack", 2, 2, {
        VALUE out = Qnil;
        with_kind(argv[1], false, [&](auto tag) {
            using T = typename decltype(tag)::type;
            out = unpack_value<T>(ivalue_for<T>(argv[0]));
        });
        return out;
    });
    DY_SDEF(packer, "packed_type", 1, 1, {
        VALUE out = Qnil;
        with_kind(argv[0], false, [&](auto tag) { out = value_types::wrap_type(packed_type_of<typename decltype(tag)::type>()); });
        return out;
    });

    // PackedArgs(vector<IValue> = {}).
    packed_args_class = define_class<dyn::PackedArgs>(m, "PackedArgs");
    DY_SDEF(packed_args_class, "new", 0, 1, {
        if (!argc) return wrap_shared_as(self, std::make_shared<dyn::PackedArgs>());
        return wrap_shared_as(self, std::make_shared<dyn::PackedArgs>(Conv<std::vector<c10::IValue>>::from(argv[0])));
    });
    DY_DEF(packed_args_class, "vec", 0, 0, return Conv<std::vector<c10::IValue>>::to(object<dyn::PackedArgs>(self).vec()););
    DY_DEF(packed_args_class, "pack", 2, 2, {
        auto& p = object<dyn::PackedArgs>(self);
        with_kind(argv[1], false, [&](auto tag) {
            using T = typename decltype(tag)::type;
            if constexpr (packable<T>()) p.pack(is_slot(argv[0]) ? slot_value<T>(argv[0]) : Conv<T>::from(argv[0]));
            else TORCH_CHECK(false, "PackedArgs#pack does not take this kind");
        });
        return Qnil;
    });
    DY_DEF(packed_args_class, "unpack", 1, 1, {
        auto& p = object<dyn::PackedArgs>(self);
        VALUE out = Qnil;
        with_kind(argv[0], false, [&](auto tag) {
            using T = typename decltype(tag)::type;
            if constexpr (packable<T>()) out = Conv<T>::to(p.template unpack<T>());
            else TORCH_CHECK(false, "PackedArgs#unpack does not take this kind");
        });
        return out;
    });
    DY_DEF(packed_args_class, "pack_saved_data", 1, 1,
           object<dyn::PackedArgs>(self).pack_saved_data(Conv<ska::flat_hash_map<std::string, c10::IValue>>::from(argv[0])); return Qnil;);
    DY_DEF(packed_args_class, "unpack_saved_data", 0, 0,
           return Conv<ska::flat_hash_map<std::string, c10::IValue>>::to(object<dyn::PackedArgs>(self).unpack_saved_data()););

    // Free functions.
    DY_SDEF(m, "get_input_metadata", 1, 1, {
        if (!RB_TYPE_P(argv[0], T_ARRAY)) throw Mismatch{};
        ag::edge_list edges;
        for (long i = 0; i < RARRAY_LEN(argv[0]); ++i) edges.push_back(edge_of(rb_ary_entry(argv[0], i)));
        return Conv<std::vector<std::optional<ag::InputMetadata>>>::to(dyn::get_input_metadata(edges));
    });
    DY_SDEF(m, "opt_type_meta_to_scalar_type", 1, 1,
            return Conv<std::optional<c10::ScalarType>>::to(dyn::optTypeMetaToScalarType(Conv<std::optional<caffe2::TypeMeta>>::from(argv[0]))););
    DY_SDEF(m, "pack_tensor_options", 1, 1, {
        auto t = dyn::pack_TensorOptions(In<at::TensorOptions>(argv[0]).get());
        Out out{Qnil, 0, nullptr};
        VALUE items[6] = {out(std::get<0>(t)), out(std::get<1>(t)), out(std::get<2>(t)), out(std::get<3>(t)), out(std::get<4>(t)),
                          out(std::get<5>(t))};
        return rb_ary_new_from_values(6, items);
    });
    DY_SDEF(m, "unpack_tensor_options", 1, 1, {
        if (!RB_TYPE_P(argv[0], T_ARRAY) || RARRAY_LEN(argv[0]) != 6) throw Mismatch{};
        auto at = [&](long i) { return rb_ary_entry(argv[0], i); };
        dyn::packed_tensoroptions_t t{Conv<std::optional<bool>>::from(at(0)), Conv<std::optional<c10::MemoryFormat>>::from(at(1)),
                                      Conv<std::optional<c10::Device>>::from(at(2)), Conv<std::optional<c10::ScalarType>>::from(at(3)),
                                      Conv<std::optional<c10::Layout>>::from(at(4)), Conv<std::optional<bool>>::from(at(5))};
        return Out{Qnil, 0, nullptr}(dyn::unpack_TensorOptions(t));
    });

    // PyCompilerInterface: subclass in Ruby and override the call_* methods.
    py_interface_class = rb_define_class_under(m, "PyCompilerInterface", rb_cObject);
    rb_define_alloc_func(py_interface_class, interface_alloc);
    DY_DEF(py_interface_class, "initialize", 0, 0, return self;);
    DY_DEF(py_interface_class, "bind_function", 4, 6, {
        auto& i = interface_of(self);
        FunctionalApply fn;
        if (rb_typeddata_is_kind_of(argv[2], &Owned<FunctionalApply>::type)) fn = Owned<FunctionalApply>::get(argv[2]);
        else {
            auto held = std::make_shared<gvl::Held>(argv[2]);
            fn = [held](const ag::variable_list& inputs, const std::vector<c10::IValue>& packed) {
                return gvl::callback([&] { return vars(call_proc(held->get(), {vars_value(inputs), Conv<std::vector<c10::IValue>>::to(packed)})); });
            };
        }
        std::vector<at::TypePtr> schema;
        if (!RB_TYPE_P(argv[3], T_ARRAY)) throw Mismatch{};
        for (long k = 0; k < RARRAY_LEN(argv[3]); ++k) schema.push_back(Owned<c10::TypePtr>::get(rb_ary_entry(argv[3], k)));
        return ruby_string(i.bind_function(py_compiler_arg(argv[0]), string_arg(argv[1]), fn, schema, argc > 4 && RTEST(argv[4]),
                                           argc > 5 ? RTEST(argv[5]) : true));
    });
    DY_DEF(py_interface_class, "call_function", 6, 6, {
        auto inputs = vars(argv[3]);
        auto packed = Conv<std::vector<c10::IValue>>::from(argv[4]);
        auto method = string_arg(argv[1]);
        return vars_value(interface_of(self).call_function(py_compiler_arg(argv[0]), method.c_str(), string_arg(argv[2]), inputs, packed,
                                                           In<c10::IValue>(argv[5]).get()));
    });
    DY_DEF(py_interface_class, "call_copy_slices_prologue", 4, 4,
           return vars_value(interface_of(self).call_copy_slices_prologue(py_compiler_arg(argv[0]), vars(argv[1]),
                                                                          object<at::TensorGeometry>(argv[2]), object<at::TensorGeometry>(argv[3]))););
    DY_DEF(py_interface_class, "call_copy_slices_epilogue", 5, 5,
           return vars_value(interface_of(self).call_copy_slices_epilogue(py_compiler_arg(argv[0]), bools(argv[1]), In<at::Tensor>(argv[2]).get(),
                                                                          vars(argv[3]), In<at::Tensor>(argv[4]).get())););
    DY_DEF(py_interface_class, "call_unpack", 3, 3,
           return tensor_or_nil(interface_of(self).call_unpack(py_compiler_arg(argv[0]), optional_index(argc, argv, 1), In<size_t>(argv[2]).get())););
    // call_accumulate_grad(py_compiler, variable, variable_grad, grad, has_post_hooks) -> Tensor (LibTorch 2.15.0).
    DY_DEF(py_interface_class, "call_accumulate_grad", 5, 5, {
        return tensor_or_nil(interface_of(self).call_accumulate_grad(py_compiler_arg(argv[0]), In<at::Tensor>(argv[1]).get(),
                                                                     In<at::Tensor>(argv[2]).get(), In<at::Tensor>(argv[3]).get(),
                                                                     RTEST(argv[4])));
    });
    rb_define_method(py_interface_class, "close", RUBY_METHOD_FUNC(Owned<InterfaceP>::close), 0);  // ~PyCompilerInterface

    functional_apply_class = subclass(m, "FunctionalApply", rb_cObject);
    DY_DEF(functional_apply_class, "call", 2, 2, {
        auto& fn = Owned<FunctionalApply>::get(self);
        return vars_value(fn(vars(argv[0]), Conv<std::vector<c10::IValue>>::from(argv[1])));
    });

    // getPyCompilerInterface: the installed Ruby interface (or nil).
    DY_SDEF(m, "get_py_compiler_interface", 0, 0, {
        auto& p = dyn::getPyCompilerInterface();
        if (!p) return Qnil;
        if (auto* ruby = dynamic_cast<RubyCompiler*>(p.get())) return ruby->self;
        return Owned<const dyn::PyCompilerInterface*>::create(py_interface_class, p.get());
    });
    // PyCompilerGuard(unique_ptr<PyCompilerInterface>&&): installs the interface until close.
    py_guard_class = subclass(m, "PyCompilerGuard", rb_cObject);
    DY_SDEF(py_guard_class, "new", 1, 1, {
        auto& p = Owned<InterfaceP>::get(argv[0]);
        TORCH_CHECK(p, "PyCompilerInterface was already moved");
        DyGuardBox box;
        box.guard = std::make_unique<dyn::PyCompilerGuard>(std::move(p));
        VALUE guard = Owned<DyGuardBox>::create(self, std::move(box));
        rb_iv_set(guard, "@interface", argv[0]);
        return guard;
    });
    rb_define_method(py_guard_class, "close", RUBY_METHOD_FUNC(Owned<DyGuardBox>::close), 0);
}

#undef DY_DEF
#undef DY_SDEF
}  // namespace simple
}  // namespace rbtorch
