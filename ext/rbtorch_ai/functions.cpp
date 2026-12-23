#include <c10/util/strides.h>
#include <c10/core/Event.h>
#include <c10/core/GradMode.h>
#include <ATen/ScalarOps.h>
#include <ATen/core/function_schema.h>
#include <c10/core/WrapDimMinimal.h>
#include <c10/util/ApproximateClock.h>
#include <c10/util/TypeSafeSignMath.h>
#include <c10/util/accumulate.h>
#include "api.hpp"
#include "accounting.hpp"

namespace rbtorch {
c10::Stream stream_value(VALUE);
extern VALUE options_class;
namespace value_types { VALUE wrap_type(const c10::TypePtr&); }
namespace numbers { void check_range(ID, int64_t, int64_t); }
namespace functions {
using namespace c10;
using Keys = Owned<DispatchKeySet>;
using Options = Owned<TensorOptions>;
using Int = Owned<SymInt>;
using Bool = Owned<SymBool>;
VALUE keys_class, int_class, bool_class;
VALUE flag(bool v) { return v ? Qtrue : Qfalse; }
#define IS(x) (op == rb_intern(#x))

VALUE sym(std::string_view text) {
    auto make = [&] { return ID2SYM(rb_intern2(text.data(), static_cast<long>(text.size()))); };
    return protect(make);
}
// nil stands for ScalarType::Undefined (results of promoteTypes and toQIntType for bits types).
ScalarType dtype_arg(VALUE arg) {
    if (NIL_P(arg)) return ScalarType::Undefined;
    if (SYMBOL_P(arg) || RB_TYPE_P(arg, T_STRING)) {
        auto name = string_arg(arg);
        auto& types = getStringToDtypeMap();
        auto it = types.find(name);
        if (it != types.end()) return it->second;
    }
    return argument(arg, ScalarTypeType::get()).toScalarType();
}
VALUE dtype_name(ScalarType t) { return t == ScalarType::Undefined ? Qnil : sym(getDtypeNames(t).first); }
Layout layout_arg(VALUE arg) { return argument(arg, LayoutType::get()).toLayout(); }
VALUE layout_name(Layout layout) {
    switch (layout) {
        case kStrided: return sym("strided");
        case kSparse: return sym("sparse");
        case kSparseCsr: return sym("sparse_csr");
        case kSparseCsc: return sym("sparse_csc");
        case kSparseBsr: return sym("sparse_bsr");
        case kSparseBsc: return sym("sparse_bsc");
        case kMkldnn: return sym("mkldnn");
        case kJagged: return sym("jagged");
        default: throw Mismatch{};
    }
}
VALUE dtype_query(int argc, VALUE* argv, VALUE) {
    auto op = rb_frame_this_func();
    int n = IS(promote_types) || IS(can_cast) || IS(is_underlying) ? 2 : 1;
    rb_check_arity(argc, n, IS(is_integral_type) ? 2 : n);
    return checked([&]() -> VALUE {
        if (IS(opt_type_meta_to_scalar_type) && NIL_P(argv[0])) return Qnil;
        auto t = dtype_arg(argv[0]);
        if (IS(promote_types)) return dtype_name(promoteTypes(t, dtype_arg(argv[1])));
        if (IS(can_cast)) return flag(canCast(t, dtype_arg(argv[1])));
        if (IS(is_underlying)) return flag(isUnderlying(t, dtype_arg(argv[1])));
        if (IS(is_integral_type)) return flag(isIntegralType(t, argc == 2 && boolean(argv[1])));
        if (IS(element_size)) return SIZET2NUM(elementSize(t));
        if (IS(get_dtype_names)) {
            auto names = getDtypeNames(t);
            auto pair = [&] { return rb_ary_new_from_args(2, ruby_string(names.first), ruby_string(names.second)); };
            return protect(pair);
        }
#define PRED(name, fn) if (IS(name)) return flag(fn(t))
        PRED(is_barebones_unsigned_type, isBarebonesUnsignedType);
        PRED(is_bits_type, isBitsType); PRED(is_complex_type, isComplexType);
        PRED(is_float8_type, isFloat8Type); PRED(is_floating_type, isFloatingType);
        PRED(is_q_int_type, isQIntType); PRED(is_reduced_floating_type, isReducedFloatingType);
        PRED(is_signed_type, isSignedType);
#undef PRED
        if (IS(to_complex_type)) return dtype_name(toComplexType(t));
        if (IS(to_real_value_type)) return dtype_name(toRealValueType(t));
        if (IS(to_q_int_type)) return dtype_name(toQIntType(t));
        if (IS(to_underlying)) return dtype_name(toUnderlying(t));
        if (IS(opt_type_meta_to_scalar_type)) return dtype_name(*optTypeMetaToScalarType(scalarTypeToTypeMeta(t)));
        return dtype_name(typeMetaToScalarType(scalarTypeToTypeMeta(t)));
    });
}

VALUE defaults(VALUE) {
    return checked([&]() -> VALUE {
        ID op = rb_frame_this_func();
        if (IS(get_default_complex_dtype)) return dtype_name(typeMetaToScalarType(get_default_complex_dtype()));
        if (IS(get_default_dtype)) return dtype_name(typeMetaToScalarType(get_default_dtype()));
        if (IS(get_default_dtype_as_scalartype)) return dtype_name(get_default_dtype_as_scalartype());
        if (IS(get_contiguous_memory_format)) return sym(get_contiguous_memory_format() == MemoryFormat::Contiguous ?
                                                       "contiguous" : "preserve");
        if (IS(get_privateuse1_backend)) return ruby_string(get_privateuse1_backend());
        if (IS(is_privateuse1_backend_registered)) return flag(is_privateuse1_backend_registered());
        if (IS(get_approximate_time)) return ULL2NUM(getApproximateTime());
        if (IS(get_time_since_epoch)) return LL2NUM(getTimeSinceEpoch());
        return UINT2NUM(numPerBackendFunctionalityKeys());
    });
}
VALUE options(VALUE, VALUE v) {
    return checked([&]() -> VALUE {
        ID op = rb_frame_this_func();
        auto wrap = [](TensorOptions o) { return Options::create(options_class, o); };
        if (IS(dtype)) return wrap(c10::dtype(dtype_arg(v)));
        if (IS(device)) return wrap(c10::device(as_device(v)));
        if (IS(device_index)) {
            auto i = integer(v);
            TORCH_CHECK(i >= -1 && i <= INT8_MAX, "Invalid device index");
            return wrap(c10::device_index(static_cast<DeviceIndex>(i)));
        }
        if (IS(layout)) return wrap(c10::layout(layout_arg(v)));
        if (IS(memory_format)) return wrap(c10::memory_format(argument(v, MemoryFormatType::get()).toMemoryFormat()));
        if (IS(requires_grad)) return wrap(c10::requires_grad(boolean(v)));
        if (IS(device_or_default)) return wrap_device(device_or_default(NIL_P(v) ? std::nullopt : std::optional<Device>(as_device(v))));
        if (IS(dtype_or_default)) return dtype_name(dtype_or_default(NIL_P(v) ? std::nullopt : std::optional<ScalarType>(dtype_arg(v))));
        if (IS(layout_or_default)) return layout_name(layout_or_default(NIL_P(v) ? std::nullopt : std::optional<Layout>(layout_arg(v))));
        return flag(pinned_memory_or_default(NIL_P(v) ? std::nullopt : std::optional<bool>(boolean(v))));
    });
}

int int_arg(VALUE v) {
    auto n = integer(v);
    TORCH_CHECK(n >= INT_MIN && n <= INT_MAX, "Expected int32");
    return static_cast<int>(n);
}
std::vector<int64_t> values(VALUE obj, bool sizes = false) {
    if (rb_obj_is_kind_of(obj, array_class)) obj = rb_iv_get(obj, "@values");
    if (!RB_TYPE_P(obj, T_ARRAY)) throw Mismatch{};
    std::vector<int64_t> data;
    int64_t capacity = 1;
    for (long i = 0; i < RARRAY_LEN(obj); ++i) {
        auto n = integer(rb_ary_entry(obj, i));
        if (sizes) {
            TORCH_CHECK(n >= 0, "Negative dimension");
            numbers::check_range(rb_intern("*"), capacity, std::max<int64_t>(1, n));
            capacity *= std::max<int64_t>(1, n);
        }
        data.push_back(n);
    }
    return data;
}
template<class Range> VALUE indices(const Range& range) {
    auto pack = [&]() -> VALUE {
        VALUE result = rb_ary_new();
        for (auto v : range) rb_ary_push(result, LL2NUM(v));
        return result;
    };
    return protect(pack);
}
VALUE dimensions(int argc, VALUE* argv, VALUE) {
    auto op = rb_frame_this_func();
    bool between = IS(size_between_dim_) || IS(numelements_between_dim);
    bool part = between || IS(size_from_dim_) || IS(size_to_dim_) || IS(numelements_from_dim) || IS(numelements_to_dim);
    bool check = IS(is_contiguous_strides) || IS(is_channels_last_strides_2d) || IS(is_channels_last_strides_3d);
    int count = between ? 3 : part || check || IS(canonical_axis_index_) ? 2 : 1;
    rb_check_arity(argc, count, count);
    return checked([&]() -> VALUE {
        if (IS(canonical_axis_index_)) {
            auto ndims = int_arg(argv[1]);
            TORCH_CHECK(ndims > 0, "Expected a positive rank");
            return INT2NUM(canonical_axis_index_(int_arg(argv[0]), ndims));
        }
        if (IS(sum_integers) || IS(multiply_integers)) {
            auto data = values(argv[0]);
            bool sum = IS(sum_integers);
            int64_t total = sum ? 0 : 1;
            for (auto n : data) {
                numbers::check_range(rb_intern(sum ? "+" : "*"), total, n);
                total = sum ? total + n : total * n;
            }
            return LL2NUM(sum ? sum_integers(data) : multiply_integers(data));
        }
        auto dims = values(argv[part ? argc - 1 : 0], true);
        IntArrayRef sizes(dims);
        if (part) {
            int a = int_arg(argv[0]), b = between ? int_arg(argv[1]) : 0;
            TORCH_CHECK(a >= 0 && b >= 0 && static_cast<size_t>(std::max(a, b)) <= dims.size(), "Invalid dimension");
            if (IS(size_between_dim_)) return LL2NUM(size_between_dim_(a, b, sizes));
            if (IS(size_from_dim_)) return LL2NUM(size_from_dim_(a, sizes));
            if (IS(size_to_dim_)) return LL2NUM(size_to_dim_(a, sizes));
            if (between) return LL2NUM(numelements_between_dim(a, b, dims));
            if (IS(numelements_from_dim)) return LL2NUM(numelements_from_dim(a, dims));
            return LL2NUM(numelements_to_dim(a, dims));
        }
        if (check) {
            auto strides = values(argv[1]);
            TORCH_CHECK(strides.size() == dims.size(), "Stride rank mismatch");
            for (size_t i = 0; i < dims.size(); ++i)
                numbers::check_range(rb_intern("*"), dims[i], strides[i]);
            if (IS(is_contiguous_strides)) return flag(is_contiguous_strides(sizes, strides));
            if (IS(is_channels_last_strides_2d)) return flag(is_channels_last_strides_2d(sizes, strides));
            return flag(is_channels_last_strides_3d(sizes, strides));
        }
        if (IS(contiguous_strides)) return indices(contiguous_strides(sizes));
        bool two = IS(get_channels_last_strides_2d);
        TORCH_CHECK(sizes.size() == (two ? 3 : 4) || sizes.size() == (two ? 4 : 5), "Invalid rank");
        return indices(two ? get_channels_last_strides_2d(sizes) : get_channels_last_strides_3d(sizes));
    });
}
VALUE compare_sym(VALUE, VALUE first, VALUE second) {
    return checked([&]() -> VALUE {
        ID op = rb_frame_this_func();
        auto compare = [&](const auto& a, const auto& b) {
            if (IS(sym_eq)) return sym_eq(a, b);
            if (IS(sym_ne)) return sym_ne(a, b);
            if (IS(sym_lt)) return sym_lt(a, b);
            if (IS(sym_le)) return sym_le(a, b);
            if (IS(sym_gt)) return sym_gt(a, b);
            return sym_ge(a, b);
        };
        if (RB_INTEGER_TYPE_P(first) && RB_INTEGER_TYPE_P(second)) return flag(compare(integer(first), integer(second)));
        return Bool::create(bool_class, compare(Int::get(first), Int::get(second)));
    });
}
VALUE guard(VALUE, VALUE obj, VALUE file, VALUE line) {
    return checked([&] {
        auto path = string_arg(file);
        TORCH_CHECK(path.find('\0') == std::string::npos, "Invalid source path");
        auto n = integer(line);
        ID op = rb_frame_this_func();
        auto call = [&](const auto& b) {
            if (IS(guard_or_false)) return guard_or_false(b, path.c_str(), n);
            if (IS(guard_or_true)) return guard_or_true(b, path.c_str(), n);
            if (IS(guard_size_oblivious)) return guard_size_oblivious(b, path.c_str(), n);
            return statically_known_true(b, path.c_str(), n);
        };
        if (rb_typeddata_is_kind_of(obj, &Bool::type)) return flag(call(Bool::get(obj)));
        return flag(call(boolean(obj)));
    });
}
VALUE wrap_dim(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 2, 3);
    return checked([&]() -> VALUE {
        bool scalar = argc == 2 || boolean(argv[2]);
        if (rb_typeddata_is_kind_of(argv[0], &Int::type))
            return Int::create(int_class, maybe_wrap_dim(Int::get(argv[0]), Int::get(argv[1]), scalar));
        auto rank = integer(argv[1]);
        TORCH_CHECK(rank >= 0, "Negative rank");
        return LL2NUM(maybe_wrap_dim(integer(argv[0]), rank, scalar));
    });
}
VALUE strings(VALUE, VALUE input, VALUE other) {
    return checked([&]() -> VALUE {
        auto s = string_arg(input);
        ID op = rb_frame_this_func();
        auto part = string_arg(other);
        if (IS(starts_with)) return flag(c10::starts_with(s, part));
        if (IS(ends_with)) return flag(c10::ends_with(s, part));
        TORCH_CHECK(part.size() == 1, "Expected a one-byte delimiter");
        auto tokens = c10::split(s, part.front());
        auto pack = [&] {
            auto result = rb_ary_new();
            for (auto item : tokens) rb_ary_push(result, rb_utf8_str_new(item.data(), item.size()));
            return result;
        };
        return protect(pack);
    });
}
VALUE parse_number(VALUE, VALUE value, VALUE type) {
    return checked([&]() -> VALUE {
        auto s = string_arg(value);
        auto kind = string_arg(type);
        TORCH_CHECK(s.find('\0') == std::string::npos, "Embedded NUL");
        if (kind == "int64") {
            auto n = tryToNumber<int64_t>(s);
            return n ? LL2NUM(*n) : Qnil;
        }
        if (kind != "float64") throw Mismatch{};
        auto n = tryToNumber<double>(s);
        return n ? DBL2NUM(*n) : Qnil;
    });
}
VALUE jit_type(VALUE, VALUE value) {
    return checked([&]() -> VALUE {
        auto& t = Owned<TypePtr>::get(value);
        ID op = rb_frame_this_func();
        if (IS(unshaped_type)) return value_types::wrap_type(unshapedType(t));
        if (IS(contains_any_type)) return flag(containsAnyType(t));
        if (IS(element_type_can_be_inferred_from_members)) return flag(elementTypeCanBeInferredFromMembers(t));
        if (IS(type_kind_to_string)) return ruby_string(typeKindToString(t->kind()));
        if (IS(scalar_type_from_jit_type)) return dtype_name(scalarTypeFromJitType(*t));
        auto dtype = tryScalarTypeFromJitType(*t);
        return dtype ? dtype_name(*dtype) : Qnil;
    });
}
VALUE unify(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 2, 4);
    return checked([&]() -> VALUE {
        auto merged = unifyTypes(Owned<TypePtr>::get(argv[0]), Owned<TypePtr>::get(argv[1]),
                                 argc >= 3 && boolean(argv[2]),
                                 argc == 4 && !NIL_P(argv[3]) ? Owned<TypePtr>::get(argv[3]) : TypePtr{});
        return merged ? value_types::wrap_type(*merged) : Qnil;
    });
}
// A DeviceType by its lower-case name (also types without a device string, such as metal) or a device.
DeviceType device_type_arg(VALUE v) {
    if (SYMBOL_P(v) || RB_TYPE_P(v, T_STRING)) {
        auto name = string_arg(v);
        for (int i = 0; i < COMPILE_TIME_MAX_DEVICE_TYPES; ++i)
            if (name == DeviceTypeName(static_cast<DeviceType>(i), true)) return static_cast<DeviceType>(i);
    }
    return as_device(v).type();
}
VALUE simple(int argc, VALUE* argv, VALUE) {
    ID op = rb_frame_this_func();
    bool optional = IS(get_time) || IS(device_type_name) || IS(scalar_to_tensor);
    rb_check_arity(argc, IS(get_time) ? 0 : 1, optional && !IS(get_time) ? 2 : 1);
    return checked([&]() -> VALUE {
        if (IS(get_time)) return LL2NUM(getTime(argc && boolean(argv[0])));
        VALUE v = argv[0];
        if (IS(scalar_to_tensor)) {
            auto n = argument(v, NumberType::get()).toScalar();
            return wrap_tensor(c10::scalar_to_tensor(n, argc == 2 ? as_device(argv[1]) : Device(kCPU)));
        }
        if (IS(device_type_name)) return ruby_string(DeviceTypeName(device_type_arg(v), argc == 2 && boolean(argv[1])));
        if (IS(is_valid_device_type)) {
            if (!RB_INTEGER_TYPE_P(v)) return flag(isValidDeviceType(device_type_arg(v)));
            auto n = integer(v);
            return flag(n >= 0 && n < COMPILE_TIME_MAX_DEVICE_TYPES && isValidDeviceType(static_cast<DeviceType>(n)));
        }
        if (IS(is_print)) {
            auto s = string_arg(v);
            TORCH_CHECK(s.size() == 1, "Expected one byte");
            return flag(isPrint(s[0]));
        }
        if (IS(is_negative)) return flag(is_negative(integer(v)));
        return INT2NUM(signum(integer(v)));
    });
}
VALUE key_query(VALUE, VALUE value) {
    return checked([&]() -> VALUE {
        ID op = rb_frame_this_func();
        if (IS(highest_priority_backend_type_id)) return sym(toString(highestPriorityBackendTypeId(Keys::get(value))));
        if (IS(legacy_extract_dispatch_key)) return sym(toString(legacyExtractDispatchKey(Keys::get(value))));
        auto k = parseDispatchKey(string_arg(value));
        if (IS(parse_dispatch_key)) return sym(toString(k));
        if (IS(is_alias_dispatch_key)) return flag(isAliasDispatchKey(k));
        if (IS(is_backend_dispatch_key)) return flag(isBackendDispatchKey(k));
        if (IS(is_per_backend_functionality_key)) return flag(isPerBackendFunctionalityKey(k));
        if (IS(get_runtime_dispatch_key_set)) return Keys::create(keys_class, getRuntimeDispatchKeySet(k));
        if (IS(get_backend_key_set_from_autograd)) return Keys::create(keys_class, getBackendKeySetFromAutograd(k));
        if (IS(get_dispatch_table_index_for_dispatch_key)) return INT2NUM(getDispatchTableIndexForDispatchKey(k));
        if (IS(to_functionality_key)) return sym(toString(toFunctionalityKey(k)));
        if (IS(to_backend_component)) return sym(toString(toBackendComponent(k)));
        if (IS(dispatch_key_to_layout)) return layout_name(dispatchKeyToLayout(k));
        if (IS(dispatch_key_to_tensor_options)) return Options::create(options_class, dispatchKeyToTensorOptions(k));
        if (IS(dispatch_key_to_device_type)) return sym(DeviceTypeName(dispatchKeyToDeviceType(k), true));
        return sym(toString(dispatchKeyToBackend(k)));
    });
}
VALUE key_pair(VALUE, VALUE a, VALUE b) {
    return checked([&] {
        // Same preconditions as LibTorch: getRuntimeDispatchKeySet rejects Undefined with c10::Error.
        auto x = parseDispatchKey(string_arg(a)), y = parseDispatchKey(string_arg(b));
        ID op = rb_frame_this_func();
        if (IS(is_included_in_alias)) return flag(isIncludedInAlias(x, y));
        return flag(runtimeDispatchKeySetHas(x, y));
    });
}
VALUE compute(VALUE, VALUE dtype, VALUE layout, VALUE device) {
    return checked([&] {
        auto key = computeDispatchKey(NIL_P(dtype) ? std::nullopt : std::optional<ScalarType>(dtype_arg(dtype)),
                                      NIL_P(layout) ? std::nullopt : std::optional<Layout>(layout_arg(layout)),
                                      NIL_P(device) ? std::nullopt : std::optional<Device>(as_device(device)));
        return sym(toString(key));
    });
}
using EventValue = Owned<c10::Event>;
VALUE event_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 1, 2);
    return checked([&] {
        auto mode = argc == 2 ? string_arg(argv[1]) : "pytorch_default";
        if (mode != "pytorch_default" && mode != "backend_default") throw Mismatch{};
        auto setting = mode == "backend_default" ? EventFlag::BACKEND_DEFAULT : EventFlag::PYTORCH_DEFAULT;
        return EventValue::create(klass, as_device(argv[0]).type(), setting);
    });
}
VALUE event_read(VALUE self) {
    return checked([&]() -> VALUE {
        auto& e = EventValue::get(self);
        ID op = rb_frame_this_func();
        if (IS(device)) return wrap_device(e.device());
        if (IS(device_index)) return INT2NUM(e.device_index());
        if (IS(device_type)) return sym(DeviceTypeName(e.device_type(), true));
        if (IS(flag)) return sym(e.flag() == EventFlag::PYTORCH_DEFAULT ? "pytorch_default" : "backend_default");
        if (IS(was_marked_for_recording)) return flag(e.was_marked_for_recording());
        if (IS(query)) return flag(e.query());
        if (IS(event_id)) return ULL2NUM(reinterpret_cast<uintptr_t>(e.eventId()));
        e.synchronize();
        return Qnil;
    });
}
VALUE event_op(VALUE self, VALUE arg) {
    ID op = rb_frame_this_func();
    if (IS(record) || IS(record_once)) rb_check_frozen(self);
    return checked([&]() -> VALUE {
        auto& e = EventValue::get(self);
        if (IS(elapsed_time)) return DBL2NUM(e.elapsedTime(EventValue::get(arg)));
        auto stream = stream_value(arg);
        TORCH_CHECK(e.device_type() == stream.device_type(), "Mismatched event and stream devices");
        if (IS(block)) e.block(stream);
        else if (IS(record)) e.record(stream);
        else e.recordOnce(stream);
        return Qnil;
    });
}
VALUE grad_read(VALUE) { return flag(GradMode::is_enabled()); }
VALUE grad_write(VALUE, VALUE v) {
    return checked([&] { GradMode::set_enabled(boolean(v)); return Qnil; });
}
using Version = Owned<c10::VariableVersion>;
uint32_t version_number(VALUE value) {
    auto n = integer(value);
    TORCH_CHECK(n >= 0 && n <= UINT32_MAX, "Expected a uint32 version");
    return static_cast<uint32_t>(n);
}
VALUE version_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 0, 1);
    return checked([&] {
        return argc ? Version::create(klass, version_number(argv[0])) : Version::create(klass);
    });
}
VALUE version_read(VALUE self) {
    auto op = rb_frame_this_func();
    if (IS(bump)) rb_check_frozen(self);
    return checked([&]() -> VALUE {
        auto& v = Version::get(self);
        if (IS(enabled)) return flag(v.enabled());
        if (IS(unique)) return flag(v.unique());
        if (IS(current_version)) return UINT2NUM(v.current_version());
        v.bump();
        return Qnil;
    });
}
VALUE version_set(VALUE self, VALUE arg) {
    rb_check_frozen(self);
    return checked([&] { Version::get(self).set_version(version_number(arg)); return Qnil; });
}
#undef IS
void register_all(VALUE core) {
    accounting::register_all(core);
    auto version = rb_define_class_under(core, "VariableVersion", rb_cObject);
    rb_undef_alloc_func(version);
    rb_define_singleton_method(version, "new", RUBY_METHOD_FUNC(version_new), -1);
    rb_define_method(version, "set_version", RUBY_METHOD_FUNC(version_set), 1);
    for (auto name : {"enabled", "unique", "current_version", "bump"})
        rb_define_method(version, name, RUBY_METHOD_FUNC(version_read), 0);
    auto event = rb_define_class_under(core, "Event", rb_cObject);
    rb_undef_alloc_func(event);
    rb_define_singleton_method(event, "new", RUBY_METHOD_FUNC(event_new), -1);
    for (auto name : {"device", "device_index", "device_type", "flag", "was_marked_for_recording", "query", "event_id", "synchronize"})
        rb_define_method(event, name, RUBY_METHOD_FUNC(event_read), 0);
    for (auto name : {"block", "record", "record_once", "elapsed_time"})
        rb_define_method(event, name, RUBY_METHOD_FUNC(event_op), 1);
    auto mode = rb_define_module_under(core, "GradMode");
    rb_define_singleton_method(mode, "is_enabled", RUBY_METHOD_FUNC(grad_read), 0);
    rb_define_singleton_method(mode, "set_enabled", RUBY_METHOD_FUNC(grad_write), 1);
    keys_class = rb_const_get(core, rb_intern("DispatchKeySet"));
    int_class = rb_const_get(core, rb_intern("SymInt"));
    bool_class = rb_const_get(core, rb_intern("SymBool"));
    for (auto ptr : {&keys_class, &int_class, &bool_class}) rb_global_variable(ptr);
#define BIND(fn, arity, ...) for (auto name : {__VA_ARGS__}) rb_define_singleton_method(core, name, RUBY_METHOD_FUNC(fn), arity)
    BIND(dtype_query, -1, "promote_types", "can_cast", "is_underlying", "is_integral_type", "element_size",
         "get_dtype_names", "is_barebones_unsigned_type", "is_bits_type", "is_complex_type", "is_float8_type",
         "is_floating_type", "is_q_int_type", "is_reduced_floating_type", "is_signed_type", "to_complex_type",
         "to_real_value_type", "to_q_int_type", "to_underlying", "opt_type_meta_to_scalar_type", "type_meta_to_scalar_type");
    BIND(defaults, 0, "get_default_complex_dtype", "get_default_dtype", "get_default_dtype_as_scalartype",
         "get_contiguous_memory_format", "get_privateuse1_backend", "is_privateuse1_backend_registered",
         "get_approximate_time", "get_time_since_epoch", "num_per_backend_functionality_keys");
    BIND(options, 1, "dtype", "device", "device_index", "layout", "memory_format", "requires_grad",
         "device_or_default", "dtype_or_default", "layout_or_default", "pinned_memory_or_default");
    BIND(dimensions, -1, "size_between_dim_", "numelements_between_dim", "size_from_dim_", "size_to_dim_",
         "numelements_from_dim", "numelements_to_dim", "is_contiguous_strides", "is_channels_last_strides_2d",
         "is_channels_last_strides_3d", "canonical_axis_index_", "sum_integers", "multiply_integers",
         "contiguous_strides", "get_channels_last_strides_2d", "get_channels_last_strides_3d");
    BIND(compare_sym, 2, "sym_eq", "sym_ne", "sym_lt", "sym_le", "sym_gt", "sym_ge");
    BIND(guard, 3, "guard_or_false", "guard_or_true", "guard_size_oblivious", "statically_known_true");
    BIND(wrap_dim, -1, "maybe_wrap_dim");
    BIND(strings, 2, "starts_with", "ends_with", "split");
    BIND(parse_number, 2, "try_to_number");
    BIND(jit_type, 1, "unshaped_type", "contains_any_type", "element_type_can_be_inferred_from_members",
         "type_kind_to_string", "scalar_type_from_jit_type", "try_scalar_type_from_jit_type");
    BIND(unify, -1, "unify_types");
    BIND(simple, -1, "get_time", "scalar_to_tensor", "device_type_name", "is_valid_device_type", "is_print", "is_negative", "signum");
    BIND(key_query, 1, "highest_priority_backend_type_id", "legacy_extract_dispatch_key", "parse_dispatch_key",
         "is_alias_dispatch_key", "is_backend_dispatch_key", "is_per_backend_functionality_key", "get_runtime_dispatch_key_set",
         "get_backend_key_set_from_autograd", "get_dispatch_table_index_for_dispatch_key", "to_functionality_key",
         "to_backend_component", "dispatch_key_to_layout", "dispatch_key_to_tensor_options", "dispatch_key_to_device_type",
         "dispatch_key_to_backend");
    BIND(key_pair, 2, "is_included_in_alias", "runtime_dispatch_key_set_has");
    BIND(compute, 3, "compute_dispatch_key");
#undef BIND
}
}
}
