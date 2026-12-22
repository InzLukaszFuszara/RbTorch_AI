// Stage 2.4: c10 declarations added or changed in LibTorch 2.9-2.15 that extend the classes of
// stage 1.3. Allocator classes are in c10_devices.cpp, storage pointers in buffers.cpp.
#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/core/AutogradState.h>
#include <c10/core/SymIntArrayRef.h>
#include <c10/core/SymbolicShapeMeta.h>
#include <c10/util/Bitset.h>
#include <c10/util/ScopeExit.h>
#include <c10/util/ThreadLocalDebugInfo.h>
#include <c10/util/TypeCast.h>
#include <c10/util/env.h>
#include <c10/util/safe_conv.h>
#include <c10/util/string_view.h>
#include <mutex>
#include <unordered_map>
#include "ext_common.hpp"

namespace rbtorch {
c10::Stream stream_value(VALUE);
namespace registration { VALUE boxed_functor(const c10::KernelFunction&); }
namespace functions { c10::ScalarType dtype_arg(VALUE); VALUE dtype_name(c10::ScalarType); }
namespace utilities { c10::complex<double> number(VALUE); double real_arg(VALUE); uint64_t unsigned_word(VALUE); }
namespace schemas {
c10::OperatorHandle resolve(VALUE);
Stack9 stack(VALUE);
VALUE replace(VALUE, const Stack9&);
}
namespace ext {
namespace {
using namespace c10;
using functions::dtype_arg;
using utilities::real_arg;
using Impl = intrusive_ptr<TensorImpl, UndefinedTensorImpl>;
using ImplH = Owned<Impl>;
using Kernel = Owned<KernelFunction>;
using Token = Owned<std::shared_ptr<KernelToken>>;
using Mode = std::shared_ptr<FakeTensorMode>;
using ModeH = Owned<Mode>;
using KindH = Owned<DebugInfoKind>;
using ComplexB = complex<BFloat16>;
using ComplexH = complex<Half>;
using BComplex = Owned<ComplexB>;

template <class T>
bool holds(VALUE v) { return rb_typeddata_is_kind_of(v, &Owned<T>::type); }
VALUE sym_bool(const SymBool& v) { return Owned<SymBool>::create(under("C10::SymBool"), v); }
VALUE keys_value(DispatchKeySet v) { return Owned<DispatchKeySet>::create(under("C10::DispatchKeySet"), v); }
MemoryFormat format_arg(VALUE v) { return argument(v, MemoryFormatType::get()).toMemoryFormat(); }
std::vector<SymInt> sym_ints(VALUE v) {
    if (!RB_TYPE_P(v, T_ARRAY)) throw Mismatch{};
    std::vector<SymInt> out;
    for (long i = 0; i < RARRAY_LEN(v); ++i) {
        VALUE item = rb_ary_entry(v, i);
        out.push_back(holds<SymInt>(item) ? Owned<SymInt>::get(item) : SymInt(integer(item)));
    }
    return out;
}

// ------------------------------------------------------------------------------------------
// Kernels and the dispatcher.
void register_kernels() {
    VALUE kernel = under("C10::KernelFunction");
    XSDEF(kernel, "new", 0, 1, return argc ? Kernel::create(self, Kernel::get(argv[0])) : Kernel::create(self););
    XSDEF(kernel, "move", 1, 1, return Kernel::create(self, std::move(Kernel::get(argv[0]))););
    XDEF(kernel, "assign", 1, 1, Kernel::get(self) = Kernel::get(argv[0]); return self;);
    XDEF(kernel, "close", 0, 0, return Kernel::close(self););  // invalidates the registered tokens
    XDEF(kernel, "boxed_kernel_functor", 0, 0, return registration::boxed_functor(Kernel::get(self)););
    XDEF(kernel, "register_token", 1, 1, Kernel::get(self).registerToken(Token::get(argv[0])); return Qnil;);

    VALUE token = define_class("C10::KernelToken");
    XSDEF(token, "new", 0, 0, return Token::create(self, std::make_shared<KernelToken>()););
    XDEF(token, "is_valid", 0, 0, return flag(Token::get(self)->isValid()););
    XDEF(token, "invalidate", 0, 0, Token::get(self)->invalidate(); return Qnil;);

    VALUE safe = define_class("C10::SafeKernelFunction");
    using Safe = Owned<SafeKernelFunction>;
    XSDEF(safe, "new", 3, 3, {
        VALUE result = Safe::create(self, NIL_P(argv[0]) ? nullptr : &Kernel::get(argv[0]), str(argv[1]),
                                    std::make_shared<OperatorHandle>(schemas::resolve(argv[2])));
        rb_iv_set(result, "@op_handle", argv[2]);
        return result;
    });
    XDEF(safe, "debug", 0, 0, return rstr(Safe::get(self).debug()););
    // The stored handle is the one given to new or used for the lookup.
    XDEF(safe, "op_handle", 0, 0, return rb_iv_get(self, "@op_handle"););
    XDEF(safe, "kernel_function", 0, 0, return Kernel::create(under("C10::KernelFunction"), Safe::get(self).kernelFunction()););
    // call_boxed(op, keys, stack): the Array of C10::IValue is replaced by the results.
    XDEF(safe, "call_boxed", 3, 3, {
        rb_check_frozen(argv[2]);
        auto op = schemas::resolve(argv[0]);
        auto stack = schemas::stack(argv[2]);
        op.schema().checkAndNormalizeInputs(stack);
        Safe::get(self).callBoxed(op, Owned<DispatchKeySet>::get(argv[1]), &stack);
        return schemas::replace(argv[2], stack);
    });

    VALUE handle = under("C10::OperatorHandle");
    XDEF(handle, "get_computed_kernel_for_dispatch_key", 1, 1, {
        VALUE result = Safe::create(under("C10::SafeKernelFunction"),
                                    schemas::resolve(self).getComputedKernelForDispatchKey(dispatch_key(argv[0])));
        rb_iv_set(result, "@op_handle", self);
        return result;
    });
    XDEF(handle, "lookup", 1, 1,
         return Kernel::create(under("C10::KernelFunction"), schemas::resolve(self).lookup(Owned<DispatchKeySet>::get(argv[0]))););
    // A copy: the extractor of the operator belongs to the dispatcher.
    XDEF(handle, "dispatch_key_extractor", 0, 0, {
        auto op = schemas::resolve(self);
        VALUE result = Owned<DispatchKeyExtractor>::create(under("C10::DispatchKeyExtractor"), op.dispatchKeyExtractor());
        rb_iv_set(result, "@schema", jit::wrap_schema(op.schema()));
        return result;
    });
    VALUE extractor = under("C10::DispatchKeyExtractor");
    XDEF(extractor, "dispatch_arg_indices_reverse", 0, 0, {
        const auto& bits = Owned<DispatchKeyExtractor>::get(self).dispatchArgIndicesReverse();
        VALUE result = array();
        utils::for_each_set_bit(bits, [&](size_t i) { push(result, SIZET2NUM(i)); });
        return result;
    });
    XDEF(extractor, "get_dispatch_key_set_from_raw_dispatch_key_set", 1, 2, {
        auto& e = Owned<DispatchKeyExtractor>::get(self);
        auto keys = Owned<DispatchKeySet>::get(argv[0]);
        if (argc == 1) return keys_value(e.getDispatchKeySetFromRawDispatchKeySet(keys));
        return keys_value(e.getDispatchKeySetFromRawDispatchKeySet(keys, Owned<DispatchKeySet>::get(argv[1])));
    });
}

// ------------------------------------------------------------------------------------------
// IValue, Scalar and symbolic values.
template <size_t... I>
IValue tuple_value(std::vector<IValue>& items, bool move, std::index_sequence<I...>) {
    std::tuple<std::decay_t<decltype(items[I])>...> tuple(items[I]...);
    return move ? IValue(std::move(tuple)) : IValue(tuple);
}
IValue make_tuple_value(std::vector<IValue>& items, bool move) {
    switch (items.size()) {
#define TUPLE(n) case n: return tuple_value(items, move, std::make_index_sequence<n>())
        TUPLE(1); TUPLE(2); TUPLE(3); TUPLE(4); TUPLE(5); TUPLE(6);
#undef TUPLE
        default: TORCH_CHECK(false, "Expected 1 to 6 tuple elements");
    }
}
void register_values(VALUE mod, VALUE core) {
    VALUE box = under("C10::IValue");
    using Box = Owned<IValue>;
    XSDEF(box, "from_unsigned", 1, 1, return Box::create(self, IValue(utilities::unsigned_word(argv[0]))););
    // from_tuple(values, move = false): std::tuple of 1 to 6 IValue elements.
    XSDEF(box, "from_tuple", 1, 2, {
        auto items = jit::ivalues(argv[0]);
        return Box::create(self, make_tuple_value(items, argc > 1 && boolean(argv[1])));
    });
    XDEF(box, "is_unsigned", 0, 0, return flag(Box::get(self).isUnsigned()););
    XDEF(box, "to_u_int", 0, 0, return ruint(Box::get(self).toUInt()););

    VALUE symbolic = under("C10::SymBool");
    XDEF(symbolic, "to_sym_int", 0, 0, return Owned<SymInt>::create(under("C10::SymInt"), Owned<SymBool>::get(self).toSymInt()););
    XSDEF(core, "sym_equals", 2, 2, {
        auto a = sym_ints(argv[0]);
        auto b = sym_ints(argv[1]);
        return sym_bool(c10::sym_equals(a, b));
    });
    XSDEF(core, "format_sym_int_array_ref_to_int_array_ref_error", 4, 4, {
        auto values = sym_ints(argv[0]);
        auto problem = holds<SymInt>(argv[1]) ? Owned<SymInt>::get(argv[1]) : SymInt(i64(argv[1]));
        return rstr(c10::formatSymIntArrayRefToIntArrayRefError(values, problem, str(argv[2]).c_str(), i64(argv[3])));
    });
    VALUE shape = under("C10::SymbolicShapeMeta");
    using Shape = Owned<SymbolicShapeMeta>;
    XDEF(shape, "has_materialized_sizes", 0, 0, return flag(Shape::get(self).has_materialized_sizes()););
    XDEF(shape, "has_materialized_strides", 0, 0, return flag(Shape::get(self).has_materialized_strides()););
    XDEF(shape, "materialized_sizes", 0, 0, return jit::ints_value(Shape::get(self).materialized_sizes()););
    XDEF(shape, "materialized_strides", 0, 0, return jit::ints_value(Shape::get(self).materialized_strides()););
    XDEF(shape, "is_contiguous", 0, 1, {
        auto& meta = Shape::get(self);
        return sym_bool(argc ? meta.is_contiguous(format_arg(argv[0])) : meta.is_contiguous());
    });
    XSDEF(core, "get_scalar_type_abbr", 1, 1, return ruby_string(c10::getScalarTypeAbbr(dtype_arg(argv[0]))););
    XSDEF(core, "opaque_scalar_type", 1, 1, return functions::dtype_name(c10::opaqueScalarType(dtype_arg(argv[0]))););
    (void)mod;
}

// ------------------------------------------------------------------------------------------
// complex<BFloat16> and the conversions of TypeCast.h.
VALUE bcomplex_class;
VALUE bfloat(BFloat16 v) { return Owned<BFloat16>::create(under("C10::BFloat16"), v); }
template <class To>
VALUE cast_result(const To& v) {
    if constexpr (std::is_same_v<To, ComplexB>) return BComplex::create(bcomplex_class, v);
    else if constexpr (std::is_same_v<To, ComplexH>) return Owned<ComplexH>::create(under("C10::ComplexHalf"), v);
    else if constexpr (std::is_same_v<To, BFloat16>) return bfloat(v);
    else return Owned<Half>::create(under("C10::Half"), v);
}
// static_cast_with_inter_type<To, From>::apply for the specializations with complex<BFloat16>.
template <class To>
VALUE cast_from(VALUE v) {
#define FROM(T) if (holds<T>(v)) return cast_result(static_cast_with_inter_type<To, T>::apply(Owned<T>::get(v)));
    FROM(ComplexB) FROM(ComplexH)
    if constexpr (std::is_same_v<To, ComplexB>) {
        FROM(BFloat16) FROM(Half) FROM(Float8_e4m3fn) FROM(Float8_e4m3fnuz)
        FROM(Float8_e5m2) FROM(Float8_e5m2fnuz) FROM(Float8_e8m0fnu)
        return cast_result(static_cast_with_inter_type<To, complex<double>>::apply(utilities::number(v)));
    }
#undef FROM
    throw Mismatch{};
}
template <class To, class From>
To narrow(ID id, From v, const char* name) {
    if constexpr (std::is_integral_v<From>)
        if (id == rb_intern("safe_conv")) return safe_conv<To>(v, name);
    return unsafe_wrapping_convert<To, From>(v, name);
}
// safe_conv(dtype, value, name = nil) and unsafe_wrapping_convert(dtype, value, name = "value").
VALUE integer_cast(ID id, int argc, VALUE* argv) {
    auto label = argc > 2 && !NIL_P(argv[2]) ? str(argv[2]) : std::string();
    const char* name = label.empty() ? (id == rb_intern("safe_conv") ? nullptr : "value") : label.c_str();
    VALUE v = argv[1];
    bool real = RB_FLOAT_TYPE_P(v);
    if (real && id == rb_intern("safe_conv")) throw Mismatch{};
    if (!real && !RB_INTEGER_TYPE_P(v)) throw Mismatch{};
    bool large = !real && RTEST(rb_funcall(v, rb_intern(">"), 1, LL2NUM(INT64_MAX)));
    auto apply = [&](auto zero) -> VALUE {
        using To = decltype(zero);
        To out = real ? narrow<To>(id, RFLOAT_VALUE(v), name)
                 : large ? narrow<To>(id, utilities::unsigned_word(v), name) : narrow<To>(id, i64(v), name);
        if constexpr (std::is_unsigned_v<To>) return ULL2NUM(out);
        else return LL2NUM(out);
    };
    switch (dtype_arg(argv[0])) {
#define TO(k, T) case ScalarType::k: return apply(T{});
        TO(Byte, uint8_t) TO(Char, int8_t) TO(Short, int16_t) TO(Int, int32_t) TO(Long, int64_t)
        TO(UInt16, uint16_t) TO(UInt32, uint32_t) TO(UInt64, uint64_t)
#undef TO
        default: throw Mismatch{};
    }
}
VALUE unchecked_cast(VALUE dtype, VALUE value) {
    double v = real_arg(value);
    switch (dtype_arg(dtype)) {
#define TO(k, T) case ScalarType::k: return LL2NUM(unchecked_cast_to_int<T>(v));
        TO(Byte, uint8_t) TO(Char, int8_t) TO(Short, int16_t) TO(Int, int32_t) TO(Long, int64_t)
#undef TO
        default: throw Mismatch{};
    }
}
void register_numbers(VALUE core) {
    VALUE klass = bcomplex_class = define_class("C10::ComplexBFloat16");
    rb_gc_register_mark_object(klass);
    XSDEF(klass, "new", 0, 2, {
        if (!argc) return BComplex::create(self);
        if (argc == 2) return BComplex::create(self, Owned<BFloat16>::get(argv[0]), Owned<BFloat16>::get(argv[1]));
        return BComplex::create(self, Owned<complex<float>>::get(argv[0]));
    });
    XDEF(klass, "real", 0, 0, return bfloat(BComplex::get(self).real()););
    XDEF(klass, "imag", 0, 0, return bfloat(BComplex::get(self).imag()););
    XDEF(klass, "to_complex", 0, 0,
         return Owned<complex<float>>::create(under("C10::ComplexFloat"), static_cast<complex<float>>(BComplex::get(self))););
    XDEF(klass, "add!", 1, 1, BComplex::get(self) += BComplex::get(argv[0]); return self;);
    XDEF(klass, "sub!", 1, 1, BComplex::get(self) -= BComplex::get(argv[0]); return self;);
    XDEF(klass, "mul!", 1, 1, BComplex::get(self) *= BComplex::get(argv[0]); return self;);
    XSDEF(core, "safe_conv", 2, 3, return integer_cast(rb_intern("safe_conv"), argc, argv););
    XSDEF(core, "unsafe_wrapping_convert", 2, 3, return integer_cast(rb_intern("unsafe_wrapping_convert"), argc, argv););
    XSDEF(core, "unchecked_cast_to_int", 2, 2, return unchecked_cast(argv[0], argv[1]););
    XSDEF(core, "transparent_string_hash", 1, 1, return SIZET2NUM(TransparentStringHash{}(str(argv[0]))););
    VALUE utils = define_module("C10::Utils");
    XSDEF(utils, "unset_env", 1, 1, c10::utils::unset_env(str(argv[0]).c_str()); return Qnil;);
    XSDEF(utils, "for_each_set_bit", 1, 1, {
        c10::utils::for_each_set_bit(c10::utils::bitset(utilities::unsigned_word(argv[0])), [](size_t bit) {
            VALUE index = SIZET2NUM(bit);
            auto yield = [&] { return rb_yield(index); };
            protect(yield);
        });
        return Qnil;
    });
}

// ------------------------------------------------------------------------------------------
// Fake tensors: metadata of TensorImpl and the constants tracked by FakeTensorMode.
TensorImpl* impl_arg(VALUE v) { return ImplH::get(v).get(); }
VALUE impl_value(const Impl& p) { return p ? ImplH::create(under("C10::TensorImpl"), p) : Qnil; }
// These functions are noexcept, so a missing interpreter is reported before the call.
template <class T>
VALUE count_reference(ID id, const T& object, PyObject* python) {
    c10::impl::getGlobalPyInterpreter();
    if (XIS(try_incref_pyobject)) return flag(object.try_incref_pyobject());
    TORCH_CHECK(python, "No Python object is attached");
    if (XIS(incref_pyobject)) object.incref_pyobject();
    else object.decref_pyobject();
    return Qnil;
}
void register_fake() {
    VALUE mode = define_class("C10::FakeTensorMode");
    XSDEF(mode, "new", 0, 2, {
        TORCH_CHECK(NIL_P(XARG(0, Qnil)) && NIL_P(XARG(1, Qnil)), "shape_env and converter are Python objects");
        return ModeH::create(self, std::make_shared<FakeTensorMode>(nullptr, nullptr));
    });
    XDEF(mode, "set_constant", 2, 2, {
        intrusive_ptr<TensorImpl> constant;
        if (!NIL_P(argv[1])) constant = intrusive_ptr<TensorImpl>::reclaim_copy(impl_arg(argv[1]));
        ModeH::get(self)->set_constant(impl_arg(argv[0]), std::move(constant));
        return Qnil;
    });
    XDEF(mode, "clear_constant", 1, 1, ModeH::get(self)->clear_constant(impl_arg(argv[0])); return Qnil;);
    XDEF(mode, "get_constant", 1, 1, {
        const auto& constant = ModeH::get(self)->get_constant(impl_arg(argv[0]));
        return constant ? impl_value(Impl::reclaim_copy(constant.get())) : Qnil;
    });
    XDEF(mode, "invalidate_constant_aliases", 1, 1,
         ModeH::get(self)->invalidate_constant_aliases(Owned<Storage>::get(argv[0]).unsafeGetStorageImpl()); return Qnil;);
    XDEF(mode, "clear_non_cpu_constants", 0, 0, ModeH::get(self)->clear_non_cpu_constants(); return Qnil;);
    XDEF(mode, "==", 1, 1, return flag(holds<Mode>(argv[0]) && ModeH::get(self) == ModeH::get(argv[0])););

    VALUE impl = under("C10::TensorImpl");
    XDEF(impl, "is_fake", 0, 0, return flag(impl_arg(self)->is_fake()););
    XDEF(impl, "fake_device", 0, 0, {
        auto device = impl_arg(self)->fake_device();
        return device ? wrap_device(*device) : Qnil;
    });
    XDEF(impl, "set_fake_device", 1, 1, impl_arg(self)->set_fake_device(device(argv[0])); return Qnil;);
    XDEF(impl, "set_and_normalize_fake_device", 1, 1, impl_arg(self)->set_and_normalize_fake_device(device(argv[0])); return Qnil;);
    XDEF(impl, "fake_tensor_mode", 0, 0, {
        auto current = impl_arg(self)->fake_tensor_mode();
        return current ? ModeH::create(under("C10::FakeTensorMode"), std::move(current)) : Qnil;
    });
    XDEF(impl, "set_fake_tensor_mode", 1, 1, impl_arg(self)->set_fake_tensor_mode(NIL_P(argv[0]) ? nullptr : ModeH::get(argv[0])); return Qnil;);
    XDEF(impl, "maybe_get_extra_meta", 0, 0, {
        auto extra = impl_arg(self)->maybe_get_extra_meta();
        return extra ? Owned<std::unique_ptr<ExtraMeta>>::create(under("C10::ExtraMeta"), extra->clone()) : Qnil;
    });
    XDEF(impl, "sym_is_contiguous", 0, 1, return sym_bool(impl_arg(self)->sym_is_contiguous(argc ? format_arg(argv[0]) : MemoryFormat::Contiguous)););
    XDEF(impl, "sym_is_contiguous_default", 1, 1, return sym_bool(impl_arg(self)->sym_is_contiguous_default(format_arg(argv[0]))););
    // is_contiguous_default_impl<T>(format, symbolic = false): T is bool or c10::SymBool.
    XDEF(impl, "is_contiguous_default_impl", 1, 2, {
        auto format = format_arg(argv[0]);
        if (argc > 1 && boolean(argv[1])) return sym_bool(impl_arg(self)->is_contiguous_default_impl<SymBool>(format));
        return flag(impl_arg(self)->is_contiguous_default_impl<bool>(format));
    });
    XDEF(impl, "is_non_overlapping_and_dense_or_false", 0, 0, return flag(impl_arg(self)->is_non_overlapping_and_dense_or_false()););
    XDEF(impl, "sym_is_non_overlapping_and_dense", 0, 0, return sym_bool(impl_arg(self)->sym_is_non_overlapping_and_dense()););
    XDEF(impl, "sym_is_non_overlapping_and_dense_default", 0, 0, return sym_bool(impl_arg(self)->sym_is_non_overlapping_and_dense_default()););
    VALUE storage = under("C10::StorageImpl");
#define PYOBJECT(name)                                                                                       \
    XDEF(impl, #name, 0, 0, return count_reference(rb_intern(#name), *impl_arg(self), impl_arg(self)->pyobj_slot()->load_pyobj());); \
    XDEF(storage, #name, 0, 0, {                                                                             \
        auto p = Owned<Storage>::get(self).unsafeGetStorageImpl();                                           \
        return count_reference(rb_intern(#name), *p, p->pyobj_slot()->load_pyobj());                         \
    })
    PYOBJECT(incref_pyobject);
    PYOBJECT(decref_pyobject);
    PYOBJECT(try_incref_pyobject);
#undef PYOBJECT
}

// ------------------------------------------------------------------------------------------
// Exceptions, scope guards, debug information, streams and autograd state.
struct Place {
    std::string function, file;
    uint32_t line;
    explicit Place(VALUE v) {
        if (!RB_TYPE_P(v, T_ARRAY) || RARRAY_LEN(v) != 3) throw Mismatch{};
        function = str(rb_ary_entry(v, 0));
        file = str(rb_ary_entry(v, 1));
        line = checked_convert<uint32_t>(i64(rb_ary_entry(v, 2)), "line");
    }
    SourceLocation get() const { return {function.c_str(), file.c_str(), line}; }
};
// The classes live in C10::Errors, so that TypeError and IndexError inside C10 stay the Ruby ones.
template <class E>
void define_error(const char* name, const char* parent = "C10::Error") {
    VALUE klass = define_class((std::string("C10::Errors::") + name).c_str(), under(parent));
    XSDEF(klass, "new", 2, 2, return Owned<std::unique_ptr<Error>>::create(self, std::make_unique<E>(Place(argv[0]).get(), str(argv[1]))););
}

// The callable runs in close. The garbage collector must not run Ruby code, so a collected guard is released.
struct Callback {
    VALUE block;
    std::shared_ptr<std::exception_ptr> error;
    void operator()() const {
        try {
            auto run = [&] { return rb_funcall(block, rb_intern("call"), 0); };
            protect(run);
        } catch (...) {
            *error = std::current_exception();  // the destructor of scope_exit must not throw
        }
    }
};
struct Guard {
    std::shared_ptr<std::exception_ptr> error;
    std::optional<scope_exit<Callback>> exit;
    ~Guard() {
        if (exit) exit->release();
    }
};
using GuardH = Owned<std::unique_ptr<Guard>>;
VALUE new_guard(VALUE klass, bool direct) {
    VALUE block = rb_block_proc();
    auto guard = std::make_unique<Guard>();
    guard->error = std::make_shared<std::exception_ptr>();
    Callback callback{block, guard->error};
    if (direct) guard->exit.emplace(callback);
    else guard->exit.emplace(make_scope_exit(callback));
    VALUE result = GuardH::create(klass, std::move(guard));
    rb_iv_set(result, "@callable", block);
    return result;
}

// value_type points to a string_view that lives until the process ends.
DebugInfoKind debug_kind(const std::string& name) {
    static std::mutex lock;
    static std::unordered_map<std::string, std::unique_ptr<std::string_view>> names;
    std::lock_guard<std::mutex> guard(lock);
    auto item = names.try_emplace(name).first;
    if (!item->second) item->second = std::make_unique<std::string_view>(item->first);
    return DebugInfoKind(item->second.get());
}

void register_misc_values(VALUE core) {
    define_error<BufferError>("BufferError");
    define_error<EnforceFiniteError>("EnforceFiniteError");
    define_error<ErrorAlwaysShowCppStacktrace>("ErrorAlwaysShowCppStacktrace");
    define_error<IndexError>("IndexError");
    define_error<LinAlgError>("LinAlgError");
    define_error<NotImplementedError>("NotImplementedError");
    define_error<OnnxfiBackendSystemError>("OnnxfiBackendSystemError");
    define_error<OutOfMemoryError>("OutOfMemoryError");
    define_error<SyntaxError>("SyntaxError");
    define_error<TypeError>("TypeError");
    define_error<ValueError>("ValueError");
    define_error<DistError>("DistError");
    define_error<DistBackendError>("DistBackendError", "C10::Errors::DistError");
    define_error<DistStoreError>("DistStoreError", "C10::Errors::DistError");
    define_error<DistNetworkError>("DistNetworkError", "C10::Errors::DistError");
    define_error<DistQueueEmptyError>("DistQueueEmptyError", "C10::Errors::DistStoreError");

    VALUE guard = define_class("C10::ScopeExit");
    XSDEF(guard, "new", 0, 0, return new_guard(self, true););
    XSDEF(core, "make_scope_exit", 0, 0, return new_guard(under("C10::ScopeExit"), false););
    // The move constructor releases the source.
    XSDEF(guard, "move", 1, 1, {
        auto& other = *GuardH::get(argv[0]);
        TORCH_CHECK(other.exit, "Closed scope_exit");
        auto moved = std::make_unique<Guard>();
        moved->error = other.error;
        moved->exit.emplace(std::move(*other.exit));
        VALUE result = GuardH::create(self, std::move(moved));
        rb_iv_set(result, "@callable", rb_iv_get(argv[0], "@callable"));
        return result;
    });
    XDEF(guard, "release", 0, 0, {
        auto& item = *GuardH::get(self);
        TORCH_CHECK(item.exit, "Closed scope_exit");
        item.exit->release();
        return Qnil;
    });
    XDEF(guard, "close", 0, 0, {
        auto& item = *GuardH::get(self);
        item.exit.reset();
        if (*item.error) std::rethrow_exception(std::exchange(*item.error, nullptr));
        return Qnil;
    });

    // current(file = caller, function = "", line = caller) as [function, file, line].
    VALUE location = define_module("C10::SourceLocation");
    XSDEF(location, "current", 0, 3, {
        auto file = argc > 0 ? str(argv[0]) : std::string(rb_sourcefile() ? rb_sourcefile() : "");
        auto function = argc > 1 ? str(argv[1]) : std::string();
        auto line = argc > 2 ? checked_convert<uint32_t>(i64(argv[2]), "line") : static_cast<uint32_t>(rb_sourceline());
        auto here = SourceLocation::current(file.c_str(), function.c_str(), line);
        return rb_ary_new_from_args(3, rstr(here.function), rstr(here.file), UINT2NUM(here.line));
    });

    VALUE kind = define_class("C10::DebugInfoKind");
    XSDEF(kind, "new", 0, 1, return argc ? KindH::create(self, debug_kind(str(argv[0]))) : KindH::create(self););
#define KIND(name) XSDEF(kind, #name, 0, 0, return KindH::create(self, DebugInfoKind::name););
    KIND(PRODUCER_INFO) KIND(MOBILE_RUNTIME_INFO) KIND(PROFILER_STATE) KIND(INFERENCE_CONTEXT)
    KIND(PARAM_COMMS_INFO) KIND(TEST_INFO) KIND(TEST_INFO_2)
#undef KIND
    XDEF(kind, "==", 1, 1, return flag(holds<DebugInfoKind>(argv[0]) && KindH::get(self) == KindH::get(argv[0])););
    XDEF(kind, "!=", 1, 1, return flag(!holds<DebugInfoKind>(argv[0]) || KindH::get(self) != KindH::get(argv[0])););
    XDEF(kind, "<", 1, 1, return flag(KindH::get(self) < KindH::get(argv[0])););

    VALUE stream = under("C10::Stream");
    XDEF(stream, "is_capturing", 0, 0, return flag(stream_value(self).is_capturing()););
    XDEF(stream, "native_handle", 0, 0, return address(stream_value(self).native_handle()););

    VALUE state = under("C10::AutogradState");
    using State = Owned<AutogradState>;
    XDEF(state, "get_grad_layout_enforcement_enabled", 0, 0, return flag(State::get(self).get_grad_layout_enforcement_enabled()););
    XDEF(state, "set_grad_layout_enforcement_enabled", 1, 1, State::get(self).set_grad_layout_enforcement_enabled(boolean(argv[0])); return Qnil;);
    // SafePyObject: the address of the Python object, or nil. Only nil can be set without Python.
    XDEF(state, "get_graph_exec_group", 0, 0, {
        const auto& group = State::get(self).get_graph_exec_group();
        return group ? address(group->ptr(c10::impl::getGlobalPyInterpreter())) : Qnil;
    });
    XDEF(state, "set_graph_exec_group", 1, 1, {
        TORCH_CHECK(NIL_P(argv[0]), "The graph execution group is a Python object");
        State::get(self).set_graph_exec_group(std::nullopt);
        return Qnil;
    });
}
}  // namespace

// static_cast_with_inter_type with a complex<BFloat16> or reduced complex argument or result.
VALUE static_cast_complex(ScalarType to, VALUE value) {
    switch (to) {
        case ScalarType::BComplex32: return cast_from<ComplexB>(value);
        case ScalarType::ComplexHalf: return cast_from<ComplexH>(value);
        case ScalarType::BFloat16: return cast_from<BFloat16>(value);
        case ScalarType::Half: return cast_from<Half>(value);
        default: throw Mismatch{};
    }
}

void register_c10_additions(VALUE mod, VALUE core) {
    register_kernels();
    register_values(mod, core);
    register_numbers(core);
    register_fake();
    register_misc_values(core);
}
}  // namespace ext
}  // namespace rbtorch
