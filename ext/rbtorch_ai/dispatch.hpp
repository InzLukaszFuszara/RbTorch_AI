// Included inside native.cpp. The allowlist is generated
// from the public C++ wrappers, never from a caller-supplied operator name.
using Box = c10::IValue;
using Kind = c10::TypeKind;
using Stack = std::vector<Box>;

int64_t integer(VALUE value) {
    if (FIXNUM_P(value)) return FIX2LONG(value);
    if (!RB_INTEGER_TYPE_P(value)) throw Mismatch{};
    int64_t result;
    auto convert = [&]() -> VALUE { result = NUM2LL(value); return Qnil; };
    protect(convert);
    return result;
}

const std::pair<const char*, at::ScalarType> dtypes[] = {
    {"float32", at::kFloat}, {"float64", at::kDouble}, {"float16", at::kHalf},
    {"int64", at::kLong}, {"int32", at::kInt}, {"int16", at::kShort},
    {"int8", at::kChar}, {"uint8", at::kByte}, {"bool", at::kBool},
    {"bfloat16", at::kBFloat16}, {"complex64", at::kComplexFloat},
    {"complex128", at::kComplexDouble}, {"complex32", at::kComplexHalf},
    {"uint16", at::kUInt16}, {"uint32", at::kUInt32}, {"uint64", at::kUInt64},
    {"float8_e4m3fn", at::kFloat8_e4m3fn}, {"float8_e5m2", at::kFloat8_e5m2},
    {"float8_e4m3fnuz", at::kFloat8_e4m3fnuz}, {"float8_e5m2fnuz", at::kFloat8_e5m2fnuz},
    // Quantized types, needed by the quantized factories of 1.4 (torch::_empty_affine_quantized).
    {"qint8", at::kQInt8}, {"quint8", at::kQUInt8}, {"qint32", at::kQInt32},
    {"quint4x2", at::kQUInt4x2}, {"quint2x4", at::kQUInt2x4}
};

const std::pair<const char*, at::Layout> layouts[] = {
    {"strided", at::kStrided}, {"sparse", at::kSparse}, {"sparse_csr", at::kSparseCsr},
    {"sparse_csc", at::kSparseCsc}, {"sparse_bsr", at::kSparseBsr}, {"sparse_bsc", at::kSparseBsc},
    {"mkldnn", at::kMkldnn}, {"jagged", at::kJagged}
};

std::string string_arg(VALUE value) {
    if (SYMBOL_P(value)) value = rb_sym2str(value);
    if (!RB_TYPE_P(value, T_STRING)) throw Mismatch{};
    return std::string(RSTRING_PTR(value), RSTRING_LEN(value));
}

Box nested_argument(VALUE, const c10::TypePtr&);
namespace lifetime { VALUE wrap_future(const Box&); }
VALUE unpack_sym_box(const Box&);
VALUE unpack_stream_box(const Box&);
Box unbox_symbolic(VALUE);
bool symbolic_value(VALUE);
bool reduced_number(VALUE, double&);
namespace containers { bool native(VALUE, Box&); }

Box argument(VALUE value, const c10::TypePtr& type) {
    Box container;
    if (RB_TYPE_P(value, T_DATA) && containers::native(value, container)) {
        if (!container.type()->isSubtypeOf(*type)) throw Mismatch{};
        return container;
    }
    if (symbolic_value(value)) {
        auto item = unbox_symbolic(value);
        if (type->kind() == Kind::OptionalType) return argument(value, type->cast<c10::OptionalType>()->getElementType());
        if (item.type()->isSubtypeOf(*type) || (type->kind() == Kind::SymIntType && item.isInt())) return item;
        throw Mismatch{};
    }
    if (rb_obj_is_kind_of(value, optional_array_class)) value = rb_iv_get(value, "@ref");
    if (rb_obj_is_kind_of(value, array_class)) value = rb_iv_get(value, "@values");
    if (rb_obj_is_kind_of(value, scalar_class))
        value = rb_iv_get(value, "@value");
    double reduced;
    if (RB_TYPE_P(value, T_DATA) && reduced_number(value, reduced)) {
        auto convert = [&] { return DBL2NUM(reduced); };
        value = protect(convert);
    }
    if (rb_obj_is_kind_of(value, options_class)) {
        auto dtype = Owned<at::TensorOptions>::get(value).dtype();
        for (auto entry : dtypes)
            if (entry.second == c10::typeMetaToScalarType(dtype)) value = ID2SYM(rb_intern(entry.first));
    }
    switch (type->kind()) {
    case Kind::OptionalType:
        if (NIL_P(value)) return {};
        return argument(value, type->cast<c10::OptionalType>()->getElementType());
    case Kind::AnyType:
    case Kind::DictType:
    case Kind::TupleType: return nested_argument(value, type);
    case Kind::ListType: {
        if (!RB_TYPE_P(value, T_ARRAY)) throw Mismatch{};
        auto element = type->cast<c10::ListType>()->getElementType();
        c10::impl::GenericList list(element->kind() == Kind::SymIntType ?
                                     c10::IntType::get() : element);
        for (long i = 0; i < RARRAY_LEN(value); ++i)
            list.push_back(argument(rb_ary_entry(value, i), element));
        return list;
    }
    case Kind::TensorType:
        if (!rb_typeddata_is_kind_of(value, &type_descriptor)) throw Mismatch{};
        TORCH_CHECK(tensor(value).defined(), "Undefined tensor");
        return tensor(value);
    case Kind::IntType:
    case Kind::SymIntType: return integer(value);
    case Kind::GeneratorType: return Owned<at::Generator>::get(value);
    case Kind::StorageType: return Owned<c10::Storage>::get(value);
    case Kind::StreamObjType: return stream_value(value);
    case Kind::ComplexType:
    case Kind::NumberType:
        if (RB_TYPE_P(value, T_COMPLEX)) {
            c10::complex<double> z;
            auto convert = [&]() -> VALUE {
                z = c10::complex<double>(NUM2DBL(rb_complex_real(value)), NUM2DBL(rb_complex_imag(value)));
                return Qnil;
            };
            protect(convert);
            return z;
        }
        if (type->kind() == Kind::ComplexType) throw Mismatch{};
        if (value == Qtrue || value == Qfalse) return value == Qtrue;
        if (RB_FLOAT_TYPE_P(value)) return RFLOAT_VALUE(value);
        return integer(value);
    case Kind::FloatType:
        if (RB_FLOAT_TYPE_P(value)) return RFLOAT_VALUE(value);
        return static_cast<double>(integer(value));
    case Kind::BoolType:
        if (value == Qtrue || value == Qfalse) return value == Qtrue;
        break;
    case Kind::StringType: return string_arg(value);
    case Kind::DeviceObjType: {
        if (rb_obj_is_kind_of(value, device_class)) return device_ref(value);
        auto device = string_arg(value);
        for (auto entry : dtypes) if (device == entry.first) throw Mismatch{};
        return at::Device(device);
    }
    case Kind::ScalarTypeType:
        for (auto entry : dtypes)
            if (string_arg(value) == entry.first) return entry.second;
        break;
    case Kind::LayoutType:
        for (const auto& entry : layouts) if (string_arg(value) == entry.first) return entry.second;
        break;
    case Kind::MemoryFormatType: {
        auto format = string_arg(value);
        if (format == "contiguous") return at::MemoryFormat::Contiguous;
        if (format == "preserve") return at::MemoryFormat::Preserve;
        if (format == "channels_last") return at::MemoryFormat::ChannelsLast;
        if (format == "channels_last_3d") return at::MemoryFormat::ChannelsLast3d;
        break;
    }
    default: break;
    }
    throw Mismatch{};
}

VALUE unpack(const Box& box) {
    if (box.isFuture() || box.isAwait()) return lifetime::wrap_future(box);
    if (box.isSymInt() || box.isSymFloat() || box.isSymBool()) return unpack_sym_box(box);
    if (box.isNone()) return Qnil;
    if (box.isTensor()) {
        if (!box.toTensor().defined()) return Qnil;
        VALUE result = TypedData_Wrap_Struct(tensor_class, &type_descriptor, nullptr);
        RTYPEDDATA_DATA(result) = new Handle(box.toTensor());
        return result;
    }
    if (box.isComplexDouble()) {
        auto z = box.toComplexDouble();
        return rb_complex_new(DBL2NUM(z.real()), DBL2NUM(z.imag()));
    }
    if (box.isString()) return ruby_string(box.toStringRef());
    if (box.isDevice()) return wrap_device(box.toDevice());
    if (box.isGenerator()) return Owned<at::Generator>::create(generator_class, box.toGenerator());
    if (box.isStorage()) return Owned<c10::Storage>::create(storage_class, box.toStorage());
    if (box.isInt()) return LL2NUM(box.toInt());
    if (box.isDouble()) return DBL2NUM(box.toDouble());
    if (box.isBool()) return box.toBool() ? Qtrue : Qfalse;
    if (box.isStream()) return unpack_stream_box(box);
    if (box.isTuple()) {
        VALUE result = rb_ary_new();
        for (const auto& item : box.toTupleRef().elements()) rb_ary_push(result, unpack(item));
        return result;
    }
    if (box.isGenericDict()) {
        VALUE result = rb_hash_new();
        auto dict = box.toGenericDict();
        auto convert = [&] {
            for (const auto& pair : dict) rb_hash_aset(result, unpack(pair.key()), unpack(pair.value()));
            return result;
        };
        return protect(convert);
    }
    if (box.isList()) {
        VALUE result = rb_ary_new();
        for (const auto& item : box.toListRef()) rb_ary_push(result, unpack(item));
        return result;
    }
    rb_raise(rb_eTypeError, "Unsupported ATen return type");
}

// Match TensorImpl, not storage: a view needs its own shape and Ruby object.

VALUE results(const Stack& stack, const c10::FunctionSchema& schema, const Writes& writes) {
    auto output = [&](const Box& box) {
        if (box.isTensor())
            for (const auto& entry : writes)
                if (entry.first.is_same(box.toTensor())) return entry.second;
        return unpack(box);
    };
    if (stack.empty()) return Qnil;
    if (stack.size() == 1) {
        if (schema.returns()[0].real_type()->kind() == Kind::ScalarTypeType) {
            for (auto entry : dtypes)
                if (stack[0].toScalarType() == entry.second)
                    return ID2SYM(rb_intern(entry.first));
        }
        return output(stack.front());
    }
    VALUE result = rb_ary_new();
    for (const auto& item : stack) rb_ary_push(result, output(item));
    return result;
}

struct Overload {
    bool factory;
    c10::OperatorHandle op;
    std::vector<ID> keys;
    std::vector<int> positions;
    std::vector<bool> dimnames;  // str arguments declared as Dimname in the schema
    bool returns_self = false;   // see add_overload
    bool options = false;        // the schema has dtype, layout, device and pin_memory
};
std::unordered_map<ID, std::vector<Overload>> registry, methods, symbolic;

#ifdef RBTORCH_AUDIT
// Audit build only (--enable-audit): the schema chosen by the last dispatch in this thread.
thread_local std::string audit_overload;
VALUE audit_last_overload(VALUE) { return audit_overload.empty() ? Qnil : ruby_string(audit_overload); }
VALUE audit_reset(VALUE) { audit_overload.clear(); return Qnil; }
#endif

// The C++ API takes at::Dimname; boxed calls carry the qualified string "dimname::N".
// Accept RbTorchAI::Dimname objects and plain names, keep qualified strings unchanged.
VALUE dimname_value(VALUE value) {
    if (RB_TYPE_P(value, T_ARRAY)) {
        VALUE result = rb_ary_new_capa(RARRAY_LEN(value));
        for (long i = 0; i < RARRAY_LEN(value); ++i) rb_ary_push(result, dimname_value(rb_ary_entry(value, i)));
        return result;
    }
    static VALUE dimname_class = rb_path2class("RbTorchAI::Dimname");
    if (rb_obj_is_kind_of(value, dimname_class)) {
        auto convert = [&] {
            return rb_funcall(rb_funcall(value, rb_intern("symbol"), 0), rb_intern("to_qual_string"), 0);
        };
        return protect(convert);
    }
    if (SYMBOL_P(value)) value = rb_sym2str(value);
    if (RB_TYPE_P(value, T_STRING) &&
        std::string_view(RSTRING_PTR(value), RSTRING_LEN(value)).find("::") == std::string_view::npos)
        return ruby_string("dimname::" + std::string(RSTRING_PTR(value), RSTRING_LEN(value)));
    return value;
}

// defaults counts schema arguments filled from their default value, exact the given
// arguments bound to a type that is not optional. Dispatch prefers the binding candidate
// with the fewest defaults and then the most exact arguments, as C++ overload resolution
// prefers the declaration without default arguments and without conversions to optional.
Stack bind_arguments(const Overload& candidate, VALUE self, int argc, VALUE* argv, VALUE kwargs, Writes& writes,
                     int& defaults, int& exact, VALUE& self_value) {
    Stack stack;
    defaults = 0;
    exact = 0;
    self_value = Qundef;
    const auto& args = candidate.op.schema().arguments();
    if (argc + (NIL_P(self) ? 0 : 1) > static_cast<int>(args.size())) throw Mismatch{};
    size_t unused = NIL_P(kwargs) ? 0 : RHASH_SIZE(kwargs);
    for (size_t i = 0; i < args.size(); ++i) {
        const auto& arg = args[i];
        VALUE value = Qundef;
        int position = candidate.positions[i];
        if (position < 0) value = self;
        else if (position < argc) value = argv[position];
        else if (unused) {
            value = rb_hash_lookup2(kwargs, ID2SYM(candidate.keys[i]), Qundef);
            if (value != Qundef) --unused;
        }
        if (value != Qundef) {
            if (candidate.dimnames[i] && !NIL_P(value)) value = dimname_value(value);
            if (arg.name() == "self") self_value = value;
            if (arg.N() && RB_TYPE_P(value, T_ARRAY) &&
                arg.type()->str().find("bool") != std::string::npos &&
                *arg.N() != RARRAY_LEN(value)) throw Mismatch{};
            stack.push_back(argument(value, arg.real_type()));
            if (arg.real_type()->kind() != Kind::OptionalType) ++exact;
            if (arg.alias_info() && arg.alias_info()->isWrite() && stack.back().isTensor())
                writes.emplace_back(stack.back().toTensor(), value);
        } else if (arg.default_value()) {
            stack.push_back(*arg.default_value());
            ++defaults;
        } else throw Mismatch{};
    }
    if (unused) throw Mismatch{};
    return stack;
}

template<bool instance, bool symint = false>
VALUE dispatch(int argc, VALUE* argv, VALUE receiver) {
    VALUE self = instance ? receiver : Qnil;
    ID id = rb_frame_this_func();
    VALUE kwargs = rb_keyword_given_p() ? argv[--argc] : Qnil;
    // A trailing TensorOptions object expands to keywords, as C++ expands it to four optionals.
    bool options = argc && rb_obj_is_kind_of(argv[argc - 1], options_class);
    if (options) {
        VALUE opts = argv[--argc];
        kwargs = NIL_P(kwargs) ? rb_hash_new() : rb_hash_dup(kwargs);
        for (auto name : {"dtype", "layout", "device", "requires_grad", "pinned_memory", "memory_format"}) {
            ID reader = rb_intern((std::string(name) + "_opt").c_str());
            VALUE v = rb_funcall(opts, reader, 0);
            // C++ expands TensorOptions to dtype, layout, device and pin_memory, so an unset
            // field is passed as None and the schema default (e.g. dtype=long) does not apply.
            bool expanded = strcmp(name, "requires_grad") != 0 && strcmp(name, "memory_format") != 0;
            if (NIL_P(v) && !expanded) continue;
            ID key = rb_intern(strcmp(name, "pinned_memory") == 0 ? "pin_memory" : name);
            if (rb_hash_lookup2(kwargs, ID2SYM(key), Qundef) != Qundef) {
                if (NIL_P(v)) continue;
                rb_raise(rb_eArgError, "Duplicate TensorOptions field");
            }
            rb_hash_aset(kwargs, ID2SYM(key), v);
        }
    }
    VALUE grad = Qundef;
    if (!instance && !NIL_P(kwargs)) {
        const VALUE key = ID2SYM(rb_intern("requires_grad"));
        grad = rb_hash_lookup2(kwargs, key, Qundef);
        if (grad != Qundef) {
            if (grad != Qtrue && grad != Qfalse) rb_raise(rb_eTypeError, "requires_grad must be boolean");
            kwargs = rb_hash_dup(kwargs);
            rb_hash_delete(kwargs, key);
        }
    }
    return checked([&]() -> VALUE {
        const Overload* best = nullptr;
        Stack stack;
        Writes writes;
        VALUE self_value = Qundef;
        int fewest = std::numeric_limits<int>::max(), most_exact = -1;
        for (const auto& candidate : (symint ? symbolic : instance ? methods : registry).at(id)) {
            if (options && !candidate.factory && !candidate.options) continue;
            if (grad != Qundef && !candidate.factory) continue;
            Stack trial;
            Writes trial_writes;
            int defaults = 0, exact = 0;
            VALUE trial_self = Qundef;
            try {
                trial = bind_arguments(candidate, self, argc, argv, kwargs, trial_writes, defaults, exact, trial_self);
            } catch (const Mismatch&) {
                continue;
            }
            if (defaults < fewest || (defaults == fewest && exact > most_exact)) {
                best = &candidate;
                fewest = defaults;
                most_exact = exact;
                stack = std::move(trial);
                writes = std::move(trial_writes);
                self_value = trial_self;
            }
        }
        if (!best) throw Mismatch{};
        const auto& candidate = *best;
#ifdef RBTORCH_AUDIT
        const auto& chosen = candidate.op.schema();
        audit_overload = chosen.name() + (chosen.overload_name().empty() ? "" : "." + chosen.overload_name());
#endif
        if (grad == Qundef) {
            candidate.op.callBoxed(&stack);
        } else {
            // Follow torch/csrc/autograd/generated/variable_factories.h.
            at::AutoDispatchBelowADInplaceOrView guard;
            candidate.op.callBoxed(&stack);
            stack.at(0) = torch::autograd::make_variable(stack.at(0).toTensor(), grad == Qtrue);
        }
        if (candidate.returns_self && self_value != Qundef) return self_value;
        auto convert = [&] { return results(stack, candidate.op.schema(), writes); };
        return protect(convert);
        throw Mismatch{};
    });
}

// Owner 0 is RbTorchAI, 1 is Tensor and 2 is RbTorchAI::Symint (at::symint).
void add_overload(VALUE mod, int owner, const char* ruby, const char* name, const char* overload,
                  int receiver, bool factory) {
    ID id = rb_intern(ruby);
    bool instance = receiver >= 0;
    auto& candidates = (owner == 2 ? symbolic : instance ? methods : registry)[id];
    if (candidates.empty()) {
        if (owner == 2)
            rb_define_singleton_method(mod, ruby, RUBY_METHOD_FUNC((dispatch<false, true>)), -1);
        else if (instance)
            rb_define_method(tensor_class, ruby, RUBY_METHOD_FUNC(dispatch<true>), -1);
        else
            rb_define_singleton_method(mod, ruby, RUBY_METHOD_FUNC(dispatch<false>), -1);
    }
    auto op = c10::Dispatcher::singleton().findSchemaOrThrow(name, overload);
    if (op.schema().name() == "aten::normal" && op.schema().overload_name() != "float_float")
        factory = false;
    Overload candidate{factory, op, {}, {}, {}};
    const auto& args = op.schema().arguments();
    static const struct { const char *name, *overload, *arg; } dimname_args[] = {
#include "dimnames.inc"
    };
    for (const auto& arg : args) {
        bool dimname = false;
        for (const auto& entry : dimname_args)
            dimname = dimname || (op.schema().name() == entry.name && op.schema().overload_name() == entry.overload &&
                                  arg.name() == entry.arg);
        candidate.dimnames.push_back(dimname);
    }
    // LibTorch 2.8.0: the typed at::resize_out and at::resize_as_out return self,
    // while the boxed kernel returns out. Ruby follows the C++ API.
    auto has = [&](const char* name) {
        return std::any_of(args.begin(), args.end(), [&](const auto& arg) { return arg.name() == name; });
    };
    candidate.options = has("dtype") && has("layout") && has("device") && has("pin_memory");
    candidate.returns_self = op.schema().overload_name() == "out" &&
        (op.schema().name() == "aten::resize" || op.schema().name() == "aten::resize_as");
    // ATen _out puts writable outputs first, _outf follows schema order.
    bool first = !instance && c10::ends_with(std::string_view(ruby), "_out");
    int output = 0;
    int input = first ? std::count_if(args.begin(), args.end(),
        [](const auto& arg) { return arg.is_out(); }) : 0;
    for (size_t i = 0; i < args.size(); ++i) {
        candidate.keys.push_back(rb_intern(args[i].name().c_str()));
        int position = -1;
        if (static_cast<int>(i) != receiver)
            position = first && args[i].is_out() ? output++ : input++;
        candidate.positions.push_back(position);
    }
    candidates.push_back(std::move(candidate));
}

void register_operators(VALUE mod) {
    static const struct {
        const char *ruby, *name, *overload;
        int receiver = -1;
    } specs[] = {
#include "operators.inc"
#include "tensor.inc"
    };
    static const std::string_view factories[] = {
#include "factories.inc"
        // torch:: variable factories of 1.4 (variable_factories.h) whose operators were registered
        // before 1.4: they also accept requires_grad and a TensorOptions object.
        "sparse_bsc_tensor", "sparse_bsr_tensor", "sparse_compressed_tensor",
        "sparse_compressed_tensor_symint", "sparse_coo_tensor", "sparse_csc_tensor", "sparse_csr_tensor",
    };
    for (auto spec : specs) {
        bool factory = spec.receiver < 0 && std::find(std::begin(factories), std::end(factories),
                                                      spec.ruby) != std::end(factories);
        add_overload(mod, spec.receiver >= 0 ? 1 : 0, spec.ruby, spec.name, spec.overload,
                     spec.receiver, factory);
    }
    // Declarations added in 1.4, generated by tools/aten_ops.py.
    static const struct {
        int owner;
        const char *ruby, *name, *overload;
        int receiver;
        bool factory;
    } aten[] = {
#include "aten_ops.inc"
    };
#ifdef RBTORCH_AUDIT
    VALUE audit = rb_define_module_under(mod, "Audit");
    rb_define_singleton_method(audit, "last_overload", RUBY_METHOD_FUNC(audit_last_overload), 0);
    rb_define_singleton_method(audit, "reset", RUBY_METHOD_FUNC(audit_reset), 0);
#endif
    VALUE symint = rb_define_module_under(mod, "Symint");
    for (auto spec : aten)
        add_overload(spec.owner == 2 ? symint : mod, spec.owner, spec.ruby, spec.name, spec.overload,
                     spec.receiver, spec.factory);
}
