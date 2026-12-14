#include <algorithm>
#include "api.hpp"

namespace rbtorch {
c10::Stream stream_value(VALUE);
VALUE wrap_stream_as(c10::Stream, VALUE);
extern VALUE device_class, scalar_class, half_class;

namespace {
using Box = c10::IValue;
using Value = Owned<Box>;
using Int = Owned<c10::SymInt>;
using Float = Owned<c10::SymFloat>;
using Bool = Owned<c10::SymBool>;
VALUE ivalue, sym_int, sym_float, sym_bool, stream;

VALUE truth(bool v) { return v ? Qtrue : Qfalse; }

template<class T>
bool holds(VALUE obj) {
    return rb_typeddata_is_kind_of(obj, &T::type);
}

struct Depth {
    static thread_local unsigned level;
    Depth() {
        TORCH_CHECK(level < 64, "Cyclic or excessively nested IValue");
        ++level;
    }
    ~Depth() { --level; }
};
thread_local unsigned Depth::level = 0;

Box infer(VALUE obj);

c10::TypePtr common_type(const std::vector<Box>& items) {
    if (items.empty()) return c10::AnyType::get();
    // Tensor IValue types may carry sizes and strides. Tensor[] uses the generic type.
    if (std::all_of(items.begin(), items.end(), [](const Box& b) { return b.isTensor(); }))
        return c10::TensorType::get();
    auto type = items.front().type();
    for (const auto& item : items)
        if (*item.type() != *type) return c10::AnyType::get();
    return type;
}

Box sequence(VALUE obj, bool tuple, const c10::TupleTypePtr& schema = nullptr) {
    if (!RB_TYPE_P(obj, T_ARRAY)) throw Mismatch{};
    auto n = RARRAY_LEN(obj);
    if (schema && schema->elements().size() != static_cast<size_t>(n)) throw Mismatch{};
    std::vector<Box> items;
    for (long i = 0; i < n; ++i) {
        auto item = rb_ary_entry(obj, i);
        items.push_back(schema ? argument(item, schema->elements()[i]) : infer(item));
    }
    if (schema) return c10::ivalue::Tuple::createNamed(std::move(items), schema);
    if (tuple) return c10::ivalue::Tuple::create(std::move(items));
    c10::impl::GenericList list(common_type(items));
    for (auto& item : items) list.push_back(std::move(item));
    return list;
}

int collect_pair(VALUE key, VALUE value, VALUE pairs) {
    rb_ary_push(pairs, key);
    rb_ary_push(pairs, value);
    return ST_CONTINUE;
}

Box dictionary(VALUE obj, const c10::DictTypePtr& schema = nullptr) {
    if (!RB_TYPE_P(obj, T_HASH)) throw Mismatch{};
    auto snapshot = [&] {
        VALUE pairs = rb_ary_new();
        rb_hash_foreach(obj, collect_pair, pairs);
        return pairs;
    };
    VALUE pairs = protect(snapshot);
    std::vector<Box> keys, values;
    for (long i = 0; i < RARRAY_LEN(pairs); i += 2) {
        VALUE key = rb_ary_entry(pairs, i), value = rb_ary_entry(pairs, i + 1);
        keys.push_back(schema ? argument(key, schema->getKeyType()) : infer(key));
        values.push_back(schema ? argument(value, schema->getValueType()) : infer(value));
    }
    auto key_type = schema ? schema->getKeyType() : common_type(keys);
    if (!keys.empty() && key_type->kind() == c10::TypeKind::AnyType) throw Mismatch{};
    c10::impl::GenericDict dict(key_type, schema ? schema->getValueType() : common_type(values));
    for (size_t i = 0; i < keys.size(); ++i) {
        const auto& k = keys[i];
        if (!k.isString() && !k.isInt() && !k.isBool() && !k.isDouble() && !k.isTensor())
            throw Mismatch{};
        if (!dict.insert(k, values[i]).second) throw Mismatch{};
    }
    return dict;
}
}

bool symbolic_value(VALUE obj) {
    return holds<Int>(obj) || holds<Float>(obj) || holds<Bool>(obj);
}

Box unbox_symbolic(VALUE obj) {
    if (holds<Int>(obj)) return Int::get(obj);
    if (holds<Float>(obj)) return Float::get(obj);
    return Bool::get(obj);
}

VALUE unpack_stream_box(const Box& box) {
    return wrap_stream_as(box.toStream(), stream);
}

namespace {
Box infer(VALUE obj) {
    Depth depth;
    if (NIL_P(obj)) return {};
    if (holds<Value>(obj)) return Value::get(obj);
    if (symbolic_value(obj)) return unbox_symbolic(obj);
    if (RB_TYPE_P(obj, T_ARRAY)) return sequence(obj, false);
    if (RB_TYPE_P(obj, T_HASH)) return dictionary(obj);
    if (RB_TYPE_P(obj, T_STRING)) return string_arg(obj);
    if (rb_typeddata_is_kind_of(obj, &type_descriptor)) return require_tensor(obj);
    if (holds<Owned<c10::Storage>>(obj)) return Owned<c10::Storage>::get(obj);
    if (holds<Owned<at::Generator>>(obj)) return Owned<at::Generator>::get(obj);
    if (rb_obj_is_kind_of(obj, device_class)) return as_device(obj);
    if (rb_obj_is_kind_of(obj, stream)) return stream_value(obj);
    if (RB_INTEGER_TYPE_P(obj) || RB_FLOAT_TYPE_P(obj) || RB_TYPE_P(obj, T_COMPLEX) ||
        obj == Qtrue || obj == Qfalse || rb_obj_is_kind_of(obj, scalar_class) ||
        rb_obj_is_kind_of(obj, half_class)) return argument(obj, c10::NumberType::get());
    throw Mismatch{};
}

VALUE box_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 0, 1);
    return checked([&] { return Value::create(klass, argc ? infer(argv[0]) : Box{}); });
}

VALUE tuple_create(VALUE, VALUE items) {
    return checked([&] { return Value::create(ivalue, sequence(items, true)); });
}

VALUE box_compare(VALUE self, VALUE other) {
    return checked([&] {
        auto& a = Value::get(self);
        auto& b = Value::get(other);
        return truth(rb_frame_this_func() == rb_intern("is_alias_of") ? a.isAliasOf(b) : a.isSameIdentity(b));
    });
}

VALUE box_read(VALUE self) {
    return checked([&]() -> VALUE {
        const auto& b = Value::get(self);
        ID op = rb_frame_this_func();
        if (op == rb_intern("tag_kind")) return ruby_string(b.tagKind());
        if (op == rb_intern("is_none")) return truth(b.isNone());
        if (op == rb_intern("is_scalar")) return truth(b.isScalar());
        bool valid = false;
#define BOX_KIND(name, test) \
        if (op == rb_intern("is_" #name)) return truth(b.test()); \
        if (op == rb_intern("to_" #name)) valid = b.test()
        BOX_KIND(int, isInt);
        BOX_KIND(double, isDouble);
        BOX_KIND(bool, isBool);
        BOX_KIND(complex_double, isComplexDouble);
        BOX_KIND(string, isString);
        BOX_KIND(list, isList);
        BOX_KIND(int_list, isIntList);
        BOX_KIND(bool_list, isBoolList);
        BOX_KIND(tensor_list, isTensorList);
        BOX_KIND(double_list, isDoubleList);
        BOX_KIND(complex_double_list, isComplexDoubleList);
        BOX_KIND(tuple, isTuple);
        BOX_KIND(generic_dict, isGenericDict);
        BOX_KIND(tensor, isTensor);
        BOX_KIND(storage, isStorage);
        BOX_KIND(generator, isGenerator);
        BOX_KIND(device, isDevice);
        BOX_KIND(stream, isStream);
#undef BOX_KIND
        if (!valid) throw Mismatch{};
        auto convert = [&] { return unpack(b); };
        return protect(convert);
    });
}

VALUE sym_new(VALUE klass, VALUE value) {
    return checked([&] {
        if (klass == sym_int) return Int::create(klass, integer(value));
        if (klass == sym_float) return Float::create(klass, argument(value, c10::FloatType::get()).toDouble());
        if (klass == sym_bool) return Bool::create(klass, boolean(value));
        throw Mismatch{};
    });
}

VALUE sym_read(VALUE self) {
    return checked([&]() -> VALUE {
        ID op = rb_frame_this_func();
        if (holds<Bool>(self)) {
            auto& v = Bool::get(self);
            if (op == rb_intern("has_hint")) return truth(v.has_hint());
            if (op == rb_intern("sym_not")) return Bool::create(sym_bool, v.sym_not());
            return truth(v.expect_bool());
        }
        if (holds<Int>(self)) {
            auto& v = Int::get(self);
            if (op == rb_intern("has_hint")) return truth(v.has_hint());
            if (op == rb_intern("is_symbolic")) return truth(v.is_symbolic());
            return LL2NUM(v.expect_int());
        }
        auto& v = Float::get(self);
        if (op == rb_intern("has_hint")) return truth(v.has_hint());
        if (op == rb_intern("is_symbolic")) return truth(v.is_symbolic());
        return DBL2NUM(v.expect_float());
    });
}

template<class T>
VALUE compare(ID op, const T& a, const T& b) {
    if (op == rb_intern("sym_eq")) return Bool::create(sym_bool, a.sym_eq(b));
    if (op == rb_intern("sym_ne")) return Bool::create(sym_bool, a.sym_ne(b));
    if (op == rb_intern("sym_lt")) return Bool::create(sym_bool, a.sym_lt(b));
    if (op == rb_intern("sym_le")) return Bool::create(sym_bool, a.sym_le(b));
    if (op == rb_intern("sym_gt")) return Bool::create(sym_bool, a.sym_gt(b));
    return Bool::create(sym_bool, a.sym_ge(b));
}

VALUE sym_binary(VALUE self, VALUE other) {
    return checked([&] {
        ID op = rb_frame_this_func();
        if (holds<Int>(self)) return compare(op, Int::get(self), Int::get(other));
        if (holds<Float>(self)) return compare(op, Float::get(self), Float::get(other));
        auto& a = Bool::get(self);
        auto& b = Bool::get(other);
        return Bool::create(sym_bool, op == rb_intern("sym_and") ? a.sym_and(b) : a.sym_or(b));
    });
}

VALUE scalar_read(VALUE self) {
    return checked([&]() -> VALUE {
        auto s = argument(self, c10::NumberType::get()).toScalar();
        ID op = rb_frame_this_func();
        if (op == rb_intern("is_boolean")) return truth(s.isBoolean());
        if (op == rb_intern("is_complex")) return truth(s.isComplex());
        if (op == rb_intern("is_symbolic")) return truth(s.isSymbolic());
        if (op == rb_intern("to_bool")) return truth(s.toBool());
        if (op == rb_intern("to_long")) return LL2NUM(s.toLong());
        if (op == rb_intern("to_double")) return DBL2NUM(s.toDouble());
        if (op == rb_intern("to_complex_double")) {
            auto z = s.toComplexDouble();
            auto convert = [&] { return rb_complex_new(DBL2NUM(z.real()), DBL2NUM(z.imag())); };
            return protect(convert);
        }
        auto result = op == rb_intern("conj") ? s.conj() : op == rb_intern("log") ? s.log() : -s;
        auto convert = [&] { return rb_funcall(scalar_class, rb_intern("new"), 1, unpack(Box(result))); };
        return protect(convert);
    });
}
}

Box nested_argument(VALUE obj, const c10::TypePtr& type) {
    if (holds<Value>(obj)) {
        auto& v = Value::get(obj);
        if (!v.type()->isSubtypeOf(*type)) throw Mismatch{};
        return v;
    }
    Depth depth;
    if (auto t = type->cast<c10::TupleType>()) return sequence(obj, true, t);
    if (auto t = type->cast<c10::DictType>()) return dictionary(obj, t);
    return infer(obj);
}

void register_c10(VALUE, VALUE core) {
    stream = rb_const_get(core, rb_intern("Stream"));
    ivalue = rb_define_class_under(core, "IValue", rb_cObject);
    rb_undef_alloc_func(ivalue);
    rb_define_singleton_method(ivalue, "new", RUBY_METHOD_FUNC(box_new), -1);
    VALUE tuple = rb_define_class_under(core, "Tuple", rb_cObject);
    rb_undef_alloc_func(tuple);
    rb_define_singleton_method(tuple, "create", RUBY_METHOD_FUNC(tuple_create), 1);
    for (auto name : {"is_alias_of", "is_same_identity"})
        rb_define_method(ivalue, name, RUBY_METHOD_FUNC(box_compare), 1);
    for (auto name : {"tag_kind", "is_none", "is_scalar"})
        rb_define_method(ivalue, name, RUBY_METHOD_FUNC(box_read), 0);
    for (auto kind : {"int", "double", "bool", "complex_double", "string", "list", "tuple",
                      "int_list", "double_list", "bool_list", "tensor_list", "complex_double_list",
                      "generic_dict", "tensor", "storage", "generator", "device", "stream"})
        for (auto prefix : {"is_", "to_"})
            rb_define_method(ivalue, (std::string(prefix) + kind).c_str(), RUBY_METHOD_FUNC(box_read), 0);
    sym_int = rb_define_class_under(core, "SymInt", rb_cObject);
    sym_float = rb_define_class_under(core, "SymFloat", rb_cObject);
    sym_bool = rb_define_class_under(core, "SymBool", rb_cObject);
    for (auto ptr : {&ivalue, &stream, &sym_int, &sym_float, &sym_bool}) rb_global_variable(ptr);
    for (auto klass : {sym_int, sym_float, sym_bool}) {
        rb_undef_alloc_func(klass);
        rb_define_singleton_method(klass, "new", RUBY_METHOD_FUNC(sym_new), 1);
        rb_define_method(klass, "has_hint", RUBY_METHOD_FUNC(sym_read), 0);
    }
    rb_define_method(sym_int, "expect_int", RUBY_METHOD_FUNC(sym_read), 0);
    rb_define_method(sym_float, "expect_float", RUBY_METHOD_FUNC(sym_read), 0);
    rb_define_method(sym_bool, "expect_bool", RUBY_METHOD_FUNC(sym_read), 0);
    rb_define_method(sym_bool, "sym_not", RUBY_METHOD_FUNC(sym_read), 0);
    for (auto name : {"sym_and", "sym_or"})
        rb_define_method(sym_bool, name, RUBY_METHOD_FUNC(sym_binary), 1);
    for (auto klass : {sym_int, sym_float}) {
        rb_define_method(klass, "is_symbolic", RUBY_METHOD_FUNC(sym_read), 0);
        for (auto name : {"sym_eq", "sym_ne", "sym_lt", "sym_le", "sym_gt", "sym_ge"})
            rb_define_method(klass, name, RUBY_METHOD_FUNC(sym_binary), 1);
    }
    for (auto name : {"is_boolean", "is_complex", "is_symbolic", "to_bool", "to_long", "to_double",
                      "to_complex_double", "conj", "log", "-@"})
        rb_define_method(scalar_class, name, RUBY_METHOD_FUNC(scalar_read), 0);
}
}
