#include <algorithm>
#include <ATen/core/NestedIntSymNodeImpl.h>
#include "api.hpp"

namespace rbtorch {
c10::Scalar concrete_scalar(VALUE);
c10::Stream stream_value(VALUE);
VALUE wrap_stream_as(c10::Stream, VALUE);
extern VALUE device_class, scalar_class;
bool reduced_number(VALUE, double&);
namespace numbers { void check_range(ID, int64_t, int64_t); }
namespace lifetime { bool future_box(VALUE, c10::IValue&); }
namespace containers { bool native(VALUE, c10::IValue&); }

namespace {
using Box = c10::IValue;
using Value = Owned<Box>;
using Elements = Owned<c10::ivalue::TupleElements>;
using Text = Owned<c10::intrusive_ptr<c10::ivalue::ConstantString>>;
VALUE elements_class, text_class;


using Int = Owned<c10::SymInt>;
using Float = Owned<c10::SymFloat>;
using Bool = Owned<c10::SymBool>;
VALUE ivalue, sym_int, sym_float, sym_bool, stream;

VALUE truth(bool v) { return v ? Qtrue : Qfalse; }

template<class T>
bool holds(VALUE obj) {
    return rb_typeddata_is_kind_of(obj, &T::type);
}

using Node = Owned<c10::SymNode>;
VALUE node_class, constant_class, nested_class;

VALUE wrap_node(c10::SymNode node) {
    TORCH_CHECK(node, "Missing SymNode");
    auto klass = node->is_nested_int() ? nested_class : node->is_constant() ? constant_class : node_class;
    return Node::create(klass, std::move(node));
}

VALUE constant_new(VALUE, VALUE value) {
    return checked([&] {
        if (value == Qtrue || value == Qfalse)
            return wrap_node(c10::make_intrusive<c10::ConstantSymNodeImpl<bool>>(boolean(value)));
        return wrap_node(c10::make_intrusive<c10::ConstantSymNodeImpl<int64_t>>(integer(value)));
    });
}

VALUE nested_new(VALUE, VALUE id, VALUE coeff) {
    return checked([&] {
        auto n = integer(coeff);
        TORCH_CHECK(n > 0, "Expected a positive nested dimension coefficient");
        return wrap_node(c10::make_intrusive<c10::NestedIntSymNodeImpl>(integer(id), n));
    });
}

VALUE optional_int(std::optional<int64_t> v) {
    if (!v) return Qnil;
    auto convert = [&] { return LL2NUM(*v); };
    return protect(convert);
}

VALUE node_read(VALUE self) {
    return checked([&]() -> VALUE {
        const auto& node = Node::get(self);
        ID op = rb_frame_this_func();
        if (op == rb_intern("str")) return ruby_string(node->str());
        if (op == rb_intern("constant_int")) return optional_int(node->constant_int());
        if (op == rb_intern("nested_int")) return optional_int(node->nested_int());
        if (op == rb_intern("nested_int_coeff")) return optional_int(node->nested_int_coeff());
        if (op == rb_intern("constant_bool")) {
            auto v = node->constant_bool();
            return v ? truth(*v) : Qnil;
        }
        if (op == rb_intern("is_bool")) return truth(node->is_bool());
        if (op == rb_intern("is_int")) return truth(node->is_int());
        if (op == rb_intern("is_float")) return truth(node->is_float());
        if (op == rb_intern("is_nested_int")) return truth(node->is_nested_int());
        if (op == rb_intern("is_constant")) return truth(node->is_constant());
        if (op == rb_intern("is_symbolic")) return truth(node->is_symbolic());
        return truth(node->has_hint());
    });
}

VALUE wrap_integer(VALUE self, VALUE value) {
    return checked([&] { return wrap_node(Node::get(self)->wrap_int(integer(value))); });
}

void register_nodes(VALUE core) {
    node_class = rb_define_class_under(core, "SymNodeImpl", rb_cObject);
    rb_undef_alloc_func(node_class);
    constant_class = rb_define_class_under(core, "ConstantSymNodeImpl", node_class);
    nested_class = rb_define_class_under(core, "NestedIntSymNodeImpl", node_class);
    for (auto ptr : {&node_class, &constant_class, &nested_class}) rb_global_variable(ptr);
    rb_define_singleton_method(constant_class, "new", RUBY_METHOD_FUNC(constant_new), 1);
    rb_define_singleton_method(nested_class, "new", RUBY_METHOD_FUNC(nested_new), 2);
    rb_define_method(nested_class, "wrap_int", RUBY_METHOD_FUNC(wrap_integer), 1);
    for (auto name : {"str", "constant_int", "constant_bool", "nested_int", "nested_int_coeff",
                      "is_bool", "is_int", "is_float", "is_nested_int", "is_constant", "is_symbolic", "has_hint"})
        rb_define_method(node_class, name, RUBY_METHOD_FUNC(node_read), 0);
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
    if (std::any_of(items.begin(), items.end(), [](const Box& b) { return b.isTensor(); }) &&
        std::all_of(items.begin(), items.end(), [](const Box& b) { return b.isTensor() || b.isNone(); }))
        return c10::getTypePtr<std::optional<at::Tensor>>();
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

VALUE unpack_sym_box(const Box& box) {
    if (box.isSymInt()) return Int::create(sym_int, box.toSymInt());
    if (box.isSymBool()) return Bool::create(sym_bool, box.toSymBool());
    return Float::create(sym_float, box.toSymFloat());
}

VALUE unpack_stream_box(const Box& box) {
    return wrap_stream_as(box.toStream(), stream);
}

namespace {
Box infer(VALUE obj) {
    Depth depth;
    if (NIL_P(obj)) return {};
    if (holds<Value>(obj)) return Value::get(obj);
    if (holds<Owned<c10::intrusive_ptr<c10::ivalue::Object>>>(obj)) return Owned<c10::intrusive_ptr<c10::ivalue::Object>>::get(obj);
    if (holds<Owned<c10::intrusive_ptr<c10::ivalue::EnumHolder>>>(obj)) return Box(Owned<c10::intrusive_ptr<c10::ivalue::EnumHolder>>::get(obj));
    if (holds<Text>(obj)) return Text::get(obj);
    Box container;
    if (containers::native(obj, container)) return container;
    if (lifetime::future_box(obj, container)) return container;
    if (symbolic_value(obj)) return unbox_symbolic(obj);
    if (RB_TYPE_P(obj, T_ARRAY)) return sequence(obj, false);
    if (RB_TYPE_P(obj, T_HASH)) return dictionary(obj);
    if (RB_TYPE_P(obj, T_STRING)) return string_arg(obj);
    if (rb_typeddata_is_kind_of(obj, &type_descriptor)) return require_tensor(obj);
    if (holds<Owned<c10::Storage>>(obj)) {
        auto& storage=Owned<c10::Storage>::get(obj);
        TORCH_CHECK(storage, "Empty storage");
        return storage;
    }
    if (holds<Owned<at::Generator>>(obj)) return Owned<at::Generator>::get(obj);
    if (rb_obj_is_kind_of(obj, device_class)) return as_device(obj);
    if (rb_obj_is_kind_of(obj, stream)) return stream_value(obj);
    double reduced;
    if (reduced_number(obj, reduced)) return reduced;
    if (RB_INTEGER_TYPE_P(obj) || RB_FLOAT_TYPE_P(obj) || RB_TYPE_P(obj, T_COMPLEX) ||
        obj == Qtrue || obj == Qfalse || rb_obj_is_kind_of(obj, scalar_class)) return argument(obj, c10::NumberType::get());
    throw Mismatch{};
}

VALUE string_create(VALUE klass, VALUE value) {
    return checked([&] {
        return Text::create(klass, c10::ivalue::ConstantString::create(string_arg(value)));
    });
}

VALUE string_read(VALUE self) {
    return checked([&] {
        auto& value = Text::get(self);
        if (rb_frame_this_func() == rb_intern("string_view"))
            return ruby_string(std::string(value->string_view()));
        return ruby_string(value->string());
    });
}

VALUE elements_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 0, 3);
    return checked([&] {
        if (!argc) return Elements::create(klass);
        if (argc == 1) {
            if (holds<Elements>(argv[0])) return Elements::create(klass, Elements::get(argv[0]));
            if (RB_TYPE_P(argv[0], T_ARRAY))
                return Elements::create(klass, sequence(argv[0], true).toTupleRef().elements().vec());
            return Elements::create(klass, infer(argv[0]));
        }
        if (argc == 2) return Elements::create(klass, infer(argv[0]), infer(argv[1]));
        return Elements::create(klass, infer(argv[0]), infer(argv[1]), infer(argv[2]));
    });
}

template<class Items> VALUE boxed_array(const Items& items) {
    auto make = [] { return rb_ary_new(); };
    VALUE result = protect(make);
    for (const auto& item : items) {
        VALUE value = Value::create(ivalue, item);
        auto push = [&] { return rb_ary_push(result, value); };
        protect(push);
    }
    return result;
}

VALUE elements_read(VALUE self) {
    return checked([&]() -> VALUE {
        const auto& items = Elements::get(self);
        auto op = rb_frame_this_func();
        if (op == rb_intern("size")) return SIZET2NUM(items.size());
        if (op == rb_intern("empty")) return truth(items.empty());
        if (op == rb_intern("vec")) return boxed_array(items.vec());
        if (op == rb_intern("hash")) return SIZET2NUM(c10::ivalue::TupleElements::hash(items));
        TORCH_CHECK(!items.empty(), "Empty TupleElements");
        return Value::create(ivalue, items.back());
    });
}

VALUE elements_at(VALUE self, VALUE index) {
    return checked([&] {
        auto& items = Elements::get(self);
        auto i = integer(index);
        TORCH_CHECK(i >= 0 && static_cast<size_t>(i) < items.size(), "Invalid tuple position");
        return Value::create(ivalue, items.at(i));
    });
}

VALUE elements_set(VALUE self, VALUE array) {
    rb_check_frozen(self);
    return checked([&] {
        Elements::get(self).setContents(sequence(array, true).toTupleRef().elements().vec());
        return Qnil;
    });
}

VALUE tuple_named(VALUE, VALUE items, VALUE type) {
    return checked([&] {
        auto schema = Owned<c10::TypePtr>::get(type)->cast<c10::TupleType>();
        if (!schema) throw Mismatch{};
        if (!holds<Elements>(items)) return Value::create(ivalue, sequence(items, true, schema));
        const auto& values = Elements::get(items);
        if (values.size() != schema->elements().size()) throw Mismatch{};
        for (size_t i = 0; i < values.size(); ++i)
            if (!values.at(i).type()->isSubtypeOf(*schema->elements()[i])) throw Mismatch{};
        return Value::create(ivalue, c10::ivalue::Tuple::createNamed(values, schema));
    });
}

VALUE box_extra(VALUE self) {
    return checked([&]() -> VALUE {
        const auto& v = Value::get(self);
        ID op = rb_frame_this_func();
        if (op == rb_intern("repr")) {
            std::ostringstream stream;
            v.repr(stream, [](std::ostream&, const Box&) { return false; });
            return ruby_string(stream.str());
        }
        if (op == rb_intern("get_sub_values")) {
            Box::HashAliasedIValues result;
            v.getSubValues(result);
            return boxed_array(result);
        }
        if (!v.isTuple()) throw Mismatch{};
        if (op == rb_intern("elements")) return Elements::create(elements_class, v.toTupleRef().elements());
        return SIZET2NUM(v.toTupleRef().size());
    });
}

VALUE uninitialized(VALUE klass) {
    return checked([&] { return Value::create(klass, Box::uninitialized()); });
}

VALUE sym_update(VALUE self, VALUE other) {
    rb_check_frozen(self);
    return checked([&] {
        auto& a = Int::get(self);
        auto b = Int::get(other);
        auto x = a.maybe_as_int(), y = b.maybe_as_int();
        ID op = rb_frame_this_func();
        bool add = op == rb_intern("add!"), mul = op == rb_intern("mul!");
        if (x && y) numbers::check_range(rb_intern(add ? "+" : mul ? "*" : "/"), *x, *y);
        if (add) a += b;
        else if (mul) a *= b;
        else a /= b;
        return Qnil;
    });
}

VALUE box_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 0, 1);
    return checked([&] { return Value::create(klass, argc ? infer(argv[0]) : Box{}); });
}

VALUE tuple_create(VALUE, VALUE items) {
    return checked([&] {
        if (holds<Elements>(items)) return Value::create(ivalue, c10::ivalue::Tuple::create(Elements::get(items)));
        return Value::create(ivalue, sequence(items, true));
    });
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
        if (op == rb_intern("is_await")) return truth(b.isAwait());
        if (op == rb_intern("is_blob")) return truth(b.isBlob());
        if (op == rb_intern("is_capsule")) return truth(b.isCapsule());
        if (op == rb_intern("is_custom_class")) return truth(b.isCustomClass());
        if (op == rb_intern("is_enum")) return truth(b.isEnum());
        if (op == rb_intern("is_future")) return truth(b.isFuture());
        if (op == rb_intern("is_module")) return truth(b.isModule());
        if (op == rb_intern("is_object")) return truth(b.isObject());
        if (op == rb_intern("is_ptr_type")) return truth(b.isPtrType());
        if (op == rb_intern("is_py_object")) return truth(b.isPyObject());
        if (op == rb_intern("is_quantizer")) return truth(b.isQuantizer());
        if (op == rb_intern("is_r_ref")) return truth(b.isRRef());
        if (op == rb_intern("is_sym_int")) return truth(b.isSymInt());
        if (op == rb_intern("is_sym_float")) return truth(b.isSymFloat());
        if (op == rb_intern("is_sym_bool")) return truth(b.isSymBool());
        if (op == rb_intern("is_sym_int_list")) return truth(b.isSymIntList());
        if (op == rb_intern("is_optional_tensor_list")) return truth(b.isOptionalTensorList());
        if (op == rb_intern("to_none") && b.isNone()) return ruby_string(b.toNone());
        if (op == rb_intern("to_optional_string_ref") && b.isNone()) return Qnil;
        if (op == rb_intern("to_scalar") && b.isScalar()) {
            auto make = [&] { return rb_funcall(scalar_class, rb_intern("new"), 1, unpack(b)); };
            return protect(make);
        }
        if (op == rb_intern("to_sym_int") && (b.isInt() || b.isSymInt())) return Int::create(sym_int, b.toSymInt());
        if (op == rb_intern("to_sym_bool") && (b.isBool() || b.isSymBool())) return Bool::create(sym_bool, b.toSymBool());
        if (op == rb_intern("to_sym_float") && (b.isDouble() || b.isSymFloat())) return Float::create(sym_float, b.toSymFloat());
        bool valid = false;
        if (op == rb_intern("to_optional_string_ref")) valid = b.isString();
        if (op == rb_intern("to_string_ref")) valid = b.isString();
        if (op == rb_intern("to_string_view")) valid = b.isString();
        if (op == rb_intern("to_list_ref")) valid = b.isList();
        if (op == rb_intern("to_tuple_ref")) valid = b.isTuple();
        if (op == rb_intern("to_optional_tensor_list")) valid = b.isOptionalTensorList();
        if ((op == rb_intern("to_sym_int_list") || op == rb_intern("to_sym_int_vector")) &&
            (b.isIntList() || b.isSymIntList())) {
            auto values = b.toSymIntVector();
            auto convert = [&] {
                VALUE result = rb_ary_new_capa(values.size());
                for (const auto& v : values) rb_ary_push(result, Int::create(sym_int, v));
                return result;
            };
            return protect(convert);
        }
        if (op == rb_intern("to_dim_vector")) valid = b.isIntList();
        if (op == rb_intern("to_int_vector")) valid = b.isIntList();
        if (op == rb_intern("to_double_vector")) valid = b.isDoubleList();
        if (op == rb_intern("to_tensor_vector")) valid = b.isTensorList();
        if (op == rb_intern("to_complex_double_vector")) valid = b.isComplexDoubleList();
        if (op == rb_intern("to_optional_tensor_vector")) valid = b.isOptionalTensorList();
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

#include "sym_operations.inc"

template<class T> VALUE node_ref(VALUE self) {
    return checked([&]() -> VALUE {
        auto& value = Owned<T>::get(self);
        bool has;
        if constexpr (std::is_same_v<T,c10::SymFloat>) has = value.is_symbolic();
        else has = value.is_heap_allocated();
        if (!has) return Qnil;
        if (rb_frame_this_func()==rb_intern("release"))
            return wrap_node(c10::SymNode::reclaim(std::move(value).release()));
        return wrap_node(c10::SymNode::reclaim_copy(value.toSymNodeImplUnowned()));
    });
}
VALUE release_int(VALUE self) {
    return checked([&] { Int::get(self) = c10::SymInt(0); return Qnil; });
}
VALUE set_int(VALUE self,VALUE value) {
    return checked([&] {
        auto n = integer(value);
        auto& target = Int::get(self);
        TORCH_CHECK(n>=0 && !target.is_heap_allocated());
        target.unsafe_set_data(n);
        return Qnil;
    });
}
VALUE cast_node(VALUE self,VALUE v) {
    return checked([&]() -> VALUE {
        auto& node = Node::get(self);
        auto k = string_arg(v);
        c10::SymNode result;
        if (k=="int") { if (dynamic_cast<c10::ConstantSymNodeImpl<int64_t>*>(node.get())) result = node; }
        else if (k=="bool") { if (dynamic_cast<c10::ConstantSymNodeImpl<bool>*>(node.get())) result = node; }
        else if (k=="nested") { if (dynamic_cast<at::NestedIntSymNodeImpl*>(node.get())) result = node; }
        else throw Mismatch{};
        return result ? wrap_node(std::move(result)) : Qnil;
    });
}
VALUE display_node(VALUE self) {
    return checked([&] {
        std::ostringstream s;
        Node::get(self)->operator<<(s);
        return ruby_string(s.str());
    });
}
VALUE elements_view(VALUE k,VALUE view) {
    return checked([&] {
        auto items = rb_iv_get(view,"@values");
        if (!RB_TYPE_P(items,T_ARRAY)) throw Mismatch{};
        auto tuple = sequence(items,true).toTuple();
        auto data = tuple->elements().vec();
        return Elements::create(k,c10::ArrayRef<Box>(data));
    });
}
VALUE sym_new(VALUE klass, VALUE value) {
    return checked([&] {
        if (holds<Node>(value)) {
            const auto& node = Node::get(value);
            if (klass == sym_int && node->is_int()) return Int::create(klass, node);
            if (klass == sym_bool && node->is_bool()) return Bool::create(klass, node);
            if (klass == sym_float && node->is_float()) return Float::create(klass, node);
            throw Mismatch{};
        }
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
            if (op == rb_intern("is_heap_allocated")) return truth(v.is_heap_allocated());
            if (op == rb_intern("maybe_as_bool")) {
                auto b = v.maybe_as_bool();
                return b ? truth(*b) : Qnil;
            }
            if (op == rb_intern("to_sym_node_impl")) {
                TORCH_CHECK(v.is_heap_allocated(), "SymBool has no node");
                return wrap_node(v.toSymNodeImpl());
            }
            if (op == rb_intern("has_hint")) return truth(v.has_hint());
            if (op == rb_intern("sym_not")) return Bool::create(sym_bool, v.sym_not());
            return truth(v.expect_bool());
        }
        if (holds<Int>(self)) {
            auto& v = Int::get(self);
            if (op == rb_intern("is_heap_allocated")) return truth(v.is_heap_allocated());
            if (op == rb_intern("maybe_as_int")) return optional_int(v.maybe_as_int());
            if (op == rb_intern("to_sym_node")) {
                TORCH_CHECK(v.is_heap_allocated(), "SymInt has no node");
                return wrap_node(v.toSymNode());
            }
            if (op == rb_intern("has_hint")) return truth(v.has_hint());
            if (op == rb_intern("is_symbolic")) return truth(v.is_symbolic());
            return LL2NUM(v.expect_int());
        }
        auto& v = Float::get(self);
        if (op == rb_intern("sqrt")) return Float::create(sym_float, v.sqrt());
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
        if (holds<Int>(self)) {
            const auto& a = Int::get(self);
            const auto& b = Int::get(other);
            if (op == rb_intern("is_same")) return truth(a.is_same(b));
            if (op == rb_intern("min")) return Int::create(sym_int, a.min(b));
            if (op == rb_intern("max")) return Int::create(sym_int, a.max(b));
            return compare(op, a, b);
        }
        if (holds<Float>(self)) {
            const auto& a = Float::get(self);
            const auto& b = Float::get(other);
            if (op == rb_intern("min")) return Float::create(sym_float, a.min(b));
            if (op == rb_intern("max")) return Float::create(sym_float, a.max(b));
            if (op == rb_intern("+")) return Float::create(sym_float, a + b);
            if (op == rb_intern("-")) return Float::create(sym_float, a - b);
            if (op == rb_intern("*")) return Float::create(sym_float, a * b);
            if (op == rb_intern("/")) return Float::create(sym_float, a / b);
            return compare(op, a, b);
        }
        auto& a = Bool::get(self);
        auto& b = Bool::get(other);
        return Bool::create(sym_bool, op == rb_intern("sym_and") ? a.sym_and(b) : a.sym_or(b));
    });
}

VALUE scalar_read(VALUE self) {
    return checked([&]() -> VALUE {
        auto s = concrete_scalar(self);
        if (rb_frame_this_func() == rb_intern("data_ptr")) {
            auto holder = rb_iv_get(self,"@scalar_storage");
            if (NIL_P(holder)) {
                holder = Owned<c10::Scalar>::create(rb_cObject,s);
                rb_iv_set(self,"@scalar_storage",holder);
            }
            return ULL2NUM(reinterpret_cast<uintptr_t>(Owned<c10::Scalar>::get(holder).data_ptr()));
        }
        ID op = rb_frame_this_func();
        if (op == rb_intern("is_boolean")) return truth(s.isBoolean());
        if (op == rb_intern("is_complex")) return truth(s.isComplex());
        if (op == rb_intern("is_symbolic")) return truth(s.isSymbolic());
        if (op == rb_intern("to_bool")) return truth(s.toBool());
        if (op == rb_intern("to_long")) return LL2NUM(s.toLong());
        if (op == rb_intern("to_double")) return DBL2NUM(s.toDouble());
        if (op == rb_intern("to_byte")) return INT2NUM(s.toByte());
        if (op == rb_intern("to_char")) return INT2NUM(s.toChar());
        if (op == rb_intern("to_short")) return INT2NUM(s.toShort());
        if (op == rb_intern("to_int")) return INT2NUM(s.toInt());
        if (op == rb_intern("to_uint16")) return UINT2NUM(s.toUInt16());
        if (op == rb_intern("to_uint32")) return UINT2NUM(s.toUInt32());
        if (op == rb_intern("to_uint64")) return ULL2NUM(s.toUInt64());
        if (op == rb_intern("to_float")) return DBL2NUM(static_cast<float>(s.toFloat()));
        if (op == rb_intern("to_half")) return DBL2NUM(static_cast<float>(s.toHalf()));
        if (op == rb_intern("to_bfloat16")) return DBL2NUM(static_cast<float>(s.toBFloat16()));
        if (op == rb_intern("to_float8_e4m3fn")) return DBL2NUM(static_cast<float>(s.toFloat8_e4m3fn()));
        if (op == rb_intern("to_float8_e4m3fnuz")) return DBL2NUM(static_cast<float>(s.toFloat8_e4m3fnuz()));
        if (op == rb_intern("to_float8_e5m2")) return DBL2NUM(static_cast<float>(s.toFloat8_e5m2()));
        if (op == rb_intern("to_float8_e5m2fnuz")) return DBL2NUM(static_cast<float>(s.toFloat8_e5m2fnuz()));
        if (op == rb_intern("to_float8_e8m0fnu")) return DBL2NUM(static_cast<float>(s.toFloat8_e8m0fnu()));
        if (op == rb_intern("is_unsigned")) return truth(s.isUnsigned());
        if (op == rb_intern("is_sym_int")) return truth(s.isSymInt());
        if (op == rb_intern("to_sym_int")) return Int::create(sym_int, s.toSymInt());
        if (op == rb_intern("is_sym_float")) return truth(s.isSymFloat());
        if (op == rb_intern("to_sym_float")) return Float::create(sym_float, s.toSymFloat());
        if (op == rb_intern("is_sym_bool")) return truth(s.isSymBool());
        if (op == rb_intern("to_sym_bool")) return Bool::create(sym_bool, s.toSymBool());
        if (op == rb_intern("type")) {
            if (s.type() == at::kBool) return ID2SYM(rb_intern("bool"));
            if (s.type() == at::kLong) return ID2SYM(rb_intern("int64"));
            if (s.type() == at::kDouble) return ID2SYM(rb_intern("float64"));
            if (s.type() == at::kComplexDouble) return ID2SYM(rb_intern("complex128"));
            throw Mismatch{};
        }
        if (op == rb_intern("to_complex_double") || op == rb_intern("to_complex_float") ||
            op == rb_intern("to_complex_half") || op == rb_intern("to_b_complex32")) {
            auto z = s.toComplexDouble();
            if (op == rb_intern("to_complex_float")) {
                auto f = s.toComplexFloat();
                z = c10::complex<double>(f.real(), f.imag());
            }
            if (op == rb_intern("to_complex_half")) {
                auto h = s.toComplexHalf();
                z = c10::complex<double>(float(h.real()), float(h.imag()));
            }
            if (op == rb_intern("to_b_complex32")) {
                auto b = s.toBComplex32();
                z = c10::complex<double>(float(b.real()), float(b.imag()));
            }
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
    register_nodes(core);
    stream = rb_const_get(core, rb_intern("Stream"));
    ivalue = rb_define_class_under(core, "IValue", rb_cObject);
    rb_undef_alloc_func(ivalue);
    rb_define_singleton_method(ivalue, "new", RUBY_METHOD_FUNC(box_new), -1);
    VALUE tuple = rb_define_class_under(core, "Tuple", rb_cObject);
    rb_undef_alloc_func(tuple);
    rb_define_singleton_method(tuple, "create", RUBY_METHOD_FUNC(tuple_create), 1);
    for (auto name : {"is_alias_of", "is_same_identity"})
        rb_define_method(ivalue, name, RUBY_METHOD_FUNC(box_compare), 1);
    for (auto name : {"is_await", "is_blob", "is_capsule", "is_custom_class",
                      "is_enum", "is_future", "is_module", "is_object",
                      "is_ptr_type", "is_py_object", "is_quantizer", "is_r_ref",
                      "is_sym_int", "is_sym_float", "is_sym_bool", "is_sym_int_list",
                      "is_optional_tensor_list", "to_scalar", "to_none", "to_sym_int",
                      "to_sym_bool", "to_sym_float", "to_optional_string_ref", "to_string_ref",
                      "to_string_view", "to_list_ref", "to_tuple_ref", "to_optional_tensor_list",
                      "to_sym_int_list", "to_dim_vector", "to_int_vector", "to_double_vector",
                      "to_tensor_vector", "to_complex_double_vector", "to_optional_tensor_vector", "to_sym_int_vector"})
        rb_define_method(ivalue, name, RUBY_METHOD_FUNC(box_read), 0);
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
    register_sym_operations();
    for (auto name : {"add!", "mul!", "div!"})
        rb_define_method(sym_int, name, RUBY_METHOD_FUNC(sym_update), 1);
    elements_class = rb_define_class_under(core, "TupleElements", rb_cObject);
    text_class = rb_define_class_under(core, "ConstantString", rb_cObject);
    for (auto ptr : {&elements_class, &text_class}) {
        rb_global_variable(ptr);
        rb_undef_alloc_func(*ptr);
    }
    rb_define_singleton_method(text_class, "create", RUBY_METHOD_FUNC(string_create), 1);
    for (auto name : {"string", "string_view", "to_s"})
        rb_define_method(text_class, name, RUBY_METHOD_FUNC(string_read), 0);
    rb_define_singleton_method(elements_class, "new", RUBY_METHOD_FUNC(elements_new), -1);
    for (auto name : {"size", "empty", "vec", "back", "hash"})
        rb_define_method(elements_class, name, RUBY_METHOD_FUNC(elements_read), 0);
    for (auto name : {"at", "[]"})
        rb_define_method(elements_class, name, RUBY_METHOD_FUNC(elements_at), 1);
    rb_define_method(elements_class, "set_contents", RUBY_METHOD_FUNC(elements_set), 1);
    rb_define_singleton_method(tuple, "create_named", RUBY_METHOD_FUNC(tuple_named), 2);
    rb_define_singleton_method(ivalue, "uninitialized", RUBY_METHOD_FUNC(uninitialized), 0);
    for (auto name : {"get_sub_values", "repr", "elements", "tuple_size"})
        rb_define_method(ivalue, name, RUBY_METHOD_FUNC(box_extra), 0);
    for (auto ptr : {&ivalue, &stream, &sym_int, &sym_float, &sym_bool}) rb_global_variable(ptr);
    for (auto klass : {sym_int, sym_float, sym_bool}) {
        rb_undef_alloc_func(klass);
        rb_define_singleton_method(klass, "new", RUBY_METHOD_FUNC(sym_new), 1);
        rb_define_method(klass, "has_hint", RUBY_METHOD_FUNC(sym_read), 0);
    }
    for (auto name : {"is_heap_allocated", "maybe_as_int", "to_sym_node"})
        rb_define_method(sym_int, name, RUBY_METHOD_FUNC(sym_read), 0);
    for (auto name : {"is_heap_allocated", "maybe_as_bool", "to_sym_node_impl"})
        rb_define_method(sym_bool, name, RUBY_METHOD_FUNC(sym_read), 0);
    for (auto name : {"release","to_sym_node_impl_unowned"}) {
        rb_define_method(sym_int,name,RUBY_METHOD_FUNC(node_ref<c10::SymInt>),0);
        rb_define_method(sym_float,name,RUBY_METHOD_FUNC(node_ref<c10::SymFloat>),0);
        rb_define_method(sym_bool,name,RUBY_METHOD_FUNC(node_ref<c10::SymBool>),0);
    }
    rb_define_method(sym_int,"release_",RUBY_METHOD_FUNC(release_int),0);
    rb_define_method(sym_int,"unsafe_set_data",RUBY_METHOD_FUNC(set_int),1);
    rb_define_method(node_class,"close",RUBY_METHOD_FUNC(Node::close),0);
    rb_define_method(node_class,"dyn_cast",RUBY_METHOD_FUNC(cast_node),1);
    rb_define_method(node_class,"to_string",RUBY_METHOD_FUNC(display_node),0);
    rb_define_singleton_method(elements_class,"from_array_ref",RUBY_METHOD_FUNC(elements_view),1);
    rb_define_method(sym_int, "expect_int", RUBY_METHOD_FUNC(sym_read), 0);
    rb_define_method(sym_float, "expect_float", RUBY_METHOD_FUNC(sym_read), 0);
    rb_define_method(sym_bool, "expect_bool", RUBY_METHOD_FUNC(sym_read), 0);
    rb_define_method(sym_bool, "sym_not", RUBY_METHOD_FUNC(sym_read), 0);
    for (auto name : {"sym_and", "sym_or"})
        rb_define_method(sym_bool, name, RUBY_METHOD_FUNC(sym_binary), 1);
    rb_define_method(sym_int, "is_same", RUBY_METHOD_FUNC(sym_binary), 1);
    rb_define_method(sym_float, "sqrt", RUBY_METHOD_FUNC(sym_read), 0);
    for (auto name : {"+", "-", "*", "/"})
        rb_define_method(sym_float, name, RUBY_METHOD_FUNC(sym_binary), 1);
    for (auto klass : {sym_int, sym_float}) {
        rb_define_method(klass, "is_symbolic", RUBY_METHOD_FUNC(sym_read), 0);
        for (auto name : {"min", "max", "sym_eq", "sym_ne", "sym_lt", "sym_le", "sym_gt", "sym_ge"})
            rb_define_method(klass, name, RUBY_METHOD_FUNC(sym_binary), 1);
    }
    for (auto name : {"to_byte", "to_char", "to_short", "to_int",
                      "to_uint16", "to_uint32", "to_uint64", "to_float",
                      "to_half", "to_bfloat16", "to_float8_e4m3fn", "to_float8_e4m3fnuz",
                      "to_float8_e5m2", "to_float8_e5m2fnuz", "to_float8_e8m0fnu", "is_sym_int",
                      "to_sym_int", "is_sym_float", "to_sym_float", "is_sym_bool",
                      "to_sym_bool", "to_complex_float", "to_complex_half", "to_b_complex32", "is_unsigned", "type",
                      "is_boolean", "is_complex", "is_symbolic", "to_bool", "to_long", "to_double",
                      "to_complex_double", "conj", "log", "-@"})
        rb_define_method(scalar_class, name, RUBY_METHOD_FUNC(scalar_read), 0);
    rb_define_method(scalar_class,"data_ptr",RUBY_METHOD_FUNC(scalar_read),0);
}
}
