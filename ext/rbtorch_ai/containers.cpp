#include "api.hpp"

namespace rbtorch {
namespace value_types {
VALUE wrap_type(const c10::TypePtr&);
}

namespace containers {
using List = Owned<c10::impl::GenericList>;
using Dict = Owned<c10::impl::GenericDict>;
using Type = Owned<c10::TypePtr>;
using Box = c10::IValue;
VALUE list_class, dict_class, entry_class;

struct Entry {
    c10::impl::GenericDict dict;
    Box key;
};
using Item = Owned<Entry>;

bool native(VALUE obj, Box& out) {
    if (rb_typeddata_is_kind_of(obj, &List::type)) out = List::get(obj);
    else if (rb_typeddata_is_kind_of(obj, &Dict::type)) out = Dict::get(obj);
    else return false;
    return true;
}

VALUE read_box(const Box& box) {
    auto convert = [&] { return unpack(box); };
    return protect(convert);
}

// Intrusive references cannot collect cycles. Reject back edges before mutation.
void reject_cycle(const Box& root, const Box& item, unsigned depth = 0) {
    TORCH_CHECK(depth < 64, "Excessive container nesting");
    if (item.isAwait()) {
        auto a = item.toAwait();
        TORCH_CHECK(!root.isAwait() || root.toAwait() != a, "Cyclic await");
        for (const auto& arg : a->args()) reject_cycle(root, arg, depth + 1);
        if (a->completed()) reject_cycle(root, a->value(), depth + 1);
    } else if (item.isFuture()) {
        auto f = item.toFuture();
        TORCH_CHECK(!root.isFuture() || root.toFuture() != f, "Cyclic future");
        if (f->hasValue()) reject_cycle(root, f->constValue(), depth + 1);
    } else if (item.isList()) {
        TORCH_CHECK(!root.isAliasOf(item), "Cyclic list");
        for (const auto& v : item.toListRef()) reject_cycle(root, v, depth + 1);
    } else if (item.isGenericDict()) {
        TORCH_CHECK(!root.isAliasOf(item), "Cyclic dictionary");
        for (const auto& v : item.toGenericDict()) reject_cycle(root, v.value(), depth + 1);
    } else if (item.isTuple()) {
        for (const auto& v : item.toTupleRef().elements()) reject_cycle(root, v, depth + 1);
    }
}

Box convert(const Box& root, VALUE value, const c10::TypePtr& type) {
    auto item = argument(value, type);
    TORCH_CHECK(item.type()->isSubtypeOf(*type), "Value does not match declared element type");
    reject_cycle(root, item);
    return item;
}

size_t count(VALUE n) {
    auto v = integer(n);
    TORCH_CHECK(v >= 0, "Negative size or index");
    return static_cast<size_t>(v);
}

VALUE list_new(VALUE klass, VALUE type) {
    return checked([&] {
        if (rb_typeddata_is_kind_of(type, &List::type)) return List::create(klass, List::get(type));
        return List::create(klass, Type::get(type));
    });
}

VALUE list_read(VALUE self) {
    return checked([&]() -> VALUE {
        const auto& list = List::get(self);
        auto op = rb_frame_this_func();
        if (op == rb_intern("size")) return SIZET2NUM(list.size());
        if (op == rb_intern("empty")) return list.empty() ? Qtrue : Qfalse;
        if (op == rb_intern("element_type")) return value_types::wrap_type(list.elementType());
        if (op == rb_intern("use_count")) return SIZET2NUM(list.use_count());
        if (op == rb_intern("copy")) return List::create(list_class, list.copy());
        return read_box(list);
    });
}

VALUE list_get(VALUE self, VALUE index) {
    return checked([&] {
        auto& list = List::get(self);
        auto i = count(index);
        TORCH_CHECK(i < list.size(), "List index out of bounds");
        return read_box(list.get(i));
    });
}

VALUE list_is(VALUE self, VALUE other) {
    return checked([&] { return List::get(self).is(List::get(other)) ? Qtrue : Qfalse; });
}

// GenericList stores IValues. Reproduce T{} for concrete primitive lists.
Box default_element(const c10::TypePtr& type) {
    using Kind = c10::TypeKind;
    switch (type->kind()) {
        case Kind::IntType: return int64_t{0};
        case Kind::FloatType: return 0.0;
        case Kind::BoolType: return false;
        case Kind::StringType: return std::string{};
        case Kind::ComplexType: return c10::complex<double>{};
        default:
            if (c10::NoneType::get()->isSubtypeOf(*type)) return Box{};
            throw Mismatch{};
    }
}

VALUE list_position(int argc, VALUE* argv, VALUE self) {
    rb_check_frozen(self);
    ID op = rb_frame_this_func();
    bool erase = op == rb_intern("erase"), extract = op == rb_intern("extract");
    rb_check_arity(argc, erase || extract ? 1 : 2, extract ? 1 : 2);
    return checked([&]() -> VALUE {
        auto& list = List::get(self);
        size_t i = count(argv[0]);
        TORCH_CHECK(i <= list.size(), "Invalid list position");
        if (erase) {
            auto end = argc == 2 ? count(argv[1]) : i + 1;
            TORCH_CHECK(i <= end && end <= list.size(), "Invalid erase range");
            list.erase(list.begin() + i, list.begin() + end);
        } else if (extract) {
            TORCH_CHECK(i < list.size(), "Invalid extraction index");
            Box replacement = default_element(list.elementType());
            Box value = list.extract(i);
            list.set(i, std::move(replacement));
            return read_box(value);
        } else {
            auto v = convert(list, argv[1], list.elementType());
            if (op == rb_intern("emplace")) list.emplace(list.begin() + i, std::move(v));
            else list.insert(list.begin() + i, std::move(v));
        }
        return SIZET2NUM(i);
    });
}

VALUE list_write(int argc, VALUE* argv, VALUE self) {
    rb_check_frozen(self);
    ID op = rb_frame_this_func();
    int required = op == rb_intern("clear") || op == rb_intern("pop_back") ? 0 :
                   op == rb_intern("set") || op == rb_intern("resize") ? 2 : 1;
    rb_check_arity(argc, op == rb_intern("resize") ? 1 : required, required);
    return checked([&] {
        auto& list = List::get(self);
        if (op == rb_intern("resize") && argc == 1) {
            size_t n = count(argv[0]);
            if (n <= list.size()) list.resize(n);
            else list.resize(n, default_element(list.elementType()));
        } else if (op == rb_intern("clear")) list.clear();
        else if (op == rb_intern("pop_back")) {
            TORCH_CHECK(!list.empty(), "Empty list");
            list.pop_back();
        } else if (op == rb_intern("reserve")) list.reserve(count(argv[0]));
        else if (op == rb_intern("append")) {
            auto& src = List::get(argv[0]);
            if (*list.elementType() != *src.elementType()) throw Mismatch{};
            auto copy = src.copy();
            for (const auto& item : Box(copy).toListRef()) reject_cycle(list, item);
            list.append(std::move(copy));
        } else {
            auto v = convert(list, argv[argc - 1], list.elementType());
            if (op == rb_intern("resize")) list.resize(count(argv[0]), v);
            else if (op == rb_intern("set")) {
                auto i = count(argv[0]);
                TORCH_CHECK(i < list.size(), "List index out of bounds");
                list.set(i, std::move(v));
            } else if (op == rb_intern("emplace_back")) list.emplace_back(std::move(v));
            else list.push_back(std::move(v));
        }
        return Qnil;
    });
}

VALUE dict_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 1, 2);
    return checked([&] {
        if (argc == 1) return Dict::create(klass, Dict::get(argv[0]));
        auto type = c10::DictType::create(Type::get(argv[0]), Type::get(argv[1]));
        return Dict::create(klass, type->getKeyType(), type->getValueType());
    });
}

VALUE dict_read(VALUE self) {
    return checked([&]() -> VALUE {
        const auto& dict = Dict::get(self);
        auto op = rb_frame_this_func();
        if (op == rb_intern("size")) return SIZET2NUM(dict.size());
        if (op == rb_intern("empty")) return dict.empty() ? Qtrue : Qfalse;
        if (op == rb_intern("key_type")) return value_types::wrap_type(dict.keyType());
        if (op == rb_intern("value_type")) return value_types::wrap_type(dict.valueType());
        return Dict::create(dict_class, dict.copy());
    });
}

Box key_for(const c10::impl::GenericDict& dict, VALUE key) {
    auto k = argument(key, dict.keyType());
    if (!k.isString() && !k.isInt() && !k.isDouble() && !k.isBool() && !k.isTensor() &&
        !k.isDevice() && !k.isComplexDouble()) throw Mismatch{};
    return k;
}

VALUE dict_lookup(VALUE self, VALUE value) {
    return checked([&]() -> VALUE {
        const auto& dict = Dict::get(self);
        auto op = rb_frame_this_func();
        if (op == rb_intern("is")) return dict.is(Dict::get(value)) ? Qtrue : Qfalse;
        auto key = key_for(dict, value);
        if (op == rb_intern("contains")) return dict.contains(key) ? Qtrue : Qfalse;
        if (op == rb_intern("find"))
            return dict.contains(key) ? Item::create(entry_class, Entry{dict, key}) : Qnil;
        return read_box(dict.at(key));
    });
}

VALUE entry_read(VALUE self) {
    return checked([&] {
        const auto& item = Item::get(self);
        return read_box(rb_frame_this_func() == rb_intern("key") ? item.key : item.dict.at(item.key));
    });
}

VALUE dict_write(int argc, VALUE* argv, VALUE self) {
    rb_check_frozen(self);
    auto op = rb_frame_this_func();
    int required = op == rb_intern("clear") ? 0 : op == rb_intern("reserve") || op == rb_intern("erase") ? 1 : 2;
    rb_check_arity(argc, required, required);
    return checked([&]() -> VALUE {
        auto& dict = Dict::get(self);
        if (op == rb_intern("clear")) dict.clear();
        else if (op == rb_intern("reserve")) dict.reserve(count(argv[0]));
        else {
            auto key = key_for(dict, argv[0]);
            if (op == rb_intern("erase")) return SIZET2NUM(dict.erase(key));
            auto v = convert(dict, argv[1], dict.valueType());
            bool inserted = op == rb_intern("insert") ? dict.insert(key, v).second :
                                                      dict.insert_or_assign(key, v).second;
            VALUE entry = Item::create(entry_class, Entry{dict, key});
            auto pair = [&] { return rb_ary_new_from_args(2, entry, inserted ? Qtrue : Qfalse); };
            return protect(pair);
        }
        return Qnil;
    });
}

void register_all(VALUE core) {
    list_class = rb_define_class_under(core, "List", rb_cObject);
    dict_class = rb_define_class_under(core, "Dict", rb_cObject);
    entry_class = rb_define_class_under(core, "DictEntryRef", rb_cObject);
    for (auto ptr : {&list_class, &dict_class, &entry_class}) {
        rb_global_variable(ptr);
        rb_undef_alloc_func(*ptr);
    }
    rb_define_singleton_method(list_class, "new", RUBY_METHOD_FUNC(list_new), 1);
    rb_define_method(list_class, "is", RUBY_METHOD_FUNC(list_is), 1);
    for (auto name : {"get", "[]"}) rb_define_method(list_class, name, RUBY_METHOD_FUNC(list_get), 1);
    for (auto name : {"size", "empty", "copy", "use_count", "element_type", "vec"})
        rb_define_method(list_class, name, RUBY_METHOD_FUNC(list_read), 0);
    for (auto name : {"insert", "emplace", "erase", "extract"})
        rb_define_method(list_class, name, RUBY_METHOD_FUNC(list_position), -1);
    for (auto name : {"emplace_back", "clear", "pop_back", "reserve", "append", "set", "resize", "push_back"})
        rb_define_method(list_class, name, RUBY_METHOD_FUNC(list_write), -1);
    rb_define_singleton_method(dict_class, "new", RUBY_METHOD_FUNC(dict_new), -1);
    for (auto name : {"size", "empty", "copy", "key_type", "value_type"})
        rb_define_method(dict_class, name, RUBY_METHOD_FUNC(dict_read), 0);
    for (auto name : {"is", "at", "contains", "find"})
        rb_define_method(dict_class, name, RUBY_METHOD_FUNC(dict_lookup), 1);
    for (auto name : {"clear", "erase", "reserve", "insert", "insert_or_assign"})
        rb_define_method(dict_class, name, RUBY_METHOD_FUNC(dict_write), -1);
    for (auto name : {"key", "value"}) rb_define_method(entry_class, name, RUBY_METHOD_FUNC(entry_read), 0);
}
}
}
