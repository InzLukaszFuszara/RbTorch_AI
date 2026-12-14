#include <ATen/core/qualified_name.h>
#include <c10/core/AutogradState.h>
#include <c10/util/Bitset.h>
#include "api.hpp"

namespace rbtorch {
namespace value_types { VALUE wrap_type(const c10::TypePtr&); }
namespace shapes {
using namespace c10;
using Symbol = Owned<ShapeSymbol>;
using Shape = Owned<SymbolicShape>;
using Vary = Owned<VaryingShape<int64_t>>;
using Name = Owned<QualifiedName>;
using Bits = Owned<utils::bitset>;
using State = Owned<AutogradState>;
using Descriptor = Owned<TypePtr>;
VALUE symbol, shape, varying, qualified, bits, state;

#define IS(x) (op == rb_intern(#x))
VALUE flag(bool b) { return b ? Qtrue : Qfalse; }
size_t index_of(VALUE index, size_t limit) {
    auto n = integer(index);
    TORCH_CHECK(n >= 0 && static_cast<size_t>(n) < limit, "Index out of range");
    return static_cast<size_t>(n);
}

template<class T, class F> VALUE array(const T& items, F convert) {
    auto make = [] { return rb_ary_new(); };
    VALUE result = protect(make);
    for (const auto& item : items) {
        auto push = [&] { return rb_ary_push(result, convert(item)); };
        protect(push);
    }
    return result;
}

VALUE name_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 0, 2);
    return checked([&] {
        if (!argc) return Name::create(klass);
        if (argc == 2) return Name::create(klass, Name::get(argv[0]), string_arg(argv[1]));
        if (!RB_TYPE_P(argv[0], T_ARRAY)) return Name::create(klass, string_arg(argv[0]));
        std::vector<std::string> atoms;
        for (long i = 0; i < RARRAY_LEN(argv[0]); ++i) atoms.push_back(string_arg(rb_ary_entry(argv[0], i)));
        TORCH_CHECK(!atoms.empty(), "Empty qualified name");
        return Name::create(klass, std::move(atoms));
    });
}

VALUE name_read(VALUE self) {
    return checked([&] {
        auto& n = Name::get(self);
        ID op = rb_frame_this_func();
        if (IS(name)) return ruby_string(n.name());
        if (IS(prefix)) return ruby_string(n.prefix());
        if (IS(atoms)) return array(n.atoms(), ruby_string);
        return ruby_string(n.qualifiedName());
    });
}

VALUE name_compare(VALUE self, VALUE arg) {
    return checked([&] {
        ID op = rb_frame_this_func();
        if (!IS(is_prefix_of) && !rb_typeddata_is_kind_of(arg, &Name::type)) return flag(IS(!=));
        auto& a = Name::get(self);
        auto& b = Name::get(arg);
        return flag(IS(is_prefix_of) ? a.isPrefixOf(b) : IS(==) ? a == b : a != b);
    });
}

VALUE state_new(VALUE klass, VALUE grad, VALUE inference, VALUE forward, VALUE multi) {
    return checked([&] { return State::create(klass, boolean(grad), boolean(inference), boolean(forward), boolean(multi)); });
}
VALUE state_get(VALUE klass) {
    return checked([&] { return State::create(klass, AutogradState::get_tls_state()); });
}
VALUE state_set(VALUE, VALUE value) {
    return checked([&] { AutogradState::set_tls_state(State::get(value)); return Qnil; });
}
VALUE state_read(VALUE self) {
    return checked([&] {
        auto& s = State::get(self);
        ID op = rb_frame_this_func();
        if (IS(get_grad_mode)) return flag(s.get_grad_mode());
        if (IS(get_inference_mode)) return flag(s.get_inference_mode());
        if (IS(get_fw_grad_mode)) return flag(s.get_fw_grad_mode());
        if (IS(get_multithreading_enabled)) return flag(s.get_multithreading_enabled());
        return flag(s.get_view_replay_enabled());
    });
}
VALUE state_write(VALUE self, VALUE value) {
    rb_check_frozen(self);
    return checked([&] {
        auto& s = State::get(self);
        ID op = rb_frame_this_func();
        bool v = boolean(value);
        if (IS(set_grad_mode)) s.set_grad_mode(v);
        else if (IS(set_inference_mode)) s.set_inference_mode(v);
        else if (IS(set_fw_grad_mode)) s.set_fw_grad_mode(v);
        else if (IS(set_multithreading_enabled)) s.set_multithreading_enabled(v);
        else s.set_view_replay_enabled(v);
        return Qnil;
    });
}

VALUE bit_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 0, 1);
    return checked([&] { return argc ? Bits::create(klass, Bits::get(argv[0])) : Bits::create(klass); });
}
VALUE bit_width(VALUE) { return SIZET2NUM(utils::bitset::NUM_BITS()); }
VALUE bit_empty(VALUE self) {
    return checked([&] { return flag(Bits::get(self).is_entirely_unset()); });
}
VALUE bit_access(VALUE self, VALUE arg) {
    ID op = rb_frame_this_func();
    if (!IS(get)) rb_check_frozen(self);
    return checked([&]() -> VALUE {
        auto& b = Bits::get(self);
        if (IS(assign)) { b = Bits::get(arg); return self; }
        auto i = index_of(arg, utils::bitset::NUM_BITS());
        if (IS(get)) return flag(b.get(i));
        if (IS(set)) b.set(i);
        else b.unset(i);
        return Qnil;
    });
}
VALUE bit_each(VALUE self) {
    RETURN_ENUMERATOR(self, 0, nullptr);
    return checked([&] {
        auto copy = Bits::get(self);
        copy.for_each_set_bit([](size_t n) {
            auto yield = [&] { return rb_yield(SIZET2NUM(n)); };
            protect(yield);
        });
        return Qnil;
    });
}

VALUE symbol_new(VALUE klass) {
    return checked([&] {
        ID op = rb_frame_this_func();
        return Symbol::create(klass, IS(new_symbol) ? ShapeSymbol::newSymbol() : ShapeSymbol{});
    });
}
VALUE symbol_size(VALUE klass, VALUE value) {
    return checked([&] { return Symbol::create(klass, ShapeSymbol::fromStaticSize(integer(value))); });
}
VALUE symbol_read(VALUE self) {
    return checked([&]() -> VALUE {
        auto& s = Symbol::get(self);
        ID op = rb_frame_this_func();
        if (IS(is_static)) return flag(s.is_static());
        if (IS(to_s)) { std::ostringstream stream; stream << s; return ruby_string(stream.str()); }
        return LL2NUM(IS(value) ? s.value() : s.static_size());
    });
}
VALUE symbol_compare(VALUE self, VALUE arg) {
    return checked([&] {
        ID op = rb_frame_this_func();
        if (IS(==) && !rb_typeddata_is_kind_of(arg, &Symbol::type)) return Qfalse;
        auto& a = Symbol::get(self);
        auto& b = Symbol::get(arg);
        return flag(IS(<) ? a < b : a == b);
    });
}
std::optional<size_t> rank_arg(VALUE arg) {
    if (NIL_P(arg)) return std::nullopt;
    return index_of(arg, INT32_MAX);
}
VALUE shape_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 0, 1);
    return checked([&] {
        VALUE arg = argc ? argv[0] : Qnil;
        if (!RB_TYPE_P(arg, T_ARRAY)) {
            auto rank = rank_arg(arg);
            return klass == shape ? Shape::create(klass, rank) : Vary::create(klass, rank);
        }
        std::vector<ShapeSymbol> symbols;
        std::vector<std::optional<int64_t>> dims;
        for (long i = 0; i < RARRAY_LEN(arg); ++i) {
            auto value = rb_ary_entry(arg, i);
            if (klass == shape) {
                if (rb_typeddata_is_kind_of(value, &Symbol::type)) symbols.push_back(Symbol::get(value));
                else symbols.push_back(NIL_P(value) ? ShapeSymbol::newSymbol() : ShapeSymbol::fromStaticSize(integer(value)));
            } else dims.push_back(NIL_P(value) ? std::nullopt : std::optional<int64_t>(integer(value)));
        }
        if (klass == shape) return Shape::create(klass, std::move(symbols));
        return Vary::create(klass, std::move(dims));
    });
}

VALUE shape_read(VALUE self) {
    return checked([&]() -> VALUE {
        auto& s = Shape::get(self);
        ID op = rb_frame_this_func();
        if (IS(is_complete)) return flag(s.isComplete());
        if (IS(to_s)) { std::ostringstream stream; stream << s; return ruby_string(stream.str()); }
        if (!s.rank()) return Qnil;
        if (IS(rank)) return SIZET2NUM(*s.rank());
        if (IS(symbolic_dims)) return array(*s.symbolicDims(), flag);
        return array(*s.sizes(), [](ShapeSymbol x) { return Symbol::create(symbol, x); });
    });
}

VALUE shape_query(VALUE self, VALUE arg) {
    return checked([&] {
        const auto& s = Shape::get(self);
        ID op = rb_frame_this_func();
        if (IS(merge)) return Shape::create(shape, s.merge(Shape::get(arg)));
        return Symbol::create(symbol, s.at(index_of(arg, s.rank().value_or(0))));
    });
}
VALUE vary_read(VALUE self) {
    return checked([&]() -> VALUE {
        const auto& v = Vary::get(self);
        ID op = rb_frame_this_func();
        if (IS(is_complete)) return flag(v.isComplete());
        if (IS(to_s)) { std::ostringstream stream; stream << v; return ruby_string(stream.str()); }
        if (!v.size()) return Qnil;
        if (IS(size)) return SIZET2NUM(*v.size());
        if (IS(concrete_sizes)) {
            auto sizes = v.concrete_sizes();
            return sizes ? array(*sizes, [](int64_t n) { return LL2NUM(n); }) : Qnil;
        }
        return array(*v.sizes(), [](auto n) -> VALUE { return n ? LL2NUM(*n) : Qnil; });
    });
}
VALUE vary_query(VALUE self, VALUE arg) {
    return checked([&]() -> VALUE {
        const auto& v = Vary::get(self);
        ID op = rb_frame_this_func();
        if (IS(merge)) return Vary::create(varying, v.merge(Vary::get(arg)));
        if (IS(==)) return flag(rb_typeddata_is_kind_of(arg, &Vary::type) && v == Vary::get(arg));
        auto n = v[index_of(arg, v.size().value_or(0))];
        return n ? LL2NUM(*n) : Qnil;
    });
}

VALUE tensor_read(VALUE self) {
    return checked([&]() -> VALUE {
        auto t = Descriptor::get(self)->expect<TensorType>();
        ID op = rb_frame_this_func();
        if (IS(sizes)) return Vary::create(varying, t->sizes());
        if (IS(strides)) return Vary::create(varying, t->strides());
        if (IS(symbolic_sizes)) return Shape::create(shape, t->symbolic_sizes());
        if (IS(requires_grad_opt)) return t->requiresGrad() ? flag(*t->requiresGrad()) : Qnil;
        if (IS(dimensioned_only)) return value_types::wrap_type(t->dimensionedOnly());
        if (IS(with_undefined)) return value_types::wrap_type(t->withUndefined());
        if (IS(with_possibly_undefined)) return value_types::wrap_type(t->withPossiblyUndefined());
        TORCH_CHECK(t->sizes().concrete_sizes(), "Contiguous layout requires concrete sizes");
        return value_types::wrap_type(t->contiguous());
    });
}
VALUE tensor_change(VALUE self, VALUE arg) {
    return checked([&] {
        auto t = Descriptor::get(self)->expect<TensorType>();
        ID op = rb_frame_this_func();
        if (IS(with_dim)) return value_types::wrap_type(t->withDim(rank_arg(arg)));
        return value_types::wrap_type(t->withSymbolicShapes(Shape::get(arg)));
    });
}
VALUE tensor_inferred(VALUE) {
    return checked([] { return value_types::wrap_type(TensorType::getInferred()); });
}
#undef IS

void register_all(VALUE core) {
#define CLASS(k, name) k = rb_define_class_under(core, name, rb_cObject); rb_global_variable(&k); rb_undef_alloc_func(k)
#define METHODS(k, fn, n, ...) for (auto m : {__VA_ARGS__}) rb_define_method(k, m, RUBY_METHOD_FUNC(fn), n)
#define FACTORY(k, fn, n, ...) for (auto m : {__VA_ARGS__}) rb_define_singleton_method(k, m, RUBY_METHOD_FUNC(fn), n)
    CLASS(qualified, "QualifiedName");
    FACTORY(qualified, name_new, -1, "new");
    METHODS(qualified, name_read, 0, "name", "prefix", "atoms", "qualified_name");
    METHODS(qualified, name_compare, 1, "is_prefix_of", "==", "!=");
    CLASS(state, "AutogradState");
    FACTORY(state, state_new, 4, "new");
    FACTORY(state, state_get, 0, "get_tls_state");
    FACTORY(state, state_set, 1, "set_tls_state");
    METHODS(state, state_read, 0, "get_grad_mode", "get_fw_grad_mode", "get_inference_mode",
            "get_multithreading_enabled", "get_view_replay_enabled");
    METHODS(state, state_write, 1, "set_grad_mode", "set_fw_grad_mode", "set_inference_mode",
            "set_multithreading_enabled", "set_view_replay_enabled");
    CLASS(bits, "Bitset");
    FACTORY(bits, bit_new, -1, "new");
    FACTORY(bits, bit_width, 0, "num_bits");
    METHODS(bits, bit_empty, 0, "is_entirely_unset");
    METHODS(bits, bit_access, 1, "get", "assign", "set", "unset");
    METHODS(bits, bit_each, 0, "for_each_set_bit");
    CLASS(symbol, "ShapeSymbol");
    FACTORY(symbol, symbol_new, 0, "new", "new_symbol");
    FACTORY(symbol, symbol_size, 1, "from_static_size");
    METHODS(symbol, symbol_read, 0, "static_size", "value", "is_static", "to_s");
    METHODS(symbol, symbol_compare, 1, "<", "==");
    CLASS(shape, "SymbolicShape");
    FACTORY(shape, shape_new, -1, "new");
    METHODS(shape, shape_read, 0, "rank", "is_complete", "symbolic_dims", "sizes", "to_s");
    METHODS(shape, shape_query, 1, "merge", "at", "[]");
    CLASS(varying, "VaryingShape");
    FACTORY(varying, shape_new, -1, "new");
    METHODS(varying, vary_read, 0, "size", "is_complete", "sizes", "concrete_sizes", "to_s");
    METHODS(varying, vary_query, 1, "merge", "==", "[]");
    VALUE tensor = rb_const_get(core, rb_intern("TensorType"));
    FACTORY(tensor, tensor_inferred, 0, "get_inferred");
    METHODS(tensor, tensor_read, 0, "sizes", "strides", "symbolic_sizes", "requires_grad_opt",
            "dimensioned_only", "with_undefined", "with_possibly_undefined", "contiguous");
    METHODS(tensor, tensor_change, 1, "with_dim", "with_symbolic_shapes");
#undef FACTORY
#undef METHODS
#undef CLASS
}
}
}
