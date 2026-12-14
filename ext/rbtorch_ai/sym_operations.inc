// Included inside the private c10_values namespace.
std::vector<c10::SymNode> nodes(VALUE array) {
    if (!RB_TYPE_P(array, T_ARRAY)) throw Mismatch{};
    std::vector<c10::SymNode> result;
    for (long i = 0; i < RARRAY_LEN(array); ++i) result.push_back(Node::get(rb_ary_entry(array, i)));
    return result;
}

VALUE node_unary(VALUE self) {
    return checked([&]() -> VALUE {
        const auto& n = Node::get(self);
        auto op = rb_frame_this_func();
        if (op == rb_intern("int_")) return optional_int(n->int_());
        if (op == rb_intern("bool_")) return truth(n->bool_());
        if (op == rb_intern("maybe_as_int")) return optional_int(n->maybe_as_int());
        if (op == rb_intern("_graph_repr")) return ruby_string(n->_graph_repr());
#define UNARY(name) if (op == rb_intern(#name)) return wrap_node(n->name())
        UNARY(ceil); UNARY(floor); UNARY(neg); UNARY(sym_not); UNARY(clone); UNARY(sym_float);
#undef UNARY
        throw Mismatch{};
    });
}

VALUE node_binary(VALUE self, VALUE arg) {
    return checked([&] {
        const auto& n = Node::get(self);
        auto op = rb_frame_this_func();
        if (op == rb_intern("wrap_int")) return wrap_node(n->wrap_int(integer(arg)));
        if (op == rb_intern("wrap_bool")) return wrap_node(n->wrap_bool(boolean(arg)));
        if (op == rb_intern("wrap_float"))
            return wrap_node(n->wrap_float(argument(arg, c10::FloatType::get()).toDouble()));
        const auto& b = Node::get(arg);
        if (op == rb_intern("mul")) {
            auto coeff = n->is_nested_int() ? n->nested_int_coeff() : b->nested_int_coeff();
            auto factor = n->is_nested_int() ? b->constant_int() : n->constant_int();
            if (coeff && factor) {
                TORCH_CHECK(*factor > 0 && *coeff <= INT64_MAX / *factor, "Invalid nested coefficient");
            }
        }
#define BINARY(name) if (op == rb_intern(#name)) return wrap_node(n->name(b))
        BINARY(add); BINARY(sub); BINARY(mul); BINARY(truediv); BINARY(float_truediv); BINARY(int_truediv);
        BINARY(pow); BINARY(float_pow); BINARY(pow_by_natural); BINARY(floordiv); BINARY(int_floordiv);
        BINARY(mod); BINARY(eq); BINARY(ne); BINARY(gt); BINARY(lt); BINARY(le); BINARY(ge);
        BINARY(sym_min); BINARY(sym_max); BINARY(sym_or); BINARY(sym_and);
#undef BINARY
        throw Mismatch{};
    });
}

VALUE node_shape(VALUE self, VALUE a, VALUE b) {
    return checked([&] {
        const auto& n = Node::get(self);
        auto op = rb_frame_this_func();
        if (op == rb_intern("sym_ite")) return wrap_node(n->sym_ite(Node::get(a), Node::get(b)));
        auto sizes = nodes(a), strides = nodes(b);
        TORCH_CHECK(sizes.size() == strides.size(), "Expected matching sizes and strides");
#define SHAPE(name) if (op == rb_intern(#name)) return wrap_node(n->name(sizes, strides))
        SHAPE(is_contiguous); SHAPE(is_channels_last_contiguous_2d); SHAPE(is_channels_last_contiguous_3d);
        SHAPE(is_channels_last_strides_2d); SHAPE(is_channels_last_strides_3d); SHAPE(is_non_overlapping_and_dense);
#undef SHAPE
        throw Mismatch{};
    });
}

template<class T>
VALUE guarded_bool(T& x, ID op, const char* file, int64_t line) {
#define GUARD(name) if (op == rb_intern(#name)) return truth(x.name(file, line))
    GUARD(guard_bool); GUARD(guard_size_oblivious); GUARD(guard_or_false); GUARD(guard_or_true);
    GUARD(statically_known_true); GUARD(expect_true);
#undef GUARD
    throw Mismatch{};
}

VALUE guard_value(VALUE self, VALUE source, VALUE number) {
    return checked([&]() -> VALUE {
        ID op = rb_frame_this_func();
        auto path = string_arg(source);
        TORCH_CHECK(path.find('\0') == std::string::npos, "Invalid source path");
        const char* file = path.c_str();
        auto line = integer(number);
        if (holds<Int>(self)) {
            const auto& x = Int::get(self);
            if (op == rb_intern("expect_size")) return truth(x.expect_size(file, line));
            return optional_int(x.guard_int(file, line));
        }
        if (holds<Bool>(self)) return guarded_bool(Bool::get(self), op, file, line);
        if (holds<Float>(self)) {
            auto convert = [&] { return DBL2NUM(Float::get(self).guard_float(file, line)); };
            return protect(convert);
        }
        auto& n = *Node::get(self);
        if (op == rb_intern("guard_int")) return optional_int(n.guard_int(file, line));
        if (op == rb_intern("guard_float")) {
            auto convert = [&] { return DBL2NUM(n.guard_float(file, line)); };
            return protect(convert);
        }
        if (op == rb_intern("expect_size")) return truth(n.expect_size(file, line));
        return guarded_bool(n, op, file, line);
    });
}

VALUE sym_wrap(VALUE self, VALUE base) {
    return checked([&] {
        const auto& n = Node::get(base);
        if (holds<Int>(self)) return wrap_node(Int::get(self).wrap_node(n));
        if (holds<Float>(self)) return wrap_node(Float::get(self).wrap_node(n));
        return wrap_node(Bool::get(self).wrap_node(n));
    });
}

VALUE sym_limits(VALUE, VALUE v) {
    return checked([&] { return truth(c10::SymInt::check_range(integer(v))); });
}

VALUE sym_minimum(VALUE) { return LL2NUM(c10::SymInt::min_representable_int()); }

VALUE sym_convert(VALUE self) {
    return checked([&]() -> VALUE {
        ID op = rb_frame_this_func();
        if (holds<Float>(self)) {
            const auto& f = Float::get(self);
            if (op == rb_intern("to_sym_node_impl")) {
                TORCH_CHECK(f.is_symbolic(), "SymFloat has no node");
                return wrap_node(f.toSymNodeImpl());
            }
            TORCH_CHECK(!f.is_symbolic(), "Expected concrete SymFloat");
            return DBL2NUM(f.as_float_unchecked());
        }
        if (holds<Bool>(self)) {
            const auto& b = Bool::get(self);
            TORCH_CHECK(!b.is_heap_allocated(), "Expected inline SymBool");
            return truth(b.as_bool_unchecked());
        }
        const auto& i = Int::get(self);
        if (op == rb_intern("clone")) return Int::create(sym_int, i.clone());
        if (op == rb_intern("to_sym_float")) return Float::create(sym_float, static_cast<c10::SymFloat>(i));
        TORCH_CHECK(!i.is_heap_allocated(), "Expected inline SymInt");
        return LL2NUM(i.as_int_unchecked());
    });
}

void register_sym_operations() {
    for (auto k : {sym_int, sym_float, sym_bool}) rb_define_method(k, "wrap_node", RUBY_METHOD_FUNC(sym_wrap), 1);
    rb_define_singleton_method(sym_int, "check_range", RUBY_METHOD_FUNC(sym_limits), 1);
    rb_define_singleton_method(sym_int, "min_representable_int", RUBY_METHOD_FUNC(sym_minimum), 0);
    for (auto name : {"as_int_unchecked", "clone", "to_sym_float"})
        rb_define_method(sym_int, name, RUBY_METHOD_FUNC(sym_convert), 0);
    rb_define_method(sym_bool, "as_bool_unchecked", RUBY_METHOD_FUNC(sym_convert), 0);
    for (auto name : {"to_sym_node_impl", "as_float_unchecked"})
        rb_define_method(sym_float, name, RUBY_METHOD_FUNC(sym_convert), 0);
    for (auto k : {node_class, sym_bool})
        for (auto name : {"guard_bool", "guard_size_oblivious", "guard_or_false", "guard_or_true",
                          "statically_known_true", "expect_true"})
            rb_define_method(k, name, RUBY_METHOD_FUNC(guard_value), 2);
    for (auto k : {node_class, sym_int})
        for (auto name : {"guard_int", "expect_size"}) rb_define_method(k, name, RUBY_METHOD_FUNC(guard_value), 2);
    for (auto k : {node_class, sym_float})
        rb_define_method(k, "guard_float", RUBY_METHOD_FUNC(guard_value), 2);
    for (auto name : {"int_", "bool_", "maybe_as_int", "_graph_repr", "ceil", "floor", "neg", "sym_not",
                      "clone", "sym_float"})
        rb_define_method(node_class, name, RUBY_METHOD_FUNC(node_unary), 0);
    for (auto name : {"wrap_int", "wrap_bool", "wrap_float", "add", "sub", "mul", "truediv", "float_truediv",
                      "int_truediv", "pow", "float_pow", "pow_by_natural", "floordiv", "int_floordiv", "mod",
                      "eq", "ne", "gt", "lt", "le", "ge", "sym_min", "sym_max", "sym_or", "sym_and"})
        rb_define_method(node_class, name, RUBY_METHOD_FUNC(node_binary), 1);
    for (auto name : {"sym_ite", "is_contiguous", "is_channels_last_contiguous_2d", "is_channels_last_contiguous_3d",
                      "is_channels_last_strides_2d", "is_channels_last_strides_3d", "is_non_overlapping_and_dense"})
        rb_define_method(node_class, name, RUBY_METHOD_FUNC(node_shape), 2);
}
