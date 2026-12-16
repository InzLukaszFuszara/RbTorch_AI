// Autograd.grad and Autograd.backward run the engine without the GVL (gvl.hpp); custom
// functions, contexts, nodes and hooks are bound in autograd_api.hpp.
namespace ag = torch::autograd;
using Variables = ag::variable_list;

bool boolean(VALUE flag) {
    if (flag != Qtrue && flag != Qfalse) throw Mismatch{};
    return flag == Qtrue;
}

Variables variables(VALUE values, bool nullable = false) {
    if (!RB_TYPE_P(values, T_ARRAY)) throw Mismatch{};
    Variables result;
    for (long i = 0; i < RARRAY_LEN(values); ++i) {
        VALUE value = rb_ary_entry(values, i);
        if (nullable && NIL_P(value)) result.emplace_back();
        else {
            if (!rb_typeddata_is_kind_of(value, &type_descriptor) || !tensor(value).defined())
                throw Mismatch{};
            result.push_back(tensor(value));
        }
    }
    return result;
}

VALUE to_ruby(const Variables& values) {
    auto convert = [&] {
        VALUE result = rb_ary_new();
        for (const auto& value : values)
            rb_ary_push(result, value.defined() ? wrap([&] { return value; }) : Qnil);
        return result;
    };
    return protect(convert);
}

std::optional<bool> retain_graph(VALUE flag) {
    if (NIL_P(flag)) return std::nullopt;
    return boolean(flag);
}

VALUE gradients(VALUE, VALUE ys, VALUE xs, VALUE seeds, VALUE retain, VALUE create, VALUE unused) {
    return checked([&] {
        auto outputs = variables(ys);
        auto inputs = variables(xs);
        auto grads = variables(seeds, true);
        auto keep = retain_graph(retain);
        bool graph = boolean(create), allow = boolean(unused);
        gvl::drain();
        return to_ruby(gvl::engine([&] { return ag::grad(outputs, inputs, grads, keep, graph, allow); }));
    });
}

VALUE backward(VALUE, VALUE ys, VALUE seeds, VALUE retain, VALUE create, VALUE xs) {
    return checked([&] {
        auto outputs = variables(ys);
        auto grads = variables(seeds, true);
        auto inputs = variables(xs);
        auto keep = retain_graph(retain);
        bool graph = boolean(create);
        gvl::drain();
        gvl::engine([&] { ag::backward(outputs, grads, keep, graph, inputs); });
        return Qnil;
    });
}

VALUE tensor_grad(VALUE self) {
    return checked([&]() -> VALUE {
        auto& value = tensor(self);
        TORCH_CHECK(value.defined(), "Undefined tensor");
        if (!value.grad().defined()) return Qnil;
        return wrap([&] { return value.grad(); });
    });
}

void register_autograd(VALUE mod) {
    VALUE ag_mod = rb_define_module_under(mod, "Autograd");
    rb_define_singleton_method(ag_mod, "_grad", RUBY_METHOD_FUNC(gradients), 6);
    rb_define_singleton_method(ag_mod, "_backward", RUBY_METHOD_FUNC(backward), 5);
    rb_define_method(tensor_class, "grad", RUBY_METHOD_FUNC(tensor_grad), 0);
    // Number of Ruby objects (hooks, Procs, Function classes) held by live C++ callbacks.
    VALUE (*count)(VALUE) = [](VALUE) -> VALUE { return LONG2NUM(gvl::size()); };
    rb_define_private_method(rb_singleton_class(ag_mod), "_callback_count", RUBY_METHOD_FUNC(count), 0);
}
