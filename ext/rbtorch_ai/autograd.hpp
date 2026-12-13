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
        return to_ruby(ag::grad(variables(ys), variables(xs), variables(seeds, true),
                                retain_graph(retain), boolean(create), boolean(unused)));
    });
}

VALUE backward(VALUE, VALUE ys, VALUE seeds, VALUE retain, VALUE create, VALUE xs) {
    return checked([&] {
        ag::backward(variables(ys), variables(seeds, true), retain_graph(retain),
                     boolean(create), variables(xs));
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

VALUE context_class;
struct Context {
    ag::AutogradContext* ptr;
    size_t count;
    std::unique_ptr<ag::AutogradContext> owned;
    Variables retained; // mark_dirty and mark_non_differentiable record raw TensorImpl pointers.

};
const rb_data_type_t context_type = {
    "RbTorchAI::Autograd::AutogradContext",
    {nullptr, [](void* p) { delete static_cast<Context*>(p); }},
    nullptr, nullptr, RUBY_TYPED_FREE_IMMEDIATELY
};

VALUE context_new(VALUE klass) {
    VALUE object = TypedData_Wrap_Struct(klass, &context_type, nullptr);
    return checked([&] {
        auto owned = std::make_unique<ag::AutogradContext>();
        RTYPEDDATA_DATA(object) = new Context{owned.get(), 0, std::move(owned)};
        return object;
    });
}

VALUE context_call(int argc, VALUE* argv, VALUE self) {
    Context* ref;
    TypedData_Get_Struct(self, Context, &context_type, ref);
    ID id = rb_frame_this_func();
    bool getter = id == rb_intern("get_saved_variables") || id == rb_intern("get_non_differentiable")
                  || id == rb_intern("get_and_bump_dirty") || id == rb_intern("close");
    rb_check_arity(argc, !getter, !getter);
    return checked([&]() -> VALUE {
        if (id == rb_intern("close")) {
            ref->ptr = nullptr;
            ref->owned.reset();
            ref->retained.clear();
            return Qnil;
        }
        TORCH_CHECK(ref->ptr, "Expired autograd context");
        auto& ctx = *ref->ptr;
        if (id == rb_intern("get_saved_variables")) return to_ruby(ctx.get_saved_variables());
        if (id == rb_intern("needs_input_grad")) {
            int64_t index = integer(argv[0]);
            TORCH_CHECK(index >= 0 && static_cast<size_t>(index) < ref->count, "Invalid input index");
            return ctx.needs_input_grad(index) ? Qtrue : Qfalse;
        }
        if (getter) {
            const auto& set = id == rb_intern("get_and_bump_dirty") ?
                ctx.get_and_bump_dirty() : ctx.get_non_differentiable();
            VALUE result = rb_ary_new();
            for (auto ptr : set) rb_ary_push(result, ULL2NUM(reinterpret_cast<uintptr_t>(ptr)));
            return result;
        }
        if (id == rb_intern("set_materialize_grads")) ctx.set_materialize_grads(boolean(argv[0]));
        else if (id == rb_intern("save_for_backward")) ctx.save_for_backward(variables(argv[0]));
        else {
            auto values = variables(argv[0]);
            ref->retained.insert(ref->retained.end(), values.begin(), values.end());
            if (id == rb_intern("mark_dirty")) ctx.mark_dirty(values);
            else ctx.mark_non_differentiable(values);
        }
        return Qnil;
    });
}

// A Ruby context borrows the engine's pointer only for the duration of a callback.
Variables invoke_function(ag::AutogradContext* ctx, const char* method, const Variables& inputs) {
    TORCH_CHECK(ruby_thread_has_gvl_p(), "Ruby autograd callbacks require the GVL");
    VALUE args = to_ruby(inputs);
    auto make_context = [&] { return TypedData_Wrap_Struct(context_class, &context_type, nullptr); };
    VALUE object = protect(make_context);
    auto ref = new Context{ctx, static_cast<size_t>(ctx->saved_data.at("count").toInt())};
    RTYPEDDATA_DATA(object) = ref;
    auto& name = ctx->saved_data.at("name").toStringRef();
    auto call = [&] {
        VALUE klass = rb_path2class(name.c_str());
        return rb_funcall(klass, rb_intern(method), 2, object, args);
    };
    VALUE result;
    try {
        result = protect(call);
    } catch (...) {
        ref->ptr = nullptr;
        throw;
    }
    ref->ptr = nullptr;
    RB_GC_GUARD(object);
    return variables(result, std::string_view(method) == "backward");
}

struct RubyFunction : ag::Function<RubyFunction> {
    static Variables forward(ag::AutogradContext* ctx, at::TensorList inputs, std::string name) {
        ctx->saved_data["name"] = std::move(name);
        ctx->saved_data["count"] = static_cast<int64_t>(inputs.size());
        return invoke_function(ctx, "forward", inputs.vec());
    }

    static Variables backward(ag::AutogradContext* ctx, Variables grads) {
        auto result = invoke_function(ctx, "backward", grads);
        TORCH_CHECK(result.size() == static_cast<size_t>(ctx->saved_data.at("count").toInt()),
                    "Expected one gradient per input");
        result.emplace_back(); // Non-tensor class name argument.
        return result;
    }
};

VALUE apply_function(VALUE klass, VALUE inputs) {
    VALUE name = rb_class_name(klass);
    return checked([&] {
        auto list = variables(inputs);
        return to_ruby(RubyFunction::apply(at::TensorList(list), string_arg(name)));
    });
}

void register_autograd(VALUE mod) {
    VALUE ag_mod = rb_define_module_under(mod, "Autograd");
    rb_define_singleton_method(ag_mod, "_grad", RUBY_METHOD_FUNC(gradients), 6);
    rb_define_singleton_method(ag_mod, "_backward", RUBY_METHOD_FUNC(backward), 5);
    rb_define_method(tensor_class, "grad", RUBY_METHOD_FUNC(tensor_grad), 0);
    context_class = rb_define_class_under(ag_mod, "AutogradContext", rb_cObject);
    rb_global_variable(&context_class);
    rb_undef_alloc_func(context_class);
    rb_define_singleton_method(context_class, "new", RUBY_METHOD_FUNC(context_new), 0);
    for (auto name : {"get_saved_variables", "save_for_backward", "mark_dirty",
                      "mark_non_differentiable", "needs_input_grad", "set_materialize_grads",
                      "get_and_bump_dirty", "get_non_differentiable", "close"})
        rb_define_method(context_class, name, RUBY_METHOD_FUNC(context_call), -1);
    VALUE function = rb_define_class_under(ag_mod, "Function", rb_cObject);
    rb_define_singleton_method(function, "apply", RUBY_METHOD_FUNC(apply_function), 1);
}
