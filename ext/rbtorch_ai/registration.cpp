#include "registration.hpp"

namespace rbtorch {
template<> const rb_data_type_t Owned<Registration>::type = {
    "RbTorchAI::Library", {
        [](void* p) {
            if (p) for (auto& root : static_cast<Registration*>(p)->roots) rb_gc_mark(*root);
        },
        [](void* p) { delete static_cast<Registration*>(p); }
    }, nullptr, nullptr, RUBY_TYPED_FREE_IMMEDIATELY
};

namespace registration {
using Library = torch::Library;
using Holder = Owned<Registration>;
using Function = torch::CppFunction;

VALUE convert(const c10::IValue& value) {
    if (value.isString()) return ruby_string(value.toStringRef());
    auto call = [&] { return unpack(value); };
    return protect(call);
}

// Only the owning Library pins the Proc. A cached kernel may outlive registration.
struct Boxed final : c10::OperatorKernel {
    std::weak_ptr<VALUE> callback;
    explicit Boxed(const std::shared_ptr<VALUE>& block) : callback(block) {}

    void operator()(const c10::OperatorHandle& op, c10::DispatchKeySet, Stack9* stack) {
        gvl::ruby([&] { run(op, stack); });
    }

    void run(const c10::OperatorHandle& op, Stack9* stack) {
        auto block = callback.lock();
        TORCH_CHECK(block, "Expired Ruby kernel");
        auto count = op.schema().arguments().size();
        TORCH_CHECK(stack->size() >= count, "Missing operator arguments");
        auto offset = stack->size() - count;
        auto allocate = [&] { return rb_ary_new_capa(count); };
        auto arguments = protect(allocate);
        for (size_t i = offset; i < stack->size(); ++i) {
            VALUE arg = convert(stack->at(i));
            auto append = [&] { return rb_ary_push(arguments, arg); };
            protect(append);
        }
        auto value = ruby_call(*block, int(count), RARRAY_CONST_PTR(arguments));
        RB_GC_GUARD(arguments);
        stack->resize(offset);
        const auto& returns = op.schema().returns();
        if (returns.size() > 1)
            TORCH_CHECK(RB_TYPE_P(value, T_ARRAY) && size_t(RARRAY_LEN(value)) == returns.size(),
                        "Expected an array of operator results");
        for (size_t i = 0; i < returns.size(); ++i) {
            auto result = returns.size() == 1 ? value : rb_ary_entry(value, i);
            stack->push_back(argument(result, returns[i].real_type()));
        }
    }
};

// The functor of a kernel registered from Ruby, or nil for any other functor type.
VALUE boxed_functor(const c10::KernelFunction& kernel) {
    auto functor = kernel.boxedKernelFunctor<Boxed>();
    return functor ? ULL2NUM(reinterpret_cast<uintptr_t>(functor)) : Qnil;
}

Function kernel(Registration& owner, VALUE block, VALUE kind, VALUE debug) {
    auto mode = string_arg(kind);
    auto make = [&]() -> Function {
        if (mode == "fallthrough") return Function::makeFallthrough();
        if (mode == "boxed_kernel") return Function::makeFromBoxedKernel(Owned<c10::BoxedKernel>::get(block));
        TORCH_CHECK(rb_obj_is_proc(block), "Expected a Ruby block");
        auto root = std::make_shared<VALUE>(block);
        owner.roots.push_back(root);
        if (mode == "unboxed") {
            return Function([ref = std::weak_ptr<VALUE>(root)](const at::Tensor& input) {
                return gvl::ruby([&] {
                    auto proc = ref.lock();
                    TORCH_CHECK(proc, "Expired Ruby kernel");
                    VALUE arg = wrap_tensor(input);
                    return require_tensor(ruby_call(*proc, 1, &arg));
                });
            });
        }
        return Function::makeFromBoxedFunctor(std::make_unique<Boxed>(root));
    };
    auto result = make();
    if (!NIL_P(debug)) std::move(result).debug(string_arg(debug));
    return result;
}

VALUE create(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 2, 3);
    return checked([&] {
        auto mode = string_arg(argv[0]);
        TORCH_CHECK(mode == "def" || mode == "impl" || mode == "fragment", "Invalid Library kind");
        auto kind = mode == "def" ? Library::DEF : mode == "impl" ? Library::IMPL : Library::FRAGMENT;
        std::optional<c10::DispatchKey> key;
        if (argc == 3 && !NIL_P(argv[2])) key = c10::parseDispatchKey(string_arg(argv[2]));
        return Holder::create(klass, kind, string_arg(argv[1]), key);
    });
}

VALUE declare(VALUE self,VALUE value,VALUE kind) {
    return checked([&] {
        auto& lib = *Holder::get(self).lib;
        auto schema = RB_TYPE_P(value,T_STRING) ? torch::schema(string_arg(value).c_str()) :
            Owned<c10::FunctionSchema>::get(value);
        if (!NIL_P(kind)) {
            auto k = integer(kind);
            TORCH_CHECK(k>=1 && k<=3);
            schema.setAliasAnalysis(c10::AliasAnalysisKind(k));
        }
        lib.def(std::move(schema));
        return self;
    });
}
VALUE bind(VALUE self, VALUE action, VALUE name, VALUE kind, VALUE block, VALUE debug) {
    return checked([&] {
        auto& owner = Holder::get(self);
        auto& lib = *owner.lib;
        auto op = string_arg(action);
        auto schema = string_arg(name);
        if (op == "def" && NIL_P(kind)) lib.def(schema.c_str());
        else {
            auto fn = kernel(owner, block, kind, debug);
            if (op == "def") lib.def(schema.c_str(), std::move(fn));
            else if (op == "impl") lib.impl(schema.c_str(), std::move(fn));
            else lib.fallback(std::move(fn));
        }
        return self;
    });
}

// Tags: Integer values or Symbol names of at::Tag (ATen/core/enum_tag.h).
std::vector<at::Tag> tags(VALUE list) {
    static const char* names[] = {"core", "cudagraph_unsafe", "data_dependent_output", "dynamic_output_shape",
        "flexible_layout", "generated", "inplace_view", "maybe_aliasing_or_mutating", "needs_contiguous_strides",
        "needs_exact_strides", "needs_fixed_stride_order", "nondeterministic_bitwise", "nondeterministic_seeded",
        "pointwise", "pt2_compliant_tag", "view_copy"};
    std::vector<at::Tag> result;
    if (NIL_P(list)) return result;
    if (!RB_TYPE_P(list, T_ARRAY)) throw Mismatch{};
    for (long i = 0; i < RARRAY_LEN(list); ++i) {
        VALUE v = rb_ary_entry(list, i);
        if (RB_INTEGER_TYPE_P(v)) {
            result.push_back(static_cast<at::Tag>(integer(v)));
            continue;
        }
        std::string name = SYMBOL_P(v) ? rb_id2name(SYM2ID(v)) : string_arg(v);
        bool found = false;
        for (size_t k = 0; k < sizeof(names) / sizeof(*names); ++k)
            if (name == names[k]) { result.push_back(static_cast<at::Tag>(k)); found = true; }
        TORCH_CHECK(found, "Unknown at::Tag: ", name);
    }
    return result;
}

// Stage 1.9: def/impl with tags, _RegisterOrVerify and a dispatch key (torch::dispatch).
// argv: action, name (String or C10::FunctionSchema), kind, block, debug, dispatch, tags, verify.
VALUE bind_ext(int argc, VALUE* argv, VALUE self) {
    rb_check_arity(argc, 8, 8);
    return checked([&] {
        auto& owner = Holder::get(self);
        auto& lib = *owner.lib;
        auto op = string_arg(argv[0]);
        auto rv = RTEST(argv[7]) ? torch::_RegisterOrVerify::VERIFY : torch::_RegisterOrVerify::REGISTER;
        auto tag_list = tags(argv[6]);
        bool schema_object = !RB_TYPE_P(argv[1], T_STRING);
        if (op == "def" && NIL_P(argv[2])) {
            if (schema_object) lib.def(c10::FunctionSchema(Owned<c10::FunctionSchema>::get(argv[1])), tag_list, rv);
            else lib.def(string_arg(argv[1]).c_str(), tag_list, rv);
            return self;
        }
        auto fn = kernel(owner, argv[3], argv[2], argv[4]);
        if (!NIL_P(argv[5])) {
            VALUE key = argv[5];
            bool device = SYMBOL_P(key) && std::islower(static_cast<unsigned char>(rb_id2name(SYM2ID(key))[0]));
            if (device) {
                std::string name = rb_id2name(SYM2ID(key));
                fn = torch::dispatch(c10::Device(name).type(), std::move(fn));
            } else {
                fn = torch::dispatch(c10::parseDispatchKey(SYMBOL_P(key) ? rb_id2name(SYM2ID(key)) : string_arg(key)),
                                     std::move(fn));
            }
        }
        auto name = schema_object ? c10::toString(Owned<c10::FunctionSchema>::get(argv[1])) : string_arg(argv[1]);
        if (op == "def") lib.def(name.c_str(), std::move(fn), tag_list);
        else if (op == "impl") lib.impl(name.c_str(), std::move(fn), rv);
        else lib.fallback(std::move(fn));
        return self;
    });
}

VALUE reset(VALUE self) {
    return checked([&] {
        auto& owner = Holder::get(self);
        owner.lib->reset();
        owner.roots.clear();
        return Qnil;
    });
}

VALUE resolve(VALUE self, VALUE name) {
    return checked([&] {
        auto op = Holder::get(self).lib->_resolve(string_arg(name).c_str());
        return ruby_string(c10::toString(op));
    });
}

VALUE python_module(int argc, VALUE* argv, VALUE self) {
    rb_check_arity(argc, 1, 2);
    return checked([&] {
        auto name = string_arg(argv[0]);
        auto context = argc == 2 ? string_arg(argv[1]) : "";
        Holder::get(self).lib->set_python_module(name.c_str(), context.c_str());
        return self;
    });
}

VALUE dispatch(VALUE, VALUE name, VALUE overload, VALUE values) {
    return checked([&]() -> VALUE {
        if (!RB_TYPE_P(values, T_ARRAY)) throw Mismatch{};
        auto op = c10::Dispatcher::singleton().findSchemaOrThrow(
            string_arg(name).c_str(), string_arg(overload).c_str());
        auto& schema = op.schema();
        auto& args = schema.arguments();
        size_t count = RARRAY_LEN(values);
        TORCH_CHECK(count <= args.size() && !schema.is_vararg(), "Invalid argument count");
        Stack9 stack;
        Writes writes;
        for (size_t i = 0; i < args.size(); ++i) {
            if (i < count) {
                VALUE value = rb_ary_entry(values, i);
                stack.push_back(argument(value, args[i].real_type()));
                if (args[i].alias_info() && args[i].alias_info()->isWrite() && stack.back().isTensor())
                    writes.emplace_back(stack.back().toTensor(), value);
            } else {
                TORCH_CHECK(args[i].default_value(), "Missing argument ", args[i].name());
                stack.push_back(*args[i].default_value());
            }
        }
        int64_t size = 0;
        for (const auto& value : stack) size = gvl::add_elements(size, gvl::elements(value));
        const Stack9 arguments = gvl::large(size) ? stack : Stack9();
        gvl::compute(size, [&] { op.callBoxed(&stack); });
        if (stack.size() == 1 && stack[0].isString()) return convert(stack[0]);
        auto convert_result = [&] { return results(stack, schema, writes); };
        return protect(convert_result);
    });
}
} // namespace registration

torch::Library& library_ref(VALUE obj) { return *Owned<Registration>::get(obj).lib; }

void register_library(VALUE mod) {
    auto klass = rb_define_class_under(mod, "Library", rb_cObject);
    rb_undef_alloc_func(klass);
    rb_define_singleton_method(klass, "new", RUBY_METHOD_FUNC(registration::create), -1);
    rb_define_method(klass, "close", RUBY_METHOD_FUNC(Owned<Registration>::close), 0);
    rb_define_method(klass, "assign", RUBY_METHOD_FUNC(Owned<Registration>::move), 1);
    rb_define_method(klass, "_resolve", RUBY_METHOD_FUNC(registration::resolve), 1);
    rb_define_method(klass, "reset", RUBY_METHOD_FUNC(registration::reset), 0);
    rb_define_method(klass, "set_python_module", RUBY_METHOD_FUNC(registration::python_module), -1);
    rb_define_alias(klass, "impl_abstract_pystub", "set_python_module");
    rb_define_private_method(klass, "declare_schema", RUBY_METHOD_FUNC(registration::declare), 2);
    rb_define_private_method(klass, "bind_native", RUBY_METHOD_FUNC(registration::bind), 5);
    rb_define_private_method(klass, "bind_native_ext", RUBY_METHOD_FUNC(registration::bind_ext), -1);
    auto ns = rb_define_module_under(mod, "Stable");
    rb_define_singleton_method(ns, "dispatch_native", RUBY_METHOD_FUNC(registration::dispatch), 3);
    register_custom(mod, klass);
}
}
