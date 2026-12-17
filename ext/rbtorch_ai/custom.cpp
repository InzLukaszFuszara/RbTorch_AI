#include <torch/custom_class.h>
#include <torch/csrc/jit/frontend/function_schema_parser.h>
#include "jit_common.hpp"
#include "registration.hpp"

namespace rbtorch {
torch::Library& library_ref(VALUE);
namespace jit { VALUE borrow_stack(std::vector<c10::IValue>&); void close_stack(VALUE); }
namespace value_types { VALUE wrap_type(const c10::TypePtr&); }
namespace custom {
struct Box final : torch::CustomClassHolder {
    at::Tensor value;
    explicit Box(at::Tensor input) : value(std::move(input)) {}
};

using Ptr = c10::intrusive_ptr<Box>;
using Class = torch::class_<Box>;
using Handle = Owned<Class>;
static VALUE klass;

// Class_.new(ns, name, doc = "", init = true): init registers torch::init<at::Tensor>().
VALUE create(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 2, 4);
    return checked([&] {
        auto doc = argc > 2 && !NIL_P(argv[2]) ? string_arg(argv[2]) : std::string();
        auto result = Handle::create(klass, string_arg(argv[0]), string_arg(argv[1]), doc);
        if (argc < 4 || RTEST(argv[3])) Handle::get(result).def(torch::init<at::Tensor>());
        return result;
    });
}

VALUE from_library(int argc, VALUE* argv, VALUE self) {
    rb_check_arity(argc, 1, 3);
    return checked([&]() -> VALUE {
        // Library::class_(detail::SelectiveStr<false>) returns detail::ClassNotSelected.
        if (argc > 1 && !RTEST(argv[1])) {
            library_ref(self).class_<Box>(torch::detail::SelectiveStr<false>(""));
            return rb_class_new_instance(0, nullptr, rb_path2class("RbTorchAI::ClassNotSelected"));
        }
        auto result = Handle::create(klass, library_ref(self).class_<Box>(string_arg(argv[0])));
        if (argc < 3 || RTEST(argv[2])) Handle::get(result).def(torch::init<at::Tensor>());
        return result;
    });
}

// torch::selective_class_<Box>(namespace, SelectiveStr<selected>(name)).
VALUE selective(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 2, 3);
    return checked([&]() -> VALUE {
        if (argc == 3 && !RTEST(argv[2])) {
            torch::selective_class_<Box>(string_arg(argv[0]), torch::detail::SelectiveStr<false>(""));
            return rb_class_new_instance(0, nullptr, rb_path2class("RbTorchAI::ClassNotSelected"));
        }
        auto name = string_arg(argv[1]);
        auto result = Handle::create(klass, torch::selective_class_<Box>(string_arg(argv[0]),
                                                                        torch::detail::SelectiveStr<true>(name.c_str())));
        Handle::get(result).def(torch::init<at::Tensor>());
        return result;
    });
}

at::Tensor apply(VALUE block, const at::Tensor& tensor) {
    TORCH_CHECK(ruby_thread_has_gvl_p(), "Class callback requires the GVL");
    VALUE arg = wrap_tensor(tensor);
    return require_tensor(ruby_call(block, 1, &arg));
}

using Arg = Owned<torch::arg>;
// std::initializer_list<torch::arg> from a Ruby Array of RbTorchAI::Arg (at most 2 user arguments).
template <class F>
void with_args(VALUE list, F f) {
    std::vector<torch::arg> a;
    if (!NIL_P(list)) {
        if (!RB_TYPE_P(list, T_ARRAY)) throw Mismatch{};
        for (long i = 0; i < RARRAY_LEN(list); ++i) a.push_back(Arg::get(rb_ary_entry(list, i)));
    }
    switch (a.size()) {
        case 0: return f(std::initializer_list<torch::arg>{});
        case 1: return f(std::initializer_list<torch::arg>{a[0]});
        case 2: return f(std::initializer_list<torch::arg>{a[0], a[1]});
        default: TORCH_CHECK(false, "At most 2 default arguments are bound");
    }
}

// mode, name, block (getter), setter, doc, args, arity (1 = value, 2 = value and a tensor argument)
VALUE method(int argc, VALUE* argv, VALUE self) {
    rb_check_arity(argc, 4, 7);
    VALUE mode = argv[0], name = argv[1], block = argv[2], setter = argv[3];
    VALUE doc_v = argc > 4 ? argv[4] : Qnil, args = argc > 5 ? argv[5] : Qnil;
    return checked([&] {
        auto key = string_arg(name);
        auto doc = NIL_P(doc_v) ? std::string() : string_arg(doc_v);
        auto& type = Handle::get(self);
        auto op = SYM2ID(mode);
        if (op == rb_intern("def_readonly")) type.def_readonly(key, &Box::value);
        else if (op == rb_intern("def_readwrite")) type.def_readwrite(key, &Box::value);
        else {
            TORCH_CHECK(rb_obj_is_proc(block), "Expected Proc");
            // TorchScript class registrations last for the lifetime of the process.
            rb_gc_register_mark_object(block);
            auto getter = [block](const Ptr& obj) { return apply(block, obj->value); };
            if (op == rb_intern("def_static"))
                type.def_static(key, [block](const at::Tensor& x) { return apply(block, x); }, doc);
            else if (op == rb_intern("def_property")) {
                if (NIL_P(setter)) type.def_property(key, getter, doc);
                else {
                    TORCH_CHECK(rb_obj_is_proc(setter), "Expected setter Proc");
                    rb_gc_register_mark_object(setter);
                    type.def_property(key, getter, [setter](const Ptr& obj, const at::Tensor& value) {
                        obj->value = apply(setter, value);
                    }, doc);
                }
            } else if (rb_proc_arity(block) == 2) {
                auto binary = [block](const Ptr& obj, const at::Tensor& x) {
                    TORCH_CHECK(ruby_thread_has_gvl_p(), "Class callback requires the GVL");
                    VALUE a[2] = {wrap_tensor(obj->value), wrap_tensor(x)};
                    return require_tensor(ruby_call(block, 2, a));
                };
                with_args(args, [&](std::initializer_list<torch::arg> l) { type.def(key, binary, doc, l); });
            } else {
                with_args(args, [&](std::initializer_list<torch::arg> l) { type.def(key, getter, doc, l); });
            }
        }
        return self;
    });
}

// def(torch::init<at::Tensor>()) or def(torch::init(lambda)): the block maps the argument to the
// stored tensor.
VALUE define_init(int argc, VALUE* argv, VALUE self) {
    rb_check_arity(argc, 1, 3);
    return checked([&] {
        auto& type = Handle::get(self);
        auto doc = argc > 1 && !NIL_P(argv[1]) ? string_arg(argv[1]) : std::string();
        VALUE block = rb_iv_get(argv[0], "@block");
        with_args(argc > 2 ? argv[2] : Qnil, [&](std::initializer_list<torch::arg> l) {
            if (NIL_P(block)) {
                type.def(torch::init<at::Tensor>(), doc, l);
            } else {
                rb_gc_register_mark_object(block);
                type.def(torch::init([block](at::Tensor x) { return c10::make_intrusive<Box>(apply(block, x)); }), doc, l);
            }
        });
        return self;
    });
}

// _def_unboxed(name, schema, doc): the block receives the Jit::Stack (valid only during the call).
VALUE def_unboxed(int argc, VALUE* argv, VALUE self) {
    rb_check_arity(argc, 3, 4);
    return checked([&] {
        VALUE block = argv[2];
        TORCH_CHECK(rb_obj_is_proc(block), "Expected Proc");
        rb_gc_register_mark_object(block);
        auto schema = RB_TYPE_P(argv[1], T_STRING) ? torch::jit::parseSchema(string_arg(argv[1]))
                                                   : Owned<c10::FunctionSchema>::get(argv[1]);
        auto doc = argc > 3 && !NIL_P(argv[3]) ? string_arg(argv[3]) : std::string();
        Handle::get(self)._def_unboxed(string_arg(argv[0]), [block](torch::jit::Stack& stack) {
            TORCH_CHECK(ruby_thread_has_gvl_p(), "Class callback requires the GVL");
            VALUE view = jit::borrow_stack(stack);
            int state = 0;
            rb_protect([](VALUE a) {
                VALUE* p = reinterpret_cast<VALUE*>(a);
                return rb_funcall(p[0], rb_intern("call"), 1, p[1]);
            }, reinterpret_cast<VALUE>(std::array<VALUE, 2>{block, view}.data()), &state);
            jit::close_stack(view);
            if (state) throw RubyError{state};
        }, std::move(schema), doc);
        return self;
    });
}

VALUE pickle(VALUE self) {
    return checked([&] {
        Handle::get(self).def_pickle(
            [](const Ptr& obj) { return obj->value; },
            [](at::Tensor value) { return c10::make_intrusive<Box>(std::move(value)); });
        return self;
    });
}
VALUE custom_type(VALUE) {
    return checked([] {
        auto type = rb_frame_this_func() == rb_intern("get_custom_class_type") ?
            c10::getCustomClassType<Ptr>() : c10::getCustomClassTypeImpl(std::type_index(typeid(Ptr)));
        return value_types::wrap_type(type);
    });
}
using Value = Owned<c10::IValue>;
VALUE box_value(VALUE k, VALUE tensor) {
    return checked([&] {
        auto p = c10::make_intrusive<Box>(require_tensor(tensor));
        return Value::create(k,rb_frame_this_func()==rb_intern("make_capsule") ?
            c10::IValue::make_capsule(p) : c10::IValue(p));
    });
}
VALUE extract(int n,VALUE* a,VALUE self) {
    rb_check_arity(n,0,1);
    return checked([&]() -> VALUE {
        auto& v = Value::get(self);
        bool move = n && boolean(a[0]);
        auto id = rb_frame_this_func();
        if (id == rb_intern("to_capsule")) {
            TORCH_CHECK(v.isCapsule());
            auto ptr = v.toCapsule();
            auto p = dynamic_cast<Box*>(ptr.get());
            TORCH_CHECK(p, "Expected tensor capsule");
            if (move) std::move(v).toCapsule();
            return wrap_tensor(p->value);
        }
        TORCH_CHECK(v.isCustomClass());
        c10::ivalue::checkCustomClassType(c10::getCustomClassType<Ptr>().get(),v.type().get());
        if (id == rb_intern("check_custom_class_type")) return Qnil;
        auto p = move ? std::move(v).toCustomClass<Box>() : v.toCustomClass<Box>();
        return wrap_tensor(p->value);
    });
}
void register_values(VALUE core) {
    auto k = rb_const_get(core,rb_intern("IValue"));
    for (auto name : {"make_capsule","from_custom_class"})
        rb_define_singleton_method(k,name,RUBY_METHOD_FUNC(box_value),1);
    for (auto name : {"to_capsule","to_custom_class","check_custom_class_type"})
        rb_define_method(k,name,RUBY_METHOD_FUNC(extract),-1);
    for (auto name : {"get_custom_class_type","get_custom_class_type_impl"})
        rb_define_singleton_method(core,name,RUBY_METHOD_FUNC(custom_type),0);
}
// torch::arg, torch::make_custom_class and the custom class registry (custom_class_detail.h).
void register_extras(VALUE mod) {
    VALUE arg = rb_define_class_under(mod, "Arg", rb_cObject);
    rb_undef_alloc_func(arg);
    JSDEF(arg, "new", 1, 1, return Arg::create(self, torch::arg(string_arg(argv[0]))););
    JSDEF(arg, "none", 0, 0, return jit::box_ivalue(torch::arg::none()););
    // operator=(const IValue&): sets the default value; returns self.
    JDEF(arg, "assign", 1, 1, Arg::get(self) = jit::ivalue(argv[0]); return self;);
    JDEF(arg, "name", 0, 0, return ruby_string(Arg::get(self).name_););
    JDEF(arg, "value", 0, 0, {
        auto& v = Arg::get(self).value_;
        return v ? jit::box_ivalue(*v) : Qnil;
    });
    JSDEF(mod, "make_custom_class", 1, 1, return jit::box_ivalue(torch::make_custom_class<Box>(require_tensor(argv[0]))););
    JSDEF(mod, "get_custom_class", 1, 1, return value_types::wrap_type(torch::getCustomClass(string_arg(argv[0]))););
    JSDEF(mod, "register_custom_class", 1, 1, {
        auto type = Owned<c10::TypePtr>::get(argv[0])->cast<c10::ClassType>();
        TORCH_CHECK(type, "Expected a ClassType");
        torch::registerCustomClass(type);
        return Qnil;
    });
    // registerCustomClassMethod takes ownership: a copy of the graph of a GraphFunction (or a
    // BuiltinOpFunction calling the original) is registered for the rest of the process.
    JSDEF(mod, "register_custom_class_method", 1, 1, {
        auto& f = jit::function(argv[0]);
        std::unique_ptr<torch::jit::Function> owned;
        if (f.isGraphFunction()) {
            auto& g = jit::graph_function(argv[0]);
            owned = std::make_unique<torch::jit::GraphFunction>(g.qualname(), g.graph()->copy(), nullptr);
        } else {
            rb_gc_register_mark_object(argv[0]);
            auto* target = &f;
            owned = std::make_unique<torch::jit::BuiltinOpFunction>(
                f.qualname(), f.getSchema(), [target](torch::jit::Stack& s) { target->run(s); }, "");
        }
        torch::registerCustomClassMethod(std::move(owned));
        return Qnil;
    });
    // torch::schema(const char*, [AliasAnalysisKind], allow_typevars) or schema(FunctionSchema&&).
    JSDEF(mod, "schema", 1, 3, {
        if (!RB_TYPE_P(argv[0], T_STRING))
            return jit::wrap_schema(torch::schema(c10::FunctionSchema(Owned<c10::FunctionSchema>::get(argv[0]))));
        auto text = string_arg(argv[0]);
        bool typevars = argc == 3 && RTEST(argv[2]);
        if (argc < 2 || NIL_P(argv[1])) return jit::wrap_schema(torch::schema(text.c_str(), typevars));
        int kind;
        if (SYMBOL_P(argv[1])) {
            std::string n = rb_id2name(SYM2ID(argv[1]));
            const char* names[] = {"internal_special_case", "conservative", "from_schema", "pure_function"};
            kind = -1;
            for (int i = 0; i < 4; ++i) if (n == names[i]) kind = i;
            TORCH_CHECK(kind >= 0, "Unknown AliasAnalysisKind: ", n);
        } else {
            kind = static_cast<int>(integer(argv[1]));
        }
        return jit::wrap_schema(torch::schema(text.c_str(), static_cast<c10::AliasAnalysisKind>(kind), typevars));
    });
    JSDEF(mod, "custom_class_schemas_for_bc_check", 0, 0,
          return jit::list(torch::customClassSchemasForBCCheck(), [](const c10::FunctionSchema& s) { return jit::wrap_schema(s); }););
}
} // namespace custom

void register_custom(VALUE mod, VALUE library) {
    custom::klass = rb_define_class_under(mod, "Class_", rb_cObject);
    rb_global_variable(&custom::klass);
    rb_undef_alloc_func(custom::klass);
    rb_define_singleton_method(custom::klass, "new", RUBY_METHOD_FUNC(custom::create), -1);
    rb_define_method(library, "class_", RUBY_METHOD_FUNC(custom::from_library), -1);
    rb_define_singleton_method(mod, "selective_class_", RUBY_METHOD_FUNC(custom::selective), -1);
    rb_define_private_method(custom::klass, "register_method", RUBY_METHOD_FUNC(custom::method), -1);
    rb_define_private_method(custom::klass, "register_init", RUBY_METHOD_FUNC(custom::define_init), -1);
    rb_define_method(custom::klass, "_def_unboxed", RUBY_METHOD_FUNC(custom::def_unboxed), -1);
    rb_define_method(custom::klass, "def_pickle", RUBY_METHOD_FUNC(custom::pickle), 0);
    custom::register_extras(mod);
}
}
