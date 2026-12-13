#include <torch/custom_class.h>
#include "registration.hpp"

namespace rbtorch {
torch::Library& library_ref(VALUE);
namespace custom {
struct Box final : torch::CustomClassHolder {
    at::Tensor value;
    explicit Box(at::Tensor input) : value(std::move(input)) {}
};

using Ptr = c10::intrusive_ptr<Box>;
using Class = torch::class_<Box>;
using Handle = Owned<Class>;
static VALUE klass;

VALUE create(VALUE, VALUE ns, VALUE name) {
    return checked([&] {
        auto result = Handle::create(klass, string_arg(ns), string_arg(name));
        Handle::get(result).def(torch::init<at::Tensor>());
        return result;
    });
}

VALUE from_library(VALUE self, VALUE name) {
    return checked([&] {
        auto result = Handle::create(klass, library_ref(self).class_<Box>(string_arg(name)));
        Handle::get(result).def(torch::init<at::Tensor>());
        return result;
    });
}

at::Tensor apply(VALUE block, const at::Tensor& tensor) {
    TORCH_CHECK(ruby_thread_has_gvl_p(), "Class callback requires the GVL");
    VALUE arg = wrap_tensor(tensor);
    return require_tensor(ruby_call(block, 1, &arg));
}

VALUE method(VALUE self, VALUE mode, VALUE name, VALUE block, VALUE setter) {
    return checked([&] {
        auto key = string_arg(name);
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
                type.def_static(key, [block](const at::Tensor& x) { return apply(block, x); });
            else if (op == rb_intern("def_property")) {
                if (NIL_P(setter)) type.def_property(key, getter);
                else {
                    TORCH_CHECK(rb_obj_is_proc(setter), "Expected setter Proc");
                    rb_gc_register_mark_object(setter);
                    type.def_property(key, getter, [setter](const Ptr& obj, const at::Tensor& value) {
                        obj->value = apply(setter, value);
                    });
                }
            } else type.def(key, getter);
        }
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
} // namespace custom

void register_custom(VALUE mod, VALUE library) {
    custom::klass = rb_define_class_under(mod, "Class_", rb_cObject);
    rb_global_variable(&custom::klass);
    rb_undef_alloc_func(custom::klass);
    rb_define_singleton_method(custom::klass, "new", RUBY_METHOD_FUNC(custom::create), 2);
    rb_define_method(library, "class_", RUBY_METHOD_FUNC(custom::from_library), 1);
    rb_define_private_method(custom::klass, "register_method", RUBY_METHOD_FUNC(custom::method), 4);
    rb_define_method(custom::klass, "def_pickle", RUBY_METHOD_FUNC(custom::pickle), 0);
}
}
