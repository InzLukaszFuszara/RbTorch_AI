// Ruby subclasses of torch::nn modules. A Ruby object owns its C++ module; the table below leads
// from the module back to that object, so children, modules and Sequential see the Ruby subclass.
// C++ never owns the Ruby object (that would be a cycle): every Ruby handle marks the objects of
// the modules below it.
#include "modules.hpp"

namespace rbtorch::layers {
struct Entry {
    VALUE object;
    const void* handle;
};
static std::unordered_map<const nn::Module*, Entry> objects;
static VALUE live; // ObjectSpace::WeakMap: module address => object, empty for objects waiting for sweep

static VALUE address(const nn::Module* module) {
    return ULL2NUM(reinterpret_cast<uintptr_t>(module));
}

void remember_object(VALUE obj, const Ptr& ptr) {
    auto store = [&] { return rb_funcall(live, rb_intern("[]="), 2, address(ptr.get()), obj); };
    protect(store);
    objects[ptr.get()] = {obj, RTYPEDDATA_DATA(obj)};
}

void forget_object(const Ptr* handle) {
    auto it = objects.find(handle->get());
    if (it != objects.end() && it->second.handle == handle) objects.erase(it);
}

VALUE ruby_object(const nn::Module& module) {
    auto it = objects.find(&module);
    if (it == objects.end()) return Qnil;
    auto fetch = [&] { return rb_funcall(live, rb_intern("[]"), 1, address(&module)); };
    VALUE obj = protect(fetch);
    return obj == it->second.object ? obj : Qnil;
}

// Runs during GC: no Ruby allocation. Sweeping ends before marking starts, so the table has no dead objects.
static void mark_tree(const nn::Module& module, bool top) {
    auto it = objects.find(&module);
    if (it != objects.end()) {
        rb_gc_mark(it->second.object);
        if (!top) return; // the marked object continues with its own children
    }
    for (const auto& child : module.children()) mark_tree(*child, false);
}

void mark_module(void* data) {
    auto& ptr = *static_cast<Ptr*>(data);
    if (ptr && !objects.empty()) mark_tree(*ptr, true);
}

// LibTorch would call the C++ forward and skip an overriding Ruby method.
void require_native_forward(const nn::Module& module) {
    VALUE obj = ruby_object(module);
    if (NIL_P(obj)) return;
    auto overridden = [&] {
        VALUE owner = rb_funcall(rb_obj_method(obj, ID2SYM(rb_intern("forward"))), rb_intern("owner"), 0);
        return native_class(owner) ? Qfalse : Qtrue;
    };
    TORCH_CHECK(protect(overridden) == Qfalse, rb_obj_classname(obj),
                " overrides forward of a native layer, which LibTorch cannot call here. "
                "Inherit from RbTorchAI::Nn::Module and register the layer as a child");
}

void require_cloneable(const nn::Module& module) {
    for (const auto& item : module.modules()) {
        VALUE obj = ruby_object(*item);
        TORCH_CHECK(NIL_P(obj), "clone is not implemented for the Ruby class ", rb_obj_classname(obj),
                    ". Create a new object and copy the state with save and load");
    }
}

Tensor RubyModule::forward(Tensor input) {
    VALUE obj = ruby_object(*this);
    TORCH_CHECK(!NIL_P(obj), "The Ruby object of module ", name(), " no longer exists");
    VALUE x = output(input);
    auto call = [&] { return rb_funcall(obj, rb_intern("forward"), 1, x); };
    return argument(protect(call), c10::TensorType::get()).toTensor();
}

void init_ruby_modules() {
    live = rb_class_new_instance(0, nullptr, rb_path2class("ObjectSpace::WeakMap"));
    rb_gc_register_mark_object(live);
}
} // namespace rbtorch::layers
