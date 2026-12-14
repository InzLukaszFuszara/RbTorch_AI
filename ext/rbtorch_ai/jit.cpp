#include <torch/script.h>
#include "api.hpp"

namespace rbtorch {
namespace {
using Module = Owned<torch::jit::Module>;
VALUE module_class;

VALUE load_script(VALUE, VALUE source, VALUE device, VALUE stream, VALUE restore) {
    return checked([&] {
        std::optional<at::Device> target;
        if (!NIL_P(device)) target = as_device(device);
        auto data = string_arg(source);
        if (boolean(stream)) {
            std::istringstream input(data);
            return Module::create(module_class, torch::jit::load(input, target, boolean(restore)));
        }
        TORCH_CHECK(data.find('\0') == std::string::npos, "Invalid path");
        return Module::create(module_class, torch::jit::load(data, target, boolean(restore)));
    });
}

VALUE jit_value(const c10::IValue& result) {
    if (!result.isTuple()) return unpack(result);
    const auto& items = result.toTupleRef().elements();
    VALUE array = rb_ary_new_capa(items.size());
    for (const auto& item : items) rb_ary_push(array, jit_value(item));
    return array;
}

VALUE forward(int argc, VALUE* argv, VALUE self) {
    return checked([&] {
        auto& module = Module::get(self);
        auto method = module.get_method("forward");
        const auto& args = method.function().getSchema().arguments();
        if (static_cast<size_t>(argc) + 1 > args.size()) throw Mismatch{};
        std::vector<c10::IValue> inputs;
        for (int i = 0; i < argc; ++i)
            inputs.push_back(argument(argv[i], args[i + 1].type()));
        auto result = module.forward(std::move(inputs));
        auto convert = [&] { return jit_value(result); };
        return protect(convert);
    });
}

VALUE script_method(int argc, VALUE* argv, VALUE self) {
    ID id = rb_frame_this_func();
    bool optional = id == rb_intern("train") || id == rb_intern("parameters") || id == rb_intern("buffers");
    bool save = id == rb_intern("save");
    rb_check_arity(argc, save ? 1 : 0, optional || save ? 1 : 0);
    return checked([&]() -> VALUE {
        auto& module = Module::get(self);
        if (save) {
            auto path = string_arg(argv[0]);
            TORCH_CHECK(path.find('\0') == std::string::npos, "Invalid path");
            module.save(path);
        } else if (id == rb_intern("eval")) module.eval();
        else if (id == rb_intern("is_training")) return module.is_training() ? Qtrue : Qfalse;
        else {
            bool enabled = !argc || boolean(argv[0]);
            if (id == rb_intern("train")) module.train(enabled);
            else {
                c10::List<at::Tensor> values;
                if (id == rb_intern("parameters"))
                    for (auto v : module.parameters(enabled)) values.push_back(v);
                else
                    for (auto v : module.buffers(enabled)) values.push_back(v);
                c10::IValue output(values);
                auto convert = [&] { return unpack(output); };
                return protect(convert);
            }
        }
        return Qnil;
    });
}
}

VALUE as_module(VALUE self) {
    return checked([&] {
        auto& box = Owned<c10::IValue>::get(self);
        TORCH_CHECK(box.isModule());
        return Module::create(module_class,box.toModule());
    });
}
void register_jit(VALUE mod) {
    VALUE box = rb_path2class("RbTorchAI::C10::IValue");
    rb_define_method(box,"to_module",RUBY_METHOD_FUNC(as_module),0);
    VALUE jit = rb_define_module_under(mod, "Jit");
    module_class = rb_define_class_under(jit, "Module", rb_cObject);
    rb_global_variable(&module_class);
    rb_undef_alloc_func(module_class);
    rb_define_private_method(rb_singleton_class(jit), "_load_script", RUBY_METHOD_FUNC(load_script), 4);
    rb_define_method(module_class, "forward", RUBY_METHOD_FUNC(forward), -1);
    for (auto name : {"save", "eval", "is_training", "train", "parameters", "buffers"})
        rb_define_method(module_class, name, RUBY_METHOD_FUNC(script_method), -1);
}
}
