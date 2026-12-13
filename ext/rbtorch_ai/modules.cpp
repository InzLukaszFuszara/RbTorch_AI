#include "modules.hpp"

namespace rbtorch::layers {
static VALUE base_class, cloneable, packed_class;
static std::unordered_map<std::type_index, Binding> bindings;
static std::unordered_map<std::type_index, VALUE> classes;
static std::unordered_map<VALUE, Binding*> factories;

void add_layer(std::type_index type, Binding spec) {
    bindings.emplace(type, spec);
}

const rb_data_type_t module_type = {
    "RbTorchAI::Nn::Module", {nullptr, [](void* p) { delete static_cast<Ptr*>(p); }},
    nullptr, nullptr, RUBY_TYPED_FREE_IMMEDIATELY
};
const rb_data_type_t packed_type = {
    "RbTorchAI::Nn::PackedSequence", {nullptr, [](void* p) { delete static_cast<Packed*>(p); }},
    nullptr, nullptr, RUBY_TYPED_FREE_IMMEDIATELY
};

Ptr& reference(VALUE obj) {
    if (obj == Qundef || !rb_typeddata_is_kind_of(obj, &module_type)) throw Mismatch{};
    return *static_cast<Ptr*>(RTYPEDDATA_DATA(obj));
}

Ptr get(VALUE obj) {
    auto ptr = reference(obj);
    TORCH_CHECK(ptr, "Closed module");
    return ptr;
}

Packed& packed(VALUE obj) {
    if (obj == Qundef || !rb_typeddata_is_kind_of(obj, &packed_type)) throw Mismatch{};
    return *static_cast<Packed*>(RTYPEDDATA_DATA(obj));
}

VALUE output(const Tensor& value) {
    return value.defined() ? wrap_tensor(value) : Qnil;
}

VALUE output(const Packed& seq) {
    auto make = [&] { return TypedData_Wrap_Struct(packed_class, &packed_type, nullptr); };
    VALUE result = protect(make);
    RTYPEDDATA_DATA(result) = new Packed(seq);
    return result;
}

VALUE output(const Ptr& ptr) {
    if (!ptr) return Qnil;
    auto it = classes.find(typeid(*ptr));
    auto klass = it == classes.end() ? base_class : it->second;
    auto make = [&] { return TypedData_Wrap_Struct(klass, &module_type, nullptr); };
    VALUE result = protect(make);
    RTYPEDDATA_DATA(result) = new Ptr(ptr);
    return result;
}

VALUE output(const std::string& str) {
    auto convert = [&] { return rb_utf8_str_new(str.data(), str.size()); };
    return protect(convert);
}

template<class T>
VALUE output(const std::vector<T>& list) {
    auto make = [] { return rb_ary_new(); };
    VALUE array = protect(make);
    for (const auto& entry : list) {
        VALUE value = output(entry);
        auto push = [&] { return rb_ary_push(array, value); };
        protect(push);
    }
    return array;
}

template<class T>
VALUE output(const torch::OrderedDict<std::string,T>& dict) {
    auto make = [] { return rb_hash_new(); };
    VALUE hash = protect(make);
    for (const auto& entry : dict) {
        VALUE key = output(entry.key());
        VALUE value = output(entry.value());
        auto insert = [&] { return rb_hash_aset(hash, key, value); };
        protect(insert);
    }
    return hash;
}

Call arguments(int argc, VALUE* argv) {
    VALUE kwargs = argc && rb_keyword_given_p() ? argv[--argc] : Qnil;
    return Call{{argc, argv, kwargs, NIL_P(kwargs) ? 0 : RHASH_SIZE(kwargs)}};
}

VALUE construct(int argc, VALUE* argv, VALUE klass) {
    return checked([&] {
        auto args = arguments(argc, argv);
        return output(factories.at(klass)->create(args));
    });
}

VALUE forward(int argc, VALUE* argv, VALUE self) {
    ID id = rb_frame_this_func();
    return checked([&] {
        auto ptr = get(self);
        auto args = arguments(argc, argv);
        auto fn = bindings.at(typeid(*ptr)).forward;
        if (!fn) throw Mismatch{};
        return fn(*ptr, args, id);
    });
}

VALUE reset(VALUE self) {
    return checked([&] {
        auto ptr = get(self);
        auto& spec = bindings.at(typeid(*ptr));
        auto fn = rb_frame_this_func() == rb_intern("reset") ? spec.reset : spec.parameters;
        if (!fn) throw Mismatch{};
        fn(*ptr);
        return Qnil;
    });
}

VALUE inspect_module(int argc, VALUE* argv, VALUE self) {
    ID id = rb_frame_this_func();
    bool named = id == rb_intern("named_modules");
    rb_check_arity(argc, 0, named ? 2 : 1);
    return checked([&]() -> VALUE {
        auto ptr = get(self);
        if (named) return output(ptr->named_modules(argc ? string_arg(argv[0]) : "",
                                                    argc == 2 ? boolean(argv[1]) : true));
        bool recurse = !argc || boolean(argv[0]);
        if (id == rb_intern("parameters")) return output(ptr->parameters(recurse));
        if (id == rb_intern("named_parameters")) return output(ptr->named_parameters(recurse));
        if (id == rb_intern("buffers")) return output(ptr->buffers(recurse));
        if (id == rb_intern("named_buffers")) return output(ptr->named_buffers(recurse));
        if (id == rb_intern("modules")) return output(ptr->modules(recurse));
        if (id == rb_intern("zero_grad")) ptr->zero_grad(recurse);
        else ptr->train(recurse);
        return Qnil;
    });
}

VALUE no_args(VALUE self) {
    ID id = rb_frame_this_func();
    return checked([&]() -> VALUE {
        if (id == rb_intern("close")) { reference(self).reset(); return Qnil; }
        auto ptr = get(self);
        if (id == rb_intern("children")) return output(ptr->children());
        if (id == rb_intern("named_children")) return output(ptr->named_children());
        if (id == rb_intern("name")) return output(ptr->name());
        if (id == rb_intern("is_training")) return ptr->is_training() ? Qtrue : Qfalse;
        if (id == rb_intern("is_serializable")) return ptr->is_serializable() ? Qtrue : Qfalse;
        if (id == rb_intern("eval")) { ptr->eval(); return Qnil; }
        std::ostringstream stream;
        ptr->pretty_print(stream);
        return output(stream.str());
    });
}

VALUE single_arg(VALUE self, VALUE value) {
    ID id = rb_frame_this_func();
    return checked([&]() -> VALUE {
        auto ptr = get(self);
        if (id == rb_intern("save")) {
            torch::serialize::OutputArchive archive;
            ptr->save(archive);
            archive.save_to(string_arg(value));
        } else if (id == rb_intern("load")) {
            torch::serialize::InputArchive archive;
            archive.load_from(string_arg(value));
            ptr->load(archive);
        } else if (id == rb_intern("assign")) {
            auto other = get(value);
            TORCH_CHECK(typeid(*ptr) == typeid(nn::Module) && typeid(*other) == typeid(nn::Module),
                        "Assignment requires two base Module objects");
            for (auto& child : other->modules(false))
                TORCH_CHECK(child != ptr, "Module cycle");
            *ptr = *other;
            return self;
        } else {
            TORCH_CHECK(!ptr->as<nn::SequentialImpl>(), "Cannot remove a Sequential child");
            ptr->unregister_module(string_arg(value));
        }
        return Qnil;
    });
}

VALUE convert_module(int argc, VALUE* argv, VALUE self) {
    rb_check_arity(argc, 1, 3);
    return checked([&] {
        auto ptr = get(self);
        bool has_flag = argc > 1 && (argv[argc-1] == Qtrue || argv[argc-1] == Qfalse);
        bool non_blocking = has_flag && boolean(argv[argc-1]);
        if (argc - has_flag == 2)
            ptr->to(as_device(argv[0]), Read<at::ScalarType>::get(argv[1]), non_blocking);
        else if (argc - has_flag == 1) {
            try { ptr->to(Read<at::ScalarType>::get(argv[0]), non_blocking); }
            catch (const Mismatch&) { ptr->to(as_device(argv[0]), non_blocking); }
        } else throw Mismatch{};
        return Qnil;
    });
}

VALUE clone_module(int argc, VALUE* argv, VALUE self) {
    rb_check_arity(argc, 0, 1);
    return checked([&] {
        auto ptr = get(self);
        return output(argc ? ptr->clone(as_device(argv[0])) : ptr->clone());
    });
}

VALUE register_item(int argc, VALUE* argv, VALUE self) {
    ID id = rb_frame_this_func();
    rb_check_arity(argc, 2, id == rb_intern("register_parameter") ? 3 : 2);
    return checked([&]() -> VALUE {
        auto ptr = get(self);
        auto key = string_arg(argv[0]);
        if (id == rb_intern("register_parameter"))
            return output(ptr->register_parameter(key, Read<Tensor>::get(argv[1]), argc < 3 || boolean(argv[2])));
        if (id == rb_intern("register_buffer"))
            return output(ptr->register_buffer(key, Read<Tensor>::get(argv[1])));
        auto child = get(argv[1]);
        for (const auto& nested : child->modules())
            TORCH_CHECK(nested != ptr, "Module cycle");
        TORCH_CHECK(!ptr->as<nn::SequentialImpl>(), "Construct Sequential with its child modules");
        if (id == rb_intern("replace_module")) ptr->replace_module(key, child);
        else ptr->register_module(key, child);
        return argv[1];
    });
}

VALUE pack_padded(int argc, VALUE* argv, VALUE) {
    return checked([&] {
        auto args = arguments(argc, argv);
        auto x = args.read<Tensor>(0, "input");
        auto lengths = args.read<Tensor>(1, "lengths");
        bool batch = args.read<bool>(2, "batch_first", false);
        bool sorted = args.read<bool>(3, "enforce_sorted", true);
        args.check(4);
        TORCH_CHECK(x.dim() >= 2 && lengths.dim() == 1 && lengths.numel() == x.size(batch ? 0 : 1),
                    "Expected one length for each sequence");
        TORCH_CHECK(lengths.numel() && lengths.min().item<int64_t>() > 0 &&
                    lengths.max().item<int64_t>() <= x.size(batch ? 1 : 0), "Invalid sequence length");
        return output(nn::utils::rnn::pack_padded_sequence(x, lengths, batch, sorted));
    });
}

VALUE packed_read(VALUE self) {
    ID id = rb_frame_this_func();
    return checked([&] {
        auto& seq = packed(self);
        if (id == rb_intern("data")) return output(seq.data());
        if (id == rb_intern("batch_sizes")) return output(seq.batch_sizes());
        if (id == rb_intern("sorted_indices")) return output(seq.sorted_indices());
        return output(seq.unsorted_indices());
    });
}

VALUE packed_to(VALUE self, VALUE value) {
    return checked([&] {
        auto& seq = packed(self);
        try { return output(seq.to(Read<at::ScalarType>::get(value))); }
        catch (const Mismatch&) { return output(seq.to(as_device(value))); }
    });
}

VALUE parameter_item(int argc, VALUE* argv, VALUE self) {
    auto id = rb_frame_this_func();
    bool insert = id == rb_intern("insert");
    rb_check_arity(argc, insert ? 2 : 1, insert ? 2 : 1);
    return checked([&]() -> VALUE {
        auto ptr = get(self);
        if (auto list = ptr->as<nn::ParameterListImpl>()) {
            if (id == rb_intern("append")) {
                list->append(argument(argv[0], c10::TensorType::get()).toTensor());
                return Qnil;
            }
            return output(list->at(integer(argv[0])));
        }
        auto dict = ptr->as<nn::ParameterDictImpl>();
        TORCH_CHECK(dict, "Expected ParameterDict");
        auto key = string_arg(argv[0]);
        if (insert) return output(dict->insert(key, argument(argv[1], c10::TensorType::get()).toTensor()));
        if (id == rb_intern("contains")) return dict->contains(key) ? Qtrue : Qfalse;
        return output(id == rb_intern("pop") ? dict->pop(key) : dict->get(key));
    });
}

VALUE parameter_clear(VALUE self) {
    return checked([&] {
        get(self)->as<nn::ParameterDictImpl>()->clear();
        return Qnil;
    });
}

VALUE parameter_update(VALUE self, VALUE other) {
    return checked([&] {
        auto source = std::dynamic_pointer_cast<nn::ParameterDictImpl>(get(other));
        if (!source) throw Mismatch{};
        get(self)->as<nn::ParameterDictImpl>()->update(*source);
        return Qnil;
    });
}

VALUE subsequent_mask(VALUE, VALUE size) {
    return checked([&] { return output(nn::TransformerImpl::generate_square_subsequent_mask(integer(size))); });
}

template<bool bag>
VALUE pretrained(int argc, VALUE* argv, VALUE) {
    return checked([&] {
        auto args = arguments(argc, argv);
        auto weights = args.read<Tensor>(0, "embeddings");
        using Options = std::conditional_t<bag, nn::EmbeddingBagFromPretrainedOptions,
                                          nn::EmbeddingFromPretrainedOptions>;
        Options opts;
#define SET(key) if (VALUE v = args.option(#key); v != Qundef) \
        opts.key(Read<Field<decltype(opts.key())>>::get(v))
        SET(freeze);
        SET(max_norm);
        SET(norm_type);
        SET(scale_grad_by_freq);
        SET(sparse);
        SET(padding_idx);
        if constexpr (bag) {
            SET(mode);
            SET(include_last_offset);
        }
#undef SET
        args.check(1);
        using Embedding = std::conditional_t<bag, nn::EmbeddingBag, nn::Embedding>;
        return output(Ptr(Embedding::from_pretrained(weights, opts).ptr()));
    });
}

// Keep a callback alive across shared module handles and Sequential clones.
struct Callback {
    VALUE proc;
    explicit Callback(VALUE value) : proc(value) { rb_gc_register_address(&proc); }
    ~Callback() { rb_gc_unregister_address(&proc); }
};

Ptr functional_layer(Call& args) {
    auto value = !args.argc && rb_block_given_p() ? rb_block_proc() : args.take(0, "function");
    if (value == Qundef || !rb_obj_is_proc(value)) throw Mismatch{};
    args.check(1);
    auto cb = std::make_shared<Callback>(value);
    nn::FunctionalImpl::Function fn = [cb](Tensor input) {
        auto call = [&] { return rb_funcall(cb->proc, rb_intern("call"), 1, output(input)); };
        return argument(protect(call), c10::TensorType::get()).toTensor();
    };
    return std::make_shared<nn::FunctionalImpl>(std::move(fn));
}

Ptr sequential(Call& args) {
    args.validate();
    auto seq = std::make_shared<nn::SequentialImpl>();
    for (int i = 0; i < args.argc; ++i) {
        auto child = get(args.argv[i]);
        auto erase = bindings.at(typeid(*child)).erase;
        TORCH_CHECK(erase, "Sequential expects single-input tensor layers");
        seq->push_back(erase(child));
    }
    return seq;
}

template<class T>
VALUE single_input(nn::Module& base, Call& args, ID) {
    auto x = args.read<Tensor>(0, "input");
    args.check(1);
    return output(static_cast<T&>(base).forward(x));
}

void register_specials(VALUE nn_mod) {
    add_layer(typeid(nn::Module), {"Module", [](Call& args) -> Ptr {
        args.validate();
        if (args.argc > 1) throw Mismatch{};
        if (args.argc) return std::make_shared<nn::Module>(string_arg(args.argv[0]));
        return std::make_shared<nn::Module>();
    }, nullptr, nullptr});
    add_layer(typeid(nn::SequentialImpl), {"Sequential", sequential, single_input<nn::SequentialImpl>, nullptr});
    add_layer(typeid(nn::FunctionalImpl), {"FunctionalImpl", functional_layer, single_input<nn::FunctionalImpl>,
        [](nn::Module& m) { static_cast<nn::FunctionalImpl&>(m).reset(); }, nullptr,
        [](Ptr ptr) { return nn::AnyModule(std::static_pointer_cast<nn::FunctionalImpl>(ptr)); }});
    for (auto& [type, spec] : bindings) {
        auto klass = type == typeid(nn::Module) ? base_class :
            rb_define_class_under(nn_mod, spec.name, cloneable);
        classes[type] = klass;
        rb_global_variable(&classes.at(type));
        factories[klass] = &spec;
        rb_define_singleton_method(klass, "new", RUBY_METHOD_FUNC(construct), -1);
        if (spec.forward) rb_define_method(klass, "forward", RUBY_METHOD_FUNC(forward), -1);
        if (spec.parameters) {
            auto method = type == typeid(nn::MultiheadAttentionImpl) ? "_reset_parameters" : "reset_parameters";
            rb_define_method(klass, method, RUBY_METHOD_FUNC(reset), 0);
        }
        auto name = std::string(spec.name);
        if (name.find("MaxPool") != std::string::npos)
            rb_define_method(klass, "forward_with_indices", RUBY_METHOD_FUNC(forward), -1);
        if (name == "GRUImpl" || name == "RNNImpl" || name == "LSTMImpl")
            rb_define_method(klass, "forward_with_packed_input", RUBY_METHOD_FUNC(forward), -1);
    }
    auto dict = classes.at(typeid(nn::ParameterDictImpl));
    for (auto key : {"insert", "contains", "get", "pop", "[]"})
        rb_define_method(dict, key, RUBY_METHOD_FUNC(parameter_item), -1);
    rb_define_method(dict, "clear", RUBY_METHOD_FUNC(parameter_clear), 0);
    rb_define_method(dict, "update", RUBY_METHOD_FUNC(parameter_update), 1);
    auto list = classes.at(typeid(nn::ParameterListImpl));
    for (auto key : {"append", "at", "[]"})
        rb_define_method(list, key, RUBY_METHOD_FUNC(parameter_item), -1);
    auto transformer = classes.at(typeid(nn::TransformerImpl));
    rb_define_singleton_method(transformer, "generate_square_subsequent_mask", RUBY_METHOD_FUNC(subsequent_mask), 1);
    rb_define_singleton_method(classes.at(typeid(nn::EmbeddingImpl)), "from_pretrained", RUBY_METHOD_FUNC(pretrained<false>), -1);
    rb_define_singleton_method(classes.at(typeid(nn::EmbeddingBagImpl)), "from_pretrained", RUBY_METHOD_FUNC(pretrained<true>), -1);
    VALUE utils = rb_define_module_under(nn_mod, "Utils");
    VALUE rnn = rb_define_module_under(utils, "Rnn");
    packed_class = rb_define_class_under(rnn, "PackedSequence", rb_cObject);
    rb_global_variable(&packed_class);
    rb_undef_alloc_func(packed_class);
    rb_define_singleton_method(rnn, "pack_padded_sequence", RUBY_METHOD_FUNC(pack_padded), -1);
    for (auto key : {"batch_sizes", "data", "sorted_indices", "unsorted_indices"})
        rb_define_method(packed_class, key, RUBY_METHOD_FUNC(packed_read), 0);
    rb_define_method(packed_class, "to", RUBY_METHOD_FUNC(packed_to), 1);
}

void init(VALUE mod) {
    auto nn_mod = rb_define_module_under(mod, "Nn");
    base_class = rb_define_class_under(nn_mod, "Module", rb_cObject);
    cloneable = rb_define_class_under(nn_mod, "Cloneable", base_class);
    rb_global_variable(&base_class);
    rb_global_variable(&cloneable);
    rb_undef_alloc_func(base_class);
    rb_define_method(cloneable, "reset", RUBY_METHOD_FUNC(reset), 0);
    for (auto name : {"parameters", "named_parameters", "buffers", "named_buffers", "modules",
                      "named_modules", "train", "zero_grad"})
        rb_define_method(base_class, name, RUBY_METHOD_FUNC(inspect_module), -1);
    for (auto name : {"name", "children", "named_children", "eval", "is_training",
                      "is_serializable", "close", "pretty_print"})
        rb_define_method(base_class, name, RUBY_METHOD_FUNC(no_args), 0);
    for (auto name : {"save", "load", "assign", "unregister_module"})
        rb_define_method(base_class, name, RUBY_METHOD_FUNC(single_arg), 1);
    for (auto name : {"register_module", "replace_module", "register_buffer", "register_parameter"})
        rb_define_method(base_class, name, RUBY_METHOD_FUNC(register_item), -1);
    rb_define_method(base_class, "to", RUBY_METHOD_FUNC(convert_module), -1);
    rb_define_method(base_class, "clone", RUBY_METHOD_FUNC(clone_module), -1);
    bind_layers();
    register_specials(nn_mod);
    rb_undef_method(rb_singleton_class(cloneable), "new");
}
} // namespace rbtorch::layers

void rbtorch::register_modules(VALUE mod) {
    checked([&] { layers::init(mod); return Qnil; });
}
