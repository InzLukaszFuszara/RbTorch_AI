#include "modules.hpp"

namespace rbtorch::layers {
static VALUE base_class, cloneable, packed_class;
static std::unordered_map<std::type_index, Binding> bindings;
static std::unordered_map<std::type_index, VALUE> classes;
static std::unordered_map<VALUE, Binding*> factories;

void add_layer(std::type_index type, Binding spec) {
    bindings.emplace(type, spec);
}

// Listing the parameters costs more than a small forward pass, so their number is kept until a Ruby
// handle of the module is freed. It only decides whether a call releases the GVL.
static std::unordered_map<const nn::Module*, int64_t> parameter_sizes;
int64_t parameter_elements(const nn::Module& module) {
    auto [it, added] = parameter_sizes.try_emplace(&module, 0);
    if (added) it->second = gvl::elements(module.parameters());
    return it->second;
}

const rb_data_type_t module_type = {
    "RbTorchAI::Nn::Module", {mark_module, [](void* p) {
        forget_object(static_cast<Ptr*>(p));
        parameter_sizes.erase(static_cast<Ptr*>(p)->get());
        delete static_cast<Ptr*>(p);
    }},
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
    TORCH_CHECK(ptr, "Closed or uninitialized module (initialize of a Ruby subclass must call super first)");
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
    if (VALUE obj = ruby_object(*ptr); !NIL_P(obj)) return obj;
    auto it = classes.find(typeid(*ptr));
    auto klass = it == classes.end() ? base_class : it->second;
    auto make = [&] { return TypedData_Wrap_Struct(klass, &module_type, nullptr); };
    VALUE result = protect(make);
    RTYPEDDATA_DATA(result) = new Ptr(ptr);
    return result;
}

VALUE output(const nn::ASMoutput& result) {
    VALUE values[] = {output(result.output), DBL2NUM(result.loss)};
    auto make = [&] {
        VALUE klass = rb_path2class("RbTorchAI::Nn::ASMoutput");
        return rb_class_new_instance(2, values, klass);
    };
    return protect(make);
}

VALUE output(const std::string& str) {
    auto convert = [&] { return rb_utf8_str_new(str.data(), str.size()); };
    return protect(convert);
}

template<class A, class B>
VALUE output(const std::pair<A, B>& pair) {
    VALUE a = output(pair.first);
    VALUE b = output(pair.second);
    auto convert = [&] { return rb_assoc_new(a, b); };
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

VALUE output(const std::vector<Ptr>& list) {
    return output<Ptr>(list);
}

Call arguments(int argc, VALUE* argv) {
    VALUE kwargs = argc && rb_keyword_given_p() ? argv[--argc] : Qnil;
    return Call{{argc, argv, kwargs, NIL_P(kwargs) ? 0 : RHASH_SIZE(kwargs)}};
}

bool native_class(VALUE klass) {
    return factories.count(klass);
}

static Ptr build(const Binding& spec, int argc, VALUE* argv) {
    if (argc == 1 && spec.from_options && !rb_keyword_given_p()) {
        try {
            return spec.from_options(argv[0]);
        } catch (const Mismatch&) {
        }
    }
    auto args = arguments(argc, argv);
    return spec.create(args);
}

// A Ruby subclass gets an empty handle, which initialize below fills through super.
VALUE construct(int argc, VALUE* argv, VALUE klass) {
    if (native_class(klass)) return checked([&] { return output(build(*factories.at(klass), argc, argv)); });

    VALUE obj = TypedData_Wrap_Struct(klass, &module_type, nullptr);
    RTYPEDDATA_DATA(obj) = new Ptr();
    rb_obj_call_init_kw(obj, argc, argv, rb_keyword_given_p() ? RB_PASS_KEYWORDS : RB_NO_KEYWORDS);
    return checked([&] { get(obj); return obj; });
}

VALUE initialize_module(int argc, VALUE* argv, VALUE self) {
    VALUE klass = rb_obj_class(self);
    while (!native_class(klass)) klass = rb_class_superclass(klass);
    return checked([&] {
        auto& ptr = reference(self);
        TORCH_CHECK(!ptr, "Module is already initialized");
        if (klass == base_class) {
            if (argc > 1) throw Mismatch{};
            ptr = std::make_shared<RubyModule>(argc ? string_arg(argv[0]) : std::string(rb_obj_classname(self)));
        } else {
            ptr = build(*factories.at(klass), argc, argv);
        }
        remember_object(self, ptr);
        return Qnil;
    });
}

VALUE module_options(VALUE self) {
    return checked([&] {
        auto ptr = get(self);
        auto fn = bindings.at(typeid(*ptr)).options;
        if (!fn) throw Mismatch{};
        return fn(*ptr);
    });
}

nn::AnyModule any_module(VALUE obj) {
    if (NIL_P(obj)) return {};
    auto ptr = get(obj);
    if (auto custom = std::dynamic_pointer_cast<RubyModule>(ptr)) return nn::AnyModule(custom);
    require_native_forward(*ptr);
    if (auto encoder = std::dynamic_pointer_cast<nn::TransformerEncoderImpl>(ptr)) return nn::AnyModule(encoder);
    if (auto decoder = std::dynamic_pointer_cast<nn::TransformerDecoderImpl>(ptr)) return nn::AnyModule(decoder);
    auto it = bindings.find(typeid(*ptr));
    if (it == bindings.end() || !it->second.erase) throw Mismatch{};
    return it->second.erase(ptr);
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
        if (id == rb_intern("close")) {
            auto& ptr = reference(self);
            forget_object(&ptr);
            ptr.reset();
            return Qnil;
        }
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
        if (id == rb_intern("save") && output_archive(value)) {
            ptr->save(*output_archive(value));
        } else if (id == rb_intern("load") && input_archive(value)) {
            ptr->load(*input_archive(value));
        } else if (id == rb_intern("save")) {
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
        require_cloneable(*ptr);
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
        if (auto given = args.options_object<Options>(1)) {
            args.check(2);
            using Embedding = std::conditional_t<bag, nn::EmbeddingBag, nn::Embedding>;
            return output(Ptr(Embedding::from_pretrained(weights, *given).ptr()));
        }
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
Ptr functional_layer(Call& args) {
    auto value = !args.argc && rb_block_given_p() ? rb_block_proc() : args.take(0, "function");
    if (value == Qundef || !rb_obj_is_proc(value)) throw Mismatch{};
    args.check(1);
    auto cb = std::make_shared<gvl::Held>(value);
    nn::FunctionalImpl::Function fn = [cb](Tensor input) {
        return gvl::ruby([&] {
            auto call = [&] { return rb_funcall(cb->get(), rb_intern("call"), 1, output(input)); };
            return argument(protect(call), c10::TensorType::get()).toTensor();
        });
    };
    return std::make_shared<nn::FunctionalImpl>(std::move(fn));
}

nn::AnyModule erased(const Ptr& child) {
    if (auto custom = std::dynamic_pointer_cast<RubyModule>(child)) return nn::AnyModule(custom);
    require_native_forward(*child);
    auto it = bindings.find(typeid(*child));
    TORCH_CHECK(it != bindings.end() && it->second.erase, "Sequential expects single-input tensor layers");
    return it->second.erase(child);
}

bool module_value(VALUE value) {
    return rb_typeddata_is_kind_of(value, &module_type);
}

// Pairs [name, module] from a Hash, an Array of pairs or NamedAnyModule objects (#name, #module).
std::vector<std::pair<std::string, Ptr>> named_modules(VALUE value) {
    std::vector<std::pair<std::string, Ptr>> result;
    if (RB_TYPE_P(value, T_HASH)) value = rb_funcall(value, rb_intern("to_a"), 0);
    if (!RB_TYPE_P(value, T_ARRAY)) throw Mismatch{};
    for (long i = 0; i < RARRAY_LEN(value); ++i) {
        VALUE entry = rb_ary_entry(value, i);
        if (!RB_TYPE_P(entry, T_ARRAY) && rb_respond_to(entry, rb_intern("module"))) {
            auto pair = [&] {
                return rb_assoc_new(rb_funcall(entry, rb_intern("name"), 0), rb_funcall(entry, rb_intern("module"), 0));
            };
            entry = protect(pair);
        }
        if (!RB_TYPE_P(entry, T_ARRAY) || RARRAY_LEN(entry) != 2) throw Mismatch{};
        VALUE child = rb_ary_entry(entry, 1);
        if (!module_value(child) && rb_respond_to(child, rb_intern("get"))) {
            auto unwrap = [&] { return rb_funcall(child, rb_intern("get"), 0); };
            child = protect(unwrap);
        }
        result.emplace_back(string_arg(rb_ary_entry(entry, 0)), get(child));
    }
    return result;
}

Ptr sequential(Call& args) {
    args.validate();
    auto seq = std::make_shared<nn::SequentialImpl>();
    if (args.argc == 1 && !module_value(args.argv[0])) {
        for (auto& [name, child] : named_modules(args.argv[0])) seq->push_back(name, erased(child));
        return seq;
    }
    for (int i = 0; i < args.argc; ++i) seq->push_back(erased(get(args.argv[i])));
    return seq;
}

Ptr module_list(Call& args) {
    args.validate();
    auto list = std::make_shared<nn::ModuleListImpl>();
    for (int i = 0; i < args.argc; ++i) list->push_back(get(args.argv[i]));
    return list;
}

Ptr module_dict(Call& args) {
    args.validate();
    if (args.argc > 1) throw Mismatch{};
    if (!args.argc) return std::make_shared<nn::ModuleDictImpl>();
    return std::make_shared<nn::ModuleDictImpl>(named_modules(args.argv[0]));
}

size_t position(VALUE index, size_t size, bool end = false) {
    auto value = integer(index);
    TORCH_CHECK(value >= 0 && static_cast<size_t>(value) < size + (end ? 1 : 0), "Index ", value, " is out of range");
    return static_cast<size_t>(value);
}

// SequentialImpl and ModuleListImpl: push_back, insert, extend, size, at/ptr/[].
VALUE container_call(int argc, VALUE* argv, VALUE self) {
    ID id = rb_frame_this_func();
    return checked([&]() -> VALUE {
        auto ptr = get(self);
        auto seq = std::dynamic_pointer_cast<nn::SequentialImpl>(ptr);
        auto list = std::dynamic_pointer_cast<nn::ModuleListImpl>(ptr);
        if (!seq && !list) throw Mismatch{};
        size_t size = seq ? seq->size() : list->size();
        if (id == rb_intern("size")) { rb_check_arity(argc, 0, 0); return SIZET2NUM(size); }
        if (id == rb_intern("is_empty")) { rb_check_arity(argc, 0, 0); return size ? Qfalse : Qtrue; }
        if (id == rb_intern("push_back")) {
            rb_check_arity(argc, 1, seq ? 2 : 1);
            if (argc == 2) seq->push_back(string_arg(argv[0]), erased(get(argv[1])));
            else if (seq) seq->push_back(erased(get(argv[0])));
            else list->push_back(get(argv[0]));
            return self;
        }
        if (id == rb_intern("insert")) {
            rb_check_arity(argc, 2, 2);
            TORCH_CHECK(list, "insert is a ModuleList method");
            list->insert(position(argv[0], size, true), get(argv[1]));
            return self;
        }
        if (id == rb_intern("extend")) {
            rb_check_arity(argc, 1, 1);
            std::vector<Ptr> children;
            if (module_value(argv[0])) children = get(argv[0])->children();
            else {
                if (!RB_TYPE_P(argv[0], T_ARRAY)) throw Mismatch{};
                for (long i = 0; i < RARRAY_LEN(argv[0]); ++i) children.push_back(get(rb_ary_entry(argv[0], i)));
            }
            for (auto& child : children) {
                if (seq) seq->push_back(erased(child));
                else list->push_back(child);
            }
            return self;
        }
        rb_check_arity(argc, 1, 1);
        auto index = position(argv[0], size);
        return output(seq ? seq->ptr(index) : list->ptr(index));
    });
}

// ModuleDictImpl: [] / at, contains, keys, values, items, pop, clear, update, size, empty.
VALUE dict_call(int argc, VALUE* argv, VALUE self) {
    ID id = rb_frame_this_func();
    return checked([&]() -> VALUE {
        auto dict = std::dynamic_pointer_cast<nn::ModuleDictImpl>(get(self));
        if (!dict) throw Mismatch{};
        auto none = [&] { rb_check_arity(argc, 0, 0); };
        if (id == rb_intern("size")) { none(); return SIZET2NUM(dict->size()); }
        if (id == rb_intern("empty")) { none(); return dict->empty() ? Qtrue : Qfalse; }
        if (id == rb_intern("keys")) { none(); return output(dict->keys()); }
        if (id == rb_intern("values")) { none(); return output(dict->values()); }
        if (id == rb_intern("items")) { none(); return output(dict->items()); }
        if (id == rb_intern("clear")) { none(); dict->clear(); return self; }
        rb_check_arity(argc, 1, 1);
        if (id == rb_intern("update")) {
            if (module_value(argv[0])) {
                auto other = std::dynamic_pointer_cast<nn::ModuleDictImpl>(get(argv[0]));
                if (!other) throw Mismatch{};
                dict->update(*other);
            } else dict->update(named_modules(argv[0]));
            return self;
        }
        auto key = string_arg(argv[0]);
        if (id == rb_intern("contains")) return dict->contains(key) ? Qtrue : Qfalse;
        if (id == rb_intern("pop")) return output(dict->pop(key));
        return output((*dict)[key]);
    });
}

// NormImplBase (BatchNorm and InstanceNorm 1d–3d).
template<class... L>
bool reset_stats(nn::Module& module) {
    return ((dynamic_cast<L*>(&module) ? (dynamic_cast<L*>(&module)->reset_running_stats(), true) : false) || ...);
}

VALUE running_stats(VALUE self) {
    return checked([&] {
        auto ptr = get(self);
        bool done = reset_stats<nn::BatchNorm1dImpl, nn::BatchNorm2dImpl, nn::BatchNorm3dImpl,
                                nn::InstanceNorm1dImpl, nn::InstanceNorm2dImpl, nn::InstanceNorm3dImpl>(*ptr);
        if (!done) throw Mismatch{};
        return Qnil;
    });
}

// AdaptiveLogSoftmaxWithLossImpl: log_prob, predict, _get_full_log_prob.
VALUE adaptive_call(int argc, VALUE* argv, VALUE self) {
    ID id = rb_frame_this_func();
    bool full = id == rb_intern("_get_full_log_prob");
    rb_check_arity(argc, full ? 2 : 1, full ? 2 : 1);
    return checked([&] {
        auto layer = std::dynamic_pointer_cast<nn::AdaptiveLogSoftmaxWithLossImpl>(get(self));
        if (!layer) throw Mismatch{};
        auto x = Read<Tensor>::get(argv[0]);
        if (full) return output(layer->_get_full_log_prob(x, Read<Tensor>::get(argv[1])));
        return output(id == rb_intern("predict") ? layer->predict(x) : layer->log_prob(x));
    });
}

template<class T>
VALUE single_input(nn::Module& base, Call& args, ID) {
    auto x = args.read<Tensor>(0, "input");
    args.check(1);
    auto& layer = static_cast<T&>(base);
    return output(run(layer, [&] { return layer.forward(x); }, x));
}

void register_specials(VALUE nn_mod) {
    add_layer(typeid(nn::Module), {"Module", [](Call& args) -> Ptr {
        args.validate();
        if (args.argc > 1) throw Mismatch{};
        if (args.argc) return std::make_shared<nn::Module>(string_arg(args.argv[0]));
        return std::make_shared<nn::Module>();
    }, nullptr, nullptr});
    add_layer(typeid(nn::SequentialImpl), {"Sequential", sequential, single_input<nn::SequentialImpl>,
        [](nn::Module& m) { static_cast<nn::SequentialImpl&>(m).reset(); }});
    add_layer(typeid(nn::ModuleListImpl), {"ModuleListImpl", module_list, nullptr,
        [](nn::Module& m) { static_cast<nn::ModuleListImpl&>(m).reset(); }});
    add_layer(typeid(nn::ModuleDictImpl), {"ModuleDictImpl", module_dict, nullptr,
        [](nn::Module& m) { static_cast<nn::ModuleDictImpl&>(m).reset(); }});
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
        if (spec.options) rb_define_method(klass, "options", RUBY_METHOD_FUNC(module_options), 0);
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
    for (auto type : {std::type_index(typeid(nn::SequentialImpl)), std::type_index(typeid(nn::ModuleListImpl))})
        for (auto key : {"size", "is_empty", "push_back", "extend", "at", "ptr", "[]", "insert"})
            rb_define_method(classes.at(type), key, RUBY_METHOD_FUNC(container_call), -1);
    rb_undef_method(classes.at(typeid(nn::SequentialImpl)), "insert");
    for (auto key : {"size", "empty", "keys", "values", "items", "clear", "update", "contains", "pop", "at", "[]"})
        rb_define_method(classes.at(typeid(nn::ModuleDictImpl)), key, RUBY_METHOD_FUNC(dict_call), -1);
    for (auto type : {std::type_index(typeid(nn::BatchNorm1dImpl)), std::type_index(typeid(nn::BatchNorm2dImpl)),
                      std::type_index(typeid(nn::BatchNorm3dImpl)), std::type_index(typeid(nn::InstanceNorm1dImpl)),
                      std::type_index(typeid(nn::InstanceNorm2dImpl)), std::type_index(typeid(nn::InstanceNorm3dImpl))})
        rb_define_method(classes.at(type), "reset_running_stats", RUBY_METHOD_FUNC(running_stats), 0);
    for (auto key : {"log_prob", "predict", "_get_full_log_prob"})
        rb_define_method(classes.at(typeid(nn::AdaptiveLogSoftmaxWithLossImpl)), key, RUBY_METHOD_FUNC(adaptive_call), -1);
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

void bind_options(VALUE mod);
void bind_extras(VALUE mod);

void init(VALUE mod) {
    bind_options(mod);
    auto nn_mod = rb_define_module_under(mod, "Nn");
    base_class = rb_define_class_under(nn_mod, "Module", rb_cObject);
    cloneable = rb_define_class_under(nn_mod, "Cloneable", base_class);
    rb_global_variable(&base_class);
    rb_global_variable(&cloneable);
    rb_undef_alloc_func(base_class);
    init_ruby_modules();
    rb_define_private_method(base_class, "initialize", RUBY_METHOD_FUNC(initialize_module), -1);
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
    bind_extras(mod);
    rb_undef_method(rb_singleton_class(cloneable), "new");
}
} // namespace rbtorch::layers

void rbtorch::register_modules(VALUE mod) {
    checked([&] { layers::init(mod); return Qnil; });
}
