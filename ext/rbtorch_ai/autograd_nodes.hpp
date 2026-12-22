// Stage 1.5: Node, Edge, hooks, custom functions and their context, gradient modes.
namespace rbtorch {
namespace simple {

VALUE ag_module, node_class, cpp_node_class, traceable_class, edge_class, pre_hook_class, post_hook_class,
    acc_hook_class, tensor_pre_hook_class, single_pre_hook_class, ruby_pre_hook_class, context_ruby_class,
    anomaly_metadata_class, cpp_function_class, saved_hooks_class;
VALUE node_wrappers = Qnil;  // ObjectSpace::WeakMap: Node address => Ruby wrapper.

// ---------------------------------------------------------------------------------------------
// Custom functions written in Ruby: RbTorchAI::Autograd::Function subclasses define
// self.forward(ctx, inputs) and self.backward(ctx, grad_outputs).
const char* function_name_key = "__rbtorch_function";
const char* function_count_key = "__rbtorch_inputs";

struct AgContext {
    ag::AutogradContext* ptr;
    size_t count;
    std::unique_ptr<ag::AutogradContext> owned;
    variable_list retained;  // mark_dirty and mark_non_differentiable record raw TensorImpl pointers.
};
const rb_data_type_t ag_context_type = {
    "RbTorchAI::Autograd::AutogradContext", {nullptr, [](void* p) { delete static_cast<AgContext*>(p); }},
    nullptr, nullptr, RUBY_TYPED_FREE_IMMEDIATELY};

AgContext& context_ref(VALUE self) {
    AgContext* ref;
    TypedData_Get_Struct(self, AgContext, &ag_context_type, ref);
    TORCH_CHECK(ref && ref->ptr, "Expired autograd context");
    return *ref;
}

// std::initializer_list<IndexRange> arguments: an Array of [begin, end] pairs, at most 8.
template <class F, size_t... I>
bool call_ranges(F f, const std::vector<ag::IndexRange>& r, std::index_sequence<I...>) {
    return f({r[I]...});
}
template <class F>
bool with_ranges(F f, const std::vector<ag::IndexRange>& r) {
    switch (r.size()) {
        case 0: return f({});
        case 1: return call_ranges(f, r, std::make_index_sequence<1>{});
        case 2: return call_ranges(f, r, std::make_index_sequence<2>{});
        case 3: return call_ranges(f, r, std::make_index_sequence<3>{});
        case 4: return call_ranges(f, r, std::make_index_sequence<4>{});
        case 5: return call_ranges(f, r, std::make_index_sequence<5>{});
        case 6: return call_ranges(f, r, std::make_index_sequence<6>{});
        case 7: return call_ranges(f, r, std::make_index_sequence<7>{});
        case 8: return call_ranges(f, r, std::make_index_sequence<8>{});
    }
    TORCH_CHECK(false, "At most 8 index ranges are supported");
}
using Ranges = std::initializer_list<ag::IndexRange>;

// A Ruby context borrows the engine's pointer only for the duration of a callback.
variable_list invoke_function(ag::AutogradContext* ctx, const char* method, const variable_list& inputs) {
    return gvl::callback([&]() -> variable_list {
        VALUE args = vars_value(inputs);
        auto make_context = [&] { return TypedData_Wrap_Struct(context_ruby_class, &ag_context_type, nullptr); };
        VALUE object = protect(make_context);
        auto count = static_cast<size_t>(ctx->saved_data.at(function_count_key).toInt());
        RTYPEDDATA_DATA(object) = new AgContext{ctx, count, nullptr, {}};
        struct Expire {
            VALUE object;
            ~Expire() { static_cast<AgContext*>(RTYPEDDATA_DATA(object))->ptr = nullptr; }
        } expire{object};
        VALUE klass = gvl::lookup(LL2NUM(ctx->saved_data.at(function_name_key).toInt()));
        TORCH_CHECK(!NIL_P(klass), "Ruby autograd Function class was released");
        VALUE result = call_ruby(klass, method, {object, args});
        RB_GC_GUARD(object);
        return vars(result);
    });
}

// Function classes stay alive for the process: their keys are stored in the graph.
std::unordered_map<VALUE, int64_t> function_keys;
int64_t function_key(VALUE klass) {
    auto found = function_keys.find(klass);
    if (found != function_keys.end()) return found->second;
    VALUE key = gvl::keep(klass);
    function_keys[klass] = NUM2LL(key);
    return NUM2LL(key);
}

struct RubyFunction : ag::Function<RubyFunction> {
    static variable_list forward(ag::AutogradContext* ctx, at::TensorList inputs, int64_t klass) {
        ctx->saved_data[function_name_key] = klass;
        ctx->saved_data[function_count_key] = static_cast<int64_t>(inputs.size());
        return invoke_function(ctx, "forward", inputs.vec());
    }

    static variable_list backward(ag::AutogradContext* ctx, variable_list grads) {
        auto result = invoke_function(ctx, "backward", grads);
        auto count = static_cast<size_t>(ctx->saved_data.at(function_count_key).toInt());
        TORCH_CHECK(result.size() == count, "Expected one gradient per input");
        result.emplace_back();  // Non-tensor class key argument.
        return result;
    }
};
using RubyCppNode = ag::CppNode<RubyFunction>;

VALUE function_apply(VALUE klass, VALUE inputs) {
    return engine_run([&] {
        auto list = vars(inputs);
        auto key = function_key(klass);
        auto result = gvl::engine([&] { return RubyFunction::apply(at::TensorList(list), key); });
        return vars_value(result);
    });
}

VALUE autograd_context_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 0, 1);
    VALUE object = TypedData_Wrap_Struct(klass, &ag_context_type, nullptr);
    return run([&] {
        std::unique_ptr<ag::AutogradContext> owned;
        if (argc == 0) owned = std::make_unique<ag::AutogradContext>();
        else {
            std::vector<c10::IValue> stack;
            if (!RB_TYPE_P(argv[0], T_ARRAY)) throw Mismatch{};
            for (long i = 0; i < RARRAY_LEN(argv[0]); ++i)
                stack.push_back(argument(rb_ary_entry(argv[0], i), c10::AnyType::get()));
            torch::dynamo::autograd::PackedArgs packed(std::move(stack));
            owned = std::make_unique<ag::AutogradContext>(packed);
        }
        RTYPEDDATA_DATA(object) = new AgContext{owned.get(), SIZE_MAX, std::move(owned), {}};
        return object;
    });
}

VALUE context_call(int argc, VALUE* argv, VALUE self) {
    AgContext* ref;
    TypedData_Get_Struct(self, AgContext, &ag_context_type, ref);
    ID id = rb_frame_this_func();
    bool getter = id == rb_intern("get_saved_variables") || id == rb_intern("get_non_differentiable") ||
                  id == rb_intern("get_and_bump_dirty") || id == rb_intern("close") || id == rb_intern("saved_data");
    int arity = getter ? 0 : id == rb_intern("[]=") ? 2 : 1;
    rb_check_arity(argc, arity, arity);
    return run([&]() -> VALUE {
        if (id == rb_intern("close")) {
            ref->ptr = nullptr;
            ref->owned.reset();
            ref->retained.clear();
            return Qnil;
        }
        TORCH_CHECK(ref->ptr, "Expired autograd context");
        auto& ctx = *ref->ptr;
        if (id == rb_intern("get_saved_variables")) return vars_value(ctx.get_saved_variables());
        if (id == rb_intern("needs_input_grad")) {
            if (RB_TYPE_P(argv[0], T_ARRAY)) {
                std::vector<ag::IndexRange> ranges;
                for (long i = 0; i < RARRAY_LEN(argv[0]); ++i) {
                    VALUE pair = rb_ary_entry(argv[0], i);
                    if (!RB_TYPE_P(pair, T_ARRAY) || RARRAY_LEN(pair) != 2) throw Mismatch{};
                    ranges.emplace_back(In<size_t>(rb_ary_entry(pair, 0)).get(), In<size_t>(rb_ary_entry(pair, 1)).get());
                }
                for (const auto& [begin, end] : ranges)
                    TORCH_CHECK(begin <= end && end <= ref->count, "Invalid input range");
                return flag(with_ranges([&](Ranges list) { return ctx.needs_input_grad(list); }, ranges));
            }
            int64_t index = In<int64_t>(argv[0]).get();
            TORCH_CHECK(index >= 0 && static_cast<size_t>(index) < ref->count, "Invalid input index");
            return flag(ctx.needs_input_grad(index));
        }
        if (id == rb_intern("saved_data")) {
            VALUE result = rb_hash_new();
            for (const auto& [key, value] : ctx.saved_data)
                if (key.rfind("__rbtorch_", 0) != 0) rb_hash_aset(result, ruby_string(key), unpack(value));
            return result;
        }
        if (id == rb_intern("[]")) {
            auto key = string_arg(argv[0]);
            auto found = ctx.saved_data.find(key);
            return found == ctx.saved_data.end() ? Qnil : unpack(found->second);
        }
        if (id == rb_intern("[]=")) {
            auto key = string_arg(argv[0]);
            TORCH_CHECK(key.rfind("__rbtorch_", 0) != 0, "Reserved saved_data key");
            ctx.saved_data[key] = argument(argv[1], c10::AnyType::get());
            return argv[1];
        }
        if (getter) return impl_set_value(id == rb_intern("get_and_bump_dirty") ? ctx.get_and_bump_dirty()
                                                                               : ctx.get_non_differentiable());
        if (id == rb_intern("set_materialize_grads")) ctx.set_materialize_grads(In<bool>(argv[0]).get());
        else if (id == rb_intern("save_for_backward")) ctx.save_for_backward(vars(argv[0]));
        else {
            auto values = vars(argv[0]);
            ref->retained.insert(ref->retained.end(), values.begin(), values.end());
            if (id == rb_intern("mark_dirty")) ctx.mark_dirty(values);
            else ctx.mark_non_differentiable(values);
        }
        return Qnil;
    });
}

// ---------------------------------------------------------------------------------------------
// Nodes written in Ruby: subclasses of Node or TraceableFunction define #apply(inputs).
// The C++ node keeps the Ruby class; a wrapper is created again when Ruby dropped the last one.
template <class Base>
struct RubyNodeT : Base {
    gvl::Held klass;
    std::string label;
    RubyNodeT(VALUE k, uint64_t sequence_nr, ag::edge_list&& edges)
        : Base(sequence_nr, std::move(edges)), klass(k), label(rb_class2name(k)) {}
    RubyNodeT(VALUE k, ag::edge_list&& edges) : Base(std::move(edges)), klass(k), label(rb_class2name(k)) {}
    std::string name() const override { return label; }
    variable_list apply(variable_list&& inputs) override;
};
using RubyNode = RubyNodeT<ag::Node>;
using RubyTraceable = RubyNodeT<ag::TraceableFunction>;

VALUE node_class_for(ag::Node* node) {
    if (auto ruby = dynamic_cast<RubyNode*>(node)) return ruby->klass.get();
    if (auto ruby = dynamic_cast<RubyTraceable*>(node)) return ruby->klass.get();
    if (dynamic_cast<RubyCppNode*>(node)) return cpp_node_class;
    if (node->is_traceable()) return traceable_class;
    return node_class;
}
// Node wrappers are Owned<Ref<ag::Node>> objects with a mark function for hook Procs anchored on
// the node (gvl.hpp); Ref::keep counts the wrappers of the node.
void mark_node_wrapper(void* ptr) {
    auto ref = static_cast<Ref<ag::Node>*>(ptr);
    if (ref->owned) gvl::mark_node(ref->pointer);
}
const rb_data_type_t node_wrapper_type = {
    "RbTorchAI::Autograd::Node", {mark_node_wrapper, Owned<Ref<ag::Node>>::release_owned},
    &Owned<Ref<ag::Node>>::type, nullptr, RUBY_TYPED_FREE_IMMEDIATELY};
VALUE wrap_node(const NodePtr& node) {
    if (!node) return Qnil;
    VALUE key = ULL2NUM(reinterpret_cast<uintptr_t>(node.get()));
    VALUE found = rb_funcall(node_wrappers, rb_intern("[]"), 1, key);
    if (!NIL_P(found)) return found;
    VALUE klass = node_class_for(node.get());
    auto make = [&] { return TypedData_Wrap_Struct(klass, &node_wrapper_type, nullptr); };
    VALUE result = protect(make);
    auto counter = std::make_shared<gvl::NodeWrapper>(node.get());
    RTYPEDDATA_DATA(result) = new Ref<ag::Node>{node.get(), shared_node(node), std::move(counter)};
    rb_funcall(node_wrappers, rb_intern("[]="), 2, key, result);
    return result;
}
VALUE wrap_node_ptr(ag::Node* node) { return node ? wrap_node(node->getptr()) : Qnil; }
ag::Node& node_of(VALUE value) { return object<ag::Node>(value); }
NodePtr node_ptr(VALUE value) {
    if (NIL_P(value)) return nullptr;
    return node_of(value).getptr();
}

template <class Base>
variable_list RubyNodeT<Base>::apply(variable_list&& inputs) {
    return gvl::callback([&]() -> variable_list {
        VALUE self = wrap_node(this->getptr());
        return vars(call_ruby(self, "apply", {vars_value(inputs)}));
    });
}

ag::Edge& edge_of(VALUE value) { return object<ag::Edge>(value); }
ag::edge_list edges(VALUE value) {
    if (!RB_TYPE_P(value, T_ARRAY)) throw Mismatch{};
    ag::edge_list result;
    for (long i = 0; i < RARRAY_LEN(value); ++i) result.push_back(edge_of(rb_ary_entry(value, i)));
    return result;
}
VALUE edge_value(const ag::Edge& edge) { return wrap_shared_as(edge_class, std::make_shared<ag::Edge>(edge)); }
VALUE edges_value(const ag::edge_list& list) {
    VALUE result = rb_ary_new();
    for (const auto& edge : list) rb_ary_push(result, edge_value(edge));
    return result;
}

VALUE node_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 0, 2);
    return run([&] {
        bool traceable = RTEST(rb_class_inherited_p(klass, traceable_class));
        NodePtr node;
        auto make = [&](auto* tag) {
            using N = std::remove_pointer_t<decltype(tag)>;
            if (argc == 2) return NodePtr(c10::make_intrusive<N>(klass, In<uint64_t>(argv[0]).get(), edges(argv[1])));
            return NodePtr(c10::make_intrusive<N>(klass, argc ? edges(argv[0]) : ag::edge_list()));
        };
        node = traceable ? make(static_cast<RubyTraceable*>(nullptr)) : make(static_cast<RubyNode*>(nullptr));
        return wrap_node(node);
    });
}

// Hooks implemented by Ruby blocks.
struct RubyPreHook : ag::FunctionPreHook {
    gvl::Held proc;
    explicit RubyPreHook(VALUE p) : proc(p) {}
    variable_list operator()(const variable_list& grads) override {
        return gvl::callback([&] { return vars(call_proc(proc.get(), {vars_value(grads)})); });
    }
};
struct RubyPostHook : ag::FunctionPostHook {
    gvl::Held proc;
    explicit RubyPostHook(VALUE p) : proc(p) {}
    variable_list operator()(const variable_list& outputs, const variable_list& inputs) override {
        return gvl::callback([&] { return vars(call_proc(proc.get(), {vars_value(outputs), vars_value(inputs)})); });
    }
};
struct RubyAccumulateHook : ag::PostAccumulateGradHook {
    gvl::Held proc;
    explicit RubyAccumulateHook(VALUE p) : proc(p) {}
    void operator()(const ag::Variable& tensor) override {
        gvl::callback([&] { call_proc(proc.get(), {tensor_or_nil(tensor)}); });
    }
};

// Hook Procs moved into a node are anchored on it, so a Proc that closes over the node is
// collected with it (gvl.hpp). Pre-hooks built from lists of Procs record them in hook_procs.
std::unordered_map<const ag::FunctionPreHook*, std::vector<std::weak_ptr<gvl::Held>>> hook_procs;
void remember_procs(const ag::FunctionPreHook* hook, std::vector<std::weak_ptr<gvl::Held>> procs) {
    for (auto it = hook_procs.begin(); it != hook_procs.end();) {
        bool expired = true;
        for (const auto& weak : it->second) expired = expired && weak.expired();
        it = expired ? hook_procs.erase(it) : std::next(it);
    }
    hook_procs[hook] = std::move(procs);
}
void anchor_hook(const ag::FunctionPreHook* hook, VALUE self) {
    auto node = node_of(self).getptr();
    if (auto ruby = dynamic_cast<const RubyPreHook*>(hook)) ruby->proc.anchor(nullptr, node);
    auto found = hook_procs.find(hook);
    if (found == hook_procs.end()) return;
    for (const auto& weak : found->second)
        if (auto held = weak.lock()) held->anchor(nullptr, node);
    hook_procs.erase(found);
}

VALUE pre_hook_class_for(ag::FunctionPreHook* hook) {
    const std::string name = typeid(*hook).name();
    if (name == typeid(ag::CppFunctionTensorPreHook).name()) return tensor_pre_hook_class;
    if (name == typeid(ag::CppFunctionSingleTensorPreHook).name()) return single_pre_hook_class;
    return pre_hook_class;
}
VALUE wrap_pre_hook(ag::FunctionPreHook& hook, VALUE owner) {
    return wrap_borrowed_as(pre_hook_class_for(&hook), hook, owner);
}
VALUE pre_hooks_value(std::vector<std::unique_ptr<ag::FunctionPreHook>>& hooks, VALUE owner) {
    VALUE result = rb_ary_new();
    for (auto& hook : hooks) rb_ary_push(result, hook ? wrap_pre_hook(*hook, owner) : Qnil);
    return result;
}
VALUE block_or(int argc, VALUE* argv, int index) {
    if (argc > index) return argv[index];
    return rb_block_given_p() ? rb_block_proc() : Qnil;
}

VALUE pre_hook_new(int argc, VALUE* argv, VALUE klass) {
    VALUE proc = block_or(argc, argv, 0);
    return run([&] {
        TORCH_CHECK(rb_obj_is_proc(proc), "Expected a block or Proc");
        return wrap_unique_as<ag::FunctionPreHook>(klass, std::make_unique<RubyPreHook>(proc));
    });
}
VALUE post_hook_new(int argc, VALUE* argv, VALUE klass) {
    VALUE proc = block_or(argc, argv, 0);
    return run([&] {
        TORCH_CHECK(rb_obj_is_proc(proc), "Expected a block or Proc");
        return wrap_unique_as<ag::FunctionPostHook>(klass, std::make_unique<RubyPostHook>(proc));
    });
}
VALUE acc_hook_new(int argc, VALUE* argv, VALUE klass) {
    VALUE proc = block_or(argc, argv, 0);
    return run([&] {
        TORCH_CHECK(rb_obj_is_proc(proc), "Expected a block or Proc");
        return wrap_unique_as<ag::PostAccumulateGradHook>(klass, std::make_unique<RubyAccumulateHook>(proc));
    });
}
// CppFunctionTensorPreHook(hooks_list, value_idx): hooks as an Array of Procs (nil = removed).
VALUE tensor_pre_hook_new(VALUE klass, VALUE hooks, VALUE index) {
    return run([&] {
        if (!RB_TYPE_P(hooks, T_ARRAY)) throw Mismatch{};
        auto list = std::make_shared<ag::hooks_list>();
        std::vector<std::weak_ptr<gvl::Held>> procs;
        for (long i = 0; i < RARRAY_LEN(hooks); ++i) {
            VALUE item = rb_ary_entry(hooks, i);
            std::shared_ptr<gvl::Held> held;
            list->push_back(NIL_P(item) ? nullptr : tensor_hook(item, nullptr, &held));
            if (held) procs.push_back(held);
        }
        auto hook = std::make_unique<ag::CppFunctionTensorPreHook>(list, In<size_t>(index).get());
        remember_procs(hook.get(), std::move(procs));
        return wrap_unique_as<ag::FunctionPreHook>(klass, std::move(hook));
    });
}
VALUE single_pre_hook_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 1, 2);
    VALUE proc = argc == 2 ? argv[0] : rb_block_proc();
    VALUE index = argv[argc - 1];
    return run([&] {
        std::shared_ptr<gvl::Held> held;
        auto hook = std::make_unique<ag::CppFunctionSingleTensorPreHook>(tensor_hook(proc, nullptr, &held), In<size_t>(index).get());
        remember_procs(hook.get(), {held});
        return wrap_unique_as<ag::FunctionPreHook>(klass, std::move(hook));
    });
}
VALUE pre_hook_call(VALUE self, VALUE values) {
    return engine_run([&] {
        auto& hook = object<ag::FunctionPreHook>(self);
        auto inputs = vars(values);
        return vars_value(gvl::engine([&] { return hook(inputs); }));
    });
}
VALUE post_hook_call(VALUE self, VALUE outputs, VALUE inputs) {
    return engine_run([&] {
        auto& hook = object<ag::FunctionPostHook>(self);
        auto out = vars(outputs);
        auto in = vars(inputs);
        return vars_value(gvl::engine([&] { return hook(out, in); }));
    });
}
VALUE acc_hook_call(VALUE self, VALUE value) {
    return engine_run([&] {
        auto& hook = object<ag::PostAccumulateGradHook>(self);
        ag::Variable tensor = In<at::Tensor>(value).get();
        gvl::engine([&] { hook(tensor); });
        return Qnil;
    });
}

// ---------------------------------------------------------------------------------------------
// CompiledNodeArgs and SwapSavedVariables (compiled autograd). Ruby keeps the compiler call,
// the node call and the trace state alive; py_compiler is nullptr without Python.
struct CompiledHolder {
    std::shared_ptr<torch::dynamo::autograd::AutogradCompilerCall> compiler;
    std::shared_ptr<torch::dynamo::autograd::NodeCall> call;
    std::unique_ptr<CompiledArgs> args;
};
struct SwapHolder {
    std::shared_ptr<torch::dynamo::autograd::AutogradCompilerCall> compiler;
    std::shared_ptr<torch::dynamo::autograd::NodeCall> call;
    std::shared_ptr<torch::dynamo::autograd::TraceState> state;
    std::unique_ptr<SwapSaved> swap;
};
VALUE compiler_class, compiled_args_class, swap_saved_class;
using CompilerCall = torch::dynamo::autograd::AutogradCompilerCall;
VALUE compiler_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 0, 1);
    return run([&] {
        bool dynamic = argc && SYMBOL_P(argv[0]) && rb_sym2id(argv[0]) == rb_intern("dynamic");
        auto type = dynamic ? torch::dynamo::autograd::SizeInput::DYNAMIC : torch::dynamo::autograd::SizeInput::STATIC;
        return Owned<std::shared_ptr<CompilerCall>>::create(klass, std::make_shared<CompilerCall>(type));
    });
}
VALUE compiler_info(VALUE self) {
    return run([&] {
        auto& c = *Owned<std::shared_ptr<CompilerCall>>::get(self);
        VALUE result = rb_hash_new();
        rb_hash_aset(result, symbol("size_inputs"), ULL2NUM(c.all_size_inputs.size()));
        rb_hash_aset(result, symbol("tensor_args"), ULL2NUM(c.tensor_args.inputs.size()));
        rb_hash_aset(result, symbol("lifted_ivalue_args"), ULL2NUM(c.lifted_ivalue_args.args.size()));
        rb_hash_aset(result, symbol("cpp_tensor_pre_hooks"), ULL2NUM(c.cpp_tensor_pre_hooks.size()));
        return result;
    });
}
// NodeCall argument: a Dynamo::Autograd::NodeCall (kept alive by the result) or a Node (new call 0).
std::shared_ptr<torch::dynamo::autograd::NodeCall> node_call_arg(VALUE value);
VALUE compiled_args_new(VALUE klass, VALUE compiler, VALUE node) {
    return run([&] {
        auto holder = std::make_unique<CompiledHolder>();
        holder->compiler = Owned<std::shared_ptr<CompilerCall>>::get(compiler);
        holder->call = node_call_arg(node);
        holder->args = std::make_unique<CompiledArgs>(*holder->compiler, *holder->call);
        VALUE result = Owned<CompiledHolder>::create(klass, std::move(*holder));
        rb_iv_set(result, "@compiler", compiler);
        rb_iv_set(result, "@node_call", node);
        return result;
    });
}
VALUE compiled_args_key(VALUE self) {
    return run([&] {
        auto& args = *Owned<CompiledHolder>::get(self).args;
        auto key = args.key();
        return rb_str_new(reinterpret_cast<const char*>(key.key), static_cast<long>(key.key_size));
    });
}
std::shared_ptr<torch::dynamo::autograd::TraceState> trace_state_arg(VALUE value);
PyObject* py_compiler_arg(VALUE value);
// new(compiler, node_or_call) or new(compiler, trace_state, py_compiler, node_call).
VALUE swap_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 2, 4);
    if (argc == 3) rb_raise(rb_eArgError, "wrong number of arguments (given 3, expected 2 or 4)");
    return run([&] {
        VALUE compiler = argv[0];
        SwapHolder holder;
        holder.compiler = Owned<std::shared_ptr<CompilerCall>>::get(compiler);
        holder.call = node_call_arg(argv[argc - 1]);
        holder.state = argc == 4 ? trace_state_arg(argv[1])
                                 : std::make_shared<torch::dynamo::autograd::TraceState>(std::vector<std::optional<c10::SymInt>>{}, 0);
        PyObject* py = argc == 4 ? py_compiler_arg(argv[2]) : nullptr;
        holder.swap = std::make_unique<SwapSaved>(*holder.compiler, *holder.state, py, *holder.call);
        VALUE result = Owned<SwapHolder>::create(klass, std::move(holder));
        rb_iv_set(result, "@compiler", compiler);
        rb_iv_set(result, "@arguments", rb_ary_new_from_values(argc, argv));
        return result;
    });
}
CompiledArgs& compiled_args(VALUE value) { return *Owned<CompiledHolder>::get(value).args; }
SwapSaved& swap_saved(VALUE value) { return *Owned<SwapHolder>::get(value).swap; }
VALUE pre_hook_compiled_args(VALUE self, VALUE args) {
    return run([&] {
        object<ag::FunctionPreHook>(self).compiled_args(compiled_args(args));
        return Qnil;
    });
}
VALUE post_hook_compiled_args(VALUE self, VALUE args) {
    return run([&] {
        object<ag::FunctionPostHook>(self).compiled_args(compiled_args(args));
        return Qnil;
    });
}
VALUE acc_hook_compiled_args(VALUE self, VALUE args) {
    return run([&] {
        object<ag::PostAccumulateGradHook>(self).compiled_args(compiled_args(args));
        return Qnil;
    });
}
VALUE acc_hook_apply_with_saved(VALUE self, VALUE tensor, VALUE swap) {
    return run([&] {
        ag::Variable value = In<at::Tensor>(tensor).get();
        object<ag::PostAccumulateGradHook>(self).apply_with_saved(value, swap_saved(swap));
        return Qnil;
    });
}

// ---------------------------------------------------------------------------------------------
// Node methods.
VALUE node_call(VALUE self, VALUE inputs) {
    return engine_run([&] {
        auto& node = node_of(self);
        auto list = vars(inputs);
        return vars_value(gvl::engine([&] { return node(std::move(list)); }));
    });
}
VALUE node_getptr(VALUE self) { return run([&] { return wrap_node(node_of(self).getptr()); }); }
VALUE undefined_input_symbol() { return ID2SYM(rb_intern("undefined_input")); }
VALUE node_add_input_metadata(int argc, VALUE* argv, VALUE self) {
    rb_check_arity(argc, 1, 5);
    return run([&]() -> VALUE {
        auto& node = node_of(self);
        if (argc == 1 && SYMBOL_P(argv[0]) && rb_sym2id(argv[0]) == rb_intern("undefined_input"))
            return UINT2NUM(node.add_input_metadata(ag::Node::undefined_input()));
        if (argc == 1) return UINT2NUM(node.add_input_metadata(In<at::Tensor>(argv[0]).get()));
        rb_check_arity(argc, 4, 5);
        auto options = In<at::TensorOptions>(argv[0]).get();
        List<c10::SymInt> shape(argv[1]);
        std::optional<at::ScalarType> grad_dtype;
        if (argc == 5 && !NIL_P(argv[4])) grad_dtype = In<at::ScalarType>(argv[4]).get();
        return UINT2NUM(node.add_input_metadata(options, shape.get(), In<bool>(argv[2]).get(), In<bool>(argv[3]).get(), grad_dtype));
    });
}
VALUE input_metadata_class = Qnil;
VALUE node_input_metadata(VALUE self, VALUE index) {
    return run([&] {
        auto& node = node_of(self);
        auto i = In<size_t>(index).get();
        TORCH_CHECK(i < node.num_inputs(), "Invalid input index");
        return wrap_shared_as(input_metadata_class, std::make_shared<ag::InputMetadata>(node.input_metadata(i)));
    });
}
VALUE node_mutable_input_metadata(VALUE self, VALUE index) {
    return run([&] {
        auto& node = node_of(self);
        auto i = In<size_t>(index).get();
        TORCH_CHECK(i < node.num_inputs(), "Invalid input index");
        return wrap_borrowed_as(input_metadata_class, node.mutable_input_metadata(i), self);
    });
}
VALUE node_next_edge(VALUE self, VALUE index) {
    return run([&] {
        auto& node = node_of(self);
        auto i = In<size_t>(index).get();
        TORCH_CHECK(i < node.num_outputs(), "Invalid output index");
        return edge_value(node.next_edge(i));
    });
}
VALUE node_set_next_edge(VALUE self, VALUE index, VALUE edge) {
    return run([&] {
        auto& node = node_of(self);
        auto i = In<size_t>(index).get();
        TORCH_CHECK(i < node.num_outputs(), "Invalid output index");
        node.set_next_edge(i, edge_of(edge));
        return Qnil;
    });
}
VALUE node_ranges(ag::Node& node, VALUE value, bool task) {
    if (!RB_TYPE_P(value, T_ARRAY)) {
        auto i = In<size_t>(value).get();
        TORCH_CHECK(i < node.num_outputs(), "Invalid output index");
        return flag(task ? node.task_should_compute_output(i) : node.should_compute_output(i));
    }
    std::vector<ag::IndexRange> ranges;
    for (long i = 0; i < RARRAY_LEN(value); ++i) {
        VALUE pair = rb_ary_entry(value, i);
        if (!RB_TYPE_P(pair, T_ARRAY) || RARRAY_LEN(pair) != 2) throw Mismatch{};
        ranges.emplace_back(In<size_t>(rb_ary_entry(pair, 0)).get(), In<size_t>(rb_ary_entry(pair, 1)).get());
        TORCH_CHECK(ranges.back().first <= ranges.back().second && ranges.back().second <= node.num_outputs(),
                    "Invalid output range");
    }
    return flag(with_ranges([&](Ranges list) {
        return task ? node.task_should_compute_output(list) : node.should_compute_output(list);
    }, ranges));
}
VALUE node_should_compute_output(VALUE self, VALUE value) {
    return run([&] { return node_ranges(node_of(self), value, false); });
}
VALUE node_task_should_compute_output(VALUE self, VALUE value) {
    return run([&] { return node_ranges(node_of(self), value, true); });
}
// Gem-level NodeGuard and GraphTaskGuard (see autograd_engine.hpp): LibTorch 2.8.0 keeps its own
// thread-local in engine.cpp and function.cpp without exported setters.
thread_local NodePtr* guarded_node = nullptr;
NodePtr current_node() {
    if (guarded_node) return *guarded_node;
    return ag::get_current_node();
}
VALUE node_assign_parent(VALUE self) {
    return run([&] {
        auto& node = node_of(self);
        if (guarded_node) node.metadata()->assign_parent(*guarded_node);
        else node.assign_parent();
        return Qnil;
    });
}
VALUE node_metadata(VALUE self) {
    return run([&] { return wrap_borrowed_as(anomaly_metadata_class, *node_of(self).metadata(), self); });
}
VALUE node_add_post_hook(int argc, VALUE* argv, VALUE self) {
    VALUE hook = argc ? argv[0] : Qnil;
    if (NIL_P(hook) && rb_block_given_p()) hook = post_hook_new(0, nullptr, post_hook_class);
    return run([&] {
        auto taken = take<ag::FunctionPostHook>(hook);
        if (auto ruby = dynamic_cast<RubyPostHook*>(taken.get())) ruby->proc.anchor(nullptr, node_of(self).getptr());
        return ULL2NUM(node_of(self).add_post_hook(std::move(taken)));
    });
}
VALUE node_del_post_hook(VALUE self, VALUE key) {
    return run([&] { return flag(node_of(self).del_post_hook(In<uintptr_t>(key).get())); });
}
VALUE node_post_hooks(VALUE self) {
    return run([&] {
        VALUE result = rb_ary_new();
        for (auto& hook : node_of(self).post_hooks())
            rb_ary_push(result, hook ? wrap_borrowed_as(post_hook_class, *hook, self) : Qnil);
        return result;
    });
}
std::unique_ptr<ag::FunctionPreHook> pre_hook_arg(int argc, VALUE* argv) {
    VALUE hook = argc ? argv[0] : Qnil;
    if (NIL_P(hook) && rb_block_given_p()) hook = pre_hook_new(0, nullptr, ruby_pre_hook_class);
    return take<ag::FunctionPreHook>(hook);
}
VALUE node_add_pre_hook(int argc, VALUE* argv, VALUE self) {
    rb_check_arity(argc, 0, 1);
    return run([&] {
        auto hook = pre_hook_arg(argc, argv);
        anchor_hook(hook.get(), self);
        node_of(self).add_pre_hook(std::move(hook));
        return Qnil;
    });
}
VALUE node_add_tensor_pre_hook(int argc, VALUE* argv, VALUE self) {
    rb_check_arity(argc, 0, 1);
    return run([&] {
        auto hook = pre_hook_arg(argc, argv);
        anchor_hook(hook.get(), self);
        node_of(self).add_tensor_pre_hook(std::move(hook));
        return Qnil;
    });
}
VALUE node_add_retains_grad_hook(VALUE self, VALUE hook, VALUE index) {
    return run([&] {
        auto i = In<size_t>(index).get();
        auto taken = take<ag::FunctionPreHook>(hook);
        anchor_hook(taken.get(), self);
        node_of(self).add_retains_grad_hook(std::move(taken), i);
        return Qnil;
    });
}
VALUE node_pop_retains_grad_hook(VALUE self, VALUE index) {
    return run([&]() -> VALUE {
        auto hook = node_of(self).pop_retains_grad_hook(In<size_t>(index).get());
        return hook ? wrap_unique_as(pre_hook_class_for(hook.get()), std::move(hook)) : Qnil;
    });
}
VALUE node_pre_hooks(VALUE self) { return run([&] { return pre_hooks_value(node_of(self).pre_hooks(), self); }); }
VALUE node_tensor_pre_hooks(VALUE self) { return run([&] { return pre_hooks_value(node_of(self).tensor_pre_hooks(), self); }); }
VALUE node_retains_grad_hooks(VALUE self) {
    return run([&] {
        VALUE result = rb_hash_new();
        for (auto& [index, hook] : node_of(self).retains_grad_hooks())
            rb_hash_aset(result, ULL2NUM(index), hook ? wrap_pre_hook(*hook, self) : Qnil);
        return result;
    });
}
VALUE node_tensor_post_acc_grad_hooks(VALUE self) {
    return run([&]() -> VALUE {
        auto& hook = node_of(self).tensor_post_acc_grad_hooks();
        return hook ? wrap_borrowed_as(acc_hook_class, *hook, self) : Qnil;
    });
}
VALUE node_compiled_args(VALUE self, VALUE args) {
    return run([&] {
        node_of(self).compiled_args(compiled_args(args));
        return Qnil;
    });
}
VALUE node_apply_with_saved(VALUE self, VALUE inputs, VALUE swap) {
    return engine_run([&] {
        auto& node = node_of(self);
        TORCH_CHECK(!dynamic_cast<RubyCppNode*>(&node), "CppNode#apply_with_saved requires the Python compiler of compiled autograd");
        auto list = vars(inputs);
        auto& saved = swap_saved(swap);
        return vars_value(gvl::engine([&] { return node.apply_with_saved(list, saved); }));
    });
}
VALUE node_stream(VALUE self) {
    return run([&] { return Out{self, 0, nullptr}(node_of(self).stream()); });
}
VALUE node_simple(VALUE self) {
    ID id = rb_frame_this_func();
    return run([&]() -> VALUE {
        auto& node = node_of(self);
        if (id == rb_intern("num_inputs")) return UINT2NUM(node.num_inputs());
        if (id == rb_intern("num_outputs")) return UINT2NUM(node.num_outputs());
        if (id == rb_intern("sequence_nr")) return ULL2NUM(node.sequence_nr());
        if (id == rb_intern("topological_nr")) return ULL2NUM(node.topological_nr());
        if (id == rb_intern("thread_id")) return ULL2NUM(node.thread_id());
        if (id == rb_intern("name")) return ruby_string(node.name());
        if (id == rb_intern("forward_op_name")) return ruby_string(node.forward_op_name());
        if (id == rb_intern("node_creation_hooks_fired")) return flag(node.node_creation_hooks_fired());
        if (id == rb_intern("device")) return wrap_device(node.device());
        if (id == rb_intern("next_edges")) return edges_value(node.next_edges());
        if (id == rb_intern("clear_input_metadata")) node.clear_input_metadata();
        else if (id == rb_intern("release_variables")) node.release_variables();
        else if (id == rb_intern("will_release_variables")) node.will_release_variables();
        else if (id == rb_intern("release_resources")) node.release_resources();
        else if (id == rb_intern("set_node_creation_hooks_fired")) node.set_node_creation_hooks_fired();
        else if (id == rb_intern("is_traceable")) return flag(node.is_traceable());
        else if (id == rb_intern("passes_state_transparently")) return flag(node.passes_state_transparently());
        else if (id == rb_intern("is_aot_backward")) return flag(node.is_aot_backward());
        return Qnil;
    });
}
// The PyObject slot of a node: its address and the reference counters of the attached object.
// The counters are noexcept, so a missing interpreter or object is reported before the call.
VALUE node_pyobject(VALUE self) {
    ID id = rb_frame_this_func();
    return run([&]() -> VALUE {
        auto& node = node_of(self);
        if (id == rb_intern("pyobj_slot")) return ULL2NUM(reinterpret_cast<uintptr_t>(node.pyobj_slot()));
        c10::impl::getGlobalPyInterpreter();
        if (id == rb_intern("try_incref_pyobject")) return flag(node.try_incref_pyobject());
        TORCH_CHECK(node.pyobj_slot()->load_pyobj(), "No Python object is attached");
        if (id == rb_intern("incref_pyobject")) node.incref_pyobject();
        else node.decref_pyobject();
        return Qnil;
    });
}
VALUE node_one(VALUE self, VALUE value) {
    ID id = rb_frame_this_func();
    return run([&] {
        auto& node = node_of(self);
        if (id == rb_intern("set_sequence_nr")) node.set_sequence_nr(In<uint64_t>(value).get());
        else if (id == rb_intern("update_topological_nr")) node.update_topological_nr(edge_of(value));
        else if (id == rb_intern("add_next_edge")) node.add_next_edge(edge_of(value));
        else if (id == rb_intern("set_next_edges")) node.set_next_edges(edges(value));
        return Qnil;
    });
}

// CppNode<T> for Ruby functions: the context and VariableInfo lists of the node.
RubyCppNode& cpp_node(VALUE self) {
    auto node = dynamic_cast<RubyCppNode*>(&node_of(self));
    TORCH_CHECK(node, "Not a CppNode of a Ruby Function");
    return *node;
}
VALUE variable_info_class = Qnil;
VALUE infos_value(const std::vector<ag::VariableInfo>& infos) {
    VALUE result = rb_ary_new();
    for (const auto& info : infos) rb_ary_push(result, wrap_shared_as(variable_info_class, std::make_shared<ag::VariableInfo>(info)));
    return result;
}
std::vector<ag::VariableInfo> infos(VALUE value) {
    if (!RB_TYPE_P(value, T_ARRAY)) throw Mismatch{};
    std::vector<ag::VariableInfo> result;
    for (long i = 0; i < RARRAY_LEN(value); ++i) result.push_back(object<ag::VariableInfo>(rb_ary_entry(value, i)));
    return result;
}
VALUE cpp_node_call(int argc, VALUE* argv, VALUE self) {
    ID id = rb_frame_this_func();
    return engine_run([&]() -> VALUE {
        auto& node = cpp_node(self);
        if (id == rb_intern("apply")) {
            rb_check_arity(argc, 1, 1);
            auto list = vars(argv[0]);
            return vars_value(gvl::engine([&] { return node.apply(std::move(list)); }));
        }
        if (id == rb_intern("set_ctx_grad_fn")) {
            rb_check_arity(argc, 1, 1);
            node.set_ctx_grad_fn(node_ptr(argv[0]));
            return Qnil;
        }
        rb_check_arity(argc, 0, 0);
        if (id == rb_intern("save_variables_to_ctx")) node.save_variables_to_ctx();
        else if (id == rb_intern("is_variable_input")) return bools_value(node.is_variable_input_);
        else if (id == rb_intern("input_info")) return infos_value(node.input_info_);
        else if (id == rb_intern("output_info")) return infos_value(node.output_info_);
        else if (id == rb_intern("ctx")) {
            auto make = [&] { return TypedData_Wrap_Struct(context_ruby_class, &ag_context_type, nullptr); };
            VALUE object = protect(make);
            RTYPEDDATA_DATA(object) = new AgContext{&node.ctx_, node.is_variable_input_.size(), nullptr, {}};
            rb_iv_set(object, "@owner", self);
            return object;
        }
        return Qnil;
    });
}

// CppNode_apply_functional<T> and CppNode_apply_functional_ivalue<T> with T = the Ruby Function.
VALUE apply_functional(VALUE, VALUE klass, VALUE inputs, VALUE ctx, VALUE is_variable, VALUE output_info, VALUE name) {
    return engine_run([&] {
        auto& context = *context_ref(ctx).ptr;
        context.saved_data[function_name_key] = function_key(klass);
        context.saved_data[function_count_key] = static_cast<int64_t>(RARRAY_LEN(is_variable));
        context_ref(ctx).count = RARRAY_LEN(is_variable);
        auto list = vars(inputs);
        auto flags = bools(is_variable);
        auto info = infos(output_info);
        auto text = string_arg(name);
        return vars_value(gvl::engine([&] {
            return ag::CppNode_apply_functional<RubyFunction>(std::move(list), context, flags, info, text);
        }));
    });
}
VALUE apply_functional_ivalue(VALUE, VALUE klass, VALUE inputs, VALUE args) {
    return engine_run([&] {
        auto list = vars(inputs);
        if (!RB_TYPE_P(args, T_ARRAY)) throw Mismatch{};
        std::vector<c10::IValue> stack;
        for (long i = 0; i < RARRAY_LEN(args); ++i) stack.push_back(argument(rb_ary_entry(args, i), c10::AnyType::get()));
        (void)function_key(klass);
        return vars_value(gvl::engine([&] { return ag::CppNode_apply_functional_ivalue<RubyFunction>(list, stack); }));
    });
}

// ---------------------------------------------------------------------------------------------
// Edge.
VALUE edge_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 0, 2);
    return run([&] {
        if (argc == 0) return wrap_shared_as(klass, std::make_shared<ag::Edge>());
        rb_check_arity(argc, 2, 2);
        return wrap_shared_as(klass, std::make_shared<ag::Edge>(node_ptr(argv[0]), In<uint32_t>(argv[1]).get()));
    });
}
VALUE edge_read(VALUE self) {
    ID id = rb_frame_this_func();
    return run([&]() -> VALUE {
        auto& edge = edge_of(self);
        if (id == rb_intern("is_valid")) return flag(edge.is_valid());
        if (id == rb_intern("input_nr")) return UINT2NUM(edge.input_nr);
        return wrap_node(edge.function);
    });
}
VALUE edge_compare(VALUE self, VALUE other) {
    ID id = rb_frame_this_func();
    return run([&]() -> VALUE {
        if (!rb_typeddata_is_kind_of(other, &Owned<Ref<ag::Edge>>::type)) return id == rb_intern("==") ? Qfalse : Qtrue;
        return flag(id == rb_intern("==") ? edge_of(self) == edge_of(other) : edge_of(self) != edge_of(other));
    });
}

// ---------------------------------------------------------------------------------------------
// Tensor: hooks and backward.
VALUE tensor_grad_fn(VALUE self) {
    return run([&] { return wrap_node(In<at::Tensor>(self).get().grad_fn()); });
}
VALUE tensor_register_hook(int argc, VALUE* argv, VALUE self) {
    rb_check_arity(argc, 0, 1);
    VALUE proc = block_or(argc, argv, 0);
    return run([&] {
        TORCH_CHECK(rb_obj_is_proc(proc), "Expected a block or Proc");
        auto& value = In<at::Tensor>(self).get();
        TORCH_CHECK(value.defined(), "Undefined tensor");
        gvl::drain();
        const at::TensorBase& base = value;
        return UINT2NUM(base.register_hook(tensor_hook(proc, &base)));
    });
}
VALUE tensor_remove_hook(VALUE self, VALUE pos) {
    return run([&] {
        In<at::Tensor>(self).get().remove_hook(In<unsigned>(pos).get());
        return Qnil;
    });
}
VALUE tensor_backward_native(VALUE self, VALUE gradient, VALUE retain, VALUE create, VALUE inputs) {
    return engine_run([&] {
        auto& value = In<at::Tensor>(self).get();
        auto grad = In<at::Tensor>(NIL_P(gradient) ? self : gradient);
        at::Tensor seed = NIL_P(gradient) ? at::Tensor() : grad.get();
        std::optional<bool> keep;
        if (!NIL_P(retain)) keep = In<bool>(retain).get();
        bool graph = In<bool>(create).get();
        std::optional<variable_list> list;
        if (!NIL_P(inputs)) list = vars(inputs);
        gvl::engine([&] {
            std::optional<at::TensorList> refs;
            if (list) refs = at::TensorList(*list);
            value.backward(seed, keep, graph, refs);
        });
        return Qnil;
    });
}

// ---------------------------------------------------------------------------------------------
// Free functions of function.h, custom_function.h and functions/utils.h.
VALUE get_current_node_fn(VALUE) { return run([&] { return wrap_node(current_node()); }); }
VALUE create_gradient_edge_fn(VALUE, VALUE tensor, VALUE node) {
    return run([&] {
        ag::create_gradient_edge(In<at::Tensor>(tensor).get(), node_ptr(node));
        return Qnil;
    });
}
VALUE any_variable_requires_grad_fn(VALUE, VALUE list) {
    return run([&] { return flag(ag::any_variable_requires_grad(vars(list))); });
}
// Variadic templates take their arguments as Ruby arguments: Tensor, nil (undefined), Array.
ag::edge_list collect_edges(int argc, VALUE* argv) {
    ag::edge_list result;
    for (int i = 0; i < argc; ++i) {
        if (RB_TYPE_P(argv[i], T_ARRAY)) {
            auto more = ag::collect_next_edges(vars(argv[i]));
            result.insert(result.end(), more.begin(), more.end());
        } else if (NIL_P(argv[i])) {
            auto more = ag::collect_next_edges(std::optional<ag::Variable>());
            result.insert(result.end(), more.begin(), more.end());
        } else {
            auto more = ag::collect_next_edges(ag::Variable(In<at::Tensor>(argv[i]).get()));
            result.insert(result.end(), more.begin(), more.end());
        }
    }
    return result;
}
VALUE collect_next_edges_fn(int argc, VALUE* argv, VALUE) {
    return run([&] { return edges_value(collect_edges(argc, argv)); });
}
VALUE check_variable_result_fn(VALUE, VALUE original, VALUE result, VALUE name) {
    return run([&] {
        ag::check_variable_result(In<at::Tensor>(original).get(), In<at::Tensor>(result).get(), string_arg(name));
        return Qnil;
    });
}
VALUE is_differentiable_type_fn(VALUE, VALUE dtype) {
    return run([&] { return flag(ag::isDifferentiableType(In<at::ScalarType>(dtype).get())); });
}

// ExtractVariables(is_var, list): the Ruby object owns both vectors; #is_var and #list copy them.
struct Extracted {
    std::vector<bool> is_var;
    variable_list list;
    ag::ExtractVariables extract{is_var, list};
};
void extract_one(ag::ExtractVariables& extract, VALUE value) {
    if (NIL_P(value)) extract(std::optional<at::Tensor>());
    else if (rb_typeddata_is_kind_of(value, &type_descriptor)) extract(In<at::Tensor>(value).get());
    else if (RB_TYPE_P(value, T_ARRAY) && RARRAY_LEN(value) > 0 &&
             rb_typeddata_is_kind_of(rb_ary_entry(value, 0), &type_descriptor)) {
        auto list = vars(value);
        extract(at::TensorList(list));
    } else extract(value);  // Any other value: template operator()(const T&).
}
VALUE extract_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 0, 2);
    return run([&] {
        auto holder = std::make_shared<Extracted>();
        if (argc == 2) {
            holder->is_var = bools(argv[0]);
            holder->list = vars(argv[1]);
        }
        return Owned<std::shared_ptr<Extracted>>::create(klass, holder);
    });
}
VALUE extract_call(VALUE self, VALUE value) {
    return run([&] {
        extract_one(Owned<std::shared_ptr<Extracted>>::get(self)->extract, value);
        return self;
    });
}
VALUE extract_is_var(VALUE self) { return run([&] { return bools_value(Owned<std::shared_ptr<Extracted>>::get(self)->is_var); }); }
VALUE extract_list(VALUE self) { return run([&] { return vars_value(Owned<std::shared_ptr<Extracted>>::get(self)->list); }); }
// extract_vars(is_var, list, *args): the Arrays is_var and list are extended in place.
VALUE extract_vars_fn(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 2, UNLIMITED_ARGUMENTS);
    return run([&] {
        auto is_var = bools(argv[0]);
        auto list = vars(argv[1]);
        size_t old_flags = is_var.size(), old_list = list.size();
        ag::ExtractVariables extract(is_var, list);
        for (int i = 2; i < argc; ++i) extract_one(extract, argv[i]);
        for (size_t i = old_flags; i < is_var.size(); ++i) rb_ary_push(argv[0], flag(is_var[i]));
        for (size_t i = old_list; i < list.size(); ++i) rb_ary_push(argv[1], tensor_or_nil(list[i]));
        return Qnil;
    });
}
VALUE to_output_type_fn(VALUE, VALUE type, VALUE list) {
    return run([&]() -> VALUE {
        if (!RB_TYPE_P(list, T_ARRAY)) throw Mismatch{};
        std::vector<std::optional<ag::Variable>> outputs;
        for (long i = 0; i < RARRAY_LEN(list); ++i) {
            VALUE item = rb_ary_entry(list, i);
            if (NIL_P(item)) outputs.emplace_back();
            else outputs.emplace_back(In<at::Tensor>(item).get());
        }
        auto kind = rb_sym2id(type);
        for (const auto& item : outputs) TORCH_CHECK(item.has_value(), "to_output_type needs defined outputs");
        if (kind == rb_intern("variable")) {
            TORCH_CHECK(!outputs.empty(), "Empty output list");
            return tensor_or_nil(ag::to_output_type<ag::Variable>(outputs));
        }
        if (kind == rb_intern("variable_list")) return vars_value(ag::to_output_type<variable_list>(outputs));
        throw Mismatch{};
    });
}
VALUE to_optional_fn(VALUE, VALUE value) {
    return run([&] {
        if (RB_TYPE_P(value, T_ARRAY)) {
            auto list = vars(value);
            return optional_vars_value(ag::to_optional(list));
        }
        ag::Variable tensor = In<at::Tensor>(value).get();
        return optional_vars_value(ag::to_optional(tensor));
    });
}
// _wrap_outputs(input_vars, non_differentiable, dirty_inputs, raw_outputs, cdata, jvp_user_function,
// to_save_if_setup_context, view_as_self_fn, pure_view = false): sets are given as tensors,
// functions as Procs. The node attached by LibTorch gets the node creation hooks, as in Function::apply.
VALUE wrap_outputs_private(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 8, 9);
    return engine_run([&] {
        auto inputs = vars(argv[0]);
        auto non_diff = impl_set(argv[1]);
        auto dirty = impl_set(argv[2]);
        auto raw = vars(argv[3]);
        std::vector<std::optional<ag::Variable>> outputs;
        for (const auto& item : raw) outputs.emplace_back(item.defined() ? std::optional<ag::Variable>(item) : std::nullopt);
        auto node = node_ptr(argv[4]);
        ag::_jvp_fn_t jvp = [](variable_list, variable_list) -> variable_list {
            TORCH_CHECK(false, "jvp is not implemented for this function");
        };
        if (!NIL_P(argv[5])) {
            auto held = std::make_shared<gvl::Held>(argv[5]);
            jvp = [held](variable_list inputs, variable_list grads) {
                return gvl::callback([&] { return vars(call_proc(held->get(), {vars_value(inputs), vars_value(grads)})); });
            };
        }
        auto to_save = impl_set(argv[6]);
        ag::_view_as_self_fn_t view = [](const at::Tensor& x) { return x.view_as(x); };
        if (!NIL_P(argv[7])) {
            auto held = std::make_shared<gvl::Held>(argv[7]);
            view = [held](const at::Tensor& x) {
                return gvl::callback([&] { return at::Tensor(In<at::Tensor>(call_proc(held->get(), {wrap_tensor(x)})).get()); });
            };
        }
        bool pure_view = argc == 9 && RTEST(argv[8]);
        auto result = gvl::engine([&] {
            NodePtr attached;
            auto wrapped = ag::_wrap_outputs(inputs, non_diff, dirty, outputs, node, jvp, to_save, view, pure_view, attached);
            if (attached) ag::fire_node_creation_hooks(attached);
            return wrapped;
        });
        return optional_vars_value(result);
    });
}
VALUE fire_node_creation_hooks_fn(VALUE, VALUE node) {
    return engine_run([&] {
        auto target = node_ptr(node);
        TORCH_CHECK(target, "Expected a Node");
        gvl::engine([&] { ag::fire_node_creation_hooks(target); });
        return Qnil;
    });
}
// functions/utils.h.
VALUE wrap_outputs_fn(VALUE, VALUE inputs, VALUE outputs) {
    VALUE proc = rb_block_proc();
    return engine_run([&] {
        auto in = vars(inputs);
        auto out = vars(outputs);
        auto held = std::make_shared<gvl::Held>(proc);
        ag::function_constructor ctr = [held](ag::edge_list&& next) {
            return gvl::callback([&] { return node_ptr(call_proc(held->get(), {edges_value(next)})); });
        };
        return vars_value(gvl::engine([&] { return ag::wrap_outputs(in, std::move(out), ctr); }));
    });
}
VALUE check_input_variables_fn(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 3, 5);
    return run([&] {
        auto name = string_arg(argv[0]);
        ag::check_input_variables(name.c_str(), vars(argv[1]), In<int>(argv[2]).get(),
                                  argc > 3 ? In<int>(argv[3]).get() : -1, arg_bool(argc, argv, 4, false));
        return Qnil;
    });
}
struct RequiresGrad {
    ag::ComputeRequiresGrad compute;
};
void requires_grad_one(ag::ComputeRequiresGrad& compute, VALUE value) {
    if (NIL_P(value)) compute(std::optional<at::Tensor>());
    else if (RB_TYPE_P(value, T_ARRAY)) {
        for (const auto& item : vars(value)) compute(item);
    } else compute(In<at::Tensor>(value).get());
}
VALUE requires_grad_new(VALUE klass) { return run([&] { return Owned<RequiresGrad>::create(klass); }); }
VALUE requires_grad_call(VALUE self, VALUE value) {
    return run([&] {
        requires_grad_one(Owned<RequiresGrad>::get(self).compute, value);
        return self;
    });
}
VALUE requires_grad_short(VALUE self) { return run([&] { return flag(Owned<RequiresGrad>::get(self).compute.short_circuit()); }); }
VALUE requires_grad_out(VALUE self) { return run([&] { return flag(Owned<RequiresGrad>::get(self).compute.out); }); }
VALUE compute_requires_grad_fn(int argc, VALUE* argv, VALUE) {
    return run([&] {
        // compute_requires_grad(args...) as in functions/utils.h: false without grad mode.
        if (!c10::GradMode::is_enabled()) return Qfalse;
        ag::ComputeRequiresGrad compute;
        for (int i = 0; i < argc && !compute.short_circuit(); ++i) requires_grad_one(compute, argv[i]);
        return flag(compute.out);
    });
}
VALUE set_history_fn(VALUE, VALUE value, VALUE node) {
    return run([&] {
        auto grad_fn = node_ptr(node);
        if (RB_TYPE_P(value, T_ARRAY)) ag::set_history(vars(value), grad_fn);
        else ag::set_history(In<at::Tensor>(value).get(), grad_fn);
        return Qnil;
    });
}
VALUE is_fw_grad_defined_fn(VALUE, VALUE value) {
    return run([&] {
        if (NIL_P(value)) return flag(ag::isFwGradDefined(std::nullopt));
        return flag(ag::isFwGradDefined(std::optional<at::Tensor>(In<at::Tensor>(value).get())));
    });
}
VALUE is_fw_grad_defined_list_fn(VALUE, VALUE value) {
    return run([&] {
        auto list = vars(value);
        bool optional = false;
        for (long i = 0; i < RARRAY_LEN(value); ++i) optional |= NIL_P(rb_ary_entry(value, i));
        if (optional) {
            c10::List<std::optional<at::Tensor>> items;
            for (const auto& item : list) items.push_back(item.defined() ? std::optional<at::Tensor>(item) : std::nullopt);
            return flag(ag::isFwGradDefinedTensorList(items));
        }
        return flag(ag::isFwGradDefinedTensorList(at::ITensorListRef(list)));
    });
}

// ---------------------------------------------------------------------------------------------
// Anomaly mode, forward AD and the autograd fallbacks.
VALUE anomaly_read(VALUE) {
    ID id = rb_frame_this_func();
    return flag(id == rb_intern("is_enabled") ? ag::AnomalyMode::is_enabled() : ag::AnomalyMode::should_check_nan());
}
VALUE anomaly_set(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 1, 2);
    return run([&] {
        ag::AnomalyMode::set_enabled(In<bool>(argv[0]).get(), arg_bool(argc, argv, 1, true));
        return Qnil;
    });
}
VALUE detect_anomaly_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 0, 1);
    bool check_nan = true;
    if (argc) check_nan = RTEST(argv[0]);
    return guarded<ag::DetectAnomalyGuard>(klass, [&](auto& guard) { guard.emplace(check_nan); });
}
VALUE anomaly_metadata_new(VALUE klass) {
    return run([&] { return wrap_shared_as(klass, std::make_shared<ag::AnomalyMetadata>()); });
}
VALUE anomaly_metadata_call(int argc, VALUE* argv, VALUE self) {
    ID id = rb_frame_this_func();
    return run([&] {
        auto& meta = object<ag::AnomalyMetadata>(self);
        if (id == rb_intern("store_stack")) {
            rb_check_arity(argc, 0, 0);
            meta.store_stack();
        } else if (id == rb_intern("print_stack")) {
            rb_check_arity(argc, 1, 1);
            meta.print_stack(string_arg(argv[0]));
        } else {
            rb_check_arity(argc, 1, 1);
            meta.assign_parent(node_ptr(argv[0]));
        }
        return Qnil;
    });
}
VALUE enter_dual_level_fn(VALUE) { return run([&] { return ULL2NUM(ag::forward_ad::enter_dual_level()); }); }
VALUE exit_dual_level_fn(VALUE, VALUE level) {
    return run([&] {
        ag::forward_ad::exit_dual_level(In<uint64_t>(level).get());
        return Qnil;
    });
}
VALUE fallback_symbol(ag::AutogradFallbackMode mode) {
    switch (mode) {
        case ag::AutogradFallbackMode::Nothing: return symbol("nothing");
        case ag::AutogradFallbackMode::Warn: return symbol("warn");
        default: return symbol("error");
    }
}
VALUE get_fallback_mode_fn(VALUE) { return run([&] { return fallback_symbol(ag::getAutogradFallbackMode()); }); }
VALUE set_fallback_mode_fn(VALUE, VALUE mode) {
    return run([&] {
        if (!SYMBOL_P(mode)) throw Mismatch{};
        ID id = rb_sym2id(mode);
        if (id == rb_intern("nothing")) ag::setAutogradFallbackMode(ag::AutogradFallbackMode::Nothing);
        else if (id == rb_intern("warn")) ag::setAutogradFallbackMode(ag::AutogradFallbackMode::Warn);
        else if (id == rb_intern("error")) ag::setAutogradFallbackMode(ag::AutogradFallbackMode::Error);
        else throw Mismatch{};
        return Qnil;
    });
}
// torch::CppFunction values for Library#impl_function and Library#fallback_function.
VALUE fallback_fn(VALUE) {
    ID id = rb_frame_this_func();
    return run([&] {
        auto make = [&]() -> torch::CppFunction {
            if (id == rb_intern("autograd_not_implemented_fallback")) return ag::autogradNotImplementedFallback();
            if (id == rb_intern("autograd_not_implemented_inplace_or_view_fallback"))
                return ag::autogradNotImplementedInplaceOrViewFallback();
            return ag::basicAutogradNotImplementedFallback();
        };
        return Owned<std::unique_ptr<torch::CppFunction>>::create(cpp_function_class,
                                                                  std::make_unique<torch::CppFunction>(make()));
    });
}
torch::CppFunction take_function(VALUE value) {
    auto& holder = Owned<std::unique_ptr<torch::CppFunction>>::get(value);
    TORCH_CHECK(holder, "CppFunction was already registered");
    auto result = std::move(*holder);
    holder.reset();
    return result;
}
VALUE library_impl_function(VALUE self, VALUE name, VALUE function) {
    return run([&] {
        auto schema = string_arg(name);
        library_ref(self).impl(schema.c_str(), take_function(function));
        return self;
    });
}
VALUE library_fallback_function(VALUE self, VALUE function) {
    return run([&] {
        library_ref(self).fallback(take_function(function));
        return self;
    });
}

// NodeGuard and TypeAndSize.
VALUE node_guard_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 1, 1);
    VALUE node = argv[0];
    struct Guard {
        NodePtr node;
        NodePtr* previous;
        explicit Guard(NodePtr n) : node(std::move(n)), previous(guarded_node) { guarded_node = &node; }
        ~Guard() { guarded_node = previous; }
    };
    NodePtr target;
    return guarded<Guard>(klass, [&](auto& guard) { guard.emplace(node_ptr(node)); });
}
VALUE type_and_size_class;
VALUE type_and_size_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 0, 1);
    return run([&] {
        if (!argc) return wrap_shared_as(klass, std::make_shared<ag::TypeAndSize>());
        return wrap_shared_as(klass, std::make_shared<ag::TypeAndSize>(In<at::Tensor>(argv[0]).get()));
    });
}
VALUE type_and_size_zeros(VALUE self) {
    return run([&] {
        auto& value = object<ag::TypeAndSize>(self);
        return wrap_tensor(at::zeros_symint(value.sym_sizes, value.options));  // TypeAndSize::zeros (function.cpp).
    });
}
VALUE type_and_size_read(VALUE self) {
    ID id = rb_frame_this_func();
    return run([&] {
        auto& value = object<ag::TypeAndSize>(self);
        if (id == rb_intern("options")) return Out{self, 0, nullptr}(value.options);
        return Out{self, 0, nullptr}(value.sym_sizes);
    });
}

// SavedVariableHooks implemented by two Procs: pack receives the tensor, unpack returns it.
struct RubySavedHooks : ag::SavedVariableHooks {
    gvl::Held pack, unpack;
    RubySavedHooks(VALUE p, VALUE u) : pack(p), unpack(u) {}
    void call_pack_hook(const at::Tensor& tensor) override {
        gvl::callback([&] { call_proc(pack.get(), {wrap_tensor(tensor)}); });
    }
    at::Tensor call_unpack_hook() override {
        return gvl::callback([&] { return at::Tensor(In<at::Tensor>(call_proc(unpack.get(), {})).get()); });
    }
};
// A Python unpack hook as the address of its PyObject; nil for hooks written in Ruby or C++.
VALUE python_address(const std::optional<c10::SafePyObject>& object) {
    return object ? ULL2NUM(reinterpret_cast<uintptr_t>(object->ptr(&object->pyinterpreter()))) : Qnil;
}
VALUE saved_hooks_new(VALUE klass, VALUE pack, VALUE unpack) {
    return run([&] {
        TORCH_CHECK(rb_obj_is_proc(pack) && rb_obj_is_proc(unpack), "Expected pack and unpack Procs");
        return wrap_unique_as<ag::SavedVariableHooks>(klass, std::make_unique<RubySavedHooks>(pack, unpack));
    });
}
VALUE saved_hooks_call(int argc, VALUE* argv, VALUE self) {
    ID id = rb_frame_this_func();
    return engine_run([&]() -> VALUE {
        auto& hooks = object<ag::SavedVariableHooks>(self);
        if (id == rb_intern("call_pack_hook")) {
            rb_check_arity(argc, 1, 1);
            at::Tensor value = In<at::Tensor>(argv[0]).get();
            gvl::engine([&] { hooks.call_pack_hook(value); });
            return Qnil;
        }
        rb_check_arity(argc, 0, 0);
        if (id == rb_intern("call_unpack_hook")) return wrap_tensor(gvl::engine([&] { return hooks.call_unpack_hook(); }));
        if (id == rb_intern("retrieve_unpack_hook")) return python_address(hooks.retrieve_unpack_hook());
        auto data = hooks.retrieve_unpack_hook_data();
        return data ? rb_ary_new_from_args(2, Qnil, Qnil) : Qnil;
    });
}

void register_autograd_nodes(VALUE mod) {
    ag_module = rb_const_get(mod, rb_intern("Autograd"));
    VALUE weak = rb_const_get(rb_const_get(rb_cObject, rb_intern("ObjectSpace")), rb_intern("WeakMap"));
    node_wrappers = rb_class_new_instance(0, nullptr, weak);
    rb_gc_register_address(&node_wrappers);

    // Custom functions and AutogradContext.
    context_ruby_class = subclass(ag_module, "AutogradContext", rb_cObject);
    rb_global_variable(&context_ruby_class);
    AG_SDEF(context_ruby_class, "new", autograd_context_new, -1);
    for (auto name : {"get_saved_variables", "save_for_backward", "mark_dirty", "mark_non_differentiable",
                      "needs_input_grad", "set_materialize_grads", "get_and_bump_dirty", "get_non_differentiable",
                      "close", "saved_data", "[]", "[]="})
        rb_define_method(context_ruby_class, name, RUBY_METHOD_FUNC(context_call), -1);
    VALUE function = rb_define_class_under(ag_module, "Function", rb_cObject);
    AG_SDEF(function, "apply", function_apply, 1);

    // Node and its subclasses.
    node_class = object_class<ag::Node>;
    rb_global_variable(&node_class);
    AG_SDEF(node_class, "new", node_new, -1);
    cpp_node_class = subclass(ag_module, "CppNode", node_class);
    traceable_class = subclass(ag_module, "TraceableFunction", node_class);
    rb_global_variable(&cpp_node_class);
    rb_global_variable(&traceable_class);
    for (auto name : {"num_inputs", "num_outputs", "sequence_nr", "topological_nr", "thread_id", "name", "device",
                      "next_edges", "clear_input_metadata", "release_variables", "will_release_variables",
                      "is_traceable", "passes_state_transparently", "is_aot_backward", "forward_op_name",
                      "node_creation_hooks_fired", "set_node_creation_hooks_fired", "release_resources"})
        rb_define_method(node_class, name, RUBY_METHOD_FUNC(node_simple), 0);
    for (auto name : {"pyobj_slot", "incref_pyobject", "decref_pyobject", "try_incref_pyobject"})
        rb_define_method(node_class, name, RUBY_METHOD_FUNC(node_pyobject), 0);
    for (auto name : {"set_sequence_nr", "update_topological_nr", "add_next_edge", "set_next_edges"})
        rb_define_method(node_class, name, RUBY_METHOD_FUNC(node_one), 1);
    AG_DEF(node_class, "call", node_call, 1);
    AG_DEF(node_class, "getptr", node_getptr, 0);
    AG_DEF(node_class, "add_input_metadata", node_add_input_metadata, -1);
    AG_DEF(node_class, "input_metadata", node_input_metadata, 1);
    AG_DEF(node_class, "mutable_input_metadata", node_mutable_input_metadata, 1);
    AG_DEF(node_class, "stream", node_stream, 0);
    AG_DEF(node_class, "next_edge", node_next_edge, 1);
    AG_DEF(node_class, "set_next_edge", node_set_next_edge, 2);
    AG_DEF(node_class, "should_compute_output", node_should_compute_output, 1);
    AG_DEF(node_class, "task_should_compute_output", node_task_should_compute_output, 1);
    AG_DEF(node_class, "assign_parent", node_assign_parent, 0);
    AG_DEF(node_class, "metadata", node_metadata, 0);
    AG_DEF(node_class, "add_post_hook", node_add_post_hook, -1);
    AG_DEF(node_class, "del_post_hook", node_del_post_hook, 1);
    AG_DEF(node_class, "post_hooks", node_post_hooks, 0);
    AG_DEF(node_class, "add_pre_hook", node_add_pre_hook, -1);
    AG_DEF(node_class, "add_tensor_pre_hook", node_add_tensor_pre_hook, -1);
    AG_DEF(node_class, "add_retains_grad_hook", node_add_retains_grad_hook, 2);
    AG_DEF(node_class, "pop_retains_grad_hook", node_pop_retains_grad_hook, 1);
    AG_DEF(node_class, "pre_hooks", node_pre_hooks, 0);
    AG_DEF(node_class, "tensor_pre_hooks", node_tensor_pre_hooks, 0);
    AG_DEF(node_class, "retains_grad_hooks", node_retains_grad_hooks, 0);
    AG_DEF(node_class, "tensor_post_acc_grad_hooks", node_tensor_post_acc_grad_hooks, 0);
    AG_DEF(node_class, "compiled_args", node_compiled_args, 1);
    AG_DEF(node_class, "apply_with_saved", node_apply_with_saved, 2);
    for (auto name : {"apply", "set_ctx_grad_fn", "save_variables_to_ctx", "is_variable_input", "input_info",
                      "output_info", "ctx"})
        rb_define_method(cpp_node_class, name, RUBY_METHOD_FUNC(cpp_node_call), -1);

    // Edge.
    edge_class = define_class<ag::Edge>(ag_module, "Edge");
    AG_SDEF(edge_class, "new", edge_new, -1);
    for (auto name : {"is_valid", "input_nr", "function"}) rb_define_method(edge_class, name, RUBY_METHOD_FUNC(edge_read), 0);
    AG_DEF(edge_class, "==", edge_compare, 1);
    AG_DEF(edge_class, "!=", edge_compare, 1);

    // Hooks.
    pre_hook_class = define_class<ag::FunctionPreHook>(ag_module, "FunctionPreHook");
    AG_SDEF(pre_hook_class, "new", pre_hook_new, -1);
    AG_DEF(pre_hook_class, "call", pre_hook_call, 1);
    AG_DEF(pre_hook_class, "compiled_args", pre_hook_compiled_args, 1);
    ruby_pre_hook_class = pre_hook_class;
    tensor_pre_hook_class = subclass(ag_module, "CppFunctionTensorPreHook", pre_hook_class);
    single_pre_hook_class = subclass(ag_module, "CppFunctionSingleTensorPreHook", pre_hook_class);
    rb_global_variable(&tensor_pre_hook_class);
    rb_global_variable(&single_pre_hook_class);
    AG_SDEF(tensor_pre_hook_class, "new", tensor_pre_hook_new, 2);
    AG_SDEF(single_pre_hook_class, "new", single_pre_hook_new, -1);
    post_hook_class = define_class<ag::FunctionPostHook>(ag_module, "FunctionPostHook");
    AG_SDEF(post_hook_class, "new", post_hook_new, -1);
    AG_DEF(post_hook_class, "call", post_hook_call, 2);
    AG_DEF(post_hook_class, "compiled_args", post_hook_compiled_args, 1);
    acc_hook_class = define_class<ag::PostAccumulateGradHook>(ag_module, "PostAccumulateGradHook");
    AG_SDEF(acc_hook_class, "new", acc_hook_new, -1);
    AG_DEF(acc_hook_class, "call", acc_hook_call, 1);
    AG_DEF(acc_hook_class, "compiled_args", acc_hook_compiled_args, 1);
    AG_DEF(acc_hook_class, "apply_with_saved", acc_hook_apply_with_saved, 2);
    saved_hooks_class = define_class<ag::SavedVariableHooks>(ag_module, "SavedVariableHooks");
    AG_SDEF(saved_hooks_class, "new", saved_hooks_new, 2);
    for (auto name : {"call_pack_hook", "call_unpack_hook", "retrieve_unpack_hook_data", "retrieve_unpack_hook"})
        rb_define_method(saved_hooks_class, name, RUBY_METHOD_FUNC(saved_hooks_call), -1);

    // Compiled autograd objects.
    VALUE dynamo = rb_define_module_under(rb_define_module_under(mod, "Dynamo"), "Autograd");
    compiler_class = subclass(dynamo, "AutogradCompilerCall", rb_cObject);
    rb_global_variable(&compiler_class);
    AG_SDEF(compiler_class, "new", compiler_new, -1);
    AG_DEF(compiler_class, "info", compiler_info, 0);
    compiled_args_class = subclass(dynamo, "CompiledNodeArgs", rb_cObject);
    rb_global_variable(&compiled_args_class);
    AG_SDEF(compiled_args_class, "new", compiled_args_new, 2);
    AG_DEF(compiled_args_class, "key", compiled_args_key, 0);
    swap_saved_class = subclass(dynamo, "SwapSavedVariables", rb_cObject);
    rb_global_variable(&swap_saved_class);
    AG_SDEF(swap_saved_class, "new", swap_new, -1);

    // Tensor.
    AG_DEF(tensor_class, "grad_fn", tensor_grad_fn, 0);
    AG_DEF(tensor_class, "register_hook", tensor_register_hook, -1);
    AG_DEF(tensor_class, "remove_hook", tensor_remove_hook, 1);
    rb_define_private_method(tensor_class, "_backward_native", RUBY_METHOD_FUNC(tensor_backward_native), 4);

    // Free functions.
    AG_SDEF(ag_module, "get_current_node", get_current_node_fn, 0);
    AG_SDEF(ag_module, "create_gradient_edge", create_gradient_edge_fn, 2);
    AG_SDEF(ag_module, "any_variable_requires_grad", any_variable_requires_grad_fn, 1);
    AG_SDEF(ag_module, "collect_next_edges", collect_next_edges_fn, -1);
    AG_SDEF(ag_module, "check_variable_result", check_variable_result_fn, 3);
    AG_SDEF(ag_module, "is_differentiable_type", is_differentiable_type_fn, 1);
    AG_SDEF(ag_module, "extract_vars", extract_vars_fn, -1);
    AG_SDEF(ag_module, "to_output_type", to_output_type_fn, 2);
    AG_SDEF(ag_module, "to_optional", to_optional_fn, 1);
    AG_SDEF(ag_module, "_wrap_outputs", wrap_outputs_private, -1);
    AG_SDEF(ag_module, "fire_node_creation_hooks", fire_node_creation_hooks_fn, 1);
    AG_SDEF(ag_module, "wrap_outputs", wrap_outputs_fn, 2);
    AG_SDEF(ag_module, "check_input_variables", check_input_variables_fn, -1);
    AG_SDEF(ag_module, "compute_requires_grad", compute_requires_grad_fn, -1);
    AG_SDEF(ag_module, "set_history", set_history_fn, 2);
    AG_SDEF(ag_module, "is_fw_grad_defined", is_fw_grad_defined_fn, 1);
    AG_SDEF(ag_module, "is_fw_grad_defined_tensor_list", is_fw_grad_defined_list_fn, 1);
    AG_SDEF(ag_module, "cpp_node_apply_functional", apply_functional, 6);
    AG_SDEF(ag_module, "cpp_node_apply_functional_ivalue", apply_functional_ivalue, 3);
    VALUE extract = subclass(ag_module, "ExtractVariables", rb_cObject);
    AG_SDEF(extract, "new", extract_new, -1);
    AG_DEF(extract, "call", extract_call, 1);
    AG_DEF(extract, "is_var", extract_is_var, 0);
    AG_DEF(extract, "list", extract_list, 0);
    VALUE requires_class = subclass(ag_module, "ComputeRequiresGrad", rb_cObject);
    AG_SDEF(requires_class, "new", requires_grad_new, 0);
    AG_DEF(requires_class, "call", requires_grad_call, 1);
    AG_DEF(requires_class, "short_circuit", requires_grad_short, 0);
    AG_DEF(requires_class, "out", requires_grad_out, 0);

    // Modes, forward AD, fallbacks.
    VALUE anomaly = rb_define_module_under(ag_module, "AnomalyMode");
    AG_SDEF(anomaly, "is_enabled", anomaly_read, 0);
    AG_SDEF(anomaly, "should_check_nan", anomaly_read, 0);
    AG_SDEF(anomaly, "set_enabled", anomaly_set, -1);
    define_guard(ag_module, "DetectAnomalyGuard", detect_anomaly_new);
    anomaly_metadata_class = define_class<ag::AnomalyMetadata>(ag_module, "AnomalyMetadata");
    AG_SDEF(anomaly_metadata_class, "new", anomaly_metadata_new, 0);
    for (auto name : {"store_stack", "print_stack", "assign_parent"})
        rb_define_method(anomaly_metadata_class, name, RUBY_METHOD_FUNC(anomaly_metadata_call), -1);
    VALUE forward = rb_define_module_under(ag_module, "ForwardAD");
    AG_SDEF(forward, "enter_dual_level", enter_dual_level_fn, 0);
    AG_SDEF(forward, "exit_dual_level", exit_dual_level_fn, 1);
    AG_SDEF(ag_module, "get_autograd_fallback_mode", get_fallback_mode_fn, 0);
    AG_SDEF(ag_module, "set_autograd_fallback_mode", set_fallback_mode_fn, 1);
    for (auto name : {"autograd_not_implemented_fallback", "autograd_not_implemented_inplace_or_view_fallback",
                      "basic_autograd_not_implemented_fallback"})
        rb_define_singleton_method(ag_module, name, RUBY_METHOD_FUNC(fallback_fn), 0);
    // CppFunction keeps Object's allocator: lib/rbtorch_ai/library.rb builds Ruby kernels with
    // CppFunction.new, the autograd fallbacks return native handles of the same class.
    cpp_function_class = rb_define_class_under(mod, "CppFunction", rb_cObject);
    rb_global_variable(&cpp_function_class);
    AG_DEF(cpp_function_class, "close", Owned<std::unique_ptr<torch::CppFunction>>::close, 0);
    VALUE library = rb_const_get(mod, rb_intern("Library"));
    AG_DEF(library, "impl_function", library_impl_function, 2);
    AG_DEF(library, "fallback_function", library_fallback_function, 1);

    define_guard(ag_module, "NodeGuard", node_guard_new);
    type_and_size_class = define_class<ag::TypeAndSize>(ag_module, "TypeAndSize");
    AG_SDEF(type_and_size_class, "new", type_and_size_new, -1);
    AG_DEF(type_and_size_class, "zeros", type_and_size_zeros, 0);
    AG_DEF(type_and_size_class, "options", type_and_size_read, 0);
    AG_DEF(type_and_size_class, "sym_sizes", type_and_size_read, 0);
}

}  // namespace simple
}  // namespace rbtorch
