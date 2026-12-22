// Stage 1.5: GraphTask, InputBuffer, InputMetadata and the declarations of LibTorch 2.15.0 that
// libtorch_cpu.so does not export. Their definitions below follow the 2.15.0 sources
// (engine.cpp, cpp_hook.cpp, utils/warnings.cpp, input_buffer.cpp) line by line. The thread-local
// current graph task and current node of engine.cpp and function.cpp are static there, so the
// guards of this file keep their own thread-locals; Autograd.get_current_* reads them first.

namespace torch::autograd {
std::shared_ptr<GraphTask>* rbtorch_current_task() {
    thread_local std::shared_ptr<GraphTask> task;
    return &task;
}
namespace {
void check_single_result(const at::TensorBase& value, const at::TensorBase& result, const std::string& hook_name) {
    TORCH_CHECK(value.defined(), "can't replace an empty gradient with a non-empty value");
    torch::autograd::check_variable_result(value, result, hook_name);
}
std::atomic<uint64_t> rbtorch_graph_task_id{0};
}  // namespace

CppFunctionTensorPreHook::CppFunctionTensorPreHook(std::shared_ptr<hooks_list> hooks, size_t value_idx)
    : hooks_(std::move(hooks)), value_idx_(value_idx) {}

variable_list CppFunctionTensorPreHook::operator()(const variable_list& values) {
    auto value = values[value_idx_];
    for (const auto i : c10::irange(hooks_->size())) {
        auto& hook = (*hooks_)[i];
        if (!hook) continue;
        auto res = hook(value);
        if (!res.defined()) continue;
        check_single_result(value, res, std::to_string(i));
        value = std::move(res);
    }
    variable_list results(values);
    results[value_idx_] = std::move(value);
    return results;
}

CppFunctionSingleTensorPreHook::CppFunctionSingleTensorPreHook(
    std::function<at::TensorBase(const at::TensorBase&)> hook, size_t value_idx)
    : hook_(std::move(hook)), value_idx_(value_idx) {}

variable_list CppFunctionSingleTensorPreHook::operator()(const variable_list& values) {
    const auto& value = values[value_idx_];
    auto res = hook_(value);
    TORCH_INTERNAL_ASSERT(!res.defined(),
                          "CppFunctionSingleTensorPreHook currently only supports hooks that don't return");
    variable_list results(values);
    return results;
}

void CppFunctionSingleTensorPreHook::compiled_args(torch::dynamo::autograd::CompiledNodeArgs& args) const {
    args.add_cpp_single_tensor_pre_hook(hook_, value_idx_);
}

namespace utils {
void DelayWarningHandler::process(const c10::Warning& warning) {
    std::lock_guard<std::mutex> lock(mutex_);
    warnings_.push_back(warning);
}
void DelayWarningHandler::replay_warnings() {
    std::lock_guard<std::mutex> lock(mutex_);
    TORCH_INTERNAL_ASSERT(c10::WarningUtils::get_warning_handler() != this,
                          "DelayWarningHandler cannot replay warnings into itself, this will cause a deadlock");
    for (const auto& warning : warnings_) c10::warn(warning);
}
}  // namespace utils

GraphTask::GraphTask(bool keep_graph, bool grad_mode, int reentrant_depth, std::shared_ptr<ReadyQueue> cpu_ready_queue,
                     c10::SmallVector<Node*, 4> graph_roots, bool exit_on_error)
    : keep_graph_(keep_graph),
      graph_roots_(std::move(graph_roots)),
      owner_(NO_DEVICE),
      reentrant_depth_(reentrant_depth),
      exit_on_error_(exit_on_error),
      cpu_ready_queue_(std::move(cpu_ready_queue)),
      future_result_(c10::make_intrusive<at::ivalue::Future>(c10::ListType::create(c10::TensorType::get()))),
      id_(rbtorch_graph_task_id.fetch_add(1, std::memory_order_relaxed)) {
    thread_locals_.set_grad_mode(grad_mode);
}

bool GraphTask::completed() {
    return outstanding_tasks_.load() == 0 || (exit_on_error_ && has_error_.load());
}

void GraphTask::mark_as_completed_and_run_post_processing() {
    if (future_completed_.exchange(true)) {
        future_result_->wait();
        return;
    }
    try {
        std::unique_lock<std::mutex> lock(mutex_);
        exec_post_processing();
        std::vector<Variable> vars = std::move(captured_vars_);
        lock.unlock();
        future_result_->markCompleted(vars);
    } catch (std::exception&) {
        future_result_->setErrorIfNeeded(std::current_exception());
    }
}

void GraphTask::exec_post_processing() {
    TORCH_CHECK(not_ready_.empty(), "could not compute gradients for some functions");
    GraphTaskGuard guard(shared_from_this());
    std::unique_lock<std::mutex> cb_lock(final_callbacks_lock_);
    std::vector<c10::Stream> caller_current_streams_filtered;
    if (!leaf_streams.empty()) {
        for (const auto& leaf_stream : leaf_streams) {
            const auto& caller_current_stream = caller_current_streams_[leaf_stream.device_index()];
            if (caller_current_stream.has_value() && caller_current_stream != leaf_stream) {
                if (caller_current_stream->is_capturing() != leaf_stream.is_capturing()) {
                    if (at::globalContext().overrideStaleCaptureStream()) {
                        TORCH_WARN_ONCE("Skipping the end-of-backward sync between a leaf stream and the caller's "
                                        "current stream because exactly one of them is capturing a CUDA graph (see "
                                        "torch.autograd.graph.set_override_stale_capture_stream).");
                        continue;
                    }
                    TORCH_CHECK(false, "During CUDA graph capture, autograd tried to synchronize streams across the "
                                "capture boundary (leaf stream ", leaf_stream.id(), " on device ",
                                static_cast<int>(leaf_stream.device_index()),
                                leaf_stream.is_capturing() ? " is capturing but the caller's stream is not"
                                                           : " is not capturing but the caller's stream is",
                                "), which would invalidate the capture. A common cause is an autograd leaf from warmup "
                                "holding a stale stream. Either run warmup on the capture stream, delete references to "
                                "the autograd graph (e.g. `del loss`) before capture, call backward() with the "
                                "capturing stream current, or call "
                                "torch.autograd.graph.set_override_stale_capture_stream(True).");
                }
                auto event = c10::Event{leaf_stream.device_type()};
                event.record(leaf_stream);
                caller_current_stream->wait(event);
            }
        }
        caller_current_streams_filtered.reserve(caller_current_streams_.size());
        for (const auto& opt_stream : caller_current_streams_)
            if (opt_stream.has_value()) caller_current_streams_filtered.push_back(*opt_stream);
    }
    {
        c10::MultiStreamGuard g(caller_current_streams_filtered);
        at::ThreadLocalStateGuard tls_guard(this->thread_locals_);
        for (size_t i = 0; i < final_callbacks_.size(); ++i) {
            cb_lock.unlock();
            final_callbacks_[i]();
            cb_lock.lock();
        }
    }
}

void GraphTask::set_exception_without_signal(const c10::intrusive_ptr<Node>& fn) {
    if (!has_error_.exchange(true)) {
        if (AnomalyMode::is_enabled() && fn) fn->metadata()->print_stack(fn->name());
    }
}

void GraphTask::set_exception(std::exception_ptr eptr, const c10::intrusive_ptr<Node>& fn) {
    set_exception_without_signal(fn);
    if (!future_completed_.exchange(true)) future_result_->setError(std::move(eptr));
}

void GraphTask::stash_current_streams() {
    const auto accelerator = at::getAccelerator(true).value();
    const auto guard = c10::impl::VirtualGuardImpl{accelerator};
    auto num_devices = guard.deviceCount();
    caller_current_streams_.resize(num_devices);
    if (num_devices > 0) {
        for (c10::DeviceIndex idx = 0; idx < num_devices; idx++) {
            if (at::globalContext().getAcceleratorHooksInterface().hasPrimaryContext(idx))
                caller_current_streams_[idx] = guard.getStream({accelerator, idx});
            else caller_current_streams_[idx] = std::nullopt;
        }
    }
}

void GraphTask::init_to_execute(Node& graph_root, const edge_list& outputs, bool accumulate_grad, uint64_t min_topo_nr) {
    int output_idx = 0;
    for (auto& output_edge : outputs) {
        Node* output = output_edge.function.get();
        auto& info = exec_info_[output];
        if (accumulate_grad) info.needed_ = true;
        else {
            if (!info.captures_) info.captures_ = std::make_unique<std::vector<ExecInfo::Capture>>();
            info.captures_->emplace_back(output_edge.input_nr, output_idx++);
        }
    }
    captured_vars_.resize(output_idx);

    struct Frame {
        Frame(Node* fn) : fn_(fn) {}
        Node* fn_{};
        size_t next_next_fn_{};
        Node* get_next_fn() {
            const auto& next = fn_->next_edges();
            auto num_next = next.size();
            while (next_next_fn_ < num_next) {
                auto fn = next[next_next_fn_++].function.get();
                if (fn) return fn;
            }
            return nullptr;
        }
    };
    auto nodeShouldExecute = [this](Node* fn) {
        auto it = exec_info_.find(fn);
        return it != exec_info_.end() && it->second.should_execute();
    };
    std::vector<Frame> stack;
    std::unordered_set<Node*> seen;
    stack.emplace_back(&graph_root);
    exec_info_.emplace(stack.back().fn_, ExecInfo());
    while (!stack.empty()) {
        auto& frame = stack.back();
        const auto fn = frame.fn_;
        Node* child_fn = nullptr;
        while ((child_fn = frame.get_next_fn()) && !seen.emplace(child_fn).second) {
            if (nodeShouldExecute(child_fn)) exec_info_[fn].needed_ = true;
        }
        if (child_fn) {
            if (child_fn->topological_nr() < min_topo_nr) continue;
            stack.emplace_back(child_fn);
        } else {
            stack.pop_back();
            if (nodeShouldExecute(fn) && !stack.empty()) exec_info_[stack.back().fn_].needed_ = true;
        }
    }
}

// input_buffer.cpp.
std::optional<c10::Stream> maybe_override_stale_capture_stream(const std::optional<c10::Stream>& node_stream,
                                                               const std::optional<c10::Stream>& capturing_stream,
                                                               const std::string& node_name) {
    TORCH_INTERNAL_ASSERT(node_stream.has_value() && !node_stream->is_capturing(),
                          "maybe_override_stale_capture_stream: node_stream must be set and non-capturing");
    TORCH_INTERNAL_ASSERT(capturing_stream.has_value() && capturing_stream->is_capturing(),
                          "maybe_override_stale_capture_stream: capturing_stream must be set and capturing");
    if (at::globalContext().overrideStaleCaptureStream()) return capturing_stream;
    TORCH_CHECK(node_stream->id() != 0, "During CUDA graph capture, autograd node '", node_name,
                "' has a stale reference to the default stream (stream 0) from warmup. This will invalidate the capture "
                "because cudaStreamWaitEvent on the default stream pulls a non-capturing stream into the graph.\n\n"
                "To fix, either:\n"
                "  (a) Run warmup on the same stream that capture will use, or\n"
                "  (b) Delete references to the loss / autograd graph (e.g. `del loss`) before capture, or\n"
                "  (c) Call torch.autograd.graph.set_override_stale_capture_stream(True) to automatically redirect "
                "stale nodes to the capturing stream.");
    return node_stream;
}

// Gem-level current graph task (see the note at the top of this file).
GraphTaskGuard::GraphTaskGuard(std::shared_ptr<GraphTask> graph_task) : last_graph_task_(std::move(graph_task)) {
    std::swap(last_graph_task_, *rbtorch_current_task());
}
GraphTaskGuard::~GraphTaskGuard() { restore_current_graph_task(); }
void GraphTaskGuard::restore_current_graph_task() { *rbtorch_current_task() = std::move(last_graph_task_); }
}  // namespace torch::autograd

namespace rbtorch {
namespace simple {
using GraphTask = ag::GraphTask;
using ExecInfo = GraphTask::ExecInfo;
using Capture = ExecInfo::Capture;
using GradCaptureHook = Capture::GradCaptureHook;
VALUE graph_task_class, exec_info_class, capture_class, capture_hook_class, ready_queue_class, input_buffer_class;

GraphTask& task_of(VALUE value) { return object<GraphTask>(value); }
std::shared_ptr<GraphTask> task_ptr(VALUE value) {
    auto& ref = Owned<Ref<GraphTask>>::get(value);
    TORCH_CHECK(ref.owned, "Borrowed graph task");
    return ref.owned;
}
// The current graph task: the gem guard first, then the engine (exported getters only).
std::shared_ptr<GraphTask> own_task() { return *ag::rbtorch_current_task(); }

VALUE ready_queue_new(VALUE klass) {
    return run([&] { return Owned<std::shared_ptr<ag::ReadyQueue>>::create(klass, std::make_shared<ag::ReadyQueue>()); });
}
VALUE graph_task_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 3, 6);
    return run([&] {
        std::shared_ptr<ag::ReadyQueue> queue;
        if (argc > 3 && !NIL_P(argv[3])) queue = Owned<std::shared_ptr<ag::ReadyQueue>>::get(argv[3]);
        else queue = std::make_shared<ag::ReadyQueue>();
        c10::SmallVector<ag::Node*, 4> roots;
        VALUE kept = rb_ary_new();
        if (argc > 4) {
            if (!RB_TYPE_P(argv[4], T_ARRAY)) throw Mismatch{};
            for (long i = 0; i < RARRAY_LEN(argv[4]); ++i) {
                roots.push_back(&node_of(rb_ary_entry(argv[4], i)));
                rb_ary_push(kept, rb_ary_entry(argv[4], i));
            }
        }
        auto task = std::make_shared<GraphTask>(In<bool>(argv[0]).get(), In<bool>(argv[1]).get(), In<int>(argv[2]).get(),
                                                queue, roots, arg_bool(argc, argv, 5, false));
        VALUE result = wrap_shared_as(klass, task);
        rb_iv_set(result, "@graph_roots", kept);
        return result;
    });
}
VALUE wrap_exec_info(ExecInfo& info, VALUE owner) { return wrap_borrowed_as(exec_info_class, info, owner); }
VALUE exec_info_value(const std::unordered_map<ag::Node*, ExecInfo>& map, VALUE owner) {
    VALUE result = rb_hash_new();
    for (auto& [node, info] : map)
        rb_hash_aset(result, wrap_node_ptr(node), wrap_exec_info(const_cast<ExecInfo&>(info), owner));
    return result;
}
VALUE nodes_value(const std::vector<ag::Node*>& nodes) {
    VALUE result = rb_ary_new();
    for (auto node : nodes) rb_ary_push(result, wrap_node_ptr(node));
    return result;
}
VALUE graph_task_call(int argc, VALUE* argv, VALUE self) {
    ID id = rb_frame_this_func();
    return engine_run([&]() -> VALUE {
        auto& task = task_of(self);
        if (id == rb_intern("init_to_execute")) {
            rb_check_arity(argc, 4, 4);
            task.init_to_execute(node_of(argv[0]), edges(argv[1]), In<bool>(argv[2]).get(), In<uint64_t>(argv[3]).get());
            return Qnil;
        }
        if (id == rb_intern("set_exception")) {
            rb_check_arity(argc, 2, 2);
            auto error = std::make_exception_ptr(std::runtime_error(string_arg(argv[0])));
            task.set_exception(error, node_ptr(argv[1]));
            return Qnil;
        }
        if (id == rb_intern("set_exception_without_signal")) {
            rb_check_arity(argc, 1, 1);
            task.set_exception_without_signal(node_ptr(argv[0]));
            return Qnil;
        }
        rb_check_arity(argc, 0, 0);
        if (id == rb_intern("stash_current_streams")) task.stash_current_streams();
        else if (id == rb_intern("can_checkpoint")) return flag(task.can_checkpoint());
        else if (id == rb_intern("completed")) return flag(task.completed());
        else if (id == rb_intern("mark_as_completed_and_run_post_processing"))
            gvl::engine([&] { task.mark_as_completed_and_run_post_processing(); });
        else if (id == rb_intern("exec_info")) return exec_info_value(task.exec_info_, self);
        else if (id == rb_intern("id")) return ULL2NUM(task.id_);
        else if (id == rb_intern("keep_graph")) return flag(task.keep_graph_);
        else if (id == rb_intern("has_error")) return flag(task.has_error_.load());
        else if (id == rb_intern("captured_vars")) return vars_value(task.captured_vars_);
        else if (id == rb_intern("future_completed")) return flag(task.future_result_->completed());
        else if (id == rb_intern("future_error")) {
            if (!task.future_result_->completed() || !task.future_result_->hasError()) return Qnil;
            return ruby_string(task.future_result_->tryRetrieveErrorMessage());
        }
        return Qnil;
    });
}
VALUE exec_info_new(VALUE klass) { return run([&] { return wrap_shared_as(klass, std::make_shared<ExecInfo>()); }); }
VALUE exec_info_should_execute(VALUE self) { return run([&] { return flag(object<ExecInfo>(self).should_execute()); }); }
VALUE exec_info_needed(VALUE self) { return run([&] { return flag(object<ExecInfo>(self).needed_); }); }
VALUE exec_info_captures(VALUE self) {
    return run([&]() -> VALUE {
        auto& info = object<ExecInfo>(self);
        if (!info.captures_) return Qnil;
        VALUE result = rb_ary_new();
        for (auto& capture : *info.captures_) rb_ary_push(result, wrap_borrowed_as(capture_class, capture, self));
        return result;
    });
}
VALUE capture_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 1, 2);
    return run([&] {
        if (argc == 1) return wrap_shared_as(klass, std::make_shared<Capture>(std::move(object<Capture>(argv[0]))));
        return wrap_shared_as(klass, std::make_shared<Capture>(In<int>(argv[0]).get(), In<int>(argv[1]).get()));
    });
}
VALUE capture_assign(VALUE self, VALUE other) {
    return run([&] {
        object<Capture>(self) = std::move(object<Capture>(other));
        return self;
    });
}
VALUE capture_read(VALUE self) {
    ID id = rb_frame_this_func();
    return run([&] {
        auto& capture = object<Capture>(self);
        return INT2NUM(id == rb_intern("input_idx") ? capture.input_idx_ : capture.output_idx_);
    });
}
struct RubyCaptureHook : GradCaptureHook {
    gvl::Held proc;
    explicit RubyCaptureHook(VALUE p) : proc(p) {}
    at::Tensor operator()(const at::Tensor& grad) override {
        return gvl::callback([&] { return at::Tensor(In<at::Tensor>(call_proc(proc.get(), {tensor_or_nil(grad)})).get()); });
    }
};
VALUE capture_hook_new(int argc, VALUE* argv, VALUE klass) {
    VALUE proc = block_or(argc, argv, 0);
    return run([&] {
        TORCH_CHECK(rb_obj_is_proc(proc), "Expected a block or Proc");
        return wrap_unique_as<GradCaptureHook>(klass, std::make_unique<RubyCaptureHook>(proc));
    });
}
VALUE capture_hook_call(VALUE self, VALUE grad) {
    return engine_run([&] {
        auto& hook = object<GradCaptureHook>(self);
        at::Tensor value = In<at::Tensor>(grad).get();
        return wrap_tensor(gvl::engine([&] { return hook(value); }));
    });
}
VALUE capture_get_hooks(VALUE self) {
    return run([&] {
        VALUE result = rb_ary_new();
        for (auto& hook : object<Capture>(self).DO_NOT_USE_DEPRECATED_get_capture_hooks())
            rb_ary_push(result, wrap_borrowed_as(capture_hook_class, *hook, self));
        return result;
    });
}
VALUE capture_register_hook(VALUE self, VALUE hook) {
    return run([&] {
        object<Capture>(self).DO_NOT_USE_DEPRECATED_register_capture_hook(take<GradCaptureHook>(hook));
        return Qnil;
    });
}
VALUE graph_task_guard_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 1, 1);
    VALUE task = argv[0];
    return guarded<ag::GraphTaskGuard>(klass, [&](auto& guard) { guard.emplace(task_ptr(task)); });
}
VALUE graph_task_guard_restore(VALUE self) {
    auto box = static_cast<GuardBox*>(rb_check_typeddata(self, &guard_box_type));
    return run([&]() -> VALUE {
        TORCH_CHECK(box, "Guard outside active scope");
        box->finish();
        return Qnil;
    });
}

// get_current_graph_task_* and add_node_to_current_graph_task_exec_info.
std::vector<ag::Node*> execution_order(const std::shared_ptr<GraphTask>& task) {
    // get_current_graph_task_execution_order of engine.cpp for the gem-level graph task.
    if (!task) return {};
    TORCH_CHECK(!c10::AutogradState::get_tls_state().get_multithreading_enabled(),
                "get_current_graph_task_execution_order expects the current backward to be "
                "executed with multithreading disabled");
    const bool check_exec_info = !task->exec_info_.empty();
    std::vector<ag::Node*> out{};
    std::unordered_map<ag::Node*, int> dependencies = task->dependencies_;
    auto compare_seq_nr = [](ag::Node* n1, ag::Node* n2) { return n1->sequence_nr() < n2->sequence_nr(); };
    std::priority_queue<ag::Node*, std::vector<ag::Node*>, decltype(compare_seq_nr)> heap(compare_seq_nr);
    for (ag::Node* ptr : task->graph_roots_) heap.push(ptr);
    while (!heap.empty()) {
        ag::Node* fn = heap.top();
        heap.pop();
        out.push_back(fn);
        for (const auto& edge : fn->next_edges()) {
            ag::Node* next_ptr = edge.function.get();
            if (!next_ptr) continue;
            if (check_exec_info) {
                auto it = task->exec_info_.find(next_ptr);
                if (it == task->exec_info_.end() || !it->second.should_execute()) continue;
            }
            auto it = dependencies.find(edge.function.get());
            TORCH_INTERNAL_ASSERT(it != dependencies.end());
            if (--it->second == 0) {
                dependencies.erase(it);
                heap.push(next_ptr);
            }
        }
    }
    return out;
}
VALUE current_task_fn(int argc, VALUE* argv, VALUE) {
    ID id = rb_frame_this_func();
    return engine_run([&]() -> VALUE {
        auto task = own_task();
        if (id == rb_intern("add_node_to_current_graph_task_exec_info")) {
            rb_check_arity(argc, 1, 1);
            auto& node = node_of(argv[0]);
            if (task) task->exec_info_[&node].needed_ = true;
            else {
                auto map = ag::get_current_graph_task_exec_info();
                TORCH_CHECK(map, "No current graph task");
                const_cast<std::unordered_map<ag::Node*, ExecInfo>*>(map)->operator[](&node).needed_ = true;
            }
            return Qnil;
        }
        rb_check_arity(argc, 0, 0);
        if (id == rb_intern("get_current_graph_task_id")) return INT2NUM(task ? task->id_ : ag::get_current_graph_task_id());
        if (id == rb_intern("get_current_graph_task_keep_graph"))
            return flag(task ? task->keep_graph_ : ag::get_current_graph_task_keep_graph());
        if (id == rb_intern("get_current_graph_task_execution_order"))
            return nodes_value(task ? execution_order(task) : ag::get_current_graph_task_execution_order());
        if (id == rb_intern("get_current_graph_task_nodes_in_graph")) {
            auto set = task ? &task->nodes_in_graph_ : ag::get_current_graph_task_nodes_in_graph();
            if (!set) return Qnil;
            return nodes_value(std::vector<ag::Node*>(set->begin(), set->end()));
        }
        auto map = task ? &task->exec_info_ : ag::get_current_graph_task_exec_info();
        return map ? exec_info_value(*map, Qnil) : Qnil;
    });
}

// Gradients accumulated so far for the inputs of the node that is running (nil where none can be
// updated in place). It reads the engine's own graph task, so a GraphTaskGuard does not affect it.
VALUE input_grad_buffers_fn(VALUE, VALUE node) {
    return engine_run([&] {
        auto target = node_ptr(node);
        TORCH_CHECK(target, "Expected a Node");
        return vars_value(gvl::engine([&] { return ag::get_current_input_grad_buffers(target.get()); }));
    });
}
VALUE stale_capture_stream_fn(VALUE, VALUE node_stream, VALUE capturing, VALUE name) {
    return run([&] {
        return Out{Qnil, 0, nullptr}(ag::maybe_override_stale_capture_stream(In<std::optional<c10::Stream>>(node_stream).get(),
                                                                          In<std::optional<c10::Stream>>(capturing).get(),
                                                                          string_arg(name)));
    });
}

// InputBuffer.
ag::InputBuffer& buffer_of(VALUE value) { return object<ag::InputBuffer>(value); }
VALUE input_buffer_new(VALUE klass, VALUE value) {
    return run([&] {
        if (RB_TYPE_P(value, T_ARRAY)) return wrap_shared_as(klass, std::make_shared<ag::InputBuffer>(vars(value)));
        if (RB_INTEGER_TYPE_P(value)) return wrap_shared_as(klass, std::make_shared<ag::InputBuffer>(In<size_t>(value).get()));
        return wrap_shared_as(klass, std::make_shared<ag::InputBuffer>(std::move(buffer_of(value))));
    });
}
VALUE input_buffer_assign(VALUE self, VALUE other) {
    return run([&] {
        buffer_of(self) = std::move(buffer_of(other));
        return self;
    });
}
// add(pos, var, producer_stream = nil, consumer_stream = nil, fn = nil): LibTorch 2.15.0 passes the
// consuming node, which it reads only when both streams are given.
VALUE input_buffer_add(int argc, VALUE* argv, VALUE self) {
    rb_check_arity(argc, 2, 5);
    return run([&] {
        auto& buffer = buffer_of(self);
        auto pos = In<size_t>(argv[0]).get();
        TORCH_CHECK(pos < buffer.buffer.size(), "Invalid buffer position");
        ag::Variable value = NIL_P(argv[1]) ? ag::Variable() : ag::Variable(In<at::Tensor>(argv[1]).get());
        std::optional<c10::Stream> producer, consumer;
        if (argc > 2) producer = In<std::optional<c10::Stream>>(argv[2]).get();
        if (argc > 3) consumer = In<std::optional<c10::Stream>>(argv[3]).get();
        ag::Node* fn = argc > 4 && !NIL_P(argv[4]) ? &node_of(argv[4]) : nullptr;
        TORCH_CHECK(fn || !producer || !consumer, "InputBuffer#add needs the consuming node when both streams are given");
        buffer.add(pos, std::move(value), producer, consumer, fn);
        return Qnil;
    });
}
VALUE input_buffer_at(VALUE self, VALUE pos) {
    return run([&] {
        auto& buffer = buffer_of(self);
        auto i = In<size_t>(pos).get();
        TORCH_CHECK(i < buffer.buffer.size(), "Invalid buffer position");
        return tensor_or_nil(buffer[i]);
    });
}
VALUE input_buffer_direct(VALUE self, VALUE pos, VALUE producer, VALUE consumer) {
    return run([&] {
        auto& buffer = buffer_of(self);
        auto i = In<size_t>(pos).get();
        TORCH_CHECK(i < buffer.buffer.size(), "Invalid buffer position");
        return tensor_or_nil(buffer.get_for_direct_accumulation(i, In<std::optional<c10::Stream>>(producer).get(),
                                                                In<std::optional<c10::Stream>>(consumer).get()));
    });
}
VALUE input_buffer_size(VALUE self) { return run([&] { return ULL2NUM(buffer_of(self).buffer.size()); }); }
// InputBuffer::variables (input_buffer.cpp, not exported): moves the buffer out.
VALUE input_buffer_variables(VALUE, VALUE value) {
    return run([&] {
        ag::InputBuffer moved = std::move(buffer_of(value));
        std::vector<ag::Variable> result = std::move(moved.buffer);
        return vars_value(result);
    });
}

// InputMetadata.
std::optional<at::ScalarType> grad_dtype_arg(VALUE value) {
    return NIL_P(value) ? std::nullopt : std::optional<at::ScalarType>(In<at::ScalarType>(value).get());
}
VALUE grad_dtype_value(std::optional<at::ScalarType> value) { return value ? Out{Qnil, 0, nullptr}(*value) : Qnil; }
ag::InputMetadata& metadata_of(VALUE value) { return object<ag::InputMetadata>(value); }
VALUE input_metadata_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 0, 5);
    return run([&] {
        if (argc == 0) return wrap_shared_as(klass, std::make_shared<ag::InputMetadata>());
        if (argc == 1) return wrap_shared_as(klass, std::make_shared<ag::InputMetadata>(In<at::Tensor>(argv[0]).get()));
        rb_check_arity(argc, 4, 5);
        std::optional<at::ScalarType> grad_dtype;
        if (argc == 5) grad_dtype = grad_dtype_arg(argv[4]);
        ag::MetadataShape shape;
        if (RB_TYPE_P(argv[1], T_ARRAY)) {
            ag::SymIntSmallVec sizes;
            for (const auto& item : List<c10::SymInt>(argv[1]).value) sizes.push_back(item);
            shape = sizes;
        } else shape = at::Tensor(In<at::Tensor>(argv[1]).get());
        return wrap_shared_as(klass, std::make_shared<ag::InputMetadata>(In<at::TensorOptions>(argv[0]).get(), shape,
                                                                         In<bool>(argv[2]).get(), In<bool>(argv[3]).get(),
                                                                         grad_dtype));
    });
}
VALUE input_metadata_read(VALUE self) {
    ID id = rb_frame_this_func();
    return run([&]() -> VALUE {
        auto& meta = metadata_of(self);
        Out out{self, 0, nullptr};
        if (id == rb_intern("options")) return out(meta.options());
        if (id == rb_intern("dtype")) return out(meta.dtype());
        if (id == rb_intern("grad_dtype")) return grad_dtype_value(meta.grad_dtype());
        if (id == rb_intern("device")) return out(meta.device());
        if (id == rb_intern("layout")) return out(meta.layout());
        if (id == rb_intern("stream")) return out(meta.stream());
        if (id == rb_intern("is_tensor_subclass")) return flag(meta.is_tensor_subclass());
        if (id == rb_intern("zeros_like")) return wrap_tensor(meta.zeros_like());
        if (id == rb_intern("was_default_constructed")) return flag(meta.was_default_constructed());
        if (id == rb_intern("is_cpp_nested_tensor")) return flag(meta.is_cpp_nested_tensor());
        if (id == rb_intern("is_nested_tensor")) return flag(meta.is_nested_tensor());
        if (id == rb_intern("shape_as_dim_vector")) return out(meta.shape_as_dim_vector());
        return out(c10::SymIntArrayRef(meta.mutable_shape_as_dim_vector()));
    });
}
VALUE input_metadata_set_grad_dtype(VALUE self, VALUE dtype) {
    return run([&] {
        metadata_of(self).set_grad_dtype(grad_dtype_arg(dtype));
        return Qnil;
    });
}
VALUE input_metadata_tensor(VALUE self, VALUE value) {
    ID id = rb_frame_this_func();
    return run([&]() -> VALUE {
        auto& meta = metadata_of(self);
        auto& grad = In<at::Tensor>(value).get();
        if (id == rb_intern("is_same_shape")) return flag(meta.is_same_shape(grad));
        if (id == rb_intern("is_expandable_to_shape")) return flag(meta.is_expandable_to_shape(grad));
        at::Tensor copy = grad;
        return wrap_tensor(meta.reduce_grad(copy));
    });
}
VALUE input_metadata_maybe_reduce(VALUE self, VALUE index, VALUE grad) {
    VALUE proc = rb_block_proc();
    return run([&] {
        auto& meta = metadata_of(self);
        auto held = std::make_shared<gvl::Held>(proc);
        std::function<std::string(const std::string&)> format = [held](const std::string& text) {
            return gvl::callback([&] { return string_arg(call_proc(held->get(), {ruby_string(text)})); });
        };
        try {
            return wrap_tensor(meta.maybe_reduce(In<size_t>(index).get(), In<at::Tensor>(grad).get(), format));
        } catch (const gvl::CallbackError& e) {
            rb_set_errinfo(e.error->get());
            throw RubyError{e.state};
        }
    });
}
VALUE input_metadata_message(VALUE self, VALUE index, VALUE grad) {
    return run([&] {
        return ruby_string(metadata_of(self).incompatible_shape_error_message(In<size_t>(index).get(), In<at::Tensor>(grad).get()).str());
    });
}

void register_autograd_engine(VALUE) {
    graph_task_class = define_class<GraphTask>(ag_module, "GraphTask");
    AG_SDEF(graph_task_class, "new", graph_task_new, -1);
    for (auto name : {"init_to_execute", "set_exception", "set_exception_without_signal", "stash_current_streams",
                      "can_checkpoint", "completed", "mark_as_completed_and_run_post_processing", "exec_info", "id",
                      "keep_graph", "has_error", "captured_vars", "future_completed", "future_error"})
        rb_define_method(graph_task_class, name, RUBY_METHOD_FUNC(graph_task_call), -1);
    exec_info_class = define_class<ExecInfo>(graph_task_class, "ExecInfo");
    AG_SDEF(exec_info_class, "new", exec_info_new, 0);
    AG_DEF(exec_info_class, "should_execute", exec_info_should_execute, 0);
    AG_DEF(exec_info_class, "needed", exec_info_needed, 0);
    AG_DEF(exec_info_class, "captures", exec_info_captures, 0);
    capture_class = define_class<Capture>(exec_info_class, "Capture");
    AG_SDEF(capture_class, "new", capture_new, -1);
    AG_DEF(capture_class, "assign", capture_assign, 1);
    AG_DEF(capture_class, "input_idx", capture_read, 0);
    AG_DEF(capture_class, "output_idx", capture_read, 0);
    AG_DEF(capture_class, "do_not_use_deprecated_get_capture_hooks", capture_get_hooks, 0);
    AG_DEF(capture_class, "do_not_use_deprecated_register_capture_hook", capture_register_hook, 1);
    capture_hook_class = define_class<GradCaptureHook>(capture_class, "GradCaptureHook");
    AG_SDEF(capture_hook_class, "new", capture_hook_new, -1);
    AG_DEF(capture_hook_class, "call", capture_hook_call, 1);
    ready_queue_class = subclass(ag_module, "ReadyQueue", rb_cObject);
    rb_global_variable(&ready_queue_class);
    AG_SDEF(ready_queue_class, "new", ready_queue_new, 0);
    VALUE guard = define_guard(ag_module, "GraphTaskGuard", graph_task_guard_new);
    AG_DEF(guard, "restore_current_graph_task", graph_task_guard_restore, 0);
    for (auto name : {"get_current_graph_task_exec_info", "get_current_graph_task_nodes_in_graph",
                      "get_current_graph_task_keep_graph", "get_current_graph_task_execution_order",
                      "get_current_graph_task_id", "add_node_to_current_graph_task_exec_info"})
        rb_define_singleton_method(ag_module, name, RUBY_METHOD_FUNC(current_task_fn), -1);

    AG_SDEF(ag_module, "get_current_input_grad_buffers", input_grad_buffers_fn, 1);
    AG_SDEF(ag_module, "maybe_override_stale_capture_stream", stale_capture_stream_fn, 3);

    input_buffer_class = define_class<ag::InputBuffer>(ag_module, "InputBuffer");
    AG_SDEF(input_buffer_class, "new", input_buffer_new, 1);
    AG_SDEF(input_buffer_class, "variables", input_buffer_variables, 1);
    AG_DEF(input_buffer_class, "assign", input_buffer_assign, 1);
    AG_DEF(input_buffer_class, "add", input_buffer_add, -1);
    AG_DEF(input_buffer_class, "get_for_direct_accumulation", input_buffer_direct, 3);
    AG_DEF(input_buffer_class, "[]", input_buffer_at, 1);
    AG_DEF(input_buffer_class, "size", input_buffer_size, 0);

    input_metadata_class = define_class<ag::InputMetadata>(ag_module, "InputMetadata");
    AG_SDEF(input_metadata_class, "new", input_metadata_new, -1);
    for (auto name : {"options", "dtype", "device", "layout", "stream", "is_tensor_subclass", "zeros_like",
                      "was_default_constructed", "is_cpp_nested_tensor", "is_nested_tensor", "shape_as_dim_vector",
                      "mutable_shape_as_dim_vector", "grad_dtype"})
        rb_define_method(input_metadata_class, name, RUBY_METHOD_FUNC(input_metadata_read), 0);
    for (auto name : {"is_same_shape", "is_expandable_to_shape", "reduce_grad"})
        rb_define_method(input_metadata_class, name, RUBY_METHOD_FUNC(input_metadata_tensor), 1);
    AG_DEF(input_metadata_class, "set_grad_dtype", input_metadata_set_grad_dtype, 1);
    AG_DEF(input_metadata_class, "maybe_reduce", input_metadata_maybe_reduce, 2);
    AG_DEF(input_metadata_class, "incompatible_shape_error_message", input_metadata_message, 2);
}

}  // namespace simple
}  // namespace rbtorch
