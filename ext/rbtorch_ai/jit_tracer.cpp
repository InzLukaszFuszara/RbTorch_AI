// SPDX-License-Identifier: GPL-3.0-only
// Stage 1.8: torch::jit::tracer. Tracing records ATen calls made by Ruby code in the traced
// block; the block runs in the calling Ruby thread, which holds the thread-local tracing state.
#include <torch/csrc/jit/frontend/tracer.h>
#include "jit_common.hpp"

namespace rbtorch {
namespace jit {
void stash_int_array_ref_elem(const std::string&, size_t, size_t, const at::Tensor&);
void stash_value(const std::string&, size_t, const at::Tensor&, const c10::TypePtr&);
namespace tr = torch::jit::tracer;
namespace {
using StateH = Owned<std::shared_ptr<tr::TracingState>>;
using NoWarnH = Owned<tr::NoWarn>;
using FrameH = Owned<tr::WithNestedTracingFrame>;
using PauseH = Owned<std::function<void()>>;
VALUE state_class, nowarn_class, frame_class, stash_class, resume_class, trace_ref_class;

std::shared_ptr<tr::TracingState>& state(VALUE v) {
    auto& s = StateH::get(v);
    TORCH_CHECK(s, "Empty tracing state");
    return s;
}
VALUE wrap_state(std::shared_ptr<tr::TracingState> s) { return s ? StateH::create(state_class, std::move(s)) : Qnil; }

// Process-wide Ruby callbacks for the C function pointers of the tracer.
VALUE& warn_proc() { static VALUE p = Qnil; return p; }
VALUE& location_proc() { static VALUE p = Qnil; return p; }
VALUE& callstack_proc() { static VALUE p = Qnil; return p; }
void ruby_warn(const std::string& msg) {
    gvl::callback([&] { VALUE a = rstr(msg); call_proc(warn_proc(), 1, &a); });
}
void ruby_location(Node* n) {
    gvl::callback([&] { VALUE a = wrap_node(n); call_proc(location_proc(), 1, &a); });
}
std::vector<tj::StackEntry> ruby_callstack() {
    return gvl::callback([&] {
        VALUE out = call_proc(callstack_proc(), 0, nullptr);
        std::vector<tj::StackEntry> entries;
        for (long i = 0; i < RARRAY_LEN(out); ++i) {
            VALUE e = rb_ary_entry(out, i);
            entries.push_back(tj::StackEntry{str(rb_ary_entry(e, 0)), range(rb_ary_entry(e, 1))});
        }
        return entries;
    });
}
void keep_proc(VALUE& slot, VALUE proc) {
    if (NIL_P(slot) && !NIL_P(proc)) rb_gc_register_address(&slot);
    slot = proc;
}

// addInputs: the overload is chosen from the Ruby value or from the `as` symbol
// (:tensor_list, :int_list, :float_list, :bool_list, :symint, :generator, :layout, :memory_format,
//  :scalar_type, :device, :stream, :string, :optional_tensor_list, :object, :dimname_list).
void add_inputs(Node* n, const char* name, VALUE v, VALUE as) {
    std::string kind = NIL_P(as) ? "" : rb_id2name(SYM2ID(as));
    if (kind == "tensor_list" || (kind.empty() && RB_TYPE_P(v, T_ARRAY) && RARRAY_LEN(v) && rb_typeddata_is_kind_of(rb_ary_entry(v, 0), &type_descriptor))) {
        tr::addInputs(n, name, tensors(v), false);
        return;
    }
    if (kind == "optional_tensor_list") {
        c10::List<std::optional<at::Tensor>> l;
        for (long i = 0; i < RARRAY_LEN(v); ++i) {
            VALUE x = rb_ary_entry(v, i);
            l.push_back(NIL_P(x) ? std::optional<at::Tensor>() : std::optional<at::Tensor>(tensor_arg(x)));
        }
        tr::addInputs(n, name, l);
        return;
    }
    if (kind == "bool_list") {
        std::vector<bool> bs;
        for (long i = 0; i < RARRAY_LEN(v); ++i) bs.push_back(boolean(rb_ary_entry(v, i)));
        tr::addInputs(n, name, bs);
        return;
    }
    if (kind == "float_list" || (kind.empty() && RB_TYPE_P(v, T_ARRAY) && RARRAY_LEN(v) && RB_FLOAT_TYPE_P(rb_ary_entry(v, 0)))) {
        std::vector<double> xs;
        for (long i = 0; i < RARRAY_LEN(v); ++i) xs.push_back(NUM2DBL(rb_ary_entry(v, i)));
        tr::addInputs(n, name, c10::ArrayRef<double>(xs));
        return;
    }
    if (kind == "int_list" || (kind.empty() && RB_TYPE_P(v, T_ARRAY))) {
        auto xs = ints(v);
        tr::addInputs(n, name, c10::ArrayRef<int64_t>(xs));
        return;
    }
    if (kind == "symint") {
        tr::addInputs(n, name, c10::SymInt(i64(v)));
        return;
    }
    if (kind == "scalar_type") { tr::addInputs(n, name, dtype(v)); return; }
    if (kind == "device") { tr::addInputs(n, name, as_device(v)); return; }
    if (kind == "layout") { tr::addInputs(n, name, argument(v, c10::LayoutType::get()).toLayout()); return; }
    if (kind == "memory_format") { tr::addInputs(n, name, argument(v, c10::MemoryFormatType::get()).toMemoryFormat()); return; }
    if (kind == "generator") { tr::addInputs(n, name, std::optional<at::Generator>(ivalue(v).toGenerator())); return; }
    if (kind == "stream") { tr::addInputs(n, name, ivalue(v).toStream()); return; }
    if (kind == "object") { tr::addInputs(n, name, object_ptr(v)); return; }
    if (kind == "string" || RB_TYPE_P(v, T_STRING)) { auto s = str(v); tr::addInputs(n, name, std::string_view(s)); return; }
    if (NIL_P(v)) { tr::addInputs(n, name, std::optional<at::Tensor>()); return; }
    if (rb_typeddata_is_kind_of(v, &type_descriptor)) { tr::addInputs(n, name, tensor(v)); return; }
    if (v == Qtrue || v == Qfalse) { tr::addInputs(n, name, v == Qtrue); return; }
    if (RB_INTEGER_TYPE_P(v)) { tr::addInputs(n, name, static_cast<int64_t>(i64(v))); return; }
    if (RB_FLOAT_TYPE_P(v)) { tr::addInputs(n, name, NUM2DBL(v)); return; }
    tr::addInputs(n, name, argument(v, c10::NumberType::get()).toScalar());
}
}  // namespace

void register_tracer(VALUE jit) {
    VALUE t = rb_define_module_under(jit, "Tracer");
    state_class = define_class(t, "TracingState");
    nowarn_class = define_class(t, "NoWarn");
    frame_class = define_class(t, "WithNestedTracingFrame");
    stash_class = rb_define_module_under(t, "ArgumentStash");
    resume_class = define_class(t, "Resume");
    trace_ref_class = rb_define_class_under(stash_class, "IntArrayRefTrace", rb_cArray);
    for (VALUE* k : {&state_class, &nowarn_class, &frame_class, &stash_class, &resume_class, &trace_ref_class})
        rb_global_variable(k);
    rb_define_const(t, "WARN_PYTHON_DATAFLOW", rb_str_freeze(rb_str_new_cstr(tr::WARN_PYTHON_DATAFLOW)));
    rb_define_const(t, "WARN_CONSTRUCTOR", rb_str_freeze(rb_str_new_cstr(tr::WARN_CONSTRUCTOR)));
    rb_define_const(t, "WARN_RESIZE", rb_str_freeze(rb_str_new_cstr(tr::WARN_RESIZE)));
    // TracingState.
    VALUE s = state_class;
    JSDEF(s, "new", 0, 0, return StateH::create(self, std::make_shared<tr::TracingState>()););
    JDEF(s, "graph", 0, 0, return wrap_graph(state(self)->graph););
    JDEF(s, "strict", 0, 0, return flag(state(self)->strict););
    JDEF(s, "force_outplace", 0, 0, return flag(state(self)->force_outplace););
    JDEF(s, "warn", 0, 0, return flag(state(self)->warn););
    JDEF(s, "enter_frame", 0, 0, state(self)->enterFrame(); return Qnil;);
    JDEF(s, "leave_frame", 0, 0, state(self)->leaveFrame(); return Qnil;);
    JDEF(s, "set_value", 2, 2, state(self)->setValue(ivalue(argv[0]), value(argv[1])); return Qnil;);
    JDEF(s, "del_value", 1, 1, state(self)->delValue(ivalue(argv[0])); return Qnil;);
    JDEF(s, "get_value", 1, 1, return wrap_value(state(self)->getValue(ivalue(argv[0]))););
    JDEF(s, "get_output", 2, 2, return wrap_value(state(self)->getOutput(ivalue(argv[0]), size_arg(argv[1]))););
    JDEF(s, "has_value", 1, 1, return flag(state(self)->hasValue(ivalue(argv[0]))););
    JDEF(s, "create_node", 2, 2, return wrap_node(state(self)->createNode(symbol(argv[0]), size_arg(argv[1]))););
    JDEF(s, "insert_node", 1, 1, state(self)->insertNode(node(argv[0])); return Qnil;);
    JDEF(s, "close", 0, 0, return StateH::close(self););
    // Module functions.
    JSDEF(t, "get_tracing_state", 0, 0, return wrap_state(tr::getTracingState()););
    JSDEF(t, "set_tracing_state", 1, 1, tr::setTracingState(NIL_P(argv[0]) ? nullptr : state(argv[0])); return Qnil;);
    JSDEF(t, "is_tracing", 0, 0, return flag(tr::isTracing()););
    JSDEF(t, "abandon", 0, 0, tr::abandon(); return Qnil;);
    JSDEF(t, "get_value_trace", 1, 1, return wrap_value(tr::getValueTrace(ivalue(argv[0]))););
    JSDEF(t, "set_value_trace", 2, 2, tr::setValueTrace(ivalue(argv[0]), value(argv[1])); return Qnil;);
    JSDEF(t, "del_value_trace", 1, 1, tr::delValueTrace(ivalue(argv[0])); return Qnil;);
    JSDEF(t, "set_output", 2, 2, tr::setOutput(value(argv[0]), tensor_arg(argv[1])); return Qnil;);
    JSDEF(t, "get_size_of", 2, 2, return wrap_tensor(tr::getSizeOf(tensor_arg(argv[0]), i64(argv[1]))););
    JSDEF(t, "get_numel_of", 1, 1, return wrap_tensor(tr::getNumelOf(tensor_arg(argv[0]))););
    JSDEF(t, "ensure_unique_if_out_of_placed", 2, 2, {
        auto name = str(argv[0]);
        if (NIL_P(argv[1])) tr::ensureUniqueIfOutOfPlaced(name.c_str(), std::optional<at::Tensor>());
        else tr::ensureUniqueIfOutOfPlaced(name.c_str(), tensor_arg(argv[1]));
        return Qnil;
    });
    JSDEF(t, "add_inputs", 3, 4, {
        auto name = str(argv[1]);
        add_inputs(node(argv[0]), name.c_str(), argv[2], JARG(3, Qnil));
        return Qnil;
    });
    JSDEF(t, "add_output", 2, 2, {
        Node* n = node(argv[0]);
        if (RB_TYPE_P(argv[1], T_ARRAY)) tr::addOutput(n, tensors(argv[1]));
        else if (rb_typeddata_is_kind_of(argv[1], &type_descriptor)) tr::addOutput(n, tensor(argv[1]));
        else {
            auto v = ivalue(argv[1]);
            if (v.isTensorList()) tr::addOutput(n, v.toTensorList());
            else tr::addOutput(n, v.toObject());
        }
        return Qnil;
    });
    JSDEF(t, "record_source_location", 1, 1, tr::recordSourceLocation(node(argv[0])); return Qnil;);
    JSDEF(t, "set_record_source_location", 0, 1, {
        VALUE proc = argc ? argv[0] : rb_block_given_p() ? rb_block_proc() : Qnil;
        keep_proc(location_proc(), proc);
        tr::setRecordSourceLocation(NIL_P(proc) ? +[](Node*) {} : &ruby_location);
        return Qnil;
    });
    JSDEF(t, "python_callstack", 0, 0, {
        VALUE r = array();
        for (auto& e : tr::pythonCallstack()) push(r, rb_ary_new_from_args(2, rstr(e.filename), wrap_range(e.range)));
        return r;
    });
    JSDEF(t, "set_python_callstack", 0, 1, {
        VALUE proc = argc ? argv[0] : rb_block_given_p() ? rb_block_proc() : Qnil;
        keep_proc(callstack_proc(), proc);
        tr::setPythonCallstack(NIL_P(proc) ? +[]() { return std::vector<tj::StackEntry>(); } : &ruby_callstack);
        return Qnil;
    });
    JSDEF(t, "warn", 1, 2, {
        auto reason = str(argv[0]);
        auto kind = argc > 1 ? str(argv[1]) : std::string();
        with_callbacks([&] { tr::warn(reason.c_str(), argc > 1 ? kind.c_str() : nullptr); });
        return Qnil;
    });
    JSDEF(t, "_do_warn", 2, 2, {
        auto reason = str(argv[0]), kind = str(argv[1]);
        with_callbacks([&] { tr::_do_warn(reason.c_str(), kind.c_str()); });
        return Qnil;
    });
    JSDEF(t, "set_warn", 0, 1, {
        VALUE proc = argc ? argv[0] : rb_block_given_p() ? rb_block_proc() : Qnil;
        keep_proc(warn_proc(), proc);
        tr::setWarn(NIL_P(proc) ? +[](const std::string&) {} : &ruby_warn);
        return Qnil;
    });
    JSDEF(t, "get_tracer_state_warn_mode", 0, 0, return flag(tr::getTracerStateWarnMode().load()););
    JSDEF(t, "set_tracer_state_warn_mode", 1, 1, { bool old = tr::getTracerStateWarnMode().exchange(boolean(argv[0])); return flag(old); });
    JSDEF(t, "pause_tracing", 0, 0, return PauseH::create(resume_class, tr::pauseTracing()););
    JDEF(resume_class, "call", 0, 0, PauseH::get(self)(); return Qnil;);
    // trace(inputs, var_name_lookup = nil, strict: true, force_outplace: false, module: nil, argument_names: []) { |stack| }
    JSDEF(t, "_trace", 7, 7, {
        Stack inputs = ivalues(argv[0]);
        VALUE fn = argv[1];
        std::function<std::string(const at::Tensor&)> lookup;
        if (!NIL_P(argv[2])) {
            VALUE p = argv[2];
            lookup = [p](const at::Tensor& v) {
                return gvl::callback([&] { VALUE a = wrap_tensor(v); return str(call_proc(p, 1, &a)); });
            };
        } else lookup = [](const at::Tensor&) { return std::string(); };
        tj::Module* self_module = NIL_P(argv[5]) ? nullptr : &module(argv[5]);
        auto names = NIL_P(argv[6]) ? std::vector<std::string>{} : strings(argv[6]);
        auto result = with_callbacks([&] {
            return tr::trace(std::move(inputs), [fn](Stack s) {
                return gvl::callback([&] {
                    VALUE a = ivalues_value(s);
                    VALUE out = call_proc(fn, 1, &a);
                    if (!RB_TYPE_P(out, T_ARRAY)) out = rb_ary_new_from_args(1, out);
                    return ivalues(out);
                });
            }, lookup, boolean(argv[3]), boolean(argv[4]), self_module, names);
        });
        return rb_ary_new_from_args(2, wrap_state(result.first), ivalues_value(result.second));
    });
    // Guards.
    JSDEF(nowarn_class, "new", 0, 0, return NoWarnH::create(self););
    JDEF(nowarn_class, "close", 0, 0, return NoWarnH::close(self););
    JSDEF(frame_class, "new", 0, 0, {
        TORCH_CHECK(tr::isTracing(), "WithNestedTracingFrame needs an active tracing state");
        return FrameH::create(self);
    });
    JDEF(frame_class, "close", 0, 0, return FrameH::close(self););
    // ArgumentStash (thread-local in C++).
    JSDEF(stash_class, "empty", 0, 0, return flag(tr::ArgumentStash::empty()););
    JSDEF(stash_class, "stash_int_array_ref_elem", 4, 4, stash_int_array_ref_elem(str(argv[0]), size_arg(argv[1]), size_arg(argv[2]), tensor_arg(argv[3])); return Qnil;);
    JSDEF(stash_class, "has_int_array_ref", 1, 1, return flag(tr::ArgumentStash::hasIntArrayRef(str(argv[0]))););
    JSDEF(stash_class, "pop_int_array_ref", 1, 1, {
        auto r = tr::ArgumentStash::popIntArrayRef(str(argv[0]));
        VALUE a = rb_class_new_instance(0, nullptr, trace_ref_class);
        for (auto* v : r) rb_ary_push(a, v ? wrap_value(v) : Qnil);
        return a;
    });
    JSDEF(stash_class, "stash_value", 4, 4, stash_value(str(argv[0]), size_arg(argv[1]), tensor_arg(argv[2]), type_arg(argv[3])); return Qnil;);
    JSDEF(stash_class, "has_value", 1, 1, return flag(tr::ArgumentStash::hasValue(str(argv[0]))););
    JSDEF(stash_class, "pop_value", 1, 1, return wrap_value(tr::ArgumentStash::popValue(str(argv[0]))););
    JSDEF(trace_ref_class, "build", 1, 1, {
        tr::ArgumentStash::IntArrayRefTrace r(size_arg(argv[0]));
        VALUE a = rb_class_new_instance(0, nullptr, trace_ref_class);
        for (size_t i = 0; i < r.size(); ++i) rb_ary_push(a, Qnil);
        return a;
    });
}
}  // namespace jit
}  // namespace rbtorch
