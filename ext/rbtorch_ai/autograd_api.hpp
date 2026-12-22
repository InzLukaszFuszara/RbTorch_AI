// Stage 1.5: torch::autograd. Included at the end of simple.cpp after rest.hpp, so the object
// wrappers and conversions of stage 1.4 are available. tools/autograd_api.py assigns every
// declaration ID of stage 1.5 to one Ruby path (audit/autograd-implemented.tsv).
//
// Ruby callbacks (hooks, nodes, custom functions, view functions) are called through
// gvl::callback: the engine runs without the GVL and callbacks take it back. Their Ruby objects
// are held by gvl::Held, whose destructor only queues the release, so graphs may be freed in a
// GC finalizer or outside a Ruby thread.
#include <queue>
#include <torch/csrc/autograd/anomaly_mode.h>
#include <torch/csrc/autograd/autograd.h>
#include <torch/csrc/autograd/autograd_not_implemented_fallback.h>
#include <torch/csrc/autograd/cpp_hook.h>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/csrc/autograd/edge.h>
#include <torch/csrc/autograd/engine.h>
#include <torch/csrc/autograd/forward_grad.h>
#include <torch/csrc/autograd/function.h>
#include <torch/csrc/autograd/function_hook.h>
#include <torch/csrc/autograd/functions/utils.h>
#include <torch/csrc/autograd/graph_task.h>
#include <torch/csrc/autograd/input_buffer.h>
#include <torch/csrc/autograd/input_metadata.h>
#include <torch/csrc/autograd/saved_variable.h>
#include <torch/csrc/autograd/saved_variable_hooks.h>
#include <torch/csrc/autograd/utils/warnings.h>
#include <torch/csrc/autograd/variable.h>
#include <torch/csrc/autograd/variable_info.h>
#include <torch/csrc/dynamo/compiled_autograd.h>
#include "gvl.hpp"

namespace rbtorch {
torch::Library& library_ref(VALUE);
namespace schemas { c10::OperatorHandle resolve(VALUE); }
namespace simple {
namespace ag = torch::autograd;
// LibTorch 2.15: autograd nodes are intrusive_ptr targets (std::shared_ptr until 2.8). A raw node
// pointer that LibTorch owns can be turned back into an owning pointer with reclaim_copy.
using NodePtr = c10::intrusive_ptr<ag::Node>;
inline NodePtr node_owner(ag::Node* node) { return node ? NodePtr::reclaim_copy(node) : NodePtr(); }
// Ref<T> keeps std::shared_ptr owners; this one holds one intrusive reference of the node.
inline std::shared_ptr<ag::Node> shared_node(NodePtr node) {
    auto* raw = node.get();
    return std::shared_ptr<ag::Node>(raw, [keep = std::move(node)](ag::Node*) mutable { keep.reset(); });
}
using ag::variable_list;
using CompiledArgs = torch::dynamo::autograd::CompiledNodeArgs;
using SwapSaved = torch::dynamo::autograd::SwapSavedVariables;

#define AG_DEF(klass, name, fn, arity) rb_define_method(klass, name, RUBY_METHOD_FUNC(fn), arity)
#define AG_SDEF(klass, name, fn, arity) rb_define_singleton_method(klass, name, RUBY_METHOD_FUNC(fn), arity)

// ---------------------------------------------------------------------------------------------
// Conversions.
variable_list vars(VALUE value) {
    if (!RB_TYPE_P(value, T_ARRAY)) throw Mismatch{};
    variable_list result;
    for (long i = 0; i < RARRAY_LEN(value); ++i) {
        VALUE item = rb_ary_entry(value, i);
        if (NIL_P(item)) result.emplace_back();
        else result.push_back(In<at::Tensor>(item).get());
    }
    return result;
}
VALUE tensor_or_nil(const at::TensorBase& value) {
    return value.defined() ? wrap_tensor(at::Tensor(value)) : Qnil;
}
VALUE vars_value(const variable_list& values) {
    VALUE result = rb_ary_new();
    for (const auto& value : values) rb_ary_push(result, tensor_or_nil(value));
    return result;
}
VALUE optional_vars_value(const std::vector<std::optional<ag::Variable>>& values) {
    VALUE result = rb_ary_new();
    for (const auto& value : values) rb_ary_push(result, value && value->defined() ? wrap_tensor(*value) : Qnil);
    return result;
}
std::vector<bool> bools(VALUE value) {
    if (!RB_TYPE_P(value, T_ARRAY)) throw Mismatch{};
    std::vector<bool> result;
    for (long i = 0; i < RARRAY_LEN(value); ++i) result.push_back(In<bool>(rb_ary_entry(value, i)).get());
    return result;
}
VALUE bools_value(const std::vector<bool>& values) {
    VALUE result = rb_ary_new();
    for (bool value : values) rb_ary_push(result, value ? Qtrue : Qfalse);
    return result;
}
std::vector<std::string> strings(VALUE value) {
    if (!RB_TYPE_P(value, T_ARRAY)) throw Mismatch{};
    std::vector<std::string> result;
    for (long i = 0; i < RARRAY_LEN(value); ++i) result.push_back(string_arg(rb_ary_entry(value, i)));
    return result;
}
VALUE strings_value(c10::ArrayRef<std::string> values) {
    VALUE result = rb_ary_new();
    for (const auto& value : values) rb_ary_push(result, ruby_string(value));
    return result;
}
VALUE impl_set_value(const std::unordered_set<at::TensorImpl*>& values) {
    VALUE result = rb_ary_new();
    for (auto ptr : values) rb_ary_push(result, wrap_impl(ptr));
    return result;
}
std::unordered_set<at::TensorImpl*> impl_set(VALUE value) {
    std::unordered_set<at::TensorImpl*> result;
    for (const auto& item : vars(value))
        if (item.defined()) result.insert(item.unsafeGetTensorImpl());
    return result;
}
VALUE flag(bool value) { return value ? Qtrue : Qfalse; }
bool arg_bool(int argc, VALUE* argv, int i, bool fallback) {
    return argc > i ? In<bool>(argv[i]).get() : fallback;
}
template <class F>
VALUE engine_run(F body) {
    return checked([&]() -> VALUE { return body(); });
}

// Objects handed to LibTorch as unique_ptr: Ruby owns them until a call moves them.
template <class T>
struct Release {
    std::shared_ptr<bool> taken;
    void operator()(T* p) const {
        if (!*taken) delete p;
    }
};
template <class T>
VALUE wrap_unique_as(VALUE klass, std::unique_ptr<T> value) {
    if (!value) return Qnil;
    T* raw = value.release();
    auto taken = std::make_shared<bool>(false);
    std::shared_ptr<T> owned(raw, Release<T>{taken});
    return Owned<Ref<T>>::create(klass, Ref<T>{raw, owned, nullptr});
}
template <class T>
std::unique_ptr<T> take(VALUE value) {
    auto& ref = Owned<Ref<T>>::get(value);
    auto deleter = std::get_deleter<Release<T>>(ref.owned);
    TORCH_CHECK(deleter && ref.owned.use_count() == 1, "Object is borrowed or shared and cannot be moved");
    *deleter->taken = true;
    T* raw = ref.pointer;
    Owned<Ref<T>>::close(value);
    return std::unique_ptr<T>(raw);
}
template <class T>
std::unique_ptr<T> take_optional(VALUE value) {
    return NIL_P(value) ? nullptr : take<T>(value);
}
template <class T>
VALUE wrap_borrowed_as(VALUE klass, T& value, VALUE owner) {
    VALUE result = Owned<Ref<T>>::create(klass, Ref<T>{&value, nullptr, nullptr});
    rb_iv_set(result, "@owner", owner);
    return result;
}
template <class T>
VALUE wrap_shared_as(VALUE klass, std::shared_ptr<T> value) {
    if (!value) return Qnil;
    T* raw = value.get();
    return Owned<Ref<T>>::create(klass, Ref<T>{raw, std::move(value), nullptr});
}
VALUE subclass(VALUE parent, const char* name, VALUE super) {
    VALUE klass = rb_define_class_under(parent, name, super);
    rb_undef_alloc_func(klass);
    return klass;
}
template <class T>
VALUE define_class(VALUE parent, const char* name) {
    return define_extra<T>(parent, name);
}

// Calls a Ruby object under the GVL; result conversion errors become C++ errors.
VALUE call_ruby(VALUE receiver, const char* method, std::initializer_list<VALUE> args) {
    std::vector<VALUE> list(args);
    auto call = [&] { return rb_funcallv(receiver, rb_intern(method), static_cast<int>(list.size()), list.data()); };
    return protect(call);
}
VALUE call_proc(VALUE proc, std::initializer_list<VALUE> args) {
    std::vector<VALUE> list(args);
    auto call = [&] { return rb_proc_call(proc, rb_ary_new_from_values(static_cast<long>(list.size()), list.data())); };
    return protect(call);
}
// A tensor hook calling proc. With anchor the Proc is anchored on that tensor and its grad_fn,
// so a Proc closing over the tensor is collected with it (gvl.hpp); out receives the Held.
std::function<at::TensorBase(const at::TensorBase&)> tensor_hook(VALUE proc, const at::TensorBase* anchor = nullptr,
                                                                 std::shared_ptr<gvl::Held>* out = nullptr) {
    auto held = std::make_shared<gvl::Held>(proc);
    if (anchor && anchor->defined()) held->anchor(anchor, anchor->grad_fn());
    if (out) *out = held;
    return [held](const at::TensorBase& grad) -> at::TensorBase {
        return gvl::callback([&]() -> at::TensorBase {
            VALUE result = call_proc(held->get(), {tensor_or_nil(grad)});
            if (NIL_P(result)) return at::TensorBase();
            return In<at::Tensor>(result).get();
        });
    };
}
std::function<ag::Variable(const ag::Variable&)> variable_function(VALUE proc) {
    if (NIL_P(proc)) return nullptr;
    auto held = std::make_shared<gvl::Held>(proc);
    return [held](const ag::Variable& value) -> ag::Variable {
        return gvl::callback([&]() -> ag::Variable {
            VALUE result = call_proc(held->get(), {tensor_or_nil(value)});
            return NIL_P(result) ? ag::Variable() : In<at::Tensor>(result).get();
        });
    };
}

// ---------------------------------------------------------------------------------------------
// Scope guards: the guard lives for the block; #close ends it earlier.
struct GuardBox {
    std::function<void()> finish;
};
const rb_data_type_t guard_box_type = {"RbTorchAI::Autograd::Guard", {nullptr, [](void*) {}}, nullptr, nullptr, 0};
template <class G, class Make>
VALUE guarded(VALUE klass, Make make) {
    rb_need_block();
    VALUE object = TypedData_Wrap_Struct(klass, &guard_box_type, nullptr);
    int state = 0;
    VALUE result = checked([&] {
        std::optional<G> guard;
        make(guard);
        GuardBox box{[&] { guard.reset(); }};
        RTYPEDDATA_DATA(object) = &box;
        VALUE output = rb_protect(rb_yield, object, &state);
        RTYPEDDATA_DATA(object) = nullptr;
        guard.reset();
        return output;
    });
    RB_GC_GUARD(object);
    if (state) return continue_raise(state);
    return result;
}
VALUE guard_close(VALUE self) {
    auto box = static_cast<GuardBox*>(rb_check_typeddata(self, &guard_box_type));
    return run([&]() -> VALUE {
        TORCH_CHECK(box, "Guard outside active scope");
        box->finish();
        return Qnil;
    });
}
VALUE define_guard(VALUE parent, const char* name, VALUE (*create)(int, VALUE*, VALUE)) {
    VALUE klass = subclass(parent, name, rb_cObject);
    rb_define_singleton_method(klass, "new", RUBY_METHOD_FUNC(create), -1);
    AG_DEF(klass, "close", guard_close, 0);
    return klass;
}

}  // namespace simple
}  // namespace rbtorch

#include "autograd_nodes.hpp"
#include "autograd_engine.hpp"
#include "autograd_meta.hpp"
#include "autograd_profiler.hpp"
#include "autograd_dynamo.hpp"
