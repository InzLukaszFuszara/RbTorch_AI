#pragma once
// Stage 1.5: the autograd engine runs without the GVL and Ruby callbacks take it back.
// Ruby objects used by C++ callbacks are kept in one registry; C++ destructors, which may run
// in a GC finalizer or outside a Ruby thread, only queue the release of their key.
//
// The registry is marked by the GC (it is not a Hash root), so a hook Proc that closes over the
// tensor or node it is registered on can be collected together with them. An entry anchored on
// a TensorImpl and/or a Node is marked from the registry only while C++ holds its anchor by
// references other than Ruby wrappers and the C++ edges listed in each_reference (the graph of
// a live result, saved variables, other owners); otherwise it is marked only by the Ruby
// wrappers that reach the anchor through those edges. This extends the rule PyTorch applies
// to Python tensors in tp_traverse: an object owned only by Ruby is part of Ruby's object graph.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <mutex>
#include <optional>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "ruby_headers.hpp"
#include <ruby/thread.h>
#include <ATen/core/Tensor.h>
#include <c10/util/Exception.h>
#include <torch/csrc/autograd/functions/accumulate_grad.h>
#include <torch/csrc/autograd/variable.h>

extern "C" int ruby_thread_has_gvl_p();
extern "C" int ruby_native_thread_p();

namespace rbtorch {
struct Mismatch {};                 // a Ruby argument does not fit; see checked in bridge.hpp
struct RubyError { int state; };    // a pending Ruby exception, thrown by protect
namespace gvl {

using WeakImpl = c10::weak_intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl>;

struct Entry {
    VALUE value;
    std::optional<WeakImpl> tensor;  // TensorImpl anchor; the weak reference pins its address.
    std::optional<c10::weak_intrusive_ptr<torch::autograd::Node>> node;  // intrusive since LibTorch 2.15
    const void* tensor_key = nullptr;
    const void* node_key = nullptr;
    bool anchored() const { return tensor_key || node_key; }
};
struct Registry {
    std::unordered_map<int64_t, Entry> entries;
    std::unordered_multimap<const void*, int64_t> by_tensor, by_node;
    int64_t next = 0;
    long anchored = 0;
    VALUE root = Qnil;
};
// Never destroyed: GC finalizers may release entries during process exit.
inline Registry& state() {
    static auto* registry = new Registry;
    return *registry;
}
// Tensor of a Ruby wrapper (native.cpp Handle). The wrappers form a list, so that creating and
// freeing one needs no allocation or hashing. Requires the GVL (also safe in GC finalizers).
struct TensorWrapper {
    at::Tensor value;
    TensorWrapper *previous = nullptr, *next = nullptr;
    explicit TensorWrapper(at::Tensor input);
    TensorWrapper(const TensorWrapper&) = delete;
    TensorWrapper& operator=(const TensorWrapper&) = delete;
    ~TensorWrapper();
};
inline TensorWrapper*& tensor_wrappers() {
    static TensorWrapper* first = nullptr;
    return first;
}
// Live Ruby Node wrappers.
inline std::unordered_map<const void*, long>& node_wrappers() {
    static auto* map = new std::unordered_map<const void*, long>;
    return *map;
}
// Kept by a Ruby Node wrapper: counts the wrappers of each node.
struct NodeWrapper {
    const void* node;
    explicit NodeWrapper(const void* n);
    NodeWrapper(const NodeWrapper&) = delete;
    NodeWrapper& operator=(const NodeWrapper&) = delete;
    ~NodeWrapper();
};
inline std::mutex& release_lock() {
    static std::mutex lock;
    return lock;
}
inline std::vector<int64_t>& released() {
    static auto* keys = new std::vector<int64_t>;
    return *keys;
}

inline void unindex(std::unordered_multimap<const void*, int64_t>& index, const void* ptr, int64_t key) {
    if (!ptr) return;
    auto range = index.equal_range(ptr);
    for (auto it = range.first; it != range.second; ++it)
        if (it->second == key) {
            index.erase(it);
            return;
        }
}
// Drops the objects of destroyed callbacks. Requires the GVL (also safe during GC marking).
inline void drain() {
    std::vector<int64_t> keys;
    {
        std::lock_guard<std::mutex> guard(release_lock());
        keys.swap(released());
    }
    auto& s = state();
    for (int64_t key : keys) {
        auto found = s.entries.find(key);
        if (found == s.entries.end()) continue;
        if (found->second.anchored()) --s.anchored;
        unindex(s.by_tensor, found->second.tensor_key, key);
        unindex(s.by_node, found->second.node_key, key);
        s.entries.erase(found);
    }
}

inline bool tensor_alive(const Entry& e) { return e.tensor && e.tensor->use_count() > 0; }
inline bool node_alive(const Entry& e) { return e.node_key && e.node && !e.node->expired(); }

// Strong C++ references followed by the GC: TensorImpl -> grad_fn and the base of a backward
// view, Node -> next functions, AccumulateGrad -> its variable. References not listed here
// (saved variables of a graph that was not run, modules, other C++ owners) make the target
// count as held by C++, which only keeps it longer. Tensor::grad is skipped: the engine
// writes it without the GVL.
struct Target {
    const at::Tensor* tensor = nullptr;
    torch::autograd::Node* node = nullptr;
    const void* key() const { return node ? static_cast<const void*>(node) : tensor->unsafeGetTensorImpl(); }
};
template <class F>
void each_reference(const Target& from, F visit) {
    namespace ag = torch::autograd;
    if (from.node) {
        for (const auto& edge : from.node->next_edges())
            if (edge.function) visit(Target{nullptr, edge.function.get()});
        if (auto acc = dynamic_cast<ag::AccumulateGrad*>(from.node))
            if (acc->variable.defined()) visit(Target{&acc->variable, nullptr});
        return;
    }
    auto meta = static_cast<ag::AutogradMeta*>(from.tensor->unsafeGetTensorImpl()->autograd_meta());
    if (!meta) return;
    if (meta->grad_fn_) visit(Target{nullptr, meta->grad_fn_.get()});
    if (meta->is_view_) {
        auto view = static_cast<ag::DifferentiableViewMeta*>(meta);
        if (view->has_bw_view() && view->get_backward_view().base_.defined())
            visit(Target{&view->get_backward_view().base_, nullptr});
    }
}
inline long strong_count(const Target& t) {
    if (t.tensor) return static_cast<long>(t.tensor->use_count());
    return static_cast<long>(c10::raw::intrusive_ptr::use_count(t.node));  // 0: not owned by intrusive_ptr.
}

// Number of LibTorch calls running without the GVL in compute(). They may replace the grad_fn of a
// tensor, so the GC must not follow C++ references then: it keeps every entry instead, and a later
// GC collects them. Read and changed only with the GVL.
inline long& computing() {
    static long count = 0;
    return count;
}

// Wrapper marking: entries anchored on everything a Ruby wrapper reaches through C++
// references. Objects already visited in this GC are skipped; the memo is dropped when
// entries, wrappers or the GC change.
struct Visits {
    size_t gc = SIZE_MAX;
    uint64_t generation = 0, seen = UINT64_MAX;
    std::unordered_set<const void*> done;
};
inline Visits& visits() {
    static auto* v = new Visits;
    return *v;
}
inline void changed() { ++visits().generation; }
inline void mark_entries(const std::unordered_multimap<const void*, int64_t>& index, const void* key, bool node) {
    auto& s = state();
    auto range = index.equal_range(key);
    for (auto it = range.first; it != range.second; ++it) {
        const Entry& e = s.entries.at(it->second);
        if (node ? node_alive(e) : tensor_alive(e)) rb_gc_mark(e.value);
    }
}
inline void mark_reachable(Target start) {
    auto& s = state();
    if (s.anchored == 0) return;
    auto& v = visits();
    if (v.gc != rb_gc_count() || v.seen != v.generation) {
        v.done.clear();
        v.gc = rb_gc_count();
        v.seen = v.generation;
    }
    if (computing()) {
        // Entries of destroyed hooks may point to objects freed by the previous GC.
        drain();
        if (v.done.insert(&s).second)
            for (const auto& item : s.entries) rb_gc_mark(item.second.value);
        return;
    }
    std::vector<Target> stack{start};
    while (!stack.empty()) {
        Target t = stack.back();
        stack.pop_back();
        if (!v.done.insert(t.key()).second) continue;
        if (t.node) mark_entries(s.by_node, t.node, true);
        else mark_entries(s.by_tensor, t.key(), false);
        each_reference(t, [&](Target next) { stack.push_back(next); });
    }
}
// Mark function of a Ruby tensor wrapper.
inline void mark_tensor(const at::Tensor& tensor) {
    if (tensor.defined()) mark_reachable(Target{&tensor, nullptr});
}
// Mark function of a Ruby Node wrapper.
inline void mark_node(torch::autograd::Node* node) {
    if (node) mark_reachable(Target{nullptr, node});
}

// Mark function of the registry (a GC root). Unanchored entries are always marked. For
// anchored ones the objects reachable from Ruby wrappers and anchors are counted: an object
// with more strong references than Ruby wrappers and the C++ references listed above is held
// by C++, and so is everything it reaches. An entry is marked here when an anchor is held by
// C++ (or no anchor is alive); otherwise only the Ruby wrappers that reach it mark it.
inline void mark_registry(void*) {
    drain();
    changed();
    auto& s = state();
    if (s.anchored == 0 || computing()) {
        for (const auto& item : s.entries) rb_gc_mark(item.second.value);
        return;
    }
    struct Info {
        Target target;
        long refs = 0;
        bool held = false;
    };
    std::unordered_map<const void*, Info> graph;
    std::vector<Target> pending;
    auto add = [&](Target t, long refs) {
        auto [it, fresh] = graph.try_emplace(t.key(), Info{t});
        it->second.refs += refs;
        if (fresh) pending.push_back(t);
    };
    for (const auto* wrapper = tensor_wrappers(); wrapper; wrapper = wrapper->next)
        if (wrapper->value.defined()) add(Target{&wrapper->value, nullptr}, 1);
    for (const auto& [node, count] : node_wrappers())
        add(Target{nullptr, static_cast<torch::autograd::Node*>(const_cast<void*>(node))}, count);
    for (const auto& item : s.entries) {
        const Entry& e = item.second;
        if (node_alive(e)) add(Target{nullptr, static_cast<torch::autograd::Node*>(const_cast<void*>(e.node_key))}, 0);
    }
    while (!pending.empty()) {
        Target t = pending.back();
        pending.pop_back();
        each_reference(t, [&](Target next) { add(next, 1); });
    }
    // Tensor anchors without a Ruby wrapper are held by C++ (the weak anchor has no Target).
    std::vector<Target> held;
    for (auto& [key, info] : graph) {
        long count = strong_count(info.target);
        if (count == 0 || count > info.refs) {
            info.held = true;
            held.push_back(info.target);
        }
    }
    while (!held.empty()) {
        Target t = held.back();
        held.pop_back();
        each_reference(t, [&](Target next) {
            auto& info = graph.at(next.key());
            if (!info.held) {
                info.held = true;
                held.push_back(next);
            }
        });
    }
    auto held_by_cpp = [&](const void* key) {
        auto found = graph.find(key);
        return found == graph.end() || found->second.held;
    };
    for (const auto& item : s.entries) {
        const Entry& e = item.second;
        bool rooted = !e.anchored();
        if (!rooted) {
            bool tensor = tensor_alive(e), node = node_alive(e);
            rooted = (!tensor && !node) || (tensor && held_by_cpp(e.tensor_key)) || (node && held_by_cpp(e.node_key));
        }
        if (rooted) rb_gc_mark(e.value);
    }
}
inline NodeWrapper::NodeWrapper(const void* n) : node(n) {
    ++node_wrappers()[n];
    changed();
}
inline NodeWrapper::~NodeWrapper() {
    auto found = node_wrappers().find(node);
    if (found != node_wrappers().end() && --found->second <= 0) node_wrappers().erase(found);
    changed();
}
inline TensorWrapper::TensorWrapper(at::Tensor input) : value(std::move(input)), next(tensor_wrappers()) {
    if (next) next->previous = this;
    tensor_wrappers() = this;
    changed();
}
inline TensorWrapper::~TensorWrapper() {
    if (next) next->previous = previous;
    (previous ? previous->next : tensor_wrappers()) = next;
    changed();
}

// Write-barrier unprotected, so the GC scans it again at the end of incremental marking and in
// every minor GC.
inline const rb_data_type_t& registry_type() {
    static const rb_data_type_t type = {"RbTorchAI::Autograd::CallbackRegistry", {mark_registry, nullptr}, nullptr, nullptr, 0};
    return type;
}

// Keeps value alive until release(key). Requires the GVL.
inline VALUE keep(VALUE value) {
    auto& s = state();
    if (NIL_P(s.root)) {
        s.root = TypedData_Wrap_Struct(0, &registry_type(), &s);
        rb_gc_register_mark_object(s.root);
    }
    drain();
    int64_t key = s.next++;
    s.entries.emplace(key, Entry{value});
    changed();
    return LL2NUM(key);
}
inline VALUE lookup(VALUE key) {
    auto& s = state();
    auto found = s.entries.find(NUM2LL(key));
    return found == s.entries.end() ? Qnil : found->second.value;
}
// Anchors an entry on a tensor and/or a node (see the top of this file). Requires the GVL.
inline void anchor(VALUE key, const at::TensorBase* tensor, const c10::intrusive_ptr<torch::autograd::Node>& node) {
    auto& s = state();
    int64_t k = NUM2LL(key);
    auto found = s.entries.find(k);
    if (found == s.entries.end() || found->second.anchored()) return;
    Entry& e = found->second;
    if (tensor && tensor->defined()) {
        e.tensor.emplace(tensor->getIntrusivePtr());
        e.tensor_key = tensor->unsafeGetTensorImpl();
        s.by_tensor.emplace(e.tensor_key, k);
    }
    if (node) {
        e.node.emplace(node);
        e.node_key = node.get();
        s.by_node.emplace(e.node_key, k);
    }
    if (e.anchored()) ++s.anchored;
    changed();
}
// Safe without the GVL and in finalizers: only records the key.
inline void release(VALUE key) {
    std::lock_guard<std::mutex> guard(release_lock());
    released().push_back(NUM2LL(key));
}
inline long size() {
    drain();
    return static_cast<long>(state().entries.size());
}

// A strong reference held by a C++ object; the destructor only queues the release.
struct Held {
    VALUE key = Qnil;
    Held() = default;
    explicit Held(VALUE value) : key(keep(value)) {}
    Held(const Held&) = delete;
    Held& operator=(const Held&) = delete;
    ~Held() {
        if (!NIL_P(key)) release(key);
    }
    VALUE get() const { return NIL_P(key) ? Qnil : lookup(key); }
    void anchor(const at::TensorBase* tensor, const c10::intrusive_ptr<torch::autograd::Node>& node) const {
        if (!NIL_P(key)) gvl::anchor(key, tensor, node);
    }
};

template <class F>
using Result = std::invoke_result_t<F&>;

// Runs body with the GVL. Exceptions (C++ or Ruby as RubyError) cross the Ruby frames as
// std::exception_ptr and are rethrown in the caller.
template <class F>
Result<F> with_gvl(F body) {
    if (ruby_thread_has_gvl_p()) return body();
    TORCH_CHECK(ruby_native_thread_p(), "Ruby callbacks must run in a Ruby thread");
    using R = Result<F>;
    struct Call {
        F* body;
        std::conditional_t<std::is_void_v<R>, bool, std::optional<R>> result{};
        std::exception_ptr error;
    } call{&body};
    rb_thread_call_with_gvl(
        [](void* data) -> void* {
            auto c = static_cast<Call*>(data);
            try {
                if constexpr (std::is_void_v<R>) (*c->body)();
                else c->result.emplace((*c->body)());
            } catch (...) {
                c->error = std::current_exception();
            }
            return nullptr;
        },
        &call);
    if (call.error) std::rethrow_exception(call.error);
    if constexpr (!std::is_void_v<R>) return std::move(*call.result);
}

// Runs body without the GVL. Ruby objects must not be touched inside. Ruby checks for interrupts
// around the call, so Thread#raise, Thread#kill and Timeout may end it with RubyError.
template <class F>
Result<F> without_gvl(F body) {
    using R = Result<F>;
    struct Call {
        F* body;
        std::conditional_t<std::is_void_v<R>, bool, std::optional<R>> result{};
        std::exception_ptr error;
    } call{&body};
    int state = 0;
    rb_protect(
        [](VALUE argument) -> VALUE {
            rb_thread_call_without_gvl(
                [](void* data) -> void* {
                    auto c = static_cast<Call*>(data);
                    try {
                        if constexpr (std::is_void_v<R>) (*c->body)();
                        else c->result.emplace((*c->body)());
                    } catch (...) {
                        c->error = std::current_exception();
                    }
                    return nullptr;
                },
                reinterpret_cast<void*>(argument), nullptr, nullptr);
            return Qnil;
        },
        reinterpret_cast<VALUE>(&call), &state);
    if (state) throw RubyError{state};
    if (call.error) std::rethrow_exception(call.error);
    if constexpr (!std::is_void_v<R>) return std::move(*call.result);
}

// A Ruby exception raised in a callback crosses the autograd engine as a std::exception, so
// the engine marks its graph task as failed; engine() raises the original Ruby exception.
struct CallbackError : std::runtime_error {
    int state;
    std::shared_ptr<Held> error;
    CallbackError(int s, VALUE err, const std::string& text)
        : std::runtime_error(text), state(s), error(std::make_shared<Held>(err)) {}
};
// Mismatch thrown in a callback.
struct CallbackMismatch : std::runtime_error {
    CallbackMismatch() : std::runtime_error("Invalid value returned by a Ruby callback") {}
};
inline std::string describe(VALUE err) {
    if (NIL_P(err)) return "Ruby callback failed";
    int state = 0;
    VALUE text = rb_protect([](VALUE e) { return rb_funcall(e, rb_intern("full_message"), 0); }, err, &state);
    if (state) {
        rb_set_errinfo(Qnil);
        return rb_obj_classname(err);
    }
    return std::string(RSTRING_PTR(text), RSTRING_LEN(text));
}
template <class F>
Result<F> callback(F body) {
    return with_gvl([&]() -> Result<F> {
        try {
            return body();
        } catch (const RubyError& e) {
            VALUE err = rb_errinfo();
            rb_set_errinfo(Qnil);
            throw CallbackError(e.state, err, describe(err));
        } catch (const Mismatch&) {
            throw CallbackMismatch();
        }
    });
}
// Runs LibTorch code that may call Ruby callbacks: the GVL is released and a callback
// error is raised again as the original Ruby exception.
template <class F>
Result<F> engine(F body) {
    try {
        return without_gvl(std::move(body));
    } catch (const CallbackError& e) {
        rb_set_errinfo(e.error->get());
        throw RubyError{e.state};
    }
}
// Runs Ruby code called by LibTorch, with or without the GVL in the calling thread.
template <class F>
Result<F> ruby(F body) {
    if (ruby_thread_has_gvl_p()) return body();
    return callback(std::move(body));
}

// Calls of LibTorch that read at least this many tensor elements run without the GVL. Smaller ones
// keep it: taking it back may wait for the time slice of another Ruby thread.
inline int64_t& threshold() {
    static int64_t elements = int64_t{1} << 18;
    return elements;
}
constexpr int64_t unlimited = std::numeric_limits<int64_t>::max();

inline bool large(int64_t size) { return size >= threshold() && threshold() != unlimited; }

inline int64_t add_elements(int64_t a, int64_t b) { return a > unlimited - b ? unlimited : a + b; }
// Number of elements read by an operation; other arguments count as 0.
template <class T>
int64_t elements(const T&) { return 0; }
inline int64_t elements(const at::Tensor& tensor) {
    if (!tensor.defined()) return 0;
    if (tensor.is_nested()) return unlimited;
    const auto* impl = tensor.unsafeGetTensorImpl();
    return impl->has_symbolic_sizes_strides() ? unlimited : impl->numel();
}
template <class A, class B>
int64_t elements(const std::tuple<A, B>& pair) {
    return add_elements(elements(std::get<0>(pair)), elements(std::get<1>(pair)));
}
template <class T>
int64_t elements(const std::optional<T>& value) { return value ? elements(*value) : 0; }
inline int64_t elements(const std::vector<at::Tensor>& list) {
    int64_t sum = 0;
    for (const auto& tensor : list) sum = add_elements(sum, elements(tensor));
    return sum;
}
inline int64_t elements(const c10::IValue& value) {
    if (value.isTensor()) return elements(value.toTensor());
    int64_t sum = 0;
    if (value.isTensorList()) {
        for (const at::Tensor& tensor : value.toTensorList()) sum = add_elements(sum, elements(tensor));
    }
    return sum;
}

// A thread that computes only in Ruby gives the GVL back after its time slice (100 ms), so each release
// could cost that long. A long wait is therefore recorded, and the waiting thread keeps the GVL in its
// next computations until it has worked for the same time: both threads get a similar share. Shorter
// waits and waits for such a computation do not count, or threads that only compute would take turns.
using Clock = std::chrono::steady_clock;
inline Clock::duration& waited() {
    thread_local Clock::duration time{};
    return time;
}
constexpr auto long_wait = std::chrono::milliseconds(20);
// Changes at the start and at the end of each computation that keeps the GVL because of waited().
inline std::atomic<uint64_t>& repayments() {
    static std::atomic<uint64_t> count{0};
    return count;
}

// Runs a computation of LibTorch, without the GVL when it is large. The caller holds the GVL and
// keeps its own references to every argument until this function returns.
template <class F>
Result<F> compute(int64_t size, F body) {
    if (!large(size)) return body();
    const auto start = Clock::now();
    if (waited() > Clock::duration::zero()) {
        struct Repay {
            Clock::time_point start;
            Repay(Clock::time_point now) : start(now) { ++repayments(); }
            ~Repay() {
                waited() -= Clock::now() - start;
                ++repayments();
            }
        } repay(start);
        return body();
    }
    struct Wait {
        Clock::time_point start, end;
        uint64_t repaid = 0;
        ~Wait() {
            const auto wait = Clock::now() - end;
            if (wait > long_wait && wait > end - start && repaid == repayments()) waited() = wait - (end - start);
        }
    } wait{start, start};
    struct Scope {
        Scope() { ++computing(); }
        ~Scope() { --computing(); }
    } scope;
    try {
        return engine([&]() -> Result<F> {
            struct End {
                Wait& wait;
                ~End() {
                    wait.repaid = repayments();
                    wait.end = Clock::now();
                }
            } end{wait};
            return body();
        });
    } catch (const CallbackMismatch&) {
        throw Mismatch{};
    }
}

}  // namespace gvl
}  // namespace rbtorch
