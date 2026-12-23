#pragma once
// Stage 1.5: the autograd engine runs without the GVL and Ruby callbacks take it back.
// Ruby objects used by C++ callbacks are kept in one registry; C++ destructors, which may run
// in a GC finalizer or outside a Ruby thread, only queue the release of their key.
// The registry is described in gvl.cpp.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <optional>
#include <type_traits>
#include <vector>
#include <ATen/core/Tensor.h>
#include <ATen/core/ivalue.h>
#include <c10/util/Exception.h>
#include "ruby_headers.hpp"
#include <ruby/thread.h>

namespace torch::autograd { struct Node; }

extern "C" int ruby_thread_has_gvl_p();
extern "C" int ruby_native_thread_p();

namespace rbtorch {
struct Mismatch {};                 // a Ruby argument does not fit; see checked in bridge.hpp
struct RubyError { int state; };    // a pending Ruby exception, thrown by protect
namespace gvl {

// Tensor of a Ruby wrapper (native.cpp Handle). The wrappers form a list, so that creating and
// freeing one needs no allocation or hashing. Requires the GVL (also safe in GC finalizers).
struct TensorWrapper {
    at::Tensor value;
    TensorWrapper *previous = nullptr, *next = nullptr;
    const bool is_handle;  // false for the markers of RbTorchAI.tidy
    explicit TensorWrapper(at::Tensor input, bool is_handle = true);
    TensorWrapper(const TensorWrapper&) = delete;
    TensorWrapper& operator=(const TensorWrapper&) = delete;
    ~TensorWrapper();
};
// The newest wrapper.
TensorWrapper*& tensor_wrappers();
// Kept by a Ruby Node wrapper: counts the wrappers of each node.
struct NodeWrapper {
    const void* node;
    explicit NodeWrapper(const void* n);
    NodeWrapper(const NodeWrapper&) = delete;
    NodeWrapper& operator=(const NodeWrapper&) = delete;
    ~NodeWrapper();
};

// Mark functions of a Ruby tensor wrapper and of a Ruby Node wrapper.
void mark_tensor(const at::Tensor& tensor);
void mark_node(torch::autograd::Node* node);

// Number of LibTorch calls running without the GVL in compute(); read and changed with the GVL.
long& computing();

// Keeps value alive until release(key). Requires the GVL.
VALUE keep(VALUE value);
VALUE lookup(VALUE key);
// Drops the objects of destroyed callbacks. Requires the GVL (also safe during GC marking).
void drain();
// Anchors an entry on a tensor and/or a node (see gvl.cpp). Requires the GVL.
void anchor(VALUE key, const at::TensorBase* tensor, const c10::intrusive_ptr<torch::autograd::Node>& node);
// Safe without the GVL and in finalizers: only records the key.
void release(VALUE key);
long size();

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
    void anchor(const at::TensorBase* tensor, const c10::intrusive_ptr<torch::autograd::Node>& node) const;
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
std::string describe(VALUE err);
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
