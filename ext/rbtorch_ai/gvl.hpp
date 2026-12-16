#pragma once
// Stage 1.5: the autograd engine runs without the GVL and Ruby callbacks take it back.
// Ruby objects used by C++ callbacks are kept in one registry Hash; C++ destructors, which
// may run in a GC finalizer or outside a Ruby thread, only queue the release of their key.
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <mutex>
#include <optional>
#include <type_traits>
#include <vector>
#include <ruby.h>
#include <ruby/thread.h>
#include <c10/util/Exception.h>

extern "C" int ruby_thread_has_gvl_p();
extern "C" int ruby_native_thread_p();

namespace rbtorch {
namespace gvl {

inline VALUE& registry() {
    static VALUE hash = Qnil;
    return hash;
}
inline std::mutex& release_lock() {
    static std::mutex lock;
    return lock;
}
inline std::vector<VALUE>& released() {
    static std::vector<VALUE> keys;
    return keys;
}
inline VALUE& next_key() {
    static VALUE key = INT2FIX(0);
    return key;
}

// Drops the objects of destroyed callbacks. Requires the GVL.
inline void drain() {
    std::vector<VALUE> keys;
    {
        std::lock_guard<std::mutex> guard(release_lock());
        keys.swap(released());
    }
    for (VALUE key : keys) rb_hash_delete(registry(), key);
}

// Keeps value alive until release(key). Requires the GVL.
inline VALUE keep(VALUE value) {
    if (NIL_P(registry())) {
        registry() = rb_hash_new();
        rb_gc_register_address(&registry());
    }
    drain();
    VALUE key = next_key();
    next_key() = rb_funcall(key, rb_intern("+"), 1, INT2FIX(1));
    rb_hash_aset(registry(), key, value);
    return key;
}
inline VALUE lookup(VALUE key) { return rb_hash_lookup(registry(), key); }
// Safe without the GVL and in finalizers: only records the key.
inline void release(VALUE key) {
    std::lock_guard<std::mutex> guard(release_lock());
    released().push_back(key);
}
inline long size() {
    drain();
    return NIL_P(registry()) ? 0 : RHASH_SIZE(registry());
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
};

template <class F>
using Result = std::invoke_result_t<F&>;

// Runs body with the GVL. Exceptions (C++ or Ruby as RubyError) cross the Ruby frames as
// std::exception_ptr and are rethrown in the caller.
template <class F>
Result<F> with_gvl(F body) {
    if (ruby_thread_has_gvl_p()) return body();
    TORCH_CHECK(ruby_native_thread_p(), "Ruby autograd callbacks must run in a Ruby thread");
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

// Runs body without the GVL. Ruby objects must not be touched inside.
template <class F>
Result<F> without_gvl(F body) {
    using R = Result<F>;
    struct Call {
        F* body;
        std::conditional_t<std::is_void_v<R>, bool, std::optional<R>> result{};
        std::exception_ptr error;
    } call{&body};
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
        &call, nullptr, nullptr);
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
            throw std::runtime_error("Invalid value returned by a Ruby autograd callback");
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

}  // namespace gvl
}  // namespace rbtorch
