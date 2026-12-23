#include <c10/util/ParallelGuard.h>
#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/csrc/autograd/autograd.h>
#include <torch/csrc/autograd/custom_function.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/StreamGuard.h>
#include <torch/nn/functional.h>
#include <torch/nn/functional/activation.h>
#include "ruby_headers.hpp"
#include "api.hpp"
#include "gvl.hpp"

namespace rbtorch {
VALUE tensor_class;
void register_archive(VALUE);
void register_c10(VALUE, VALUE);
void register_python_values(VALUE);
namespace descriptors { void register_all(VALUE); }
namespace buffers { void register_all(VALUE); }
namespace dispatching { void register_all(VALUE); }
namespace meta { void register_all(VALUE); }
namespace simple { void register_all(VALUE); void register_rest(VALUE); void register_autograd_api(VALUE); }
namespace type_tools { void register_all(VALUE); }
namespace custom { void register_values(VALUE); }
namespace support { void register_all(VALUE); }
namespace diagnostics { void register_all(VALUE); }
namespace extras { void register_all(VALUE); }
namespace conversions { void register_all(VALUE); }
namespace handles { void register_all(VALUE); }
namespace functions { void register_all(VALUE); }
namespace utilities { void register_all(VALUE); }
namespace schemas { void register_all(VALUE); }
namespace lifetime { void register_all(VALUE); }
namespace numbers { void register_all(VALUE); }
namespace value_types { void register_all(VALUE); }
namespace implementation { void register_all(VALUE, VALUE); }
namespace containers { void register_all(VALUE); }
void register_inputs(VALUE, VALUE);
void register_interop(VALUE);
void register_arrow(VALUE);
void register_jit(VALUE);
void register_frontend(VALUE, VALUE, VALUE);
extern VALUE storage_class;
c10::Stream stream_value(VALUE);
void register_stable(VALUE);
void register_library(VALUE);
namespace ext { void register_misc(VALUE); void register_c10d(VALUE); void register_aoti(VALUE); void register_stable_additions(VALUE); void register_dynamo(VALUE); void register_cuda(VALUE); void register_devices(VALUE); void register_c10_additions(VALUE, VALUE); void register_python(VALUE); }
void register_dictionary(VALUE);
void register_accelerators(VALUE, VALUE, VALUE);

// CPU memory that is freed together with this tensor: a storage that no other tensor uses.
size_t owned_bytes(const at::Tensor& value) {
    if (!value.defined() || !value.has_storage() || !value.is_cpu()) return 0;
    const auto& storage = value.unsafeGetTensorImpl()->unsafe_storage();
    // Other references mean a tensor that existed before, e.g. a parameter: only new results count.
    if (value.use_count() > 2) return 0;
    return storage.use_count() == 1 ? storage.sym_nbytes().maybe_as_int().value_or(0) : 0;
}

// Reports tensor memory to the GC. rb_gc_adjust_memory_usage only counts: Ruby compares the counter
// with its limit in the next xmalloc, and a loop of tensor operations may never call it.
void report_memory(size_t bytes) {
    constexpr size_t step = 1 << 20;
    static size_t unchecked = 0;  // guarded by the GVL
    rb_gc_adjust_memory_usage(static_cast<ssize_t>(bytes));
    unchecked += bytes;
    if (unchecked < step) return;
    unchecked = 0;
    xfree(xmalloc(1));
}

// A Ruby tensor wrapper. gvl::tensor_wrappers lists them for the callback registry, which
// tells TensorImpls owned only by Ruby from those held by C++ (gvl.hpp). The GC learns the
// size of the tensor memory: without it a loop over large tensors keeps gigabytes of garbage.
struct Handle : gvl::TensorWrapper {
    explicit Handle(at::Tensor input)
        : gvl::TensorWrapper(std::move(input)), bytes(owned_bytes(value)), scope(current_scope) {
        if (bytes) report_memory(bytes);
    }
    ~Handle() { forget_bytes(); }
    // Drops the tensor before the GC finds the wrapper, which becomes an undefined tensor.
    void clear() {
        forget_bytes();
        value = at::Tensor();
        scope = nullptr;
    }
    size_t bytes;
    struct TidyScope* scope;  // the innermost RbTorchAI.tidy block, or null
    static thread_local struct TidyScope* current_scope;

private:
    void forget_bytes() {
        if (bytes) rb_gc_adjust_memory_usage(-static_cast<ssize_t>(bytes));
        bytes = 0;
    }
};

// A running RbTorchAI.tidy block. The marker stays in the list of wrappers, newest first, so every
// wrapper created since then is before it. Wrappers of other threads have other scopes.
struct TidyScope {
    TidyScope() : outer(Handle::current_scope), marker(at::Tensor(), false) { Handle::current_scope = this; }
    ~TidyScope() {
        Handle::current_scope = outer;
        for (auto* wrapper = gvl::tensor_wrappers(); wrapper != &marker;) {
            auto* next = wrapper->next;
            // Markers of blocks in other threads are not handles.
            if (wrapper->is_handle && static_cast<Handle*>(wrapper)->scope == this) static_cast<Handle*>(wrapper)->clear();
            wrapper = next;
        }
    }
    TidyScope(const TidyScope&) = delete;
    TidyScope& operator=(const TidyScope&) = delete;
    TidyScope* outer;
    gvl::TensorWrapper marker;
};
thread_local TidyScope* Handle::current_scope = nullptr;

// Marks hook Procs anchored on this tensor or its grad_fn.
void mark(void* ptr) { gvl::mark_tensor(static_cast<Handle*>(ptr)->value); }

void release(void* ptr) { delete static_cast<Handle*>(ptr); }

// ObjectSpace.memsize_of
size_t memory_size(const void* ptr) {
    return ptr ? sizeof(Handle) + static_cast<const Handle*>(ptr)->bytes : 0;
}

const rb_data_type_t type_descriptor = {
    "RbTorchAI::Tensor", {mark, release, memory_size}, nullptr, nullptr,
    RUBY_TYPED_FREE_IMMEDIATELY
};

Handle& handle(VALUE value) {
    Handle* ptr;
    TypedData_Get_Struct(value, Handle, &type_descriptor, ptr);
    return *ptr;
}

at::Tensor& tensor(VALUE value) { return handle(value).value; }

VALUE wrap_tensor(const at::Tensor& value) {
    auto make = [&] { return TypedData_Wrap_Struct(tensor_class, &type_descriptor, nullptr); };
    VALUE result = protect(make);
    RTYPEDDATA_DATA(result) = new Handle(value);
    return result;
}

VALUE device_class, scalar_class, options_class, array_class, optional_array_class;
c10::Device& device_ref(VALUE obj);
#include "dispatch.hpp"
#include "blob.hpp"
#include "metadata.hpp"
#include "autograd.hpp"
#include "types.hpp"
#include "guards.hpp"
#include "functional.hpp"

// _tidy { ... }: runs the block and drops the tensors created in it by this thread that were not kept.
VALUE tidy(VALUE) {
    auto* scope = new TidyScope;
    return rb_ensure([](VALUE) { return rb_yield(Qnil); }, Qnil,
                     [](VALUE data) { delete reinterpret_cast<TidyScope*>(data); return Qnil; }, reinterpret_cast<VALUE>(scope));
}
// _keep_tensor(tensor, forever): moves a tensor of the current block to the outer one, or out of all blocks.
VALUE keep_tensor(VALUE, VALUE value, VALUE forever) {
    auto& target = handle(value);
    if (RTEST(forever)) target.scope = nullptr;
    else if (Handle::current_scope && target.scope == Handle::current_scope) target.scope = target.scope->outer;
    return value;
}

// RbTorchAI.gvl_threshold: elements from which LibTorch calls release the GVL; nil means never.
VALUE gvl_threshold(VALUE) { return gvl::threshold() == gvl::unlimited ? Qnil : LL2NUM(gvl::threshold()); }
VALUE set_gvl_threshold(VALUE, VALUE value) {
    return checked([&] {
        const int64_t elements = NIL_P(value) ? gvl::unlimited : integer(value);
        TORCH_CHECK_VALUE(elements >= 0, "gvl_threshold must not be negative");
        gvl::threshold() = elements;
        return value;
    });
}

VALUE enum_value(VALUE self) {
    return checked([&]() -> VALUE {
        const auto& v = Owned<c10::IValue>::get(self);
        if (!v.isInt()) throw Mismatch{};
        ID op = rb_frame_this_func();
        auto n = v.toInt();
        TORCH_CHECK(n >= 0 && n <= INT8_MAX, "Invalid enum value");
        if (op == rb_intern("to_layout")) {
            for (auto entry : layouts)
                if (entry.second == v.toLayout()) return ID2SYM(rb_intern(entry.first));
        } else if (op == rb_intern("to_scalar_type")) {
            for (auto entry : dtypes)
                if (entry.second == v.toScalarType()) return ID2SYM(rb_intern(entry.first));
        } else if (op == rb_intern("to_q_scheme")) {
            TORCH_CHECK(n < c10::COMPILE_TIME_NUM_QSCHEMES, "Invalid quantization scheme");
            return ID2SYM(rb_intern(c10::toString(v.toQScheme()).c_str()));
        } else {
            switch (v.toMemoryFormat()) {
                case at::MemoryFormat::Contiguous: return ID2SYM(rb_intern("contiguous"));
                case at::MemoryFormat::Preserve: return ID2SYM(rb_intern("preserve"));
                case at::MemoryFormat::ChannelsLast: return ID2SYM(rb_intern("channels_last"));
                case at::MemoryFormat::ChannelsLast3d: return ID2SYM(rb_intern("channels_last_3d"));
                default: break;
            }
        }
        TORCH_CHECK(false, "Unsupported enum value");
    });
}

VALUE sizes(VALUE self) {
    auto& input = tensor(self);
    return checked([&] {
        VALUE result = rb_ary_new();
        for (auto size : input.sizes()) rb_ary_push(result, LL2NUM(size));
        return result;
    });
}

VALUE item(VALUE self) {
    auto& input = tensor(self);
    return checked([&] {
        auto scalar = input.item();
        auto convert = [&]() -> VALUE {
            if (scalar.isBoolean()) return scalar.toBool() ? Qtrue : Qfalse;
            if (scalar.isIntegral(false)) return LL2NUM(scalar.toLong());
            if (scalar.isComplex()) {
                auto value = scalar.toComplexDouble();
                return rb_complex_new(DBL2NUM(value.real()), DBL2NUM(value.imag()));
            }
            return DBL2NUM(scalar.toDouble());
        };
        return protect(convert);
    });
}

}

// mkmf exports the function through a .def file on Windows, but under Wine that file has no name in it.
#ifdef _WIN32
#define RBTORCH_EXPORT __declspec(dllexport)
#else
#define RBTORCH_EXPORT
#endif
extern "C" RBTORCH_EXPORT void Init_native() {
    using namespace rbtorch;
    VALUE mod = rb_define_module("RbTorchAI");
    tensor_class = rb_define_class_under(mod, "Tensor", rb_cObject);
    rb_global_variable(&tensor_class);
    rb_undef_alloc_func(tensor_class);
    register_blobs(mod);
    register_metadata();
    register_autograd(mod);
    VALUE core = rb_define_module_under(mod, "C10");
    register_values(mod, core);
    register_scopes(mod, core);
    functional::register_functions(mod);
    register_modules(mod);
    extern void register_training(VALUE);
    register_training(mod);
    register_archive(mod);
    register_stable(mod);
    register_frontend(mod, core, tensor_class);
    register_library(mod);
    register_dictionary(mod);
    register_accelerators(mod, core, tensor_class);
    ext::register_misc(mod);
    ext::register_c10d(mod);
    ext::register_aoti(mod);
    ext::register_stable_additions(mod);
    register_c10(mod, core);
    numbers::register_all(core);
    lifetime::register_all(core);
    schemas::register_all(core);
    register_python_values(core);
    for (auto name : {"to_layout", "to_scalar_type", "to_memory_format", "to_q_scheme"})
        rb_define_method(rb_const_get(core, rb_intern("IValue")), name, RUBY_METHOD_FUNC(enum_value), 0);
    value_types::register_all(core);
    containers::register_all(core);
    implementation::register_all(core, tensor_class);
    utilities::register_all(core);
    functions::register_all(core);
    handles::register_all(core);
    descriptors::register_all(core);
    conversions::register_all(core);
    buffers::register_all(core);
    dispatching::register_all(core);
    type_tools::register_all(core);
    extras::register_all(core);
    diagnostics::register_all(core);
    support::register_all(core);
    ext::register_devices(core);
    ext::register_c10_additions(mod, core);
    custom::register_values(core);
    register_inputs(mod, scalar_class);
    register_interop(mod);
    register_arrow(mod);
    register_jit(mod);
    checked([&] { register_operators(mod); return Qnil; });
    meta::register_all(mod);
    simple::register_all(mod);
    simple::register_rest(mod);
    simple::register_autograd_api(mod);
    ext::register_cuda(mod);  // needs C10::Allocator (buffers.cpp)
    ext::register_python(mod);
    rb_define_private_method(rb_singleton_class(mod), "_tidy", RUBY_METHOD_FUNC(tidy), 0);
    rb_define_private_method(rb_singleton_class(mod), "_keep_tensor", RUBY_METHOD_FUNC(keep_tensor), 2);
    rb_define_singleton_method(mod, "gvl_threshold", RUBY_METHOD_FUNC(gvl_threshold), 0);
    rb_define_singleton_method(mod, "gvl_threshold=", RUBY_METHOD_FUNC(set_gvl_threshold), 1);
    rb_define_method(tensor_class, "sizes", RUBY_METHOD_FUNC(sizes), 0);
    rb_define_method(tensor_class, "item", RUBY_METHOD_FUNC(item), 0);
}
