#include <ATen/CPUGeneratorImpl.h>
#include <ATen/DeviceAccelerator.h>
#include <ATen/Parallel.h>
#include <ATen/Version.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/csrc/inductor/aoti_torch/utils.h>
#include <torch/headeronly/util/shim_utils.h>
#include <mutex>
#include "api.hpp"

namespace rbtorch {
VALUE generator_class;
namespace stable {
using Stable = torch::stable::Tensor;
using Storage = Owned<Stable>;
using Gen = Owned<at::Generator>;

VALUE make(VALUE klass, VALUE source) {
    return checked([&] {
        if (rb_typeddata_is_kind_of(source, &Storage::type)) {  // Tensor(const Tensor&)
            auto result = Storage::create(klass, Stable(Storage::get(source)));
            auto mark = [&] { return rb_iv_set(result, "@get", rb_iv_get(source, "@get")); };
            protect(mark);
            return result;
        }
        auto value = require_tensor(source);
        AtenTensorHandle handle = nullptr;
        TORCH_ERROR_CODE_CHECK(aoti_torch_assign_tensors_out(
            torch::aot_inductor::tensor_pointer_to_tensor_handle(&value), &handle));
        Stable owned(handle);
        auto result = Storage::create(klass, std::move(owned));
        auto mark = [&] { return rb_iv_set(result, "@get", source); };
        protect(mark);
        return result;
    });
}

VALUE metadata(VALUE self) {
    return checked([&]() -> VALUE {
        const auto& s = Storage::get(self);
        TORCH_CHECK(s.get(), "Moved stable::Tensor");
        auto& t = *torch::aot_inductor::tensor_handle_to_tensor_pointer(s.get());
        auto id = rb_frame_this_func();
        if (id == rb_intern("defined")) return t.defined() ? Qtrue : Qfalse;
        TORCH_CHECK(t.defined(), "Undefined tensor");
        if (id == rb_intern("data_ptr")) return ULL2NUM(reinterpret_cast<uintptr_t>(s.data_ptr()));
        if (id == rb_intern("const_data_ptr")) return ULL2NUM(reinterpret_cast<uintptr_t>(t.const_data_ptr()));
        if (id == rb_intern("mutable_data_ptr")) return ULL2NUM(reinterpret_cast<uintptr_t>(t.mutable_data_ptr()));
        if (id == rb_intern("get_device_index") || id == rb_intern("get_device")) return INT2NUM(s.get_device());
        if (id == rb_intern("device")) return wrap_device(t.device());
        if (id == rb_intern("dim")) return LL2NUM(s.dim());
        if (id == rb_intern("numel")) return LL2NUM(s.numel());
        if (id == rb_intern("element_size")) return LL2NUM(t.element_size());
        if (id == rb_intern("storage_offset")) return LL2NUM(t.storage_offset());
        if (id == rb_intern("is_cuda")) return s.is_cuda() ? Qtrue : Qfalse;
        if (id == rb_intern("is_contiguous")) return s.is_contiguous() ? Qtrue : Qfalse;
        if (id == rb_intern("is_cpu")) return t.is_cpu() ? Qtrue : Qfalse;
        if (id == rb_intern("has_storage")) return t.has_storage() ? Qtrue : Qfalse;
        if (id == rb_intern("is_conj")) return t.is_conj() ? Qtrue : Qfalse;
        if (id == rb_intern("is_neg")) return t.is_neg() ? Qtrue : Qfalse;
        return t.is_inference() ? Qtrue : Qfalse;
    });
}

VALUE dimension(VALUE self, VALUE axis) {
    return checked([&] {
        const auto& t = Storage::get(self);
        TORCH_CHECK(t.get(), "Moved stable::Tensor");
        auto index = at::maybe_wrap_dim(integer(axis), t.dim(), false);
        return LL2NUM(rb_frame_this_func() == rb_intern("size") ? t.size(index) : t.stride(index));
    });
}

VALUE generator_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 0, 1);
    return checked([&] {
        return Gen::create(klass, argc ? at::detail::createCPUGenerator(integer(argv[0]))
                                       : at::detail::createCPUGenerator());
    });
}

VALUE generator_device(VALUE self) {
    return checked([&] { return wrap_device(Gen::get(self).device()); });
}

VALUE generator_get(VALUE self) {
    return checked([&] { return ULL2NUM(reinterpret_cast<uintptr_t>(Gen::get(self).unsafeGetGeneratorImpl())); });
}

VALUE capability(VALUE) {
    return checked([] { return ruby_string(at::get_cpu_capability()); });
}

VALUE current_device(VALUE) {
    return checked([] { return INT2NUM(at::accelerator::getDeviceIndex()); });
}

VALUE parallel(VALUE, VALUE first, VALUE last, VALUE grain) {
    if (!rb_block_given_p()) rb_raise(rb_eArgError, "Block required");
    return checked([&] {
        auto begin = integer(first), end = integer(last), step = integer(grain);
        TORCH_CHECK(step >= 0, "Negative grain size");
        std::mutex mutex;
        std::vector<std::pair<int64_t,int64_t>> ranges;
        at::parallel_for(begin, end, step, [&](int64_t a, int64_t b) {
            std::lock_guard<std::mutex> lock(mutex);
            ranges.emplace_back(a,b);
        });
        // Only MRI's calling thread may enter the Ruby VM.
        for (auto [a,b] : ranges) {
            auto yield = [&] { return rb_yield_values(2, LL2NUM(a), LL2NUM(b)); };
            protect(yield);
        }
        return Qnil;
    });
}

VALUE symint(VALUE, VALUE number) {
    return checked([&] {
        c10::SymInt value(integer(number));
        TORCH_CHECK(!value.is_heap_allocated(), "Only inline SymInt values are supported");
        return LL2NUM(value.guard_int(__FILE__, __LINE__));
    });
}
} // namespace stable

void register_stable(VALUE mod) {
    auto ns = rb_define_module_under(mod, "Stable");
    auto cpu = rb_define_module_under(ns, "Cpu");
    auto accelerator = rb_define_module_under(ns, "Accelerator");
    auto klass = rb_define_class_under(ns, "Tensor", rb_cObject);
    rb_undef_alloc_func(klass);
    rb_define_singleton_method(klass, "new", RUBY_METHOD_FUNC(stable::make), 1);
    for (auto name : {"dim","numel","data_ptr","const_data_ptr","mutable_data_ptr","defined","device",
                      "is_cuda","is_cpu","is_contiguous","has_storage","is_conj","is_neg","is_inference",
                      "element_size","storage_offset","get_device_index","get_device"})
        rb_define_method(klass, name, RUBY_METHOD_FUNC(stable::metadata), 0);
    for (auto name : {"size","stride"}) rb_define_method(klass, name, RUBY_METHOD_FUNC(stable::dimension), 1);
    // operator=(const Tensor&) copies the shared handle; operator=(Tensor&&) is assign(other, move: true).
    rb_define_method(klass, "assign", RUBY_METHOD_FUNC(+[](int argc, VALUE* argv, VALUE self) -> VALUE {
        rb_check_arity(argc, 1, 2);
        bool move = argc == 2 && RTEST(argv[1]);
        VALUE ref = rb_iv_get(argv[0], "@get");
        checked([&] {
            auto& target = stable::Storage::get(self);
            auto& source = stable::Storage::get(argv[0]);
            if (move) target = std::move(source); else target = source;
            return Qnil;
        });
        rb_iv_set(self, "@get", ref);
        return self;
    }), -1);
    rb_define_method(klass, "close", RUBY_METHOD_FUNC(stable::Storage::close), 0);  // ~Tensor
    generator_class = rb_define_class_under(ns, "Generator", rb_cObject);
    rb_global_variable(&generator_class);
    rb_undef_alloc_func(generator_class);
    rb_define_singleton_method(generator_class, "new", RUBY_METHOD_FUNC(stable::generator_new), -1);
    rb_define_method(generator_class, "device", RUBY_METHOD_FUNC(stable::generator_device), 0);
    rb_define_method(generator_class, "get", RUBY_METHOD_FUNC(stable::generator_get), 0);
    rb_define_singleton_method(cpu, "get_cpu_capability", RUBY_METHOD_FUNC(stable::capability), 0);
    rb_define_singleton_method(accelerator, "get_current_device_index", RUBY_METHOD_FUNC(stable::current_device), 0);
    VALUE (*threads)(VALUE) = [](VALUE) -> VALUE {
        return checked([] { return INT2NUM(at::get_num_threads()); });
    };
    rb_define_singleton_method(ns, "get_num_threads", RUBY_METHOD_FUNC(threads), 0);
    rb_define_singleton_method(ns, "parallel_for", RUBY_METHOD_FUNC(stable::parallel), 3);
    auto sym = rb_define_class_under(ns, "SymInt", rb_cObject);
    rb_define_singleton_method(sym, "inline_value", RUBY_METHOD_FUNC(stable::symint), 1);
    register_python(ns);
}
}
