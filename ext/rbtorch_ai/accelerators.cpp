#include <torch/cuda.h>
#include <torch/xpu.h>
#include <torch/types.h>
#include <torch/expanding_array.h>
#include <torch/enum.h>
#include <c10/core/Stream.h>
#ifdef RBTORCH_CUDA
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContextLight.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDACachingAllocator.h>
#endif
#ifdef RBTORCH_XPU
#include <c10/xpu/XPUStream.h>
#endif
#include "ruby_headers.hpp"
#include "bridge.hpp"

namespace rbtorch {
VALUE wrap_device(c10::Device);
c10::DeviceIndex index_arg(VALUE);
VALUE wrap_stream_as(c10::Stream, VALUE);
c10::Stream stream_value(VALUE);

namespace accelerators {
using c10::Stream;
static VALUE base, cuda_stream, xpu_stream;

VALUE flag(bool value) { return value ? Qtrue : Qfalse; }

VALUE symbol(c10::DeviceType type) {
    auto name = c10::DeviceTypeName(type, true);
    return ID2SYM(rb_intern(name.c_str()));
}

VALUE wrap(VALUE klass, Stream s) {
    TORCH_CHECK(klass != cuda_stream || s.device_type() == c10::kCUDA, "Expected CUDA stream");
    TORCH_CHECK(klass != xpu_stream || s.device_type() == c10::kXPU, "Expected XPU stream");
    return wrap_stream_as(s, klass);
}

VALUE make_stream(VALUE klass, VALUE source) {
    return checked([&] {
        if (klass != base) return wrap(klass, stream_value(source));
        return wrap(base, Stream(Stream::DEFAULT, as_device(source)));
    });
}

VALUE unpack_stream(VALUE klass, VALUE id, VALUE index, VALUE kind) {
    return checked([&] {
        auto type = as_device(kind).type();
        auto i = index_arg(index);
        TORCH_CHECK(type != c10::kCPU || i <= 0, "Invalid CPU index");
        return wrap(klass, Stream::unpack3(integer(id), i, type));
    });
}

VALUE equal(VALUE self, VALUE other) {
    if (!rb_obj_is_kind_of(other, base)) return Qfalse;
    return checked([&] { return flag(stream_value(self) == stream_value(other)); });
}

// c10::Stream::wait is a template whose event must implement block(stream).
struct RubyEvent {
    VALUE event, stream;
    void block(const Stream&) const {
        auto call = [&] { return rb_funcall(event, rb_intern("block"), 1, stream); };
        protect(call);
    }
};

VALUE wait_event(VALUE self, VALUE event) {
    return checked([&] {
        stream_value(self).wait(RubyEvent{event, self});
        return Qnil;
    });
}

template<class S>
auto capturing(S stream, int) -> decltype(stream.is_capturing(), VALUE{}) {
    return flag(stream.is_capturing());
}

template<class S>
VALUE capturing(S, long) {
    TORCH_CHECK(false, "is_capturing is unavailable for this LibTorch version and backend");
}

template<class S>
auto native(S stream, int) -> decltype(stream.native_handle(), VALUE{}) {
    return ULL2NUM((uintptr_t)stream.native_handle());
}

template<class S>
VALUE native(S, long) {
    TORCH_CHECK(false, "native_handle is unavailable for this LibTorch version and backend");
}

VALUE stream_info(VALUE self) {
    return checked([&]() -> VALUE {
        auto s = stream_value(self);
        auto op = rb_frame_this_func();
        if (op == rb_intern("id")) return LL2NUM(s.id());
        if (op == rb_intern("hash")) return ULL2NUM(s.hash());
        if (op == rb_intern("device")) return wrap_device(s.device());
        if (op == rb_intern("device_index")) return INT2NUM(s.device_index());
        if (op == rb_intern("device_type")) return symbol(s.device_type());
        if (op == rb_intern("unwrap")) return wrap(base, s);
        if (op == rb_intern("pack3")) {
            auto parts = s.pack3();
            auto array = [&] { return rb_ary_new_from_args(3, LL2NUM(parts.stream_id),
                INT2NUM(parts.device_index), symbol(parts.device_type)); };
            return protect(array);
        }
        if (op == rb_intern("query")) return flag(s.query());
        if (op == rb_intern("synchronize")) {
            s.synchronize();
            return Qnil;
        }
#ifdef RBTORCH_CUDA
        if (s.device_type() == c10::kCUDA) {
            c10::cuda::CUDAStream stream(s);
            if (op == rb_intern("priority")) return INT2NUM(stream.priority());
            if (op == rb_intern("is_capturing")) {
                cudaStreamCaptureStatus status;
                C10_CUDA_CHECK(cudaStreamIsCapturing(stream.stream(), &status));
                return flag(status != cudaStreamCaptureStatusNone);
            }
            return ULL2NUM(reinterpret_cast<uintptr_t>(stream.stream()));
        }
#endif
#ifdef RBTORCH_XPU
        if (s.device_type() == c10::kXPU) {
            c10::xpu::XPUStream stream(s);
            if (op == rb_intern("priority")) return INT2NUM(stream.priority());
            if (op == rb_intern("is_capturing")) return capturing(stream, 0);
            return ULL2NUM(reinterpret_cast<uintptr_t>(&stream.queue()));
        }
#endif
        if (op == rb_intern("is_capturing")) return capturing(s, 0);
        if (op == rb_intern("native_handle")) return native(s, 0);
        TORCH_CHECK(false, "Stream backend disabled at build time");
    });
}

VALUE range(VALUE klass) {
    return checked([&]() -> VALUE {
        std::tuple<int, int> limits;
        if (klass == cuda_stream) {
#ifdef RBTORCH_CUDA
            limits = c10::cuda::CUDAStream::priority_range();
#else
            TORCH_CHECK(false, "Build with --enable-cuda");
#endif
        } else {
#ifdef RBTORCH_XPU
            limits = c10::xpu::XPUStream::priority_range();
#else
            TORCH_CHECK(false, "Build with --enable-xpu");
#endif
        }
        return rb_ary_new_from_args(2, INT2NUM(std::get<0>(limits)), INT2NUM(std::get<1>(limits)));
    });
}

uint64_t unsigned_number(VALUE v) {
    if (!RB_INTEGER_TYPE_P(v)) throw Mismatch{};
    uint64_t n;
    auto convert = [&]() -> VALUE { n = NUM2ULL(v); return Qnil; };
    protect(convert);
    return n;
}

VALUE xpu_api(int argc, VALUE* argv, VALUE) {
    auto op = rb_frame_this_func();
    bool no_args = op == rb_intern("device_count") || op == rb_intern("is_available");
    rb_check_arity(argc, no_args ? 0 : 1, no_args ? 0 : 1);
    return checked([&]() -> VALUE {
        if (op == rb_intern("device_count")) return SIZET2NUM(torch::xpu::device_count());
        if (op == rb_intern("is_available")) return flag(torch::xpu::is_available());
        if (op == rb_intern("synchronize")) torch::xpu::synchronize(index_arg(argv[0]));
        else if (op == rb_intern("manual_seed")) torch::xpu::manual_seed(unsigned_number(argv[0]));
        else torch::xpu::manual_seed_all(unsigned_number(argv[0]));
        return Qnil;
    });
}

#ifdef RBTORCH_CUDA
VALUE properties(const cudaDeviceProp& p) {
    auto hash = rb_hash_new();
    rb_hash_aset(hash, ID2SYM(rb_intern("name")), rb_str_new_cstr(p.name));
    rb_hash_aset(hash, ID2SYM(rb_intern("major")), INT2NUM(p.major));
    rb_hash_aset(hash, ID2SYM(rb_intern("minor")), INT2NUM(p.minor));
    rb_hash_aset(hash, ID2SYM(rb_intern("total_global_mem")), SIZET2NUM(p.totalGlobalMem));
    rb_hash_aset(hash, ID2SYM(rb_intern("warp_size")), INT2NUM(p.warpSize));
    rb_hash_aset(hash, ID2SYM(rb_intern("multi_processor_count")), INT2NUM(p.multiProcessorCount));
    return hash;
}
#endif

VALUE cuda_api(int argc, VALUE* argv, VALUE) {
    auto op = rb_frame_this_func();
    if (op == rb_intern("synchronize")) {
        rb_check_arity(argc, 0, 1);
        return checked([&] {
            torch::cuda::synchronize(argc ? integer(argv[0]) : -1);
            return Qnil;
        });
    }
    if (op == rb_intern("manual_seed") || op == rb_intern("manual_seed_all")) {
        rb_check_arity(argc, 1, 1);
        return checked([&] {
            if (op == rb_intern("manual_seed")) torch::cuda::manual_seed(unsigned_number(argv[0]));
            else torch::cuda::manual_seed_all(unsigned_number(argv[0]));
            return Qnil;
        });
    }
    int count = op == rb_intern("can_device_access_peer") ? 2 : op == rb_intern("get_device_properties");
    rb_check_arity(argc, count, count);
    return checked([&]() -> VALUE {
        if (op == rb_intern("is_available")) return flag(torch::cuda::is_available());
        if (op == rb_intern("cudnn_is_available")) return flag(torch::cuda::cudnn_is_available());
        if (op == rb_intern("device_count")) return INT2NUM(torch::cuda::device_count());
#ifdef RBTORCH_CUDA
        auto devices = torch::cuda::device_count();
        TORCH_CHECK(devices > 0, "No CUDA devices");
        for (int i = 0; i < argc; ++i)
            TORCH_CHECK(index_arg(argv[i]) >= 0 && index_arg(argv[i]) < devices, "Invalid CUDA index");
        if (op == rb_intern("current_device")) return INT2NUM(c10::cuda::current_device());
        if (op == rb_intern("warp_size")) return INT2NUM(at::cuda::warp_size());
        if (op == rb_intern("can_device_access_peer"))
            return flag(at::cuda::canDeviceAccessPeer(index_arg(argv[0]), index_arg(argv[1])));
        if (op == rb_intern("get_device_properties")) return properties(*at::cuda::getDeviceProperties(index_arg(argv[0])));
        if (op == rb_intern("get_current_device_properties")) return properties(*at::cuda::getCurrentDeviceProperties());
#define HANDLE(name, method) if (op == rb_intern(name)) return ULL2NUM(reinterpret_cast<uintptr_t>(at::cuda::method()))
        HANDLE("get_current_cudablas_handle", getCurrentCUDABlasHandle);
        HANDLE("get_current_cudablas_lt_handle", getCurrentCUDABlasLtHandle);
        HANDLE("get_current_cudasolver_dn_handle", getCurrentCUDASolverDnHandle);
        HANDLE("get_current_cudasparse_handle", getCurrentCUDASparseHandle);
#undef HANDLE
#endif
        TORCH_CHECK(false, "Build with --enable-cuda");
    });
}

static VALUE cuda_ns;
VALUE streams(int argc, VALUE* argv, VALUE mod) {
    auto op = rb_frame_this_func();
    bool pool = op == rb_intern("get_stream_from_pool");
    bool external = op == rb_intern("get_stream_from_external");
    bool set = op == rb_intern("set_current_cudastream") || op == rb_intern("set_current_xpustream");
    rb_check_arity(argc, external ? 2 : set ? 1 : 0, external || pool ? 2 : 1);
    return checked([&]() -> VALUE {
        bool cuda = mod == cuda_ns;
        auto type = cuda ? c10::kCUDA : c10::kXPU;
        auto devices = cuda ? size_t(torch::cuda::device_count()) : torch::xpu::device_count();
        TORCH_CHECK(devices, "No devices available for ", type);
        c10::DeviceIndex index = -1;
        if (set) {
            auto s = stream_value(argv[0]);
            TORCH_CHECK(s.device_type() == type, "Wrong stream type");
            index = s.device_index();
        } else if (argc > (external || pool ? 1 : 0)) index = index_arg(argv[argc-1]);
        TORCH_CHECK((index == -1 && !external && !set) || size_t(index) < devices, "Invalid device index");
        VALUE priority = pool && argc ? argv[0] : Qfalse;
        auto numeric = RB_INTEGER_TYPE_P(priority);
        auto level = numeric ? integer(priority) : 0;
        TORCH_CHECK(level >= INT_MIN && level <= INT_MAX, "Invalid priority");
        if (cuda) {
#ifdef RBTORCH_CUDA
            using namespace c10::cuda;
            if (set) {
                setCurrentCUDAStream(CUDAStream(stream_value(argv[0])));
                return Qnil;
            }
            if (external) return wrap(cuda_stream, getStreamFromExternal(
                reinterpret_cast<cudaStream_t>(unsigned_number(argv[0])), index));
            if (pool) return wrap(cuda_stream, numeric ? getStreamFromPool(int(level), index)
                                                       : getStreamFromPool(boolean(priority), index));
            return wrap(cuda_stream, op == rb_intern("get_default_cuda_stream")
                ? getDefaultCUDAStream(index) : getCurrentCUDAStream(index));
#else
            TORCH_CHECK(false, "Build with --enable-cuda");
#endif
        }
#ifdef RBTORCH_XPU
        using namespace c10::xpu;
        if (set) {
            setCurrentXPUStream(XPUStream(stream_value(argv[0])));
            return Qnil;
        }
        if (pool) return wrap(xpu_stream, numeric ? getStreamFromPool(int(level), index)
                                                  : getStreamFromPool(boolean(priority), index));
        if (op == rb_intern("sync_streams_on_device")) {
            syncStreamsOnDevice(index);
            return Qnil;
        }
        return wrap(xpu_stream, getCurrentXPUStream(index));
#else
        TORCH_CHECK(false, "Build with --enable-xpu");
#endif
    });
}
} // namespace accelerators

#ifdef RBTORCH_CUDA
VALUE cuda_callbacks(VALUE) {
    return checked([] {
        VALUE keys = rb_ary_new();
        for (auto& key : c10::FreeCudaMemoryCallbacksRegistry()->Keys())
            rb_ary_push(keys,rb_str_new_cstr(key.c_str()));
        return keys;
    });
}
#endif
void register_accelerators(VALUE mod, VALUE core, VALUE tensors) {
#ifdef RBTORCH_CUDA
    rb_define_singleton_method(core,"free_cuda_memory_callbacks_registry",RUBY_METHOD_FUNC(cuda_callbacks),0);
#endif
    using namespace accelerators;
    auto cuda = rb_define_module_under(mod, "Cuda");
    auto xpu = rb_define_module_under(mod, "Xpu");
    cuda_ns = rb_define_module_under(core, "Cuda");
    auto xpu_ns = rb_define_module_under(core, "Xpu");
    base = rb_const_get(core, rb_intern("Stream"));
    cuda_stream = rb_const_get(cuda_ns, rb_intern("CUDAStream"));
    xpu_stream = rb_define_class_under(xpu_ns, "XPUStream", base);
    for (auto slot : {&base, &cuda_stream, &xpu_stream, &cuda_ns}) rb_global_variable(slot);
    VALUE (*is_cuda)(VALUE) = [](VALUE self) -> VALUE { return flag(tensor(self).is_cuda()); };
    rb_define_method(tensors, "is_cuda", RUBY_METHOD_FUNC(is_cuda), 0);
    rb_define_singleton_method(base, "new", RUBY_METHOD_FUNC(make_stream), 1);
    rb_define_singleton_method(base, "unpack3", RUBY_METHOD_FUNC(unpack_stream), 3);
    rb_define_method(base, "==", RUBY_METHOD_FUNC(equal), 1);
    rb_define_alias(base, "eql?", "==");
    rb_define_method(base, "wait", RUBY_METHOD_FUNC(wait_event), 1);
    for (auto name : {"id", "hash", "device", "device_type", "device_index", "pack3", "query",
                      "synchronize", "is_capturing", "native_handle"})
        rb_define_method(base, name, RUBY_METHOD_FUNC(stream_info), 0);
    for (auto klass : {cuda_stream, xpu_stream}) {
        rb_define_singleton_method(klass, "priority_range", RUBY_METHOD_FUNC(range), 0);
        rb_define_method(klass, "priority", RUBY_METHOD_FUNC(stream_info), 0);
        rb_define_method(klass, "unwrap", RUBY_METHOD_FUNC(stream_info), 0);
        rb_define_alias(klass, "to_stream", "unwrap");
    }
    rb_define_method(cuda_stream, "stream", RUBY_METHOD_FUNC(stream_info), 0);
    rb_define_alias(cuda_stream, "to_cuda_stream_t", "stream");
    rb_define_method(xpu_stream, "queue", RUBY_METHOD_FUNC(stream_info), 0);
    rb_define_alias(xpu_stream, "to_sycl__queue_ref", "queue");
    rb_define_alias(xpu_stream, "to_sycl__queue_ptr", "queue");
    for (auto name : {"device_count", "is_available", "manual_seed", "manual_seed_all", "synchronize"})
        rb_define_singleton_method(xpu, name, RUBY_METHOD_FUNC(xpu_api), -1);
    for (auto name : {"device_count", "is_available", "cudnn_is_available", "manual_seed",
                      "manual_seed_all", "synchronize", "can_device_access_peer", "get_current_cudablas_handle",
                      "get_current_cudablas_lt_handle", "get_current_cudasolver_dn_handle",
                      "get_current_cudasparse_handle", "get_current_device_properties",
                      "get_device_properties", "warp_size"})
        rb_define_singleton_method(cuda, name, RUBY_METHOD_FUNC(cuda_api), -1);
    rb_define_singleton_method(cuda_ns, "current_device", RUBY_METHOD_FUNC(cuda_api), -1);
    for (auto name : {"get_current_cudastream", "get_default_cuda_stream", "get_stream_from_external",
                      "get_stream_from_pool", "set_current_cudastream"})
        rb_define_singleton_method(cuda_ns, name, RUBY_METHOD_FUNC(streams), -1);
    for (auto name : {"get_current_xpustream", "get_stream_from_pool", "set_current_xpustream", "sync_streams_on_device"})
        rb_define_singleton_method(xpu_ns, name, RUBY_METHOD_FUNC(streams), -1);
}
} // namespace rbtorch
