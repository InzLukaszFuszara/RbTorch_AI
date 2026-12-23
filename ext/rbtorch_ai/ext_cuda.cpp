// Stage 1.9: c10::cuda and at::cuda (CUDA build variant, --enable-cuda) and c10::xpu (--enable-xpu).
// The stream classes inherit the generic C10::Stream members (accelerators.cpp).
// Device memory is never addressed by Ruby integers: allocations are RawAllocation handles and
// tensors provide their data pointers.
#include "device_values.hpp"
#include "ext_common.hpp"
#ifdef RBTORCH_CUDA
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContextLight.h>
#include <ATen/cuda/MemPool.h>
#include <c10/cuda/CUDAAllocatorConfig.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDADeviceAssertionHost.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAMiscFunctions.h>
#include <c10/cuda/CUDAStream.h>
#endif
#ifdef RBTORCH_XPU
#include <c10/xpu/XPUFunctions.h>
#include <c10/xpu/XPUStream.h>
#endif

#undef ALLOC  // ruby/internal/memory.h; collides with c10::CachingDeviceAllocator::RecordContext::ALLOC

namespace rbtorch {
c10::Stream stream_value(VALUE);
VALUE wrap_stream(c10::Stream);
namespace simple {
void defer(VALUE proc, std::vector<c10::IValue> arguments, bool release);
void keep_proc(VALUE proc);
}  // namespace simple
namespace ext {
namespace {

#ifdef RBTORCH_CUDA
namespace cca = c10::cuda::CUDACachingAllocator;
using c10::cuda::CUDAStream;

CUDAStream cuda_stream(VALUE v) { return CUDAStream(stream_value(v)); }
cudaStream_t raw_stream(VALUE v) { return NIL_P(v) ? nullptr : cuda_stream(v).stream(); }
c10::DeviceIndex index(VALUE v) { return static_cast<c10::DeviceIndex>(NUM2INT(v)); }
using device_values::pool_id;
using device_values::pool_value;

// Memory from raw_alloc: freed by close (raw_delete) unless released earlier. Memory returned as
// c10::DataPtr (allocate_with_address, BLAS workspaces) is freed by its own deleter.
struct RawAllocation {
    c10::DataPtr data;
    void* ptr = nullptr;
    cca::CUDAAllocator* owner = nullptr;
    RawAllocation() = default;
    RawAllocation(void* p, cca::CUDAAllocator* a) : ptr(p), owner(a) {}
    explicit RawAllocation(c10::DataPtr d) : data(std::move(d)), ptr(data.get()) {}
    RawAllocation(RawAllocation&& o) noexcept
        : data(std::move(o.data)), ptr(std::exchange(o.ptr, nullptr)), owner(o.owner) {}
    RawAllocation& operator=(RawAllocation&& o) noexcept {
        std::swap(data, o.data);
        std::swap(ptr, o.ptr);
        std::swap(owner, o.owner);
        return *this;
    }
    ~RawAllocation() {
        if (ptr && owner) owner->raw_delete(ptr);
    }
};
VALUE raw_class, allocator_class, state_class, pool_class, registry_class, mutex_class, ipc_class, warning_class;
VALUE segment_size_class, context_class, config_class, log_class, graph_class, blas_class;
VALUE raw_data(c10::DataPtr d) { return Owned<RawAllocation>::create(raw_class, RawAllocation(std::move(d))); }
// Pointer of a Ruby memory handle: RawAllocation, Tensor (data pointer) or IPC pointer.
void* pointer(VALUE v) {
    if (rb_typeddata_is_kind_of(v, &Owned<RawAllocation>::type)) {
        auto& r = Owned<RawAllocation>::get(v);
        TORCH_CHECK(r.ptr, "Freed RawAllocation");
        return r.ptr;
    }
    if (rb_typeddata_is_kind_of(v, &Owned<std::shared_ptr<void>>::type)) return Owned<std::shared_ptr<void>>::get(v).get();
    return jit::tensor_arg(v).data_ptr();
}
cca::CUDAAllocator* allocator(VALUE v) {
    if (NIL_P(v)) return nullptr;
    auto* a = Owned<cca::CUDAAllocator*>::get(v);
    TORCH_CHECK(a, "Empty CUDAAllocator");
    return a;
}
// Allocators known to Ruby live as long as the process, so the shared pointer does not own them.
std::shared_ptr<cca::CUDAAllocator> shared_allocator(VALUE v) {
    return std::shared_ptr<cca::CUDAAllocator>(allocator(v), [](cca::CUDAAllocator*) {});
}
VALUE wrap_allocator(cca::CUDAAllocator* a) { return a ? Owned<cca::CUDAAllocator*>::create(allocator_class, a) : Qnil; }

using device_values::stats_value;
using device_values::action_names;
using device_values::trace_value;
c10::IValue trace_ivalue(const cca::TraceEntry& e) {
    c10::impl::GenericDict d(c10::StringType::get(), c10::AnyType::get());
    d.insert("action", std::string(action_names[e.action_]));
    d.insert("device", static_cast<int64_t>(e.device_));
    d.insert("addr", static_cast<int64_t>(e.addr_));
    d.insert("size", static_cast<int64_t>(e.size_));
    d.insert("compile_context", e.compile_context_);
    return d;
}
VALUE snapshot_value(const cca::SnapshotInfo& s) {
    VALUE h = rb_hash_new();
    VALUE segments = array();
    for (auto& seg : s.segments) {
        VALUE g = rb_hash_new();
        rb_hash_aset(g, symbol("device"), INT2NUM(seg.device));
        rb_hash_aset(g, symbol("address"), ULL2NUM(seg.address));
        rb_hash_aset(g, symbol("total_size"), ULL2NUM(seg.total_size));
        rb_hash_aset(g, symbol("requested_size"), ULL2NUM(seg.requested_size));
        rb_hash_aset(g, symbol("allocated_size"), ULL2NUM(seg.allocated_size));
        rb_hash_aset(g, symbol("active_size"), ULL2NUM(seg.active_size));
        rb_hash_aset(g, symbol("is_large"), flag(seg.is_large));
        rb_hash_aset(g, symbol("is_expandable"), flag(seg.is_expandable));
        rb_hash_aset(g, symbol("owner_private_pool_id"), pool_value(seg.owner_private_pool_id));
        VALUE blocks = array();
        for (auto& b : seg.blocks) {
            VALUE bh = rb_hash_new();
            rb_hash_aset(bh, symbol("size"), ULL2NUM(b.size));
            rb_hash_aset(bh, symbol("requested_size"), ULL2NUM(b.requested_size));
            rb_hash_aset(bh, symbol("gc_counter"), INT2NUM(b.gc_counter));
            rb_hash_aset(bh, symbol("allocated"), flag(b.allocated));
            rb_hash_aset(bh, symbol("active"), flag(b.active));
            push(blocks, bh);
        }
        rb_hash_aset(g, symbol("blocks"), blocks);
        push(segments, g);
    }
    rb_hash_aset(h, symbol("segments"), segments);
    VALUE traces = array();
    for (auto& device : s.device_traces) {
        VALUE t = array();
        for (auto& e : device) push(t, trace_value(e));
        push(traces, t);
    }
    rb_hash_aset(h, symbol("device_traces"), traces);
    VALUE annotations = array();
    for (auto& a : s.external_annotations) {
        VALUE m = rb_hash_new();
        for (auto& [k, v] : a.metadata_) rb_hash_aset(m, rstr(k), rstr(v));
        push(annotations, rb_assoc_new(INT2NUM(a.device_), m));
    }
    rb_hash_aset(h, symbol("external_annotations"), annotations);
    VALUE c = rb_hash_new();
    auto& cfg = s.config_metadata;
    rb_hash_aset(c, symbol("garbage_collection_threshold"), DBL2NUM(cfg.garbage_collection_threshold));
    rb_hash_aset(c, symbol("max_split_size"), ULL2NUM(cfg.max_split_size));
    rb_hash_aset(c, symbol("pinned_num_register_threads"), ULL2NUM(cfg.pinned_num_register_threads));
    rb_hash_aset(c, symbol("expandable_segments"), flag(cfg.expandable_segments));
    rb_hash_aset(c, symbol("release_lock_on_malloc"), flag(cfg.release_lock_on_malloc));
    rb_hash_aset(c, symbol("pinned_use_host_register"), flag(cfg.pinned_use_host_register));
    rb_hash_aset(c, symbol("last_allocator_settings"), rstr(cfg.last_allocator_settings));
    VALUE div = array();
    for (auto d : cfg.roundup_power2_divisions) push(div, ULL2NUM(d));
    rb_hash_aset(c, symbol("roundup_power2_divisions"), div);
    rb_hash_aset(c, symbol("graph_capture_record_stream_reuse"), flag(cfg.graph_capture_record_stream_reuse));
    rb_hash_aset(c, symbol("max_round_threshold"), ULL2NUM(cfg.max_round_threshold));
    rb_hash_aset(c, symbol("max_cached_size"), ULL2NUM(cfg.max_cached_size));
    rb_hash_aset(h, symbol("config_metadata"), c);
    VALUE host = array();
    for (auto& seg : s.host_segments) {
        VALUE g = rb_hash_new();
        rb_hash_aset(g, symbol("address"), ULL2NUM(seg.address));
        rb_hash_aset(g, symbol("size"), ULL2NUM(seg.size));
        rb_hash_aset(g, symbol("allocated"), flag(seg.allocated));
        rb_hash_aset(g, symbol("active"), flag(seg.active));
        rb_hash_aset(g, symbol("owner_private_pool_id"), pool_value(seg.owner_private_pool_id));
        push(host, g);
    }
    rb_hash_aset(h, symbol("host_segments"), host);
    VALUE host_traces = array();
    for (auto& e : s.host_traces) push(host_traces, trace_value(e));
    rb_hash_aset(h, symbol("host_traces"), host_traces);
    return h;
}
cca::RecordContext record_context(VALUE v) {
    if (is_symbol(v, "never")) return cca::RecordContext::NEVER;
    if (is_symbol(v, "state")) return cca::RecordContext::STATE;
    if (is_symbol(v, "alloc")) return cca::RecordContext::ALLOC;
    if (is_symbol(v, "all")) return cca::RecordContext::ALL;
    throw Mismatch{};
}
std::unordered_set<void*> pointer_set(VALUE v) {
    if (!RB_TYPE_P(v, T_ARRAY)) throw Mismatch{};
    std::unordered_set<void*> out;
    for (long i = 0; i < RARRAY_LEN(v); ++i) out.insert(pointer(rb_ary_entry(v, i)));
    return out;
}
// Ruby observers run later in RbTorchAI.poll_callbacks (allocator events may come from any thread).
// The four numbers are (device, allocated, total, free) for OutOfMemoryObserver and
// (device, alloc_size, total_allocated, device_total) for OomRejectionObserver.
cca::OutOfMemoryObserver oom_observer(VALUE proc) {
    rb_gc_register_mark_object(proc);
    simple::keep_proc(proc);
    return [proc](int64_t device, size_t allocated, size_t total, size_t free) {
        simple::defer(proc, {device, static_cast<int64_t>(allocated), static_cast<int64_t>(total), static_cast<int64_t>(free)}, false);
    };
}
cca::AllocatorTraceTracker trace_tracker(VALUE proc) {
    rb_gc_register_mark_object(proc);
    simple::keep_proc(proc);
    return [proc](const cca::TraceEntry& e) { simple::defer(proc, {trace_ivalue(e)}, false); };
}
std::function<bool(cudaStream_t)> stream_filter(VALUE proc) {
    if (NIL_P(proc)) return [](cudaStream_t) { return true; };
    rb_gc_register_mark_object(proc);
    return [proc](cudaStream_t s) {
        VALUE stream = wrap_stream(c10::cuda::getStreamFromExternal(s, c10::cuda::current_device()).unwrap());
        return RTEST(call(proc, {stream}));
    };
}
cudaMemcpyKind memcpy_kind(VALUE v) {
    const char* names[] = {"host_to_host", "host_to_device", "device_to_host", "device_to_device", "default"};
    for (int i = 0; i < 5; ++i)
        if (is_symbol(v, names[i])) return static_cast<cudaMemcpyKind>(i);
    return static_cast<cudaMemcpyKind>(NUM2INT(v));
}
const char* sync_names[] = {"disabled", "warn", "error"};
const char* capture_names[] = {"none", "active", "invalidated"};

// CUDAAllocator methods as instance methods (A = the allocator) and module functions of
// CUDACachingAllocator (A = CUDACachingAllocator::get(), as in the inline free functions).
#define BOTH(name, lo, hi, ...)                                                       \
    XDEF(allocator_class, name, lo, hi, { auto* A = allocator(self); __VA_ARGS__ });  \
    XSDEF(caching, name, lo, hi, { auto* A = cca::get(); __VA_ARGS__ })

void register_allocator(VALUE cuda) {
    VALUE caching = define_module("C10::Cuda::CUDACachingAllocator");
    allocator_class = define_class("C10::Cuda::CUDACachingAllocator::CUDAAllocator", rb_path2class("RbTorchAI::C10::Allocator"));
    rb_gc_register_mark_object(allocator_class);
    raw_class = define_class("C10::Cuda::CUDACachingAllocator::RawAllocation");
    rb_gc_register_mark_object(raw_class);
    XDEF(raw_class, "address", 0, 0, return address(Owned<RawAllocation>::get(self).ptr););
    XDEF(raw_class, "close", 0, 0, return Owned<RawAllocation>::close(self););
    ipc_class = define_class("C10::Cuda::CUDACachingAllocator::IpcPointer");
    rb_gc_register_mark_object(ipc_class);
    XDEF(ipc_class, "address", 0, 0, return address(Owned<std::shared_ptr<void>>::get(self).get()););
    XDEF(ipc_class, "close", 0, 0, return Owned<std::shared_ptr<void>>::close(self););
    state_class = define_class("C10::Cuda::CUDACachingAllocator::AllocatorState");
    rb_gc_register_mark_object(state_class);
    XDEF(state_class, "close", 0, 0, return Owned<std::shared_ptr<cca::AllocatorState>>::close(self););  // ~AllocatorState

    XSDEF(caching, "get", 0, 0, return wrap_allocator(cca::get()););
    BOTH("raw_alloc", 1, 1, return Owned<RawAllocation>::create(raw_class, RawAllocation(A->raw_alloc(size_arg(argv[0])), A)););
    BOTH("raw_alloc_with_stream", 2, 2,
         return Owned<RawAllocation>::create(raw_class, RawAllocation(A->raw_alloc_with_stream(size_arg(argv[0]), raw_stream(argv[1])), A)););
    BOTH("raw_delete", 1, 1, {
        auto& r = Owned<RawAllocation>::get(argv[0]);
        TORCH_CHECK(r.ptr, "Freed RawAllocation");
        A->raw_delete(r.ptr);
        r.ptr = nullptr;
        return Qnil;
    });
    BOTH("init", 1, 1, A->init(NUM2INT(argv[0])); return Qnil;);
    XDEF(allocator_class, "initialized", 0, 0, return flag(allocator(self)->initialized()););
    BOTH("get_memory_fraction", 1, 1, return DBL2NUM(A->getMemoryFraction(index(argv[0]))););
    BOTH("set_memory_fraction", 2, 2, A->setMemoryFraction(NUM2DBL(argv[0]), index(argv[1])); return Qnil;);
    BOTH("empty_cache", 0, 1, A->emptyCache(pool_id(XARG(0, Qnil))); return Qnil;);
    BOTH("enable", 1, 1, A->enable(RTEST(argv[0])); return Qnil;);
    BOTH("is_enabled", 0, 0, return flag(A->isEnabled()););
    BOTH("cache_info", 1, 1, {
        size_t largest = 0;
        A->cacheInfo(index(argv[0]), &largest);
        return ULL2NUM(largest);
    });
    BOTH("get_base_allocation", 1, 1, {
        size_t size = 0;
        void* base = A->getBaseAllocation(pointer(argv[0]), &size);
        return rb_assoc_new(address(base), ULL2NUM(size));
    });
    BOTH("record_stream", 2, 2, {
        auto t = jit::tensor_arg(argv[0]);
        A->recordStream(t.storage().data_ptr(), stream_value(argv[1]));
        return Qnil;
    });
    BOTH("get_device_stats", 1, 1, return stats_value(A->getDeviceStats(index(argv[0]))););
    BOTH("reset_accumulated_stats", 1, 1, A->resetAccumulatedStats(index(argv[0])); return Qnil;);
    BOTH("reset_peak_stats", 1, 1, A->resetPeakStats(index(argv[0])); return Qnil;);
    BOTH("snapshot", 0, 2, return snapshot_value(A->snapshot(pool_id(XARG(0, Qnil)), argc < 2 || RTEST(argv[1]))););
    BOTH("get_checkpoint_state", 2, 2,
         return Owned<std::shared_ptr<cca::AllocatorState>>::create(state_class, A->getCheckpointState(index(argv[0]), pool_id(argv[1]))););
    BOTH("set_checkpoint_pool_state", 2, 2, {
        auto delta = A->setCheckpointPoolState(index(argv[0]), Owned<std::shared_ptr<cca::AllocatorState>>::get(argv[1]));
        VALUE freed = array();
        for (void* p : delta.ptrs_freed) push(freed, address(p));
        VALUE allocd = array();
        for (auto& d : delta.dataptrs_allocd) push(allocd, address(d.get()));
        return rb_assoc_new(freed, allocd);
    });
    BOTH("begin_allocate_to_pool", 2, 3, A->beginAllocateToPool(index(argv[0]), pool_id(argv[1]), stream_filter(XARG(2, Qnil))); return Qnil;);
    BOTH("end_allocate_to_pool", 2, 2, A->endAllocateToPool(index(argv[0]), pool_id(argv[1])); return Qnil;);
    BOTH("release_pool", 2, 2, A->releasePool(index(argv[0]), pool_id(argv[1])); return Qnil;);
    BOTH("create_or_incref_pool", 2, 3, {
        A->createOrIncrefPool(index(argv[0]), pool_id(argv[1]), argc < 3 || NIL_P(argv[2]) ? nullptr : shared_allocator(argv[2]));
        return Qnil;
    });
    BOTH("set_use_on_oom", 3, 3, A->setUseOnOOM(index(argv[0]), pool_id(argv[1]), RTEST(argv[2])); return Qnil;);
    BOTH("set_no_split", 2, 2, A->setNoSplit(index(argv[0]), pool_id(argv[1])); return Qnil;);
    BOTH("mark_capture_begin", 1, 1, A->markCaptureBegin(index(argv[0])); return Qnil;);
    BOTH("mark_capture_end", 1, 1, A->markCaptureEnd(index(argv[0])); return Qnil;);
    BOTH("get_memory_info", 1, 1, {
        auto [free, total] = A->getMemoryInfo(index(argv[0]));
        return rb_assoc_new(ULL2NUM(free), ULL2NUM(total));
    });
    BOTH("get_expandable_segment_sizes", 1, 1, {
        VALUE out = array();
        for (auto& s : A->getExpandableSegmentSizes(index(argv[0])))
            push(out, Owned<cca::StreamSegmentSize>::create(segment_size_class, s));
        return out;
    });
    // allocateWithAddress: the requested address is an Integer hint that is only compared by the allocator.
    BOTH("allocate_with_address", 2, 2,
         return raw_data(A->allocateWithAddress(size_arg(argv[0]), reinterpret_cast<void*>(static_cast<uintptr_t>(NUM2ULL(argv[1])))));
    );
    BOTH("get_context_for_pointer", 1, 1, {
        auto context = A->getContextForPointer(pointer(argv[0]));
        return context ? Owned<std::shared_ptr<c10::GatheredContext>>::create(context_class, std::move(context)) : Qnil;
    });
    BOTH("supports_user_metadata", 0, 0, return flag(A->supportsUserMetadata()););
    BOTH("set_user_metadata", 1, 1, A->setUserMetadata(str(argv[0])); return Qnil;);
    BOTH("get_user_metadata", 0, 0, return rstr(A->getUserMetadata()););
    BOTH("annotate_memory", 2, 2, A->annotateMemory(pointer(argv[0]), str(argv[1])); return Qnil;);
    BOTH("get_pool_use_count", 2, 2, return INT2NUM(A->getPoolUseCount(index(argv[0]), pool_id(argv[1]))););
    // recordHistory: skip_actions are action names; CreateContextFn is a C function pointer, only nil (no stack gathering) is accepted.
    BOTH("record_history", 4, 6, {
        TORCH_CHECK(NIL_P(argv[1]), "context_recorder must be nil (CreateContextFn needs Python stack gathering)");
        A->recordHistory(RTEST(argv[0]), nullptr, size_arg(argv[2]), record_context(argv[3]), argc > 4 && RTEST(argv[4]),
                         argc > 5 ? jit::strings(argv[5]) : std::vector<std::string>{});
        return Qnil;
    });
    BOTH("record_annotation", 1, 1, {
        if (!RB_TYPE_P(argv[0], T_ARRAY)) throw Mismatch{};
        std::vector<std::pair<std::string, std::string>> md;
        for (long i = 0; i < RARRAY_LEN(argv[0]); ++i) {
            VALUE pair = rb_ary_entry(argv[0], i);
            md.emplace_back(str(rb_ary_entry(pair, 0)), str(rb_ary_entry(pair, 1)));
        }
        A->recordAnnotation(md);
        return Qnil;
    });
    BOTH("push_compile_context", 1, 1, {
        std::string md = str(argv[0]);
        A->pushCompileContext(md);
        return Qnil;
    });
    BOTH("pop_compile_context", 0, 0, A->popCompileContext(); return Qnil;);
    BOTH("is_history_enabled", 0, 0, return flag(A->isHistoryEnabled()););
    BOTH("check_pool_live_allocations", 3, 3,
         return flag(A->checkPoolLiveAllocations(index(argv[0]), pool_id(argv[1]), pointer_set(argv[2]))););
    BOTH("attach_out_of_memory_observer", 0, 1, A->attachOutOfMemoryObserver(oom_observer(argc ? argv[0] : rb_block_proc())); return Qnil;);
    BOTH("attach_oom_rejection_observer", 0, 1, A->attachOomRejectionObserver(oom_observer(argc ? argv[0] : rb_block_proc())); return Qnil;);
    BOTH("attach_allocator_trace_tracker", 0, 1, A->attachAllocatorTraceTracker(trace_tracker(argc ? argv[0] : rb_block_proc())); return Qnil;);
    BOTH("enable_peer_access", 2, 2, A->enablePeerAccess(index(argv[0]), index(argv[1])); return Qnil;);
    BOTH("memcpy_async", 7, 7, {
        auto err = A->memcpyAsync(pointer(argv[0]), NUM2INT(argv[1]), pointer(argv[2]), NUM2INT(argv[3]), size_arg(argv[4]),
                                  raw_stream(argv[5]), RTEST(argv[6]));
        return INT2NUM(static_cast<int>(err));
    });
    BOTH("get_ipc_dev_ptr", 1, 1, return Owned<std::shared_ptr<void>>::create(ipc_class, A->getIpcDevPtr(str(argv[0]))););
    BOTH("share_ipc_handle", 1, 1, {
        auto h = A->shareIpcHandle(pointer(argv[0]));
        return rb_assoc_new(LL2NUM(h.offset), rb_str_new(h.handle.data(), h.handle.size()));
    });
    // Module#name must stay intact: the module function is allocator_name.
    XDEF(allocator_class, "name", 0, 0, return rstr(allocator(self)->name()););
    XSDEF(caching, "allocator_name", 0, 0, return rstr(cca::get()->name()););

    // c10::cuda::CUDACachingAllocator::TraceEntry and AnnotationEntry are the classes of
    // c10::CachingDeviceAllocator (c10_devices.cpp).
    VALUE device_allocator = rb_path2class("RbTorchAI::C10::CachingDeviceAllocator");
    for (auto name : {"TraceEntry", "AnnotationEntry"}) rb_define_const(caching, name, rb_const_get(device_allocator, rb_intern(name)));

    // MemPool(allocator = nil, is_user_created = true, use_on_oom = false, no_split = false) or MemPool(MemPool&&).
    // LibTorch 2.15 moved the class from c10::cuda to at::cuda; Ruby knows it by both names.
    pool_class = define_class("Cuda::MemPool");
    rb_gc_register_mark_object(pool_class);
    rb_define_const(cuda, "MemPool", pool_class);
    using PoolP = std::unique_ptr<at::cuda::MemPool>;
    XSDEF(pool_class, "new", 0, 4, {
        if (argc == 1 && rb_typeddata_is_kind_of(argv[0], &Owned<PoolP>::type)) {
            auto& other = held<PoolP>(argv[0]);
            return Owned<PoolP>::create(self, std::make_unique<at::cuda::MemPool>(std::move(*other)));
        }
        return Owned<PoolP>::create(self, std::make_unique<at::cuda::MemPool>(argc && !NIL_P(argv[0]) ? shared_allocator(argv[0]) : nullptr,
                                                                              argc > 1 ? RTEST(argv[1]) : true, argc > 2 && RTEST(argv[2]),
                                                                              argc > 3 && RTEST(argv[3])));
    });
    XDEF(pool_class, "id", 0, 0, return pool_value(held<PoolP>(self)->id()););
    XDEF(pool_class, "use_count", 0, 0, return INT2NUM(held<PoolP>(self)->use_count()););
    XDEF(pool_class, "device", 0, 0, return INT2NUM(held<PoolP>(self)->device()););
    XDEF(pool_class, "assign", 1, 1, *held<PoolP>(self) = std::move(*held<PoolP>(argv[0])); return self;);  // operator=(MemPool&&)
    XDEF(pool_class, "close", 0, 0, return Owned<PoolP>::close(self););
    XSDEF(pool_class, "graph_pool_handle", 0, 1, return pool_value(at::cuda::MemPool::graph_pool_handle(argc ? RTEST(argv[0]) : true)););

    // Expandable segments: reserve classes of streams and process-wide gauges.
    XSDEF(caching, "set_expandable_segment_reserve_class_for_stream", 2, 2,
          cca::setExpandableSegmentReserveClassForStream(raw_stream(argv[0]), str(argv[1])); return Qnil;);
    XSDEF(caching, "get_expandable_segment_reserve_class_for_stream", 1, 1,
          return rstr(cca::getExpandableSegmentReserveClassForStream(raw_stream(argv[0]))););
    XSDEF(caching, "set_default_expandable_segment_reserve_fraction_for_class", 2, 2,
          cca::setDefaultExpandableSegmentReserveFractionForClass(str(argv[0]), NUM2DBL(argv[1])); return Qnil;);
    XSDEF(caching, "get_expandable_segments_reserved_bytes", 0, 0, return ULL2NUM(cca::getExpandableSegmentsReservedBytes()););
    XSDEF(caching, "get_expandable_segments_count", 0, 0, return ULL2NUM(cca::getExpandableSegmentsCount()););
    (void)cuda;
}
#undef BOTH

// CUDAAllocatorConfig: settings parsed from PYTORCH_CUDA_ALLOC_CONF. The deprecated getters stay bound.
const char* handle_type_names[] = {"unspecified", "posix_fd", "fabric_handle"};
cca::ExpandableSegmentReserveDecision reserve_decision(VALUE v) {
    Check_Type(v, T_HASH);
    cca::ExpandableSegmentReserveDecision d;
    VALUE bytes = rb_hash_aref(v, symbol("reserve_bytes"));
    if (!NIL_P(bytes)) d.reserve_bytes = size_arg(bytes);
    d.class_known = RTEST(rb_hash_aref(v, symbol("class_known")));
    return d;
}
void register_allocator_config() {
    using Config = cca::CUDAAllocatorConfig;
    using Spec = cca::ExpandableSegmentReserveSpec;
    // StreamSegmentSize(stream, is_small_pool, total_size).
    segment_size_class = define_class("C10::Cuda::CUDACachingAllocator::StreamSegmentSize");
    rb_gc_register_mark_object(segment_size_class);
    XSDEF(segment_size_class, "new", 3, 3,
          return Owned<cca::StreamSegmentSize>::create(self, cca::StreamSegmentSize(raw_stream(argv[0]), RTEST(argv[1]), size_arg(argv[2]))););
    XDEF(segment_size_class, "stream", 0, 0, return address(Owned<cca::StreamSegmentSize>::get(self).stream););
    XDEF(segment_size_class, "is_small_pool", 0, 0, return flag(Owned<cca::StreamSegmentSize>::get(self).is_small_pool););
    XDEF(segment_size_class, "total_size", 0, 0, return ULL2NUM(Owned<cca::StreamSegmentSize>::get(self).total_size););
    // Allocation context of a live pointer (recorded by record_history).
    context_class = define_class("C10::Cuda::CUDACachingAllocator::PointerContext");
    rb_gc_register_mark_object(context_class);
    XDEF(context_class, "close", 0, 0, return Owned<std::shared_ptr<c10::GatheredContext>>::close(self););
    // ExpandableSegmentReserveSpec(value, is_fraction = true): a fraction of the device memory or GiB.
    VALUE spec = define_class("C10::Cuda::CUDACachingAllocator::ExpandableSegmentReserveSpec");
    XSDEF(spec, "new", 1, 2, return Owned<Spec>::create(self, Spec{argc < 2 || RTEST(argv[1]), NUM2DBL(argv[0])}););
    XDEF(spec, "value", 0, 0, return DBL2NUM(Owned<Spec>::get(self).value););
    XDEF(spec, "is_fraction", 0, 0, return flag(Owned<Spec>::get(self).is_fraction););
    XDEF(spec, "resolve_bytes", 1, 1, return ULL2NUM(Owned<Spec>::get(self).resolveBytes(size_arg(argv[0]))););

    config_class = define_class("C10::Cuda::CUDACachingAllocator::CUDAAllocatorConfig");
    rb_gc_register_mark_object(config_class);
    XSDEF(config_class, "instance", 0, 0, return Owned<Config*>::create(self, &Config::instance()););
    XDEF(config_class, "parse_args", 1, 1, Owned<Config*>::get(self)->parseArgs(str(argv[0])); return Qnil;);
    XSDEF(config_class, "get_keys", 0, 0, {
        VALUE out = array();
        for (auto& key : Config::getKeys()) push(out, rstr(key));
        return out;
    });
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#define RBTORCH_CONFIG(name, convert) XSDEF(config_class, #name, 0, 0, return convert(Config::name());)
    RBTORCH_CONFIG(max_split_size, ULL2NUM);
    RBTORCH_CONFIG(garbage_collection_threshold, DBL2NUM);
    RBTORCH_CONFIG(expandable_segments, flag);
    RBTORCH_CONFIG(release_lock_on_cudamalloc, flag);
    RBTORCH_CONFIG(graph_capture_record_stream_reuse, flag);
    RBTORCH_CONFIG(per_process_memory_fraction, DBL2NUM);
    RBTORCH_CONFIG(throw_on_cudamalloc_oom, flag);
    RBTORCH_CONFIG(pinned_use_cuda_host_register, flag);
    RBTORCH_CONFIG(pinned_num_register_threads, ULL2NUM);
    RBTORCH_CONFIG(pinned_use_background_threads, flag);
    RBTORCH_CONFIG(pinned_reserve_segment_size_mb, ULL2NUM);
    RBTORCH_CONFIG(pinned_max_register_threads, ULL2NUM);
    RBTORCH_CONFIG(pinned_free_catch_all, flag);
    RBTORCH_CONFIG(max_non_split_rounding_size, ULL2NUM);
    RBTORCH_CONFIG(last_allocator_settings, rstr);
#undef RBTORCH_CONFIG
    // roundup_power2_divisions() lists all divisions, roundup_power2_divisions(size) the one of a size.
    XSDEF(config_class, "roundup_power2_divisions", 0, 1, {
        if (argc) return ULL2NUM(Config::roundup_power2_divisions(size_arg(argv[0])));
        VALUE out = array();
        for (auto d : Config::roundup_power2_divisions()) push(out, ULL2NUM(d));
        return out;
    });
#pragma GCC diagnostic pop
    XSDEF(config_class, "expandable_segments_handle_type", 0, 0,
          return symbol(handle_type_names[static_cast<int>(Config::expandable_segments_handle_type())]););
    XSDEF(config_class, "set_expandable_segments_handle_type", 1, 1, {
        int i = 0;
        while (i < 3 && !is_symbol(argv[0], handle_type_names[i])) ++i;
        TORCH_CHECK(i < 3, "Expected :unspecified, :posix_fd or :fabric_handle");
        Config::set_expandable_segments_handle_type(static_cast<cca::Expandable_Segments_Handle_Type>(i));
        return Qnil;
    });
    XSDEF(config_class, "expandable_segments_reserve_decision", 2, 2, {
        auto d = Config::expandable_segments_reserve_decision(str(argv[0]), size_arg(argv[1]));
        VALUE h = rb_hash_new();
        rb_hash_aset(h, symbol("reserve_bytes"), d.reserve_bytes ? ULL2NUM(*d.reserve_bytes) : Qnil);
        rb_hash_aset(h, symbol("class_known"), flag(d.class_known));
        return h;
    });
    XSDEF(config_class, "clamp_reserve_bytes", 2, 2,
          return ULL2NUM(Config::clamp_reserve_bytes(reserve_decision(argv[0]), size_arg(argv[1]))););
    XSDEF(config_class, "set_default_reserve_for_class", 2, 2,
          Config::set_default_reserve_for_class(str(argv[0]), Owned<Spec>::get(argv[1])); return Qnil;);
}

// CUDABlasHandleWithWorkspace and the BLAS workspace functions of CUDAContextLight.h.
struct RetainedProc {
    VALUE proc;
};
void release_retained(void* data) {  // cudaHostFn_t, called from a CUDA thread
    std::unique_ptr<RetainedProc> retained(static_cast<RetainedProc*>(data));
    simple::defer(retained->proc, {}, false);
}
VALUE workspaces(at::cuda::WorkspaceMapWithMutex& w) {
    VALUE out = array();
    std::shared_lock<std::shared_mutex> lock(w.mutex);
    for (auto& [key, data] : w.map)
        push(out, rb_ary_new_from_args(4, address(std::get<0>(key)), address(std::get<1>(key)), address(data.first.get()),
                                       ULL2NUM(data.second)));
    return out;
}
void register_blas(VALUE at_cuda) {
    using Handle = at::cuda::CUDABlasHandleWithWorkspace;
    using HandleP = std::unique_ptr<Handle>;
    blas_class = define_class("Cuda::CUDABlasHandleWithWorkspace");
    rb_gc_register_mark_object(blas_class);
    // new(other) moves; new(handle, stream, workspace, restore_default_workspace) takes over the workspace.
    // handle: another CUDABlasHandleWithWorkspace or nil (getCurrentCUDABlasHandle).
    XSDEF(blas_class, "new", 1, 4, {
        if (argc == 1) return Owned<HandleP>::create(self, std::make_unique<Handle>(std::move(*held<HandleP>(argv[0]))));
        if (argc != 4) throw Mismatch{};
        cublasHandle_t handle = NIL_P(argv[0]) ? at::cuda::getCurrentCUDABlasHandle() : static_cast<cublasHandle_t>(*held<HandleP>(argv[0]));
        c10::DataPtr workspace;
        if (!NIL_P(argv[2])) {
            auto& raw = Owned<RawAllocation>::get(argv[2]);
            TORCH_CHECK(raw.ptr && !raw.owner, "Expected a workspace from allocate_cuda_blas_workspace");
            raw.ptr = nullptr;
            workspace = std::move(raw.data);
        }
        return Owned<HandleP>::create(self, std::make_unique<Handle>(handle, raw_stream(argv[1]), std::move(workspace), RTEST(argv[3])));
    });
    XDEF(blas_class, "to_handle", 0, 0, return address(static_cast<cublasHandle_t>(*held<HandleP>(self))););  // operator cublasHandle_t
    XDEF(blas_class, "close", 0, 0, return Owned<HandleP>::close(self););
    XSDEF(at_cuda, "get_current_cuda_blas_handle_with_workspace", 0, 0,
          return Owned<HandleP>::create(blas_class, std::make_unique<Handle>(at::cuda::getCurrentCUDABlasHandleWithWorkspace())););
    XSDEF(at_cuda, "allocate_cuda_blas_workspace", 1, 1, return raw_data(at::cuda::allocateCUDABlasWorkspace(size_arg(argv[0]))););
    XSDEF(at_cuda, "clear_cublas_workspaces_for_stream", 1, 1,
          at::cuda::clearCublasWorkspacesForStream(raw_stream(argv[0])); return Qnil;);
    XSDEF(at_cuda, "is_cuda_blas_workspace_caching_enabled", 0, 0, return flag(at::cuda::isCUDABlasWorkspaceCachingEnabled()););
    XSDEF(at_cuda, "get_cuda_blas_lt_workspace", 0, 1,
          return address(argc ? at::cuda::getCUDABlasLtWorkspace(size_arg(argv[0])) : at::cuda::getCUDABlasLtWorkspace()););
    XSDEF(at_cuda, "get_cuda_blas_lt_workspace_size", 0, 0, return ULL2NUM(at::cuda::getCUDABlasLtWorkspaceSize()););
    XSDEF(at_cuda, "set_cuda_blas_lt_workspace_size", 1, 1, at::cuda::setCUDABlasLtWorkspaceSize(size_arg(argv[0])); return Qnil;);
    XSDEF(at_cuda, "reset_cuda_blas_lt_workspace_size", 0, 0, at::cuda::resetCUDABlasLtWorkspaceSize(); return Qnil;);
    XSDEF(at_cuda, "set_chosen_workspace_size", 1, 1, at::cuda::setChosenWorkspaceSize(size_arg(argv[0])); return Qnil;);
    XSDEF(at_cuda, "reset_chosen_workspace_size", 0, 0, at::cuda::resetChosenWorkspaceSize(); return Qnil;);
    // Entries [handle, stream, workspace, size], read under the lock of the map.
    XSDEF(at_cuda, "cublas_handle_stream_to_workspace", 0, 0, return workspaces(at::cuda::cublas_handle_stream_to_workspace()););
    XSDEF(at_cuda, "cublaslt_handle_stream_to_workspace", 0, 0, return workspaces(at::cuda::cublaslt_handle_stream_to_workspace()););
}

void register_runtime(VALUE cuda) {
    // CUDAFunctions.h / CUDAMiscFunctions.h / CUDAException.h.
    XSDEF(cuda, "device_count", 0, 0, return INT2NUM(c10::cuda::device_count()););
    XSDEF(cuda, "device_count_ensure_non_zero", 0, 0, return INT2NUM(c10::cuda::device_count_ensure_non_zero()););
    XSDEF(cuda, "set_device", 1, 2, c10::cuda::set_device(index(argv[0]), argc > 1 && RTEST(argv[1])); return Qnil;);
    XSDEF(cuda, "device_synchronize", 0, 0, c10::cuda::device_synchronize(); return Qnil;);
    XSDEF(cuda, "warn_or_error_on_sync", 0, 0, c10::cuda::warn_or_error_on_sync(); return Qnil;);
    XSDEF(cuda, "get_device_count", 0, 0, {
        int n = 0;
        auto err = c10::cuda::GetDeviceCount(&n);
        return rb_assoc_new(INT2NUM(static_cast<int>(err)), INT2NUM(n));
    });
    XSDEF(cuda, "get_device", 0, 0, {
        c10::DeviceIndex d = -1;
        auto err = c10::cuda::GetDevice(&d);
        return rb_assoc_new(INT2NUM(static_cast<int>(err)), INT2NUM(d));
    });
    XSDEF(cuda, "set_device_raw", 1, 2, return INT2NUM(static_cast<int>(c10::cuda::SetDevice(index(argv[0]), argc > 1 && RTEST(argv[1])))););
    XSDEF(cuda, "maybe_set_device", 1, 1, return INT2NUM(static_cast<int>(c10::cuda::MaybeSetDevice(index(argv[0])))););
    XSDEF(cuda, "exchange_device", 1, 1, return INT2NUM(c10::cuda::ExchangeDevice(index(argv[0]))););
    XSDEF(cuda, "maybe_exchange_device", 1, 1, return INT2NUM(c10::cuda::MaybeExchangeDevice(index(argv[0]))););
    XSDEF(cuda, "set_target_device", 0, 0, c10::cuda::SetTargetDevice(); return Qnil;);
    XSDEF(cuda, "has_primary_context", 1, 1, return flag(c10::cuda::hasPrimaryContext(index(argv[0]))););
    XSDEF(cuda, "get_device_index_with_primary_context", 0, 0, {
        auto d = c10::cuda::getDeviceIndexWithPrimaryContext();
        return d ? INT2NUM(*d) : Qnil;
    });
    XSDEF(cuda, "stream_synchronize", 1, 1, c10::cuda::stream_synchronize(raw_stream(argv[0])); return Qnil;);
    XSDEF(cuda, "memcpy_and_sync", 5, 5, {
        c10::cuda::memcpy_and_sync(pointer(argv[0]), pointer(argv[1]), i64(argv[2]), memcpy_kind(argv[3]), raw_stream(argv[4]));
        return Qnil;
    });
    XSDEF(cuda, "get_cuda_check_suffix", 0, 0, return rb_str_new_cstr(c10::cuda::get_cuda_check_suffix()););
    // CUDAErrorLogCapture: marks the CUDA error log; get_error_log_suffix returns the entries added since.
    log_class = define_class("C10::Cuda::CUDAErrorLogCapture");
    rb_gc_register_mark_object(log_class);
    XSDEF(log_class, "new", 0, 0, return Owned<c10::cuda::CUDAErrorLogCapture>::create(self, c10::cuda::CUDAErrorLogCapture()););
    XDEF(log_class, "get_error_log_suffix", 0, 0, return rstr(Owned<c10::cuda::CUDAErrorLogCapture>::get(self).get_error_log_suffix()););
    XSDEF(cuda, "get_cuda_error_help", 1, 1, return rstr(c10::cuda::get_cuda_error_help(static_cast<cudaError_t>(NUM2INT(argv[0])))););
    XSDEF(cuda, "get_cuda_async_error_suffix", 1, 1,
          return rb_str_new_cstr(c10::cuda::get_cuda_async_error_suffix(static_cast<cudaError_t>(NUM2INT(argv[0])))););
    XSDEF(cuda, "c10_cuda_check_implementation", 5, 6, {
        c10::cuda::c10_cuda_check_implementation(NUM2INT(argv[0]), StringValueCStr(argv[1]), StringValueCStr(argv[2]), NUM2UINT(argv[3]),
                                                RTEST(argv[4]),
                                                argc > 5 && !NIL_P(argv[5]) ? &Owned<c10::cuda::CUDAErrorLogCapture>::get(argv[5]) : nullptr);
        return Qnil;
    });
    XSDEF(cuda, "c10_retrieve_device_side_assertion_info", 0, 0, return rstr(c10::cuda::c10_retrieve_device_side_assertion_info()););
    XSDEF(cuda, "current_stream_capture_status_may_init_ctx", 0, 0,
          return symbol(capture_names[static_cast<int>(c10::cuda::currentStreamCaptureStatusMayInitCtx())]););
    XSDEF(cuda, "capture_status_may_init_ctx", 1, 1,
          return symbol(capture_names[static_cast<int>(c10::cuda::captureStatusMayInitCtx(raw_stream(argv[0])))]););
    XSDEF(cuda, "is_stream_capturing_may_init_ctx", 1, 1, return flag(c10::cuda::isStreamCapturingMayInitCtx(raw_stream(argv[0]))););
    XSDEF(cuda, "current_stream_capture_id_may_init_ctx", 0, 0, {
        auto id = c10::cuda::currentStreamCaptureIdMayInitCtx();
        return id ? ULL2NUM(*id) : Qnil;
    });
    XSDEF(cuda, "capture_id_may_init_ctx", 1, 1, {
        auto id = c10::cuda::captureIdMayInitCtx(raw_stream(argv[0]));
        return id ? ULL2NUM(*id) : Qnil;
    });
    // CaptureInfo as a Hash; graph is a CapturedGraph (owned by the capture) or nil.
    graph_class = define_class("C10::Cuda::CapturedGraph");
    rb_gc_register_mark_object(graph_class);
    XDEF(graph_class, "address", 0, 0, return address(Owned<cudaGraph_t>::get(self)););
    XSDEF(cuda, "capture_info_may_init_ctx", 1, 1, {
        auto info = c10::cuda::captureInfoMayInitCtx(raw_stream(argv[0]));
        VALUE h = rb_hash_new();
        rb_hash_aset(h, symbol("status"), symbol(capture_names[static_cast<int>(info.status)]));
        rb_hash_aset(h, symbol("id"), ULL2NUM(info.id));
        rb_hash_aset(h, symbol("graph"), info.graph ? Owned<cudaGraph_t>::create(graph_class, info.graph) : Qnil);
        return h;
    });
    // retainGraphUserObject(graph, data, destroy): the block runs in RbTorchAI.poll_callbacks after the
    // graph released the object.
    XSDEF(cuda, "retain_graph_user_object", 1, 2, {
        VALUE proc = argc > 1 ? argv[1] : rb_block_proc();
        rb_gc_register_mark_object(proc);
        simple::keep_proc(proc);
        c10::cuda::retainGraphUserObject(Owned<cudaGraph_t>::get(argv[0]), std::make_unique<RetainedProc>(RetainedProc{proc}), release_retained);
        return Qnil;
    });
    XSDEF(cuda, "capture_status_to_s", 1, 1, {
        int i = 0;
        while (i < 3 && !is_symbol(argv[0], capture_names[i])) ++i;
        TORCH_CHECK(i < 3, "Unknown CaptureStatus");
        std::ostringstream out;
        out << static_cast<c10::cuda::CaptureStatus>(i);
        return rstr(out.str());
    });
    XDEF(under("C10::Cuda::CUDAStream"), "to_s", 0, 0, {
        std::ostringstream out;
        out << cuda_stream(self);
        return rstr(out.str());
    });
    // getFreeMutex: the CUDA free mutex, held while the block runs.
    mutex_class = define_class("C10::Cuda::FreeMutex");
    rb_gc_register_mark_object(mutex_class);
    XSDEF(cuda, "get_free_mutex", 0, 0, return Owned<std::mutex*>::create(mutex_class, c10::cuda::getFreeMutex()););
    XDEF(mutex_class, "synchronize", 0, 0, {
        std::lock_guard<std::mutex> lock(*Owned<std::mutex*>::get(self));
        return rb_yield(Qnil);
    });
    // WarningState (sync debug mode).
    warning_class = define_class("C10::Cuda::WarningState");
    rb_gc_register_mark_object(warning_class);
    XSDEF(cuda, "warning_state", 0, 0, return Owned<c10::cuda::WarningState*>::create(warning_class, &c10::cuda::warning_state()););
    XDEF(warning_class, "get_sync_debug_mode", 0, 0,
         return symbol(sync_names[static_cast<int>(Owned<c10::cuda::WarningState*>::get(self)->get_sync_debug_mode())]););
    XDEF(warning_class, "set_sync_debug_mode", 1, 1, {
        int i = 0;
        while (i < 3 && !is_symbol(argv[0], sync_names[i])) ++i;
        TORCH_CHECK(i < 3, "Expected :disabled, :warn or :error");
        Owned<c10::cuda::WarningState*>::get(self)->set_sync_debug_mode(static_cast<c10::cuda::SyncDebugMode>(i));
        return Qnil;
    });
    // CUDAStreamCaptureModeGuard(mode): :global, :thread_local or :relaxed.
    VALUE capture = define_class("C10::Cuda::CUDAStreamCaptureModeGuard");
    using CaptureP = std::unique_ptr<c10::cuda::CUDAStreamCaptureModeGuard>;
    XSDEF(capture, "new", 1, 1, {
        const char* modes[] = {"global", "thread_local", "relaxed"};
        int i = 0;
        while (i < 3 && !is_symbol(argv[0], modes[i])) ++i;
        TORCH_CHECK(i < 3, "Expected :global, :thread_local or :relaxed");
        return Owned<CaptureP>::create(self, std::make_unique<c10::cuda::CUDAStreamCaptureModeGuard>(static_cast<cudaStreamCaptureMode>(i)));
    });
    XDEF(capture, "close", 0, 0, return Owned<CaptureP>::close(self););
    // CUDAKernelLaunchRegistry.
    registry_class = define_class("C10::Cuda::CUDAKernelLaunchRegistry");
    rb_gc_register_mark_object(registry_class);
    using Registry = c10::cuda::CUDAKernelLaunchRegistry;
    XSDEF(registry_class, "new", 0, 0, return Owned<std::shared_ptr<Registry>>::create(self, std::make_shared<Registry>()););
    XSDEF(registry_class, "get_singleton_ref", 0, 0,
          return Owned<std::shared_ptr<Registry>>::create(self, std::shared_ptr<Registry>(&Registry::get_singleton_ref(), [](Registry*) {})););
    XDEF(registry_class, "has_failed", 0, 0, return flag(held<std::shared_ptr<Registry>>(self)->has_failed()););
    XDEF(registry_class, "insert", 5, 5, {
        // The registry keeps the char pointers: the strings are interned for the process lifetime.
        auto intern = [](VALUE v) { return rb_str_to_interned_str(rb_str_new_frozen(v)); };
        VALUE file = intern(argv[0]), function = intern(argv[1]), kernel = intern(argv[3]);
        return UINT2NUM(held<std::shared_ptr<Registry>>(self)->insert(RSTRING_PTR(file), RSTRING_PTR(function), NUM2UINT(argv[2]),
                                                                       RSTRING_PTR(kernel), NUM2INT(argv[4])));
    });
    XDEF(registry_class, "snapshot", 0, 0, {
        auto [assertions, launches] = held<std::shared_ptr<Registry>>(self)->snapshot();
        VALUE a = array();
        for (auto& data : assertions) {
            VALUE d = array();
            for (int i = 0; i < data.assertion_count && i < C10_CUDA_DSA_ASSERTION_COUNT; ++i) {
                auto& x = data.assertions[i];
                VALUE h = rb_hash_new();
                rb_hash_aset(h, symbol("assertion_msg"), rb_str_new_cstr(x.assertion_msg));
                rb_hash_aset(h, symbol("filename"), rb_str_new_cstr(x.filename));
                rb_hash_aset(h, symbol("function_name"), rb_str_new_cstr(x.function_name));
                rb_hash_aset(h, symbol("line_number"), INT2NUM(x.line_number));
                rb_hash_aset(h, symbol("caller"), UINT2NUM(x.caller));
                push(d, h);
            }
            push(a, d);
        }
        VALUE l = array();
        for (auto& info : launches) {
            VALUE h = rb_hash_new();
            rb_hash_aset(h, symbol("launch_filename"), info.launch_filename ? rb_str_new_cstr(info.launch_filename) : Qnil);
            rb_hash_aset(h, symbol("launch_function"), info.launch_function ? rb_str_new_cstr(info.launch_function) : Qnil);
            rb_hash_aset(h, symbol("launch_linenum"), UINT2NUM(info.launch_linenum));
            rb_hash_aset(h, symbol("kernel_name"), info.kernel_name ? rb_str_new_cstr(info.kernel_name) : Qnil);
            rb_hash_aset(h, symbol("device"), INT2NUM(info.device));
            rb_hash_aset(h, symbol("stream"), INT2NUM(info.stream));
            rb_hash_aset(h, symbol("generation_number"), ULL2NUM(info.generation_number));
            push(l, h);
        }
        return rb_assoc_new(a, l);
    });
    XDEF(registry_class, "get_uvm_assertions_ptr_for_current_device", 0, 0,
         return address(held<std::shared_ptr<Registry>>(self)->get_uvm_assertions_ptr_for_current_device()););

    // at::cuda (CUDAContextLight.h) additions.
    VALUE at_cuda = under("Cuda");
    register_blas(at_cuda);
    XSDEF(at_cuda, "get_num_gpus", 0, 0, return LL2NUM(at::cuda::getNumGPUs()););
    XSDEF(at_cuda, "get_chosen_workspace_size", 0, 0, return ULL2NUM(at::cuda::getChosenWorkspaceSize()););
    XSDEF(at_cuda, "clear_cublas_workspaces", 0, 0, at::cuda::clearCublasWorkspaces(); return Qnil;);
    XSDEF(at_cuda, "get_cuda_device_allocator", 0, 0,
          return Owned<c10::Allocator*>::create(rb_path2class("RbTorchAI::C10::Allocator"), at::cuda::getCUDADeviceAllocator()););
}
#endif

#ifdef RBTORCH_XPU
// c10::xpu (XPUFunctions.h, XPUStream.h). SYCL objects are returned as addresses (never accepted).
VALUE xpu_property(const std::string& v) { return rstr(v); }
template <class T>
VALUE xpu_property(const T& v) {
    if constexpr (std::is_same_v<T, bool>) return flag(v);
    else if constexpr (std::is_arithmetic_v<T>) return std::is_floating_point_v<T> ? DBL2NUM(v) : LL2NUM(static_cast<long long>(v));
    else if constexpr (std::is_enum_v<T>) return LL2NUM(static_cast<long long>(v));
    else {
        VALUE out = array();
        for (const auto& item : v) push(out, xpu_property(item));
        return out;
    }
}
VALUE xpu_properties(c10::DeviceIndex device) {
    c10::xpu::DeviceProp prop;
    c10::xpu::get_device_properties(&prop, device);
    VALUE h = rb_hash_new();
#define RBTORCH_XPU_PROP(name) rb_hash_aset(h, symbol(#name), xpu_property(prop.name));
#define RBTORCH_XPU_EXT_PROP(name, ...) rb_hash_aset(h, symbol(#name), xpu_property(prop.name));
#define RBTORCH_XPU_HAS(name) rb_hash_aset(h, symbol("has_" #name), xpu_property(prop.has_##name));
    AT_FORALL_XPU_DEVICE_PROPERTIES(RBTORCH_XPU_PROP)
    RBTORCH_XPU_PROP(platform_name)
    AT_FORALL_XPU_EXT_DEVICE_PROPERTIES(RBTORCH_XPU_EXT_PROP)
    AT_FORALL_XPU_DEVICE_ASPECT(RBTORCH_XPU_HAS)
    AT_FORALL_XPU_EXP_CL_ASPECT(RBTORCH_XPU_HAS)
#undef RBTORCH_XPU_HAS
#undef RBTORCH_XPU_PROP
#undef RBTORCH_XPU_EXT_PROP
    return h;
}
void register_xpu() {
    VALUE xpu = under("C10::Xpu");
    XSDEF(xpu, "device_count", 0, 0, return INT2NUM(c10::xpu::device_count()););
    XSDEF(xpu, "device_count_ensure_non_zero", 0, 0, return INT2NUM(c10::xpu::device_count_ensure_non_zero()););
    XSDEF(xpu, "current_device", 0, 0, return INT2NUM(c10::xpu::current_device()););
    XSDEF(xpu, "set_device", 1, 1, c10::xpu::set_device(static_cast<c10::DeviceIndex>(NUM2INT(argv[0]))); return Qnil;);
    XSDEF(xpu, "exchange_device", 1, 1, return INT2NUM(c10::xpu::exchange_device(static_cast<c10::DeviceIndex>(NUM2INT(argv[0])))););
    XSDEF(xpu, "maybe_exchange_device", 1, 1,
          return INT2NUM(c10::xpu::maybe_exchange_device(static_cast<c10::DeviceIndex>(NUM2INT(argv[0])))););
    XSDEF(xpu, "check_device_index", 1, 1, c10::xpu::check_device_index(static_cast<c10::DeviceIndex>(NUM2INT(argv[0]))); return Qnil;);
    XSDEF(xpu, "device_synchronize", 0, 1,
          c10::xpu::device_synchronize(argc ? static_cast<c10::DeviceIndex>(NUM2INT(argv[0])) : -1); return Qnil;);
    XSDEF(xpu, "get_raw_device", 1, 1, return address(&c10::xpu::get_raw_device(static_cast<c10::DeviceIndex>(NUM2INT(argv[0])))););
    XSDEF(xpu, "get_device_context", 0, 0, return address(&c10::xpu::get_device_context()););
    XSDEF(xpu, "get_device_idx_from_pointer", 1, 1, return INT2NUM(c10::xpu::get_device_idx_from_pointer(jit::tensor_arg(argv[0]).data_ptr())););
    XSDEF(xpu, "get_device_properties", 1, 1, return xpu_properties(static_cast<c10::DeviceIndex>(NUM2INT(argv[0]))););
    // getStreamFromExternal(sycl::queue*, device): the queue of an existing XPUStream.
    XSDEF(xpu, "get_stream_from_external", 2, 2, {
        c10::xpu::XPUStream other(stream_value(argv[0]));
        auto s = c10::xpu::getStreamFromExternal(&other.queue(), static_cast<c10::DeviceIndex>(NUM2INT(argv[1])));
        auto d = s.pack3();
        return rb_funcall(rb_path2class("RbTorchAI::C10::Xpu::XPUStream"), rb_intern("unpack3"), 3, LL2NUM(d.stream_id),
                          INT2NUM(d.device_index), wrap_device_type(d.device_type));
    });
    XDEF(under("C10::Xpu::XPUStream"), "to_s", 0, 0, {
        std::ostringstream out;
        out << c10::xpu::XPUStream(stream_value(self));
        return rstr(out.str());
    });
}
#endif
}  // namespace

void register_cuda(VALUE) {
#ifdef RBTORCH_CUDA
    VALUE cuda = under("C10::Cuda");
    register_allocator(cuda);
    register_allocator_config();
    register_runtime(cuda);
#endif
#ifdef RBTORCH_XPU
    register_xpu();
#endif
}
}  // namespace ext
}  // namespace rbtorch
