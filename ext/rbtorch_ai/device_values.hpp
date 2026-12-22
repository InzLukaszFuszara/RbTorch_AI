// Ruby values of the device allocator types (c10/core/Allocator.h, CachingDeviceAllocator.h):
// memory pool IDs as [Integer, Integer] and allocator statistics as Hashes.
#pragma once
#include <c10/core/Allocator.h>
#include <c10/core/CachingDeviceAllocator.h>
#include "api.hpp"
#include "ruby_headers.hpp"

namespace rbtorch {
namespace device_values {

inline VALUE key(const char* name) { return ID2SYM(rb_intern(name)); }

// nil is the default pool {0, 0}.
inline c10::MempoolId_t pool_id(VALUE v) {
    if (NIL_P(v)) return {0, 0};
    if (!RB_TYPE_P(v, T_ARRAY) || RARRAY_LEN(v) != 2) throw Mismatch{};
    uint64_t part[2];
    for (int i = 0; i < 2; ++i) {
        VALUE item = rb_ary_entry(v, i);
        if (!RB_INTEGER_TYPE_P(item)) throw Mismatch{};
        auto convert = [&]() -> VALUE { part[i] = NUM2ULL(item); return Qnil; };
        protect(convert);
    }
    return {part[0], part[1]};
}
inline VALUE pool_value(const c10::MempoolId_t& id) { return rb_assoc_new(ULL2NUM(id.first), ULL2NUM(id.second)); }

inline VALUE stat_value(const c10::CachingAllocator::Stat& s) {
    VALUE h = rb_hash_new();
    rb_hash_aset(h, key("current"), LL2NUM(s.current));
    rb_hash_aset(h, key("peak"), LL2NUM(s.peak));
    rb_hash_aset(h, key("allocated"), LL2NUM(s.allocated));
    rb_hash_aset(h, key("freed"), LL2NUM(s.freed));
    return h;
}
inline VALUE stats_value(const c10::CachingDeviceAllocator::DeviceStats& s) {
    VALUE h = rb_hash_new();
    auto list = [](const c10::CachingAllocator::StatArray& a) {
        VALUE v = rb_ary_new();
        for (auto& stat : a) rb_ary_push(v, stat_value(stat));
        return v;
    };
#define RBTORCH_STATS(name) rb_hash_aset(h, key(#name), list(s.name))
    RBTORCH_STATS(allocation);
    RBTORCH_STATS(segment);
    RBTORCH_STATS(active);
    RBTORCH_STATS(inactive_split);
    RBTORCH_STATS(allocated_bytes);
    RBTORCH_STATS(reserved_bytes);
    RBTORCH_STATS(active_bytes);
    RBTORCH_STATS(inactive_split_bytes);
    RBTORCH_STATS(requested_bytes);
#undef RBTORCH_STATS
    VALUE pools = rb_hash_new();
    for (const auto& [id, stats] : s.reserved_bytes_by_private_pools) rb_hash_aset(pools, pool_value(id), list(stats));
    rb_hash_aset(h, key("reserved_bytes_by_private_pools"), pools);
    rb_hash_aset(h, key("num_alloc_retries"), LL2NUM(s.num_alloc_retries));
    rb_hash_aset(h, key("num_ooms"), LL2NUM(s.num_ooms));
    rb_hash_aset(h, key("oversize_allocations"), stat_value(s.oversize_allocations));
    rb_hash_aset(h, key("oversize_segments"), stat_value(s.oversize_segments));
    rb_hash_aset(h, key("num_sync_all_streams"), LL2NUM(s.num_sync_all_streams));
    rb_hash_aset(h, key("num_device_alloc"), LL2NUM(s.num_device_alloc));
    rb_hash_aset(h, key("num_device_free"), LL2NUM(s.num_device_free));
    rb_hash_aset(h, key("max_split_size"), LL2NUM(s.max_split_size));
    return h;
}

// TraceEntry::Action by the names of parseTraceEntryAction.
inline constexpr const char* action_names[] = {"alloc", "free_requested", "free_completed", "segment_alloc",
                                               "segment_free", "segment_map", "segment_unmap", "snapshot", "oom",
                                               "annotate"};
inline VALUE trace_value(const c10::CachingDeviceAllocator::TraceEntry& e) {
    VALUE h = rb_hash_new();
    rb_hash_aset(h, key("action"), key(action_names[e.action_]));
    rb_hash_aset(h, key("device"), INT2NUM(e.device_));
    rb_hash_aset(h, key("addr"), ULL2NUM(e.addr_));
    rb_hash_aset(h, key("size"), ULL2NUM(e.size_));
    rb_hash_aset(h, key("stream"), ULL2NUM(reinterpret_cast<uintptr_t>(e.stream_)));
    rb_hash_aset(h, key("mempool"), pool_value(e.mempool_));
    rb_hash_aset(h, key("time"), LL2NUM(static_cast<long long>(e.time_.approx_t_)));
    rb_hash_aset(h, key("compile_context"), ruby_string(e.compile_context_));
    rb_hash_aset(h, key("user_metadata"), ruby_string(e.user_metadata_));
    rb_hash_aset(h, key("internal_metadata"), ruby_string(e.internal_metadata_));
    return h;
}

}  // namespace device_values
}  // namespace rbtorch
