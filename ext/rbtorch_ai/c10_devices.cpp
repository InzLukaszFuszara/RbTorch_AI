// Stage 2.4: device-generic allocator API of c10 added in LibTorch 2.9-2.15
// (c10/core/AllocatorConfig.h, CachingDeviceAllocator.h, DeviceCapability.h).
#include <c10/core/AllocatorConfig.h>
#include <c10/core/CachingDeviceAllocator.h>
#include <c10/core/DeviceCapability.h>
#include "device_values.hpp"
#include "ext_common.hpp"

namespace rbtorch {
c10::Stream stream_value(VALUE);
namespace functions { VALUE dtype_name(c10::ScalarType); }
namespace ext {
namespace {
namespace ca = c10::CachingAllocator;
namespace cda = c10::CachingDeviceAllocator;
using Config = ca::AcceleratorAllocatorConfig;
using Hook = std::function<void(const std::string&)>;
using Entry = Owned<cda::TraceEntry>;
using Annotation = Owned<cda::AnnotationEntry>;

VALUE hook_class, device_allocator_class;

c10::DeviceIndex index(VALUE v) { return static_cast<c10::DeviceIndex>(c10::checked_convert<int8_t>(i64(v), "device index")); }
c10::approx_time_t ticks(VALUE v) { return static_cast<c10::approx_time_t>(i64(v)); }
VALUE strings(const std::unordered_set<std::string>& values) {
    std::vector<std::string> sorted(values.begin(), values.end());
    std::sort(sorted.begin(), sorted.end());
    return list(sorted, rstr);
}
std::unordered_set<std::string> key_set(VALUE v) {
    if (!RB_TYPE_P(v, T_ARRAY)) throw Mismatch{};
    std::unordered_set<std::string> keys;
    for (long i = 0; i < RARRAY_LEN(v); ++i) keys.insert(str(rb_ary_entry(v, i)));
    return keys;
}
// The hook lives in a static of LibTorch, so its Proc stays reachable until the process ends.
Hook hook(VALUE block) {
    TORCH_CHECK(RTEST(rb_obj_is_proc(block)), "Expected a block");
    rb_gc_register_mark_object(block);
    return [block](const std::string& env) {
        TORCH_CHECK(ruby_thread_has_gvl_p(), "The parser hook requires a Ruby thread");
        call(block, {rstr(env)});
    };
}
// A stream handle is only stored: a Stream, an address or nil.
void* stream_handle(VALUE v) {
    if (NIL_P(v)) return nullptr;
    if (RB_INTEGER_TYPE_P(v)) return reinterpret_cast<void*>(static_cast<uintptr_t>(NUM2ULL(v)));
    return stream_value(v).native_handle();
}
c10::DeviceAllocator* allocator(VALUE v) { return Owned<c10::DeviceAllocator*>::get(v); }

void register_config(VALUE) {
    VALUE module = define_module("C10::CachingAllocator");
    VALUE tokens = define_class("C10::CachingAllocator::ConfigTokenizer");
    using Tokens = Owned<ca::ConfigTokenizer>;
    XSDEF(tokens, "new", 1, 1, return Tokens::create(self, str(argv[0])););
    XDEF(tokens, "[]", 1, 1, return rstr(Tokens::get(self)[size_arg(argv[0])]););
    XDEF(tokens, "size", 0, 0, return SIZET2NUM(Tokens::get(self).size()););
    XDEF(tokens, "check_token", 2, 2, return flag(Tokens::get(self).checkToken(size_arg(argv[0]), str(argv[1]))););
    XDEF(tokens, "to_size_t", 1, 1, return SIZET2NUM(Tokens::get(self).toSizeT(size_arg(argv[0]))););
    XDEF(tokens, "to_double", 1, 1, return DBL2NUM(Tokens::get(self).toDouble(size_arg(argv[0]))););
    XDEF(tokens, "to_bool", 1, 1, return flag(Tokens::get(self).toBool(size_arg(argv[0]))););
    XDEF(tokens, "skip_key", 1, 1, return SIZET2NUM(Tokens::get(self).skipKey(size_arg(argv[0]))););

    VALUE config = define_class("C10::CachingAllocator::AcceleratorAllocatorConfig");
    using Handle = Owned<Config*>;  // the process-wide instance
    XSDEF(config, "instance", 0, 0, return Handle::create(self, &Config::instance()););
    XDEF(config, "parse_args", 1, 1, Handle::get(self)->parseArgs(str(argv[0])); return Qnil;);
    XDEF(config, "close", 0, 0, return Handle::close(self););
#define SIZE(name) XSDEF(config, #name, 0, 0, return SIZET2NUM(Config::name()););
    SIZE(large_segment_size)
    SIZE(max_split_size)
    SIZE(max_non_split_rounding_size)
    SIZE(pinned_max_round_threshold)
    SIZE(pinned_max_cached_size)
#undef SIZE
    XSDEF(config, "roundup_power2_divisions", 0, 1, {
        if (argc) return SIZET2NUM(Config::roundup_power2_divisions(size_arg(argv[0])));
        return list(Config::roundup_power2_divisions(), [](size_t n) { return SIZET2NUM(n); });
    });
    XSDEF(config, "garbage_collection_threshold", 0, 0, return DBL2NUM(Config::garbage_collection_threshold()););
    XSDEF(config, "use_expandable_segments", 0, 0, return flag(Config::use_expandable_segments()););
    XSDEF(config, "pinned_use_background_threads", 0, 0, return flag(Config::pinned_use_background_threads()););
    XSDEF(config, "last_allocator_settings", 0, 0, return rstr(Config::last_allocator_settings()););
    XSDEF(config, "get_keys", 0, 0, return strings(Config::getKeys()););
    // The mutable set is changed through the block: its Array replaces the content.
    XSDEF(config, "get_mutable_keys", 0, 0, {
        auto& keys = Config::getMutableKeys();
        VALUE current = strings(keys);
        if (rb_block_given_p()) {
            auto yield = [&] { return rb_yield(current); };
            keys = key_set(protect(yield));
            return strings(keys);
        }
        return current;
    });
    hook_class = define_class("C10::CachingAllocator::ConfigParserHook");
    rb_gc_register_mark_object(hook_class);
    XDEF(hook_class, "call", 1, 1, Owned<Hook>::get(self)(str(argv[0])); return Qnil;);
    XSDEF(config, "get_config_parser_hook", 0, 0, {
        auto& current = Config::getConfigParserHook();
        return current ? Owned<Hook>::create(hook_class, current) : Qnil;
    });
    XSDEF(config, "register_device_config_parser_hook", 1, 1,
          Config::registerDeviceConfigParserHook(hook(rb_block_proc()), key_set(argv[0])); return Qnil;);
    XSDEF(config, "call_device_config_parser_hook", 1, 1, Config::callDeviceConfigParserHook(str(argv[0])); return Qnil;);
    XSDEF(module, "set_allocator_settings", 1, 1, ca::setAllocatorSettings(str(argv[0])); return Qnil;);
    XSDEF(module, "get_allocator_settings", 0, 0, return rstr(ca::getAllocatorSettings()););
    VALUE registry = define_class("C10::CachingAllocator::DeviceConfigParserHookRegistry");
    XSDEF(registry, "new", 1, 1,
          return Owned<ca::DeviceConfigParserHookRegistry>::create(self, hook(rb_block_proc()), key_set(argv[0])););
}

void register_allocator(VALUE core) {
    VALUE module = define_module("C10::CachingDeviceAllocator");
    // TraceEntry(action, device, addr, size, stream, mempool, time, context = nil, compile_context = "",
    // user_metadata = "").
    VALUE trace = define_class("C10::CachingDeviceAllocator::TraceEntry");
    XSDEF(trace, "new", 7, 10, {
        TORCH_CHECK(argc < 8 || NIL_P(argv[7]), "GatheredContext is not available from Ruby");
        return Entry::create(self, cda::parseTraceEntryAction(str(argv[0])), index(argv[1]), size_arg(argv[2]),
                             size_arg(argv[3]), stream_handle(argv[4]), device_values::pool_id(argv[5]), ticks(argv[6]),
                             nullptr, argc > 8 ? str(argv[8]) : std::string(), argc > 9 ? str(argv[9]) : std::string());
    });
    XDEF(trace, "to_h", 0, 0, return device_values::trace_value(Entry::get(self)););
    XSDEF(module, "parse_trace_entry_action", 1, 1,
          return device_values::key(device_values::action_names[cda::parseTraceEntryAction(str(argv[0]))]););
    VALUE annotation = define_class("C10::CachingDeviceAllocator::AnnotationEntry");
    XSDEF(annotation, "new", 2, 2, return Annotation::create(self, index(argv[0]), ticks(argv[1])););
    XDEF(annotation, "record_user_metadata", 2, 2, Annotation::get(self).recordUserMetadata(str(argv[0]), str(argv[1])); return Qnil;);
    XDEF(annotation, "device", 0, 0, return INT2NUM(Annotation::get(self).device_););
    XDEF(annotation, "metadata", 0, 0, {
        VALUE h = rb_hash_new();
        for (auto& [k, v] : Annotation::get(self).metadata_) rb_hash_aset(h, rstr(k), rstr(v));
        return h;
    });
    XSDEF(core, "hash_mempool_id", 1, 1, return SIZET2NUM(c10::MempoolIdHash{}(device_values::pool_id(argv[0]))););

    // DeviceAllocator: abstract; objects are the allocators registered by a backend and stay with it.
    VALUE klass = device_allocator_class = define_class("C10::DeviceAllocator");
    rb_gc_register_mark_object(klass);
    XSDEF(klass, "new", 0, 0, TORCH_CHECK(false, "c10::DeviceAllocator is abstract; use C10.get_device_allocator"););
    XSDEF(core, "get_device_allocator", 1, 1,
          return Owned<c10::DeviceAllocator*>::create(device_allocator_class, c10::getDeviceAllocator(device_type(argv[0]))););
    XDEF(klass, "close", 0, 0, return Owned<c10::DeviceAllocator*>::close(self););
    XDEF(klass, "initialized", 0, 0, return flag(allocator(self)->initialized()););
    XDEF(klass, "empty_cache", 0, 1, allocator(self)->emptyCache(device_values::pool_id(XARG(0, Qnil))); return Qnil;);
    XDEF(klass, "record_stream", 2, 2, {
        allocator(self)->recordStream(jit::tensor_arg(argv[0]).storage().data_ptr(), stream_value(argv[1]));
        return Qnil;
    });
    XDEF(klass, "get_device_stats", 1, 1, return device_values::stats_value(allocator(self)->getDeviceStats(index(argv[0]))););
    XDEF(klass, "reset_accumulated_stats", 1, 1, allocator(self)->resetAccumulatedStats(index(argv[0])); return Qnil;);
    XDEF(klass, "reset_peak_stats", 1, 1, allocator(self)->resetPeakStats(index(argv[0])); return Qnil;);
    XDEF(klass, "get_memory_info", 1, 1, {
        auto info = allocator(self)->getMemoryInfo(index(argv[0]));
        return rb_assoc_new(SIZET2NUM(info.first), SIZET2NUM(info.second));
    });

    VALUE capability = define_class("C10::DeviceCapability");
    using Capability = Owned<c10::DeviceCapability>;
    XSDEF(capability, "new", 0, 0, return Capability::create(self););
    XDEF(capability, "for_each_supported_scalar_type", 0, 0, {
        Capability::get(self).forEachSupportedScalarType([](c10::ScalarType type) {
            VALUE name = functions::dtype_name(type);
            auto yield = [&] { return rb_yield(name); };
            protect(yield);
        });
        return self;
    });
    XDEF(capability, "capability_bits", 0, 0, return ULL2NUM(Capability::get(self).capability_data.capability_bits););
    XDEF(capability, "set_capability_bits", 1, 1,
         Capability::get(self).capability_data.capability_bits = NUM2ULL(argv[0]); return Qnil;);
}
}  // namespace

void register_devices(VALUE core) {
    register_config(core);
    register_allocator(core);
}
}  // namespace ext
}  // namespace rbtorch
