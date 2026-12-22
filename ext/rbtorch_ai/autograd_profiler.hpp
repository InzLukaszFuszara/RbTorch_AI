// Stage 1.5: torch::autograd::profiler (Kineto and legacy profilers).
#include <fstream>
#include <torch/csrc/autograd/profiler_kineto.h>
#include <torch/csrc/autograd/profiler_legacy.h>
#include <torch/csrc/profiler/collection.h>
#include <torch/csrc/profiler/kineto_shim.h>

namespace rbtorch {
namespace simple {
namespace prof = torch::autograd::profiler;
namespace pimpl = torch::profiler::impl;
VALUE profiler_module, config_class, kineto_event_class, profiler_result_class, result_class, legacy_event_class,
    range_list_class, disable_options_class;

// ProfilerConfig(state, report_input_shapes, profile_memory, with_stack, with_flops, with_modules,
// experimental_config, trace_id): experimental_config as a Hash of ExperimentalConfig fields.
const char* state_names[] = {"disabled", "cpu", "cuda", "nvtx", "itt", "privateuse1", "kineto",
                             "kineto_gpu_fallback", "kineto_privateuse1_fallback", "kineto_ondemand"};
pimpl::ProfilerState profiler_state(VALUE value) {
    if (!SYMBOL_P(value)) throw Mismatch{};
    std::string text = rb_id2name(rb_sym2id(value));
    for (int i = 0; i < 10; ++i)
        if (text == state_names[i]) return static_cast<pimpl::ProfilerState>(i);
    throw Mismatch{};
}
VALUE hash_get(VALUE hash, const char* key) { return rb_hash_lookup(hash, ID2SYM(rb_intern(key))); }
bool hash_bool(VALUE hash, const char* key) {
    VALUE value = hash_get(hash, key);
    return NIL_P(value) ? false : In<bool>(value).get();
}
pimpl::ExperimentalConfig experimental(VALUE hash) {
    if (NIL_P(hash)) return pimpl::ExperimentalConfig();
    Check_Type(hash, T_HASH);
    auto list = [&](const char* key) {
        VALUE value = hash_get(hash, key);
        return NIL_P(value) ? std::vector<std::string>{} : strings(value);
    };
    // LibTorch 2.15.0 dropped profiler_metrics and profiler_measure_per_kernel; unknown keys are rejected.
    static const char* keys[] = {"verbose", "performance_events", "enable_cuda_sync_events", "adjust_profiler_step",
                                 "disable_external_correlation", "profile_all_threads", "capture_overload_names",
                                 "record_python_gc_info", "expose_kineto_event_metadata", "custom_profiler_config",
                                 "adjust_timestamps", "trace_only"};
    VALUE known = rb_ary_new();
    for (auto key : keys) rb_ary_push(known, ID2SYM(rb_intern(key)));
    VALUE unknown = rb_funcall(rb_funcall(hash, rb_intern("keys"), 0), rb_intern("-"), 1, known);
    if (RARRAY_LEN(unknown)) {
        VALUE text = rb_inspect(unknown);
        TORCH_CHECK(false, "Unknown ExperimentalConfig keys: ", StringValueCStr(text));
    }
    VALUE custom = hash_get(hash, "custom_profiler_config");
    return pimpl::ExperimentalConfig(hash_bool(hash, "verbose"), list("performance_events"),
                                     hash_bool(hash, "enable_cuda_sync_events"), hash_bool(hash, "adjust_profiler_step"),
                                     hash_bool(hash, "disable_external_correlation"), hash_bool(hash, "profile_all_threads"),
                                     hash_bool(hash, "capture_overload_names"), hash_bool(hash, "record_python_gc_info"),
                                     hash_bool(hash, "expose_kineto_event_metadata"),
                                     NIL_P(custom) ? std::string() : std::string(StringValueCStr(custom)),
                                     hash_bool(hash, "adjust_timestamps"), hash_bool(hash, "trace_only"));
}
VALUE config_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 1, 8);
    return run([&] {
        auto config = std::make_shared<pimpl::ProfilerConfig>(
            profiler_state(argv[0]), arg_bool(argc, argv, 1, false), arg_bool(argc, argv, 2, false),
            arg_bool(argc, argv, 3, false), arg_bool(argc, argv, 4, false), arg_bool(argc, argv, 5, false),
            experimental(argc > 6 ? argv[6] : Qnil), argc > 7 ? string_arg(argv[7]) : std::string());
        return wrap_shared_as(klass, config);
    });
}
VALUE config_read(VALUE self) {
    ID id = rb_frame_this_func();
    return run([&]() -> VALUE {
        auto& config = object<pimpl::ProfilerConfig>(self);
        if (id == rb_intern("state")) return symbol(state_names[static_cast<int>(config.state)]);
        if (id == rb_intern("report_input_shapes")) return flag(config.report_input_shapes);
        if (id == rb_intern("profile_memory")) return flag(config.profile_memory);
        if (id == rb_intern("with_stack")) return flag(config.with_stack);
        if (id == rb_intern("with_flops")) return flag(config.with_flops);
        if (id == rb_intern("with_modules")) return flag(config.with_modules);
        if (id == rb_intern("trace_id")) return ruby_string(config.trace_id);
        if (id == rb_intern("disabled")) return flag(config.disabled());
        return flag(config.global());
    });
}
pimpl::ProfilerConfig& config_of(VALUE value) { return object<pimpl::ProfilerConfig>(value); }
const char* activity_names[] = {"cpu", "xpu", "cuda", "hpu", "mtia", "privateuse1"};
std::set<pimpl::ActivityType> activities(VALUE value) {
    if (!RB_TYPE_P(value, T_ARRAY)) throw Mismatch{};
    std::set<pimpl::ActivityType> result;
    for (long i = 0; i < RARRAY_LEN(value); ++i) {
        VALUE item = rb_ary_entry(value, i);
        if (!SYMBOL_P(item)) throw Mismatch{};
        std::string text = rb_id2name(rb_sym2id(item));
        bool found = false;
        for (int k = 0; k < 6; ++k)
            if (text == activity_names[k]) {
                result.insert(static_cast<pimpl::ActivityType>(k));
                found = true;
            }
        if (!found) throw Mismatch{};
    }
    return result;
}
std::unordered_set<at::RecordScope> record_scopes(int argc, VALUE* argv, int index) {
    std::unordered_set<at::RecordScope> result;
    if (argc > index)
        for (auto scope : Scopes(argv[index]).get()) result.insert(scope);
    return result;
}

// prepare_profiler(config, activities, filter = {}, extensions = {}): filter maps an activity to the
// names of its Kineto activity types, extensions names to values.
template <class F>
void each_pair(VALUE hash, F f) {
    if (!RB_TYPE_P(hash, T_HASH)) throw Mismatch{};
    VALUE pairs = rb_funcall(hash, rb_intern("to_a"), 0);
    for (long i = 0; i < RARRAY_LEN(pairs); ++i)
        f(rb_ary_entry(rb_ary_entry(pairs, i), 0), rb_ary_entry(rb_ary_entry(pairs, i), 1));
}
prof::ActivityFilter activity_filter(VALUE hash) {
    prof::ActivityFilter result;
    each_pair(hash, [&](VALUE key, VALUE names) {
        auto list = strings(names);
        result[*activities(rb_ary_new_from_args(1, key)).begin()] = {list.begin(), list.end()};
    });
    return result;
}
prof::ProfilerExtensionMap extension_map(VALUE hash) {
    prof::ProfilerExtensionMap result;
    each_pair(hash, [&](VALUE key, VALUE value) { result[string_arg(key)] = string_arg(value); });
    return result;
}

// Kineto profiler.
VALUE wrap_result(const std::shared_ptr<pimpl::Result>& value) { return wrap_shared_as(result_class, value); }
VALUE result_read(VALUE self) {
    ID id = rb_frame_this_func();
    return run([&]() -> VALUE {
        auto& result = object<pimpl::Result>(self);
        if (id == rb_intern("name")) return ruby_string(result.name());
        if (id == rb_intern("overload_name")) return ruby_string(result.overload_name());
        if (id == rb_intern("correlation_id")) return ULL2NUM(result.correlationID());
        if (id == rb_intern("end_time_ns")) return LL2NUM(result.endTimeNS());
        if (id == rb_intern("start_time_ns")) return LL2NUM(result.start_time_ns_);
        if (id == rb_intern("end_tid")) return ULL2NUM(result.endTID());
        if (id == rb_intern("start_tid")) return ULL2NUM(result.start_tid_);
        return Out{self, 0, nullptr}(result.deviceType());
    });
}
prof::KinetoEvent& event_of(VALUE value) { return object<prof::KinetoEvent>(value); }
VALUE kineto_event_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 1, 2);
    return run([&] {
        auto& ref = Owned<Ref<pimpl::Result>>::get(argv[0]);
        TORCH_CHECK(ref.owned, "Borrowed profiler result");
        std::shared_ptr<const pimpl::Result> result = ref.owned;
        return wrap_shared_as(klass, std::make_shared<prof::KinetoEvent>(result, arg_bool(argc, argv, 1, false)));
    });
}
VALUE kineto_event_read(VALUE self) {
    ID id = rb_frame_this_func();
    return run([&]() -> VALUE {
        const auto& e = event_of(self);
        Out out{self, 0, nullptr};
#define EVENT(name, call) if (id == rb_intern(name)) return out(e.call());
        EVENT("start_thread_id", startThreadId) EVENT("end_thread_id", endThreadId) EVENT("activity_type", activityType)
        EVENT("fwd_thread_id", fwdThreadId) EVENT("has_shapes", hasShapes) EVENT("has_types", hasTypes)
        EVENT("has_concrete_inputs", hasConcreteInputs) EVENT("has_kwinputs", hasKwinputs) EVENT("flops", flops)
        EVENT("sequence_nr", sequenceNr) EVENT("has_stack", hasStack) EVENT("scope", scope)
        EVENT("has_module_hierarchy", hasModuleHierarchy) EVENT("debug_handle", debugHandle) EVENT("name", name)
        EVENT("overload_name", overload_name) EVENT("device_type", deviceType) EVENT("device_index", deviceIndex)
        EVENT("n_bytes", nBytes) EVENT("start_ns", startNs) EVENT("end_ns", endNs) EVENT("duration_ns", durationNs)
        EVENT("is_async", isAsync) EVENT("correlation_id", correlationId) EVENT("linked_correlation_id", linkedCorrelationId)
        EVENT("device_resource_id", deviceResourceId) EVENT("backend", backend) EVENT("is_python_function", isPythonFunction)
        EVENT("cuda_elapsed_us", cudaElapsedUs) EVENT("privateuse1_elapsed_us", privateuse1ElapsedUs)
        EVENT("flow_id", flowId) EVENT("flow_type", flowType) EVENT("flow_start", flowStart) EVENT("external_id", externalId)
        EVENT("is_hidden_event", isHiddenEvent) EVENT("metadata_json", metadataJson) EVENT("typed_metadata", typedMetadata)
        EVENT("python_id", pythonId) EVENT("python_parent_id", pythonParentId) EVENT("python_module_id", pythonModuleId)
        EVENT("dtypes", dtypes) EVENT("stack", stack) EVENT("module_hierarchy", moduleHierarchy)
#undef EVENT
        if (id == rb_intern("shapes")) {
            VALUE result = rb_ary_new();
            for (const auto& shape : e.shapes()) rb_ary_push(result, out(shape));
            return result;
        }
        // A tensor gives its sizes, a tensor list the sizes of every tensor.
        auto structured = [&](c10::ArrayRef<pimpl::shape> shapes) {
            VALUE result = rb_ary_new();
            for (const auto& shape : shapes) {
                if (auto one = std::get_if<std::vector<int64_t>>(&shape)) {
                    rb_ary_push(result, out(*one));
                    continue;
                }
                VALUE list = rb_ary_new();
                for (const auto& item : std::get<std::vector<std::vector<int64_t>>>(shape)) rb_ary_push(list, out(item));
                rb_ary_push(result, list);
            }
            return result;
        };
        if (id == rb_intern("structured_input_shapes")) return structured(e.structuredInputShapes());
        if (id == rb_intern("structured_input_strides")) return structured(e.structuredInputStrides());
        if (id == rb_intern("concrete_inputs")) {
            VALUE result = rb_ary_new();
            for (const auto& value : e.concreteInputs()) rb_ary_push(result, unpack(value));
            return result;
        }
        if (id == rb_intern("kwinputs")) return out(e.kwinputs());
        if (id == rb_intern("get_perf_event_counters")) {
            torch::profiler::perf_counters_t counters;
            e.getPerfEventCounters(counters);
            return out(counters);
        }
        VALUE result = rb_hash_new();
        for (const auto& [key, value] : e.extraMeta()) rb_hash_aset(result, ruby_string(key), ruby_string(value));
        return result;
    });
}
struct ResultHolder {
    std::unique_ptr<prof::ProfilerResult> value;
    bool trace;
};
prof::ProfilerResult& profiler_result(VALUE value) {
    auto& holder = Owned<ResultHolder>::get(value);
    TORCH_CHECK(holder.value, "Closed profiler result");
    return *holder.value;
}
VALUE wrap_profiler_result(std::unique_ptr<prof::ProfilerResult> value, bool trace) {
    if (!value) return Qnil;
    return Owned<ResultHolder>::create(profiler_result_class, ResultHolder{std::move(value), trace});
}
VALUE profiler_result_new(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 0, 4);
    return run([&] {
        if (argc == 0) return wrap_profiler_result(std::make_unique<prof::ProfilerResult>(), false);
        rb_check_arity(argc, 4, 4);
        TORCH_CHECK(NIL_P(argv[2]), "The Kineto activity trace can only come from Profiler.disable_profiler");
        std::vector<prof::KinetoEvent> events;
        if (!RB_TYPE_P(argv[1], T_ARRAY) || !RB_TYPE_P(argv[3], T_ARRAY)) throw Mismatch{};
        for (long i = 0; i < RARRAY_LEN(argv[1]); ++i) events.push_back(event_of(rb_ary_entry(argv[1], i)));
        std::vector<prof::experimental_event_t> tree;
        for (long i = 0; i < RARRAY_LEN(argv[3]); ++i) {
            auto& ref = Owned<Ref<pimpl::Result>>::get(rb_ary_entry(argv[3], i));
            TORCH_CHECK(ref.owned, "Borrowed profiler result");
            tree.push_back(ref.owned);
        }
        std::unique_ptr<pimpl::kineto::ActivityTraceWrapper> trace;
        return wrap_profiler_result(std::make_unique<prof::ProfilerResult>(In<uint64_t>(argv[0]).get(), std::move(events),
                                                                           std::move(trace), std::move(tree)),
                                    false);
    });
}
VALUE profiler_result_call(int argc, VALUE* argv, VALUE self) {
    ID id = rb_frame_this_func();
    return run([&]() -> VALUE {
        auto& result = profiler_result(self);
        if (id == rb_intern("save")) {
            rb_check_arity(argc, 1, 1);
            TORCH_CHECK(Owned<ResultHolder>::get(self).trace, "This ProfilerResult has no Kineto trace to save");
            result.save(string_arg(argv[0]));
            return Qnil;
        }
        rb_check_arity(argc, 0, 0);
        if (id == rb_intern("trace_start_ns")) return ULL2NUM(result.trace_start_ns());
        VALUE list = rb_ary_new();
        if (id == rb_intern("events"))
            for (const auto& e : result.events()) rb_ary_push(list, wrap_shared_as(kineto_event_class, std::make_shared<prof::KinetoEvent>(e)));
        else
            for (const auto& e : result.event_tree()) rb_ary_push(list, wrap_result(e));
        return list;
    });
}
VALUE profiler_fn(int argc, VALUE* argv, VALUE) {
    ID id = rb_frame_this_func();
    if (id == rb_intern("enable_profiler_with_event_post_process")) {
        rb_check_arity(argc, 2, 3);
        VALUE proc = rb_block_proc();
        return run([&] {
            auto held = std::make_shared<gvl::Held>(proc);
            prof::post_process_t cb = [held](int64_t handle, std::vector<std::string>& stack, std::vector<std::string>& modules) {
                gvl::callback([&] {
                    VALUE s = strings_value(stack), m = strings_value(modules);
                    call_proc(held->get(), {LL2NUM(handle), s, m});
                    stack = strings(s);
                    modules = strings(m);
                });
            };
            prof::enableProfilerWithEventPostProcess(config_of(argv[0]), activities(argv[1]), std::move(cb),
                                                      record_scopes(argc, argv, 2));
            return Qnil;
        });
    }
    return engine_run([&]() -> VALUE {
        if (id == rb_intern("enable_profiler")) {
            rb_check_arity(argc, 2, 3);
            prof::enableProfiler(config_of(argv[0]), activities(argv[1]), record_scopes(argc, argv, 2));
            return Qnil;
        }
        if (id == rb_intern("disable_profiler")) {
            rb_check_arity(argc, 0, 0);
            return wrap_profiler_result(gvl::engine([&] { return prof::disableProfiler(); }), true);
        }
        if (id == rb_intern("prepare_profiler")) {
            rb_check_arity(argc, 2, 4);
            auto filter = argc > 2 ? activity_filter(argv[2]) : prof::ActivityFilter();
            if (argc > 3) prof::prepareProfiler(config_of(argv[0]), activities(argv[1]), filter, extension_map(argv[3]));
            else prof::prepareProfiler(config_of(argv[0]), activities(argv[1]), filter);
            return Qnil;
        }
        if (id == rb_intern("toggle_collection_dynamic")) {
            rb_check_arity(argc, 2, 2);
            prof::toggleCollectionDynamic(In<bool>(argv[0]).get(), activities(argv[1]));
            return Qnil;
        }
        if (id == rb_intern("export_memory_profile")) {
            rb_check_arity(argc, 1, 1);
            prof::exportMemoryProfile(string_arg(argv[0]));
            return Qnil;
        }
        if (id == rb_intern("report_backend_event_to_active_kineto_profiler")) {
            rb_check_arity(argc, 6, 6);
            prof::reportBackendEventToActiveKinetoProfiler(In<int64_t>(argv[0]).get(), In<int64_t>(argv[1]).get(),
                                                           In<int64_t>(argv[2]).get(), Enum<at::RecordScope>(argv[3]).get(),
                                                           string_arg(argv[4]), string_arg(argv[5]));
            return Qnil;
        }
        if (id == rb_intern("enable_profiler_legacy")) {
            rb_check_arity(argc, 1, 1);
            prof::enableProfilerLegacy(config_of(argv[0]));
            return Qnil;
        }
        rb_check_arity(argc, 0, 0);
        if (id == rb_intern("start_memory_profile")) prof::startMemoryProfile();
        else if (id == rb_intern("stop_memory_profile")) prof::stopMemoryProfile();
        else if (id == rb_intern("is_profiler_enabled_in_main_thread")) return flag(prof::isProfilerEnabledInMainThread());
        else if (id == rb_intern("enable_profiler_in_child_thread")) prof::enableProfilerInChildThread();
        else prof::disableProfilerInChildThread();
        return Qnil;
    });
}

// Legacy profiler.
const char* kind_names[] = {"mark", "push_range", "pop_range", "memory_alloc"};
prof::EventKind event_kind(VALUE value) {
    if (!SYMBOL_P(value)) throw Mismatch{};
    std::string text = rb_id2name(rb_sym2id(value));
    for (int i = 0; i < 4; ++i)
        if (text == kind_names[i]) return static_cast<prof::EventKind>(i);
    throw Mismatch{};
}
prof::LegacyEvent& legacy_of(VALUE value) { return object<prof::LegacyEvent>(value); }
VALUE wrap_legacy(prof::LegacyEvent value) { return wrap_shared_as(legacy_event_class, std::make_shared<prof::LegacyEvent>(std::move(value))); }
// Arguments of the two LegacyEvent constructors; 10 or more arguments select the second one.
template <class F>
auto with_event_args(int argc, VALUE* argv, F make) {
    if (argc < 4) rb_raise(rb_eArgError, "LegacyEvent needs at least 4 arguments");
    auto kind = event_kind(argv[0]);
    at::StringView name(string_arg(argv[1]));
    auto thread = In<uint16_t>(argv[2]).get();
    if (argc >= 10) {
        rb_check_arity(argc, 10, 13);
        auto shapes = Nested<int64_t>(argv[4]).value;
        return make(kind, name, thread, In<uint64_t>(argv[3]).get(), std::move(shapes), In<int64_t>(argv[5]).get(),
                    In<bool>(argv[6]).get(), In<int64_t>(argv[7]).get(), In<int64_t>(argv[8]).get(), In<bool>(argv[9]).get(),
                    argc > 10 ? In<int64_t>(argv[10]).get() : int64_t(0),
                    argc > 11 ? In<c10::DeviceIndex>(argv[11]).get() : c10::DeviceIndex(-1),
                    argc > 12 ? In<double>(argv[12]).get() : -1.0);
    }
    rb_check_arity(argc, 4, 8);
    std::vector<std::vector<int64_t>> shapes;
    if (argc > 5) shapes = Nested<int64_t>(argv[5]).value;
    return make(kind, name, thread, In<bool>(argv[3]).get(), argc > 4 ? In<uint64_t>(argv[4]).get() : uint64_t(0),
                std::move(shapes), argc > 6 ? In<int64_t>(argv[6]).get() : int64_t(-1), arg_bool(argc, argv, 7, false));
}
VALUE legacy_new(int argc, VALUE* argv, VALUE klass) {
    return run([&] {
        return with_event_args(argc, argv, [&](auto&&... args) {
            return wrap_shared_as(klass, std::make_shared<prof::LegacyEvent>(std::forward<decltype(args)>(args)...));
        });
    });
}
VALUE legacy_from_ivalue(VALUE, VALUE value) {
    return run([&] { return wrap_legacy(prof::LegacyEvent::fromIValue(argument(value, c10::AnyType::get()))); });
}
VALUE legacy_call(int argc, VALUE* argv, VALUE self) {
    ID id = rb_frame_this_func();
    return run([&]() -> VALUE {
        auto& e = legacy_of(self);
        Out out{self, 0, nullptr};
        if (argc == 1) {
            VALUE v = argv[0];
            if (id == rb_intern("cpu_elapsed_us")) return DBL2NUM(e.cpuElapsedUs(legacy_of(v)));
            if (id == rb_intern("cuda_elapsed_us")) return DBL2NUM(e.cudaElapsedUs(legacy_of(v)));
            if (id == rb_intern("set_cpu_us")) e.setCpuUs(In<int64_t>(v).get());
            else if (id == rb_intern("set_node_id")) e.setNodeId(In<int64_t>(v).get());
            else if (id == rb_intern("set_name")) e.setName(at::StringView(string_arg(v)));
            else if (id == rb_intern("set_cuda_us")) e.setCudaUs(In<int64_t>(v).get());
            else if (id == rb_intern("set_sequence_nr")) e.setSequenceNr(In<int64_t>(v).get());
            else if (id == rb_intern("set_correlation_id")) e.setCorrelationId(In<uint64_t>(v).get());
            else if (id == rb_intern("set_stack")) e.setStack(strings(v));
            else if (id == rb_intern("set_fwd_thread_id")) e.setFwdThreadId(In<uint64_t>(v).get());
            else if (id == rb_intern("set_scope")) e.setScope(In<uint8_t>(v).get());
            else if (id == rb_intern("set_flops")) e.setFlops(In<uint64_t>(v).get());
            else if (id == rb_intern("record")) e.record(In<bool>(v).get());
            else if (id == rb_intern("set_extra_args")) {
                Check_Type(v, T_HASH);
                std::unordered_map<std::string, c10::IValue> args;
                VALUE keys = rb_funcall(v, rb_intern("keys"), 0);
                for (long i = 0; i < RARRAY_LEN(keys); ++i) {
                    VALUE key = rb_ary_entry(keys, i);
                    args[string_arg(rb_obj_as_string(key))] = argument(rb_hash_aref(v, key), c10::AnyType::get());
                }
                e.setExtraArgs(std::move(args));
            } else throw Mismatch{};
            return Qnil;
        }
        if (argc == 2) {
            TORCH_CHECK(id == rb_intern("update_memory_stats"), "Invalid arguments");
            e.updateMemoryStats(In<int64_t>(argv[0]).get(), In<at::Device>(argv[1]).get());
            return Qnil;
        }
        rb_check_arity(argc, 0, 0);
        if (id == rb_intern("kind")) return symbol(kind_names[static_cast<int>(e.kind())]);
        if (id == rb_intern("name")) return ruby_string(e.name());
        if (id == rb_intern("thread_id")) return ULL2NUM(e.threadId());
        if (id == rb_intern("shapes")) {
            VALUE result = rb_ary_new();
            for (const auto& shape : e.shapes()) rb_ary_push(result, out(shape));
            return result;
        }
        if (id == rb_intern("cpu_us")) return DBL2NUM(e.cpuUs());
        if (id == rb_intern("has_cuda")) return flag(e.hasCuda());
        if (id == rb_intern("device")) return INT2NUM(e.device());
        if (id == rb_intern("cpu_memory_usage")) return LL2NUM(e.cpuMemoryUsage());
        if (id == rb_intern("cuda_memory_usage")) return LL2NUM(e.cudaMemoryUsage());
        if (id == rb_intern("handle")) return ULL2NUM(e.handle());
        if (id == rb_intern("node_id")) return LL2NUM(e.nodeId());
        if (id == rb_intern("is_remote")) return flag(e.isRemote());
        if (id == rb_intern("sequence_nr")) return LL2NUM(e.sequenceNr());
        if (id == rb_intern("correlation_id")) return ULL2NUM(e.correlationId());
        if (id == rb_intern("stack")) return strings_value(e.stack());
        if (id == rb_intern("fwd_thread_id")) return ULL2NUM(e.fwdThreadId());
        if (id == rb_intern("scope")) return UINT2NUM(e.scope());
        if (id == rb_intern("extra_args")) return out(e.extraArgs());
        if (id == rb_intern("flops")) return ULL2NUM(e.flops());
        if (id == rb_intern("is_async")) return flag(e.isAsync());
        if (id == rb_intern("to_ivalue")) return unpack(e.toIValue());
        return ruby_string(e.kindStr());
    });
}
VALUE legacy_lists(const prof::thread_event_lists& lists) {
    VALUE result = rb_ary_new();
    for (const auto& list : lists) {
        VALUE inner = rb_ary_new();
        for (const auto& e : list) rb_ary_push(inner, wrap_legacy(e));
        rb_ary_push(result, inner);
    }
    return result;
}
std::vector<prof::LegacyEvent> legacy_list(VALUE value) {
    if (!RB_TYPE_P(value, T_ARRAY)) throw Mismatch{};
    std::vector<prof::LegacyEvent> result;
    for (long i = 0; i < RARRAY_LEN(value); ++i) result.push_back(legacy_of(rb_ary_entry(value, i)));
    return result;
}
std::optional<prof::ProfilerDisableOptions> disable_options(VALUE value) {
    if (NIL_P(value)) return std::nullopt;
    return object<prof::ProfilerDisableOptions>(value);
}
VALUE legacy_fn(int argc, VALUE* argv, VALUE) {
    ID id = rb_frame_this_func();
    return run([&]() -> VALUE {
        if (id == rb_intern("disable_profiler_legacy")) {
            rb_check_arity(argc, 0, 1);
            return legacy_lists(prof::disableProfilerLegacy(disable_options(argc ? argv[0] : Qnil)));
        }
        if (id == rb_intern("add_event_list")) {
            rb_check_arity(argc, 1, 1);
            prof::addEventList(legacy_list(argv[0]));
            return Qnil;
        }
        // write_profiler_events_to_stream(io, events): io responds to #write; nil returns the text.
        rb_check_arity(argc, 2, 2);
        auto events = legacy_list(argv[1]);
        std::vector<prof::LegacyEvent*> pointers;
        for (auto& e : events) pointers.push_back(&e);
        std::ostringstream stream;
        prof::writeProfilerEventsToStream(stream, pointers);
        VALUE text = ruby_string(stream.str());
        if (NIL_P(argv[0])) return text;
        call_ruby(argv[0], "write", {text});
        return Qnil;
    });
}
VALUE range_new(VALUE klass) { return run([&] { return wrap_shared_as(klass, std::make_shared<prof::RangeEventList>()); }); }
VALUE range_record(int argc, VALUE* argv, VALUE self) {
    return run([&] {
        auto& list = object<prof::RangeEventList>(self);
        with_event_args(argc, argv, [&](auto&&... args) {
            list.record(std::forward<decltype(args)>(args)...);
            return 0;
        });
        return Qnil;
    });
}
VALUE range_consolidate(VALUE self) {
    return run([&] {
        VALUE result = rb_ary_new();
        for (auto& e : object<prof::RangeEventList>(self).consolidate()) rb_ary_push(result, wrap_legacy(std::move(e)));
        return result;
    });
}
VALUE range_size(VALUE self) { return run([&] { return ULL2NUM(object<prof::RangeEventList>(self).size()); }); }
VALUE disable_options_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 0, 2);
    return run([&] {
        if (!argc) return wrap_shared_as(klass, std::make_shared<prof::ProfilerDisableOptions>());
        rb_check_arity(argc, 2, 2);
        return wrap_shared_as(klass, std::make_shared<prof::ProfilerDisableOptions>(In<bool>(argv[0]).get(), In<bool>(argv[1]).get()));
    });
}
VALUE disable_options_read(VALUE self) {
    ID id = rb_frame_this_func();
    return run([&] {
        auto& options = object<prof::ProfilerDisableOptions>(self);
        return flag(id == rb_intern("cleanup_tls_state") ? options.cleanupTLSState : options.consolidate);
    });
}
// RecordProfile(ostream&) writes into a Ruby IO (#write) when the block ends; RecordProfile(path)
// writes the file.
struct RecordToIO {
    std::ostringstream stream;
    std::optional<prof::RecordProfile> profile;
};
VALUE record_profile_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 1, 1);
    VALUE target = argv[0];
    if (RB_TYPE_P(target, T_STRING)) {
        auto path = string_arg(target);
        return guarded<prof::RecordProfile>(klass, [&](auto& guard) { guard.emplace(path); });
    }
    auto holder = std::make_shared<RecordToIO>();
    VALUE result = guarded<std::shared_ptr<RecordToIO>>(klass, [&](auto& guard) {
        holder->profile.emplace(holder->stream);
        guard.emplace(holder);
    });
    holder->profile.reset();
    int state = 0;
    VALUE text = ruby_string(holder->stream.str());
    rb_protect([](VALUE pair) { return rb_funcall(rb_ary_entry(pair, 0), rb_intern("write"), 1, rb_ary_entry(pair, 1)); },
               rb_assoc_new(target, text), &state);
    if (state) return continue_raise(state);
    return result;
}
VALUE tls_legacy_guard_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 1, 3);
    VALUE config = argv[0];
    VALUE proc = argc > 1 ? argv[1] : Qnil;
    VALUE options = argc > 2 ? argv[2] : Qnil;
    return guarded<prof::TLSLegacyProfilerGuard>(klass, [&](auto& guard) {
        std::optional<std::function<void(const prof::thread_event_lists&)>> cb;
        if (!NIL_P(proc)) {
            auto held = std::make_shared<gvl::Held>(proc);
            // The guard destructor logs std::exception errors of the callback, as in C++.
            cb = [held](const prof::thread_event_lists& lists) {
                gvl::callback([&] { call_proc(held->get(), {legacy_lists(lists)}); });
            };
        }
        guard.emplace(config_of(config), cb, disable_options(options));
    });
}

void register_autograd_profiler(VALUE) {
    profiler_module = rb_define_module_under(ag_module, "Profiler");
    config_class = define_class<pimpl::ProfilerConfig>(profiler_module, "ProfilerConfig");
    AG_SDEF(config_class, "new", config_new, -1);
    for (auto name : {"state", "report_input_shapes", "profile_memory", "with_stack", "with_flops", "with_modules",
                      "trace_id", "disabled", "global"})
        rb_define_method(config_class, name, RUBY_METHOD_FUNC(config_read), 0);
    result_class = define_class<pimpl::Result>(profiler_module, "Result");
    for (auto name : {"name", "overload_name", "correlation_id", "end_time_ns", "start_time_ns", "end_tid", "start_tid",
                      "device_type"})
        rb_define_method(result_class, name, RUBY_METHOD_FUNC(result_read), 0);
    kineto_event_class = define_class<prof::KinetoEvent>(profiler_module, "KinetoEvent");
    AG_SDEF(kineto_event_class, "new", kineto_event_new, -1);
    for (auto name : {"start_thread_id", "end_thread_id", "activity_type", "fwd_thread_id", "has_shapes", "has_types",
                      "has_concrete_inputs", "has_kwinputs", "flops", "sequence_nr", "has_stack", "scope",
                      "has_module_hierarchy", "debug_handle", "name", "overload_name", "device_type", "device_index",
                      "n_bytes", "start_ns", "end_ns", "duration_ns", "is_async", "correlation_id",
                      "linked_correlation_id", "device_resource_id", "backend", "is_python_function", "cuda_elapsed_us",
                      "privateuse1_elapsed_us", "dtypes", "stack", "module_hierarchy", "shapes", "concrete_inputs",
                      "kwinputs", "get_perf_event_counters", "extra_meta", "flow_id", "flow_type", "flow_start",
                      "external_id", "is_hidden_event", "metadata_json", "typed_metadata", "python_id",
                      "python_parent_id", "python_module_id", "structured_input_shapes", "structured_input_strides"})
        rb_define_method(kineto_event_class, name, RUBY_METHOD_FUNC(kineto_event_read), 0);
    profiler_result_class = subclass(profiler_module, "ProfilerResult", rb_cObject);
    rb_global_variable(&profiler_result_class);
    AG_SDEF(profiler_result_class, "new", profiler_result_new, -1);
    AG_DEF(profiler_result_class, "close", Owned<ResultHolder>::close, 0);
    for (auto name : {"save", "trace_start_ns", "events", "event_tree"})
        rb_define_method(profiler_result_class, name, RUBY_METHOD_FUNC(profiler_result_call), -1);
    for (auto name : {"enable_profiler", "enable_profiler_with_event_post_process", "disable_profiler", "prepare_profiler",
                      "toggle_collection_dynamic", "start_memory_profile", "stop_memory_profile", "export_memory_profile",
                      "is_profiler_enabled_in_main_thread", "enable_profiler_in_child_thread",
                      "disable_profiler_in_child_thread", "report_backend_event_to_active_kineto_profiler",
                      "enable_profiler_legacy"})
        rb_define_singleton_method(profiler_module, name, RUBY_METHOD_FUNC(profiler_fn), -1);
    for (auto name : {"disable_profiler_legacy", "add_event_list", "write_profiler_events_to_stream"})
        rb_define_singleton_method(profiler_module, name, RUBY_METHOD_FUNC(legacy_fn), -1);

    legacy_event_class = define_class<prof::LegacyEvent>(profiler_module, "LegacyEvent");
    AG_SDEF(legacy_event_class, "new", legacy_new, -1);
    AG_SDEF(legacy_event_class, "from_ivalue", legacy_from_ivalue, 1);
    for (auto name : {"cpu_elapsed_us", "cuda_elapsed_us", "set_cpu_us", "set_node_id", "set_name", "set_cuda_us",
                      "set_sequence_nr", "set_correlation_id", "set_stack", "set_fwd_thread_id", "set_scope", "set_flops",
                      "record", "set_extra_args", "update_memory_stats", "kind", "name", "thread_id", "shapes", "cpu_us",
                      "has_cuda", "device", "cpu_memory_usage", "cuda_memory_usage", "handle", "node_id", "is_remote",
                      "sequence_nr", "correlation_id", "stack", "fwd_thread_id", "scope", "extra_args", "flops",
                      "is_async", "to_ivalue", "kind_str"})
        rb_define_method(legacy_event_class, name, RUBY_METHOD_FUNC(legacy_call), -1);
    range_list_class = define_class<prof::RangeEventList>(profiler_module, "RangeEventList");
    AG_SDEF(range_list_class, "new", range_new, 0);
    AG_DEF(range_list_class, "record", range_record, -1);
    AG_DEF(range_list_class, "consolidate", range_consolidate, 0);
    AG_DEF(range_list_class, "size", range_size, 0);
    disable_options_class = define_class<prof::ProfilerDisableOptions>(profiler_module, "ProfilerDisableOptions");
    AG_SDEF(disable_options_class, "new", disable_options_new, -1);
    AG_DEF(disable_options_class, "cleanup_tls_state", disable_options_read, 0);
    AG_DEF(disable_options_class, "consolidate", disable_options_read, 0);
    define_guard(profiler_module, "RecordProfile", record_profile_new);
    define_guard(profiler_module, "TLSLegacyProfilerGuard", tls_legacy_guard_new);
}

void register_dynamo(VALUE mod);
void register_autograd_api(VALUE mod) {
    register_autograd_nodes(mod);
    register_autograd_engine(mod);
    register_autograd_meta(mod);
    register_autograd_profiler(mod);
    register_dynamo(mod);
}

}  // namespace simple
}  // namespace rbtorch
