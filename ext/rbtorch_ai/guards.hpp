// Device and gradient state is thread-local. Never restore it from a GC finalizer.
VALUE no_grad, inference, device_guard, optional_device_guard, cuda_guard, optional_cuda,
      stream_class, stream_guard, optional_stream, multi_stream,
      generic_stream_class, generic_guard, generic_optional, generic_multi,
      auto_grad, auto_fw_grad, parallel_guard;

const rb_data_type_t stream_type = {
    "RbTorchAI::C10::Cuda::CUDAStream", {nullptr, [](void* p) { delete static_cast<c10::Stream*>(p); }},
    nullptr, nullptr, RUBY_TYPED_FREE_IMMEDIATELY
};

VALUE wrap_stream_as(c10::Stream stream, VALUE klass) {
    auto make = [&] { return TypedData_Wrap_Struct(klass, &stream_type, nullptr); };
    VALUE result = protect(make);
    RTYPEDDATA_DATA(result) = new c10::Stream(stream);
    return result;
}

VALUE wrap_stream(c10::Stream stream) {
    return wrap_stream_as(stream, stream_class);
}

c10::Stream stream_value(VALUE obj) {
    if (!rb_typeddata_is_kind_of(obj, &stream_type)) throw Mismatch{};
    return *static_cast<c10::Stream*>(RTYPEDDATA_DATA(obj));
}

c10::Stream stream_arg(VALUE obj) {
    auto stream = stream_value(obj);
    TORCH_CHECK(stream.device_type() == c10::kCUDA, "Expected CUDA stream");
    return stream;
}

struct Scope {
    std::optional<at::NoGradGuard> disabled;
    std::optional<c10::InferenceMode> mode;
    std::optional<c10::DeviceGuard> device;
    std::optional<c10::OptionalDeviceGuard> optional;
    std::optional<c10::StreamGuard> stream;
    std::optional<c10::OptionalStreamGuard> optional_stream_guard;
    std::optional<c10::MultiStreamGuard> streams;
    std::optional<c10::AutoGradMode> grad;
    std::optional<c10::AutoFwGradMode> fw_grad;
    std::optional<c10::ParallelGuard> parallel;
    bool cuda = false;
    bool generic = false;

    c10::Stream input(VALUE v) const { return generic ? stream_value(v) : stream_arg(v); }
    VALUE output(c10::Stream s) const { return generic ? wrap_stream_as(s, generic_stream_class) : wrap_stream(s); }

    c10::Device target(VALUE value) {
        auto d = cuda && RB_INTEGER_TYPE_P(value) ? c10::Device(c10::kCUDA, index_arg(value))
                                                : as_device(value);
        TORCH_CHECK(!cuda || d.is_cuda(), "Expected a CUDA device");
        return d;
    }

    Scope(VALUE klass, VALUE value) {
        cuda = klass == cuda_guard || klass == optional_cuda;
        generic = klass == generic_guard || klass == generic_optional || klass == generic_multi;
        if (klass == auto_grad) grad.emplace(boolean(value));
        else if (klass == auto_fw_grad) fw_grad.emplace(boolean(value));
        else if (klass == parallel_guard) parallel.emplace(boolean(value));
        else if (klass == no_grad) disabled.emplace();
        else if (klass == inference) mode.emplace(boolean(value));
        else if (klass == stream_guard || klass == generic_guard) stream.emplace(input(value));
        else if (klass == optional_stream || klass == generic_optional) {
            optional_stream_guard.emplace();
            if (!NIL_P(value)) optional_stream_guard->reset_stream(input(value));
        } else if (klass == multi_stream || klass == generic_multi) {
            if (!RB_TYPE_P(value, T_ARRAY)) throw Mismatch{};
            std::vector<c10::Stream> list;
            for (long i = 0; i < RARRAY_LEN(value); ++i)
                list.push_back(input(rb_ary_entry(value, i)));
            streams.emplace(list);
        } else if (klass == optional_device_guard || klass == optional_cuda) {
            optional.emplace();
            if (!NIL_P(value)) optional->reset_device(target(value));
        } else device.emplace(target(value));
    }
};

using Active = std::optional<Scope>;
thread_local Active* current = nullptr;
const rb_data_type_t scope_type = {"RbTorchAI::Guard", {nullptr, [](void*) {}}};

VALUE with_guard(int argc, VALUE* argv, VALUE klass) {
    bool required = klass == device_guard || klass == cuda_guard ||
                    klass == stream_guard || klass == multi_stream ||
                    klass == generic_guard || klass == generic_multi ||
                    klass == auto_grad || klass == auto_fw_grad || klass == parallel_guard;
    rb_check_arity(argc, required, klass == no_grad ? 0 : 1);
    rb_need_block();
    VALUE object = TypedData_Wrap_Struct(klass, &scope_type, nullptr);
    VALUE value = argc ? argv[0] : (klass == inference ? Qtrue : Qnil);
    int state = 0;
    VALUE result = checked([&] {
        Active active(std::in_place, klass, value);
        auto previous = current;
        current = &active;
        RTYPEDDATA_DATA(object) = &active;
        VALUE output = rb_protect(rb_yield, object, &state);
        RTYPEDDATA_DATA(object) = nullptr;
        current = previous;
        return output;
    });
    RB_GC_GUARD(object);
    if (state) return continue_raise(state);
    return result;
}

VALUE guard_call(int argc, VALUE* argv, VALUE self) {
    ID id = rb_frame_this_func();
    bool setter = id == rb_intern("reset_device") || id == rb_intern("set_device") ||
                  id == rb_intern("set_index") || id == rb_intern("reset_stream");
    rb_check_arity(argc, setter, setter);
    Active* active;
    TypedData_Get_Struct(self, Active, &scope_type, active);
    return checked([&]() -> VALUE {
        TORCH_CHECK(active && active == current && *active, "Guard outside active scope");
        auto& scope = **active;
        if (id == rb_intern("close")) { active->reset(); return Qnil; }
        if (id == rb_intern("reset")) {
            if (scope.optional) scope.optional.emplace();
            else scope.optional_stream_guard->reset();
            return Qnil;
        }
        if (id == rb_intern("reset_stream")) {
            auto stream = scope.input(argv[0]);
            if (scope.stream) scope.stream->reset_stream(stream);
            else scope.optional_stream_guard->reset_stream(stream);
            return Qnil;
        }
        if (setter) {
            if (id == rb_intern("set_index") && scope.device) {
                auto i = index_arg(argv[0]);
                TORCH_CHECK(!scope.device->current_device().is_cpu() || i <= 0, "Invalid CPU index");
                scope.device->set_index(i);
            } else if (scope.device) scope.device->reset_device(scope.target(argv[0]));
            else scope.optional->reset_device(scope.target(argv[0]));
            return Qnil;
        }
        if (id == rb_intern("current_stream") || id == rb_intern("original_stream")) {
            bool now = id == rb_intern("current_stream");
            if (scope.stream) return scope.output(now ? scope.stream->current_stream() : scope.stream->original_stream());
            auto& guard = *scope.optional_stream_guard;
            auto stream = now ? guard.current_stream() : guard.original_stream();
            return stream ? scope.output(*stream) : Qnil;
        }
        bool now = id == rb_intern("current_device");
        if (scope.stream) return wrap_device(now ? scope.stream->current_device() : scope.stream->original_device());
        if (scope.device) return wrap_device(now ? scope.device->current_device() : scope.device->original_device());
        auto device = now ? scope.optional->current_device() : scope.optional->original_device();
        return device ? wrap_device(*device) : Qnil;
    });
}

void define_scope(VALUE* slot, VALUE parent, const char* name, std::initializer_list<const char*> methods) {
    *slot = rb_define_class_under(parent, name, rb_cObject);
    rb_global_variable(slot);
    rb_undef_alloc_func(*slot);
    rb_define_singleton_method(*slot, "new", RUBY_METHOD_FUNC(with_guard), -1);
    rb_define_method(*slot, "close", RUBY_METHOD_FUNC(guard_call), -1);
    for (auto method : methods)
        rb_define_method(*slot, method, RUBY_METHOD_FUNC(guard_call), -1);
}

void register_scopes(VALUE mod, VALUE core) {
    define_scope(&no_grad, mod, "NoGradGuard", {});
    define_scope(&inference, mod, "InferenceMode", {});
    VALUE (*enabled)(VALUE) = [](VALUE) -> VALUE { return c10::InferenceMode::is_enabled() ? Qtrue : Qfalse; };
    rb_define_singleton_method(inference, "is_enabled", RUBY_METHOD_FUNC(enabled), 0);
    define_scope(&device_guard, core, "DeviceGuard",
                 {"current_device", "original_device", "reset_device", "set_index"});
    define_scope(&optional_device_guard, core, "OptionalDeviceGuard",
                 {"current_device", "original_device", "reset_device"});
    VALUE cuda = rb_define_module_under(core, "Cuda");
    VALUE base = rb_define_class_under(core, "Stream", rb_cObject);
    rb_undef_alloc_func(base);
    generic_stream_class = base;
    rb_global_variable(&generic_stream_class);
    define_scope(&generic_guard, core, "StreamGuard",
                 {"current_device", "original_device", "current_stream", "original_stream", "reset_stream"});
    define_scope(&generic_optional, core, "OptionalStreamGuard",
                 {"current_stream", "original_stream", "reset_stream", "reset"});
    define_scope(&generic_multi, core, "MultiStreamGuard", {});
    define_scope(&auto_grad, core, "AutoGradMode", {});
    define_scope(&auto_fw_grad, core, "AutoFwGradMode", {});
    define_scope(&parallel_guard, core, "ParallelGuard", {});
    VALUE (*parallel_enabled)(VALUE) = [](VALUE) -> VALUE { return c10::ParallelGuard::is_enabled() ? Qtrue : Qfalse; };
    rb_define_singleton_method(parallel_guard, "is_enabled", RUBY_METHOD_FUNC(parallel_enabled), 0);
    stream_class = rb_define_class_under(cuda, "CUDAStream", base);
    rb_global_variable(&stream_class);
    rb_undef_alloc_func(stream_class);
    define_scope(&cuda_guard, cuda, "CUDAGuard",
                 {"current_device", "original_device", "reset_device", "set_device", "set_index"});
    define_scope(&optional_cuda, cuda, "OptionalCUDAGuard",
                 {"current_device", "original_device", "reset_device", "set_device", "set_index", "reset"});
    define_scope(&stream_guard, cuda, "CUDAStreamGuard",
                 {"current_device", "original_device", "current_stream", "original_stream", "reset_stream"});
    define_scope(&optional_stream, cuda, "OptionalCUDAStreamGuard",
                 {"current_stream", "original_stream", "reset_stream", "reset"});
    define_scope(&multi_stream, cuda, "CUDAMultiStreamGuard", {});
}
