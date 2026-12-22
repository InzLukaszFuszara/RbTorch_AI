
const rb_data_type_t device_type = {
    "RbTorchAI::C10::Device", {nullptr, [](void* p) { delete static_cast<c10::Device*>(p); }},
    nullptr, nullptr, RUBY_TYPED_FREE_IMMEDIATELY
};

c10::Device& device_ref(VALUE obj) {
    c10::Device* ptr;
    TypedData_Get_Struct(obj, c10::Device, &device_type, ptr);
    return *ptr;
}

c10::Device as_device(VALUE value) {
    if (rb_typeddata_is_kind_of(value, &device_type)) return device_ref(value);
    return c10::Device(string_arg(value));
}

c10::DeviceIndex index_arg(VALUE value) {
    int64_t index = integer(value);
    TORCH_CHECK(index >= -1 && index <= INT8_MAX, "Invalid device index");
    return static_cast<c10::DeviceIndex>(index);
}

VALUE wrap_device(c10::Device device) {
    auto make = [&] { return TypedData_Wrap_Struct(device_class, &device_type, nullptr); };
    VALUE result = protect(make);
    RTYPEDDATA_DATA(result) = new c10::Device(device);
    return result;
}

VALUE device_new(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 1, 2);
    return checked([&] {
        auto device = as_device(argv[0]);
        if (argc == 2) device.set_index(index_arg(argv[1]));
        TORCH_CHECK(!device.is_cpu() || device.index() <= 0, "Invalid CPU index");
        return wrap_device(device);
    });
}

VALUE device_read(VALUE self) {
    auto& d = device_ref(self);
    ID id = rb_frame_this_func();
    if (id == rb_intern("index")) return INT2NUM(d.index());
    return checked([&] {
        auto name = id == rb_intern("type") ? c10::DeviceTypeName(d.type(), true) : d.str();
        auto convert = [&]() -> VALUE {
            if (id == rb_intern("type")) return ID2SYM(rb_intern(name.c_str()));
            return rb_str_new_cstr(name.c_str());
        };
        return protect(convert);
    });
}

VALUE device_equal(VALUE self, VALUE other) {
    return rb_typeddata_is_kind_of(other, &device_type) && device_ref(self) == device_ref(other)
        ? Qtrue : Qfalse;
}

VALUE set_index(VALUE self, VALUE value) {
    rb_check_frozen(self);
    return checked([&] {
        auto index = index_arg(value);
        auto& d = device_ref(self);
        TORCH_CHECK(!d.is_cpu() || index <= 0, "Invalid CPU index");
        d.set_index(index);
        return Qnil;
    });
}

namespace utilities { uint64_t unsigned_word(VALUE); }

// NumberType uses a signed IValue payload. Preserve the Scalar uint64 tag.
c10::Scalar concrete_scalar(VALUE self) {
    auto raw = rb_iv_get(self, "@value");
    if (RB_TYPE_P(raw, T_BIGNUM) && RBIGNUM_POSITIVE_P(raw))
        return c10::Scalar(utilities::unsigned_word(raw));
    return argument(raw, c10::NumberType::get()).toScalar();
}

VALUE scalar_equal(VALUE self, VALUE other) {
    return checked([&] {
        auto left = concrete_scalar(self);
        auto raw = rb_obj_is_kind_of(other, scalar_class) ? rb_iv_get(other, "@value") : other;
        if (RB_TYPE_P(raw, T_BIGNUM) && RBIGNUM_POSITIVE_P(raw))
            return left.equal(utilities::unsigned_word(raw)) ? Qtrue : Qfalse;
        auto right = argument(other, c10::NumberType::get());
        TORCH_CHECK(!left.isSymbolic(), "Expected concrete Scalar");
        bool same;
        if (right.isBool()) same = left.equal(right.toBool());
        else if (right.isInt()) same = left.equal(right.toInt());
        else if (right.isDouble()) same = left.equal(right.toDouble());
        else if (right.isComplexDouble()) same = left.equal(right.toComplexDouble());
        else throw Mismatch{};
        return same ? Qtrue : Qfalse;
    });
}

VALUE scalar_test(int argc, VALUE* argv, VALUE self) {
    bool integral = rb_frame_this_func() == rb_intern("is_integral");
    rb_check_arity(argc, 0, integral ? 1 : 0);
    return checked([&] {
        auto scalar = concrete_scalar(self);
        bool result = integral ? scalar.isIntegral(argc ? boolean(argv[0]) : true)
                               : scalar.isFloatingPoint();
        return result ? Qtrue : Qfalse;
    });
}


using Options = Owned<at::TensorOptions>;

VALUE options_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 0, 1);
    return checked([&] {
        at::TensorOptions opts;
        if (argc && !NIL_P(argv[0]))
            opts = opts.dtype(argument(argv[0], c10::ScalarTypeType::get()).toScalarType());
        return Options::create(klass, opts);
    });
}

VALUE options_read(int argc, VALUE* argv, VALUE self) {
    ID op = rb_frame_this_func();
    rb_check_arity(argc, 0, 1);
    return checked([&]() -> VALUE {
        const auto& opts = Options::get(self);
        if (argc) {
            VALUE arg = argv[0];
            auto make = [&](at::TensorOptions v) { return Options::create(options_class, v); };
            if (op == rb_intern("type_equal")) return opts.type_equal(Options::get(arg)) ? Qtrue : Qfalse;
            if (op == rb_intern("device_index")) return make(opts.device_index(index_arg(arg)));
            if (op == rb_intern("memory_format") || op == rb_intern("merge_memory_format")) {
                std::optional<at::MemoryFormat> fmt;
                if (!NIL_P(arg)) fmt = argument(arg, c10::MemoryFormatType::get()).toMemoryFormat();
                return make(op == rb_intern("memory_format") ? opts.memory_format(fmt) : opts.merge_memory_format(fmt));
            }
            if (NIL_P(arg)) {
                if (op == rb_intern("device")) return make(opts.device(std::optional<at::Device>{}));
                if (op == rb_intern("layout")) return make(opts.layout(std::nullopt));
                if (op == rb_intern("requires_grad")) return make(opts.requires_grad(std::nullopt));
                if (op == rb_intern("pinned_memory")) return make(opts.pinned_memory(std::nullopt));
            }
            if (op == rb_intern("device")) return make(opts.device(as_device(arg)));
            if (op == rb_intern("requires_grad")) return make(opts.requires_grad(boolean(arg)));
            if (op == rb_intern("pinned_memory")) return make(opts.pinned_memory(boolean(arg)));
            if (op == rb_intern("layout")) return make(opts.layout(argument(arg, c10::LayoutType::get()).toLayout()));
            if (op == rb_intern("merge_in")) return make(opts.merge_in(Options::get(arg)));
            if (op != rb_intern("dtype")) throw Mismatch{};
            if (!NIL_P(arg)) return make(opts.dtype(argument(arg, c10::ScalarTypeType::get()).toScalarType()));
        }
        if (op == rb_intern("merge_in") || op == rb_intern("type_equal") ||
            op == rb_intern("memory_format") || op == rb_intern("merge_memory_format")) throw Mismatch{};
        if (op == rb_intern("has_memory_format")) return opts.has_memory_format() ? Qtrue : Qfalse;
        if (op == rb_intern("memory_format_opt")) {
            if (!opts.has_memory_format()) return Qnil;
            switch (*opts.memory_format_opt()) {
                case at::MemoryFormat::Contiguous: return ID2SYM(rb_intern("contiguous"));
                case at::MemoryFormat::Preserve: return ID2SYM(rb_intern("preserve"));
                case at::MemoryFormat::ChannelsLast: return ID2SYM(rb_intern("channels_last"));
                case at::MemoryFormat::ChannelsLast3d: return ID2SYM(rb_intern("channels_last_3d"));
                default: throw Mismatch{};
            }
        }
        if (op == rb_intern("device_index")) return INT2NUM(opts.device_index());
        if (op == rb_intern("backend")) return ID2SYM(rb_intern(c10::toString(opts.backend())));
        if (op == rb_intern("compute_dispatch_key")) return ID2SYM(rb_intern(c10::toString(opts.computeDispatchKey())));
        if (op == rb_intern("is_sparse")) return opts.is_sparse() ? Qtrue : Qfalse;
        if (op == rb_intern("is_sparse_csr")) return opts.is_sparse_csr() ? Qtrue : Qfalse;
        if (op == rb_intern("is_sparse_compressed")) return opts.is_sparse_compressed() ? Qtrue : Qfalse;
#define OPTION(name, result) \
        if (op == rb_intern("has_" #name)) return opts.has_##name() ? Qtrue : Qfalse; \
        if (op == rb_intern(#name "_opt") && !opts.has_##name()) return Qnil; \
        if (op == rb_intern(#name) || op == rb_intern(#name "_opt")) return result
        OPTION(device, wrap_device(opts.device()));
        OPTION(requires_grad, opts.requires_grad() ? Qtrue : Qfalse);
        OPTION(pinned_memory, opts.pinned_memory() ? Qtrue : Qfalse);
        for (const auto& entry : layouts) {
            if (opts.layout() == entry.second) { OPTION(layout, ID2SYM(rb_intern(entry.first))); }
        }
#undef OPTION
        if (op == rb_intern("has_dtype")) return opts.has_dtype() ? Qtrue : Qfalse;
        if (op == rb_intern("dtype_opt") && !opts.has_dtype()) return Qnil;
        for (auto entry : dtypes)
            if (entry.second == c10::typeMetaToScalarType(opts.dtype())) return ID2SYM(rb_intern(entry.first));
        throw Mismatch{};
    });
}

VALUE array_read(int argc, VALUE* argv, VALUE self) {
    VALUE values = rb_iv_get(self, "@values");
    Check_Type(values, T_ARRAY);
    ID id = rb_frame_this_func();
    bool at = id == rb_intern("at");
    rb_check_arity(argc, at, at);
    if (at && !RB_INTEGER_TYPE_P(argv[0])) rb_raise(rb_eTypeError, "Expected integer index");
    long index = at ? NUM2LONG(argv[0]) : 0;
    if (index < 0 || index >= RARRAY_LEN(values)) rb_raise(rb_eIndexError, "ArrayRef index out of bounds");
    c10::ArrayRef<VALUE> ref(RARRAY_CONST_PTR(values), RARRAY_LEN(values));
    if (at) return ref.at(index);
    return id == rb_intern("front") ? ref.front() : ref.back();
}

void register_values(VALUE mod, VALUE core) {
    device_class = rb_define_class_under(core, "Device", rb_cObject);
    rb_global_variable(&device_class);
    rb_undef_alloc_func(device_class);
    rb_define_singleton_method(device_class, "new", RUBY_METHOD_FUNC(device_new), -1);
    rb_define_method(device_class, "==", RUBY_METHOD_FUNC(device_equal), 1);
    rb_define_method(device_class, "set_index", RUBY_METHOD_FUNC(set_index), 1);
    for (auto name : {"index", "type", "str"})
        rb_define_method(device_class, name, RUBY_METHOD_FUNC(device_read), 0);
#define DEVICE_TEST(name) do { \
    VALUE (*callback)(VALUE) = [](VALUE self) -> VALUE { return device_ref(self).name() ? Qtrue : Qfalse; }; \
    rb_define_method(device_class, #name, RUBY_METHOD_FUNC(callback), 0); \
    } while (false)
    DEVICE_TEST(has_index);
    DEVICE_TEST(is_cpu);
    DEVICE_TEST(is_cuda);
    DEVICE_TEST(is_xpu);
    DEVICE_TEST(is_hip);
    DEVICE_TEST(is_hpu);
    DEVICE_TEST(is_ipu);
    DEVICE_TEST(is_lazy);
    DEVICE_TEST(is_maia);
    DEVICE_TEST(is_meta);
    DEVICE_TEST(is_metal);
    DEVICE_TEST(is_mps);
    DEVICE_TEST(is_mtia);
    DEVICE_TEST(is_privateuseone);
    DEVICE_TEST(is_ve);
    DEVICE_TEST(is_vulkan);
    DEVICE_TEST(is_xla);
    DEVICE_TEST(supports_as_strided);
#undef DEVICE_TEST
    scalar_class = rb_define_class_under(mod, "Scalar", rb_cObject);
    options_class = rb_define_class_under(mod, "TensorOptions", rb_cObject);
    array_class = rb_define_class_under(core, "HeaderOnlyArrayRef", rb_cObject);
    rb_define_class_under(core, "ArrayRef", array_class);
    optional_array_class = rb_define_class_under(core, "OptionalArrayRef", rb_cObject);
    for (auto ptr : {&scalar_class, &options_class, &array_class, &optional_array_class})
        rb_global_variable(ptr);
    for (auto name : {"at", "front", "back"})
        rb_define_method(array_class, name, RUBY_METHOD_FUNC(array_read), -1);
    rb_define_method(scalar_class, "equal", RUBY_METHOD_FUNC(scalar_equal), 1);
    rb_define_method(scalar_class, "is_integral", RUBY_METHOD_FUNC(scalar_test), -1);
    rb_define_method(scalar_class, "is_floating_point", RUBY_METHOD_FUNC(scalar_test), -1);
    rb_undef_alloc_func(options_class);
    rb_define_singleton_method(options_class, "new", RUBY_METHOD_FUNC(options_new), -1);
    for (auto name : {"dtype", "device", "layout", "requires_grad", "pinned_memory", "merge_in",
                      "memory_format", "has_memory_format", "memory_format_opt", "merge_memory_format",
                      "device_index", "type_equal", "backend", "compute_dispatch_key", "is_sparse",
                      "is_sparse_csr", "is_sparse_compressed", "has_dtype", "has_device", "has_layout", "has_requires_grad", "has_pinned_memory",
                      "dtype_opt", "device_opt", "layout_opt", "requires_grad_opt", "pinned_memory_opt"})
        rb_define_method(options_class, name, RUBY_METHOD_FUNC(options_read), -1);
}
