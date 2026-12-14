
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

VALUE scalar_test(int argc, VALUE* argv, VALUE self) {
    bool integral = rb_frame_this_func() == rb_intern("is_integral");
    rb_check_arity(argc, 0, integral ? 1 : 0);
    return checked([&] {
        auto scalar = argument(rb_iv_get(self, "@value"), c10::NumberType::get()).toScalar();
        bool result = integral ? scalar.isIntegral(argc ? boolean(argv[0]) : true)
                               : scalar.isFloatingPoint();
        return result ? Qtrue : Qfalse;
    });
}

VALUE half_float(VALUE, VALUE number) {
    return checked([&] {
        c10::Half half(argument(number, c10::FloatType::get()).toDouble());
        return DBL2NUM(static_cast<float>(half));
    });
}

VALUE options_dtype(VALUE, VALUE value) {
    return checked([&]() -> VALUE {
        auto options = at::TensorOptions();
        if (!NIL_P(value)) options = options.dtype(argument(value, c10::ScalarTypeType::get()).toScalarType());
        for (auto entry : dtypes)
            if (entry.second == c10::typeMetaToScalarType(options.dtype()))
                return ID2SYM(rb_intern(entry.first));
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
    half_class = rb_define_class_under(core, "Half", rb_cObject);
    options_class = rb_define_class_under(mod, "TensorOptions", rb_cObject);
    array_class = rb_define_class_under(core, "ArrayRef", rb_cObject);
    optional_array_class = rb_define_class_under(core, "OptionalArrayRef", rb_cObject);
    for (auto ptr : {&scalar_class, &half_class, &options_class, &array_class, &optional_array_class})
        rb_global_variable(ptr);
    for (auto name : {"at", "front", "back"})
        rb_define_method(array_class, name, RUBY_METHOD_FUNC(array_read), -1);
    rb_define_method(scalar_class, "is_integral", RUBY_METHOD_FUNC(scalar_test), -1);
    rb_define_method(scalar_class, "is_floating_point", RUBY_METHOD_FUNC(scalar_test), -1);
    rb_define_private_method(half_class, "_convert", RUBY_METHOD_FUNC(half_float), 1);
    rb_define_private_method(options_class, "_dtype", RUBY_METHOD_FUNC(options_dtype), 1);
}
