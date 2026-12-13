// Ruby arrays may move. Copy into native storage and keep the allocation alive
// through the LibTorch deleter, including when a view outlives its maker.
struct Blob {
    std::shared_ptr<std::vector<float>> data;
    std::vector<int64_t> shape;

    at::Tensor make(bool builder) const {
        auto release_data = [owner = data](void*) {};
        if (builder)
            return at::for_blob(data->data(), shape).deleter(release_data)
                .options(at::kFloat).make_tensor();
        return at::from_blob(data->data(), shape, release_data, at::kFloat);
    }
};

VALUE maker_class;
const rb_data_type_t maker_type = {
    "RbTorchAI::TensorMaker", {nullptr, [](void* p) { delete static_cast<Blob*>(p); }},
    nullptr, nullptr, RUBY_TYPED_FREE_IMMEDIATELY
};

template<bool builder>
VALUE blob(VALUE, VALUE values, VALUE sizes) {
    Check_Type(values, T_ARRAY);
    Check_Type(sizes, T_ARRAY);
    VALUE result = builder ? TypedData_Wrap_Struct(maker_class, &maker_type, nullptr)
                           : TypedData_Wrap_Struct(tensor_class, &type_descriptor, nullptr);
    return checked([&] {
        Blob buffer{std::make_shared<std::vector<float>>(), {}};
        int64_t count = 1;
        for (long i = 0; i < RARRAY_LEN(sizes); ++i) {
            auto dim = integer(rb_ary_entry(sizes, i));
            TORCH_CHECK(dim >= 0 && (!dim || count <= INT64_MAX / dim), "Invalid shape");
            count *= dim;
            buffer.shape.push_back(dim);
        }
        TORCH_CHECK(count == RARRAY_LEN(values), "Shape does not match buffer length");
        buffer.data->reserve(count);
        for (long i = 0; i < count; ++i) {
            VALUE value = rb_ary_entry(values, i);
            buffer.data->push_back(RB_FLOAT_TYPE_P(value) ? RFLOAT_VALUE(value) : integer(value));
        }
        if (builder) RTYPEDDATA_DATA(result) = new Blob(std::move(buffer));
        else RTYPEDDATA_DATA(result) = new at::Tensor(buffer.make(false));
        return result;
    });
}

VALUE make_tensor(VALUE self) {
    Blob* buffer;
    TypedData_Get_Struct(self, Blob, &maker_type, buffer);
    return wrap([&] { return buffer->make(true); });
}

void register_blobs(VALUE mod) {
    maker_class = rb_define_class_under(mod, "TensorMaker", rb_cObject);
    rb_global_variable(&maker_class);
    rb_undef_alloc_func(maker_class);
    rb_define_method(maker_class, "make_tensor", RUBY_METHOD_FUNC(make_tensor), 0);
    rb_define_singleton_method(mod, "for_blob", RUBY_METHOD_FUNC(blob<true>), 2);
    rb_define_singleton_method(mod, "from_blob", RUBY_METHOD_FUNC(blob<false>), 2);
}
