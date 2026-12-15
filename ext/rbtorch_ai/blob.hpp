// Helpers defined with the generated bindings (rest.hpp): argument conversion and the queue of
// callbacks that LibTorch may run outside a Ruby thread (RbTorchAI.poll_callbacks).
namespace simple {
void keep_proc(VALUE proc);
void defer(VALUE proc, std::vector<c10::IValue> arguments, bool release);
c10::Allocator* allocator_argument(VALUE value);
at::TensorOptions options_argument(VALUE value);
at::Device device_argument(VALUE value);
}

// Ruby arrays may move. Copy into native storage and keep the allocation alive
// through the LibTorch deleter, including when a view outlives its maker.
struct Blob {
    std::shared_ptr<std::vector<float>> data;
    std::vector<int64_t> shape;
    std::vector<double> values;  // exact copies for TensorMaker#options with another dtype
    // TensorMaker settings (at::TensorMaker keeps the same fields).
    std::optional<at::TensorOptions> options;
    std::optional<std::vector<int64_t>> strides;
    std::optional<int64_t> storage_offset;
    std::optional<at::Device> device;
    c10::Allocator* allocator = nullptr;
    bool resizeable = false;
    VALUE deleter = Qnil;  // proc(address); kept alive by the maker's @deleter
    VALUE context = Qnil;  // proc() bound to the context object; kept alive by @context
    std::shared_ptr<std::vector<uint8_t>> typed;
    at::ScalarType typed_type = at::kFloat;

    struct Context {
        std::shared_ptr<void> owner;
        VALUE proc;
    };
    static void delete_context(void* pointer) {
        auto* context = static_cast<Context*>(pointer);
        simple::defer(context->proc, {}, true);
        delete context;
    }

    at::Tensor make(bool builder) {
        auto release_data = [owner = data](void*) {};
        if (!builder) return at::from_blob(data->data(), shape, release_data, at::kFloat);
        TORCH_CHECK_VALUE(NIL_P(deleter) || NIL_P(context), "The deleter and context arguments are mutually exclusive.");
        auto type = options && options->has_dtype() ? options->dtype().toScalarType() : at::kFloat;
        void* pointer = data->data();
        std::shared_ptr<void> owner = data;
        size_t bytes = data->size() * sizeof(float);
        if (type != at::kFloat) {
            if (!typed || typed_type != type) {
                auto converted = at::tensor(c10::ArrayRef<double>(values), at::kDouble).to(type);
                typed = std::make_shared<std::vector<uint8_t>>(converted.nbytes());
                if (converted.nbytes()) std::memcpy(typed->data(), converted.data_ptr(), converted.nbytes());
                typed_type = type;
            }
            pointer = typed->data();
            owner = typed;
            bytes = typed->size();
        }
        // LibTorch trusts the caller about the extent of the memory; Ruby checks it.
        auto itemsize = c10::elementSize(type);
        int64_t last = storage_offset.value_or(0);
        bool empty = false;
        for (size_t i = 0; i < shape.size(); ++i) {
            if (shape[i] == 0) empty = true;
            int64_t stride = strides ? (*strides)[i] : 1;
            if (!strides) for (size_t j = i + 1; j < shape.size(); ++j) stride *= shape[j];
            TORCH_CHECK(stride >= 0, "Negative strides are not supported for blob memory");
            last += (shape[i] - 1) * stride;
        }
        TORCH_CHECK(!strides || strides->size() == shape.size(), "strides must have as many entries as sizes");
        TORCH_CHECK(storage_offset.value_or(0) >= 0, "storage_offset must not be negative");
        TORCH_CHECK(empty || static_cast<size_t>(last + 1) * itemsize <= bytes,
                    "Sizes, strides and storage_offset reach past the blob memory");
        auto maker = at::for_blob(pointer, shape);
        maker.options(options ? options->dtype(type) : at::TensorOptions(at::kFloat));
        if (strides) maker.strides(*strides);
        maker.storage_offset(storage_offset);
        maker.target_device(device);
        if (allocator) maker.allocator(allocator);
        if (resizeable) maker.resizeable_storage();
        if (!NIL_P(context)) {
            simple::keep_proc(context);
            maker.context(new Context{owner, context}, &Blob::delete_context);
        } else if (!NIL_P(deleter)) {
            simple::keep_proc(deleter);
            VALUE proc = deleter;
            maker.deleter([owner, proc](void* address) {
                simple::defer(proc, {static_cast<int64_t>(reinterpret_cast<uintptr_t>(address))}, true);
            });
        } else {
            maker.deleter([owner](void*) {});
        }
        return maker.make_tensor();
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
        // TensorMaker may describe a strided view of a longer buffer: make_tensor checks the extent.
        TORCH_CHECK(builder || count == RARRAY_LEN(values), "Shape does not match buffer length");
        long length = RARRAY_LEN(values);
        buffer.data->reserve(length);
        for (long i = 0; i < length; ++i) {
            VALUE value = rb_ary_entry(values, i);
            double number = RB_FLOAT_TYPE_P(value) ? RFLOAT_VALUE(value) : static_cast<double>(integer(value));
            buffer.data->push_back(static_cast<float>(number));
            if (builder) buffer.values.push_back(number);
        }
        if (builder) RTYPEDDATA_DATA(result) = new Blob(std::move(buffer));
        else RTYPEDDATA_DATA(result) = new Handle(buffer.make(false));
        return result;
    });
}

Blob& maker(VALUE self) {
    Blob* buffer;
    TypedData_Get_Struct(self, Blob, &maker_type, buffer);
    return *buffer;
}

VALUE make_tensor(VALUE self) {
    Blob& buffer = maker(self);
    return wrap([&] { return buffer.make(true); });
}

// TensorMaker setters return the maker, as the C++ builder does.
VALUE maker_options(VALUE self, VALUE options) {
    return checked([&] {
        maker(self).options = simple::options_argument(options);
        return self;
    });
}
VALUE maker_strides(VALUE self, VALUE strides) {
    Blob& buffer = maker(self);
    if (NIL_P(strides)) {
        buffer.strides.reset();
        return self;
    }
    Check_Type(strides, T_ARRAY);
    std::vector<int64_t> values;
    for (long i = 0; i < RARRAY_LEN(strides); ++i) values.push_back(NUM2LL(rb_ary_entry(strides, i)));
    buffer.strides = std::move(values);
    return self;
}
VALUE maker_storage_offset(VALUE self, VALUE offset) {
    Blob& buffer = maker(self);
    if (NIL_P(offset)) buffer.storage_offset.reset();
    else buffer.storage_offset = NUM2LL(offset);
    return self;
}
VALUE maker_target_device(VALUE self, VALUE device) {
    Blob& buffer = maker(self);
    if (NIL_P(device)) buffer.device.reset();
    else return checked([&] {
        buffer.device = simple::device_argument(device);
        return self;
    });
    return self;
}
VALUE maker_allocator(VALUE self, VALUE allocator) {
    return checked([&] {
        maker(self).allocator = NIL_P(allocator) ? nullptr : simple::allocator_argument(allocator);
        rb_iv_set(self, "@allocator", allocator);
        return self;
    });
}
VALUE maker_resizeable_storage(VALUE self) {
    maker(self).resizeable = true;
    return self;
}
// deleter { |address| }: LibTorch calls the deleter when the storage is freed, possibly in another
// thread; the block runs in RbTorchAI.poll_callbacks.
VALUE maker_deleter(VALUE self) {
    if (!rb_block_given_p()) rb_raise(rb_eArgError, "Block required");
    VALUE proc = rb_block_proc();
    rb_iv_set(self, "@deleter", proc);
    maker(self).deleter = proc;
    return self;
}
// context(object) { |object| }: C++ takes a void* context and a deleter function; Ruby passes any
// object, which the block receives when the storage is freed (through RbTorchAI.poll_callbacks).
VALUE maker_context(VALUE self, VALUE object) {
    if (!rb_block_given_p()) rb_raise(rb_eArgError, "Block required");
    static VALUE binder = Qnil;
    if (NIL_P(binder)) {
        binder = rb_eval_string("->(deleter, object) { -> { deleter.call(object) } }");
        rb_global_variable(&binder);
    }
    VALUE proc = rb_funcall(binder, rb_intern("call"), 2, rb_block_proc(), object);
    rb_iv_set(self, "@context", proc);
    maker(self).context = proc;
    return self;
}

void register_blobs(VALUE mod) {
    maker_class = rb_define_class_under(mod, "TensorMaker", rb_cObject);
    rb_global_variable(&maker_class);
    rb_undef_alloc_func(maker_class);
    rb_define_method(maker_class, "make_tensor", RUBY_METHOD_FUNC(make_tensor), 0);
    rb_define_method(maker_class, "options", RUBY_METHOD_FUNC(maker_options), 1);
    rb_define_method(maker_class, "strides", RUBY_METHOD_FUNC(maker_strides), 1);
    rb_define_method(maker_class, "storage_offset", RUBY_METHOD_FUNC(maker_storage_offset), 1);
    rb_define_method(maker_class, "target_device", RUBY_METHOD_FUNC(maker_target_device), 1);
    rb_define_method(maker_class, "allocator", RUBY_METHOD_FUNC(maker_allocator), 1);
    rb_define_method(maker_class, "resizeable_storage", RUBY_METHOD_FUNC(maker_resizeable_storage), 0);
    rb_define_method(maker_class, "deleter", RUBY_METHOD_FUNC(maker_deleter), 0);
    rb_define_method(maker_class, "context", RUBY_METHOD_FUNC(maker_context), 1);
    rb_define_singleton_method(mod, "for_blob", RUBY_METHOD_FUNC(blob<true>), 2);
    rb_define_singleton_method(mod, "from_blob", RUBY_METHOD_FUNC(blob<false>), 2);
}
