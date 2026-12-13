// Tensor methods that have no corresponding generated TensorBody wrapper.
VALUE tensor_new(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 0, 1);
    if (!argc) return wrap([] { return at::Tensor(); });
    auto& other = tensor(argv[0]);
    return wrap([&] { return at::Tensor(other); });
}

VALUE metadata(VALUE self) {
    auto& input = tensor(self);
    ID id = rb_frame_this_func();
    return checked([&]() -> VALUE {
        TORCH_CHECK(input.defined(), "Undefined tensor");
        if (id == rb_intern("dim")) return LL2NUM(input.dim());
        if (id == rb_intern("is_cpu")) return input.is_cpu() ? Qtrue : Qfalse;
        if (id == rb_intern("requires_grad")) return input.requires_grad() ? Qtrue : Qfalse;
        if (id == rb_intern("data_ptr"))
            return ULL2NUM(reinterpret_cast<uintptr_t>(input.data_ptr()));
        if (id == rb_intern("strides")) {
            VALUE result = rb_ary_new();
            for (auto stride : input.strides()) rb_ary_push(result, LL2NUM(stride));
            return result;
        }
        if (id == rb_intern("scalar_type")) {
            for (auto entry : dtypes)
                if (entry.second == input.scalar_type()) return ID2SYM(rb_intern(entry.first));
            return ID2SYM(rb_intern(c10::toString(input.scalar_type())));
        }
        if (id == rb_intern("layout")) {
            if (input.layout() == at::kStrided) return ID2SYM(rb_intern("strided"));
            if (input.layout() == at::kSparse) return ID2SYM(rb_intern("sparse"));
            auto name = c10::str(input.layout());
            auto convert = [&] { return ID2SYM(rb_intern(name.c_str())); };
            return protect(convert);
        }
        auto name = input.device().str();
        auto convert = [&] { return rb_str_new_cstr(name.c_str()); };
        return protect(convert);
    });
}

VALUE requires_grad(int argc, VALUE* argv, VALUE self) {
    rb_check_arity(argc, 0, 1);
    VALUE flag = argc ? argv[0] : Qtrue;
    if (flag != Qtrue && flag != Qfalse) rb_raise(rb_eTypeError, "Expected boolean");
    auto& input = tensor(self);
    return checked([&] {
        TORCH_CHECK(input.defined(), "Undefined tensor");
        input.requires_grad_(flag == Qtrue);
        return self;
    });
}

VALUE contiguous(int argc, VALUE* argv, VALUE self) {
    rb_check_arity(argc, 0, 1);
    auto& input = tensor(self);
    return wrap([&] {
        TORCH_CHECK(input.defined(), "Undefined tensor");
        auto format = argc ? argument(argv[0], c10::MemoryFormatType::get()).toMemoryFormat()
                           : at::MemoryFormat::Contiguous;
        return input.contiguous(format);
    });
}

// A C++ graph may outlive its Ruby wrapper. Keep the Proc visible to Ruby GC
// while the wrapper lives and never enter Ruby from an autograd worker.
extern "C" int ruby_thread_has_gvl_p();
VALUE register_hook(VALUE self) {
    VALUE block = rb_block_proc();
    auto& owner = handle(self);
    return checked([&] {
        TORCH_CHECK(owner.value.defined(), "Undefined tensor");
        auto callback = std::make_shared<VALUE>(block);
        auto hook = [weak = std::weak_ptr<VALUE>(callback)](const at::Tensor& grad) {
            TORCH_CHECK(ruby_thread_has_gvl_p(), "Ruby gradient hooks require the GVL");
            auto proc = weak.lock();
            TORCH_CHECK(proc, "Ruby hook owner was collected");
            auto invoke = [&]() -> VALUE {
                VALUE value = wrap([&] { return grad; });
                return rb_proc_call(*proc, rb_ary_new_from_args(1, value));
            };
            VALUE result = protect(invoke);
            if (NIL_P(result)) return at::Tensor();
            if (!rb_typeddata_is_kind_of(result, &type_descriptor)) throw Mismatch{};
            return at::Tensor(tensor(result));
        };
        auto id = owner.value.register_hook(hook);
        owner.hooks.push_back(callback);
        return UINT2NUM(id);
    });
}

void register_metadata() {
    rb_define_singleton_method(tensor_class, "new", RUBY_METHOD_FUNC(tensor_new), -1);
    for (auto name : {"dim", "strides", "is_cpu", "device", "layout", "scalar_type",
                      "data_ptr", "requires_grad"})
        rb_define_method(tensor_class, name, RUBY_METHOD_FUNC(metadata), 0);
    rb_define_method(tensor_class, "requires_grad_", RUBY_METHOD_FUNC(requires_grad), -1);
    rb_define_method(tensor_class, "contiguous", RUBY_METHOD_FUNC(contiguous), -1);
    rb_define_method(tensor_class, "register_hook", RUBY_METHOD_FUNC(register_hook), 0);
}
