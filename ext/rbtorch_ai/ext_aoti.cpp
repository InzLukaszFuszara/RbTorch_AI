// Stage 1.9: AOTInductor runtime helpers (torch::aot_inductor) and model runners
// (torch::inductor::AOTIModelContainerRunner, AOTIModelContainerRunnerCpu).
//
// Raw AtenTensorHandle values never come from Ruby integers: AotInductor::TensorHandle owns a
// handle created by LibTorch (deleted by close or GC unless released) or borrows the handle of
// another Ruby object, which it keeps alive.
#include <torch/csrc/inductor/aoti_runtime/utils.h>
#include <torch/csrc/inductor/aoti_torch/utils.h>
#include <torch/csrc/inductor/aoti_torch/proxy_executor.h>
#include <torch/csrc/inductor/aoti_runner/model_container_runner.h>
#include <torch/csrc/inductor/aoti_runner/model_container_runner_cpu.h>
#include <torch/csrc/shim_exception_state.h>
#include "ext_common.hpp"
#include "gvl.hpp"

namespace rbtorch {
namespace ext {
namespace {
namespace ai = torch::aot_inductor;
namespace ind = torch::inductor;

struct Handle {
    AtenTensorHandle ptr = nullptr;
    bool owned = false;
    Handle(AtenTensorHandle p = nullptr, bool o = false) : ptr(p), owned(o) {}
    Handle(Handle&& other) noexcept : ptr(other.ptr), owned(other.owned) { other.owned = false; }
    Handle& operator=(Handle&& other) noexcept {
        std::swap(ptr, other.ptr);
        std::swap(owned, other.owned);
        return *this;
    }
    ~Handle() {
        if (owned && ptr) aoti_torch_delete_tensor_object(ptr);
    }
};
VALUE handle_class, raii_class, constant_class, generator_handle_class, executor_class, runner_class;

VALUE wrap_handle(AtenTensorHandle h, bool owned, VALUE owner = Qnil) {
    if (!h) return Qnil;
    VALUE obj = Owned<Handle>::create(handle_class, Handle{h, owned});
    if (!NIL_P(owner)) rb_iv_set(obj, "@owner", owner);
    return obj;
}
AtenTensorHandle handle(VALUE v);
// Releases the ownership of a Ruby TensorHandle (the C++ callee owns the handle afterwards).
AtenTensorHandle take(VALUE v) {
    auto& h = Owned<Handle>::get(v);
    TORCH_CHECK(h.owned, "The TensorHandle does not own its tensor");
    h.owned = false;
    return h.ptr;
}
VALUE int64s(const int64_t* p, int64_t n) {
    VALUE out = array();
    for (int64_t i = 0; i < n; ++i) push(out, rint(p[i]));
    return out;
}
int64_t dim(AtenTensorHandle h) {
    int64_t d = 0;
    AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_get_dim(h, &d));
    return d;
}

ai::RAIIAtenTensorHandle& raii(VALUE v) { return Owned<ai::RAIIAtenTensorHandle>::get(v); }
ai::ConstantHandle& constant(VALUE v) { return Owned<ai::ConstantHandle>::get(v); }

AtenTensorHandle handle(VALUE v) {
    if (rb_typeddata_is_kind_of(v, &Owned<Handle>::type)) {
        auto h = Owned<Handle>::get(v).ptr;
        TORCH_CHECK(h, "Empty TensorHandle");
        return h;
    }
    if (rb_typeddata_is_kind_of(v, &Owned<ai::RAIIAtenTensorHandle>::type)) return raii(v);  // operator AtenTensorHandle
    if (rb_typeddata_is_kind_of(v, &Owned<ai::ConstantHandle>::type)) return constant(v);
    throw Mismatch{};
}

// Members shared by the handle classes (aoti_runtime/utils.h).
template <class H>
void define_members(VALUE k) {
    XDEF(k, "get", 0, 0, return wrap_handle(Owned<H>::get(self).get(), false, self););
    XDEF(k, "to_handle", 0, 0, return wrap_handle(static_cast<AtenTensorHandle>(Owned<H>::get(self)), false, self););
    XDEF(k, "data_ptr", 0, 0, return address(Owned<H>::get(self).data_ptr()););
    XDEF(k, "sizes", 0, 0, {
        auto& h = Owned<H>::get(self);
        return int64s(h.sizes(), dim(h.get()));
    });
    XDEF(k, "strides", 0, 0, {
        auto& h = Owned<H>::get(self);
        return int64s(h.strides(), dim(h.get()));
    });
    if constexpr (!std::is_same_v<H, ai::ConstantHandle>) {
        XDEF(k, "release", 0, 0, return wrap_handle(Owned<H>::get(self).release(), true););
        XDEF(k, "reset", 0, 0, Owned<H>::get(self).reset(); return Qnil;);
        XDEF(k, "size", 1, 1, return rint(Owned<H>::get(self).size(i64(argv[0]))););
        XDEF(k, "stride", 1, 1, return rint(Owned<H>::get(self).stride(i64(argv[0]))););
        XDEF(k, "storage_offset", 0, 0, return rint(Owned<H>::get(self).storage_offset()););
    }
    rb_define_method(k, "close", RUBY_METHOD_FUNC(Owned<H>::close), 0);  // destructor
}

// Owning handles of the C ABI that are not tensors: C10IValueHandle and AtenRecordFunctionHandle.
template <class Opaque, AOTITorchError (*Delete)(Opaque*)>
struct RawHandle {
    Opaque* ptr = nullptr;
    explicit RawHandle(Opaque* p = nullptr) : ptr(p) {}
    RawHandle(RawHandle&& other) noexcept : ptr(std::exchange(other.ptr, nullptr)) {}
    RawHandle& operator=(RawHandle&&) = delete;
    ~RawHandle() {
        if (ptr) Delete(ptr);
    }
    Opaque* take() {
        TORCH_CHECK(ptr, "Empty handle");
        return std::exchange(ptr, nullptr);
    }
};
using ValueHandle = RawHandle<C10IValueOpaque, aoti_torch_delete_c10_value_object>;
using RecordHandle = RawHandle<AtenRecordFunctionOpaque, aoti_record_function_end>;
VALUE value_handle_class, record_handle_class;

C10IValueHandle value_handle(VALUE v) {
    C10IValueHandle h = rb_typeddata_is_kind_of(v, &Owned<ai::RAIIC10IValueHandle>::type)
        ? Owned<ai::RAIIC10IValueHandle>::get(v).get() : Owned<ValueHandle>::get(v).ptr;
    TORCH_CHECK(h, "Empty IValueHandle");
    return h;
}
// Integer, String, Array of String or Tensor (the conversions of the C ABI).
C10IValueHandle new_value_handle(VALUE v) {
    C10IValueHandle out = nullptr;
    if (RB_INTEGER_TYPE_P(v)) {
        AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_int64_to_ivalue(integer(v), &out));
    } else if (RB_TYPE_P(v, T_STRING)) {
        AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_str_to_ivalue(str(v).c_str(), &out));
    } else if (RB_TYPE_P(v, T_ARRAY)) {
        auto items = jit::strings(v);
        std::vector<const char*> raw;
        for (auto& item : items) raw.push_back(item.c_str());
        AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_strlist_to_ivalue(raw.data(), static_cast<int64_t>(raw.size()), &out));
    } else {
        auto t = jit::tensor_arg(v);
        AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_tensor_to_ivalue(ai::tensor_pointer_to_tensor_handle(&t), &out));
    }
    return out;
}
// Members of RAIIC10IValueHandle and RAIIAtenRecordFunctionHandle (one handle, no copy).
template <class R, class Raw>
void define_raii(VALUE k, VALUE* raw_class) {
    static VALUE* raw;
    raw = raw_class;
    XDEF(k, "assign", 1, 1, if (self != argv[0]) Owned<R>::get(self) = std::move(Owned<R>::get(argv[0])); return self;);
    XDEF(k, "get", 0, 0, return address(Owned<R>::get(self).get()););
    XDEF(k, "to_handle", 0, 0, return address(static_cast<decltype(Raw::ptr)>(Owned<R>::get(self))););
    XDEF(k, "release", 0, 0, {
        auto p = Owned<R>::get(self).release();
        return p ? Owned<Raw>::create(*raw, Raw(p)) : Qnil;
    });
    XDEF(k, "reset", 0, 0, Owned<R>::get(self).reset(); return Qnil;);
    rb_define_method(k, "close", RUBY_METHOD_FUNC(Owned<R>::close), 0);  // destructor
}

// assert_size_stride takes std::initializer_list, whose length is fixed at compile time.
template <size_t... I, class F>
void with_lists(const std::vector<int64_t>& a, const std::vector<int64_t>& b, std::index_sequence<I...>, F f) {
    f(std::initializer_list<int64_t>{a[I]...}, std::initializer_list<int64_t>{b[I]...});
}
template <size_t N = 0, class F>
void with_lists(const std::vector<int64_t>& a, const std::vector<int64_t>& b, F f) {
    if constexpr (N <= 16) {
        if (a.size() == N) with_lists(a, b, std::make_index_sequence<N>(), f);
        else with_lists<N + 1>(a, b, f);
    } else {
        TORCH_CHECK(false, "assert_size_stride is bound for up to 16 dimensions");
    }
}

// Observer of a runner. The callbacks must not throw (on_end runs during stack unwinding), so an
// exception of a Ruby method is reported as a warning.
struct ObserverTag {};
VALUE observer_class;
struct RubyObserver final : ind::AOTIModelContainerObserver {
    gvl::Held held;
    explicit RubyObserver(VALUE v) : held(v) {}
    static VALUE event_value(ind::AOTIContainerEvent e) {
        static const char* const names[] = {"load_constants", "update_constant_buffer", "update_constant_buffer_from_cpu",
                                            "swap_constant_buffer", "run_constant_folding", "inference", "free_inactive_buffer"};
        auto i = static_cast<size_t>(e);
        return i < std::size(names) ? symbol(names[i]) : rint(static_cast<int64_t>(i));
    }
    void send(const char* name, ind::AOTIContainerEvent event, const ind::AOTIObserverContext& ctx, std::optional<bool> ok) {
        try {
            gvl::with_gvl([&] {
                VALUE h = rb_hash_new();
                rb_hash_aset(h, symbol("num_constants"), SIZET2NUM(ctx.num_constants));
                rb_hash_aset(h, symbol("use_inactive"), flag(ctx.use_inactive));
                VALUE args[3] = {event_value(event), h, flag(ok.value_or(false))};
                struct Call { VALUE self; ID id; int argc; VALUE* argv; } c{held.get(), rb_intern(name), ok ? 3 : 2, args};
                int state = 0;
                rb_protect([](VALUE p) { auto c = reinterpret_cast<Call*>(p); return rb_funcallv(c->self, c->id, c->argc, c->argv); },
                           reinterpret_cast<VALUE>(&c), &state);
                if (!state) return;
                VALUE error = rb_errinfo();
                rb_set_errinfo(Qnil);
                rb_warn("AOTIModelContainerObserver#%s raised %s", name, rb_obj_classname(error));
            });
        } catch (const std::exception& e) {
            TORCH_WARN("AOTIModelContainerObserver: ", e.what());
        }
    }
    void on_begin(ind::AOTIContainerEvent event, const ind::AOTIObserverContext& ctx) override { send("on_begin", event, ctx, {}); }
    void on_end(ind::AOTIContainerEvent event, const ind::AOTIObserverContext& ctx, bool ok) override { send("on_end", event, ctx, ok); }
};

VALUE ivalue_map_value(const std::unordered_map<std::string, c10::IValue>& m) {
    VALUE h = rb_hash_new();
    for (auto& [name, value] : std::map<std::string, c10::IValue>(m.begin(), m.end())) rb_hash_aset(h, rstr(name), jit::wrap_ivalue(value));
    return h;
}

// Ruby subclass of ProxyExecutor: call_function(extern_node_index, ints, tensors).
struct RubyExecutor final : ai::ProxyExecutor {
    VALUE self = Qnil;
    void call_function(int index, int num_ints, int64_t* ints, int num_tensors, AtenTensorHandle* tensors) override {
        VALUE t = array();
        for (int i = 0; i < num_tensors; ++i) push(t, wrap_handle(tensors[i], false));
        VALUE args[3] = {INT2NUM(index), int64s(ints, num_ints), t};
        auto f = [&] { return rb_funcallv(self, rb_intern("call_function"), 3, args); };
        protect(f);
    }
};
using ExecutorP = std::unique_ptr<ai::ProxyExecutor>;

// Runner factories registered from Ruby: the C++ factory function finds the block by device.
std::unordered_map<std::string, VALUE>& factories() {
    static std::unordered_map<std::string, VALUE> map;
    return map;
}
using RunnerP = std::unique_ptr<ind::AOTIModelContainerRunner>;
RunnerP ruby_factory(const std::string& path, size_t num_models, const std::string& device_str, const std::string& bin_dir,
                     const bool single_threaded) {
    auto type = c10::Device(device_str).type();
    auto found = factories().find(c10::DeviceTypeName(type, true));
    TORCH_CHECK(found != factories().end(), "No Ruby AOTI runner factory for ", device_str);
    VALUE args[5] = {rstr(path), SIZET2NUM(num_models), rstr(device_str), rstr(bin_dir), flag(single_threaded)};
    auto f = [&] { return rb_funcallv(found->second, rb_intern("call"), 5, args); };
    VALUE runner = protect(f);
    auto& owned = Owned<RunnerP>::get(runner);
    TORCH_CHECK(owned, "Closed AOTIModelContainerRunner");
    return std::move(owned);  // the registry caller owns the runner
}
ind::AOTIModelContainerRunner& runner(VALUE v) {
    auto& p = Owned<RunnerP>::get(v);
    TORCH_CHECK(p, "Closed or moved AOTIModelContainerRunner");
    return *p;
}
std::unordered_map<std::string, at::Tensor> tensor_map(VALUE hash) {
    if (!RB_TYPE_P(hash, T_HASH)) throw Mismatch{};
    std::unordered_map<std::string, at::Tensor> out;
    VALUE keys = rb_funcall(hash, rb_intern("keys"), 0);
    for (long i = 0; i < RARRAY_LEN(keys); ++i) {
        VALUE k = rb_ary_entry(keys, i);
        out.emplace(str(k), jit::tensor_arg(rb_hash_aref(hash, k)));
    }
    return out;
}
VALUE tensor_map_value(const std::unordered_map<std::string, at::Tensor>& m) {
    VALUE h = rb_hash_new();
    std::vector<std::string> keys;
    for (auto& [k, v] : m) keys.push_back(k);
    std::sort(keys.begin(), keys.end());
    for (auto& k : keys) rb_hash_aset(h, rstr(k), wrap_tensor(m.at(k)));
    return h;
}

void register_handles(VALUE ns) {
    handle_class = define_class("AotInductor::TensorHandle");
    rb_gc_register_mark_object(handle_class);
    XDEF(handle_class, "owned?", 0, 0, return flag(Owned<Handle>::get(self).owned););
    XDEF(handle_class, "close", 0, 0, return Owned<Handle>::close(self););
    // tensor_handle_to_tensor_pointer: the Tensor behind the handle (shares the TensorImpl).
    XSDEF(ns, "tensor_handle_to_tensor_pointer", 1, 1, return wrap_tensor(*ai::tensor_handle_to_tensor_pointer(handle(argv[0]))););
    // tensor_pointer_to_tensor_handle: borrowed handle of a Tensor kept by the Ruby handle.
    XSDEF(ns, "tensor_pointer_to_tensor_handle", 1, 1, {
        auto* t = new at::Tensor(jit::tensor_arg(argv[0]));
        VALUE obj = wrap_handle(ai::tensor_pointer_to_tensor_handle(t), true);
        return obj;
    });
    XSDEF(ns, "new_tensor_handle", 1, 1, return wrap_handle(ai::new_tensor_handle(at::Tensor(jit::tensor_arg(argv[0]))), true););
    XSDEF(ns, "delete_tensor_object", 1, 1, ai::delete_tensor_object(take(argv[0])); return Qnil;);
    XSDEF(ns, "noop_deleter", 1, 1, ai::noop_deleter(reinterpret_cast<void*>(handle(argv[0]))); return Qnil;);
    XSDEF(ns, "get_data_ptr_wrapper", 1, 1, {
        if (rb_typeddata_is_kind_of(argv[0], &Owned<ai::ConstantHandle>::type))
            return address(ai::get_data_ptr_wrapper(constant(argv[0])));
        return address(ai::get_data_ptr_wrapper(handle(argv[0])));
    });
    XSDEF(ns, "reinterpret_tensor_wrapper", 4, 4, {
        auto sizes = jit::ints(argv[1]);
        auto strides = jit::ints(argv[2]);
        TORCH_CHECK(sizes.size() == strides.size(), "sizes and strides differ in length");
        return wrap_handle(ai::reinterpret_tensor_wrapper(handle(argv[0]), static_cast<int64_t>(sizes.size()), sizes.data(),
                                                          strides.data(), i64(argv[3])), true);
    });
    XSDEF(ns, "steal_from_raw_handles_to_raii_handles", 1, 1, {
        std::vector<AtenTensorHandle> raw;
        for (long i = 0; i < RARRAY_LEN(argv[0]); ++i) raw.push_back(take(rb_ary_entry(argv[0], i)));
        auto result = ai::steal_from_raw_handles_to_raii_handles(raw.data(), raw.size());
        VALUE out = array();
        for (auto& r : result) push(out, Owned<ai::RAIIAtenTensorHandle>::create(raii_class, std::move(r)));
        return out;
    });
    XSDEF(ns, "unwrap_raii_handle_if_needed", 1, 1, {
        if (rb_typeddata_is_kind_of(argv[0], &Owned<ai::ConstantHandle>::type)) {
            ai::unwrap_raii_handle_if_needed(constant(argv[0]));
            return argv[0];
        }
        return wrap_handle(ai::unwrap_raii_handle_if_needed(raii(argv[0])), false, argv[0]);
    });
    XSDEF(ns, "wrap_with_raii_handle_if_needed", 1, 1, {
        // The ConstantHandle overload is deleted in the header.
        TORCH_CHECK(!rb_typeddata_is_kind_of(argv[0], &Owned<ai::ConstantHandle>::type),
                    "wrap_with_raii_handle_if_needed(const ConstantHandle&) is deleted");
        return Owned<ai::RAIIAtenTensorHandle>::create(raii_class, ai::wrap_with_raii_handle_if_needed(take(argv[0])));
    });
    XSDEF(ns, "temporary_reference", 1, 1, return argv[0];);

    raii_class = define_class("AotInductor::RAIIAtenTensorHandle");
    rb_gc_register_mark_object(raii_class);
    // RAIIAtenTensorHandle(), (AtenTensorHandle) taking ownership, (RAIIAtenTensorHandle&&).
    XSDEF(raii_class, "new", 0, 1, {
        if (argc == 0) return Owned<ai::RAIIAtenTensorHandle>::create(self);
        if (rb_typeddata_is_kind_of(argv[0], &Owned<ai::RAIIAtenTensorHandle>::type))
            return Owned<ai::RAIIAtenTensorHandle>::create(self, std::move(raii(argv[0])));
        return Owned<ai::RAIIAtenTensorHandle>::create(self, ai::RAIIAtenTensorHandle(take(argv[0])));
    });
    XDEF(raii_class, "assign", 1, 1, raii(self) = std::move(raii(argv[0])); return self;);
    define_members<ai::RAIIAtenTensorHandle>(raii_class);

    // MaybeOwningAtenTensorHandle was removed in LibTorch 2.15.0.

    constant_class = define_class("AotInductor::ConstantHandle");
    rb_gc_register_mark_object(constant_class);
    XSDEF(constant_class, "new", 0, 1, {
        if (argc == 0) return Owned<ai::ConstantHandle>::create(self);
        VALUE obj = Owned<ai::ConstantHandle>::create(self, handle(argv[0]));
        rb_iv_set(obj, "@source", argv[0]);
        return obj;
    });
    XDEF(constant_class, "tensor", 0, 0, return wrap_handle(constant(self).tensor(), false, self););
    define_members<ai::ConstantHandle>(constant_class);
}

// Declarations added in LibTorch 2.15.
void register_values(VALUE ns) {
    value_handle_class = define_class("AotInductor::IValueHandle");
    record_handle_class = define_class("AotInductor::RecordFunctionHandle");
    rb_gc_register_mark_object(value_handle_class);
    rb_gc_register_mark_object(record_handle_class);
    XSDEF(value_handle_class, "new", 1, 1, return Owned<ValueHandle>::create(self, ValueHandle(new_value_handle(argv[0]))););
    XDEF(value_handle_class, "value", 0, 0, return jit::wrap_ivalue(*reinterpret_cast<c10::IValue*>(value_handle(self))););
    rb_define_method(value_handle_class, "close", RUBY_METHOD_FUNC(Owned<ValueHandle>::close), 0);
    rb_define_method(record_handle_class, "close", RUBY_METHOD_FUNC(Owned<RecordHandle>::close), 0);
    XSDEF(ns, "delete_c10_value_object", 1, 1, ai::delete_c10_value_object(Owned<ValueHandle>::get(argv[0]).take()); return Qnil;);
    XSDEF(ns, "delete_record_function_object", 1, 1,
          ai::delete_record_function_object(Owned<RecordHandle>::get(argv[0]).take()); return Qnil;);

    // RAIIC10IValueHandle(), (C10IValueHandle) taking ownership, (RAIIC10IValueHandle&&).
    VALUE value = define_class("AotInductor::RAIIC10IValueHandle");
    using RaiiValue = ai::RAIIC10IValueHandle;
    XSDEF(value, "new", 0, 1, {
        if (argc == 0) return Owned<RaiiValue>::create(self);
        if (rb_typeddata_is_kind_of(argv[0], &Owned<RaiiValue>::type))
            return Owned<RaiiValue>::create(self, std::move(Owned<RaiiValue>::get(argv[0])));
        return Owned<RaiiValue>::create(self, RaiiValue(Owned<ValueHandle>::get(argv[0]).take()));
    });
    XDEF(value, "value", 0, 0, return jit::wrap_ivalue(*reinterpret_cast<c10::IValue*>(value_handle(self))););
    define_raii<RaiiValue, ValueHandle>(value, &value_handle_class);

    // RAIIAtenRecordFunctionHandle(), (handle), (&&), (name, kwargs), (name, kwargs, inputs); kwargs
    // (Hash or nil) and inputs (Array) hold IValueHandle or RAIIC10IValueHandle objects.
    VALUE record = define_class("AotInductor::RAIIAtenRecordFunctionHandle");
    using RaiiRecord = ai::RAIIAtenRecordFunctionHandle;
    XSDEF(record, "new", 0, 3, {
        if (argc == 0) return Owned<RaiiRecord>::create(self);
        if (argc == 1 && rb_typeddata_is_kind_of(argv[0], &Owned<RaiiRecord>::type))
            return Owned<RaiiRecord>::create(self, std::move(Owned<RaiiRecord>::get(argv[0])));
        if (argc == 1 && rb_typeddata_is_kind_of(argv[0], &Owned<RecordHandle>::type))
            return Owned<RaiiRecord>::create(self, RaiiRecord(Owned<RecordHandle>::get(argv[0]).take()));
        auto name = str(argv[0]);
        std::unordered_map<std::string, C10IValueHandle> kwargs;
        VALUE hash = XARG(1, Qnil);
        if (!NIL_P(hash)) {
            if (!RB_TYPE_P(hash, T_HASH)) throw Mismatch{};
            VALUE keys = rb_funcall(hash, rb_intern("keys"), 0);
            for (long i = 0; i < RARRAY_LEN(keys); ++i) {
                VALUE key = rb_ary_entry(keys, i);
                kwargs[SYMBOL_P(key) ? rb_id2name(SYM2ID(key)) : str(key)] = value_handle(rb_hash_aref(hash, key));
            }
        }
        auto map = NIL_P(hash) ? nullptr : reinterpret_cast<IValueMapHandle>(&kwargs);
        if (argc < 3) return Owned<RaiiRecord>::create(self, RaiiRecord(name.c_str(), map));
        if (!RB_TYPE_P(argv[2], T_ARRAY)) throw Mismatch{};
        std::vector<C10IValueHandle> inputs;
        for (long i = 0; i < RARRAY_LEN(argv[2]); ++i) inputs.push_back(value_handle(rb_ary_entry(argv[2], i)));
        return Owned<RaiiRecord>::create(self, RaiiRecord(name.c_str(), map, std::move(inputs)));
    });
    define_raii<RaiiRecord, RecordHandle>(record, &record_handle_class);

    // allocate_scratch_tensor(numel, dtype, device, raii): address of the data, 0 for numel = 0.
    XSDEF(ns, "allocate_scratch_tensor", 4, 4, {
        auto d = device(argv[2]);
        return address(ai::allocate_scratch_tensor<void*>(integer(argv[0]), static_cast<int32_t>(jit::dtype(argv[1])),
                                                          static_cast<int32_t>(d.type()), d.index(), raii(argv[3])));
    });
    // assert_size_stride(tensor, sizes, strides, op_name = nil[, dtype, dtype_name = nil])
    XSDEF(ns, "assert_size_stride", 3, 6, {
        auto h = handle(argv[0]);
        auto sizes = jit::ints(argv[1]);
        auto strides = jit::ints(argv[2]);
        TORCH_CHECK(sizes.size() == strides.size(), "sizes and strides differ in length");
        std::string op = argc > 3 && !NIL_P(argv[3]) ? str(argv[3]) : "";
        const char* name = argc > 3 && !NIL_P(argv[3]) ? op.c_str() : nullptr;
        std::string text = argc > 5 && !NIL_P(argv[5]) ? str(argv[5]) : "";
        with_lists(sizes, strides, [&](std::initializer_list<int64_t> a, std::initializer_list<int64_t> b) {
            if (argc > 4)
                ai::assert_size_stride(h, a, b, name, static_cast<int32_t>(jit::dtype(argv[4])), text.empty() ? nullptr : text.c_str());
            else
                ai::assert_size_stride(h, a, b, name);
        });
        return Qnil;
    });
    XSDEF(ns, "assert_alignment", 2, 3, {
        std::string op = argc > 2 && !NIL_P(argv[2]) ? str(argv[2]) : "";
        ai::assert_alignment(handle(argv[0]), size_arg(argv[1]), op.empty() ? nullptr : op.c_str());
        return Qnil;
    });
    // convert_to_c10_List<T>: T = int64_t, double (any Float) or bool.
    XSDEF(ns, "convert_to_c10_list", 1, 1, {
        VALUE a = argv[0];
        if (!RB_TYPE_P(a, T_ARRAY)) throw Mismatch{};
        auto n = RARRAY_LEN(a);
        bool floats = false, bools = n > 0;
        for (long i = 0; i < n; ++i) {
            VALUE x = rb_ary_entry(a, i);
            floats |= RB_FLOAT_TYPE_P(x);
            bools &= x == Qtrue || x == Qfalse;
        }
        if (bools) {
            auto v = std::make_unique<bool[]>(static_cast<size_t>(n));
            for (long i = 0; i < n; ++i) v[i] = RTEST(rb_ary_entry(a, i));
            return jit::wrap_ivalue(ai::convert_to_c10_List<bool>(v.get(), n));
        }
        if (floats) {
            std::vector<double> v;
            for (long i = 0; i < n; ++i) v.push_back(NUM2DBL(rb_to_float(rb_ary_entry(a, i))));
            return jit::wrap_ivalue(ai::convert_to_c10_List<double>(v.data(), n));
        }
        auto v = jit::ints(a);
        return jit::wrap_ivalue(ai::convert_to_c10_List<int64_t>(v.data(), n));
    });
    // The wrappers of pointer_to_optional_list<int64_t>: Borrowed views the wire buffer (int64_t),
    // Owned holds values converted from int32_t.
#define OPTIONAL_LIST(name, wire)                                                                              \
    {                                                                                                          \
        VALUE k = define_class("AotInductor::" #name);                                                         \
        struct Box {                                                                                           \
            std::vector<wire> buffer;                                                                          \
            ai::name<int64_t> ref;                                                                             \
        };                                                                                                     \
        using BoxH = Owned<std::unique_ptr<Box>>;                                                              \
        XSDEF(k, "new", 1, 1, {                                                                                \
            auto box = std::make_unique<Box>();                                                                \
            if (!NIL_P(argv[0]))                                                                               \
                for (auto i : jit::ints(argv[0])) box->buffer.push_back(static_cast<wire>(i));                 \
            wire* data = box->buffer.data();                                                                   \
            box->ref = ai::pointer_to_optional_list<int64_t>(NIL_P(argv[0]) ? nullptr : &data,                 \
                                                             static_cast<int64_t>(box->buffer.size()));        \
            return BoxH::create(self, std::move(box));                                                         \
        });                                                                                                    \
        XDEF(k, "to_optional_array_ref", 0, 0, {                                                               \
            c10::OptionalArrayRef<int64_t> r = BoxH::get(self)->ref;                                           \
            return r.has_value() ? jit::ints_value(*r) : Qnil;                                                 \
        });                                                                                                    \
        XDEF(k, "to_optional", 0, 0, {                                                                         \
            std::optional<c10::ArrayRef<int64_t>> r = BoxH::get(self)->ref;                                    \
            return r ? jit::ints_value(*r) : Qnil;                                                             \
        });                                                                                                    \
    }
    OPTIONAL_LIST(BorrowedOptionalArrayRef, int64_t)
    OPTIONAL_LIST(OwnedOptionalArrayRef, int32_t)
#undef OPTIONAL_LIST
    XSDEF(ns, "set_last_error", 1, 1, ai::set_last_error(str(argv[0]).c_str()); return Qnil;);
    XSDEF(ns, "get_last_error", 0, 0, return rstr(ai::get_last_error()););
    define_module("Csrc");
    define_module("Csrc::Shim");
    VALUE details = define_module("Csrc::Shim::Details");
    namespace sd = torch::csrc::shim::details;
    XSDEF(details, "set_torch_exception_what", 1, 1, sd::set_torch_exception_what(str(argv[0])); return Qnil;);
    XSDEF(details, "set_torch_exception_what_without_backtrace", 1, 1,
          sd::set_torch_exception_what_without_backtrace(str(argv[0])); return Qnil;);
    XSDEF(details, "get_torch_exception_what", 0, 0, return rstr(sd::get_torch_exception_what()););
    XSDEF(details, "get_torch_exception_what_without_backtrace", 0, 0,
          return rstr(sd::get_torch_exception_what_without_backtrace()););
}

// aoti_torch/utils.h conversions; Ruby Arrays stand for the C arrays.
void register_conversions(VALUE ns) {
    generator_handle_class = define_class("AotInductor::GeneratorHandle");
    rb_gc_register_mark_object(generator_handle_class);
    XSDEF(ns, "generator_pointer_to_generator_handle", 1, 1, {
        auto* g = new at::Generator(generator_arg(argv[0]));
        VALUE obj = Owned<std::unique_ptr<at::Generator>>::create(generator_handle_class, std::unique_ptr<at::Generator>(g));
        (void)ai::generator_pointer_to_generator_handle(g);
        return obj;
    });
    XSDEF(ns, "generator_handle_to_generator_pointer", 1, 1, {
        auto& g = Owned<std::unique_ptr<at::Generator>>::get(argv[0]);
        auto h = ai::generator_pointer_to_generator_handle(g.get());
        return wrap_generator(*ai::generator_handle_to_generator_pointer(h));
    });
    XSDEF(ns, "resolve_tensor_dispatch_flags", 1, 1, {
        if (NIL_P(argv[0])) return Qnil;  // const AtenTensorHandle* = nullptr
        return wrap_tensor(ai::resolve_tensor_dispatch_flags(handle(argv[0])));
    });
    XSDEF(ns, "resolve_tensor_list_dispatch_flags", 1, 1, {
        std::vector<AtenTensorHandle> raw;
        bool optional = false;
        for (long i = 0; i < RARRAY_LEN(argv[0]); ++i) {
            VALUE x = rb_ary_entry(argv[0], i);
            optional |= NIL_P(x);
            raw.push_back(NIL_P(x) ? nullptr : handle(x));
        }
        if (!optional) return jit::tensors_value(ai::resolve_tensor_list_dispatch_flags(raw.data(), static_cast<int64_t>(raw.size())));
        std::vector<const AtenTensorHandle*> ptrs;
        for (auto& h : raw) ptrs.push_back(h ? &h : nullptr);
        auto result = ai::resolve_tensor_list_dispatch_flags(ptrs.data(), static_cast<int64_t>(ptrs.size()));
        return list(result, [](const std::optional<at::Tensor>& t) { return t ? wrap_tensor(*t) : Qnil; });
    });
    XSDEF(ns, "assert_inf_and_nan", 2, 2, {
        auto t = jit::tensor_arg(argv[1]);
        ai::assert_inf_and_nan(str(argv[0]), t);
        return Qnil;
    });
    // pointer_to_optional(value_or_nil, as = nil): TensorHandle -> Tensor, GeneratorHandle ->
    // Generator, Integer/Float -> the same value or converted to :int64, :double or :bool.
    XSDEF(ns, "pointer_to_optional", 1, 2, {
        VALUE v = argv[0];
        if (rb_typeddata_is_kind_of(v, &Owned<Handle>::type)) {
            AtenTensorHandle h = handle(v);
            auto t = ai::pointer_to_optional<at::Tensor>(&h);
            return t ? wrap_tensor(*t) : Qnil;
        }
        if (rb_typeddata_is_kind_of(v, &Owned<std::unique_ptr<at::Generator>>::type)) {
            auto h = ai::generator_pointer_to_generator_handle(Owned<std::unique_ptr<at::Generator>>::get(v).get());
            auto g = ai::pointer_to_optional<at::Generator>(&h);
            return g ? wrap_generator(*g) : Qnil;
        }
        if (NIL_P(v)) {
            int64_t* none = nullptr;
            return ai::pointer_to_optional(none) ? Qtrue : Qnil;
        }
        VALUE as = argc == 2 ? argv[1] : Qnil;
        if (RB_FLOAT_TYPE_P(v)) {
            double x = NUM2DBL(v);
            if (is_symbol(as, "int64")) return rint(*ai::pointer_to_optional<int64_t>(&x));
            return DBL2NUM(*ai::pointer_to_optional(&x));
        }
        int64_t x = integer(v);
        if (is_symbol(as, "double")) return DBL2NUM(*ai::pointer_to_optional<double>(&x));
        if (is_symbol(as, "bool")) return flag(*ai::pointer_to_optional<bool>(&x));
        return rint(*ai::pointer_to_optional(&x));
    });
    // pointer_to_optional_device([device_type_index] or nil, device_index)
    XSDEF(ns, "pointer_to_optional_device", 2, 2, {
        int32_t type = 0;
        int32_t* p = nullptr;
        if (!NIL_P(argv[0])) {
            type = static_cast<int32_t>(RB_INTEGER_TYPE_P(argv[0]) ? integer(argv[0]) : static_cast<int64_t>(device_type(argv[0])));
            p = &type;
        }
        auto d = ai::pointer_to_optional_device(p, static_cast<int32_t>(integer(argv[1])));
        return d ? wrap_device(*d) : Qnil;
    });
    // pointer_to_list(array, as = nil): TensorHandles -> Tensors (nil entries -> optional tensors),
    // numbers -> ArrayRef<T> (as = nil) or vector<T> converted to :int64, :double or :bool;
    // as: :bool_array reads int32 values into std::array<bool, N> (N = 1..4).
    XSDEF(ns, "pointer_to_list", 1, 2, {
        VALUE a = argv[0];
        if (!RB_TYPE_P(a, T_ARRAY)) throw Mismatch{};
        auto n = RARRAY_LEN(a);
        VALUE as = argc == 2 ? argv[1] : Qnil;
        bool handles = false, nils = false;
        for (long i = 0; i < n; ++i) {
            VALUE x = rb_ary_entry(a, i);
            nils |= NIL_P(x);
            handles |= !NIL_P(x) && !RB_INTEGER_TYPE_P(x) && !RB_FLOAT_TYPE_P(x) && x != Qtrue && x != Qfalse;
        }
        if (handles || (nils && NIL_P(as))) {
            std::vector<AtenTensorHandle> raw;
            for (long i = 0; i < n; ++i) raw.push_back(NIL_P(rb_ary_entry(a, i)) ? nullptr : handle(rb_ary_entry(a, i)));
            if (!nils) return jit::tensors_value(ai::pointer_to_list<at::Tensor>(const_cast<const AtenTensorHandle*>(raw.data()), n));
            std::vector<const AtenTensorHandle*> ptrs;
            for (auto& h : raw) ptrs.push_back(h ? &h : nullptr);
            auto r = ai::pointer_to_list<std::optional<at::Tensor>>(ptrs.data(), n);
            return list(r, [](const std::optional<at::Tensor>& t) { return t ? wrap_tensor(*t) : Qnil; });
        }
        if (is_symbol(as, "bool_array")) {
            std::vector<int32_t> v;
            for (long i = 0; i < n; ++i) v.push_back(static_cast<int32_t>(integer(rb_ary_entry(a, i))));
            VALUE out = array();
            auto emit = [&](auto arr) { for (bool b : arr) push(out, flag(b)); };
            switch (n) {
                case 1: emit(ai::pointer_to_list<1>(v.data())); break;
                case 2: emit(ai::pointer_to_list<2>(v.data())); break;
                case 3: emit(ai::pointer_to_list<3>(v.data())); break;
                case 4: emit(ai::pointer_to_list<4>(v.data())); break;
                default: TORCH_CHECK(false, "std::array<bool, N> is bound for N = 1..4");
            }
            return out;
        }
        bool floats = false;
        for (long i = 0; i < n; ++i) floats |= RB_FLOAT_TYPE_P(rb_ary_entry(a, i));
        if (floats) {
            std::vector<double> v;
            for (long i = 0; i < n; ++i) v.push_back(NUM2DBL(rb_to_float(rb_ary_entry(a, i))));
            if (is_symbol(as, "int64")) return jit::ints_value(ai::pointer_to_list<int64_t>(v.data(), n));
            VALUE out = array();
            for (double x : ai::pointer_to_list(v.data(), n)) push(out, DBL2NUM(x));
            return out;
        }
        std::vector<int64_t> v;
        for (long i = 0; i < n; ++i) v.push_back(integer(rb_ary_entry(a, i)));
        if (is_symbol(as, "double")) {
            VALUE out = array();
            for (double x : ai::pointer_to_list<double>(v.data(), n)) push(out, DBL2NUM(x));
            return out;
        }
        if (is_symbol(as, "bool")) {
            VALUE out = array();
            for (bool x : ai::pointer_to_list<bool>(v.data(), n)) push(out, flag(x));
            return out;
        }
        return jit::ints_value(ai::pointer_to_list(v.data(), n));
    });
    // pointer_to_optional_list(array_or_nil): optional ArrayRef of int64 values.
    XSDEF(ns, "pointer_to_optional_list", 1, 1, {
        if (NIL_P(argv[0])) {
            int64_t** none = nullptr;
            c10::OptionalArrayRef<int64_t> r = ai::pointer_to_optional_list<int64_t>(none, 0);
            return r.has_value() ? Qtrue : Qnil;
        }
        auto v = jit::ints(argv[0]);
        int64_t* data = v.data();
        c10::OptionalArrayRef<int64_t> r = ai::pointer_to_optional_list<int64_t>(&data, static_cast<int64_t>(v.size()));
        return r.has_value() ? jit::ints_value(std::vector<int64_t>(r->begin(), r->end())) : Qnil;
    });
    // DynamicArgType values: 0..5 or :tensor_type, :list_tensor_type, ...
    XSDEF(ns, "is_tensor_type", 1, 1, {
        int t;
        if (SYMBOL_P(argv[0])) {
            const char* names[] = {"tensor_type", "list_tensor_type", "list_optional_tensor_type", "int_type",
                                   "list_int_type", "none_type"};
            std::string n = rb_id2name(SYM2ID(argv[0]));
            t = -1;
            for (int i = 0; i < 6; ++i) if (n == names[i]) t = i;
            TORCH_CHECK(t >= 0, "Unknown DynamicArgType: ", n);
        } else {
            t = static_cast<int>(integer(argv[0]));
        }
        return flag(ai::isTensorType(static_cast<ai::DynamicArgType>(t)));
    });

    executor_class = define_class("AotInductor::ProxyExecutor");
    rb_gc_register_mark_object(executor_class);
    rb_define_alloc_func(executor_class, +[](VALUE klass) {
        return checked([&] { return Owned<ExecutorP>::create(klass, ExecutorP()); });
    });
    XDEF(executor_class, "initialize", 0, 0, {
        TORCH_CHECK(rb_obj_class(self) != executor_class, "ProxyExecutor is abstract: subclass it in Ruby");
        auto e = std::make_unique<RubyExecutor>();
        e->self = self;
        Owned<ExecutorP>::get(self) = std::move(e);
        return self;
    });
    // invoke(extern_node_index, ints, tensors): the C++ virtual call_function.
    XDEF(executor_class, "invoke", 3, 3, {
        auto& e = Owned<ExecutorP>::get(self);
        TORCH_CHECK(e, "Closed ProxyExecutor");
        auto ints = jit::ints(argv[1]);
        std::vector<AtenTensorHandle> t;
        for (long i = 0; i < RARRAY_LEN(argv[2]); ++i) t.push_back(handle(rb_ary_entry(argv[2], i)));
        e->call_function(static_cast<int>(integer(argv[0])), static_cast<int>(ints.size()), ints.data(),
                         static_cast<int>(t.size()), t.data());
        return Qnil;
    });
    // The base method (an empty map); the C++ virtual calls a method of a Ruby subclass only for call_function.
    XDEF(executor_class, "get_custom_objs", 0, 0, {
        auto& e = Owned<ExecutorP>::get(self);
        TORCH_CHECK(e, "Closed ProxyExecutor");
        return ivalue_map_value(e->get_custom_objs());
    });
    rb_define_method(executor_class, "close", RUBY_METHOD_FUNC(Owned<ExecutorP>::close), 0);
}

void register_runners(VALUE mod) {
    VALUE ns = rb_define_module_under(mod, "Inductor");
    runner_class = define_class("Inductor::AOTIModelContainerRunner");
    rb_gc_register_mark_object(runner_class);
    VALUE cpu = define_class("Inductor::AOTIModelContainerRunnerCpu", runner_class);
    // AOTIModelContainerRunnerCpu(model_so_path, num_models = 1, run_single_threaded = false) or, with
    // external weights (Hash name => Tensor, kept by the runner), (model_so_path, num_models, constants).
    XSDEF(cpu, "new", 1, 3, {
        auto path = jit::path_arg(argv[0]);
        size_t n = argc > 1 ? size_arg(argv[1]) : 1;
        if (argc > 2 && RB_TYPE_P(argv[2], T_HASH)) {
            auto map = tensor_map(argv[2]);
            RunnerP r = std::make_unique<ind::AOTIModelContainerRunnerCpu>(path, n, map);
            VALUE obj = Owned<RunnerP>::create(self, std::move(r));
            rb_iv_set(obj, "@constants", argv[2]);
            return obj;
        }
        bool single = argc > 2 && RTEST(argv[2]);
        RunnerP r = std::make_unique<ind::AOTIModelContainerRunnerCpu>(path, n, single);
        return Owned<RunnerP>::create(self, std::move(r));
    });
    VALUE k = runner_class;
    XDEF(k, "run", 1, 1, return jit::tensors_value(runner(self).run(jit::tensors(argv[0]))););
    XDEF(k, "boxed_run", 1, 1, {
        auto inputs = jit::tensors(argv[0]);
        rb_ary_clear(argv[0]);  // the inputs are moved and released by the model
        return jit::tensors_value(runner(self).boxed_run(std::move(inputs)));
    });
    XDEF(k, "get_constant_names_to_original_fqns", 0, 0, {
        VALUE h = rb_hash_new();
        for (auto& [a, b] : runner(self).getConstantNamesToOriginalFQNs()) rb_hash_aset(h, rstr(a), rstr(b));
        return h;
    });
    XDEF(k, "get_constant_names_to_dtypes", 0, 0, {
        VALUE h = rb_hash_new();
        for (auto& [a, b] : runner(self).getConstantNamesToDtypes()) rb_hash_aset(h, rstr(a), INT2NUM(b));
        return h;
    });
    XDEF(k, "extract_constants_map", 1, 1, return tensor_map_value(runner(self).extract_constants_map(RTEST(argv[0]))););
    // update_constant_buffer(Hash name => Tensor, use_inactive, validate_full_updates, user_managed = false).
    // pointers: true uses the TensorConstantMap (name => at::Tensor*) overload.
    XDEF(k, "update_constant_buffer", 3, 5, {
        auto map = tensor_map(argv[0]);
        bool user = argc > 3 && RTEST(argv[3]);
        if (argc == 5 && RTEST(argv[4])) {
            ind::TensorConstantMap ptrs;
            for (auto& [name, t] : map) ptrs.emplace(name, &t);
            runner(self).update_constant_buffer(ptrs, RTEST(argv[1]), RTEST(argv[2]), user);
        } else {
            runner(self).update_constant_buffer(map, RTEST(argv[1]), RTEST(argv[2]), user);
        }
        rb_iv_set(self, "@constants", argv[0]);
        return Qnil;
    });
    XDEF(k, "update_inactive_constant_buffer", 1, 1, {
        auto map = tensor_map(argv[0]);
        ind::TensorConstantMap ptrs;
        for (auto& [name, t] : map) ptrs.emplace(name, &t);
        runner(self).update_inactive_constant_buffer(ptrs);
        rb_iv_set(self, "@inactive_constants", argv[0]);
        return Qnil;
    });
    // update_constant_buffer_from_cpu(Hash, use_inactive, validate_full_updates, pointers = false)
    XDEF(k, "update_constant_buffer_from_cpu", 3, 4, {
        auto map = tensor_map(argv[0]);
        if (argc == 4 && RTEST(argv[3])) {
            ind::TensorConstantMap ptrs;
            for (auto& [name, t] : map) ptrs.emplace(name, &t);
            runner(self).update_constant_buffer_from_cpu(ptrs, RTEST(argv[1]), RTEST(argv[2]));
        } else {
            runner(self).update_constant_buffer_from_cpu(map, RTEST(argv[1]), RTEST(argv[2]));
        }
        return Qnil;
    });
    XDEF(k, "update_constant_buffer_from_blob", 1, 1, runner(self).update_constant_buffer_from_blob(jit::path_arg(argv[0])); return Qnil;);
    XDEF(k, "did_call_load_constants", 0, 0, return flag(runner(self).did_call_load_constants()););
    XDEF(k, "set_use_stream_affinity", 1, 1, runner(self).set_use_stream_affinity(RTEST(argv[0])); return Qnil;);
    // The stream handle is an address used only as a key.
    XDEF(k, "get_stream_affinity_model_index_for_testing", 1, 1,
         return rint(runner(self).get_stream_affinity_model_index_for_testing(reinterpret_cast<void*>(NUM2ULL(argv[0])))););
    XDEF(k, "get_custom_objs", 0, 0, return ivalue_map_value(runner(self).get_custom_objs()););
    // set_observer(observer): a Ruby subclass of AOTIModelContainerObserver; once per runner, nil is ignored.
    XDEF(k, "set_observer", 1, 1, {
        if (NIL_P(argv[0])) {
            runner(self).set_observer(nullptr);
            return Qnil;
        }
        Owned<ObserverTag>::get(argv[0]);
        runner(self).set_observer(std::make_shared<RubyObserver>(argv[0]));
        return Qnil;
    });
    observer_class = define_class("Inductor::AOTIModelContainerObserver");
    rb_gc_register_mark_object(observer_class);
    rb_define_alloc_func(observer_class, +[](VALUE klass) { return checked([&] { return Owned<ObserverTag>::create(klass); }); });
#define OBSERVER(name, n) \
    XDEF(observer_class, name, n, n, C10_THROW_ERROR(NotImplementedError, "AOTIModelContainerObserver subclass does not define " name);)
    OBSERVER("on_begin", 2);
    OBSERVER("on_end", 3);
#undef OBSERVER
    rb_define_method(observer_class, "close", RUBY_METHOD_FUNC(Owned<ObserverTag>::close), 0);  // ~AOTIModelContainerObserver
    XDEF(k, "run_const_fold", 1, 1, runner(self).run_const_fold(RTEST(argv[0])); return Qnil;);
    XDEF(k, "swap_constant_buffer", 0, 0, runner(self).swap_constant_buffer(); return Qnil;);
    XDEF(k, "free_inactive_constant_buffer", 0, 0, runner(self).free_inactive_constant_buffer(); return Qnil;);
    XDEF(k, "get_call_spec", 0, 0, return jit::strings_value(runner(self).get_call_spec()););
    rb_define_method(k, "close", RUBY_METHOD_FUNC(Owned<RunnerP>::close), 0);

    XSDEF(ns, "get_aoti_model_runner_registry", 0, 0, {
        std::vector<std::string> keys;
        for (auto& [name, f] : ind::getAOTIModelRunnerRegistry()) keys.push_back(name);
        std::sort(keys.begin(), keys.end());
        return jit::strings_value(keys);
    });
    // RegisterAOTIModelRunner.new(device_name) { |path, num_models, device_str, bin_dir, single| runner }
    VALUE reg = define_class("Inductor::RegisterAOTIModelRunner");
    XSDEF(reg, "new", 1, 1, {
        VALUE block = rb_block_proc();
        rb_gc_register_mark_object(block);
        auto name = str(argv[0]);
        factories()[name] = block;
        ind::RegisterAOTIModelRunner registration(name, &ruby_factory);
        return Owned<std::string>::create(self, name);
    });
    // Creates a runner through the registry (as AOTIModelPackageLoader does).
    XSDEF(ns, "create_runner", 3, 5, {
        auto& registry = ind::getAOTIModelRunnerRegistry();
        auto device_str = str(argv[2]);
        auto found = registry.find(c10::DeviceTypeName(c10::Device(device_str).type(), true));
        TORCH_CHECK(found != registry.end(), "Unsupported device ", device_str);
        auto r = found->second(jit::path_arg(argv[0]), size_arg(argv[1]), device_str, argc > 3 ? str(argv[3]) : "",
                               argc > 4 && RTEST(argv[4]));
        return Owned<RunnerP>::create(runner_class, std::move(r));
    });
}
}  // namespace

void register_aoti(VALUE mod) {
    VALUE ns = rb_define_module_under(mod, "AotInductor");
    register_handles(ns);
    register_values(ns);
    register_conversions(ns);
    register_runners(mod);
}
}  // namespace ext
}  // namespace rbtorch
