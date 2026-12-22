// Hand-written bindings of stage 1.4 (batches 8 and 9): operators, destructors, templates,
// callbacks and declarations whose arguments need a Ruby-specific form.
// Included at the end of simple.cpp, so the conversions of the generated bindings are available.
// tools/aten_rest.py assigns every declaration ID to one of these methods.
#include <ATen/ExpandUtils.h>
#include <ATen/Parallel.h>
#include <ATen/ParallelFuture.h>
#include <ATen/ThreadLocalState.h>
#include <ATen/TensorIndexing.h>
#include <ATen/TensorAccessor.h>
#include <ATen/WrapDimUtilsMulti.h>
#include <ATen/core/MT19937RNGEngine.h>
#include <ATen/core/PhiloxRNGEngine.h>
#include <ATen/core/Range.h>
#include <ATen/detail/AcceleratorHooksInterface.h>
#include <ATen/FuncTorchTLS.h>
#include <ATen/core/function_schema.h>
#include <ATen/DeviceAccelerator.h>
#include <condition_variable>
#include <sstream>
#include <torch/csrc/autograd/function.h>
#include <ruby/thread.h>

extern "C" int ruby_thread_has_gvl_p();

namespace rbtorch {
namespace simple {

template <class F>
VALUE run(F body) {
    return checked([&]() -> VALUE { return body(); });
}
template <class T>
std::string streamed(const T& value) {
    std::ostringstream text;
    text << value;
    return text.str();
}
VALUE text_value(const std::string& value) { return ruby_string(value); }

// ---------------------------------------------------------------------------------------------
// Callbacks that LibTorch may run outside a Ruby thread are queued under a mutex and run by
// RbTorchAI.poll_callbacks in the calling Ruby thread (KNOWLEDGE.md, rule on registry events).
struct Deferred {
    VALUE proc;
    std::vector<c10::IValue> arguments;
    bool release;
};
std::mutex deferred_lock;
std::vector<Deferred> deferred_queue;
VALUE deferred_procs = Qnil;  // Hash proc => number of pending uses; keeps procs alive.

void keep_proc(VALUE proc) {
    VALUE count = rb_hash_lookup2(deferred_procs, proc, INT2FIX(0));
    rb_hash_aset(deferred_procs, proc, INT2FIX(FIX2INT(count) + 1));
}
void release_proc(VALUE proc) {
    VALUE count = rb_hash_lookup2(deferred_procs, proc, INT2FIX(0));
    if (FIX2INT(count) <= 1) rb_hash_delete(deferred_procs, proc);
    else rb_hash_aset(deferred_procs, proc, INT2FIX(FIX2INT(count) - 1));
}
void defer(VALUE proc, std::vector<c10::IValue> arguments, bool release) {
    std::lock_guard<std::mutex> guard(deferred_lock);
    deferred_queue.push_back({proc, std::move(arguments), release});
}
// Argument conversion for the TensorMaker setters in blob.hpp.
c10::Allocator* allocator_argument(VALUE value) { return Owned<c10::Allocator*>::get(value); }
at::TensorOptions options_argument(VALUE value) { return In<at::TensorOptions>(value).get(); }
at::Device device_argument(VALUE value) { return In<at::Device>(value).get(); }
VALUE poll_callbacks(VALUE) {
    std::vector<Deferred> pending;
    {
        std::lock_guard<std::mutex> guard(deferred_lock);
        pending.swap(deferred_queue);
    }
    for (auto& item : pending) {
        VALUE args = rb_ary_new();
        for (const auto& value : item.arguments) rb_ary_push(args, unpack(value));
        rb_funcallv(item.proc, rb_intern("call"), RARRAY_LENINT(args), RARRAY_CONST_PTR(args));
        if (item.release) release_proc(item.proc);
    }
    return LONG2NUM(static_cast<long>(pending.size()));
}

// ---------------------------------------------------------------------------------------------
// RecordFunctionCallback stores plain function pointers: each of 16 slots has its own pair.
// The callbacks record a Hash per event; RbTorchAI.poll_callbacks passes it to the Ruby proc.
constexpr int callback_slots = 16;
VALUE callback_procs = Qnil;  // Array of [start, end] pairs per slot.
std::atomic<int> next_slot{0};

c10::IValue event(const at::RecordFunction& fn, bool start) {
    c10::impl::GenericDict dict(c10::StringType::get(), c10::AnyType::get());
    dict.insert("phase", std::string(start ? "start" : "end"));
    dict.insert("name", std::string(fn.name()));
    dict.insert("scope", std::string(Names<at::RecordScope>::names[static_cast<int>(fn.scope())]));
    dict.insert("seq_nr", fn.seqNr());
    dict.insert("thread_id", static_cast<int64_t>(fn.threadId()));
    dict.insert("handle", static_cast<int64_t>(fn.handle()));
    auto list = [](auto&& values) {
        c10::impl::GenericList out(c10::AnyType::get());
        for (const auto& v : values) out.push_back(v);
        return out;
    };
    if (fn.needsInputs()) dict.insert("inputs", list(fn.inputs()));
    if (fn.needsOutputs()) dict.insert("outputs", list(fn.outputs()));
    return dict;
}
// Copies of the procs for LibTorch threads, which must not call the Ruby API; callback_procs
// keeps them alive. A slot is written once, before its callback can be registered.
VALUE slot_values[callback_slots][2];
VALUE slot_proc(int slot, int index) { return slot_values[slot][index]; }
template <int I>
std::unique_ptr<at::ObserverContext> start_callback(const at::RecordFunction& fn) {
    if (!NIL_P(slot_proc(I, 0))) defer(slot_proc(I, 0), {event(fn, true)}, false);
    return nullptr;
}
template <int I>
void end_callback(const at::RecordFunction& fn, at::ObserverContext*) {
    if (!NIL_P(slot_proc(I, 1))) defer(slot_proc(I, 1), {event(fn, false)}, false);
}
using StartFn = at::RecordFunctionCallback::StartCallback;
using EndFn = at::RecordFunctionCallback::EndCallback;
template <int... I>
std::array<std::pair<StartFn, EndFn>, sizeof...(I)> slot_table(std::integer_sequence<int, I...>) {
    return {std::make_pair(&start_callback<I>, &end_callback<I>)...};
}
const auto callback_table = slot_table(std::make_integer_sequence<int, callback_slots>{});

int slot_of(StartFn fn) {
    for (int i = 0; i < callback_slots; ++i)
        if (callback_table[i].first == fn) return i;
    return -1;
}
int slot_of_end(EndFn fn) {
    for (int i = 0; i < callback_slots; ++i)
        if (callback_table[i].second == fn) return i;
    return -1;
}
// RecordFunctionCallback.new(start_proc, end_proc): procs receive event Hashes from poll_callbacks.
VALUE callback_new(VALUE, VALUE start, VALUE finish) {
    return run([&] {
        int slot = next_slot.fetch_add(1);
        TORCH_CHECK(slot < callback_slots, "At most ", callback_slots, " RecordFunctionCallback objects per process");
        rb_ary_store(callback_procs, slot, rb_ary_new_from_args(2, start, finish));
        slot_values[slot][0] = start;
        slot_values[slot][1] = finish;
        return wrap_owned(at::RecordFunctionCallback(callback_table[slot].first, callback_table[slot].second));
    });
}
VALUE callback_start(VALUE self) {
    return run([&] {
        int slot = slot_of(object<at::RecordFunctionCallback>(self).start());
        return slot < 0 ? Qnil : slot_proc(slot, 0);
    });
}
VALUE callback_end(VALUE self) {
    return run([&] {
        int slot = slot_of_end(object<at::RecordFunctionCallback>(self).end());
        return slot < 0 ? Qnil : slot_proc(slot, 1);
    });
}

// ---------------------------------------------------------------------------------------------
// Objects without generated bindings.
template <class T>
VALUE define_extra(VALUE mod, const char* path) {
    object_class<T> = define_object<T>(mod, path);
    rb_global_variable(&object_class<T>);
    return object_class<T>;
}

VALUE entry_new(VALUE, VALUE callback, VALUE handle) {
    return run([&] {
        return wrap_owned(at::RecordFunctionCallbacksEntry(object<at::RecordFunctionCallback>(callback),
                                                           In<uint64_t>(handle).get()));
    });
}
VALUE entry_handle(VALUE self) { return run([&] { return ULL2NUM(object<at::RecordFunctionCallbacksEntry>(self).handle_); }); }
VALUE entry_enabled(VALUE self) { return run([&] { return object<at::RecordFunctionCallbacksEntry>(self).enabled_ ? Qtrue : Qfalse; }); }

// InferExpandGeometryResult<DimVector>: sizes and strides of an expanded view.
using Geometry = at::InferExpandGeometryResult<at::DimVector>;
VALUE geometry_new(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 1, 2);
    return run([&] {
        if (argc == 1) return wrap_owned(Geometry(In<size_t>(argv[0]).get()));
        List<int64_t> sizes(argv[0]);
        return wrap_owned(Geometry(sizes.get(), In<size_t>(argv[1]).get()));
    });
}
VALUE geometry_sizes(VALUE self) { return run([&] { return Out{self, 0, nullptr}(object<Geometry>(self).sizes); }); }
VALUE geometry_strides(VALUE self) { return run([&] { return Out{self, 0, nullptr}(object<Geometry>(self).strides); }); }
VALUE infer_expand_dimvector(VALUE, VALUE sizes, VALUE strides, VALUE target) {
    return run([&] {
        return wrap_owned(at::inferExpandGeometry_dimvector(List<int64_t>(sizes).get(), List<int64_t>(strides).get(),
                                                            List<int64_t>(target).get()));
    });
}

// mt19937 state as a Hash, CPUGeneratorImpl engine as MT19937Engine.
VALUE engine_data(VALUE self) {
    return run([&] {
        auto pod = object<at::mt19937_engine>(self).data();
        VALUE state = rb_ary_new();
        for (auto word : pod.state_) rb_ary_push(state, ULONG2NUM(word));
        VALUE hash = rb_hash_new();
        rb_hash_aset(hash, ID2SYM(rb_intern("seed")), ULL2NUM(pod.seed_));
        rb_hash_aset(hash, ID2SYM(rb_intern("left")), INT2NUM(pod.left_));
        rb_hash_aset(hash, ID2SYM(rb_intern("seeded")), pod.seeded_ ? Qtrue : Qfalse);
        rb_hash_aset(hash, ID2SYM(rb_intern("next")), UINT2NUM(pod.next_));
        rb_hash_aset(hash, ID2SYM(rb_intern("state")), state);
        return hash;
    });
}
VALUE engine_set_data(VALUE self, VALUE hash) {
    return run([&] {
        Check_Type(hash, T_HASH);
        at::mt19937_data_pod pod;
        auto field = [&](const char* name) { return rb_hash_fetch(hash, ID2SYM(rb_intern(name))); };
        pod.seed_ = In<uint64_t>(field("seed")).get();
        pod.left_ = In<int>(field("left")).get();
        pod.seeded_ = In<bool>(field("seeded")).get();
        pod.next_ = In<uint32_t>(field("next")).get();
        VALUE state = field("state");
        Check_Type(state, T_ARRAY);
        TORCH_CHECK(RARRAY_LEN(state) == static_cast<long>(pod.state_.size()), "state needs ", pod.state_.size(), " words");
        for (size_t i = 0; i < pod.state_.size(); ++i) pod.state_[i] = In<uint32_t>(rb_ary_entry(state, i)).get();
        object<at::mt19937_engine>(self).set_data(pod);
        return Qnil;
    });
}
VALUE engine_call(VALUE self) { return run([&] { return UINT2NUM(object<at::mt19937_engine>(self)()); }); }
VALUE generator_engine(VALUE self) { return run([&] { return wrap_owned(object<at::CPUGeneratorImpl>(self).engine()); }); }
VALUE generator_set_engine(VALUE self, VALUE engine) {
    return run([&] { object<at::CPUGeneratorImpl>(self).set_engine(object<at::mt19937_engine>(engine)); return Qnil; });
}

// ---------------------------------------------------------------------------------------------
// Operators. Copyable classes copy in assign; move-only classes move, like their operator=.
template <class T>
VALUE assign_copy(VALUE self, VALUE other) {
    return run([&] { object<T>(self) = object<T>(other); return self; });
}
template <class T>
VALUE assign_move(VALUE self, VALUE other) {
    return run([&] { object<T>(self) = std::move(object<T>(other)); return self; });
}
template <class T>
VALUE equal_objects(VALUE self, VALUE other) {
    return run([&]() -> VALUE {
        if (!rb_obj_is_kind_of(other, object_class<T>)) return Qfalse;
        return object<T>(self) == object<T>(other) ? Qtrue : Qfalse;
    });
}
template <class T>
VALUE different_objects(VALUE self, VALUE other) {
    return run([&]() -> VALUE {
        if (!rb_obj_is_kind_of(other, object_class<T>)) return Qtrue;
        return object<T>(self) != object<T>(other) ? Qtrue : Qfalse;
    });
}
// at::operator<<(std::ostream&, const at::Range&) is not exported by libtorch_cpu: same format as
// aten/src/ATen/core/Range.cpp in LibTorch 2.8.0.
VALUE range_to_s(VALUE self) {
    return run([&] {
        const auto& range = object<at::Range>(self);
        std::ostringstream out;
        out << "Range[" << range.begin << ", " << range.end << "]";
        return text_value(out.str());
    });
}
template <class T>
VALUE streamed_object(VALUE self) { return run([&] { return text_value(streamed(object<T>(self))); }); }
VALUE tensor_result(const at::TensorBase& value) { return value.defined() ? wrap_tensor(at::Tensor(value)) : Qnil; }

VALUE optional_ref_deref(VALUE self) { return run([&] { return tensor_result(*object<at::OptionalTensorRef>(self)); }); }
VALUE optional_ref_bool(VALUE self) { return run([&] { return bool(object<at::OptionalTensorRef>(self)) ? Qtrue : Qfalse; }); }
VALUE optional_ref_assign(VALUE self, VALUE other) {
    return run([&] { object<at::OptionalTensorRef>(self) = at::OptionalTensorRef(object<at::OptionalTensorRef>(other)); return self; });
}
VALUE tensor_ref_deref(VALUE self) { return run([&] { return tensor_result(*object<at::TensorRef>(self)); }); }
VALUE tensor_arg_deref(VALUE self) { return run([&] { return tensor_result(*object<at::TensorArg>(self)); }); }
VALUE geometry_arg_deref(VALUE self) {
    return run([&] { return wrap_borrowed(const_cast<at::TensorGeometry&>(*object<at::TensorGeometryArg>(self)), self); });
}
VALUE opaque_deref(VALUE self) {
    return run([&] { return wrap_borrowed(*object<at::internal::OpaqueOptionalTensorRef>(self), self); });
}
using SplitIterator = at::SplitUntil32Bit::iterator;
VALUE split_deref(VALUE self) {
    return run([&] { return wrap_borrowed(*object<SplitIterator>(self), self); });
}
VALUE split_increment(VALUE self) { return run([&] { ++object<SplitIterator>(self); return self; }); }
VALUE range_divide(VALUE self, VALUE divisor) {
    return run([&] { return wrap_owned(object<at::Range>(self) / In<int64_t>(divisor).get()); });
}

// Tensor: compound assignment calls the in-place operator and returns the receiver.
template <int Op>
VALUE tensor_compound(VALUE self, VALUE other) {
    return run([&] {
        auto& t = In<at::Tensor>(self).get();
        bool scalar = !rb_typeddata_is_kind_of(other, &type_descriptor);
        if constexpr (Op == 0) scalar ? t += In<at::Scalar>(other).get() : t += In<at::Tensor>(other).get();
        if constexpr (Op == 1) scalar ? t -= In<at::Scalar>(other).get() : t -= In<at::Tensor>(other).get();
        if constexpr (Op == 2) scalar ? t *= In<at::Scalar>(other).get() : t *= In<at::Tensor>(other).get();
        if constexpr (Op == 3) scalar ? t /= In<at::Scalar>(other).get() : t /= In<at::Tensor>(other).get();
        if constexpr (Op == 4) t &= In<at::Tensor>(other).get();
        if constexpr (Op == 5) t |= In<at::Tensor>(other).get();
        if constexpr (Op == 6) t ^= In<at::Tensor>(other).get();
        return self;
    });
}
// operator=(...) & rebinds the handle; operator=(...) && writes values into the referenced tensor.
VALUE tensor_assign(VALUE self, VALUE other) {
    return run([&] { In<at::Tensor>(self).get() = In<at::Tensor>(other).get(); return self; });
}
VALUE tensor_assign_values(VALUE self, VALUE other) {
    return run([&] {
        at::Tensor target = In<at::Tensor>(self).get();
        if (rb_typeddata_is_kind_of(other, &type_descriptor)) std::move(target) = In<at::Tensor>(other).get();
        else std::move(target) = In<at::Scalar>(other).get();
        return self;
    });
}
VALUE tensor_close(VALUE self) { return run([&] { In<at::Tensor>(self).get() = at::Tensor(); return Qnil; }); }
VALUE tensor_move(VALUE, VALUE other) {
    return run([&] { return wrap_tensor(at::Tensor(std::move(In<at::Tensor>(other).get()))); });
}
template <class Holder>
VALUE enum_stream(VALUE, VALUE value) {
    return run([&] { return text_value(streamed(Holder(value).get())); });
}
VALUE indices_stream(VALUE, VALUE list) {
    return run([&] {
        auto indices = Objects<at::indexing::TensorIndex>(list).value;
        return text_value(streamed(indices));
    });
}
VALUE type_options(VALUE self) { return run([&] { return Out{self, 0, nullptr}(at::TensorOptions(object<at::DeprecatedTypeProperties>(self))); }); }
VALUE operator_name(VALUE self) {
    return run([&]() -> VALUE {
        auto name = object<at::RecordFunction>(self).operator_name();
        return name ? Owned<c10::OperatorName>::create(rb_path2class("RbTorchAI::C10::OperatorName"), *name) : Qnil;
    });
}
VALUE operator_schema(VALUE self) {
    return run([&]() -> VALUE {
        auto schema = object<at::RecordFunction>(self).operator_schema();
        return schema ? Owned<c10::FunctionSchema>::create(rb_path2class("RbTorchAI::C10::FunctionSchema"), *schema) : Qnil;
    });
}

// ---------------------------------------------------------------------------------------------
// TensorAccessor templates: T and N are Ruby arguments (dtype, number of dimensions); the index type
// of packed accessors is 32 or 64 bits. Element access is bounds-checked, unlike C++.
struct Accessor {
    at::Tensor owner;
    char* data;
    std::vector<int64_t> sizes, strides;
    at::ScalarType dtype;
    int bits;
};
struct TensorAccessorRef : Accessor {};
struct PackedAccessorRef : Accessor {};

Accessor make_accessor(const at::Tensor& t, at::ScalarType dtype, int64_t n, int bits) {
    TORCH_CHECK(t.dim() == n, "TensorAccessor expected ", n, " dims but tensor has ", t.dim());
    TORCH_CHECK(t.scalar_type() == dtype, "expected scalar type ", dtype, " but found ", t.scalar_type());
    if (bits == 32) {
        TORCH_CHECK(t.numel() <= std::numeric_limits<int32_t>::max(),
                    "numel needs to be smaller than int32_t max; otherwise, please use packed_accessor64");
    }
    return {t, static_cast<char*>(t.data_ptr()), t.sizes().vec(), t.strides().vec(), dtype, bits};
}
template <class R>
VALUE accessor_value(Accessor value, VALUE owner) {
    R ref;
    static_cast<Accessor&>(ref) = std::move(value);
    VALUE result = wrap_owned(std::move(ref));
    rb_iv_set(result, "@owner", owner);
    return result;
}
template <class R>
Accessor& accessor(VALUE self) { return object<R>(self); }
VALUE read_element(const Accessor& a, int64_t offset) {
    VALUE result = Qnil;
    AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND3(at::kHalf, at::kBFloat16, at::kBool, a.dtype, "accessor", [&] {
        result = unpack(c10::IValue(c10::Scalar(reinterpret_cast<scalar_t*>(a.data)[offset])));
    });
    return result;
}
void write_element(const Accessor& a, int64_t offset, VALUE v) {
    auto scalar = In<at::Scalar>(v).get();
    AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND3(at::kHalf, at::kBFloat16, at::kBool, a.dtype, "accessor", [&] {
        reinterpret_cast<scalar_t*>(a.data)[offset] = scalar.to<scalar_t>();
    });
}
int64_t checked_index(const Accessor& a, VALUE index) {
    TORCH_CHECK(!a.sizes.empty(), "Accessor without dimensions");
    auto i = In<int64_t>(index).get();
    TORCH_CHECK(i >= 0 && i < a.sizes[0], "index ", i, " is out of bounds for size ", a.sizes[0]);
    return i;
}
template <class R>
VALUE accessor_get(VALUE self, VALUE index) {
    return run([&] {
        auto& a = accessor<R>(self);
        auto i = checked_index(a, index);
        auto offset = a.strides[0] * i;
        if (a.sizes.size() == 1) return read_element(a, offset);
        Accessor sub{a.owner, a.data + offset * c10::elementSize(a.dtype),
                     std::vector<int64_t>(a.sizes.begin() + 1, a.sizes.end()),
                     std::vector<int64_t>(a.strides.begin() + 1, a.strides.end()), a.dtype, a.bits};
        return accessor_value<TensorAccessorRef>(std::move(sub), self);
    });
}
template <class R>
VALUE accessor_set(VALUE self, VALUE index, VALUE value) {
    return run([&] {
        auto& a = accessor<R>(self);
        TORCH_CHECK(a.sizes.size() == 1, "Only one-dimensional accessors return element references");
        write_element(a, a.strides[0] * checked_index(a, index), value);
        return value;
    });
}
template <class R>
VALUE accessor_size(VALUE self, VALUE dim) {
    return run([&] { return LL2NUM(accessor<R>(self).sizes.at(In<size_t>(dim).get())); });
}
template <class R>
VALUE accessor_stride(VALUE self, VALUE dim) {
    return run([&] { return LL2NUM(accessor<R>(self).strides.at(In<size_t>(dim).get())); });
}
template <class R>
VALUE accessor_sizes(VALUE self) { return run([&] { return Out{self, 0, nullptr}(accessor<R>(self).sizes); }); }
template <class R>
VALUE accessor_strides(VALUE self) { return run([&] { return Out{self, 0, nullptr}(accessor<R>(self).strides); }); }
template <class R>
VALUE accessor_data(VALUE self) { return run([&] { return ULL2NUM(reinterpret_cast<uintptr_t>(accessor<R>(self).data)); }); }
VALUE packed_transpose(VALUE self, VALUE first, VALUE second) {
    return run([&] {
        Accessor copy = accessor<PackedAccessorRef>(self);
        auto i = In<size_t>(first).get(), j = In<size_t>(second).get();
        TORCH_CHECK(i < copy.sizes.size() && j < copy.sizes.size(), "transpose dimensions out of range");
        std::swap(copy.sizes[i], copy.sizes[j]);
        std::swap(copy.strides[i], copy.strides[j]);
        return accessor_value<PackedAccessorRef>(std::move(copy), self);
    });
}
// Constructors take the data pointer of a Ruby tensor; the view must lie inside its storage.
template <class R>
VALUE accessor_new(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 3, 4);
    return run([&] {
        auto& t = In<at::Tensor>(argv[0]).get();
        Accessor a{t, static_cast<char*>(t.data_ptr()), List<int64_t>(argv[1]).value, List<int64_t>(argv[2]).value,
                   t.scalar_type(), argc == 4 ? In<int>(argv[3]).get() : 64};
        TORCH_CHECK(a.sizes.size() == a.strides.size(), "sizes and strides differ in length");
        TORCH_CHECK(a.bits == 32 || a.bits == 64, "index type must have 32 or 64 bits");
        int64_t last = 0;
        for (size_t i = 0; i < a.sizes.size(); ++i) {
            TORCH_CHECK(a.sizes[i] >= 0 && a.strides[i] >= 0, "negative size or stride");
            if (a.sizes[i]) last += (a.sizes[i] - 1) * a.strides[i];
        }
        auto available = static_cast<int64_t>(t.storage().nbytes() / t.element_size()) - t.storage_offset();
        TORCH_CHECK(last < available, "accessor view exceeds the tensor storage");
        return accessor_value<R>(std::move(a), argv[0]);
    });
}
VALUE tensor_accessor(VALUE self, VALUE dtype, VALUE n) {
    return run([&] {
        return accessor_value<TensorAccessorRef>(
            make_accessor(In<at::Tensor>(self).get(), In<at::ScalarType>(dtype).get(), In<int64_t>(n).get(), 64), self);
    });
}
template <int Bits>
VALUE packed_accessor(int argc, VALUE* argv, VALUE self) {
    rb_check_arity(argc, 2, 3);
    return run([&] {
        int bits = Bits ? Bits : (argc == 3 ? In<int>(argv[2]).get() : 64);
        TORCH_CHECK(bits == 32 || bits == 64, "index type must have 32 or 64 bits");
        return accessor_value<PackedAccessorRef>(
            make_accessor(In<at::Tensor>(self).get(), In<at::ScalarType>(argv[0]).get(), In<int64_t>(argv[1]).get(), bits),
            self);
    });
}

// Generator::get<T>, check_generator<T>, get_generator_or_default<T>, make_generator<T>:
// T is given as a Ruby class; CPUGeneratorImpl is the class available in CPU builds.
void require_cpu_class(VALUE klass) {
    TORCH_CHECK(klass == object_class<at::CPUGeneratorImpl>, "Only RbTorchAI::CPUGeneratorImpl is available");
}
VALUE generator_get(int argc, VALUE* argv, VALUE self) {
    rb_check_arity(argc, 0, 1);
    return run([&]() -> VALUE {
        auto& g = Owned<at::Generator>::get(self);
        if (!argc) return ULL2NUM(reinterpret_cast<uintptr_t>(g.unsafeGetGeneratorImpl()));
        require_cpu_class(argv[0]);
        TORCH_CHECK(g.device().is_cpu(), "Generator is not a CPU generator");
        return wrap_borrowed(*g.get<at::CPUGeneratorImpl>(), self);
    });
}
VALUE check_generator(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 1, 2);
    return run([&] {
        if (argc == 2) require_cpu_class(argv[1]);
        auto generator = In<std::optional<at::Generator>>(argv[0]).get();
        return wrap_borrowed(*at::check_generator<at::CPUGeneratorImpl>(generator), argv[0]);
    });
}
VALUE generator_or_default(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 2, 3);
    return run([&] {
        if (argc == 3) require_cpu_class(argv[2]);
        auto generator = In<std::optional<at::Generator>>(argv[0]).get();
        auto& fallback = In<at::Generator>(argv[1]).get();
        auto* impl = at::get_generator_or_default<at::CPUGeneratorImpl>(generator, fallback);
        return wrap_borrowed(*impl, NIL_P(argv[0]) ? argv[1] : argv[0]);
    });
}
VALUE make_generator(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 1, 2);
    return run([&] {
        require_cpu_class(argv[0]);
        auto g = argc == 2 ? at::make_generator<at::CPUGeneratorImpl>(In<uint64_t>(argv[1]).get())
                           : at::make_generator<at::CPUGeneratorImpl>();
        return Out{Qnil, 0, nullptr}(g);
    });
}

// Tensor::data<T> and the TensorIterator scalar readers: T is a dtype argument.
template <bool Const>
VALUE typed_data_ptr(VALUE self, VALUE dtype) {
    return run([&] {
        auto& t = In<at::Tensor>(self).get();
        const void* pointer = nullptr;
        AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND3(at::kHalf, at::kBFloat16, at::kBool, In<at::ScalarType>(dtype).get(), "data", [&] {
            if constexpr (Const) pointer = t.const_data_ptr<scalar_t>();
            else pointer = t.data_ptr<scalar_t>();
        });
        return Out{self, 0, nullptr}(const_cast<void*>(pointer));
    });
}
template <bool Original>
VALUE iterator_scalar(VALUE self, VALUE arg, VALUE dtype) {
    return run([&] {
        auto& iter = object<at::TensorIterator>(self);
        auto index = In<int64_t>(arg).get();
        VALUE result = Qnil;
        AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND3(at::kHalf, at::kBFloat16, at::kBool, In<at::ScalarType>(dtype).get(), "scalar", [&] {
            scalar_t value = Original ? iter.original_scalar_value<scalar_t>(index) : iter.scalar_value<scalar_t>(index);
            result = unpack(c10::IValue(c10::Scalar(value)));
        });
        return result;
    });
}
// TensorIterator loops run serially in the calling Ruby thread; the block receives byte offsets of
// each operand from its base pointer, the strides and the loop sizes.
VALUE iterator_loop(VALUE self, at::TensorIteratorBase& iter, int64_t begin, int64_t end) {
    VALUE block = rb_block_proc();
    bool two = rb_proc_arity(block) == 4;
    auto bases = iter.get_base_ptrs();
    auto offsets = [&](char** data) {
        VALUE list = rb_ary_new();
        for (int i = 0; i < iter.ntensors(); ++i) rb_ary_push(list, LL2NUM(data[i] - bases[i]));
        return list;
    };
    auto strides = [&](const int64_t* values, int count) {
        VALUE list = rb_ary_new();
        for (int i = 0; i < count; ++i) rb_ary_push(list, LL2NUM(values[i]));
        return list;
    };
    int n = iter.ntensors();
    auto call = [&](char** data, const int64_t* step, int64_t size0, int64_t size1) {
        auto yield = [&] {
            VALUE args[] = {offsets(data), strides(step, two ? 2 * n : n), LL2NUM(size0), LL2NUM(size1)};
            return rb_proc_call_with_block(block, two ? 4 : 3, args, Qnil);
        };
        protect(yield);
    };
    if (two) {
        iter.serial_for_each([&](char** data, const int64_t* step, int64_t size0, int64_t size1) {
            call(data, step, size0, size1);
        }, {begin, end});
    } else {
        iter.serial_for_each([&](char** data, const int64_t* step, int64_t size) {
            call(data, step, size, 1);
        }, {begin, end});
    }
    return self;
}
VALUE iterator_for_each(int argc, VALUE* argv, VALUE self) {
    rb_check_arity(argc, 0, 1);
    return run([&] {
        auto& iter = object<at::TensorIterator>(self);
        return iterator_loop(self, iter, 0, iter.numel());
    });
}
VALUE iterator_serial_for_each(VALUE self, VALUE range) {
    return run([&] {
        auto& r = object<at::Range>(range);
        return iterator_loop(self, object<at::TensorIterator>(self), r.begin, r.end);
    });
}
VALUE iterator_parallel_reduce(VALUE self) {
    return run([&] {
        auto& iter = object<at::TensorIterator>(self);
        return iterator_loop(self, iter, 0, iter.numel());
    });
}
VALUE iterator_reduced(int argc, VALUE* argv, VALUE self) {
    rb_check_arity(argc, 0, 1);
    return run([&] {
        VALUE block = rb_block_proc();
        object<at::TensorIterator>(self).foreach_reduced_elt([&](at::TensorIteratorBase& sub) {
            auto yield = [&] {
                VALUE copy = wrap_owned(at::TensorIterator(static_cast<at::TensorIterator&>(sub)));
                return rb_proc_call_with_block(block, 1, &copy, Qnil);
            };
            protect(yield);
        }, false);
        return self;
    });
}

// at::parallel_for and at::parallel_reduce: LibTorch chooses the chunks, Ruby code runs in the calling thread.
std::vector<std::pair<int64_t, int64_t>> chunks(int64_t begin, int64_t end, int64_t grain) {
    std::mutex lock;
    std::vector<std::pair<int64_t, int64_t>> ranges;
    at::parallel_for(begin, end, grain, [&](int64_t a, int64_t b) {
        std::lock_guard<std::mutex> guard(lock);
        ranges.emplace_back(a, b);
    });
    std::sort(ranges.begin(), ranges.end());
    return ranges;
}
VALUE parallel_for(VALUE, VALUE first, VALUE last, VALUE grain) {
    if (!rb_block_given_p()) rb_raise(rb_eArgError, "Block required");
    return run([&] {
        for (auto [a, b] : chunks(In<int64_t>(first).get(), In<int64_t>(last).get(), In<int64_t>(grain).get())) {
            auto yield = [&] { return rb_yield_values(2, LL2NUM(a), LL2NUM(b)); };
            protect(yield);
        }
        return Qnil;
    });
}
VALUE parallel_reduce(VALUE, VALUE first, VALUE last, VALUE grain, VALUE ident, VALUE f, VALUE sf) {
    return run([&] {
        auto begin = In<int64_t>(first).get(), end = In<int64_t>(last).get();
        if (begin >= end) return ident;
        VALUE result = ident;
        for (auto [a, b] : chunks(begin, end, In<int64_t>(grain).get())) {
            auto step = [&] {
                VALUE part = rb_funcall(f, rb_intern("call"), 3, LL2NUM(a), LL2NUM(b), ident);
                return rb_funcall(sf, rb_intern("call"), 2, result, part);
            };
            result = protect(step);
        }
        return result;
    });
}

// Remaining templates with integral or variadic parameters.
VALUE sum_to_template(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 2, 3);
    return run([&] {
        List<int64_t> shape(argv[1]);
        bool non_view = argc == 3 && In<bool>(argv[2]).get();
        return wrap_tensor(at::_sum_to(In<at::Tensor>(argv[0]).get(), shape.get(), non_view));
    });
}
VALUE accelerator_excluded(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 2, 5);
    return run([&] {
        auto d = [&](int i) { return In<at::DeviceType>(argv[i]).get(); };
        bool result = argc == 2   ? at::accelerator::isAcceleratorExcluded(d(0), d(1))
                      : argc == 3 ? at::accelerator::isAcceleratorExcluded(d(0), d(1), d(2))
                      : argc == 4 ? at::accelerator::isAcceleratorExcluded(d(0), d(1), d(2), d(3))
                                  : at::accelerator::isAcceleratorExcluded(d(0), d(1), d(2), d(3), d(4));
        return result ? Qtrue : Qfalse;
    });
}
template <size_t N>
VALUE intlist(at::IntArrayRef list, const char* name, int pos) {
    auto values = at::check_intlist<N>(list, name, pos);
    return Out{Qnil, 0, nullptr}(c10::ArrayRef<int64_t>(values.data(), N));
}
VALUE check_intlist(VALUE, VALUE list, VALUE name, VALUE pos, VALUE size) {
    return run([&]() -> VALUE {
        List<int64_t> values(list);
        Text label(name);
        auto p = In<int>(pos).get();
        switch (In<int>(size).get()) {
        case 1: return intlist<1>(values.get(), label.get(), p);
        case 2: return intlist<2>(values.get(), label.get(), p);
        case 3: return intlist<3>(values.get(), label.get(), p);
        case 4: return intlist<4>(values.get(), label.get(), p);
        case 5: return intlist<5>(values.get(), label.get(), p);
        case 6: return intlist<6>(values.get(), label.get(), p);
        }
        TORCH_CHECK(false, "check_intlist supports N from 1 to 6");
    });
}
// Container& parameters: the Ruby Array is changed in place, as the C++ container is.
void write_back(VALUE array, const std::vector<int64_t>& values) {
    for (size_t i = 0; i < values.size(); ++i) rb_ary_store(array, i, LL2NUM(values[i]));
}
VALUE maybe_wrap_dims(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 2, 3);
    return run([&] {
        auto values = List<int64_t>(argv[0]).value;
        at::maybe_wrap_dims(values, In<int64_t>(argv[1]).get(), argc == 3 ? In<bool>(argv[2]).get() : true);
        write_back(argv[0], values);
        return argv[0];
    });
}
VALUE maybe_wrap_dims_n(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 3, 4);
    return run([&] {
        auto values = List<int64_t>(argv[0]).value;
        auto n = In<int64_t>(argv[1]).get();
        TORCH_CHECK(n >= 0 && n <= static_cast<int64_t>(values.size()), "n exceeds the array length");
        at::maybe_wrap_dims_n(values.data(), n, In<int64_t>(argv[2]).get(), argc == 4 ? In<bool>(argv[3]).get() : true);
        write_back(argv[0], values);
        return argv[0];
    });
}
VALUE wrap_all_dims(VALUE, VALUE array, VALUE rank) {
    return run([&] {
        auto values = List<int64_t>(array).value;
        at::wrap_all_dims(values, In<int64_t>(rank).get());
        write_back(array, values);
        return array;
    });
}
VALUE symint_query(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 1, 3);
    ID id = rb_frame_this_func();
    return run([&]() -> VALUE {
        auto& t = In<at::Tensor>(argv[0]).get();
        bool symbolic = argc > 1 && SYMBOL_P(argv[argc - 1]) && SYM2ID(argv[argc - 1]) == rb_intern("symint");
        Out out{Qnil, 0, nullptr};
        if (id == rb_intern("numel")) return symbolic ? out(at::symint::numel<c10::SymInt>(t)) : out(at::symint::numel<int64_t>(t));
        if (id == rb_intern("sizes")) return symbolic ? out(at::symint::sizes<c10::SymInt>(t)) : out(at::symint::sizes<int64_t>(t));
        if (id == rb_intern("strides")) return symbolic ? out(at::symint::strides<c10::SymInt>(t)) : out(at::symint::strides<int64_t>(t));
        auto dim = In<int64_t>(argv[1]).get();
        return symbolic ? out(at::symint::size<c10::SymInt>(t, dim)) : out(at::symint::size<int64_t>(t, dim));
    });
}

// ---------------------------------------------------------------------------------------------
// at::tensor overloads by element type: tensor_of(type, value_or_array[, options]).
// Arrays build the ArrayRef overload, which equals the initializer_list overload.
template <class T>
at::Tensor typed_tensor(VALUE values, const std::optional<at::TensorOptions>& options) {
    if (RB_TYPE_P(values, T_ARRAY)) {
        auto count = static_cast<size_t>(RARRAY_LEN(values));
        std::unique_ptr<T[]> items(new T[count]);  // not std::vector: vector<bool> is a bitfield
        for (size_t i = 0; i < count; ++i) items[i] = In<T>(rb_ary_entry(values, static_cast<long>(i))).get();
        c10::ArrayRef<T> ref(items.get(), count);
        return options ? at::tensor(ref, *options) : at::tensor(ref);
    }
    auto value = In<T>(values).get();
    return options ? at::tensor(value, *options) : at::tensor(value);
}
VALUE tensor_of(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 2, 3);
    return run([&] {
        std::optional<at::TensorOptions> options;
        if (argc == 3) options = In<at::TensorOptions>(argv[2]).get();
        auto type = string_arg(SYMBOL_P(argv[0]) ? rb_sym2str(argv[0]) : argv[0]);
        at::Tensor result;
        if (type == "uint8") result = typed_tensor<uint8_t>(argv[1], options);
        else if (type == "int8") result = typed_tensor<int8_t>(argv[1], options);
        else if (type == "int16") result = typed_tensor<int16_t>(argv[1], options);
        else if (type == "int") result = typed_tensor<int>(argv[1], options);
        else if (type == "int64") result = typed_tensor<int64_t>(argv[1], options);
        else if (type == "float") result = typed_tensor<float>(argv[1], options);
        else if (type == "double") result = typed_tensor<double>(argv[1], options);
        else if (type == "bool") result = typed_tensor<bool>(argv[1], options);
        else if (type == "half") result = typed_tensor<at::Half>(argv[1], options);
        else if (type == "bfloat16") result = typed_tensor<at::BFloat16>(argv[1], options);
        else if (type == "complex_float") result = typed_tensor<c10::complex<float>>(argv[1], options);
        else if (type == "complex_double") result = typed_tensor<c10::complex<double>>(argv[1], options);
        else TORCH_CHECK(false, "Unknown C++ element type ", type);
        return wrap_tensor(result);
    });
}

// check_defined(std::initializer_list<reference_wrapper<const Tensor>>, api_name) for up to 6 tensors.
VALUE check_defined(VALUE, VALUE list, VALUE name) {
    return run([&] {
        auto tensors = List<at::Tensor>(list).value;
        Text api(name);
        const auto& t = tensors;
        switch (t.size()) {
        case 0: at::check_defined({}, api.get()); break;
        case 1: at::check_defined({t[0]}, api.get()); break;
        case 2: at::check_defined({t[0], t[1]}, api.get()); break;
        case 3: at::check_defined({t[0], t[1], t[2]}, api.get()); break;
        case 4: at::check_defined({t[0], t[1], t[2], t[3]}, api.get()); break;
        case 5: at::check_defined({t[0], t[1], t[2], t[3], t[4]}, api.get()); break;
        case 6: at::check_defined({t[0], t[1], t[2], t[3], t[4], t[5]}, api.get()); break;
        default: TORCH_CHECK(false, "check_defined accepts up to 6 tensors");
        }
        return Qnil;
    });
}

// RecordFunction::before with inputs and keyword inputs. RecordFunction keeps pointers to them,
// so the converted values are stored with the Ruby object.
VALUE inputs_class = Qnil;
struct Inputs {
    std::vector<c10::IValue> positional;
    std::unordered_map<std::string, c10::IValue> keywords;
};
Inputs& keep_inputs(VALUE self, VALUE positional, VALUE keywords) {
    VALUE holder = Owned<Inputs>::create(inputs_class);
    rb_iv_set(self, "@inputs", holder);
    auto& inputs = Owned<Inputs>::get(holder);
    if (!NIL_P(positional)) inputs.positional = List<c10::IValue>(positional).value;
    if (!NIL_P(keywords)) {
        Check_Type(keywords, T_HASH);
        VALUE keys = rb_funcall(keywords, rb_intern("keys"), 0);
        for (long i = 0; i < RARRAY_LEN(keys); ++i) {
            VALUE key = rb_ary_entry(keys, i);
            inputs.keywords.emplace(string_arg(SYMBOL_P(key) ? rb_sym2str(key) : key),
                                    In<c10::IValue>(rb_hash_aref(keywords, key)).get());
        }
    }
    return inputs;
}
// before(fn[, inputs][, kwinputs][, seq]): fn is a String, Symbol or C10::FunctionSchema. RecordFunction
// keeps a view of the name and a reference to the schema: names are interned, the schema stays with self.
VALUE record_before(VALUE self, int argc, VALUE* argv) {
    if (argc < 1 || argc > 4) throw Mismatch{};
    at::RecordFunction::FunctionDescriptor descriptor{std::string_view()};
    if (rb_obj_is_kind_of(argv[0], rb_path2class("RbTorchAI::C10::FunctionSchema"))) {
        descriptor = std::cref(Owned<c10::FunctionSchema>::get(argv[0]));
        rb_iv_set(self, "@schema", argv[0]);
    } else if (RB_TYPE_P(argv[0], T_STRING) || SYMBOL_P(argv[0])) {
        descriptor = std::string_view(reimpl::interned(string_arg(SYMBOL_P(argv[0]) ? rb_sym2str(argv[0]) : argv[0]).c_str()));
    } else {
        throw Mismatch{};
    }
    int next = 1;
    VALUE positional = next < argc && RB_TYPE_P(argv[next], T_ARRAY) ? argv[next++] : Qnil;
    VALUE keywords = next < argc && RB_TYPE_P(argv[next], T_HASH) ? argv[next++] : Qnil;
    int64_t seq = next < argc ? In<int64_t>(argv[next++]).get() : -1;
    if (next != argc) throw Mismatch{};
    auto& fn = object<at::RecordFunction>(self);
    if (NIL_P(positional) && NIL_P(keywords)) {
        fn.before(descriptor, seq);
        return Qnil;
    }
    auto& in = keep_inputs(self, positional, keywords);
    if (NIL_P(positional)) fn.before(descriptor, &in.keywords, seq);
    else if (NIL_P(keywords)) fn.before(descriptor, &in.positional, seq);
    else fn.before(descriptor, &in.positional, &in.keywords, seq);
    return Qnil;
}

// at::indexing::set_item<T>(self, indices, value[, disable_slice_optimization]): T is at::Tensor or at::Scalar.
VALUE indexing_set_item(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 3, 4);
    return run([&] {
        In<at::Tensor> self(argv[0]);
        Objects<at::indexing::TensorIndex> indices(argv[1]);
        bool disable = argc == 4 && In<bool>(argv[3]).get();
        if (rb_obj_is_kind_of(argv[2], tensor_class))
            at::indexing::set_item(self.get(), indices.get(), In<at::Tensor>(argv[2]).get(), disable);
        else
            at::indexing::set_item(self.get(), indices.get(), In<at::Scalar>(argv[2]).get(), disable);
        return Qnil;
    });
}

// Keys and creators of the capture backends registered for at::accelerator::Graph.
VALUE graph_registry(VALUE) {
    return run([&] {
        VALUE keys = rb_ary_new();
        for (const auto& key : at::GraphImplRegistry()->Keys()) rb_ary_push(keys, text_value(key));
        return keys;
    });
}

// at::launch, at::intraop_launch and at::internal::launch_no_thread_state: LibTorch schedules the task,
// whose start releases a Ruby thread that runs the block. The Thread is returned.
struct Launch {
    std::mutex lock;
    std::condition_variable ready;
    bool started = false;
};
void* wait_launch(void* data) {
    auto* state = static_cast<std::shared_ptr<Launch>*>(data);
    std::unique_lock<std::mutex> guard((*state)->lock);
    (*state)->ready.wait(guard, [&] { return (*state)->started; });
    return nullptr;
}
VALUE launch_body(void* data) {
    auto* args = static_cast<std::pair<std::shared_ptr<Launch>, VALUE>*>(data);
    std::shared_ptr<Launch> state = args->first;
    VALUE block = args->second;
    delete args;
    rb_thread_call_without_gvl(wait_launch, &state, RUBY_UBF_IO, nullptr);
    return rb_funcall(block, rb_intern("call"), 0);
}
template <int Kind>
VALUE launch(VALUE) {
    if (!rb_block_given_p()) rb_raise(rb_eArgError, "Block required");
    VALUE block = rb_block_proc();
    auto state = std::make_shared<Launch>();
    VALUE thread = rb_thread_create(launch_body, new std::pair<std::shared_ptr<Launch>, VALUE>(state, block));
    rb_iv_set(thread, "@rbtorch_block", block);
    return run([&] {
        auto start = [state] {
            std::lock_guard<std::mutex> guard(state->lock);
            state->started = true;
            state->ready.notify_all();
        };
        if constexpr (Kind == 0) at::launch(start);
        if constexpr (Kind == 1) at::intraop_launch(start);
        // at::internal::launch_no_thread_state is not exported; at::launch submits to the same
        // inter-op pool and only adds thread-local state, which the notifying task does not read.
        if constexpr (Kind == 2) at::launch(start);
        return thread;
    });
}

// _GeneratorRegister and GetGeneratorPrivate: the Ruby factory runs only in a thread holding the GVL.
VALUE generator_factory = Qnil;
VALUE generator_func_class = Qnil;
at::Generator call_factory(VALUE proc, c10::DeviceIndex index) {
    TORCH_CHECK(ruby_thread_has_gvl_p(), "The Ruby generator factory needs a Ruby thread");
    VALUE result = Qnil;
    auto call = [&] { return result = rb_funcall(proc, rb_intern("call"), 1, INT2NUM(index)); };
    protect(call);
    return Owned<at::Generator>::get(result);
}
VALUE generator_register(VALUE klass) {
    if (!rb_block_given_p()) rb_raise(rb_eArgError, "Block required");
    VALUE proc = rb_block_proc();
    return run([&] {
        auto registered = std::make_shared<at::_GeneratorRegister>([proc](c10::DeviceIndex index) { return call_factory(proc, index); });
        generator_factory = proc;
        return wrap_shared(registered);
    });
}
VALUE generator_private(VALUE) {
    return run([&]() -> VALUE {
        auto& func = at::GetGeneratorPrivate();
        if (!func) return Qnil;
        return Owned<at::GeneratorFuncType>::create(generator_func_class, *func);
    });
}
VALUE generator_func_call(VALUE self, VALUE index) {
    return run([&] { return Out{self, 0, nullptr}(Owned<at::GeneratorFuncType>::get(self)(In<c10::DeviceIndex>(index).get())); });
}

// Generator constructors and members with pointer types.
VALUE generator_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 0, 1);
    return run([&] {
        if (!argc) return Owned<at::Generator>::create(klass, at::detail::createCPUGenerator());
        if (NIL_P(argv[0])) return Owned<at::Generator>::create(klass, at::Generator());
        if (RB_INTEGER_TYPE_P(argv[0])) return Owned<at::Generator>::create(klass, at::detail::createCPUGenerator(In<uint64_t>(argv[0]).get()));
        return Owned<at::Generator>::create(klass, at::Generator(GeneratorImplPtr(argv[0]).get()));
    });
}
#ifndef RBTORCH_PYTHON
// The --enable-python build defines Generator#set_pyobj in python.cpp (THPGenerator objects).
VALUE generator_set_pyobj(VALUE self, VALUE value) {
    return run([&] {
        TORCH_CHECK(NIL_P(value), "Python objects are not available in this build; pass nil");
        Owned<at::Generator>::get(self).set_pyobj(nullptr);
        return Qnil;
    });
}
#endif
VALUE mutex_class = Qnil;
struct GeneratorMutex {
    std::mutex* mutex;
};
VALUE generator_mutex(VALUE self) {
    return run([&] {
        VALUE result = Owned<GeneratorMutex>::create(mutex_class, GeneratorMutex{&Owned<at::Generator>::get(self).mutex()});
        rb_iv_set(result, "@owner", self);
        return result;
    });
}
void* lock_mutex(void* data) {
    static_cast<std::mutex*>(data)->lock();
    return nullptr;
}
VALUE mutex_lock(VALUE self) {
    auto* m = Owned<GeneratorMutex>::get(self).mutex;
    rb_thread_call_without_gvl(lock_mutex, m, nullptr, nullptr);
    return self;
}
VALUE mutex_unlock(VALUE self) { Owned<GeneratorMutex>::get(self).mutex->unlock(); return self; }
VALUE mutex_try_lock(VALUE self) { return Owned<GeneratorMutex>::get(self).mutex->try_lock() ? Qtrue : Qfalse; }

// Thread-local state snapshots: RecordFunctionTLS and SavedTensorDefaultHooksTLS are copied.
VALUE record_tls_get(VALUE) { return run([&] { return wrap_owned(at::get_record_function_tls_()); }); }
VALUE record_tls_set(VALUE, VALUE state) {
    return run([&] { at::set_record_function_tls_(object<at::RecordFunctionTLS>(state)); return Qnil; });
}
using HooksTLS = at::impl::SavedTensorDefaultHooksTLS;
VALUE hooks_tls_get(VALUE) { return run([&] { return wrap_owned(at::SavedTensorDefaultHooks::get_tls_state()); }); }
VALUE hooks_tls_set(VALUE, VALUE state) {
    return run([&] { at::SavedTensorDefaultHooks::set_tls_state(object<HooksTLS>(state)); return Qnil; });
}
// Hooks hold Python objects; without Python the stack stays empty.
VALUE hooks_get(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 0, 1);
    return run([&]() -> VALUE {
        auto hooks = at::SavedTensorDefaultHooks::get_hooks(argc ? In<bool>(argv[0]).get() : false);
        TORCH_CHECK(!hooks, "Saved tensor hooks hold Python objects, which this build cannot convert");
        return Qnil;
    });
}
VALUE hooks_pop(VALUE) {
    return run([&]() -> VALUE {
        at::SavedTensorDefaultHooks::pop_hooks();
        TORCH_CHECK(false, "Saved tensor hooks hold Python objects, which this build cannot convert");
    });
}
VALUE hooks_push(VALUE, VALUE, VALUE) {
    return run([&]() -> VALUE {
        TORCH_CHECK(false, "push_hooks needs c10::SafePyObject values from a Python interpreter (--enable-python)");
    });
}

// functorch thread-local state: nil when functorch is not active.
using TLSBase = at::functorch::FuncTorchTLSBase;
VALUE functorch_accessor(VALUE) {
    return run([&]() -> VALUE {
        auto& slot = at::functorch::functorchTLSAccessor();
        return slot ? wrap_borrowed(*slot, Qnil) : Qnil;
    });
}
VALUE functorch_copy(VALUE) { return run([&] { return wrap_unique(at::functorch::getCopyOfFuncTorchTLS()); }); }
VALUE functorch_set(VALUE, VALUE state) {
    return run([&] {
        std::shared_ptr<const TLSBase> value;
        if (!NIL_P(state)) value = std::shared_ptr<const TLSBase>(object<TLSBase>(state).deepcopy());
        at::functorch::setFuncTorchTLS(value);
        return Qnil;
    });
}

// handleDimInMultiDimIndexing: pointer outputs become entries of the returned Array
// [result, dim, specified_dims, out_indices].
VALUE handle_dim(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 8, 9);
    return run([&] {
        auto& prev = In<at::Tensor>(argv[0]).get();
        auto& original = In<at::Tensor>(argv[1]).get();
        auto& index = object<at::indexing::TensorIndex>(argv[2]);
        int64_t dim = In<int64_t>(argv[3]).get(), specified = In<int64_t>(argv[4]).get();
        auto real_dim = In<int64_t>(argv[5]).get();
        auto outs = List<at::Tensor>(argv[6]).value;
        auto disable = In<bool>(argv[7]).get();
        auto device = original.device();
        std::optional<std::vector<c10::SymInt>> sizes;
        if (argc == 9 && !NIL_P(argv[8])) sizes = List<c10::SymInt>(argv[8]).value;
        std::optional<c10::SymIntArrayRef> prev_sizes;
        if (sizes) prev_sizes = c10::SymIntArrayRef(*sizes);
        auto result = at::indexing::handleDimInMultiDimIndexing(prev, original, index, &dim, &specified, real_dim, outs,
                                                                disable, device, prev_sizes);
        VALUE list = rb_ary_new();
        for (const auto& t : outs) rb_ary_push(list, tensor_result(t));
        return rb_ary_new_from_args(4, wrap_tensor(result), LL2NUM(dim), LL2NUM(specified), list);
    });
}

// Accelerator hooks: a borrowed interface object.
VALUE hooks_interface(int argc, VALUE* argv, VALUE self) {
    rb_check_arity(argc, 0, 1);
    return run([&] {
        std::optional<c10::DeviceType> type;
        if (argc && !NIL_P(argv[0])) type = In<at::DeviceType>(argv[0]).get();
        return wrap_borrowed(const_cast<at::AcceleratorHooksInterface&>(context(self).getAcceleratorHooksInterface(type)), self);
    });
}
VALUE hooks_has_primary_context(VALUE self, VALUE index) {
    return run([&] { return object<at::AcceleratorHooksInterface>(self).hasPrimaryContext(In<c10::DeviceIndex>(index).get()) ? Qtrue : Qfalse; });
}
VALUE hooks_is_built(VALUE self) { return run([&] { return object<at::AcceleratorHooksInterface>(self).isBuilt() ? Qtrue : Qfalse; }); }
VALUE hooks_is_available(VALUE self) { return run([&] { return object<at::AcceleratorHooksInterface>(self).isAvailable() ? Qtrue : Qfalse; }); }
VALUE context_nvrtc(VALUE self) {
    return run([&] { return wrap_borrowed(const_cast<at::cuda::NVRTC&>(context(self).getNVRTC()), self); });
}
VALUE context_level_zero(VALUE self) {
    return run([&] { return wrap_borrowed(const_cast<at::xpu::LevelZero&>(at::Context::getLevelZero()), self); });
}
VALUE quantizer_new(int, VALUE*, VALUE) {
    return run([&]() -> VALUE { TORCH_CHECK(false, "at::Quantizer is abstract; Tensor#quantizer returns its subclasses"); });
}
VALUE node_name(VALUE self) { return run([&] { return text_value(object<torch::autograd::Node>(self).name()); }); }
VALUE node_sequence_nr(VALUE self) { return run([&] { return ULL2NUM(object<torch::autograd::Node>(self).sequence_nr()); }); }
VALUE tensor_to_s(VALUE self) { return run([&] { return text_value(streamed(In<at::Tensor>(self).get())); }); }

// print(io, tensor, linesize) writes like at::print(std::ostream&, ...) and returns io.
VALUE print_stream(VALUE, int argc, VALUE* argv) {
    if (argc < 2 || argc > 3 || rb_typeddata_is_kind_of(argv[0], &type_descriptor) || !rb_respond_to(argv[0], rb_intern("<<")))
        throw Mismatch{};
    std::ostringstream text;
    at::print(text, In<at::Tensor>(argv[1]).get(), argc == 3 ? In<int64_t>(argv[2]).get() : 80);
    rb_funcall(argv[0], rb_intern("<<"), 1, text_value(text.str()));
    return argv[0];
}


#define RB_DEF(klass, name, fn, arity) rb_define_method(klass, name, RUBY_METHOD_FUNC(fn), arity)
#define RB_SDEF(klass, name, fn, arity) rb_define_singleton_method(klass, name, RUBY_METHOD_FUNC(fn), arity)

void register_rest(VALUE mod) {
    deferred_procs = rb_hash_new();
    callback_procs = rb_ary_new();
    rb_global_variable(&deferred_procs);
    rb_global_variable(&callback_procs);
    rb_global_variable(&generator_factory);
    VALUE aten = rb_const_get(mod, rb_intern("ATen"));
    VALUE indexing = rb_const_get(mod, rb_intern("Indexing"));
    VALUE tensor = tensor_class;
    VALUE generator = rb_path2class("RbTorchAI::Generator");
    RB_SDEF(mod, "poll_callbacks", poll_callbacks, 0);

    // RecordFunction callbacks and their entries.
    VALUE callback = object_class<at::RecordFunctionCallback>;
    RB_SDEF(callback, "new", callback_new, 2);
    RB_DEF(callback, "start", callback_start, 0);
    RB_DEF(callback, "end", callback_end, 0);
    VALUE entry = define_extra<at::RecordFunctionCallbacksEntry>(mod, "RecordFunctionCallbacksEntry");
    RB_SDEF(entry, "new", entry_new, 2);
    RB_DEF(entry, "handle", entry_handle, 0);
    RB_DEF(entry, "enabled", entry_enabled, 0);
    VALUE record = object_class<at::RecordFunction>;
    inputs_class = rb_define_class_under(record, "Inputs", rb_cObject);
    rb_undef_alloc_func(inputs_class);
    rb_global_variable(&inputs_class);
    define(slot_RecordFunction, record, "before", true, simple::entry<slot_RecordFunction>, record_before);
    RB_DEF(record, "operator_name", operator_name, 0);
    RB_DEF(record, "operator_schema", operator_schema, 0);

    // Geometry results and engines.
    VALUE geometry = define_extra<Geometry>(mod, "InferExpandGeometryResult");
    RB_SDEF(geometry, "new", geometry_new, -1);
    RB_DEF(geometry, "sizes", geometry_sizes, 0);
    RB_DEF(geometry, "strides", geometry_strides, 0);
    RB_SDEF(mod, "infer_expand_geometry_dimvector", infer_expand_dimvector, 3);
    VALUE engine = object_class<at::mt19937_engine>;
    RB_DEF(engine, "data", engine_data, 0);
    RB_DEF(engine, "set_data", engine_set_data, 1);
    RB_DEF(engine, "call", engine_call, 0);
    RB_DEF(object_class<at::CPUGeneratorImpl>, "engine", generator_engine, 0);
    RB_DEF(object_class<at::CPUGeneratorImpl>, "set_engine", generator_set_engine, 1);

    // Operators.
    RB_DEF(object_class<at::OperandInfo>, "assign", assign_copy<at::OperandInfo>, 1);
    RB_DEF(object_class<at::TensorRef>, "assign", assign_copy<at::TensorRef>, 1);
    RB_DEF(object_class<at::internal::OpaqueOptionalTensorRef>, "assign", assign_copy<at::internal::OpaqueOptionalTensorRef>, 1);
    RB_DEF(object_class<SplitIterator>, "assign", assign_move<SplitIterator>, 1);
    RB_DEF(object_class<at::TensorIteratorConfig>, "assign", assign_move<at::TensorIteratorConfig>, 1);
    RB_DEF(object_class<at::OptionalTensorRef>, "assign", optional_ref_assign, 1);
    RB_DEF(object_class<at::OptionalTensorRef>, "deref", optional_ref_deref, 0);
    RB_DEF(object_class<at::OptionalTensorRef>, "get", optional_ref_deref, 0);
    RB_DEF(object_class<at::OptionalTensorRef>, "to_bool", optional_ref_bool, 0);
    RB_DEF(object_class<at::TensorRef>, "deref", tensor_ref_deref, 0);
    RB_DEF(object_class<at::TensorArg>, "deref", tensor_arg_deref, 0);
    RB_DEF(object_class<at::TensorArg>, "get", tensor_arg_deref, 0);
    RB_DEF(object_class<at::TensorGeometryArg>, "deref", geometry_arg_deref, 0);
    RB_DEF(object_class<at::TensorGeometryArg>, "get", geometry_arg_deref, 0);
    RB_DEF(object_class<at::internal::OpaqueOptionalTensorRef>, "deref", opaque_deref, 0);
    RB_DEF(object_class<SplitIterator>, "deref", split_deref, 0);
    RB_DEF(object_class<SplitIterator>, "increment", split_increment, 0);
    RB_DEF(object_class<SplitIterator>, "==", equal_objects<SplitIterator>, 1);
    RB_DEF(object_class<SplitIterator>, "!=", different_objects<SplitIterator>, 1);
    RB_DEF(object_class<at::DeprecatedTypeProperties>, "==", equal_objects<at::DeprecatedTypeProperties>, 1);
    RB_DEF(object_class<at::DeprecatedTypeProperties>, "!=", different_objects<at::DeprecatedTypeProperties>, 1);
    RB_DEF(object_class<at::DeprecatedTypeProperties>, "to_tensor_options", type_options, 0);
    RB_DEF(object_class<at::Range>, "/", range_divide, 1);
    RB_DEF(object_class<at::DeprecatedTypeProperties>, "to_s", streamed_object<at::DeprecatedTypeProperties>, 0);
    RB_DEF(object_class<at::Range>, "to_s", range_to_s, 0);
    RB_DEF(object_class<at::TensorGeometryArg>, "to_s", streamed_object<at::TensorGeometryArg>, 0);
    RB_DEF(object_class<at::indexing::Slice>, "to_s", streamed_object<at::indexing::Slice>, 0);
    RB_DEF(object_class<at::indexing::TensorIndex>, "to_s", streamed_object<at::indexing::TensorIndex>, 0);
    RB_SDEF(indexing, "tensor_indices_to_s", indices_stream, 1);
    RB_SDEF(aten, "blas_backend_to_s", enum_stream<BlasIn>, 1);
    RB_SDEF(aten, "linalg_backend_to_s", enum_stream<LinalgIn>, 1);
    RB_SDEF(aten, "rocm_fa_backend_to_s", enum_stream<RocmIn>, 1);
    RB_DEF(tensor, "add!", tensor_compound<0>, 1);
    RB_DEF(tensor, "sub!", tensor_compound<1>, 1);
    RB_DEF(tensor, "mul!", tensor_compound<2>, 1);
    RB_DEF(tensor, "div!", tensor_compound<3>, 1);
    RB_DEF(tensor, "bit_and!", tensor_compound<4>, 1);
    RB_DEF(tensor, "bit_or!", tensor_compound<5>, 1);
    RB_DEF(tensor, "bit_xor!", tensor_compound<6>, 1);
    RB_DEF(tensor, "assign", tensor_assign, 1);
    RB_DEF(tensor, "assign_values", tensor_assign_values, 1);
    RB_DEF(tensor, "close", tensor_close, 0);
    RB_DEF(tensor, "to_s", tensor_to_s, 0);
    RB_SDEF(tensor, "move", tensor_move, 1);
    table[0][rb_intern("print")].push_back(print_stream);

    // Accessors.
    VALUE plain = define_extra<TensorAccessorRef>(mod, "TensorAccessor");
    VALUE packed = define_extra<PackedAccessorRef>(mod, "GenericPackedTensorAccessor");
    RB_SDEF(plain, "new", accessor_new<TensorAccessorRef>, -1);
    RB_SDEF(packed, "new", accessor_new<PackedAccessorRef>, -1);
    RB_DEF(plain, "[]", accessor_get<TensorAccessorRef>, 1);
    RB_DEF(packed, "[]", accessor_get<PackedAccessorRef>, 1);
    RB_DEF(plain, "[]=", accessor_set<TensorAccessorRef>, 2);
    RB_DEF(packed, "[]=", accessor_set<PackedAccessorRef>, 2);
    RB_DEF(plain, "size", accessor_size<TensorAccessorRef>, 1);
    RB_DEF(packed, "size", accessor_size<PackedAccessorRef>, 1);
    RB_DEF(plain, "stride", accessor_stride<TensorAccessorRef>, 1);
    RB_DEF(packed, "stride", accessor_stride<PackedAccessorRef>, 1);
    RB_DEF(plain, "sizes", accessor_sizes<TensorAccessorRef>, 0);
    RB_DEF(packed, "sizes", accessor_sizes<PackedAccessorRef>, 0);
    RB_DEF(plain, "strides", accessor_strides<TensorAccessorRef>, 0);
    RB_DEF(packed, "strides", accessor_strides<PackedAccessorRef>, 0);
    RB_DEF(plain, "data", accessor_data<TensorAccessorRef>, 0);
    RB_DEF(packed, "data", accessor_data<PackedAccessorRef>, 0);
    RB_DEF(packed, "transpose", packed_transpose, 2);
    RB_DEF(tensor, "accessor", tensor_accessor, 2);
    RB_DEF(tensor, "packed_accessor32", packed_accessor<32>, -1);
    RB_DEF(tensor, "packed_accessor64", packed_accessor<64>, -1);
    RB_DEF(tensor, "generic_packed_accessor", packed_accessor<0>, -1);
    RB_DEF(tensor, "packed_accessor", packed_accessor<0>, -1);
    RB_DEF(tensor, "typed_data_ptr", typed_data_ptr<false>, 1);
    RB_DEF(tensor, "typed_const_data_ptr", typed_data_ptr<true>, 1);

    // Generators.
    RB_DEF(generator, "get", generator_get, -1);
    RB_SDEF(generator, "new", generator_new, -1);
#ifndef RBTORCH_PYTHON
    RB_DEF(generator, "set_pyobj", generator_set_pyobj, 1);
#endif
    RB_DEF(generator, "mutex", generator_mutex, 0);
    mutex_class = rb_define_class_under(generator, "Mutex", rb_cObject);
    rb_undef_alloc_func(mutex_class);
    rb_global_variable(&mutex_class);
    RB_DEF(mutex_class, "lock", mutex_lock, 0);
    RB_DEF(mutex_class, "unlock", mutex_unlock, 0);
    RB_DEF(mutex_class, "try_lock", mutex_try_lock, 0);
    RB_SDEF(mod, "check_generator", check_generator, -1);
    RB_SDEF(mod, "get_generator_or_default", generator_or_default, -1);
    RB_SDEF(mod, "make_generator", make_generator, -1);
    VALUE registered = define_extra<at::_GeneratorRegister>(mod, "GeneratorRegister");
    RB_SDEF(registered, "new", generator_register, 0);
    generator_func_class = rb_define_class_under(mod, "GeneratorFunc", rb_cObject);
    rb_undef_alloc_func(generator_func_class);
    rb_global_variable(&generator_func_class);
    RB_DEF(generator_func_class, "call", generator_func_call, 1);
    RB_SDEF(mod, "get_generator_private", generator_private, 0);

    // TensorIterator loops and scalars.
    VALUE iterator = object_class<at::TensorIterator>;
    RB_DEF(iterator, "for_each", iterator_for_each, -1);
    RB_DEF(iterator, "serial_for_each", iterator_serial_for_each, 1);
    RB_DEF(iterator, "parallel_reduce", iterator_parallel_reduce, 0);
    RB_DEF(iterator, "foreach_reduced_elt", iterator_reduced, -1);
    RB_DEF(iterator, "scalar_value", iterator_scalar<false>, 2);
    RB_DEF(iterator, "original_scalar_value", iterator_scalar<true>, 2);

    // Free templates and callbacks.
    RB_SDEF(mod, "parallel_for", parallel_for, 3);
    RB_SDEF(mod, "parallel_reduce", parallel_reduce, 6);
    RB_SDEF(mod, "_sum_to", sum_to_template, -1);
    RB_SDEF(rb_const_get(mod, rb_intern("Accelerator")), "is_accelerator_excluded", accelerator_excluded, -1);
    RB_SDEF(mod, "check_intlist", check_intlist, 4);
    RB_SDEF(mod, "maybe_wrap_dims", maybe_wrap_dims, -1);
    RB_SDEF(mod, "maybe_wrap_dims_n", maybe_wrap_dims_n, -1);
    RB_SDEF(mod, "wrap_all_dims", wrap_all_dims, 2);
    VALUE symint = rb_const_get(mod, rb_intern("Symint"));
    for (auto name : {"numel", "size", "sizes", "strides"}) RB_SDEF(symint, name, symint_query, -1);
    RB_SDEF(aten, "tensor_of", tensor_of, -1);
    RB_SDEF(mod, "check_defined", check_defined, 2);
    RB_SDEF(mod, "launch", launch<0>, 0);
    RB_SDEF(mod, "intraop_launch", launch<1>, 0);
    RB_SDEF(rb_const_get(mod, rb_intern("Internal")), "launch_no_thread_state", launch<2>, 0);

    // Thread-local state, functorch, hooks, indexing and accelerator hooks.
    VALUE record_tls = define_extra<at::RecordFunctionTLS>(mod, "RecordFunctionTLS");
    (void)record_tls;
    RB_SDEF(mod, "get_record_function_tls_", record_tls_get, 0);
    RB_SDEF(mod, "set_record_function_tls_", record_tls_set, 1);
    define_extra<HooksTLS>(mod, "SavedTensorDefaultHooksTLS");
    VALUE hooks = rb_const_get(mod, rb_intern("SavedTensorDefaultHooks"));
    RB_SDEF(hooks, "get_tls_state", hooks_tls_get, 0);
    RB_SDEF(hooks, "set_tls_state", hooks_tls_set, 1);
    RB_SDEF(hooks, "get_hooks", hooks_get, -1);
    RB_SDEF(hooks, "pop_hooks", hooks_pop, 0);
    RB_SDEF(hooks, "push_hooks", hooks_push, 2);
    VALUE functorch = rb_const_get(mod, rb_intern("Functorch"));
    RB_SDEF(functorch, "functorch_tls_accessor", functorch_accessor, 0);
    RB_SDEF(functorch, "get_copy_of_func_torch_tls", functorch_copy, 0);
    RB_SDEF(functorch, "set_func_torch_tls", functorch_set, 1);
    RB_SDEF(indexing, "handle_dim_in_multi_dim_indexing", handle_dim, -1);
    VALUE hooks_interface = define_extra<at::AcceleratorHooksInterface>(mod, "AcceleratorHooksInterface");
    RB_DEF(hooks_interface, "has_primary_context", hooks_has_primary_context, 1);
    RB_DEF(hooks_interface, "is_built", hooks_is_built, 0);
    RB_DEF(hooks_interface, "is_available", hooks_is_available, 0);
    define_extra<at::cuda::NVRTC>(mod, "Cuda::NVRTC");
    RB_DEF(context_class, "get_accelerator_hooks_interface", hooks_interface, -1);
    RB_DEF(context_class, "get_nvrtc", context_nvrtc, 0);
    define_extra<at::xpu::LevelZero>(mod, "Xpu::LevelZero");
    RB_SDEF(context_class, "get_level_zero", context_level_zero, 0);
    RB_SDEF(indexing, "set_item", indexing_set_item, -1);
    RB_SDEF(mod, "graph_impl_registry", graph_registry, 0);
    RB_SDEF(rb_path2class("RbTorchAI::C10::Quantizer"), "new", quantizer_new, -1);
    VALUE autograd = rb_const_get(mod, rb_intern("Autograd"));
    VALUE node = define_extra<torch::autograd::Node>(autograd, "Node");
    RB_DEF(node, "name", node_name, 0);
    RB_DEF(node, "sequence_nr", node_sequence_nr, 0);
    // Tensor#grad_fn is bound in autograd_nodes.hpp (Node subclasses, one wrapper per node).
}

}  // namespace simple
}  // namespace rbtorch
