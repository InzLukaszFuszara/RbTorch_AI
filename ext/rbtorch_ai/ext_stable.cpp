// Stage 2.6: the C++ classes of torch::stable added since LibTorch 2.8 (Device, Generator,
// accelerator::DeviceGuard, accelerator::Stream) and the new members of stable::Tensor.
// Every call goes through the header-only wrappers over the C ABI (torch/csrc/stable).
#include <ATen/DeviceAccelerator.h>
#include <torch/csrc/inductor/aoti_torch/utils.h>
#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/device.h>
#include <torch/csrc/stable/generator.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/Dispatch_v2.h>
#include "ext_common.hpp"

namespace rbtorch {
extern VALUE generator_class, device_class;
c10::Stream stream_value(VALUE);
VALUE wrap_stream_as(c10::Stream, VALUE);
namespace functions { VALUE dtype_name(c10::ScalarType); }

namespace ext {
namespace {
namespace ts = torch::stable;
namespace ai = torch::aot_inductor;
using TensorH = Owned<ts::Tensor>;
using GuardH = Owned<ts::accelerator::DeviceGuard>;
using GeneratorH = Owned<at::Generator>;

ts::DeviceIndex index_arg(VALUE v) {
    auto i = integer(v);
    TORCH_CHECK(i >= std::numeric_limits<ts::DeviceIndex>::min() && i <= std::numeric_limits<ts::DeviceIndex>::max(),
                "Device index out of range");
    return static_cast<ts::DeviceIndex>(i);
}
const ts::Tensor& tensor_ref(VALUE self) {
    auto& t = TensorH::get(self);
    TORCH_CHECK(t.get(), "Moved stable::Tensor");
    TORCH_CHECK(t.defined(), "Undefined tensor");
    return t;
}

VALUE layout_value(ts::Layout layout) {
    static const std::pair<ts::Layout, const char*> names[] = {
        {ts::Layout::Strided, "strided"}, {ts::Layout::Sparse, "sparse"}, {ts::Layout::SparseCsr, "sparse_csr"},
        {ts::Layout::Mkldnn, "mkldnn"}, {ts::Layout::SparseCsc, "sparse_csc"}, {ts::Layout::SparseBsr, "sparse_bsr"},
        {ts::Layout::SparseBsc, "sparse_bsc"}, {ts::Layout::Jagged, "jagged"}};
    for (auto& [value, name] : names)
        if (value == layout) return symbol(name);
    TORCH_CHECK(false, "Unknown layout");
}
void register_tensor(VALUE k) {
    XDEF(k, "scalar_type", 0, 0, return functions::dtype_name(tensor_ref(self).scalar_type()););
    XDEF(k, "layout", 0, 0, return layout_value(tensor_ref(self).layout()););
    XDEF(k, "sizes", 0, 0, auto s = tensor_ref(self).sizes(); return jit::ints_value({s.data(), s.size()}););
    XDEF(k, "strides", 0, 0, auto s = tensor_ref(self).strides(); return jit::ints_value({s.data(), s.size()}););
    XDEF(k, "set_requires_grad", 1, 1, tensor_ref(self).set_requires_grad(RTEST(argv[0])); return self;);
    // const_data_ptr() and const_data_ptr<T>(): the template form takes the dtype and checks it.
#define DATA_PTR(name)                                                                              \
    XDEF(k, #name, 0, 1, {                                                                          \
        auto& t = tensor_ref(self);                                                                 \
        if (argc == 0) return address(t.name());                                                    \
        switch (jit::dtype(argv[0])) {                                                                \
            AT_FORALL_SCALAR_TYPES_V2(AT_WRAP(DATA_PTR_CASE_##name), AT_EXPAND(AT_ALL_SCALAR_TYPES_WITH_COMPLEX), \
                                      at::ScalarType::UInt16, at::ScalarType::UInt32, at::ScalarType::UInt64) \
            default: TORCH_CHECK(false, "stable::Tensor::" #name "<T> is not defined for this dtype"); \
        }                                                                                           \
    })
#define DATA_PTR_CASE(name, T, S) \
    case S: return address(t.name<T>());
#define DATA_PTR_CASE_const_data_ptr(T, S) DATA_PTR_CASE(const_data_ptr, T, S)
#define DATA_PTR_CASE_mutable_data_ptr(T, S) DATA_PTR_CASE(mutable_data_ptr, T, S)
    DATA_PTR(const_data_ptr);
    DATA_PTR(mutable_data_ptr);
}

// Stable::Device is a subclass of C10::Device with the same data, so every method that takes a
// c10 device accepts it; the members of torch::stable::Device run on a copy in that class.
c10::Device& device_data(VALUE v) {
    if (!rb_obj_is_kind_of(v, device_class)) throw Mismatch{};
    return *static_cast<c10::Device*>(RTYPEDDATA_DATA(v));
}
ts::Device stable_device(VALUE v) {
    auto& d = device_data(v);
    return ts::Device(d.type(), d.index());
}
c10::Device c10_device(const ts::Device& d) { return c10::Device(d.type(), static_cast<c10::DeviceIndex>(d.index())); }
void register_device(VALUE) {
    static VALUE k = define_class("Stable::Device", device_class);
    rb_gc_register_mark_object(k);
    // Device("cuda:0"), Device(DeviceType, index = -1), Device(const Device&).
    XSDEF(k, "new", 1, 2, {
        std::optional<ts::Device> d;
        if (argc == 1 && rb_obj_is_kind_of(argv[0], device_class)) {
            ts::Device source = stable_device(argv[0]);
            d.emplace(source);
        } else if (argc == 1 && RB_TYPE_P(argv[0], T_STRING)) {
            d.emplace(str(argv[0]));
        } else {
            d.emplace(device_type(argv[0]), argc == 2 ? index_arg(argv[1]) : -1);
        }
        VALUE like = wrap_device(c10_device(*d));
        VALUE out = TypedData_Wrap_Struct(self, RTYPEDDATA_TYPE(like), nullptr);
        RTYPEDDATA_DATA(out) = new c10::Device(device_data(like));
        return out;
    });
    XDEF(k, "assign", 1, 1, {
        rb_check_frozen(self);
        ts::Device target = stable_device(self);
        target = stable_device(argv[0]);
        device_data(self) = c10_device(target);
        return self;
    });
    XDEF(k, "type", 0, 0, return wrap_device_type(stable_device(self).type()););
    XDEF(k, "index", 0, 0, return INT2NUM(stable_device(self).index()););
    XDEF(k, "set_index", 1, 1, {
        rb_check_frozen(self);
        ts::Device d = stable_device(self);
        d.set_index(index_arg(argv[0]));
        device_data(self) = c10_device(d);
        return Qnil;
    });
    XDEF(k, "has_index", 0, 0, return flag(stable_device(self).has_index()););
    XDEF(k, "is_cpu", 0, 0, return flag(stable_device(self).is_cpu()););
    XDEF(k, "is_cuda", 0, 0, return flag(stable_device(self).is_cuda()););
    XDEF(k, "==", 1, 1, return flag(rb_obj_is_kind_of(argv[0], device_class) && stable_device(self) == stable_device(argv[0])););
    XDEF(k, "!=", 1, 1, return flag(!rb_obj_is_kind_of(argv[0], device_class) || stable_device(self) != stable_device(argv[0])););
    // ~Device is trivial: close only refuses later changes.
    XDEF(k, "close", 0, 0, rb_obj_freeze(self); return Qnil;);
}

// stable::Generator owns an at::Generator behind an AtenGeneratorHandle, and the Ruby object owns
// the at::Generator itself: a copy passes through the handle and shares the random state.
ts::Generator stable_generator(at::Generator& g) {
    AtenGeneratorHandle handle = nullptr;
    STABLE_TORCH_ERROR_CODE_CHECK(torch_new_generator_handle(ai::generator_pointer_to_generator_handle(&g), &handle));
    return ts::Generator(handle);
}
at::Generator& generator_ref(VALUE v) {
    auto& g = GeneratorH::get(v);
    TORCH_CHECK(g.defined(), "Undefined Generator");
    return g;
}
void register_generator(VALUE k) {
    XDEF(k, "device", 0, 0, {
        auto d = stable_generator(generator_ref(self)).device();
        return wrap_device(c10::Device(d.type(), static_cast<c10::DeviceIndex>(d.index())));
    });
    // Generator(const Generator&): shares the state of the source.
    XDEF(k, "copy", 0, 0, {
        ts::Generator source = stable_generator(generator_ref(self));
        ts::Generator copy(source);
        return GeneratorH::create(rb_obj_class(self), *ai::generator_handle_to_generator_pointer(copy.get()));
    });
    // operator=(const Generator&); assign(other, true) is operator=(Generator&&).
    XDEF(k, "assign", 1, 2, {
        auto& target = GeneratorH::get(self);
        auto& source = generator_ref(argv[0]);
        if (argc == 2 && RTEST(argv[1])) {
            if (self != argv[0]) target = std::move(source);
            return self;
        }
        ts::Generator copy = stable_generator(source);
        target = *ai::generator_handle_to_generator_pointer(copy.get());
        return self;
    });
    rb_define_method(k, "close", RUBY_METHOD_FUNC(GeneratorH::close), 0);
}

// Stream(StreamHandle) takes over the handle: here a copy of the c10 stream.
ts::accelerator::Stream stable_stream(VALUE v) {
    auto owned = std::make_unique<c10::Stream>(stream_value(v));
    return ts::accelerator::Stream(reinterpret_cast<StreamHandle>(owned.release()));
}
void register_accelerator(VALUE core) {
    VALUE ns = define_module("Stable::Accelerator");
    VALUE guard = define_class("Stable::Accelerator::DeviceGuard");
    // DeviceGuard.new(index); any other argument makes the C10::DeviceGuard of that device, as before 2.6.
    static VALUE c10_guard = rb_const_get(core, rb_intern("DeviceGuard"));
    rb_gc_register_mark_object(c10_guard);
    XSDEF(guard, "new", 1, 1, {
        if (!RB_INTEGER_TYPE_P(argv[0])) return rb_funcall_passing_block(c10_guard, rb_intern("new"), argc, argv);
        return GuardH::create(self, index_arg(argv[0]));
    });
    XDEF(guard, "set_index", 1, 1, GuardH::get(self).set_index(index_arg(argv[0])); return Qnil;);
    rb_define_method(guard, "close", RUBY_METHOD_FUNC(GuardH::close), 0);
    // Stable::Accelerator::Stream is a subclass of C10::Stream with the same data.
    static VALUE base = rb_const_get(core, rb_intern("Stream"));
    static VALUE stream = define_class("Stable::Accelerator::Stream", base);
    rb_gc_register_mark_object(stream);
    XSDEF(stream, "new", 1, 1, {
        VALUE source = rb_obj_is_kind_of(argv[0], base) ? argv[0] : rb_funcallv(base, rb_intern("new"), argc, argv);
        return wrap_stream_as(stream_value(source), self);
    });
    XDEF(stream, "id", 0, 0, return rint(stable_stream(self).id()););
    XDEF(stream, "native_handle", 0, 0, return address(stable_stream(self).nativeHandle()););
    XSDEF(ns, "get_current_stream", 1, 1, {
        auto index = index_arg(argv[0]);
        auto current = ts::accelerator::getCurrentStream(index);
        // stable::accelerator::Stream has no device: it is the current accelerator of LibTorch.
        auto type = at::accelerator::getAccelerator(true).value();
        return wrap_stream_as(c10::Stream::unpack3(current.id(), static_cast<c10::DeviceIndex>(index), type), stream);
    });
    XSDEF(ns, "get_current_device_index", 0, 0, return INT2NUM(ts::accelerator::getCurrentDeviceIndex()););
}
}  // namespace

void register_stable_additions(VALUE) {
    register_tensor(under("Stable::Tensor"));
    register_device(Qnil);
    register_generator(generator_class);
    register_accelerator(under("C10"));
}
}  // namespace ext
}  // namespace rbtorch
