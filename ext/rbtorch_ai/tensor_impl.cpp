#include "api.hpp"
#include <c10/core/DispatchKeySet.h>

namespace rbtorch {
extern VALUE storage_class;
namespace implementation {
using Keys = Owned<c10::DispatchKeySet>;
using Impl = Owned<c10::intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl>>;
using Key = c10::DispatchKey;
VALUE keys_class, impl_class, sym_class;

VALUE flag(bool value) { return value ? Qtrue : Qfalse; }

// Any key LibTorch can name, Undefined and alias keys included.
Key any_key(VALUE name) { return c10::parseDispatchKey(string_arg(name)); }

Key key(VALUE name) {
    auto k = any_key(name);
    TORCH_CHECK(k != Key::Undefined && !c10::isAliasDispatchKey(k), "Expected a concrete dispatch key");
    return k;
}

VALUE keys_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 0, 1);
    return checked([&] {
        c10::DispatchKeySet keys;
        if (argc && RB_TYPE_P(argv[0], T_ARRAY)) {
            for (long i = 0; i < RARRAY_LEN(argv[0]); ++i)
                keys = keys.add(key(rb_ary_entry(argv[0], i)));
        } else if (argc) keys = keys.add(key(argv[0]));
        return Keys::create(klass, keys);
    });
}

VALUE keys_read(VALUE self) {
    return checked([&]() -> VALUE {
        auto keys = Keys::get(self);
        auto op = rb_frame_this_func();
        if (op == rb_intern("empty")) return flag(keys.empty());
        if (op == rb_intern("raw_repr")) return ULL2NUM(keys.raw_repr());
        if (op == rb_intern("index_of_highest_bit")) return INT2NUM(keys.indexOfHighestBit());
        if (op == rb_intern("get_backend_index")) return ULL2NUM(keys.getBackendIndex());
        if (op == rb_intern("highest_backend_key")) return ID2SYM(rb_intern(c10::toString(keys.highestBackendKey())));
        auto k = op == rb_intern("highest_functionality_key") ? keys.highestFunctionalityKey() :
                                                                keys.highestPriorityTypeId();
        return ID2SYM(rb_intern(c10::toString(k)));
    });
}

VALUE keys_op(VALUE self, VALUE arg) {
    return checked([&]() -> VALUE {
        auto a = Keys::get(self);
        auto op = rb_frame_this_func();
        if (op == rb_intern("has")) return flag(a.has(key(arg)));
        if (op == rb_intern("remove")) return Keys::create(keys_class, a.remove(key(arg)));
        if (!rb_typeddata_is_kind_of(arg, &Keys::type)) {
            if (op == rb_intern("add")) return Keys::create(keys_class, a.add(key(arg)));
            if (op == rb_intern("==")) return Qfalse;
            if (op == rb_intern("!=")) return Qtrue;
            throw Mismatch{};
        }
        auto b = Keys::get(arg);
        if (op == rb_intern("==")) return flag(a == b);
        if (op == rb_intern("!=")) return flag(a != b);
        if (op == rb_intern("has_all")) return flag(a.has_all(b));
        if (op == rb_intern("is_superset_of")) return flag(a.isSupersetOf(b));
        if (op == rb_intern("add")) return Keys::create(keys_class, a.add(b));
        if (op == rb_intern("|")) return Keys::create(keys_class, a | b);
        if (op == rb_intern("&")) return Keys::create(keys_class, a & b);
        if (op == rb_intern("^")) return Keys::create(keys_class, a ^ b);
        return Keys::create(keys_class, a - b);
    });
}

VALUE get_impl(VALUE self) {
    return checked([&] {
        const auto& t = tensor(self);
        TORCH_CHECK(t.defined(), "Undefined tensor");
        return Impl::create(impl_class, t.getIntrusivePtr());
    });
}

VALUE output(bool v) { return flag(v); }
VALUE output(int64_t v) { return LL2NUM(v); }
VALUE output(const c10::SymInt& v) { return Owned<c10::SymInt>::create(sym_class, v); }

template<class T>
VALUE output(c10::ArrayRef<T> data) {
    VALUE result = rb_ary_new_capa(data.size());
    for (const auto& v : data) rb_ary_push(result, output(v));
    return result;
}

VALUE read(VALUE self) {
    return checked([&]() -> VALUE {
        auto& t = *Impl::get(self);
        auto op = rb_frame_this_func();
        if (op == rb_intern("key_set")) return Keys::create(keys_class, t.key_set());
        if (op == rb_intern("device")) return wrap_device(t.device());
        if (op == rb_intern("device_type")) return ID2SYM(rb_intern(c10::DeviceTypeName(t.device_type(), true).c_str()));
        if (op == rb_intern("get_device")) return INT2NUM(t.get_device());
        if (op == rb_intern("itemsize")) return SIZET2NUM(t.itemsize());
        if (op == rb_intern("storage")) return Owned<c10::Storage>::create(storage_class, t.storage());
        if (op == rb_intern("storage_initialized")) {
            TORCH_CHECK(t.has_storage(), "Tensor has no storage");
            return flag(t.storage_initialized());
        }
#define DEFAULT_QUERY(name) if (op == rb_intern(#name)) return output(t.name())
        DEFAULT_QUERY(dim_default); DEFAULT_QUERY(numel_default); DEFAULT_QUERY(storage_offset_default);
        DEFAULT_QUERY(sizes_default); DEFAULT_QUERY(strides_default); DEFAULT_QUERY(sym_sizes_default);
        DEFAULT_QUERY(sym_numel_default); DEFAULT_QUERY(sym_strides_default); DEFAULT_QUERY(sym_storage_offset_default);
        DEFAULT_QUERY(is_non_overlapping_and_dense_default); DEFAULT_QUERY(is_python_dispatch);
        DEFAULT_QUERY(_is_zerotensor);
#undef DEFAULT_QUERY
#define QUERY(name) if (op == rb_intern(#name)) return output(t.name())
#include "tensor_impl.inc"
#undef QUERY
        throw Mismatch{};
    });
}

VALUE dimension(VALUE self, VALUE arg) {
    return checked([&] {
        auto& t = *Impl::get(self);
        auto d = integer(arg);
        TORCH_CHECK(d >= -t.dim() && d < t.dim(), "Invalid dimension");
        if (d < 0) d += t.dim();
        auto op = rb_frame_this_func();
        if (op == rb_intern("size")) return output(t.size(d));
        if (op == rb_intern("sym_size")) return output(t.sym_size(d));
        return output(t.stride(d));
    });
}

VALUE contiguous(int argc, VALUE* argv, VALUE self) {
    rb_check_arity(argc, 0, 1);
    return checked([&] {
        auto format = argc ? argument(argv[0], c10::MemoryFormatType::get()).toMemoryFormat() :
                             at::MemoryFormat::Contiguous;
        auto& t = *Impl::get(self);
        auto op = rb_frame_this_func();
        if (op == rb_intern("is_contiguous_default")) return flag(t.is_contiguous_default(format));
        if (op == rb_intern("is_strides_like")) return flag(t.is_strides_like(format));
        if (op == rb_intern("is_strides_like_default")) return flag(t.is_strides_like_default(format));
        return flag(t.is_contiguous(format));
    });
}

VALUE storage_device(VALUE self) {
    return checked([&] {
        auto& storage = Owned<c10::Storage>::get(self);
        TORCH_CHECK(storage, "Empty storage");
        auto device = storage.device_type();
        return ID2SYM(rb_intern(c10::DeviceTypeName(device, true).c_str()));
    });
}

void register_all(VALUE core, VALUE tensors) {
    sym_class = rb_const_get(core, rb_intern("SymInt"));
    keys_class = rb_define_class_under(core, "DispatchKeySet", rb_cObject);
    impl_class = rb_define_class_under(core, "TensorImpl", rb_cObject);
    for (auto ptr : {&sym_class, &keys_class, &impl_class}) rb_global_variable(ptr);
    rb_undef_alloc_func(keys_class);
    rb_undef_alloc_func(impl_class);
    rb_define_singleton_method(keys_class, "new", RUBY_METHOD_FUNC(keys_new), -1);
    for (auto name : {"empty", "raw_repr", "index_of_highest_bit", "get_backend_index",
                      "highest_backend_key", "highest_functionality_key", "highest_priority_type_id"})
        rb_define_method(keys_class, name, RUBY_METHOD_FUNC(keys_read), 0);
    for (auto name : {"has", "add", "remove", "has_all", "is_superset_of", "|", "&", "^", "-", "==", "!="})
        rb_define_method(keys_class, name, RUBY_METHOD_FUNC(keys_op), 1);
    rb_define_method(tensors, "get_intrusive_ptr", RUBY_METHOD_FUNC(get_impl), 0);
    rb_define_method(storage_class, "device_type", RUBY_METHOD_FUNC(storage_device), 0);
    for (auto name : {"key_set", "device", "device_type", "get_device", "itemsize", "storage", "storage_initialized"})
        rb_define_method(impl_class, name, RUBY_METHOD_FUNC(read), 0);
#define QUERY(name) rb_define_method(impl_class, #name, RUBY_METHOD_FUNC(read), 0)
#include "tensor_impl.inc"
#undef QUERY
    for (auto name : {"size", "sym_size", "stride"}) rb_define_method(impl_class, name, RUBY_METHOD_FUNC(dimension), 1);
    for (auto name : {"dim_default", "numel_default", "storage_offset_default", "sizes_default", "strides_default",
                      "sym_sizes_default", "sym_numel_default", "sym_strides_default", "sym_storage_offset_default",
                      "is_non_overlapping_and_dense_default", "is_python_dispatch", "_is_zerotensor"})
        rb_define_method(impl_class, name, RUBY_METHOD_FUNC(read), 0);
    for (auto name : {"is_contiguous", "is_contiguous_default", "is_strides_like", "is_strides_like_default"})
        rb_define_method(impl_class, name, RUBY_METHOD_FUNC(contiguous), -1);
}
}
}
