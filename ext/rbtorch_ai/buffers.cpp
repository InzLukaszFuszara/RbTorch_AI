// SPDX-License-Identifier: GPL-3.0-only
#include <c10/core/SymbolicShapeMeta.h>
#include "api.hpp"
#include <c10/core/CPUAllocator.h>

extern "C" int ruby_thread_has_gvl_p();

namespace rbtorch {
extern VALUE storage_class;
namespace functions {
c10::ScalarType dtype_arg(VALUE);
VALUE dtype_name(c10::ScalarType);
VALUE layout_name(c10::Layout);
std::vector<int64_t> values(VALUE, bool);
}
namespace implementation { extern VALUE impl_class; }
namespace buffers {
using namespace c10;
using Store = Owned<Storage>;
using Alloc = Owned<Allocator*>;
using Version = Owned<VariableVersion>;
using Impl = Owned<intrusive_ptr<TensorImpl, UndefinedTensorImpl>>;
using Keys = Owned<DispatchKeySet>;
using Index = Owned<SymInt>;
VALUE ptr, allocator, storage_impl, version, sym;
#define IS(k) (id == rb_intern(#k))
VALUE flag(bool x) { return x ? Qtrue : Qfalse; }
VALUE address(const void* p) { return p ? ULL2NUM(reinterpret_cast<uintptr_t>(p)) : Qnil; }
size_t bytes(VALUE v) {
    auto n = rb_typeddata_is_kind_of(v, &Index::type) ? Index::get(v).expect_int() : integer(v);
    TORCH_CHECK(n >= 0 && uint64_t(n) <= SIZE_MAX, "Expected byte count");
    return n;
}
Storage& store(VALUE v) {
    auto& s = Store::get(v);
    TORCH_CHECK(s, "Empty storage");
    return s;
}
void exclusive(const Storage& s) {
    TORCH_CHECK(s.unique() && s.device_type() == kCPU, "Expected unshared CPU storage");
}
// References keep their storage alive and resolve the pointer again on each access.
struct Buffer {
    DataPtr data;
    size_t size = 0;
    Storage owner;
    bool writable = true;
    Buffer() = default;
    Buffer(DataPtr p, size_t n) : data(std::move(p)), size(n) {}
    Buffer(Storage s, bool write) : owner(std::move(s)), writable(write) {}
    const DataPtr& read() const { return owner ? owner.data_ptr() : data; }
    DataPtr& write() {
        TORCH_CHECK(writable, "Read-only data pointer");
        return owner ? owner.mutable_data_ptr() : data;
    }
    void check(size_t n) const {
        TORCH_CHECK(n <= (owner ? owner.nbytes() : size) && (n == 0 || read().get()), "Buffer too small");
        TORCH_CHECK(read().device().is_cpu(), "Expected CPU buffer");
    }
    DataPtr take(size_t n) {
        TORCH_CHECK(!owner, "Cannot transfer a borrowed pointer");
        check(n);
        size = 0;
        return std::exchange(data, DataPtr{});
    }
};
using Buf = Owned<Buffer>;
using Deleter = Owned<DeleterFnPtr>;
VALUE deleter;
VALUE wrap_deleter(DeleterFnPtr d) { return d ? Deleter::create(deleter, d) : Qnil; }
VALUE get_allocator(VALUE, VALUE v) {
    return checked([&] {
        TORCH_CHECK(as_device(v).is_cpu(), "Only CPU allocator is supported");
        return Alloc::create(allocator, GetAllocator(kCPU));
    });
}
VALUE allocator_set(VALUE,VALUE device,VALUE value) {
    return checked([&] {
        auto a = Alloc::get(value);
        TORCH_CHECK(as_device(device).is_cpu() && a == GetAllocator(kCPU), "Expected current CPU allocator");
        SetAllocator(kCPU,a);
        return Qnil;
    });
}
VALUE allocator_init(VALUE klass,VALUE value) {
    return checked([&] {
        auto a = Alloc::get(value);
        TORCH_CHECK(a == GetAllocator(kCPU), "Expected current CPU allocator");
        return Owned<AllocatorRegisterer<kCPU>>::create(klass,AllocatorRegisterer<kCPU>(a));
    });
}
VALUE deprecated(VALUE) { return checked([] { warnDeprecatedDataPtr(); return Qnil; }); }
VALUE alloc_read(VALUE self) {
    return checked([&] { return wrap_deleter(Alloc::get(self)->raw_deleter()); });
}
VALUE allocate(VALUE self, VALUE size) {
    ID id = rb_frame_this_func();
    return checked([&] {
        auto n = bytes(size);
        auto a = Alloc::get(self);
        if (IS(raw_allocate)) {
            TORCH_CHECK(a->raw_deleter(), "Allocator does not support raw pointers");
            auto p = a->raw_allocate(n);
            return Buf::create(ptr, DataPtr(p, p, a->raw_deleter(), Device(kCPU)), n);
        }
        return Buf::create(ptr, a->allocate(n), n);
    });
}
VALUE alloc_use(VALUE self, VALUE v) {
    ID id = rb_frame_this_func();
    return checked([&]() -> VALUE {
        auto a = Alloc::get(self);
        auto& b = Buf::get(v);
        if (IS(is_simple_data_ptr)) return flag(a->is_simple_data_ptr(b.read()));
        TORCH_CHECK(!b.owner && a->raw_deleter() && b.data.get_deleter() == a->raw_deleter()
                    && b.data.get_context() == b.data.get(), "Incompatible allocation");
        a->raw_deallocate(b.data.release_context());
        b.data.clear();
        b.size = 0;
        return Qnil;
    });
}
VALUE alloc_clone(VALUE self, VALUE v, VALUE count) {
    return checked([&] {
        auto n = bytes(count);
        auto& b = Buf::get(v);
        b.check(n);
        auto a = Alloc::get(self);
        return Buf::create(ptr, n ? a->clone(b.read().get(), n) : a->allocate(0), n);
    });
}
VALUE copy(VALUE self, VALUE target, VALUE source, VALUE count) {
    return checked([&] {
        auto n = bytes(count);
        auto& a = Buf::get(target);
        auto& b = Buf::get(source);
        a.check(n);
        b.check(n);
        if (n && a.read().get() != b.read().get()) Alloc::get(self)->copy_data(a.write().get(), b.read().get(), n);
        return Qnil;
    });
}
VALUE ptr_new(int argc, VALUE* args, VALUE klass) {
    rb_check_arity(argc, 0, 4);
    if (argc == 1 || argc == 3) rb_error_arity(argc, 2, 2);
    return checked([&] {
        if (!argc) return Buf::create(klass);
        TORCH_CHECK(as_device(args[argc-1]).is_cpu(), "Expected CPU");
        auto& b = Buf::get(args[0]);
        if (argc == 4) {
            TORCH_CHECK(args[0] == args[1] && Deleter::get(args[2]) == b.read().get_deleter(), "Mismatched owner");
            auto n = b.size;
            return Buf::create(klass, b.take(n), n);
        }
        TORCH_CHECK(b.owner, "Use a storage-backed pointer for a borrowed view");
        return Buf::create(klass, b.owner, b.writable);
    });
}
VALUE ptr_read(VALUE self) {
    auto id = rb_frame_this_func();
    return checked([&]() -> VALUE {
        auto& b = Buf::get(self);
        if (IS(get)) return address(b.read().get());
        if (IS(mutable_get)) return address(b.write().get());
        if (IS(get_context)) return address(b.read().get_context());
        if (IS(get_deleter)) return wrap_deleter(b.read().get_deleter());
        if (IS(device)) return wrap_device(b.read().device());
        if (IS(to_bool)) return flag(bool(b.read()));
        TORCH_CHECK(!b.owner, "Cannot clear borrowed pointer");
        if (IS(clear)) { b.data.clear(); b.size = 0; return Qnil; }
        auto n = b.size;
        return Buf::create(ptr, b.take(n), n);
    });
}
VALUE ptr_equal(VALUE self, VALUE other) {
    return checked([&] { return flag(NIL_P(other) ? !Buf::get(self).read() : self == other); });
}
VALUE ptr_cast(VALUE self, VALUE d) {
    return checked([&] { return address(Buf::get(self).read().cast_context<void>(Deleter::get(d))); });
}
VALUE storage_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 0, 4);
    return checked([&] {
        if (!argc) return Store::create(klass);
        if (argc == 1 && rb_typeddata_is_kind_of(argv[0], &Store::type)) return Store::create(klass, store(argv[0]));
        auto n = bytes(argv[0]);
        bool supplied = argc > 1 && rb_typeddata_is_kind_of(argv[1], &Buf::type);
        int i = supplied ? 2 : 1;
        if (argc > i + 2) throw Mismatch{};
        auto a = argc > i && !NIL_P(argv[i]) ? Alloc::get(argv[i]) : GetAllocator(kCPU);
        bool resize = argc > i+1 && boolean(argv[i+1]);
        if (supplied && rb_typeddata_is_kind_of(argv[0], &Index::type))
            return Store::create(klass, Storage::use_byte_size_t(), Index::get(argv[0]), Buf::get(argv[1]).take(n), a, resize);
        if (supplied)
            return Store::create(klass, Storage::use_byte_size_t(), n, Buf::get(argv[1]).take(n), a, resize);
        return Store::create(klass, Storage::use_byte_size_t(), SymInt(int64_t(n)), a, resize);
    });
}
VALUE make_store(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 4, 5);
    return checked([&] {
        if (argc == 5 && !NIL_P(argv[4]) && !as_device(argv[4]).is_cpu()) throw Mismatch{};
        auto n = bytes(argv[0]);
        auto a = Alloc::get(argv[2]);
        auto resize = boolean(argv[3]);
        return Store::create(storage_impl, make_storage_impl(StorageImpl::use_byte_size_t(), SymInt(int64_t(n)),
            Buf::get(argv[1]).take(n), a, resize, Device(kCPU)));
    });
}
VALUE storage_read(VALUE self) {
    auto id = rb_frame_this_func();
    return checked([&]() -> VALUE {
        auto& s = store(self);
        auto p = s.unsafeGetStorageImpl();
        if (IS(unsafe_get_storage_impl)) return Store::create(storage_impl, s);
        if (IS(unsafe_release_storage_impl)) return Store::create(storage_impl, std::move(s));
        if (IS(allocator)) return s.allocator() == GetAllocator(kCPU) ? Alloc::create(allocator, s.allocator()) : Qnil;
        if (IS(received_cuda)) return flag(p->received_cuda());
        if (IS(data_ptr)) { s.data_ptr(); return Buf::create(ptr, s, false); }
        if (IS(mutable_data_ptr)) { s.mutable_data_ptr(); return Buf::create(ptr, s, true); }
        if (IS(mutable_data)) return address(s.mutable_data());
        if (IS(throw_data_ptr_access_error)) p->throw_data_ptr_access_error();
        exclusive(s);
        if (IS(reset_legacy)) { TORCH_CHECK(s.allocator() && s.resizable(), "Not resizable"); s.reset_legacy(); }
        else if (IS(reset)) p->reset();
        else if (IS(release_resources)) p->release_resources();
        else if (IS(set_throw_on_mutable_data_ptr)) p->set_throw_on_mutable_data_ptr();
        else if (IS(set_warn_deprecated_on_mutable_data_ptr)) p->set_warn_deprecated_on_mutable_data_ptr();
        return Qnil;
    });
}
VALUE storage_write(VALUE self, VALUE value) {
    auto id = rb_frame_this_func();
    return checked([&]() -> VALUE {
        auto& s = store(self);
        exclusive(s);
        auto p = s.unsafeGetStorageImpl();
        if (IS(set_nbytes) || IS(unsafe_set_nbytes)) {
            size_t n = bytes(value);
            TORCH_CHECK(n <= s.nbytes(), "Cannot exceed allocated size");
            if (IS(unsafe_set_nbytes)) p->unsafe_set_nbytes(n);
            else if (rb_typeddata_is_kind_of(value, &Index::type)) s.set_nbytes(Index::get(value));
            else s.set_nbytes(n);
        } else if (IS(set_allocator)) p->set_allocator(Alloc::get(value));
        else if (IS(set_resizable)) {
            TORCH_CHECK(s.allocator() || !boolean(value), "Missing allocator");
            p->set_resizable(boolean(value));
        } else if (IS(set_received_cuda)) p->set_received_cuda(boolean(value));
        else if (IS(release_data_and_set_meta_custom_data_ptr_error_msg_))
            p->release_data_and_set_meta_custom_data_ptr_error_msg_(NIL_P(value) ? std::nullopt : std::optional<std::string>(string_arg(value)));
        else {
            auto n = s.nbytes();
            auto data = Buf::get(value).take(n);
            if (IS(set_data_ptr)) return Buf::create(ptr, s.set_data_ptr(std::move(data)), n);
            s.set_data_ptr_noswap(std::move(data));
        }
        return Qnil;
    });
}
// Pluggable materialization: MaterializeFn is a plain function, so the blocks are found by StorageImpl.
VALUE materializers;
void run_materializer(StorageImpl* impl) {
    TORCH_CHECK(ruby_thread_has_gvl_p(), "The materializer requires a Ruby thread");
    VALUE key = address(impl);
    VALUE block = rb_hash_delete(materializers, key);
    TORCH_CHECK(!NIL_P(block), "Missing materializer block");
    impl->clear_materializer();  // the block may read the storage
    VALUE handle = Store::create(storage_impl, Storage(intrusive_ptr<StorageImpl>::reclaim_copy(impl)));
    auto run = [&] { return rb_funcall(block, rb_intern("call"), 1, handle); };
    protect(run);
}
VALUE storage_materializer(VALUE self) {
    auto id = rb_frame_this_func();
    VALUE block = IS(set_materializer) ? rb_block_proc() : Qnil;
    return checked([&]() -> VALUE {
        auto p = store(self).unsafeGetStorageImpl();
        if (IS(has_materializer)) return flag(p->has_materializer());
        if (IS(throw_on_immutable_data_ptr)) return flag(p->throw_on_immutable_data_ptr());
        if (IS(throw_on_mutable_data_ptr)) return flag(p->throw_on_mutable_data_ptr());
        if (IS(clear_data_ptr_access_error_msg_)) p->clear_data_ptr_access_error_msg_();
        else if (IS(clear_materializer)) {
            p->clear_materializer();
            rb_hash_delete(materializers, address(p));
        } else {
            p->set_materializer(run_materializer);
            rb_hash_aset(materializers, address(p), block);
        }
        return Qnil;
    });
}
VALUE storage_swap(VALUE self, VALUE other) {
    return checked([&] {
        auto& a = store(self);
        auto& b = store(other);
        if (CLASS_OF(self) == storage_impl) a.unsafeGetStorageImpl()->swap_data_ptr(*b.unsafeGetStorageImpl());
        else a.swap_data_ptr(b);
        return Qnil;
    });
}
VALUE share(int argc, VALUE* args, VALUE self) {
    rb_check_arity(argc, 2, 3);
    return checked([&] {
        auto& s = store(self);
        exclusive(s);
        auto n = bytes(args[1]);
        auto& b = Buf::get(args[0]);
        if (argc == 3 && Deleter::get(args[2]) != b.read().get_deleter()) throw Mismatch{};
        s.UniqueStorageShareExternalPointer(b.take(n), n);
        return Qnil;
    });
}
VALUE shared(VALUE, VALUE a, VALUE b) {
    return checked([&] { return flag(isSharedStorageAlias(store(a), store(b))); });
}
#define CLASS(k, name, parent) k = rb_define_class_under(core, name, parent); rb_undef_alloc_func(k)
#define METHODS(k, fn, n, ...) for (auto m : {__VA_ARGS__}) rb_define_method(k, m, RUBY_METHOD_FUNC(fn), n)
#define FACTORY(k, fn, n, ...) for (auto m : {__VA_ARGS__}) rb_define_singleton_method(k, m, RUBY_METHOD_FUNC(fn), n)
TensorImpl& writable(VALUE);
using Backend = Owned<intrusive_ptr<c10::BackendMeta>>;
using Extra = Owned<std::unique_ptr<ExtraMeta>>;
VALUE backend_class, extra_class;
std::optional<std::string> message(VALUE v) {
    return NIL_P(v) ? std::nullopt : std::optional<std::string>(string_arg(v));
}
VALUE new_backend(VALUE k) {
    return checked([&] { return Backend::create(k,make_intrusive<c10::BackendMeta>()); });
}
VALUE clone_backend(VALUE self) {
    return checked([&] {
        auto p = Backend::get(self);
        return Backend::create(backend_class,p->clone(p));
    });
}
VALUE new_extra(int n,VALUE* a,VALUE k) {
    rb_check_arity(n,0,4);
    return checked([&] {
        if (!n) return Extra::create(k,std::make_unique<ExtraMeta>());
        if (n==1 && rb_typeddata_is_kind_of(a[0],&Extra::type))
            return Extra::create(k,std::make_unique<ExtraMeta>(*Extra::get(a[0])));
        return Extra::create(k,std::make_unique<ExtraMeta>(
            NIL_P(a[0]) ? nullptr : std::make_unique<SymbolicShapeMeta>(Owned<SymbolicShapeMeta>::get(a[0])),
            n>1 && !NIL_P(a[1]) ? Backend::get(a[1]) : nullptr,
            n>2 ? message(a[2]) : std::nullopt, n>3 ? message(a[3]) : std::nullopt));
    });
}
VALUE clone_extra(VALUE self) {
    return checked([&] { return Extra::create(extra_class,Extra::get(self)->clone()); });
}
VALUE storage_meta(VALUE self) {
    return checked([&]() -> VALUE {
        ID id = rb_frame_this_func();
        auto& s = store(self);
        auto p = s.unsafeGetStorageImpl();
        if (IS(pyobj_slot)) return address(p->pyobj_slot());
        if (IS(get_extra_meta)) {
            auto& msg = p->get_extra_meta().custom_data_ptr_error_msg_;
            return msg ? ruby_string(*msg) : Qnil;
        }
        exclusive(s);
        s.mutable_data_ptr();
        p->_mutable_data_ptr_no_checks();
        return Buf::create(ptr,s,true);
    });
}
VALUE replace_deleter(VALUE self,VALUE expected,VALUE replacement) {
    return checked([&] {
        auto& b = Buf::get(self);
        auto d = Deleter::get(replacement);
        TORCH_CHECK(!b.owner && d==b.data.get_deleter(), "Cannot change allocator");
        return flag(b.data.compare_exchange_deleter(Deleter::get(expected),d));
    });
}
VALUE tag_buffer(VALUE self,VALUE device) {
    return checked([&] {
        auto& b = Buf::get(self);
        auto d = as_device(device);
        TORCH_CHECK(!b.owner && d.is_cpu());
        b.data.unsafe_set_device(d);
        return Qnil;
    });
}
VALUE metadata(VALUE self,VALUE value) {
    return checked([&] {
        ID id = rb_frame_this_func();
        auto& t = writable(self);
        if (IS(set_backend_meta)) t.set_backend_meta(NIL_P(value) ? nullptr : Backend::get(value));
        else if (IS(set_autograd_meta)) {
            TORCH_CHECK(NIL_P(value));
            t.set_autograd_meta(nullptr);
        } else if (IS(release_storage_and_set_meta_custom_data_ptr_error_msg_))
            t.release_storage_and_set_meta_custom_data_ptr_error_msg_(message(value));
        else if (IS(_change_backend_component_keys)) {
            auto d = as_device(value);
            TORCH_CHECK(d.is_cpu());
            t._change_backend_component_keys(d);
        } else if (IS(set_custom_sizes_strides) || IS(set_python_custom_sizes_strides)) {
            auto policy = integer(value);
            TORCH_CHECK(policy>=0 && policy<=2);
            auto mode = TensorImpl::SizesStridesPolicy(policy);
            if (IS(set_custom_sizes_strides)) t.set_custom_sizes_strides(mode);
            else { TORCH_CHECK(!policy); t.set_python_custom_sizes_strides(mode); }
        } else if (IS(set_custom_device)) t.set_custom_device(boolean(value));
        else if (IS(set_custom_layout)) t.set_custom_layout(boolean(value));
        else {
            TORCH_CHECK(!boolean(value), "Python interpreter required for activation");
            if (IS(set_python_custom_device)) t.set_python_custom_device(false);
            else if (IS(set_python_custom_layout)) t.set_python_custom_layout(false);
            else t.set_python_dispatch(false);
        }
        return Qnil;
    });
}
VALUE backend_info(VALUE self) {
    return checked([&]() -> VALUE {
        auto p = Impl::get(self)->get_backend_meta_intrusive_ptr();
        return p ? Backend::create(backend_class,std::move(p)) : Qnil;
    });
}
VALUE replace_storage(int n,VALUE* a,VALUE self) {
    ID id = rb_frame_this_func();
    int count = IS(set_storage_keep_dtype) ? 1 : IS(set_storage_and_dtype) ? 2 : 3;
    rb_check_arity(n,count,count);
    return checked([&] {
        auto& t = writable(self);
        TORCH_CHECK(t.is_contiguous() && t.storage_offset()==0);
        auto type = n==1 ? t.dtype() : scalarTypeToTypeMeta(functions::dtype_arg(a[1]));
        TORCH_CHECK(!isQIntType(typeMetaToScalarType(type)));
        if (n==3) {
            auto size = bytes(a[2]);
            TORCH_CHECK(uint64_t(t.numel())<=size/type.itemsize());
            t.ShareExternalPointer(Buf::get(a[0]).take(size),type,size);
        } else {
            auto s = store(a[0]);
            TORCH_CHECK(s.device().is_cpu() && uint64_t(t.numel())<=s.nbytes()/type.itemsize());
            TORCH_CHECK(!t.numel() || s.data());
            if (n==1) t.set_storage_keep_dtype(s);
            else t.set_storage_and_dtype(s,type);
        }
        return Qnil;
    });
}
VALUE grow(int n,VALUE* a,VALUE self) {
    ID id = rb_frame_this_func();
    int count = IS(reserve_space) ? 1 : 2;
    rb_check_arity(n,count,count);
    return checked([&] {
        auto& t = writable(self);
        auto size = integer(a[0]);
        TORCH_CHECK(t.dim()>0 && t.is_contiguous() && !t.storage_offset() && t.storage().unique() &&
                    t.storage().resizable() && size>=0 && size<=INT32_MAX && t.size(0)<=INT32_MAX);
        int64_t bytes_per_row = t.itemsize();
        for (int i=1;i<t.dim();++i) {
            TORCH_CHECK(t.size(i)>0 && t.size(i)<=INT64_MAX/bytes_per_row);
            bytes_per_row *= t.size(i);
        }
        TORCH_CHECK(size+t.size(0)<=INT64_MAX/bytes_per_row/2);
        if (n==1) t.ReserveSpace(size);
        else {
            auto growth = integer(a[1]);
            TORCH_CHECK(growth>=0 && growth<=100);
            t.Extend(size,float(growth));
        }
        return Qnil;
    });
}
VALUE forward_grad(int n,VALUE* a,VALUE self) {
    ID id = rb_frame_this_func();
    int count = IS(_fw_grad) ? 2 : 4;
    rb_check_arity(n,count,count);
    return checked([&]() -> VALUE {
        auto tensor = require_tensor(a[n==2?0:1]);
        auto& impl = Impl::get(self);
        TORCH_CHECK(tensor.unsafeGetTensorImpl()==impl.get());
        auto level = bytes(a[n==2?1:2]);
        if (n==4) {
            impl->_set_fw_grad(require_tensor(a[0]),tensor,level,boolean(a[3]));
            return Qnil;
        }
        auto& grad = impl->_fw_grad(level,tensor);
        return grad.defined() ? wrap_tensor(grad) : Qnil;
    });
}
using Context = Owned<InefficientStdFunctionContext>;
using Placement = Owned<PlacementDeleteContext>;

// Only native deleters may run on allocator threads.
VALUE context_new(VALUE klass, VALUE source) {
    return checked([&] {
        if (rb_typeddata_is_kind_of(source,&Context::type))
            return Context::create(klass,std::move(Context::get(source)));
        auto& b = Buf::get(source);
        auto data = std::make_shared<DataPtr>(b.take(b.size));
        return Context::create(klass,data->get(),[data](void*) { data->clear(); });
    });
}
VALUE context_move(VALUE self,VALUE other) {
    return checked([&] {
        auto& target = Context::get(self);
        auto& source = Context::get(other);
        if (self != other) {
            target.~InefficientStdFunctionContext();
            new (&target) InefficientStdFunctionContext(std::move(source));
        }
        return self;
    });
}
void destroy_bytes(void*,size_t) {} // uint8_t has a trivial destructor.
VALUE placement_new(VALUE klass, VALUE source) {
    return checked([&] {
        auto& b = Buf::get(source);
        auto size = b.size;
        return Placement::create(klass,b.take(size),destroy_bytes,size);
    });
}
template<bool placement> VALUE context_ptr(VALUE,VALUE source) {
    return checked([&] {
        auto& b = Buf::get(source);
        auto size = b.size;
        auto raw = b.take(size);
        if constexpr (placement)
            return Buf::create(ptr,PlacementDeleteContext::makeDataPtr(std::move(raw),destroy_bytes,size,kCPU),size);
        auto data = std::make_shared<DataPtr>(std::move(raw));
        return Buf::create(ptr,InefficientStdFunctionContext::makeDataPtr(
            data->get(),[data](void*) { data->clear(); },kCPU),size);
    });
}
VALUE reset_ptr(VALUE self,VALUE value) {
    return checked([&] {
        auto& b = Buf::get(self);
        TORCH_CHECK(!b.owner && NIL_P(value),"Only null reset of standalone buffers is supported");
        bool done = b.write().unsafe_reset_data_and_ctx(nullptr);
        if (done) b.size = 0;
        return done ? Qtrue : Qfalse;
    });
}
VALUE size_check(VALUE) {
    return C10_TensorImpl_Size_Check_Dummy_Class<>::check_sizes() ? Qtrue : Qfalse;
}
VALUE borrow_tag(VALUE klass) {
    return checked([&] { return Owned<Storage::unsafe_borrow_t>::create(klass); });
}
VALUE gathered(VALUE klass) {
    return checked([&] { return Owned<GatheredContext>::create(klass); });
}
void register_tensor(VALUE);
void register_all(VALUE core) {
    CLASS(ptr,"DataPtr",rb_cObject);
    VALUE context, placement, gathered_class;
    CLASS(context,"InefficientStdFunctionContext",rb_cObject);
    CLASS(placement,"PlacementDeleteContext",rb_cObject);
    CLASS(gathered_class,"GatheredContext",rb_cObject);
    FACTORY(context,context_new,1,"new");
    FACTORY(placement,placement_new,1,"new");
    FACTORY(gathered_class,gathered,0,"new");
    FACTORY(context,context_ptr<false>,1,"make_data_ptr");
    FACTORY(placement,context_ptr<true>,1,"make_data_ptr");
    METHODS(context,context_move,1,"assign");
    METHODS(context,Context::close,0,"close");
    METHODS(placement,Placement::close,0,"close");
    METHODS(gathered_class,Owned<GatheredContext>::close,0,"close");
    METHODS(ptr,reset_ptr,1,"unsafe_reset_data_and_ctx");
    FACTORY(core,size_check,0,"check_tensor_impl_sizes");
    auto tag = rb_define_class_under(storage_class,"UnsafeBorrowT",rb_cObject);
    rb_undef_alloc_func(tag);
    FACTORY(tag,borrow_tag,0,"new");
    CLASS(allocator,"Allocator",rb_cObject);
    CLASS(deleter,"Deleter",rb_cObject);
    CLASS(storage_impl,"StorageImpl",storage_class);
    version = rb_const_get(core, rb_intern("VariableVersion"));
    sym = rb_const_get(core, rb_intern("SymInt"));
    for (auto p : {&ptr,&allocator,&storage_impl,&deleter,&version,&sym}) rb_global_variable(p);
    FACTORY(core,get_allocator,1,"get_allocator");
    auto reg = rb_define_class_under(core,"AllocatorRegisterer",rb_cObject);
    rb_undef_alloc_func(reg);
    FACTORY(reg,allocator_init,1,"new");
    FACTORY(core,allocator_set,2,"set_allocator");
    FACTORY(core,deprecated,0,"warn_deprecated_data_ptr");
    FACTORY(core,make_store,-1,"make_storage_impl");
    FACTORY(core,shared,2,"is_shared_storage_alias");
    METHODS(allocator,allocate,1,"allocate","raw_allocate");
    METHODS(allocator,alloc_read,0,"raw_deleter");
    METHODS(allocator,alloc_use,1,"is_simple_data_ptr","raw_deallocate");
    METHODS(allocator,alloc_clone,2,"clone");
    METHODS(allocator,copy,3,"copy_data");
    METHODS(allocator,Alloc::close,0,"close");
    FACTORY(ptr,ptr_new,-1,"new");
    METHODS(ptr,ptr_read,0,"clear","device","get","mutable_get","to_bool","get_context","get_deleter","release_context","move_context");
    METHODS(ptr,ptr_equal,1,"==");
    METHODS(ptr,ptr_cast,1,"cast_context");
    FACTORY(storage_class,storage_new,-1,"new");
    METHODS(storage_class,storage_read,0,"allocator","data_ptr","mutable_data_ptr","mutable_data","reset_legacy",
        "unsafe_get_storage_impl","unsafe_release_storage_impl");
    METHODS(storage_class,storage_write,1,"set_nbytes","set_data_ptr","set_data_ptr_noswap");
    METHODS(storage_class,share,-1,"unique_storage_share_external_pointer");
    METHODS(storage_impl,storage_read,0,"reset","received_cuda","release_resources","set_throw_on_mutable_data_ptr",
        "set_warn_deprecated_on_mutable_data_ptr","throw_data_ptr_access_error");
    METHODS(storage_impl,storage_write,1,"set_resizable","set_allocator","set_received_cuda","unsafe_set_nbytes",
        "release_data_and_set_meta_custom_data_ptr_error_msg_");
    materializers = rb_hash_new();
    rb_global_variable(&materializers);
    METHODS(storage_impl,storage_materializer,0,"set_materializer","clear_materializer","has_materializer",
        "throw_on_immutable_data_ptr","throw_on_mutable_data_ptr","clear_data_ptr_access_error_msg_");
    METHODS(storage_impl,storage_swap,1,"swap_data_ptr");
    METHODS(storage_class,storage_swap,1,"swap_data_ptr");
    METHODS(storage_impl,Store::close,0,"close");
    CLASS(backend_class,"BackendMeta",rb_cObject);
    CLASS(extra_class,"ExtraMeta",rb_cObject);
    for (auto p : {&backend_class,&extra_class}) rb_global_variable(p);
    FACTORY(backend_class,new_backend,0,"new");
    METHODS(backend_class,clone_backend,0,"clone");
    METHODS(backend_class,Backend::close,0,"close");
    FACTORY(extra_class,new_extra,-1,"new");
    METHODS(extra_class,clone_extra,0,"clone");
    METHODS(extra_class,Extra::close,0,"close");
    METHODS(storage_impl,storage_meta,0,"pyobj_slot","get_extra_meta","_mutable_data_ptr_no_checks");
    METHODS(ptr,replace_deleter,2,"compare_exchange_deleter");
    METHODS(ptr,tag_buffer,1,"unsafe_set_device");
    VALUE k = implementation::impl_class;
    METHODS(k,metadata,1,"set_backend_meta","set_autograd_meta","_change_backend_component_keys",
        "release_storage_and_set_meta_custom_data_ptr_error_msg_","set_custom_device","set_custom_layout",
        "set_python_custom_device","set_python_custom_layout","set_custom_sizes_strides","set_python_custom_sizes_strides",
        "set_python_dispatch");
    METHODS(k,backend_info,0,"get_backend_meta_intrusive_ptr");
    METHODS(k,replace_storage,-1,"set_storage_keep_dtype","set_storage_and_dtype","share_external_pointer");
    METHODS(k,grow,-1,"reserve_space","extend");
    METHODS(k,forward_grad,-1,"_fw_grad","_set_fw_grad");
    register_tensor(implementation::impl_class);
}
}}

namespace rbtorch::buffers {
using namespace c10;
using namespace functions;
using P = intrusive_ptr<TensorImpl, UndefinedTensorImpl>;
TensorImpl& writable(VALUE self) {
    auto& p = Impl::get(self);
    TORCH_CHECK(p.unique() && p->is_cpu() && p->layout() == kStrided && !p->has_symbolic_sizes_strides(),
                "Expected a standalone strided CPU TensorImpl");
    return *p;
}
VALUE impl_new(int argc, VALUE* args, VALUE klass) {
    rb_check_arity(argc, 2, 4);
    return checked([&] {
        bool view = argc == 4;
        if (view && string_arg(args[0]) != "view") throw Mismatch{};
        bool storage = rb_typeddata_is_kind_of(args[view], &Store::type);
        if ((storage && argc != 3 + view) || (!storage && view)) throw Mismatch{};
        int at = view + storage;
        VALUE key = args[at];
        auto keys = rb_typeddata_is_kind_of(key, &Keys::type) ? Keys::get(key) :
            DispatchKeySet(parseDispatchKey(string_arg(key)));
        TORCH_CHECK(keys == DispatchKeySet(DispatchKey::CPU), "Expected CPU key");
        auto dtype = dtype_arg(args[at + 1]);
        TORCH_CHECK(!isQIntType(dtype), "Expected ordinary scalar type");
        auto meta = scalarTypeToTypeMeta(dtype);
        if (storage) {
            Storage s = store(args[view]);
            TORCH_CHECK(s.device().is_cpu(), "Expected CPU storage");
            auto p = view ? make_intrusive<TensorImpl>(TensorImpl::VIEW, std::move(s), keys, meta)
                          : make_intrusive<TensorImpl>(std::move(s), keys, meta);
            return Impl::create(klass, P(std::move(p)));
        }
        auto d = argc == 3 && !NIL_P(args[2]) ? as_device(args[2]) : Device(kCPU);
        TORCH_CHECK(d.is_cpu(), "Expected CPU device");
        return Impl::create(klass, P(make_intrusive<TensorImpl>(keys, meta, d)));
    });
}
template<class Range> VALUE shape(const Range& v, bool symbolic) {
    auto build = [&] {
        auto ary = rb_ary_new();
        for (auto x : v) rb_ary_push(ary, symbolic ? Index::create(sym, x) : LL2NUM(x));
        return ary;
    };
    return protect(build);
}
VALUE generic(int argc, VALUE* args, VALUE self) {
    rb_check_arity(argc, 0, 1);
    auto id = rb_frame_this_func();
    return checked([&] {
        auto& t = *Impl::get(self);
        bool symbolic = argc && string_arg(args[0]) == "sym_int";
        if (IS(generic_sizes) || IS(_generic_sizes)) return shape(t.generic_sizes<int64_t>(), symbolic);
        if (IS(generic_strides) || IS(_generic_strides)) return shape(t.generic_strides<int64_t>(), symbolic);
        auto x = t.generic_storage_offset<int64_t>();
        return symbolic ? Index::create(sym, x) : LL2NUM(x);
    });
}
VALUE tensor_read(VALUE self) {
    ID id = rb_frame_this_func();
    return checked([&]() -> VALUE {
        auto& t = *Impl::get(self);
        if (IS(dtype)) return dtype_name(typeMetaToScalarType(t.dtype()));
        if (IS(layout)) return layout_name(t.layout());
        if (IS(version_counter)) return Version::create(version, t.version_counter());
        if (IS(bump_version)) { t.bump_version(); return Qnil; }
        if (IS(unsafe_storage)) return Store::create(storage_class, t.unsafe_storage());
        if (IS(get_backend_meta)) return address(t.get_backend_meta());
        if (IS(autograd_meta)) return address(t.autograd_meta());
        if (IS(pyobj_slot)) return address(t.pyobj_slot());
        if (IS(grad) || IS(mutable_grad)) {
            const auto& g = IS(grad) ? t.grad() : t.mutable_grad();
            return g.defined() ? wrap_tensor(g) : Qnil;
        }
        if (IS(sizes_and_strides)) {
            auto a = shape(t.sizes(), false), b = shape(t.strides(), false);
            auto pair = [&] { return rb_ary_new_from_args(2, a, b); };
            return protect(pair);
        }
        if (IS(data)) return address(t.data());
        if (IS(mutable_data)) return address(t.mutable_data());
        if (IS(mutable_float_data)) { TORCH_CHECK(t.dtype()==scalarTypeToTypeMeta(kFloat) && t.is_contiguous() && t.storage_offset()==0 && t.numel()<=INT64_MAX/4); return address(writable(self).mutable_data<float>()); }
        if (IS(release_resources)) { writable(self).release_resources(); return Impl::close(self); }
        if (IS(free_memory)) { writable(self).FreeMemory(); return Qnil; }
        if (IS(remove_autograd_key)) { writable(self).remove_autograd_key(); return Qnil; }
        if (IS(set_storage_access_should_throw)) { writable(self).set_storage_access_should_throw(); return Qnil; }
        TORCH_CHECK(t.dtype() == caffe2::TypeMeta::Make<float>(), "Expected float32 tensor");
        if (IS(data_ptr_impl)) return address(t.data_ptr_impl<float>());
        if (IS(data_dtype_initialized)) return address(t.data_dtype_initialized<float>());
        if (IS(mutable_data_ptr_impl)) return address(t.mutable_data_ptr_impl<float>());
        return address(t.mutable_data_dtype_initialized<float>());
    });
}
VALUE tensor_write(VALUE self, VALUE arg) {
    ID id = rb_frame_this_func();
    return checked([&]() -> VALUE {
        if (IS(has_compatible_shallow_copy_type))
            return flag(Impl::get(self)->has_compatible_shallow_copy_type(Keys::get(arg)));
        auto& t = writable(self);
        if (IS(set_requires_grad)) t.set_requires_grad(boolean(arg));
        else if (IS(set_allow_tensor_metadata_change)) t.set_allow_tensor_metadata_change(boolean(arg));
        else if (IS(set_wrapped_number)) {
            TORCH_CHECK(!boolean(arg) || t.dim() == 0, "Expected scalar");
            t.set_wrapped_number(boolean(arg));
        } else if (IS(_set_neg)) t._set_neg(boolean(arg));
        else if (IS(_set_conj)) t._set_conj(boolean(arg));
        else if (IS(_set_zero)) t._set_zero(boolean(arg));
        else if (IS(shallow_copy_from)) {
            auto& src = Impl::get(arg);
            TORCH_CHECK(src->is_cpu() && src->layout() == kStrided, "Expected CPU tensor");
            t.shallow_copy_from(src);
        } else if (IS(raw_mutable_data)) {
            auto meta = scalarTypeToTypeMeta(dtype_arg(arg));
            TORCH_CHECK(meta == t.dtype() && t.is_contiguous() && t.storage_offset() == 0, "Incompatible buffer");
            TORCH_CHECK(t.numel() <= INT64_MAX / int64_t(t.itemsize()), "Size overflow");
            return address(t.raw_mutable_data(meta));
        } else if (IS(reshape)) t.Reshape(values(arg, true));
        else if (IS(share_data)) {
            auto& src = *Impl::get(arg);
            TORCH_CHECK(src.is_cpu() && src.storage_offset()==0 && src.numel()==t.numel() && src.is_contiguous() && t.is_contiguous(), "Expected contiguous CPU tensors");
            t.ShareData(src);
        } else {
            auto fmt = argument(arg, MemoryFormatType::get()).toMemoryFormat();
            if (IS(empty_tensor_restride)) t.empty_tensor_restride(fmt);
            else t.empty_tensor_restride_symint(fmt);
        }
        return Qnil;
    });
}
VALUE version_op(int argc, VALUE* args, VALUE self) {
    ID id = rb_frame_this_func();
    bool detach = IS(shallow_copy_and_detach);
    rb_check_arity(argc, 1 + detach, 2 + detach);
    return checked([&]() -> VALUE {
        auto& v = Version::get(args[0]);
        bool move = argc == 2 + detach && boolean(args[argc-1]);
        if (detach) {
            auto& p = Impl::get(self);
            auto allow = boolean(args[1]);
            auto copy = move ? p->shallow_copy_and_detach(std::move(v), allow) : p->shallow_copy_and_detach(v, allow);
            return Impl::create(implementation::impl_class, P(std::move(copy)));
        }
        auto& t = writable(self);
        if (move) t.set_version_counter(std::move(v));
        else t.set_version_counter(v);
        return Qnil;
    });
}
int64_t dim_arg(VALUE v) {
    return rb_typeddata_is_kind_of(v, &Index::type) ? Index::get(v).expect_int() : integer(v);
}
std::vector<int64_t> dims(VALUE v) {
    if (!RB_TYPE_P(v, T_ARRAY)) throw Mismatch{};
    std::vector<int64_t> d;
    for (long i = 0; i < RARRAY_LEN(v); ++i) d.push_back(dim_arg(rb_ary_entry(v, i)));
    return d;
}
void validate(IntArrayRef sizes, IntArrayRef strides, int64_t offset, const TensorImpl& t) {
    TORCH_CHECK(offset >= 0 && sizes.size() == strides.size(), "Invalid shape or offset");
    int64_t end = offset, product = 1;
    bool empty = false;
    for (size_t i = 0; i < sizes.size(); ++i) {
        auto n = sizes[i], step = strides[i];
        TORCH_CHECK(n >= 0 && step >= 0 && n <= INT64_MAX / product, "Invalid shape");
        product *= std::max<int64_t>(1,n);
        if (!n) empty = true;
        if (n > 1) {
            TORCH_CHECK(step <= (INT64_MAX - end)/(n-1), "Stride overflow");
            end += (n - 1) * step;
        }
    }
    TORCH_CHECK(product <= INT64_MAX / int64_t(t.itemsize()), "Byte size overflow");
    TORCH_CHECK(empty || (t.has_storage() && uint64_t(end) < t.storage().nbytes()/t.itemsize()), "Outside storage");
}
VALUE set_shape(int argc, VALUE* args, VALUE self) {
    ID id = rb_frame_this_func();
    int n = IS(set_size) || IS(set_stride) || IS(set_sizes_and_strides) ? 2 : 1;
    if (!IS(resize)) rb_check_arity(argc,n,n + IS(set_sizes_and_strides));
    return checked([&] {
        auto& t = writable(self);
        auto sizes = t.sizes().vec(), strides = t.strides().vec();
        int64_t offset = t.storage_offset(), axis = 0;
        if (IS(set_size) || IS(set_stride)) {
            axis = integer(args[0]);
            TORCH_CHECK(axis >= 0 && size_t(axis) < sizes.size(), "Invalid dimension");
            (IS(set_size) ? sizes : strides)[axis] = dim_arg(args[1]);
        } else if (IS(set_storage_offset)) offset = dim_arg(args[0]);
        else if (IS(set_sizes_and_strides)) {
            sizes = dims(args[0]); strides = dims(args[1]);
            if (argc == 3 && !NIL_P(args[2])) offset = dim_arg(args[2]);
        } else {
            if (IS(resize) && (argc != 1 || !RB_TYPE_P(args[0], T_ARRAY))) {
                sizes.clear();
                for (int i=0;i<argc;++i) sizes.push_back(dim_arg(args[i]));
            } else sizes = dims(args[0]);
            strides.assign(sizes.size(),1);
            int64_t stride = 1;
            for (size_t i=sizes.size();i-- > 0;) {
                TORCH_CHECK(sizes[i] >= 0 && sizes[i] <= INT64_MAX/stride,"Invalid size");
                strides[i] = stride;
                stride *= std::max<int64_t>(1,sizes[i]);
            }
        }
        validate(sizes,strides,offset,t);
        if (IS(set_storage_offset)) t.set_storage_offset(offset);
        else if (IS(set_size)) t.set_size(axis,sizes[axis]);
        else if (IS(set_stride)) t.set_stride(axis,strides[axis]);
        else if (IS(set_sizes_and_strides)) t.set_sizes_and_strides(sizes,strides,offset);
        else if (IS(resize)) t.Resize(sizes);
        else if (IS(generic_set_sizes_contiguous)) t.generic_set_sizes_contiguous(sizes);
        else t.set_sizes_contiguous(sizes);
        return Qnil;
    });
}
void register_tensor(VALUE k) {
    FACTORY(k,impl_new,-1,"new");
    METHODS(k,Impl::close,0,"close");
    METHODS(k,generic,-1,"generic_sizes","_generic_sizes","generic_strides","_generic_strides",
            "generic_storage_offset","_generic_storage_offset");
    METHODS(k,tensor_read,0,"dtype","layout","version_counter","bump_version","unsafe_storage","grad","mutable_grad",
            "sizes_and_strides","get_backend_meta","autograd_meta","pyobj_slot","data","mutable_data","mutable_float_data",
            "free_memory","release_resources","remove_autograd_key","set_storage_access_should_throw","data_ptr_impl","data_dtype_initialized",
            "mutable_data_ptr_impl","mutable_data_dtype_initialized");
    METHODS(k,tensor_write,1,"has_compatible_shallow_copy_type","set_requires_grad","set_allow_tensor_metadata_change",
            "set_wrapped_number","_set_neg","_set_conj","_set_zero","shallow_copy_from","raw_mutable_data",
            "reshape","share_data","empty_tensor_restride","empty_tensor_restride_symint");
    METHODS(k,version_op,-1,"set_version_counter","shallow_copy_and_detach");
    METHODS(k,set_shape,-1,"set_size","set_stride","set_sizes_and_strides","set_storage_offset",
            "set_sizes_contiguous","generic_set_sizes_contiguous","resize");
}
}
