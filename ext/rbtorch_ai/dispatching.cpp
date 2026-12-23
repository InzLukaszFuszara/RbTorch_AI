// SPDX-License-Identifier: GPL-3.0-only
#include <ATen/core/Formatting.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include "api.hpp"
#include <c10/core/Backend.h>
#include <c10/core/DefaultDtype.h>
#include <c10/core/QEngine.h>
#include <c10/core/QScheme.h>
namespace rbtorch {
extern VALUE options_class;
namespace implementation { c10::DispatchKey key(VALUE); c10::DispatchKey any_key(VALUE); extern VALUE keys_class; }
namespace functions {
c10::ScalarType dtype_arg(VALUE);
VALUE dtype_name(c10::ScalarType);
c10::Layout layout_arg(VALUE);
VALUE layout_name(c10::Layout);
VALUE sym(std::string_view);
std::vector<int64_t> values(VALUE,bool);
}
namespace dispatching {
using namespace c10;
using namespace functions;
using implementation::key;
using implementation::any_key;
using implementation::keys_class;
using K = DispatchKeySet;
using Keys = Owned<K>;
using Meta = Owned<caffe2::TypeMeta>;
VALUE meta;
#define IS(x) (id == rb_intern(#x))
VALUE flag(bool v) { return v ? Qtrue : Qfalse; }
BackendComponent component(VALUE v) {
    auto name = string_arg(v);
    for (int i=0;i<=num_backends;i++) {
        auto b = static_cast<BackendComponent>(i);
        if (name == toString(b)) return b;
    }
    auto b = toBackendComponent(key(v));
    TORCH_CHECK(b != BackendComponent::InvalidBit, "Invalid backend component");
    return b;
}
VALUE wrap(K k) { return Keys::create(keys_class,k); }
VALUE build(VALUE,VALUE v) {
    return checked([&]() -> VALUE {
        ID id=rb_frame_this_func();
        if (IS(from_raw_repr)) {
            auto bits = static_cast<uint64_t>(integer(v));
            TORCH_CHECK(!(bits & ~K(K::FULL).raw_repr()), "Invalid dispatch mask");
            return wrap(K::from_raw_repr(bits));
        }
        if (IS(full_after)) return wrap(K(K::FULL_AFTER,key(v)));
        if (IS(from_backend)) return wrap(K(component(v)));
        if (!RB_TYPE_P(v,T_ARRAY)) throw Mismatch{};
        K result;
        for (long i=0;i<RARRAY_LEN(v);++i) {
            VALUE x=rb_ary_entry(v,i);
            result=result | (IS(keys_to_repr) ? K(key(x)) : K(component(x)));
        }
        return IS(from_backends) ? wrap(result) : ULL2NUM(result.raw_repr());
    });
}
VALUE full(VALUE) { return checked([]{return wrap(K(K::FULL));}); }
VALUE inspect_keys(VALUE self) {
    return checked([&]() -> VALUE {
        K k=Keys::get(self);
        ID id=rb_frame_this_func();
        if (IS(get_dispatch_table_index_for_dispatch_key_set)) return INT2NUM(k.getDispatchTableIndexForDispatchKeySet());
        VALUE a=rb_ary_new();
        for (auto item:k) rb_ary_push(a,sym(toString(item)));
        return a;
    });
}
VALUE compare(VALUE self,VALUE v) {
    return checked([&]{
        K k=Keys::get(self);
        ID id=rb_frame_this_func();
        if (IS(has_any)) return flag(k.has_any(Keys::get(v)));
        if (IS(has_backend)) return flag(k.has_backend(component(v)));
        return wrap(k.remove_backend(component(v)));
    });
}
VALUE runtime(VALUE,VALUE v,VALUE b) {
    return checked([&]{return sym(toString(toRuntimePerBackendFunctionalityKey(any_key(v),component(b))));});
}
// A Backend by its own name (as returned by dispatch_key_to_backend) or by a dispatch key.
Backend backend_arg(VALUE v) {
    auto name = string_arg(v);
    for (int i=0;i<static_cast<int>(Backend::NumOptions);i++)
        if (name == toString(static_cast<Backend>(i))) return static_cast<Backend>(i);
    return dispatchKeyToBackend(any_key(v));
}
VALUE backend(VALUE,VALUE v) {
    return checked([&]() -> VALUE {
        ID id=rb_frame_this_func();
        if (IS(device_backend_component)) return sym(toString(toBackendComponent(TensorOptions().device(Device(string_arg(v))).computeDispatchKey())));
        if (IS(get_autograd_key_from_backend)) return sym(toString(getAutogradKeyFromBackend(component(v))));
        if (IS(get_autocast_related_key_set_from_backend)) return wrap(getAutocastRelatedKeySetFromBackend(component(v)));
        if (IS(get_autograd_related_key_set_from_backend)) return wrap(getAutogradRelatedKeySetFromBackend(component(v)));
        auto b=backend_arg(v);
        if (IS(backend_to_device_type)) return sym(DeviceTypeName(backendToDeviceType(b),true));
        if (IS(backend_to_dispatch_key)) return sym(toString(backendToDispatchKey(b)));
        if (IS(layout_from_backend)) return layout_name(layout_from_backend(b));
        return flag(IS(is_sparse) ? isSparse(b) : isSparseCsr(b));
    });
}
VALUE options(int argc,VALUE* argv,VALUE) {
    rb_check_arity(argc,0,1);
    return checked([&]{return Owned<TensorOptions>::create(options_class,argc ? c10::dtype(Meta::get(argv[0])) : c10::dtype<float>());});
}
VALUE dtype_map(VALUE) {
    return checked([]{
        VALUE map=rb_hash_new();
        for (auto& pair:getStringToDtypeMap()) rb_hash_aset(map,ruby_string(pair.first),dtype_name(pair.second));
        return map;
    });
}
VALUE metadata(VALUE,VALUE v) {
    return checked([&]() -> VALUE {
        ID id=rb_frame_this_func();
        if (IS(scalar_type_to_type_meta)) return Meta::create(meta,scalarTypeToTypeMeta(dtype_arg(v)));
        if (IS(dtype_meta_or_default)) return Meta::create(meta,dtype_or_default(NIL_P(v) ?
            std::nullopt : std::optional<caffe2::TypeMeta>(Meta::get(v))));
        auto t=Meta::get(v);
        TORCH_CHECK(isFloatingType(typeMetaToScalarType(t)), "Expected a floating type");
        set_default_dtype(t);
        return Qnil;
    });
}
VALUE equal(VALUE,VALUE a,VALUE b) {
    return checked([&]{
        ID id=rb_frame_this_func();
        if (rb_typeddata_is_kind_of(a,&Meta::type))
            return flag(IS(dtype_equal) ? Meta::get(a)==dtype_arg(b) : Meta::get(a)!=dtype_arg(b));
        return flag(IS(dtype_equal) ? dtype_arg(a)==Meta::get(b) : dtype_arg(a)!=Meta::get(b));
    });
}
template<class T> VALUE stream(const T& item) {
    std::ostringstream s;
    s<<item;
    return ruby_string(s.str());
}
VALUE format(VALUE,VALUE kind,VALUE v) {
    return checked([&]() -> VALUE {
        auto k=string_arg(kind);
        if (k=="array") return stream(ArrayRef<int64_t>(values(v,false)));
        if (k=="device") return stream(Device(string_arg(v)));
        if (k=="device_type") return stream(Device(string_arg(v)).type());
        if (k=="layout") return stream(layout_arg(v));
        if (k=="memory_format") return stream(argument(v,MemoryFormatType::get()).toMemoryFormat());
        if (k=="stride") return stream(Owned<Stride>::get(v));
        if (k=="type") return ruby_string(toString(*Owned<TypePtr>::get(v)));
        if (k=="type_ptr") return ruby_string(toString(Owned<TypePtr>::get(v)));
        if (k=="stream") return stream(Owned<Stream>::get(v));
        if (k=="keys") return ruby_string(toString(Keys::get(v)));
        if (k=="schema") return ruby_string(toString(Owned<FunctionSchema>::get(v)));
        if (k=="operator") return ruby_string(toString(Owned<OperatorName>::get(v)));
        if (k=="qengine") { auto n=integer(v); TORCH_CHECK(n>=0 && n<=4); return ruby_string(toString(QEngine(n))); }
        if (k=="qscheme") { auto n=integer(v); TORCH_CHECK(n>=0 && n<=4); return ruby_string(toString(QScheme(n))); }
        if (k=="alias") { auto n=integer(v); TORCH_CHECK(n>=0 && n<=3); return ruby_string(toString(AliasAnalysisKind(n))); }
        bool out=rb_frame_this_func()==rb_intern("stream_string");
#define FORMAT(name, x) if(k==name) return out ? stream(x) : ruby_string(toString(x))
        FORMAT("backend",backend_arg(v));
        FORMAT("component",component(v));
        FORMAT("key",any_key(v));
        FORMAT("dtype",dtype_arg(v));
        FORMAT("scalar",Scalar(integer(v)));
        FORMAT("options",Owned<TensorOptions>::get(v));
        throw Mismatch{};
    });
}
void register_all(VALUE core) {
    meta=rb_define_class_under(core,"TypeMeta",rb_cObject);
    rb_global_variable(&meta);
    rb_undef_alloc_func(meta);
#define S(k,f,n,...) for(auto name:{__VA_ARGS__}) rb_define_singleton_method(k,name,RUBY_METHOD_FUNC(f),n)
#define M(f,n,...) for(auto name:{__VA_ARGS__}) rb_define_method(keys_class,name,RUBY_METHOD_FUNC(f),n)
    S(keys_class,build,1,"from_raw_repr","full_after","from_backend","from_backends","backend_bits_to_repr","keys_to_repr");
    S(keys_class,full,0,"full");
    M(inspect_keys,0,"get_dispatch_table_index_for_dispatch_key_set","runtime_keys");
    M(compare,1,"has_any","has_backend","remove_backend");
    S(core,runtime,2,"to_runtime_per_backend_functionality_key");
    S(core,backend,1,"backend_to_device_type","backend_to_dispatch_key","is_sparse","is_sparse_csr","layout_from_backend",
        "device_backend_component","get_autograd_key_from_backend","get_autocast_related_key_set_from_backend",
        "get_autograd_related_key_set_from_backend");
    S(core,metadata,1,"scalar_type_to_type_meta","dtype_meta_or_default","set_default_dtype");
    S(core,options,-1,"dtype_meta");
    S(core,dtype_map,0,"get_string_to_dtype_map");
    S(core,equal,2,"dtype_equal","dtype_not_equal");
    S(core,format,2,"format_value","stream_string");
}
}
}
