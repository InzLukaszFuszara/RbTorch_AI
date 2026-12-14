// SPDX-License-Identifier: GPL-3.0-only
#include <ATen/core/rref_interface.h>
#include <ATen/quantized/Quantizer.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/util/Flags.h>
#include <c10/util/Logging.h>
#include <c10/util/env.h>
#include <c10/util/Bitset.h>
#include <c10/util/TypeIndex.h>
#include "api.hpp"

namespace rbtorch {
namespace value_types { VALUE wrap_type(const c10::TypePtr&); }
namespace utilities { uint64_t unsigned_word(VALUE); }
namespace support {
using namespace c10;
#define IS(k) (id == rb_intern(#k))
VALUE flag(bool v) { return v ? Qtrue : Qfalse; }
std::string text(VALUE v) {
    auto s = string_arg(v);
    TORCH_CHECK(s.find('\0') == std::string::npos, "Embedded NUL");
    return s;
}
VALUE logging(VALUE) {
    return checked([]() -> VALUE {
        ID id = rb_frame_this_func();
        if (IS(command_line_flags_has_been_parsed)) return flag(CommandLineFlagsHasBeenParsed());
        if (IS(is_using_google_logging)) return flag(IsUsingGoogleLogging());
        if (IS(usage_message)) return ruby_string(UsageMessage());
        if (IS(memory_profiling_enabled)) return flag(memoryProfilingEnabled());
        if (IS(init_logging)) initLogging();
        else if (IS(update_logging_levels_from_flags)) UpdateLoggingLevelsFromFlags();
        else if (IS(show_log_info_to_stderr)) ShowLogInfoToStderr();
        else if (IS(throw_null_data_ptr_error)) throwNullDataPtrError();
        return Qnil;
    });
}
VALUE log_arg(VALUE,VALUE v) {
    return checked([&] {
        ID id = rb_frame_this_func();
        if (IS(set_global_rank)) SetGlobalRank(integer(v));
        else if (IS(set_usage_message)) SetUsageMessage(text(v));
        else if (IS(log_api_usage)) LogAPIUsage(text(v));
        else if (IS(report_overflow)) report_overflow(text(v).c_str());
        else if (IS(register_privateuse1_backend)) register_privateuse1_backend(text(v));
        return Qnil;
    });
}
template<class T,class Convert> std::map<std::string,T> pairs(VALUE array, Convert convert) {
    if (!RB_TYPE_P(array,T_ARRAY)) throw Mismatch{};
    std::map<std::string,T> out;
    for (long i=0;i<RARRAY_LEN(array);++i) {
        auto p = rb_ary_entry(array,i);
        if (!RB_TYPE_P(p,T_ARRAY) || RARRAY_LEN(p)!=2) throw Mismatch{};
        out.emplace(text(rb_ary_entry(p,0)),convert(rb_ary_entry(p,1)));
    }
    return out;
}
VALUE log_pairs(VALUE,VALUE first,VALUE second) {
    return checked([&] {
        ID id = rb_frame_this_func();
        if (IS(log_api_usage_metadata)) LogAPIUsageMetadata(text(first),pairs<std::string>(second,text));
        else {
            DDPLoggingData data;
            data.strs_map = pairs<std::string>(first,text);
            data.ints_map = pairs<int64_t>(second,integer);
            LogPyTorchDDPUsage(data);
        }
        return Qnil;
    });
}
VALUE env(VALUE,VALUE name,VALUE value,VALUE overwrite) {
    return checked([&] {
        auto key = text(name);
        TORCH_CHECK(!key.empty() && key.find('=')==std::string::npos);
        utils::set_env(key.c_str(),text(value).c_str(),boolean(overwrite));
        return Qnil;
    });
}
VALUE parse(VALUE,VALUE args) {
    if (!RB_TYPE_P(args,T_ARRAY) || !RARRAY_LEN(args)) rb_raise(rb_eArgError,"Missing program name");
    rb_check_frozen(args);
    return checked([&] {
        ID id = rb_frame_this_func();
        std::vector<std::string> strings;
        for (long i=0;i<RARRAY_LEN(args);++i) strings.push_back(text(rb_ary_entry(args,i)));
        TORCH_CHECK(strings.size()<=INT_MAX);
        std::vector<char*> words;
        for (auto& s : strings) words.push_back(s.data());
        words.push_back(nullptr);
        char** argv = words.data();
        int n = strings.size();
        bool result = IS(init_caffe_logging) ? InitCaffeLogging(&n,argv) : ParseCommandLineFlags(&n,&argv);
        VALUE rest = rb_ary_new();
        for (int i=0;i<n;++i) rb_ary_push(rest,ruby_string(argv[i]));
        rb_ary_replace(args,rest);
        return flag(result);
    });
}
VALUE enforce(int n,VALUE* a,VALUE) {
    rb_check_arity(n,3,5);
    return checked([&]() -> VALUE {
        ID id = rb_frame_this_func();
        auto file = text(a[0]), condition = text(a[2]);
        auto line = integer(a[1]);
        TORCH_CHECK(line>=0 && line<=INT_MAX);
        auto msg = n>3 && !NIL_P(a[3]) ? text(a[3]) : std::string{};
        bool finite = IS(throw_enforce_finite_not_met);
        if (n==3 || NIL_P(a[3])) {
            if (finite) ThrowEnforceFiniteNotMet(file.c_str(),line,condition.c_str(),c10::detail::CompileTimeEmptyString{});
            ThrowEnforceNotMet(file.c_str(),line,condition.c_str(),c10::detail::CompileTimeEmptyString{});
        }
        if (n==5 && boolean(a[4])) {
            if (finite) ThrowEnforceFiniteNotMet(file.c_str(),line,condition.c_str(),msg.c_str());
            ThrowEnforceNotMet(file.c_str(),line,condition.c_str(),msg.c_str());
        }
        if (finite) ThrowEnforceFiniteNotMet(file.c_str(),line,condition.c_str(),msg);
        ThrowEnforceNotMet(file.c_str(),line,condition.c_str(),msg);
    });
}
struct Log {
    std::string file;
    MessageLogger logger;
    Log(std::string s,int line,int level) : file(std::move(s)),logger(file.c_str(),line,level) {}
};
VALUE new_log(VALUE k,VALUE file,VALUE line,VALUE level) {
    return checked([&] {
        auto n = integer(line), l = integer(level);
        TORCH_CHECK(n>=0 && n<=INT_MAX && l>=0 && l<=2, "Expected a nonfatal log level");
        return Owned<Log>::create(k,text(file),n,l);
    });
}
VALUE write_log(int n,VALUE* a,VALUE self) {
    rb_check_arity(n,0,1);
    return checked([&] {
        auto& stream = Owned<Log>::get(self).logger.stream();
        if (n) stream << text(a[0]);
        return ruby_string(stream.str());
    });
}
VALUE ignore(VALUE k) { return checked([&] { return Owned<LoggerVoidify>::create(k); }); }
VALUE voidify(VALUE self,VALUE v) {
    return checked([&] {
        Owned<LoggerVoidify>::get(self) & Owned<Log>::get(v).logger.stream();
        return Qnil;
    });
}
using Offset = Owned<FunctionalityOffsetAndMask>;
VALUE offset_class;
VALUE offsets(VALUE) {
    return checked([] {
        ID id = rb_frame_this_func();
        auto items = IS(offsets_and_masks) ? offsetsAndMasks() : initializeFunctionalityOffsetsAndMasks();
        VALUE result = rb_ary_new();
        for (auto& item : items) rb_ary_push(result,Offset::create(offset_class,item));
        return result;
    });
}
VALUE offset_new(int n,VALUE* a,VALUE k) {
    if (n) rb_check_arity(n,2,2);
    return checked([&] {
        if (!n) return Offset::create(k);
        auto x = integer(a[0]), y = integer(a[1]);
        TORCH_CHECK(x>=0 && y>=0 && x<=UINT16_MAX && y<=UINT16_MAX);
        return Offset::create(k,x,y);
    });
}
VALUE offset_read(VALUE self) {
    return checked([&] {
        ID id = rb_frame_this_func();
        auto& item = Offset::get(self);
        return UINT2NUM(IS(mask) ? item.mask : item.offset);
    });
}
using Vec = Owned<SmallVector<int64_t,4>>;
VALUE resize(VALUE self,VALUE v) {
    return checked([&] {
        auto& data = Vec::get(self);
        auto n = integer(v);
        TORCH_CHECK(n>=0 && n<=INT32_MAX);
        auto old = data.size();
        ID id = rb_frame_this_func();
        if (IS(set_size)) {
            TORCH_CHECK(size_t(n)<=old);
            data.set_size(n);
        } else {
            data.resize_for_overwrite(n);
            if (size_t(n)>old) std::fill(data.begin()+old,data.end(),0);
        }
        return Qnil;
    });
}
using Index = Owned<util::type_index>;
VALUE type_class;
VALUE index_new(VALUE k,VALUE v) {
    return checked([&] { return Index::create(k,utilities::unsigned_word(v)); });
}
VALUE index_number(VALUE self) {
    return checked([&] {
        std::ostringstream stream;
        stream << Index::get(self);
        return ULL2NUM(std::stoull(stream.str()));
    });
}
template<class T> VALUE type_info(ID id) {
    if (IS(get_type_index)) return Index::create(type_class,util::get_type_index<T>());
    if (IS(demangle_type)) return ruby_string(demangle_type<T>());
    return ruby_string(std::string(util::get_fully_qualified_type_name<T>()));
}
VALUE info(VALUE,VALUE v) {
    return checked([&] {
        ID id = rb_frame_this_func();
        auto k = text(v);
        if (k=="int") return type_info<int64_t>(id);
        if (k=="float") return type_info<double>(id);
        if (k=="bool") return type_info<bool>(id);
        if (k=="tensor") return type_info<at::Tensor>(id);
        throw Mismatch{};
    });
}
VALUE maybe(VALUE,VALUE v) {
    return checked([&]() -> VALUE {
        ID id = rb_frame_this_func();
        if (!RB_TYPE_P(v,T_COMPLEX)) {
            auto n = integer(v);
            return LL2NUM(IS(maybe_real) ? c10::maybe_real<false,int64_t>::apply(n) : c10::maybe_bool<false,int64_t>::apply(n));
        }
        complex<double> z(NUM2DBL(rb_complex_real(v)),NUM2DBL(rb_complex_imag(v)));
        if (IS(maybe_real)) return DBL2NUM(c10::maybe_real<true,decltype(z)>::apply(z));
        return flag(c10::maybe_bool<true,decltype(z)>::apply(z));
    });
}
VALUE profile(VALUE,VALUE bytes,VALUE total,VALUE reserved,VALUE device) {
    return checked([&] {
        auto n = integer(bytes);
        auto t = utilities::unsigned_word(total), r = utilities::unsigned_word(reserved);
        ID id = rb_frame_this_func();
        if (IS(report_out_of_memory_to_profiler)) reportOutOfMemoryToProfiler(n,t,r,as_device(device));
        else reportMemoryUsageToProfiler(nullptr,n,t,r,as_device(device));
        return Qnil;
    });
}
using Gen = Owned<at::Generator>;
VALUE gen_read(VALUE self) {
    return checked([&]() -> VALUE {
        auto& g = Gen::get(self);
        ID id = rb_frame_this_func();
        if (IS(key_set)) return Owned<DispatchKeySet>::create(rb_path2class("RbTorchAI::C10::DispatchKeySet"),g.key_set());
        if (IS(pyobj)) return g.pyobj() ? ULL2NUM(reinterpret_cast<uintptr_t>(g.pyobj())) : Qnil;
        return Gen::create(generator_class,g.graphsafe_get_state());
    });
}
VALUE gen_write(VALUE self,VALUE v) {
    return checked([&] { Gen::get(self).graphsafe_set_state(Gen::get(v)); return Qnil; });
}
using Meta = Owned<at::Tensor>;
VALUE meta_new(VALUE klass, VALUE t) {
    return checked([&] { return Meta::create(klass,require_tensor(t)); });
}
VALUE meta_get(VALUE self) {
    return checked([&] {
        auto id = rb_frame_this_func();
        auto& t = Meta::get(self);
        if (IS(requires_grad)) return flag(t.requires_grad());
        auto grad = IS(grad) ? t.grad() : t.mutable_grad();
        return grad.defined() ? wrap_tensor(grad) : Qnil;
    });
}
VALUE meta_set(VALUE self, VALUE enabled) {
    return checked([&] { Meta::get(self).requires_grad_(boolean(enabled)); return Qnil; });
}
VALUE meta_fw(VALUE self, VALUE level) {
    return checked([&] {
        auto grad = Meta::get(self)._fw_grad(utilities::unsigned_word(level));
        return grad.defined() ? wrap_tensor(grad) : Qnil;
    });
}
VALUE meta_set_fw(VALUE self, VALUE grad, VALUE level, VALUE inplace) {
    return checked([&] {
        Meta::get(self)._set_fw_grad(require_tensor(grad),utilities::unsigned_word(level),boolean(inplace));
        return Qnil;
    });
}
VALUE undefined_offset(VALUE,VALUE offset) {
    return checked([&] { UndefinedTensorImpl::singleton()->set_storage_offset(integer(offset)); return Qnil; });
}
VALUE undefined_singleton(VALUE klass) { return rb_ivar_get(klass,rb_intern("@instance")); }

using Ref = Owned<intrusive_ptr<RRefInterface>>;
using Quant = Owned<intrusive_ptr<at::Quantizer>>;
using Blob = Owned<intrusive_ptr<caffe2::Blob>>;
VALUE ref_class,quant_class,blob_class;
VALUE extract(int n,VALUE* a,VALUE self) {
    rb_check_arity(n,0,1);
    return checked([&] {
        auto id = rb_frame_this_func();
        auto& v = Owned<IValue>::get(self);
        bool move = n && boolean(a[0]);
        if (IS(to_rref) && v.isRRef())
            return Ref::create(ref_class,move ? std::move(v).toRRef() : v.toRRef());
        if (IS(to_quantizer) && v.isQuantizer())
            return Quant::create(quant_class,move ? std::move(v).toQuantizer() : v.toQuantizer());
        if (IS(to_blob) && v.isBlob())
            return Blob::create(blob_class,move ? std::move(v).toBlob() : v.toBlob());
        throw Mismatch{};
    });
}
VALUE ref_info(VALUE self) {
    return checked([&]() -> VALUE {
        auto id = rb_frame_this_func();
        auto& ref = Ref::get(self);
        TORCH_CHECK(ref,"null RRef");
        if (IS(owner)) return INT2NUM(ref->owner());
        if (IS(owner_name)) return ruby_string(ref->ownerName());
        if (IS(is_owner)) return flag(ref->isOwner());
        if (IS(confirmed_by_owner)) return flag(ref->confirmedByOwner());
        return value_types::wrap_type(ref->type());
    });
}
struct Parser : C10FlagParser {
    explicit Parser(const std::string& value) {
        int result = 0;
        success_ = Parse<int>(value,&result);
    }
};
VALUE parser_new(VALUE klass,VALUE value) {
    return checked([&] { return Owned<Parser>::create(klass,Parser(text(value))); });
}
VALUE success(VALUE self) {
    return checked([&] { return flag(Owned<Parser>::get(self).success()); });
}
VALUE registry_keys(VALUE) {
    return checked([] {
        auto items = rb_ary_new();
        for (auto& key : C10FlagsRegistry()->Keys()) rb_ary_push(items,ruby_string(key));
        return items;
    });
}
VALUE storage_factory(VALUE,VALUE device) {
    return checked([&] {
        auto d = as_device(device);
        TORCH_CHECK(d.is_cpu());
        auto fn = GetStorageImplCreate(d.type());
        return fn ? ULL2NUM(reinterpret_cast<uintptr_t>(fn)) : Qnil;
    });
}
// A concrete, local owner descriptor. No simulated transport or remote worker.
struct LocalRef final : RRefInterface {
    TypePtr descriptor;
    worker_id_t id;
    std::string name;
    LocalRef(TypePtr t,worker_id_t i,std::string n) : descriptor(std::move(t)),id(i),name(std::move(n)) {}
    worker_id_t owner() const override { return id; }
    std::string ownerName() const override { return name; }
    bool isOwner() const override { return true; }
    bool confirmedByOwner() const override { return true; }
    const TypePtr type() const override { return descriptor; }
};
VALUE local_ref(VALUE klass,VALUE type,VALUE id,VALUE name) {
    return checked([&] {
        auto i = integer(id);
        TORCH_CHECK(i>=0 && i<=INT16_MAX);
        return Ref::create(klass,make_intrusive<LocalRef>(Owned<TypePtr>::get(type),i,text(name)));
    });
}
VALUE fetcher(VALUE,VALUE mode) {
    return checked([&] {
        auto m = text(mode);
        if (m=="lazy") SetStackTraceFetcher([] {return get_lazy_backtrace();});
        else if (m=="string") SetStackTraceFetcher([] {return get_backtrace();});
        else throw Mismatch{};
        return Qnil;
    });
}
VALUE fatal(VALUE,VALUE file,VALUE line,VALUE message) {
    return checked([&] {
        auto n = integer(line);
        TORCH_CHECK(n>=0 && n<=INT_MAX);
        LogMessageFatal(text(file).c_str(),static_cast<int>(n),text(message));
        return Qnil;
    });
}
intrusive_ptr<StorageImpl> standard_storage(StorageImpl::use_byte_size_t tag,SymInt bytes,
        DataPtr data,Allocator* allocator,bool resizable) {
    if (!data) return make_intrusive<StorageImpl>(tag,std::move(bytes),allocator,resizable);
    return make_intrusive<StorageImpl>(tag,std::move(bytes),std::move(data),allocator,resizable);
}
VALUE set_storage_factory(VALUE,VALUE device,VALUE factory) {
    return checked([&] {
        TORCH_CHECK(text(device)=="privateuseone" && text(factory)=="standard",
            "Expected privateuseone and standard");
        SetStorageImplCreate(DeviceType::PrivateUse1,standard_storage);
        return Qnil;
    });
}
void register_all(VALUE core) {
#define GET(n) rb_const_get(core,rb_intern(#n))
#define M(k,f,n,...) for (auto name : {__VA_ARGS__}) rb_define_method(k,name,RUBY_METHOD_FUNC(f),n)
#define F(k,f,n,...) for (auto name : {__VA_ARGS__}) rb_define_singleton_method(k,name,RUBY_METHOD_FUNC(f),n)
    auto klass = [&](const char* name) {
        auto k = rb_define_class_under(core,name,rb_cObject);
        rb_undef_alloc_func(k);
        return k;
    };
    VALUE logger = klass("MessageLogger"), sink = klass("LoggerVoidify");
    auto parser = klass("C10FlagParser");
    F(parser,parser_new,1,"new");
    M(parser,success,0,"success");
    F(core,registry_keys,0,"c10_flags_registry");
    F(core,storage_factory,1,"get_storage_impl_create");
    auto meta = klass("AutogradMetaInterface");
    F(meta,meta_new,1,"new");
    M(meta,meta_get,0,"requires_grad","grad","mutable_grad");
    M(meta,meta_set,1,"set_requires_grad");
    M(meta,meta_fw,1,"fw_grad");
    M(meta,meta_set_fw,3,"set_fw_grad");
    M(meta,Meta::close,0,"close");
    auto undef = rb_define_class_under(core,"UndefinedTensorImpl",rb_cObject);
    rb_ivar_set(undef,rb_intern("@instance"),rb_obj_alloc(undef));
    rb_undef_alloc_func(undef);
    F(undef,undefined_singleton,0,"singleton");
    M(undef,undefined_offset,1,"set_storage_offset");
    ref_class = klass("RRefInterface");
    F(ref_class,local_ref,3,"new");
    F(core,fetcher,1,"set_stack_trace_fetcher");
    F(core,fatal,3,"log_message_fatal");
    F(core,set_storage_factory,2,"set_storage_impl_create");
    quant_class = klass("Quantizer");
    blob_class = klass("Blob");
    for (auto k : {&ref_class,&quant_class,&blob_class}) rb_global_variable(k);
    M(GET(IValue),extract,-1,"to_rref","to_quantizer","to_blob");
    M(ref_class,ref_info,0,"owner","owner_name","is_owner","confirmed_by_owner","type");
    M(ref_class,Ref::close,0,"close");
    M(quant_class,Quant::close,0,"close");
    M(blob_class,Blob::close,0,"close");
    type_class = klass("TypeIndex");
    offset_class = klass("FunctionalityOffsetAndMask");
    rb_global_variable(&type_class);
    rb_global_variable(&offset_class);
    F(core,logging,0,"command_line_flags_has_been_parsed","usage_message","is_using_google_logging","init_logging",
      "update_logging_levels_from_flags","show_log_info_to_stderr","memory_profiling_enabled","throw_null_data_ptr_error");
    F(core,log_arg,1,"log_api_usage","set_usage_message","set_global_rank","report_overflow","register_privateuse1_backend");
    F(core,log_pairs,2,"log_api_usage_metadata","log_py_torch_ddp_usage");
    F(core,env,3,"set_env");
    F(core,parse,1,"parse_command_line_flags","init_caffe_logging");
    F(core,enforce,-1,"throw_enforce_not_met","throw_enforce_finite_not_met");
    F(logger,new_log,3,"new");
    M(logger,write_log,-1,"stream");
    M(logger,Owned<Log>::close,0,"close");
    F(sink,ignore,0,"new");
    M(sink,voidify,1,"&");
    F(offset_class,offset_new,-1,"new");
    M(offset_class,offset_read,0,"offset","mask");
    F(core,offsets,0,"offsets_and_masks","initialize_functionality_offsets_and_masks");
    M(GET(SmallVector),resize,1,"resize_for_overwrite","set_size");
    M(GET(SmallVector),Vec::close,0,"close");
    M(GET(Bitset),Owned<utils::bitset>::close,0,"close");
    F(type_class,index_new,1,"new");
    M(type_class,index_number,0,"to_i");
    F(core,info,1,"get_type_index","get_fully_qualified_type_name","demangle_type");
    F(core,maybe,1,"maybe_real","maybe_bool");
    F(core,profile,4,"report_out_of_memory_to_profiler","report_memory_usage_to_profiler");
    M(generator_class,gen_read,0,"key_set","pyobj","graphsafe_get_state");
    M(generator_class,gen_write,1,"graphsafe_set_state");
    M(generator_class,Gen::close,0,"close");
}
}
}
