// SPDX-License-Identifier: GPL-3.0-only
#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/util/Backtrace.h>
#include "api.hpp"
namespace rbtorch::diagnostics {
using namespace c10;
#define IS(x) (id==rb_intern(#x))
VALUE flag(bool v){return v ? Qtrue : Qfalse;}
template<class K> VALUE kernel(VALUE k){
    return checked([&]{
        ID id=rb_frame_this_func();
        if(IS(make_fallthrough)) return Owned<K>::create(k,K::makeFallthrough());
        if(IS(make_named_not_supported)) return Owned<K>::create(k,K::makeNamedNotSupported());
        if(IS(make_ambiguous_autograd_other)) return Owned<K>::create(k,K::makeAmbiguousAutogradOther());
        return Owned<K>::create(k);
    });
}
template<class K> VALUE inspect(VALUE self){
    return checked([&]{
        auto& k=Owned<K>::get(self);
        ID id=rb_frame_this_func();
        if constexpr(std::is_same_v<K,KernelFunction>){
            if(IS(is_valid_unboxed)) return flag(k.isValidUnboxed());
            if(IS(is_valid_sym_unboxed)) return flag(k.isValidSymUnboxed());
            if(IS(dump_state)) return ruby_string(k.dumpState());
        }
        return flag(IS(is_valid)?k.isValid():k.isFallthrough());
    });
}
using Kernel=Owned<KernelFunction>;
VALUE from_box(VALUE klass,VALUE value){
    return checked([&]{return Kernel::create(klass,KernelFunction::makeFromBoxedKernel(Owned<BoxedKernel>::get(value)));});
}
VALUE equal(VALUE self,VALUE v){
    return checked([&]{return flag(Kernel::get(self)._equalsBoxedAndUnboxed(Kernel::get(v)));});
}
struct Location {
    std::string function,file;
    uint32_t line;
    explicit Location(VALUE v){
        if(!RB_TYPE_P(v,T_ARRAY)||RARRAY_LEN(v)!=3) throw Mismatch{};
        function=string_arg(rb_ary_entry(v,0));
        file=string_arg(rb_ary_entry(v,1));
        auto n=integer(rb_ary_entry(v,2));
        TORCH_CHECK(n>=0 && n<=UINT32_MAX);
        line=n;
    }
    SourceLocation get() const{return {function.c_str(),file.c_str(),line};}
};
using E=Owned<std::unique_ptr<Error>>;
using Trace=Owned<Backtrace>;
VALUE trace_class,accelerator;
Backtrace trace(VALUE v){return NIL_P(v)?nullptr:Trace::get(v);}
VALUE capture(VALUE,VALUE a,VALUE b,VALUE c){
    return checked([&]{
        auto start=integer(a),n=integer(b);
        TORCH_CHECK(start>=0 && start<=1024 && n>=0 && n<=1024);
        return Trace::create(trace_class,get_lazy_backtrace(start,n,boolean(c)));
    });
}
VALUE fetch(VALUE self){return checked([&]{return ruby_string(Trace::get(self)->get());});}
VALUE error_new(int n,VALUE* a,VALUE k){
    rb_check_arity(n,1,6);
    return checked([&]{
        if(k==accelerator){
            TORCH_CHECK(n==3);
            auto code=integer(a[1]);
            TORCH_CHECK(code>=INT32_MIN && code<=INT32_MAX);
            return E::create(k,std::make_unique<AcceleratorError>(Location(a[0]).get(),code,string_arg(a[2])));
        }
        if(n==6){
            auto line=integer(a[1]);
            TORCH_CHECK(line>=0 && line<=UINT32_MAX && NIL_P(a[5]));
            return E::create(k,std::make_unique<Error>(string_arg(a[0]).c_str(),line,string_arg(a[2]).c_str(),
                string_arg(a[3]),trace(a[4]),nullptr));
        }
        if(n==2 && RB_TYPE_P(a[0],T_ARRAY))
            return E::create(k,std::make_unique<Error>(Location(a[0]).get(),string_arg(a[1])));
        TORCH_CHECK(n<=3 && (n<3 || NIL_P(a[2])));
        return E::create(k,std::make_unique<Error>(string_arg(a[0]),n>1?trace(a[1]):nullptr,nullptr));
    });
}
VALUE context(VALUE self,VALUE v){return checked([&]{E::get(self)->add_context(string_arg(v));return Qnil;});}
VALUE error_read(VALUE self){
    return checked([&]() -> VALUE {
        auto& e=*E::get(self);
        ID id=rb_frame_this_func();
        if(IS(msg)) return ruby_string(e.msg());
        if(IS(what)) return ruby_string(e.what());
        if(IS(what_without_backtrace)) return ruby_string(e.what_without_backtrace());
        if(IS(caller)) return e.caller()?ULL2NUM(reinterpret_cast<uintptr_t>(e.caller())):Qnil;
        if(IS(backtrace)) return e.backtrace()?Trace::create(trace_class,e.backtrace()):Qnil;
        if(IS(get_error_code)) return INT2NUM(dynamic_cast<AcceleratorError&>(e).get_error_code());
        VALUE a=rb_ary_new();
        for(auto& text:e.context()) rb_ary_push(a,ruby_string(text));
        return a;
    });
}
// The warning keeps raw pointers to both source strings.
struct Notice {
    Location loc;
    Warning warning;
    Notice(VALUE source,Warning::warning_variant_t kind,VALUE msg,bool verbatim,bool cstr):
        loc(source),warning(NIL_P(msg)?Warning(kind,loc.get(),c10::detail::CompileTimeEmptyString{},verbatim):
        cstr?Warning(kind,loc.get(),string_arg(msg).c_str(),verbatim):Warning(kind,loc.get(),string_arg(msg),verbatim)){}
};
using W=Owned<Notice>;
VALUE warning_new(int n,VALUE* a,VALUE k){
    rb_check_arity(n,4,5);
    return checked([&]{
        Warning::warning_variant_t kind=Warning::UserWarning{};
        auto name=string_arg(a[0]);
        if(name=="deprecation") kind=Warning::DeprecationWarning{};
        else TORCH_CHECK(name=="user");
        return W::create(k,a[1],kind,a[2],boolean(a[3]),n==5 && boolean(a[4]));
    });
}
VALUE warning_read(VALUE self){
    return checked([&]() -> VALUE {
        auto& w=W::get(self).warning;
        ID id=rb_frame_this_func();
        if(IS(msg)) return ruby_string(w.msg());
        if(IS(type)) return ID2SYM(rb_intern(w.type().index()?"deprecation":"user"));
        if(IS(verbatim)) return flag(w.verbatim());
        auto& l=w.source_location();
        return rb_ary_new_from_args(3,ruby_string(l.function),ruby_string(l.file),UINT2NUM(l.line));
    });
}
VALUE emit(VALUE,VALUE v){return checked([&]{c10::warn(W::get(v).warning);return Qnil;});}
VALUE always(VALUE){return flag(WarningUtils::get_warnAlways());}
VALUE setting(VALUE,VALUE v){return checked([&]{WarningUtils::set_warnAlways(boolean(v));return Qnil;});}
VALUE guard(VALUE k,VALUE v){return checked([&]{return Owned<WarningUtils::WarnAlways>::create(k,boolean(v));});}
void register_all(VALUE core){
#define F(k,f,n,...) for(auto name:{__VA_ARGS__}) rb_define_singleton_method(k,name,RUBY_METHOD_FUNC(f),n)
#define M(k,f,n,...) for(auto name:{__VA_ARGS__}) rb_define_method(k,name,RUBY_METHOD_FUNC(f),n)
    auto klass=[&](const char* name){VALUE k=rb_define_class_under(core,name,rb_cObject);rb_undef_alloc_func(k);return k;};
    VALUE boxed=klass("BoxedKernel"),fn=klass("KernelFunction"),err=klass("Error"),warning=klass("Warning");
    accelerator=rb_define_class_under(core,"AcceleratorError",err);
    trace_class=klass("Backtrace");
    rb_global_variable(&trace_class);
    rb_global_variable(&accelerator);
    F(boxed,kernel<BoxedKernel>,0,"new","make_fallthrough","make_named_not_supported","make_ambiguous_autograd_other");
    F(fn,kernel<KernelFunction>,0,"new","make_fallthrough","make_named_not_supported","make_ambiguous_autograd_other");
    M(boxed,inspect<BoxedKernel>,0,"is_valid","is_fallthrough");
    M(fn,inspect<KernelFunction>,0,"is_valid","is_fallthrough","is_valid_unboxed","is_valid_sym_unboxed","dump_state");
    F(fn,from_box,1,"make_from_boxed_kernel");
    M(fn,equal,1,"_equals_boxed_and_unboxed");
    F(core,capture,3,"get_lazy_backtrace");
    M(trace_class,fetch,0,"get");
    F(err,error_new,-1,"new");
    M(err,error_read,0,"msg","what","what_without_backtrace","context","caller","backtrace");
    M(err,context,1,"add_context");
    M(accelerator,error_read,0,"get_error_code");
    F(warning,warning_new,-1,"new");
    M(warning,warning_read,0,"msg","type","source_location","verbatim");
    F(core,emit,1,"warn");
    F(core,always,0,"get_warn_always");
    F(core,setting,1,"set_warn_always");
    auto g=klass("WarnAlways");
    F(g,guard,1,"new");
    M(g,Owned<WarningUtils::WarnAlways>::close,0,"close");
}
}
