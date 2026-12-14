// SPDX-License-Identifier: GPL-3.0-only
#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/core/Event.h>
#include <c10/util/ApproximateClock.h>
#include <c10/util/Backtrace.h>
#include <c10/util/Registry.h>
#include <c10/util/hash.h>
#include <c10/util/Load.h>
#include <c10/util/bit_cast.h>
#include "api.hpp"
namespace rbtorch {
namespace utilities {uint64_t unsigned_word(VALUE);}
namespace functions {
c10::ScalarType dtype_arg(VALUE);
std::vector<int64_t> values(VALUE,bool);
}
namespace extras {
using namespace c10;
using utilities::unsigned_word;
using functions::values;
using Clock=ApproximateClockToUnixTimeConverter;
using Digest=Owned<sha1>;
#define IS(x) (id==rb_intern(#x))
VALUE flag(bool v){return v ? Qtrue : Qfalse;}
VALUE hash_pair(VALUE,VALUE a,VALUE b) {
    return checked([&]{
        ID id=rb_frame_this_func();
        if(IS(hash_combine)) return SIZET2NUM(hash_combine(unsigned_word(a),unsigned_word(b)));
        if(IS(get_hash)) return SIZET2NUM(get_hash(integer(a),integer(b)));
        auto k=string_arg(a);
        if(k=="int") return SIZET2NUM(c10::hash<int64_t>{}(integer(b)));
        if(k=="dtype") return SIZET2NUM(_hash_detail::dispatch_hash(functions::dtype_arg(b)));
        if(k=="string") return SIZET2NUM(_hash_detail::dispatch_hash(string_arg(b)));
        if(k=="complex"){
            if(!RB_TYPE_P(b,T_COMPLEX)) throw Mismatch{};
            return SIZET2NUM(c10::hash<complex<double>>{}({NUM2DBL(rb_complex_real(b)),NUM2DBL(rb_complex_imag(b))}));
        }
        auto v=values(b,false);
        if(k=="array") return SIZET2NUM(c10::hash<ArrayRef<int64_t>>{}(v));
        if(k=="vector") return SIZET2NUM(c10::hash<decltype(v)>{}(v));
        TORCH_CHECK(v.size()==2);
        if(k=="pair") return SIZET2NUM(c10::hash<std::pair<int64_t,int64_t>>{}({v[0],v[1]}));
        if(k=="tuple") return SIZET2NUM(c10::hash<std::tuple<int64_t,int64_t>>{}({v[0],v[1]}));
        throw Mismatch{};
    });
}
VALUE word(VALUE,VALUE v){
    return checked([&]() -> VALUE {
        ID id=rb_frame_this_func();
        auto n=unsigned_word(v);
        if(IS(simple_get_hash)) return SIZET2NUM(_hash_detail::simple_get_hash(n));
        if(IS(bit_cast_double)) return DBL2NUM(c10::bit_cast<double>(n));
        if(IS(load_word)) return ULL2NUM(c10::load<uint64_t>(&n));
        if(IS(load_bytes)) return ULL2NUM(c10::load<uint64_t>(static_cast<const void*>(&n)));
        if(IS(unsigned_signum)) return INT2NUM(signum(n,std::true_type{}));
        if(IS(unsigned_negative)) return flag(is_negative(n,std::true_type{}));
        return ULL2NUM(twang_mix64(n));
    });
}
VALUE digest_new(VALUE k,VALUE v){
    return checked([&]{auto s=string_arg(v); VALUE obj=Digest::create(k,s); if(s.empty()) Digest::get(obj).reset();return obj;});
}
VALUE digest_read(VALUE self){
    return checked([&]() -> VALUE {
        ID id=rb_frame_this_func();
        auto& d=Digest::get(self);
        if(IS(reset)){d.reset();return Qnil;}
        return ruby_string(d.str());
    });
}
VALUE strings(VALUE,VALUE v){
    return checked([&]{
        ID id=rb_frame_this_func();
        if(IS(key_str_repr)) return ruby_string(RB_INTEGER_TYPE_P(v)?KeyStrRepr(integer(v)):KeyStrRepr(string_arg(v)));
        if(IS(print_sequence)){
            std::ostringstream s;
            auto data=values(v,false);
            PrintSequence(s,data.begin(),data.end());
            return ruby_string(s.str());
        }
        auto text=string_arg(v);
        if(IS(demangle)) return ruby_string(demangle(text.c_str()));
        if(IS(read_complex)){
            std::istringstream input(text);
            complex<double> z;
            TORCH_CHECK(input>>z,"Invalid complex number");
            return rb_complex_new(DBL2NUM(z.real()),DBL2NUM(z.imag()));
        }
        std::ostringstream s;
        printQuotedString(s,text);
        return ruby_string(s.str());
    });
}
VALUE join(VALUE,VALUE delim,VALUE v){
    return checked([&]{
        if(!RB_TYPE_P(v,T_ARRAY)) throw Mismatch{};
        std::vector<std::string> items;
        for(long i=0;i<RARRAY_LEN(v);++i) items.push_back(string_arg(rb_ary_entry(v,i)));
        return ruby_string(Join(string_arg(delim),items));
    });
}
VALUE replace(VALUE,VALUE v,VALUE x,VALUE y){
    Check_Type(v,T_STRING);
    rb_check_frozen(v);
    return checked([&]{
        auto s=string_arg(v), from=string_arg(x);
        TORCH_CHECK(!from.empty());
        auto n=ReplaceAll(s,from,string_arg(y));
        rb_str_replace(v,ruby_string(s));
        return SIZET2NUM(n);
    });
}
VALUE backtrace(VALUE,VALUE a,VALUE b,VALUE c){
    return checked([&]{
        auto start=integer(a), count=integer(b);
        TORCH_CHECK(start>=0 && start<=1024 && count>=0 && count<=1024);
        return ruby_string(get_backtrace(start,count,boolean(c)));
    });
}
VALUE channels(VALUE,VALUE a,VALUE b){
    return checked([&]{
        ID id=rb_frame_this_func();
        auto dims=values(a,true),steps=values(b,true);
        TORCH_CHECK(dims.size()==steps.size() && dims.size()==(IS(is_channels_last_strides_2d_s4)?4:5));
        return flag(dims.size()==4 ? is_channels_last_strides_2d_s4<int64_t>(dims,steps) :
            is_channels_last_strides_3d_s5<int64_t>(dims,steps));
    });
}
VALUE clock_new(VALUE k){return checked([&]{return Owned<Clock>::create(k);});}
VALUE measure(VALUE){
    return checked([]{auto p=Clock::measurePair();return rb_ary_new_from_args(2,LL2NUM(p.t_),ULL2NUM(p.approx_t_));});
}
using Converter=Owned<std::function<c10::time_t(approx_time_t)>>;
VALUE converter;
VALUE make(VALUE self){return checked([&]{return Converter::create(converter,Owned<Clock>::get(self).makeConverter());});}
VALUE convert(VALUE self,VALUE t){return checked([&]{return LL2NUM(Converter::get(self)(unsigned_word(t)));});}
template<class T> VALUE packed(int n,VALUE* a,VALUE k){
    rb_check_arity(n,0,1);
    return checked([&]{
        using I=decltype(T{}.val_);
        auto x=n ? integer(a[0]) : 0;
        TORCH_CHECK(x>=std::numeric_limits<I>::min() && x<=std::numeric_limits<I>::max(),"Value out of range");
        return Owned<T>::create(k,T(static_cast<I>(x)));
    });
}
template<class T> VALUE unpacked(VALUE self){return checked([&]{return LL2NUM(Owned<T>::get(self).val_);});}
template<class T> void scalar(VALUE core,const char* name){
    auto k=rb_define_class_under(core,name,rb_cObject);
    rb_undef_alloc_func(k);
    rb_define_singleton_method(k,"new",RUBY_METHOD_FUNC(packed<T>),-1);
    rb_define_method(k,"val_",RUBY_METHOD_FUNC(unpacked<T>),0);
}
VALUE event_move(VALUE k,VALUE src){
    return checked([&]{auto obj=Owned<Event>::create(k,std::move(Owned<Event>::get(src)));Owned<Event>::close(src);return obj;});
}
VALUE sym_assign(int n,VALUE* a,VALUE self){
    rb_check_arity(n,1,2);
    return checked([&]{auto& src=Owned<SymInt>::get(a[0]);if(self!=a[0]){
        if(n==2 && boolean(a[1])){Owned<SymInt>::get(self)=std::move(src);Owned<SymInt>::close(a[0]);}
        else Owned<SymInt>::get(self)=src;
    }return self;});
}
template<class T> VALUE assign(VALUE self,VALUE v){
    return checked([&]{Owned<T>::get(self)=Owned<T>::get(v);return self;});
}
VALUE erase_at(VALUE self,VALUE index){
    return checked([&]{
        auto& dict=Owned<impl::GenericDict>::get(self);
        auto n=integer(index);
        TORCH_CHECK(n>=0 && static_cast<size_t>(n)<dict.size(),"Invalid dictionary position");
        auto pos=dict.begin();
        while(n-->0) ++pos;
        dict.erase(pos);
        return Qnil;
    });
}
VALUE retag(VALUE self,VALUE v){
    return checked([&]() -> VALUE {
        ID id=rb_frame_this_func();
        auto t=Owned<TypePtr>::get(v);
        if(IS(unsafe_set_element_type)){
            auto& l=Owned<impl::GenericList>::get(self);
            TORCH_CHECK(l.empty() && l.use_count()==1);
            l.unsafeSetElementType(t);
        } else {
            auto& d=Owned<impl::GenericDict>::get(self);
            TORCH_CHECK(d.empty()); d=d.copy();
            if(IS(unsafe_set_key_type)){
                TORCH_CHECK(t->kind()==TypeKind::IntType || t->kind()==TypeKind::StringType);
                d.unsafeSetKeyType(t);
            } else d.unsafeSetValueType(t);
        }
        return Qnil;
    });
}
void register_all(VALUE core){
#define GET(x) rb_const_get(core,rb_intern(#x))
#define F(k,f,n,...) for(auto name:{__VA_ARGS__}) rb_define_singleton_method(k,name,RUBY_METHOD_FUNC(f),n)
#define M(k,f,n,...) for(auto name:{__VA_ARGS__}) rb_define_method(k,name,RUBY_METHOD_FUNC(f),n)
    F(core,hash_pair,2,"hash_combine","get_hash","hash_value");
    F(core,word,1,"twang_mix64","simple_get_hash","bit_cast_double","load_word","load_bytes","unsigned_signum","unsigned_negative");
    F(core,strings,1,"print_sequence","key_str_repr","demangle","print_quoted_string","read_complex");
    F(core,join,2,"join");
    F(core,replace,3,"replace_all");
    F(core,backtrace,3,"get_backtrace");
    F(core,channels,2,"is_channels_last_strides_2d_s4","is_channels_last_strides_3d_s5");
    auto digest=rb_define_class_under(core,"Sha1",rb_cObject);
    rb_undef_alloc_func(digest);
    F(digest,digest_new,1,"new");
    M(digest,digest_read,0,"reset","str");
    auto clock=rb_define_class_under(core,"ApproximateClockToUnixTimeConverter",rb_cObject);
    rb_undef_alloc_func(clock);
    converter=rb_define_class_under(core,"ClockConverter",rb_cObject);
    rb_global_variable(&converter);
    rb_undef_alloc_func(converter);
    F(clock,clock_new,0,"new");
    F(clock,measure,0,"measure_pair");
    M(clock,make,0,"make_converter");
    M(converter,convert,1,"call");
    scalar<bits16>(core,"Bits16");
    scalar<bits8>(core,"Bits8");
    scalar<bits1x8>(core,"Bits1x8");
    scalar<bits2x4>(core,"Bits2x4");
    scalar<bits4x2>(core,"Bits4x2");
    scalar<qint8>(core,"QInt8");
    scalar<qint32>(core,"QInt32");
    scalar<quint8>(core,"QUInt8");
    scalar<quint2x4>(core,"QUInt2x4");
    scalar<quint4x2>(core,"QUInt4x2");
    M(GET(List),assign<impl::GenericList>,1,"assign");
    M(GET(Dict),assign<impl::GenericDict>,1,"assign");
    M(GET(List),retag,1,"unsafe_set_element_type");
    M(GET(Dict),erase_at,1,"erase_at");
    M(GET(Dict),retag,1,"unsafe_set_key_type","unsafe_set_value_type");
    M(GET(List),Owned<impl::GenericList>::close,0,"close");
    M(GET(Dict),Owned<impl::GenericDict>::close,0,"close");
    M(GET(SymInt),sym_assign,-1,"assign");
    M(GET(SymInt),Owned<SymInt>::close,0,"close");
    F(GET(Event),event_move,1,"move");
    M(GET(Event),Owned<Event>::close,0,"close");
    M(GET(Event),Owned<Event>::move,1,"assign");
}
}
}
