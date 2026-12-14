// SPDX-License-Identifier: GPL-3.0-only
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/core/dynamic_type.h>
#include <ATen/core/type_factory.h>
#include <ATen/core/op_registration/infer_schema.h>
#include "api.hpp"
namespace rbtorch {
namespace functions {
c10::ScalarType dtype_arg(VALUE);
VALUE dtype_name(c10::ScalarType);
std::vector<int64_t> values(VALUE,bool);
}
namespace value_types {
VALUE wrap_type(const c10::TypePtr&);
std::vector<c10::TypePtr> parameters(VALUE);
}
namespace utilities {VALUE wrap_dynamic(const c10::DynamicTypePtr&);}
namespace type_tools {
using namespace c10;
using namespace functions;
using namespace value_types;
using T=Owned<TypePtr>;
using S=Owned<Stride>;
using V=Owned<VaryingShape<int64_t>>;
using H=Owned<SymbolicShape>;
VALUE stride, schema;
#define IS(x) (id==rb_intern(#x))
VALUE flag(bool v){return v ? Qtrue : Qfalse;}
std::optional<size_t> count(VALUE v) {
    if(NIL_P(v)) return {};
    auto n=integer(v);
    TORCH_CHECK(n>=0);
    return n;
}
std::optional<bool> opt(VALUE v){return NIL_P(v) ? std::nullopt : std::optional<bool>(boolean(v));}
VALUE create_stride(int n,VALUE* a,VALUE k){
    if(n) rb_check_arity(n,3,3);
    return checked([&]{return n ? S::create(k,count(a[0]),opt(a[1]),count(a[2])) : S::create(k,Stride{});});
}
VALUE complete(VALUE self){return checked([&]{return flag(S::get(self).isComplete());});}
VALUE equal(VALUE self,VALUE v){return checked([&]{return flag(rb_typeddata_is_kind_of(v,&S::type)&&S::get(self)==S::get(v));});}
VaryingShape<Stride> strides(VALUE v){
    if(NIL_P(v)) return {};
    if(!RB_TYPE_P(v,T_ARRAY)) throw Mismatch{};
    std::vector<std::optional<Stride>> result;
    for(long i=0;i<RARRAY_LEN(v);++i){
        VALUE x=rb_ary_entry(v,i);
        result.emplace_back(NIL_P(x)?std::nullopt:std::optional<Stride>(S::get(x)));
    }
    return VaryingShape<Stride>(std::move(result));
}
VALUE create_tensor(int n,VALUE* a,VALUE){
    rb_check_arity(n,3,7);
    return checked([&]{
        ID id=rb_frame_this_func();
        if(IS(create_contiguous)) return wrap_type(TensorType::createContiguous(dtype_arg(a[0]),Device(string_arg(a[1])),values(a[2],true)));
        auto dtype=NIL_P(a[0]) ? std::nullopt : std::optional<ScalarType>(dtype_arg(a[0]));
        auto device=NIL_P(a[1]) ? std::nullopt : std::optional<Device>(Device(string_arg(a[1])));
        if(n==4) {
            auto rank=count(a[2]);
            TORCH_CHECK(!rank || *rank<=1024);
            return wrap_type(TensorType::create(dtype,device,rank,opt(a[3])));
        }
        if(n==6) return wrap_type(TensorType::create(dtype,device,H::get(a[2]),strides(a[3]),opt(a[4]),opt(a[5])));
        TORCH_CHECK(n==7,"Expected 4, 6 or 7 arguments");
        auto& sizes=V::get(a[2]);
        auto& steps=V::get(a[3]);
        TORCH_CHECK(sizes.size()==steps.size());
        return wrap_type(TensorType::create(dtype,device,sizes,steps,opt(a[4]),opt(a[5]),boolean(a[6])));
    });
}
VALUE bool_type(VALUE){return checked([]{return wrap_type(TensorType::fromBoolType());});}
VALUE number_type(VALUE,VALUE v){return checked([&]{return wrap_type(TensorType::fromNumberType(*T::get(v)));});}
VALUE contiguous(VALUE,VALUE dims,VALUE fmt){
    return checked([&]{
        auto sizes=values(dims,true);
        auto format=argument(fmt,MemoryFormatType::get()).toMemoryFormat();
        TORCH_CHECK(format==MemoryFormat::Contiguous || (format==MemoryFormat::ChannelsLast && sizes.size()==4) ||
                    (format==MemoryFormat::ChannelsLast3d && sizes.size()==5));
        VALUE a=rb_ary_new();
        for(auto i:TensorType::contiguousStridesOf(sizes,format)) rb_ary_push(a,LL2NUM(i));
        return a;
    });
}
VALUE tensor_read(VALUE self){
    return checked([&]() -> VALUE {
        auto t=T::get(self)->expect<TensorType>();
        ID id=rb_frame_this_func();
        if(IS(scalar_type)) return t->scalarType()?dtype_name(*t->scalarType()):Qnil;
        auto& props=t->stride_properties().sizes();
        if(!props) return Qnil;
        VALUE result=rb_ary_new();
        for(auto& p:*props) rb_ary_push(result,p ? S::create(stride,*p) : Qnil);
        return result;
    });
}
VALUE modify(VALUE self,VALUE arg){
    return checked([&]{
        auto t=T::get(self)->expect<TensorType>();
        ID id=rb_frame_this_func();
        if(IS(with_sizes)) return wrap_type(t->withSizes(values(arg,true)));
        auto steps=strides(arg);
        TORCH_CHECK(!t->dim() || !steps.size() || t->dim()==steps.size());
        return wrap_type(t->withStrides(steps));
    });
}
VALUE pair(VALUE self,VALUE x,VALUE y){
    return checked([&]{
        auto t=T::get(self)->expect<TensorType>();
        ID id=rb_frame_this_func();
        if(IS(merge)) return wrap_type(t->merge(*T::get(x)->expect<TensorType>(),boolean(y)));
        auto dims=values(x,true), steps=values(y,false);
        TORCH_CHECK(dims.size()==steps.size());
        return wrap_type(t->withSizesStrides(dims,steps));
    });
}
VALUE named(int n,VALUE* a,VALUE){
    rb_check_arity(n,3,4);
    return checked([&]{
        auto items=parameters(a[2]);
        if(!RB_TYPE_P(a[1],T_ARRAY) || RARRAY_LEN(a[1])!=long(items.size())) throw Mismatch{};
        std::optional<QualifiedName> name;
        if(!NIL_P(a[0])) name.emplace(string_arg(a[0]));
        std::vector<std::string> labels;
        for(long i=0;i<RARRAY_LEN(a[1]);++i) labels.push_back(string_arg(rb_ary_entry(a[1],i)));
        if(n==4){
            if(!RB_TYPE_P(a[3],T_ARRAY) || RARRAY_LEN(a[3])>long(items.size())) throw Mismatch{};
            std::vector<IValue> defaults;
            for(long i=0;i<RARRAY_LEN(a[3]);++i) defaults.push_back(Owned<IValue>::get(rb_ary_entry(a[3],i)));
            return wrap_type(TupleType::createNamed(name,labels,items,defaults));
        }
        ID id=rb_frame_this_func();
        if(IS(create_named_views)) return wrap_type(TupleType::createNamed(name,std::vector<std::string_view>(labels.begin(),labels.end()),items));
        return wrap_type(TupleType::createNamed(name,labels,items));
    });
}
VALUE tuple_read(VALUE self){
    return checked([&]() -> VALUE {
        auto t=T::get(self)->expect<TupleType>();
        ID id=rb_frame_this_func();
        if(IS(schema)) return t->schema()?Owned<FunctionSchema>::create(schema,*t->schema()):Qnil;
        auto names=t->names();
        if(!names) return Qnil;
        VALUE a=rb_ary_new();
        for(auto name:*names) rb_ary_push(a,ruby_string(std::string(name)));
        return a;
    });
}
VALUE type_of(VALUE,VALUE v){
    return checked([&]{
        ID id=rb_frame_this_func();
        auto k=string_arg(v);
#define CPP_TYPE(name,t) if(k==name){ if(IS(get_fake_type_ptr)) return wrap_type(getFakeTypePtr<t>()); \
 if(IS(get_fake_type_ptr_copy)) return wrap_type(getFakeTypePtrCopy<t>()); \
 if(IS(get_type_ptr_copy)) return wrap_type(getTypePtrCopy<t>()); return wrap_type(getTypePtr<t>()); }
        CPP_TYPE("int",int64_t)
        CPP_TYPE("float",double)
        CPP_TYPE("bool",bool)
        CPP_TYPE("tensor",at::Tensor)
        CPP_TYPE("str",std::string)
        CPP_TYPE("dtype",ScalarType)
        throw Mismatch{};
    });
}
VALUE unify(VALUE,VALUE v,VALUE allow,VALUE hint){
    return checked([&]() -> VALUE {
        auto types=parameters(v);
        TORCH_CHECK(!types.empty());
        std::ostringstream reason;
        auto t=unifyTypeList(types,reason,boolean(allow),NIL_P(hint)?TypePtr{}:T::get(hint));
        return t ? wrap_type(*t) : Qnil;
    });
}
VALUE subtract(VALUE self,VALUE v){
    return checked([&]() -> VALUE {
        auto types=parameters(v);
        auto t=T::get(self)->expect<UnionType>()->subtractTypeSet(types);
        return t?wrap_type(*t):Qnil;
    });
}
VALUE primitive(VALUE,VALUE x,VALUE y){
    return checked([&]() -> VALUE {
        ID id=rb_frame_this_func();
        using Shape=Owned<ShapeSymbol>;
        if(IS(merge_symbol)) return Shape::create(CLASS_OF(x),merge_primitive(Shape::get(x),Shape::get(y)));
        if(IS(merge_stride)){
            auto s=merge_primitive(NIL_P(x)?std::nullopt:std::optional<Stride>(S::get(x)),
                                   NIL_P(y)?std::nullopt:std::optional<Stride>(S::get(y)));
            return s?S::create(stride,*s):Qnil;
        }
        auto n=merge_primitive(count(x),count(y));
        return n?SIZET2NUM(*n):Qnil;
    });
}
VALUE verbosity(VALUE){return INT2NUM(static_cast<int>(type_verbosity()));}
VALUE show(VALUE self){return checked([&]{H::get(self).dump();return Qnil;});}
using D=DynamicTypeFactory;
using A=DefaultTypeFactory;
using DT=ivalue::TupleTypeFactory<DynamicType>;
using AT=ivalue::TupleTypeFactory<TupleType>;
using utilities::wrap_dynamic;
VALUE factory(VALUE,VALUE v,VALUE dynamic){
    return checked([&]() -> VALUE {
        ID id=rb_frame_this_func();
        bool d=boolean(dynamic);
        if(IS(create_named)){
            auto name=string_arg(v);
            return d?wrap_dynamic(DynamicType::create(*VarType::create(name))):wrap_type(A::createNamed<VarType>(name));
        }
        if(IS(fallback)){
            auto& t=T::get(v);
            TORCH_CHECK(t->kind()==TypeKind::TupleType || (t->kind()==TypeKind::DynamicType &&
                t->expect<DynamicType>()->tag()==DynamicType::Tag::Tuple));
            return d?wrap_dynamic(DT::fallback(*t)):wrap_type(AT::fallback(*t));
        }
        if(IS(create_tuple)){
            auto types=parameters(v);
            return d?wrap_dynamic(DT::create(types)):wrap_type(AT::create(types));
        }
        if(RB_TYPE_P(v,T_ARRAY)){
            auto types=parameters(v);
            return d?wrap_dynamic(DynamicType::create(*TupleType::create(types))):wrap_type(A::create<TupleType>(types));
        }
        auto t=T::get(v);
        return d?wrap_dynamic(DynamicType::create(*ListType::create(t))):wrap_type(A::create<ListType>(t));
    });
}
VALUE base_types(VALUE,VALUE dynamic){
    return checked([&]{
        ID id=rb_frame_this_func();
        bool d=boolean(dynamic);
        if(IS(get)) return d?wrap_dynamic(DynamicType::create(*IntType::get())):wrap_type(A::get<IntType>());
        VALUE h=rb_hash_new();
        for(auto& item:d?D::basePythonTypes():A::basePythonTypes()){
            VALUE type=d?wrap_dynamic(item.second->expect<DynamicType>()):wrap_type(item.second);
            rb_hash_aset(h,ruby_string(item.first),type);
        }
        return h;
    });
}
VALUE named_tuple(VALUE,VALUE name,VALUE fields,VALUE items,VALUE dynamic){
    return checked([&]{
        auto types=parameters(items);
        if(!RB_TYPE_P(fields,T_ARRAY) || RARRAY_LEN(fields)!=long(types.size())) throw Mismatch{};
        auto title=string_arg(name);
        std::vector<std::string> labels;
        for(long i=0;i<RARRAY_LEN(fields);++i) labels.push_back(string_arg(rb_ary_entry(fields,i)));
        std::vector<std::string_view> names(labels.begin(),labels.end());
        return boolean(dynamic)?wrap_dynamic(DynamicType::create(*A::createNamedTuple(title,names,types))):wrap_type(A::createNamedTuple(title,names,types));
    });
}
VALUE dynamic(int n,VALUE* a,VALUE){
    rb_check_arity(n,0,1);
    return checked([&]{return wrap_dynamic(n?DynamicType::create(*ListType::create(T::get(a[0]))):DynamicType::create(*IntType::get()));});
}
VALUE arguments(VALUE self){
    return checked([&]{
        auto d=T::get(self)->expect<DynamicType>();
        TORCH_CHECK(d->tag()!=DynamicType::Tag::Class);
        VALUE a=rb_ary_new();
        for(auto& item:d->arguments().elems)
            rb_ary_push(a,rb_ary_new_from_args(2,item.label?ruby_string(*item.label):Qnil,wrap_dynamic(item.ty)));
        return a;
    });
}
VALUE list_type(VALUE,VALUE name,VALUE t){return checked([&]{return wrap_type(ListType::get(string_arg(name),T::get(t)));});}
VALUE dict_type(VALUE,VALUE name,VALUE key,VALUE t){return checked([&]{return wrap_type(DictType::get(string_arg(name),T::get(key),T::get(t)));});}
VALUE optional(VALUE,VALUE t){return checked([&]{return wrap_type(OptionalType::get(T::get(t)));});}
using Env = Owned<TypeEnv>;
VALUE env_new(VALUE k) { return checked([&] { return Env::create(k); }); }
VALUE match(VALUE,VALUE formal,VALUE actual,VALUE env) {
    return checked([&] {
        auto result = matchTypeVariables(T::get(formal),T::get(actual),Env::get(env));
        auto reason = result.success() ? Qnil : ruby_string(result.reason());
        auto call = [&] { return rb_class_new_instance(1,&reason,rb_path2class("RbTorchAI::C10::MatchTypeReturn")); };
        return protect(call);
    });
}
VALUE evaluate(VALUE,VALUE type,VALUE env) {
    return checked([&]() -> VALUE {
        auto result = tryEvalTypeVariables(T::get(type),Env::get(env));
        return result ? wrap_type(result) : Qnil;
    });
}
VALUE annotation(VALUE self) {
    bool custom = rb_block_given_p();
    return checked([&] {
        auto type = T::get(self);
        if (!custom) return ruby_string(type->annotation_str());
        return ruby_string(type->annotation_str([](const Type& t) -> std::optional<std::string> {
            auto kind = ID2SYM(rb_intern(typeKindToString(t.kind())));
            auto call = [&] { return rb_yield(kind); };
            auto replacement = protect(call);
            if (NIL_P(replacement)) return std::nullopt;
            return string_arg(replacement);
        }));
    });
}
VALUE no_any(VALUE,VALUE base,VALUE what,VALUE name,VALUE type) {
    return checked([&] {
        checkNoAny(*T::get(base),string_arg(what).c_str(),string_arg(name),T::get(type));
        return Qnil;
    });
}
VALUE differences(VALUE,VALUE inferred,VALUE specified) {
    return checked([&]() -> VALUE {
        auto message = findSchemaDifferences(Owned<FunctionSchema>::get(inferred),Owned<FunctionSchema>::get(specified));
        return message ? ruby_string(*message) : Qnil;
    });
}
VALUE single_schema(VALUE,VALUE name,VALUE overload) {
    return checked([&] {
        auto result = inferFunctionSchemaSingleReturn<at::Tensor(const at::Tensor&)>(string_arg(name),string_arg(overload));
        return Owned<FunctionSchema>::create(schema,std::move(result));
    });
}
VALUE flattened(VALUE) {
    return checked([] {
        using Signature = std::tuple<at::Tensor,at::Tensor>(const at::Tensor&);
        return Owned<FunctionSchema>::create(schema,inferFunctionSchemaFlattenedReturns<Signature>());
    });
}
VALUE enum_equal(VALUE self,VALUE other) {
    return checked([&] { return flag(*T::get(self)==*T::get(other)); });
}
VALUE named_name(VALUE self) {
    return checked([&]() -> VALUE {
        auto t = T::get(self)->expect<NamedType>();
        return t->name() ? ruby_string(t->name()->qualifiedName()) : Qnil;
    });
}
// standardizeVectorForUnion is not exported by the 2.8 shared library.
// Use exported type operations in the order used by aten/core/union_type.cpp.
void flatten(const TypePtr& t,std::vector<TypePtr>& types) {
    if (t->kind()==TypeKind::OptionalType) {
        flatten(t->expect<OptionalType>()->getElementType(),types);
        types.push_back(NoneType::get());
    } else if (t->kind()==TypeKind::UnionType) {
        for (auto& inner : t->containedTypes()) flatten(inner,types);
    } else if (t->kind()==TypeKind::NumberType) {
        types.insert(types.end(),{IntType::get(),FloatType::get(),ComplexType::get()});
    } else types.push_back(t);
}
VALUE standardize(int n,VALUE* a,VALUE) {
    rb_check_arity(n,1,2);
    VALUE dest = a[n-1];
    rb_check_type(a[0],T_ARRAY);
    rb_check_type(dest,T_ARRAY);
    rb_check_frozen(dest);
    return checked([&] {
        std::vector<TypePtr> types;
        if (n==2) for (long i=0;i<RARRAY_LEN(dest);++i) types.push_back(T::get(rb_ary_entry(dest,i)));
        for (long i=0;i<RARRAY_LEN(a[0]);++i) flatten(T::get(rb_ary_entry(a[0],i)),types);
        for (size_t i=types.size();i-- > 1;) {
            for (size_t j=i;j-- > 0;) {
                if (types[i]->isSubtypeOf(*NoneType::get()) != types[j]->isSubtypeOf(*NoneType::get())) continue;
                if (auto common = unifyTypes(types[i],types[j],false)) {
                    types[j] = *common;
                    types[i] = types.back();
                    types.pop_back();
                    break;
                }
            }
        }
        std::sort(types.begin(),types.end(),[](auto& x,auto& y) {
            return x->kind()==y->kind() ? x->str()<y->str() : x->kind()<y->kind();
        });
        auto out = rb_ary_new();
        for (auto& type : types) rb_ary_push(out,wrap_type(type));
        return rb_ary_replace(dest,out);
    });
}
void register_all(VALUE core) {
    stride=rb_define_class_under(core,"Stride",rb_cObject);
    schema=rb_const_get(core,rb_intern("FunctionSchema"));
    rb_global_variable(&stride);
    rb_global_variable(&schema);
    rb_undef_alloc_func(stride);
#define GET(name) rb_const_get(core,rb_intern(#name))
#define F(k,f,n,...) for(auto name:{__VA_ARGS__}) rb_define_singleton_method(k,name,RUBY_METHOD_FUNC(f),n)
    F(core,standardize,-1,"standardize_vector_for_union");
#define M(k,f,n,...) for(auto name:{__VA_ARGS__}) rb_define_method(k,name,RUBY_METHOD_FUNC(f),n)
    auto env = rb_define_class_under(core,"TypeEnv",rb_cObject);
    rb_undef_alloc_func(env);
    F(env,env_new,0,"new");
    F(core,match,3,"match_type_variables");
    F(core,evaluate,2,"try_eval_type_variables");
    M(GET(Type),annotation,0,"annotation_str");
    for (auto k : {GET(StorageType),GET(StringType),GET(SymBoolType),GET(SymIntType),GET(SymFloatType)})
        M(k,annotation,0,"annotation_str_impl");
    F(core,no_any,4,"check_no_any");
    F(core,differences,2,"find_schema_differences");
    F(core,single_schema,2,"infer_function_schema_single_return");
    F(core,flattened,0,"infer_function_schema_flattened_returns");
    for (auto k : {GET(ScalarTypeType),GET(MemoryFormatType),GET(LayoutType)})
        M(k,enum_equal,1,"equals");
    M(GET(Type),named_name,0,"qualified_type_name");
    VALUE factory_class=rb_define_class_under(core,"TypeFactoryBase",rb_cObject);
    rb_undef_alloc_func(factory_class);
    F(factory_class,factory,2,"create","create_named","create_tuple","fallback");
    F(factory_class,base_types,1,"get","base_python_types");
    F(factory_class,named_tuple,4,"create_named_tuple");
    F(core,dynamic,-1,"dyn_t");
    M(GET(DynamicType),arguments,0,"arguments");
    F(GET(ListType),list_type,2,"get");
    F(GET(DictType),dict_type,3,"get");
    F(GET(OptionalType),optional,1,"get");
    F(stride,create_stride,-1,"new");
    M(stride,complete,0,"is_complete");
    M(stride,equal,1,"==");
    VALUE t=GET(TensorType);
    F(t,create_tensor,-1,"create_contiguous","from_metadata");
    F(t,bool_type,0,"from_bool_type");
    F(t,number_type,1,"from_number_type");
    F(t,contiguous,2,"contiguous_strides_of");
    M(t,tensor_read,0,"scalar_type","stride_properties");
    M(t,modify,1,"with_sizes","with_strides");
    M(t,pair,2,"with_sizes_strides","merge");
    F(GET(TupleType),named,-1,"create_named","create_named_views");
    M(GET(TupleType),tuple_read,0,"names","schema");
    F(core,type_of,1,"get_type_ptr","get_type_ptr_copy","get_fake_type_ptr","get_fake_type_ptr_copy");
    F(core,unify,3,"unify_type_list");
    M(GET(UnionType),subtract,1,"subtract_type_set");
    F(core,primitive,2,"merge_symbol","merge_stride","merge_primitive");
    F(core,verbosity,0,"type_verbosity");
    M(GET(SymbolicShape),show,0,"dump");
    M(GET(DynamicType),T::close,0,"close");
}
}
}
