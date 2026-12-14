#include <ATen/core/dispatch/Dispatcher.h>
#include "api.hpp"

namespace rbtorch {
namespace implementation { c10::DispatchKey key(VALUE); }
namespace value_types { VALUE wrap_type(const c10::TypePtr&); }
namespace schemas {
using namespace c10;
using Name = OperatorName;
using Schema = FunctionSchema;
using Alias = AliasInfo;
using Arg = Argument;
using Sym = Symbol;
// Re-resolve by name on every access. A library may unregister an operator.
struct Lookup { Name name; };
template<class T> VALUE klass;
VALUE dispatcher, box;
template<class T> T& get(VALUE obj) { return Owned<T>::get(obj); }
template<class T> VALUE wrap(const T& item) { return Owned<T>::create(klass<T>, item); }
VALUE flag(bool v) { return v ? Qtrue : Qfalse; }
std::string text(VALUE v) {
    auto s = string_arg(v);
    TORCH_CHECK(s.find('\0') == std::string::npos, "Embedded NUL");
    return s;
}
template<class Range> VALUE array(const Range& items) {
    auto make = [] { return rb_ary_new(); };
    VALUE result = protect(make);
    for (const auto& item : items) {
        VALUE obj = wrap(item);
        auto push = [&] { return rb_ary_push(result, obj); };
        protect(push);
    }
    return result;
}
std::vector<Arg> args(VALUE v) {
    if (!RB_TYPE_P(v, T_ARRAY)) throw Mismatch{};
    std::vector<Arg> out;
    for (long i = 0; i < RARRAY_LEN(v); ++i) out.push_back(get<Arg>(rb_ary_entry(v, i)));
    return out;
}
#define IS(name) (op == rb_intern(#name))
VALUE symbol_factory(int argc, VALUE* argv, VALUE) {
    ID op = rb_frame_this_func();
    int count = IS(from_domain_and_unqual_string) ? 2 : 1;
    rb_check_arity(argc, count, count);
    return checked([&] {
        auto s = text(argv[0]);
        if (IS(from_qual_string)) return wrap(Sym::fromQualString(s));
        if (IS(from_domain_and_unqual_string)) return wrap(Sym::fromDomainAndUnqualString(s, text(argv[1])));
#define FACTORY(name) if (IS(name)) return wrap(Sym::name(s))
        FACTORY(aten); FACTORY(prim); FACTORY(attr); FACTORY(scope); FACTORY(user);
        FACTORY(onnx); FACTORY(cuda); FACTORY(caffe2); FACTORY(dimname);
#undef FACTORY
        throw Mismatch{};
    });
}
VALUE symbol_read(VALUE self) {
    return checked([&]() -> VALUE {
        auto s = get<Sym>(self);
        ID op = rb_frame_this_func();
        if (IS(ns)) return wrap(s.ns());
        if (IS(to_i)) return UINT2NUM(static_cast<unsigned int>(s));
        if (IS(domain_string)) return ruby_string(s.domainString());
        if (IS(to_qual_string)) return ruby_string(s.toQualString());
        if (IS(to_unqual_string)) return ruby_string(s.toUnqualString());
        if (IS(to_display_string)) return ruby_string(s.toDisplayString());
#define PRED(name) if (IS(name)) return flag(s.name())
        PRED(is_aten); PRED(is_attr); PRED(is_cuda); PRED(is_prim); PRED(is_prims);
        PRED(is_nvprims); PRED(is_onnx); PRED(is_user); PRED(is_caffe2); PRED(is_dimname);
#undef PRED
        throw Mismatch{};
    });
}
VALUE alias_new(VALUE) { return checked([] { return wrap(Alias{}); }); }
VALUE wildcard(VALUE) { return checked([] { return wrap(Alias::wildcardSet()); }); }
VALUE alias_read(VALUE self) {
    return checked([&] {
        const auto& a = get<Alias>(self);
        ID op = rb_frame_this_func();
        if (IS(is_write)) return flag(a.isWrite());
        if (IS(is_wildcard_before)) return flag(a.isWildcardBefore());
        if (IS(is_wildcard_after)) return flag(a.isWildcardAfter());
        if (IS(before_sets)) return array(a.beforeSets());
        if (IS(after_sets)) return array(a.afterSets());
        if (IS(contained_types)) return array(a.containedTypes());
        TORCH_CHECK(a.beforeSets().size() == 1, "Expected one alias set");
        return wrap(a.beforeSet());
    });
}
VALUE alias_write(VALUE self, VALUE value) {
    rb_check_frozen(self);
    return checked([&] {
        auto& a = get<Alias>(self);
        ID op = rb_frame_this_func();
        if (IS(set_is_write)) a.setIsWrite(boolean(value));
        else if (IS(add_before_set)) a.addBeforeSet(get<Sym>(value));
        else if (IS(add_after_set)) a.addAfterSet(get<Sym>(value));
        else a.addContainedType(get<Alias>(value));
        return Qnil;
    });
}
VALUE arg_new(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 1, 7);
    return checked([&] {
        if (argc == 1) return wrap(get<Arg>(argv[0]));
        if (argc==7) {
            std::optional<int32_t> count;
            if(!NIL_P(argv[3])){auto n=integer(argv[3]);TORCH_CHECK(n>=0 && n<=INT32_MAX);count=n;}
            std::optional<IValue> initial;
            std::optional<Alias> alias;
            if(!NIL_P(argv[4])) initial=get<IValue>(argv[4]);
            if(!NIL_P(argv[6])) alias=get<Alias>(argv[6]);
            return wrap(Arg(text(argv[0]),get<TypePtr>(argv[1]),get<TypePtr>(argv[2]),count,initial,boolean(argv[5]),alias));
        }
        std::optional<int32_t> size;
        std::optional<IValue> initial;
        std::optional<Alias> alias;
        if (argc >= 3 && !NIL_P(argv[2])) {
            auto n = integer(argv[2]);
            TORCH_CHECK(n >= 0 && n <= INT32_MAX, "Invalid argument size");
            size = static_cast<int32_t>(n);
        }
        if (argc >= 4 && !NIL_P(argv[3])) initial = get<IValue>(argv[3]);
        if (argc == 6 && !NIL_P(argv[5])) alias = get<Alias>(argv[5]);
        return wrap(Arg(text(argv[0]), get<TypePtr>(argv[1]), size, initial,
                        argc >= 5 && boolean(argv[4]), alias));
    });
}
VALUE arg_read(VALUE self) {
    return checked([&]() -> VALUE {
        auto& a = get<Arg>(self);
        ID op = rb_frame_this_func();
        if (IS(name)) return ruby_string(a.name());
        if (IS(n)) return a.N() ? INT2NUM(*a.N()) : Qnil;
        if (IS(type)) return value_types::wrap_type(a.type());
        if (IS(real_type)) return value_types::wrap_type(a.real_type());
        if (IS(kwarg_only)) return flag(a.kwarg_only());
        if (IS(is_out)) return flag(a.is_out());
        if (IS(is_inferred_type)) return flag(a.is_inferred_type());
        if (IS(alias_info)) return a.alias_info() ? wrap(*a.alias_info()) : Qnil;
        return a.default_value() ? Owned<IValue>::create(box, *a.default_value()) : Qnil;
    });
}
VALUE arg_compare(VALUE self, VALUE other) {
    return checked([&] {
        auto& a = get<Arg>(self);
        ID op = rb_frame_this_func();
        if (IS(clone_with_type)) return wrap(a.cloneWithType(get<TypePtr>(other)));
        if (IS(format_type_mismatch_msg)) return ruby_string(a.formatTypeMismatchMsg(text(other)));
        if (IS(is_backward_compatible_with)) return flag(a.isBackwardCompatibleWith(get<Arg>(other), nullptr));
        return flag(a.isForwardCompatibleWith(get<Arg>(other), nullptr));
    });
}
VALUE name_new(VALUE, VALUE name, VALUE overload) {
    return checked([&] { return wrap(Name(text(name), text(overload))); });
}
template<class T> VALUE ns_read(VALUE self) {
    return checked([&]() -> VALUE {
        auto ns = get<T>(self).getNamespace();
        return ns ? ruby_string(std::string(*ns)) : Qnil;
    });
}
template<class T> VALUE ns_write(VALUE self, VALUE name) {
    rb_check_frozen(self);
    return checked([&] { return flag(get<T>(self).setNamespaceIfNotSet(text(name).c_str())); });
}
VALUE schema_new(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 4, 6);
    return checked([&] {
        bool vararg = argc > 4 && boolean(argv[4]), varret = argc > 5 && boolean(argv[5]);
        auto make = [&](auto name) {
            return wrap(Schema(name, text(argv[1]), args(argv[2]), args(argv[3]), vararg, varret));
        };
        if (rb_typeddata_is_kind_of(argv[0], &Owned<Sym>::type)) return make(get<Sym>(argv[0]));
        return make(text(argv[0]));
    });
}
VALUE schema_read(VALUE self) {
    return checked([&] {
        auto& s = get<Schema>(self);
        ID op = rb_frame_this_func();
        if (IS(name)) return ruby_string(s.name());
        if (IS(overload_name)) return ruby_string(s.overload_name());
        if (IS(operator_name)) return wrap(s.operator_name());
        if (IS(is_vararg)) return flag(s.is_vararg());
        if (IS(is_varret)) return flag(s.is_varret());
        if (IS(has_any_alias_info)) return flag(s.hasAnyAliasInfo());
        if (IS(is_default_alias_analysis_kind)) return flag(s.isDefaultAliasAnalysisKind());
        return array(IS(arguments) ? s.arguments() : s.returns());
    });
}
VALUE schema_query(int argc, VALUE* argv, VALUE self) {
    ID op = rb_frame_this_func();
    int count = IS(clone_with_name) || IS(is_subtype_of) ? 2 : 1;
    rb_check_arity(argc, IS(is_mutable) ? 0 : count, count);
    return checked([&]() -> VALUE {
        auto& s = get<Schema>(self);
        if (!argc) return flag(s.is_mutable());
        VALUE v = argv[0];
        if (IS(is_mutable) && rb_typeddata_is_kind_of(v,&Owned<SchemaArgument>::type)) return flag(s.is_mutable(get<SchemaArgument>(v)));
        if (IS(is_mutable)) return flag(s.is_mutable(text(v)));
        if (IS(argument_index_with_name)) {
            auto index = s.argumentIndexWithName(text(v));
            return index ? INT2NUM(*index) : Qnil;
        }
        if (IS(clone_with_name)) return wrap(s.cloneWithName(text(v), text(argv[1])));
        if (IS(clone_with_arguments)) return wrap(s.cloneWithArguments(args(v)));
        if (IS(clone_with_returns)) return wrap(s.cloneWithReturns(args(v)));
        if (IS(clone_with_real_types)) return wrap(s.cloneWithRealTypes(boolean(v)));
        auto& other = get<Schema>(v);
        if (IS(is_backward_compatible_with)) return flag(s.isBackwardCompatibleWith(other));
        if (IS(is_subtype_of)) return flag(s.isSubtypeOf(other, boolean(argv[1])));
        std::ostringstream reason;
        return flag(s.isForwardCompatibleWith(other, reason));
    });
}
Dispatcher& instance() { return Dispatcher::singleton(); }
VALUE singleton(VALUE) { return dispatcher; }
// LibTorch owns the singleton. Retire only the Ruby handle under the GVL.
VALUE retire(VALUE self) {
    if (self == dispatcher)
        dispatcher = rb_obj_freeze(rb_get_alloc_func(rb_cObject)(klass<Dispatcher>));
    return Qnil;
}
VALUE names(VALUE) { return checked([] { return array(instance().getAllOpNames()); }); }
VALUE lookup(VALUE, VALUE name) {
    return checked([&]() -> VALUE {
        auto& n = get<Name>(name);
        ID op = rb_frame_this_func();
        auto h = IS(find_op) ? instance().findOp(n) : instance().findSchema(n);
        return h ? wrap(Lookup{h->operator_name()}) : Qnil;
    });
}
VALUE lookup_strict(VALUE, VALUE name, VALUE overload) {
    return checked([&] {
        auto h = instance().findSchemaOrThrow(text(name).c_str(), text(overload).c_str());
        return wrap(Lookup{h.operator_name()});
    });
}
VALUE dispatch_query(VALUE, VALUE value) {
    return checked([&] {
        ID op = rb_frame_this_func();
        if (IS(get_registrations_for_dispatch_key) && NIL_P(value))
            return array(instance().getRegistrationsForDispatchKey(std::nullopt));
        auto k = implementation::key(value);
        if (IS(has_backend_fallback_for_dispatch_key)) return flag(instance().hasBackendFallbackForDispatchKey(k));
        if (IS(get_all_op_names_for_dispatch_key)) return array(instance().getAllOpNamesForDispatchKey(k));
        return array(instance().getRegistrationsForDispatchKey(k));
    });
}
OperatorHandle resolve(VALUE self) {
    auto h = instance().findOp(get<Lookup>(self).name);
    TORCH_CHECK(h, "Operator is no longer registered");
    return *h;
}
VALUE handle_read(VALUE self) {
    return checked([&] {
        ID op = rb_frame_this_func();
        if (IS(operator_name)) return wrap(get<Lookup>(self).name);
        auto h = resolve(self);
        if (IS(has_schema)) return flag(h.hasSchema());
        if (IS(dump_state)) return ruby_string(h.dumpState());
        if (IS(dump_computed_table)) return ruby_string(h.dumpComputedTable());
        TORCH_CHECK(h.hasSchema(), "Missing operator schema");
        if (IS(debug)) return ruby_string(h.debug());
        return wrap(h.schema());
    });
}
VALUE handle_query(VALUE self, VALUE arg) {
    return checked([&] {
        ID op = rb_frame_this_func();
        auto h = resolve(self);
        if (IS(has_kernel_for_any_dispatch_key)) return flag(h.hasKernelForAnyDispatchKey(get<DispatchKeySet>(arg)));
        auto k = implementation::key(arg);
        if (IS(has_kernel_for_dispatch_key)) return flag(h.hasKernelForDispatchKey(k));
        if (IS(has_computed_kernel_for_dispatch_key)) return flag(h.hasComputedKernelForDispatchKey(k));
        TORCH_CHECK(h.hasKernelForDispatchKey(k), "No kernel for dispatch key");
        return flag(h.isKernelFallthroughKernel(k));
    });
}
using SA=SchemaArgument;
using Extract=DispatchKeyExtractor;
VALUE position(VALUE,VALUE kind,VALUE index){
    return checked([&]{
        auto n=integer(index);
        auto k=text(kind);
        TORCH_CHECK(n>=0 && (k=="input" || k=="output"));
        return wrap(SA(k=="input"?SchemaArgType::input:SchemaArgType::output,n));
    });
}
VALUE pos_equal(VALUE self,VALUE v){
    return checked([&]{return flag(rb_typeddata_is_kind_of(v,&Owned<SA>::type) && get<SA>(self)==get<SA>(v));});
}
Stack9 stack(VALUE a){
    if(!RB_TYPE_P(a,T_ARRAY)) throw Mismatch{};
    Stack9 items;
    for(long i=0;i<RARRAY_LEN(a);++i) items.push_back(get<IValue>(rb_ary_entry(a,i)));
    return items;
}
VALUE replace(VALUE a,const Stack9& stack){
    VALUE out=rb_ary_new();
    for(auto& item:stack) rb_ary_push(out,Owned<IValue>::create(box,item));
    return rb_ary_replace(a,out);
}
VALUE normalize(VALUE self,VALUE a,VALUE pairs){
    Check_Type(a,T_ARRAY);
    rb_check_frozen(a);
    return checked([&]{
        if(!RB_TYPE_P(pairs,T_ARRAY)) throw Mismatch{};
        auto items=stack(a);
        std::unordered_map<std::string,IValue> kwargs;
        for(long i=0;i<RARRAY_LEN(pairs);++i){
            auto pair=rb_ary_entry(pairs,i);
            if(!RB_TYPE_P(pair,T_ARRAY)||RARRAY_LEN(pair)!=2) throw Mismatch{};
            kwargs.emplace(text(rb_ary_entry(pair,0)),get<IValue>(rb_ary_entry(pair,1)));
        }
        get<Schema>(self).checkAndNormalizeInputs(items,kwargs);
        return replace(a,items);
    });
}
VALUE boxed(int n,VALUE* a,VALUE self){
    ID op=rb_frame_this_func();
    bool direct=IS(call_boxed)||IS(call_boxed_ref);
    rb_check_arity(n,direct?1:2,direct?1:2);
    VALUE out=a[n-1];
    Check_Type(out,T_ARRAY);
    rb_check_frozen(out);
    return checked([&]{
        auto h=resolve(self);
        auto items=stack(out);
        h.schema().checkAndNormalizeInputs(items);
        if(IS(call_boxed)) h.callBoxed(&items);
        else if(IS(call_boxed_ref)) h.callBoxed(items);
        else {
            auto cpu=DispatchKeySet(DispatchKey::CPU);
            TORCH_CHECK(h.hasKernelForDispatchKey(DispatchKey::CPU) && !h.isKernelFallthroughKernel(DispatchKey::CPU));
            for(auto& v:items) TORCH_CHECK(v.isTensor() && v.toTensor().defined() && v.toTensor().device().is_cpu()
                && v.toTensor().layout()==kStrided && !v.toTensor().requires_grad() && !v.toTensor().is_quantized(),
                "Expected dense CPU tensor arguments without gradients");
            if(IS(redispatch_boxed)){
                TORCH_CHECK(get<DispatchKeySet>(a[0])==cpu);
                h.redispatchBoxed(cpu,&items);
            } else {
                TORCH_CHECK(implementation::key(a[0])==DispatchKey::CPU);
                h.callBoxedForDispatchKey(DispatchKey::CPU,items);
            }
        }
        return replace(out,items);
    });
}
VALUE tags(VALUE self){
    return checked([&]() -> VALUE {
        ID op=rb_frame_this_func();
        auto h=resolve(self);
        if(IS(check_invariants)){h.checkInvariants();return Qnil;}
        VALUE a=rb_ary_new();
        for(auto tag:h.getTags()) rb_ary_push(a,INT2NUM(static_cast<int>(tag)));
        return a;
    });
}
VALUE lookup_compare(VALUE self,VALUE v){
    return checked([&]{
        ID op=rb_frame_this_func();
        auto h=resolve(self);
        if(IS(has_tag)){
            auto n=integer(v);
            for(auto t:h.getTags()) if(n==static_cast<int>(t)) return flag(h.hasTag(t));
            return flag(false);
        }
        if(!rb_typeddata_is_kind_of(v,&Owned<Lookup>::type)) return flag(IS(!=));
        return flag(IS(==)?h==resolve(v):h!=resolve(v));
    });
}
VALUE inspect_dispatch(VALUE){
    return checked([]() -> VALUE {
        ID op=rb_frame_this_func();
        if(IS(check_invariants)){instance().checkInvariants();return Qnil;}
        VALUE out=rb_ary_new();
        for(auto& h:instance().findDanglingImpls()) rb_ary_push(out,wrap(Lookup{h.operator_name()}));
        return out;
    });
}
VALUE stub(VALUE,VALUE v){
    return checked([&]() -> VALUE {
        auto p=instance().getPyStub(get<Name>(v));
        return p ? rb_ary_new_from_args(2,ruby_string(p->first),p->second?ruby_string(p->second):Qnil):Qnil;
    });
}
template<class A> VALUE assign(int n,VALUE* a,VALUE self){
    rb_check_arity(n,1,2);
    return checked([&]{
        auto& src=get<A>(a[0]);
        if(self!=a[0]){
            if(n==2 && boolean(a[1])){
                get<A>(self)=std::move(src);
                Owned<A>::close(a[0]);
            } else get<A>(self)=src;
        }
        return self;
    });
}
template<class A> VALUE duplicate(int n,VALUE* a,VALUE){
    rb_check_arity(n,1,2);
    return checked([&]{
        auto& src=get<A>(a[0]);
        if(n==1 || !boolean(a[1])) return wrap(src);
        auto result=Owned<A>::create(klass<A>,std::move(src));
        Owned<A>::close(a[0]);
        return result;
    });
}
std::optional<AliasTypeSet> alias_types(VALUE a){
    if(NIL_P(a)) return {};
    if(!RB_TYPE_P(a,T_ARRAY)) throw Mismatch{};
    AliasTypeSet types;
    for(long i=0;i<RARRAY_LEN(a);++i) types.push_back(get<TypePtr>(rb_ary_entry(a,i)));
    return types;
}
VALUE alias_read_set(VALUE self,VALUE v){
    return checked([&]() -> VALUE {
        auto& s=get<Schema>(self);
        ID op=rb_frame_this_func();
        if(IS(is_aliasing)) return flag(s.is_aliasing(get<SA>(v)));
        if(IS(get_correct_list)) return array(s.getCorrectList(get<SA>(v).type));
        if(IS(set_alias_analysis)){
            auto n=integer(v);
            TORCH_CHECK(n>=0 && n<=3);
            s.setAliasAnalysis(AliasAnalysisKind(n));
            return Qnil;
        }
        if(IS(find_error_in_kwargs)){
            if(!RB_TYPE_P(v,T_ARRAY)) throw Mismatch{};
            std::vector<std::string> keys;
            for(long i=0;i<RARRAY_LEN(v);++i) keys.push_back(text(rb_ary_entry(v,i)));
            return ruby_string(s.findErrorInKwargs(keys));
        }
        auto types=IS(map_type_to_alias_type_set)?s.mapTypeToAliasTypeSet(get<TypePtr>(v)):s.getAliasTypeSetContainedTypes(alias_types(v));
        if(!types) return Qnil;
        VALUE result=rb_ary_new();
        for(auto& t:*types) rb_ary_push(result,value_types::wrap_type(t));
        return result;
    });
}
VALUE schema_pair(VALUE self,VALUE a,VALUE b){
    return checked([&]{
        auto& s=get<Schema>(self);
        ID op=rb_frame_this_func();
        if(IS(may_alias)) return flag(s.may_alias(get<SA>(a),get<SA>(b)));
        return flag(s.canAliasTypeSetsAlias(alias_types(a),alias_types(b)));
    });
}
VALUE contain(VALUE self,VALUE a,VALUE b,VALUE both){
    return checked([&]{return flag(get<Schema>(self).may_contain_alias(get<SA>(a),get<SA>(b),boolean(both)));});
}
VALUE mismatch(VALUE self,VALUE a,VALUE b,VALUE i,VALUE x){
    return checked([&]{
        std::optional<size_t> index;
        std::optional<std::string> value;
        if(!NIL_P(i)){auto n=integer(i);TORCH_CHECK(n>=0);index=n;}
        if(!NIL_P(x)) value=text(x);
        return ruby_string(get<Schema>(self).formatTypeMismatchMsg(get<Arg>(a),text(b),index,value));
    });
}
VALUE details(VALUE self){
    return checked([&]() -> VALUE {
        ID op=rb_frame_this_func();
        Schema s=get<Schema>(self);
        if(IS(dump)){s.dump();return Qnil;}
        if(IS(alias_analysis)) return INT2NUM(static_cast<int>(s.aliasAnalysis()));
        return wrap(s.cloneWithRemappedTypes([](TypePtr t){
            VALUE x=value_types::wrap_type(t);
            auto yield=[&]{return rb_yield(x);};
            return get<TypePtr>(protect(yield));
        }));
    });
}
VALUE extractor_new(VALUE,VALUE schema){return checked([&]{VALUE obj=wrap(Extract::make(get<Schema>(schema)));rb_iv_set(obj,"@schema",schema);return obj;});}
VALUE blank(VALUE){return checked([]{return wrap(Extract::makeUninitialized());});}
VALUE extractor_read(VALUE self){
    return checked([&]() -> VALUE {
        ID op=rb_frame_this_func();
        auto& e=get<Extract>(self);
        if(IS(dump_state)) return ruby_string(e.dumpState());
        e.deregisterSchema();
        rb_iv_set(self,"@schema",Qnil);
        return Qnil;
    });
}
VALUE extractor_write(VALUE self,VALUE v){
    return checked([&]() -> VALUE {
        ID op=rb_frame_this_func();
        auto& e=get<Extract>(self);
        if(IS(register_schema)){e.registerSchema(get<Schema>(v));rb_iv_set(self,"@schema",v);return Qnil;}
        if(IS(check_invariants)){e.checkInvariants(get<Schema>(v));return Qnil;}
        auto k=rb_const_get(rb_path2class("RbTorchAI::C10"),rb_intern("DispatchKeySet"));
        if(IS(get_dispatch_key_set_unboxed)) return Owned<DispatchKeySet>::create(k,e.getDispatchKeySetUnboxed(require_tensor(v)));
        auto items=stack(v);
        auto& schema=get<Schema>(rb_iv_get(self,"@schema"));
        schema.checkAndNormalizeInputs(items);
        TORCH_CHECK(items.size()==schema.arguments().size());
        return Owned<DispatchKeySet>::create(k,e.getDispatchKeySetBoxed(&items));
    });
}
VALUE fallthrough(VALUE self,VALUE k,VALUE value){
    return checked([&]{get<Extract>(self).setOperatorHasFallthroughForKey(implementation::key(k),boolean(value));return Qnil;});
}

struct Registration {
    std::string module, context;
    std::optional<RegistrationHandleRAII> token;
    explicit Registration(RegistrationHandleRAII value) : token(std::move(value)) {}
    Registration(const Name& name, std::string m, std::string c)
        : module(std::move(m)), context(std::move(c)) {
        token.emplace(instance().registerPythonModule(name,module.c_str(),context.c_str()));
    }
};
VALUE register_item(int argc, VALUE* args, VALUE) {
    ID op = rb_frame_this_func();
    int n = IS(register_python_module) ? 3 : IS(register_name) || IS(throw_if_has_python_module) ? 1 : 2;
    rb_check_arity(argc,n,n);
    return checked([&]() -> VALUE {
        using Token = Owned<Registration>;
        auto k = klass<Registration>;
        auto& d = instance();
        if (IS(register_library)) return Token::create(k,d.registerLibrary(text(args[0]),text(args[1])));
        if (IS(register_def)) return Token::create(k,d.registerDef(get<Schema>(args[0]),text(args[1])));
        auto name = get<Name>(args[0]);
        if (IS(register_name)) return Token::create(k,d.registerName(name));
        if (IS(register_python_module)) return Token::create(k,name,text(args[1]),text(args[2]));
        d.throwIfHasPythonModule(name);
        return Qnil;
    });
}
VALUE trace(VALUE) {
    return checked([]() -> VALUE {
        ID op = rb_frame_this_func();
        if (IS(show_dispatch_trace)) return flag(show_dispatch_trace());
        if (IS(dispatch_trace_nesting_value)) return LL2NUM(dispatch_trace_nesting_value());
        if (IS(dispatch_trace_nesting_incr)) dispatch_trace_nesting_incr();
        else {
            TORCH_CHECK(dispatch_trace_nesting_value() > 0, "Unbalanced dispatch trace");
            dispatch_trace_nesting_decr();
        }
        return Qnil;
    });
}
VALUE symbol_new(int n,VALUE* a,VALUE) {
    rb_check_arity(n,0,1);
    return checked([&] {
        if (!n) return wrap(Sym{});
        auto value = static_cast<c10::unique_t>(get<Sym>(a[0]));
        Sym s(static_cast<c10::unique_t>(value));
        s.toQualString();
        return wrap(s);
    });
}
struct Events {
    std::mutex mutex;
    std::vector<std::pair<bool,Name>> items;
    void append(bool registered,const OperatorHandle& h) {
        std::lock_guard<std::mutex> guard(mutex);
        items.emplace_back(registered,h.operator_name());
    }
};
struct Listener final : OpRegistrationListener {
    std::shared_ptr<Events> events;
    explicit Listener(std::shared_ptr<Events> e) : events(std::move(e)) {}
    void onOperatorRegistered(const OperatorHandle& h) override { events->append(true,h); }
    void onOperatorDeregistered(const OperatorHandle& h) override { events->append(false,h); }
};
struct Subscription {
    std::shared_ptr<Events> events = std::make_shared<Events>();
    RegistrationHandleRAII token = instance().addRegistrationListener(std::make_unique<Listener>(events));
};
VALUE subscribe(VALUE) {
    return checked([] { return Owned<Subscription>::create(klass<Subscription>); });
}
VALUE drain(VALUE self) {
    return checked([&] {
        auto events = get<Subscription>(self).events;
        std::vector<std::pair<bool,Name>> items;
        {
            std::lock_guard<std::mutex> guard(events->mutex);
            items.swap(events->items);
        }
        VALUE out = rb_ary_new_capa(items.size());
        for (auto& item : items)
            rb_ary_push(out,rb_ary_new_from_args(2,flag(item.first),wrap(Lookup{item.second})));
        return out;
    });
}
VALUE prefix(VALUE) {
    return checked([] {
        auto domain = Sym::aten("add").domainString();
        TORCH_CHECK(domain.size() >= 4 && domain.substr(domain.size()-4) == "aten");
        return ruby_string(domain.substr(0,domain.size()-4));
    });
}
VALUE kernel_new(VALUE klass) {
    return checked([&] { return Owned<OperatorKernel>::create(klass); });
}
VALUE special_kernel(VALUE,VALUE handle,VALUE keys,VALUE values) {
    return checked([&] {
        auto h = resolve(handle);
        auto k = get<DispatchKeySet>(keys);
        auto args = stack(values);
        ID op = rb_frame_this_func();
        auto fn = IS(fallthrough_kernel) ? fallthrough_kernel :
            IS(ambiguous_autogradother_kernel) ? ambiguous_autogradother_kernel : named_not_supported_kernel;
        fn(nullptr,h,k,&args);
        return replace(values,args);
    });
}
void forward_cpu(const OperatorHandle& op, Stack9* args) {
    Dispatcher::singleton().callBoxedForDispatchKey(op,DispatchKey::CPU,args);
}
VALUE slow(VALUE,VALUE handle,VALUE input) {
    return checked([&] {
        auto h = resolve(handle);
        auto t = require_tensor(input);
        TORCH_CHECK(t.is_cpu() && t.layout()==kStrided && !t.requires_grad() && !t.is_quantized());
        TORCH_CHECK(h.hasKernelForDispatchKey(DispatchKey::CPU));
        TORCH_CHECK(h.schema().arguments().size()==1 && h.schema().returns().size()==1 &&
            h.schema().arguments()[0].type()->kind()==TypeKind::TensorType &&
            h.schema().returns()[0].type()->kind()==TypeKind::TensorType);
        auto typed = h.typed<at::Tensor(const at::Tensor&)>();
        auto callbacks = at::getStepCallbacks(at::RecordScope::FUNCTION);
        auto kernel = KernelFunction::makeFromBoxedFunction<&forward_cpu>();
        return wrap_tensor(Dispatcher::callWithDispatchKeySlowPath<at::Tensor,const at::Tensor&>(
            typed,callbacks,DispatchKeySet(DispatchKey::CPU),kernel,t));
    });
}
#undef IS
template<class T> void define(VALUE core, const char* name) {
    klass<T> = rb_define_class_under(core, name, rb_cObject);
    rb_global_variable(&klass<T>);
    rb_undef_alloc_func(klass<T>);
}
void register_all(VALUE core) {
    box = rb_const_get(core, rb_intern("IValue"));
    rb_global_variable(&box);
    define<Sym>(core, "Symbol");
    define<Alias>(core, "AliasInfo");
    define<Arg>(core, "Argument");
    define<Schema>(core, "FunctionSchema");
    define<Name>(core, "OperatorName");
    define<Lookup>(core, "OperatorHandle");
    klass<Dispatcher> = rb_define_class_under(core, "Dispatcher", rb_cObject);
    rb_global_variable(&klass<Dispatcher>);
    dispatcher = rb_obj_freeze(rb_obj_alloc(klass<Dispatcher>));
    rb_global_variable(&dispatcher);
    rb_undef_alloc_func(klass<Dispatcher>);
#define GROUP(T, fn, arity, ...) for (auto name : {__VA_ARGS__}) rb_define_method(klass<T>, name, RUBY_METHOD_FUNC(fn), arity)
#define STATIC(T, fn, arity, ...) for (auto name : {__VA_ARGS__}) rb_define_singleton_method(klass<T>, name, RUBY_METHOD_FUNC(fn), arity)
    define<Subscription>(core,"RegistrationSubscription");
    define<OperatorKernel>(core,"OperatorKernel");
    STATIC(OperatorKernel,kernel_new,0,"new");
    GROUP(OperatorKernel,Owned<OperatorKernel>::close,0,"close");
    GROUP(Dispatcher,retire,0,"close");
    GROUP(Dispatcher,subscribe,0,"subscribe_native");
    GROUP(Dispatcher,slow,2,"call_with_dispatch_key_slow_path");
    GROUP(Subscription,drain,0,"drain");
    GROUP(Subscription,Owned<Subscription>::close,0,"close");
    rb_define_singleton_method(core,"domain_prefix",RUBY_METHOD_FUNC(prefix),0);
    for (auto name : {"fallthrough_kernel","ambiguous_autogradother_kernel","named_not_supported_kernel"})
        rb_define_singleton_method(core,name,RUBY_METHOD_FUNC(special_kernel),3);
    STATIC(Sym, symbol_factory, -1, "from_qual_string", "from_domain_and_unqual_string", "aten", "prim", "attr",
           "scope", "user", "onnx", "cuda", "caffe2", "dimname");
    GROUP(Sym, symbol_read, 0, "ns", "to_i", "domain_string", "to_qual_string", "to_unqual_string",
          "to_display_string", "is_aten", "is_attr", "is_cuda", "is_prim", "is_prims", "is_nvprims",
          "is_onnx", "is_user", "is_caffe2", "is_dimname");
    STATIC(Alias, alias_new, 0, "new");
    STATIC(Alias, wildcard, 0, "wildcard_set");
    GROUP(Alias, alias_read, 0, "is_write", "is_wildcard_before", "is_wildcard_after", "before_sets",
          "after_sets", "contained_types", "before_set");
    GROUP(Alias, alias_write, 1, "set_is_write", "add_before_set", "add_after_set", "add_contained_type");
    STATIC(Arg, arg_new, -1, "new");
    GROUP(Arg, arg_read, 0, "name", "n", "type", "real_type", "kwarg_only", "is_out", "is_inferred_type",
          "alias_info", "default_value");
    GROUP(Arg, arg_compare, 1, "clone_with_type", "format_type_mismatch_msg", "is_backward_compatible_with",
          "is_forward_compatible_with");
    STATIC(Name, name_new, 2, "new");
    GROUP(Name, ns_read<Name>, 0, "get_namespace");
    GROUP(Name, ns_write<Name>, 1, "set_namespace_if_not_set");
    STATIC(Schema, schema_new, -1, "new");
    GROUP(Schema, ns_read<Schema>, 0, "get_namespace");
    GROUP(Schema, ns_write<Schema>, 1, "set_namespace_if_not_set");
    GROUP(Schema, schema_read, 0, "name", "overload_name", "operator_name", "is_vararg", "is_varret",
          "has_any_alias_info", "is_default_alias_analysis_kind", "arguments", "returns");
    GROUP(Schema, schema_query, -1, "is_mutable", "argument_index_with_name", "clone_with_name", "clone_with_arguments",
          "clone_with_returns", "clone_with_real_types", "is_backward_compatible_with", "is_forward_compatible_with",
          "is_subtype_of");
    STATIC(Dispatcher, singleton, 0, "singleton");
    GROUP(Dispatcher, names, 0, "get_all_op_names");
    GROUP(Dispatcher, lookup, 1, "find_op", "find_schema");
    GROUP(Dispatcher, lookup_strict, 2, "find_schema_or_throw");
    GROUP(Dispatcher, dispatch_query, 1, "get_registrations_for_dispatch_key", "has_backend_fallback_for_dispatch_key",
          "get_all_op_names_for_dispatch_key");
    GROUP(Lookup, handle_read, 0, "operator_name", "has_schema", "dump_state", "dump_computed_table", "debug", "schema");
    GROUP(Lookup, handle_query, 1, "has_kernel_for_any_dispatch_key", "has_kernel_for_dispatch_key",
          "has_computed_kernel_for_dispatch_key", "is_kernel_fallthrough_kernel");
    define<SA>(core,"SchemaArgument");
    STATIC(SA,position,2,"new");
    GROUP(SA,pos_equal,1,"==");
    GROUP(Schema,normalize,2,"check_and_normalize_inputs");
    GROUP(Schema,alias_read_set,1,"is_aliasing","get_correct_list","set_alias_analysis","find_error_in_kwargs",
        "map_type_to_alias_type_set","get_alias_type_set_contained_types");
    GROUP(Schema,schema_pair,2,"may_alias","can_alias_type_sets_alias");
    GROUP(Schema,contain,3,"may_contain_alias");
    GROUP(Schema,mismatch,4,"format_type_mismatch_msg");
    GROUP(Schema,details,0,"alias_analysis","dump","clone_with_remapped_types");
    GROUP(Arg,assign<Arg>,-1,"assign");
    STATIC(Arg,duplicate<Arg>,-1,"copy_from");
    GROUP(Arg,Owned<Arg>::close,0,"close");
    GROUP(Lookup,assign<Lookup>,-1,"assign");
    STATIC(Lookup,duplicate<Lookup>,-1,"new");
    GROUP(Lookup,Owned<Lookup>::close,0,"close");
    GROUP(Lookup,boxed,-1,"call_boxed","call_boxed_ref","call_boxed_for_dispatch_key","redispatch_boxed");
    GROUP(Lookup,tags,0,"get_tags","check_invariants");
    GROUP(Lookup,lookup_compare,1,"==","!=","has_tag");
    GROUP(Dispatcher,inspect_dispatch,0,"check_invariants","find_dangling_impls");
    GROUP(Dispatcher,stub,1,"get_py_stub");
    define<Extract>(core,"DispatchKeyExtractor");
    STATIC(Extract,extractor_new,1,"make");
    STATIC(Extract,blank,0,"make_uninitialized");
    GROUP(Extract,extractor_read,0,"dump_state","deregister_schema");
    GROUP(Extract,extractor_write,1,"register_schema","check_invariants","get_dispatch_key_set_boxed","get_dispatch_key_set_unboxed");
    GROUP(Extract,fallthrough,2,"set_operator_has_fallthrough_for_key");

    define<Registration>(core,"DispatcherRegistration");
    GROUP(Registration,Owned<Registration>::close,0,"close");
    GROUP(Dispatcher,register_item,-1,"register_def","register_library","register_name","register_python_module","throw_if_has_python_module");
    STATIC(Sym,symbol_new,-1,"new");
    for (auto name : {"show_dispatch_trace","dispatch_trace_nesting_incr","dispatch_trace_nesting_decr","dispatch_trace_nesting_value"})
        rb_define_singleton_method(core,name,RUBY_METHOD_FUNC(trace),0);
#undef GROUP
#undef STATIC
}
}
}
