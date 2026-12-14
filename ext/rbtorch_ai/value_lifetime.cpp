#include "api.hpp"

namespace rbtorch {
extern VALUE storage_class;
namespace value_types { VALUE wrap_type(const c10::TypePtr&); }

namespace containers { void reject_cycle(const c10::IValue&, const c10::IValue&, unsigned); }
namespace lifetime {
using Box = c10::IValue;
using Value = Owned<Box>;
using Type = Owned<c10::TypePtr>;
using FuturePtr = c10::intrusive_ptr<c10::ivalue::Future>;
using Future = Owned<FuturePtr>;
using Weak = Owned<c10::weak_intrusive_ptr<c10::StorageImpl>>;
using Store = Owned<c10::Storage>;
VALUE box_class, future_class, weak_class;
VALUE flag(bool v) { return v ? Qtrue : Qfalse; }

VALUE storage_new(VALUE klass, VALUE device) {
    return checked([&] { return Store::create(klass, c10::Storage::create_legacy(as_device(device))); });
}

VALUE storage_weak(VALUE self) {
    return checked([&] { return Weak::create(weak_class, Store::get(self).getWeakStorageImpl()); });
}

VALUE storage_bool(VALUE self) {
    return checked([&] { return flag(static_cast<bool>(Store::get(self))); });
}

VALUE weak_read(VALUE self) {
    return checked([&]() -> VALUE {
        const auto& w = Weak::get(self);
        auto op = rb_frame_this_func();
        if (op == rb_intern("expired")) return flag(w.expired());
        if (op == rb_intern("use_count")) return UINT2NUM(w.use_count());
        if (op == rb_intern("weak_use_count")) return UINT2NUM(w.weak_use_count());
        auto ptr = w.lock();
        return ptr ? Store::create(storage_class, std::move(ptr)) : Qnil;
    });
}

VALUE weak_reset(VALUE self) {
    rb_check_frozen(self);
    return checked([&] { Weak::get(self).reset(); return Qnil; });
}

VALUE weak_swap(VALUE self, VALUE other) {
    rb_check_frozen(self);
    rb_check_frozen(other);
    return checked([&] { Weak::get(self).swap(Weak::get(other)); return Qnil; });
}

VALUE box_compare(VALUE self, VALUE other) {
    return checked([&]() -> VALUE {
        auto& a = Value::get(self);
        auto& b = Value::get(other);
        auto op = rb_frame_this_func();
        if (op == rb_intern("equals")) return Value::create(box_class, a.equals(b));
        if (op == rb_intern("overlaps")) return flag(a.overlaps(b));
        return flag(a.is(b));
    });
}

VALUE box_swap(VALUE self, VALUE other) {
    rb_check_frozen(self);
    rb_check_frozen(other);
    return checked([&] {
        if (self != other) Value::get(self).swap(Value::get(other));
        return Qnil;
    });
}

VALUE deep_copy(int argc, VALUE* argv, VALUE self) {
    rb_check_arity(argc, 0, 2);
    return checked([&] {
        std::optional<at::Device> device;
        if (argc && !NIL_P(argv[0])) device = as_device(argv[0]);
        if (argc == 2) {
            auto& memo = Owned<Box::HashIdentityIValueMap>::get(argv[1]);
            return Value::create(box_class, Value::get(self).deepcopy(memo,device));
        }
        return Value::create(box_class, Value::get(self).deepcopy(device));
    });
}

VALUE box_read(VALUE self) {
    return checked([&]() -> VALUE {
        const auto& value = Value::get(self);
        auto op = rb_frame_this_func();
        if (op == rb_intern("use_count")) return SIZET2NUM(value.use_count());
        if (op == rb_intern("is_intrusive_ptr")) return flag(value.isIntrusivePtr());
        if (op == rb_intern("is_intrusive_ptr_legacy_behavior")) return flag(value.isIntrusivePtrLegacyBehavior());
        if (op == rb_intern("hash")) return LL2NUM(value.hash().toInt());
        if (op == rb_intern("to_i_value")) return self;
        if (!value.isFuture()) throw Mismatch{};
        return Future::create(future_class, value.toFuture());
    });
}

VALUE box_hash(int argc, VALUE* argv, VALUE) {
    if (!argc) return rb_call_super(0, nullptr);
    rb_check_arity(argc, 1, 1);
    VALUE obj = argv[0];
    return checked([&] { return SIZET2NUM(Box::hash(Value::get(obj))); });
}

using Pending = Owned<c10::intrusive_ptr<c10::ivalue::Await>>;
using WeakBox = Owned<c10::WeakIValue>;
VALUE pending_class, weak_box_class;

VALUE weak_box_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 0, 1);
    return checked([&] {
        if (!argc) return WeakBox::create(klass, Box{});
        if (rb_typeddata_is_kind_of(argv[0], &WeakBox::type)) return WeakBox::create(klass, WeakBox::get(argv[0]));
        return WeakBox::create(klass, Value::get(argv[0]));
    });
}
VALUE weak_box_read(VALUE self) {
    return checked([&]() -> VALUE {
        const auto& w = WeakBox::get(self);
        auto op = rb_frame_this_func();
        if (op == rb_intern("use_count")) return SIZET2NUM(w.use_count());
        if (op == rb_intern("weak_use_count")) return SIZET2NUM(w.weak_use_count());
        if (op == rb_intern("hash")) return SIZET2NUM(w.hash());
        return Value::create(box_class, w.lock());
    });
}
VALUE weak_box_change(VALUE self, VALUE other) {
    auto op = rb_frame_this_func();
    if (op != rb_intern("is_same_identity")) rb_check_frozen(self);
    if (op == rb_intern("swap")) rb_check_frozen(other);
    return checked([&]() -> VALUE {
        auto& a = WeakBox::get(self);
        auto& b = WeakBox::get(other);
        if (op == rb_intern("is_same_identity")) return flag(a.isSameIdentity(b));
        if (op == rb_intern("swap")) { a.swap(b); return Qnil; }
        a = b;
        return self;
    });
}
VALUE pending_new(VALUE klass, VALUE type) {
    return checked([&] { return Pending::create(klass, c10::make_intrusive<c10::ivalue::Await>(Type::get(type))); });
}
VALUE pending_read(VALUE self) {
    return checked([&]() -> VALUE {
        auto& a = Pending::get(self);
        auto op = rb_frame_this_func();
        if (op == rb_intern("completed")) return flag(a->completed());
        if (op == rb_intern("type")) return value_types::wrap_type(a->type());
        if (op == rb_intern("element_type")) return value_types::wrap_type(a->elementType());
        if (op == rb_intern("args")) {
            VALUE result = rb_ary_new();
            for (const auto& item : a->args()) rb_ary_push(result, Value::create(box_class, item));
            return result;
        }
        return Value::create(box_class, op == rb_intern("wait") ? a->wait() : a->value());
    });
}
VALUE pending_write(VALUE self, VALUE arg) {
    rb_check_frozen(self);
    return checked([&] {
        auto& a = Pending::get(self);
        if (rb_frame_this_func() == rb_intern("set_args")) {
            if (!RB_TYPE_P(arg, T_ARRAY)) throw Mismatch{};
            std::vector<Box> args;
            for (long i = 0; i < RARRAY_LEN(arg); ++i) {
                auto& item = Value::get(rb_ary_entry(arg, i));
                containers::reject_cycle(Box(a), item, 0);
                args.push_back(item);
            }
            a->setArgs(std::move(args));
        } else {
            auto& item = Value::get(arg);
            if (!item.type()->isSubtypeOf(*a->elementType())) throw Mismatch{};
            containers::reject_cycle(Box(a), item, 0);
            a->markCompleted(item);
        }
        return Qnil;
    });
}
VALUE to_pending(VALUE self) {
    return checked([&] {
        auto& box = Value::get(self);
        if (!box.isAwait()) throw Mismatch{};
        return Pending::create(pending_class, box.toAwait());
    });
}
bool future_box(VALUE obj, Box& out) {
    if (rb_typeddata_is_kind_of(obj, &Pending::type)) { out = Pending::get(obj); return true; }
    if (!rb_typeddata_is_kind_of(obj, &Future::type)) return false;
    out = Future::get(obj);
    return true;
}

VALUE wrap_future(const Box& box) {
    if (box.isAwait()) return Pending::create(pending_class, box.toAwait());
    return Future::create(future_class, box.toFuture());
}

VALUE future_new(VALUE klass, VALUE type) {
    return checked([&] { return Future::create(klass, c10::make_intrusive<c10::ivalue::Future>(Type::get(type))); });
}

VALUE future_instance(VALUE self, VALUE type) {
    return checked([&] { return Future::create(future_class, Future::get(self)->createInstance(Type::get(type))); });
}

VALUE future_read(VALUE self) {
    return checked([&]() -> VALUE {
        auto f = Future::get(self);
        auto op = rb_frame_this_func();
        if (op == rb_intern("completed")) return flag(f->completed());
        if (op == rb_intern("has_error")) return flag(f->hasError());
        if (op == rb_intern("has_value")) return flag(f->hasValue());
        if (op == rb_intern("element_type")) return value_types::wrap_type(f->elementType());
        if (op == rb_intern("try_retrieve_error_message")) return ruby_string(f->tryRetrieveErrorMessage());
        if (op == rb_intern("devices")) {
            VALUE result = rb_ary_new();
            for (const auto& device : f->devices()) rb_ary_push(result, wrap_device(device));
            return result;
        }
        TORCH_CHECK(f->completed(), "Future is incomplete");
        if (op == rb_intern("const_value")) {
            TORCH_CHECK(f->hasValue(), "Future has no value");
            return Value::create(box_class, f->constValue());
        }
        return Value::create(box_class, f->value());
    });
}

VALUE future_complete(int argc, VALUE* argv, VALUE self) {
    rb_check_arity(argc, 0, 1);
    return checked([&] {
        auto f = Future::get(self);
        TORCH_CHECK(!f->completed(), "Future already completed");
        Box value = argc ? Value::get(argv[0]) : Box{};
        if (!value.type()->isSubtypeOf(*f->elementType())) throw Mismatch{};
        containers::reject_cycle(Box(f), value, 0);
        f->markCompleted(std::move(value));
        return Qnil;
    });
}

VALUE future_error(VALUE self, VALUE message) {
    return checked([&] {
        auto error = std::make_exception_ptr(std::runtime_error(string_arg(message)));
        auto& f = Future::get(self);
        if (rb_frame_this_func() == rb_intern("set_error_if_needed")) f->setErrorIfNeeded(error);
        else f->setError(error);
        return Qnil;
    });
}

VALUE future_wait(VALUE self) {
    return checked([&] {
        auto f = Future::get(self);
        // Keep the Ruby VM interruptible while another Ruby thread may be the producer.
        while (!f->completed()) {
            auto pause = []() -> VALUE { rb_thread_wait_for(timeval{0, 1000}); return Qnil; };
            protect(pause);
        }
        if (rb_frame_this_func() == rb_intern("wait")) f->wait();
        else f->waitAndThrow();
        return Qnil;
    });
}

using Memo = Owned<Box::HashIdentityIValueMap>;
using Compare = Owned<c10::IValueComparator>;
VALUE compare_class;
#define IS(k) (id == rb_intern(#k))
VALUE more_box(VALUE self) {
    return checked([&]() -> VALUE {
        ID id = rb_frame_this_func();
        auto& v = Value::get(self);
        if (IS(take_future)) {
            if (!v.isFuture()) throw Mismatch{};
            return Future::create(future_class, std::move(v).toFuture());
        }
        if (IS(take_await)) {
            if (!v.isAwait()) throw Mismatch{};
            return Pending::create(pending_class, std::move(v).toAwait());
        }
        if (IS(dump)) { v.dump(); return Qnil; }
        if (IS(internal_to_pointer)) return ULL2NUM(reinterpret_cast<uintptr_t>(v.internalToPointer()));
        if (IS(to_dimname)) return ruby_string(v.toDimname().symbol().toUnqualString());
        if (IS(hash_identity)) return SIZET2NUM(Box::HashIdentityIValue{}(v));
        if (IS(hash_alias)) return SIZET2NUM(Box::HashAliasedIValue{}(v));
        if (IS(tuple_hash)) return SIZET2NUM(c10::ivalue::Tuple::hash(v.toTupleRef()));
        if (IS(visit)) {
            auto copy = v;
            copy.visit([](const Box& item) {
                VALUE arg = Value::create(box_class,item);
                auto call = [&] { return rb_yield(arg); };
                return RTEST(protect(call));
            });
            return Qnil;
        }
        auto t = v.toTensor();
        TORCH_CHECK(t.defined());
        if (IS(hash_tensor)) return SIZET2NUM(Box::HashAliasedIValue{}.hashTensor(t));
        using Impl = Owned<c10::intrusive_ptr<c10::TensorImpl,c10::UndefinedTensorImpl>>;
        return Impl::create(rb_path2class("RbTorchAI::C10::TensorImpl"),t.getIntrusivePtr());
    });
}
VALUE compare_box(VALUE self, VALUE arg) {
    return checked([&] {
        ID id = rb_frame_this_func();
        auto& a = Value::get(self);
        auto& b = Value::get(arg);
        if (IS(same_identity)) return flag(Box::CompIdentityIValues{}(a,b));
        if (IS(same_alias)) return flag(Box::CompAliasedIValues{}(a,b));
        return flag(c10::_fastEqualsForContainer(a,b));
    });
}
VALUE comparator(VALUE, VALUE v) {
    return checked([&] {
        ID id = rb_frame_this_func();
        auto& b = Value::get(v);
        return Compare::create(compare_class,IS(get_less_than_comparator) ?
            c10::getLessThanComparator(b) : c10::getGreaterThanComparator(b));
    });
}
VALUE compare_call(VALUE self, VALUE a, VALUE b) {
    return checked([&] { return flag(Compare::get(self)(Value::get(a),Value::get(b))); });
}
VALUE future_info(VALUE self) {
    return checked([&]() -> VALUE {
        auto f = Future::get(self);
        TORCH_CHECK(f->completed());
        ID id = rb_frame_this_func();
        if (IS(exception_ptr)) {
            if (!f->exception_ptr()) return Qnil;
            return rb_exc_new_str(rb_eRuntimeError,ruby_string(f->tryRetrieveErrorMessage()));
        }
        TORCH_CHECK(f->hasValue());
        VALUE results = rb_ary_new();
        for (auto& s : f->storages()) rb_ary_push(results,Weak::create(weak_class,s));
        return results;
    });
}
VALUE collect(VALUE, VALUE values) {
    return checked([&] {
        if (!RB_TYPE_P(values,T_ARRAY) || !RARRAY_LEN(values)) throw Mismatch{};
        ID id = rb_frame_this_func();
        auto type = Future::get(rb_ary_entry(values,0))->elementType();
        c10::List<FuturePtr> futures(c10::FutureType::create(type));
        for (long i=0; i<RARRAY_LEN(values); ++i) {
            auto f = Future::get(rb_ary_entry(values,i));
            TORCH_CHECK(*f->elementType() == *type, "Different future types");
            futures.push_back(f);
        }
        return Future::create(future_class,IS(collect_any) ? c10::collectAny(futures) : c10::collectAll(futures));
    });
}
using Elements = Owned<c10::ivalue::TupleElements>;
void validate_slot(const Box& box, size_t index, const Box& value) {
    auto types = box.toTupleRef().type()->elements();
    TORCH_CHECK(index < types.size() && value.type()->isSubtypeOf(*types[index]), "Incompatible tuple slot");
    containers::reject_cycle(box,value,0);
}
VALUE set_elements(VALUE self, VALUE source) {
    return checked([&] {
        auto& box = Value::get(self);
        auto tuple = box.toTuple();
        std::vector<Box> items;
        bool array = RB_TYPE_P(source,T_ARRAY);
        if (array) {
            for (long i=0; i<RARRAY_LEN(source); ++i) items.push_back(Value::get(rb_ary_entry(source,i)));
        } else items = Elements::get(source).vec();
        TORCH_CHECK(tuple->elements().size() == items.size(), "Invalid tuple arity");
        for (size_t i=0; i<items.size(); ++i) validate_slot(box,i,items[i]);
        if (array) tuple->setElements(std::move(items));
        else tuple->setElements(std::move(Elements::get(source)));
        return Qnil;
    });
}
VALUE set_element(int n, VALUE* args, VALUE self) {
    rb_check_arity(n,2,3);
    return checked([&] {
        auto& box = Value::get(self);
        auto tuple = box.toTuple();
        auto& value = Value::get(args[1]);
        auto i = integer(args[0]);
        TORCH_CHECK(i>=0 && size_t(i)<tuple->elements().size());
        validate_slot(box,i,value);
        if (n==3 && boolean(args[2])) tuple->unsafeSetElement(i,std::move(value));
        else tuple->unsafeSetElement(i,value);
        return Qnil;
    });
}
#undef IS
void register_all(VALUE core) {
    box_class = rb_const_get(core, rb_intern("IValue"));
    weak_box_class = rb_define_class_under(core, "WeakIValue", rb_cObject);
    pending_class = rb_define_class_under(core, "Await", rb_cObject);
    for (auto ptr : {&weak_box_class, &pending_class}) {
        rb_global_variable(ptr);
        rb_undef_alloc_func(*ptr);
    }
    rb_define_singleton_method(weak_box_class, "new", RUBY_METHOD_FUNC(weak_box_new), -1);
    for (auto name : {"lock", "hash", "use_count", "weak_use_count"})
        rb_define_method(weak_box_class, name, RUBY_METHOD_FUNC(weak_box_read), 0);
    for (auto name : {"swap", "assign", "is_same_identity"})
        rb_define_method(weak_box_class, name, RUBY_METHOD_FUNC(weak_box_change), 1);
    rb_define_singleton_method(pending_class, "new", RUBY_METHOD_FUNC(pending_new), 1);
    for (auto name : {"value", "wait", "completed", "element_type", "type", "args"})
        rb_define_method(pending_class, name, RUBY_METHOD_FUNC(pending_read), 0);
    for (auto name : {"mark_completed", "set_args"})
        rb_define_method(pending_class, name, RUBY_METHOD_FUNC(pending_write), 1);
    rb_define_method(box_class, "to_await", RUBY_METHOD_FUNC(to_pending), 0);
    weak_class = rb_define_class_under(core, "WeakStorage", rb_cObject);
    future_class = rb_define_class_under(core, "Future", rb_cObject);
    for (auto ptr : {&box_class, &weak_class, &future_class}) rb_global_variable(ptr);
#define M(k,f,n,...) for (auto name : {__VA_ARGS__}) rb_define_method(k,name,RUBY_METHOD_FUNC(f),n)
    compare_class = rb_define_class_under(core,"IValueComparator",rb_cObject);
    rb_global_variable(&compare_class);
    rb_undef_alloc_func(compare_class);
    M(compare_class,compare_call,2,"call");
    for (auto name : {"get_less_than_comparator","get_greater_than_comparator"})
        rb_define_singleton_method(core,name,RUBY_METHOD_FUNC(comparator),1);
    for (auto name : {"collect_any","collect_all"})
        rb_define_singleton_method(core,name,RUBY_METHOD_FUNC(collect),1);
    M(box_class,more_box,0,"take_future","take_await","dump","internal_to_pointer","to_dimname",
      "hash_identity","hash_alias","tuple_hash","visit","hash_tensor","unsafe_to_tensor_impl");
    M(box_class,compare_box,1,"same_alias","same_identity","fast_equals_for_container");
    M(box_class,set_elements,1,"set_elements");
    M(box_class,set_element,-1,"unsafe_set_element");
    M(future_class,future_info,0,"exception_ptr","storages");
    M(future_class,Future::close,0,"close");
    M(weak_box_class,WeakBox::close,0,"close");
    M(pending_class,Pending::close,0,"close");
    M(rb_const_get(core,rb_intern("TupleElements")),Elements::close,0,"close");
#undef M
    rb_undef_alloc_func(weak_class);
    rb_undef_alloc_func(future_class);
    rb_define_singleton_method(storage_class, "create_legacy", RUBY_METHOD_FUNC(storage_new), 1);
    rb_define_method(storage_class, "get_weak_storage_impl", RUBY_METHOD_FUNC(storage_weak), 0);
    rb_define_method(storage_class, "to_bool", RUBY_METHOD_FUNC(storage_bool), 0);
    for (auto name : {"lock", "expired", "use_count", "weak_use_count"})
        rb_define_method(weak_class, name, RUBY_METHOD_FUNC(weak_read), 0);
    rb_define_method(weak_class, "reset", RUBY_METHOD_FUNC(weak_reset), 0);
    rb_define_method(weak_class, "swap", RUBY_METHOD_FUNC(weak_swap), 1);
    rb_define_method(box_class, "deepcopy", RUBY_METHOD_FUNC(deep_copy), -1);
    rb_define_method(box_class, "swap", RUBY_METHOD_FUNC(box_swap), 1);
    rb_define_singleton_method(box_class, "hash", RUBY_METHOD_FUNC(box_hash), -1);
    for (auto name : {"equals", "is", "overlaps"}) rb_define_method(box_class, name, RUBY_METHOD_FUNC(box_compare), 1);
    for (auto name : {"use_count", "is_intrusive_ptr", "is_intrusive_ptr_legacy_behavior", "hash", "to_i_value", "to_future"})
        rb_define_method(box_class, name, RUBY_METHOD_FUNC(box_read), 0);
    rb_define_singleton_method(future_class, "new", RUBY_METHOD_FUNC(future_new), 1);
    rb_define_method(future_class, "create_instance", RUBY_METHOD_FUNC(future_instance), 1);
    rb_define_method(future_class, "mark_completed", RUBY_METHOD_FUNC(future_complete), -1);
    for (auto name : {"value", "const_value", "completed", "element_type", "devices", "has_error", "has_value",
                      "try_retrieve_error_message"})
        rb_define_method(future_class, name, RUBY_METHOD_FUNC(future_read), 0);
    for (auto name : {"set_error", "set_error_if_needed"})
        rb_define_method(future_class, name, RUBY_METHOD_FUNC(future_error), 1);
    for (auto name : {"wait", "wait_and_throw"}) rb_define_method(future_class, name, RUBY_METHOD_FUNC(future_wait), 0);
}
}
}
