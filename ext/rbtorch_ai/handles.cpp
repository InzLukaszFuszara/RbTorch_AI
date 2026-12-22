// SPDX-License-Identifier: GPL-3.0-only
#include <c10/core/SymbolicShapeMeta.h>
#include <c10/util/ThreadLocalDebugInfo.h>
#include "api.hpp"

namespace rbtorch::handles {
using namespace c10;
struct Cell : intrusive_ptr_target {
    IValue value;
    explicit Cell(IValue v) : value(std::move(v)) {}
    void release_resources() override { value = IValue(); }
};
using Strong = intrusive_ptr<Cell>;
using Weak = weak_intrusive_ptr<Cell>;
using Shape = Owned<SymbolicShapeMeta>;
VALUE strong, weak, box, boolean_class, integer_class;
#define OP(x) (id == rb_intern(#x))

template<class P> VALUE construct(int argc, VALUE* args, VALUE klass) {
    rb_check_arity(argc, std::is_same_v<P, Strong> ? 0 : 1, 2);
    return checked([&] {
        bool move = argc == 2 && boolean(args[1]);
        VALUE v = argc ? args[0] : Qnil;
        if constexpr (std::is_same_v<P, Strong>) {
            if (NIL_P(v)) return Owned<P>::create(klass);
            if (rb_typeddata_is_kind_of(v, &Owned<IValue>::type))
                return Owned<P>::create(klass, make_intrusive<Cell>(Owned<IValue>::get(v)));
        } else if (rb_typeddata_is_kind_of(v, &Owned<Strong>::type)) {
            return Owned<P>::create(klass, Owned<Strong>::get(v));
        }
        auto& p = Owned<P>::get(v);
        return move ? Owned<P>::create(klass, std::move(p)) : Owned<P>::create(klass, p);
    });
}

template<class P> VALUE read(VALUE self) {
    auto id = rb_frame_this_func();
    return checked([&]() -> VALUE {
        auto& p = Owned<P>::get(self);
        if constexpr (std::is_same_v<P, Strong>)
            if (OP(is_uniquely_owned)) return p.is_uniquely_owned() ? Qtrue : Qfalse;
        if (OP(use_count)) return UINT2NUM(p.use_count());
        if (OP(weak_use_count)) return UINT2NUM(p.weak_use_count());
        if (OP(release)) {
            // An owning token remains responsible for reclamation on GC.
            return Owned<P>::create(CLASS_OF(self), std::move(p));
        }
        if constexpr (std::is_same_v<P, Strong>) {
            if (OP(reset)) { p.reset(); return Qnil; }
            if (OP(unique)) return p.unique() ? Qtrue : Qfalse;
            if (OP(defined) || OP(to_bool)) return p.defined() ? Qtrue : Qfalse;
            if (OP(get) && !p) return Qnil;
            TORCH_CHECK(p, "Empty intrusive_ptr");
            return Owned<IValue>::create(box, p->value);
        } else {
            auto live = p.lock();
            if (OP(lock)) return Owned<Strong>::create(strong, std::move(live));
            return live ? Owned<IValue>::create(box, live->value) : Qnil;
        }
    });
}

template<class P> VALUE assign(int argc, VALUE* args, VALUE self) {
    rb_check_arity(argc, 1, 2);
    return checked([&] {
        auto& p = Owned<P>::get(self);
        if constexpr (std::is_same_v<P, Weak>) {
            if (rb_typeddata_is_kind_of(args[0], &Owned<Strong>::type)) {
                p = Owned<Strong>::get(args[0]);
                return self;
            }
        }
        auto& other = Owned<P>::get(args[0]);
        if (self != args[0]) {
            if (argc == 2 && boolean(args[1])) p = std::move(other);
            else p = other;
        }
        return self;
    });
}

template<class P> VALUE compare(VALUE self, VALUE rhs) {
    ID id = rb_frame_this_func();
    return checked([&]() -> VALUE {
        auto& a = Owned<P>::get(self);
        if constexpr (std::is_same_v<P, Strong>) {
            if (NIL_P(rhs) && id == rb_intern("==")) return !a ? Qtrue : Qfalse;
        }
        if (!rb_typeddata_is_kind_of(rhs, &Owned<P>::type) && id == rb_intern("==")) return Qfalse;
        auto& b = Owned<P>::get(rhs);
        if (OP(swap)) { a.swap(b); return Qnil; }
        if (id == rb_intern("<=>")) {
            auto order = a <=> b;
            return INT2FIX(order < 0 ? -1 : order > 0 ? 1 : 0);
        }
        if (id == rb_intern("<")) return a < b ? Qtrue : Qfalse;
        return a == b ? Qtrue : Qfalse;
    });
}

template<class P> VALUE reclaim(VALUE klass, VALUE token) {
    ID id = rb_frame_this_func();
    return checked([&] {
        auto& p = Owned<P>::get(token);
        if (OP(reclaim)) return Owned<P>::create(klass, std::move(p));
        return Owned<P>::create(klass, p);
    });
}

VALUE shape_new(int argc, VALUE* args, VALUE klass) {
    rb_check_arity(argc, 0, 1);
    return checked([&] {
        return argc ? Shape::create(klass, Shape::get(args[0])) : Shape::create(klass);
    });
}

#define FLAGS(F) F(contiguous) F(channels_last) F(channels_last_3d) F(channels_last_contiguous)     F(channels_last_3d_contiguous) F(non_overlapping_and_dense)
VALUE query(VALUE self) {
    ID id = rb_frame_this_func();
    return checked([&]() -> VALUE {
        auto& meta = Shape::get(self);
        if (OP(dim)) return LL2NUM(meta.dim());
        if (OP(has_numel)) return meta.has_numel() ? Qtrue : Qfalse;
        if (OP(numel)) return Owned<SymInt>::create(integer_class, meta.numel());
        if (OP(refresh_contiguous)) meta.refresh_contiguous();
        if (OP(refresh_numel)) meta.refresh_numel();
#define READ(name) if (OP(has_is_##name)) return meta.has_is_##name() ? Qtrue : Qfalse;         if (OP(is_##name)) return Owned<SymBool>::create(boolean_class, meta.is_##name());
        FLAGS(READ)
#undef READ
        return Qnil;
    });
}

VALUE assume(int argc, VALUE* args, VALUE self) {
    rb_check_arity(argc, 0, 1);
    ID id = rb_frame_this_func();
    return checked([&] {
        auto& meta = Shape::get(self);
        SymBool val = argc && rb_typeddata_is_kind_of(args[0], &Owned<SymBool>::type)
            ? Owned<SymBool>::get(args[0]) : SymBool(!argc || boolean(args[0]));
#define SET(name) if (OP(assume_##name)) meta.assume_##name(val);
        FLAGS(SET)
#undef SET
        return Qnil;
    });
}

template<class P> void pointer(VALUE klass) {
    rb_undef_alloc_func(klass);
    rb_define_singleton_method(klass, "new", RUBY_METHOD_FUNC(construct<P>), -1);
    for (auto k : {"reclaim", "reclaim_copy"})
        rb_define_singleton_method(klass, k, RUBY_METHOD_FUNC(reclaim<P>), 1);
    rb_define_method(klass, "assign", RUBY_METHOD_FUNC(assign<P>), -1);
    rb_define_method(klass, "close", RUBY_METHOD_FUNC(Owned<P>::close), 0);
    for (auto k : {"swap", "==", "<", "<=>"}) rb_define_method(klass, k, RUBY_METHOD_FUNC(compare<P>), 1);
    for (auto k : {"release", "use_count", "weak_use_count"})
        rb_define_method(klass, k, RUBY_METHOD_FUNC(read<P>), 0);
}

using Debug = Owned<std::shared_ptr<DebugInfoBase>>;
using State = Owned<std::shared_ptr<ThreadLocalDebugInfo>>;
VALUE debug_class;
DebugInfoKind kind(VALUE value) {
    if (rb_typeddata_is_kind_of(value, &Owned<DebugInfoKind>::type)) return Owned<DebugInfoKind>::get(value);
    auto name = string_arg(value);
    if (name == "test_info") return DebugInfoKind::TEST_INFO;
    if (name == "test_info_2") return DebugInfoKind::TEST_INFO_2;
    throw Mismatch{};
}
VALUE new_debug(VALUE klass) {
    return checked([&] { return Debug::create(klass, std::make_shared<DebugInfoBase>()); });
}
VALUE debug_state(VALUE klass) {
    return checked([&]() -> VALUE {
        auto state = ThreadLocalDebugInfo::current();
        return state ? State::create(klass, state) : Qnil;
    });
}
VALUE debug_read(VALUE, VALUE v) {
    ID id = rb_frame_this_func();
    return checked([&]() -> VALUE {
        if (OP(_force_current_debug_info)) {
            ThreadLocalDebugInfo::_forceCurrentDebugInfo(NIL_P(v) ? nullptr : State::get(v));
            return Qnil;
        }
        auto k = kind(v);
        if (OP(get)) {
            auto* p = ThreadLocalDebugInfo::get(k);
            if (!p) return Qnil;
            // Keep the entire immutable chain alive while borrowing the entry.
            return Debug::create(debug_class, ThreadLocalDebugInfo::current(), p);
        }
        auto p = OP(_peek) ? ThreadLocalDebugInfo::_peek(k) : ThreadLocalDebugInfo::_pop(k);
        return p ? Debug::create(debug_class, p) : Qnil;
    });
}
VALUE debug_push(VALUE, VALUE k, VALUE v) {
    return checked([&] {
        ThreadLocalDebugInfo::_push(kind(k), Debug::get(v));
        return Qnil;
    });
}

// Each raw increment returns an additional owning token; decrement consumes it.
VALUE raw_strong(VALUE self) {
    return checked([&]() -> VALUE {
        ID id = rb_frame_this_func();
        auto& p = Owned<Strong>::get(self);
        TORCH_CHECK(p);
        if (OP(raw_use_count)) return UINT2NUM(raw::intrusive_ptr::use_count(p.get()));
        if (OP(raw_decref)) { raw::intrusive_ptr::decref(p.release()); return Qnil; }
        if (OP(raw_make_weak)) {
            auto w = Weak::reclaim(raw::intrusive_ptr::make_weak(p.get()));
            return Owned<Weak>::create(weak, std::move(w));
        }
        if (OP(unsafe_reclaim_from_nonowning))
            return Owned<Strong>::create(strong, Strong::unsafe_reclaim_from_nonowning(p.get()));
        raw::intrusive_ptr::incref(p.get());
        auto ref = Strong::reclaim(p.get());
        return Owned<Strong>::create(strong,std::move(ref));
    });
}
VALUE raw_weak(VALUE self) {
    return checked([&]() -> VALUE {
        ID id = rb_frame_this_func();
        auto& p = Owned<Weak>::get(self);
        auto target = p._unsafe_get_target();
        TORCH_CHECK(target);
        if (OP(raw_use_count)) return UINT2NUM(raw::weak_intrusive_ptr::use_count(target));
        if (OP(raw_decref)) { raw::weak_intrusive_ptr::decref(p.release()); return Qnil; }
        if (OP(raw_lock)) {
            auto s = Strong::reclaim(raw::weak_intrusive_ptr::lock(target));
            return Owned<Strong>::create(strong,std::move(s));
        }
        if (OP(_unsafe_get_target)) return ULL2NUM(reinterpret_cast<uintptr_t>(target));
        raw::weak_intrusive_ptr::incref(target);
        return Owned<Weak>::create(weak,Weak::reclaim(target));
    });
}
VALUE transfer_ptr(VALUE klass, VALUE v) {
    return checked([&] {
        ID id = rb_frame_this_func();
        if (OP(from_token)) {
            auto& p = Owned<Strong>::get(v);
            TORCH_CHECK(p);
            Strong result(p.release(), raw::DontIncreaseRefcount{});
            return Owned<Strong>::create(klass,std::move(result));
        }
        auto item = std::make_unique<Cell>(Owned<IValue>::get(v));
        auto ptr = OP(from_unique) ? Strong(std::move(item)) : Strong::unsafe_steal_from_new(item.release());
        return Owned<Strong>::create(klass,std::move(ptr));
    });
}
// The stack cell outlives the adapted pointer. Only an owning IValue copy escapes.
VALUE stack_cell(VALUE,VALUE value) {
    return checked([&] {
        Cell local(Owned<IValue>::get(value));
        auto borrowed = Strong::unsafe_adapt_non_heap_allocated(&local,1);
        return Owned<IValue>::create(box,borrowed->value);
    });
}
void register_all(VALUE core) {
    debug_class = rb_define_class_under(core, "DebugInfoBase", rb_cObject);
    rb_global_variable(&debug_class);
    rb_undef_alloc_func(debug_class);
    rb_define_singleton_method(debug_class, "new", RUBY_METHOD_FUNC(new_debug), 0);
    rb_define_method(debug_class, "close", RUBY_METHOD_FUNC(Debug::close), 0);
    VALUE info = rb_define_class_under(core, "ThreadLocalDebugInfo", rb_cObject);
    rb_undef_alloc_func(info);
    rb_define_singleton_method(info, "current", RUBY_METHOD_FUNC(debug_state), 0);
    rb_define_singleton_method(info, "_push", RUBY_METHOD_FUNC(debug_push), 2);
    for (auto key : {"_peek", "_pop", "get", "_force_current_debug_info"})
        rb_define_singleton_method(info, key, RUBY_METHOD_FUNC(debug_read), 1);
    strong = rb_define_class_under(core, "IntrusivePtr", rb_cObject);
    rb_define_singleton_method(strong,"unsafe_adapt_non_heap_allocated",RUBY_METHOD_FUNC(stack_cell),1);
    weak = rb_define_class_under(core, "WeakIntrusivePtr", rb_cObject);
    box = rb_const_get(core, rb_intern("IValue"));
    boolean_class = rb_const_get(core, rb_intern("SymBool"));
    integer_class = rb_const_get(core, rb_intern("SymInt"));
    for (auto addr : {&strong, &weak, &box, &boolean_class, &integer_class}) rb_global_variable(addr);
    for (auto k : {"raw_incref","raw_decref","raw_make_weak","raw_use_count","unsafe_reclaim_from_nonowning"})
        rb_define_method(strong,k,RUBY_METHOD_FUNC(raw_strong),0);
    for (auto k : {"raw_incref","raw_decref","raw_lock","raw_use_count","_unsafe_get_target"})
        rb_define_method(weak,k,RUBY_METHOD_FUNC(raw_weak),0);
    for (auto k : {"from_token","from_unique","unsafe_steal_from_new"})
        rb_define_singleton_method(strong,k,RUBY_METHOD_FUNC(transfer_ptr),1);
    pointer<Strong>(strong);
    pointer<Weak>(weak);
    for (auto k : {"unique", "is_uniquely_owned", "defined", "to_bool", "reset", "get", "deref"})
        rb_define_method(strong, k, RUBY_METHOD_FUNC(read<Strong>), 0);
    for (auto k : {"lock"})
        rb_define_method(weak, k, RUBY_METHOD_FUNC(read<Weak>), 0);
    VALUE shape = rb_define_class_under(core, "SymbolicShapeMeta", rb_cObject);
    rb_undef_alloc_func(shape);
    rb_define_singleton_method(shape, "new", RUBY_METHOD_FUNC(shape_new), -1);
    rb_define_method(shape, "close", RUBY_METHOD_FUNC(Shape::close), 0);
    for (auto k : {"dim", "numel", "has_numel", "refresh_contiguous", "refresh_numel"})
        rb_define_method(shape, k, RUBY_METHOD_FUNC(query), 0);
#define REGISTER(name) rb_define_method(shape, "is_" #name, RUBY_METHOD_FUNC(query), 0);     rb_define_method(shape, "has_is_" #name, RUBY_METHOD_FUNC(query), 0);     rb_define_method(shape, "assume_" #name, RUBY_METHOD_FUNC(assume), -1);
    FLAGS(REGISTER)
#undef REGISTER
}
}
