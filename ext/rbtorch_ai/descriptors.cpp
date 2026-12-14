// SPDX-License-Identifier: GPL-3.0-only
#include <ATen/core/class_type.h>
#include <ATen/core/enum_type.h>
#include <ATen/core/function_schema.h>
#include <torch/csrc/jit/api/compilation_unit.h>
#include "api.hpp"

namespace rbtorch {
namespace value_types { VALUE wrap_type(const c10::TypePtr&); }
c10::IValue nested_argument(VALUE, const c10::TypePtr&);
namespace descriptors {
using namespace c10;
using value_types::wrap_type;
using D = Owned<TypePtr>;
using V = Owned<IValue>;
using A = Owned<ClassAttribute>;
using E = Owned<intrusive_ptr<ivalue::EnumHolder>>;
using O = Owned<intrusive_ptr<ivalue::Object>>;
using S = Owned<FunctionSchema>;
VALUE attr, obj, box, holder, schema;
#define IS(k) (id == rb_intern(#k))
VALUE flag(bool b) { return b ? Qtrue : Qfalse; }
using CU = std::shared_ptr<torch::jit::CompilationUnit>;
using Unit = Owned<CU>;
using Both = Owned<WeakOrStrongCompilationUnit>;
using Strong = Owned<StrongTypePtr>;
using Weak = Owned<WeakTypePtr>;
using Either = Owned<WeakOrStrongTypePtr>;
VALUE unit_class, both_class, weak_class;
CU unit(VALUE v) { return NIL_P(v) ? CU{} : Unit::get(v); }
VALUE new_unit(VALUE klass) {
    return checked([&] { return Unit::create(klass, std::make_shared<torch::jit::CompilationUnit>()); });
}
VALUE unit_ref(int argc, VALUE* args, VALUE klass) {
    rb_check_arity(argc, 1, 2);
    return checked([&] {
        auto cu = unit(args[0]);
        return argc == 2 && boolean(args[1]) ? Both::create(klass, std::weak_ptr<torch::jit::CompilationUnit>(cu))
                                             : Both::create(klass, cu);
    });
}
VALUE unit_info(VALUE self) {
    ID id = rb_frame_this_func();
    return checked([&]() -> VALUE {
        auto& ref = Both::get(self);
        if (IS(holding_strong_ref)) return flag(ref.holdingStrongRef());
        if (IS(holding_empty_strong_ref)) return flag(ref.holdingEmptyStrongRef());
        auto p = IS(get_strong_ref_or_throw) ? ref.getStrongRefOrThrow() : ref.getWeakRefOrThrow().lock();
        return p ? Unit::create(unit_class, p) : Qnil;
    });
}
VALUE type_ref(VALUE klass, VALUE cu, VALUE type) {
    return checked([&] {
        if (klass == weak_class) return Weak::create(klass, unit(cu), D::get(type));
        return Strong::create(klass, unit(cu), D::get(type));
    });
}
VALUE either_ref(int argc, VALUE* args, VALUE klass) {
    rb_check_arity(argc, 1, 2);
    return checked([&] {
        if (argc == 2) return Either::create(klass, Both::get(args[0]), D::get(args[1]));
        if (rb_typeddata_is_kind_of(args[0], &Weak::type)) return Either::create(klass, Weak::get(args[0]));
        return Either::create(klass, Strong::get(args[0]));
    });
}
VALUE either_info(VALUE self) {
    ID id = rb_frame_this_func();
    return checked([&]() -> VALUE {
        auto& ref = Either::get(self);
        if (IS(holds_strong_ref)) return flag(ref.holds_strong_ref());
        if (IS(holds_empty_strong_ref)) return flag(ref.holds_empty_strong_ref());
        return Weak::create(weak_class, ref.asWeakTypePtr());
    });
}
VALUE same_type(VALUE self, VALUE rhs) {
    return checked([&] { return flag(D::get(self).get() == D::get(rhs).get()); });
}
VALUE wrap(const IValue& v) { return V::create(box, v); }
IValue input(VALUE v) { return nested_argument(v, AnyType::get()); }
size_t index(VALUE v, size_t n) {
    auto i = integer(v);
    TORCH_CHECK(i >= 0 && uint64_t(i) < n, "Invalid slot");
    return size_t(i);
}
template<class Range, class Func>
VALUE list(const Range& range, Func f) {
    auto alloc = [] { return rb_ary_new(); };
    VALUE result = protect(alloc);
    for (const auto& entry : range) {
        VALUE item = f(entry);
        auto push = [&] { return rb_ary_push(result, item); };
        protect(push);
    }
    return result;
}
long length(VALUE v) {
    if (!RB_TYPE_P(v, T_ARRAY)) throw Mismatch{};
    return RARRAY_LEN(v);
}
std::vector<std::string> strings(VALUE v) {
    std::vector<std::string> result;
    for (long i = 0; i < length(v); ++i) result.push_back(string_arg(rb_ary_entry(v, i)));
    return result;
}
VALUE class_new(int argc, VALUE* args, VALUE) {
    rb_check_arity(argc, 1, 5);
    return checked([&] {
        std::optional<QualifiedName> name;
        if (!NIL_P(args[0])) name.emplace(string_arg(args[0]));
        auto cu = argc > 1 ? unit(args[1]) : CU{};
        auto unresolved = argc > 4 ? strings(args[4]) : std::vector<std::string>{};
        return wrap_type(ClassType::create(name, cu, argc > 2 && boolean(args[2]),
            argc > 3 ? string_arg(args[3]) : "", std::move(unresolved)));
    });
}
VALUE attribute(VALUE klass, VALUE kind, VALUE type, VALUE name) {
    return checked([&] {
        auto k = string_arg(kind);
        if (k != "buffer" && k != "parameter" && k != "regular_attribute") throw Mismatch{};
        return A::create(klass, k == "buffer" ? AttributeKind::BUFFER : k == "parameter" ?
            AttributeKind::PARAMETER : AttributeKind::REGULAR_ATTRIBUTE, D::get(type), string_arg(name));
    });
}
VALUE attr_read(VALUE self) {
    ID id = rb_frame_this_func();
    return checked([&]() -> VALUE {
        auto& a = A::get(self);
        if (IS(get_name)) return ruby_string(a.getName());
        if (IS(get_type)) return wrap_type(a.getType());
        return ID2SYM(rb_intern(a.getKind() == AttributeKind::BUFFER ? "buffer" :
            a.getKind() == AttributeKind::PARAMETER ? "parameter" : "regular_attribute"));
    });
}
VALUE class_read(VALUE self) {
    ID id = rb_frame_this_func();
    return checked([&]() -> VALUE {
        auto t = D::get(self)->expect<ClassType>();
        if (IS(num_attributes)) return SIZET2NUM(t->numAttributes());
        if (IS(num_constants)) return SIZET2NUM(t->numConstants());
        if (IS(doc_string)) return ruby_string(t->doc_string());
        if (IS(constant_names)) return list(t->constantNames(), ruby_string);
        if (IS(constant_values)) return list(t->constantValues(), wrap);
        return list(t->getAttributes(), [](const auto& a) { return A::create(attr, a); });
    });
}
VALUE class_lookup(VALUE self, VALUE key) {
    ID id = rb_frame_this_func();
    return checked([&]() -> VALUE {
        auto t = D::get(self)->expect<ClassType>();
        if (RB_INTEGER_TYPE_P(key)) {
            if (IS(get_constant)) return wrap(t->getConstant(index(key, t->numConstants())));
            if (IS(get_constant_name)) return ruby_string(t->getConstantName(index(key, t->numConstants())));
            auto i = index(key, t->numAttributes());
            if (IS(get_attribute)) return wrap_type(t->getAttribute(i));
            if (IS(get_attribute_name)) return ruby_string(t->getAttributeName(i));
            if (IS(is_parameter) || IS(is_buffer))
                TORCH_CHECK(t->is_module(), "Parameter and buffer queries require a module");
            if (IS(is_parameter)) return flag(t->is_parameter(i));
            if (IS(is_buffer)) return flag(t->is_buffer(i));
            throw Mismatch{};
        }
        auto name = string_arg(key);
        if (IS(has_constant)) return flag(t->hasConstant(name));
        if (IS(has_attribute)) return flag(t->hasAttribute(name));
        if (IS(has_method)) return flag(t->hasMethod(name));
        if (IS(is_unresolved_class_attribute)) return flag(t->isUnresolvedClassAttribute(name));
        if (IS(get_constant)) return wrap(t->getConstant(name));
        if (IS(get_attribute)) return wrap_type(t->getAttribute(name));
        if (IS(get_constant_slot)) return SIZET2NUM(t->getConstantSlot(name));
        if (IS(get_attribute_slot)) return SIZET2NUM(t->getAttributeSlot(name));
        if (IS(find_attribute)) { auto a = t->findAttribute(name); return a ? wrap_type(a) : Qnil; }
        if (IS(find_constant)) { auto a = t->findConstant(name); return a ? wrap(*a) : Qnil; }
        if (!IS(find_constant_slot) && !IS(find_attribute_slot)) throw Mismatch{};
        auto slot = IS(find_constant_slot) ? t->findConstantSlot(name) : t->findAttributeSlot(name);
        return slot ? SIZET2NUM(*slot) : Qnil;
    });
}
VALUE class_add(int argc, VALUE* args, VALUE self) {
    ID id = rb_frame_this_func();
    rb_check_arity(argc, 2, IS(add_constant) || IS(check_not_exist) ? 2 : 4);
    return checked([&]() -> VALUE {
        auto t = D::get(self)->expect<ClassType>();
        auto name = string_arg(args[0]);
        if (IS(add_constant)) return SIZET2NUM(t->addConstant(name, input(args[1])));
        if (IS(check_not_exist)) { t->checkNotExist(name, string_arg(args[1])); return Qnil; }
        auto type = D::get(args[1]);
        TORCH_CHECK(t.get() != type.get(), "Recursive class attribute");
        bool param = argc > 2 && boolean(args[2]), buffer = argc > 3 && boolean(args[3]);
        TORCH_CHECK(!(param && buffer) && (t->is_module() || (!param && !buffer)), "Invalid attribute kind");
        // LibTorch 2.8 calls is_parameter on every existing slot, even regular attributes.
        if (IS(add_or_check_attribute) && !t->is_module())
            TORCH_CHECK(!t->hasAttribute(name), "Checking an existing attribute requires a module");
        return SIZET2NUM(IS(add_attribute) ? t->addAttribute(name, type, param, buffer) :
                         t->addOrCheckAttribute(name, type, param, buffer));
    });
}
VALUE interface_new(int argc, VALUE* args, VALUE) {
    rb_check_arity(argc, 1, 2);
    return checked([&] { return wrap_type(InterfaceType::create(QualifiedName(string_arg(args[0])),
                                                               argc == 2 && boolean(args[1]))); });
}
VALUE interface_methods(VALUE self) {
    return checked([&] {
        auto t = D::get(self)->expect<InterfaceType>();
        return list(t->methods(), [](const auto& m) { return S::create(schema, m); });
    });
}
VALUE interface_method(VALUE self, VALUE v) {
    ID id = rb_frame_this_func();
    return checked([&]() -> VALUE {
        auto t = D::get(self)->expect<InterfaceType>();
        if (IS(add_method)) { t->addMethod(S::get(v)); return Qnil; }
        auto m = t->getMethod(string_arg(v));
        return m ? S::create(schema, *m) : Qnil;
    });
}
VALUE enum_new(int argc, VALUE* args, VALUE) {
    rb_check_arity(argc, 3, 4);
    return checked([&] {
        auto cu = argc == 4 ? unit(args[3]) : CU{};
        std::vector<EnumNameValue> entries;
        auto type = D::get(args[1]);
        for (long i = 0; i < length(args[2]); ++i) {
            VALUE pair = rb_ary_entry(args[2], i);
            if (length(pair) != 2) throw Mismatch{};
            auto item = input(rb_ary_entry(pair, 1));
            if (!item.type()->isSubtypeOf(*type)) throw Mismatch{};
            entries.emplace_back(string_arg(rb_ary_entry(pair, 0)), item);
        }
        return wrap_type(EnumType::create(QualifiedName(string_arg(args[0])), type, std::move(entries), cu));
    });
}
VALUE enum_read(VALUE self) {
    ID id = rb_frame_this_func();
    return checked([&]() -> VALUE {
        auto t = D::get(self)->expect<EnumType>();
        if (IS(get_value_type)) return wrap_type(t->getValueType());
        if (IS(compilation_unit)) {
            auto cu = t->compilation_unit();
            return cu ? Unit::create(unit_class, std::const_pointer_cast<torch::jit::CompilationUnit>(cu)) : Qnil;
        }
        if (IS(qualified_class_name)) return ruby_string(t->qualifiedClassName().qualifiedName());
        return list(t->enumNamesValues(), [](const auto& pair) {
            auto a = ruby_string(pair.first), b = wrap(pair.second);
            auto make = [&] { return rb_ary_new_from_args(2, a, b); };
            return protect(make);
        });
    });
}
VALUE holder_new(VALUE klass, VALUE type, VALUE name, VALUE v) {
    return checked([&] {
        auto t = D::get(type)->expect<EnumType>();
        auto value = input(v);
        if (!value.type()->isSubtypeOf(*t->getValueType())) throw Mismatch{};
        return E::create(klass, make_intrusive<ivalue::EnumHolder>(t, string_arg(name), std::move(value)));
    });
}
VALUE holder_read(VALUE self) {
    ID id = rb_frame_this_func();
    return checked([&]() -> VALUE {
        auto& e = E::get(self);
        if (IS(name)) return ruby_string(e->name());
        if (IS(value)) return wrap(e->value());
        if (IS(type)) return wrap_type(e->type());
        auto& n = e->type()->qualifiedClassName();
        return ruby_string(IS(qualified_class_name) ? n.qualifiedName() : n.name());
    });
}
VALUE holder_equal(VALUE self, VALUE other) {
    return checked([&] { return flag(IValue(E::get(self)) == IValue(E::get(other))); });
}
VALUE object_new(int argc, VALUE* args, VALUE klass) {
    rb_check_arity(argc, 1, 2);
    return checked([&] {
        bool strong = rb_typeddata_is_kind_of(args[0], &Strong::type);
        bool either = rb_typeddata_is_kind_of(args[0], &Either::type);
        auto type = strong ? Strong::get(args[0]).type_ : either ? Either::get(args[0]).type_ : D::get(args[0]);
        auto t = type->expect<ClassType>();
        auto slots = t->numAttributes();
        if (argc > 1 && integer(args[1]) != int64_t(slots)) throw Mismatch{};
        if (strong) return O::create(klass, ivalue::Object::create(Strong::get(args[0]), slots));
        if (either) return O::create(klass, ivalue::Object::create(Either::get(args[0]), slots));
        return O::create(klass, ivalue::Object::create(StrongTypePtr(t->compilation_unit(), t), slots));
    });
}
VALUE object_read(VALUE self) {
    ID id = rb_frame_this_func();
    return checked([&]() -> VALUE {
        auto& p = O::get(self);
        if (IS(type)) return wrap_type(p->type());
        if (IS(slots)) return list(p->slots(), wrap);
        if (IS(copy)) return O::create(obj, p->copy());
        if (IS(copy_to_weak_compilation_ref)) return O::create(obj, p->copy_to_weak_compilation_ref());
        if (IS(is_weak_compilation_ref)) return flag(p->is_weak_compilation_ref());
        if (IS(is_empty_strong_compilation_ref)) return flag(p->is_empty_strong_compilation_ref());
        TORCH_CHECK(p->type()->name(), "Anonymous class");
        return ruby_string(p->name());
    });
}
VALUE object_slot(int argc, VALUE* args, VALUE self) {
    ID id = rb_frame_this_func();
    bool by_name = IS(set_attr) || IS(get_attr);
    int n = IS(set_slot) || IS(set_attr) ? 2 : 1;
    rb_check_arity(argc, n, n);
    return checked([&]() -> VALUE {
        auto p = O::get(self);
        auto t = p->type();
        auto name = by_name ? string_arg(args[0]) : "";
        size_t i = by_name ? t->getAttributeSlot(name) : index(args[0], t->numAttributes());
        if (n == 1) {
            TORCH_CHECK(i < p->slots().size(), "Uninitialized slot");
            return wrap(by_name ? p->getAttr(name) : p->getSlot(i));
        }
        auto value = input(args[1]);
        if (!value.type()->isSubtypeOf(*t->getAttribute(i))) throw Mismatch{};
        if (by_name) p->setAttr(name, value);
        else p->setSlot(i, value);
        return Qnil;
    });
}
VALUE extract(int argc, VALUE* args, VALUE self) {
    ID id = rb_frame_this_func();
    rb_check_arity(argc, 0, IS(to_object_ref) ? 0 : 1);
    return checked([&] {
        auto& v = V::get(self);
        bool move = argc && boolean(args[0]);
        if (IS(to_enum_holder)) {
            if (!v.isEnum()) throw Mismatch{};
            return E::create(holder, move ? std::move(v).toEnumHolder() : v.toEnumHolder());
        }
        if (!v.isObject()) throw Mismatch{};
        return O::create(obj, move ? std::move(v).toObject() : v.toObject());
    });
}
VALUE assign(int argc, VALUE* args, VALUE self) {
    rb_check_arity(argc, 1, 2);
    return checked([&] {
        auto& target = V::get(self);
        auto& source = V::get(args[0]);
        if (self != args[0]) {
            if (argc == 2 && boolean(args[1])) target = std::move(source);
            else target = source;
        }
        return self;
    });
}
void register_all(VALUE core) {
#define GET(name) rb_const_get(core, rb_intern(name))
#define CLASS(k, name) k = rb_define_class_under(core, name, rb_cObject); rb_undef_alloc_func(k)
#define METHODS(k, fn, n, ...) for (auto m : {__VA_ARGS__}) rb_define_method(k, m, RUBY_METHOD_FUNC(fn), n)
#define FACTORY(k, name, fn, n) rb_define_singleton_method(k, name, RUBY_METHOD_FUNC(fn), n)
    CLASS(unit_class, "CompilationUnit");
    CLASS(both_class, "WeakOrStrongCompilationUnit");
    CLASS(weak_class, "WeakTypePtr");
    VALUE strong_class, either_class;
    CLASS(strong_class, "StrongTypePtr");
    CLASS(either_class, "WeakOrStrongTypePtr");
    for (auto addr : {&unit_class, &both_class, &weak_class}) rb_global_variable(addr);
    FACTORY(unit_class, "new", new_unit, 0);
    FACTORY(both_class, "new", unit_ref, -1);
    FACTORY(weak_class, "new", type_ref, 2);
    FACTORY(strong_class, "new", type_ref, 2);
    FACTORY(either_class, "new", either_ref, -1);
    METHODS(both_class, unit_info, 0, "holding_strong_ref", "holding_empty_strong_ref",
            "get_strong_ref_or_throw", "get_weak_ref_or_throw");
    METHODS(either_class, either_info, 0, "holds_strong_ref", "holds_empty_strong_ref", "as_weak_type_ptr");
    rb_define_private_method(GET("Type"), "same_descriptor", RUBY_METHOD_FUNC(same_type), 1);
    CLASS(attr, "ClassAttribute");
    CLASS(obj, "ObjectValue");
    CLASS(holder, "EnumHolder");
    box = GET("IValue");
    schema = GET("FunctionSchema");
    for (auto addr : {&attr,&obj,&holder,&box,&schema}) rb_global_variable(addr);
    VALUE cls = GET("ClassType"), iface = GET("InterfaceType"), en = GET("EnumType");
    FACTORY(cls, "create", class_new, -1);
    FACTORY(attr, "new", attribute, 3);
    METHODS(attr, attr_read, 0, "get_kind", "get_type", "get_name");
    METHODS(cls, class_read, 0, "num_attributes", "num_constants", "constant_names", "constant_values",
            "get_attributes", "doc_string");
    METHODS(cls, class_lookup, 1, "get_constant", "find_constant", "get_constant_name", "get_constant_slot",
            "find_constant_slot", "get_attribute", "get_attribute_name", "get_attribute_slot", "find_attribute",
            "find_attribute_slot", "has_method", "has_attribute", "has_constant", "is_parameter", "is_buffer",
            "is_unresolved_class_attribute");
    METHODS(cls, class_add, -1, "add_constant", "add_attribute", "add_or_check_attribute", "check_not_exist");
    FACTORY(iface, "create", interface_new, -1);
    METHODS(iface, interface_methods, 0, "methods");
    METHODS(iface, interface_method, 1, "get_method", "add_method");
    METHODS(iface, D::close, 0, "close");
    FACTORY(en, "create", enum_new, -1);
    METHODS(en, enum_read, 0, "get_value_type", "enum_names_values", "qualified_class_name", "compilation_unit");
    FACTORY(holder, "new", holder_new, 3);
    METHODS(holder, holder_read, 0, "type", "value", "name", "qualified_class_name", "unqualified_class_name");
    METHODS(holder, holder_equal, 1, "is");
    FACTORY(obj, "new", object_new, -1);
    FACTORY(obj, "create", object_new, -1);
    METHODS(obj, object_read, 0, "slots", "type", "name", "copy", "copy_to_weak_compilation_ref",
            "is_weak_compilation_ref", "is_empty_strong_compilation_ref");
    METHODS(obj, object_slot, -1, "get_slot", "set_slot", "get_attr", "set_attr");
    METHODS(box, extract, -1, "to_enum_holder", "to_object", "to_object_ref");
    METHODS(box, assign, -1, "assign");
    METHODS(box, V::close, 0, "close");
    METHODS(GET("Type"), D::close, 0, "close");
}
}
}
