#include <ATen/core/enum_type.h>
#include <ATen/core/class_type.h>
#include "api.hpp"
#include <map>

namespace rbtorch::value_types {
using namespace c10;
using Descriptor = Owned<TypePtr>;
static VALUE base;
static std::map<TypeKind, VALUE> classes;

VALUE wrap_type(const TypePtr& type) {
    TORCH_CHECK(type, "Missing c10 type");
    auto it = classes.find(type->kind());
    return Descriptor::create(it == classes.end() ? base : it->second, type);
}

VALUE box_type(VALUE self) {
    return checked([&] { return wrap_type(Owned<IValue>::get(self).type()); });
}

VALUE flag(bool v) { return v ? Qtrue : Qfalse; }

VALUE describe(VALUE self) {
    return checked([&]() -> VALUE {
        const auto& t = Descriptor::get(self);
        ID op = rb_frame_this_func();
        if (op == rb_intern("kind")) return ID2SYM(rb_intern(typeKindToString(t->kind())));
        if (op == rb_intern("str")) return ruby_string(t->str());
        if (op == rb_intern("repr_str")) return ruby_string(t->repr_str());
        if (op == rb_intern("annotation_str")) return ruby_string(t->annotation_str());
        if (op == rb_intern("is_union_type")) return flag(t->isUnionType());
        if (op == rb_intern("is_module")) return flag(t->is_module());
        if (op == rb_intern("requires_grad")) return flag(t->requires_grad());
        if (op == rb_intern("has_free_variables")) return flag(t->hasFreeVariables());
        if (op == rb_intern("contained_type_size")) return SIZET2NUM(t->containedTypeSize());
        if (op == rb_intern("get_element_type") || op == rb_intern("get_key_type"))
            return wrap_type(t->containedType(0));
        if (op == rb_intern("get_value_type")) return wrap_type(t->containedType(1));
        if (op == rb_intern("name")) return ruby_string(t->expect<VarType>()->name());
        if (op == rb_intern("to_optional")) {
            auto result = t->expect<UnionType>()->toOptional();
            return result ? wrap_type(*result) : Qnil;
        }
        auto items = t->containedTypes();
        VALUE array = rb_ary_new_capa(items.size());
        for (const auto& item : items) rb_ary_push(array, wrap_type(item));
        return array;
    });
}

std::vector<TypePtr> parameters(VALUE input) {
    if (!RB_TYPE_P(input, T_ARRAY)) throw Mismatch{};
    std::vector<TypePtr> result;
    for (long i = 0; i < RARRAY_LEN(input); ++i)
        result.push_back(Descriptor::get(rb_ary_entry(input, i)));
    return result;
}

VALUE inspect_type(VALUE self, VALUE arg) {
    return checked([&]() -> VALUE {
        auto& t = Descriptor::get(self);
        ID op = rb_frame_this_func();
        if (op == rb_intern("contained_type")) {
            auto i = integer(arg);
            TORCH_CHECK(i >= 0 && size_t(i) < t->containedTypeSize(), "Invalid contained type index");
            return wrap_type(t->containedType(i));
        }
        if (op == rb_intern("with_contained")) {
            auto args = parameters(arg);
            TORCH_CHECK(args.size() == t->containedTypeSize(), "Invalid type count");
            return wrap_type(t->withContained(std::move(args)));
        }
        if (op == rb_intern("==") && !rb_typeddata_is_kind_of(arg, &Descriptor::type)) return Qfalse;
        auto& other = Descriptor::get(arg);
        if (op == rb_intern("can_hold_type")) return flag(t->expect<UnionType>()->canHoldType(*other));
        if (op == rb_intern("is_subtype_of")) return flag(t->isSubtypeOf(*other));
        return flag(*t == *other);
    });
}

VALUE create_dict(VALUE, VALUE key, VALUE value) {
    return checked([&] { return wrap_type(DictType::create(Descriptor::get(key), Descriptor::get(value))); });
}

template<class T>
VALUE create(VALUE, VALUE input) {
    return checked([&] {
        if constexpr (std::is_same_v<T, TupleType> || std::is_same_v<T, UnionType>) {
            auto items = parameters(input);
            if constexpr (std::is_same_v<T, UnionType>) TORCH_CHECK(items.size() >= 2, "Expected two or more types");
            return wrap_type(T::create(std::move(items)));
        } else if constexpr (std::is_same_v<T, TensorType>) return wrap_type(T::create(require_tensor(input)));
        else if constexpr (std::is_same_v<T, VarType>) return wrap_type(T::create(string_arg(input)));
        else return wrap_type(T::create(Descriptor::get(input)));
    });
}

VALUE tensor_info(VALUE self) {
    return checked([&]() -> VALUE {
        auto t = Descriptor::get(self)->expect<TensorType>();
        ID op = rb_frame_this_func();
        if (op == rb_intern("device")) return t->device() ? wrap_device(*t->device()) : Qnil;
        if (op == rb_intern("is_complete")) return flag(t->isComplete());
        if (op == rb_intern("is_inferred_type")) return flag(t->isInferredType());
        if (op == rb_intern("is_summarized")) return flag(t->isSummarized());
        if (op == rb_intern("undefined")) return t->undefined() ? flag(*t->undefined()) : Qnil;
        if (op == rb_intern("numel") && !t->dim()) return Qnil;
        auto n = op == rb_intern("dim") ? t->dim() : t->numel();
        return n ? SIZET2NUM(*n) : Qnil;
    });
}

VALUE tensor_change(VALUE self, VALUE arg) {
    return checked([&] {
        auto t = Descriptor::get(self)->expect<TensorType>();
        ID op = rb_frame_this_func();
        if (op == rb_intern("match_tensor")) return flag(t->matchTensor(require_tensor(arg)));
        if (op == rb_intern("with_device")) return wrap_type(t->withDevice(as_device(arg)));
        if (op == rb_intern("with_requires_grad"))
            return wrap_type(t->withRequiresGrad(NIL_P(arg) ? std::nullopt : std::optional<bool>(boolean(arg))));
        return wrap_type(t->withScalarType(argument(arg, ScalarTypeType::get()).toScalarType()));
    });
}

template<class T>
VALUE register_type(VALUE core, const char* name) {
    auto& klass = classes[TypeKind(T::Kind)];
    klass = rb_define_class_under(core, name, base);
    rb_global_variable(&klass);
    return klass;
}

template<class T>
VALUE get(VALUE) {
    return checked([&] { return wrap_type(T::get()); });
}

VALUE list_factory(VALUE) {
    return checked([&] {
        ID op = rb_frame_this_func();
#define FACTORY(name, method) if (op == rb_intern(#name)) return wrap_type(ListType::method())
        FACTORY(of_tensors, ofTensors);
        FACTORY(of_optional_tensors, ofOptionalTensors);
        FACTORY(of_ints, ofInts);
        FACTORY(of_sym_ints, ofSymInts);
        FACTORY(of_floats, ofFloats);
        FACTORY(of_complex_doubles, ofComplexDoubles);
        FACTORY(of_bools, ofBools);
        FACTORY(of_strings, ofStrings);
        FACTORY(of_numbers, ofNumbers);
#undef FACTORY
        return wrap_type(OptionalType::ofTensor());
    });
}

void register_all(VALUE core) {
    base = rb_define_class_under(core, "Type", rb_cObject);
    register_type<ClassType>(core, "ClassType");
    register_type<InterfaceType>(core, "InterfaceType");
    register_type<EnumType>(core, "EnumType");
    rb_global_variable(&base);
    rb_undef_alloc_func(base);
    rb_define_method(rb_const_get(core, rb_intern("IValue")), "type", RUBY_METHOD_FUNC(box_type), 0);
    for (auto op : {"kind", "str", "repr_str", "annotation_str", "is_union_type", "is_module",
                    "requires_grad", "has_free_variables", "contained_type_size", "contained_types"})
        rb_define_method(base, op, RUBY_METHOD_FUNC(describe), 0);
    for (auto op : {"==", "equals", "is_subtype_of", "contained_type", "with_contained"})
        rb_define_method(base, op, RUBY_METHOD_FUNC(inspect_type), 1);
#define SINGLE(T) rb_define_singleton_method(register_type<T>(core, #T), "get", RUBY_METHOD_FUNC(get<T>), 0)
    SINGLE(AnyType); SINGLE(AnyEnumType); SINGLE(NumberType); SINGLE(FloatType); SINGLE(ComplexType);
    SINGLE(SymIntType); SINGLE(SymFloatType); SINGLE(SymBoolType); SINGLE(IntType); SINGLE(BoolType);
    SINGLE(StringType); SINGLE(StorageType); SINGLE(NoneType); SINGLE(GeneratorType); SINGLE(QuantizerType);
    SINGLE(QSchemeType); SINGLE(DeviceObjType); SINGLE(StreamObjType); SINGLE(CapsuleType); SINGLE(PyObjectType);
    SINGLE(ScalarTypeType); SINGLE(MemoryFormatType); SINGLE(LayoutType); SINGLE(AnyListType);
    SINGLE(AnyTupleType); SINGLE(AnyClassType); SINGLE(TensorType);
#undef SINGLE
#define CREATE(T) rb_define_singleton_method(register_type<T>(core, #T), "create", RUBY_METHOD_FUNC(create<T>), 1)
    CREATE(ListType); CREATE(TupleType); CREATE(OptionalType); CREATE(FutureType); CREATE(AwaitType);
    CREATE(RRefType); CREATE(UnionType); CREATE(VarType);
#undef CREATE
    auto dict = register_type<DictType>(core, "DictType");
    rb_define_singleton_method(dict, "create", RUBY_METHOD_FUNC(create_dict), 2);
    for (auto op : {"get_key_type", "get_value_type"}) rb_define_method(dict, op, RUBY_METHOD_FUNC(describe), 0);
    for (auto kind : {ListType::Kind, OptionalType::Kind, FutureType::Kind, AwaitType::Kind, RRefType::Kind})
        rb_define_method(classes.at(kind), "get_element_type", RUBY_METHOD_FUNC(describe), 0);
    rb_define_method(classes.at(TypeKind::VarType), "name", RUBY_METHOD_FUNC(describe), 0);
    rb_define_method(classes.at(TypeKind::TupleType), "elements", RUBY_METHOD_FUNC(describe), 0);
    auto u = classes.at(TypeKind::UnionType);
    rb_define_method(u, "get_types", RUBY_METHOD_FUNC(describe), 0);
    rb_define_method(u, "can_hold_type", RUBY_METHOD_FUNC(inspect_type), 1);
    rb_define_method(u, "to_optional", RUBY_METHOD_FUNC(describe), 0);
    rb_define_singleton_method(classes.at(TypeKind::OptionalType), "of_tensor", RUBY_METHOD_FUNC(list_factory), 0);
    for (auto name : {"of_tensors", "of_optional_tensors", "of_ints", "of_sym_ints", "of_floats",
                      "of_complex_doubles", "of_bools", "of_strings", "of_numbers"})
        rb_define_singleton_method(classes.at(TypeKind::ListType), name, RUBY_METHOD_FUNC(list_factory), 0);
    auto tensors = classes.at(TypeKind::TensorType);
    rb_define_singleton_method(tensors, "create", RUBY_METHOD_FUNC(create<TensorType>), 1);
    for (auto op : {"dim", "numel", "device", "is_complete", "is_inferred_type", "is_summarized", "undefined"})
        rb_define_method(tensors, op, RUBY_METHOD_FUNC(tensor_info), 0);
    for (auto op : {"with_device", "with_scalar_type", "with_requires_grad", "match_tensor"})
        rb_define_method(tensors, op, RUBY_METHOD_FUNC(tensor_change), 1);
}
}
