# frozen_string_literal: true

# Generowane przez tools/c10_implemented.py.
module RbTorchAI
  # Typy i funkcje natywne c10.
  module C10
    ##
    # :singleton-method: add!
    #
    # Odpowiednik c10::operator+=.

    ##
    # :singleton-method: cast_and_store
    #
    # Odpowiednik c10::cast_and_store.

    ##
    # :singleton-method: checked_convert
    #
    # Odpowiednik c10::checked_convert.

    ##
    # :singleton-method: convert
    #
    # Odpowiednik c10::convert.

    ##
    # :singleton-method: div!
    #
    # Odpowiednik c10::operator/=.

    ##
    # :singleton-method: fetch_and_cast
    #
    # Odpowiednik c10::fetch_and_cast.

    ##
    # :singleton-method: greater_than_max
    #
    # Odpowiednik c10::greater_than_max.

    ##
    # :singleton-method: less_than_lowest
    #
    # Odpowiednik c10::less_than_lowest.

    ##
    # :singleton-method: mul!
    #
    # Odpowiednik c10::operator*=.

    ##
    # :singleton-method: overflows
    #
    # Odpowiednik c10::overflows.

    ##
    # :singleton-method: polar
    #
    # Odpowiednik c10::polar.

    ##
    # :singleton-method: signs_differ
    #
    # Odpowiednik c10::signs_differ.

    ##
    # :singleton-method: sub!
    #
    # Odpowiednik c10::operator-=.

    # Interfejs c10 dla BFloat16.
    class BFloat16
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::BFloat16::BFloat16.
    end

    # Interfejs c10 dla ClassAttribute.
    class ClassAttribute
      ##
      # :method: get_kind
      #
      # Odpowiednik c10::ClassAttribute::getKind.

      ##
      # :method: get_name
      #
      # Odpowiednik c10::ClassAttribute::getName.

      ##
      # :method: get_type
      #
      # Odpowiednik c10::ClassAttribute::getType.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::ClassAttribute::ClassAttribute.
    end

    # Interfejs c10 dla ClassType.
    class ClassType
      ##
      # :method: add_attribute
      #
      # Odpowiednik c10::ClassType::addAttribute.

      ##
      # :method: add_constant
      #
      # Odpowiednik c10::ClassType::addConstant.

      ##
      # :method: add_or_check_attribute
      #
      # Odpowiednik c10::ClassType::addOrCheckAttribute.

      ##
      # :method: check_not_exist
      #
      # Odpowiednik c10::ClassType::checkNotExist.

      ##
      # :method: constant_names
      #
      # Odpowiednik c10::ClassType::constantNames.

      ##
      # :method: constant_values
      #
      # Odpowiednik c10::ClassType::constantValues.

      ##
      # :method: contained_types
      #
      # Odpowiednik c10::ClassType::containedTypes.

      ##
      # :method: doc_string
      #
      # Odpowiednik c10::ClassType::doc_string.

      ##
      # :method: equals
      #
      # Odpowiednik c10::ClassType::equals.

      ##
      # :method: find_attribute
      #
      # Odpowiednik c10::ClassType::findAttribute.

      ##
      # :method: find_attribute_slot
      #
      # Odpowiednik c10::ClassType::findAttributeSlot.

      ##
      # :method: find_constant
      #
      # Odpowiednik c10::ClassType::findConstant.

      ##
      # :method: find_constant_slot
      #
      # Odpowiednik c10::ClassType::findConstantSlot.

      ##
      # :method: get_attribute
      #
      # Odpowiednik c10::ClassType::getAttribute.

      ##
      # :method: get_attribute_name
      #
      # Odpowiednik c10::ClassType::getAttributeName.

      ##
      # :method: get_attribute_slot
      #
      # Odpowiednik c10::ClassType::getAttributeSlot.

      ##
      # :method: get_attributes
      #
      # Odpowiednik c10::ClassType::getAttributes.

      ##
      # :method: get_constant
      #
      # Odpowiednik c10::ClassType::getConstant.

      ##
      # :method: get_constant_name
      #
      # Odpowiednik c10::ClassType::getConstantName.

      ##
      # :method: get_constant_slot
      #
      # Odpowiednik c10::ClassType::getConstantSlot.

      ##
      # :method: has_attribute
      #
      # Odpowiednik c10::ClassType::hasAttribute.

      ##
      # :method: has_constant
      #
      # Odpowiednik c10::ClassType::hasConstant.

      ##
      # :method: has_method
      #
      # Odpowiednik c10::ClassType::hasMethod.

      ##
      # :method: is_buffer
      #
      # Odpowiednik c10::ClassType::is_buffer.

      ##
      # :method: is_module
      #
      # Odpowiednik c10::ClassType::is_module.

      ##
      # :method: is_parameter
      #
      # Odpowiednik c10::ClassType::is_parameter.

      ##
      # :method: is_subtype_of_ext
      #
      # Odpowiednik c10::ClassType::isSubtypeOfExt.

      ##
      # :method: is_unresolved_class_attribute
      #
      # Odpowiednik c10::ClassType::isUnresolvedClassAttribute.

      ##
      # :method: num_attributes
      #
      # Odpowiednik c10::ClassType::numAttributes.

      ##
      # :method: num_constants
      #
      # Odpowiednik c10::ClassType::numConstants.

      ##
      # :method: repr_str
      #
      # Odpowiednik c10::ClassType::repr_str.

      ##
      # :method: str
      #
      # Odpowiednik c10::ClassType::str.

      ##
      # :singleton-method: create
      #
      # Odpowiednik c10::ClassType::create.
    end

    # Interfejs c10 dla CompilationUnit.
    class CompilationUnit
      ##
      # :singleton-method: new
      #
      # Odpowiednik torch::jit::CompilationUnit.
    end

    # Interfejs c10 dla Complex.
    class Complex
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::complex::complex<T>.
    end

    # Interfejs c10 dla ComplexFloat.
    class ComplexFloat
      ##
      # :method: imag
      #
      # Odpowiednik c10::complex<float>::imag.

      ##
      # :method: real
      #
      # Odpowiednik c10::complex<float>::real.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::complex::complex<T>.
    end

    # Interfejs c10 dla ComplexHalf.
    class ComplexHalf
      ##
      # :method: add!
      #
      # Odpowiednik c10::complex::operator+=.

      ##
      # :method: imag
      #
      # Odpowiednik c10::complex::imag.

      ##
      # :method: mul!
      #
      # Odpowiednik c10::complex::operator*=.

      ##
      # :method: real
      #
      # Odpowiednik c10::complex::real.

      ##
      # :method: sub!
      #
      # Odpowiednik c10::complex::operator-=.

      ##
      # :method: to_complex
      #
      # Odpowiednik c10::complex::operator complex.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::complex::complex.
    end

    # Interfejs c10 dla ComplexLiterals.
    module ComplexLiterals
      ##
      # :singleton-method: id
      #
      # Odpowiednik c10::complex_literals::operator""_id.

      ##
      # :singleton-method: if_float
      #
      # Odpowiednik c10::complex_literals::operator""_if.
    end

    # Interfejs c10 dla DebugInfoBase.
    class DebugInfoBase
      ##
      # :method: close
      #
      # Odpowiednik c10::DebugInfoBase::~DebugInfoBase.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::DebugInfoBase::DebugInfoBase.
    end

    # Interfejs c10 dla EnumHolder.
    class EnumHolder
      ##
      # :method: is
      #
      # Odpowiednik c10::EnumHolder::is.

      ##
      # :method: name
      #
      # Odpowiednik c10::EnumHolder::name.

      ##
      # :method: qualified_class_name
      #
      # Odpowiednik c10::EnumHolder::qualifiedClassName.

      ##
      # :method: type
      #
      # Odpowiednik c10::EnumHolder::type.

      ##
      # :method: unqualified_class_name
      #
      # Odpowiednik c10::EnumHolder::unqualifiedClassName.

      ##
      # :method: value
      #
      # Odpowiednik c10::EnumHolder::value.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::EnumHolder::EnumHolder.
    end

    # Interfejs c10 dla EnumType.
    class EnumType
      ##
      # :method: compilation_unit
      #
      # Odpowiednik c10::EnumType::compilation_unit.

      ##
      # :method: contained_types
      #
      # Odpowiednik c10::EnumType::containedTypes.

      ##
      # :method: enum_names_values
      #
      # Odpowiednik c10::EnumType::enumNamesValues.

      ##
      # :method: equals
      #
      # Odpowiednik c10::EnumType::equals.

      ##
      # :method: get_value_type
      #
      # Odpowiednik c10::EnumType::getValueType.

      ##
      # :method: is_subtype_of_ext
      #
      # Odpowiednik c10::EnumType::isSubtypeOfExt.

      ##
      # :method: qualified_class_name
      #
      # Odpowiednik c10::EnumType::qualifiedClassName.

      ##
      # :method: repr_str
      #
      # Odpowiednik c10::EnumType::repr_str.

      ##
      # :method: str
      #
      # Odpowiednik c10::EnumType::str.

      ##
      # :singleton-method: create
      #
      # Odpowiednik c10::EnumType::create.
    end

    # Interfejs c10 dla Float4E2M1FNX2.
    class Float4E2M1FNX2
      ##
      # :method: val_
      #
      # Odpowiednik c10::Float4_e2m1fn_x2::val_.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::Float4_e2m1fn_x2::Float4_e2m1fn_x2.
    end

    # Interfejs c10 dla Float8E4M3FN.
    class Float8E4M3FN
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::Float8_e4m3fn::Float8_e4m3fn.
    end

    # Interfejs c10 dla Float8E4M3FNUZ.
    class Float8E4M3FNUZ
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::Float8_e4m3fnuz::Float8_e4m3fnuz.
    end

    # Interfejs c10 dla Float8E5M2.
    class Float8E5M2
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::Float8_e5m2::Float8_e5m2.
    end

    # Interfejs c10 dla Float8E5M2FNUZ.
    class Float8E5M2FNUZ
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::Float8_e5m2fnuz::Float8_e5m2fnuz.
    end

    # Interfejs c10 dla Float8E8M0FNU.
    class Float8E8M0FNU
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::Float8_e8m0fnu::Float8_e8m0fnu.
    end

    # Interfejs c10 dla IValue.
    class IValue
      ##
      # :method: assign
      #
      # Odpowiednik c10::IValue::operator=.

      ##
      # :method: close
      #
      # Odpowiednik c10::IValue::~IValue.

      ##
      # :method: to_enum_holder
      #
      # Odpowiednik c10::IValue::toEnumHolder.

      ##
      # :method: to_object
      #
      # Odpowiednik c10::IValue::toObject.

      ##
      # :method: to_object_ref
      #
      # Odpowiednik c10::IValue::toObjectRef.
    end

    # Interfejs c10 dla InterfaceType.
    class InterfaceType
      ##
      # :method: add_method
      #
      # Odpowiednik c10::InterfaceType::addMethod.

      ##
      # :method: close
      #
      # Odpowiednik c10::InterfaceType::~InterfaceType.

      ##
      # :method: equals
      #
      # Odpowiednik c10::InterfaceType::equals.

      ##
      # :method: get_method
      #
      # Odpowiednik c10::InterfaceType::getMethod.

      ##
      # :method: is_module
      #
      # Odpowiednik c10::InterfaceType::is_module.

      ##
      # :method: is_subtype_of_ext
      #
      # Odpowiednik c10::InterfaceType::isSubtypeOfExt.

      ##
      # :method: methods
      #
      # Odpowiednik c10::InterfaceType::methods.

      ##
      # :method: str
      #
      # Odpowiednik c10::InterfaceType::str.

      ##
      # :singleton-method: create
      #
      # Odpowiednik c10::InterfaceType::create.
    end

    # Interfejs c10 dla IntrusivePtr.
    class IntrusivePtr
      ##
      # :method: assign
      #
      # Odpowiednik c10::intrusive_ptr::operator=.

      ##
      # :method: close
      #
      # Odpowiednik c10::intrusive_ptr::~intrusive_ptr<T, NullType>.

      ##
      # :method: defined
      #
      # Odpowiednik c10::intrusive_ptr::defined.

      ##
      # :method: deref
      #
      # Odpowiednik c10::intrusive_ptr::operator*.

      ##
      # :method: get
      #
      # Odpowiednik c10::intrusive_ptr::operator->.

      ##
      # :method: release
      #
      # Odpowiednik c10::intrusive_ptr::release.

      ##
      # :method: reset
      #
      # Odpowiednik c10::intrusive_ptr::reset.

      ##
      # :method: swap
      #
      # Odpowiednik c10::intrusive_ptr::swap.

      ##
      # :method: to_bool
      #
      # Odpowiednik c10::intrusive_ptr::operator bool.

      ##
      # :method: unique
      #
      # Odpowiednik c10::intrusive_ptr::unique.

      ##
      # :method: use_count
      #
      # Odpowiednik c10::intrusive_ptr::use_count.

      ##
      # :method: weak_use_count
      #
      # Odpowiednik c10::intrusive_ptr::weak_use_count.

      ##
      # :singleton-method: make
      #
      # Odpowiednik c10::intrusive_ptr::make.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::intrusive_ptr::intrusive_ptr<T, NullType>.

      ##
      # :singleton-method: reclaim
      #
      # Odpowiednik c10::intrusive_ptr::reclaim.

      ##
      # :singleton-method: reclaim_copy
      #
      # Odpowiednik c10::intrusive_ptr::reclaim_copy.
    end

    # Interfejs c10 dla ListType.
    class ListType
      ##
      # :method: is_subtype_of_ext
      #
      # Odpowiednik c10::ListType::isSubtypeOfExt.
    end

    # Interfejs c10 dla ObjectValue.
    class ObjectValue
      ##
      # :method: copy
      #
      # Odpowiednik c10::Object::copy.

      ##
      # :method: copy_to_weak_compilation_ref
      #
      # Odpowiednik c10::Object::copy_to_weak_compilation_ref.

      ##
      # :method: get_attr
      #
      # Odpowiednik c10::Object::getAttr.

      ##
      # :method: get_slot
      #
      # Odpowiednik c10::Object::getSlot.

      ##
      # :method: is_empty_strong_compilation_ref
      #
      # Odpowiednik c10::Object::is_empty_strong_compilation_ref.

      ##
      # :method: is_weak_compilation_ref
      #
      # Odpowiednik c10::Object::is_weak_compilation_ref.

      ##
      # :method: name
      #
      # Odpowiednik c10::Object::name.

      ##
      # :method: set_attr
      #
      # Odpowiednik c10::Object::setAttr.

      ##
      # :method: set_slot
      #
      # Odpowiednik c10::Object::setSlot.

      ##
      # :method: slots
      #
      # Odpowiednik c10::Object::slots.

      ##
      # :method: type
      #
      # Odpowiednik c10::Object::type.

      ##
      # :singleton-method: create
      #
      # Odpowiednik c10::Object::create.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::Object::Object.
    end

    # Interfejs c10 dla StaticCastWithInterType.
    module StaticCastWithInterType
      ##
      # :singleton-method: apply
      #
      # Odpowiednik c10::static_cast_with_inter_type::apply.
    end

    # Interfejs c10 dla StrongTypePtr.
    class StrongTypePtr
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::StrongTypePtr::StrongTypePtr.
    end

    # Interfejs c10 dla SymbolicShapeMeta.
    class SymbolicShapeMeta
      ##
      # :method: assume_channels_last
      #
      # Odpowiednik c10::SymbolicShapeMeta::assume_channels_last.

      ##
      # :method: assume_channels_last_3d
      #
      # Odpowiednik c10::SymbolicShapeMeta::assume_channels_last_3d.

      ##
      # :method: assume_channels_last_3d_contiguous
      #
      # Odpowiednik c10::SymbolicShapeMeta::assume_channels_last_3d_contiguous.

      ##
      # :method: assume_channels_last_contiguous
      #
      # Odpowiednik c10::SymbolicShapeMeta::assume_channels_last_contiguous.

      ##
      # :method: assume_contiguous
      #
      # Odpowiednik c10::SymbolicShapeMeta::assume_contiguous.

      ##
      # :method: assume_non_overlapping_and_dense
      #
      # Odpowiednik c10::SymbolicShapeMeta::assume_non_overlapping_and_dense.

      ##
      # :method: close
      #
      # Odpowiednik c10::SymbolicShapeMeta::~SymbolicShapeMeta.

      ##
      # :method: dim
      #
      # Odpowiednik c10::SymbolicShapeMeta::dim.

      ##
      # :method: has_is_channels_last
      #
      # Odpowiednik c10::SymbolicShapeMeta::has_is_channels_last.

      ##
      # :method: has_is_channels_last_3d
      #
      # Odpowiednik c10::SymbolicShapeMeta::has_is_channels_last_3d.

      ##
      # :method: has_is_channels_last_3d_contiguous
      #
      # Odpowiednik c10::SymbolicShapeMeta::has_is_channels_last_3d_contiguous.

      ##
      # :method: has_is_channels_last_contiguous
      #
      # Odpowiednik c10::SymbolicShapeMeta::has_is_channels_last_contiguous.

      ##
      # :method: has_is_contiguous
      #
      # Odpowiednik c10::SymbolicShapeMeta::has_is_contiguous.

      ##
      # :method: has_is_non_overlapping_and_dense
      #
      # Odpowiednik c10::SymbolicShapeMeta::has_is_non_overlapping_and_dense.

      ##
      # :method: has_numel
      #
      # Odpowiednik c10::SymbolicShapeMeta::has_numel.

      ##
      # :method: is_channels_last
      #
      # Odpowiednik c10::SymbolicShapeMeta::is_channels_last.

      ##
      # :method: is_channels_last_3d
      #
      # Odpowiednik c10::SymbolicShapeMeta::is_channels_last_3d.

      ##
      # :method: is_channels_last_3d_contiguous
      #
      # Odpowiednik c10::SymbolicShapeMeta::is_channels_last_3d_contiguous.

      ##
      # :method: is_channels_last_contiguous
      #
      # Odpowiednik c10::SymbolicShapeMeta::is_channels_last_contiguous.

      ##
      # :method: is_contiguous
      #
      # Odpowiednik c10::SymbolicShapeMeta::is_contiguous.

      ##
      # :method: is_non_overlapping_and_dense
      #
      # Odpowiednik c10::SymbolicShapeMeta::is_non_overlapping_and_dense.

      ##
      # :method: numel
      #
      # Odpowiednik c10::SymbolicShapeMeta::numel.

      ##
      # :method: refresh_contiguous
      #
      # Odpowiednik c10::SymbolicShapeMeta::refresh_contiguous.

      ##
      # :method: refresh_numel
      #
      # Odpowiednik c10::SymbolicShapeMeta::refresh_numel.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::SymbolicShapeMeta::SymbolicShapeMeta.
    end

    # Interfejs c10 dla ThreadLocalDebugInfo.
    class ThreadLocalDebugInfo
      ##
      # :singleton-method: _force_current_debug_info
      #
      # Odpowiednik c10::ThreadLocalDebugInfo::_forceCurrentDebugInfo.

      ##
      # :singleton-method: _peek
      #
      # Odpowiednik c10::ThreadLocalDebugInfo::_peek.

      ##
      # :singleton-method: _pop
      #
      # Odpowiednik c10::ThreadLocalDebugInfo::_pop.

      ##
      # :singleton-method: _push
      #
      # Odpowiednik c10::ThreadLocalDebugInfo::_push.

      ##
      # :singleton-method: current
      #
      # Odpowiednik c10::ThreadLocalDebugInfo::current.

      ##
      # :singleton-method: get
      #
      # Odpowiednik c10::ThreadLocalDebugInfo::get.
    end

    # Interfejs c10 dla TupleType.
    class TupleType
      ##
      # :method: is_subtype_of_ext
      #
      # Odpowiednik c10::TupleType::isSubtypeOfExt.
    end

    # Interfejs c10 dla Type.
    class Type
      ##
      # :method: close
      #
      # Odpowiednik c10::Type::~Type.

      ##
      # :method: is_subtype_of_ext
      #
      # Odpowiednik c10::Type::isSubtypeOfExt.
    end

    # Interfejs c10 dla WeakIntrusivePtr.
    class WeakIntrusivePtr
      ##
      # :method: assign
      #
      # Odpowiednik c10::weak_intrusive_ptr::operator=.

      ##
      # :method: close
      #
      # Odpowiednik c10::weak_intrusive_ptr::~weak_intrusive_ptr<T, NullType>.

      ##
      # :method: lock
      #
      # Odpowiednik c10::weak_intrusive_ptr::lock.

      ##
      # :method: release
      #
      # Odpowiednik c10::weak_intrusive_ptr::release.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::weak_intrusive_ptr::weak_intrusive_ptr<T, NullType>.

      ##
      # :singleton-method: reclaim
      #
      # Odpowiednik c10::weak_intrusive_ptr::reclaim.

      ##
      # :singleton-method: reclaim_copy
      #
      # Odpowiednik c10::weak_intrusive_ptr::reclaim_copy.
    end

    # Interfejs c10 dla WeakOrStrongCompilationUnit.
    class WeakOrStrongCompilationUnit
      ##
      # :method: get_strong_ref_or_throw
      #
      # Odpowiednik c10::WeakOrStrongCompilationUnit::getStrongRefOrThrow.

      ##
      # :method: get_weak_ref_or_throw
      #
      # Odpowiednik c10::WeakOrStrongCompilationUnit::getWeakRefOrThrow.

      ##
      # :method: holding_empty_strong_ref
      #
      # Odpowiednik c10::WeakOrStrongCompilationUnit::holdingEmptyStrongRef.

      ##
      # :method: holding_strong_ref
      #
      # Odpowiednik c10::WeakOrStrongCompilationUnit::holdingStrongRef.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::WeakOrStrongCompilationUnit::WeakOrStrongCompilationUnit.
    end

    # Interfejs c10 dla WeakOrStrongTypePtr.
    class WeakOrStrongTypePtr
      ##
      # :method: as_weak_type_ptr
      #
      # Odpowiednik c10::WeakOrStrongTypePtr::asWeakTypePtr.

      ##
      # :method: holds_empty_strong_ref
      #
      # Odpowiednik c10::WeakOrStrongTypePtr::holds_empty_strong_ref.

      ##
      # :method: holds_strong_ref
      #
      # Odpowiednik c10::WeakOrStrongTypePtr::holds_strong_ref.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::WeakOrStrongTypePtr::WeakOrStrongTypePtr.
    end

    # Interfejs c10 dla WeakTypePtr.
    class WeakTypePtr
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::WeakTypePtr::WeakTypePtr.
    end
  end
end
