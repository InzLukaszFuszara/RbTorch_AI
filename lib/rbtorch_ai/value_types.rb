# frozen_string_literal: true

# Generowane przez tools/c10_types.py.
module RbTorchAI
  module C10
    # Interfejs c10::AnyClassType.
    class AnyClassType
      ##
      # :singleton-method: get
      #
      # Odpowiednik c10::AnyClassType::get.
    end

    # Interfejs c10::AnyEnumType.
    class AnyEnumType
      ##
      # :singleton-method: get
      #
      # Odpowiednik c10::AnyEnumType::get.
    end

    # Interfejs c10::AnyListType.
    class AnyListType
      ##
      # :singleton-method: get
      #
      # Odpowiednik c10::AnyListType::get.
    end

    # Interfejs c10::AnyTupleType.
    class AnyTupleType
      ##
      # :singleton-method: get
      #
      # Odpowiednik c10::AnyTupleType::get.
    end

    # Interfejs c10::AnyType.
    class AnyType
      ##
      # :singleton-method: get
      #
      # Odpowiednik c10::AnyType::get.
    end

    # Interfejs c10::AwaitType.
    class AwaitType
      ##
      # :singleton-method: create
      #
      # Odpowiednik c10::AwaitType::create.

      ##
      # :method: get_element_type
      #
      # Odpowiednik c10::AwaitType::getElementType.
    end

    # Interfejs c10::BoolType.
    class BoolType
      ##
      # :singleton-method: get
      #
      # Odpowiednik c10::BoolType::get.
    end

    # Interfejs c10::CapsuleType.
    class CapsuleType
      ##
      # :singleton-method: get
      #
      # Odpowiednik c10::CapsuleType::get.
    end

    # Interfejs c10::ComplexType.
    class ComplexType
      ##
      # :singleton-method: get
      #
      # Odpowiednik c10::ComplexType::get.
    end

    # Interfejs c10::DeviceObjType.
    class DeviceObjType
      ##
      # :singleton-method: get
      #
      # Odpowiednik c10::DeviceObjType::get.
    end

    # Słownik z zadanymi typami kluczy i wartości.
    class Dict
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::Dict::Dict<Key, Value>.

      ##
      # :method: size
      #
      # Odpowiednik c10::Dict::size.

      ##
      # :method: empty
      #
      # Odpowiednik c10::Dict::empty.

      ##
      # :method: copy
      #
      # Odpowiednik c10::Dict::copy.

      ##
      # :method: key_type
      #
      # Odpowiednik c10::Dict::keyType.

      ##
      # :method: value_type
      #
      # Odpowiednik c10::Dict::valueType.

      ##
      # :method: is
      #
      # Odpowiednik c10::Dict::is.

      ##
      # :method: at
      #
      # Odpowiednik c10::Dict::at.

      ##
      # :method: contains
      #
      # Odpowiednik c10::Dict::contains.

      ##
      # :method: find
      #
      # Odpowiednik c10::Dict::find.

      ##
      # :method: clear
      #
      # Odpowiednik c10::Dict::clear.

      ##
      # :method: erase
      #
      # Odpowiednik c10::Dict::erase.

      ##
      # :method: reserve
      #
      # Odpowiednik c10::Dict::reserve.

      ##
      # :method: insert
      #
      # Odpowiednik c10::Dict::insert.

      ##
      # :method: insert_or_assign
      #
      # Odpowiednik c10::Dict::insert_or_assign.
    end

    # Odwołanie do wpisu słownika. Wartość jest wyszukiwana po kluczu.
    class DictEntryRef
      ##
      # :method: key
      #
      # Odpowiednik c10::DictEntryRef::key.

      ##
      # :method: value
      #
      # Odpowiednik c10::DictEntryRef::value.
    end

    # Interfejs c10::DictType.
    class DictType
      ##
      # :singleton-method: create
      #
      # Odpowiednik c10::DictType::create.

      ##
      # :method: get_key_type
      #
      # Odpowiednik c10::DictType::getKeyType.

      ##
      # :method: get_value_type
      #
      # Odpowiednik c10::DictType::getValueType.
    end

    # Interfejs c10::FloatType.
    class FloatType
      ##
      # :singleton-method: get
      #
      # Odpowiednik c10::FloatType::get.
    end

    # Interfejs c10::FutureType.
    class FutureType
      ##
      # :singleton-method: create
      #
      # Odpowiednik c10::FutureType::create.

      ##
      # :method: get_element_type
      #
      # Odpowiednik c10::FutureType::getElementType.
    end

    # Interfejs c10::GeneratorType.
    class GeneratorType
      ##
      # :singleton-method: get
      #
      # Odpowiednik c10::GeneratorType::get.
    end

    # Interfejs c10::IValue.
    class IValue
      ##
      # :method: type
      #
      # Odpowiednik c10::IValue::type.
    end

    # Interfejs c10::IntType.
    class IntType
      ##
      # :singleton-method: get
      #
      # Odpowiednik c10::IntType::get.
    end

    # Interfejs c10::LayoutType.
    class LayoutType
      ##
      # :singleton-method: get
      #
      # Odpowiednik c10::LayoutType::get.
    end

    # Lista z typem elementów. Konstruktor kopiujący współdzieli dane.
    class List
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::List::List<T>.

      ##
      # :method: is
      #
      # Odpowiednik c10::List::is.

      ##
      # :method: get
      #
      # Odpowiednik c10::List::get.

      ##
      # :method: []
      #
      # Odpowiednik c10::List::operator[].

      ##
      # :method: size
      #
      # Odpowiednik c10::List::size.

      ##
      # :method: empty
      #
      # Odpowiednik c10::List::empty.

      ##
      # :method: copy
      #
      # Odpowiednik c10::List::copy.

      ##
      # :method: use_count
      #
      # Odpowiednik c10::List::use_count.

      ##
      # :method: element_type
      #
      # Odpowiednik c10::List::elementType.

      ##
      # :method: vec
      #
      # Odpowiednik c10::List::vec.

      ##
      # :method: clear
      #
      # Odpowiednik c10::List::clear.

      ##
      # :method: pop_back
      #
      # Odpowiednik c10::List::pop_back.

      ##
      # :method: reserve
      #
      # Odpowiednik c10::List::reserve.

      ##
      # :method: append
      #
      # Odpowiednik c10::List::append.

      ##
      # :method: set
      #
      # Odpowiednik c10::List::set.

      ##
      # :method: resize
      #
      # Odpowiednik c10::List::resize.

      ##
      # :method: push_back
      #
      # Odpowiednik c10::List::push_back.
    end

    # Interfejs c10::ListType.
    class ListType
      ##
      # :singleton-method: create
      #
      # Odpowiednik c10::ListType::create.

      ##
      # :method: get_element_type
      #
      # Odpowiednik c10::ListType::getElementType.

      ##
      # :singleton-method: of_tensors
      #
      # Odpowiednik c10::ListType::ofTensors.

      ##
      # :singleton-method: of_optional_tensors
      #
      # Odpowiednik c10::ListType::ofOptionalTensors.

      ##
      # :singleton-method: of_ints
      #
      # Odpowiednik c10::ListType::ofInts.

      ##
      # :singleton-method: of_sym_ints
      #
      # Odpowiednik c10::ListType::ofSymInts.

      ##
      # :singleton-method: of_floats
      #
      # Odpowiednik c10::ListType::ofFloats.

      ##
      # :singleton-method: of_complex_doubles
      #
      # Odpowiednik c10::ListType::ofComplexDoubles.

      ##
      # :singleton-method: of_bools
      #
      # Odpowiednik c10::ListType::ofBools.

      ##
      # :singleton-method: of_strings
      #
      # Odpowiednik c10::ListType::ofStrings.

      ##
      # :singleton-method: of_numbers
      #
      # Odpowiednik c10::ListType::ofNumbers.
    end

    # Interfejs c10::MemoryFormatType.
    class MemoryFormatType
      ##
      # :singleton-method: get
      #
      # Odpowiednik c10::MemoryFormatType::get.
    end

    # Interfejs c10::NoneType.
    class NoneType
      ##
      # :singleton-method: get
      #
      # Odpowiednik c10::NoneType::get.
    end

    # Interfejs c10::NumberType.
    class NumberType
      ##
      # :singleton-method: get
      #
      # Odpowiednik c10::NumberType::get.
    end

    # Interfejs c10::OptionalType.
    class OptionalType
      ##
      # :singleton-method: create
      #
      # Odpowiednik c10::OptionalType::create.

      ##
      # :method: get_element_type
      #
      # Odpowiednik c10::OptionalType::getElementType.

      ##
      # :singleton-method: of_tensor
      #
      # Odpowiednik c10::OptionalType::ofTensor.
    end

    # Interfejs c10::PyObjectType.
    class PyObjectType
      ##
      # :singleton-method: get
      #
      # Odpowiednik c10::PyObjectType::get.
    end

    # Interfejs c10::QSchemeType.
    class QSchemeType
      ##
      # :singleton-method: get
      #
      # Odpowiednik c10::QSchemeType::get.
    end

    # Interfejs c10::QuantizerType.
    class QuantizerType
      ##
      # :singleton-method: get
      #
      # Odpowiednik c10::QuantizerType::get.
    end

    # Interfejs c10::RRefType.
    class RRefType
      ##
      # :singleton-method: create
      #
      # Odpowiednik c10::RRefType::create.

      ##
      # :method: get_element_type
      #
      # Odpowiednik c10::RRefType::getElementType.
    end

    # Interfejs c10::ScalarTypeType.
    class ScalarTypeType
      ##
      # :singleton-method: get
      #
      # Odpowiednik c10::ScalarTypeType::get.
    end

    # Interfejs c10::StorageType.
    class StorageType
      ##
      # :singleton-method: get
      #
      # Odpowiednik c10::StorageType::get.
    end

    # Interfejs c10::StreamObjType.
    class StreamObjType
      ##
      # :singleton-method: get
      #
      # Odpowiednik c10::StreamObjType::get.
    end

    # Interfejs c10::StringType.
    class StringType
      ##
      # :singleton-method: get
      #
      # Odpowiednik c10::StringType::get.
    end

    # Interfejs c10::SymBoolType.
    class SymBoolType
      ##
      # :singleton-method: get
      #
      # Odpowiednik c10::SymBoolType::get.
    end

    # Interfejs c10::SymFloatType.
    class SymFloatType
      ##
      # :singleton-method: get
      #
      # Odpowiednik c10::SymFloatType::get.
    end

    # Interfejs c10::SymIntType.
    class SymIntType
      ##
      # :singleton-method: get
      #
      # Odpowiednik c10::SymIntType::get.
    end

    # Interfejs c10::TensorType.
    class TensorType
      ##
      # :singleton-method: create
      #
      # Odpowiednik c10::TensorType::create.

      ##
      # :singleton-method: get
      #
      # Odpowiednik c10::TensorType::get.

      ##
      # :method: dim
      #
      # Odpowiednik c10::TensorType::dim.

      ##
      # :method: numel
      #
      # Odpowiednik c10::TensorType::numel.

      ##
      # :method: device
      #
      # Odpowiednik c10::TensorType::device.

      ##
      # :method: is_complete
      #
      # Odpowiednik c10::TensorType::isComplete.

      ##
      # :method: is_inferred_type
      #
      # Odpowiednik c10::TensorType::isInferredType.

      ##
      # :method: is_summarized
      #
      # Odpowiednik c10::TensorType::isSummarized.

      ##
      # :method: undefined
      #
      # Odpowiednik c10::TensorType::undefined.

      ##
      # :method: with_device
      #
      # Odpowiednik c10::TensorType::withDevice.

      ##
      # :method: with_scalar_type
      #
      # Odpowiednik c10::TensorType::withScalarType.

      ##
      # :method: with_requires_grad
      #
      # Odpowiednik c10::TensorType::withRequiresGrad.

      ##
      # :method: match_tensor
      #
      # Odpowiednik c10::TensorType::matchTensor.
    end

    # Interfejs c10::TupleType.
    class TupleType
      ##
      # :singleton-method: create
      #
      # Odpowiednik c10::TupleType::create.

      ##
      # :method: elements
      #
      # Odpowiednik c10::TupleType::elements.
    end

    # Deskryptor typu c10.
    class Type
      ##
      # :method: kind
      #
      # Odpowiednik c10::Type::kind.

      ##
      # :method: str
      #
      # Odpowiednik c10::Type::str.

      ##
      # :method: repr_str
      #
      # Odpowiednik c10::Type::repr_str.

      ##
      # :method: annotation_str
      #
      # Odpowiednik c10::Type::annotation_str.

      ##
      # :method: is_union_type
      #
      # Odpowiednik c10::Type::isUnionType.

      ##
      # :method: is_module
      #
      # Odpowiednik c10::Type::is_module.

      ##
      # :method: requires_grad
      #
      # Odpowiednik c10::Type::requires_grad.

      ##
      # :method: has_free_variables
      #
      # Odpowiednik c10::Type::hasFreeVariables.

      ##
      # :method: contained_type_size
      #
      # Odpowiednik c10::Type::containedTypeSize.

      ##
      # :method: contained_types
      #
      # Odpowiednik c10::Type::containedTypes.

      ##
      # :method: contained_type
      #
      # Odpowiednik c10::Type::containedType.

      ##
      # :method: is_subtype_of
      #
      # Odpowiednik c10::Type::isSubtypeOf.

      ##
      # :method: with_contained
      #
      # Odpowiednik c10::Type::withContained.

      ##
      # :method: equals
      #
      # Odpowiednik c10::Type::equals.

      ##
      # :method: ==
      #
      # Odpowiednik c10::Type::operator==.
    end

    # Interfejs c10::UnionType.
    class UnionType
      ##
      # :singleton-method: create
      #
      # Odpowiednik c10::UnionType::create.

      ##
      # :method: get_types
      #
      # Odpowiednik c10::UnionType::getTypes.

      ##
      # :method: can_hold_type
      #
      # Odpowiednik c10::UnionType::canHoldType.

      ##
      # :method: to_optional
      #
      # Odpowiednik c10::UnionType::toOptional.
    end

    # Interfejs c10::VarType.
    class VarType
      ##
      # :singleton-method: create
      #
      # Odpowiednik c10::VarType::create.

      ##
      # :method: name
      #
      # Odpowiednik c10::VarType::name.
    end
  end
end
