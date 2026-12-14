# frozen_string_literal: true

# Typy wartości LibTorch.
# rubocop:disable-next Lint/EmptyClass
module RbTorchAI
  # Opcje fabryk tensorów. Ustawienie pola zwraca nowy obiekt.
  class TensorOptions
    ##
    # :singleton-method: new
    #
    # Przyjmuje opcjonalny symbol dtype.

    ##
    # :method: memory_format
    #
    # Odpowiednik c10::TensorOptions::memory_format.

    ##
    # :method: memory_format_opt
    #
    # Odpowiednik c10::TensorOptions::memory_format_opt.

    ##
    # :method: has_memory_format
    #
    # Odpowiednik c10::TensorOptions::has_memory_format.

    ##
    # :method: merge_memory_format
    #
    # Odpowiednik c10::TensorOptions::merge_memory_format.

    ##
    # :method: type_equal
    #
    # Odpowiednik c10::TensorOptions::type_equal.

    ##
    # :method: backend
    #
    # Odpowiednik c10::TensorOptions::backend.

    ##
    # :method: compute_dispatch_key
    #
    # Odpowiednik c10::TensorOptions::computeDispatchKey.

    ##
    # :method: device_index
    #
    # Odpowiednik c10::TensorOptions::device_index.

    ##
    # :method: is_sparse
    #
    # Odpowiednik c10::TensorOptions::is_sparse.

    ##
    # :method: is_sparse_csr
    #
    # Odpowiednik c10::TensorOptions::is_sparse_csr.

    ##
    # :method: is_sparse_compressed
    #
    # Odpowiednik c10::TensorOptions::is_sparse_compressed.

    ##
    # :method: merge_in
    #
    # Zwraca nowe opcje z nadpisanymi polami.

    ##
    # :method: device
    #
    # Odpowiednik c10::TensorOptions::device.

    ##
    # :method: has_device
    #
    # Odpowiednik c10::TensorOptions::has_device.

    ##
    # :method: device_opt
    #
    # Odpowiednik c10::TensorOptions::device_opt.

    ##
    # :method: dtype
    #
    # Odpowiednik c10::TensorOptions::dtype.

    ##
    # :method: has_dtype
    #
    # Odpowiednik c10::TensorOptions::has_dtype.

    ##
    # :method: dtype_opt
    #
    # Odpowiednik c10::TensorOptions::dtype_opt.

    ##
    # :method: layout
    #
    # Odpowiednik c10::TensorOptions::layout.

    ##
    # :method: has_layout
    #
    # Odpowiednik c10::TensorOptions::has_layout.

    ##
    # :method: layout_opt
    #
    # Odpowiednik c10::TensorOptions::layout_opt.

    ##
    # :method: requires_grad
    #
    # Odpowiednik c10::TensorOptions::requires_grad.

    ##
    # :method: has_requires_grad
    #
    # Odpowiednik c10::TensorOptions::has_requires_grad.

    ##
    # :method: requires_grad_opt
    #
    # Odpowiednik c10::TensorOptions::requires_grad_opt.

    ##
    # :method: pinned_memory
    #
    # Odpowiednik c10::TensorOptions::pinned_memory.

    ##
    # :method: has_pinned_memory
    #
    # Odpowiednik c10::TensorOptions::has_pinned_memory.

    ##
    # :method: pinned_memory_opt
    #
    # Odpowiednik c10::TensorOptions::pinned_memory_opt.
  end

  # Konwersje skalarów LibTorch.
  class Scalar
    ##
    # :method: to_byte
    #
    # Odpowiednik c10::Scalar::toByte.

    ##
    # :method: to_char
    #
    # Odpowiednik c10::Scalar::toChar.

    ##
    # :method: to_short
    #
    # Odpowiednik c10::Scalar::toShort.

    ##
    # :method: to_int
    #
    # Odpowiednik c10::Scalar::toInt.

    ##
    # :method: to_uint16
    #
    # Odpowiednik c10::Scalar::toUInt16.

    ##
    # :method: to_uint32
    #
    # Odpowiednik c10::Scalar::toUInt32.

    ##
    # :method: to_uint64
    #
    # Odpowiednik c10::Scalar::toUInt64.

    ##
    # :method: to_float
    #
    # Odpowiednik c10::Scalar::toFloat.

    ##
    # :method: to_half
    #
    # Odpowiednik c10::Scalar::toHalf.

    ##
    # :method: to_bfloat16
    #
    # Odpowiednik c10::Scalar::toBFloat16.

    ##
    # :method: to_float8_e4m3fn
    #
    # Odpowiednik c10::Scalar::toFloat8_e4m3fn.

    ##
    # :method: to_float8_e4m3fnuz
    #
    # Odpowiednik c10::Scalar::toFloat8_e4m3fnuz.

    ##
    # :method: to_float8_e5m2
    #
    # Odpowiednik c10::Scalar::toFloat8_e5m2.

    ##
    # :method: to_float8_e5m2fnuz
    #
    # Odpowiednik c10::Scalar::toFloat8_e5m2fnuz.

    ##
    # :method: to_float8_e8m0fnu
    #
    # Odpowiednik c10::Scalar::toFloat8_e8m0fnu.

    ##
    # :method: is_sym_int
    #
    # Odpowiednik c10::Scalar::isSymInt.

    ##
    # :method: to_sym_int
    #
    # Odpowiednik c10::Scalar::toSymInt.

    ##
    # :method: is_sym_float
    #
    # Odpowiednik c10::Scalar::isSymFloat.

    ##
    # :method: to_sym_float
    #
    # Odpowiednik c10::Scalar::toSymFloat.

    ##
    # :method: is_sym_bool
    #
    # Odpowiednik c10::Scalar::isSymBool.

    ##
    # :method: to_sym_bool
    #
    # Odpowiednik c10::Scalar::toSymBool.

    ##
    # :method: to_complex_float
    #
    # Odpowiednik c10::Scalar::toComplexFloat.

    ##
    # :method: to_complex_half
    #
    # Odpowiednik c10::Scalar::toComplexHalf.

    ##
    # :method: type
    #
    # Odpowiednik c10::Scalar::type.

    ##
    # :method: is_boolean
    #
    # Odpowiednik c10::Scalar::isBoolean.

    ##
    # :method: is_complex
    #
    # Odpowiednik c10::Scalar::isComplex.

    ##
    # :method: is_symbolic
    #
    # Odpowiednik c10::Scalar::isSymbolic.

    ##
    # :method: to_bool
    #
    # Odpowiednik c10::Scalar::toBool.

    ##
    # :method: to_long
    #
    # Odpowiednik c10::Scalar::toLong.

    ##
    # :method: to_double
    #
    # Odpowiednik c10::Scalar::toDouble.

    ##
    # :method: to_complex_double
    #
    # Odpowiednik c10::Scalar::toComplexDouble.

    ##
    # :method: conj
    #
    # Odpowiednik c10::Scalar::conj.

    ##
    # :method: log
    #
    # Odpowiednik c10::Scalar::log.

    ##
    # :method: -@
    #
    # Odpowiednik c10::Scalar::operator-.
  end

  # Wartości c10.
  module C10
    # Węzeł symboliczny c10. Brak wartości opcjonalnej daje nil.
    class SymNodeImpl
      ##
      # :method: str
      #
      # Odpowiednik c10::SymNodeImpl::str.

      ##
      # :method: constant_int
      #
      # Odpowiednik c10::SymNodeImpl::constant_int.

      ##
      # :method: constant_bool
      #
      # Odpowiednik c10::SymNodeImpl::constant_bool.

      ##
      # :method: nested_int
      #
      # Odpowiednik c10::SymNodeImpl::nested_int.

      ##
      # :method: nested_int_coeff
      #
      # Odpowiednik c10::SymNodeImpl::nested_int_coeff.

      ##
      # :method: is_bool
      #
      # Odpowiednik c10::SymNodeImpl::is_bool.

      ##
      # :method: is_int
      #
      # Odpowiednik c10::SymNodeImpl::is_int.

      ##
      # :method: is_float
      #
      # Odpowiednik c10::SymNodeImpl::is_float.

      ##
      # :method: is_nested_int
      #
      # Odpowiednik c10::SymNodeImpl::is_nested_int.

      ##
      # :method: is_constant
      #
      # Odpowiednik c10::SymNodeImpl::is_constant.

      ##
      # :method: is_symbolic
      #
      # Odpowiednik c10::SymNodeImpl::is_symbolic.

      ##
      # :method: has_hint
      #
      # Odpowiednik c10::SymNodeImpl::has_hint.
    end

    # Stały węzeł liczbowy albo logiczny.
    class ConstantSymNodeImpl
      ##
      # :singleton-method: new
      #
      # Przyjmuje Integer lub wartość logiczną.
    end

    # Nieregularny wymiar tensora.
    class NestedIntSymNodeImpl
      ##
      # :singleton-method: new
      #
      # Przyjmuje identyfikator i dodatni współczynnik wymiaru.

      ##
      # :method: wrap_int
      #
      # Odpowiednik c10::NestedIntSymNodeImpl::wrap_int.
    end

    # Wartość JIT. Odczyt niezgodnego typu zgłasza TypeError.
    class IValue
      ##
      # :singleton-method: new
      #
      # Przyjmuje nil, skalar, String, tensor, zasób c10, Array, Hash albo IValue.

      ##
      # :method: is_await
      #
      # Odpowiednik c10::IValue::isAwait.

      ##
      # :method: is_blob
      #
      # Odpowiednik c10::IValue::isBlob.

      ##
      # :method: is_capsule
      #
      # Odpowiednik c10::IValue::isCapsule.

      ##
      # :method: is_custom_class
      #
      # Odpowiednik c10::IValue::isCustomClass.

      ##
      # :method: is_enum
      #
      # Odpowiednik c10::IValue::isEnum.

      ##
      # :method: is_future
      #
      # Odpowiednik c10::IValue::isFuture.

      ##
      # :method: is_module
      #
      # Odpowiednik c10::IValue::isModule.

      ##
      # :method: is_object
      #
      # Odpowiednik c10::IValue::isObject.

      ##
      # :method: is_ptr_type
      #
      # Odpowiednik c10::IValue::isPtrType.

      ##
      # :method: is_py_object
      #
      # Odpowiednik c10::IValue::isPyObject.

      ##
      # :method: is_quantizer
      #
      # Odpowiednik c10::IValue::isQuantizer.

      ##
      # :method: is_r_ref
      #
      # Odpowiednik c10::IValue::isRRef.

      ##
      # :method: is_sym_int
      #
      # Odpowiednik c10::IValue::isSymInt.

      ##
      # :method: is_sym_float
      #
      # Odpowiednik c10::IValue::isSymFloat.

      ##
      # :method: is_sym_bool
      #
      # Odpowiednik c10::IValue::isSymBool.

      ##
      # :method: is_sym_int_list
      #
      # Odpowiednik c10::IValue::isSymIntList.

      ##
      # :method: is_optional_tensor_list
      #
      # Odpowiednik c10::IValue::isOptionalTensorList.

      ##
      # :method: to_scalar
      #
      # Odpowiednik c10::IValue::toScalar.

      ##
      # :method: to_none
      #
      # Odpowiednik c10::IValue::toNone.

      ##
      # :method: to_sym_int
      #
      # Odpowiednik c10::IValue::toSymInt.

      ##
      # :method: to_sym_bool
      #
      # Odpowiednik c10::IValue::toSymBool.

      ##
      # :method: to_sym_float
      #
      # Odpowiednik c10::IValue::toSymFloat.

      ##
      # :method: to_optional_string_ref
      #
      # Odpowiednik c10::IValue::toOptionalStringRef.

      ##
      # :method: to_string_ref
      #
      # Odpowiednik c10::IValue::toStringRef.

      ##
      # :method: to_string_view
      #
      # Odpowiednik c10::IValue::toStringView.

      ##
      # :method: to_list_ref
      #
      # Odpowiednik c10::IValue::toListRef.

      ##
      # :method: to_tuple_ref
      #
      # Odpowiednik c10::IValue::toTupleRef.

      ##
      # :method: to_optional_tensor_list
      #
      # Odpowiednik c10::IValue::toOptionalTensorList.

      ##
      # :method: to_sym_int_list
      #
      # Odpowiednik c10::IValue::toSymIntList.

      ##
      # :method: to_dim_vector
      #
      # Odpowiednik c10::IValue::toDimVector.

      ##
      # :method: to_int_vector
      #
      # Odpowiednik c10::IValue::toIntVector.

      ##
      # :method: to_double_vector
      #
      # Odpowiednik c10::IValue::toDoubleVector.

      ##
      # :method: to_tensor_vector
      #
      # Odpowiednik c10::IValue::toTensorVector.

      ##
      # :method: to_complex_double_vector
      #
      # Odpowiednik c10::IValue::toComplexDoubleVector.

      ##
      # :method: to_optional_tensor_vector
      #
      # Odpowiednik c10::IValue::toOptionalTensorVector.

      ##
      # :method: to_sym_int_vector
      #
      # Odpowiednik c10::IValue::toSymIntVector.

      ##
      # :method: tag_kind
      #
      # Odpowiednik c10::IValue::tagKind.

      ##
      # :method: is_none
      #
      # Odpowiednik c10::IValue::isNone.

      ##
      # :method: is_scalar
      #
      # Odpowiednik c10::IValue::isScalar.

      ##
      # :method: is_alias_of
      #
      # Odpowiednik c10::IValue::isAliasOf.

      ##
      # :method: is_same_identity
      #
      # Odpowiednik c10::IValue::isSameIdentity.

      ##
      # :method: is_int
      #
      # Odpowiednik c10::IValue::isInt.

      ##
      # :method: to_int
      #
      # Odpowiednik c10::IValue::toInt.

      ##
      # :method: is_double
      #
      # Odpowiednik c10::IValue::isDouble.

      ##
      # :method: to_double
      #
      # Odpowiednik c10::IValue::toDouble.

      ##
      # :method: is_bool
      #
      # Odpowiednik c10::IValue::isBool.

      ##
      # :method: to_bool
      #
      # Odpowiednik c10::IValue::toBool.

      ##
      # :method: is_complex_double
      #
      # Odpowiednik c10::IValue::isComplexDouble.

      ##
      # :method: to_complex_double
      #
      # Odpowiednik c10::IValue::toComplexDouble.

      ##
      # :method: is_string
      #
      # Odpowiednik c10::IValue::isString.

      ##
      # :method: to_string
      #
      # Odpowiednik c10::IValue::toString.

      ##
      # :method: is_list
      #
      # Odpowiednik c10::IValue::isList.

      ##
      # :method: to_list
      #
      # Zwraca kopię listy jako tablicę.

      ##
      # :method: is_tuple
      #
      # Odpowiednik c10::IValue::isTuple.

      ##
      # :method: to_tuple
      #
      # Zwraca elementy krotki jako tablicę.

      ##
      # :method: is_generic_dict
      #
      # Odpowiednik c10::IValue::isGenericDict.

      ##
      # :method: to_generic_dict
      #
      # Zwraca Hash z rekurencyjnie rozpakowanymi elementami.

      ##
      # :method: is_tensor
      #
      # Odpowiednik c10::IValue::isTensor.

      ##
      # :method: to_tensor
      #
      # Odpowiednik c10::IValue::toTensor.

      ##
      # :method: is_storage
      #
      # Odpowiednik c10::IValue::isStorage.

      ##
      # :method: to_storage
      #
      # Odpowiednik c10::IValue::toStorage.

      ##
      # :method: is_generator
      #
      # Odpowiednik c10::IValue::isGenerator.

      ##
      # :method: to_generator
      #
      # Odpowiednik c10::IValue::toGenerator.

      ##
      # :method: is_device
      #
      # Odpowiednik c10::IValue::isDevice.

      ##
      # :method: to_device
      #
      # Odpowiednik c10::IValue::toDevice.

      ##
      # :method: is_stream
      #
      # Odpowiednik c10::IValue::isStream.

      ##
      # :method: to_stream
      #
      # Odpowiednik c10::IValue::toStream.

      ##
      # :method: is_int_list
      #
      # Odpowiednik c10::IValue::isIntList.

      ##
      # :method: to_int_list
      #
      # Odpowiednik c10::IValue::toIntList.

      ##
      # :method: is_bool_list
      #
      # Odpowiednik c10::IValue::isBoolList.

      ##
      # :method: to_bool_list
      #
      # Odpowiednik c10::IValue::toBoolList.

      ##
      # :method: is_double_list
      #
      # Odpowiednik c10::IValue::isDoubleList.

      ##
      # :method: to_double_list
      #
      # Odpowiednik c10::IValue::toDoubleList.

      ##
      # :method: is_tensor_list
      #
      # Odpowiednik c10::IValue::isTensorList.

      ##
      # :method: to_tensor_list
      #
      # Odpowiednik c10::IValue::toTensorList.

      ##
      # :method: is_complex_double_list
      #
      # Odpowiednik c10::IValue::isComplexDoubleList.

      ##
      # :method: to_complex_double_list
      #
      # Odpowiednik c10::IValue::toComplexDoubleList.
    end

    # Krotka o ustalonej liczbie elementów.
    class Tuple
      ##
      # :singleton-method: create
      #
      # Tworzy IValue z krotką z podanej tablicy.
    end

    # Wartość SymInt.
    class SymInt
      ##
      # :method: min
      #
      # Odpowiednik c10::SymInt::min.

      ##
      # :method: max
      #
      # Odpowiednik c10::SymInt::max.

      ##
      # :method: is_same
      #
      # Odpowiednik c10::SymInt::is_same.

      ##
      # :singleton-method: new
      #
      # Przyjmuje wartość Ruby lub węzeł zgodnego typu.

      ##
      # :method: to_sym_node
      #
      # Odpowiednik c10::SymInt::toSymNode.

      ##
      # :method: is_heap_allocated
      #
      # Odpowiednik c10::SymInt::is_heap_allocated.

      ##
      # :method: maybe_as_int
      #
      # Odpowiednik c10::SymInt::maybe_as_int.

      ##
      # :method: expect_int
      #
      # Odpowiednik c10::SymInt::expect_int.

      ##
      # :method: has_hint
      #
      # Odpowiednik c10::SymInt::has_hint.

      ##
      # :method: is_symbolic
      #
      # Odpowiednik c10::SymInt::is_symbolic.

      ##
      # :method: sym_eq
      #
      # Odpowiednik c10::SymInt::sym_eq.

      ##
      # :method: sym_ne
      #
      # Odpowiednik c10::SymInt::sym_ne.

      ##
      # :method: sym_lt
      #
      # Odpowiednik c10::SymInt::sym_lt.

      ##
      # :method: sym_le
      #
      # Odpowiednik c10::SymInt::sym_le.

      ##
      # :method: sym_gt
      #
      # Odpowiednik c10::SymInt::sym_gt.

      ##
      # :method: sym_ge
      #
      # Odpowiednik c10::SymInt::sym_ge.
    end

    # Wartość SymFloat.
    class SymFloat
      ##
      # :method: min
      #
      # Odpowiednik c10::SymFloat::min.

      ##
      # :method: max
      #
      # Odpowiednik c10::SymFloat::max.

      ##
      # :method: +
      #
      # Odpowiednik c10::SymFloat::operator+.

      ##
      # :method: -
      #
      # Odpowiednik c10::SymFloat::operator-.

      ##
      # :method: *
      #
      # Odpowiednik c10::SymFloat::operator*.

      ##
      # :method: /
      #
      # Odpowiednik c10::SymFloat::operator/.

      ##
      # :method: sqrt
      #
      # Odpowiednik c10::SymFloat::sqrt.

      ##
      # :singleton-method: new
      #
      # Przyjmuje wartość Ruby lub węzeł zgodnego typu.

      ##
      # :method: expect_float
      #
      # Odpowiednik c10::SymFloat::expect_float.

      ##
      # :method: has_hint
      #
      # Odpowiednik c10::SymFloat::has_hint.

      ##
      # :method: is_symbolic
      #
      # Odpowiednik c10::SymFloat::is_symbolic.

      ##
      # :method: sym_eq
      #
      # Odpowiednik c10::SymFloat::sym_eq.

      ##
      # :method: sym_ne
      #
      # Odpowiednik c10::SymFloat::sym_ne.

      ##
      # :method: sym_lt
      #
      # Odpowiednik c10::SymFloat::sym_lt.

      ##
      # :method: sym_le
      #
      # Odpowiednik c10::SymFloat::sym_le.

      ##
      # :method: sym_gt
      #
      # Odpowiednik c10::SymFloat::sym_gt.

      ##
      # :method: sym_ge
      #
      # Odpowiednik c10::SymFloat::sym_ge.
    end

    # Wartość SymBool.
    class SymBool
      ##
      # :singleton-method: new
      #
      # Przyjmuje wartość Ruby lub węzeł zgodnego typu.

      ##
      # :method: to_sym_node_impl
      #
      # Odpowiednik c10::SymBool::toSymNodeImpl.

      ##
      # :method: is_heap_allocated
      #
      # Odpowiednik c10::SymBool::is_heap_allocated.

      ##
      # :method: maybe_as_bool
      #
      # Odpowiednik c10::SymBool::maybe_as_bool.

      ##
      # :method: expect_bool
      #
      # Odpowiednik c10::SymBool::expect_bool.

      ##
      # :method: has_hint
      #
      # Odpowiednik c10::SymBool::has_hint.

      ##
      # :method: sym_and
      #
      # Odpowiednik c10::SymBool::sym_and.

      ##
      # :method: sym_or
      #
      # Odpowiednik c10::SymBool::sym_or.

      ##
      # :method: sym_not
      #
      # Odpowiednik c10::SymBool::sym_not.
    end

    # Współdzielona pamięć tensora.
    class Storage
      ##
      # :method: sym_nbytes
      #
      # Odpowiednik c10::Storage::sym_nbytes.

      ##
      # :method: use_count
      #
      # Odpowiednik c10::Storage::use_count.
    end
  end

  # Interfejs Stable.
  module Stable
    # Generator ATen.
    class Generator
      ##
      # :method: device
      #
      # Urządzenie generatora.
    end
  end
end
