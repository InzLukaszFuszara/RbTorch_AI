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
    # Wartość JIT. Odczyt niezgodnego typu zgłasza TypeError.
    class IValue
      ##
      # :singleton-method: new
      #
      # Przyjmuje nil, skalar, String, tensor, zasób c10, Array, Hash albo IValue.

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

    # Konkretna wartość SymInt.
    class SymInt
      ##
      # :singleton-method: new
      #
      # Tworzy wartość stałą z argumentu Ruby.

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

    # Konkretna wartość SymFloat.
    class SymFloat
      ##
      # :singleton-method: new
      #
      # Tworzy wartość stałą z argumentu Ruby.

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

    # Konkretna wartość SymBool.
    class SymBool
      ##
      # :singleton-method: new
      #
      # Tworzy wartość stałą z argumentu Ruby.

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
