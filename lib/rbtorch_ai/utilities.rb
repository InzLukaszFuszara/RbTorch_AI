# frozen_string_literal: true

# Generowane przez tools/c10_matches.py.
module RbTorchAI
  module C10
    # Interfejs AliasInfo w LibTorch.
    class AliasInfo
      ##
      # :method: ==
      #
      # Odpowiednik c10::operator==.

      ##
      # :method: to_s
      #
      # Odpowiednik c10::operator<<.
    end

    # Interfejs Argument w LibTorch.
    class Argument
      ##
      # :method: !=
      #
      # Odpowiednik c10::operator!=.

      ##
      # :method: ==
      #
      # Odpowiednik c10::operator==.

      ##
      # :method: to_s
      #
      # Odpowiednik c10::operator<<.
    end

    # Kopia stanu wątku. Zmiany wprowadza set_tls_state. Przywracaj poprzedni stan w ensure.
    class AutogradState
      ##
      # :method: get_fw_grad_mode
      #
      # Odpowiednik c10::AutogradState::get_fw_grad_mode.

      ##
      # :method: get_grad_mode
      #
      # Odpowiednik c10::AutogradState::get_grad_mode.

      ##
      # :method: get_inference_mode
      #
      # Odpowiednik c10::AutogradState::get_inference_mode.

      ##
      # :method: get_multithreading_enabled
      #
      # Odpowiednik c10::AutogradState::get_multithreading_enabled.

      ##
      # :method: get_view_replay_enabled
      #
      # Odpowiednik c10::AutogradState::get_view_replay_enabled.

      ##
      # :method: set_fw_grad_mode
      #
      # Odpowiednik c10::AutogradState::set_fw_grad_mode.

      ##
      # :method: set_grad_mode
      #
      # Odpowiednik c10::AutogradState::set_grad_mode.

      ##
      # :method: set_inference_mode
      #
      # Odpowiednik c10::AutogradState::set_inference_mode.

      ##
      # :method: set_multithreading_enabled
      #
      # Odpowiednik c10::AutogradState::set_multithreading_enabled.

      ##
      # :method: set_view_replay_enabled
      #
      # Odpowiednik c10::AutogradState::set_view_replay_enabled.

      ##
      # :singleton-method: get_tls_state
      #
      # Odpowiednik c10::AutogradState::get_tls_state.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::AutogradState::AutogradState.

      ##
      # :singleton-method: set_tls_state
      #
      # Odpowiednik c10::AutogradState::set_tls_state.
    end

    # Przyjmuje deskryptor typu. mark_completed i set_args wymagają wartości IValue.
    class Await
      ##
      # :method: args
      #
      # Odpowiednik c10::Await::args.

      ##
      # :method: completed
      #
      # Odpowiednik c10::Await::completed.

      ##
      # :method: element_type
      #
      # Odpowiednik c10::Await::elementType.

      ##
      # :method: mark_completed
      #
      # Odpowiednik c10::Await::markCompleted.

      ##
      # :method: set_args
      #
      # Odpowiednik c10::Await::setArgs.

      ##
      # :method: type
      #
      # Odpowiednik c10::Await::type.

      ##
      # :method: value
      #
      # Odpowiednik c10::Await::value.

      ##
      # :method: wait
      #
      # Odpowiednik c10::Await::wait.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::make_intrusive<c10::ivalue::Await>.
    end

    # Interfejs BFloat16 w LibTorch.
    class BFloat16
      ##
      # :method: to_s
      #
      # Odpowiednik c10::operator<<.
    end

    # Zbiór bitów o stałej szerokości. Iteracja używa kopii.
    class Bitset
      ##
      # :method: assign
      #
      # Odpowiednik c10::utils::bitset::operator=.

      ##
      # :method: for_each_set_bit
      #
      # Odpowiednik c10::utils::bitset::for_each_set_bit.

      ##
      # :method: get
      #
      # Odpowiednik c10::utils::bitset::get.

      ##
      # :method: is_entirely_unset
      #
      # Odpowiednik c10::utils::bitset::is_entirely_unset.

      ##
      # :method: set
      #
      # Odpowiednik c10::utils::bitset::set.

      ##
      # :method: unset
      #
      # Odpowiednik c10::utils::bitset::unset.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::utils::bitset::bitset.

      ##
      # :singleton-method: num_bits
      #
      # Odpowiednik c10::utils::bitset::NUM_BITS.
    end

    # Liczba c10::complex<double>. real i imag przyjmują opcjonalną nową wartość.
    class Complex
      ##
      # :method: !=
      #
      # Odpowiednik c10::operator!=.

      ##
      # :method: *
      #
      # Odpowiednik c10::operator*.

      ##
      # :method: +
      #
      # Odpowiednik c10::operator+.

      ##
      # :method: +@
      #
      # Odpowiednik c10::operator+.

      ##
      # :method: -
      #
      # Odpowiednik c10::operator-.

      ##
      # :method: -@
      #
      # Odpowiednik c10::operator-.

      ##
      # :method: /
      #
      # Odpowiednik c10::operator/.

      ##
      # :method: ==
      #
      # Odpowiednik c10::operator==.

      ##
      # :method: add!
      #
      # Odpowiednik c10::complex::operator+=.

      ##
      # :method: assign
      #
      # Odpowiednik c10::complex::operator=.

      ##
      # :method: div!
      #
      # Odpowiednik c10::complex::operator/=.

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
      # :method: to_bool
      #
      # Odpowiednik c10::complex::operator bool.

      ##
      # :method: to_c
      #
      # Odpowiednik c10::complex::operator complex.

      ##
      # :method: to_s
      #
      # Odpowiednik c10::operator<<.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::complex::complex<T>.
    end

    # Interfejs Dict w LibTorch.
    class Dict
      ##
      # :method: !=
      #
      # Odpowiednik c10::operator!=.

      ##
      # :method: ==
      #
      # Odpowiednik c10::operator==.
    end

    # Interfejs DispatchKeySet w LibTorch.
    class DispatchKeySet
      ##
      # :method: to_s
      #
      # Odpowiednik c10::operator<<.
    end

    # Interfejs DynamicType w LibTorch.
    class DynamicType
      ##
      # :method: dynamic_kind
      #
      # Odpowiednik c10::DynamicType::dynamicKind.

      ##
      # :method: fallback
      #
      # Odpowiednik c10::DynamicType::fallback.

      ##
      # :method: name
      #
      # Odpowiednik c10::DynamicType::name.

      ##
      # :method: tag
      #
      # Odpowiednik c10::DynamicType::tag.

      ##
      # :singleton-method: create
      #
      # Odpowiednik c10::DynamicType::create.
    end

    # Argumentem jest nazwa typu, np. :IntType. get_base_type wymaga typu bazowego.
    module DynamicTypeTrait
      ##
      # :singleton-method: get_base_type
      #
      # Odpowiednik c10::DynamicTypeTrait::getBaseType.

      ##
      # :singleton-method: tag_value
      #
      # Odpowiednik c10::DynamicTypeTrait::tagValue.
    end

    # Interfejs Float8E4M3FN w LibTorch.
    class Float8E4M3FN
      ##
      # :method: to_s
      #
      # Odpowiednik c10::operator<<.
    end

    # Interfejs Float8E4M3FNUZ w LibTorch.
    class Float8E4M3FNUZ
      ##
      # :method: to_s
      #
      # Odpowiednik c10::operator<<.
    end

    # Interfejs Float8E5M2 w LibTorch.
    class Float8E5M2
      ##
      # :method: to_s
      #
      # Odpowiednik c10::operator<<.
    end

    # Interfejs Float8E5M2FNUZ w LibTorch.
    class Float8E5M2FNUZ
      ##
      # :method: to_s
      #
      # Odpowiednik c10::operator<<.
    end

    # Interfejs Float8E8M0FNU w LibTorch.
    class Float8E8M0FNU
      ##
      # :method: to_s
      #
      # Odpowiednik c10::operator<<.
    end

    # Interfejs FunctionSchema w LibTorch.
    class FunctionSchema
      ##
      # :method: !=
      #
      # Odpowiednik c10::operator!=.

      ##
      # :method: ==
      #
      # Odpowiednik c10::operator==.

      ##
      # :method: to_s
      #
      # Odpowiednik c10::operator<<.
    end

    # Interfejs Half w LibTorch.
    class Half
      ##
      # :method: to_s
      #
      # Odpowiednik c10::operator<<.
    end

    # Interfejs IValue w LibTorch.
    class IValue
      ##
      # :method: to_await
      #
      # Odpowiednik c10::IValue::toAwait.
    end

    # Operacje liczbowe LibTorch. Szablony bez jawnej szerokości używają słowa 64-bitowego.
    module LLVM
      ##
      # :singleton-method: absolute_difference
      #
      # Odpowiednik c10::llvm::AbsoluteDifference.

      ##
      # :singleton-method: align_down
      #
      # Odpowiednik c10::llvm::alignDown.

      ##
      # :singleton-method: align_to
      #
      # Odpowiednik c10::llvm::alignTo.

      ##
      # :singleton-method: bits_to_double
      #
      # Odpowiednik c10::llvm::BitsToDouble.

      ##
      # :singleton-method: bits_to_float
      #
      # Odpowiednik c10::llvm::BitsToFloat.

      ##
      # :singleton-method: count_leading_ones
      #
      # Odpowiednik c10::llvm::countLeadingOnes.

      ##
      # :singleton-method: count_leading_zeros
      #
      # Odpowiednik c10::llvm::countLeadingZeros.

      ##
      # :singleton-method: count_population
      #
      # Odpowiednik c10::llvm::countPopulation.

      ##
      # :singleton-method: count_trailing_ones
      #
      # Odpowiednik c10::llvm::countTrailingOnes.

      ##
      # :singleton-method: count_trailing_zeros
      #
      # Odpowiednik c10::llvm::countTrailingZeros.

      ##
      # :singleton-method: divide_ceil
      #
      # Odpowiednik c10::llvm::divideCeil.

      ##
      # :singleton-method: double_to_bits
      #
      # Odpowiednik c10::llvm::DoubleToBits.

      ##
      # :singleton-method: find_first_set
      #
      # Odpowiednik c10::llvm::findFirstSet.

      ##
      # :singleton-method: find_last_set
      #
      # Odpowiednik c10::llvm::findLastSet.

      ##
      # :singleton-method: float_to_bits
      #
      # Odpowiednik c10::llvm::FloatToBits.

      ##
      # :singleton-method: greatest_common_divisor64
      #
      # Odpowiednik c10::llvm::GreatestCommonDivisor64.

      ##
      # :singleton-method: hi_32
      #
      # Odpowiednik c10::llvm::Hi_32.

      ##
      # :singleton-method: is_int_n
      #
      # Odpowiednik c10::llvm::isIntN.

      ##
      # :singleton-method: is_mask_32
      #
      # Odpowiednik c10::llvm::isMask_32.

      ##
      # :singleton-method: is_mask_64
      #
      # Odpowiednik c10::llvm::isMask_64.

      ##
      # :singleton-method: is_power_of2_32
      #
      # Odpowiednik c10::llvm::isPowerOf2_32.

      ##
      # :singleton-method: is_power_of2_64
      #
      # Odpowiednik c10::llvm::isPowerOf2_64.

      ##
      # :singleton-method: is_shifted_mask_32
      #
      # Odpowiednik c10::llvm::isShiftedMask_32.

      ##
      # :singleton-method: is_shifted_mask_64
      #
      # Odpowiednik c10::llvm::isShiftedMask_64.

      ##
      # :singleton-method: is_uint_n
      #
      # Odpowiednik c10::llvm::isUIntN.

      ##
      # :singleton-method: lo_32
      #
      # Odpowiednik c10::llvm::Lo_32.

      ##
      # :singleton-method: log2
      #
      # Odpowiednik c10::llvm::Log2.

      ##
      # :singleton-method: log2_32
      #
      # Odpowiednik c10::llvm::Log2_32.

      ##
      # :singleton-method: log2_32_ceil
      #
      # Odpowiednik c10::llvm::Log2_32_Ceil.

      ##
      # :singleton-method: log2_64
      #
      # Odpowiednik c10::llvm::Log2_64.

      ##
      # :singleton-method: log2_64_ceil
      #
      # Odpowiednik c10::llvm::Log2_64_Ceil.

      ##
      # :singleton-method: make_64
      #
      # Odpowiednik c10::llvm::Make_64.

      ##
      # :singleton-method: mask_leading_ones
      #
      # Odpowiednik c10::llvm::maskLeadingOnes.

      ##
      # :singleton-method: mask_leading_zeros
      #
      # Odpowiednik c10::llvm::maskLeadingZeros.

      ##
      # :singleton-method: mask_trailing_ones
      #
      # Odpowiednik c10::llvm::maskTrailingOnes.

      ##
      # :singleton-method: mask_trailing_zeros
      #
      # Odpowiednik c10::llvm::maskTrailingZeros.

      ##
      # :singleton-method: max_int_n
      #
      # Odpowiednik c10::llvm::maxIntN.

      ##
      # :singleton-method: max_uint_n
      #
      # Odpowiednik c10::llvm::maxUIntN.

      ##
      # :singleton-method: min_align
      #
      # Odpowiednik c10::llvm::MinAlign.

      ##
      # :singleton-method: min_int_n
      #
      # Odpowiednik c10::llvm::minIntN.

      ##
      # :singleton-method: next_power_of2
      #
      # Odpowiednik c10::llvm::NextPowerOf2.

      ##
      # :singleton-method: offset_to_alignment
      #
      # Odpowiednik c10::llvm::OffsetToAlignment.

      ##
      # :singleton-method: power_of2_ceil
      #
      # Odpowiednik c10::llvm::PowerOf2Ceil.

      ##
      # :singleton-method: power_of2_floor
      #
      # Odpowiednik c10::llvm::PowerOf2Floor.

      ##
      # :singleton-method: reverse_bits
      #
      # Odpowiednik c10::llvm::reverseBits.

      ##
      # :singleton-method: saturating_add
      #
      # Odpowiednik c10::llvm::SaturatingAdd.

      ##
      # :singleton-method: saturating_multiply
      #
      # Odpowiednik c10::llvm::SaturatingMultiply.

      ##
      # :singleton-method: saturating_multiply_add
      #
      # Odpowiednik c10::llvm::SaturatingMultiplyAdd.

      ##
      # :singleton-method: sign_extend32
      #
      # Odpowiednik c10::llvm::SignExtend32.

      ##
      # :singleton-method: sign_extend64
      #
      # Odpowiednik c10::llvm::SignExtend64.
    end

    # Interfejs List w LibTorch.
    class List
      ##
      # :method: !=
      #
      # Odpowiednik c10::operator!=.

      ##
      # :method: ==
      #
      # Odpowiednik c10::operator==.
    end

    # Interfejs OperatorName w LibTorch.
    class OperatorName
      ##
      # :method: !=
      #
      # Odpowiednik c10::operator!=.

      ##
      # :method: ==
      #
      # Odpowiednik c10::operator==.

      ##
      # :method: to_s
      #
      # Odpowiednik c10::operator<<.
    end

    # Interfejs QualifiedName w LibTorch.
    class QualifiedName
      ##
      # :method: !=
      #
      # Odpowiednik c10::QualifiedName::operator!=.

      ##
      # :method: ==
      #
      # Odpowiednik c10::QualifiedName::operator==.

      ##
      # :method: atoms
      #
      # Odpowiednik c10::QualifiedName::atoms.

      ##
      # :method: is_prefix_of
      #
      # Odpowiednik c10::QualifiedName::isPrefixOf.

      ##
      # :method: name
      #
      # Odpowiednik c10::QualifiedName::name.

      ##
      # :method: prefix
      #
      # Odpowiednik c10::QualifiedName::prefix.

      ##
      # :method: qualified_name
      #
      # Odpowiednik c10::QualifiedName::qualifiedName.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::QualifiedName::QualifiedName.
    end

    # Interfejs ShapeSymbol w LibTorch.
    class ShapeSymbol
      ##
      # :method: <
      #
      # Odpowiednik c10::ShapeSymbol::operator<.

      ##
      # :method: ==
      #
      # Odpowiednik c10::ShapeSymbol::operator==.

      ##
      # :method: is_static
      #
      # Odpowiednik c10::ShapeSymbol::is_static.

      ##
      # :method: static_size
      #
      # Odpowiednik c10::ShapeSymbol::static_size.

      ##
      # :method: to_s
      #
      # Odpowiednik c10::operator<<.

      ##
      # :method: value
      #
      # Odpowiednik c10::ShapeSymbol::value.

      ##
      # :singleton-method: from_static_size
      #
      # Odpowiednik c10::ShapeSymbol::fromStaticSize.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::ShapeSymbol::ShapeSymbol.

      ##
      # :singleton-method: new_symbol
      #
      # Odpowiednik c10::ShapeSymbol::newSymbol.
    end

    # Wektor int64_t. Pozycje iteratorów są indeksami. data zwraca kopię.
    class SmallVector
      ##
      # :method: !=
      #
      # Odpowiednik c10::SmallVectorImpl::operator!=.

      ##
      # :method: <
      #
      # Odpowiednik c10::SmallVectorImpl::operator<.

      ##
      # :method: ==
      #
      # Odpowiednik c10::SmallVectorImpl::operator==.

      ##
      # :method: []
      #
      # Odpowiednik c10::SmallVectorTemplateCommon::operator[].

      ##
      # :method: append
      #
      # Odpowiednik c10::SmallVectorImpl::append.

      ##
      # :method: assign
      #
      # Odpowiednik c10::SmallVectorImpl::operator=.

      ##
      # :method: at
      #
      # Odpowiednik c10::SmallVectorTemplateCommon::at.

      ##
      # :method: back
      #
      # Odpowiednik c10::SmallVectorTemplateCommon::back.

      ##
      # :method: capacity
      #
      # Odpowiednik c10::SmallVectorBase::capacity.

      ##
      # :method: capacity_in_bytes
      #
      # Odpowiednik c10::SmallVectorTemplateCommon::capacity_in_bytes.

      ##
      # :method: clear
      #
      # Odpowiednik c10::SmallVectorImpl::clear.

      ##
      # :method: data
      #
      # Odpowiednik c10::SmallVectorTemplateCommon::data.

      ##
      # :method: emplace_back
      #
      # Odpowiednik c10::SmallVectorImpl::emplace_back.

      ##
      # :method: empty
      #
      # Odpowiednik c10::SmallVectorBase::empty.

      ##
      # :method: erase
      #
      # Odpowiednik c10::SmallVectorImpl::erase.

      ##
      # :method: front
      #
      # Odpowiednik c10::SmallVectorTemplateCommon::front.

      ##
      # :method: insert
      #
      # Odpowiednik c10::SmallVectorImpl::insert.

      ##
      # :method: max_size
      #
      # Odpowiednik c10::SmallVectorTemplateCommon::max_size.

      ##
      # :method: pop_back
      #
      # Odpowiednik c10::SmallVectorTemplateBase::pop_back.

      ##
      # :method: pop_back_n
      #
      # Odpowiednik c10::SmallVectorImpl::pop_back_n.

      ##
      # :method: pop_back_val
      #
      # Odpowiednik c10::SmallVectorImpl::pop_back_val.

      ##
      # :method: push_back
      #
      # Odpowiednik c10::SmallVectorTemplateBase::push_back.

      ##
      # :method: reserve
      #
      # Odpowiednik c10::SmallVectorImpl::reserve.

      ##
      # :method: resize
      #
      # Odpowiednik c10::SmallVectorImpl::resize.

      ##
      # :method: size
      #
      # Odpowiednik c10::SmallVectorBase::size.

      ##
      # :method: size_in_bytes
      #
      # Odpowiednik c10::SmallVectorTemplateCommon::size_in_bytes.

      ##
      # :method: swap
      #
      # Odpowiednik c10::SmallVectorImpl::swap.

      ##
      # :method: to_s
      #
      # Odpowiednik c10::operator<<.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::SmallVector::SmallVector<T, N>.
    end

    # Widok bajtowy z własną kopią danych. Brak wyniku wyszukiwania daje nil.
    class StringView
      ##
      # :method: []
      #
      # Odpowiednik c10::basic_string_view::operator[].

      ##
      # :method: assign
      #
      # Odpowiednik c10::basic_string_view::operator=.

      ##
      # :method: at
      #
      # Odpowiednik c10::basic_string_view::at.

      ##
      # :method: back
      #
      # Odpowiednik c10::basic_string_view::back.

      ##
      # :method: compare
      #
      # Odpowiednik c10::basic_string_view::compare.

      ##
      # :method: data
      #
      # Odpowiednik c10::basic_string_view::data.

      ##
      # :method: empty
      #
      # Odpowiednik c10::basic_string_view::empty.

      ##
      # :method: ends_with
      #
      # Odpowiednik c10::basic_string_view::ends_with.

      ##
      # :method: find
      #
      # Odpowiednik c10::basic_string_view::find.

      ##
      # :method: find_first_not_of
      #
      # Odpowiednik c10::basic_string_view::find_first_not_of.

      ##
      # :method: find_first_of
      #
      # Odpowiednik c10::basic_string_view::find_first_of.

      ##
      # :method: find_last_not_of
      #
      # Odpowiednik c10::basic_string_view::find_last_not_of.

      ##
      # :method: find_last_of
      #
      # Odpowiednik c10::basic_string_view::find_last_of.

      ##
      # :method: front
      #
      # Odpowiednik c10::basic_string_view::front.

      ##
      # :method: length
      #
      # Odpowiednik c10::basic_string_view::length.

      ##
      # :method: max_size
      #
      # Odpowiednik c10::basic_string_view::max_size.

      ##
      # :method: remove_prefix
      #
      # Odpowiednik c10::basic_string_view::remove_prefix.

      ##
      # :method: remove_suffix
      #
      # Odpowiednik c10::basic_string_view::remove_suffix.

      ##
      # :method: rfind
      #
      # Odpowiednik c10::basic_string_view::rfind.

      ##
      # :method: size
      #
      # Odpowiednik c10::basic_string_view::size.

      ##
      # :method: starts_with
      #
      # Odpowiednik c10::basic_string_view::starts_with.

      ##
      # :method: substr
      #
      # Odpowiednik c10::basic_string_view::substr.

      ##
      # :method: swap
      #
      # Odpowiednik c10::basic_string_view::swap.

      ##
      # :method: to_s
      #
      # Odpowiednik c10::operator<<.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::basic_string_view::basic_string_view<CharT>.
    end

    # Interfejs SymBool w LibTorch.
    class SymBool
      ##
      # :method: to_s
      #
      # Odpowiednik c10::operator<<.
    end

    # Interfejs SymFloat w LibTorch.
    class SymFloat
      ##
      # :method: to_s
      #
      # Odpowiednik c10::operator<<.
    end

    # Interfejs SymInt w LibTorch.
    class SymInt
      ##
      # :method: to_s
      #
      # Odpowiednik c10::operator<<.
    end

    # Interfejs Symbol w LibTorch.
    class Symbol
      ##
      # :method: ==
      #
      # Odpowiednik c10::operator==.
    end

    # Brak rangi oznacza nil. W tablicy wymiarów nil tworzy nowy symbol.
    class SymbolicShape
      ##
      # :method: []
      #
      # Odpowiednik c10::SymbolicShape::operator[].

      ##
      # :method: at
      #
      # Odpowiednik c10::SymbolicShape::at.

      ##
      # :method: is_complete
      #
      # Odpowiednik c10::SymbolicShape::isComplete.

      ##
      # :method: merge
      #
      # Odpowiednik c10::SymbolicShape::merge.

      ##
      # :method: rank
      #
      # Odpowiednik c10::SymbolicShape::rank.

      ##
      # :method: sizes
      #
      # Odpowiednik c10::SymbolicShape::sizes.

      ##
      # :method: symbolic_dims
      #
      # Odpowiednik c10::SymbolicShape::symbolicDims.

      ##
      # :method: to_s
      #
      # Odpowiednik c10::operator<<.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::SymbolicShape::SymbolicShape.
    end

    # Interfejs TensorImpl w LibTorch.
    class TensorImpl
      ##
      # :method: _is_zerotensor
      #
      # Odpowiednik c10::TensorImpl::_is_zerotensor.

      ##
      # :method: dim_default
      #
      # Odpowiednik c10::TensorImpl::dim_default.

      ##
      # :method: is_contiguous_default
      #
      # Odpowiednik c10::TensorImpl::is_contiguous_default.

      ##
      # :method: is_non_overlapping_and_dense_default
      #
      # Odpowiednik c10::TensorImpl::is_non_overlapping_and_dense_default.

      ##
      # :method: is_python_dispatch
      #
      # Odpowiednik c10::TensorImpl::is_python_dispatch.

      ##
      # :method: is_strides_like
      #
      # Odpowiednik c10::TensorImpl::is_strides_like.

      ##
      # :method: is_strides_like_default
      #
      # Odpowiednik c10::TensorImpl::is_strides_like_default.

      ##
      # :method: numel_default
      #
      # Odpowiednik c10::TensorImpl::numel_default.

      ##
      # :method: sizes_default
      #
      # Odpowiednik c10::TensorImpl::sizes_default.

      ##
      # :method: storage_offset_default
      #
      # Odpowiednik c10::TensorImpl::storage_offset_default.

      ##
      # :method: strides_default
      #
      # Odpowiednik c10::TensorImpl::strides_default.

      ##
      # :method: sym_numel_default
      #
      # Odpowiednik c10::TensorImpl::sym_numel_default.

      ##
      # :method: sym_sizes_default
      #
      # Odpowiednik c10::TensorImpl::sym_sizes_default.

      ##
      # :method: sym_storage_offset_default
      #
      # Odpowiednik c10::TensorImpl::sym_storage_offset_default.

      ##
      # :method: sym_strides_default
      #
      # Odpowiednik c10::TensorImpl::sym_strides_default.
    end

    # Interfejs TensorType w LibTorch.
    class TensorType
      ##
      # :method: contiguous
      #
      # Odpowiednik c10::TensorType::contiguous.

      ##
      # :method: dimensioned_only
      #
      # Odpowiednik c10::TensorType::dimensionedOnly.

      ##
      # :method: requires_grad_opt
      #
      # Odpowiednik c10::TensorType::requiresGrad.

      ##
      # :method: sizes
      #
      # Odpowiednik c10::TensorType::sizes.

      ##
      # :method: strides
      #
      # Odpowiednik c10::TensorType::strides.

      ##
      # :method: symbolic_sizes
      #
      # Odpowiednik c10::TensorType::symbolic_sizes.

      ##
      # :method: with_dim
      #
      # Odpowiednik c10::TensorType::withDim.

      ##
      # :method: with_possibly_undefined
      #
      # Odpowiednik c10::TensorType::withPossiblyUndefined.

      ##
      # :method: with_symbolic_shapes
      #
      # Odpowiednik c10::TensorType::withSymbolicShapes.

      ##
      # :method: with_undefined
      #
      # Odpowiednik c10::TensorType::withUndefined.

      ##
      # :singleton-method: get_inferred
      #
      # Odpowiednik c10::TensorType::getInferred.
    end

    # Interfejs Type w LibTorch.
    class Type
      ##
      # :method: to_s
      #
      # Odpowiednik c10::operator<<.
    end

    # Kształt z opcjonalnymi wymiarami int64_t.
    class VaryingShape
      ##
      # :method: ==
      #
      # Odpowiednik c10::VaryingShape::operator==.

      ##
      # :method: []
      #
      # Odpowiednik c10::VaryingShape::operator[].

      ##
      # :method: concrete_sizes
      #
      # Odpowiednik c10::VaryingShape::concrete_sizes.

      ##
      # :method: is_complete
      #
      # Odpowiednik c10::VaryingShape::isComplete.

      ##
      # :method: merge
      #
      # Odpowiednik c10::VaryingShape::merge.

      ##
      # :method: size
      #
      # Odpowiednik c10::VaryingShape::size.

      ##
      # :method: sizes
      #
      # Odpowiednik c10::VaryingShape::sizes.

      ##
      # :method: to_s
      #
      # Odpowiednik c10::operator<<.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::VaryingShape::VaryingShape<T>.
    end

    # Po wygaśnięciu lock zwraca IValue zawierające None.
    class WeakIValue
      ##
      # :method: assign
      #
      # Odpowiednik c10::WeakIValue::operator=.

      ##
      # :method: hash
      #
      # Odpowiednik c10::WeakIValue::hash.

      ##
      # :method: is_same_identity
      #
      # Odpowiednik c10::WeakIValue::isSameIdentity.

      ##
      # :method: lock
      #
      # Odpowiednik c10::WeakIValue::lock.

      ##
      # :method: swap
      #
      # Odpowiednik c10::WeakIValue::swap.

      ##
      # :method: use_count
      #
      # Odpowiednik c10::WeakIValue::use_count.

      ##
      # :method: weak_use_count
      #
      # Odpowiednik c10::WeakIValue::weak_use_count.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::WeakIValue::WeakIValue.
    end
  end
end
