# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Wzorzec wygenerowany przez tools/utilities_reference.cpp.
class UtilitiesReferenceTest < Minitest::Test
  C = RbTorchAI::C10

  def test_reference
    skip 'Wymagany wynik C++' unless ENV.key?('UTILITIES_REFERENCE')

    values = vector_values + complex_values + other_values
    assert_equal ENV.fetch('UTILITIES_REFERENCE').split, values.map(&:to_s)
  end

  private

  def vector_values
    dims = C::SmallVector.new([9, 2, 6])
    dims.insert(1, 2, 7)
    [dims.size_in_bytes, dims[3]]
  end

  def complex_values
    number = C::Complex.new(3, -2)
    number.mul!(C::Complex.new(-4, 5))
    [number.real.to_i, number.imag.to_i]
  end

  def other_values
    [C::StringView.new('aab/c').find_first_not_of('a'.ord),
     C::QualifiedName.new('model.blocks.norm').prefix,
     C::LLVM.log2_64_ceil(257), C::LLVM.saturating_multiply_add(6, 9, 11)]
  end
end
