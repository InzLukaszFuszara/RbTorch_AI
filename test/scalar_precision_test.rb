# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Wzorzec liczbowy z tools/scalar_reference.cpp dla LibTorch 2.8.0.
class ScalarPrecisionTest < Minitest::Test
  Scalar = RbTorchAI::Scalar
  Core = RbTorchAI::C10
  FORMATS = %i[float half bfloat16 float8_e4m3fn float8_e4m3fnuz float8_e5m2 float8_e5m2fnuz float8_e8m0fnu].freeze

  def test_reference_precision
    number = Scalar.new(1.18751)
    actual = FORMATS.map { |type| number.public_send("to_#{type}") }
    assert_equal [1.1875100135803223, 1.1875, 1.1875, 1.25, 1.25, 1.25, 1.25, 1.0], actual
  end

  def test_signed_conversions
    { char: 127, short: 32_767, int: 2_147_483_647 }.each do |type, value|
      assert_equal value, Scalar.new(value).public_send("to_#{type}")
      assert_raises(RuntimeError) { Scalar.new(value + 1).public_send("to_#{type}") }
    end
  end

  def test_unsigned_conversions
    { byte: 255, uint16: 65_535, uint32: (2**32) - 1, uint64: (2**63) - 1 }.each do |type, value|
      assert_equal value, Scalar.new(value).public_send("to_#{type}")
    end
  end

  def test_complex_precision
    value = Scalar.new(Complex(0.25, -2.0))
    assert_equal :complex128, value.type
    assert_equal Complex(0.25, -2.0), value.to_complex_half
    assert_equal value.to_complex_half, value.to_complex_float
  end

  def test_symbolic_operations
    x = Scalar.new(4.0).to_sym_float
    y = Core::SymFloat.new(9.0)
    assert_equal 2.0, x.sqrt.expect_float
    assert_equal 9.0, x.max(y).expect_float
    assert_equal 13.0, (x + y).expect_float
    assert_equal 4.0, ((x * y) / y).expect_float
  end

  def test_optional_views
    data = RbTorchAI.ones([2])
    list = Core::IValue.new([data, nil])
    result = list.to_optional_tensor_list
    assert_nil result.last
    assert result.first.storage.is_alias_of(data.storage)
    assert_equal 'None', Core::IValue.new(nil).to_none
    assert_nil Core::IValue.new(nil).to_optional_string_ref
  end
end
