# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Wiersze LibTorch 2.8.0 wygenerowane przez tools/c10_numbers.py.
class NumbersTest < Minitest::Test
  Core = RbTorchAI::C10
  SPECIAL = { 'nan' => Float::NAN, 'inf' => Float::INFINITY, '-inf' => -Float::INFINITY }.freeze

  def self.rows(file)
    path = File.expand_path("../audit/#{file}.tsv", __dir__)
    File.readlines(path, chomp: true, encoding: 'UTF-8').map { |line| line.split("\t") }
  end

  REFERENCE = rows('numbers-reference').to_h.freeze

  rows('numbers').drop(1).each do |id, _, method, types|
    next if types == '-'

    define_method("test_#{id}") do
      inputs = types.split(',').zip([6, 2]).map { |kind, value| operand(kind, value) }
      compare(REFERENCE.fetch(id), numeric(call(method, inputs)))
    end
  end

  def test_bit_constructors
    assert_equal 1.0, Core::Half.new(0x3c00, Core::Half.from_bits).to_float
    assert_equal 1.0, Core::BFloat16.new(0x3f80, Core::BFloat16.from_bits).to_float
    assert_raises(RuntimeError) { Core::Float8E5M2.new(256, Core::Float8E5M2.from_bits) }
    assert_raises(TypeError) { Core::Half.new(1, Core::BFloat16.from_bits) }
  end

  def test_special_values
    assert Core::Float8E5M2.new(Float::INFINITY).isinf
    assert Core::Float8E4M3FN.new(Float::NAN).isnan
    assert_equal 2.0, Core::Float8E8M0FNU.new(2.0).to_float
  end

  def test_mutation
    a = Core::Half.new(2.5)
    assert_same a, a.add!(Core::Half.new(1.0))
    assert_equal 3.5, Core::IValue.new(a).to_double
    assert_raises(FrozenError) { a.freeze.mul!(a) }
  end

  # Half(6) / 2.25f == 2.6666667f, Half(6) / 2.25 == 2.6666666666666665 (LibTorch 2.8.0)
  def test_float32_selects_float_overloads
    half = Core::Half.new(6)
    assert_equal 2.6666667461395264, half / Core::Float32.new(2.25)
    assert_equal 2.6666666666666665, half / 2.25
    assert_equal [0.1].pack('f').unpack1('f'), Core::Float32.new(0.1).to_f
    assert Core::Float32.new(2.0) < Core::SymInt.new(3)
  end

  def test_limits
    n = Core::SymInt.new(-(2**63))
    assert_raises(RuntimeError) { -n }
    assert_raises(RuntimeError) { n / -1 }
    assert_raises(RuntimeError) { n % 0 }
    assert_raises(RuntimeError) { n - 1 }
    assert_raises(RuntimeError) { n * 2 }
  end

  private

  # RbTorchAI::C10.add!(float, number) or a method of the first operand (Ruby coerce for numbers).
  def call(method, inputs)
    # float & is a one-element Array of Float, because Ruby Float is immutable.
    return Core.public_send(method.split('.').last, [inputs.first.to_f], *inputs.drop(1)) unless method.include?('#')

    receiver = inputs.shift
    receiver.public_send(method.split('#').last, *inputs)
  end

  def operand(kind, value)
    case kind
    when 'int', 'uint' then value
    when 'long', 'ulong' then 2**32
    when 'double' then value + 0.25
    when 'float' then Core::Float32.new(value + 0.25)
    when 'SymBool' then Core::SymBool.new(value == 6)
    else Core.const_get(kind).new(value)
    end
  end

  def numeric(result)
    case result
    when Core::SymInt then result.expect_int
    when Core::SymFloat then result.expect_float
    when Core::SymBool then result.expect_bool
    when true, false, Numeric then result
    else result.to_float
    end
  end

  def compare(expected, actual)
    reference = SPECIAL.fetch(expected) { Float(expected) }
    return assert_equal(reference == 1, actual) if [true, false].include?(actual)
    return assert_predicate(actual, :nan?) if reference.nan?

    assert_equal reference, actual
  end
end
