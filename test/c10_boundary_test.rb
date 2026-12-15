# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Wzorzec LibTorch 2.8 z tools/c10_boundary_reference.cpp.
class C10BoundaryTest < Minitest::Test
  C = RbTorchAI::C10

  def test_reference_values
    file = File.expand_path('../audit/c10-boundary.txt', __dir__)
    records = File.readlines(file, chomp: true, encoding: 'UTF-8')
    assert_equal 197, records.size
    records.uniq.each do |line|
      kind, input, *expected = line.split
      value = Integer(input)
      actual = kind == 'scalar' ? scalar_fields(value) : tuple_fields(value)
      assert_equal expected, actual.map(&:to_s), line
    end
  end

  private

  def scalar_fields(value)
    scalar = RbTorchAI::Scalar.new(value)
    [scalar.to_uint64, scalar.is_integral(false), scalar.equal(value + 1)]
  end

  def tuple_fields(value)
    items = C::Tuple.create([C::SymInt.new(value), nil, false]).elements
    GC.start
    [items[0].to_sym_int.expect_int, items[1].is_none, items[2].to_bool]
  end
end
