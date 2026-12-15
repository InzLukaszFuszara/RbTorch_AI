# frozen_string_literal: true

require 'json'
require 'minitest/autorun'
require 'rbtorch_ai'

# Wzorce generuje tools/tensor_reference.py na podstawie sygnatur C++.
class TensorParityTest < Minitest::Test
  T = RbTorchAI
  ROOT = ENV.fetch('RBTORCH_TENSOR_REFERENCE', nil)

  if ROOT
    CASES = JSON.parse(File.read(File.join(ROOT, 'cases.json'), encoding: 'UTF-8'))
    EXPECTED = T.load([], File.join(ROOT, 'expected.pt'))

    def test_inventory
      assert_equal 238, CASES.size
      assert_equal CASES.size, EXPECTED.size
      assert_equal CASES.size, CASES.map { |name, line, _| [name, line] }.uniq.size
    end

    CASES.each_with_index do |(name, line, inputs, kind), index|
      define_method("test_#{index}_#{name}_#{line}") do
        x, values = arguments(kind)
        result = x.public_send(name, *values.values_at(*inputs))
        assert_same x, result if name.end_with?('_')
        compare(EXPECTED.fetch(index), result)
      end
    end
  else
    def test_reference_required
      skip 'Ustaw RBTORCH_TENSOR_REFERENCE według audit/README.md'
    end
  end

  private

  def arguments(kind)
    if kind == 'int'
      x = T.arange(-2, 4, dtype: :int64).reshape([2, 3])
      [x, { 'y' => T.full_like(x, 3), 'scalar' => 2, 'index' => -1 }]
    else
      x = T.arange(1, 7, dtype: :float64).reshape([2, 3]).div(8)
      [x, { 'y' => T.full_like(x, 1.5), 'scalar' => 2.0 }]
    end
  end

  def compare(expected, actual)
    assert_equal expected.scalar_type, actual.scalar_type
    assert_equal expected.sizes, actual.sizes
    assert T.allclose(expected, actual, 1e-10, 1e-12, true)
  end
end
