# frozen_string_literal: true

require 'json'
require 'minitest/autorun'
require 'rbtorch_ai'

# Wzorce z niezależnych wywołań C++ o ustalonych typach argumentów.
class AtenParityTest < Minitest::Test
  T = RbTorchAI
  ROOT = ENV.fetch('RBTORCH_ATEN_REFERENCE', nil)

  if ROOT
    CASES = JSON.parse(File.read(File.join(ROOT, 'cases.json'), encoding: 'UTF-8'))
    EXPECTED = T.load([], File.join(ROOT, 'expected.pt'))

    def test_inventory
      assert_equal 329, CASES.size
      assert_equal CASES.size, EXPECTED.size
      assert_equal CASES.size, CASES.map { |name, line, _| [name, line] }.uniq.size
    end

    CASES.each_with_index do |(name, line, inputs), index|
      define_method("test_#{name}_line_#{line}") do
        values = arguments(name)
        actual = T.public_send(name, *values.values_at(*inputs))
        assert_same values['out'], actual if inputs.include?('out')
        expected = EXPECTED.fetch(index)
        assert_equal expected.scalar_type, actual.scalar_type
        assert_equal expected.sizes, actual.sizes
        assert T.allclose(expected, actual, 1e-10, 1e-12, true)
      end
    end
  else
    def test_reference_required
      skip 'Ustaw RBTORCH_ATEN_REFERENCE według audit/README.md'
    end
  end

  private

  def arguments(name)
    x = T.arange(1, 7, dtype: :float64).reshape([2, 3]).div(8)
    { 'x' => x, 'y' => T.full([2, 3], 1.5, dtype: :float64), 'scalar' => 2.0,
      'out' => name.end_with?('_') ? x : T.empty([0], dtype: :float64) }
  end
end
