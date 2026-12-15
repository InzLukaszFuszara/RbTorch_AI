# frozen_string_literal: true

require 'json'
require 'minitest/autorun'
require 'rbtorch_ai'

# Wzorce generuje narzędzie tools/frontend_reference.py z nagłówków LibTorch.
class FrontendParityTest < Minitest::Test
  T = RbTorchAI
  ROOT = ENV.fetch('RBTORCH_REFERENCE', nil)
  GROUPS = { 'fft' => T::Fft, 'special' => T::Special }.freeze

  if ROOT
    CASES = JSON.parse(File.read(File.join(ROOT, 'cases.json'), encoding: 'UTF-8'))
    EXPECTED = T.load([], File.join(ROOT, 'expected.pt'))

    def test_inventory
      assert_equal 194, CASES.size
      assert_equal CASES.size, EXPECTED.size
      assert_equal CASES.size, CASES.map { |name, line, _| [name, line] }.uniq.size
    end

    CASES.each_with_index do |(qualified, line, inputs), index|
      _, group, name = qualified.split('::')
      define_method("test_#{group}_#{name}_line_#{line}") do
        params = inputs.map { |input| arguments.fetch(input) }
        options = inputs.last == 'options' ? params.pop : {}
        actual = GROUPS.fetch(group).public_send(name, *params, **options)
        assert_same params.first, actual if inputs.first == 'out'
        compare(EXPECTED.fetch(index), actual)
      end
    end
  else
    def test_reference_required
      skip 'Set RBTORCH_REFERENCE as described in audit/README.md'
    end
  end

  private

  def compare(expected, actual)
    assert_equal expected.scalar_type, actual.scalar_type
    assert_equal expected.sizes, actual.sizes
    assert T.allclose(expected, actual, 1e-10, 1e-12, true)
  end

  def arguments
    @arguments ||= {
      'n' => 6, 'd' => 0.25, 'options' => { dtype: :float64 }, 'dtype' => :float64,
      'one' => 1, 'keep' => true, 'axes' => [1], 'scalar' => 2.0,
      'out' => T.empty([0], dtype: :float64),
      'signal' => T.arange(6, dtype: :float64).reshape([2, 3]),
      'x' => T.full([2, 3], 0.5, dtype: :float64),
      'y' => T.full([2, 3], 2.0, dtype: :float64)
    }
  end
end
