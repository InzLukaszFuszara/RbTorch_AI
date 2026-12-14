# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Wzorzec generowany wyłącznie lokalnie przez tools/c10_reference.cpp.
class C10JitTest < Minitest::Test
  def setup
    skip 'Wymagany lokalny model C10_MODEL' unless ENV['C10_MODEL']

    @model = RbTorchAI::Jit.load(ENV.fetch('C10_MODEL'))
  end

  def test_nested_schema
    expected = Integer(ENV.fetch('C10_RESULT'))
    actual = @model.forward({ 'scores' => [11, 23] }, [9, true])
    assert_equal({ 'result' => [expected, true] }, actual)
  end

  def test_invalid_tuple
    assert_raises(TypeError) { @model.forward({ 'scores' => [11, 23] }, [9]) }
  end

  def test_invalid_dictionary_value
    assert_raises(TypeError) { @model.forward({ 'scores' => [nil] }, [9, true]) }
  end
end
