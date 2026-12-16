# frozen_string_literal: true

require 'minitest/autorun'

# Kontrola konwersji dla ABI Windows LLP64.
class WindowsPrecisionTest < Minitest::Test
  def test_unsigned_and_optional_values
    skip 'Wymagany Windows x64 MSVC' unless RUBY_PLATFORM.include?('mswin')

    gem 'rbtorch_ai', '= 1.6.0'
    require 'rbtorch_ai'
    assert_equal 34_359_738_368, RbTorchAI::Scalar.new(34_359_738_368).to_uint64
    list = RbTorchAI::C10::IValue.new([nil, RbTorchAI.zeros([4])])
    assert list.is_optional_tensor_list
    assert_equal 4, list.to_optional_tensor_vector.last.numel
  end
end
