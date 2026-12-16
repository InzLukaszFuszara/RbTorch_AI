# frozen_string_literal: true

require 'minitest/autorun'

# Sprawdzenie typu Tensor?[] na granicy bibliotek DLL.
class WindowsOptionalTest < Minitest::Test
  def test_msvc_optional_list
    skip 'Wymagany Windows x64 MSVC' unless RUBY_PLATFORM.include?('mswin')

    gem 'rbtorch_ai', '= 1.6.0'
    require 'rbtorch_ai'
    box = RbTorchAI::C10::IValue.new([RbTorchAI.ones([]), nil, nil])
    assert box.is_optional_tensor_list
    values = box.to_optional_tensor_list
    assert_equal 1.0, values.first.item
    assert_equal [nil, nil], values.drop(1)
  end
end
