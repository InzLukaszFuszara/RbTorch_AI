# frozen_string_literal: true

require 'minitest/autorun'

# Weryfikuje zwalnianie obiektów różnych typów w tej samej sesji MSVC.
class WindowsC10GCTest < Minitest::Test
  def test_native_finalizers
    skip 'Wymagany Windows x64 MSVC' unless RUBY_PLATFORM.include?('mswin')

    gem 'rbtorch_ai', '= 2.6.0'
    require 'rbtorch_ai'
    values = build_values
    GC.start
    assert values.is_tensor_list
    assert_equal [2, 4], values.to_tensor_list.map(&:numel)
  end

  private

  def build_values
    core = RbTorchAI::C10
    options = RbTorchAI::TensorOptions.new(:int64).device(:cpu)
    sizes = [core::SymInt.new(2), core::SymInt.new(4)]
    box = core::IValue.new({ 'data' => sizes.map { |n| RbTorchAI.ones([n], options) } })
    core::IValue.new(box.to_generic_dict.fetch('data'))
  end
end
