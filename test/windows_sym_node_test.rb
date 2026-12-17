# frozen_string_literal: true

require 'minitest/autorun'

# Przeniesienie własności węzła do zainstalowanego rozszerzenia MSVC.
class WindowsSymNodeTest < Minitest::Test
  def test_node_lifetime_on_msvc
    skip 'Wymagany Windows x64 MSVC' unless RUBY_PLATFORM.include?('mswin')

    gem 'rbtorch_ai', '= 1.9.0'
    require 'rbtorch_ai'
    box = make_dimension
    GC.start
    assert box.is_sym_int
    assert_equal 7, box.to_sym_int.to_sym_node.nested_int_coeff
    assert_equal :contiguous, RbTorchAI::TensorOptions.new.memory_format(:contiguous).memory_format_opt
  end

  private

  def make_dimension
    core = RbTorchAI::C10
    node = core::NestedIntSymNodeImpl.new(19, 7)
    core::IValue.new(core::SymInt.new(node))
  end
end
