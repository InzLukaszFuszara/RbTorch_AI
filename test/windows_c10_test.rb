# frozen_string_literal: true

require 'minitest/autorun'

# Weryfikacja nowej ścieżki konwersji w zainstalowanym gemie MSVC.
class WindowsC10Test < Minitest::Test
  def test_installed_box_on_msvc
    skip 'Wymagany Windows x64 MSVC' unless RUBY_PLATFORM.include?('mswin')

    gem 'rbtorch_ai', '= 1.6.0'
    require 'rbtorch_ai'
    tensor, integer = unpack_box
    assert_equal 2**40, integer
    assert_equal :float64, tensor.scalar_type
    assert_equal 3.0, tensor.sum.item
  end

  private

  def unpack_box
    core = RbTorchAI::C10
    size = core::SymInt.new(3)
    options = RbTorchAI::TensorOptions.new(:float64).device(:cpu)
    data = RbTorchAI.ones([size], options)
    box = core::IValue.new({ 'msvc' => [data, 2**40] })
    box.to_generic_dict.fetch('msvc')
  end
end
