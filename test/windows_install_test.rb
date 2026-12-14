# frozen_string_literal: true

require 'minitest/autorun'

# Weryfikacja natywnej paczki z katalogu niezależnego od źródeł.
class WindowsInstallTest < Minitest::Test
  def test_installed_msvc_extension
    skip 'Wymagany Windows x64 MSVC' unless RUBY_PLATFORM.include?('mswin')

    assert_match(/\Ax64-mswin64/, RUBY_PLATFORM)
    gem 'rbtorch_ai', '= 1.1.0.pre.1'
    require 'rbtorch_ai'
    verify_extension
    x = RbTorchAI.tensor([2.0, 3.0], requires_grad: true)
    result = x.square.sum
    assert_equal 13.0, result.item
    result.backward
    assert_equal 10.0, x.grad.sum.item
  end

  private

  def verify_extension
    spec = Gem.loaded_specs.fetch('rbtorch_ai')
    native = $LOADED_FEATURES.find { |path| path.end_with?('/rbtorch_ai/native.so') }
    refute_nil native
    assert(spec.full_require_paths.any? { |dir| File.expand_path(native).start_with?("#{File.expand_path(dir)}/") })
  end
end
