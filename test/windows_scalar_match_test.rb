# frozen_string_literal: true

require 'minitest/autorun'

# Granica int64_t po stronie MSVC.
class WindowsScalarMatchTest < Minitest::Test
  def test_native_equality
    skip 'Wymagany Windows x64 MSVC' unless RUBY_PLATFORM.include?('mswin')

    gem 'rbtorch_ai', '= 1.5.0'
    require 'rbtorch_ai'
    maximum = (2**63) - 1
    value = RbTorchAI::Scalar.new(maximum)
    assert value.equal(maximum)
    refute value.equal(maximum - 1)
  end
end
