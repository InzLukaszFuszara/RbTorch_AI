# frozen_string_literal: true

require 'minitest/autorun'

# Własność wyniku po zebraniu oryginalnego uchwytu na MSVC.
class WindowsLifetimeTest < Minitest::Test
  def test_future_on_msvc
    skip 'Wymagany Windows x64 MSVC' unless RUBY_PLATFORM.include?('mswin')

    gem 'rbtorch_ai', '= 1.8.0'
    require 'rbtorch_ai'
    result = boxed_result
    GC.start
    assert result.to_future.completed
    assert_equal 37, result.to_future.value.to_int
  end

  private

  def boxed_result
    core = RbTorchAI::C10
    future = core::Future.new(core::IntType.get)
    future.mark_completed(core::IValue.new(37))
    core::IValue.new(future)
  end
end
