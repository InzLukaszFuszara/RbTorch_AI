# frozen_string_literal: true

require 'minitest/autorun'

# Konwersje i działania w zainstalowanym gemie MSVC.
class WindowsNumbersTest < Minitest::Test
  def test_msvc_operators
    skip 'Wymagany Windows x64 MSVC' unless RUBY_PLATFORM.include?('mswin')

    gem 'rbtorch_ai', '= 1.6.0'
    require 'rbtorch_ai'
    core = RbTorchAI::C10
    assert_equal 4.5, (7 - core::BFloat16.new(2.5)).to_float
    assert_equal 8_589_934_589, ((2**33) - core::SymInt.new(3)).expect_int
    check_list(core)
  end

  private

  def check_list(core)
    list = core::List.new(core::StringType.get)
    list.push_back('MSVC')
    assert_equal core::ListType.of_strings, core::IValue.new(list).type
  end
end
