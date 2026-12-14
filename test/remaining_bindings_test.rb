# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Adaptery Ruby i dodatkowe wiązania c10.
class RemainingBindingsTest < Minitest::Test
  C = RbTorchAI::C10

  def test_optional_views
    view = C::ArrayRef.new([1, 2])
    optional = C::OptionalArrayRef.new(view)
    assert_equal view, optional
    assert_equal optional, view
    optional.close
    refute_equal view, optional
    refute_equal optional, view
  end

  def test_value_or_else
    refute C.value_or_else(false) { flunk }
    assert_equal 7, C.value_or_else(nil) { 7 }
  end

  def test_map
    assert_equal [2, 4, 6], C.fmap([1, 2, 3]) { |x| x * 2 }
  end

  def test_bitset_inequality
    a = C::Bitset.new
    b = C::Bitset.new
    refute a != b
    a.set(3)
    assert a != b
  end

  def test_subtype
    assert C::IntType.get.is_subtype_of_ext(C::NumberType.get)
    refute C::FloatType.get.is_subtype_of_ext(C::IntType.get, +'')
    assert_raises(TypeError) { C::IntType.get.is_subtype_of_ext(C::NumberType.get, 1) }
  end

  def test_error_message
    assert_equal SystemCallError.new(2).message, C::Utils.str_error(2)
  end

  def test_environment
    name = 'RBTORCH_C10_TEST_FLAG'
    original = ENV.fetch(name, nil)
    ENV[name] = '0'
    assert C::Utils.has_env(name)
    refute C::Utils.check_env(name)
    assert_equal '0', C::Utils.get_env(name)
    ENV.delete(name)
    assert_nil C::Utils.get_env(name)
  ensure
    ENV[name] = original
  end

  def test_early_close
    before = C::GradMode.is_enabled
    C::AutoGradMode.new(!before) do |guard|
      guard.close
      assert_equal before, C::GradMode.is_enabled
    end
  end
end
