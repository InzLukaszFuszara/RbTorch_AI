# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Weryfikacja pozycji, cykli referencji oraz kodów enum.
class ListPositionsTest < Minitest::Test
  C = RbTorchAI::C10
  Box = C::IValue

  def test_insertion
    list = C::List.new(C::IntType.get)
    list.emplace_back(3)
    assert_equal 0, list.insert(0, 1)
    assert_equal 1, list.emplace(1, 2)
    assert_equal [1, 2, 3], list.vec
    assert_raises(RuntimeError) { list.insert(4, 0) }
  end

  def test_erase
    list = C::List.new(C::IntType.get)
    [1, 2, 3, 4].each { |n| list.push_back(n) }
    assert_equal 1, list.erase(1, 3)
    assert_equal [1, 4], list.vec
    assert_equal 0, list.erase(0)
    assert_equal [4], list.vec
    assert_raises(RuntimeError) { list.erase(1) }
  end

  def test_extract
    list = C::List.new(C::IntType.get)
    list.emplace_back(13)
    list.resize(2)
    assert_equal 13, list.extract(0)
    assert_equal [0, 0], list.vec
    assert_raises(FrozenError) { list.freeze.extract(0) }
  end

  def test_cycles
    future = C::Future.new(C::AnyType.get)
    nested = Box.new([future])
    assert_raises(RuntimeError) { future.mark_completed(nested) }
    refute future.completed
    list = C::List.new(C::AnyType.get)
    assert_raises(RuntimeError) { list.insert(0, list) }
    assert list.empty
  end

  def test_enum_codes
    assert_equal :strided, Box.new(0).to_layout
    assert_equal :float32, Box.new(6).to_scalar_type
    assert_equal :channels_last, Box.new(2).to_memory_format
    assert_equal :per_tensor_affine, Box.new(0).to_q_scheme
  end

  def test_invalid_enum_codes
    assert_raises(RuntimeError) { Box.new(256).to_layout }
    assert_raises(TypeError) { Box.new(false).to_scalar_type }
  end
end
