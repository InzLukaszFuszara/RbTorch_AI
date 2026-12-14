# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Weryfikacja czasu życia krotek, napisów i operacji modyfikujących SymInt.
class TupleElementsTest < Minitest::Test
  C = RbTorchAI::C10
  Elements = C::TupleElements
  Int = C::SymInt

  def test_inline_storage
    items = Elements.new(1, false, 'a')
    assert_equal 3, items.size
    assert_equal 1, items.at(0).to_int
    refute items[1].to_bool
    assert_equal 'a', items.back.to_string_ref
    assert_raises(RuntimeError) { items.at(-1) }
  end

  def test_copy
    original = Elements.new(1, 2)
    copy = Elements.new(original)
    original.set_contents([3, 4, 5, 6])
    assert_equal [1, 2], copy.vec.map(&:to_int)
    assert_equal 6, original.back.to_int
    assert_raises(FrozenError) { original.freeze.set_contents([]) }
  end

  def test_empty
    items = Elements.new
    assert items.empty
    assert_raises(RuntimeError) { items.back }
    assert_equal 0, C::Tuple.create(items).tuple_size
  end

  def test_named
    type = C::TupleType.create([C::IntType.get, C::BoolType.get])
    tuple = C::Tuple.create_named(Elements.new(19, true), type)
    GC.start
    assert_equal type, tuple.type
    assert_equal 19, tuple.elements[0].to_int
    assert_raises(TypeError) { C::Tuple.create_named(Elements.new(false, 5), type) }
  end

  def test_constant_string
    source = +"abc\0xyz"
    text = C::ConstantString.create(source)
    source.clear
    assert_equal "abc\0xyz", text.string_view
    assert_equal text.string, C::IValue.new(text).to_string_ref
  end

  def test_representation
    assert_equal '123', C::IValue.new(123).repr
    assert_equal 'Uninitialized', C::IValue.uninitialized.tag_kind
  end

  def test_compound_arithmetic
    size = Int.new(5)
    size.add!(Int.new(2))
    size.mul!(Int.new(3))
    size.div!(Int.new(7))
    assert_equal 3, size.expect_int
  end

  def test_invalid_mutation
    maximum = (2**63) - 1
    size = Int.new(maximum)
    assert_raises(RuntimeError) { size.add!(Int.new(1)) }
    assert_raises(RuntimeError) { size.div!(Int.new(0)) }
    assert_equal maximum, size.expect_int
    assert_raises(FrozenError) { size.freeze.mul!(Int.new(2)) }
  end
end
