# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Widoki, kopie i granice iteratorów c10.
class ReferencesTest < Minitest::Test
  C = RbTorchAI::C10

  def test_iterator
    view = C::IListRef.new([4, 8])
    cursor = view.begin
    assert_equal 4, cursor.increment(postfix: true).deref
    assert_equal 8, cursor.deref
    assert_equal view.end, cursor.increment
    assert_raises(IndexError) { cursor.deref }
    assert_equal 8, cursor.decrement.deref
  end

  def test_iterator_owner
    cursor = C::IListRef.new(C::ArrayRef.new([42])).begin
    GC.start
    assert_equal 42, cursor.deref
    assert_raises(IndexError) { cursor.decrement }
  end

  def test_copy
    destination = '....'.b
    view = C::StringView.new('abcdef')
    assert_equal 3, view.copy(destination, 3, 1)
    assert_equal 'bcd.', destination
    assert_raises(IndexError) { view.copy(destination, 6) }
  end

  def test_positions
    view = C.make_array_ref([1, 2, 3])
    assert_equal [0, 3, 2, -1], [view.cbegin, view.cend, view.rbegin, view.rend]
    assert_equal view, C::ArrayRef.new([1, 2, 3])
  end

  def test_optional_array
    array = C::OptionalArray.new
    assert_nil array.to_optional
    source = [8]
    array.assign(source)
    source.clear
    assert_equal [8], array.to_optional.vec
  end

  def test_optional_ref
    refute C::OptionalRef.new.has_value
    item = Object.new
    assert_same item, C::OptionalRef.new(item).get
  end
end
