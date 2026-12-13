# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

class OrderedDictTest < Minitest::Test
  Dict = RbTorchAI::OrderedDict

  def setup
    @dict = Dict.new('Feature')
    @dict.reserve(3)
    @dict.insert('z', 1)
    @dict.insert('a', 2)
  end

  def test_order
    assert_equal 'Feature', @dict.key_description
    assert_equal %w[z a], @dict.keys
    assert_equal [1, 2], @dict.values
    assert_equal %w[z a], @dict.items.map(&:key)
    assert_equal ['z', 1], @dict.front.pair
    assert_equal 2, @dict.back.get
  end

  def test_lookup
    assert_equal 2, @dict['a']
    assert_equal 1, @dict[0].deref
    assert_nil @dict.find('missing')
    assert_raises(RuntimeError) { @dict['missing'] }
    assert_raises(IndexError) { @dict[-1] }
    assert_raises(RuntimeError) { @dict.insert('z', 'duplicate') }
  end

  def test_gc
    @dict.insert('tensor', RbTorchAI.ones([4]))
    GC.start
    assert_equal 4, @dict.find('tensor').sum.item
  end

  def test_snapshot
    iterator = @dict.begin
    @dict.clear
    assert @dict.is_empty
    assert_equal 'z', iterator.next.key
    assert_raises(StopIteration) { @dict.end.next }
  end

  def test_assign_and_update
    other = Dict.new.assign(@dict)
    assert_equal @dict, other
    @dict.erase('a')
    refute @dict.contains('a')
    refute_equal @dict, other
    @dict.clear
    @dict.update(other)
    assert_equal 2, @dict.size
    assert_raises(RuntimeError) { @dict.update(other) }
  end

  def test_close
    @dict.close
    assert_raises(RuntimeError) { @dict.size }
  end
end
