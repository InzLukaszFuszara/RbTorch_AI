# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Własność referencji, przenoszenie i wygasanie wskaźników.
class OwnershipTest < Minitest::Test
  C = RbTorchAI::C10

  def test_strong
    handle = C.make_intrusive(42)
    assert handle.unique
    second = C::IntrusivePtr.new(handle)
    assert_equal 2, handle.use_count
    assert_equal handle, second
    token = second.release
    refute second.defined
    assert_equal 42, C::IntrusivePtr.reclaim(token).deref.to_int
    refute token.to_bool
  end

  def test_weak
    strong = C::IntrusivePtr.make('kept')
    weak = C::WeakIntrusivePtr.new(strong)
    copy = C::WeakIntrusivePtr.reclaim_copy(weak)
    assert_equal weak, copy
    live = weak.lock
    strong.reset
    assert_equal 'kept', live.get.to_string
    live.close
    refute copy.lock.defined
    assert_equal 0, weak.use_count
  end

  def test_assignment
    handle = C.make_intrusive(8)
    target = C::IntrusivePtr.new.assign(handle, true)
    assert_nil handle.get
    assert_equal 8, target.get.to_int
    handle.swap(target)
    assert handle.unique
    target.close
    assert_raises(RuntimeError) { target.reset }
  end

  def test_exclusive
    source = C::ExclusivelyOwned.new { [3] }
    target = C::ExclusivelyOwned.new(source)
    assert_nil source.get
    assert_equal [3], target.take
    assert_raises(RuntimeError) { target.deref }
    tensor = RbTorchAI.ones([1])
    handle = C::ExclusivelyOwnedTensorTraits.move_to_repr(tensor)
    assert_same tensor, C::ExclusivelyOwnedTraits.take(handle)
    assert_nil handle.get
  end

  def test_borrow
    traits = C::MaybeOwnedTraits
    source = traits.create_borrow(C::IValue.new(25))
    target = C::MaybeOwned.new
    traits.assign_borrow(target, source)
    traits.destroy_borrow(source)
    GC.start
    assert traits.debug_borrow_is_valid(target)
    assert_equal 25, traits.reference_from_borrow(target).to_int
    refute traits.debug_borrow_is_valid(source)
  end

  def test_owned
    source = C::MaybeOwned.owned { 'value' }
    target = C::MaybeOwned.new(source, move: true)
    refute target.unsafe_is_borrowed
    assert_nil source.get
    assert_equal 'value', target.deref(move: true)
    assert_nil target.get
  end

  def test_ivalue_move
    box = C::IValue.new(42)
    assert_equal 42, box.to(:int, move: true)
    assert_nil box.to_optional(:int)
    box.assign(C::IValue.new('left'))
    assert_equal 'left', box.to_optional(:string)
  end

  def test_inference
    result = C::InferredType.new('invalid')
    refute result.success
    assert_equal 'invalid', result.reason
    assert_raises(RuntimeError) { result.type }
    assert C::MatchTypeReturn.success.success
    assert_equal 'mismatch', C::MatchTypeReturn.new('mismatch').reason
  end
end
