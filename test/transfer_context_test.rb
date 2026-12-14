# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Weryfikuje przekazanie kontekstu i format próbki zegara.
class TransferContextTest < Minitest::Test
  C = RbTorchAI::C10

  def test_move_context
    source = C.get_allocator(:cpu).allocate(64)
    address = source.get
    moved = source.move_context
    refute source.to_bool
    assert_nil source.mutable_get
    assert_nil source.get_context
    assert_equal address, moved.get
    assert_raises(RuntimeError) { C.get_allocator(:cpu).clone(source, 1) }
  end

  def test_clock_sample
    epoch, ticks = C::ApproximateClockToUnixTimeConverter.measure_pair
    assert_kind_of Integer, epoch
    assert_kind_of Integer, ticks
    assert_operator epoch, :>, 0
    assert_operator ticks, :>, 0
  end
end
