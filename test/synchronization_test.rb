# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Adaptery wywołań i kontroli współbieżności.
class SynchronizationTest < Minitest::Test
  C = RbTorchAI::C10

  def test_debug_scope
    state = C::ThreadLocalDebugInfo
    assert_nil state.get(:test_info)
    assert_raises(IndexError) do
      C::DebugInfoGuard.new(:test_info, C::DebugInfoBase.new) do
        assert_instance_of C::DebugInfoBase, state._peek(:test_info)
        assert_nil Thread.new { state.get(:test_info) }.value
        raise IndexError
      end
    end
    assert_nil state.get(:test_info)
  end

  def test_debug_pop
    state = C::ThreadLocalDebugInfo
    C::DebugInfoGuard.new(state.current) do
      state._push('test_info_2', C::DebugInfoBase.new)
      assert_instance_of C::DebugInfoBase, state._pop('test_info_2')
    end
  end

  def test_once
    flag = C::OnceFlag.new
    calls = []
    assert_raises(IndexError) { C.call_once(flag) { raise IndexError } }
    refute flag.test_once
    threads = Array.new(4) { Thread.new { C.call_once(flag) { calls << true } } }
    threads.each(&:value)
    assert_equal [true], calls
    assert flag.test_once
  end

  def test_left_right
    copies = C::LeftRight.new([])
    copies.write { |items| items << 7 }
    assert_raises(IndexError) { copies.write { |items| items.clear && raise(IndexError) } }
    copies.write { |items| items << 9 }
    assert_equal [7, 9], copies.read(&:dup)
  end

  def test_synchronized
    container = C::Synchronized.new([])
    threads = Array.new(3) { Thread.new { container.with_lock { |items| items << 2 } } }
    threads.each(&:value)
    assert_equal 6, container.with_lock(&:sum)
  end

  def test_lazy
    first = C::OptimisticLazy.new
    assert_nil(first.ensure { nil })
    assert_nil(first.ensure { flunk })
    second = C::OptimisticLazy.new(first, move: true)
    assert_nil(second.ensure { flunk })
    assert_equal(5, first.ensure { 5 })
  end

  def test_lazy_values
    assert_equal 4, C::PrecomputedLazyValue.new(4).get
    assert_equal 9, C::OptimisticLazyValue.new { 9 }.get
  end

  def test_registry
    registry = C::Registry.new(false)
    registry.set_terminate(false)
    registry.register(:sum, ->(a, b) { a + b }, 'sum')
    registry.register(:sum, -> { flunk }, 1)
    assert_equal 5, registry.create(:sum, 2, 3)
    assert_equal 'sum', registry.help_message(:sum)
    assert_raises(RuntimeError) { registry.register(:sum, -> {}) }
  end

  def test_close_registry
    registry = C::Registry.new
    registry.register(:sum, :sum.to_proc)
    registry.close
    refute registry.has(:sum)
  end

  def test_functions
    refute C::FunctionRef.new.to_bool
    assert_equal 4, C::FunctionRef.new(&:size).call('ruby')
    accessor = C::ThreadLocal.new { Thread.current }
    target = C::ThreadLocal.new(accessor)
    assert_same Thread.current, target.deref
    assert_raises(RuntimeError) { accessor.get }
  end
end
