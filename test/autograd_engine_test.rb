# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'
require_relative 'autograd_api_cases'

# Etap 1.5: wyjątki w blokach Ruby, przywracanie trybów, usuwanie hooków,
# zwalnianie grafu i callbacków oraz współpraca silnika autograd z GVL.
class AutogradEngineTest < Minitest::Test
  T = RbTorchAI
  A = T::Autograd
  IDENTITY = ->(value) { value }

  def test_ruby_exception_crosses_engine
    x = A::SavedVariable.new(AutogradApiCases.scalar(3.0), false).unpack
    y = AutogradApiCases::Failing.apply([x]).first
    error = assert_raises(ArgumentError) { y.backward }
    assert_equal 'backward failed', error.message
    assert T::C10::GradMode.is_enabled
    x.mul(x).backward
    assert_equal 6, x.grad.item
  end

  def test_modes_restored_after_exception_in_hook
    x = AutogradApiCases.scalar(2.0).tap { |t| t.register_hook { raise KeyError, 'hook' } }
    inside = T::NoGradGuard.new do
      T::C10::AutoGradMode.new(true) { assert_raises(KeyError) { x.mul(x).backward } }
      T::C10::GradMode.is_enabled
    end
    refute inside
    assert T::C10::GradMode.is_enabled
    refute A::AnomalyMode.is_enabled
  end

  def test_exception_leaves_guard_block
    assert_raises(IndexError) { A::DetectAnomalyGuard.new { raise IndexError } }
    assert_raises(IndexError) { A::NodeGuard.new(nil) { raise IndexError } }
    assert_equal [false, nil], [A::AnomalyMode.is_enabled, A.get_current_node]
  end

  def test_removed_hooks_are_not_called
    x = AutogradApiCases.scalar(1.0)
    calls = []
    keys = Array.new(3) { |i| x.register_hook { |g| (calls << i) && g } }
    x.remove_hook(keys[1])
    y = x.mul(2)
    assert removed_post_hook(y.grad_fn, calls)
    y.backward
    assert_equal [0, 2], calls
  end

  def test_current_node_in_hook
    y = AutogradApiCases.scalar(1.0).mul(2)
    seen = nil
    y.register_hook { |g| (seen = A.get_current_node&.name) && g }
    y.mul(3).backward
    assert_equal 'MulBackward1', seen
    assert_nil A.get_current_node
  end

  def test_engine_releases_gvl
    a = T.rand([600, 600]).requires_grad_
    y = 8.times.reduce(a) { |acc, _| acc.matmul(a).tanh }.sum
    ticks = 0
    counter = Thread.new { loop { ticks += 1 } }
    sleep 0.05
    before = ticks
    y.backward
    counter.kill
    assert_operator ticks - before, :>, 0
  end

  def test_threads_with_ruby_callbacks
    threads = Array.new(4) { |i| Thread.new { Array.new(10) { square_with_hook(i + 1.0) } } }
    assert_equal(Array.new(4) { |i| [4.0 * (i + 1)] * 10 }, threads.map(&:value))
  end

  def test_profiler_records_ops
    profiler = A::Profiler
    profiler.enable_profiler_legacy(profiler::ProfilerConfig.new(:cpu))
    T.ones([2]).mul(3)
    names = profiler.disable_profiler_legacy.flatten.map(&:name)
    assert_includes names, 'aten::mul'
    refute profiler.is_profiler_enabled_in_main_thread
  end

  # Proc zamykający tensor, na którym wisi, tworzy cykl przez rejestr callbacków
  # (rejestr jest korzeniem GC); remove_hook go przerywa. Procy bez takiego cyklu
  # są zwalniane razem z grafem.
  def test_graph_and_callbacks_released
    base = callbacks
    20.times { build_graph(remove: false) }
    assert_operator callbacks, :<=, base + 5
    20.times { build_graph(remove: true) }
    assert_operator callbacks, :<=, base + 5
  end

  private

  def callbacks
    3.times { GC.start }
    A.send(:_callback_count)
  end

  def build_graph(remove:)
    x = AutogradApiCases.scalar(2.0)
    x.register_hook(&IDENTITY)
    y = AutogradApiCases::Square.apply([x]).first
    y.grad_fn.add_pre_hook(A::FunctionPreHook.new(&IDENTITY))
    closing = x.register_hook { |g| g } if remove
    y.backward
    x.remove_hook(closing) if remove
    nil
  end

  def square_with_hook(value)
    x = AutogradApiCases.scalar(value)
    x.register_hook { |g| g.mul(2) }
    AutogradApiCases::Square.apply([x]).first.backward
    x.grad.item
  end

  def removed_post_hook(node, calls)
    key = node.add_post_hook(A::FunctionPostHook.new { |out, _| (calls << :post) && out })
    node.del_post_hook(key)
  end
end
