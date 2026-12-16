# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'
require_relative 'autograd_api_cases'

# Etap 1.5: Proc hooka, który zamyka tensor lub węzeł, na którym wisi, jest zwalniany przez GC
# bez remove_hook. Hook działa dalej, dopóki graf C++ trzyma ten tensor lub węzeł.
class AutogradHookCycleTest < Minitest::Test
  T = RbTorchAI
  A = T::Autograd

  def test_leaf_hook_closing_tensor_released
    assert_released do
      x = scalar(2.0)
      x.register_hook { |g| x && g.mul(2) }
      x.mul(x).backward
      assert_equal 8, x.grad.item
    end
  end

  def test_non_leaf_hook_closing_tensor_released
    assert_released do
      y = scalar(1.0).mul(2)
      y.register_hook { |g| y && g }
      A::VariableHooks.new._register_hook(y) { |g| y && g }
    end
  end

  def test_node_hooks_closing_node_released
    assert_released do
      node = scalar(1.0).mul(2).grad_fn
      node.add_pre_hook { |grads| node && grads }
      node.add_post_hook { |outputs, _| node && outputs }
      node.add_tensor_pre_hook(A::CppFunctionSingleTensorPreHook.new(0) { |g| node && g })
    end
  end

  # Blok Ruby zamyka całe otoczenie, także wynik; po backward graf nie trzyma już zapisanych tensorów.
  def test_scope_with_graph_released_after_backward
    assert_released do
      x = scalar(2.0)
      x.register_hook { |g| g }
      loss = x.mul(x)
      loss.grad_fn.add_post_hook { |outputs, _| outputs }
      loss.backward
    end
  end

  def test_hooks_survive_gc_stress
    calls = []
    z = graph_with_tensor_hook(scalar(3.0), calls)
    w = graph_with_node_hook(calls)
    GC.stress = true
    z.backward
    w.backward
    GC.stress = false
    assert_equal [[:y, 3.0], :node], calls
  ensure
    GC.stress = false
  end

  def test_tensor_hook_kept_while_graph_holds_node
    calls = []
    x = scalar(3.0)
    z = graph_with_tensor_hook(x, calls)
    collect
    z.backward
    assert_equal [[:y, 3.0]], calls
    assert_equal 6, x.grad.item
  end

  def test_leaf_hook_kept_while_graph_holds_leaf
    calls = []
    z = graph_with_leaf_hook(calls)
    collect
    z.backward
    assert_equal [[:x, 2.0]], calls
  end

  def test_node_hook_kept_while_graph_holds_node
    calls = []
    z = graph_with_node_hook(calls)
    collect
    z.backward
    assert_equal [:node], calls
  end

  private

  def scalar(value) = AutogradApiCases.scalar(value)

  def collect
    3.times { GC.start(full_mark: true, immediate_sweep: true) }
  end

  def callbacks
    collect
    A.send(:_callback_count)
  end

  # 20 cykli bez zwolnienia zostawiłoby co najmniej 20 Proców w rejestrze.
  def assert_released(&)
    base = callbacks
    20.times(&)
    assert_operator callbacks, :<=, base + 5
  end

  # Tensor y jest osiągalny tylko z Proca i grafu (MulBackward0 przez krawędź z wyniku).
  def graph_with_tensor_hook(leaf, calls)
    y = leaf.mul(2)
    y.register_hook { |g| (calls << [:y, g.item]) && y && g }
    y.mul(3)
  end

  # Liść x jest osiągalny tylko z Proca i z AccumulateGrad w grafie.
  def graph_with_leaf_hook(calls)
    x = scalar(1.0)
    x.register_hook { |g| (calls << [:x, g.item]) && x && g }
    x.mul(2)
  end

  # Węzeł MulBackward0 jest osiągalny tylko z Proca, z y i z grafu wyniku.
  def graph_with_node_hook(calls)
    y = scalar(1.0).mul(2)
    node = y.grad_fn
    node.add_pre_hook { |grads| (calls << :node) && node && grads }
    y.mul(3)
  end
end
