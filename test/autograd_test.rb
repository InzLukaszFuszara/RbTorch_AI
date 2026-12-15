# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

class AutogradTest < Minitest::Test
  Torch = RbTorchAI
  Engine = Torch::Autograd

  # Funkcja testowa przechowuje wejście do propagacji wstecznej.
  class Square < Engine::Function
    def self.forward(context, inputs)
      context.save_for_backward(inputs)
      [inputs.first.square]
    end

    def self.backward(context, gradients)
      return [nil] unless context.needs_input_grad(0)

      [context.get_saved_variables.first.mul(2).mul(gradients.first)]
    end
  end

  def setup
    @x = Torch.full([], 3.0).requires_grad_
  end

  def test_accumulation
    assert_nil @x.grad
    y = @x.square
    Engine.backward([y], retain_graph: true)
    assert_equal 6, @x.grad.item
    y.backward
    assert_equal 12, @x.grad.item
    assert_raises(RuntimeError) { y.backward }
  end

  def test_higher_derivatives
    first = Engine.grad([@x.pow(3)], [@x], create_graph: true).first
    assert_equal 27, first.item
    assert_equal 18, Engine.grad([first], [@x]).first.item
    assert_nil @x.grad
  end

  def test_vector_gradient
    x = Torch.ones([2]).requires_grad_
    y = x.square
    assert_raises(RuntimeError) { y.backward }
    y.backward(Torch.full([2], 3.0))
    assert_equal 12, x.grad.sum.item
  end

  def test_unused_input
    other = Torch.ones([]).requires_grad_
    grads = Engine.grad([@x.square], [@x, other], allow_unused: true)
    assert_nil grads.last
    assert_raises(RuntimeError) { Engine.grad([@x.square], [other]) }
  end

  def test_custom_function_and_hook
    @x.register_hook { |g| g.mul(4) }
    y = Square.apply([@x]).first
    GC.start
    y.backward
    assert_equal 24, @x.grad.item
  end

  def test_hook_exception
    @x.register_hook { raise ArgumentError, 'hook error' }
    assert_raises(ArgumentError) { @x.square.backward }
    assert @x.square.requires_grad
  end

  def test_no_grad
    Torch::NoGradGuard.new do |guard|
      refute @x.square.requires_grad
      guard.close
      assert @x.square.requires_grad
    end
    assert_raises(LocalJumpError) { Torch::NoGradGuard.new }
  end

  def test_inference_restoration
    assert_raises(ArgumentError) do
      Torch::InferenceMode.new do
        assert Torch::InferenceMode.is_enabled
        Torch::InferenceMode.new(false) { refute Torch::InferenceMode.is_enabled }
        raise ArgumentError
      end
    end
    refute Torch::InferenceMode.is_enabled
    assert @x.square.requires_grad
  end

  def test_invalid_args
    assert_raises(TypeError) { Engine.backward([1]) }
    assert_raises(TypeError) { Engine.grad([@x], [@x], create_graph: 1) }
  end
end

class AutogradContextTest < Minitest::Test
  def test_context_lifetime
    context = RbTorchAI::Autograd::AutogradContext.new
    context.set_materialize_grads(false)
    assert_empty context.get_non_differentiable
    context.mark_non_differentiable([RbTorchAI.ones([])])
    GC.start
    assert_equal 1, context.get_non_differentiable.size
    context.close
    assert_raises(RuntimeError) { context.get_saved_variables }
  end

  def test_roadmap_bindings
    plan = File.read(File.expand_path('../ROADMAP.md', __dir__), encoding: 'UTF-8')
    section = plan.split('## 0.4').fetch(1).split('## 0.5').first
    bindings = section.scan(/`(RbTorchAI::[\w:]+)([.#])([\w!=]+)` \| (?:CPU|CUDA) \|/)
    assert_equal 109, bindings.length
    bindings.each do |name, separator, method|
      owner = Object.const_get(name)
      assert separator == '.' ? owner.respond_to?(method) : owner.method_defined?(method), "#{name}#{method}"
    end
  end
end
