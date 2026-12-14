# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

class FactoryOptionsTest < Minitest::Test
  T = RbTorchAI

  def test_leaf_gradient
    options = { dtype: :float64, requires_grad: true }.freeze
    x = T.full([2], 3.0, **options)
    assert x.requires_grad
    x.square.sum.backward
    gradient = x.grad
    assert_equal :float64, gradient.scalar_type
    assert_equal [2], gradient.sizes
    assert T.equal(gradient, T.full([2], 6.0, dtype: :float64))
  end

  def test_factory_inside_no_grad
    T::NoGradGuard.new do
      x = T.ones([], requires_grad: true)
      assert x.requires_grad
      refute x.square.requires_grad
      refute T.zeros_like(x, requires_grad: false).requires_grad
    end
  end

  def test_empty_and_symbolic_shapes
    x = T.zeros_symint([0, 3], requires_grad: true)
    assert x.requires_grad
    assert_equal [0, 3], x.sizes
    assert T.randn_like(x, requires_grad: true).requires_grad
  end

  def test_invalid_options
    assert_raises(TypeError) { T.ones([1], requires_grad: 1) }
    assert_raises(RuntimeError) { T.ones([1], dtype: :int64, requires_grad: true) }
    assert_raises(TypeError) { T.sin(T.ones([]), requires_grad: true) }
    assert_raises(TypeError) { T.normal(T.ones([1]), 1.0, requires_grad: true) }
  end
end
