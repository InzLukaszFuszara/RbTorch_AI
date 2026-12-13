# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

class TensorTest < Minitest::Test
  def setup
    @ones = RbTorchAI.ones([2, 3])
  end

  def test_factories
    assert_equal [2, 3], @ones.sizes
    assert_equal 6.0, @ones.sum.item
    assert_equal 0.0, RbTorchAI.zeros([]).item
    assert_equal [0], RbTorchAI.zeros([0]).sizes
  end

  def test_shapes
    assert_equal [6], @ones.flatten.sizes
    assert_equal [3], RbTorchAI.ones([1, 3]).squeeze.sizes
    assert_equal 3.0, @ones.matmul(RbTorchAI.ones([3, 1])).mean.item
  end

  def test_errors
    assert_raises(TypeError) { RbTorchAI.ones([1.5]) }
    assert_raises(RuntimeError) { RbTorchAI.zeros([-1]) }
    assert_raises(RuntimeError) { @ones.item }
    assert_raises(TypeError) { @ones.mul(Object.new) }
    assert_raises(RuntimeError) { @ones.add(RbTorchAI.ones([4])) }
  end

  %i[abs sqrt square relu floor ceil round reciprocal rsqrt sign clone detach mean prod max min].each do |op|
    define_method("test_#{op}") do
      assert_equal 1.0, @ones.public_send(op).mean.item
    end
  end

  { exp: Math::E, log: 0, sin: Math.sin(1), cos: Math.cos(1), tan: Math.tan(1),
    tanh: Math.tanh(1), sigmoid: 1 / (1 + Math.exp(-1)), neg: -1 }.each do |op, expected|
    define_method("test_#{op}") do
      assert_in_delta expected, @ones.public_send(op).mean.item, 1e-6
    end
  end

  { add: 3, sub: -1, mul: 2, div: 0.5, pow: 1, maximum: 2, minimum: 1 }.each do |op, expected|
    define_method("test_#{op}") do
      assert_equal expected, @ones.public_send(op, @ones.add(@ones)).mean.item
    end
  end
end
