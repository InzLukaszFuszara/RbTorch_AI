# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

class TensorAccessTest < Minitest::Test
  T = RbTorchAI

  def test_index_returns_view
    x = T.zeros([2, 3])
    row = x[T.full([], 1, dtype: :int64)]
    assert row.is_alias_of(x)
    refute row.is_same(x)
    row.fill_(5)
    assert_equal 15, x[-1].sum.item
    assert_equal 0, x[0].sum.item
  end

  def test_invalid_index
    x = T.ones([2])
    [true, 0.5, 2, -3, T.ones([1]), T.ones([])].each do |index|
      assert_raises(RuntimeError) { x[index] }
    end
  end

  def test_concrete_dimensions
    x = T.ones([2, 3, 4], dtype: :float64)[1].transpose(0, 1)
    assert_equal 2, x.ndimension
    assert_equal [4, 3], x.sym_sizes
    assert_equal [1, 4], x.sym_strides
    assert_equal 3, x.sym_size(-1)
    assert_equal 1, x.sym_stride(0)
  end

  def test_storage_metadata
    x = T.ones([2, 3, 4], dtype: :float64)[1]
    assert_equal 12, x.sym_storage_offset
    assert_equal 12, x.sym_numel
    assert_equal 8, x.itemsize
    assert_equal 96, x.sym_nbytes
  end

  def test_cpu_metadata
    x = T.zeros([])
    assert_equal(-1, x.get_device)
    assert x.is_same(x.cpu)
    refute x.has_names
    refute x.is_alias_of(T.zeros([]))
    assert_raises(TypeError) { x.is_same(1) }
  end

  def test_data_views
    x = T.ones([1], requires_grad: true)
    [x.tensor_data, x.variable_data].each do |view|
      assert view.is_alias_of(x)
      refute view.requires_grad
    end
  end

  def test_conjugate
    x = T.full([], Complex(2, 3), dtype: :complex128)
    assert x.conj.is_conj
    assert_equal Complex(2, -3), x.conj.item
  end

  def test_graph_metadata
    x = T.full([], 2.0)
    assert_same x, x.set_requires_grad(true)
    assert x.is_leaf
    y = x * x
    refute y.is_leaf
    assert_equal 0, y.output_nr
    refute y.retains_grad
  end

  def test_retained_gradient
    x = T.full([], 2.0, requires_grad: true)
    y = x * x
    assert_nil y.retain_grad
    assert y.retains_grad
    (y + 3).backward
    assert_equal 1, y.grad.item
    assert_equal 4, x.grad.item
  end

  def test_gradient_errors
    x = T.ones([])
    assert_raises(TypeError) { x.set_requires_grad(1) }
    assert_raises(RuntimeError) { x.retain_grad }
  end
end
