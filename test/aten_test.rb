# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'
require_relative 'libtorch_changes'

class AtenTest < Minitest::Test
  Torch = RbTorchAI

  def test_roadmap
    names = roadmap_names
    assert_equal 1022, names.uniq.size
    assert_empty names - Torch.singleton_methods(false).map(&:to_s) - LibTorchChanges.removed_names('RbTorchAI.')
  end

  def roadmap_names
    roadmap = File.read(File.expand_path('../ROADMAP.md', __dir__), encoding: 'UTF-8')
    section = roadmap.split('## 0.2').fetch(1).split('## 0.3').first
    section.scan(/`RbTorchAI\.(\w+)`/).flatten
  end

  def test_factories
    assert_equal 9, Torch.arange(1, 6, 2).sum.item
    assert_equal 3, Torch.full([2], 3, dtype: :float32).mean.item
    assert_equal 2, Torch.eye(2).sum.item
  end

  def test_factory_shapes
    assert_equal 0, Torch.zeros_like(Torch.ones([5])).sum.item
    assert_equal [2, 0], Torch.empty([2, 0]).sizes
    assert_equal [2, 1], Torch.rand([2, 1]).sizes
  end

  def test_tensor_and_scalar_overloads
    x = Torch.arange(4)
    assert_equal 14, Torch.add(x, 1, alpha: 2).sum.item
    assert_equal 18, Torch.add(x, x, alpha: 2).sum.item
    assert_equal 6, x.sum.item
  end

  def test_result_type
    x = Torch.arange(4)
    assert_equal :int64, Torch.result_type(x, x)
    assert_equal :float64, Torch.result_type(x, Torch.ones([], dtype: :float64))
  end

  def test_lists_and_dimensions
    x = Torch.reshape(Torch.arange(6), [2, 3])
    assert_equal 3, Torch.size(x, 1)
    assert_equal 3, Torch.stride(x, 0)
    assert_equal [2, 1], Torch.sum(x, [1], keepdim: true).sizes
  end

  def test_lists
    x = Torch.reshape(Torch.arange(6), [2, 3])
    assert_equal [2, 6], Torch.cat([x, x], 1).sizes
    assert_equal [2, 2, 3], Torch.stack([x, x]).sizes
    assert_equal [[2, 2], [2, 1]], Torch.split(x, 2, 1).map(&:sizes)
    assert_equal [3, 2], Torch.reshape_symint(x, [3, 2]).sizes
  end

  def test_multiple_outputs
    values, indices = Torch.max(Torch.from_blob([4, 7, 2], [3]), 0)
    assert_equal 7, values.item
    assert_equal 1, indices.item
    assert Torch.equal(values, Torch.full([], 7.0))
  end

  def test_blob_lifetime
    data = [1, 2.5, 3, 4]
    x = Torch.for_blob(data, [2, 2]).make_tensor
    data.clear
    GC.start
    assert_equal 10.5, x.sum.item
    assert_raises(RuntimeError) { Torch.from_blob([1], [2]) }
    assert_raises(RuntimeError) { Torch.for_blob([], [-1]) }
    assert_raises(TypeError) { Torch.from_blob([nil], [1]) }
  end

  def test_scalar_types
    assert_equal (2**55) + 1, Torch.full([], (2**55) + 1).item
    assert_equal true, Torch.eq(Torch.ones([]), 1).item
    assert_equal Complex(1, 2), Torch.complex(Torch.ones([]), Torch.full([], 2.0)).item
  end

  %i[sin cos tan tanh relu exp sqrt log neg square sum mean min max].each do |op|
    define_method("test_#{op}_matches_tensor") do
      x = Torch.from_blob([0.25, 0.5, 0.75], [3])
      assert Torch.allclose(Torch.public_send(op, x), x.public_send(op))
    end
  end

  def test_invalid_arguments
    assert_raises(TypeError) { Torch.ones([2], dtype: :unknown) }
    assert_raises(TypeError) { Torch.ones([2], typo: 2) }
    assert_raises(TypeError) { Torch.add(1, 2) }
    assert_raises(TypeError) { Torch.cat([1]) }
    assert_raises(RangeError) { Torch.ones([2**100]) }
    assert_raises(RuntimeError) { Torch.reshape(Torch.ones([3]), [2]) }
  end
end
