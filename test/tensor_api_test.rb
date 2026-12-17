# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'
require_relative 'libtorch_changes'

class TensorCoverageTest < Minitest::Test
  Torch = RbTorchAI
  Tensor = Torch::Tensor
  PLAN = File.read(File.expand_path('../ROADMAP.md', __dir__), encoding: 'UTF-8')
  ROADMAP = PLAN.split('## 0.3').fetch(1).split('## 0.4').first

  def test_module_coverage
    names = ROADMAP.scan(/`RbTorchAI\.(\w+)`/).flatten
    assert_equal 1693, names.uniq.size
    assert_empty names - Torch.singleton_methods(false).map(&:to_s) - LibTorchChanges.removed_names('RbTorchAI.')
  end

  def test_method_coverage
    names = ROADMAP.scan(/`RbTorchAI::Tensor#(\w+)`/).flatten
    methods = Tensor.instance_methods(false).map(&:to_s)
    assert_equal 561, names.uniq.size
    assert_empty names + %w[backward grad] - methods - LibTorchChanges.removed_names('RbTorchAI::Tensor#')
    assert_respond_to Tensor, :new
  end

  # Metody dodane po 0.3 są opisane w późniejszych sekcjach ROADMAP.md
  # lub w tabelach audytu. coerce jest wyłącznie protokołem Ruby.
  def test_registered_methods
    tables = Dir[File.expand_path('../audit/*.tsv', __dir__)].map { |path| File.read(path, encoding: 'UTF-8') }
    registered = tables.push(PLAN).join("\n")
    unregistered = Tensor.instance_methods(false).map(&:to_s) - %w[backward grad coerce]
    assert_empty(unregistered.reject { |name| registered.include?("RbTorchAI::Tensor##{name}") })
  end
end

class TensorApiTest < Minitest::Test
  Torch = RbTorchAI
  Tensor = Torch::Tensor

  def setup
    @x = Torch.arange(6, dtype: :float32).reshape([2, 3])
  end

  def test_metadata
    assert_equal 2, @x.dim
    assert_equal [3, 1], @x.strides
    assert_equal 3, @x.stride(0)
    assert_equal 3, @x.size(-1)
    assert_equal :strided, @x.layout
    assert_equal :float32, @x.scalar_type
    assert_equal 'cpu', @x.device
    assert @x.is_cpu
  end

  def test_copy_constructor
    copy = Tensor.new(@x)
    refute_same @x, copy
    assert_equal @x.data_ptr, copy.data_ptr
    assert_raises(RuntimeError) { Tensor.new.sum }
  end

  def test_in_place_and_views
    view = @x.view([6])
    assert_same @x, @x.add_(1)
    assert_same view, view.mul_(2)
    assert_equal 42, @x.sum.item
    assert_equal [2, 3], @x.sizes
    assert_same @x, Torch.zero_(@x)
    assert_equal 0, view.sum.item
  end

  def test_copy_and_contiguous
    y = @x.transpose(0, 1).contiguous
    assert_equal [2, 1], y.strides
    refute_equal @x.data_ptr, y.data_ptr
    assert_same @x, @x.copy_(Torch.ones([3]))
    assert_equal 6, @x.sum.item
    assert_equal 15, y.sum.item
  end

  def test_out_arguments
    out = Torch.zeros_like(@x)
    assert_same out, Torch.add_out(out, @x, @x, alpha: 2)
    assert_equal 45, out.sum.item
    assert_same out, Torch.add_outf(@x, 1, 2, out)
    assert_equal 27, out.sum.item
    assert_equal 15, @x.sum.item
  end

  def test_multiple_outputs
    values = Torch.zeros([2])
    indices = Torch.zeros([2], dtype: :int64)
    result = Torch.max_out(values, indices, @x, 1)
    assert_same values, result.first
    assert_same indices, result.last
    assert_equal 7, values.sum.item
    assert_equal 4, indices.sum.item
  end

  def test_receiver_position_and_overloads
    assert_equal 12, @x.where(@x.gt(2), 0).sum.item
    assert_equal [2, 1], @x.sum([1], keepdim: true).sizes
    assert_equal 30, @x.mul(2).sum.item
  end

  def test_type_conversion
    assert_equal :float64, @x.to(:float64).scalar_type
    assert_equal :int32, @x.to(dtype: :int32).scalar_type
  end

  def test_grad_flags
    refute @x.requires_grad
    assert_same @x, @x.requires_grad_
    assert @x.requires_grad
    assert_kind_of(Integer, @x.register_hook { |gradient| gradient })
    GC.start
    assert_raises(RuntimeError) { @x.add_(1) }
    refute @x.requires_grad_(false).requires_grad
  end

  %i[abs acos asin atan ceil cos exp floor log neg reciprocal round rsqrt sin sqrt square tan tanh].each do |op|
    define_method("test_#{op}_variants") do
      x = Torch.from_blob([0.25, 0.75], [2])
      expected = Torch.public_send(op, x)
      out = Torch.zeros_like(x)
      assert_same out, Torch.public_send("#{op}_out", out, x)
      assert Torch.allclose(expected, out)
      out.zero_
      assert_same out, Torch.public_send("#{op}_outf", x, out)
      assert Torch.allclose(expected, out)
      assert_same x, x.public_send("#{op}_")
      assert Torch.allclose(expected, x)
    end
  end

  def test_errors
    assert_raises(TypeError) { @x.add_(nil) }
    assert_raises(TypeError) { Torch.add_out(nil, @x, @x) }
    assert_raises(RuntimeError) { @x.view([8]) }
    assert_raises(RuntimeError) { @x.add_(Torch.ones([4])) }
    assert_equal 15, @x.sum.item
  end
end
