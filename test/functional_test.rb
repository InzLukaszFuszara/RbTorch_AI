# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

class FunctionalTest < Minitest::Test
  F = RbTorchAI::Nn::Functional
  T = RbTorchAI

  # 100 funkcji z 0.5 i 10 dodanych w 1.6.
  def test_roadmap
    methods = roadmap_functions('## 0.5', '## 0.6')
    added = roadmap_functions('### 1.6', '### 1.7')
    assert_equal [100, 10], [methods.size, added.size]
    assert_equal (methods + added).sort, F.singleton_methods(false).map(&:to_s).sort
  end

  def test_linear_backward
    x = T.ones([1, 3]).requires_grad_
    y = F.linear(x, T.ones([2, 3]), bias: T.ones([2]))
    assert_equal 8, y.sum.item
    y.sum.backward
    assert_equal 6, x.grad.sum.item
  end

  def test_bilinear
    assert_equal 6, F.bilinear(T.ones([1, 2]), T.ones([1, 3]), T.ones([1, 2, 3])).item
  end

  def test_inplace
    x = T.from_blob([-2, 1], [2])
    assert_same x, F.relu(x, inplace: true)
    assert_equal 1, x.sum.item
    assert_raises(TypeError) { F.threshold(x, 2, 7, inplace: true, extra: true) }
    assert_equal 1, x.sum.item
  end

  def test_errors
    assert_raises(TypeError) { F.relu(nil) }
    assert_raises(TypeError) { F.softmax(T.ones([1])) }
    assert_raises(TypeError) { F.relu(T.ones([]), inplace: 1) }
    assert_raises(TypeError) { F.mse_loss(T.ones([]), T.ones([]), reduction: :invalid) }
    assert_raises(RuntimeError) { F.linear(T.ones([2, 3]), T.ones([2, 4])) }
  end

  def test_embedding
    table = T.arange(6, dtype: :float32).reshape([3, 2])
    ids = T.arange(2, dtype: :int64)
    assert_equal 6, F.embedding(ids, table).sum.item
    assert_equal 6, F.embedding_bag(ids.reshape([1, 2]), table, mode: :sum).sum.item
    assert_equal [2, 3], F.one_hot(ids, num_classes: 3).sizes
  end

  private

  def roadmap_functions(from, to)
    plan = File.read(File.expand_path('../ROADMAP.md', __dir__), encoding: 'UTF-8')
    plan.split(from).fetch(1).split(to).first.scan(/`RbTorchAI::Nn::Functional\.(\w+)`/).flatten
  end
end

class FunctionalActivationTest < Minitest::Test
  F = RbTorchAI::Nn::Functional
  T = RbTorchAI

  %i[celu elu gelu hardshrink hardtanh leaky_relu logsigmoid mish relu relu6 rrelu selu silu softplus
     softshrink softsign tanhshrink].each do |op|
    define_method("test_#{op}") do
      expected = { logsigmoid: -Math.log(2), softplus: Math.log(2) }.fetch(op, 0)
      assert_in_delta expected, F.public_send(op, T.zeros([1])).item, 1e-6
    end
  end

  %i[alpha_dropout dropout dropout2d dropout3d feature_alpha_dropout].each do |op|
    define_method("test_#{op}") do
      x = T.ones(op == :dropout3d ? [1, 1, 2, 2, 2] : [1, 1, 2, 2])
      assert T.equal(x, F.public_send(op, x, p: 0.8, training: false))
    end
  end

  def test_thresholds
    x = T.full([1], -2.0)
    assert_equal 4, F.threshold(x, threshold: 0, value: 4).item
    assert_equal(-1, F.prelu(x, T.full([1], 0.5)).item)
    assert_in_delta 0.5, F.glu(T.from_blob([1, 0], [2])).item
  end

  def test_probabilities
    x = T.ones([2, 4])
    assert_in_delta 2, F.softmax(x, dim: 1).sum.item
    assert_in_delta 2, F.softmin(x, 1).sum.item
    assert_in_delta 2, F.log_softmax(x, 1, dtype: :float64).exp.sum.item
  end

  def test_gumbel
    x = T.ones([2, 4])
    assert_in_delta 2, F.gumbel_softmax(x, hard: true).sum.item
  end
end

class FunctionalSpatialTest < Minitest::Test
  F = RbTorchAI::Nn::Functional
  T = RbTorchAI

  (1..3).each do |dim|
    define_method("test_conv#{dim}d") do
      x = T.ones([1, 1] + ([4] * dim))
      kernel = T.ones([1, 1] + ([2] * dim))
      output = F.public_send("conv#{dim}d", x, kernel, stride: 2)
      assert_equal [1, 1] + ([2] * dim), output.sizes
      assert_equal 2**dim, output.mean.item
      restored = F.public_send("conv_transpose#{dim}d", output, kernel, stride: 2)
      assert_equal x.sizes, restored.sizes
    end

    define_method("test_pool#{dim}d") do
      x = T.ones([1, 1] + ([2] * dim))
      assert_equal 1, F.public_send("avg_pool#{dim}d", x, 2).item
      assert_equal 1, F.public_send("max_pool#{dim}d", x, 2).item
      assert_equal 1, F.public_send("adaptive_avg_pool#{dim}d", x, 1).item
      assert_equal 1, F.public_send("adaptive_max_pool#{dim}d", x, 1).item
      assert_in_delta Math.sqrt(2**dim), F.public_send("lp_pool#{dim}d", x, 2, 2).item
    end

    define_method("test_unpool#{dim}d") do
      x = T.arange(2**dim, dtype: :float32).reshape([1, 1] + ([2] * dim))
      values, indices = F.public_send("max_pool#{dim}d_with_indices", x, 2)
      assert_equal (2**dim) - 1, indices.item
      y = F.public_send("max_unpool#{dim}d", values, indices, 2)
      assert_equal x.sizes, y.sizes
      assert_equal values.item, y.sum.item
    end
  end

  def test_fractional
    [2, 3].each do |dim|
      x = T.ones([1, 1] + ([4] * dim))
      y = F.public_send("fractional_max_pool#{dim}d", x, 2, output_size: [2] * dim)
      assert_equal 2**dim, y.sum.item
    end
  end

  def test_padding
    x = T.ones([1, 1, 3])
    assert_equal 7, F.pad(x, [1, 1], mode: :constant, value: 2).sum.item
    assert_equal x.sizes, F.conv1d(x, x, padding: :same).sizes
    assert_equal 3, F.conv1d(x, x, padding: [0]).item
  end

  def test_layouts
    x = T.arange(16, dtype: :float32).reshape([1, 1, 4, 4])
    blocks = F.unfold(x, [2, 2], stride: 2)
    assert T.equal(x, F.fold(blocks, [4, 4], 2, stride: 2))
    assert T.equal(x, F.pixel_shuffle(F.pixel_unshuffle(x, 2), 2))
    assert_equal [1, 1, 8, 8], F.interpolate(x, size: [8, 8], mode: :nearest).sizes
  end

  def test_optional_dimensions
    x = T.ones([1, 1, 4, 6])
    assert_equal [1, 1, 4, 2], F.adaptive_avg_pool2d(x, [nil, 2]).sizes
    y = F.interpolate(x, scale_factor: [0.5, 0.5], recompute_scale_factor: false)
    assert_equal [1, 1, 2, 3], y.sizes
    assert_raises(RuntimeError) { F.avg_pool2d(x, [2, 2, 2]) }
  end

  def test_grid
    image = T.ones([1, 1, 3, 3])
    theta = T.from_blob([1, 0, 0, 0, 1, 0], [1, 2, 3])
    grid = F.affine_grid(theta, image.sizes, align_corners: false)
    assert T.allclose(image, F.grid_sample(image, grid, mode: :bilinear, align_corners: false))
  end
end

class FunctionalNormTest < Minitest::Test
  F = RbTorchAI::Nn::Functional
  T = RbTorchAI

  def test_norms
    x = T.ones([2, 2, 3])
    assert_in_delta 0, F.layer_norm(x, [3]).sum.item
    assert_in_delta 0, F.group_norm(x, 1).sum.item
    assert_in_delta 0, F.instance_norm(x).sum.item
  end

  def test_batch_and_local_norm
    x = T.ones([2, 2, 3])
    assert_in_delta 1, F.batch_norm(x, T.zeros([2]), T.ones([2])).mean.item
    assert_in_delta 1, F.local_response_norm(x, 1, alpha: 0).mean.item
  end

  def test_distances
    x = T.ones([2, 3])
    assert_in_delta 1, F.cosine_similarity(x, x).mean.item
    assert_in_delta 0, F.pairwise_distance(x, x, eps: 0).sum.item
    assert_in_delta 0, F.pdist(x, p: 1).item
  end

  def test_normalize
    x = T.ones([2, 3])
    out = T.zeros_like(x)
    assert_same out, F.normalize(x, p: 1, dim: 1, out: out)
    assert_in_delta 1, out.sum([1]).mean.item
  end
end

class FunctionalLossTest < Minitest::Test
  F = RbTorchAI::Nn::Functional
  T = RbTorchAI

  def setup
    @x = T.zeros([2, 3])
    @y = T.ones([2, 3])
    @labels = T.zeros([2], dtype: :int64)
  end

  { mse_loss: 1, l1_loss: 1, smooth_l1_loss: 0.5, huber_loss: 0.5,
    soft_margin_loss: Math.log(2), multilabel_soft_margin_loss: Math.log(2),
    binary_cross_entropy_with_logits: Math.log(2), poisson_nll_loss: 1 }.each do |op, expected|
    define_method("test_#{op}") do
      assert_in_delta expected, F.public_send(op, @x, @y).item
    end
  end

  def test_classification
    assert_in_delta Math.log(3), F.cross_entropy(@x, @labels).item
    assert_in_delta Math.log(3), F.nll_loss(F.log_softmax(@x, 1), @labels).item
    assert_in_delta 0, F.binary_cross_entropy(@y, @y).item
  end

  def test_reductions
    assert_in_delta 0, F.kl_div(@x, @y, reduction: :sum).item
    assert_equal 6, F.mse_loss(@x, @y, reduction: :sum).item
  end

  def test_margins
    assert_in_delta 2.0 / 3, F.multi_margin_loss(@x, @labels).item
    targets = T.full([2, 3], -1, dtype: :int64)
    assert_in_delta 0, F.multilabel_margin_loss(@x, targets).item
  end

  def test_ranking
    assert_in_delta 1, F.margin_ranking_loss(@x, @y, @y).item
    assert_in_delta 0, F.hinge_embedding_loss(@x, @y).item
    assert_in_delta 0, F.cosine_embedding_loss(@y, @y, T.ones([2])).item
  end

  def test_triplets
    assert_in_delta 0, F.triplet_margin_loss(@x, @x, @y).item
    distance = ->(left, right) { left.sub(right).abs.sum([1]) }
    loss = F.triplet_margin_with_distance_loss(@x, @x, @y, distance_function: distance, margin: 4)
    assert_in_delta 1, loss.item
  end

  def test_distance_exception
    failing = ->(_x, _y) { raise ArgumentError, 'distance failed' }
    error = assert_raises(ArgumentError) do
      F.triplet_margin_with_distance_loss(@x, @x, @y, distance_function: failing)
    end
    assert_equal 'distance failed', error.message
  end

  def test_reduction_backward
    x = T.ones([2, 3]).requires_grad_
    loss = F.mse_loss(x, @x, reduction: :none)
    assert_equal x.sizes, loss.sizes
    loss.sum.backward
    assert_equal 12, x.grad.sum.item
  end

  def test_ctc
    probabilities = F.log_softmax(T.zeros([1, 1, 2]), 2)
    one = T.ones([1], dtype: :int64)
    assert_in_delta Math.log(2), F.ctc_loss(probabilities, one, one, one).item
  end
end
