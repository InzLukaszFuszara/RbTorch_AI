# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

class ActivationLayerTest < Minitest::Test
  NN = RbTorchAI::Nn
  T = RbTorchAI

  %w[CELU ELU GELU Hardshrink Hardtanh Identity LeakyReLU LogSigmoid Mish PReLU RReLU ReLU ReLU6 SELU
     SiLU Sigmoid Softplus Softshrink Softsign Tanh Tanhshrink].each do |name|
    define_method("test_#{name.downcase}") do
      expected = { 'LogSigmoid' => -Math.log(2), 'Sigmoid' => 0.5, 'Softplus' => Math.log(2) }.fetch(name, 0)
      layer = NN.const_get("#{name}Impl").new
      assert_in_delta expected, layer.forward(T.zeros([1, 1])).item, 1e-6
    end
  end

  %w[Dropout Dropout2d Dropout3d AlphaDropout FeatureAlphaDropout].each do |name|
    define_method("test_#{name.downcase}") do
      layer = NN.const_get("#{name}Impl").new(p: 0.8)
      layer.eval
      x = T.ones(name == 'Dropout3d' ? [1, 1, 2, 2, 2] : [1, 1, 2, 2])
      assert T.equal(x, layer.forward(x))
    end
  end

  def test_probabilities
    x = T.ones([1, 2])
    assert_in_delta 1, NN::SoftmaxImpl.new(1).forward(x).sum.item
    assert_in_delta 1, NN::SoftminImpl.new(1).forward(x).sum.item
  end

  def test_log_softmax
    x = T.ones([1, 2])
    assert_in_delta 1, NN::LogSoftmaxImpl.new(1).forward(x).exp.sum.item
  end

  def test_other_activations
    x = T.ones([1, 2, 1, 1])
    assert_in_delta 1, NN::Softmax2dImpl.new.forward(x).sum.item
    assert_in_delta 0.731, NN::GLUImpl.new(dim: 1).forward(x).item
    assert_equal 4, NN::ThresholdImpl.new(2, 4).forward(T.ones([])).item
  end

  def test_reshape
    x = T.ones([2, 3, 4])
    y = NN::FlattenImpl.new.forward(x)
    assert_equal [2, 12], y.sizes
    assert_equal x.sizes, NN::UnflattenImpl.new(1, [3, 4]).forward(y).sizes
  end

  def test_norms
    x = T.ones([2, 2, 3])
    assert_in_delta 0, NN::LayerNormImpl.new([3]).forward(x).sum.item
    assert_in_delta 0, NN::GroupNormImpl.new(1, 2).forward(x).sum.item
    assert_in_delta 1, NN::LocalResponseNormImpl.new(1, alpha: 0).forward(x).mean.item
  end
end

class SpatialLayerTest < Minitest::Test
  NN = RbTorchAI::Nn
  T = RbTorchAI

  (1..3).each do |dim|
    define_method("test_pool#{dim}d") do
      x = T.ones([1, 1] + ([2] * dim))
      %w[AvgPool MaxPool AdaptiveAvgPool AdaptiveMaxPool].each do |name|
        kernel = name.start_with?('Adaptive') ? 1 : 2
        layer = NN.const_get("#{name}#{dim}dImpl").new(kernel)
        assert_equal 1, layer.forward(x).item
      end
      lp = NN.const_get("LPPool#{dim}dImpl").new(2, 2)
      assert_in_delta Math.sqrt(2**dim), lp.forward(x).item
    end

    define_method("test_unpool#{dim}d") do
      x = T.arange(2**dim, dtype: :float32).reshape([1, 1] + ([2] * dim))
      pool = NN.const_get("MaxPool#{dim}dImpl").new(2)
      values, indices = pool.forward_with_indices(x)
      unpool = NN.const_get("MaxUnpool#{dim}dImpl").new(2)
      assert_equal values.item, unpool.forward(values, indices).sum.item
    end

    define_method("test_conv#{dim}d") do
      x = T.ones([1, 1] + ([4] * dim))
      layer = NN.const_get("Conv#{dim}dImpl").new(1, 2, 2, stride: 2, bias: false)
      y = layer.forward(x)
      assert_equal [1, 2] + ([2] * dim), y.sizes
      transposed = NN.const_get("ConvTranspose#{dim}dImpl").new(2, 1, 2, stride: 2)
      assert_equal x.sizes, transposed.forward(y).sizes
    end
  end

  def test_fractional
    [2, 3].each do |dim|
      layer = NN.const_get("FractionalMaxPool#{dim}dImpl").new(2, output_size: 2)
      x = T.ones([1, 1] + ([4] * dim))
      assert_equal 2**dim, layer.forward(x).sum.item
      assert_equal 2, layer.forward_with_indices(x).size
    end
  end
end

class RecurrentLayerTest < Minitest::Test
  NN = RbTorchAI::Nn
  T = RbTorchAI

  %w[RNN GRU LSTM].each do |name|
    define_method("test_#{name.downcase}") do
      layer = NN.const_get("#{name}Impl").new(3, 4)
      x = T.ones([2, 1, 3])
      values, state = layer.forward(x)
      assert_equal [2, 1, 4], values.sizes
      assert_equal values.sizes, layer.forward(x, state).first.sizes
      cell = NN.const_get("#{name}CellImpl").new(3, 4)
      result = cell.forward(T.ones([1, 3]))
      assert_equal [1, 4], (name == 'LSTM' ? result.first : result).sizes
    end

    define_method("test_packed_#{name.downcase}") do
      layer = NN.const_get("#{name}Impl").new(3, 4)
      lengths = T.arange(1, 3)
      seq = NN::Utils::Rnn.pack_padded_sequence(T.ones([2, 2, 3]), lengths, enforce_sorted: false)
      out, = layer.forward_with_packed_input(seq)
      assert_equal [3, 4], out.data.sizes
      assert_equal 3, out.batch_sizes.sum.item
      assert_equal :float64, out.to(:float64).data.scalar_type
      assert_equal 1, seq.sorted_indices.sum.item
      assert_equal 1, seq.unsorted_indices.sum.item
    end
  end

  def test_attention
    x = T.ones([3, 1, 4])
    attention = NN::MultiheadAttentionImpl.new(4, 2)
    result, weights = attention.forward(x, x, x)
    assert_equal x.sizes, result.sizes
    assert_equal [1, 3, 3], weights.sizes
  end

  def test_transformer
    src = T.ones([3, 1, 4])
    tgt = T.ones([2, 1, 4])
    model = NN::TransformerImpl.new(4, 2, num_encoder_layers: 1, num_decoder_layers: 1, dim_feedforward: 8)
    mask = NN::TransformerImpl.generate_square_subsequent_mask(2)
    assert_equal tgt.sizes, model.forward(src, tgt, tgt_mask: mask).sizes
  end

  def test_encoder_decoder
    x = T.ones([2, 1, 4])
    encoder_layer = NN::TransformerEncoderLayerImpl.new(4, 2, dim_feedforward: 8)
    decoder_layer = NN::TransformerDecoderLayerImpl.new(4, 2, dim_feedforward: 8)
    encoder = NN::TransformerEncoderImpl.new(encoder_layer, 1)
    decoder = NN::TransformerDecoderImpl.new(decoder_layer, 1)
    assert_equal x.sizes, decoder.forward(x, encoder.forward(x)).sizes
    assert_equal x.sizes, decoder_layer.forward(x, encoder_layer.forward(x)).sizes
  end
end
