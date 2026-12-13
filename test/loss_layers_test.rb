# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

class LossLayerTest < Minitest::Test
  NN = RbTorchAI::Nn
  T = RbTorchAI

  def setup
    @zeros = T.zeros([2, 3])
    @ones = T.ones([2, 3])
    @labels = T.zeros([2], dtype: :int64)
  end

  { L1: 1, MSE: 1, SmoothL1: 0.5, Huber: 0.5, PoissonNLL: 1, HingeEmbedding: 0,
    SoftMargin: Math.log(2), MultiLabelSoftMargin: Math.log(2), BCEWithLogits: Math.log(2) }.each do |name, value|
    define_method("test_#{name.downcase}") do
      layer = NN.const_get("#{name}LossImpl").new
      assert_in_delta value, layer.forward(@zeros, @ones).item, 1e-5
    end
  end

  def test_sum_reduction
    assert_equal 6, NN::MSELossImpl.new(reduction: :sum).forward(@zeros, @ones).item
  end

  def test_classification
    logits = @zeros.log_softmax(1)
    assert_in_delta Math.log(3), NN::NLLLossImpl.new.forward(logits, @labels).item
    assert_in_delta Math.log(3), NN::CrossEntropyLossImpl.new.forward(@zeros, @labels).item
  end

  def test_binary_and_kl
    logits = @zeros.log_softmax(1)
    assert_in_delta Math.log(2), NN::BCELossImpl.new.forward(@zeros.sigmoid, @ones).item
    assert_in_delta 0, NN::KLDivLossImpl.new(reduction: :sum).forward(logits, logits.exp).item
  end

  def test_margins
    assert_in_delta 0, NN::MarginRankingLossImpl.new.forward(@ones, @zeros, @ones).item
    assert_in_delta 0, NN::CosineEmbeddingLossImpl.new.forward(@ones, @ones, T.ones([2])).item
    assert_in_delta 2.0 / 3, NN::MultiMarginLossImpl.new.forward(@zeros, @labels).item
  end

  def test_triplets
    assert_in_delta 0, NN::TripletMarginLossImpl.new.forward(@ones, @ones, @zeros).item
    assert_in_delta 0, NN::TripletMarginWithDistanceLossImpl.new.forward(@ones, @ones, @zeros).item
  end

  def test_pretrained
    ids = T.arange(2, dtype: :int64)
    weights = T.ones([3, 2])
    assert_equal 4, NN::Embedding.from_pretrained(weights).forward(ids).sum.item
    bag = NN::EmbeddingBag.from_pretrained(weights, mode: :sum)
    assert_equal 4, bag.forward(ids.reshape([1, 2])).sum.item
  end

  def test_bilinear
    assert_equal [2, 4], NN::BilinearImpl.new(2, 3, 4).forward(T.ones([2, 2]), @zeros).sizes
  end

  def test_empty_labels
    targets = T.full([2, 3], -1, dtype: :int64)
    assert_in_delta 0, NN::MultiLabelMarginLossImpl.new.forward(@zeros, targets).item
  end

  def test_ctc
    probabilities = T.zeros([1, 1, 2]).log_softmax(2)
    one = T.ones([1], dtype: :int64)
    assert_in_delta Math.log(2), NN::CTCLossImpl.new.forward(probabilities, one, one, one).item
  end
end
