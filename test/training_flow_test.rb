# frozen_string_literal: true

require 'minitest/autorun'
require 'tempfile'
require 'rbtorch_ai'

# Zachowania, na których opiera się pętla treningowa: gradienty, zamrożone wagi i statystyki warstw.
class TrainingFlowTest < Minitest::Test
  T = RbTorchAI
  NN = T::Nn

  def setup
    T.manual_seed(7)
    @x = T.randn([4, 3], dtype: :float64)
    @first = NN::LinearImpl.new(3, 5)
    @last = NN::LinearImpl.new(5, 1)
    @model = NN::Sequential.new(@first, NN::TanhImpl.new, @last)
    @model.to(:float64)
  end

  def test_gradients_match_finite_differences
    loss(@x).backward
    @model.named_parameters.each do |name, parameter|
      numeric = numeric_gradient(parameter)
      assert T.allclose(parameter.grad, numeric, 1e-6, 1e-8), "#{name}: #{parameter.grad} != #{numeric}"
    end
  end

  def test_accumulated_gradients_match_full_batch
    loss(@x).backward
    full = snapshot(@model, &:grad)
    @model.zero_grad
    @x.split(1).each { |row| (loss(row) / 4).backward }
    accumulated = snapshot(@model, &:grad)
    assert(full.zip(accumulated).all? { |pair| T.allclose(*pair) })
  end

  def test_frozen_layer_is_not_updated
    @first.parameters.each { |parameter| parameter.requires_grad_(false) }
    before = snapshot(@model)
    train_step(T::Optim::AdamW.new(@model.parameters, lr: 0.1, weight_decay: 0.5))
    assert_equal [nil, nil], @first.parameters.map(&:grad)
    unchanged = before.zip(snapshot(@model)).map { |pair| T.equal(*pair) }
    assert_equal [true, true, false, false], unchanged
  end

  def test_changed_saved_tensor_fails_backward
    weight = T.ones([2]).requires_grad_
    hidden = weight * 2
    result = hidden.square.sum
    hidden.add_(1)
    error = assert_raises(RuntimeError) { result.backward }
    assert_match(/modified by an inplace operation/, error.message)
    assert_nil weight.grad
  end

  def test_batch_norm_statistics
    layer = NN::BatchNorm1dImpl.new(1)
    layer.forward(T.tensor([[1.0], [3.0]]))
    assert_statistics layer
    layer.eval
    # (2 - 0.2) / sqrt(1.1 + 1e-5)
    assert_in_delta 1.716225, layer.forward(T.full([2, 1], 2.0))[0].item, 1e-5
    assert_statistics layer
    assert_statistics restore(layer, NN::BatchNorm1dImpl.new(1))
  end

  private

  def loss(input)
    @model.forward(input).square.mean
  end

  def train_step(optimizer)
    loss(@x).backward
    optimizer.step
  end

  # Kopie parametrów albo tensorów wybranych blokiem.
  def snapshot(model)
    model.parameters.map { |parameter| (block_given? ? yield(parameter) : parameter).detach.clone }
  end

  # Iloraz różnicowy centralny dla każdego elementu parametru.
  def numeric_gradient(parameter, step = 1e-5)
    T::NoGradGuard.new do
      flat = parameter.view([-1])
      values = Array.new(flat.numel) do |index|
        element = flat.select(0, index)
        upper = shifted_loss(element, step)
        lower = shifted_loss(element, -step)
        (upper - lower) / (2 * step)
      end
      T.tensor(values, dtype: :float64).view(parameter.sizes)
    end
  end

  def shifted_loss(element, step)
    original = element.item
    element.fill_(original + step)
    loss(@x).item
  ensure
    element.fill_(original)
  end

  # Średnia partii to 2, a wariancja nieobciążona 2. Momentum wynosi 0,1.
  def assert_statistics(layer)
    buffers = layer.named_buffers
    assert_in_delta 0.2, buffers.fetch('running_mean').item, 1e-6
    assert_in_delta 1.1, buffers.fetch('running_var').item, 1e-6
    assert_equal 1, buffers.fetch('num_batches_tracked').item
  end

  def restore(source, target)
    Tempfile.create do |file|
      T.save(source, file.path)
      T.load(target, file.path)
    end
  end
end
