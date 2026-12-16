# frozen_string_literal: true

require 'minitest/autorun'
require 'tempfile'
require 'rbtorch_ai'

class OptimTest < Minitest::Test
  T = RbTorchAI
  O = T::Optim

  def setup
    @weight = T.ones([1]).requires_grad_
    @sgd = O::SGD.new([@weight], lr: 0.1)
  end

  def test_sgd
    @weight.square.sum.backward
    @sgd.step
    assert_in_delta 0.8, @weight.item
    @sgd.zero_grad(false)
    assert_equal 0, @weight.grad.item
    @sgd.zero_grad
    assert_nil @weight.grad
  end

  { Adam: 0.9, AdamW: 0.899, Adagrad: 0.9, RMSprop: 0.0 }.each do |name, expected|
    define_method("test_#{name.downcase}") do
      optimizer = O.const_get(name).new([@weight], lr: 0.1)
      @weight.square.sum.backward
      optimizer.step
      assert_in_delta expected, @weight.item, 1e-5
      assert_instance_of O.const_get(:"#{name}ParamState"), optimizer.state.fetch(@weight).clone
    end
  end

  def test_lbfgs
    optimizer = O::LBFGS.new([@weight])
    loss = optimizer.step do
      optimizer.zero_grad
      value = @weight.square.sum
      value.backward
      value
    end
    assert_in_delta 1, loss.item
    assert_in_delta 0, @weight.item
    assert_raises(RuntimeError) { optimizer.step }
  end

  def test_callback_failure
    error = assert_raises(ArgumentError) { @sgd.step { raise ArgumentError, 'loss' } }
    assert_equal 'loss', error.message
    assert_in_delta 4, @sgd.step { T.full([1], 4) }.item
  end

  def test_groups
    old = @sgd.param_groups.first.options
    options = @sgd.defaults.clone
    options.set_lr(0.5)
    @sgd.add_param_group(O::OptimizerParamGroup.new([T.ones([1])], options))
    assert_in_delta 0.1, old.get_lr
    assert_in_delta 0.5, @sgd.param_groups.last.options.get_lr
  end

  def test_group_replacement
    group = @sgd.param_groups.first
    assert group.has_options
    options = @sgd.defaults.clone
    options.set_lr(0.25)
    group.set_options(options)
    @weight.sum.backward
    @sgd.step
    assert_in_delta 0.75, @weight.item
  end

  def test_append
    @sgd.add_parameters([T.ones([1])])
    assert_equal 2, @sgd.size
    assert_same @weight, @sgd.parameters.first
  end

  def test_archive
    optimizer = O::Adam.new([@weight])
    @weight.sum.backward
    optimizer.step
    restored = O::Adam.new([@weight])
    Tempfile.create do |file|
      optimizer.save(file.path)
      restored.load(file.path)
    end
    assert_equal 1, restored.state.size
  end

  def test_options_archive
    copy = @sgd.defaults.clone
    Tempfile.create do |file|
      copy.serialize(file.path)
      copy.set_lr(0.8)
      copy.serialize(file.path, load: true)
    end
    assert_in_delta 0.1, copy.get_lr
  end

  def test_invalid_settings
    assert_raises(RuntimeError) { O::Adam.new([@weight], betas: [1, 0]) }
    assert_raises(RuntimeError) { O::StepLR.new(@sgd, 0) }
    assert_raises(TypeError) { O::SGD.new([1], lr: 1) }
  end
end

class SchedulerTest < Minitest::Test
  O = RbTorchAI::Optim

  def setup
    @sgd = O::SGD.new([RbTorchAI.ones([1])], lr: 0.1)
  end

  def test_step_lr
    schedule = O::StepLR.new(@sgd, 2, 0.5)
    3.times { schedule.step }
    assert_in_delta 0.05, @sgd.param_groups.first.options.get_lr
    schedule.close
    assert_raises(IOError) { schedule.step }
  end

  def test_plateau
    schedule = O::ReduceLROnPlateauScheduler.new(@sgd, patience: 0, factor: 0.25)
    schedule.step(1)
    schedule.step(2)
    assert_in_delta 0.025, @sgd.param_groups.first.options.get_lr
  end
end
