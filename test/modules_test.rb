# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'
require 'tempfile'

class ModuleTest < Minitest::Test
  NN = RbTorchAI::Nn
  T = RbTorchAI

  def setup
    @linear = NN::LinearImpl.new(3, 2)
    @model = NN::Sequential.new(@linear, NN::ReLUImpl.new)
    @x = T.ones([1, 3])
  end

  def test_roadmap
    plan = File.read(File.expand_path('../ROADMAP.md', __dir__), encoding: 'UTF-8')
    rows = plan.split('## 0.6').fetch(1).split('## 0.7').first
    api = rows.scan(/`(RbTorchAI::Nn::[\w:]+)([.#])([^`]+)`/)
    assert_equal 424, api.size
    api.each do |name, separator, method|
      klass = Object.const_get(name)
      assert separator == '.' ? klass.respond_to?(method) : klass.method_defined?(method), "#{name}#{method}"
    end
  end

  def fill_parameters
    T::NoGradGuard.new { @linear.parameters.each { |param| param.fill_(1) } }
  end

  def test_backward_through_sequence
    fill_parameters
    y = @model.forward(@x)
    assert_equal 8, y.sum.item
    y.sum.backward
    weight = @model.named_parameters.fetch('0.weight')
    assert_equal 6, weight.grad.sum.item
    @model.zero_grad
    assert_nil weight.grad
  end

  def test_module_tree
    assert_equal %w[0 1], @model.named_children.keys
    assert_equal ['', '0', '1'], @model.named_modules.keys
    assert_equal 3, @model.apply.map(&:name).size
    assert_instance_of NN::LinearImpl, @model[0].as(NN::LinearImpl)
    assert_nil @linear.as(NN::ReLUImpl)
  end

  def test_training_mode
    @model.eval
    refute @linear.is_training
    @model.train
    assert @linear.is_training
    assert_match(/Linear/, @linear.pretty_print)
  end

  def test_clone
    copy = @linear.clone
    refute_equal @linear.parameters.first.data_ptr, copy.parameters.first.data_ptr
    assert T.equal(copy.forward(@x), @linear.forward(@x))
  end

  def test_to
    copy = @linear.clone
    copy.to(:float64)
    assert_equal :float64, copy.parameters.first.scalar_type
  end

  def test_round_trip
    target = NN::LinearImpl.new(3, 2)
    Tempfile.create('weights') do |file|
      @linear.save(file.path)
      target.load(file.path)
    end
    assert T.equal(@linear.forward(@x), target.forward(@x))
  end

  def test_registration
    root = NN::Module.new('root')
    root.register_module('layer', @linear)
    assert_equal 2, root.parameters.size
    assert_raises(RuntimeError) { @linear.register_module('cycle', root) }
    root.replace_module('layer', NN::IdentityImpl.new)
    assert_empty root.parameters
    root.unregister_module('layer')
    assert_empty root.children
  end

  def test_buffers
    root = NN::Module.new
    root.register_parameter('weight', @x)
    root.register_buffer('mean', T.zeros([2]))
    assert_equal ['mean'], root.named_buffers.keys
    assert root.named_parameters['weight'].requires_grad
    assert_equal 0, root.buffers.first.sum.item
  end

  def test_errors
    assert_raises(TypeError) { NN::LinearImpl.new(2) }
    assert_raises(TypeError) { NN::LinearImpl.new(1, 2, unknown: true) }
    assert_raises(RuntimeError) { @linear.forward(T.ones([1, 2])) }
    @linear.close
    assert_raises(RuntimeError) { @linear.parameters }
    assert_equal [1, 2], @model.forward(@x).sizes
  end
end

class ModuleContainerTest < Minitest::Test
  NN = RbTorchAI::Nn
  T = RbTorchAI

  def test_parameter_list
    list = NN::ParameterListImpl.new
    assert_predicate list, :is_empty
    list.append(T.ones([2]))
    list.extend([T.ones([])])
    assert_equal 2, list.size
    assert_equal [2], list[0].sizes
    assert_equal 1, list.at(1).item
    assert_raises(RuntimeError) { list.at(2) }
  end

  def test_parameter_dict
    dict = NN::ParameterDictImpl.new
    dict.insert('a', T.ones([]))
    assert dict.contains('a')
    assert_equal 1, dict['a'].item
    assert_equal ['a'], dict.keys
    assert_equal 1, dict.pop('a').item
    assert dict.empty
  end

  def test_holder
    layer = NN::IdentityImpl.new
    holder = NN::AnyModule.new(layer)
    assert_equal NN::IdentityImpl, holder.type_info
    assert_same layer, holder.get
    assert_equal 2, holder.forward(T.ones([2])).sum.item
  end

  def test_empty_holder
    assert NN::ModuleHolder.new.is_empty
    assert_raises(RuntimeError) { NN::AnyModule.new.get }
  end

  def test_ruby_function
    model = NN::Sequential.new(NN::FunctionalImpl.new(&:square))
    GC.start
    x = T.full([], 3.0).requires_grad_
    model.forward(x).backward
    assert_equal 6, x.grad.item
  end

  def test_callback_error
    fn = NN::FunctionalImpl.new { raise ArgumentError, 'failure' }
    assert_raises(ArgumentError) { fn.call(T.ones([])) }
  end

  def test_image_options
    x = T.ones([1, 1, 4, 4])
    unfold = NN::UnfoldImpl.new(NN::UnfoldOptions.new(2).stride(2))
    fold = NN::FoldImpl.new(NN::FoldOptions.new([4, 4], 2).stride(2))
    assert T.equal(x, fold.forward(unfold.forward(x)))
  end

  def test_upsample_options
    x = T.ones([1, 1, 4, 4])
    scale = NN::UpsampleOptions.new.scale_factor([2.0, 2.0]).mode(:nearest)
    assert_equal [1, 1, 8, 8], NN::UpsampleImpl.new(scale).forward(x).sizes
  end

  def test_pixel_options
    x = T.ones([1, 4, 2, 2])
    shuffle = NN::PixelShuffleImpl.new(NN::PixelShuffleOptions.new(2))
    inverse = NN::PixelUnshuffleImpl.new(NN::PixelUnshuffleOptions.new(2))
    assert T.equal(x, inverse.forward(shuffle.forward(x)))
  end
end
