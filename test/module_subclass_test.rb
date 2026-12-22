# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'
require 'tempfile'
require 'weakref'

# Klasy użytkownika i wspólne metody testów podklas modułów.
module ModuleSubclasses
  T = RbTorchAI
  NN = T::Nn

  class Residual < NN::Module
    attr_reader :inner, :calls

    def initialize(width, name: 'residual')
      super(name)
      @calls = 0
      @inner = register_module('inner', NN::LinearImpl.new(width, width))
    end

    def forward(input)
      @calls += 1
      input + @inner.forward(input)
    end
  end

  class Net < NN::Module
    def initialize
      super
      register_module('block', Residual.new(2))
      register_parameter('scale', T.ones([1]))
    end

    def forward(input)
      named_children['block'].forward(input) * named_parameters['scale']
    end
  end

  class Doubled < NN::LinearImpl
    attr_reader :label

    def initialize(size, label:)
      super(size, size, bias: false)
      @label = label
    end

    def forward(input)
      super * 2
    end
  end

  class Classifier < NN::Sequential
    def initialize(inputs, outputs)
      super(NN::LinearImpl.new(inputs, 4), NN::ReLUImpl.new, NN::LinearImpl.new(4, outputs))
    end
  end

  class Plain < NN::LinearImpl; end
  class Unnamed < NN::Module; end

  class Forgetful < NN::Module
    def initialize; end # rubocop:disable Lint/MissingSuper
  end

  class Broken < NN::Module
    def forward(_input)
      raise ArgumentError, 'inside forward'
    end
  end

  class WrongResult < NN::Module
    def forward(_input)
      :nothing
    end
  end

  def setup
    super
    @x = T.tensor([[1.0, 2.0]])
  end

  private

  def values(tensor)
    tensor[0].unbind.map(&:item)
  end

  def assert_error(pattern, type = RuntimeError, &)
    assert_match(pattern, assert_raises(type, &).message)
  end

  def churn
    5.times do
      Array.new(2000) { Object.new }
      GC.start
    end
  end
end

class ModuleSubclassTest < Minitest::Test
  include ModuleSubclasses

  def test_module_subclass
    net = Net.new
    assert_equal %w[block.inner.bias block.inner.weight scale], net.named_parameters.keys.sort
    net.forward(@x).sum.backward
    assert(net.parameters.none? { |parameter| parameter.grad.nil? })
  end

  def test_eval_reaches_children
    net = Net.new
    net.eval
    refute net.named_children['block'].is_training
  end

  def test_names
    assert_equal 'residual', Residual.new(2).name
    assert_equal 'custom', Residual.new(2, name: 'custom').name
    assert_equal 'ModuleSubclasses::Unnamed', Unnamed.new.name
    assert_equal 'given', Unnamed.new('given').name
  end

  def test_native_layer_subclass
    layer = Doubled.new(2, label: 'twice')
    NN::Init.ones_(layer.parameters.first)
    assert_equal [6.0, 6.0], values(layer.forward(@x))
    assert_equal 'twice', layer.label
    assert_equal 2, layer.options.in_features
  end

  def test_native_layer_arguments
    assert_equal [1, 5], Plain.new(2, 5).forward(@x).sizes
    assert_equal [1, 5], Plain.new(NN::LinearOptions.new(2, 5)).forward(@x).sizes
  end

  def test_sequential_subclass
    model = Classifier.new(2, 3)
    assert_equal [1, 3], model.forward(@x).sizes
    assert_equal 4, model.parameters.size
  end

  def test_object_identity
    block = Residual.new(2)
    model = NN::Sequential.new(block, NN::ReLUImpl.new)
    assert_same block, model[0]
    assert_same block, model.children.first
    assert_same block, block.modules.first
    assert_same block, model.named_modules['0']
  end

  def test_sequential_calls_ruby_forward
    block = Residual.new(2)
    block.inner.parameters.each { |parameter| NN::Init.ones_(parameter) }
    model = NN::Sequential.new(block, NN::ReLUImpl.new)
    assert_equal [5.0, 6.0], values(model.forward(@x))
    assert_equal 1, block.calls
  end
end

class ModuleSubclassLifetimeTest < Minitest::Test
  include ModuleSubclasses

  # Obiekt Ruby żyje, dopóki dostępny jest moduł nadrzędny, także zagnieżdżony.
  def test_parent_keeps_object
    outer = NN::Module.new('outer')
    outer.register_module('model', NN::Sequential.new(NN::ReLUImpl.new, Residual.new(2)))
    churn
    model = outer.children.first
    model.forward(@x)
    assert_instance_of Residual, model[1]
    assert_equal 1, model[1].calls
  end

  def test_objects_are_collected
    nets = 200.times.map { WeakRef.new(Net.new) }
    churn
    assert_operator nets.count(&:weakref_alive?), :<, 20
  end

  def test_compaction
    skip 'GC.compact is not available' unless GC.respond_to?(:compact)
    model = NN::Sequential.new(Residual.new(2))
    GC.compact
    model.forward(@x)
    assert_equal 1, model[0].calls
  end

  def test_close
    net = Residual.new(2)
    parent = NN::Module.new('parent')
    parent.register_module('net', net)
    net.close
    assert_raises(RuntimeError) { net.parameters }
    assert_instance_of NN::Module, parent.children.first
  end

  def test_save_and_load
    source = Net.new
    target = Net.new
    Tempfile.create('net') do |file|
      source.save(file.path)
      target.load(file.path)
    end
    assert T.equal(source.forward(@x), target.forward(@x))
  end
end

class ModuleSubclassErrorTest < Minitest::Test
  include ModuleSubclasses

  def test_initialize_errors
    assert_error(/super/) { Forgetful.new }
    assert_error(/already initialized/) { Unnamed.new.send(:initialize) }
    assert_raises(TypeError) { Unnamed.new(1) }
  end

  def test_forward_errors
    assert_error(/inside forward/, ArgumentError) { NN::Sequential.new(Broken.new).forward(@x) }
    assert_raises(TypeError) { NN::Sequential.new(WrongResult.new).forward(@x) }
    assert_raises(NoMethodError) { NN::Module.new.forward(@x) }
  end

  # LibTorch wywołałby forward z C++ i pominął metodę Ruby.
  def test_overridden_native_forward_is_rejected
    layer = Doubled.new(2, label: 'x')
    assert_error(/overrides forward/) { NN::Sequential.new(layer) }
    assert_equal [1, 2], NN::Sequential.new(Plain.new(2, 2)).forward(@x).sizes
    parent = NN::Module.new('parent')
    assert_same layer, parent.register_module('layer', layer)
  end

  def test_clone_is_rejected
    [Net.new, Plain.new(2, 2), NN::Sequential.new(Residual.new(2))].each do |layer|
      assert_error(/clone is not implemented/) { layer.clone }
    end
    assert_raises(TypeError) { Net.new.dup }
  end
end
