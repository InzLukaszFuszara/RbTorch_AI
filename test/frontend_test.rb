# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

class FrontendTest < Minitest::Test
  T = RbTorchAI

  def test_binding_names
    rows = File.readlines(File.expand_path('../audit/bindings.tsv', __dir__), chomp: true, encoding: 'UTF-8').drop(1)
    assert_equal 216, rows.size
    rows.each do |row|
      _, ruby = row.split("\t")
      owner, separator, method = ruby.split(/([.#])/, 2)
      klass = Object.const_get(owner)
      assert separator == '.' ? klass.respond_to?(method) : klass.method_defined?(method), ruby
    end
  end

  def test_generator_state
    generator = T::Generator.new(42)
    state = generator.get_state
    first = T.randn([10], generator: generator)
    second = T.randn([10], generator: generator)
    refute T.equal(first, second)
    generator.set_state(state)
    assert T.equal(first, T.randn([10], generator: generator))
  end

  def test_generator_clone
    generator = T::Generator.new(13)
    generator.set_current_seed((2**63) + 4)
    other = generator.clone
    refute_equal generator, other
    assert_equal (2**63) + 4, other.current_seed
    assert T.equal(T.rand([3], generator: generator), T.rand([3], generator: other))
  end

  def test_complex_numbers
    value = Complex(0.125, -2.0)
    x = T.full([1], value, dtype: :complex128)
    assert x.is_complex
    assert_equal value, x.item
    assert_equal value * value, x.mul(value).item
    assert_equal 16, x.element_size
  end

  def test_storage
    x = T.ones([8])
    view = x.narrow(0, 1, 2)
    assert_equal 8, view.nbytes
    assert_equal 32, view.storage.nbytes
    assert_equal 1, view.storage_offset
  end

  def test_storage_alias
    x = T.ones([8])
    view = x.narrow(0, 1, 2)
    assert view.storage.is_alias_of(x.storage)
    assert view.is_view
    assert_equal x.const_data_ptr, view.storage.data
  end

  def test_set_storage
    source = T.arange(6, dtype: :float32)
    target = T.empty([0])
    target.set_(source.storage, 2, [2], [1])
    assert_equal 5, target.sum.item
    target.fill_(10)
    assert_equal 30, source.sum.item
  end

  def test_undefined
    refute T::Tensor.new.defined
  end

  def test_metadata
    x = T.ones([2, 3]).transpose(0, 1)
    assert x.defined
    assert x.is_floating_point
    assert x.has_storage
    refute x.is_contiguous
    assert x.is_non_overlapping_and_dense
    assert_equal 6, x.numel
  end

  def test_nested_tensor
    parts = [T.ones([2]), T.zeros([1])]
    nested = T::Nested.nested_tensor(parts)
    assert nested.is_nested
    padded = T::Nested.to_padded_tensor(nested, -1.0)
    assert_equal [2, 2], padded.sizes
    assert_equal 1, padded.sum.item
    assert T::Nested.as_nested_tensor(parts).is_nested
  end
end

class InitializationTest < Minitest::Test
  T = RbTorchAI
  INIT = T::Nn::Init
  UTILS = T::Nn::Utils

  def setup
    @x = T.empty([4, 4]).requires_grad_
  end

  def test_constant
    assert_same @x, INIT.constant_(@x, 3)
    assert_equal 48, @x.sum.item
    assert @x.requires_grad
    assert_equal 0, INIT.zeros_(@x).sum.item
    assert_equal 16, INIT.ones_(@x).sum.item
  end

  def test_diagonal
    assert T.equal(T.eye(4), INIT.eye_(@x))
    assert_equal 2, INIT.dirac_(T.empty([2, 2, 3])).sum.item
    assert_in_delta Math.sqrt(2), INIT.calculate_gain(:relu)
  end

  def test_invalid_args
    INIT.ones_(@x)
    assert_raises(TypeError) { INIT.uniform_(@x, unknown: true) }
    assert_raises(TypeError) { INIT.kaiming_normal_(@x, mode: :other) }
    assert_equal 16, @x.sum.item
  end

  %i[normal_ uniform_ xavier_normal_ xavier_uniform_ kaiming_normal_ kaiming_uniform_].each do |method|
    define_method("test_#{method}") do
      assert_same @x, INIT.public_send(method, @x)
      assert @x.isfinite.all.item
    end
  end

  def test_orthogonal
    INIT.orthogonal_(@x)
    assert T.allclose(T.mm(@x, @x.t), T.eye(4), 1e-4, 1e-5)
    assert_equal 0, INIT.sparse_(@x, 1.0).sum.item
  end

  def test_vector
    list = [T.ones([2]), T.zeros([1])]
    assert_equal 2, UTILS.parameters_to_vector(list).sum.item
    UTILS.vector_to_parameters(T.arange(3, dtype: :float32), list)
    assert_equal 1, list.first.sum.item
    assert_equal 2, list.last.item
  end

  def test_gradient_clipping
    INIT.ones_(@x)
    @x.square.sum.backward
    UTILS.clip_grad_value_(@x, 1)
    assert_equal 16, @x.grad.sum.item
    assert_in_delta 4, UTILS.clip_grad_norm_([@x], 2.0)
    assert_in_delta 8, @x.grad.sum.item
  end
end

class SequenceTest < Minitest::Test
  T = RbTorchAI
  RNN = T::Nn::Utils::Rnn

  def setup
    @list = [T.ones([1, 2]), T.ones([3, 2])]
  end

  def test_unsorted
    packed = RNN.pack_sequence(@list, enforce_sorted: false)
    refute packed.is_cuda
    padded, lengths = RNN.pad_packed_sequence(packed.cpu, batch_first: true)
    assert_equal [2, 3, 2], padded.sizes
    assert_equal 8, padded.sum.item
    assert_equal 1, lengths.select(0, 0).item
    assert_equal 3, lengths.select(0, 1).item
  end

  def test_padding
    result = RNN.pad_sequence(@list, true, -1, 'left')
    assert_equal(-2, result.select(0, 0).sum.item)
    assert_raises(RuntimeError) { RNN.pad_sequence([]) }
  end

  def test_permutation
    indices = T.arange(4, dtype: :int64).flip([0])
    assert T.equal(indices, RNN.invert_permutation(indices))
  end
end
