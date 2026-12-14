# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'
require 'stringio'
require 'tmpdir'

class InputsTest < Minitest::Test
  T = RbTorchAI

  def test_leaf_and_gradient
    x = T.tensor([[1.0, 2.0]], requires_grad: true, device: :cpu)
    assert x.is_leaf
    assert x.requires_grad
    (3 - x).sum.backward
    assert T.equal(T.full_like(x, -1), x.grad)
  end

  def test_empty_dimensions
    assert_equal [0], T.tensor([]).sizes
    assert_equal [2, 0], T.tensor([[], []], dtype: :int64).sizes
  end

  def test_complex
    value = Complex(2, 3)
    assert_equal value, T.tensor(value, dtype: :complex128).item
  end

  def test_invalid_inputs
    assert_raises(RuntimeError) { T.tensor([[1], [1, 2]]) }
    assert_raises(RuntimeError) { T.tensor([1, 1.0]) }
    assert_raises(RuntimeError) { T.tensor([1], requires_grad: true) }
    assert_raises(TypeError) { T.tensor('text') }
    assert_raises(TypeError) { T.tensor([1], requires_grad: nil) }
    array = []
    assert_raises(RuntimeError) { T.tensor(array << array) }
  end

  def test_native_coercion
    x = T.tensor([2.0, 4.0])
    assert T.equal(2 + x, T.tensor([4.0, 6.0]))
    assert T.equal(8 / x, T.tensor([4.0, 2.0]))
    threshold = 3
    assert T.equal(threshold > x, T.tensor([true, false]))
  end

  def test_cuda_registration_only
    %i[manual_seed manual_seed_all synchronize is_available cudnn_is_available].each do |method|
      assert_respond_to T::Cuda, method
    end
  end
end

class InputsReferenceTest < Minitest::Test
  T = RbTorchAI
  ROOT = ENV.fetch('RBTORCH_INPUTS_REFERENCE', nil)
  OPS = %i[+ - * / % & | ^ < > <= >= eq ne].freeze

  if ROOT
    EXPECTED = T.load([], File.join(ROOT, 'values.pt'))
    MODEL = File.join(ROOT, 'model.pt')

    OPS.each_with_index do |op, index|
      define_method("test_left_scalar_#{index}") do
        x = op == :/ ? T.tensor([2.0, 4.0, 8.0]) : T.tensor([2, 4, 8])
        compare(index, T::Scalar.new(10).public_send(op, x))
      end
    end

    def test_tensor_types
      compare(14, T.tensor([[1, 2], [3, 4]]))
      compare(15, T.tensor([1.25, 2.5]))
      compare(16, T.tensor([true, false]))
      compare(17, T.tensor(3.5, dtype: :float64))
    end

    def test_jit_file
      model = T::Jit.load(MODEL, device: :cpu)
      assert model.is_training
      assert_equal 3, model.parameters.first.item
      assert_equal 1, model.buffers(false).first.item
      result, training = model.forward(T.tensor(2.0), 2)
      assert training
      assert_equal 13, result.item
    end

    def test_jit_stream
      model = T::Jit.load(StringIO.new(File.binread(MODEL)), load_debug_files: false)
      model.eval
      result, training = model.forward(T.tensor(2.0))
      refute training
      assert_equal 7, result.item
      model.train
      assert model.is_training
    end

    def test_jit_save
      Dir.mktmpdir do |dir|
        path = File.join(dir, 'copy.pt')
        model = T::Jit.load(MODEL)
        model.eval
        model.save(path)
        refute T::Jit.load(path).is_training
      end
    end

    def test_jit_errors
      model = T::Jit.load(MODEL)
      assert_raises(TypeError) { model.forward(1) }
      assert_raises(RuntimeError) { T::Jit.load(StringIO.new('invalid')) }
      assert_raises(TypeError) { T::Jit.load(nil) }
    end
  else
    def test_reference_required
      skip 'Ustaw RBTORCH_INPUTS_REFERENCE według audit/README.md'
    end
  end

  private

  def compare(index, actual)
    expected = EXPECTED.fetch(index)
    assert_equal expected.sizes, actual.sizes
    assert_equal expected.scalar_type, actual.scalar_type
    assert T.equal(expected, actual)
  end
end
