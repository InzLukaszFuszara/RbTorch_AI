# frozen_string_literal: true

require 'minitest/autorun'
require 'objspace'
require 'rbtorch_ai'
require_relative '../benchmarks/cases'

# Wydajność od 2.12: zachowanie dyspozytora bez wyjątków C++, rozmiar tensorów dla GC i benchmarki.
# Testy nie mierzą czasu, bo zależy on od maszyny.
class PerformanceTest < Minitest::Test
  T = RbTorchAI

  def values(tensor)
    tensor.reshape([-1]).then { |flat| Array.new(flat.numel) { |i| flat.select(0, i).item } }
  end

  def resident_megabytes
    File.read('/proc/self/statm').split[1].to_i * 4096 / (1024 * 1024)
  end

  # Każdy typ argumentu trafia do właściwego przeciążenia at::Tensor::to.
  def test_to_overloads
    x = T.ones([2])
    [[:float64], ['float64'], ['cpu', :float64], [T::C10::Device.new('cpu'), :float64],
     [T.zeros([1], dtype: :float64)]].each do |arguments|
      assert_equal :float64, x.to(*arguments).scalar_type, arguments.inspect
    end
  end

  def test_scalar_and_tensor_overloads
    x = T.tensor([1.0, 2.0])
    { x => [2.0, 4.0], 2 => [3.0, 4.0], T::Scalar.new(1.5) => [2.5, 3.5] }.each do |other, sum|
      assert_equal sum, values(x.add(other))
    end
    assert_equal [3.0, 6.0], values(x.add(x, alpha: 2))
    assert_equal :complex64, x.add(Complex(0, 1)).scalar_type
  end

  def test_list_overloads
    x = T.ones([2, 3])
    assert_equal [2, 1], x.sum([1], true).sizes
    assert_equal [3, 2], x.reshape(T::C10::ArrayRef.new([3, 2])).sizes
    assert_equal [4, 3], T.cat([x, x], 0).sizes
  end

  def test_mismatch_is_type_error
    x = T.ones([2])
    { add: ['text'], add_: [], sub: [nil], reshape: [[1.5]], view: [3.5], relu: [1] }.each do |name, arguments|
      assert_raises(TypeError, name) { x.public_send(name, *arguments) }
    end
    assert_raises(TypeError) { x.add(x, beta: 1) }
  end

  # Błąd LibTorch we wcześniejszym argumencie nadal kończy wybór przeciążenia.
  def test_invalid_device_is_reported
    error = assert_raises(RuntimeError) { T.ones([2]).to('nonsense') }
    assert_match(/nonsense/, error.message)
  end

  def test_out_argument_returns_same_object
    out = T.empty([0])
    x = T.ones([2])
    assert_same out, T.add_out(out, x, x)
    assert_same x, x.add_(1)
  end

  def test_tensor_from_nested_array
    assert_equal [2, 2], T.tensor([[1.0, 2.0], [3.0, 4.0]]).sizes
    assert_equal [1, 2, 3], values(T.tensor([1, 2, 3]))
    assert_equal :bool, T.tensor([true, false]).scalar_type
    assert_equal [2, 0], T.tensor([[], []]).sizes
  end

  def test_tensor_rejects_mixed_types_and_ragged_arrays
    [[1, 2.0], [[1, 2], [3]], [1, [2]]].each { |data| assert_raises(RuntimeError) { T.tensor(data) } }
  end

  def test_memory_size_counts_owned_storage_once
    x = T.zeros([1000])
    assert_operator ObjectSpace.memsize_of(x), :>=, 4000
    assert_operator ObjectSpace.memsize_of(x.select(0, 0)), :<, 1000
    assert_operator ObjectSpace.memsize_of(T.empty([1000], device: 'meta')), :<, 1000
    assert_operator ObjectSpace.memsize_of(T::Tensor.new), :<, 1000
  end

  # Parametr, gradient i dane zbioru mają właściciela w C++, więc ich zwolnienie nie zależy od GC.
  def test_memory_size_skips_tensors_kept_by_libtorch # rubocop:disable Metrics/AbcSize
    layer = T::Nn::LinearImpl.new(100, 100)
    assert_operator ObjectSpace.memsize_of(layer.parameters.first), :<, 1000
    layer.forward(T.ones([1, 100])).sum.backward
    assert_operator ObjectSpace.memsize_of(layer.parameters.first.grad), :<, 1000
    assert_operator ObjectSpace.memsize_of(T::Data::Datasets::TensorDataset.new(T.ones([1000])).tensor), :<, 1000
    assert_operator ObjectSpace.memsize_of(T::Nn::Functional.relu(T.ones([1000]))), :>=, 4000
  end

  # 4 GB wyników kolejnych operacji; bez informacji dla GC proces trzyma je wszystkie.
  def test_garbage_tensors_do_not_accumulate
    skip 'Linux /proc' unless File.exist?('/proc/self/statm')
    x = T.zeros([1 << 20])
    before = resident_megabytes
    peak = 0
    1000.times { |i| (x + 1.0) && (i % 50).zero? && (peak = [peak, resident_megabytes].max) }
    assert_operator peak - before, :<, 600
  end

  def test_benchmark_cases_run
    BenchmarkCases::ALL.except('train_step_large', 'gc_10k_tensors').each do |name, setup|
      operation = setup.call
      assert_respond_to operation, :call, name
      operation.call
    end
  end
end
