# frozen_string_literal: true

require 'minitest/autorun'
require 'tmpdir'
require 'rbtorch_ai/bytes'

# Partie wybierane jednym wywołaniem (2.14) mają być takie same jak złożone z pojedynczych przykładów.
class BatchTest < Minitest::Test # rubocop:disable Metrics/ClassLength
  T = RbTorchAI
  D = T::Data
  Stack = D::Transforms::Stack
  INDICES = [3, 0, 3, 5].freeze

  # Ten sam zbiór, ale bez gotowych partii.
  class Slow < D::Datasets::Dataset
    def initialize(source)
      super()
      @source = source
    end

    def get(index) = @source.get(index)
    def size = @source.size
  end

  # Zbiór użytkownika z danymi w pamięci.
  class Pairs < D::Datasets::Dataset
    def initialize(data, target)
      super()
      @data = data
      @target = target
    end

    def get(index) = D::Example.new(@data.select(0, index), @target.select(0, index))
    def size = @data.sizes.first
    def stacked_batch(indices) = select_rows(indices, @data, @target)
  end

  # Pliki IDX w rozmiarze wymaganym przez LibTorch, z pikselami zależnymi od pozycji.
  def mnist
    Dir.mktmpdir do |dir|
      pixels = Array.new(251) { |i| i }.pack('C*') * ((7_840_000 / 251) + 1)
      File.binwrite("#{dir}/t10k-images-idx3-ubyte", [2051, 10_000, 28, 28].pack('N4') + pixels.byteslice(0, 7_840_000))
      File.binwrite("#{dir}/t10k-labels-idx1-ubyte", [2049, 10_000].pack('N2') + ("\x01\x02\x03\x04".b * 2500))
      D::Datasets::MNIST.new(dir, :test)
    end
  end

  def assert_same_batches(dataset, slow = Slow.new(dataset))
    fast, expected = [dataset, slow].map { |set| set.map(Stack.new).get_batch(INDICES) }
    refute_nil dataset.stacked_batch(INDICES)
    assert_same_examples expected, fast
  end

  def assert_same_examples(expected, fast)
    assert_instance_of expected.class, fast
    expected.to_a.zip(fast.to_a) do |a, b|
      assert_equal [a.sizes, a.strides, a.scalar_type], [b.sizes, b.strides, b.scalar_type]
      assert a.equal(b)
    end
  end

  def test_tensor_dataset
    [T.randn([6, 3, 2]), T.arange(6), T.randn([3, 6]).transpose(0, 1), T.zeros([6, 0]), T.ones([6, 2], dtype: :bool)]
      .each { |tensor| assert_same_batches(D::Datasets::TensorDataset.new(tensor)) }
  end

  def test_pairs_of_a_user_dataset
    assert_same_batches(Pairs.new(T.randn([6, 4]), T.arange(6)))
  end

  def test_mnist_with_normalization
    dataset = mnist
    assert_same_batches(dataset)
    normalize = D::Transforms::Normalize.new(0.1307, 0.3081)
    assert_same_batches(dataset.map(normalize), Slow.new(dataset).map(normalize))
    assert_same_batches(D::Datasets::SharedBatchDataset.new(dataset), Slow.new(dataset))
  end

  # Normalize dodaje wymiary mniejszym przykładom, więc cała partia dałaby inny kształt.
  def test_normalization_of_small_examples
    source = D::Datasets::TensorDataset.new(T.randn([6, 4]))
    normalize = D::Transforms::Normalize.new(0.5, 2.0)
    assert_nil source.map(normalize).stacked_batch(INDICES)
    slow, fast = [Slow.new(source), source].map { |set| set.map(normalize).map(Stack.new).get_batch(INDICES) }
    assert_same_examples slow, fast
  end

  def test_loader_gives_the_same_epoch # rubocop:disable Metrics/AbcSize
    source = D::Datasets::TensorDataset.new(T.arange(50))
    [0, 3].each do |workers|
      options = D::DataLoaderOptions.new(8).workers(workers)
      epochs = [Slow.new(source), source].map do |set|
        T.manual_seed(7)
        batches(D.make_data_loader(set.map(Stack.new), D::Samplers::RandomSampler, options))
      end
      assert_equal(*epochs)
      assert_equal (0...50).to_a, epochs.first.flatten.sort
    end
  end

  def batches(loader)
    iterator = loader.begin
    result = []
    until iterator == loader.end
      result << iterator.get.data.to_bytes.unpack('q*')
      iterator.increment
    end
    result
  end

  # Podklasa ze zmienionym get, gradienty i błędne indeksy idą zwykłą drogą.
  def test_general_path # rubocop:disable Metrics/AbcSize
    tensor = T.randn([6, 2])
    doubled = Class.new(D::Datasets::TensorDataset) do
      def get(index) = D::TensorExample.new(super.data.mul(2))
    end.new(tensor)
    assert_nil doubled.stacked_batch(INDICES)
    assert doubled.map(Stack.new).get_batch(INDICES).data.equal(tensor.index_select(0, T.tensor(INDICES)).mul(2))
    source = D::Datasets::TensorDataset.new(tensor.detach.requires_grad_(true))
    assert_nil source.stacked_batch(INDICES)
    assert_predicate source.map(Stack.new).get_batch(INDICES).data, :requires_grad
  end

  def test_errors_do_not_change
    source = D::Datasets::TensorDataset.new(T.randn([6, 2]))
    [[6], [-1], [], ['x'], [1.5]].each do |indices|
      assert_nil source.stacked_batch(indices)
      expected, error = [Slow.new(source), source].map do |set|
        assert_raises(StandardError) { set.map(Stack.new).get_batch(indices) }
      end
      assert_equal [expected.class, expected.message], [error.class, error.message]
    end
  end

  def test_shared_bytes
    data = [1.0, 2.0, 3.0, 4.0].pack('f*')
    tensor = T.from_bytes(data, [2, 2], share: true)
    assert_predicate data, :frozen?
    assert_equal data, tensor.to_bytes
    tensor.add_(1.0)
    assert_equal [2.0, 3.0, 4.0, 5.0], data.unpack('f*')
    converted = T.from_bytes(data, [4], share: true, dtype: :float64)
    assert_equal :float64, converted.scalar_type
    assert_equal 14.0, converted.sum.item
  end

  def test_shared_bytes_do_not_change_the_original_of_a_copy
    original = [1, 2, 3].pack('q*') * 100
    copy = original.dup
    T.from_bytes(copy, [300], :int64, share: true).zero_
    assert_equal 1, original.unpack1('q')
    refute_predicate original, :frozen?
  end

  # Napis żyje i nie zmienia miejsca, dopóki istnieje tensor lub jego widok.
  def test_shared_bytes_stay_alive
    views = Array.new(200) { |i| T.from_bytes([i, i].pack('q*'), [2], :int64, share: true).select(0, 1) }
    Array.new(20_000) { |i| i.to_s * 3 }
    GC.verify_compaction_references if GC.respond_to?(:verify_compaction_references) && RUBY_PLATFORM.include?('linux')
    GC.start
    assert_equal (0...200).to_a, views.map(&:item)
  end

  def test_shared_bytes_errors
    assert_raises(RuntimeError) { T.from_bytes('abc', [1], share: true) }
    assert_raises(TypeError) { T.from_bytes(nil, [1], share: true) }
    part = ("\0" * 401).byteslice(1, 400).freeze
    error = assert_raises(RuntimeError) { T.from_bytes(part, [50], :float64, share: true) }
    assert_match(/not aligned/, error.message)
  end
end
