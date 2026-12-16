# frozen_string_literal: true

require 'minitest/autorun'
require 'tmpdir'
require 'tempfile'
require 'rbtorch_ai'

class DataTest < Minitest::Test
  D = RbTorchAI::Data
  S = D::Samplers
  F = D::Transforms

  class Samples < D::Datasets::Dataset
    def get(index)
      index * 2
    end

    def size
      5
    end
  end

  class Chunks < D::Datasets::ChunkDataReader
    def chunk_count
      2
    end

    def read_chunk(index)
      [[1, 2], [3, 4]][index]
    end

    def reset; end
  end

  def setup
    @sampler = S::SequentialSampler.new(5)
    @dataset = Samples.new
    @options = D::DataLoaderOptions.new(2)
  end

  def test_normalize
    input = D::Example.new(RbTorchAI.ones([1, 2, 2]), 7)
    output = F::Normalize.new([0.5], [0.25]).apply(input)
    assert_equal 7, output.target
    assert_in_delta 8, output.data.sum.item
    assert_equal 4, input.data.sum.item
  end

  def test_tensor_lambda
    example = D::Example.new(RbTorchAI.ones([1]), 9)
    result = F::TensorLambda.new(&:neg).apply(example)
    assert_equal(-1, result.data.item)
    assert_equal 9, result.target
  end

  def test_shared_map
    shared = D::Datasets::SharedBatchDataset.new(@dataset)
    mapped = shared.map(F::Lambda.new { |x| x + 1 }).map(F::BatchLambda.new(&:sum))
    assert_same @dataset, shared.deref
    assert_equal 5, mapped.size
    assert_equal 6, mapped.get_batch([0, 2])
  end

  def test_loader
    loader = D::StatelessDataLoader.new(@dataset, @sampler, @options)
    assert_equal [[0, 2], [4, 6], [8]], batches(loader)
    assert_equal [0, 2], loader.begin.deref
  ensure
    loader&.join
  end

  def test_workers
    loader = D::StatelessDataLoader.new(@dataset, @sampler, @options.workers(2).drop_last(true))
    assert_equal [[0, 2], [4, 6]], batches(loader)
  ensure
    loader&.join
  end

  def test_worker_exception
    bad = @dataset.map(F::Lambda.new { raise ArgumentError, 'invalid' })
    loader = D::StatelessDataLoader.new(bad, @sampler, @options.workers(1))
    assert_raises(ArgumentError) { loader.begin }
  ensure
    loader&.join
  end

  def test_chunks
    dataset = D::Datasets::ChunkDataset.new(Chunks.new, @sampler, S::SequentialSampler.new(0),
                                            D::Datasets::ChunkDatasetOptions.new(1, 3))
    loader = D::StatefulDataLoader.new(dataset, 3)
    assert_equal [[1, 2, 3], [4]], batches(loader)
    assert_nil dataset.size
  ensure
    loader&.join
  end

  def test_mnist
    Dir.mktmpdir do |dir|
      write_idx(dir, 'images-idx3', [2051, 10_000, 28, 28], 7_840_000)
      write_idx(dir, 'labels-idx1', [2049, 10_000], 10_000)
      mnist = D::Datasets::MNIST.new(dir, :test)
      refute mnist.is_train
      assert_equal 10_000, mnist.size
      assert_equal [1, 28, 28], mnist.get(0).data.sizes
      assert_raises(IndexError) { mnist.get(-1) }
    end
  end

  private

  def write_idx(dir, name, header, size)
    File.binwrite(File.join(dir, "t10k-#{name}-ubyte"), header.pack('N*') + ("\0" * size))
  end

  def batches(loader)
    iterator = loader.begin
    result = []
    until iterator == loader.end
      result << iterator.get
      iterator.increment
    end
    result
  end
end

class SamplerTest < Minitest::Test
  D = RbTorchAI::Data
  S = D::Samplers

  def setup
    @sampler = S::SequentialSampler.new(5)
  end

  def test_roadmap
    plan = File.read(File.expand_path('../ROADMAP.md', __dir__), encoding: 'UTF-8')
    rows = plan.split('## 0.7').fetch(1).split('## 0.8').first
    api = rows.scan(/`(RbTorchAI::[\w:]+)([.#])([^`]+)`/)
    assert_equal 178, api.size
    api.each do |name, separator, method|
      klass = Object.const_get(name)
      assert separator == '.' ? klass.respond_to?(method) : klass.method_defined?(method), "#{name}#{method}"
    end
  end

  def test_sequential
    assert_equal [0, 1], @sampler.next(2)
    assert_equal 2, @sampler.index
    @sampler.reset(1)
    assert_equal [0], @sampler.next(2)
    assert_nil @sampler.next(2)
    @sampler.close
    assert_raises(IOError) { @sampler.next(2) }
  end

  def test_random
    random = S::RandomSampler.new(5)
    assert_equal (0...5).to_a, random.next(5).sort
    assert_equal 5, random.index
  end

  def test_stream
    stream = S::StreamSampler.new(3)
    assert_equal [2, 1, nil], Array.new(3) { stream.next(2) }
  end

  def test_distributed
    [S::DistributedRandomSampler, S::DistributedSequentialSampler].each do |klass|
      sampler = klass.new(6, 2, 1)
      sampler.set_epoch(3)
      sampler.reset
      assert_equal 3, sampler.epoch
      assert_equal 3, sampler.next(6).uniq.size
    end
  end

  def test_invalid_request
    assert_raises(RuntimeError) { @sampler.next(0) }
    assert_raises(RuntimeError) { S::DistributedRandomSampler.new(2, 0) }
    assert_raises(ArgumentError) { D::StatelessDataLoader.new(DataTest::Samples.new, @sampler, 0) }
  end

  def test_sampler_archive
    @sampler.next(2)
    Tempfile.create do |file|
      @sampler.save(file.path)
      @sampler.reset
      @sampler.load(file.path)
    end
    assert_equal [2, 3], @sampler.next(2)
  end
end
