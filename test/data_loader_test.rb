# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Współbieżny odczyt partii: kolejność, limity i unieważnianie iteratorów.
class DataLoaderTest < Minitest::Test
  D = RbTorchAI::Data

  # Zbiór 0..3. Odczyt indeksu zero wykonuje najpierw przekazany blok.
  class Samples < D::Datasets::Dataset
    def initialize(&before_first)
      super()
      @before_first = before_first
    end

    def get(index)
      @before_first&.call if index.zero?
      index
    end

    def size
      4
    end
  end

  def setup
    @sampler = D::Samplers::SequentialSampler.new(4)
    @options = D::DataLoaderOptions.new(1).workers(2)
  end

  def teardown
    @loader&.join
  end

  def test_slow_batch_keeps_its_position
    second_read = Queue.new
    dataset = Samples.new { second_read.pop }
    dataset.define_singleton_method(:get) { |index| super(index).tap { second_read << true if index == 1 } }
    assert_equal [[0], [1], [2], [3]], batches(load(dataset))
  end

  def test_unordered_loader_returns_finished_batch_first
    gate = Queue.new
    iterator = load(Samples.new { gate.pop }, @options.enforce_ordering(false)).begin
    first = iterator.get
    gate << true
    refute_equal [0], first
    assert_equal [[0], [1], [2], [3]], [first, *remaining(iterator.increment)].sort
  ensure
    gate << true
  end

  def test_timeout_leaves_loader_usable
    delays = [1]
    loader = load(Samples.new { sleep(delays.pop || 0) }, @options.timeout(200))
    assert_raises(Timeout::Error) { loader.begin }
    assert_equal [[0], [1], [2], [3]], batches(loader)
  end

  def test_new_epoch_invalidates_old_iterator
    loader = load(Samples.new)
    old = loader.begin
    current = loader.begin
    error = assert_raises(IOError) { old.increment }
    assert_equal 'inactive iterator', error.message
    assert_equal [[0], [1], [2], [3]], remaining(current)
  end

  def test_max_jobs_limits_prefetching
    iterator = load(Samples.new, @options.max_jobs(2)).begin
    assert_equal 2, @sampler.index
    iterator.increment
    assert_equal 3, @sampler.index
  end

  private

  def load(dataset, options = @options)
    @loader = D::StatelessDataLoader.new(dataset, @sampler, options)
  end

  def batches(loader)
    remaining(loader.begin)
  end

  def remaining(iterator)
    result = []
    until iterator == D::Iterator.new
      result << iterator.get
      iterator.increment
    end
    result
  end
end
