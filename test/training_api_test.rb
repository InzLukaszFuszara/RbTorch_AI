# frozen_string_literal: true

require 'minitest/autorun'
require 'tmpdir'
require 'rbtorch_ai'
require_relative 'training_api_cases'
require_relative 'reference_match'

# Etap 1.7: torch::optim i torch::data. Manifest 565 identyfikatorów i porównanie z LibTorch
# (tools/training_reference.cpp → audit/training-reference.tsv): opcje i stan, kroki treningu,
# wznowienie z archiwum, grupy, harmonogramy, samplery, DataLoader i ChunkDataset.
class TrainingApiTest < Minitest::Test
  T = RbTorchAI
  AUDIT = File.expand_path('../audit', __dir__)
  REFERENCE = File.join(AUDIT, 'training-reference.tsv')

  def test_manifest_covers_stage
    rows = table('training-implemented.tsv')
    assert_equal stage_ids, rows.map(&:first).sort
    assert_equal({ 'native' => 411, 'adapter' => 154 }, rows.map { |row| row[5] }.tally)
    assert_empty table('training-open.tsv')
  end

  def test_every_path_is_visible
    paths = table('training-implemented.tsv').map { |row| row[4] }.uniq
    assert_empty(paths.reject { |path| visible?(path) })
  end

  def test_reference_covers_all_cases
    names = File.foreach(REFERENCE, encoding: 'UTF-8').map { |line| line.split("\t", 2).first }
    assert_equal TrainingApiCases::CASES.keys.sort, names.sort
  end

  # Referencja liczy w jednym wątku LibTorch.
  def test_results_match_libtorch
    threads = T.get_num_threads
    T.set_num_threads(1)
    mismatches = File.foreach(REFERENCE, chomp: true, encoding: 'UTF-8').filter_map do |line|
      name, expected = line.split("\t", 2)
      actual = quietly { TrainingApiCases::CASES.fetch(name).call.inspect }
      [name, expected, actual] unless same_result?(name, expected, actual)
    end
    assert_empty mismatches
  ensure
    T.set_num_threads(threads)
  end

  def test_chunk_dataset_stops_preloaders
    reader = TrainingApiCases::SumReader.new
    options = T::Data::Datasets::ChunkDatasetOptions.new(2, 1, 1)
    samplers = Array.new(2) { T::Data::Samplers::SequentialSampler.new(0) }
    dataset = T::Data::Datasets::ChunkDataset.new(reader, *samplers, options)
    dataset.reset
    assert_equal 1, dataset.get_batch.size
    threads = dataset.instance_variable_get(:@threads)
    dataset.close
    assert(threads.none?(&:alive?))
  end

  def test_chunk_worker_exception
    reader = TrainingApiCases::SumReader.new
    samplers = Array.new(2) { T::Data::Samplers::SequentialSampler.new(0) }
    options = T::Data::Datasets::ChunkDatasetOptions.new(1, 2)
    dataset = T::Data::Datasets::ChunkDataset.new(reader, *samplers, options) { raise ArgumentError, 'bad chunk' }
    dataset.reset
    error = assert_raises(T::Data::WorkerException) { dataset.get_batch }
    assert_instance_of ArgumentError, error.original_exception
    assert_includes error.message, 'bad chunk'
  ensure
    dataset&.close
  end

  def test_options_views_and_types
    weight = T.ones([2]).requires_grad_
    optimizer = T::Optim::SGD.new([weight], lr: 0.1)
    optimizer.defaults.momentum = 0.5
    assert_in_delta 0.5, optimizer.defaults.momentum
    assert_instance_of T::Optim::SGDOptions, optimizer.param_groups.first.options
    assert_raises(TypeError) { T::Optim::Adam.new([weight], T::Optim::SGDOptions.new(0.1)) }
  end

  def test_scheduler_requires_get_lrs
    optimizer = T::Optim::SGD.new([T.ones([2]).requires_grad_], lr: 0.1)
    assert_raises(NotImplementedError) { T::Optim::LRScheduler.new(optimizer).step }
  end

  def test_batch_size
    size = T::Data::Samplers::BatchSize.new(2)
    assert_equal 2, size
    assert_equal [0, 0], Array.new(size, 0)
  end

  private

  # Kolejność losowania zależy od std::shuffle, które w MSVC działa inaczej. Reszta wyniku jest wspólna.
  def same_result?(name, *results)
    if name == 'distributed_samplers' && RUBY_PLATFORM.include?('mswin')
      results = results.map { |text| text.sub(/\A.*?\]\], \[\[.*?\]\]/, '') }
    end
    ReferenceMatch.same?(*results)
  end

  def quietly(&)
    stderr = $stderr.dup
    $stderr.reopen(File::NULL)
    yield
  ensure
    $stderr.reopen(stderr)
  end

  def stage_ids
    rows = File.foreach(File.join(AUDIT, 'scope.tsv'), encoding: 'UTF-8').map { |line| line.split("\t") }
    rows.select { |row| row[3] == '1.7' && row[1] == 'public' }.map(&:first).sort
  end

  def table(name)
    File.readlines(File.join(AUDIT, name), chomp: true, encoding: 'UTF-8').drop(1).map { |line| line.split("\t") }
  end

  def visible?(path)
    name, separator, method = path.partition(/[.#]/)
    owner = Object.const_get(name)
    return owner.respond_to?(method) if separator == '.'

    owner.method_defined?(method) || owner.private_method_defined?(method)
  end
end
