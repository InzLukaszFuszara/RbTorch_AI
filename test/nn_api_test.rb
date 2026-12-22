# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'
require_relative 'nn_api_cases'
require_relative 'reference_match'

# Etap 1.6: torch::nn. Manifest 2539 identyfikatorów i porównanie z LibTorch
# (tools/nn_reference.cpp → audit/nn-reference.tsv): opcje, moduły (forward, backward,
# train/eval, clone, float64), functional, kontenery, init, utils i archiwa.
class NnApiTest < Minitest::Test
  T = RbTorchAI
  AUDIT = File.expand_path('../audit', __dir__)
  REFERENCE = File.join(AUDIT, 'nn-reference.tsv')
  # Sumy gradientów transformera to tysiące wartości, które się znoszą, więc ich błąd bezwzględny jest większy.
  ABSOLUTE = { 'module_transformer_encoder' => 1e-4 }.freeze

  def test_manifest_covers_stage
    rows = table('nn-implemented.tsv')
    assert_equal stage_ids, rows.map(&:first).sort
    assert_equal({ 'native' => 2421, 'adapter' => 107 }, rows.map { |row| row[5] }.tally)
    assert_empty table('nn-open.tsv')
  end

  def test_every_path_is_visible
    paths = table('nn-implemented.tsv').map { |row| row[4] }.uniq
    assert_empty(paths.reject { |path| visible?(path) })
  end

  def test_reference_covers_all_cases
    names = File.foreach(REFERENCE, encoding: 'UTF-8').map { |line| line.split("\t", 2).first }
    assert_equal NnApiCases::CASES.keys.sort, names.sort
  end

  # Referencja liczy w jednym wątku; sumy gradientów transformera zależą od kolejności redukcji.
  def test_results_match_libtorch
    threads = T.get_num_threads
    T.set_num_threads(1)
    mismatches = File.foreach(REFERENCE, chomp: true, encoding: 'UTF-8').filter_map do |line|
      name, expected = line.split("\t", 2)
      actual = quietly { NnApiCases::CASES.fetch(name).call.inspect }
      [name, expected, actual] unless ReferenceMatch.same?(expected, actual, absolute: ABSOLUTE.fetch(name, 1e-5))
    end
    assert_empty mismatches
  ensure
    T.set_num_threads(threads)
  end

  private

  def quietly(&)
    stderr = $stderr.dup
    $stderr.reopen(File::NULL)
    yield
  ensure
    $stderr.reopen(stderr)
  end

  def stage_ids
    rows = File.foreach(File.join(AUDIT, 'scope.tsv'), encoding: 'UTF-8').map { |line| line.split("\t") }
    rows.select { |row| row[3] == '1.6' && row[1] == 'public' }.map(&:first).sort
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
