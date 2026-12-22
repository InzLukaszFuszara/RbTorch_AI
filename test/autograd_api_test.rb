# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'
require_relative 'autograd_api_cases'

# Etap 1.5: autograd. Manifest 431 identyfikatorów i porównanie z LibTorch
# (tools/autograd_reference.cpp → audit/autograd-reference.tsv). Zachowanie silnika
# sprawdza test/autograd_engine_test.rb.
class AutogradApiTest < Minitest::Test
  T = RbTorchAI
  AUDIT = File.expand_path('../audit', __dir__)
  REFERENCE = File.join(AUDIT, 'autograd-reference.tsv')

  def test_manifest_covers_stage
    rows = table('autograd-implemented.tsv')
    open = table('autograd-open.tsv')
    assert_equal stage_ids, (rows + open).map(&:first).sort
    assert_equal({ 'native' => 423, 'adapter' => 3 }, rows.map { |row| row[5] }.tally)
    # 2.3: ID dodane lub zmienione w LibTorch 2.15.0 czekają na etap 2.5.
    assert_equal 41, open.size
  end

  def test_every_path_is_visible
    paths = table('autograd-implemented.tsv').map { |row| row[4] }.uniq
    assert_empty(paths.reject { |path| visible?(path) })
  end

  def test_reference_covers_all_cases
    names = File.foreach(REFERENCE, encoding: 'UTF-8').map { |line| line.split("\t", 2).first }
    assert_equal AutogradApiCases::CASES.keys.sort, names.sort
  end

  def test_results_match_libtorch
    mismatches = File.foreach(REFERENCE, chomp: true, encoding: 'UTF-8').filter_map do |line|
      name, expected = line.split("\t", 2)
      actual = quietly { AutogradApiCases::CASES.fetch(name).call.inspect }
      [name, expected, actual] unless actual == expected
    end
    assert_empty mismatches
  end

  # Wątek Ruby liczy dalej, gdy silnik liczy gradienty bez GVL.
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
    rows.select { |row| row[3] == '1.5' && row[1] == 'public' }.map(&:first).sort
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
