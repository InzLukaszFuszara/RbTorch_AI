# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'
require_relative 'c10_verify_cases'

# Porównuje wyniki funkcji c10 z wynikami programu C++ (tools/c10_verify.py)
# dla każdej wartości enumów z dziedziny danej deklaracji.
class C10VerifyTest < Minitest::Test
  REFERENCE = File.expand_path('../audit/c10-verify-reference.tsv', __dir__)

  def test_reference_covers_all_cases
    ids = File.foreach(REFERENCE, encoding: 'UTF-8').map { |line| line.split("\t", 2).first }.uniq
    assert_equal C10VerifyCases::CASES.keys.sort, ids.sort
  end

  def test_results_match_cpp
    mismatches = File.foreach(REFERENCE, encoding: 'UTF-8').filter_map do |line|
      id, input, expected = line.chomp.split("\t", 3)
      actual = run_case(id, input)
      [id, input, expected, actual] unless actual == expected
    end
    assert_empty mismatches.first(10)
  end

  private

  def run_case(id, input)
    args = input.split(',').zip(C10VerifyCases::DOMAINS.fetch(id)).map { |name, kind| argument(kind, name) }
    show(C10VerifyCases::CASES.fetch(id).call(*args))
  rescue StandardError
    'error'
  end

  def argument(kind, name)
    case kind
    when 'flag' then name == 'true'
    when 'small', 'dims' then Integer(name)
    else name == 'nil' ? nil : name.to_sym
    end
  end

  def show(value)
    value.nil? ? 'nil' : value.to_s
  end
end
