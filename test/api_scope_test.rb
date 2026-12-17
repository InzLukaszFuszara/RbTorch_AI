# frozen_string_literal: true

require 'minitest/autorun'
require 'csv'

# Spójność inwentarza 1.2, bez uruchamiania LibTorch.
class ApiScopeTest < Minitest::Test
  def self.rows(file)
    path = File.expand_path("../audit/#{file}.tsv", __dir__)
    CSV.read(path, headers: true, col_sep: "\t", encoding: 'UTF-8').map(&:to_h)
  end

  RECORDS = rows('scope').freeze
  STAGES = ('1.3'..'1.9').to_a.freeze
  PUBLIC_API = RECORDS.select { |row| row['status'] == 'public' }.to_h { |row| [row['id'], row] }.freeze

  def test_identity
    assert_equal RECORDS.size, RECORDS.map { |row| row['id'] }.uniq.size
    assert_equal %w[duplicate internal public removed], RECORDS.map { |row| row['status'] }.uniq.sort
  end

  def test_duplicate_links
    duplicates = RECORDS.select { |row| row['status'] == 'duplicate' }
    assert_empty duplicates.map { |row| row['primary'] } - PUBLIC_API.keys
  end

  def test_summary
    self.class.rows('scope-summary').each do |summary|
      ids = profile_ids(summary.fetch('profile'))
      assert_equal summary.fetch('unique_public').to_i, ids.size
      counts = ids.map { |id| PUBLIC_API.fetch(id).fetch('stage') }.tally
      assert_equal summary.slice(*STAGES).transform_values(&:to_i), counts
    end
  end

  def test_specializations
    methods = PUBLIC_API.values.select { |row| row['cpp'] == 'torch::dynamo::autograd::IValuePacker::packed_type' }
    assert_operator methods.size, :>, methods.map { |row| row['type'] }.uniq.size
  end

  def test_documentation_delta
    names = File.readlines(File.expand_path('../audit/sphinx-names.txt', __dir__), chomp: true, encoding: 'UTF-8')
    assert_equal(names - RECORDS.map { |row| row['cpp'] }, self.class.rows('sphinx-delta').map do |row|
      row['cpp_main']
    end)
  end

  private

  def profile_ids(profile)
    RECORDS.filter_map do |row|
      next unless profile == 'union' || row['profiles'].split(',').include?(profile)

      row['primary'] == '-' ? row['id'] : row['primary']
    end & PUBLIC_API.keys
  end
end
