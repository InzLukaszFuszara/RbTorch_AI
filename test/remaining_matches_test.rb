# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'
require_relative 'c10_profile'

# Ostatnia partia deklaracji inwentarza 1.3.
class RemainingMatchesTest < Minitest::Test
  def test_disjoint_ids
    ids = rows('remaining').map(&:first)
    assert_equal 349, ids.size
    assert_equal ids, ids.uniq
    assert_empty ids & (rows('matches') + rows('more')).map(&:first)
  end

  def test_final_inventory
    inventory = index_by_id
    assert_equal 3416, inventory.size
    assert(inventory.values.none? { |record| record[2] == '-' || record.last == 'unmapped' })
    rows('remaining').each do |row|
      assert_equal row[1, 4], inventory.fetch(row.first)
    end
  end

  def test_candidates
    rows('remaining').each do |row|
      id, path, status, binding = row.values_at(0, 3, 4, 5)
      assert_equal binding == 'proposed' ? 'proposed' : 'candidate', status, id
      next unless status == 'candidate'
      next if C10Profile.optional?(path)

      name, sep, method = path.partition(/[.#]/)
      owner = Object.const_get(name)
      assert sep == '.' ? owner.respond_to?(method) : owner.public_method_defined?(method), path
    end
  end

  private

  def index_by_id
    rows('overloads').to_h { |row| [row.first, row.values_at(1, 2, 4, 5)] }
  end

  def rows(name)
    file = File.expand_path("../audit/c10-#{name}.tsv", __dir__)
    File.readlines(file, chomp: true, encoding: 'UTF-8').drop(1).map { |line| line.split("\t") }
  end
end
