# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Sprawdza obecność metod dla każdego ID. Semantykę sprawdza functions_test i references_test.
class MoreMatchesTest < Minitest::Test
  def test_registered_targets
    records = read_rows('c10-more')
    assert_equal 1000, records.size
    assert_equal records.size, records.map(&:first).uniq.size
    records.each do |row|
      id, _, _, path, status = row
      next if status == 'proposed'

      assert registered?(path), "#{id} #{path}"
    end
  end

  def test_disjoint_batches
    assert_empty read_rows('c10-more').map(&:first) & read_rows('c10-matches').map(&:first)
  end

  def test_inventory_join
    inventory = read_rows('c10-overloads').to_h { |row| [row.first, row.values_at(1, 2, 4, 5)] }
    read_rows('c10-more').each do |row|
      assert_equal row[1, 4], inventory.fetch(row.first)
    end
  end

  private

  def registered?(path)
    owner, separator, method = path.partition(/[.#]/)
    type = Object.const_get(owner)
    separator == '.' ? type.respond_to?(method) : type.public_method_defined?(method)
  end

  def read_rows(name)
    path = File.expand_path("../audit/#{name}.tsv", __dir__)
    File.readlines(path, chomp: true, encoding: 'UTF-8').drop(1).map { |line| line.split("\t") }
  end
end
