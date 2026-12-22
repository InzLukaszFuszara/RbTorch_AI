# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Sprawdza każdą nową implementację w rejestrze 1.3.
class ImplementedSecondTest < Minitest::Test
  def test_distinct_batches
    assert_empty rows('implemented-2').map(&:first) & rows('implemented').map(&:first)
  end

  def test_all_entries
    inventory = index_by_id
    added = rows('implemented-2')
    assert_equal 474, added.length
    assert_equal 474, added.map(&:first).uniq.size
    added.each do |row|
      id, cpp, sig, path = row
      assert_equal [cpp, sig, path, 'candidate'], inventory.fetch(id)
      assert available?(path), "#{id} #{path}"
    end
  end

  private

  def index_by_id
    rows('overloads').to_h { |row| [row.first, row.values_at(1, 2, 4, 5)] }
  end

  def available?(path)
    name, separator, method = path.partition(/[.#]/)
    owner = Object.const_get(name)
    separator == '.' ? owner.respond_to?(method) : owner.public_method_defined?(method)
  end

  def rows(name)
    file = File.expand_path("../audit/c10-#{name}.tsv", __dir__)
    File.readlines(file, chomp: true, encoding: 'UTF-8').drop(1).map { |line| line.split("\t") }
  end
end
