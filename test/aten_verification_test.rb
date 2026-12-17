# frozen_string_literal: true

require 'csv'
require 'minitest/autorun'

# Spójność tabeli audit/aten-verification.tsv (tools/aten_verify.py) z rejestrem 1.4.
class AtenVerificationTest < Minitest::Test
  AUDIT = File.expand_path('../audit', __dir__)
  STATUSES = %w[values shape error unavailable crash unsupported mismatch].freeze

  def table(name)
    CSV.read(File.join(AUDIT, name), col_sep: "\t", headers: true, encoding: 'UTF-8', quote_char: "\x00")
  end

  def verified_ids
    table('aten-verification.tsv').map { |row| row['id'] }
  end

  def test_every_dispatcher_overload_has_a_result
    scope = table('scope.tsv').to_h { |row| [row['id'], row['schema']] }
    expected = table('aten-overloads.tsv').map { |row| row['id'] }.reject { |id| scope.fetch(id) == '-' }
    assert_empty expected - verified_ids
  end

  def test_rows_are_unique_with_known_statuses
    ids = verified_ids
    assert_equal ids.size, ids.uniq.size
    assert_empty table('aten-verification.tsv').map { |row| row['status'] } - STATUSES
  end

  def test_no_open_mismatch
    open = table('aten-verification.tsv').select { |row| row['status'] == 'mismatch' }
    assert_empty(open.map { |row| "#{row['cpp']} #{row['note']}" })
  end

  def test_other_ids_are_classified
    ids = table('aten-verification.tsv').map { |row| row['id'] }
    other = table('aten-verification-other.tsv').map { |row| row['id'] }
    assert_empty ids & other
    assert_equal 8403, (ids | other).size
    assert_equal 3416, table('c10-verification.tsv').size
  end
end
