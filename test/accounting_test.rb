# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Statystyki alokatora i arytmetyka o stałej szerokości.
class AccountingTest < Minitest::Test
  C = RbTorchAI::C10
  A = C::CachingAllocator
  MAX = (2**64) - 1

  def test_reference
    expected = ENV.fetch('ACCOUNTING_REFERENCE') { skip 'Brak wyników programu C++' }
    overflow, product = C.mul_overflows(MAX, 3)
    actual = allocation_fields + duration_fields + [overflow ? 1 : 0, product, C::Util.crc64("a\0b", 3).checksum]
    assert_equal expected.split.map(&:to_i), actual
  end

  def test_accumulated
    stat = A::Stat.new
    stat.increase(45)
    stat.decrease(5)
    stat.reset_accumulated
    assert_equal [40, 45, 0, 0], [stat.current, stat.peak, stat.allocated, stat.freed]
    assert_raises(RuntimeError) { stat.decrease(41) }
    assert_equal 40, stat.current
  end

  def test_time_resets
    duration = A::DurationStat.new
    duration.increase(4)
    duration.reset_accumulated
    assert_equal [0, 0, 4, 4], [duration.count, duration.total, duration.min, duration.max]
    duration.reset_peak
    assert_equal 0, duration.min
    assert_equal 0, duration.max
  end

  def test_mask
    indices = []
    A.for_each_selected_stat_type([true, false, true]) { |index| indices << index }
    assert_equal [0, 2], indices
    assert_raises(TypeError) { A.for_each_selected_stat_type([]) { flunk } }
    assert_raises(IndexError) { A.for_each_selected_stat_type([false, true, false]) { raise IndexError } }
  end

  def test_print_size
    assert_equal '1024 bytes', A.format_size(1024)
    assert_equal '2.00 KiB', A.format_size(2048)
  end

  def test_unsigned_sum
    assert_equal [true, 0], C.add_overflows(MAX, 1)
    assert_equal [false, MAX], C.add_overflows(MAX - 1, 1)
    assert_raises(RangeError) { C.add_overflows(-1, 1) }
  end

  def test_signed_product
    assert_equal [false, -21], C.mul_overflows(-7, 3, true)
    assert_equal [true, -(2**63)], C.mul_overflows(2**62, 2, true)
  end

  def test_range
    assert_equal [false, 1], C.safe_multiplies_u64([])
    assert_equal [false, 12], C.safe_multiplies_u64([MAX, 3, 4, 5], 1, 3)
    # Bez __builtin_mul_overflow (MSVC) LibTorch nie zgłasza przepełnienia iloczynu z zerem.
    assert_equal [!RUBY_PLATFORM.include?('mswin'), 0], C.safe_multiplies_u64([MAX, 2, 0])
    assert_raises(RuntimeError) { C.safe_multiplies_u64([3], 0, 2) }
  end

  def test_crc
    assert_equal C::Util.crc64('abc').checksum, C::Util.crc64('abcde', 3).checksum
    assert_equal MAX, C::Util::Crc64T.new(MAX).checksum
    assert_raises(RuntimeError) { C::Util.crc64('abc', 4) }
  end

  private

  def allocation_fields
    stat = A::Stat.new
    stat.increase(71)
    stat.decrease(19)
    stat.reset_peak
    [stat.current, stat.peak, stat.allocated, stat.freed]
  end

  def duration_fields
    duration = A::DurationStat.new
    [5, 2, 9].each { |n| duration.increase(n) }
    [duration.total, duration.min, duration.max, duration.count]
  end
end
