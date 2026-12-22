# frozen_string_literal: true

# Porównanie z referencją C++ zapisaną na innym komputerze. Jądra LibTorch zależą od procesora
# (AVX2, AVX512, MKL), więc liczby zmiennoprzecinkowe mogą różnić się w ostatnich cyfrach.
# Tekst, liczby całkowite i kształty muszą być identyczne.
module ReferenceMatch
  FLOAT = /-?\d+\.\d+(?:e[-+]?\d+)?/

  def self.same?(expected, actual, absolute: 1e-5)
    # MSVC podaje nazwy typów z prefiksem struct lub class.
    actual = actual.gsub(/\b(?:struct|class) /, '') if RUBY_PLATFORM.include?('mswin')
    return true if expected == actual
    return false unless expected.gsub(FLOAT, '?') == actual.gsub(FLOAT, '?')

    expected.scan(FLOAT).zip(actual.scan(FLOAT)).all? { |pair| close?(*pair.map(&:to_f), absolute) }
  end

  def self.close?(expected, actual, absolute)
    (expected - actual).abs <= [absolute, expected.abs * 1e-5].max
  end
end
