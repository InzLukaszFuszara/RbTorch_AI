# frozen_string_literal: true

module RbTorchAI
  module C10
    # Liczba typu C++ float. Działania z Half, BFloat16, Float8* i SymInt wybierają
    # przeciążenia z parametrem float, a zwykły Float Ruby wybiera przeciążenia double.
    # Wartość jest zaokrąglana do pojedynczej precyzji.
    #
    #   RbTorchAI::C10::Half.new(6) / RbTorchAI::C10::Float32.new(2.25) # => 2.6666667461395264
    #   RbTorchAI::C10::Half.new(6) / 2.25                              # => 2.6666666666666665
    class Float32
      ##
      # :method: +
      # :call-seq:
      #   +(number)
      #
      # Odpowiednik c10::operator+(float, T) dla T = Half, BFloat16, Float8* lub SymInt.
      # Metody -, *, /, <, >, <= i >= działają tak samo.

      # Tworzy liczbę float z wartości Ruby.
      def initialize(value)
        @value = [Float(value)].pack('f').unpack1('f')
        freeze
      end

      # Wartość jako Float Ruby.
      def to_f
        @value
      end

      # Równość z liczbą Ruby, Float32 lub SymInt (przeciążenie operator==(float, const SymInt &)).
      def ==(other)
        # Dokładne porównanie jak operator== w C++.
        return @value == other.to_f if other.is_a?(Float32) || other.is_a?(Numeric) # rubocop:disable Lint/FloatComparison

        other == self
      end

      # Zapis w konsoli.
      def inspect
        "#<#{self.class.name} #{@value}>"
      end
    end
  end
end
