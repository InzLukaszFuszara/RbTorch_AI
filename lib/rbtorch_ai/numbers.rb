# frozen_string_literal: true

# Wygenerowano przez tools/c10_numbers.py.
module RbTorchAI
  module C10
    # Konwersja lewego operandu w protokole Ruby.
    module NumericCoercion
      # Zachowuje kolejność argumentów przeciążenia C++.
      def coerce(number)
        [Scalar.new(number), self]
      end
    end
    private_constant :NumericCoercion

    # Operacje c10::BFloat16.
    class BFloat16
      include NumericCoercion

      ##
      # :method: &
      #
      # Odpowiednik c10::operator&.

      ##
      # :method: *
      #
      # Odpowiednik c10::operator*.

      ##
      # :method: +
      #
      # Odpowiednik c10::operator+.

      ##
      # :method: -
      #
      # Odpowiednik c10::operator-.

      ##
      # :method: -@
      #
      # Odpowiednik c10::operator-.

      ##
      # :method: /
      #
      # Odpowiednik c10::operator/.

      ##
      # :method: <
      #
      # Odpowiednik c10::operator<.

      ##
      # :method: >
      #
      # Odpowiednik c10::operator>.

      ##
      # :method: ^
      #
      # Odpowiednik c10::operator^.

      ##
      # :method: add!
      #
      # Odpowiednik c10::operator+=.

      ##
      # :method: div!
      #
      # Odpowiednik c10::operator/=.

      ##
      # :method: mul!
      #
      # Odpowiednik c10::operator*=.

      ##
      # :method: sub!
      #
      # Odpowiednik c10::operator-=.

      ##
      # :method: to_float
      #
      # Odpowiednik c10::BFloat16::operator float.

      ##
      # :method: |
      #
      # Odpowiednik c10::operator|.

      ##
      # :singleton-method: from_bits
      #
      # Odpowiednik c10::BFloat16::from_bits.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::BFloat16::BFloat16.
    end

    # Operacje c10::Float8_e4m3fn.
    class Float8E4M3FN
      include NumericCoercion

      ##
      # :method: *
      #
      # Odpowiednik c10::operator*.

      ##
      # :method: +
      #
      # Odpowiednik c10::operator+.

      ##
      # :method: -
      #
      # Odpowiednik c10::operator-.

      ##
      # :method: -@
      #
      # Odpowiednik c10::operator-.

      ##
      # :method: /
      #
      # Odpowiednik c10::operator/.

      ##
      # :method: add!
      #
      # Odpowiednik c10::operator+=.

      ##
      # :method: div!
      #
      # Odpowiednik c10::operator/=.

      ##
      # :method: isnan
      #
      # Odpowiednik c10::Float8_e4m3fn::isnan.

      ##
      # :method: mul!
      #
      # Odpowiednik c10::operator*=.

      ##
      # :method: sub!
      #
      # Odpowiednik c10::operator-=.

      ##
      # :method: to_float
      #
      # Odpowiednik c10::Float8_e4m3fn::operator float.

      ##
      # :singleton-method: from_bits
      #
      # Odpowiednik c10::Float8_e4m3fn::from_bits.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::Float8_e4m3fn::Float8_e4m3fn.
    end

    # Operacje c10::Float8_e4m3fnuz.
    class Float8E4M3FNUZ
      include NumericCoercion

      ##
      # :method: *
      #
      # Odpowiednik c10::operator*.

      ##
      # :method: +
      #
      # Odpowiednik c10::operator+.

      ##
      # :method: -
      #
      # Odpowiednik c10::operator-.

      ##
      # :method: -@
      #
      # Odpowiednik c10::operator-.

      ##
      # :method: /
      #
      # Odpowiednik c10::operator/.

      ##
      # :method: add!
      #
      # Odpowiednik c10::operator+=.

      ##
      # :method: div!
      #
      # Odpowiednik c10::operator/=.

      ##
      # :method: isnan
      #
      # Odpowiednik c10::Float8_e4m3fnuz::isnan.

      ##
      # :method: mul!
      #
      # Odpowiednik c10::operator*=.

      ##
      # :method: sub!
      #
      # Odpowiednik c10::operator-=.

      ##
      # :method: to_float
      #
      # Odpowiednik c10::Float8_e4m3fnuz::operator float.

      ##
      # :singleton-method: from_bits
      #
      # Odpowiednik c10::Float8_e4m3fnuz::from_bits.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::Float8_e4m3fnuz::Float8_e4m3fnuz.
    end

    # Operacje c10::Float8_e5m2.
    class Float8E5M2
      include NumericCoercion

      ##
      # :method: *
      #
      # Odpowiednik c10::operator*.

      ##
      # :method: +
      #
      # Odpowiednik c10::operator+.

      ##
      # :method: -
      #
      # Odpowiednik c10::operator-.

      ##
      # :method: -@
      #
      # Odpowiednik c10::operator-.

      ##
      # :method: /
      #
      # Odpowiednik c10::operator/.

      ##
      # :method: add!
      #
      # Odpowiednik c10::operator+=.

      ##
      # :method: div!
      #
      # Odpowiednik c10::operator/=.

      ##
      # :method: isinf
      #
      # Odpowiednik c10::Float8_e5m2::isinf.

      ##
      # :method: isnan
      #
      # Odpowiednik c10::Float8_e5m2::isnan.

      ##
      # :method: mul!
      #
      # Odpowiednik c10::operator*=.

      ##
      # :method: sub!
      #
      # Odpowiednik c10::operator-=.

      ##
      # :method: to_float
      #
      # Odpowiednik c10::Float8_e5m2::operator float.

      ##
      # :singleton-method: from_bits
      #
      # Odpowiednik c10::Float8_e5m2::from_bits.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::Float8_e5m2::Float8_e5m2.
    end

    # Operacje c10::Float8_e5m2fnuz.
    class Float8E5M2FNUZ
      include NumericCoercion

      ##
      # :method: *
      #
      # Odpowiednik c10::operator*.

      ##
      # :method: +
      #
      # Odpowiednik c10::operator+.

      ##
      # :method: -
      #
      # Odpowiednik c10::operator-.

      ##
      # :method: -@
      #
      # Odpowiednik c10::operator-.

      ##
      # :method: /
      #
      # Odpowiednik c10::operator/.

      ##
      # :method: add!
      #
      # Odpowiednik c10::operator+=.

      ##
      # :method: div!
      #
      # Odpowiednik c10::operator/=.

      ##
      # :method: isinf
      #
      # Odpowiednik c10::Float8_e5m2fnuz::isinf.

      ##
      # :method: isnan
      #
      # Odpowiednik c10::Float8_e5m2fnuz::isnan.

      ##
      # :method: mul!
      #
      # Odpowiednik c10::operator*=.

      ##
      # :method: sub!
      #
      # Odpowiednik c10::operator-=.

      ##
      # :method: to_float
      #
      # Odpowiednik c10::Float8_e5m2fnuz::operator float.

      ##
      # :singleton-method: from_bits
      #
      # Odpowiednik c10::Float8_e5m2fnuz::from_bits.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::Float8_e5m2fnuz::Float8_e5m2fnuz.
    end

    # Operacje c10::Float8_e8m0fnu.
    class Float8E8M0FNU
      ##
      # :method: isnan
      #
      # Odpowiednik c10::Float8_e8m0fnu::isnan.

      ##
      # :method: to_float
      #
      # Odpowiednik c10::Float8_e8m0fnu::operator float.

      ##
      # :singleton-method: from_bits
      #
      # Odpowiednik c10::Float8_e8m0fnu::from_bits.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::Float8_e8m0fnu::Float8_e8m0fnu.
    end

    # Operacje c10::Half.
    class Half
      include NumericCoercion

      ##
      # :method: *
      #
      # Odpowiednik c10::operator*.

      ##
      # :method: +
      #
      # Odpowiednik c10::operator+.

      ##
      # :method: -
      #
      # Odpowiednik c10::operator-.

      ##
      # :method: -@
      #
      # Odpowiednik c10::operator-.

      ##
      # :method: /
      #
      # Odpowiednik c10::operator/.

      ##
      # :method: add!
      #
      # Odpowiednik c10::operator+=.

      ##
      # :method: div!
      #
      # Odpowiednik c10::operator/=.

      ##
      # :method: mul!
      #
      # Odpowiednik c10::operator*=.

      ##
      # :method: sub!
      #
      # Odpowiednik c10::operator-=.

      ##
      # :method: to_float
      #
      # Odpowiednik c10::Half::operator float.

      ##
      # :singleton-method: from_bits
      #
      # Odpowiednik c10::Half::from_bits.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::Half::Half.
    end

    # Operacje c10::SymBool.
    class SymBool
      ##
      # :method: &
      #
      # Odpowiednik c10::SymBool::operator&.

      ##
      # :method: |
      #
      # Odpowiednik c10::SymBool::operator|.

      ##
      # :method: ~
      #
      # Odpowiednik c10::SymBool::operator~.
    end

    # Operacje c10::SymFloat.
    class SymFloat
      ##
      # :method: !=
      #
      # Odpowiednik c10::SymFloat::operator!=.

      ##
      # :method: <
      #
      # Odpowiednik c10::SymFloat::operator<.

      ##
      # :method: <=
      #
      # Odpowiednik c10::SymFloat::operator<=.

      ##
      # :method: ==
      #
      # Odpowiednik c10::SymFloat::operator==.

      ##
      # :method: >
      #
      # Odpowiednik c10::SymFloat::operator>.

      ##
      # :method: >=
      #
      # Odpowiednik c10::SymFloat::operator>=.
    end

    # Operacje c10::SymInt.
    class SymInt
      include NumericCoercion

      ##
      # :method: !=
      #
      # Odpowiednik c10::operator!=.

      ##
      # :method: %
      #
      # Odpowiednik c10::operator%.

      ##
      # :method: *
      #
      # Odpowiednik c10::operator*.

      ##
      # :method: +
      #
      # Odpowiednik c10::operator+.

      ##
      # :method: -
      #
      # Odpowiednik c10::operator-.

      ##
      # :method: -@
      #
      # Odpowiednik c10::operator-.

      ##
      # :method: /
      #
      # Odpowiednik c10::operator/.

      ##
      # :method: <
      #
      # Odpowiednik c10::operator<.

      ##
      # :method: <=
      #
      # Odpowiednik c10::operator<=.

      ##
      # :method: ==
      #
      # Odpowiednik c10::operator==.

      ##
      # :method: >
      #
      # Odpowiednik c10::operator>.

      ##
      # :method: >=
      #
      # Odpowiednik c10::operator>=.
    end
  end
end
