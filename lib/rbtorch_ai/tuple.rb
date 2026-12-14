# frozen_string_literal: true

# Generowane przez tools/c10_tuple.py.
module RbTorchAI
  module C10
    # Kopia elementów. Metody at, back oraz vec zachowują opakowanie IValue.
    class TupleElements
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::ivalue::TupleElements::TupleElements.

      ##
      # :method: size
      #
      # Odpowiednik c10::ivalue::TupleElements::size.

      ##
      # :method: empty
      #
      # Odpowiednik c10::ivalue::TupleElements::empty.

      ##
      # :method: at
      #
      # Odpowiednik c10::ivalue::TupleElements::at.

      ##
      # :method: []
      #
      # Odpowiednik c10::ivalue::TupleElements::operator[].

      ##
      # :method: back
      #
      # Odpowiednik c10::ivalue::TupleElements::back.

      ##
      # :method: vec
      #
      # Odpowiednik c10::ivalue::TupleElements::vec.

      ##
      # :method: hash
      #
      # Odpowiednik c10::ivalue::TupleElements::hash.

      ##
      # :method: set_contents
      #
      # Odpowiednik c10::ivalue::TupleElements::setContents.
    end

    # create_named przyjmuje tablicę lub TupleElements oraz TupleType. Zwraca IValue.
    class Tuple
      ##
      # :singleton-method: create_named
      #
      # Odpowiednik c10::ivalue::Tuple::createNamed.
    end

    # Stały napis LibTorch. Odczyt zwraca kopię danych w Ruby.
    class ConstantString
      ##
      # :singleton-method: create
      #
      # Odpowiednik c10::ivalue::ConstantString::create.

      ##
      # :method: string
      #
      # Odpowiednik c10::ivalue::ConstantString::string.

      ##
      # :method: string_view
      #
      # Odpowiednik c10::ivalue::ConstantString::string_view.

      ##
      # :method: to_s
      #
      # Odpowiednik c10::ivalue::ConstantString::operator const std::basic_string<char> &.
    end

    # Operacje modyfikują odbiorcę i przyjmują drugi SymInt.
    class SymInt
      ##
      # :method: add!
      #
      # Odpowiednik c10::SymInt::operator+=.

      ##
      # :method: mul!
      #
      # Odpowiednik c10::SymInt::operator*=.

      ##
      # :method: div!
      #
      # Odpowiednik c10::SymInt::operator/=.
    end

    # elements i tuple_size wymagają krotki. repr stosuje domyślne formatowanie LibTorch.
    class IValue
      ##
      # :singleton-method: uninitialized
      #
      # Odpowiednik c10::IValue::uninitialized.

      ##
      # :method: get_sub_values
      #
      # Odpowiednik c10::IValue::getSubValues.

      ##
      # :method: repr
      #
      # Odpowiednik c10::IValue::repr.

      ##
      # :method: elements
      #
      # Odpowiednik c10::ivalue::Tuple::elements.

      ##
      # :method: tuple_size
      #
      # Odpowiednik c10::ivalue::Tuple::size.
    end
  end
end
