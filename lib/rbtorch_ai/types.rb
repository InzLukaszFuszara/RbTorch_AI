# frozen_string_literal: true

module RbTorchAI
  # Skalar ATen przekazywany do operatorów liczbowych.
  class Scalar
    # Przyjmuje Integer, Float, Complex, true lub false.
    def initialize(value = 0, move: false)
      if value.is_a?(Scalar)
        assign(value, move: move)
        return
      end

      @value = concrete(value)
      @value.is_a?(Integer) && @value >= 2**63 ? to_uint64 : is_floating_point
    end

    ##
    # :method: equal
    #
    # Porównuje skalar z liczbą lub wartością logiczną według reguł c10::Scalar.

    ##
    # :method: is_integral
    #
    # Argument include_bool domyślnie uwzględnia wartości logiczne.

    ##
    # :method: is_floating_point
    #
    # Sprawdza typ zmiennoprzecinkowy.
  end

  module C10
    # Ruby używa nil do oznaczenia braku wartości.
    module Optional
      # Sprawdza obecność wartości, także dla false.
      def self.has_value(value) # rubocop:disable Naming/PredicatePrefix, Naming/PredicateMethod
        !value.nil?
      end

      # Zwraca wartość lub zgłasza brak.
      def self.value(value)
        raise 'bad optional access' if value.nil?

        value
      end

      # Zwraca fallback wyłącznie dla nil.
      def self.value_or(value, fallback)
        value.nil? ? fallback : value
      end
    end

    # Widok stałej kopii tablicy Ruby przekazywanej do operatorów ATen.
    # Od LibTorch 2.10 klasa podstawowa ArrayRef z nagłówka torch/headeronly.
    class HeaderOnlyArrayRef
      # Kopiuje tablicę, aby jej późniejsze zmiany nie unieważniły widoku.
      def initialize(values = [])
        assign(values)
      end

      # Przypisuje zawartość innego widoku lub tablicy.
      def assign(values)
        values = values.values if values.is_a?(HeaderOnlyArrayRef)
        values = values.data if values.is_a?(SmallVector)
        raise TypeError, 'Expected Array' unless values.is_a?(Array)

        @values = values.dup.freeze
        self
      end

      ##
      # :method: at
      #
      # Zwraca element o podanym indeksie od zera. Poza zakresem zgłasza IndexError.

      ##
      # :method: front
      #
      # Pierwszy element.

      ##
      # :method: back
      #
      # Ostatni element.

      # Odczyt z kontrolą zakresu jak w metodzie at.
      alias [] at

      # Sprawdza predykat do pierwszego fałszywego wyniku.
      def all_match(&) # rubocop:disable Naming/PredicateMethod
        raise ArgumentError, 'Expected a predicate block' unless block_given?

        @values.all?(&)
      end

      # Tworzy widok fragmentu od start o zadanej długości.
      def slice(start, length = @values.size - start)
        raise TypeError unless start.is_a?(Integer) && length.is_a?(Integer)
        raise IndexError if start.negative? || length.negative? || start + length > @values.size

        self.class.new(@values.slice(start, length))
      end

      # Liczba elementów widoku.
      def size
        @values.size
      end

      # Czy widok nie zawiera elementów.
      def empty # rubocop:disable Naming/PredicateMethod
        @values.empty?
      end

      # Kopia elementów widoku.
      def vec
        @values.dup
      end

      # Porównanie zawartości dwóch widoków.
      def equals(other) # rubocop:disable Naming/PredicateMethod
        other.is_a?(HeaderOnlyArrayRef) && @values == other.values
      end

      protected

      # Tablica stanowiąca podstawę widoku.
      attr_reader :values
    end

    # Widok używany w sygnaturach ATen i c10.
    class ArrayRef < HeaderOnlyArrayRef
    end

    # Opcjonalny widok tablicy. Pusta tablica jest wartością obecną.
    class OptionalArrayRef
      # Domyślnie tworzy obiekt bez wartości.
      def initialize(values = nil)
        assign(values)
      end

      # Zastępuje zawartość widoku.
      def assign(values)
        values = values.ref if values.is_a?(OptionalArrayRef)
        @ref = values.nil? ? nil : ArrayRef.new(values)
        self
      end

      # Umieszcza widok w obiekcie i zwraca go.
      def emplace(values)
        assign(values)
        value
      end

      # Sprawdza obecność widoku.
      def has_value # rubocop:disable Naming/PredicatePrefix
        Optional.has_value(@ref)
      end
      alias to_bool has_value

      # Pobiera widok albo zgłasza brak.
      def value
        Optional.value(@ref)
      end
      alias deref value
      alias get value

      # Pobiera widok lub widok domyślny.
      def value_or(default)
        @ref || ArrayRef.new(default)
      end

      # Usuwa przechowywany widok.
      def reset
        @ref = nil
      end
      alias close reset

      # Zamienia widoki dwóch obiektów.
      def swap(other)
        raise TypeError unless other.is_a?(OptionalArrayRef)
        raise FrozenError if frozen? || other.frozen?

        @ref, other.ref = other.ref, @ref
        nil
      end

      # Porównuje obecność oraz zawartość.
      def ==(other)
        return has_value && @ref == other if other.is_a?(HeaderOnlyArrayRef)

        other.is_a?(OptionalArrayRef) && contents == other.contents
      end

      protected

      # Widok przechowywany przez obiekt.
      attr_accessor :ref

      # Zawartość do porównań z innym widokiem.
      def contents
        @ref&.instance_variable_get(:@values)
      end
    end
  end
end
