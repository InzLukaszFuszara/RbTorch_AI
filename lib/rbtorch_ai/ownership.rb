# frozen_string_literal: true

module RbTorchAI
  # Własność obiektów C10. Wskaźniki pozostają po stronie rozszerzenia.
  module C10
    # Specjalizacja intrusive_ptr dla komórki zawierającej IValue.
    class IntrusivePtr
      # Tworzy jedynego właściciela wartości.
      def self.make(value)
        new(value.is_a?(IValue) ? value : IValue.new(value))
      end
    end

    # Tworzy uchwyt z licznikiem referencji c10.
    def self.make_intrusive(value)
      IntrusivePtr.make(value)
    end

    # Widok utrzymuje źródło przy życiu do zamknięcia lub przypisania.
    class MaybeOwned
      # Kopia lub przeniesienie innego uchwytu.
      def initialize(other = nil, move: false)
        @borrowed = true
        assign(other, move: move) if other
      end

      # Tworzy widok bez kopiowania obiektu.
      def self.borrowed(value)
        new.tap { |handle| handle.send(:store, value, true) }
      end

      # Przyjmuje wartość lub konstruuje ją w miejscu z bloku.
      def self.owned(value = nil)
        value = yield if block_given?
        new.tap { |handle| handle.send(:store, value, false) }
      end

      # Kopiuje lub przenosi uchwyt, zachowując rodzaj własności.
      def assign(other, move: false)
        raise TypeError unless other.is_a?(MaybeOwned)
        return self if equal?(other)

        store(other.get, other.unsafe_is_borrowed)
        other.close if move
        self
      end

      # Odczytuje referencję, opcjonalnie przenosząc wartość właściciela.
      def deref(move: false)
        raise 'Empty handle' if @value.nil?

        @value.tap { close if move && !@borrowed }
      end

      # Zwraca wskazywaną wartość lub nil.
      attr_reader :value
      alias get value

      # Informuje, czy uchwyt jest widokiem.
      def unsafe_is_borrowed
        @borrowed
      end

      # Zwalnia referencję Ruby.
      def close
        @value = nil
      end

      private

      def store(value, borrowed)
        @borrowed = borrowed
        @value = value
      end
    end

    # Operacje na pożyczonych referencjach. Argument docelowy jest uchwytem.
    module MaybeOwnedTraitsGenericImpl
      # Tworzy widok wartości.
      def create_borrow(value)
        MaybeOwned.borrowed(value)
      end

      # Przypisuje referencję do istniejącego widoku.
      def assign_borrow(target, source)
        target.assign(source)
        nil
      end

      # Kończy okres obowiązywania widoku.
      def destroy_borrow(handle)
        handle.close
      end

      # Zwraca obiekt Ruby zamiast adresu.
      def pointer_from_borrow(handle)
        handle.get
      end

      # Pobiera wartość z aktywnego widoku.
      def reference_from_borrow(handle)
        handle.deref
      end

      # Sprawdza obecność pożyczonego obiektu.
      def debug_borrow_is_valid(handle)
        handle.unsafe_is_borrowed && !handle.get.nil?
      end

      extend self # rubocop:disable Style/ModuleFunction
    end

    # Wspólny adapter szablonów dla wartości obsługiwanych przez Ruby.
    module MaybeOwnedTraits
      extend MaybeOwnedTraitsGenericImpl
    end

    # Uchwyt przenoszący własność bez kopiowania przechowywanego obiektu.
    class ExclusivelyOwned
      # Konstrukcja z wartości, przeniesienie lub konstrukcja w bloku.
      def initialize(value = nil)
        assign(block_given? ? yield : value)
      end

      # Zwraca obiekt albo nil po przeniesieniu.
      attr_reader :value
      alias get value

      # Pobiera wartość z aktywnego uchwytu.
      def deref
        raise 'Empty handle' if @value.nil?

        @value
      end

      # Przenosi obiekt ze źródła.
      def assign(source)
        return self if equal?(source)

        @value = source.is_a?(ExclusivelyOwned) ? source.take : source
        self
      end

      # Oddaje wartość i zeruje uchwyt.
      def take
        @value.tap { close }
      end

      # Porzuca przechowywaną wartość.
      def close
        @value = nil
      end
    end

    # Operacje na reprezentacji właściciela Tensor lub Storage.
    module ExclusivelyOwnedTraits
      # Tworzy pusty uchwyt.
      def null_repr
        ExclusivelyOwned.new
      end

      # Konstruuje obiekt w bloku.
      def create_in_place(&)
        ExclusivelyOwned.new(&)
      end

      # Przenosi wartość do uchwytu.
      def move_to_repr(value)
        ExclusivelyOwned.new(value)
      end

      # Zamyka uchwyt.
      def destroy_owned(handle)
        handle.close
      end

      # Zwraca wartość i opróżnia uchwyt.
      def take(handle)
        handle.take
      end

      # Pobiera referencję do obiektu.
      def get_impl(handle)
        handle.get
      end

      extend self # rubocop:disable Style/ModuleFunction
    end

    # Specjalizacja operacji dla Tensor.
    module ExclusivelyOwnedTensorTraits
      extend ExclusivelyOwnedTraits
    end

    # Referencja do deskryptora. Porównanie sprawdza adres deskryptora w C++.
    class SingletonTypePtr
      # Argumentem jest deskryptor lub nil.
      def initialize(type)
        raise TypeError unless type.nil? || type.is_a?(Type)

        @get = type
      end

      # Zwraca deskryptor lub nil.
      attr_reader :get

      # Wymaga niepustej referencji.
      def deref
        get || raise('Null type')
      end

      # Sprawdza obecność deskryptora.
      def to_bool # rubocop:disable Naming/PredicateMethod
        !get.nil?
      end

      # Porównuje tożsamość dwóch typów.
      def ==(other)
        rhs = other.is_a?(SingletonTypePtr) ? other.get : other
        return get.nil? if rhs.nil?

        to_bool && rhs.is_a?(Type) && get.send(:same_descriptor, rhs)
      end
    end

    # Typy przechowywane przez c10::TypePtr.
    class Type
      # Przechowuje typ pojedynczy albo współdzielony.
      class SingletonOrSharedTypePtr < SingletonTypePtr
        # Kopiuje referencję lub pobiera ją z przenoszonego wskaźnika.
        def initialize(source = nil, move: false)
          super(source.is_a?(SingletonTypePtr) ? source.get : source)
          source.close if move && source.is_a?(SingletonOrSharedTypePtr)
        end

        # Zastępuje zawartość referencji.
        def assign(source, move: false)
          initialize(source, move: move) unless equal?(source)
          self
        end

        # Zwalnia przechowywany deskryptor.
        def close
          @get = nil
        end
      end

      # Zwraca zgodny typ lub nil. Parametr szablonu jest klasą Ruby.
      def cast(klass)
        raise TypeError unless klass.is_a?(Class) && klass <= Type

        self if is_a?(klass)
      end
      alias cast_raw cast

      # Zwraca zgodny typ albo zgłasza wyjątek.
      def expect(klass)
        cast(klass) || raise(TypeError, "Expected #{klass}")
      end
      alias expect_ref expect
      alias create_with_contained with_contained
      alias native_subtype is_subtype_of_ext
      private :native_subtype

      # Przyjmuje również uchwyty typów c10.
      def is_subtype_of_ext(other, diagnostic = nil) # rubocop:disable Naming/PredicatePrefix
        native_subtype(other.is_a?(SingletonTypePtr) ? other.deref : other, diagnostic)
      end
    end

    # Wynik wnioskowania typu lub przyczyna błędu.
    class InferredType
      # Przyjmuje Type albo opis błędu.
      def initialize(result)
        raise TypeError unless result.is_a?(Type) || result.is_a?(String)

        @result = result
      end

      # Czy wynik zawiera typ.
      def success # rubocop:disable Naming/PredicateMethod
        @result.is_a?(Type)
      end

      # Odczytuje typ po sukcesie.
      def type
        raise @result.to_s unless success

        @result
      end

      # Odczytuje przyczynę niepowodzenia.
      def reason
        raise 'Successful inference' if success

        @result
      end
    end

    # Wynik dopasowania zmiennych typu.
    class MatchTypeReturn
      # Konstruuje wynik nieudanego dopasowania.
      def initialize(reason)
        @reason = reason
      end

      # Tworzy udane dopasowanie.
      def self.success
        new(nil)
      end

      # Zwraca przyczynę niepowodzenia.
      attr_reader :reason

      # Czy dopasowanie zakończyło się sukcesem.
      def success # rubocop:disable Naming/PredicateMethod
        reason.nil?
      end
    end

    # Konwersje parametryzowane symbolem typu.
    class IValue
      # Ograniczony zbiór konwersji dozwolonych dla IValue.
      TARGETS = %i[int double bool string tensor list tuple generic_dict storage generator device stream
                   complex_double object enum_holder].freeze

      # Konwertuje wartość. Opcja move opróżnia źródło po udanej konwersji.
      def to(target, move: false)
        raise ArgumentError unless TARGETS.include?(target)

        public_send("to_#{target}").tap { assign(IValue.new(nil)) if move }
      end

      # Zwraca nil dla None.
      def to_optional(target)
        to(target) unless is_none
      end
    end

    # Parametry szablonów liczbowych podawane jako argumenty Ruby.
    module LLVM
      class << self
        alias is_int is_int_n
        alias is_uint is_uint_n

        # Sprawdza przesuniętą liczbę ze znakiem.
        def is_shifted_int(bits, shift, value) # rubocop:disable Naming/PredicatePrefix
          shifted(:is_int, bits, shift, value)
        end

        # Sprawdza przesuniętą liczbę bez znaku.
        def is_shifted_uint(bits, shift, value) # rubocop:disable Naming/PredicatePrefix
          shifted(:is_uint, bits, shift, value)
        end

        # Oblicza wyrównanie adresu liczbowego bez odczytu pamięci.
        def align_addr(address, alignment)
          raise RangeError unless is_power_of2_64(alignment)

          align_to(address, alignment)
        end

        # Zwraca liczbę bajtów do wyrównania.
        def alignment_adjustment(address, alignment)
          (align_addr(address, alignment) - address) % (2**64)
        end

        private

        def shifted(method, bits, shift, value)
          raise RangeError unless shift.between?(0, 63) && bits.between?(1, 64 - shift)

          public_send(method, bits + shift, value) && (value % (1 << shift)).zero?
        end
      end
    end
  end
end
