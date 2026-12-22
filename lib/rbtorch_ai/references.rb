# frozen_string_literal: true

module RbTorchAI
  # Widoki i referencje c10 dla kolekcji Ruby.
  module C10
    # Pozycje iteratorów są indeksami. Koniec leży poza zakresem elementów.
    module ForwardPositions
      # Pierwsza pozycja.
      def begin
        0
      end
      alias cbegin begin

      # Pozycja za ostatnim elementem.
      def end
        size
      end
      alias cend end
    end
    private_constant :ForwardPositions

    # Pozycje w kolejności odwrotnej.
    module ReversePositions
      # Indeks ostatniego elementu.
      def rbegin
        size - 1
      end

      # Pozycja przed pierwszym elementem.
      def rend
        -1
      end
    end
    private_constant :ReversePositions

    # Widok bajtów.
    class StringView
      include ForwardPositions
      include ReversePositions

      alias crbegin rbegin
      alias crend rend

      # Kopiuje bajty do napisu docelowego i zwraca ich liczbę.
      def copy(destination, count, position = 0)
        raise TypeError unless destination.is_a?(String)

        bytes = substr(position, count).data.b
        raise IndexError if destination.bytesize < bytes.bytesize

        destination.replace((bytes + destination.b.byteslice(bytes.size..)).force_encoding(destination.encoding))
        bytes.size
      end
    end

    # Wektor int64_t.
    class SmallVector
      include ForwardPositions
      include ReversePositions
    end

    # Widok elementów Ruby.
    class ArrayRef
      include ForwardPositions
      include ReversePositions

      alias data vec

      # Porównuje zawartość widoku i tablicy lub dwóch widoków.
      def ==(other)
        return other == self if other.is_a?(OptionalArrayRef)

        other.is_a?(Array) ? values == other : equals(other)
      end
    end

    # Elementy krotki zachowują opakowanie IValue.
    class TupleElements
      include ForwardPositions

      # Zwraca widok elementów krotki.
      def as_array_ref
        ArrayRef.new(vec)
      end

      # Zastępuje zawartość kopią elementów innej krotki.
      def assign(other)
        raise TypeError unless other.is_a?(TupleElements)

        set_contents(other.vec)
        self
      end
    end

    # Opcjonalna referencja utrzymuje obiekt Ruby przy życiu.
    class OptionalRef
      # nil oznacza brak obiektu.
      def initialize(value = nil)
        @value = value
      end

      # Sprawdza obecność obiektu.
      def has_value # rubocop:disable Naming/PredicatePrefix, Naming/PredicateMethod
        !@value.nil?
      end
      alias to_bool has_value

      # Zwraca obiekt lub zgłasza brak wartości.
      def get
        Optional.value(@value)
      end
    end

    # Własna kopia opcjonalnej tablicy elementów.
    class OptionalArray
      # Kopiuje tablicę lub inicjalizuje obiekt bez wartości.
      def initialize(values = nil)
        assign(values)
      end

      # Przypisuje zawartość widoku.
      def assign(values)
        @items = OptionalArrayRef.new(values)
        self
      end

      # Zwraca nowy opcjonalny widok.
      def to_optional_array_ref
        OptionalArrayRef.new(@items)
      end

      # Zwraca ArrayRef albo nil.
      def to_optional
        @items.has_value ? ArrayRef.new(@items.value) : nil
      end
    end

    # Widok listy typowanej, ArrayRef albo zmaterializowanej tablicy.
    class IListRef
      # Bez argumentu tworzy widok bez źródła.
      def initialize(source = nil)
        raise TypeError unless [NilClass, List, ArrayRef, Array].any? { |type| source.is_a?(type) }

        @source = source
      end

      # Zwraca kopię elementów.
      def materialize
        is_materialized ? @source.dup : source.vec
      end

      # Liczba elementów.
      def size
        source.size
      end

      # Czy lista jest pusta.
      def empty # rubocop:disable Naming/PredicateMethod
        size.zero?
      end

      # Pierwszy element listy.
      def front
        raise IndexError if empty

        source[0]
      end

      # Iterator pierwszego elementu.
      def begin
        IListRefIterator.new(self, 0)
      end

      # Iterator pozycji za ostatnim elementem.
      def end
        IListRefIterator.new(self, size)
      end

      # Czy widok nie ma źródła.
      def is_none # rubocop:disable Naming/PredicatePrefix, Naming/PredicateMethod
        @source.nil?
      end

      # Czy źródłem jest List.
      def is_boxed # rubocop:disable Naming/PredicatePrefix, Naming/PredicateMethod
        @source.is_a?(List)
      end

      # Czy źródłem jest ArrayRef.
      def is_unboxed # rubocop:disable Naming/PredicatePrefix, Naming/PredicateMethod
        @source.is_a?(HeaderOnlyArrayRef)
      end

      # Czy źródłem jest Array.
      def is_materialized # rubocop:disable Naming/PredicatePrefix, Naming/PredicateMethod
        @source.is_a?(Array)
      end

      # Zwraca źródłową listę typowaną.
      def to_boxed
        raise TypeError unless is_boxed

        @source
      end

      # Zwraca źródłowy widok.
      def to_unboxed
        raise TypeError unless is_unboxed

        @source
      end

      # Zwraca źródłową tablicę.
      def to_materialized
        raise TypeError unless is_materialized

        @source
      end

      private

      def source
        Optional.value(@source)
      end
    end

    # Dwukierunkowy iterator przechowujący silną referencję do widoku.
    class IListRefIterator
      # Konstruktor bez argumentów tworzy iterator bez źródła.
      def initialize(view = nil, index = 0)
        raise TypeError unless view.nil? || view.is_a?(IListRef)
        raise IndexError unless index.is_a?(Integer) && index.between?(0, view&.size || 0)

        @view = view
        @index = index
      end

      # Odczytuje bieżącą wartość.
      def deref
        raise IndexError unless @view && @index < @view.size

        @view.materialize.fetch(@index)
      end

      # Przesuwa w przód. Dla postfix zwraca poprzednią pozycję.
      def increment(postfix: false)
        move(1, postfix)
      end

      # Przesuwa w tył. Dla postfix zwraca poprzednią pozycję.
      def decrement(postfix: false)
        move(-1, postfix)
      end

      # Porównuje źródło i pozycję.
      def ==(other)
        other.is_a?(IListRefIterator) && @view.equal?(other.view) && @index == other.index
      end

      protected

      # Widok i bieżąca pozycja.
      attr_reader :view, :index

      private

      def move(delta, postfix)
        raise IndexError unless @view && (@index + delta).between?(0, @view.size)

        result = postfix ? dup : self
        @index += delta
        result
      end
    end

    # Buduje widok tablicy, wektora lub pojedynczej wartości.
    def self.make_array_ref(value)
      value = value.data if value.is_a?(SmallVector)
      return value if value.is_a?(ArrayRef)

      ArrayRef.new(value.is_a?(Array) || value.is_a?(HeaderOnlyArrayRef) ? value : [value])
    end

    # Kopiuje wartości do SmallVector.
    def self.to_vector(items)
      SmallVector.new(items.is_a?(HeaderOnlyArrayRef) ? items.vec : items)
    end

    # Kopiuje zawartość List do tablicy.
    def self.create_vector_from_list(list)
      raise TypeError unless list.is_a?(List)

      list.vec
    end
  end
end
