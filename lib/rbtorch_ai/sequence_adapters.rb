# frozen_string_literal: true

module RbTorchAI
  # Adaptery szablonów operujących na sekwencjach i typach konkretnych.
  module C10
    # Pozycje kolekcji są liczone od zera.
    module Positions
      # Pierwsza pozycja.
      def begin
        0
      end

      # Pozycja za ostatnim elementem.
      def end
        size
      end
    end

    # Domyślną specjalizacją jest List[int].
    class List
      include Positions

      class << self
        alias typed_new new
        private :typed_new

        # Tworzy kopię listy albo wypełnia nową listę z ArrayRef lub Array.
        def new(type = IntType.get, values = nil)
          if type.is_a?(Array) || type.is_a?(HeaderOnlyArrayRef)
            values = type
            type = IntType.get
          end
          values = values.vec if values.is_a?(HeaderOnlyArrayRef)
          typed_new(type).tap { |list| values&.each { |value| list.push_back(value) } }
        end
      end
    end

    # Domyślną specjalizacją jest Dict[str, int].
    class Dict
      include Positions

      class << self
        alias typed_new new
        private :typed_new

        # Bez parametrów tworzy pusty słownik.
        def new(*args)
          args = [StringType.get, IntType.get] if args.empty?
          typed_new(*args)
        end
      end

      ##
      # :method: erase_at
      #
      # Usuwa element na wskazanej pozycji w kolejności iteracji.
    end

    # Odpowiedniki konstruktorów wskaźnikowych pracują na kopiach.
    class HeaderOnlyArrayRef
      # Widok jednego elementu.
      def self.single(value)
        new([value])
      end

      # Przedział półotwarty albo pozycja początkowa i liczba elementów.
      def self.from_buffer(buffer, start, count = nil)
        data = new(buffer)
        return data.slice(start, count) unless count.nil?

        raise TypeError unless start.is_a?(Range) && start.exclude_end?

        data.slice(start.begin, start.end - start.begin)
      end
    end

    # Konstrukcja z wartością lub listą inicjalizacyjną.
    class OptionalArrayRef
      # Tworzy widok z jednym elementem.
      def self.single(value)
        new([value])
      end

      # Tworzy widok z tablicy lub zakresu bufora.
      def self.in_place(source, *args)
        new(args.empty? ? source : ArrayRef.from_buffer(source, *args))
      end
    end

    # Półotwarty zakres liczb całkowitych.
    class IntegerRange < Range
      # Prawy koniec jest wyłączony.
      def initialize(first, last)
        raise TypeError unless first.is_a?(Integer) && last.is_a?(Integer)

        super(first, [first, last].max, true)
      end
    end

    # Zaczyna od zera, gdy podano tylko koniec.
    def self.irange(first, last = nil)
      last.nil? ? IntegerRange.new(0, first) : IntegerRange.new(first, last)
    end

    # Tworzy kopię fragmentu bufora Ruby.
    def self.array_ref_from_buffer(...)
      ArrayRef.from_buffer(...)
    end

    # Kopiuje liczby int32 do wektora int64.
    def self.to_vector_int64(items)
      make_array_ref(items).vec.each do |item|
        raise RangeError unless item.is_a?(Integer) && item.between?(-2**31, (2**31) - 1)
      end
    end

    # Wybiera elementy wektora lub widoku.
    def self.filter_values(source, &)
      make_array_ref(source).vec.select(&)
    end

    # Konstrukcja obiektu docelowego dla każdego elementu.
    def self.map_to(type, source)
      make_array_ref(source).vec.map { |value| type.new(value) }
    end

    # Łączy reprezentacje tekstowe argumentów.
    def self.str(*values)
      values.join
    end

    # Odpakowuje wartości konkretne i wariant opcjonalny.
    def self.unpack_sym_int(value)
      case value
      when SymInt then value.expect_int
      when HeaderOnlyArrayRef then unpack_sym_int(value.vec)
      when OptionalArrayRef then unpack_sym_int(value.value) if value.has_value
      when Array then value.map { |item| unpack_sym_int(item) }
      else value
      end
    end

    # Zwraca nil dla wymiaru symbolicznego.
    def self.as_int_array_ref_slow_opt(items)
      values = make_array_ref(items).vec
      return if values.any?(&:is_symbolic)

      ArrayRef.new(unpack_sym_int(values))
    end

    # Wymaga konkretnych wymiarów.
    def self.as_int_array_ref_slow(items, file = 'Ruby', line = 0)
      as_int_array_ref_slow_opt(items) || raise(ArgumentError, "symbolic size at #{file}:#{line}")
    end

    # Zwraca własną kopię wymiarów.
    def self.as_int_array_ref_slow_alloc(...)
      as_int_array_ref_slow(...).vec
    end

    # Odczyt konkretnych wartości bez udostępniania adresów.
    def self.as_int_array_ref_unchecked(items)
      ArrayRef.new(unpack_sym_int(make_array_ref(items)))
    end

    # Opakowuje liczby całkowite jako SymInt.
    def self.from_int_array_ref_slow(items)
      ArrayRef.new(map_to(SymInt, items))
    end

    class << self
      alias from_int_array_ref_unchecked from_int_array_ref_slow
    end

    # Przyjmuje tylko wartości nieujemne.
    def self.from_int_array_ref_known_non_negative(items)
      raise RangeError if make_array_ref(items).vec.any?(&:negative?)

      from_int_array_ref_slow(items)
    end

    # Iloczyn całego widoku lub zakresu pozycji.
    def self.multiply_sym_ints(items, first = 0, last = nil)
      data = make_array_ref(items)
      part = data.slice(first, (last || data.size) - first)
      SymInt.new(multiply_integers(unpack_sym_int(part)))
    end

    # Operacje szablonowe na krotkach reprezentowanych przez tablice.
    module Guts
      # Rozwija krotkę do argumentów funkcji.
      def self.apply(function, tuple)
        function.call(*tuple)
      end

      # Pobiera wskazane pozycje.
      def self.tuple_elements(tuple, indices)
        indices.map { |index| tuple.fetch(index) }
      end

      # Przekształca elementy w kolejności wejściowej.
      def self.tuple_map(tuple, &)
        tuple.map(&)
      end

      # Wyznacza fragment o ustalonej długości.
      def self.tuple_slice(tuple, start, length)
        raise IndexError if start.negative? || length.negative? || start + length > tuple.size

        tuple.slice(start, length)
      end

      # Ujemne N oznacza ostatnie N.abs elementów.
      def self.tuple_take(tuple, count)
        tuple_slice(tuple, count.negative? ? tuple.size + count : 0, count.abs)
      end

      # Wywołuje blok dla każdego typu.
      def self.map_types_to_values(types, &)
        types.map(&)
      end
    end
  end
end
