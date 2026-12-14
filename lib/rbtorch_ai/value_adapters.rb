# frozen_string_literal: true

module RbTorchAI
  # Konwersje konkretnych skalarów.
  class Scalar
    # Przypisuje wartość. Opcja move zamyka źródło.
    def assign(source, move: false)
      return self if equal?(source)

      @scalar_storage = nil
      @value = source.scalar_value
      source.close if move
      self
    end

    # Odczyt przez jedną ze specjalizacji c10::Scalar::to.
    def to(type)
      raise ArgumentError unless %i[bool byte char short int long float double complex_double].include?(type)

      public_send("to_#{type}")
    end

    # Zwalnia odniesienie do wartości.
    def close
      @scalar_storage = nil
      @value = nil
    end
    alias destroy close

    protected

    # Odczyt aktywnego skalara.
    def scalar_value
      raise IOError, 'closed Scalar' if @value.nil?

      @value
    end

    private

    def concrete(value)
      case value
      when C10::SymInt then value.expect_int
      when C10::SymFloat then value.expect_float
      when C10::SymBool then value.expect_bool
      when C10::ComplexHalf then Kernel.Complex(value.real, value.imag)
      else value
      end
    end
  end

  # Konwersje i adaptery dla wartości c10.
  module C10
    # Specjalizacja GeneratorImpl dla CPU.
    GeneratorImpl = RbTorchAI::Generator
    # Generator CPU ze zgodnym zestawem kluczy.
    def GeneratorImpl.for_device(device, keys)
      raise ArgumentError unless device.to_s == 'cpu'

      generator = new
      raise ArgumentError unless generator.key_set.raw_repr == keys.raw_repr

      generator
    end

    # Zamienia zawartość uchwytów tego samego rodzaju.
    def self.swap(first, second)
      raise TypeError unless first.is_a?(IntrusivePtr) || first.is_a?(WeakIntrusivePtr)

      first.swap(second)
    end

    # Konwersje wartości o określonym typie docelowym.
    def self.generic_to(value, target, element = nil)
      case target
      when :optional then value.to_optional(element)
      when :optional_array then OptionalArray.new(value.to_optional(:list))
      when :unordered_map then value.to_generic_dict
      when :vector then value.to_list
      when :array then fixed_array(value, element)
      when :capsule then value.to_capsule
      else value.to(target)
      end
    end

    # Sprawdza długość przed konwersją do odpowiednika std::array.
    def self.fixed_array(value, length)
      items = value.to_list
      raise ArgumentError unless items.size == length

      items
    end
    private_class_method :fixed_array

    # Tworzy wektor przez kopię listy.
    def self.create_vector_like_from_list(list)
      create_vector_from_list(list)
    end

    # Łączy funkcje według klasy pierwszego argumentu.
    def self.overloaded(functions)
      lambda do |value, *args|
        key = functions.keys.find { |type| value.is_a?(type) }
        raise TypeError unless key

        functions.fetch(key).call(value, *args)
      end
    end

    # Warunek niepustej referencji. Zwraca wejściowy obiekt.
    def self.check_not_null(file, line, name, value)
      raise ArgumentError, "#{file}:#{line}: #{name} is null" if value.nil?

      value
    end

    class << self
      alias check_not_null_common check_not_null
    end

    # Opis wyjątku Ruby.
    def self.get_exception_string(error)
      raise TypeError unless error.is_a?(Exception)

      "#{error.class}: #{error.message}"
    end

    # Zapis lokalizacji źródłowej.
    def self.location_string(function, file, line)
      "#{function} at #{file}:#{line}"
    end

    # Głębokość śledzenia jest lokalna dla wątku.
    class DispatchTraceNestingGuard
      # Rozpoczyna zakres śledzenia.
      def initialize
        @owner = Thread.current
        C10.dispatch_trace_nesting_incr
      end

      # Zamyka zakres w wątku, w którym powstał.
      def close
        return unless @owner

        raise ThreadError unless Thread.current.equal?(@owner)

        C10.dispatch_trace_nesting_decr
        @owner = nil
      end
    end

    # Argumenty deskryptora dynamicznego.
    class DynamicArguments
      # Nazwy pól i typy.
      attr_reader :labels, :types

      # Bez etykiet argumentem jest tablica typów.
      def initialize(labels = [], types = nil)
        @types = (types || labels).dup.freeze
        @labels = labels.dup.freeze if types
        raise ArgumentError if @labels && @labels.size != @types.size
        raise TypeError unless @types.all?(Type)
      end
    end

    # Krotki, listy i typy proste przez publiczne fabryki LibTorch.
    class DynamicType
      # Konstrukcja z opcjonalną nazwą krotki.
      def self.new(tag, name = nil, args = nil)
        if name.is_a?(DynamicArguments)
          args = name
          name = nil
        end
        raise TypeError unless args.is_a?(DynamicArguments)

        build(tag, name, args)
      end

      # Buduje opis typu na podstawie etykiety i argumentów.
      def self.build(tag, name, args)
        return name ? named_tuple(name, args) : TypeFactoryBase.create(args.types, true) if tag == :tuple
        return TypeFactoryBase.create(args.types.fetch(0), true) if tag == :list && args.types.size == 1

        raise ArgumentError unless args.types.empty? && name.nil?

        create(C10.get_type_ptr(tag))
      end

      # Tworzy nazwaną krotkę z etykietami pól.
      def self.named_tuple(name, args)
        raise ArgumentError unless args.labels

        TypeFactoryBase.create_named_tuple(name, args.labels, args.types, true)
      end
      private_class_method :named_tuple
    end

    # Deskryptor wartości IValue.
    class TagType
      # Zwraca typ statyczny lub odpowiadający mu typ dynamiczny.
      def self.get(value, dynamic: false)
        dynamic ? DynamicType.create(value.type) : value.type
      end
    end

    # Specjalizacje konwersji z Ruby.
    class IValue
      # Buduje IValue z obsługiwanej wartości.
      def self.from(value)
        new(value)
      end
    end

    # Odpowiednik ComplexHolder dla części rzeczywistej i urojonej double.
    class ComplexHolder
      # Przechowywana liczba.
      attr_reader :val

      # Kopiuje obie składowe.
      def initialize(value = 0)
        @val = Complex.new(value.real, value.imag)
      end
    end

    # Wynik pakowania strumienia.
    class StreamData3Holder
      # Trójka identyfikatora strumienia, indeksu i rodzaju urządzenia.
      attr_reader :val

      # Przechowuje kopię trójki.
      def initialize(data)
        raise ArgumentError unless data.size == 3

        @val = data.dup.freeze
      end
    end
  end
end
