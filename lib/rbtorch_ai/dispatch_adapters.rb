# frozen_string_literal: true

module RbTorchAI
  module C10
    # Iterator przechowuje migawkę kluczy w kolejności LibTorch.
    class DispatchIterator < IListRefIterator
      # Źródłem jest niezmienny zestaw, pozycję liczymy od zera.
      def initialize(keys, index = 0)
        @keys = keys
        super(IListRef.new(keys.runtime_keys), index)
      end

      # Porównuje pozycje w tym samym zbiorze.
      def ==(other)
        other.is_a?(DispatchIterator) && @keys.equal?(other.keys) && index == other.index
      end

      protected

      # Zbiór, do którego należy pozycja.
      attr_reader :keys
    end

    # Pozycje w zbiorze kluczy.
    class DispatchKeySet
      # Pierwszy klucz.
      def begin
        DispatchIterator.new(self)
      end

      # Pozycja za ostatnim kluczem.
      def end
        DispatchIterator.new(self, runtime_keys.size)
      end
    end

    # Nazwa operatora i opcjonalnego przeciążenia.
    class OperatorNameView
      # Nazwa operatora i nazwa przeciążenia.
      attr_reader :name, :overload_name

      # Kopiuje obie części nazwy.
      def initialize(name, overload_name = '')
        @name = String(name).dup.freeze
        @overload_name = String(overload_name).dup.freeze
      end

      # Dzieli nazwę na pierwszej kropce.
      def self.parse(value)
        name, _, overload = value.partition('.')
        new(name, overload)
      end
    end

    # Symbole zapisujemy z przestrzenią nazw.
    class AliasInfo
      # Składa zestawy do analizy aliasów przed i po wywołaniu.
      def self.from_sets(write, before, after)
        new.tap do |info|
          info.set_is_write(write)
          before.each { |name| info.add_before_set(Symbol.from_qual_string(name)) }
          after.each { |name| info.add_after_set(Symbol.from_qual_string(name)) }
        end
      end
    end

    # Obsługa wywołań przez schemat sprawdzany przez LibTorch.
    class OperatorHandle
      # Argumenty i wyniki pozostają obiektami IValue.
      def typed
        schema
        TypedOperatorHandle.new(self)
      end
    end

    # Wariant dla IValue. Typy argumentów weryfikuje schemat w chwili wywołania.
    class TypedOperatorHandle
      # Kopiuje uchwyt lub przenosi go, zamykając źródło.
      def initialize(source, move: false)
        source = source.handle if source.is_a?(TypedOperatorHandle)
        @handle = OperatorHandle.new(source, move)
      end

      # Przypisuje kopię lub przenosi uchwyt.
      def assign(source, move: false)
        @handle.assign(source.handle, move)
        self
      end

      # Jeden wynik jest zwracany bez tablicy.
      def call(*args)
        result(@handle.call_boxed(args))
      end

      # Jawny klucz CPU dla gęstych tensorów bez gradientów.
      def redispatch(keys, *args)
        result(@handle.redispatch_boxed(keys, args))
      end

      protected

      # Uchwyt operatora w rejestrze LibTorch.
      attr_reader :handle

      private

      def result(values)
        values.size == 1 ? values.first : values
      end
    end

    # Wywołania ze stosem modyfikują tablicę IValue po udanym wykonaniu.
    class Dispatcher
      # Wspólny dyspozytor procesu.
      def self.real_singleton
        singleton
      end

      # Wywołanie według schematu.
      def call(handle, ...)
        handle.call(...)
      end

      # Wywołanie z podanym zbiorem kluczy.
      def redispatch(handle, ...)
        handle.redispatch(...)
      end

      # Wywołanie ze stosem.
      def call_boxed(handle, stack)
        handle.call_boxed(stack)
      end

      # Wywołanie dla klucza CPU.
      def call_boxed_for_dispatch_key(handle, key, stack)
        handle.call_boxed_for_dispatch_key(key, stack)
      end

      # Ponowny wybór jądra dla zestawu CPU.
      def redispatch_boxed(handle, keys, stack)
        handle.redispatch_boxed(keys, stack)
      end
    end

    # Jawne zwolnienie rejestracji. Wywołaj close w ensure.
    class RegistrationHandleRAII
      # Przejmuje funkcję zwalniającą lub istniejący uchwyt.
      def initialize(source = nil, &block)
        @release = source.is_a?(RegistrationHandleRAII) ? source.take : source || block
        raise TypeError unless @release.respond_to?(:call)
      end

      # Zwalnia poprzednią rejestrację i przenosi nową.
      def assign(source)
        return self if equal?(source)

        close
        @release = source.take
        self
      end

      # Uruchamia funkcję najwyżej raz.
      def close
        take&.call
      end

      protected

      # Oddaje odpowiedzialność za zwolnienie.
      def take
        release = @release
        @release = nil
        release
      end
    end

    # Rejestracja konstruktora w C10::Registry.
    class Registerer
      # Tworzy funkcję wywołującą konstruktor.
      def self.default_creator(type)
        type.method(:new)
      end

      # Priorytet jest opcjonalny.
      def initialize(key, *args)
        priority = args.size == 4 ? args.shift : 2
        registry, creator, help = args
        registry.register(key, creator, help, priority)
      end
    end

    # Dwie kopie z blokadami czytelnika i pisarza.
    RWSafeLeftRightWrapper = LeftRight

    # Komunikat błędu Future.
    class FutureError < StandardError
      # Treść błędu, domyślnie pusta.
      def initialize(message = '')
        super
      end

      alias what message
    end
  end
end
