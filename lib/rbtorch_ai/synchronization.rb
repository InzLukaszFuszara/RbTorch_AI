# frozen_string_literal: true

module RbTorchAI
  # Adaptery szablonów z argumentami funkcyjnymi Ruby.
  module C10
    # Przywraca natywny stan diagnostyczny wątku przy wyjściu z bloku.
    class DebugInfoGuard
      # Przyjmuje stan albo parę rodzaju i informacji. Obsługuje :test_info i :test_info_2.
      def initialize(*args)
        raise ArgumentError unless block_given? && (1..2).cover?(args.size)

        @thread = Thread.current
        @previous = ThreadLocalDebugInfo.current
        install(args)
        begin
          yield self
        ensure
          close
        end
      end

      # Zamyka bieżący zakres.
      def close
        return unless @thread

        raise ThreadError unless Thread.current.equal?(@thread)

        ThreadLocalDebugInfo._force_current_debug_info(@previous)
        @thread = @previous = nil
      end

      private

      def install(args)
        if args.size == 1
          ThreadLocalDebugInfo._force_current_debug_info(args.first)
        else
          ThreadLocalDebugInfo._push(*args)
        end
      end
    end

    # Referencja do obiektu wywoływalnego.
    class FunctionRef
      # Przyjmuje callable, blok lub nil.
      def initialize(function = nil, &block)
        @function = function || block
        raise TypeError if @function && !@function.respond_to?(:call)
      end

      # Czy można wykonać wywołanie.
      def to_bool # rubocop:disable Naming/PredicateMethod
        !@function.nil?
      end

      # Wywołuje przekazaną funkcję.
      def call(...)
        raise 'Empty function' unless to_bool

        @function.call(...)
      end
    end

    # Jednorazowe wykonanie po pomyślnym powrocie funkcji.
    class OnceFlag
      # Tworzy niewykonaną flagę.
      def initialize
        @lock = Mutex.new
        @done = false
      end

      # Sprawdza zakończenie funkcji.
      def test_once
        @done
      end

      # Zwalnia flagę.
      def close
        @lock = nil
      end

      private

      def execute
        @lock.synchronize do
          return if @done

          yield
          @done = true
        end
        nil
      end
    end

    # Wywołuje blok lub obiekt callable z argumentami.
    def self.call_once(flag, function = nil, *args, &block)
      raise TypeError unless flag.is_a?(OnceFlag)

      flag.send(:execute) { (function || block).call(*args) }
    end

    # Dostęp przez funkcję zwracającą wartość właściwą dla danego wątku.
    class ThreadLocal
      # Przyjmuje akcesor lub przenosi go z innego obiektu.
      def initialize(accessor = nil, &block)
        assign(accessor || block)
      end

      # Przenosi akcesor.
      def assign(source)
        return self if equal?(source)

        @accessor = source.is_a?(ThreadLocal) ? source.send(:release) : source
        raise TypeError unless @accessor.respond_to?(:call)

        self
      end

      # Odczytuje wartość w bieżącym wątku.
      def get
        raise 'Closed accessor' unless @accessor

        @accessor.call
      end
      alias deref get

      # Zwalnia akcesor.
      def close
        @accessor = nil
      end

      private

      def release
        @accessor.tap { close }
      end
    end

    # Chroni wartość w czasie wykonywania bloku.
    class Synchronized
      # Opcja move zachowuje przekazany obiekt. Domyślnie kopiowana jest wartość.
      def initialize(value = nil, move: false)
        @mutex = Mutex.new
        @value = move ? value : value.dup
      end

      # Wykonuje blok pod blokadą.
      def with_lock
        @mutex.synchronize { yield @value }
      end

      # Zwalnia wartość i blokadę.
      def close
        @mutex.synchronize { @value = nil }
        @mutex = nil
      end
    end

    # Dwie kopie wartości. Blok zapisu musi dawać ten sam wynik dla każdej kopii.
    class LeftRight
      # Blok konstruktora tworzy niezależne kopie.
      def initialize(*args, &factory)
        @factory = factory || :dup.to_proc
        @front = @factory.call(*args)
        @back = @factory.call(*args)
        @readers = Mutex.new
        @writer = Mutex.new
      end

      # Czyta opublikowaną kopię.
      def read
        @readers.synchronize { yield @front }
      end

      # Zmienia kopię w tle, publikuje ją i aktualizuje drugą kopię.
      def write(&block)
        @writer.synchronize do
          apply(block)
          @readers.synchronize { @front, @back = @back, @front }
          apply(block)
        end
      end

      # Zwalnia obie kopie.
      def close
        @writer.synchronize { @readers.synchronize { @front = @back = @factory = nil } }
      end

      private

      def apply(block)
        block.call(@back)
      rescue StandardError
        @back = @front.dup
        raise
      end
    end

    # Fabryka może wykonać się w kilku wątkach. Zachowany zostaje pierwszy wynik.
    class OptimisticLazy
      # Tworzy pusty obiekt lub kopiuje albo przenosi zapamiętaną wartość.
      def initialize(other = nil, move: false)
        @lock = Mutex.new
        assign(other, move: move) if other
      end

      # Kopiuje lub przenosi wynik.
      def assign(other, move: false)
        return self if equal?(other)

        @entry = other.entry
        @entry = [@entry.first.dup] if @entry && !move
        other.reset if move
        self
      end

      # Oblicza brakującą wartość.
      def ensure
        return @entry.first if @entry

        result = yield
        @lock.synchronize { (@entry ||= [result]).first }
      end

      # Zwalnia wynik. Wywoływać poza równoległym odczytem.
      def reset
        @entry = nil
      end
      alias close reset

      protected

      # Jednoelementowa tablica odróżnia zapamiętane nil od braku wyniku.
      attr_reader :entry
    end

    # Funkcja odroczona do chwili odczytu.
    class LazyValue
      # Blok dostarcza wartość.
      def initialize(&factory)
        @factory = factory
      end

      # Odczytuje wartość.
      def get
        @factory.call
      end

      # Usuwa funkcję.
      def close
        @factory = nil
      end
    end

    # Wartość obliczana przy pierwszym odczycie.
    class OptimisticLazyValue < LazyValue
      # Tworzy pustą pamięć wyniku.
      def initialize(&factory)
        @lazy = OptimisticLazy.new
        super { @lazy.ensure(&factory) }
      end

      # Zwalnia również obliczoną wartość.
      def close
        @lazy.reset
        super
      end
    end

    # Wynik obliczony przed konstrukcją.
    class PrecomputedLazyValue < LazyValue
      # Zwraca zawsze ten sam obiekt.
      def initialize(value)
        super() { value }
      end
    end

    # Rejestr fabryk z priorytetami c10.
    class Registry
      # Opcjonalnie ostrzega o pomijaniu wpisów o niższym priorytecie.
      def initialize(warn_on_skip = true) # rubocop:disable Style/OptionalBooleanParameter
        @warn_on_skip = warn_on_skip
        @entries = {}
        @messages = {}
        @lock = Mutex.new
        @terminate = true
      end

      # W Ruby konflikt jest wyjątkiem. Tryb terminate używa SystemExit.
      def set_terminate(value) # rubocop:disable Naming/AccessorMethodName
        @terminate = value
      end

      # Priorytety fallback, default i preferred mają wartości 1, 2 i 3.
      def register(key, creator, help = nil, priority = 2)
        raise TypeError unless creator.respond_to?(:call)

        if help.is_a?(Integer)
          priority = help
          help = nil
        end
        @lock.synchronize do
          insert(key, creator, priority)
          @messages[key] = help unless help.nil?
        end
        nil
      end

      # Tworzy obiekt albo zwraca nil.
      def create(key, *args)
        @entries[key]&.last&.call(*args)
      end

      # Sprawdza obecność klucza.
      def has(key) # rubocop:disable Naming/PredicateMethod
        @entries.key?(key)
      end

      # Zwraca klucze.
      def keys
        @entries.keys
      end

      # Odczytuje opis klucza albo wszystkie opisy.
      def help_message(*args)
        raise ArgumentError if args.size > 1

        args.empty? ? @messages.dup : @messages[args.first]
      end

      # Zwalnia fabryki.
      def close
        @entries.clear
        @messages.clear
      end

      private

      def insert(key, creator, priority)
        previous = @entries[key]&.first
        raise(@terminate ? SystemExit.new(1) : RuntimeError.new('Duplicate registration')) if previous == priority

        if previous && previous > priority
          Kernel.warn("Skipped registration for #{key}") if @warn_on_skip
        else
          @entries[key] = [priority, creator]
        end
      end
    end
  end
end
