# frozen_string_literal: true

module RbTorchAI
  # Wywołanie funkcji skonfigurowanej z bloku Ruby.
  class CppFunction
    # Wywołuje blok z argumentami operatora.
    def call(*args)
      _, function = configuration
      raise ArgumentError unless function

      function.call(*args)
    end

    # Stos zawiera rozpakowane argumenty operatora z jednym wynikiem.
    def call_boxed(stack)
      stack.replace([call(*stack)])
      nil
    end
  end

  # Obsługa wartości i wywołań c10.
  module C10
    # Funkcja o ustalonym odbiorcy i nazwie.
    class CompileTimeFunctionPointer
      # Metoda powiązana z odbiorcą.
      attr_reader :func_ptr

      # Zachowuje metodę o ustalonym odbiorcy.
      def initialize(method)
        raise TypeError unless method.is_a?(Method)

        @func_ptr = method
      end
    end

    # Przekazuje jawne argumenty do jądra Ruby.
    def self.call_unboxed_kernel_function(function, *args)
      function.call(*args)
    end

    # Jedyny publiczny typ docelowy jest równy typowi źródła.
    def self.static_intrusive_pointer_cast(pointer, target)
      raise TypeError unless target == IntrusivePtr && pointer.is_a?(target)

      pointer.raw_incref
    end

    # Zwraca dodatkową referencję zgodnego typu lub nil.
    def self.dynamic_intrusive_pointer_cast(pointer, target)
      raise TypeError unless pointer.is_a?(IntrusivePtr)

      pointer.raw_incref if pointer.is_a?(target)
    end

    # Kapsuła przechowująca natywny tensor.
    class Capsule
      # Tworzy IValue z kapsułą tensora.
      def self.new(tensor)
        IValue.make_capsule(tensor)
      end
    end

    # Raportowanie pamięci do aktywnego profilera LibTorch.
    class MemoryReportingInfoBase
      # Sprawdza aktywność profilera pamięci.
      def memory_profiling_enabled
        C10.memory_profiling_enabled
      end

      # Zgłasza zmianę liczby bajtów bez adresu alokacji.
      def report_memory_usage(...)
        C10.report_memory_usage_to_profiler(...)
      end

      # Zgłasza nieudaną alokację na urządzeniu.
      def report_out_of_memory(...)
        C10.report_out_of_memory_to_profiler(...)
      end
    end

    # Oczekiwanie na rejestrację z oddaniem sterowania innym wątkom Ruby.
    class Dispatcher
      # Czeka na definicję o zgodnym schemacie.
      def wait_for_def(schema)
        sleep(0.001) until find_schema(schema.operator_name)&.schema&.to_s == schema.to_s
      end

      # Czeka na rejestrację jądra dla jawnego klucza.
      def wait_for_impl(name, key)
        raise ArgumentError if key.nil?

        sleep(0.001) until find_op(name)&.has_kernel_for_dispatch_key(key)
      end
    end

    # Walidacja z komunikatem błędu c10.
    module EnforceDetail
      # Buduje komunikat o różnicy wartości.
      def self.enforce_fail_msg_impl(left, right, *args)
        result = "#{left} vs #{right}"
        args.empty? ? result : "#{result}. #{args.join}"
      end

      # Zgłasza błąd LibTorch, gdy predykat jest fałszywy.
      def self.enforce_that_impl(predicate, left, right, file, line, expression, &message) # rubocop:disable Metrics/ParameterLists
        return if predicate.call(left, right)

        failure = message ? message.call(left, right) : enforce_fail_msg_impl(left, right)
        C10.throw_enforce_not_met(file, line, expression, failure)
      end
    end

    # Konwersja do tego samego typu.
    module Detail
      # Zwraca argument tego samego typu.
      def self.convert(value)
        value
      end
    end

    # Obliczenie skrótu przez statyczną metodę typu argumentu.
    module HashDetail
      # Korzysta z funkcji hash dostarczonej przez klasę wartości.
      def self.dispatch_hash(value)
        value.class.hash(value)
      end
    end

    # Zwolnienie zasobów przez blok przekazany przez aplikację.
    class FreeMemoryCallback
      # Zapamiętuje blok zwalniający pamięć.
      def initialize(&callback)
        raise ArgumentError unless callback

        @callback = callback
      end

      # Zwraca logiczny wynik zwalniania pamięci.
      def execute # rubocop:disable Naming/PredicateMethod
        raise IOError unless @callback

        !!@callback.call
      end

      # Odłącza blok.
      def close
        @callback = nil
      end
    end
  end
end
