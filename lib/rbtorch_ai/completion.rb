# frozen_string_literal: true

module RbTorchAI
  # Obsługa wartości i wywołań c10.
  module C10
    # Kontynuacje dla zakończeń zgłaszanych na tym samym obiekcie Ruby.
    module Completion
      %i[mark_completed set_error set_error_if_needed].each do |method|
        define_method(method) do |*args|
          super(*args).tap do
            callbacks = @callbacks
            @callbacks = []
            callbacks&.each { |callback| callback.call(self) }
          end
        end
      end

      # Wywołuje blok po zakończeniu lub od razu dla gotowego wyniku. Flaga nie zmienia harmonogramu Ruby.
      def add_callback(uses_future: true, &callback)
        raise ArgumentError unless callback && [true, false].include?(uses_future)

        completed ? callback.call(self) : (@callbacks ||= []) << callback
        nil
      end

      # Blok otrzymuje Future i zwraca IValue podanego typu.
      def then(type, &)
        chain(type, false, &)
      end

      # Łączy wynik z Future zwróconym przez blok.
      def then_async(type, &)
        chain(type, true, &)
      end

      private

      def chain(type, async)
        result = create_instance(type)
        add_callback do |source|
          value = yield source
          async ? value.add_callback { |child| transfer(child, result) } : result.mark_completed(value)
        rescue StandardError => e
          result.set_error_if_needed(e.message)
        end
        result
      end

      def transfer(child, result)
        child.has_error ? result.set_error(child.try_retrieve_error_message) : result.mark_completed(child.value)
      end
    end

    Future.prepend(Completion)

    # Obliczenie na żądanie w wątku wywołującym wait.
    module LazyCompletion
      # Zapamiętuje blok obliczający IValue przy pierwszym wait.
      def set_fn(&block)
        raise ArgumentError unless block
        raise RuntimeError if completed

        @function = block
        nil
      end

      # Zwraca zapamiętany wynik obliczenia.
      def wait
        mark_completed(@function.call) if @function && !completed
        @function = nil
        super
      end
    end

    Await.prepend(LazyCompletion)

    # Przechowuje uchwyt Pythona i sprawdza jego interpreter przed odczytem.
    class SafePyHandle
      # Identyfikator interpretera Python.
      attr_reader :pyinterpreter

      # Przechowuje uchwyt z kontrolą tożsamości interpretera.
      def initialize(value = nil, interpreter = value&.interpreter_id)
        raise ArgumentError unless value&.interpreter_id == interpreter

        @value = value
        @pyinterpreter = interpreter
      end

      # Odczytuje obiekt wyłącznie w podanym interpreterze.
      def ptr(interpreter)
        raise ArgumentError if @value && interpreter != pyinterpreter

        @value
      end

      # Usuwa referencję i identyfikator interpretera.
      def reset
        @value = @pyinterpreter = nil
      end

      # Sprawdza obecność uchwytu.
      def to_bool # rubocop:disable Naming/PredicateMethod
        !@value.nil?
      end
    end

    # Referencja utrzymywana przez obiekt Ruby do wywołania release lub close.
    class SafePyObject < SafePyHandle
      alias close reset

      # Kopiuje uchwyt lub przenosi go przy move.
      def initialize(value, interpreter = nil, move: false)
        if value.is_a?(SafePyObject)
          interpreter ||= value.pyinterpreter
          object = value.ptr(interpreter)
          value.release if move
        else
          object = value
        end
        super(object, interpreter || object.interpreter_id)
      end

      # Przejmuje kopię referencji.
      def assign(other)
        initialize(other)
        self
      end

      # Zwraca obiekt i opróżnia uchwyt.
      def release
        ptr(pyinterpreter).tap { close }
      end
    end

    # Specjalizacja dla PyObject.
    class SafePyObjectT < SafePyObject
    end

    # Pamięć podręczna jednego interpretera.
    class PyHandleCache
      # Zapamiętuje wynik pierwszego wywołania bloku.
      def ptr_or(interpreter)
        @handle ||= SafePyHandle.new(yield, interpreter)
        @handle.ptr(interpreter)
      end
    end
  end
end
