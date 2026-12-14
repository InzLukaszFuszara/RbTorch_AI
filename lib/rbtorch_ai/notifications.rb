# frozen_string_literal: true

module RbTorchAI
  # Obsługa wartości i wywołań c10.
  module C10
    # Przechwytuje jawne wywołania z Ruby w bieżącym wątku.
    # Wywołania z wątków roboczych LibTorch zachowują natywną obsługę.
    module Notifications
      # Przekazuje ostrzeżenie ustawionemu odbiorcy lub LibTorch.
      def warn(warning)
        handler = WarningUtils.get_warning_handler
        handler ? handler.process(warning) : super
      end

      %i[api_usage api_usage_metadata py_torch_ddp_usage].each do |event|
        key = :"rbtorch_ai_#{event}"
        define_method("set_#{event}_logger") do |&block|
          Thread.current.thread_variable_set(key, block)
          nil
        end
        define_method("log_#{event}") do |*args|
          logger = Thread.current.thread_variable_get(key)
          next super(*args) unless logger

          logger.call(*args)
          nil
        end
      end
    end

    singleton_class.prepend(Notifications)

    # Obsługa ostrzeżeń przekazanych do C10.warn.
    class WarningHandler
      # Przyjmuje blok dla ostrzeżeń.
      def initialize(&handler)
        raise ArgumentError unless handler

        @handler = handler
      end

      # Przekazuje obiekt Warning do bloku.
      def process(warning)
        raise IOError unless @handler
        raise TypeError unless warning.is_a?(Warning)

        @handler.call(warning)
        nil
      end

      # Odłącza blok.
      def close
        @handler = nil
      end
    end

    # Stan obsługi ostrzeżeń w bieżącym wątku.
    module WarningUtils
      # Odczytuje odbiorcę ostrzeżeń wątku.
      def self.get_warning_handler # rubocop:disable Naming/AccessorMethodName
        Thread.current.thread_variable_get(:rbtorch_ai_warning)
      end

      # Ustawia odbiorcę lub nil dla domyślnej obsługi.
      def self.set_warning_handler(handler) # rubocop:disable Naming/AccessorMethodName
        raise TypeError unless handler.nil? || handler.is_a?(WarningHandler)

        Thread.current.thread_variable_set(:rbtorch_ai_warning, handler)
        nil
      end

      # Przywraca poprzednią obsługę po jawnym close.
      class WarningHandlerGuard
        # Zapamiętuje poprzedniego odbiorcę.
        def initialize(handler)
          @thread = Thread.current
          @previous = WarningUtils.get_warning_handler
          WarningUtils.set_warning_handler(handler)
        end

        # Przywraca odbiorcę w tym samym wątku.
        def close
          return unless @thread
          raise ThreadError unless Thread.current == @thread

          WarningUtils.set_warning_handler(@previous)
          @previous = @thread = nil
        end
      end
    end

    # Odbiorca zdarzeń z wektorem IValue.
    class EventSampledHandler
      # Rejestruje blok odbierający nazwę i argumenty zdarzenia.
      def initialize(&callback)
        raise ArgumentError unless callback

        @callback = callback
      end

      # Przekazuje do bloku nazwę i tablicę IValue.
      def log(event, values)
        raise IOError unless @callback
        raise TypeError unless values.all?(IValue)

        @callback.call(event, values)
        nil
      end

      # Usuwa referencję do bloku.
      def close
        @callback = nil
      end
    end

    # Rejestr dla zdarzeń zgłaszanych z Ruby.
    def self.init_event_sampled_handlers(entries)
      handlers = entries.to_h
      raise TypeError unless handlers.values.all?(EventSampledHandler)

      @handlers = handlers.freeze
      nil
    end

    # Zwraca odbiorcę danego zdarzenia lub nil.
    def self.get_event_sampled_handler(name)
      @handlers&.fetch(name, nil)
    end
  end
end
