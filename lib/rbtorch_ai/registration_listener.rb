# frozen_string_literal: true

module RbTorchAI
  module Stable
    class Generator # rubocop:disable Lint/EmptyClass
      ##
      # :method: set_pyobj
      #
      # Przypisuje obiekt Pythona tego samego generatora w profilu --enable-python.
    end
  end

  # Nasłuch rejestracji operatorów LibTorch.
  module C10
    # Specjalizacja NamedType dla ClassType.
    class NamedType
      # Opcjonalna nazwa kwalifikowana klasy.
      def self.new(kind, name = nil)
        raise ArgumentError unless kind == :class

        ClassType.create(name)
      end
    end

    # Odbiorca zmian rejestru wywoływany w wątku Ruby przez poll.
    class OpRegistrationListener
      # Blok otrzymuje rodzaj zdarzenia i uchwyt operatora.
      def initialize(&callback)
        raise ArgumentError unless callback

        @callback = callback
      end

      # Zgłasza dodanie operatora.
      def on_operator_registered(handle)
        notify(:registered, handle)
      end

      # Po wyrejestrowaniu pozostaje dostępna nazwa operatora.
      def on_operator_deregistered(handle)
        notify(:deregistered, handle)
      end

      # Odłącza odbiorcę od bloku.
      def close
        @callback = nil
      end

      private

      def notify(event, handle)
        raise IOError unless @callback

        @callback.call(event, handle)
        nil
      end
    end

    # Natywna subskrypcja z kolejką zdarzeń.
    class RegistrationSubscription
      alias unsubscribe close
      private :unsubscribe

      # Przekazuje bieżącą partię zdarzeń do odbiorcy pod GVL.
      def poll
        drain.each do |registered, handle|
          registered ? @listener.on_operator_registered(handle) : @listener.on_operator_deregistered(handle)
        end
        nil
      end

      # Wyrejestrowuje nasłuch i zwalnia referencję do odbiorcy.
      def close
        @listener = nil
        unsubscribe
      end

      private

      # Przypisuje odbiorcę przy tworzeniu subskrypcji.
      attr_writer :listener
    end

    # Dyspozytor pozostaje własnością LibTorch.
    class Dispatcher
      # Subskrypcja zawiera również operatorów obecnych podczas rejestracji.
      def add_registration_listener(listener)
        raise TypeError unless listener.is_a?(OpRegistrationListener)

        subscribe_native.tap { |subscription| subscription.send(:listener=, listener) }
      end

      private :subscribe_native

      # Po close pobierz aktualny uchwyt przez Dispatcher.singleton.
      module LiveHandle
        (Dispatcher.public_instance_methods(false) - [:close]).each do |method|
          define_method(method) do |*args, **kwargs, &block|
            raise IOError, 'closed Dispatcher' unless equal?(Dispatcher.singleton)

            super(*args, **kwargs, &block)
          end
        end
      end

      prepend LiveHandle
    end
  end
end
