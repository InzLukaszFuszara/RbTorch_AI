# frozen_string_literal: true

module RbTorchAI
  # Moduły frontendu C++ przechowują parametry w LibTorch.
  module Nn
    # Wspólny interfejs modułów.
    class Module
      ##
      # :singleton-method: new
      #
      #   new(name)
      #
      # Podklasa Ruby definiuje forward, a w initialize najpierw wywołuje super(name). Bez nazwy moduł
      # nosi nazwę klasy. Podklasa gotowej warstwy przekazuje do super argumenty tej warstwy.
      # Sequential przyjmuje podklasę Module, której forward zamienia jeden tensor na jeden tensor.

      ##
      # :method: parameters
      #
      #   parameters(recurse = true)

      ##
      # :method: named_parameters
      #
      #   named_parameters(recurse = true)

      ##
      # :method: buffers
      #
      #   buffers(recurse = true)

      ##
      # :method: named_buffers
      #
      #   named_buffers(recurse = true)

      ##
      # :method: modules
      #
      #   modules(include_self = true)

      ##
      # :method: named_modules
      #
      #   named_modules

      ##
      # :method: train
      #
      #   train(on = true)

      ##
      # :method: zero_grad
      #
      #   zero_grad(set_to_none = true)

      ##
      # :method: name
      #
      #   name

      ##
      # :method: children
      #
      #   children

      ##
      # :method: named_children
      #
      #   named_children

      ##
      # :method: eval
      #
      #   eval

      ##
      # :method: is_training
      #
      #   is_training

      ##
      # :method: is_serializable
      #
      #   is_serializable

      ##
      # :method: close
      #
      #   close

      ##
      # :method: pretty_print
      #
      #   pretty_print

      ##
      # :method: save
      #
      #   save(path)

      ##
      # :method: load
      #
      #   load(path)

      ##
      # :method: assign
      #
      #   assign(other)

      ##
      # :method: unregister_module
      #
      #   unregister_module(name)

      ##
      # :method: register_module
      #
      #   register_module(name, module)

      ##
      # :method: replace_module
      #
      #   replace_module(name, module)

      ##
      # :method: register_buffer
      #
      #   register_buffer(name, tensor)

      ##
      # :method: register_parameter
      #
      #   register_parameter(name, tensor, requires_grad = true)

      ##
      # :method: to
      #
      #   to(*args)

      ##
      # :method: clone
      #
      #   clone(*args)
      #
      # Podklasy Ruby zgłaszają RuntimeError: utwórz nowy obiekt i przenieś stan przez save i load.

      # Odwiedza moduł i jego potomków w kolejności rejestracji.
      def apply(&block)
        return enum_for(:apply) unless block

        modules.each(&block)
        nil
      end

      # Zwraca moduł właściwego typu albo nil.
      def as(type)
        self if is_a?(type)
      end
    end

    # Moduł wywołujący funkcję Ruby na pojedynczym tensorze.
    class FunctionalImpl
      ##
      # :singleton-method: new
      #
      #   new(&block)

      ##
      # :method: forward
      #
      #   forward(input)

      alias call forward
    end

    # Sekwencja modułów przyjmujących i zwracających jeden tensor.
    class Sequential
      ##
      # :singleton-method: new
      #
      #   new(*layers)

      ##
      # :method: forward
      #
      #   forward(input)

      # Pobiera moduł według pozycji.
      def [](index)
        children.fetch(index)
      end
    end

    Embedding = EmbeddingImpl
    EmbeddingBag = EmbeddingBagImpl
    SequentialImpl = Sequential

    # Wynik AdaptiveLogSoftmaxWithLossImpl#forward (torch::nn::ASMoutput).
    ASMoutput = Struct.new(:output, :loss)

    # Iteratory kontenerów modułów są migawkami uchwytów (begin i end jak w C++).
    module ModuleIteration
      # Enumerator elementów od początku.
      def begin
        entries.each
      end

      # Enumerator ustawiony za ostatnim elementem.
      def end
        [].each
      end

      private

      def entries
        respond_to?(:items) ? items : (0...size).map { |index| ptr(index) }
      end
    end

    Sequential.include(ModuleIteration)
    ModuleListImpl.include(ModuleIteration)
    ModuleDictImpl.include(ModuleIteration)

    # Moduł z nazwą, element listy konstruktora Sequential (torch::nn::NamedAnyModule).
    class NamedAnyModule
      attr_reader :name

      # Przechowuje nazwę i moduł (Module, ModuleHolder albo AnyModule).
      def initialize(name, layer)
        @name = String(name)
        @module = layer.is_a?(ModuleHolder) ? layer : AnyModule.new(layer)
      end

      # Moduł jako AnyModule; Sequential przyjmuje także sam moduł.
      def module
        @module.is_a?(AnyModule) ? @module : AnyModule.new(@module.get)
      end
    end

    # Wartość dowolnego typu zwracana przez AnyModule#any_forward (torch::nn::AnyValue).
    class AnyValue
      # Przechowuje wartość albo kopię innej AnyValue.
      def initialize(value)
        @value = value.is_a?(AnyValue) ? value.get : value
      end

      # Zwraca wartość; z klasą sprawdza typ jak AnyValue::get<T>.
      def get(type = nil)
        if type && !@value.is_a?(type)
          raise TypeError, "Attempted to cast AnyValue to #{type}, but its actual type is #{@value.class}"
        end

        @value
      end

      # Wartość albo nil, gdy typ się nie zgadza (AnyValue::try_get<T>).
      def try_get(type)
        @value if @value.is_a?(type)
      end

      # Klasa przechowywanej wartości.
      def type_info
        @value.class
      end

      # Zastępuje wartość (operator=).
      def assign(other)
        @value = other.is_a?(AnyValue) ? other.get : other
        self
      end

      # Zwalnia wartość (destruktor).
      def close
        @value = nil
      end
    end

    # Uchwyt do modułu. nil oznacza pusty uchwyt.
    class ModuleHolder
      # Przechowuje moduł lub tworzy pusty uchwyt.
      # Inny uchwyt jest kopiowany: oba wskazują ten sam moduł.
      def initialize(layer = nil)
        layer = layer.is_empty ? nil : layer.get if layer.is_a?(ModuleHolder)
        raise TypeError unless layer.nil? || layer.is_a?(Module)

        @layer = layer
      end

      # Sprawdza brak modułu.
      def is_empty # rubocop:disable Naming/PredicateMethod, Naming/PredicatePrefix
        @layer.nil?
      end

      # Sprawdza obecność modułu.
      def to_bool # rubocop:disable Naming/PredicateMethod
        !is_empty
      end

      # Zwraca moduł albo zgłasza pusty uchwyt; klasa sprawdza typ jak get<T>().
      def get(type = nil)
        layer = @layer || raise('Empty module holder')
        raise TypeError, "Attempted to cast module of type #{layer.class} to type #{type}" if type && !layer.is_a?(type)

        layer
      end
      alias ptr get
      alias deref get

      # Przekazuje argumenty do forward.
      def call(...)
        get.forward(...)
      end

      # Deleguje indeksowanie do modułu.
      def [](index)
        get[index]
      end
    end

    # Uchwyt zachowujący dynamiczny typ warstwy Ruby.
    class AnyModule < ModuleHolder
      alias forward call

      # Wynik forward opakowany w AnyValue.
      def any_forward(...)
        AnyValue.new(call(...))
      end

      # Typ przechowywanego modułu.
      def type_info
        get.class
      end

      # Głęboka kopia parametrów na opcjonalnie wskazanym urządzeniu.
      def clone(*args)
        self.class.new(@layer&.clone(*args))
      end

      # Zastępuje przechowywany moduł.
      def assign(other)
        other = other.get if other.is_a?(ModuleHolder) && !other.is_empty
        other = nil if other.is_a?(ModuleHolder)
        raise TypeError unless other.nil? || other.is_a?(Module)

        @layer = other
        self
      end
    end

    # Iteratory są migawkami uchwytów do parametrów.
    module ParameterIteration
      # Enumerator par nazwa i tensor.
      def begin
        named_parameters(false).each
      end

      # Enumerator ustawiony za ostatnim elementem.
      def end
        {}.each
      end

      # Liczba parametrów w kontenerze.
      def size
        named_parameters(false).size
      end
    end

    # Lista tensorów zarejestrowanych jako parametry.
    class ParameterListImpl
      ##
      # :method: append
      #
      #   append(tensor)

      ##
      # :method: at
      #
      #   at(index)

      ##
      # :method: []
      #
      #   [](index)

      include ParameterIteration

      # Czy lista jest pusta?
      def is_empty # rubocop:disable Naming/PredicateMethod, Naming/PredicatePrefix
        size.zero?
      end

      # Dopisuje parametry innej listy lub tablicy.
      def extend(values)
        values = values.parameters(false) if values.is_a?(ParameterListImpl)
        values.each { |value| append(value) }
        self
      end
      alias add_assign extend
    end

    # Słownik parametrów nazwanych.
    class ParameterDictImpl
      ##
      # :method: insert
      #
      #   insert(key, tensor)

      ##
      # :method: contains
      #
      #   contains(key)

      ##
      # :method: get
      #
      #   get(key)

      ##
      # :method: pop
      #
      #   pop(key)

      ##
      # :method: []
      #
      #   [](key)

      ##
      # :method: clear
      #
      #   clear

      ##
      # :method: update
      #
      #   update(other)

      include ParameterIteration

      # Klucze w kolejności wstawienia.
      def keys
        named_parameters(false).keys
      end

      # Tensory w kolejności wstawienia.
      def values
        named_parameters(false).values
      end

      # Czy słownik jest pusty?
      def empty # rubocop:disable Naming/PredicateMethod
        size.zero?
      end
    end
  end
end
