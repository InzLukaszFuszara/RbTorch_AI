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

    # Uchwyt do modułu. nil oznacza pusty uchwyt.
    class ModuleHolder
      # Przechowuje moduł lub tworzy pusty uchwyt.
      def initialize(layer = nil)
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

      # Zwraca moduł albo zgłasza pusty uchwyt.
      def get
        @layer || raise('Empty module holder')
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
      alias any_forward call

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
