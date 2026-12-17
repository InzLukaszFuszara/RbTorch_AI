# frozen_string_literal: true

require 'set'

# Etap 1.9: adaptery Ruby dla publicznych szablonów i funkcji, których LibTorch 2.8.0 nie
# eksportuje (torch::apply, torch::unpack, torch::getAllCustomClassesNames).
module RbTorchAI
  @custom_class_names = Set.new
  @custom_class_lock = Mutex.new

  class << self
    # torch::apply(function, ts...): wywołuje blok dla każdego argumentu po kolei.
    #
    #   RbTorchAI.apply(1, 2, 3) { |x| sum += x }
    def apply(*values, &block)
      raise ArgumentError, 'apply requires a block' unless block

      values.each(&block)
      nil
    end

    # torch::unpack<ReturnType, Ts...>(function, accessor[, Indices<Is...>]): wywołuje
    # function z wartościami accessor.call(i) dla kolejnych indeksów. indices to liczba
    # argumentów (0...n) albo jawna tablica indeksów (wariant z Indices<Is...>).
    def unpack(function, accessor, indices)
      list = indices.is_a?(Integer) ? (0...indices).to_a : Array(indices)
      function.call(*list.map { |i| accessor.call(i) })
    end

    # torch::getAllCustomClassesNames: kwalifikowane nazwy klas zarejestrowanych przez
    # rozszerzenie (Class_.new, selective_class_, Library#class_, register_custom_class).
    # Mapa LibTorch nie jest eksportowana, więc klasy rejestrowane przez inne biblioteki
    # nie są widoczne.
    def get_all_custom_classes_names # rubocop:disable Naming/AccessorMethodName
      @custom_class_lock.synchronize { @custom_class_names.dup }
    end

    # Zapisuje nazwę klasy w rejestrze get_all_custom_classes_names.
    def note_custom_class(name)
      @custom_class_lock.synchronize { @custom_class_names << name }
    end
    private :note_custom_class
  end

  # Zapisuje nazwy rejestrowanych klas własnych.
  module CustomClassNames
    PREFIX = '__torch__.torch.classes'

    # Class_.new(namespace, name, ...).
    module Create
      def new(namespace, name, *rest)
        super.tap { RbTorchAI.send(:note_custom_class, "#{PREFIX}.#{namespace}.#{name}") }
      end
    end

    # RbTorchAI.selective_class_ i register_custom_class.
    module Functions
      def selective_class_(namespace, name, *rest)
        result = super
        note_custom_class("#{PREFIX}.#{namespace}.#{name}") unless result.is_a?(ClassNotSelected)
        result
      end

      def register_custom_class(type)
        super.tap { note_custom_class(type.str) }
      end
    end

    # Library.new zapamiętuje przestrzeń nazw dla Library#class_.
    module LibraryNew
      def new(kind, namespace, *rest)
        super.tap { |library| library.instance_variable_set(:@custom_class_namespace, namespace) }
      end
    end

    # Library#class_(name, selected = true, ...).
    module LibraryClass
      def class_(name, *rest)
        result = super
        unless result.is_a?(ClassNotSelected)
          RbTorchAI.send(:note_custom_class, "#{PREFIX}.#{@custom_class_namespace}.#{name}")
        end
        result
      end
    end
  end

  Class_.singleton_class.prepend(CustomClassNames::Create)
  singleton_class.prepend(CustomClassNames::Functions)
  Library.singleton_class.prepend(CustomClassNames::LibraryNew)
  Library.prepend(CustomClassNames::LibraryClass)
end
