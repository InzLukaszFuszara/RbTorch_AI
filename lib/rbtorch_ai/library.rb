# frozen_string_literal: true

module RbTorchAI
  # Konfiguracja jądra materializowanego jako torch::CppFunction przy rejestracji.
  class CppFunction
    # Tworzy jądro przekazujące obsługę do następnego klucza.
    def self.make_fallthrough
      new(:fallthrough)
    end

    # Argumenty i wyniki są konwertowane według schematu.
    def self.make_from_boxed_function(&)
      new(:boxed, &)
    end

    # Obiekt z metodą call albo blok jako jądro.
    def self.make_from_boxed_functor(functor = nil, &block)
      new(:boxed, &block || functor&.method(:call))
    end

    # Specjalizacja Tensor -> Tensor.
    def self.make_from_unboxed_function(&)
      new(:unboxed, &)
    end

    # Domyślnie tworzy jądro z dynamicznym stosem argumentów.
    def initialize(kind = :boxed, &block)
      raise ArgumentError, 'missing kernel' unless block || kind == :fallthrough

      @kind = kind
      @block = block
    end

    # Ustawia tekst diagnostyczny w CppFunction.
    def debug(message)
      @debug = message
      self
    end

    # Przenosi konfigurację z innego obiektu.
    def assign(other)
      return self if equal?(other)

      @kind, @block, @debug = other.configuration
      other.close
      self
    end

    # Usuwa konfigurację bez usuwania już zarejestrowanych operatorów.
    def close
      @kind = @block = @debug = nil
    end

    protected

    # Dane do utworzenia jądra natywnego.
    def configuration
      raise IOError, 'closed CppFunction' unless @kind

      [@kind, @block, @debug]
    end
  end

  # Rejestracja schematów i implementacji w dyspozytorze LibTorch.
  class Library
    # Rejestruje schemat, opcjonalnie wraz z implementacją.
    def def(schema, function = nil, &block)
      return bind_native(:def, schema, nil, nil, nil) unless function || block

      register(:def, schema, function, &block)
    end

    # Wiąże operator z implementacją dla klucza biblioteki.
    def impl(name, function = nil, &)
      register(:impl, name, function, &)
    end

    # Rejestruje jednoargumentową funkcję tensorową przez współczesne impl.
    def impl_unboxed(name, &)
      impl(name, CppFunction.make_from_unboxed_function(&))
    end

    # Rejestruje implementację zapasową dla klucza.
    def fallback(function = nil, &)
      register(:fallback, '', function, &)
    end

    private

    def register(action, name, function, &block)
      raise ArgumentError, 'pass either a function or a block' if function && block

      function ||= CppFunction.new(&block)
      bind_native(action, name, *function.send(:configuration))
    end
  end

  # Specjalizacja torch::class_ dla klasy z pojedynczym polem tensorowym.
  class Class_ # rubocop:disable Naming/ClassAndModuleCamelCase
    # Rejestruje metodę odczytującą pole i zwracającą tensor.
    def def(name, &block)
      register_method(:def, name, block, nil)
    end
    alias _def_unboxed def

    # Rejestruje statyczną metodę Tensor -> Tensor.
    def def_static(name, &block)
      register_method(:def_static, name, block, nil)
    end

    # Getter i opcjonalny setter przekształcają tensor.
    def def_property(name, getter, setter = nil)
      register_method(:def_property, name, getter, setter)
    end

    # Udostępnia pole tylko do odczytu.
    def def_readonly(name)
      register_method(:def_readonly, name, nil, nil)
    end

    # Udostępnia pole do odczytu i zapisu.
    def def_readwrite(name)
      register_method(:def_readwrite, name, nil, nil)
    end
  end
end
