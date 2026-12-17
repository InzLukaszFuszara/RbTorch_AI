# frozen_string_literal: true

# Rejestracja operatorów i klas własnych (torch::Library, torch::class_).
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

    # Jądro z obiektu C10::BoxedKernel (torch::CppFunction::makeFromBoxedKernel).
    def self.make_from_boxed_kernel(kernel)
      new(:boxed_kernel, kernel)
    end

    # Jądro zgłaszające brak obsługi nazwanych tensorów.
    def self.make_named_not_supported
      new(:named_not_supported)
    end

    # Klucz dyspozytora ustawiony przez RbTorchAI.dispatch (Symbol klucza lub typu urządzenia).
    attr_reader :dispatch_key

    # Domyślnie tworzy jądro z dynamicznym stosem argumentów. CppFunction.new(inna) przenosi
    # konfigurację (konstruktor przenoszący).
    def initialize(kind = :boxed, kernel = nil, &block)
      if kind.is_a?(CppFunction)
        assign(kind)
        return
      end
      raise ArgumentError, 'missing kernel' unless block || kernel || NO_KERNEL.include?(kind)

      @kind = kind
      @block = block || kernel
    end

    NO_KERNEL = %i[fallthrough named_not_supported].freeze
    private_constant :NO_KERNEL

    # Kopia z kluczem dyspozytora (torch::dispatch).
    def with_dispatch(key)
      copy = dup
      copy.instance_variable_set(:@dispatch_key, key)
      copy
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
      @dispatch_key = other.dispatch_key
      other.close
      self
    end

    # Usuwa konfigurację bez usuwania już zarejestrowanych operatorów.
    def close
      @kind = @block = @debug = @dispatch_key = nil
    end

    protected

    # Dane do utworzenia jądra natywnego.
    def configuration
      raise IOError, 'closed CppFunction' unless @kind

      [@kind, @block, @debug]
    end
  end

  # Jądro z kluczem dyspozytora (torch::dispatch(DispatchKey lub DeviceType, funkcja)).
  def self.dispatch(key, function = nil, &block)
    raise ArgumentError, 'pass either a function or a block' if function && block

    (function || CppFunction.new(&block)).with_dispatch(key)
  end

  # Konstruktor klasy własnej: torch::init<at::Tensor>() bez bloku albo torch::init(lambda) z blokiem
  # zamieniającym argument na przechowywany tensor.
  class Init
    # Blok konstruktora albo nil.
    attr_reader :block

    def initialize(&block)
      @block = block
    end
  end

  # torch::init: specyfikacja konstruktora dla Class_#def.
  def self.init(&)
    Init.new(&)
  end

  # Rejestracja schematów i implementacji w dyspozytorze LibTorch.
  class Library
    # Rejestruje schemat (String lub C10::FunctionSchema), opcjonalnie wraz z implementacją.
    # tags: Symbol lub Integer at::Tag; verify: true = _RegisterOrVerify::VERIFY.
    def def(schema, function = nil, tags: nil, verify: false, &block)
      unless function || block
        return bind_native(:def, schema, nil, nil, nil) if tags.nil? && !verify && schema.is_a?(String)

        return bind_native_ext(:def, schema, nil, nil, nil, nil, tags, verify)
      end
      register(:def, schema, function, tags: tags, &block)
    end

    # Wiąże operator z implementacją. impl(nazwa, klucz, funkcja) odpowiada impl(nazwa,
    # torch::dispatch(klucz, funkcja)).
    def impl(name, dispatch = nil, function = nil, verify: false, &block)
      if dispatch.is_a?(CppFunction) || dispatch.is_a?(Proc)
        function = dispatch
        dispatch = nil
      end
      function = RbTorchAI.dispatch(dispatch, function, &block) if dispatch
      register(:impl, name, function, verify: verify, &(dispatch ? nil : block))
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

    def register(action, name, function, tags: nil, verify: false, &block)
      raise ArgumentError, 'pass either a function or a block' if function && block

      function = CppFunction.new(&block || function) if function.is_a?(Proc) || function.nil?
      kind, kernel, debug = function.send(:configuration)
      return bind_native(action, name, kind, kernel, debug) if plain?(name, function, tags, verify)

      bind_native_ext(action, name, kind, kernel, debug, function.dispatch_key, tags, verify)
    end

    def plain?(name, function, tags, verify)
      name.is_a?(String) && function.dispatch_key.nil? && tags.nil? && !verify &&
        %i[fallthrough boxed unboxed].include?(function.send(:configuration).first.to_sym)
    end
  end

  # detail::ClassNotSelected: wynik class_ dla klasy wyłączonej z selektywnej budowy.
  # Wszystkie metody rejestracji zwracają ten sam obiekt bez skutków.
  class ClassNotSelected
    %i[def def_static def_property def_readonly def_readwrite def_pickle _def_unboxed].each do |name|
      define_method(name) { |*, **, &| self }
    end
  end

  # Specjalizacja torch::class_ dla klasy z pojedynczym polem tensorowym.
  class Class_ # rubocop:disable Naming/ClassAndModuleCamelCase
    # Rejestruje metodę odczytującą pole (blok z jednym argumentem) albo metodę z dodatkowym
    # argumentem tensorowym (blok z dwoma). def(RbTorchAI.init) rejestruje konstruktor.
    # args: tablica RbTorchAI::Arg z nazwami i wartościami domyślnymi.
    def def(name, doc = '', args: nil, &block)
      return register_init(name, doc, args) if name.is_a?(Init)

      register_method(:def, name, block, nil, doc, args)
    end

    # Rejestruje statyczną metodę Tensor -> Tensor.
    def def_static(name, doc = '', &block)
      register_method(:def_static, name, block, nil, doc)
    end

    # Getter i opcjonalny setter przekształcają tensor.
    def def_property(name, getter, setter = nil, doc = '')
      register_method(:def_property, name, getter, setter, doc)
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
