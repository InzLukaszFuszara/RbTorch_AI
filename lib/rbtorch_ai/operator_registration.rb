# frozen_string_literal: true

module RbTorchAI
  # Rejestracje powiązane z czasem życia biblioteki.
  module C10
    # Konfiguracja jądra materializowanego w LibTorch przy rejestracji.
    module KernelFactory
      # Funkcja Ruby albo konstruktor funktora z parametrami.
      def build_kernel(kind, function = nil, *args, &block)
        raise ArgumentError if function && block

        function = function.new(*args) if function.is_a?(Class)
        function = function.method(:call) if function && !function.is_a?(Proc)
        CppFunction.new(kind, &block || function)
      end

      # Jądro ze stosem argumentów opisanym przez schemat.
      def make_from_boxed_function(...)
        build_kernel(:boxed, ...)
      end

      alias make_from_boxed_functor make_from_boxed_function
    end

    # Specjalizacje Ruby dla operatorów na tensorach.
    class KernelFunction
      extend KernelFactory

      class << self
        # Specjalizacja Tensor -> Tensor.
        def make_from_unboxed_function(...)
          build_kernel(:unboxed, ...)
        end

        alias make_from_unboxed_runtime_function make_from_unboxed_function
        alias make_from_unboxed_functor make_from_unboxed_function
        alias make_from_unboxed_lambda make_from_unboxed_function
      end
    end

    # Funkcje i funktory operujące na rozpakowanym stosie.
    class BoxedKernel
      extend KernelFactory

      class << self
        alias make_from_function make_from_boxed_function
        alias make_from_functor make_from_boxed_functor
      end
    end

    # Uchwyt biblioteki należy zamknąć po zakończeniu rejestracji.
    class Dispatcher
      # Instaluje jądro w przestrzeni nazw wskazanej w nazwie operatora.
      def register_impl(name, key, kernel = nil, &)
        namespace, _, local = name.rpartition('::')
        raise ArgumentError, 'qualified name required' if namespace.empty? || local.empty?

        install_kernel(namespace, key) { |library| library.impl(local, kernel, &) }
      end

      # Rejestruje globalne jądro zapasowe dla klucza.
      def register_fallback(key, kernel = nil, &)
        install_kernel('_', key) { |library| library.fallback(kernel, &) }
      end

      private

      def install_kernel(namespace, key)
        library = Library.new(:impl, namespace, key)
        yield library
        RegistrationHandleRAII.new { library.close }
      rescue StandardError
        library&.close
        raise
      end
    end

    # Rejestracja schematów i jąder wycofywana przez close.
    class RegisterOperators
      # Konfiguracja pojedynczego operatora.
      class Options
        # Tworzy konfigurację bez schematu.
        def initialize
          @kernels = {}
        end

        # Schemat tekstowy lub FunctionSchema z kwalifikowaną nazwą.
        def schema(value)
          @schema = value
          self
        end

        # Kod AliasAnalysisKind od 1 do 3.
        def alias_analysis(kind)
          @analysis = kind
          self
        end

        # Dodaje jądro dla klucza. Funkcję można przekazać blokiem.
        def kernel(key, function = nil, ...)
          raise ArgumentError, 'duplicate kernel' if @kernels.key?(key)

          @kernels[key] = if function.is_a?(CppFunction)
                            function
                          else
                            KernelFunction.make_from_boxed_functor(function, ...)
                          end
          self
        end

        # Dodaje implementację niezależną od klucza.
        def catch_all_kernel(...)
          kernel(nil, ...)
        end

        # Tworzy osobne uchwyty definicji oraz implementacji.
        def qualified_name
          name = @schema.to_s.partition('(').first.strip
          namespace, _, local = name.rpartition('::')
          raise ArgumentError, 'qualified schema required' if namespace.empty? || local.empty?

          [name, namespace]
        end

        # Rejestruje schemat i jądra, zwraca ich uchwyty.
        def install
          name, namespace = qualified_name
          handles = [Library.new(:fragment, namespace)]
          handles.first.send(:declare_schema, @schema, @analysis)
          @kernels.each do |key, function|
            handles << Dispatcher.singleton.register_impl(name, key, function)
          end
          handles
        rescue StandardError
          handles&.reverse_each(&:close)
          raise
        end
      end

      # Rozpoczyna konfigurację.
      def self.options
        Options.new
      end

      # Tworzy rejestr, przenosi istniejący lub rejestruje pierwszy operator.
      def initialize(*args, &block)
        @handles = []
        return if args.empty? && !block

        args.first.is_a?(RegisterOperators) ? assign(args.first) : op(*args, &block)
      end

      # Przyjmuje opcje lub schemat, funkcję i opcje.
      def op(*args, &block)
        options = args.last.is_a?(Options) ? args.pop : Options.new
        raise ArgumentError if args.size > 2

        options.schema(args.shift) unless args.empty?
        options.catch_all_kernel(*args, &block) if block || !args.empty?
        @handles.concat(options.install)
        self
      end

      # Przenosi rejestracje.
      def assign(source)
        return self if equal?(source)

        close
        @handles = source.detach
        self
      end

      # Wycofuje implementacje przed schematami.
      def close
        detach.reverse_each(&:close)
        nil
      end

      protected

      # Oddaje uchwyty i opróżnia źródło.
      def detach
        handles = @handles
        @handles = []
        handles
      end
    end
  end
end
