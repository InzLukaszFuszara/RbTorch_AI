# frozen_string_literal: true

# Adaptery Ruby dla ostatnich deklaracji ATen etapu 1.4 (audit/aten-implemented-9.tsv).
module RbTorchAI
  # Odpowiednik szablonu at::IterArgs<F>: klasa dołącza moduł i definiuje
  # +call(value)+ dla pojedynczych argumentów. #apply przechodzi argumenty,
  # rozwija tablice, listy c10::List i c10::IListRef (jak przeciążenia
  # operator() dla ArrayRef, std::vector, torch::List i IListRef) i kończy
  # przed kolejnym argumentem, gdy #short_circuit zwraca true.
  module IterArgs
    # at::IterArgs::apply: zwraca odbiorcę, jak F& w C++.
    def apply(*args)
      args.each do |value|
        break if short_circuit

        iter_value(value)
      end
      self
    end

    # at::IterArgs::short_circuit: domyślnie false. Nazwa jak w C++.
    def short_circuit # rubocop:disable Naming/PredicateMethod
      false
    end

    private

    def iter_value(value)
      case value
      when Array then value.each { |item| short_circuit ? break : iter_value(item) }
      when C10::List then value.size.times { |i| short_circuit ? break : iter_value(value.get(i)) }
      when C10::IListRef then iter_value(value.materialize.to_a)
      else call(value)
      end
    end
  end

  # Tensor ATen; metody natywne są zdefiniowane w C++.
  class Tensor
    # at::Tensor::m(F func, Args&&... params): wywołuje +callable+ z tensorem
    # jako pierwszym argumentem i zwraca jego wynik.
    def m(callable, ...)
      callable.call(self, ...)
    end
  end

  # at::wrapPropagateTLSState: zapamiętuje bieżący stan lokalny wątku
  # (ThreadLocalState) i zwraca Proc, który przy wywołaniu w dowolnym wątku
  # przywraca ten stan na czas wywołania +callable+ lub bloku.
  def self.wrap_propagate_tls_state(callable = nil, &block)
    callable ||= block
    raise ArgumentError, 'Callable or block required' unless callable.respond_to?(:call)

    state = ThreadLocalState.new
    proc { |*args, **kwargs, &inner| with_thread_local_state(state) { callable.call(*args, **kwargs, &inner) } }
  end

  # Wykonuje blok pod ThreadLocalStateGuard dla +state+.
  def self.with_thread_local_state(state)
    guard = ThreadLocalStateGuard.new(state)
    yield
  ensure
    guard&.close
  end
  private_class_method :with_thread_local_state

  class << self
    alias from_blob_native from_blob
    private :from_blob_native

    # at::from_blob i torch::from_blob. Wartości Ruby są kopiowane do pamięci
    # natywnej (tablica Ruby może się przesunąć). Bez dodatkowych argumentów
    # działa jak dotąd (float32, kształt równy długości tablicy). +strides+,
    # +options+ (RbTorchAI::TensorOptions, także z requires_grad) i blok
    # usuwający (deleter, wywoływany przez RbTorchAI.poll_callbacks z adresem
    # pamięci) przechodzą przez RbTorchAI::TensorMaker, jak w C++.
    def from_blob(values, sizes, strides = nil, options = nil, &deleter)
      if options.nil? && strides.is_a?(TensorOptions)
        options = strides
        strides = nil
      end
      return from_blob_native(values, sizes) if strides.nil? && options.nil? && deleter.nil?

      blob_maker(for_blob(values, sizes), strides, options, deleter).make_tensor
    end

    private

    def blob_maker(maker, strides, options, deleter)
      maker.strides(strides) if strides
      maker.options(options) if options
      maker.deleter(&deleter) if deleter
      maker
    end
  end

  # at::ObserverContext: kontekst obserwatora RecordFunction. Klasy Ruby
  # mogą po nim dziedziczyć; #close odpowiada destruktorowi.
  class ObserverContext
    # Destruktor wirtualny: domyślnie nic nie robi.
    def close
      nil
    end
  end

  # at::DeprecatedTypePropertiesDeleter: obiekty DeprecatedTypeProperties
  # należą do globalnego rejestru LibTorch, więc #call zwalnia tylko uchwyt Ruby.
  class DeprecatedTypePropertiesDeleter
    # operator()(DeprecatedTypeProperties*)
    def call(properties)
      properties.close
      nil
    end
  end

  # Czas życia argumentów TensorIterator. TensorIteratorConfig#add_input i pokrewne zapisują
  # w C++ wskaźnik (MaybeOwned::borrowed) do tensora, a iterator przejmuje te wskaźniki.
  # Obiekty Ruby trzymają więc argumenty, dopóki żyje konfiguracja lub iterator.
  module IteratorArguments
    # Dopisuje +values+ do argumentów trzymanych przez +owner+ i zwraca +owner+.
    def self.keep(owner, *values)
      kept = owner.instance_variable_get(:@kept_arguments) || owner.instance_variable_set(:@kept_arguments, [])
      kept.concat(values)
      owner
    end

    # Metody TensorIteratorConfig zapisujące tensor przez wskaźnik.
    module Config
      %i[add_borrowed_const_input add_borrowed_input add_borrowed_output add_const_input add_input
         add_output].each do |name|
        define_method(name) { |tensor| IteratorArguments.keep(super(tensor), tensor) }
      end

      # Iterator trzyma tensory dodane do konfiguracji.
      def build
        IteratorArguments.keep(super, self)
      end
    end

    # Metody TensorIterator, które mogą pożyczać argumenty (borrowing_*, build_*).
    module Iterator
      def self.prepended(base)
        base.singleton_class.prepend(Factories)
      end

      TensorIterator.instance_methods(false).grep(/\Abuild/).each do |name|
        define_method(name) { |*args| IteratorArguments.keep(self, *args).then { super(*args) } }
      end
    end

    # Statyczne fabryki TensorIterator.
    module Factories
      %i[binary_float_op binary_op borrowing_binary_op borrowing_nullary_op comparison_op nullary_op
         reduce_op unary_float_op unary_op].each do |name|
        define_method(name) { |*args| IteratorArguments.keep(super(*args), *args) }
      end
    end
  end
  TensorIteratorConfig.prepend(IteratorArguments::Config)
  TensorIterator.prepend(IteratorArguments::Iterator)
end
