# frozen_string_literal: true

module RbTorchAI
  # Interfejs torch::stable dla LibTorch 2.8. Operacje bez stabilnych nagłówków
  # korzystają z ATen, co wymaga ponownej kompilacji przy zmianie ABI.
  module Stable
    # Urządzenie c10 z indeksem opcjonalnym.
    Device = C10::Device
    # Blokowy tryb wnioskowania c10.
    InferenceMode = RbTorchAI::InferenceMode

    # Metadane stabilnego uchwytu oraz współdzielony tensor ATen.
    class Tensor
      # Tensor ATen utrzymujący tę samą pamięć.
      attr_reader :get

      %i[sizes strides scalar_type layout].each do |method|
        define_method(method) { get.public_send(method) }
      end

      # Zmienia śledzenie gradientów na oryginalnym tensorze.
      def set_requires_grad(enabled) # rubocop:disable Naming/AccessorMethodName
        get.requires_grad_(enabled)
        self
      end
    end

    # Całkowity SymInt przechowywany bez wskaźnika do węzła symbolicznego.
    class SymInt
      private_class_method :inline_value

      # Odtwarza wartość zwróconą przez release.
      def self.reclaim(word)
        new(word)
      end

      # Przyjmuje liczbę całkowitą lub kopię innego SymInt.
      def initialize(value)
        @word = value.is_a?(SymInt) ? value.raw_word : SymInt.send(:inline_value, value)
      end

      # Zwraca zakodowane słowo.
      def raw_word
        @word || raise(IOError, 'closed SymInt')
      end
      alias maybe_as_int raw_word

      # Zwraca wartość konkretną. Dla tej reprezentacji nie powstaje strażnik symboliczny.
      def guard_int(_file = nil, _line = nil)
        raw_word
      end

      # Przypisuje kopię słowa.
      def assign(other)
        @word = other.raw_word
        self
      end

      # Przenosi słowo i zeruje obiekt.
      def release
        raw_word.tap { @word = 0 }
      end

      # Zwalnia wartość.
      def close
        @word = nil
      end
    end

    # Adaptery c10 dla akceleratorów.
    module Accelerator
      # Strażnik bieżącego urządzenia w wątku Ruby.
      DeviceGuard = C10::DeviceGuard
      # Strumień akceleratora reprezentowany przez c10.
      Stream = C10::Stream

      # Pożyczony uchwyt cuBLAS aktywnego urządzenia.
      def self.get_current_cudablas_handle # rubocop:disable Naming/AccessorMethodName
        Cuda.get_current_cudablas_handle
      end
    end

    private_class_method :dispatch_native, :python_native

    # Uruchamia operator dokładnie wskazanego przeciążenia i zwraca jego wynik.
    # Argumenty stosu są w kolejności schematu, również dla argumentów nazwanych.
    def self.call_dispatcher(name, overload, stack)
      wrap(dispatch_native(name, overload, unwrap(stack)), stack)
    end

    # Sprawdza typ obiektu CPython bez kopiowania tensora.
    def self.is_tensor_pyobject(value) # rubocop:disable Naming/PredicatePrefix
      python_native(:is_tensor, value, false)
    end

    %i[bool device double dtype generator int64 layout memory_format string tensor].each do |type|
      define_singleton_method("#{type}_to_pyobject") do |value|
        python_native(type, unwrap(value), true)
      end
      define_singleton_method("#{type}_from_pyobject") do |value|
        wrap(python_native(type, value, false), [])
      end
    end

    %i[add all amax bitwise_and bitwise_left_shift bitwise_or bitwise_right_shift bmm_out
       clone empty empty_like empty_strided equal flatten flip floor_divide from_blob from_file
       full index_select masked_select matmul median mm_out narrow nonzero pad permute
       repeat_interleave reshape roll select slice sort squeeze subtract sum sum_out transpose unsqueeze].each do |op|
      define_singleton_method(op) do |*args, **options|
        result = RbTorchAI.public_send(op, *unwrap(args), **unwrap(options))
        wrap(result, args)
      end
    end

    %i[contiguous copy_ expand fill_ index_fill_ is_pinned new_empty new_zeros to view zero_].each do |op|
      define_singleton_method(op) do |input, *args, **options|
        result = unwrap(input).public_send(op, *unwrap(args), **unwrap(options))
        wrap(result, [input, *args])
      end
    end

    class << self
      private

      def unwrap(value)
        case value
        when Tensor then value.get
        when SymInt then value.guard_int
        when Array then value.map { |element| unwrap(element) }
        when Hash then value.transform_values { |element| unwrap(element) }
        else value
        end
      end

      def wrap(value, inputs)
        return value.map { |element| wrap(element, inputs) } if value.is_a?(Array)
        return value unless value.is_a?(RbTorchAI::Tensor)

        inputs.find { |input| input.is_a?(Tensor) && input.get.equal?(value) } || Tensor.new(value)
      end
    end
  end
end
