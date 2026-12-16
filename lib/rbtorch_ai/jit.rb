# frozen_string_literal: true

# TorchScript i serializacja (etap 1.8): wygodne wywołania Ruby nad funkcjami natywnymi
# z jit_api.cpp, jit_ir.cpp, jit_runtime.cpp, jit_frontend.cpp i jit_tracer.cpp.
# Pełna lista odpowiedników C++ jest w audit/jit-implemented.tsv i jit_api.rb.
module RbTorchAI
  # Odpowiednik przestrzeni torch::jit.
  module Jit
    # Wczytuje zaufany moduł TorchScript (torch::jit::load lub import_ir_module).
    # +source+ to ścieżka (String), strumień z metodą +read+ albo obiekt ReadAdapter
    # (metody +size+ i <tt>read(pos, n, what)</tt>). Hash +extra_files+ podaje nazwy
    # dodatkowych plików; po wczytaniu zawiera ich treść. Archiwa obcego pochodzenia
    # mogą zawierać niebezpieczny kod.
    def self.load(source, device: nil, extra_files: nil, load_debug_files: true, unit: nil)
      _load(source, device, extra_files, load_debug_files, unit)
    end

    # Odpowiednik torch::jit::Module.
    class Module
      # Odpowiednik torch::jit::Module::forward z argumentami pozycyjnymi i nazwanymi.
      def forward(*inputs, **kwargs)
        _forward(inputs, kwargs)
      end

      # Odpowiednik torch::jit::Module::save. Zapisuje do ścieżki albo strumienia z +write+.
      def save(target, extra_files: nil)
        return _save(target, extra_files, false) if target.is_a?(String)

        target.write(_save(nil, extra_files, true))
        nil
      end

      # Odpowiednik torch::jit::Module::_save_for_mobile.
      def _save_for_mobile(target, extra_files: nil, save_mobile_debug_info: false, use_flatbuffer: false)
        to_string = !target.is_a?(String)
        data = _save_for_mobile_native(to_string ? nil : target, extra_files,
                                       save_mobile_debug_info, use_flatbuffer, to_string)
        target.write(data) if to_string
        nil
      end

      # Odpowiednik torch::jit::Module::to(device, dtype, non_blocking).
      def to(device = nil, dtype: nil, non_blocking: false)
        raise ArgumentError, 'device or dtype is required' if device.nil? && dtype.nil?

        _to(device, dtype, non_blocking)
        self
      end
    end

    # Odpowiednik torch::jit::Method.
    class Method
      # Odpowiednik torch::jit::Method::operator() z argumentami nazwanymi.
      def call(*inputs, **kwargs)
        _call(inputs, kwargs)
      end
    end

    # Odpowiednik torch::jit::JITException.
    class JITException
      attr_reader :python_class_name, :original_msg

      # Odpowiednik konstruktora JITException(msg, python_class_name, original_msg).
      def initialize(message = 'JITException', python_class_name = nil, original_msg = nil)
        text, @python_class_name, @original_msg = self.class._build(message, python_class_name, original_msg)
        super(text)
      end

      # Odpowiednik JITException::getPythonClassName.
      def get_python_class_name # rubocop:disable Naming/AccessorMethodName
        python_class_name
      end

      # Odpowiednik JITException::getOriginalMsg.
      def get_original_msg # rubocop:disable Naming/AccessorMethodName
        original_msg
      end
    end

    # Odpowiednik torch::jit::ErrorReport; komunikat jest sformatowany przez C++.
    class ErrorReport
      # Tworzy raport dla SourceRange, Token albo drzewa składni.
      def initialize(context = nil)
        super(context.nil? ? 'ErrorReport' : self.class._message(context))
      end
    end

    # Odpowiednik torch::jit::Suspend dla przyszłości (Future) w IValue.
    class Suspend
      attr_reader :future

      def initialize(future)
        @future = future
        super(self.class._what(future))
      end
    end

    # Odpowiednik przestrzeni torch::jit::tracer.
    module Tracer
      # Odpowiednik torch::jit::tracer::trace. Blok dostaje tablicę wejść i zwraca wyniki;
      # wynik to para [TracingState, wyjścia].
      def self.trace(inputs, var_name_lookup: nil, strict: true, force_outplace: false,
                     self_module: nil, argument_names: [], &block)
        raise ArgumentError, 'block required' unless block

        _trace(inputs, block, var_name_lookup, strict, force_outplace, self_module, argument_names)
      end
    end
  end
end
