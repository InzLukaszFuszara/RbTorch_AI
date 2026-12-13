# frozen_string_literal: true

# Serializacja obiektów LibTorch.
module RbTorchAI
  # Zapisuje tensor, tablicę tensorów, moduł lub optymalizator do pliku.
  #
  #   RbTorchAI.save(RbTorchAI.ones([3]), 'weights.pt')
  def self.save(value, path)
    case value
    when Nn::Module, Optim::Optimizer
      value.save(path)
    else
      Serialize.send(:save_native, value, path)
    end
  end

  # Wczytuje zaufany plik i zwraca obiekt docelowy. Bez celu zwraca nowy tensor.
  # Dla listy tensorów podaj pustą tablicę. Moduły i optymalizatory wymagają
  # istniejącego obiektu o zgodnej strukturze.
  #
  #   RbTorchAI.load('weights.pt', device: :cpu)
  #   RbTorchAI.load([], 'tensors.pt')
  def self.load(target, path = nil, device: nil)
    return Serialize.send(:load_native, nil, target, device) if path.nil?

    case target
    when Nn::Module, Optim::Optimizer
      raise ArgumentError, 'device remapping requires tensors' if device

      target.load(path)
      target
    else
      Serialize.send(:load_native, target, path, device)
    end
  end

  # Archiwa LibTorch dla tensorów, wartości skalarnych i podarchiwów.
  module Serialize
    private_class_method :save_native, :load_native

    # Odczyt z pliku lub strumienia binarnego.
    class InputArchive
      ##
      # :singleton-method: new
      #
      # Tworzy puste archiwum wejściowe.

      ##
      # :method: keys
      #
      # Zwraca nazwy wpisów na bieżącym poziomie.

      ##
      # :method: close
      #
      # Zwalnia archiwum. Można wywołać wielokrotnie.

      ##
      # :method: assign
      #
      # Przenosi stan z drugiego archiwum, które traci dostęp do danych.

      # Ładuje zaufane archiwum ze ścieżki lub obiektu z metodą read.
      # Opcjonalny argument device zmienia urządzenie docelowe.
      def load_from(source, device = nil)
        return load_native(source.read, device, true) if source.respond_to?(:read)

        load_native(source, device, false)
      end

      # Zwraca tensor lub wypełnia przekazany tensor albo InputArchive.
      # Dla skalarów i napisów podaj :value jako cel.
      def read(key, target = nil, is_buffer: false)
        read_native(key, target, is_buffer, false)
      end
      alias call read

      # Jak read, ale zwraca nil przy braku klucza.
      def try_read(key, target = nil, is_buffer: false)
        read_native(key, target, is_buffer, true)
      end
    end

    # Zapis do archiwum LibTorch.
    class OutputArchive
      ##
      # :singleton-method: new
      #
      # Tworzy archiwum, opcjonalnie we wspólnej jednostce kompilacji.

      ##
      # :method: compilation_unit
      #
      # Zwraca uchwyt jednostki kompilacji do tworzenia podarchiwów.

      ##
      # :method: assign
      #
      # Przenosi stan z drugiego archiwum wyjściowego.

      # Zapisuje tensor, liczbę, napis, wartość logiczną lub podarchiwum.
      # Dla tensora is_buffer określa, czy jest buforem zamiast parametrem.
      def write(key, value, is_buffer: false)
        write_native(key, value, is_buffer)
      end
      alias call write

      # Zapisuje do pliku albo obiektu z metodą write.
      def save_to(destination)
        return save_native(destination) unless destination.respond_to?(:write)

        bytes = save_native(nil)
        raise IOError, 'incomplete archive write' unless destination.write(bytes) == bytes.bytesize

        nil
      end
    end
  end
end
