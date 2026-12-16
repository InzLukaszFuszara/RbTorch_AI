# frozen_string_literal: true

module RbTorchAI
  # Etap 1.6: adaptery torch::nn bez natywnego odpowiednika jednej metody.
  module Nn
    # Przeciążenie smooth_l1_loss(input, target, options, beta) z osobnym beta.
    module SmoothL1LossBeta
      # Czwarty argument wybiera przeciążenie z beta.
      def smooth_l1_loss(*args, **kwargs)
        return smooth_l1_loss_beta(*args) if args.length == 4 && kwargs.empty?

        super
      end
    end
    Functional.singleton_class.prepend(SmoothL1LossBeta)

    # Wspólny interfejs modułów (operator<< dla std::ostream).
    class Module
      # Opis modułu z pretty_print, jak strumień C++.
      def to_s
        pretty_print
      end
    end

    # torch::nn::parallel na CPU. Kopie i krawędzie gradientu są natywne (replicate),
    # forward modułów Ruby wykonuje wątek Ruby po kolei, bo LibTorch nie może wołać Ruby
    # z wątków at::parallel_for.
    module Parallel
      # Dla jednego urządzenia przenosi moduł i dane, jak data_parallel w C++.
      # Wiele urządzeń wymaga Scatter i Gather z CUDA.
      def self.data_parallel(layer, input, devices = nil, output_device = nil, dim = 0)
        raise ArgumentError, 'dim must be an Integer' unless dim.is_a?(Integer)

        devices ||= cuda_devices
        raise 'Expected at least one CUDA device to be available' if devices.empty?

        output_device ||= devices.first
        raise 'data_parallel on several devices requires a CUDA build (Scatter and Gather)' if devices.length > 1

        layer = unwrap(layer)
        layer.to(devices.first)
        layer.forward(input.to(device: devices.first)).to(device: output_device)
      end

      # Wynik forward każdego modułu na urządzeniu z listy albo urządzeniu wejścia.
      def self.parallel_apply(layers, inputs, devices = nil)
        raise 'Must have as many inputs as modules' unless layers.length == inputs.length
        raise 'Must have as many devices as modules' if devices && layers.length != devices.length

        layers.each_with_index.map do |layer, index|
          device = devices ? devices[index] : inputs[index].device
          unwrap(layer).forward(inputs[index]).to(device: device)
        end
      end

      def self.cuda_devices
        count = RbTorchAI::Cuda.device_count
        (0...count).map { |index| "cuda:#{index}" }
      end

      def self.unwrap(layer)
        layer.is_a?(ModuleHolder) ? layer.get : layer
      end
      private_class_method :cuda_devices, :unwrap
    end
  end

  module Serialize
    # Zapis modułu do archiwum (torch::nn::operator<<).
    class OutputArchive
      # Zapisuje parametry i bufory modułu; zwraca archiwum.
      def <<(other)
        other = other.get if other.is_a?(Nn::ModuleHolder)
        other.save(self)
        self
      end
    end

    # Odczyt modułu z archiwum (torch::nn::operator>>).
    class InputArchive
      # Wczytuje parametry i bufory modułu; zwraca archiwum.
      def >>(other)
        other = other.get if other.is_a?(Nn::ModuleHolder)
        other.load(self)
        self
      end
    end
  end
end
