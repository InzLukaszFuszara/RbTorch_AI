# frozen_string_literal: true

module RbTorchAI
  # Klasy konfiguracji warstw.
  module Nn
    # Odczyt i łańcuchowe ustawianie pól opcji C++.
    class LayerOptions
      # Definiuje odczyt i zmianę wskazanych pól opcji.
      def self.fields(*keys)
        keys.each do |key|
          define_method(key) do |*args|
            return @fields.fetch(key) if args.empty?
            raise ArgumentError unless args.length == 1

            @fields[key] = args.first
            self
          end
        end
      end

      # Zapisuje wartości początkowe opcji.
      def initialize(**fields)
        @fields = fields
      end

      private

      def keywords
        @fields.dup
      end
    end
    private_constant :LayerOptions

    # Parametry składania bloków obrazu.
    class FoldOptions < LayerOptions
      fields :output_size, :kernel_size, :dilation, :padding, :stride

      # Ustawia rozmiar obrazu i okna składania.
      def initialize(output_size, kernel_size)
        super(output_size: output_size, kernel_size: kernel_size, dilation: 1, padding: 0, stride: 1)
      end
    end

    # Parametry wyodrębniania bloków obrazu.
    class UnfoldOptions < LayerOptions
      fields :kernel_size, :dilation, :padding, :stride

      # Ustawia rozmiar okna wyodrębniania.
      def initialize(kernel_size)
        super(kernel_size: kernel_size, dilation: 1, padding: 0, stride: 1)
      end
    end

    # Zwiększenie rozdzielczości przez przestawienie kanałów.
    class PixelShuffleOptions < LayerOptions
      fields :upscale_factor

      # Określa współczynnik zwiększenia rozdzielczości.
      def initialize(upscale_factor)
        super(upscale_factor: upscale_factor)
      end
    end

    # Zmniejszenie rozdzielczości przez przestawienie kanałów.
    class PixelUnshuffleOptions < LayerOptions
      fields :downscale_factor

      # Określa współczynnik zmniejszenia rozdzielczości.
      def initialize(downscale_factor)
        super(downscale_factor: downscale_factor)
      end
    end

    # Parametry interpolacji.
    class UpsampleOptions < LayerOptions
      fields :size, :scale_factor, :mode, :align_corners

      # Ustawia domyślną interpolację najbliższego sąsiada.
      def initialize
        super(size: nil, scale_factor: nil, mode: :nearest, align_corners: nil)
      end
    end

    [FoldImpl, UnfoldImpl, PixelShuffleImpl, PixelUnshuffleImpl, UpsampleImpl].each do |layer|
      options = const_get("#{layer.name.split('::').last.delete_suffix('Impl')}Options")
      layer.singleton_class.prepend(::Module.new do
        define_method(:new) do |*args, **kwargs|
          if args.length == 1 && args.first.is_a?(options) && kwargs.empty?
            super(**args.first.send(:keywords))
          else
            super(*args, **kwargs)
          end
        end
      end)
    end
  end
end
