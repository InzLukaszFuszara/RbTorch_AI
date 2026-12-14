# frozen_string_literal: true

module RbTorchAI
  module C10
    # Konwersja lewego operandu dla działań c10::complex<double>.
    class Complex
      # Zachowuje kolejność argumentów w odejmowaniu i dzieleniu.
      def coerce(number)
        [self.class.new(number), self]
      end
    end
  end
end
