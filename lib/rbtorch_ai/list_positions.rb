# frozen_string_literal: true

module RbTorchAI
  module C10
    # Operacje na pozycjach używają indeksów od zera zamiast iteratorów C++.
    class List
      ##
      # :method: insert
      # :call-seq: insert(index, value) -> Integer
      #
      # Wstawia wartość przed wskazaną pozycją. Zwraca pozycję nowego elementu.

      ##
      # :method: emplace
      # :call-seq: emplace(index, value) -> Integer
      #
      # Konstruuje element w podanym miejscu i zwraca jego indeks.

      ##
      # :method: emplace_back
      # :call-seq: emplace_back(value) -> nil
      #
      # Konstruuje element na końcu listy.

      ##
      # :method: erase
      # :call-seq: erase(first, last = first + 1) -> Integer
      #
      # Usuwa zakres od first do last bez last. Zwraca pozycję następnika.

      ##
      # :method: extract
      # :call-seq: extract(index) -> Object
      #
      # Zwraca element i pozostawia wartość domyślną jego typu.
      # Podobnie jak resize bez wypełnienia wymaga typu z obsługiwaną wartością domyślną.
    end

    # Konwersje kodów liczbowych według definicji użytego LibTorch.
    class IValue
      ##
      # :method: to_layout
      #
      # Zwraca symbol układu tensora, np. +:strided+.

      ##
      # :method: to_memory_format
      #
      # Zwraca symbol formatu pamięci, np. +:contiguous+.

      ##
      # :method: to_q_scheme
      #
      # Zwraca symbol schematu kwantyzacji, np. +:per_tensor_affine+.

      ##
      # :method: to_scalar_type
      #
      # Zwraca symbol obsługiwanego typu danych, np. +:float32+.
    end
  end
end
