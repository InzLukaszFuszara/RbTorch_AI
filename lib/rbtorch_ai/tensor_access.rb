# frozen_string_literal: true

module RbTorchAI
  # Operatory i właściwości at::Tensor.
  class Tensor
    ##
    # :method: itemsize
    # :call-seq:
    #   tensor.itemsize
    #
    # Rozmiar elementu w bajtach.

    ##
    # :method: ndimension
    # :call-seq:
    #   tensor.ndimension
    #
    # Liczba wymiarów.

    ##
    # :method: get_device
    # :call-seq:
    #   tensor.get_device
    #
    # Indeks urządzenia lub -1 dla CPU.

    ##
    # :method: sym_numel
    # :call-seq:
    #   tensor.sym_numel
    #
    # Liczba elementów.
    # Wymaga konkretnej wartości SymInt.

    ##
    # :method: sym_nbytes
    # :call-seq:
    #   tensor.sym_nbytes
    #
    # Rozmiar danych w bajtach.
    # Wymaga konkretnej wartości SymInt.

    ##
    # :method: sym_storage_offset
    # :call-seq:
    #   tensor.sym_storage_offset
    #
    # Przesunięcie w pamięci w elementach.
    # Wymaga konkretnej wartości SymInt.

    ##
    # :method: sym_sizes
    # :call-seq:
    #   tensor.sym_sizes
    #
    # Rozmiary wymiarów.
    # Wymaga konkretnej wartości SymInt.

    ##
    # :method: sym_strides
    # :call-seq:
    #   tensor.sym_strides
    #
    # Kroki wymiarów.
    # Wymaga konkretnej wartości SymInt.

    ##
    # :method: sym_size
    # :call-seq:
    #   tensor.sym_size(dim)
    #
    # Rozmiar wymiaru dim.
    # Wymaga konkretnej wartości SymInt.

    ##
    # :method: sym_stride
    # :call-seq:
    #   tensor.sym_stride(dim)
    #
    # Krok wymiaru dim.
    # Wymaga konkretnej wartości SymInt.

    ##
    # :method: output_nr
    # :call-seq:
    #   tensor.output_nr
    #
    # Indeks wyjścia w grafie autograd.

    ##
    # :method: retain_grad
    # :call-seq:
    #   tensor.retain_grad
    #
    # Włącza zachowywanie gradientu wyniku po backward.

    ##
    # :method: retains_grad
    # :call-seq:
    #   tensor.retains_grad
    #
    # Czy wynik zachowuje gradient?

    ##
    # :method: is_leaf
    # :call-seq:
    #   tensor.is_leaf
    #
    # Czy tensor jest liściem grafu autograd?

    ##
    # :method: has_names
    # :call-seq:
    #   tensor.has_names
    #
    # Czy wymiary mają nazwy?

    ##
    # :method: set_requires_grad
    # :call-seq:
    #   tensor.set_requires_grad(enabled)
    #
    # Ustawia śledzenie gradientu i zwraca ten sam obiekt.

    ##
    # :method: is_same
    # :call-seq:
    #   tensor.is_same(other)
    #
    # Czy oba obiekty wskazują ten sam TensorImpl?

    ##
    # :method: is_alias_of
    # :call-seq:
    #   tensor.is_alias_of(other)
    #
    # Czy tensory współdzielą pamięć Storage?

    ##
    # :method: cpu
    # :call-seq:
    #   tensor.cpu
    #
    # Zwraca tensor na CPU.

    ##
    # :method: conj
    # :call-seq:
    #   tensor.conj
    #
    # Zwraca sprzężenie zespolone zgodnie z Tensor::conj.

    ##
    # :method: tensor_data
    # :call-seq:
    #   tensor.tensor_data
    #
    # Widok danych współdzielący licznik wersji.

    ##
    # :method: variable_data
    # :call-seq:
    #   tensor.variable_data
    #
    # Odłączone dane z osobnym licznikiem wersji.

    ##
    # :method: []
    # :call-seq:
    #   tensor[index]
    #
    # Wybiera element pierwszego wymiaru przez liczbę całkowitą lub tensor skalarny.

    # Elementowe at::operator+ dla tensora lub skalara.
    def +(other)
      add(other)
    end

    # Elementowe at::operator- dla tensora lub skalara.
    def -(other)
      sub(other)
    end

    # Elementowe at::operator* dla tensora lub skalara.
    def *(other)
      mul(other)
    end

    # Elementowe at::operator/ dla tensora lub skalara.
    def /(other)
      div(other)
    end

    # Elementowe at::operator% dla tensora lub skalara.
    def %(other)
      remainder(other)
    end

    # Elementowe at::operator& dla tensora lub skalara.
    def &(other)
      bitwise_and(other)
    end

    # Elementowe at::operator| dla tensora lub skalara.
    def |(other)
      bitwise_or(other)
    end

    # Elementowe at::operator^ dla tensora lub skalara.
    def ^(other)
      bitwise_xor(other)
    end

    # Elementowe at::operator< dla tensora lub skalara.
    def <(other)
      lt(other)
    end

    # Elementowe at::operator<= dla tensora lub skalara.
    def <=(other)
      le(other)
    end

    # Elementowe at::operator> dla tensora lub skalara.
    def >(other)
      gt(other)
    end

    # Elementowe at::operator>= dla tensora lub skalara.
    def >=(other)
      ge(other)
    end

    # Zmiana znaku elementów.
    def -@
      neg
    end

    # Negacja bitowa elementów.
    def ~
      bitwise_not
    end
  end
end
