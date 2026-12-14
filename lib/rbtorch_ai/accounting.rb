# frozen_string_literal: true

module RbTorchAI
  # Statystyki, typy i funkcje pomocnicze c10.
  module C10
    # Zwraca wartość opcjonalną. Tylko dla nil oblicza wartość z bloku.
    def self.value_or_else(value)
      value.nil? ? yield : value
    end

    # Stosuje blok do każdego elementu w kolejności wejściowej.
    def self.fmap(items, &block)
      raise ArgumentError unless block

      items.map(&block)
    end

    ##
    # :singleton-method: add_overflows
    #
    # Dwa uint64. Zwraca [przepełnienie, suma modulo 2**64].

    ##
    # :singleton-method: mul_overflows
    #
    # Zwraca [przepełnienie, iloczyn]. Trzeci argument true wybiera int64 zamiast uint64.

    ##
    # :singleton-method: safe_multiplies_u64
    #
    # Przyjmuje tablicę uint64 i opcjonalnie indeksy początku i końca (wyłącznego).
    # Zwraca [przepełnienie, iloczyn].

    # Deskryptor typu TorchScript.
    class Type
      ##
      # :method: is_subtype_of_ext
      #
      # Sprawdza podtyp. Do opcjonalnego napisu dopisuje wyjaśnienie LibTorch.
    end

    # Zbiór bitów o stałej pojemności.
    class Bitset
      ##
      # :method: !=
      #
      # Porównuje zawartość obu zbiorów.
    end

    # Statystyki lokalne niezależne od globalnego alokatora.
    module CachingAllocator
      ##
      # :singleton-method: format_size
      #
      # Formatuje rozmiar w bajtach według reguł LibTorch.

      ##
      # :singleton-method: for_each_selected_stat_type
      #
      # Przekazuje do bloku indeksy zaznaczone w tablicy trzech flag.

      # Licznik alokacji.
      class Stat
        ##
        # :singleton-method: new
        #
        # Tworzy wyzerowany licznik.

        ##
        # :method: increase
        #
        # Dodaje pomiar.

        ##
        # :method: reset_accumulated
        #
        # Zeruje sumy i liczbę pomiarów.

        ##
        # :method: reset_peak
        #
        # Resetuje wartości skrajne.

        ##
        # :method: current
        #
        # Bieżąca wartość.

        ##
        # :method: peak
        #
        # Szczyt.

        ##
        # :method: allocated
        #
        # Suma przyrostów.

        ##
        # :method: freed
        #
        # Suma spadków.

        ##
        # :method: decrease
        #
        # Zmniejsza licznik o podaną wartość.
      end

      # Statystyki czasu.
      class DurationStat
        ##
        # :singleton-method: new
        #
        # Tworzy wyzerowany licznik.

        ##
        # :method: increase
        #
        # Dodaje pomiar.

        ##
        # :method: reset_accumulated
        #
        # Zeruje sumy i liczbę pomiarów.

        ##
        # :method: reset_peak
        #
        # Resetuje wartości skrajne.

        ##
        # :method: total
        #
        # Suma czasów.

        ##
        # :method: count
        #
        # Liczba pomiarów.

        ##
        # :method: min
        #
        # Najkrótszy czas.

        ##
        # :method: max
        #
        # Najdłuższy czas.
      end
    end

    # Obliczenia CRC64.
    module Util
      ##
      # :singleton-method: crc64
      #
      # Oblicza CRC64 napisu lub podanej liczby początkowych bajtów.

      # Suma kontrolna uint64.
      class Crc64T
        ##
        # :singleton-method: new
        #
        # Przyjmuje sumę kontrolną uint64.

        ##
        # :method: checksum
        #
        # Zwraca wartość liczbową.
      end
    end

    # Odczyt zmiennych środowiska i błędów systemowych.
    module Utils
      ##
      # :singleton-method: get_env
      #
      # Zwraca napis lub nil.

      ##
      # :singleton-method: has_env
      #
      # Sprawdza obecność zmiennej.

      ##
      # :singleton-method: check_env
      #
      # Dla 1 zwraca true, dla 0 false, w pozostałych przypadkach nil.

      ##
      # :singleton-method: str_error
      #
      # Zwraca opis kodu errno.
    end
  end
end
