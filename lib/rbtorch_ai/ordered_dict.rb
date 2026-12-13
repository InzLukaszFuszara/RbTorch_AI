# frozen_string_literal: true

module RbTorchAI
  # torch::OrderedDict ze znakowymi kluczami i wartościami Ruby.
  class OrderedDict
    # Kopia wpisu zachowująca referencję do wartości.
    class Item
      # Klucz i powiązana wartość.
      attr_reader :key, :value
      alias deref value
      alias get value

      # Tworzy wpis z pary klucz i wartość.
      def initialize(key, value)
        @key = key
        @value = value
      end

      # Zwraca dwuelementową tablicę.
      def pair
        [key, value]
      end
    end

    # Wyszukuje wartość po kluczu albo wpis po pozycji.
    def [](key)
      return fetch_key(key) unless key.is_a?(Integer)
      raise IndexError, 'negative position' if key.negative?

      Item.new(*pairs.fetch(key))
    end

    # Pierwszy wpis.
    def front
      self[0]
    end

    # Ostatni wpis.
    def back
      Item.new(*pairs.fetch(-1))
    end

    # Wpisy w kolejności dodawania.
    def items
      pairs.map { |key, value| Item.new(key, value) }
    end

    # Klucze w kolejności dodawania.
    def keys
      pairs.map(&:first)
    end

    # Wartości w kolejności dodawania.
    def values
      pairs.map(&:last)
    end

    # Enumerator migawki od pierwszego wpisu.
    def begin
      items.each
    end

    # Wyczerpany enumerator.
    def end
      [].each
    end

    # Porównuje uporządkowane pary.
    def ==(other)
      other.is_a?(OrderedDict) && pairs == other.pairs
    end
  end
end
