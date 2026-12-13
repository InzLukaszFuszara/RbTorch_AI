# frozen_string_literal: true

require_relative 'datasets'
require_relative 'loader'

module RbTorchAI
  # Zbiory danych i przekształcenia frontendu C++.
  module Data
    # Przykład wejściowy z opcjonalną etykietą.
    Example = Struct.new(:data, :target)

    # Natywne strategie wyboru próbek.
    module Samplers
      # Wspólny interfejs samplerów.
      class Sampler
        include TrainingResource

        # Tworzy sampler konkretnego typu w LibTorch.
        def initialize(*args)
          @handle = TrainingHandle.build(self.class.name.split('::').last, args)
        end

        # Zwraca indeksy, rozmiar partii strumienia albo nil.
        def next(batch_size)
          invoke(:next, batch_size)
        end

        # Zaczyna epokę, opcjonalnie zmieniając rozmiar.
        def reset(size = nil)
          invoke(:reset, size)
        end

        # Zapisuje stan samplera.
        def save(path)
          invoke(:save, path)
        end

        # Wczytuje stan samplera.
        def load(path)
          invoke(:load, path)
        end
      end

      # Indeksy w kolejności rosnącej.
      class SequentialSampler < Sampler
        # Rozpoczyna od indeksu zero dla zbioru o podanym rozmiarze.
        def initialize(size) # rubocop:disable Lint/UselessMethodDefinition
          super
        end

        # Bieżąca pozycja w epoce.
        def index
          invoke(:index)
        end
      end

      # Losowa permutacja indeksów.
      class RandomSampler < Sampler
        # Tworzy permutację z indeksami typu :int64 albo :int32.
        def initialize(size, index_dtype = :int64)
          super
        end

        # Bieżąca pozycja w permutacji.
        def index
          invoke(:index)
        end
      end

      # Podział zbioru między repliki.
      class DistributedSampler < Sampler
        # Wybiera replikę rank spośród num_replicas replik.
        def initialize(size, num_replicas = 1, rank = 0, allow_duplicates = true) # rubocop:disable Style/OptionalBooleanParameter
          super
        end

        # Ustawia numer epoki przed reset.
        def set_epoch(value) # rubocop:disable Naming/AccessorMethodName
          invoke(:set_epoch, value)
        end

        # Numer epoki.
        def epoch
          invoke(:epoch)
        end

        # Pozycja samplera.
        def index
          invoke(:index)
        end
      end

      # Losowy podział między repliki.
      class DistributedRandomSampler < DistributedSampler
      end

      # Sekwencyjny podział między repliki.
      class DistributedSequentialSampler < DistributedSampler
      end

      # Zwraca liczebność kolejnej partii.
      class StreamSampler < Sampler
        # Ustala liczbę próbek w epoce.
        def initialize(epoch_size) # rubocop:disable Lint/UselessMethodDefinition, Style/RedundantInitialize
          super
        end
      end
    end

    # Przekształcenia pojedynczych przykładów i partii.
    module Transforms
      # Interfejs przekształcenia partii.
      class BatchTransform
        # Przetwarza partię.
        def apply_batch(batch)
          raise NotImplementedError
        end

        # Zwalnia odwołanie do bloku.
        def close
          @function = nil
        end
      end

      # Przekształcenie pojedynczego elementu.
      class Transform < BatchTransform
        # Przetwarza element.
        def apply(example)
          raise NotImplementedError
        end

        # Stosuje przekształcenie do każdego elementu.
        def apply_batch(batch)
          batch.map { |example| apply(example) }
        end
      end

      # Przetwarza tylko dane wejściowe przykładu.
      class TensorTransform < Transform
        # Zachowuje etykietę.
        def apply(example)
          Example.new(call(example.data), example.target)
        end

        # Zwraca przekształcony tensor.
        def call(tensor)
          raise NotImplementedError
        end
      end

      # Normalizacja kanałów przez LibTorch.
      class Normalize < TensorTransform
        include TrainingResource

        # Przyjmuje średnie i odchylenia kanałów jako liczby lub tablice.
        def initialize(mean, stddev)
          super()
          @handle = TrainingHandle.build(:Normalize, [Array(mean), Array(stddev)])
        end

        # Odejmuje średnią i dzieli przez odchylenie standardowe.
        def call(tensor)
          invoke(:call, tensor)
        end
      end

      # Przyjmuje obiekt wywoływalny albo blok.
      module Function
        # Zachowuje przekazaną funkcję lub blok.
        def initialize(function = nil, &block)
          @function = function || block || raise(ArgumentError, 'missing function')
        end
      end
      private_constant :Function

      # Blok dla pojedynczej próbki.
      class Lambda < Transform
        include Function

        # Wywołuje blok na przykładzie.
        def apply(example)
          @function.call(example)
        end
      end

      # Blok dla całej partii.
      class BatchLambda < BatchTransform
        include Function

        # Wywołuje blok na partii.
        def apply_batch(batch)
          @function.call(batch)
        end
      end

      # Blok dla tensora wejściowego.
      class TensorLambda < TensorTransform
        include Function

        # Wywołuje blok na tensorze.
        def call(tensor)
          @function.call(tensor)
        end
      end
    end
  end
end
