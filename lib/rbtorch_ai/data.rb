# frozen_string_literal: true

require_relative 'datasets'
require_relative 'loader'

module RbTorchAI
  # Zbiory danych i przekształcenia frontendu C++.
  module Data
    # Przykład wejściowy z etykietą (torch::data::Example<Data, Target>).
    Example = Struct.new(:data, :target)

    # Przykład bez etykiety (Example<Tensor, NoTarget>); #data odpowiada konwersji na Data&.
    TensorExample = Struct.new(:data)

    # Wyjątek wątku roboczego (torch::data::WorkerException). DataLoader przekazuje oryginalny wyjątek;
    # ChunkDataset zgłasza WorkerException jak LibTorch, z oryginałem w original_exception i cause.
    class WorkerException < StandardError
      # Oryginalny wyjątek wątku.
      attr_reader :original_exception

      # Komunikat jak what() w C++.
      def initialize(original)
        @original_exception = original
        super("Caught exception in DataLoader worker thread. Original message: #{original.message}")
      end
    end

    # Tworzy DataLoader jak torch::data::make_data_loader. Z samplerem (klasa albo obiekt) lub bez niego
    # dla zbioru bezstanowego (domyślnie RandomSampler o rozmiarze zbioru) tworzy StatelessDataLoader;
    # dla Datasets::StatefulDataset tworzy StatefulDataLoader. options to DataLoaderOptions albo batch_size.
    def self.make_data_loader(dataset, sampler = nil, options = nil)
      unless options || sampler.nil? || sampler_like?(sampler)
        options = sampler
        sampler = nil
      end
      options ||= DataLoaderOptions.new
      return StatefulDataLoader.new(dataset, options) if stateful?(dataset)

      StatelessDataLoader.new(dataset, build_sampler(sampler || Samplers::RandomSampler, dataset), options)
    end

    def self.build_sampler(sampler, dataset)
      return sampler unless sampler.is_a?(Class)

      size = dataset.size or raise ArgumentError, 'Expected the dataset to be sized in order to construct the Sampler'
      sampler.new(size)
    end

    def self.stateful?(dataset)
      dataset = dataset.get if dataset.is_a?(Datasets::SharedBatchDataset)
      dataset.is_a?(Datasets::StatefulDataset)
    end

    def self.sampler_like?(value)
      value.is_a?(Samplers::Sampler) || (value.is_a?(Class) && value <= Samplers::Sampler)
    end
    private_class_method :sampler_like?, :stateful?, :build_sampler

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

        # Wczytuje stan samplera z Serialize::InputArchive albo pliku.
        def load(target)
          invoke(:load, target)
        end
      end

      # Żądanie partii o własnym rozmiarze (samplers::CustomBatchRequest). Podklasa definiuje size.
      class CustomBatchRequest
        # Liczba przykładów w żądaniu.
        def size
          raise NotImplementedError
        end

        # Zwalnia zasoby żądania (destruktor C++).
        def close; end
      end

      # Rozmiar partii zwracany przez StreamSampler#next (samplers::BatchSize). Porównuje się z Integer
      # i konwertuje przez to_i/to_int jak operator size_t.
      class BatchSize < CustomBatchRequest
        include Comparable

        # Liczba przykładów.
        attr_reader :size
        alias to_i size
        alias to_int size

        # Przyjmuje nieujemną liczbę przykładów.
        def initialize(size)
          super()
          raise ArgumentError, 'negative batch size' if size.negative?

          @size = Integer(size)
        end

        # Porównanie z BatchSize albo Integer.
        def <=>(other)
          size <=> (other.is_a?(BatchSize) ? other.size : other)
        end

        # Równe rozmiary dają ten sam klucz Hash.
        def hash
          size.hash
        end
        alias eql? ==

        # Tekst jak Integer.
        def inspect
          "#<BatchSize #{size}>"
        end

        # Pozwala na Integer == BatchSize i działania arytmetyczne.
        def coerce(other)
          [other, size]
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

      # Zwraca liczebność kolejnej partii (BatchSize).
      class StreamSampler < Sampler
        # Ustala liczbę próbek w epoce.
        def initialize(epoch_size) # rubocop:disable Lint/UselessMethodDefinition, Style/RedundantInitialize
          super
        end

        # BatchSize kolejnej partii albo nil po końcu epoki.
        def next(batch_size)
          size = super
          size && BatchSize.new(size)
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
        # Zachowuje etykietę (TensorExample pozostaje bez etykiety).
        def apply(example)
          return TensorExample.new(call(example.data)) if example.is_a?(TensorExample)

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

      # Łączy partię przykładów w jeden przykład (transforms::Stack) przez torch::stack w LibTorch.
      # Partia Example daje Example z danymi i etykietami, partia TensorExample daje TensorExample.
      class Stack < BatchTransform
        # Zwraca złączony przykład.
        def apply_batch(batch)
          raise ArgumentError, 'empty batch' if batch.empty?
          return TensorExample.new(TrainingHandle.stack(batch.map(&:data), nil)) if batch.first.is_a?(TensorExample)

          Example.new(*TrainingHandle.stack(batch.map(&:data), batch.map(&:target)))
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
