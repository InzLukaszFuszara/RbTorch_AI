# frozen_string_literal: true

module RbTorchAI
  module Data
    # Adaptery zbiorów danych.
    module Datasets
      # Bazowy interfejs odczytu partii.
      class BatchDataset
        # Pobiera partię wskazaną żądaniem samplera.
        def get_batch(request)
          raise NotImplementedError
        end

        # Nieznana liczba próbek jest reprezentowana przez nil.
        def size
          nil
        end

        # Tworzy leniwy widok z przekształceniem.
        def map(transform)
          MapDataset.new(self, transform)
        end

        # Zwalnia zasoby implementacji zbioru.
        def close
          @closed = true
        end
      end

      # Zbiór indeksowany.
      class Dataset < BatchDataset
        # Pobiera próbkę.
        def get(index)
          raise NotImplementedError
        end

        # Pobiera próbki w kolejności indeksów.
        def get_batch(indices)
          indices.map { |index| get(index) }
        end
      end

      # Zbiór MNIST z rozpakowanych plików IDX.
      class MNIST < Dataset
        include TrainingResource

        # Ładuje rozpakowane pliki IDX w trybie :train lub :test.
        def initialize(root, mode = :train)
          super()
          @handle = TrainingHandle.build(:MNIST, [root, mode])
        end

        # Pobiera obraz i etykietę.
        def get(index)
          raise IndexError unless (0...size).cover?(index)

          Example.new(images.select(0, index), targets.select(0, index))
        end

        # Liczba przykładów.
        def size
          invoke(:size)
        end

        # Tensor obrazów.
        def images
          invoke(:images)
        end

        # Tensor etykiet.
        def targets
          invoke(:targets)
        end

        # Informuje, czy załadowano dane treningowe.
        def is_train # rubocop:disable Naming/PredicatePrefix
          invoke(:is_train)
        end
      end

      # Widok przekształcający partie.
      class MapDataset < BatchDataset
        # Źródło i przekształcenie partii.
        attr_reader :dataset, :transform

        # Wiąże źródło z przekształceniem partii.
        def initialize(dataset, transform)
          super()
          @dataset = dataset
          @transform = transform
        end

        # Zachowuje nil oznaczające koniec danych.
        def get_batch(request)
          batch = dataset.get_batch(request)
          transform.apply_batch(batch) unless batch.nil?
        end

        # Rozmiar źródła.
        def size
          dataset.size
        end

        # Rozpoczyna nową epokę zbioru stanowego.
        def reset
          dataset.reset
        end
      end

      # Współdzielony dostęp do jednego zbioru.
      class SharedBatchDataset < BatchDataset
        # Współdzielony zbiór.
        attr_reader :get
        alias deref get

        # Przechowuje odwołanie do zbioru bez kopiowania próbek.
        def initialize(dataset)
          super()
          @get = dataset
        end

        # Odczytuje partię ze wspólnego źródła.
        def get_batch(request)
          get.get_batch(request)
        end

        # Rozmiar wspólnego źródła.
        def size
          get.size
        end

        # Resetuje współdzielone źródło.
        def reset
          get.reset
        end
      end

      # Interfejs zbioru z własną pozycją odczytu.
      class StatefulDataset < BatchDataset
        # Zaczyna epokę.
        def reset
          raise NotImplementedError
        end

        # Zapisuje pozycję.
        def save(path)
          raise NotImplementedError
        end

        # Przywraca pozycję.
        def load(path)
          raise NotImplementedError
        end
      end

      # Interfejs źródła fragmentów zbioru.
      class ChunkDataReader
        # Liczba fragmentów.
        def chunk_count
          raise NotImplementedError
        end

        # Odczytuje fragment według indeksu.
        def read_chunk(index)
          raise NotImplementedError
        end

        # Rozpoczyna odczyt od początku.
        def reset
          raise NotImplementedError
        end

        # Zamyka źródło.
        def close
          @closed = true
        end
      end

      # Synchroniczny odczyt fragmentów z dwoma samplerami.
      class ChunkDataset < StatefulDataset
        # Sampler ustalający kolejność fragmentów.
        attr_reader :chunk_sampler

        # Wybiera fragmenty i próbki osobnymi samplerami. Blok modyfikuje fragment przed losowaniem.
        def initialize(reader, chunk_sampler, example_sampler, &preprocess)
          super()
          @reader = reader
          @chunk_sampler = chunk_sampler
          @examples = example_sampler
          @preprocess = preprocess
          @buffer = []
        end

        # Czyści bufor i zaczyna epokę lub wznawia zapisany odczyt.
        def reset
          @buffer.clear
          unless @resume
            @reader.reset
            chunk_sampler.reset(@reader.chunk_count)
          end
          @resume = false
        end

        # Łączy próbki z kolejnych fragmentów.
        def get_batch(size)
          raise ArgumentError unless size.positive?

          while @buffer.size < size
            indices = chunk_sampler.next(1)
            break unless indices

            append_chunk(indices.first)
          end
          @buffer.shift(size) unless @buffer.empty?
        end

        # Zapisuje pozycję samplera fragmentów.
        def save(path)
          chunk_sampler.save(path)
        end

        # Wznawia od następnego fragmentu.
        def load(path)
          chunk_sampler.load(path)
          @resume = true
          @buffer.clear
        end

        # Zwalnia bufor i zamyka czytnik.
        def close
          @buffer.clear
          @reader.close
          super
        end

        private

        def append_chunk(index)
          data = @reader.read_chunk(index)
          @preprocess&.call(data)
          return if data.empty?

          @examples.reset(data.size)
          @buffer.concat(data.values_at(*@examples.next(data.size)))
        end
      end
    end
  end
end
