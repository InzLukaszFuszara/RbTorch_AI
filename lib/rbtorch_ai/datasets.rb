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

        # Partia złożona od razu w jeden Example albo TensorExample, bez pobierania pojedynczych przykładów, lub nil.
        # MapDataset z Transforms::Stack pyta o nią przed get_batch. Zbiór w pamięci może ją zdefiniować, jeśli wynik
        # jest taki sam jak dla get_batch i Stack; pomaga w tym select_rows. nil oznacza zwykłą drogę.
        def stacked_batch(_request)
          nil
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

        private

        # Wiersze tensorów data i target (lub samego data) o podanych indeksach jako jedna partia albo nil,
        # gdy LibTorch nie wybierze ich w jednym wywołaniu, np. dla indeksu spoza zakresu.
        #
        #   def stacked_batch(indices) = select_rows(indices, @data, @target)
        def select_rows(indices, data, target = nil)
          batch, labels = TrainingHandle.select_rows([data, *target], indices)
          batch && (target ? Example.new(batch, labels) : TensorExample.new(batch))
        end

        # Podklasa, która zmienia odczyt przykładów, nie może ominąć własnych metod.
        def original_reads?(klass)
          method(:get).owner == klass && method(:get_batch).owner == Dataset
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

        # Obrazy i etykiety partii.
        def stacked_batch(indices)
          select_rows(indices, images, targets) if original_reads?(MNIST)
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

        # Zachowuje nil oznaczające koniec danych. Ze Stack najpierw prosi zbiór o gotową partię.
        def get_batch(request)
          ready = dataset.stacked_batch(request) if stack? && dataset.is_a?(BatchDataset)
          return ready if ready

          batch = dataset.get_batch(request)
          transform.apply_batch(batch) unless batch.nil?
        end

        # Normalize działa na całej partii tak samo jak na przykładach o co najmniej trzech wymiarach.
        def stacked_batch(request)
          return unless transform.instance_of?(Transforms::Normalize) && dataset.is_a?(BatchDataset)

          batch = dataset.stacked_batch(request)
          transform.apply(batch) if batch && batch.data.dim > 3
        end

        # Rozmiar źródła.
        def size
          dataset.size
        end

        # Rozpoczyna nową epokę zbioru stanowego.
        def reset
          dataset.reset
        end

        private

        def stack?
          transform.instance_of?(Transforms::Stack)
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

        # Gotowa partia ze wspólnego źródła albo nil.
        def stacked_batch(request)
          get.stacked_batch(request) if get.is_a?(BatchDataset)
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

      # Opcje ChunkDataset (datasets::ChunkDatasetOptions) ze sprawdzeniem wartości jak w C++.
      class ChunkDatasetOptions
        FIELDS = %i[preloader_count batch_size cache_size cross_chunk_shuffle_count].freeze
        CHECKS = [
          [->(o) { o.preloader_count.positive? },
           'Preloader count is 0. At least one preloader needs to be specified.'],
          [->(o) { o.batch_size.positive? }, 'Batch size is 0. A positive batch size needs to be specified.'],
          [->(o) { o.cache_size.positive? }, 'Cache size is 0. A positive cache size needs to be specified.'],
          [->(o) { o.cache_size >= o.batch_size },
           'Cache size is less than batch size. Cache needs to be large enough to hold at least one batch.'],
          [->(o) { o.cross_chunk_shuffle_count.positive? }, 'cross_chunk_shuffle_count needs to be greater than 0.']
        ].freeze
        private_constant :CHECKS

        # Liczba wątków wczytujących, rozmiar partii, pojemność bufora i liczba łączonych porcji.
        def initialize(preloader_count, batch_size, cache_size = 2048, cross_chunk_shuffle_count = 1)
          @preloader_count = preloader_count
          @batch_size = batch_size
          @cache_size = cache_size
          @cross_chunk_shuffle_count = cross_chunk_shuffle_count
          CHECKS.each { |check, message| raise ArgumentError, message unless check.call(self) }
        end

        FIELDS.each do |key|
          # Getter bez argumentu; z argumentem ustawia pole i zwraca self.
          define_method(key) do |*values|
            return instance_variable_get("@#{key}") if values.empty?
            raise ArgumentError unless values.size == 1

            instance_variable_set("@#{key}", Integer(values.first))
            self
          end
          define_method(:"#{key}=") { |value| instance_variable_set("@#{key}", Integer(value)) }
        end

        # Hash pól.
        def to_h
          FIELDS.to_h { |key| [key, public_send(key)] }
        end
      end

      # Bufor partii ChunkDataset (detail::BatchDataBuffer): kolejka partii i wyjątków wątków
      # wczytujących, ograniczona pojemnością cache_size przykładów.
      class BatchDataBuffer
        def initialize(batch_size, example_sampler, capacity)
          @batch_size = batch_size
          @examples = example_sampler
          @capacity = capacity
          @queue = []
          @count = 0
          @stopped = false
          @lock = Mutex.new
          @readable = ConditionVariable.new
          @writable = ConditionVariable.new
        end

        # Czeka na pełną partię albo zatrzymanie; nil po końcu danych.
        def get_batch # rubocop:disable Naming/AccessorMethodName
          @lock.synchronize do
            @readable.wait(@lock) until @count >= @batch_size || @stopped
            return if @queue.empty?

            batch = @queue.shift
            raise WorkerException.new(batch), cause: batch if batch.is_a?(Exception)

            @count -= batch.size
            @writable.broadcast
            batch
          end
        end

        # Dodaje przykłady porcji (w kolejności samplera przykładów) albo wyjątek wątku.
        def add_chunk_data(data)
          @lock.synchronize do
            @writable.wait(@lock) until @count < @capacity || @stopped
            next if @stopped

            data.is_a?(Exception) ? @queue << data : add_examples(data)
            @readable.broadcast
          end
        end

        # Budzi czytelników i piszących; kolejne dodania są pomijane.
        def stop
          @lock.synchronize do
            @stopped = true
            @readable.broadcast
            @writable.broadcast
          end
        end

        private

        def add_examples(data)
          @examples.reset(data.size)
          remaining = data.size
          last = @queue.last
          remaining -= fill(data, last, [remaining, @batch_size - last.size].min) if open_batch?(last)
          while remaining.positive?
            @queue << (batch = [])
            remaining -= fill(data, batch, [remaining, @batch_size].min)
          end
          @count += data.size
        end

        def open_batch?(batch)
          batch.is_a?(Array) && batch.size < @batch_size
        end

        def fill(data, batch, count)
          @examples.next(count).each do |index|
            raise IndexError, 'Index out of range' unless index < data.size

            batch << data[index]
          end
          count
        end
      end
      private_constant :BatchDataBuffer

      # Zbiór czytany porcjami (datasets::ChunkDataset) przez preloader_count wątków Ruby. Porcje z
      # chunk_sampler.next(cross_chunk_shuffle_count) są łączone, przetwarzane blokiem i tasowane
      # samplerem przykładów; bufor mieści cache_size przykładów. Jak w LibTorch 2.8.0 po load
      # kolejne reset nie resetują czytnika ani samplera porcji. Przy jednym wątku kolejność
      # przykładów jest taka jak w C++. Błąd wątku zgłasza get_batch jako WorkerException.
      class ChunkDataset < StatefulDataset
        # Sampler porcji i opcje.
        attr_reader :chunk_sampler, :options

        # Przyjmuje czytnik, sampler porcji, sampler przykładów, ChunkDatasetOptions i blok przetwarzania.
        def initialize(reader, chunk_sampler, example_sampler, options, &preprocess)
          super()
          @reader = reader
          @chunk_sampler = chunk_sampler
          @examples = example_sampler
          @options = options
          @preprocess = preprocess
          @index_lock = Mutex.new
          @threads = []
        end

        # Zatrzymuje wątki, opcjonalnie resetuje czytnik i sampler porcji, uruchamia wątki wczytujące.
        def reset
          stop_workers
          unless @checkpoint
            @reader.reset
            chunk_sampler.reset(@reader.chunk_count)
          end
          @buffer = BatchDataBuffer.new(options.batch_size, @examples, options.cache_size)
          start_workers
        end

        # Partia przykładów (Array) albo nil po końcu danych. Rozmiar musi być równy options.batch_size.
        def get_batch(size = options.batch_size)
          raise ArgumentError, 'Dataset needs to call reset() before calling get_batch().' unless @buffer
          unless size == options.batch_size
            raise ArgumentError, "The requested batch size does not match with the initialized batch size.\n " \
                                 "The requested batch size is #{size}, while the dataset is created with batch size " \
                                 "equal to #{options.batch_size}"
          end

          @buffer.get_batch
        end

        # Zapisuje stan samplera porcji (Serialize::OutputArchive albo plik).
        def save(target)
          @index_lock.synchronize { chunk_sampler.save(target) }
        end

        # Wczytuje stan samplera porcji; następny reset wznawia od zapisanej pozycji.
        def load(target)
          @index_lock.synchronize do
            chunk_sampler.load(target)
            @checkpoint = true
          end
        end

        # Zatrzymuje wątki i zamyka czytnik.
        def close
          stop_workers
          @reader.close
          super
        end

        private

        def start_workers
          @quit = false
          @running = options.preloader_count
          @threads = Array.new(options.preloader_count) { Thread.new { preload } }
        end

        def stop_workers
          @quit = true
          @buffer&.stop
          @threads.each(&:join)
          @threads = []
        end

        def preload
          until @quit
            indices = @index_lock.synchronize { chunk_sampler.next(options.cross_chunk_shuffle_count) }
            break unless indices

            data = read(indices)
            @buffer.add_chunk_data(data) unless data.is_a?(Array) && data.empty?
          end
        ensure
          @buffer.stop if @index_lock.synchronize { (@running -= 1).zero? }
        end

        def read(indices)
          data = indices.flat_map { |index| @reader.read_chunk(index).to_a }
          @preprocess&.call(data)
          data
        rescue StandardError, NotImplementedError => e
          e
        end
      end

      # Zbiór przykładów z jednego tensora (datasets::TensorDataset): Array tensorów jest łączony
      # przez torch::stack. get zwraca TensorExample z wierszem tensora.
      class TensorDataset < Dataset
        include TrainingResource

        # Przyjmuje Tensor albo Array tensorów o tym samym kształcie.
        def initialize(tensors)
          super()
          @handle = TrainingHandle.build(:TensorDataset, [tensors])
        end

        # Przykład o indeksie index.
        def get(index)
          TensorExample.new(invoke(:get, index))
        end

        # Wiersze partii.
        def stacked_batch(indices)
          select_rows(indices, tensor) if original_reads?(TensorDataset)
        end

        # Liczba przykładów (rozmiar pierwszego wymiaru).
        def size
          invoke(:size)
        end

        # Tensor z danymi.
        def tensor
          invoke(:tensor)
        end
      end

      # Tworzy zbiór klasy klass i opakowuje go w SharedBatchDataset (make_shared_dataset).
      def self.make_shared_dataset(klass, ...)
        SharedBatchDataset.new(klass.new(...))
      end

      # MapDataset zbioru i przekształcenia (datasets::map).
      def self.map(dataset, transform)
        MapDataset.new(dataset, transform)
      end
    end
  end
end
