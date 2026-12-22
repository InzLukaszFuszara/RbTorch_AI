# frozen_string_literal: true

module RbTorchAI
  module Data
    # Zbiory z danych Polars. Wczytuje je require 'rbtorch_ai/polars'.
    module Datasets
      # Wybór kolumn cech i etykiety wspólny dla PolarsDataset i PolarsBatches.
      class PolarsSelection # :nodoc:
        OPTIONS = %i[dtype null temporal categorical].freeze

        def initialize(features, label, options)
          @features = features.is_a?(Array) ? features.map(&:to_s) : features.to_s
          raise ArgumentError, 'features: is empty' if @features.empty?
          raise ArgumentError, 'null: :mask does not apply to a dataset' if options[:null] == :mask

          unknown = options.keys - OPTIONS
          raise ArgumentError, "Unknown options: #{unknown.join(', ')}" unless unknown.empty?

          @label = label&.to_s
          @options = options
          @label_options = options.slice(:temporal, :categorical)
        end

        def names
          [*@features, *@label].uniq
        end

        # Tensor cech i tensor etykiet (nil bez etykiety).
        def read(frame)
          features = @features.is_a?(Array) ? frame.select(@features) : frame[@features]
          [RbTorchAI.from_polars(features, **@options),
           @label && RbTorchAI.from_polars(frame[@label], **@label_options)]
        end

        def self.example(features, target)
          target ? Example.new(features, target) : TensorExample.new(features)
        end
      end
      private_constant :PolarsSelection

      # Zbiór z kolumn Polars::DataFrame. Dane są kopiowane do tensorów raz, przy tworzeniu zbioru.
      #
      # Partia jest gotowym Example z tensorami partia × cechy i partia (TensorExample bez etykiety), a nie
      # tablicą przykładów, więc nie potrzebuje Transforms::Stack. Do przekształceń służy Transforms::BatchLambda.
      #
      #   dataset = RbTorchAI::Data::Datasets::PolarsDataset.new(frame, features: %w[a b], label: 'y', dtype: :float32)
      #   loader = RbTorchAI::Data.make_data_loader(dataset, 32)
      class PolarsDataset < Dataset
        # Tensory z danymi; target może być nil.
        attr_reader :features, :target

        # +features+ to tablica nazw kolumn (tensor wiersze × kolumny) albo jedna nazwa (tensor tej kolumny,
        # np. typu Polars::Array). +label+ to nazwa kolumny etykiet, która zachowuje swój typ i nie może mieć braków.
        # Opcje +dtype+ i +null+ dotyczą cech, a +temporal+ i +categorical+ także etykiet (zob. RbTorchAI.from_polars).
        def initialize(frame, features:, label: nil, **options)
          super()
          raise TypeError, "Expected Polars::DataFrame, got #{frame.class}" unless frame.is_a?(Polars::DataFrame)

          @features, @target = PolarsSelection.new(features, label, options).read(frame)
        end

        # Przykład o indeksie index. Tensory są widokami danych zbioru.
        def get(index)
          raise IndexError, "index #{index} outside of 0...#{size}" unless (0...size).cover?(index)

          PolarsSelection.example(features.select(0, index), target&.select(0, index))
        end

        # Partia wierszy o podanych indeksach, skopiowanych przez LibTorch.
        def get_batch(indices)
          rows = RbTorchAI.tensor(indices.to_a, dtype: :int64)
          PolarsSelection.example(features.index_select(0, rows), target&.index_select(0, rows))
        end

        # Liczba przykładów.
        def size
          features.sizes.first
        end
      end

      # Kolejne partie z Polars::LazyFrame, bez wczytania całego wyniku do pamięci. Partie mają postać jak
      # w PolarsDataset i zachowują kolejność wierszy zapytania. Ostatnia może być niepełna.
      #
      #   scan = Polars.scan_parquet('dane.parquet')
      #   batches = RbTorchAI::Data::Datasets::PolarsBatches.new(scan, features: %w[a b], label: 'y', batch_size: 256)
      #   batches.each { |batch| p batch.data.sizes }
      #
      # Działa też z Data.make_data_loader, jeśli rozmiar partii w opcjach jest taki sam.
      # Korzysta z LazyFrame#collect_batches, które polars-df oznacza jako niestabilne. Operacje, których
      # Polars nie wykonuje strumieniowo (np. sort), mogą i tak zebrać dane w pamięci.
      class PolarsBatches < StatefulDataset
        # Najmniejsza liczba wierszy pobieranych naraz z Polars.
        CHUNK_ROWS = 8192
        private_constant :CHUNK_ROWS

        # Rozmiar partii.
        attr_reader :batch_size

        # Opcje kolumn są takie jak w PolarsDataset.
        def initialize(lazy_frame, features:, batch_size:, label: nil, **options)
          super()
          raise TypeError, "Expected Polars::LazyFrame, got #{lazy_frame.class}" unless
            lazy_frame.is_a?(Polars::LazyFrame)
          raise ArgumentError, 'batch_size: must be a positive Integer' unless
            batch_size.is_a?(Integer) && batch_size.positive?

          @selection = PolarsSelection.new(features, label, options)
          @source = lazy_frame.select(@selection.names)
          @batch_size = batch_size
          @start = 0
          @lock = Mutex.new
        end

        # Zaczyna epokę od pierwszego wiersza, a po load od zapisanej pozycji.
        def reset
          @lock.synchronize do
            @position = @start
            @start = 0
            source = @position.zero? ? @source : @source.slice(@position)
            # Tylko silnik streaming oddaje dane w trakcie zapytania; domyślny zbiera najpierw cały wynik.
            @chunks = source.collect_batches(chunk_size: [batch_size, CHUNK_ROWS].max, lazy: true, engine: 'streaming')
            @pending = []
            @finished = false
          end
        end

        # Następna partia albo nil po końcu danych. Rozmiar musi być równy batch_size.
        def get_batch(size = batch_size)
          raise ArgumentError, "Requested batch size #{size}, but the dataset has #{batch_size}" unless
            size == batch_size

          @lock.synchronize do
            raise ArgumentError, 'Call reset before get_batch' unless @chunks

            next_batch
          rescue StandardError
            @chunks = nil
            raise
          end
        end

        # Zaczyna epokę i podaje jej partie. Bez bloku zwraca Enumerator.
        def each
          return to_enum(:each) unless block_given?

          reset
          while (batch = get_batch)
            yield batch
          end
          self
        end

        # Zapisuje do pliku liczbę wierszy podanych w tej epoce.
        def save(path)
          RbTorchAI.save(RbTorchAI.tensor([@lock.synchronize { @position || @start }], dtype: :int64), path)
        end

        # Wczytuje pozycję. Następny reset pomija podane już wiersze, a kolejne zaczynają od początku.
        def load(path)
          position = RbTorchAI.load(path).item
          @lock.synchronize { @start = position }
        end

        # Przerywa odczyt.
        def close
          @lock.synchronize { @chunks = @pending = nil }
          super
        end

        private

        def next_batch
          fill
          pieces = take(batch_size)
          return if pieces.empty?

          features, target = pieces.transpose.map { |parts| join(parts) }
          @position += features.sizes.first
          PolarsSelection.example(features, target)
        end

        # first pobiera jedną porcję i nie zużywa następnych.
        def fill
          rows = @pending.sum { |features, _| features.sizes.first }
          until @finished || rows >= batch_size
            frame = @chunks.first
            break @finished = true unless frame
            next if frame.height.zero?

            @pending << @selection.read(frame)
            rows += frame.height
          end
        end

        def take(rows)
          pieces = []
          while rows.positive? && (part = @pending.shift)
            size = part.first.sizes.first
            @pending.unshift(slice(part, rows, size - rows)) if size > rows
            pieces << slice(part, 0, [rows, size].min)
            rows -= size
          end
          pieces
        end

        def slice(part, start, length)
          part.map { |tensor| tensor&.narrow(0, start, length) }
        end

        def join(parts)
          parts.one? || parts.first.nil? ? parts.first : RbTorchAI.cat(parts, 0)
        end
      end
    end
  end
end
