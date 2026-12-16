# frozen_string_literal: true

require 'timeout'

module RbTorchAI
  module Data
    # Konfiguracja ładowania partii. Limit czasu podaje się w milisekundach.
    class DataLoaderOptions
      # Ustawia rozmiar partii. Domyślnie odczyt odbywa się w wątku wywołującym.
      def initialize(batch_size = 1)
        @batch_size = batch_size
        @workers = 0
        @drop_last = false
        @enforce_ordering = true
      end

      ##
      # :method: batch_size
      #
      # Rozmiar partii. Bez argumentu zwraca wartość, z argumentem ustawia ją i zwraca opcje.

      ##
      # :method: workers
      #
      # Liczba wątków. Bez argumentu zwraca wartość, z argumentem ustawia ją i zwraca opcje.

      ##
      # :method: drop_last
      #
      # Pominięcie ostatniej niepełnej partii. Bez argumentu zwraca wartość, z argumentem ustawia ją i zwraca opcje.

      ##
      # :method: enforce_ordering
      #
      # Kolejność zleceń. Bez argumentu zwraca wartość, z argumentem ustawia ją i zwraca opcje.

      ##
      # :method: timeout
      #
      # Limit w ms. Bez argumentu zwraca wartość, z argumentem ustawia ją i zwraca opcje.

      ##
      # :method: max_jobs
      #
      # Limit zadań. Bez argumentu zwraca wartość, z argumentem ustawia ją i zwraca opcje.

      %i[batch_size workers drop_last enforce_ordering timeout max_jobs].each do |key|
        define_method(key) do |*values|
          return instance_variable_get("@#{key}") if values.empty?
          raise ArgumentError unless values.size == 1

          instance_variable_set("@#{key}", values.first)
          self
        end
        define_method(:"#{key}=") { |value| instance_variable_set("@#{key}", value) }
      end
    end

    # Opcje po uzupełnieniu wartości domyślnych (FullDataLoaderOptions): max_jobs = 2 * workers,
    # gdy nie podano limitu. Zwraca je DataLoaderBase#options; obiekt jest zamrożony.
    class FullDataLoaderOptions
      FIELDS = %i[batch_size workers max_jobs timeout enforce_ordering drop_last].freeze
      attr_reader(*FIELDS)

      # Kopiuje DataLoaderOptions.
      def initialize(options)
        @batch_size = options.batch_size
        @workers = options.workers
        @max_jobs = options.max_jobs || (2 * options.workers)
        @timeout = options.timeout
        @enforce_ordering = options.enforce_ordering
        @drop_last = options.drop_last
        freeze
      end

      # Hash pól.
      def to_h
        FIELDS.to_h { |key| [key, public_send(key)] }
      end
    end

    # Iterator jednokierunkowy. nil oznacza koniec danych.
    class Iterator
      # Pobiera pierwszą partię z bloku. Bez bloku tworzy wartownika.
      def initialize(&source)
        @source = source
        @current = source&.call
      end

      # Zwraca bieżącą partię.
      def get
        raise StopIteration if @current.nil?

        @current
      end
      alias deref get

      # Przechodzi do kolejnej partii.
      def increment
        get
        @current = @source.call
        self
      end

      # Porównuje pozycję z wartownikiem końca.
      def ==(other)
        equal?(other) || (other.is_a?(Iterator) && @current.nil? && other.current.nil?)
      end

      protected

      # Bieżąca partia lub nil po zakończeniu iteracji.
      attr_reader :current
    end

    # Ograniczona kolejka odczytów Ruby. Zadania otrzymują kolejne numery.
    class Workers
      # Uruchamia wątki wykonujące blok odczytu.
      def initialize(options, &read)
        @options = options
        @jobs = Queue.new
        @results = Queue.new
        @waiting = {}
        @sent = @received = 0
        @threads = Array.new(options.workers) { Thread.new { work(read) } }
      end

      # Zapełnia kolejkę i zwraca jedną partię.
      def fetch
        while @sent - @received < @options.max_jobs
          request = yield
          break unless request

          @jobs << [@sent, request]
          @sent += 1
        end
        return if @sent == @received

        Timeout.timeout(@options.timeout&.fdiv(1000)) { receive }
      end

      # Odrzuca oczekujące zadania i czeka na zakończenie odczytów.
      def join
        @jobs.clear
        @jobs.close
        @threads.each(&:join)
      end

      private

      def work(read)
        while (job = @jobs.pop)
          id, request = job
          begin
            @results << [id, read.call(request), nil]
          rescue StandardError, NotImplementedError => e
            @results << [id, nil, e]
          end
        end
      end

      def receive
        until @waiting.key?(@received)
          id, batch, error = @results.pop
          raise error if error

          @waiting[@options.enforce_ordering ? id : @received] = batch
        end
        @received += 1
        @waiting.delete(@received - 1)
      end
    end
    private_constant :Workers

    # Zarządza iteracją i cyklem życia wątków.
    class DataLoaderBase
      # Niezmienna konfiguracja ładowania.
      attr_reader :options

      # Zachowuje zbiór i niezmienną kopię opcji.
      def initialize(dataset, options)
        @dataset = dataset
        @options = FullDataLoaderOptions.new(options.is_a?(Integer) ? DataLoaderOptions.new(options) : options)
        validate
      end

      # Zaczyna nową epokę i zwraca iterator.
      def begin
        join
        reset
        @active = Object.new
        token = @active
        @pool = Workers.new(options) { |request| @dataset.get_batch(request) } if options.workers.positive?
        Iterator.new { next_batch(token) }
      end

      # Wartownik końca epoki.
      def end
        Iterator.new
      end

      # Kończy pracę wątków i unieważnia iterator.
      def join
        @active = nil
        @pool&.join
        @pool = nil
      end
      alias close join

      # Kopiuje konfigurację po zatrzymaniu pracowników.
      def assign(other)
        raise TypeError unless other.instance_of?(self.class)

        join
        other.join
        other.instance_variables.each { |key| instance_variable_set(key, other.instance_variable_get(key)) }
        self
      end

      private

      def validate
        options = @options
        raise ArgumentError unless options.batch_size.positive?
        raise ArgumentError if options.workers.negative?
        raise ArgumentError if options.workers.positive? && !options.max_jobs.positive?
        raise ArgumentError if options.timeout&.negative?
      end

      def next_batch(token)
        raise IOError, 'inactive iterator' unless @active.equal?(token)

        result = @pool ? @pool.fetch { request } : read
        join if result.nil?
        result
      rescue StandardError, NotImplementedError
        join if @active.equal?(token)
        raise
      end

      def read
        batch = request
        @dataset.get_batch(batch) if batch
      end
    end

    # Źródło indeksowane przez sampler.
    class StatelessDataLoader < DataLoaderBase
      # Pobiera żądania z samplera. Opcje można zastąpić rozmiarem partii.
      def initialize(dataset, sampler, options = DataLoaderOptions.new)
        super(dataset, options)
        @sampler = sampler
      end

      private

      def reset
        @sampler.reset
      end

      def request
        batch = @sampler.next(options.batch_size)
        size = batch.is_a?(Integer) ? batch : batch&.size
        batch unless options.drop_last && size && size < options.batch_size
      end
    end

    # Źródło samodzielnie wybierające kolejną partię.
    class StatefulDataLoader < DataLoaderBase
      # Przekazuje zbiorowi rozmiar żądanej partii.
      def initialize(dataset, options = DataLoaderOptions.new)
        super
      end

      private

      def reset
        @dataset.reset
      end

      def request
        options.batch_size
      end
    end
  end
end
