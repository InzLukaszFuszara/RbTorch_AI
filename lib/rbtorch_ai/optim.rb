# frozen_string_literal: true

module RbTorchAI
  private_constant :TrainingHandle

  # Obsługa uchwytu przechowującego obiekt LibTorch.
  module TrainingResource
    # Zwalnia odwołanie Ruby. Inne widoki zachowują własność obiektu.
    def close
      @handle = nil
    end

    protected

    # Zwraca otwarty uchwyt LibTorch.
    def handle
      @handle || raise(IOError, 'closed LibTorch object')
    end

    # Przekazuje argumenty do rozszerzenia C++.
    def invoke(operation, *args)
      handle.invoke(operation, args)
    end
  end
  private_constant :TrainingResource

  # Algorytmy optymalizacji parametrów i harmonogramy LibTorch.
  module Optim
    # Wspólne operacje na stanie parametru oraz opcjach. Klasy konkretne (AdamParamState,
    # AdamOptions, ...) mają pola C++ z optim_options.rb (tools/optim_options.py).
    class OptimizerParamState
      include TrainingResource

      FIELDS = [].freeze

      # Opakowuje uchwyt C++ w klasę Ruby odpowiadającą jego typowi C++.
      def self.wrap(handle)
        object = Optim.const_get(handle.invoke(:kind, [])).allocate
        object.instance_variable_set(:@handle, handle)
        object
      end

      # Definiuje getter, setter łańcuchowy i <tt>pole=</tt> dla FIELDS.
      def self.define_fields
        self::FIELDS.each do |name|
          define_method(name) do |*value|
            raise ArgumentError, "wrong number of arguments (given #{value.size}, expected 0..1)" if value.size > 1

            result = invoke(:field, name, *value)
            value.empty? ? result : self
          end
          define_method(:"#{name}=") { |value| invoke(:field, name, value) }
        end
      end
      private_class_method :define_fields

      # Tworzy niezależny stan z wartościami domyślnymi C++; słowa kluczowe ustawiają pola.
      def initialize(**fields)
        @handle = TrainingHandle.build(self.class.name.split('::').last, [])
        fields.each { |name, value| public_send(name, value) }
      end

      # Nazwy pól C++ w kolejności deklaracji.
      def fields
        self.class::FIELDS
      end

      # Hash pól i wartości.
      def to_h
        fields.to_h { |name| [name, public_send(name)] }
      end

      # Kopiuje obiekt do odrębnego obiektu C++ (clone).
      def clone
        self.class.wrap(invoke(:clone))
      end
      alias dup clone

      # Zastępuje obiekt kopią źródła. Widok staje się niezależną kopią.
      def assign(other)
        raise TypeError unless other.instance_of?(self.class)

        @handle = other.invoke(:clone)
        self
      end

      # serialize(InputArchive) wczytuje, serialize(OutputArchive) zapisuje pola.
      # Ścieżka pliku: zapis albo odczyt (load: true).
      def serialize(target, load: false)
        load ||= target.is_a?(Serialize::InputArchive)
        invoke(load ? :deserialize : :serialize, target)
        nil
      end
    end

    # Opcje optymalizatora. Obiekt z Optimizer#defaults lub OptimizerParamGroup#options jest widokiem:
    # zmiana pola zmienia optymalizator jak referencja C++.
    class OptimizerOptions < OptimizerParamState
      # Tworzy opcje konkretnego algorytmu (lr = nil oznacza wartość domyślną C++).
      # Uchwyt C++ zależy od klasy, więc konstruktor bazowy nie jest wywoływany.
      def initialize(lr = nil, **fields) # rubocop:disable Lint/MissingSuper
        @handle = TrainingHandle.build(self.class.name.split('::').last, [lr].compact)
        fields.each { |name, value| public_send(name, value) }
      end

      # Zwraca bieżący współczynnik uczenia.
      def get_lr # rubocop:disable Naming/AccessorMethodName
        invoke(:get_lr)
      end

      # Aktualizuje współczynnik uczenia.
      def set_lr(value) # rubocop:disable Naming/AccessorMethodName
        invoke(:set_lr, value)
      end
    end

    # Grupa parametrów z opcjonalnymi ustawieniami algorytmu.
    class OptimizerParamGroup
      # Lista tensorów i opcje grupy.
      attr_reader :params, :options

      # Kopiuje listę odwołań do tensorów. Opcje można pobrać z Optimizer#defaults.
      def initialize(params, options = nil)
        @params = params.to_a.dup.freeze
        @options = options
      end

      # Informuje, czy grupa ma własne opcje.
      def has_options # rubocop:disable Naming/PredicateMethod, Naming/PredicatePrefix
        !options.nil?
      end

      # Zmienia opcje grupy.
      def set_options(value) # rubocop:disable Naming/AccessorMethodName
        @options = @replace ? @replace.call(value) : value
      end

      # Kopiuje listę parametrów i opcje niezależnej grupy.
      def assign(other)
        raise ArgumentError, 'attached group' if @replace

        initialize(other.params, other.options&.clone)
        self
      end

      # Zwalnia odwołania do parametrów i opcji.
      def close
        @params = @options = @replace = nil
      end

      protected

      # Funkcja aktualizująca opcje w LibTorch.
      attr_writer :replace
    end

    # Wspólny interfejs. Utwórz konkretny optymalizator, np. SGD.
    class Optimizer
      include TrainingResource

      ALGORITHMS = %i[SGD Adam AdamW Adagrad RMSprop LBFGS].freeze

      # Przyjmuje listę tensorów lub grup oraz obiekt opcji algorytmu (np. SGDOptions).
      def initialize(params, options)
        groups = normalize_groups(params)
        @handle = TrainingHandle.build(algorithm, [groups, options.send(:handle)])
        @lists = groups.map(&:first)
      end

      # Obiekt opcji klasy klass: gotowy obiekt, lr albo słowa kluczowe pól.
      def self.options_for(klass, options, fields)
        return klass.new(fields[:lr], **fields.except(:lr)) if options.nil?
        return klass.new(options, **fields) if options.is_a?(Numeric)
        raise TypeError, "expected #{klass}" unless options.is_a?(klass)
        raise ArgumentError, 'options object and keywords' unless fields.empty?

        options
      end

      # Wykonuje krok. Blok ma obliczyć gradienty i zwrócić tensor straty.
      def step(&closure)
        invoke(:step, closure)
      end

      # Usuwa gradienty lub zeruje ich zawartość.
      def zero_grad(set_to_none = true) # rubocop:disable Style/OptionalBooleanParameter
        invoke(:zero_grad, set_to_none)
      end

      # Parametry pierwszej grupy.
      def parameters
        handle
        @lists.first.dup
      end

      # Liczba parametrów wszystkich grup.
      def size
        invoke(:size)
      end

      # Widok opcji domyślnych (np. SGDOptions) używanych do tworzenia nowych grup.
      def defaults
        OptimizerParamState.wrap(invoke(:options, nil))
      end

      # Zwraca grupy z widokami na aktywne opcje.
      def param_groups
        handle
        @lists.each_with_index.map do |params, index|
          group = OptimizerParamGroup.new(params, group_options(index))
          group.send(:replace=, ->(value) { replace_options(index, value) })
          group
        end
      end

      # Widoki stanu (np. AdamParamState) według tensorów parametrów; zmiana pola zmienia stan C++.
      def state
        handle
        @lists.flatten.each_with_object({}.compare_by_identity) do |param, states|
          view = invoke(:state, param)
          states[param] = OptimizerParamState.wrap(view) if view
        end
      end

      # Dodaje grupę z opcjami zgodnymi z algorytmem.
      def add_param_group(group)
        invoke(:add, group.params, group.options&.send(:handle))
        @lists << group.params
        nil
      end

      # Dodaje parametry do pierwszej grupy.
      def add_parameters(params)
        invoke(:append, params)
        @lists[0] = (@lists.first + params).freeze
        nil
      end

      # Przenosi uchwyt optymalizatora tego samego typu.
      def assign(other)
        raise TypeError unless other.instance_of?(self.class)
        return self if equal?(other)

        @handle = other.handle
        @lists = other.instance_variable_get(:@lists)
        other.close
        self
      end

      # Zapisuje stan optymalizatora do Serialize::OutputArchive albo pliku.
      def save(target)
        invoke(:save, target)
      end

      # Odtwarza stan z Serialize::InputArchive albo pliku dla zgodnych grup parametrów.
      def load(target)
        invoke(:load, target)
      end

      private

      def algorithm
        found = self.class.ancestors.find { |klass| klass.name&.start_with?('RbTorchAI::Optim::') && ALGORITHMS.include?(klass.name.split('::').last.to_sym) }
        raise NotImplementedError, 'use a concrete optimizer (SGD, Adam, ...)' unless found

        found.name.split('::').last
      end

      def group_options(index)
        OptimizerParamState.wrap(invoke(:options, index))
      end

      def replace_options(index, options)
        invoke(:replace, index, options.send(:handle))
        group_options(index)
      end

      def normalize_groups(params)
        list = params.to_a
        return [[list.dup.freeze, nil]] unless list.first.is_a?(OptimizerParamGroup)

        list.map { |group| [group.params, group.options&.send(:handle)] }
      end
    end

    require_relative 'optim_options'

    # Algorytmy LibTorch. Konstruktor przyjmuje parametry (Array tensorów albo grup) oraz obiekt opcji
    # (np. <tt>SGD.new(params, SGDOptions.new(0.1).momentum(0.9))</tt>), współczynnik lr albo słowa
    # kluczowe pól opcji (<tt>SGD.new(params, lr: 0.1, momentum: 0.9)</tt>). Wartości domyślne pochodzą z C++.
    %i[SGD Adam AdamW Adagrad RMSprop LBFGS].each do |name|
      options = const_get(:"#{name}Options")
      klass = Class.new(Optimizer) do
        define_method(:initialize) do |params, value = nil, **fields|
          super(params, Optimizer.options_for(options, value, fields))
        end
      end
      const_set(name, klass)
    end

    # Interfejs harmonogramu współczynnika uczenia (torch::optim::LRScheduler).
    # Podklasa Ruby definiuje get_lrs zwracające Array współczynników dla każdej grupy.
    class LRScheduler
      include TrainingResource

      # Przyjmuje optymalizator, którego współczynniki zmienia step.
      def initialize(optimizer)
        @handle = TrainingHandle.build(:LRScheduler, [optimizer.send(:handle)])
      end

      # Przesuwa harmonogram o jeden krok i ustawia współczynniki z get_lrs.
      def step
        invoke(:schedule, self)
      end

      protected

      # Współczynniki uczenia dla każdej grupy (wywołuje LRScheduler#step).
      def get_lrs # rubocop:disable Naming/AccessorMethodName
        raise NotImplementedError, "#{self.class} must define get_lrs"
      end

      # Bieżące współczynniki grup optymalizatora.
      def get_current_lrs # rubocop:disable Naming/AccessorMethodName
        invoke(:get_current_lrs)
      end

      # Liczba wykonanych kroków (step_count_ C++).
      def step_count
        invoke(:step_count)
      end
    end

    # Mnoży współczynnik uczenia przez gamma co step_size kroków.
    class StepLR < LRScheduler
      # Przyjmuje optymalizator, długość okresu i mnożnik.
      def initialize(optimizer, step_size, gamma = 0.1) # rubocop:disable Lint/MissingSuper
        @handle = TrainingHandle.build(:StepLR, [optimizer.send(:handle), step_size, gamma])
      end
    end

    # Zmniejsza współczynnik uczenia po zatrzymaniu poprawy metryki.
    class ReduceLROnPlateauScheduler < LRScheduler
      # Wybiera poprawę w kierunku :min albo :max oraz próg :rel albo :abs.
      def initialize(optimizer, mode: :min, factor: 0.1, patience: 10, threshold: 1e-4, # rubocop:disable Lint/MissingSuper
                     threshold_mode: :rel, cooldown: 0, min_lr: [], eps: 1e-8, verbose: false)
        @handle = TrainingHandle.build(:Plateau, [optimizer.send(:handle), mode, factor, patience, threshold,
                                                  threshold_mode, cooldown, min_lr, eps, verbose])
      end

      # Aktualizuje harmonogram na podstawie metryki.
      def step(metric)
        invoke(:schedule, metric)
      end
    end

    # serialize(archive, optimizer) zapisuje lub wczytuje optymalizator. serialize(archive, key, value)
    # zapisuje do OutputArchive Integer (int64_t), <tt>[:int64_list, Array]</tt> (std::vector<int64_t>) albo
    # <tt>[:buffers, Array<Tensor>]</tt>; dla InputArchive trzeci argument to typ (Integer, :int64_list,
    # :buffers), a wynikiem jest odczytana wartość.
    def self.serialize(archive, key, value = nil)
      if key.is_a?(Optimizer)
        archive.is_a?(Serialize::OutputArchive) ? key.save(archive) : key.load(archive)
        return
      end
      kind, value = serialize_kind(archive, value)
      TrainingHandle.serialize(archive, key, kind, value)
    end

    def self.serialize_kind(archive, value)
      return [value == Integer ? :int64 : value, nil] if archive.is_a?(Serialize::InputArchive)
      return [:int64, value] if value.is_a?(Integer)

      value
    end
    private_class_method :serialize_kind

    # std::deque → c10::List (deque_to_list); elementy to tensory.
    def self.deque_to_list(values)
      list = C10::List.new(C10::TensorType.get)
      values.each { |value| list.push_back(value) }
      list
    end

    # c10::List → Array zachowujący kolejność (list_to_deque).
    def self.list_to_deque(list)
      list.vec
    end
  end
end
