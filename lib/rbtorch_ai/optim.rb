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
    # Wspólne operacje na stanie parametru oraz opcjach.
    class OptimizerParamState
      include TrainingResource

      # Tworzy stan bazowy. Stan algorytmu uzyskasz z Optimizer#state.
      def initialize(handle = nil)
        @handle = handle || TrainingHandle.build(self.class.name.split('::').last, [])
      end

      # Kopiuje stan do odrębnego obiektu C++.
      def clone
        self.class.new(invoke(:clone))
      end

      # Zastępuje stan kopią źródła.
      def assign(other)
        raise TypeError unless other.instance_of?(self.class)

        @handle = other.invoke(:clone)
        self
      end

      # Zapisuje archiwum lub wczytuje je do niezależnej kopii.
      def serialize(path, load: false)
        invoke(load ? :deserialize : :serialize, path)
      end
    end

    # Widok domyślnych opcji lub opcji grupy parametrów.
    class OptimizerOptions < OptimizerParamState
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

      # Przyjmuje listę tensorów lub grup oraz ustawienia algorytmu.
      def initialize(params, *settings)
        groups = normalize_groups(params)
        @handle = TrainingHandle.build(self.class.name.split('::').last, [groups, *settings])
        @lists = groups.map(&:first)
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

      # Zwraca opcje używane do tworzenia nowych grup.
      def defaults
        OptimizerOptions.new(invoke(:options, nil))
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

      # Kopie stanu według tensorów parametrów.
      def state
        handle
        @lists.flatten.each_with_object({}.compare_by_identity) do |param, states|
          snapshot = invoke(:state, param)
          states[param] = OptimizerParamState.new(snapshot) if snapshot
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

      # Zapisuje stan optymalizatora.
      def save(path)
        invoke(:save, path)
      end

      # Odtwarza stan dla zgodnych grup parametrów.
      def load(path)
        invoke(:load, path)
      end

      private

      def group_options(index)
        OptimizerOptions.new(invoke(:options, index))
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

    # Stochastyczny spadek gradientu.
    class SGD < Optimizer
      # Wymaga współczynnika uczenia lr. Opcjonalnie stosuje momentum i korektę Nesterova.
      def initialize(params, lr:, momentum: 0, dampening: 0, weight_decay: 0, nesterov: false)
        super(params, lr, momentum, dampening, weight_decay, nesterov)
      end
    end

    # Adaptacyjna optymalizacja Adam.
    class Adam < Optimizer
      # Konfiguruje średnie ruchome przez parę współczynników betas.
      def initialize(params, lr: 0.001, betas: [0.9, 0.999], eps: 1e-8, weight_decay: 0, amsgrad: false)
        super(params, lr, betas, eps, weight_decay, amsgrad)
      end
    end

    # Adam z oddzielnym zanikiem wag.
    class AdamW < Adam
      # Przyjmuje opcje Adam i niezależny współczynnik zaniku wag.
      def initialize(params, weight_decay: 0.01, **options)
        super
      end
    end

    # Adagrad z akumulacją kwadratów gradientów.
    class Adagrad < Optimizer
      # Ustawia początkową wartość akumulatora i tempo spadku współczynnika uczenia.
      def initialize(params, lr: 0.01, lr_decay: 0, weight_decay: 0, initial_accumulator_value: 0, eps: 1e-10)
        super(params, lr, lr_decay, weight_decay, initial_accumulator_value, eps)
      end
    end

    # RMSprop z opcjonalnym centrowaniem.
    class RMSprop < Optimizer
      # Ustawia wygładzanie alpha, momentum i centrowanie.
      def initialize(params, lr: 0.01, alpha: 0.99, eps: 1e-8, weight_decay: 0, momentum: 0, centered: false)
        super(params, lr, alpha, eps, weight_decay, momentum, centered)
      end
    end

    # L-BFGS. Wywołanie step wymaga bloku.
    class LBFGS < Optimizer
      # Przyjmuje jedną grupę parametrów i rozmiar historii przybliżenia hesjanu.
      def initialize(params, lr: 1, max_iter: 20, max_eval: nil, tolerance_grad: 1e-7,
                     tolerance_change: 1e-9, history_size: 100, line_search_fn: nil)
        super(params, lr, max_iter, max_eval, tolerance_grad, tolerance_change, history_size, line_search_fn)
      end
    end

    # Interfejs harmonogramu współczynnika uczenia.
    class LRScheduler
      include TrainingResource

      # Przesuwa harmonogram o jeden krok.
      def step
        invoke(:schedule)
      end
    end

    # Mnoży współczynnik uczenia przez gamma co step_size kroków.
    class StepLR < LRScheduler
      # Przyjmuje optymalizator, długość okresu i mnożnik.
      def initialize(optimizer, step_size, gamma = 0.1)
        super()
        @handle = TrainingHandle.build(:StepLR, [optimizer.send(:handle), step_size, gamma])
      end
    end

    # Zmniejsza współczynnik uczenia po zatrzymaniu poprawy metryki.
    class ReduceLROnPlateauScheduler < LRScheduler
      # Wybiera poprawę w kierunku :min albo :max oraz próg :rel albo :abs.
      def initialize(optimizer, mode: :min, factor: 0.1, patience: 10, threshold: 1e-4,
                     threshold_mode: :rel, cooldown: 0, min_lr: [], eps: 1e-8, verbose: false)
        super()
        @handle = TrainingHandle.build(:Plateau, [optimizer.send(:handle), mode, factor, patience, threshold,
                                                  threshold_mode, cooldown, min_lr, eps, verbose])
      end

      # Aktualizuje harmonogram na podstawie metryki.
      def step(metric)
        invoke(:schedule, metric)
      end
    end
  end
end
