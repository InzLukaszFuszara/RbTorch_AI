# frozen_string_literal: true

# Wyrażenia Ruby dla wierszy tools/training_reference.cpp (etap 1.7, torch::optim i torch::data).
# Błąd daje [:error, pierwsza linia komunikatu], jak w programie C++. Tensory są płaskimi
# tablicami Float, obiekty opcji i stanu listą par [pole, wartość] w kolejności nagłówka.
module TrainingApiCases
  T = RbTorchAI
  O = T::Optim
  D = T::Data
  S = D::Samplers
  DS = D::Datasets

  def self.values(tensor)
    return nil if tensor.nil?

    flat = tensor.detach.to(dtype: :float64).contiguous.reshape([-1])
    (0...flat.numel).map { |i| flat.select(0, i).item }
  end

  def self.norm(value)
    case value
    when T::Tensor then values(value)
    when O::OptimizerParamState then value.to_h.map { |key, item| [key, norm(item)] }
    when Array then value.map { |item| norm(item) }
    else value
    end
  end

  def self.guarded
    yield
  rescue StandardError => e
    [:error, e.message.lines.first.chomp]
  end

  def self.linspace(from, to, count) = T.linspace(from, to, count, dtype: :float64)

  # y = x @ w + b z tymi samymi danymi co Problem w programie C++.
  class Problem
    attr_reader :w, :b

    def initialize
      @w = TrainingApiCases.linspace(-1, 1, 6).reshape([3, 2]).requires_grad_
      @b = T.tensor([0.5, -0.25], dtype: :float64).requires_grad_
      @x = TrainingApiCases.linspace(-2, 3, 12).reshape([4, 3])
      @y = TrainingApiCases.linspace(1, -1, 8).reshape([4, 2])
    end

    def loss = (@x.matmul(w) + b - @y).pow(2).mean
    def params = [w, b]

    def step(optimizer)
      optimizer.step do
        optimizer.zero_grad
        loss.tap(&:backward)
      end
    end
  end

  def self.training(klass, options)
    problem = Problem.new
    optimizer = klass.new(problem.params, options)
    losses = Array.new(3) { problem.step(optimizer).item }
    [losses, values(problem.w), values(problem.b), norm(optimizer.state.fetch(problem.w))]
  end

  # Zapis do archiwum w pliku i odczyt w nowym obiekcie (operator<< i operator>>).
  def self.round_trip(source, target)
    archive = T::Serialize::OutputArchive.new
    archive << source
    with_file('archive.pt') do |path|
      archive.save_to(path)
      input = T::Serialize::InputArchive.new
      input.load_from(path)
      input >> target
    end
  end

  def self.resume(klass, options)
    problem = Problem.new
    first = klass.new(problem.params, options)
    2.times { problem.step(first) }
    second = klass.new(problem.params, options.clone)
    round_trip(first, second)
    losses = Array.new(2) { problem.step(second).item }
    [losses, values(problem.w), values(problem.b)]
  end

  def self.sampler_run(sampler, batch)
    result = []
    while (indices = sampler.next(batch))
      result << indices
    end
    result
  end

  def self.rows
    T.arange(10, dtype: :float64).unsqueeze(1) * T.tensor([1.0, 10.0], dtype: :float64)
  end

  # Partie jednej epoki przez Iterator (begin, end, !=, get, increment).
  def self.epoch(loader)
    batches = []
    iterator = loader.begin
    while iterator != loader.end
      batches << yield(iterator.get)
      iterator.increment
    end
    batches
  end

  def self.loader_batches(sampler, options)
    dataset = DS::TensorDataset.new(rows).map(D::Transforms::Stack.new)
    loader = D.make_data_loader(dataset, sampler, options)
    epoch(loader) { |batch| values(batch.data) }
  ensure
    loader&.join
  end

  # Czytnik porcji jak SumReader w programie C++.
  class SumReader < DS::ChunkDataReader
    CHUNKS = [[1, 2, 3], [10, 20], [], [100, 200, 300, 400], [7]].freeze

    def read_chunk(index) = CHUNKS.fetch(index).dup
    def chunk_count = CHUNKS.size
    def reset; end
  end

  # Harmonogram Ruby jak Decay w programie C++.
  class Decay < O::LRScheduler
    protected

    # Nazwa metody wirtualnej C++.
    def get_lrs # rubocop:disable Naming/AccessorMethodName
      get_current_lrs.map { |lr| (lr * 0.9) - (0.01 * step_count) }
    end
  end

  def self.with_file(name)
    Dir.mktmpdir { |dir| yield File.join(dir, name) }
  end

  TRAINING = {
    'SGD' => -> { O::SGDOptions.new(0.1).momentum(0.9).nesterov(true).weight_decay(0.01) },
    'SGD_dampening' => -> { O::SGDOptions.new(0.05, momentum: 0.5, dampening: 0.2) },
    'Adam' => -> { O::AdamOptions.new(0.05).betas([0.8, 0.95]).weight_decay(0.1).amsgrad(true) },
    'AdamW' => -> { O::AdamWOptions.new(0.05).amsgrad(true) },
    'Adagrad' => -> { O::AdagradOptions.new(0.2, lr_decay: 0.1, weight_decay: 0.01, initial_accumulator_value: 0.5) },
    'RMSprop' => -> { O::RMSpropOptions.new(0.01).momentum(0.5).centered(true).weight_decay(0.01) },
    'LBFGS' => -> { O::LBFGSOptions.new(0.5).max_iter(4).history_size(3) },
    'LBFGS_strong_wolfe' => -> { O::LBFGSOptions.new(1).max_iter(5).line_search_fn('strong_wolfe') }
  }.freeze

  CASES = {} # rubocop:disable Style/MutableConstant -- wypełniane poniżej, zamrażane na końcu

  %w[Adagrad Adam AdamW LBFGS RMSprop].each do |name|
    CASES["options_#{name}Options"] = -> { norm(O.const_get(:"#{name}Options").new) }
  end
  CASES['options_SGDOptions'] = -> { norm(O::SGDOptions.new(0.1)) }
  CASES['options_setters'] = lambda do
    [O::SGDOptions.new(0.5).momentum(0.9).dampening(0.1).weight_decay(0.01).nesterov(true),
     O::AdamOptions.new(0.01).betas([0.8, 0.88]).eps(1e-6).amsgrad(true),
     O::LBFGSOptions.new(0.5).max_iter(7).max_eval(9).history_size(3).line_search_fn('strong_wolfe')].map { norm(_1) }
  end
  CASES['states_default'] = lambda do
    %w[Adagrad Adam AdamW LBFGS RMSprop SGD].map { |name| norm(O.const_get(:"#{name}ParamState").new) }
  end
  CASES['options_get_set_lr'] = lambda do
    options = O::AdamWOptions.new(0.3)
    before = options.get_lr
    options.set_lr(0.7)
    [before, options.lr]
  end

  TRAINING.each do |name, options|
    klass = O.const_get(name.split('_').first)
    CASES["train_#{name}"] = -> { training(klass, options.call) }
    CASES["resume_#{name}"] = -> { guarded { resume(klass, options.call) } }
  end

  CASES['param_groups'] = lambda do
    problem = Problem.new
    groups = [O::OptimizerParamGroup.new([problem.w]),
              O::OptimizerParamGroup.new([problem.b], O::SGDOptions.new(0.5).momentum(0.5))]
    optimizer = O::SGD.new(groups, O::SGDOptions.new(0.1))
    problem.step(optimizer)
    optimizer.add_param_group(O::OptimizerParamGroup.new([T.ones([2], dtype: :float64).requires_grad_]))
    optimizer.param_groups[0].options.set_lr(0.2)
    problem.step(optimizer)
    [values(problem.w), values(problem.b), optimizer.param_groups.map { _1.options.get_lr }, optimizer.size,
     optimizer.param_groups[1].has_options]
  end
  CASES['state_view'] = lambda do
    problem = Problem.new
    optimizer = O::Adam.new(problem.params, O::AdamOptions.new(0.1))
    problem.step(optimizer)
    state = optimizer.state.fetch(problem.w)
    state.step(10)
    problem.step(optimizer)
    [state.step, values(problem.w)]
  end
  CASES['zero_grad'] = lambda do
    problem = Problem.new
    optimizer = O::SGD.new(problem.params, lr: 0.1)
    problem.loss.backward
    optimizer.zero_grad(false)
    kept = values(problem.w.grad)
    optimizer.zero_grad
    [kept, values(problem.w.grad)]
  end

  CASES['step_lr'] = lambda do
    optimizer = O::SGD.new(Problem.new.params, lr: 1.0)
    scheduler = O::StepLR.new(optimizer, 2, 0.5)
    Array.new(6) do
      scheduler.step
      optimizer.param_groups[0].options.get_lr
    end
  end
  CASES['plateau'] = lambda do
    optimizer = O::Adam.new(Problem.new.params, lr: 1.0)
    scheduler = O::ReduceLROnPlateauScheduler.new(optimizer, mode: :min, factor: 0.5, patience: 1, threshold: 0.1,
                                                             threshold_mode: :rel, cooldown: 1, min_lr: [0.2])
    [5, 4, 4, 4, 4, 4, 3, 3, 3, 3].map do |metric|
      scheduler.step(metric)
      optimizer.param_groups[0].options.get_lr
    end
  end
  CASES['custom_scheduler'] = lambda do
    problem = Problem.new
    groups = [O::OptimizerParamGroup.new([problem.w]), O::OptimizerParamGroup.new([problem.b], O::SGDOptions.new(0.5))]
    optimizer = O::SGD.new(groups, lr: 1.0)
    scheduler = Decay.new(optimizer)
    Array.new(4) do
      scheduler.step
      optimizer.param_groups.map { _1.options.get_lr }
    end.flatten
  end

  CASES['options_serialize'] = lambda do
    with_file('options.pt') do |path|
      archive = T::Serialize::OutputArchive.new
      O::RMSpropOptions.new(0.3).alpha(0.5).centered(true).serialize(archive)
      archive.save_to(path)
      input = T::Serialize::InputArchive.new
      input.load_from(path)
      loaded = O::RMSpropOptions.new
      loaded.serialize(input)
      norm(loaded)
    end
  end
  CASES['state_serialize'] = lambda do
    with_file('state.pt') do |path|
      archive = T::Serialize::OutputArchive.new
      state = O::AdamParamState.new(step: 4, exp_avg: T.tensor([1.5, 2.5], dtype: :float64))
      state.exp_avg_sq = T.tensor([0.25], dtype: :float64)
      state.serialize(archive)
      archive.save_to(path)
      input = T::Serialize::InputArchive.new
      input.load_from(path)
      loaded = O::AdamParamState.new
      loaded.serialize(input)
      norm(loaded)
    end
  end
  CASES['serialize_buffers'] = lambda do
    with_file('buffers.pt') do |path|
      archive = T::Serialize::OutputArchive.new
      buffers = [T.tensor([1.0, 2.0], dtype: :float64), T.tensor([3.0], dtype: :float64)]
      O.serialize(archive, 'buffers', [:buffers, buffers])
      archive.save_to(path)
      input = T::Serialize::InputArchive.new
      input.load_from(path)
      norm(O.serialize(input, 'buffers', :buffers))
    end
  end
  CASES['deque_to_list'] = lambda do
    deque = [T.tensor([1.0], dtype: :float64), T.tensor([2.0, 3.0], dtype: :float64)]
    [O.deque_to_list(deque).size, norm(O.list_to_deque(O.deque_to_list(deque)))]
  end

  CASES['error_nesterov'] = -> { guarded { O::SGD.new(Problem.new.params, O::SGDOptions.new(0.1).nesterov(true)) && nil } }
  CASES['error_negative_lr'] = -> { guarded { O::Adam.new(Problem.new.params, lr: -1) && nil } }
  CASES['error_betas'] = -> { guarded { O::AdamW.new(Problem.new.params, lr: 0.1, betas: [1.5, 0.9]) && nil } }
  CASES['error_lbfgs_groups'] = lambda do
    guarded do
      problem = Problem.new
      O::LBFGS.new([O::OptimizerParamGroup.new([problem.w]), O::OptimizerParamGroup.new([problem.b])]) && nil
    end
  end

  CASES['random_sampler'] = lambda do
    T.manual_seed(7)
    sampler = S::RandomSampler.new(10)
    first = sampler_run(sampler, 4)
    sampler.reset(5)
    [first, sampler_run(sampler, 2), sampler.index]
  end
  CASES['random_sampler_resume'] = lambda do
    T.manual_seed(11)
    sampler = S::RandomSampler.new(9)
    sampler.next(4)
    other = S::RandomSampler.new(3)
    round_trip(sampler, other)
    [sampler_run(sampler, 2), sampler_run(other, 2), other.index]
  end
  CASES['sequential_sampler'] = lambda do
    sampler = S::SequentialSampler.new(7)
    first = sampler_run(sampler, 3)
    sampler.reset(4)
    [first, sampler_run(sampler, 3), sampler.index]
  end
  CASES['distributed_samplers'] = lambda do
    T.manual_seed(3)
    random = S::DistributedRandomSampler.new(10, 3, 1, true)
    epoch0 = sampler_run(random, 2)
    random.set_epoch(1)
    random.reset
    epoch1 = sampler_run(random, 2)
    plain = sampler_run(S::DistributedSequentialSampler.new(10, 3, 2, false), 3)
    duplicated = S::DistributedSequentialSampler.new(10, 3, 0, true)
    [epoch0, epoch1, random.epoch, plain, sampler_run(duplicated, 10), duplicated.index]
  end
  CASES['stream_sampler'] = lambda do
    sampler = S::StreamSampler.new(7)
    sizes = []
    while (batch = sampler.next(3))
      sizes << batch.size
    end
    sampler.reset(2)
    sizes << sampler.next(3).to_i
  end

  CASES['loader_sequential'] = -> { loader_batches(S::SequentialSampler.new(10), D::DataLoaderOptions.new(4)) }
  CASES['loader_drop_last'] = lambda do
    loader_batches(S::SequentialSampler.new(10), D::DataLoaderOptions.new(4).drop_last(true))
  end
  CASES['loader_random'] = lambda do
    T.manual_seed(5)
    loader_batches(S::RandomSampler, D::DataLoaderOptions.new(3))
  end
  CASES['loader_workers'] = lambda do
    loader_batches(S::SequentialSampler.new(10), D::DataLoaderOptions.new(3).workers(2))
  end
  CASES['loader_options'] = lambda do
    full = D::FullDataLoaderOptions.new(D::DataLoaderOptions.new(5).workers(3).drop_last(true))
    [full.batch_size, full.workers, full.max_jobs, full.drop_last, full.enforce_ordering, full.timeout]
  end
  CASES['loader_epochs'] = lambda do
    dataset = DS.map(DS::TensorDataset.new(T.arange(5, dtype: :float64)), D::Transforms::Stack.new)
    loader = D.make_data_loader(dataset, S::SequentialSampler.new(5), D::DataLoaderOptions.new(2))
    Array.new(2) { epoch(loader) { |batch| values(batch.data) } }
  ensure
    loader&.join
  end
  CASES['tensor_dataset'] = lambda do
    dataset = DS::TensorDataset.new([T.tensor([1.0, 2.0], dtype: :float64), T.tensor([3.0, 4.0], dtype: :float64)])
    [dataset.size, values(dataset.get(1).data), dataset.tensor.sizes]
  end
  CASES['stack_examples'] = lambda do
    batch = [D::Example.new(T.tensor([1.0, 2.0], dtype: :float64), T.tensor(1.0, dtype: :float64)),
             D::Example.new(T.tensor([3.0, 4.0], dtype: :float64), T.tensor(2.0, dtype: :float64))]
    stacked = D::Transforms::Stack.new.apply_batch(batch)
    [values(stacked.data), stacked.data.sizes, values(stacked.target)]
  end
  CASES['normalize'] = lambda do
    values(D::Transforms::Normalize.new([0.5, 1.0], [2.0, 4.0]).call(T.arange(8, dtype: :float64).reshape([2, 2, 2])))
  end

  CASES['chunk_dataset'] = lambda do
    T.manual_seed(13)
    dataset = DS::ChunkDataset.new(SumReader.new, S::RandomSampler.new(0), S::RandomSampler.new(0),
                                   DS::ChunkDatasetOptions.new(1, 3, 2048, 2))
    dataset.reset
    batches = []
    while (batch = dataset.get_batch)
      batches << batch
    end
    batches
  ensure
    dataset&.close
  end
  CASES['chunk_dataset_sequential'] = lambda do
    dataset = DS.make_shared_dataset(DS::ChunkDataset, SumReader.new, S::SequentialSampler.new(0),
                                     S::SequentialSampler.new(0), DS::ChunkDatasetOptions.new(1, 4))
    loader = D.make_data_loader(dataset, D::DataLoaderOptions.new(4))
    epoch(loader, &:itself)
  ensure
    loader&.join
    dataset&.get&.close
  end
  CASES['chunk_options_error'] = -> { guarded { DS::ChunkDatasetOptions.new(1, 4, 2) && nil } }
  CASES['chunk_batch_size_error'] = lambda do
    dataset = DS::ChunkDataset.new(SumReader.new, S::RandomSampler.new(0), S::RandomSampler.new(0),
                                   DS::ChunkDatasetOptions.new(1, 3))
    guarded do
      dataset.reset
      dataset.get_batch(2) && nil
    end
  ensure
    dataset&.close
  end
  CASES.freeze
end
