# frozen_string_literal: true

# Przypadki benchmarków: nazwa → blok, który przygotowuje dane i zwraca Proc jednej operacji.
# Te same nazwy ma program C++ (benchmarks/reference.cpp), jeśli istnieje odpowiednik.
module BenchmarkCases
  T = RbTorchAI
  F = T::Nn::Functional

  # Zbiór w pamięci z pojedynczymi przykładami, składanymi w partie przez Transforms::Stack.
  class Rows < T::Data::Datasets::Dataset
    def initialize(count, width)
      super()
      @data = T.randn([count, width])
      @targets = T.zeros([count, 1])
      @count = count
    end

    def get(index)
      T::Data::Example.new(@data.select(0, index), @targets.select(0, index))
    end

    def size
      @count
    end
  end

  def self.small
    T.randn([2, 3])
  end

  def self.model(width = 16)
    T::Nn::Sequential.new(T::Nn::LinearImpl.new(width, 32), T::Nn::ReLUImpl.new, T::Nn::LinearImpl.new(32, 1))
  end

  # Parametry z gradientem, gotowe do kroku optymalizatora.
  def self.parameters_with_gradient
    parameters = model.parameters
    parameters.each { |item| item.sum.backward }
    parameters
  end

  def self.training_step(width, batch)
    net = model(width)
    optimizer = T::Optim::SGD.new(net.parameters, lr: 1e-3)
    x = T.randn([batch, width])
    y = T.randn([batch, 1])
    lambda do
      optimizer.zero_grad
      F.mse_loss(net.forward(x), y).backward
      optimizer.step
    end
  end

  ALL = {
    # Wywołania operatorów na małych tensorach: czas prawie w całości zużywa warstwa Ruby.
    'add_tensor' => -> { x = small and -> { x.add(x) } },
    'add_scalar' => -> { x = small and -> { x + 1.5 } },
    'mul_module_function' => -> { x = small and -> { T.mul(x, x) } },
    'add_in_place' => -> { x = small and -> { x.add_(x, alpha: 0) } },
    'relu' => -> { x = small and -> { x.relu } },
    'sum_dim_keepdim' => -> { x = small and -> { x.sum([1], true) } },
    'reshape' => -> { x = small and -> { x.reshape([3, 2]) } },
    'select' => -> { x = small and -> { x.select(0, 1) } },
    'transpose' => -> { x = small and -> { x.transpose(0, 1) } },
    'cat_8' => -> { x = Array.new(8) { small } and -> { T.cat(x, 0) } },
    'to_dtype' => -> { x = small and -> { x.to(:float64) } },
    'zeros_kwargs' => -> { -> { T.zeros([2, 3], dtype: :float64) } },
    'matmul_2x2' => -> { x = T.randn([2, 2]) and -> { x.matmul(x) } },
    'item' => -> { x = T.ones([]) and -> { x.item } },
    'sizes' => -> { x = small and -> { x.sizes } },
    'scalar_type' => -> { x = small and -> { x.scalar_type } },
    # Sieci neuronowe.
    'functional_relu' => -> { x = small and -> { F.relu(x) } },
    'linear_forward' => lambda {
      layer = T::Nn::LinearImpl.new(4, 4)
      x = T.randn([1, 4])
      -> { layer.forward(x) }
    },
    'sequential_forward' => lambda {
      net = model
      x = T.randn([32, 16])
      -> { net.forward(x) }
    },
    'parameters' => -> { net = model and -> { net.parameters } },
    'sgd_step' => -> { o = T::Optim::SGD.new(parameters_with_gradient, lr: 1e-3) and -> { o.step } },
    'adam_step' => -> { o = T::Optim::Adam.new(parameters_with_gradient, lr: 1e-3) and -> { o.step } },
    'train_step_small' => -> { training_step(16, 32) },
    'train_step_large' => -> { training_step(1024, 4096) },
    # Dane i pamięć.
    'from_blob_100k' => -> { v = Array.new(100_000, &:to_f) and -> { T.from_blob(v, [100_000]) } },
    'tensor_from_array_100k' => -> { v = Array.new(100_000, &:to_f) and -> { T.tensor(v) } },
    'add_4mb' => -> { x = T.randn([1 << 20]) and -> { x + 1.0 } },
    'add_4mb_tidy' => -> { x = T.randn([1 << 20]) and -> { T.tidy { (x + 1.0) && nil } } },
    'data_loader_epoch_1024' => lambda {
      set = Rows.new(1024, 16).map(T::Data::Transforms::Stack.new)
      options = T::Data::DataLoaderOptions.new(32)
      lambda {
        iterator = T::Data.make_data_loader(set, T::Data::Samplers::SequentialSampler, options).begin
        iterator.increment until iterator == T::Data::Iterator.new
      }
    },
    # Ta sama epoka ze zbioru, który podaje gotowe partie.
    'tensor_dataset_epoch_1024' => lambda {
      set = T::Data::Datasets::TensorDataset.new(T.randn([1024, 16])).map(T::Data::Transforms::Stack.new)
      options = T::Data::DataLoaderOptions.new(32)
      lambda {
        iterator = T::Data.make_data_loader(set, T::Data::Samplers::SequentialSampler, options).begin
        iterator.increment until iterator == T::Data::Iterator.new
      }
    },
    'gc_10k_tensors' => lambda {
      kept = Array.new(10_000) { small }
      lambda {
        GC.start
        kept.size
      }
    }
  }.freeze
end
