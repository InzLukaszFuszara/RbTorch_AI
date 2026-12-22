# frozen_string_literal: true

require 'minitest/autorun'
require 'open3'
require 'rbconfig'
require 'rbtorch_ai'
begin
  require 'rbtorch_ai/numo'
rescue LoadError => e
  raise unless e.message.include?('numo-narray-alt')
end

# Ładowanie gema bez Numo sprawdzane w osobnych procesach.
class NumoLoadingTest < Minitest::Test
  def run_ruby(code)
    paths = $LOAD_PATH.flat_map { |path| ['-I', path] }
    Open3.capture2e(RbConfig.ruby, *paths, '-e', code)
  end

  def test_core_does_not_load_numo
    output, status = run_ruby(<<~RUBY)
      require 'rbtorch_ai'
      p [defined?(Numo), RbTorchAI.respond_to?(:from_numo), RbTorchAI::Tensor.method_defined?(:to_numo)]
    RUBY
    assert status.success?, output
    assert_equal '[nil, false, false]', output.strip
  end

  # Zastępuje require tak, jakby gem Numo nie był zainstalowany.
  MISSING = <<~RUBY
    require 'rbtorch_ai'
    module Kernel
      alias original_require require
      def require(name)
        return original_require(name) unless name == 'numo/narray'

        raise LoadError.new('missing').tap { |error| error.define_singleton_method(:path) { name } }
      end
    end
    begin
      require 'rbtorch_ai/numo'
    rescue LoadError => e
      puts e.message
    end
  RUBY

  def test_missing_gem
    output, status = run_ruby(MISSING)
    assert status.success?, output
    assert_includes output, 'gem install numo-narray-alt'
  end
end

if defined?(Numo::NArray)
  class NumoTest < Minitest::Test
    T = RbTorchAI
    INTEGERS = {
      int8: Numo::Int8, int16: Numo::Int16, int32: Numo::Int32, int64: Numo::Int64,
      uint8: Numo::UInt8, uint16: Numo::UInt16, uint32: Numo::UInt32, uint64: Numo::UInt64
    }.freeze
    TYPES = INTEGERS.merge(
      float32: Numo::SFloat, float64: Numo::DFloat, complex64: Numo::SComplex, complex128: Numo::DComplex,
      bool: Numo::Bit
    ).freeze

    def limits(dtype)
      bits = dtype[/\d+/].to_i
      dtype.start_with?('u') ? [0, (1 << bits) - 1] : [-(1 << (bits - 1)), (1 << (bits - 1)) - 1]
    end

    def assert_round_trip(narray, dtype)
      tensor = T.from_numo(narray)
      assert_equal dtype, tensor.scalar_type
      assert_equal narray.shape, tensor.sizes
      result = tensor.to_numo
      assert_instance_of narray.class, result
      assert_equal narray.shape, result.shape
      assert_equal data(narray), data(result)
    end

    # Bajty zachowują NaN. numo-narray 0.9.2 nie zeruje bitów za końcem Numo::Bit.
    def data(narray)
      narray.is_a?(Numo::Bit) ? narray.to_a : narray.to_binary
    end

    def test_types
      TYPES.each do |dtype, type|
        narray = type.cast([[1, 0, 1], [0, 1, 1]])
        assert_round_trip(narray, dtype)
        assert T.equal(T.tensor([[1, 0, 1], [0, 1, 1]], dtype: dtype), T.from_numo(narray)), dtype
        assert_equal narray.to_a, T.tensor([[1, 0, 1], [0, 1, 1]], dtype: dtype).to_numo.to_a
      end
    end

    def test_integer_limits
      INTEGERS.each { |dtype, type| assert_round_trip(type.cast(limits(dtype)), dtype) }
      assert_equal((1 << 53) + 1, T.from_numo(Numo::Int64[(1 << 53) + 1]).item)
    end

    def test_special_floats
      values = [Float::NAN, Float::INFINITY, -Float::INFINITY, -0.0, Float::MIN, Float::MAX]
      assert_round_trip(Numo::DFloat.cast(values), :float64)
      assert_round_trip(Numo::SFloat.cast(values), :float32)
      # NaN z własnym ładunkiem zachowuje bity.
      assert_round_trip(Numo::SFloat.from_binary([0x7fc12345].pack('L')), :float32)
    end

    def test_complex_values
      value = T.from_numo(Numo::DComplex[Complex(1.5, -2)])
      assert_equal Complex(1.5, -2), value.item
      conjugate = value.conj
      assert_equal [Complex(1.5, 2)], conjugate.to_numo.to_a
      assert_equal [2.0], T.imag(conjugate).to_numo.to_a
    end

    def test_bits
      [0, 1, 7, 8, 9, 31, 32, 33, 65].each do |count|
        values = Array.new(count) { |i| (i % 3).zero? ? 1 : 0 }
        narray = Numo::Bit.new(count).store(values)
        tensor = T.from_numo(narray)
        assert_equal [count], tensor.sizes
        assert_equal values.sum, tensor.sum.item
        assert_equal values, tensor.to_numo.to_a
      end
    end

    def test_bit_view
      view = Numo::Bit[1, 0, 1, 1, 0, 1, 0, 0, 1, 1][3..8]
      assert_equal [1, 0, 1, 0, 0, 1], T.from_numo(view).to_numo.to_a
    end
  end

  class NumoShapeTest < Minitest::Test
    T = RbTorchAI

    def test_shapes
      [[], [0], [2, 0, 3], [1], [2, 3, 4, 5]].each do |shape|
        tensor = T.from_numo(Numo::Int32.new(*shape).fill(7))
        assert_equal shape, tensor.sizes
        assert_equal Numo::Int32.new(*shape).fill(7).to_a, tensor.to_numo.to_a
        assert_equal shape, T.ones(shape).to_numo.shape
      end
    end

    def test_numo_views
      base = Numo::Int64.new(4, 6).seq
      views = [base.transpose, base[1..2, true], base[true, (0..5) % 2], base[[3, 0], true], base[true, 2],
               base.reverse, base[1, 1..3]]
      views.each { |view| assert_equal view.to_a, T.from_numo(view).to_numo.to_a }
    end

    def test_tensor_views
      base = T.arange(24, dtype: :int64).reshape([4, 6])
      expected = Numo::Int64.new(4, 6).seq
      assert_equal expected.transpose, base.t.to_numo
      assert_equal expected[1..2, true], base.narrow(0, 1, 2).to_numo
      assert_equal expected[true, 2], base.select(1, 2).to_numo
    end

    def test_expanded_tensor
      assert_equal [[5, 5, 5]], T.tensor([[5]]).expand([1, 3]).to_numo.to_a
    end
  end

  class NumoConversionTest < Minitest::Test
    T = RbTorchAI

    def test_byte_order
      narray = Numo::Int32[1, 2, 300]
      assert_equal [1, 2, 300], T.from_numo(narray.to_swapped).to_numo.to_a
    end

    def test_copies
      narray = Numo::SFloat[1, 2]
      tensor = T.from_numo(narray)
      result = tensor.to_numo
      narray[0] = 9
      result[1] = 8
      assert_equal [1.0, 2.0], tensor.to_numo.to_a
      tensor.fill_(3)
      assert_equal [[9.0, 2.0], [1.0, 8.0]], [narray.to_a, result.to_a]
    end

    def test_result_survives_compaction
      results = Array.new(200) { |i| T.full([2], i, dtype: :int32).to_numo }
      GC.start
      GC.compact if GC.respond_to?(:compact)
      results.each_with_index { |narray, i| assert_equal [i, i], narray.to_a }
    end

    def test_conversion_options
      tensor = T.from_numo(Numo::Int32[1, 2], dtype: :float64, device: :cpu)
      assert_equal :float64, tensor.scalar_type
      assert_equal :float32, T.from_numo(Numo::Bit[1, 0], dtype: :float32).scalar_type
    end

    def test_types_without_numo_class
      half = T.tensor([1.5, 2.5], dtype: :float16)
      assert_includes assert_raises(TypeError) { half.to_numo }.message, 'dtype:'
      assert_equal [1.5, 2.5], half.to_numo(dtype: :float32).to_a
      assert_raises(TypeError) { T.tensor([1.0], dtype: :bfloat16).to_numo }
    end

    def test_tensor_factory
      tensor = T.tensor(Numo::SFloat[[1, 2]], requires_grad: true)
      assert tensor.is_leaf
      tensor.square.sum.backward
      assert_equal [[2.0, 4.0]], tensor.grad.to_numo.to_a
    end

    def test_tensor_factory_options
      assert_equal :int64, T.tensor(Numo::SFloat[1], dtype: :int64).scalar_type
      assert_equal [2], T.tensor([1, 2]).sizes
    end

    def test_import_errors
      assert_raises(TypeError) { T.from_numo([1, 2]) }
      error = assert_raises(TypeError) { T.from_numo(Numo::RObject[1, nil]) }
      assert_includes error.message, 'Numo::RObject'
      assert_raises(RuntimeError) { T.from_numo(Numo::SFloat.new(2)) } # bez przydzielonej pamięci
    end

    def test_export_errors
      tracked = T.ones([2], requires_grad: true)
      { tracked => 'detach', T.ones([2]).to_sparse => 'to_dense', T.ones([2], device: :meta) => 'cpu' }
        .each { |tensor, hint| assert_includes assert_raises(ArgumentError) { tensor.to_numo }.message, hint }
      assert_equal [1.0, 1.0], tracked.detach.to_numo.to_a
    end

    def test_native_bounds
      assert_raises(RuntimeError) { T.send(:_tensor_from_bytes, 'abc', [1], :float32, nil, nil) }
      assert_raises(RuntimeError) { T.send(:_tensor_from_bytes, '', [1 << 62, 8], :float32, nil, nil) }
      assert_raises(RuntimeError) { T.send(:_tensor_from_bytes, '', [-1], :float32, nil, nil) }
      assert_raises(RuntimeError) { T.send(:_tensor_from_bits, 'a', [9], nil, nil) }
      assert_raises(TypeError) { T.send(:_tensor_from_bytes, nil, [1], :float32, nil, nil) }
    end
  end

  class NumoSharingTest < Minitest::Test
    T = RbTorchAI

    def test_import_shares_memory
      narray = Numo::DFloat.new(2, 3).seq
      tensor = T.from_numo(narray, share: true)
      narray[1, 2] = 50
      assert_equal 50.0, tensor[1][2].item
      tensor.mul_(2)
      assert_equal [[0.0, 2.0, 4.0], [6.0, 8.0, 100.0]], narray.to_a
    end

    def test_import_view
      base = Numo::Int32.new(4, 3).seq
      tensor = T.from_numo(base[1..2, true], share: true)
      assert_equal [[3, 4, 5], [6, 7, 8]], tensor.to_numo.to_a
      tensor.fill_(-1)
      assert_equal [[0, 1, 2], [-1, -1, -1], [-1, -1, -1], [9, 10, 11]], base.to_a
    end

    def test_import_shapes
      [[], [0], [2, 0]].each do |shape|
        assert_equal shape, T.from_numo(Numo::SFloat.new(*shape).fill(1), share: true).sizes
      end
    end

    def test_import_keeps_borrowed_source
      source = [1.0, 2.0].pack('e*').freeze
      T.from_numo(Numo::SFloat.from_binary(source), share: true).fill_(9)
      assert_equal [1.0, 2.0], source.unpack('e*')
    end

    def assert_not_shared(reason, &)
      assert_includes assert_raises(ArgumentError, &).message, reason
    end

    def test_import_obstacles
      base = Numo::SFloat.new(3, 3).seq
      { base.transpose => 'contiguous', base[true, 1] => 'contiguous', base.to_swapped => 'swapped',
        base.dup.freeze => 'frozen', Numo::Bit[1] => 'Bit' }.each do |narray, reason|
        assert_not_shared(reason) { T.from_numo(narray, share: true) }
      end
      assert_not_shared('dtype') { T.from_numo(base, share: true, dtype: :float64) }
    end

    def test_import_unallocated
      assert_raises(RuntimeError) { T.from_numo(Numo::SFloat.new(2), share: true) }
    end

    def test_export_shares_until_write
      tensor = T.tensor([1.0, 2.0], dtype: :float32)
      narray = tensor.to_numo(share: true)
      tensor.add_(10)
      assert_equal [11.0, 12.0], narray.to_a
      narray[0] = 0
      tensor.fill_(3)
      assert_equal [[0.0, 12.0], [3.0, 3.0]], [narray.to_a, tensor.to_numo.to_a]
    end

    def test_export_view_and_shapes
      base = T.arange(12, dtype: :int64).reshape([4, 3])
      assert_equal [[3, 4, 5], [6, 7, 8]], base.narrow(0, 1, 2).to_numo(share: true).to_a
      [[], [0], [2, 0]].each { |shape| assert_equal shape, T.ones(shape).to_numo(share: true).shape }
    end

    def test_export_obstacles
      complex = T.tensor([Complex(1, 2)])
      { T.ones([2, 3]).t => 'contiguous', T.tensor([true]) => 'Bit', complex.conj => 'conjugate' }
        .each do |tensor, reason|
        assert_not_shared(reason) { tensor.to_numo(share: true) }
      end
      assert_not_shared('dtype') { T.ones([2]).to_numo(share: true, dtype: :float32) }
      assert_not_shared('detach') { T.ones([2], requires_grad: true).to_numo(share: true) }
    end

    def test_exported_storage_is_not_resizable
      tensor = T.ones([2])
      narray = tensor.to_numo(share: true)
      assert_raises(RuntimeError) { tensor.resize_([1000]) }
      assert_equal [1.0, 1.0], narray.to_a
    end
  end

  # Czas życia: z MALLOC_PERTURB_ zwolniona pamięć zmienia zawartość.
  class NumoLifetimeTest < Minitest::Test
    T = RbTorchAI
    COUNT = 200

    def collect
      GC.start
      GC.compact if GC.respond_to?(:compact)
      Array.new(COUNT) { 'x' * 4096 }
    end

    def test_tensor_outlives_narray
      tensors = Array.new(COUNT) { |i| T.from_numo(Numo::Int32.new(512).fill(i), share: true) }
      views = tensors.map { |tensor| tensor.narrow(0, 100, 5) }
      tensors.clear
      collect
      views.each_with_index { |view, i| assert_equal i * 5, view.sum.item }
    end

    def test_narray_outlives_tensor
      narrays = Array.new(COUNT) { |i| T.full([i.even? ? 2 : 512], i, dtype: :int32).to_numo(share: true) }
      views = narrays.map { |narray| narray[0..1] }
      narrays.clear
      collect
      views.each_with_index { |view, i| assert_equal [i, i], view.to_a }
    end

    def test_narray_survives_storage_swap
      tensor = T.full([512], 7, dtype: :int32)
      narray = tensor.to_numo(share: true)
      tensor.set_(T.zeros([1], dtype: :int32))
      collect
      assert_equal [7], narray.to_a.uniq
    end

    def test_sources_are_released
      references = ObjectSpace::WeakMap.new
      Array.new(COUNT) { |i| Numo::Int8.new(16).fill(i % 100) }.each do |narray|
        references[narray] = true
        T.from_numo(narray, share: true)
      end
      T.from_numo(Numo::Int8[1], share: true)
      3.times { collect }
      assert_operator references.size, :<, COUNT / 2
    end

    # Silnik autograd zwalnia zapisane tensory poza wątkiem Ruby lub bez GVL.
    def test_release_by_autograd
      weight = T.ones([512], dtype: :float32, requires_grad: true)
      50.times do |i|
        input = T.from_numo(Numo::SFloat.new(512).fill(i), share: true)
        (weight * input).sum.backward
      end
      collect
      assert_equal (0...50).sum.to_f, weight.grad[0].item
    end

    def test_release_in_thread
      results = Array.new(4) do |i|
        Thread.new { Array.new(50) { T.from_numo(Numo::Int64.new(64).fill(i), share: true).sum.item }.uniq }
      end
      assert_equal [[0], [64], [128], [192]], results.map(&:value)
    end
  end

  class NumoDatasetTest < Minitest::Test
    T = RbTorchAI
    D = T::Data

    def loader(dataset, workers: 0)
      options = D::DataLoaderOptions.new(4).workers(workers)
      stacked = dataset.map(D::Transforms::Stack.new)
      D::StatelessDataLoader.new(stacked, D::Samplers::SequentialSampler.new(dataset.size), options)
    end

    def batches(dataset, **options)
      source = loader(dataset, **options)
      iterator = source.begin
      result = []
      until iterator == source.end
        result << iterator.get
        iterator.increment
      end
      result
    end

    def test_examples
      features = Numo::SFloat.new(3, 2).seq
      dataset = D::Datasets::NumoDataset.new(features, Numo::Int64[5, 6, 7])
      example = dataset.get(1)
      assert_equal [3, [2.0, 3.0], 6], [dataset.size, example.data.to_numo.to_a, example.target.item]
    end

    def test_indices
      dataset = D::Datasets::NumoDataset.new(Numo::SFloat.new(3, 2).seq)
      assert_instance_of D::TensorExample, dataset.get(0)
      [-1, 3].each { |index| assert_raises(IndexError) { dataset.get(index) } }
    end

    def test_shared_data
      features = Numo::SFloat.new(3, 2).seq
      copied, shared = [false, true].map { |share| D::Datasets::NumoDataset.new(features, share: share) }
      features[2, 1] = 42
      assert_equal([5.0, 42.0], [copied, shared].map { |dataset| dataset.get(2).data[1].item })
    end

    def test_invalid_data
      assert_raises(ArgumentError) { D::Datasets::NumoDataset.new(Numo::SFloat.new(3).seq, Numo::SFloat.new(2).seq) }
      assert_raises(ArgumentError) { D::Datasets::NumoDataset.new(Numo::SFloat.new.fill(1)) }
    end

    def test_loader
      dataset = D::Datasets::NumoDataset.new(Numo::SFloat.new(10, 2).seq, Numo::Int64.new(10).seq)
      [0, 2].each do |workers|
        targets = batches(dataset, workers: workers).map { |batch| batch.target.to_numo.to_a }
        assert_equal [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]], targets
      end
    end

    def step(model, optimizer, data, target)
      optimizer.zero_grad
      (model.forward(data) - target).square.mean.backward
      optimizer.step
    end

    # Pięć epok regresji liniowej; blok dzieli partię na cechy i cel. Zwraca wagi.
    def train(dataset)
      T.manual_seed(7)
      model = T::Nn::LinearImpl.new(2, 1)
      optimizer = T::Optim::SGD.new(model.parameters, T::Optim::SGDOptions.new(0.1))
      Array.new(5) { batches(dataset) }.flatten.each { |batch| step(model, optimizer, *yield(batch)) }
      model.parameters.map { |parameter| parameter.detach.to_numo.to_a }
    end

    # Pierwsze dwie kolumny to cechy, trzecia to cel.
    def reference(data)
      train(D::Datasets::TensorDataset.new(data)) do |batch|
        [batch.data.narrow(1, 0, 2), batch.data.narrow(1, 2, 1)]
      end
    end

    def test_training_matches_tensor_dataset
      T.manual_seed(3)
      data = T.randn([32, 3])
      columns = [0..1, 2..2].map { |range| data.to_numo[true, range].dup }
      [false, true].each do |share|
        dataset = D::Datasets::NumoDataset.new(*columns, share: share)
        assert_equal(reference(data), train(dataset) { |batch| [batch.data, batch.target] })
      end
    end
  end
end
