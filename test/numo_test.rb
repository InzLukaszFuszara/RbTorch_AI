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
end
