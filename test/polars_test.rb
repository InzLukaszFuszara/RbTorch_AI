# frozen_string_literal: true

require 'minitest/autorun'
require 'open3'
require 'rbconfig'
require 'rbtorch_ai'
begin
  require 'rbtorch_ai/polars'
rescue LoadError => e
  raise unless e.message.include?('gem install polars-df')
end
begin
  require 'fiddle'
rescue LoadError
  warn 'fiddle is not installed'
end

# Ładowanie gema bez Polars sprawdzane w osobnym procesie.
class PolarsLoadingTest < Minitest::Test
  def test_core_does_not_load_polars
    paths = $LOAD_PATH.flat_map { |path| ['-I', path] }
    code = "require 'rbtorch_ai'; p [defined?(Polars), RbTorchAI.respond_to?(:from_polars)]"
    output, status = Open3.capture2e(RbConfig.ruby, *paths, '-e', code)
    assert status.success?, output
    assert_equal '[nil, false]', output.strip
  end
end

if defined?(Polars::Series)
  # Wspólne skróty testów Polars.
  module PolarsHelpers
    T = RbTorchAI
    TYPES = {
      bool: Polars::Boolean, int8: Polars::Int8, int16: Polars::Int16, int32: Polars::Int32, int64: Polars::Int64,
      uint8: Polars::UInt8, uint16: Polars::UInt16, uint32: Polars::UInt32, uint64: Polars::UInt64,
      float16: Polars::Float16, float32: Polars::Float32, float64: Polars::Float64
    }.freeze

    def series(values, dtype = nil, name: 'a')
      Polars::Series.new(name, values, dtype: dtype)
    end

    def assert_tensor(values, tensor, dtype = nil)
      assert_equal dtype, tensor.scalar_type if dtype
      actual = tensor.reshape([-1]).unbind(0).map(&:item)
      assert_equal [values.flatten, shape(values)], [actual, tensor.sizes]
    end

    def shape(values)
      values.is_a?(Array) ? [values.size, *(shape(values.first) unless values.empty?)] : []
    end

    def assert_error(type, text, &)
      assert_includes assert_raises(type, &).message, text
    end
  end

  class PolarsSeriesTest < Minitest::Test
    include PolarsHelpers

    def test_types
      TYPES.each do |dtype, type|
        values = dtype == :bool ? [true, false, true] : [1, 0, 1]
        tensor = T.from_polars(series(values, type))
        assert_tensor values, tensor, dtype
        result = tensor.to_polars(name: 'x')
        assert_equal [type, 'x', values], [result.dtype, result.name, result.to_a]
      end
    end

    def test_limits
      { Polars::Int64 => [-(1 << 63), (1 << 63) - 1], Polars::UInt32 => [0, (1 << 32) - 1],
        Polars::Float64 => [-Float::INFINITY, Float::MIN, -0.0] }.each do |type, values|
        assert_tensor values, T.from_polars(series(values, type))
      end
    end

    def test_large_unsigned
      assert_equal [(1 << 64) - 1], T.from_polars(series([(1 << 64) - 1], Polars::UInt64)).to_polars.to_a
    end

    def test_slices_and_bits
      values = Array.new(40) { |i| (i % 3).zero? }
      [0, 1, 7, 8, 9].product([0, 1, 8, 17]).each do |offset, length|
        assert_tensor values[offset, length], T.from_polars(series(values).slice(offset, length)), :bool
      end
      assert_tensor [3, 4, 5], T.from_polars(series((0..9).to_a).slice(3, 3))
    end

    def test_chunks
      parts = [series([1, 2]), series([3, nil]), series([5])]
      chunked = Polars.concat(parts, rechunk: false)
      assert_equal 3, chunked.n_chunks
      assert_tensor [1, 2, 3, 0, 5], T.from_polars(chunked, null: 0)
      assert_tensor [true, true, true, false, true], T.from_polars(chunked, null: :mask).last
      assert_tensor [3, -1, 5], T.from_polars(chunked.slice(2, 3), null: -1)
    end

    def test_empty
      tensor = T.from_polars(series([], Polars::Float32))
      assert_equal [[0], :float32], [tensor.sizes, tensor.scalar_type]
      assert_equal [0], T.from_polars(series([], Polars::Int8), null: :mask).last.sizes
    end

    def test_nested_arrays
      type = Polars::Array.new(Polars::Array.new(Polars::Int16, 2), 2)
      values = [[[1, 2], [3, 4]], [[5, 6], [7, 8]], [[9, 10], [11, 12]]]
      assert_tensor values, T.from_polars(series(values, type)), :int16
      assert_tensor values[1..], T.from_polars(series(values, type).slice(1, 2))
      result = T.from_polars(series(values, type)).to_polars
      assert_equal [type, values], [result.dtype, result.to_a]
    end

    def test_nested_nulls
      data = series([[1, 2], nil, [3, nil]], Polars::Array.new(Polars::Int64, 2))
      values, mask = T.from_polars(data, null: :mask)
      assert_tensor [[1, 2], [0, 0], [3, 0]], values
      assert_tensor [[true, true], [false, false], [true, false]], mask
      assert_tensor [[9, 9], [3, 9]], T.from_polars(data.slice(1, 2), null: 9)
    end

    def test_unsupported_types
      [%w[a b], [Date.new(2026, 1, 1)], [Time.now], [[1], [2, 3]], [nil, nil], [{ 'k' => 1 }]].each do |values|
        assert_error(TypeError, '"kolumna"') { T.from_polars(series(values, name: 'kolumna')) }
      end
      assert_error(TypeError, 'dictionary') { T.from_polars(series(%w[a b], Polars::Categorical)) }
      assert_raises(TypeError) { T.from_polars(series([1], Polars::Int128)) }
    end

    def test_source_is_not_modified
      source = series([1.0, 2.0])
      T.from_polars(source).fill_(9)
      assert_equal [1.0, 2.0], source.to_a
    end

    def test_invalid_arguments
      assert_error(TypeError, 'collect') { T.from_polars(Polars::DataFrame.new({ 'a' => [1] }).lazy) }
      assert_error(TypeError, 'Array') { T.from_polars([1, 2]) }
      assert_error(ArgumentError, ':skip') { T.from_polars(series([1]), null: :skip) }
    end
  end

  class PolarsNullTest < Minitest::Test
    include PolarsHelpers

    def test_raise_names_column
      assert_error(ArgumentError, 'Column "a" has 2 null') { T.from_polars(series([nil, 1, nil])) }
      frame = Polars::DataFrame.new({ 'x' => [1, 2], 'y' => [nil, 1] })
      assert_error(ArgumentError, 'Column "y" has 1 null') { T.from_polars(frame) }
    end

    def test_nan
      tensor = T.from_polars(series([1, nil]), null: :nan, dtype: :float32)
      assert_equal 1.0, tensor[0].item
      assert_predicate tensor[1].item, :nan?
      assert_error(ArgumentError, 'int64') { T.from_polars(series([1, nil]), null: :nan) }
    end

    def test_fill
      assert_tensor [1.5, -2.5], T.from_polars(series([1.5, nil]), null: -2.5), :float64
      assert_tensor [true, false], T.from_polars(series([true, nil]), null: false), :bool
      assert_error(ArgumentError, '2.5') { T.from_polars(series([1, nil]), null: 2.5) }
      assert_error(ArgumentError, 'bool') { T.from_polars(series([true, nil]), null: 7) }
      assert_raises(RuntimeError) { T.from_polars(series([1, nil], Polars::Int8), null: 1000) }
    end

    def test_mask
      values, mask = T.from_polars(series([4, nil]), null: :mask, dtype: :float32, device: :cpu)
      assert_tensor [4.0, 0.0], values, :float32
      assert_tensor [true, false], mask, :bool
      assert_tensor [true], T.from_polars(series([4]), null: :mask).last
    end

    def test_frame_mask
      frame = Polars::DataFrame.new({ 'x' => [1, 2], 'y' => [nil, 1] })
      values, mask = T.from_polars(frame, null: :mask)
      assert_tensor [[1, 0], [2, 1]], values
      assert_tensor [[true, false], [true, true]], mask
    end
  end

  class PolarsFrameTest < Minitest::Test
    include PolarsHelpers

    def test_round_trip
      TYPES.each_key do |dtype|
        tensor = T.tensor([[1, 0], [0, 1], [1, 1]], dtype: dtype)
        frame = tensor.to_polars(schema: [:lewa, 'prawą'])
        assert_equal [%w[lewa prawą], [3, 2]], [frame.columns, frame.shape]
        assert_equal [TYPES[dtype]] * 2, frame.dtypes
        assert T.equal(tensor, T.from_polars(frame)), dtype
      end
    end

    def test_mixed_columns
      frame = Polars::DataFrame.new({ 'a' => [1, 2], 'b' => [0.5, nil], 'c' => [true, false] })
      assert_error(ArgumentError, 'Column "b": float64') { T.from_polars(frame) }
      assert_tensor [[1.0, 0.5, 1.0], [2.0, 7.0, 0.0]], T.from_polars(frame, dtype: :float32, null: 7), :float32
    end

    def test_chunks_and_slices
      frame = Polars::DataFrame.new({ 'a' => (0..5).to_a, 'b' => (10..15).to_a })
      joined = Polars.concat([frame, frame], rechunk: false).slice(4, 4)
      assert_tensor [[4, 14], [5, 15], [0, 10], [1, 11]], T.from_polars(joined)
    end

    def test_empty_frames
      frame = Polars::DataFrame.new({ 'a' => [1], 'b' => [2] })
      assert_equal [0, 2], T.from_polars(frame.clear).sizes
      assert_equal [0, 2], T.zeros([0, 2]).to_polars.shape
      assert_error(ArgumentError, 'no columns') { T.from_polars(Polars::DataFrame.new) }
    end

    def test_unsupported_columns
      frame = Polars::DataFrame.new({ 'a' => [1], 'tekst' => ['x'] })
      assert_error(TypeError, '"tekst"') { T.from_polars(frame) }
      nested = Polars::DataFrame.new([series([[1, 2]], Polars::Array.new(Polars::Int64, 2))])
      assert_error(TypeError, 'Polars::Array') { T.from_polars(nested) }
    end
  end

  class PolarsExportTest < Minitest::Test
    include PolarsHelpers

    def test_views
      base = T.arange(12, dtype: :int64).reshape([3, 4])
      assert_equal [[0, 4, 8], [1, 5, 9], [2, 6, 10], [3, 7, 11]], base.t.to_polars.rows.map(&:to_a)
      assert_equal [1, 5, 9], base.select(1, 1).to_polars.to_a
      assert_equal %w[column_0 column_1 column_2 column_3], base.to_polars.columns
    end

    def test_copies
      [[4], [2, 2], [4, 1], [1, 2, 2]].each do |shape|
        tensor = T.ones(shape)
        result = tensor.to_polars
        tensor.fill_(5)
        assert_tensor [1.0] * 4, T.from_polars(result).reshape([-1])
      end
    end

    def test_tensor_errors
      { T.ones([2], requires_grad: true) => 'detach', T.ones([2]).to_sparse => 'to_dense',
        T.ones([2], device: :meta) => 'cpu', T.ones([]) => 'zero-dimensional', T.ones([2, 0]) => 'columns',
        T.ones([2, 0, 3]) => 'inner' }.each do |tensor, text|
        assert_error(ArgumentError, text) { tensor.to_polars }
      end
      %i[complex64 bfloat16].each { |dtype| assert_raises(TypeError) { T.ones([2], dtype: dtype).to_polars } }
    end

    def test_name_errors
      frame = T.ones([1, 2])
      [{ schema: ['a'] }, { schema: %w[a a] }, { name: 'a' }, { schema: ['a', "b\0"] }].each do |options|
        assert_raises(ArgumentError) { frame.to_polars(**options) }
      end
      assert_raises(ArgumentError) { T.ones([1]).to_polars(schema: ['a']) }
    end
  end

  class PolarsMemoryTest < Minitest::Test
    include PolarsHelpers

    def collect
      GC.start
      GC.compact if GC.respond_to?(:compact)
      Array.new(200) { 'x' * 4096 }
    end

    def test_share
      source = series([1.0, 2.0, 3.0])
      first, second = Array.new(2) { T.from_polars(source, share: true) }
      assert_equal first.data_ptr, second.data_ptr
      refute_equal first.data_ptr, T.from_polars(source).data_ptr
    end

    def test_share_slice_and_empty
      source = series([1.0, 2.0, 3.0])
      assert_tensor [2.0, 3.0], T.from_polars(source.slice(1, 2), share: true)
      assert_equal [0], T.from_polars(series([], Polars::Int8), share: true).sizes
    end

    def test_share_obstacles
      chunked = Polars.concat([series([1]), series([2])], rechunk: false)
      { chunked => 'chunks', series([1, nil]) => 'null', series([true]) => 'Boolean',
        Polars::DataFrame.new({ 'a' => [1] }) => 'separate columns' }.each do |data, text|
        assert_error(ArgumentError, text) { T.from_polars(data, share: true) }
      end
      assert_error(ArgumentError, 'dtype') { T.from_polars(series([1]), share: true, dtype: :float32) }
      assert_tensor [1, 2], T.from_polars(chunked.rechunk, share: true)
    end

    def test_tensor_outlives_series
      tensors = Array.new(50) { |i| T.from_polars(series([i] * 2000), share: true).narrow(0, 5, 3) }
      collect
      tensors.each_with_index { |tensor, i| assert_tensor [i] * 3, tensor }
    end

    def test_series_outlives_tensor
      results = Array.new(50) { |i| T.full([1000, 2], i, dtype: :int64).to_polars['column_1'] }
      collect
      results.each_with_index { |result, i| assert_equal [i], result.unique.to_a }
    end

    def test_threads
      results = Array.new(4) do |i|
        Thread.new { Array.new(50) { T.from_polars(T.full([64], i).to_polars, share: true).sum.item }.uniq }
      end
      assert_equal [[0.0], [64.0], [128.0], [192.0]], results.map(&:value)
    end

    def resident
      File.read('/proc/self/statm').split[1].to_i * 4096
    end

    def convert
      tensor = T.ones([50_000, 4])
      frame = tensor.to_polars
      T.from_polars(frame)
      T.from_polars(frame['column_1'], share: true)
      T.send(:_arrow_export, [T.ones([50_000])], ['x'], false) # strumień bez odbiorcy
      assert_raises(TypeError) { T.from_polars(frame.with_columns(Polars.lit('x').alias('tekst'))) }
    end

    def repeat
      10.times do
        10.times { convert }
        GC.start
      end
      resident
    end

    # Jedna próba to ponad 3 MB, więc 100 prób bez zwalniania dałoby ponad 300 MB.
    def test_no_leaks
      skip 'Linux only' unless File.exist?('/proc/self/statm')
      before = Array.new(2) { repeat }.last
      repeat
      assert_operator resident - before, :<, 100 << 20
    end
  end

  # Kontrakt strumienia Arrow bez udziału Polars.
  class ArrowStreamTest < Minitest::Test
    include PolarsHelpers

    def export(values = T.ones([3]))
      T.send(:_arrow_export, [values], ['x'], false)
    end

    def import(address)
      T.send(:_arrow_import, address, false)
    end

    def test_stream_is_read_once
      stream = export
      name, values, valid, borrowed = import(stream.to_i).first
      assert_equal ['x', [3], nil, true], [name, values.sizes, valid, borrowed]
      assert_raises(RuntimeError) { import(stream.to_i) }
    end

    def test_values_outlive_stream
      tensors = Array.new(100) { |i| import(export(T.full([500], i)).to_i).first[1] }
      GC.start
      Array.new(500) { 'x' * 2000 }
      tensors.each_with_index { |tensor, i| assert_equal i * 500.0, tensor.sum.item }
    end

    def native(address, count, result = Fiddle::TYPE_INT)
      Fiddle::Function.new(address, [Fiddle::TYPE_VOIDP] * count, result)
    end

    def closure(count, &block)
      Class.new(Fiddle::Closure) { define_method(:call) { |*arguments| block.call(*arguments) } }
           .new(Fiddle::TYPE_INTPTR_T, [Fiddle::TYPE_VOIDP] * count)
    end

    def release_stream(function, address, calls)
      native(function, 1).call(address)
      calls << :release
      0
    end

    # Strumień, który oddaje jedną tablicę, a potem zgłasza błąd 5.
    def failing_stream(address, calls)
      schema, following, _, release = Fiddle::Pointer.new(address)[0, 40].unpack('J5')
      [closure(2) { |_, out| native(schema, 2).call(address, out) },
       closure(2) { |_, out| (calls << :next).one? ? native(following, 2).call(address, out) : 5 },
       closure(1) { 0 },
       closure(1) { release_stream(release, address, calls) }]
    end

    def test_error_in_the_middle_releases_stream
      skip 'fiddle is not installed' unless defined?(Fiddle)
      calls = []
      source = export
      closures = failing_stream(source.to_i, calls)
      memory = Fiddle::Pointer.malloc(40, Fiddle::RUBY_FREE)
      memory[0, 40] = [*closures.map(&:to_i), 1].pack('J5')
      assert_error(RuntimeError, 'Arrow stream error 5') { import(memory.to_i) }
      assert_equal %i[next next release], calls
    end
  end
end
