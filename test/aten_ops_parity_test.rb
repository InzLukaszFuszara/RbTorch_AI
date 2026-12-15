# frozen_string_literal: true

require 'json'
require 'minitest/autorun'
require 'rbtorch_ai'

# Porównanie wiązań 1.4 z wywołaniami C++ o typach z inwentarza.
class AtenOpsParityTest < Minitest::Test
  T = RbTorchAI
  ROOT = ENV.fetch('RBTORCH_ATEN_OPS_REFERENCE', nil)
  DTYPES = {
    'Double' => :float64, 'Float' => :float32, 'Half' => :float16, 'BFloat16' => :bfloat16,
    'Long' => :int64, 'Int' => :int32, 'Short' => :int16, 'Char' => :int8, 'Byte' => :uint8,
    'Bool' => :bool, 'ComplexFloat' => :complex64, 'ComplexDouble' => :complex128
  }.freeze
  FLOATS = { 'nan' => Float::NAN, 'inf' => Float::INFINITY, '-inf' => -Float::INFINITY }.freeze

  if ROOT
    CASES = JSON.parse(File.read(File.join(ROOT, 'cases.json'), encoding: 'UTF-8'))
    EXPECTED = File.readlines(File.join(ROOT, 'expected.jsonl'), encoding: 'UTF-8').map { |line| JSON.parse(line) }

    def test_reference
      assert_equal CASES.size, EXPECTED.size
      assert_equal CASES.size, CASES.map { |item| item['id'] }.uniq.size
    end

    CASES.each_with_index do |item, index|
      define_method("test_#{item['cpp'].delete_prefix('at::').gsub('::', '_')}_#{item['id']}") do
        check(item, EXPECTED.fetch(index))
      end
    end
  else
    def test_reference_required
      skip 'Ustaw RBTORCH_ATEN_OPS_REFERENCE według audit/README.md'
    end
  end

  private

  def check(item, expected)
    skip 'LibTorch kończy proces dla tych danych' if expected['crash']
    owner, name, args = prepare(item)
    call = -> { owner.public_send(name, *args) }
    return assert_raises(StandardError, &call) if expected['error']

    result = call.call
    check_result(expected, item['values'], result, recorded([owner, *args])) unless expected['unrecorded']
  end

  def check_result(expected, values, result, arguments)
    compare(expected['result'], result, values)
    compare(expected['arguments'], arguments, values)
  end

  def prepare(item)
    [*target(item['cpp']), item['args'].map { |spec| argument(spec) }]
  end

  # Metody wywołuje się na tensorze t(9), jak w programie C++.
  def target(cpp)
    name = cpp.split('::').last
    return [tensor(9), name] if cpp.start_with?('at::Tensor::')
    return [T::Symint, name] if cpp.start_with?('at::symint::')

    [T, name]
  end

  def argument(spec)
    case spec
    in ['tensor', Integer => index] then tensor(index)
    in ['out'] then T.empty([0], dtype: :float64)
    in ['list', Integer => index] then [tensor(index), tensor(index + 1)]
    in 'float64' then :float64
    else spec
    end
  end

  def tensor(index)
    T.arange(1, 7, dtype: :float64).reshape([2, 3]).div(8).add(index * 0.25)
  end

  def recorded(args)
    args.select { |arg| arg.is_a?(T::Tensor) || (arg.is_a?(Array) && arg.first.is_a?(T::Tensor)) }
  end

  def compare(expected, actual, values)
    case expected
    when nil then assert_nil actual
    when Array then compare_list(expected, actual, values)
    when Hash then compare_tensor(expected, actual, values)
    when String then compare_string(expected, actual)
    when true, false then assert_equal expected, actual
    else assert_in_delta expected, actual, 1e-9
    end
  end

  def compare_list(expected, actual, values)
    assert_kind_of Array, actual
    assert_equal expected.size, actual.size
    expected.zip(actual) { |e, a| compare(e, a, values) }
  end

  def compare_string(expected, actual)
    return assert_equal(DTYPES.fetch(expected), actual) if DTYPES.key?(expected)

    value = FLOATS.fetch(expected)
    value.nan? ? assert(actual.nan?) : assert_equal(value, actual)
  end

  def compare_tensor(expected, actual, values)
    dtype, sizes, strides, data = expected.values_at('dtype', 'sizes', 'strides', 'values')
    assert_kind_of T::Tensor, actual
    assert_equal [DTYPES.fetch(dtype), sizes], [actual.scalar_type, actual.sizes]
    # Puste kroki oznaczają układ rzadki lub tensor bez kroków w C++.
    assert_equal strides, actual.strides unless strides.empty? && actual.dim.positive?
    compare_values(data, actual) if values && !data.empty?
  end

  def compare_values(expected, actual)
    flat = actual.is_complex ? T.view_as_real(actual.resolve_conj) : actual
    reference = T.tensor(expected.map { |v| Float(FLOATS.fetch(v, v)) }, dtype: :float64)
    assert T.allclose(reference, flat.to(:float64).contiguous.reshape([-1]), 1e-7, 1e-9, true)
  end
end
