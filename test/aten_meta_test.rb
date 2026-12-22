# frozen_string_literal: true

require 'json'
require 'minitest/autorun'
require 'rbtorch_ai'

# Czwarta partia 1.4: funkcje meta jąder strukturalnych.
class AtenMetaTest < Minitest::Test
  T = RbTorchAI
  M = RbTorchAI::Meta
  ROOT = ENV.fetch('RBTORCH_ATEN_META_REFERENCE', nil)
  DTYPES = { 'Double' => :float64, 'Float' => :float32, 'Long' => :int64, 'Int' => :int32, 'Bool' => :bool,
             'Byte' => :uint8, 'UInt64' => :uint64, 'ComplexDouble' => :complex128 }.freeze

  def test_manifest
    entries = rows('aten-implemented-4')
    assert_equal 309, entries.size
    assert_equal({ 'native' => 279, 'adapter' => 30 }, entries.map { |row| row[4] }.tally)
    earlier = %w[aten-implemented aten-implemented-2 aten-implemented-3].flat_map { |name| rows(name).map(&:first) }
    assert_empty earlier & entries.map(&:first)
  end

  def test_registry
    registry = rows('aten-overloads').to_h { |row| [row.first, row] }
    rows('aten-implemented-4').each { |id, cpp, sig, ruby| check_entry(registry.fetch(id), [cpp, sig, ruby]) }
  end

  def test_binary_outputs
    probe = M::StructuredAddTensor.new
    x = T.arange(6, dtype: :float32).reshape([2, 3])
    assert_nil probe.meta(x, T.ones([3], dtype: :float64), alpha: 2)
    assert_equal 1, probe.outputs.size
    out = probe.outputs.first
    assert_equal [[2, 3], [3, 1], :float64], [out.sizes, out.strides, out.scalar_type]
  end

  def test_precompute_fields
    probe = M::StructuredCat.new
    pre = probe.meta([T.ones([2, 3]), T.zeros([1, 3])], 0)
    assert_kind_of M::StructuredCat::PrecomputeOut, pre
    assert_equal [0, true], [pre.dim, pre.all_same_dtype]
    assert_equal :contiguous, pre.memory_format
    assert_equal [3, 3], probe.outputs.first.sizes
  end

  def test_precompute_setters
    empty = M::StructuredMaxDim::PrecomputeOut.new
    filled = empty.set_dim(1)
    assert_equal 1, filled.dim
    assert_raises(KeyError) { empty.dim }
    assert_raises(ArgumentError) { filled.set_dim(2) }
  end

  def test_errors
    assert_raises(RuntimeError) { M::StructuredMm.new.meta(T.ones([2, 3]), T.ones([2, 3])) }
    assert_raises(TypeError) { M::StructuredMm.new.meta(T.ones([2, 3])) }
  end

  if ROOT
    CASES = JSON.parse(File.read(File.join(ROOT, 'cases.json'), encoding: 'UTF-8'))
    EXPECTED = File.readlines(File.join(ROOT, 'expected.jsonl'), encoding: 'UTF-8').map { |line| JSON.parse(line) }

    CASES.each_with_index do |item, index|
      define_method("test_reference_#{item['ruby']}") { check_reference(item, EXPECTED.fetch(index)) }
    end
  end

  private

  def rows(name)
    file = File.expand_path("../audit/#{name}.tsv", __dir__)
    File.readlines(file, chomp: true, encoding: 'UTF-8').drop(1).map { |line| line.split("\t") }
  end

  def check_entry(entry, (cpp, sig, ruby))
    assert_equal [cpp, sig, 'candidate'], entry.values_at(1, 2, 5)
    assert_equal ruby, entry[4]
    owner, method = ruby.split('#')
    assert Object.const_get(owner).public_method_defined?(method), ruby
  end

  def check_reference(item, expected)
    probe, args = prepare(item)
    return assert_raises(StandardError) { probe.meta(*args) } if expected['error']

    probe.meta(*args)
    compare_outputs(expected['result'], probe.outputs)
  end

  def compare_outputs(result, outputs)
    results = result.is_a?(Hash) ? [result] : result
    assert_equal results.size, outputs.size
    results.zip(outputs) { |e, a| compare(e, a) }
  end

  def prepare(item)
    [M.const_get(item['ruby']).new, item['args'].map { |spec| argument(spec) }]
  end

  def compare(expected, actual)
    assert_equal [DTYPES.fetch(expected['dtype']), expected['sizes'], expected['strides']],
                 [actual.scalar_type, actual.sizes, actual.strides]
  end

  def argument(spec)
    case spec
    in ['tensor', Integer => index] then tensor(index)
    in ['list', Integer => index] then [tensor(index), tensor(index + 1)]
    in 'float64' then :float64
    else spec
    end
  end

  def tensor(index)
    T.arange(1, 7, dtype: :float64).reshape([2, 3]).div(8).add(index * 0.25)
  end
end
