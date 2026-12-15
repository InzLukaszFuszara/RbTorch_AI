# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'
require_relative 'aten_classes_cases'

# Szósta partia 1.4: obiekty TensorIterator, TensorGeometry, typów i generatora CPU.
class AtenClassesTest < Minitest::Test
  T = RbTorchAI
  CASES = AtenClassesCases::CASES
  REFERENCE = ENV.fetch('ATEN_CLASSES_REFERENCE', nil)

  def test_manifest
    entries = rows('aten-implemented-6')
    assert_equal 186, entries.size
    earlier = ['', '-2', '-3', '-4', '-5'].flat_map { |suffix| rows("aten-implemented#{suffix}").map(&:first) }
    assert_empty earlier & entries.map(&:first)
  end

  def test_registry_and_visibility
    registry = rows('aten-overloads').to_h { |row| [row.first, row] }
    rows('aten-implemented-6').each do |id, cpp, sig, ruby|
      assert_equal [cpp, sig, 'candidate', ruby], registry.fetch(id).values_at(1, 2, 5, 4)
      assert visible?(ruby), ruby
    end
  end

  REFERENCE&.each_line(chomp: true) do |line|
    name, value = line.split("\t", 2)
    define_method("test_reference_#{name}") { assert_equal value, CASES.fetch(name).call.inspect }
  end

  def test_config_returns_self_and_keeps_iterator_alive
    config = T::TensorIteratorConfig.new
    assert_same config, config.check_all_same_dtype(false)
    operand = AtenClassesCases::ITERATOR.call.operand(1)
    GC.start
    assert_equal [2, 3], operand.tensor.sizes
  end

  def test_geometry_from_sizes
    geometry = T::TensorGeometry.new([2, 3])
    assert_equal [[2, 3], [3, 1], 6], [geometry.sizes, geometry.strides, geometry.numel]
    assert_equal [4, 1], T::TensorGeometry.new([4, 1], [1, 1], 0).sizes
  end

  def test_generator_clone_and_errors
    generator = T::CPUGeneratorImpl.new(7)
    copy = generator.clone
    assert_equal generator.random, copy.random
    assert_nil generator.next_double_normal_sample
    assert_raises(RuntimeError) { generator.get_offset }
  end

  private

  def rows(name)
    file = File.expand_path("../audit/#{name}.tsv", __dir__)
    File.readlines(file, chomp: true, encoding: 'UTF-8').drop(1).map { |line| line.split("\t") }
  end

  def visible?(path)
    name, separator, method = path.partition(/[.#]/)
    owner = Object.const_get(name)
    separator == '.' ? owner.respond_to?(method) : owner.public_method_defined?(method)
  end
end
