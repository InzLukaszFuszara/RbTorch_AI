# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'
require_relative 'aten_types_cases'

# Siódma partia 1.4: typy nazwane, wyliczenia, strażniki, RecordFunction, indeksowanie i obiekty pomocnicze.
class AtenTypesTest < Minitest::Test
  T = RbTorchAI
  CASES = AtenTypesCases::CASES
  REFERENCE = ENV.fetch('ATEN_TYPES_REFERENCE', nil)

  def test_manifest
    entries = rows('aten-implemented-7')
    assert_equal 325, entries.size
    assert_equal({ 'native' => 321, 'adapter' => 4 }, entries.map { |row| row[4] }.tally)
    earlier = ['', '-2', '-3', '-4', '-5', '-6'].flat_map { |suffix| rows("aten-implemented#{suffix}").map(&:first) }
    assert_empty earlier & entries.map(&:first)
  end

  def test_registry_and_visibility
    registry = rows('aten-overloads').to_h { |row| [row.first, row] }
    rows('aten-implemented-7').each do |id, cpp, sig, ruby|
      assert_equal [cpp, sig, 'candidate'], registry.fetch(id).values_at(1, 2, 5)
      assert_includes registry.fetch(id)[4].split(' | '), ruby
      assert visible?(ruby), ruby
    end
  end

  REFERENCE&.each_line(chomp: true) do |line|
    name, value = line.split("\t", 2)
    define_method("test_reference_#{name}") { assert_equal value, CASES.fetch(name).call.inspect }
  end

  def test_constructor_arguments_outlive_ruby_values
    view = T::ATen::StringView.new(+'abc')
    arg = T::TensorArg.new(T.ones([2, 3]), 'x', 1)
    GC.start
    assert_equal 'abc', view.str
    assert_nil T.check_dim('f', T::TensorGeometryArg.new(arg), 2)
  end

  def test_close_releases_owned_and_borrowed_objects
    guard = T::NoNamesGuard.new
    guard.close
    assert T::NamesMode.is_enabled
    assert_raises(RuntimeError) { guard.reset }
    registry = T.global_deprecated_type_properties_registry
    registry.close
    assert T.global_deprecated_type_properties_registry.get_deprecated_type_properties('CPU', :float64)
  end

  def test_move_constructor_leaves_source_moved_from
    ref = T::OptionalTensorRef.new(T.ones([2]))
    moved = T::OptionalTensorRef.move(ref)
    assert moved.has_value
    refute ref.has_value
  end

  def test_unexported_symbols_are_reimplemented
    scope = rows('aten-implemented-7').select { |row| row[5].start_with?('symbol not exported') }.map { |row| row[1] }
    assert_includes scope, 'at::default_names'
    assert_equal [true, true, true], T.default_names(3).map(&:is_wildcard)
  end

  def test_release_tensor_impl_owns_reference
    tensor = T.ones([2])
    impl = tensor.unsafe_release_tensor_impl
    GC.start
    assert_equal [2], T::Tensor.wrap_tensor_impl(impl).sizes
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
