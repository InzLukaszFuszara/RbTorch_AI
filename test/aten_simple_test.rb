# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'
require_relative 'aten_simple_cases'

# Piąta partia 1.4: Context, wątki, wersje, metody Tensor i funkcje wolne ATen.
class AtenSimpleTest < Minitest::Test
  T = RbTorchAI
  REFERENCE = ENV.fetch('ATEN_SIMPLE_REFERENCE', nil)
  X = AtenSimpleCases::X
  CASES = AtenSimpleCases::CASES

  def test_manifest
    entries = rows('aten-implemented-5')
    assert_equal 215, entries.size
    assert_equal({ 'native' => 214, 'adapter' => 1 }, entries.map { |row| row[4] }.tally)
    earlier = ['', '-2', '-3', '-4'].flat_map { |suffix| rows("aten-implemented#{suffix}").map(&:first) }
    assert_empty earlier & entries.map(&:first)
  end

  def test_registry_and_visibility
    registry = rows('aten-overloads').to_h { |row| [row.first, row] }
    rows('aten-implemented-5').each do |id, cpp, sig, ruby|
      assert_equal [cpp, sig, 'candidate'], registry.fetch(id).values_at(1, 2, 5)
      assert_includes registry.fetch(id)[4].split(' | '), ruby
      assert visible?(ruby), ruby
    end
  end

  REFERENCE&.each_line(chomp: true) do |line|
    name, value = line.split("\t", 2)
    define_method("test_reference_#{name}") { assert_equal value, CASES.fetch(name).call.inspect }
  end

  def test_context_setters_restore_state
    context = T.global_context
    before = context.deterministic_algorithms
    context.set_deterministic_algorithms(true, true)
    assert context.deterministic_algorithms
    assert context.deterministic_algorithms_warn_only
  ensure
    context.set_deterministic_algorithms(before, false)
  end

  def test_backend_names
    assert_equal 'at::LinalgBackend::Default', T.linalg_backend_to_string('at::LinalgBackend::Default')
    assert_raises(TypeError) { T.linalg_backend_to_string('Default') }
  end

  def test_owned_context_is_separate
    owned = T::Context.new
    owned.set_benchmark_limit_cudnn(3)
    assert_equal 3, owned.benchmark_limit_cudnn
    refute_equal 3, T.global_context.benchmark_limit_cudnn
  end

  def test_tensor_methods
    x = X.call
    assert_same x, T.get_tensor_base(x)
    assert_equal :float64, x.dtype
    assert_equal 'meta', x.meta.device
    x._set_neg(true)
    assert x.is_neg
    assert_kind_of T::TensorOptions, x.options
  end

  def test_errors_and_defaults
    # LIBTORCH z cuDNN (pełne koło torch w wariantach CUDA/Python) zwraca wersję zamiast błędu.
    if T::Context.has_cudnn
      assert_kind_of Integer, T::Context.version_cudnn
    else
      assert_raises(RuntimeError) { T::Context.version_cudnn }
    end
    assert_raises(RuntimeError) { T.check_dim_size(X.call, 2, 0, 5) }
    assert_raises(RuntimeError) { T.assert_no_overlap(X.call.tap { |x| @x = x }, @x) }
    assert_nil T.device_of(nil)
    assert_raises(TypeError) { T.divup(1) }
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
