# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Funkcje wolne c10 i stan wątku na CPU.
class FunctionsTest < Minitest::Test
  C = RbTorchAI::C10

  def test_promotion
    assert_equal :float32, C.promote_types(:float32, :int64)
    assert_equal :complex128, C.to_complex_type(:float64)
    refute C.can_cast(:float32, :int64)
  end

  def test_dtype
    assert C.is_floating_type(:float64)
    assert_equal 8, C.element_size(:int64)
    refute C.is_integral_type(:bool)
    assert C.is_integral_type(:bool, true)
  end

  def test_dimensions
    assert_equal 2, C.maybe_wrap_dim(-1, 3)
    assert_equal 15, C.size_from_dim_(1, [2, 3, 5])
    assert_equal [15, 5, 1], C.contiguous_strides([2, 3, 5])
  end

  def test_cpp_reference
    expected = ENV.fetch('FUNCTIONS_REFERENCE') { skip 'Brak wyniku programu C++' }
    strides = C.get_channels_last_strides_3d([2, 5, 3, 4, 7])
    assert_equal expected.split.map(&:to_i), strides + [C.element_size(:complex128)]
  end

  def test_strides
    shape = [1, 3, 4, 5]
    strides = C.get_channels_last_strides_2d(shape)
    assert_equal [60, 1, 15, 3], strides
    assert C.is_channels_last_strides_2d(shape, strides)
  end

  def test_reductions
    assert_equal 1, C.multiply_integers([])
    assert_equal(-3, C.sum_integers([2, -5]))
    assert_equal(-10, C.multiply_integers([2, -5]))
  end

  def test_comparisons
    assert C.sym_ge(4, 4)
    refute C.sym_lt(4, -1)
    assert C.sym_ne(C::SymInt.new(2), C::SymInt.new(3)).expect_bool
  end

  def test_parse
    assert_equal(-13, C.try_to_number('-13', :int64))
    assert_in_delta 1.25, C.try_to_number('1.25', :float64)
    assert_nil C.try_to_number('abc', :int64)
  end

  def test_strings
    assert C.starts_with('żółć', 'ż')
    assert C.ends_with('żółć', 'ć')
    assert_equal %w[a b], C.split('a,b', ',')
  end

  def test_variable_version
    counter = C::VariableVersion.new(4)
    counter.bump
    assert_equal 5, counter.current_version
    counter.set_version(8)
    assert_equal 8, counter.current_version
    refute C::VariableVersion.new.enabled
  end

  def test_integer_overflow
    assert_raises(RuntimeError) { C.sum_integers([(2**63) - 1, 1]) }
    assert_raises(RuntimeError) { C.multiply_integers([-(2**63), -1]) }
    assert_raises(RuntimeError) { C::VariableVersion.new(2**32) }
  end

  def test_dispatch
    assert_equal :CPU, C.parse_dispatch_key(:CPU)
    assert_equal :CPU, C.compute_dispatch_key(:float32, :strided, :cpu)
    refute C.is_alias_dispatch_key(:CPU)
  end

  def test_unified_type
    type = C::IntType.get
    merged = C.unify_types(type, type)
    refute C.contains_any_type(merged)
    assert_equal 'IntType', C.type_kind_to_string(merged)
  end

  def test_cpu_event_metadata
    event = C::Event.new(:cpu)
    refute event.was_marked_for_recording
    assert_equal :cpu, event.device_type
    assert_equal :pytorch_default, event.flag
  end
end

# Zakresy strażników c10 w bloku Ruby.
class FunctionGuardsTest < Minitest::Test
  C = RbTorchAI::C10

  def test_grad_exception
    before = C::GradMode.is_enabled
    assert_raises(IndexError) do
      C::AutoGradMode.new(!before) do
        assert_equal !before, C::GradMode.is_enabled
        raise IndexError
      end
    end
    assert_equal before, C::GradMode.is_enabled
  end

  def test_parallel_scope
    before = C::ParallelGuard.is_enabled
    C::ParallelGuard.new(!before) { assert_equal !before, C::ParallelGuard.is_enabled }
    assert_equal before, C::ParallelGuard.is_enabled
  end

  def test_optional_stream
    C::OptionalStreamGuard.new do |guard|
      assert_nil guard.current_stream
      guard.reset_stream(C::Stream.new(:cpu))
      assert_instance_of C::Stream, guard.current_stream
      guard.reset
      assert_nil guard.original_stream
    end
  end

  def test_cpu_stream
    stream = C::Stream.new(:cpu)
    C::StreamGuard.new(stream) { |guard| assert_equal stream, guard.current_stream }
  end
end
