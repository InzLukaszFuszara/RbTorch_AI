# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Porównanie sześciu typów z kodem LibTorch i testy granic konwersji.
class ConversionsTest < Minitest::Test
  C = RbTorchAI::C10
  REDUCED = [C::Half, C::BFloat16, C::Float8E4M3FN, C::Float8E4M3FNUZ, C::Float8E5M2, C::Float8E5M2FNUZ].freeze

  def test_reference
    reference = ENV.fetch('IMPLEMENTED_REFERENCE') { skip 'Brak wyników programu C++' }
    actual = REDUCED.flat_map { |type| operations(type.new(2.0)) }
    meta = C::SymbolicShapeMeta.new
    actual.push(meta.dim, meta.numel.expect_int, meta.has_numel ? 1 : 0)
    assert_equal reference.split.map(&:to_f), actual
  end

  def test_shape_flags
    meta = C::SymbolicShapeMeta.new
    %w[contiguous channels_last channels_last_3d channels_last_contiguous channels_last_3d_contiguous
       non_overlapping_and_dense].each do |flag|
      meta.public_send("assume_#{flag}", C::SymBool.new(false))
      assert meta.public_send("has_is_#{flag}")
      refute meta.public_send("is_#{flag}").expect_bool
    end
  end

  def test_shape_copy
    meta = C::SymbolicShapeMeta.new
    meta.assume_contiguous
    copy = C::SymbolicShapeMeta.new(meta)
    meta.refresh_contiguous
    refute meta.has_is_contiguous
    assert copy.has_is_contiguous
    copy.close
    assert_raises(RuntimeError) { copy.dim }
  end

  def test_casts
    assert_equal 255, C.convert(:uint8, -1)
    assert_raises(RuntimeError) { C.checked_convert(:int8, 128, 'int8') }
    assert C::StaticCastWithInterType.apply(:bool, Complex(0, 1))
    assert C.overflows(:int8, 128)
    assert C.overflows(:int16, 1.0e8)
    assert C.overflows(:int32, Complex(0, 1))
    refute C.overflows(:uint8, false)
  end

  def test_bounds
    assert C.less_than_lowest(:uint8, -1)
    assert C.less_than_lowest(:int8, -129)
    refute C.less_than_lowest(:uint8, 0, false, true)
    refute C.less_than_lowest(:int8, 128, false, true)
    assert C.greater_than_max(:int16, 32_768)
    assert C.signs_differ(-9, 0)
  end

  def test_buffers
    { int64: -9, float32: 0.25, qint8: -2, qint32: -1001, quint8: 254, quint4x2: 17,
      quint2x4: 85 }.each do |type, value|
      bytes = C.cast_and_store(type, value)
      assert_equal value, C.fetch_and_cast(type, bytes)
    end
    assert_raises(TypeError) { C.fetch_and_cast(:int64, 'x') }
  end

  def test_complex
    z = C::ComplexHalf.new(C::Half.new(1), C::Half.new(2))
    other = C::ComplexHalf.new(C::ComplexLiterals.if_float(2))
    z.add!(other).sub!(other).mul!(other)
    assert_equal(-4, z.real.to_float)
    assert_equal 2, z.imag.to_float
  end

  def test_literals
    value = C::ComplexFloat.new(C::ComplexLiterals.id(3.0))
    assert_equal 3, C::Complex.new(value).imag
    assert_equal 3, C::ComplexHalf.new(value).to_complex.imag
    assert_equal 2, C.polar(2.0, 0.0).real
  end

  def test_default_construction
    REDUCED.each { |type| assert_instance_of type, type.new }
    assert_instance_of C::Float8E8M0FNU, C::Float8E8M0FNU.new
    assert_equal 0, C::Float4E2M1FNX2.new.val_
    assert_equal 255, C::Float4E2M1FNX2.new(255).val_
  end

  def test_alignment
    assert C::LLVM.is_int(4, -8)
    refute C::LLVM.is_uint(4, 16)
    assert C::LLVM.is_shifted_int(4, 2, -32)
    refute C::LLVM.is_shifted_uint(4, 2, 3)
    assert_equal 16, C::LLVM.align_addr(13, 8)
    assert_equal 3, C::LLVM.alignment_adjustment(13, 8)
  end

  private

  def operations(rhs)
    value = [7.5]
    results = %i[add! sub! mul! div!].map { |op| C.public_send(op, value, rhs) }
    results << C::StaticCastWithInterType.apply(:complex32, rhs).real.to_float
  end
end
