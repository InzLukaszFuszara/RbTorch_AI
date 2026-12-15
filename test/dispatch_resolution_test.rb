# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Wyniki odpowiadają programowi C++ z LibTorch 2.8.0 na tych samych danych
# (audit/README.md, sekcja „Weryfikacja przeciążeń 1.4”).
class DispatchResolutionTest < Minitest::Test
  T = RbTorchAI

  def matrix
    T.arange(1, 7, dtype: :float64).reshape([2, 3])
  end

  # at::randint(3, {2, 3}, at::TensorOptions()) -> Float, at::randint(3, {2, 3}) -> Long
  def test_empty_tensor_options_pass_none
    assert_equal :float32, T.randint(3, [2, 3], T::TensorOptions.new).scalar_type
    assert_equal :int64, T.randint(3, [2, 3]).scalar_type
    assert_equal :float32, T.empty([2], T::TensorOptions.new).scalar_type
  end

  # t.new_ones({2}, at::TensorOptions()) -> Double, .dtype(kLong) -> Long
  def test_new_ones_expands_options
    x = matrix
    assert_equal :float64, x.new_ones([2], T::TensorOptions.new).scalar_type
    assert_equal :int64, x.new_ones([2], T::TensorOptions.new.dtype(:int64)).scalar_type
  end

  # t.to(at::TensorOptions()) -> Double, .dtype(kFloat) -> Float
  def test_to_expands_options
    x = matrix
    assert_equal :float64, x.to(T::TensorOptions.new).scalar_type
    assert_equal :float32, x.to(T::TensorOptions.new.dtype(:float32)).scalar_type
  end

  # Tensor::random_(int64_t to, optional<Generator>) samples [0, to)
  def test_fewest_defaults_choose_random_to
    x = matrix
    x.random_(5, nil)
    assert_operator x.max.item, :<, 5
  end

  # at::prod_out(out, t, at::kDouble) -> 720
  def test_prod_out_with_dtype
    out = T.empty([0], dtype: :float64)
    assert_in_delta 720.0, T.prod_out(out, matrix, :float64).item
  end

  # Tensor::sum(DimnameList) with Dimname("A") -> sizes [3]
  def test_dimname_arguments
    named = matrix.refine_names(%w[A B])
    assert_equal [3], named.sum(['A']).sizes
    assert_equal [3], named.sum([named.names[0]]).sizes
    assert_equal [3], named.sum(['dimname::A']).sizes
    assert_equal [3], named.sum([:A]).sizes
  end

  # at::resize_out returns self (LibTorch 2.8.0), the boxed kernel returns out.
  def test_resize_out_returns_self
    x = matrix
    out = T.empty([0], dtype: :float64)
    assert T.resize_out(out, x, [2, 3], nil).equal?(x)
    assert_equal [2, 3], out.sizes
  end
end
