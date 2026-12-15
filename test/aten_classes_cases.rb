# frozen_string_literal: true

# Wyrażenia Ruby dla wierszy tools/aten_classes_reference.cpp.
module AtenClassesCases
  T = RbTorchAI
  X = -> { T.arange(6, dtype: :float64).reshape([2, 3]) }
  GEOMETRY = -> { T::TensorGeometry.new(X.call) }
  ITERATOR = lambda do
    config = T::TensorIteratorConfig.new
    config.add_output(T.empty([0], dtype: :float64)).add_const_input(X.call)
    config.add_const_input(T.ones([3], dtype: :float64)).build
  end
  CASES = {
    'geometry_sizes' => -> { GEOMETRY.call.sizes },
    'geometry_strides' => -> { GEOMETRY.call.strides },
    'geometry_numel' => -> { GEOMETRY.call.numel },
    'geometry_dim' => -> { GEOMETRY.call.dim },
    'geometry_size' => -> { GEOMETRY.call.size(1) },
    'geometry_stride' => -> { GEOMETRY.call.stride(0) },
    'geometry_offset' => -> { GEOMETRY.call.storage_offset },
    'geometry_contiguous' => -> { GEOMETRY.call.is_contiguous },
    'transpose_strides' => -> { GEOMETRY.call.transpose(0, 1).strides },
    'transpose_contiguous' => -> { GEOMETRY.call.transpose(0, 1).is_contiguous },
    'iter_ndim' => -> { ITERATOR.call.ndim },
    'iter_numel' => -> { ITERATOR.call.numel },
    'iter_ntensors' => -> { ITERATOR.call.ntensors },
    'iter_ninputs' => -> { ITERATOR.call.ninputs },
    'iter_noutputs' => -> { ITERATOR.call.noutputs },
    'iter_shape' => -> { ITERATOR.call.shape },
    'iter_common_dtype' => -> { ITERATOR.call.common_dtype },
    'iter_output_sizes' => -> { ITERATOR.call.output(0).sizes },
    'iter_contiguous' => -> { ITERATOR.call.is_contiguous },
    'iter_trivial_1d' => -> { ITERATOR.call.is_trivial_1d },
    'iter_32bit' => -> { ITERATOR.call.can_use_32bit_indexing },
    'iter_output_elements' => -> { ITERATOR.call.num_output_elements },
    'iter_element_size' => -> { ITERATOR.call.element_size(1) },
    'iter_is_scalar' => -> { ITERATOR.call.is_scalar(1) },
    'iter_strides' => -> { ITERATOR.call.get_strides },
    'iter_inner_strides' => -> { ITERATOR.call.get_inner_strides },
    'iter_first_dim' => -> { ITERATOR.call.has_contiguous_first_dim },
    'iter_dim_to_split' => -> { ITERATOR.call.get_dim_to_split },
    'iter_operand_defined' => -> { ITERATOR.call.operand(0).is_type_defined },
    'binary_shape' => -> { AtenClassesCases.binary.shape },
    'binary_ninputs' => -> { AtenClassesCases.binary.ninputs },
    'type_string' => -> { T.cpu(:float64).to_string },
    'type_is_cuda' => -> { T.cpu(:float64).is_cuda },
    'type_is_sparse' => -> { T.cpu(:float64).is_sparse },
    'type_scalar' => -> { T.cpu(:float64).scalar_type },
    'tensor_type' => -> { X.call.type.to_string },
    'generator_seed' => -> { T::CPUGeneratorImpl.new(42).current_seed },
    'generator_random' => -> { T::CPUGeneratorImpl.new(42).random },
    'generator_random64' => -> { T::CPUGeneratorImpl.new(42).tap(&:random).random64 },
    'expand_size' => -> { T.expand_size(T.ones([3], dtype: :float64), [2, 3]).sizes },
    'expand_size_api' => -> { T.expand_size(T.ones([3], dtype: :float64), [2, 3], 'api').strides },
    'expand_inplace' => -> { T.expand_inplace(X.call, T.ones([3], dtype: :float64)).sizes },
    'expand_inplace_pair' => lambda {
      T.expand_inplace(X.call, T.ones([3], dtype: :float64), T.ones([2, 1], dtype: :float64)).map(&:sizes)
    },
    'expand_outplace' => lambda {
      T.expand_outplace(T.ones([3], dtype: :float64), T.ones([2, 1], dtype: :float64)).map(&:sizes)
    },
    'expand_outplace_triple' => lambda {
      T.expand_outplace(T.ones([3], dtype: :float64), T.ones([2, 1], dtype: :float64), X.call).map(&:strides)
    },
    'expect_contiguous' => -> { X.call.transpose(0, 1).expect_contiguous(:contiguous).strides },
    'borrow_optional' => -> { T.borrow_from_optional_tensor(nil) },
    'check_dim' => -> { T.check_dim('api', X.call, 'x', 1, 2) }
  }.freeze

  def self.binary
    T::TensorIterator.binary_op(T.empty([0], dtype: :float64), X.call, T.ones([3], dtype: :float64))
  end
end
