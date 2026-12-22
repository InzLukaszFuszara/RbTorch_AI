# frozen_string_literal: true

# Wyrażenia Ruby dla wierszy tools/aten_simple_reference.cpp.
module AtenSimpleCases
  T = RbTorchAI
  X = -> { T.arange(6, dtype: :float64).reshape([2, 3]) }
  CASES = {
    'divup' => -> { T.divup(7, 2) },
    'infer_size' => -> { T.infer_size([2, 1], [3]) },
    'infer_size_dimvector' => -> { T.infer_size_dimvector([4, 1], [1, 5]) },
    'infer_dense_strides' => -> { T.infer_dense_strides([2, 3], [1, 2]) },
    'are_expandable' => -> { T.are_expandable([2, 1], [3]) },
    'are_expandable_false' => -> { T.are_expandable([2], [3]) },
    'is_expandable_to' => -> { T.is_expandable_to([3], [2, 3]) },
    'geometry_is_contiguous' => -> { T.geometry_is_contiguous([2, 3], [1, 2]) },
    'numel' => -> { T.numel(X.call) },
    'is_complex' => -> { T.is_complex(X.call) },
    'is_signed' => -> { T.is_signed(X.call) },
    'is_floating_point' => -> { T.is_floating_point(X.call) },
    'is_conj' => -> { T.is_conj(X.call.conj) },
    'is_neg' => -> { T.is_neg(X.call) },
    'is_inference' => -> { T.is_inference(X.call) },
    'is_zerotensor' => -> { T._is_zerotensor(X.call) },
    'has_lapack' => -> { T.has_lapack },
    'has_mkl' => -> { T.has_mkl },
    'has_mkldnn' => -> { T.has_mkldnn },
    'has_openmp' => -> { T.has_openmp },
    'has_cuda' => -> { T.has_cuda },
    'has_xpu' => -> { T.has_xpu },
    'get_num_gpus' => -> { T.get_num_gpus },
    'get_mkl_version' => -> { T.get_mkl_version },
    'get_mkldnn_version' => -> { T.get_mkldnn_version },
    'get_openmp_version' => -> { T.get_openmp_version },
    'get_cxx_flags' => -> { T.get_cxx_flags },
    'get_cpu_capability' => -> { T.get_cpu_capability },
    'show_config' => -> { T.show_config },
    'tensor_double_sizes' => -> { T::ATen.tensor(2.5).sizes },
    'tensor_list_numel' => -> { T::ATen.tensor([1, 2, 3]).numel },
    'deterministic_algorithms' => -> { T.global_context.deterministic_algorithms },
    'allow_tf32_cublas' => -> { T.global_context.allow_tf32_cublas },
    'allow_fp16_reduction_cpu' => -> { T.global_context.allow_fp16_reduction_cpu },
    'user_enabled_mkldnn' => -> { T.global_context.user_enabled_mkldnn },
    'user_enabled_nnpack' => -> { T.global_context.user_enabled_nnpack },
    'benchmark_limit_cudnn' => -> { T.global_context.benchmark_limit_cudnn },
    'check_sparse_tensor_invariants' => -> { T.global_context.check_sparse_tensor_invariants },
    'blas_preferred_backend' => -> { T.global_context.blas_preferred_backend.to_s },
    'linalg_preferred_backend' => -> { T.global_context.linalg_preferred_backend.to_s },
    'has_lapack_static' => -> { T::Context.has_lapack },
    'version_after_add' => -> { X.call.tap { |x| x.add_(1) }._version },
    'to_string' => -> { X.call.to_string },
    'saved_hooks_enabled' => -> { T::SavedTensorDefaultHooks.is_enabled }
  }.freeze
end
