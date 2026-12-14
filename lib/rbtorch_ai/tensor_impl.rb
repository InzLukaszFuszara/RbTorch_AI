# frozen_string_literal: true

# Generowane przez tools/c10_impl.py.
module RbTorchAI
  # Uchwyt do pamięci i metadanych tensora.
  class Tensor
    ##
    # :method: get_intrusive_ptr
    #
    # Zwraca TensorImpl z własną silną referencją do obiektu C++.
  end

  module C10
    # Odczyt c10::TensorImpl.
    class TensorImpl
      ##
      # :method: allow_tensor_metadata_change
      #
      # Odpowiednik c10::TensorImpl::allow_tensor_metadata_change.

      ##
      # :method: dim
      #
      # Odpowiednik c10::TensorImpl::dim.

      ##
      # :method: dtype_initialized
      #
      # Odpowiednik c10::TensorImpl::dtype_initialized.

      ##
      # :method: has_named_tensor_meta
      #
      # Odpowiednik c10::TensorImpl::has_named_tensor_meta.

      ##
      # :method: has_storage
      #
      # Odpowiednik c10::TensorImpl::has_storage.

      ##
      # :method: has_symbolic_sizes_strides
      #
      # Odpowiednik c10::TensorImpl::has_symbolic_sizes_strides.

      ##
      # :method: is_conj
      #
      # Odpowiednik c10::TensorImpl::is_conj.

      ##
      # :method: is_cpu
      #
      # Odpowiednik c10::TensorImpl::is_cpu.

      ##
      # :method: is_cuda
      #
      # Odpowiednik c10::TensorImpl::is_cuda.

      ##
      # :method: is_empty
      #
      # Odpowiednik c10::TensorImpl::is_empty.

      ##
      # :method: is_hip
      #
      # Odpowiednik c10::TensorImpl::is_hip.

      ##
      # :method: is_hpu
      #
      # Odpowiednik c10::TensorImpl::is_hpu.

      ##
      # :method: is_inference
      #
      # Odpowiednik c10::TensorImpl::is_inference.

      ##
      # :method: is_ipu
      #
      # Odpowiednik c10::TensorImpl::is_ipu.

      ##
      # :method: is_lazy
      #
      # Odpowiednik c10::TensorImpl::is_lazy.

      ##
      # :method: is_maia
      #
      # Odpowiednik c10::TensorImpl::is_maia.

      ##
      # :method: is_meta
      #
      # Odpowiednik c10::TensorImpl::is_meta.

      ##
      # :method: is_metal
      #
      # Odpowiednik c10::TensorImpl::is_metal.

      ##
      # :method: is_mkldnn
      #
      # Odpowiednik c10::TensorImpl::is_mkldnn.

      ##
      # :method: is_mps
      #
      # Odpowiednik c10::TensorImpl::is_mps.

      ##
      # :method: is_mtia
      #
      # Odpowiednik c10::TensorImpl::is_mtia.

      ##
      # :method: is_neg
      #
      # Odpowiednik c10::TensorImpl::is_neg.

      ##
      # :method: is_nested
      #
      # Odpowiednik c10::TensorImpl::is_nested.

      ##
      # :method: is_non_overlapping_and_dense
      #
      # Odpowiednik c10::TensorImpl::is_non_overlapping_and_dense.

      ##
      # :method: is_privateuseone
      #
      # Odpowiednik c10::TensorImpl::is_privateuseone.

      ##
      # :method: is_quantized
      #
      # Odpowiednik c10::TensorImpl::is_quantized.

      ##
      # :method: is_sparse
      #
      # Odpowiednik c10::TensorImpl::is_sparse.

      ##
      # :method: is_sparse_compressed
      #
      # Odpowiednik c10::TensorImpl::is_sparse_compressed.

      ##
      # :method: is_sparse_csr
      #
      # Odpowiednik c10::TensorImpl::is_sparse_csr.

      ##
      # :method: is_strides_like_channels_last
      #
      # Odpowiednik c10::TensorImpl::is_strides_like_channels_last.

      ##
      # :method: is_strides_like_channels_last_3d
      #
      # Odpowiednik c10::TensorImpl::is_strides_like_channels_last_3d.

      ##
      # :method: is_ve
      #
      # Odpowiednik c10::TensorImpl::is_ve.

      ##
      # :method: is_vulkan
      #
      # Odpowiednik c10::TensorImpl::is_vulkan.

      ##
      # :method: is_wrapped_number
      #
      # Odpowiednik c10::TensorImpl::is_wrapped_number.

      ##
      # :method: is_xla
      #
      # Odpowiednik c10::TensorImpl::is_xla.

      ##
      # :method: is_xpu
      #
      # Odpowiednik c10::TensorImpl::is_xpu.

      ##
      # :method: numel
      #
      # Odpowiednik c10::TensorImpl::numel.

      ##
      # :method: requires_grad
      #
      # Odpowiednik c10::TensorImpl::requires_grad.

      ##
      # :method: sizes
      #
      # Odpowiednik c10::TensorImpl::sizes.

      ##
      # :method: storage_offset
      #
      # Odpowiednik c10::TensorImpl::storage_offset.

      ##
      # :method: strides
      #
      # Odpowiednik c10::TensorImpl::strides.

      ##
      # :method: support_as_strided
      #
      # Odpowiednik c10::TensorImpl::support_as_strided.

      ##
      # :method: sym_numel
      #
      # Odpowiednik c10::TensorImpl::sym_numel.

      ##
      # :method: sym_sizes
      #
      # Odpowiednik c10::TensorImpl::sym_sizes.

      ##
      # :method: sym_storage_offset
      #
      # Odpowiednik c10::TensorImpl::sym_storage_offset.

      ##
      # :method: sym_strides
      #
      # Odpowiednik c10::TensorImpl::sym_strides.

      ##
      # :method: unique_version
      #
      # Odpowiednik c10::TensorImpl::unique_version.

      ##
      # :method: key_set
      #
      # Odpowiednik c10::TensorImpl::key_set.

      ##
      # :method: device
      #
      # Odpowiednik c10::TensorImpl::device.

      ##
      # :method: device_type
      #
      # Odpowiednik c10::TensorImpl::device_type.

      ##
      # :method: get_device
      #
      # Odpowiednik c10::TensorImpl::get_device.

      ##
      # :method: itemsize
      #
      # Odpowiednik c10::TensorImpl::itemsize.

      ##
      # :method: storage
      #
      # Odpowiednik c10::TensorImpl::storage.

      ##
      # :method: storage_initialized
      #
      # Odpowiednik c10::TensorImpl::storage_initialized.

      ##
      # :method: size
      #
      # Odpowiednik c10::TensorImpl::size.

      ##
      # :method: stride
      #
      # Odpowiednik c10::TensorImpl::stride.

      ##
      # :method: sym_size
      #
      # Odpowiednik c10::TensorImpl::sym_size.

      ##
      # :method: is_contiguous
      #
      # Odpowiednik c10::TensorImpl::is_contiguous.
    end

    # Odczyt c10::Storage.
    class Storage
      ##
      # :method: device_type
      #
      # Odpowiednik c10::Storage::device_type.
    end

    # Odczyt c10::DispatchKeySet.
    class DispatchKeySet
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::DispatchKeySet::DispatchKeySet.

      ##
      # :method: empty
      #
      # Odpowiednik c10::DispatchKeySet::empty.

      ##
      # :method: raw_repr
      #
      # Odpowiednik c10::DispatchKeySet::raw_repr.

      ##
      # :method: index_of_highest_bit
      #
      # Odpowiednik c10::DispatchKeySet::indexOfHighestBit.

      ##
      # :method: get_backend_index
      #
      # Odpowiednik c10::DispatchKeySet::getBackendIndex.

      ##
      # :method: highest_backend_key
      #
      # Odpowiednik c10::DispatchKeySet::highestBackendKey.

      ##
      # :method: highest_functionality_key
      #
      # Odpowiednik c10::DispatchKeySet::highestFunctionalityKey.

      ##
      # :method: highest_priority_type_id
      #
      # Odpowiednik c10::DispatchKeySet::highestPriorityTypeId.

      ##
      # :method: has
      #
      # Odpowiednik c10::DispatchKeySet::has.

      ##
      # :method: add
      #
      # Odpowiednik c10::DispatchKeySet::add.

      ##
      # :method: remove
      #
      # Odpowiednik c10::DispatchKeySet::remove.

      ##
      # :method: has_all
      #
      # Odpowiednik c10::DispatchKeySet::has_all.

      ##
      # :method: is_superset_of
      #
      # Odpowiednik c10::DispatchKeySet::isSupersetOf.

      ##
      # :method: |
      #
      # Odpowiednik c10::DispatchKeySet::operator|.

      ##
      # :method: &
      #
      # Odpowiednik c10::DispatchKeySet::operator&.

      ##
      # :method: ^
      #
      # Odpowiednik c10::DispatchKeySet::operator^.

      ##
      # :method: -
      #
      # Odpowiednik c10::DispatchKeySet::operator-.

      ##
      # :method: ==
      #
      # Odpowiednik c10::DispatchKeySet::operator==.

      ##
      # :method: !=
      #
      # Odpowiednik c10::DispatchKeySet::operator!=.
    end
  end
end
