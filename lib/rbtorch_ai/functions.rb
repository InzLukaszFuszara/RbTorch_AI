# frozen_string_literal: true

# Generowane przez tools/c10_more.py.
module RbTorchAI
  # Funkcje i typy c10.
  module C10
    ##
    # :singleton-method: can_cast
    #
    # Odpowiednik c10::canCast.

    ##
    # :singleton-method: canonical_axis_index_
    #
    # Odpowiednik c10::canonical_axis_index_.

    ##
    # :singleton-method: compute_dispatch_key
    #
    # Odpowiednik c10::computeDispatchKey.
    # Przyjmuje typ, układ i urządzenie. nil oznacza brak opcji.

    ##
    # :singleton-method: contains_any_type
    #
    # Odpowiednik c10::containsAnyType.

    ##
    # :singleton-method: contiguous_strides
    #
    # Odpowiednik c10::contiguous_strides.

    ##
    # :singleton-method: device
    #
    # Odpowiednik c10::device.

    ##
    # :singleton-method: device_index
    #
    # Odpowiednik c10::device_index.

    ##
    # :singleton-method: device_or_default
    #
    # Odpowiednik c10::device_or_default.

    ##
    # :singleton-method: device_type_name
    #
    # Odpowiednik c10::DeviceTypeName.
    # Przyjmuje nazwę DeviceType małymi literami, np. :metal, albo opis urządzenia.

    ##
    # :singleton-method: dispatch_key_to_backend
    #
    # Odpowiednik c10::dispatchKeyToBackend.

    ##
    # :singleton-method: dispatch_key_to_device_type
    #
    # Odpowiednik c10::dispatchKeyToDeviceType.

    ##
    # :singleton-method: dispatch_key_to_layout
    #
    # Odpowiednik c10::dispatchKeyToLayout.

    ##
    # :singleton-method: dispatch_key_to_tensor_options
    #
    # Odpowiednik c10::dispatchKeyToTensorOptions.

    ##
    # :singleton-method: dtype
    #
    # Odpowiednik c10::dtype.

    ##
    # :singleton-method: dtype_or_default
    #
    # Odpowiednik c10::dtype_or_default.

    ##
    # :singleton-method: element_size
    #
    # Odpowiednik c10::elementSize.
    # Typ podaje się nazwą LibTorch, np. :float32; nil oznacza ScalarType::Undefined.

    ##
    # :singleton-method: element_type_can_be_inferred_from_members
    #
    # Odpowiednik c10::elementTypeCanBeInferredFromMembers.

    ##
    # :singleton-method: ends_with
    #
    # Odpowiednik c10::ends_with.

    ##
    # :singleton-method: get_approximate_time
    #
    # Odpowiednik c10::getApproximateTime.

    ##
    # :singleton-method: get_backend_key_set_from_autograd
    #
    # Odpowiednik c10::getBackendKeySetFromAutograd.

    ##
    # :singleton-method: get_channels_last_strides_2d
    #
    # Odpowiednik c10::get_channels_last_strides_2d.

    ##
    # :singleton-method: get_channels_last_strides_3d
    #
    # Odpowiednik c10::get_channels_last_strides_3d.

    ##
    # :singleton-method: get_contiguous_memory_format
    #
    # Odpowiednik c10::get_contiguous_memory_format.

    ##
    # :singleton-method: get_default_complex_dtype
    #
    # Odpowiednik c10::get_default_complex_dtype.

    ##
    # :singleton-method: get_default_dtype
    #
    # Odpowiednik c10::get_default_dtype.

    ##
    # :singleton-method: get_default_dtype_as_scalartype
    #
    # Odpowiednik c10::get_default_dtype_as_scalartype.

    ##
    # :singleton-method: get_dispatch_table_index_for_dispatch_key
    #
    # Odpowiednik c10::getDispatchTableIndexForDispatchKey.

    ##
    # :singleton-method: get_dtype_names
    #
    # Odpowiednik c10::getDtypeNames.
    # Zwraca parę nazw typu używaną przez LibTorch.

    ##
    # :singleton-method: get_privateuse1_backend
    #
    # Odpowiednik c10::get_privateuse1_backend.

    ##
    # :singleton-method: get_runtime_dispatch_key_set
    #
    # Odpowiednik c10::getRuntimeDispatchKeySet.

    ##
    # :singleton-method: get_time
    #
    # Odpowiednik c10::getTime.

    ##
    # :singleton-method: get_time_since_epoch
    #
    # Odpowiednik c10::getTimeSinceEpoch.

    ##
    # :singleton-method: guard_or_false
    #
    # Odpowiednik c10::guard_or_false.

    ##
    # :singleton-method: guard_or_true
    #
    # Odpowiednik c10::guard_or_true.

    ##
    # :singleton-method: guard_size_oblivious
    #
    # Odpowiednik c10::guard_size_oblivious.

    ##
    # :singleton-method: highest_priority_backend_type_id
    #
    # Odpowiednik c10::highestPriorityBackendTypeId.

    ##
    # :singleton-method: is_alias_dispatch_key
    #
    # Odpowiednik c10::isAliasDispatchKey.

    ##
    # :singleton-method: is_backend_dispatch_key
    #
    # Odpowiednik c10::isBackendDispatchKey.

    ##
    # :singleton-method: is_barebones_unsigned_type
    #
    # Odpowiednik c10::isBarebonesUnsignedType.

    ##
    # :singleton-method: is_bits_type
    #
    # Odpowiednik c10::isBitsType.

    ##
    # :singleton-method: is_channels_last_strides_2d
    #
    # Odpowiednik c10::is_channels_last_strides_2d.

    ##
    # :singleton-method: is_channels_last_strides_3d
    #
    # Odpowiednik c10::is_channels_last_strides_3d.

    ##
    # :singleton-method: is_complex_type
    #
    # Odpowiednik c10::isComplexType.

    ##
    # :singleton-method: is_contiguous_strides
    #
    # Odpowiednik c10::is_contiguous_strides.

    ##
    # :singleton-method: is_float8_type
    #
    # Odpowiednik c10::isFloat8Type.

    ##
    # :singleton-method: is_floating_type
    #
    # Odpowiednik c10::isFloatingType.

    ##
    # :singleton-method: is_included_in_alias
    #
    # Odpowiednik c10::isIncludedInAlias.
    # Przyjmuje także klucze aliasów i Undefined, jak LibTorch.

    ##
    # :singleton-method: is_integral_type
    #
    # Odpowiednik c10::isIntegralType.
    # Typ podaje się nazwą LibTorch, np. :float32; nil oznacza ScalarType::Undefined.

    ##
    # :singleton-method: is_negative
    #
    # Odpowiednik c10::is_negative.

    ##
    # :singleton-method: is_per_backend_functionality_key
    #
    # Odpowiednik c10::isPerBackendFunctionalityKey.

    ##
    # :singleton-method: is_print
    #
    # Odpowiednik c10::isPrint.

    ##
    # :singleton-method: is_privateuse1_backend_registered
    #
    # Odpowiednik c10::is_privateuse1_backend_registered.

    ##
    # :singleton-method: is_q_int_type
    #
    # Odpowiednik c10::isQIntType.

    ##
    # :singleton-method: is_reduced_floating_type
    #
    # Odpowiednik c10::isReducedFloatingType.

    ##
    # :singleton-method: is_signed_type
    #
    # Odpowiednik c10::isSignedType.

    ##
    # :singleton-method: is_underlying
    #
    # Odpowiednik c10::isUnderlying.

    ##
    # :singleton-method: is_valid_device_type
    #
    # Odpowiednik c10::isValidDeviceType.
    # Przyjmuje nazwę DeviceType małymi literami, np. :metal, albo opis urządzenia.

    ##
    # :singleton-method: layout
    #
    # Odpowiednik c10::layout.

    ##
    # :singleton-method: layout_or_default
    #
    # Odpowiednik c10::layout_or_default.

    ##
    # :singleton-method: legacy_extract_dispatch_key
    #
    # Odpowiednik c10::legacyExtractDispatchKey.

    ##
    # :singleton-method: maybe_wrap_dim
    #
    # Odpowiednik c10::maybe_wrap_dim.
    # Przyjmuje wymiar, rangę i opcjonalną flagę wrap_scalar.

    ##
    # :singleton-method: memory_format
    #
    # Odpowiednik c10::memory_format.

    ##
    # :singleton-method: multiply_integers
    #
    # Odpowiednik c10::multiply_integers.
    # Mnoży wartości int64 z kontrolą przepełnienia.

    ##
    # :singleton-method: num_per_backend_functionality_keys
    #
    # Odpowiednik c10::numPerBackendFunctionalityKeys.

    ##
    # :singleton-method: numelements_between_dim
    #
    # Odpowiednik c10::numelements_between_dim.

    ##
    # :singleton-method: numelements_from_dim
    #
    # Odpowiednik c10::numelements_from_dim.

    ##
    # :singleton-method: numelements_to_dim
    #
    # Odpowiednik c10::numelements_to_dim.

    ##
    # :singleton-method: opt_type_meta_to_scalar_type
    #
    # Odpowiednik c10::optTypeMetaToScalarType.

    ##
    # :singleton-method: parse_dispatch_key
    #
    # Odpowiednik c10::parseDispatchKey.

    ##
    # :singleton-method: pinned_memory_or_default
    #
    # Odpowiednik c10::pinned_memory_or_default.

    ##
    # :singleton-method: promote_types
    #
    # Odpowiednik c10::promoteTypes.

    ##
    # :singleton-method: requires_grad
    #
    # Odpowiednik c10::requires_grad.

    ##
    # :singleton-method: runtime_dispatch_key_set_has
    #
    # Odpowiednik c10::runtimeDispatchKeySetHas.
    # Przyjmuje także klucze aliasów i Undefined, jak LibTorch.

    ##
    # :singleton-method: scalar_to_tensor
    #
    # Odpowiednik c10::scalar_to_tensor.

    ##
    # :singleton-method: scalar_type_from_jit_type
    #
    # Odpowiednik c10::scalarTypeFromJitType.

    ##
    # :singleton-method: signum
    #
    # Odpowiednik c10::signum.

    ##
    # :singleton-method: size_between_dim_
    #
    # Odpowiednik c10::size_between_dim_.

    ##
    # :singleton-method: size_from_dim_
    #
    # Odpowiednik c10::size_from_dim_.

    ##
    # :singleton-method: size_to_dim_
    #
    # Odpowiednik c10::size_to_dim_.

    ##
    # :singleton-method: split
    #
    # Odpowiednik c10::split.

    ##
    # :singleton-method: starts_with
    #
    # Odpowiednik c10::starts_with.

    ##
    # :singleton-method: statically_known_true
    #
    # Odpowiednik c10::statically_known_true.

    ##
    # :singleton-method: sum_integers
    #
    # Odpowiednik c10::sum_integers.
    # Sumuje wartości int64 z kontrolą przepełnienia.

    ##
    # :singleton-method: sym_eq
    #
    # Odpowiednik c10::sym_eq.

    ##
    # :singleton-method: sym_ge
    #
    # Odpowiednik c10::sym_ge.

    ##
    # :singleton-method: sym_gt
    #
    # Odpowiednik c10::sym_gt.

    ##
    # :singleton-method: sym_le
    #
    # Odpowiednik c10::sym_le.

    ##
    # :singleton-method: sym_lt
    #
    # Odpowiednik c10::sym_lt.

    ##
    # :singleton-method: sym_ne
    #
    # Odpowiednik c10::sym_ne.

    ##
    # :singleton-method: to_backend_component
    #
    # Odpowiednik c10::toBackendComponent.

    ##
    # :singleton-method: to_complex_type
    #
    # Odpowiednik c10::toComplexType.

    ##
    # :singleton-method: to_functionality_key
    #
    # Odpowiednik c10::toFunctionalityKey.

    ##
    # :singleton-method: to_q_int_type
    #
    # Odpowiednik c10::toQIntType.

    ##
    # :singleton-method: to_real_value_type
    #
    # Odpowiednik c10::toRealValueType.

    ##
    # :singleton-method: to_underlying
    #
    # Odpowiednik c10::toUnderlying.

    ##
    # :singleton-method: try_scalar_type_from_jit_type
    #
    # Odpowiednik c10::tryScalarTypeFromJitType.

    ##
    # :singleton-method: try_to_number
    #
    # Odpowiednik c10::tryToNumber.
    # Przekaż napis i :int64 lub :float64. Niepoprawny zapis daje nil.

    ##
    # :singleton-method: type_kind_to_string
    #
    # Odpowiednik c10::typeKindToString.

    ##
    # :singleton-method: type_meta_to_scalar_type
    #
    # Odpowiednik c10::typeMetaToScalarType.

    ##
    # :singleton-method: unify_types
    #
    # Odpowiednik c10::unifyTypes.

    ##
    # :singleton-method: unshaped_type
    #
    # Odpowiednik c10::unshapedType.

    # Stan obowiązuje wewnątrz bloku przekazanego do new.
    class AutoFwGradMode
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::AutoFwGradMode::AutoFwGradMode.
    end

    # Stan obowiązuje wewnątrz bloku przekazanego do new.
    class AutoGradMode
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::AutoGradMode::AutoGradMode.
    end

    # Zdarzenie urządzenia. new przyjmuje urządzenie oraz opcjonalną flagę :pytorch_default lub :backend_default.
    class Event
      ##
      # :method: block
      #
      # Odpowiednik c10::Event::block.

      ##
      # :method: device
      #
      # Odpowiednik c10::Event::device.

      ##
      # :method: device_index
      #
      # Odpowiednik c10::Event::device_index.

      ##
      # :method: device_type
      #
      # Odpowiednik c10::Event::device_type.

      ##
      # :method: elapsed_time
      #
      # Odpowiednik c10::Event::elapsedTime.

      ##
      # :method: event_id
      #
      # Odpowiednik c10::Event::eventId.

      ##
      # :method: flag
      #
      # Odpowiednik c10::Event::flag.

      ##
      # :method: query
      #
      # Odpowiednik c10::Event::query.

      ##
      # :method: record
      #
      # Odpowiednik c10::Event::record.

      ##
      # :method: record_once
      #
      # Odpowiednik c10::Event::recordOnce.

      ##
      # :method: synchronize
      #
      # Odpowiednik c10::Event::synchronize.

      ##
      # :method: was_marked_for_recording
      #
      # Odpowiednik c10::Event::was_marked_for_recording.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::Event::Event.
    end

    # Stan wątku. Do zmian ograniczonych blokiem użyj AutoGradMode.
    module GradMode
      ##
      # :singleton-method: is_enabled
      #
      # Odpowiednik c10::GradMode::is_enabled.

      ##
      # :singleton-method: set_enabled
      #
      # Odpowiednik c10::GradMode::set_enabled.
    end

    # Stan obowiązuje wewnątrz bloku przekazanego do new.
    class MultiStreamGuard
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::MultiStreamGuard::MultiStreamGuard.
    end

    # Stan obowiązuje wewnątrz bloku przekazanego do new.
    class OptionalStreamGuard
      ##
      # :method: current_stream
      #
      # Odpowiednik c10::OptionalStreamGuard::current_stream.

      ##
      # :method: original_stream
      #
      # Odpowiednik c10::OptionalStreamGuard::original_stream.

      ##
      # :method: reset
      #
      # Odpowiednik c10::OptionalStreamGuard::reset.

      ##
      # :method: reset_stream
      #
      # Odpowiednik c10::OptionalStreamGuard::reset_stream.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::OptionalStreamGuard::OptionalStreamGuard.
    end

    # Stan obowiązuje wewnątrz bloku przekazanego do new.
    class ParallelGuard
      ##
      # :singleton-method: is_enabled
      #
      # Odpowiednik c10::ParallelGuard::is_enabled.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::ParallelGuard::ParallelGuard.
    end

    # Stan obowiązuje wewnątrz bloku przekazanego do new.
    class StreamGuard
      ##
      # :method: current_device
      #
      # Odpowiednik c10::StreamGuard::current_device.

      ##
      # :method: current_stream
      #
      # Odpowiednik c10::StreamGuard::current_stream.

      ##
      # :method: original_device
      #
      # Odpowiednik c10::StreamGuard::original_device.

      ##
      # :method: original_stream
      #
      # Odpowiednik c10::StreamGuard::original_stream.

      ##
      # :method: reset_stream
      #
      # Odpowiednik c10::StreamGuard::reset_stream.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::StreamGuard::StreamGuard.
    end

    # Licznik wersji uint32. Konstruktor bez argumentów tworzy wyłączony licznik.
    class VariableVersion
      ##
      # :method: bump
      #
      # Odpowiednik c10::VariableVersion::bump.

      ##
      # :method: current_version
      #
      # Odpowiednik c10::VariableVersion::current_version.

      ##
      # :method: enabled
      #
      # Odpowiednik c10::VariableVersion::enabled.

      ##
      # :method: set_version
      #
      # Odpowiednik c10::VariableVersion::set_version.

      ##
      # :method: unique
      #
      # Odpowiednik c10::VariableVersion::unique.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::VariableVersion::VariableVersion.
    end
  end
end
