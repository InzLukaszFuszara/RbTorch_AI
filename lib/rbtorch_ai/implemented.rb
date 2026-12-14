# frozen_string_literal: true

# Generowane przez tools/c10_implemented.py.
module RbTorchAI
  # Typy i funkcje natywne c10.
  module C10
    ##
    # :singleton-method: add!
    #
    # Odpowiednik c10::operator+=.

    ##
    # :singleton-method: ambiguous_autogradother_kernel
    #
    # Odpowiednik c10::ambiguous_autogradother_kernel.

    ##
    # :singleton-method: backend_to_device_type
    #
    # Odpowiednik c10::backendToDeviceType.

    ##
    # :singleton-method: backend_to_dispatch_key
    #
    # Odpowiednik c10::backendToDispatchKey.

    ##
    # :singleton-method: bit_cast_double
    #
    # Odpowiednik c10::bit_cast.

    ##
    # :singleton-method: c10_flags_registry
    #
    # Odpowiednik c10::C10FlagsRegistry.

    ##
    # :singleton-method: cast_and_store
    #
    # Odpowiednik c10::cast_and_store.

    ##
    # :singleton-method: check_no_any
    #
    # Odpowiednik c10::checkNoAny.

    ##
    # :singleton-method: check_object_sort_schema
    #
    # Odpowiednik c10::checkObjectSortSchema.

    ##
    # :singleton-method: check_tensor_impl_sizes
    #
    # Odpowiednik c10::C10_TensorImpl_Size_Check_Dummy_Class::check_sizes.

    ##
    # :singleton-method: checked_convert
    #
    # Odpowiednik c10::checked_convert.

    ##
    # :singleton-method: collect_all
    #
    # Odpowiednik c10::collectAll.

    ##
    # :singleton-method: collect_any
    #
    # Odpowiednik c10::collectAny.

    ##
    # :singleton-method: command_line_flags_has_been_parsed
    #
    # Odpowiednik c10::CommandLineFlagsHasBeenParsed.

    ##
    # :singleton-method: convert
    #
    # Odpowiednik c10::convert.

    ##
    # :singleton-method: demangle
    #
    # Odpowiednik c10::demangle.

    ##
    # :singleton-method: demangle_type
    #
    # Odpowiednik c10::demangle_type.

    ##
    # :singleton-method: dispatch_trace_nesting_decr
    #
    # Odpowiednik c10::dispatch_trace_nesting_decr.

    ##
    # :singleton-method: dispatch_trace_nesting_incr
    #
    # Odpowiednik c10::dispatch_trace_nesting_incr.

    ##
    # :singleton-method: dispatch_trace_nesting_value
    #
    # Odpowiednik c10::dispatch_trace_nesting_value.

    ##
    # :singleton-method: div!
    #
    # Odpowiednik c10::operator/=.

    ##
    # :singleton-method: dtype_equal
    #
    # Odpowiednik c10::operator==.

    ##
    # :singleton-method: dtype_meta
    #
    # Odpowiednik c10::dtype.

    ##
    # :singleton-method: dtype_meta_or_default
    #
    # Odpowiednik c10::dtype_or_default.

    ##
    # :singleton-method: dtype_not_equal
    #
    # Odpowiednik c10::operator!=.

    ##
    # :singleton-method: fallthrough_kernel
    #
    # Odpowiednik c10::fallthrough_kernel.

    ##
    # :singleton-method: fetch_and_cast
    #
    # Odpowiednik c10::fetch_and_cast.

    ##
    # :singleton-method: find_schema_differences
    #
    # Odpowiednik c10::findSchemaDifferences.

    ##
    # :singleton-method: format_value
    #
    # Odpowiednik c10::toString.

    ##
    # :singleton-method: free_cuda_memory_callbacks_registry
    #
    # Odpowiednik c10::FreeCudaMemoryCallbacksRegistry.

    ##
    # :singleton-method: get_allocator
    #
    # Odpowiednik c10::GetAllocator.

    ##
    # :singleton-method: get_autocast_related_key_set_from_backend
    #
    # Odpowiednik c10::getAutocastRelatedKeySetFromBackend.

    ##
    # :singleton-method: get_autograd_key_from_backend
    #
    # Odpowiednik c10::getAutogradKeyFromBackend.

    ##
    # :singleton-method: get_autograd_related_key_set_from_backend
    #
    # Odpowiednik c10::getAutogradRelatedKeySetFromBackend.

    ##
    # :singleton-method: get_backtrace
    #
    # Odpowiednik c10::get_backtrace.

    ##
    # :singleton-method: get_custom_class_type
    #
    # Odpowiednik c10::getCustomClassType.

    ##
    # :singleton-method: get_custom_class_type_impl
    #
    # Odpowiednik c10::getCustomClassTypeImpl.

    ##
    # :singleton-method: get_fake_type_ptr
    #
    # Odpowiednik c10::getFakeTypePtr.

    ##
    # :singleton-method: get_fake_type_ptr_copy
    #
    # Odpowiednik c10::getFakeTypePtrCopy.

    ##
    # :singleton-method: get_fully_qualified_type_name
    #
    # Odpowiednik c10::util::get_fully_qualified_type_name.

    ##
    # :singleton-method: get_greater_than_comparator
    #
    # Odpowiednik c10::getGreaterThanComparator.

    ##
    # :singleton-method: get_hash
    #
    # Odpowiednik c10::get_hash.

    ##
    # :singleton-method: get_lazy_backtrace
    #
    # Odpowiednik c10::get_lazy_backtrace.

    ##
    # :singleton-method: get_less_than_comparator
    #
    # Odpowiednik c10::getLessThanComparator.

    ##
    # :singleton-method: get_storage_impl_create
    #
    # Odpowiednik c10::GetStorageImplCreate.

    ##
    # :singleton-method: get_string_to_dtype_map
    #
    # Odpowiednik c10::getStringToDtypeMap.

    ##
    # :singleton-method: get_type_index
    #
    # Odpowiednik c10::util::get_type_index.

    ##
    # :singleton-method: get_type_ptr
    #
    # Odpowiednik c10::getTypePtr.

    ##
    # :singleton-method: get_type_ptr_copy
    #
    # Odpowiednik c10::getTypePtrCopy.

    ##
    # :singleton-method: get_warn_always
    #
    # Odpowiednik c10::WarningUtils::get_warnAlways.

    ##
    # :singleton-method: greater_than_max
    #
    # Odpowiednik c10::greater_than_max.

    ##
    # :singleton-method: hash_combine
    #
    # Odpowiednik c10::hash_combine.

    ##
    # :singleton-method: hash_value
    #
    # Odpowiednik c10::hash::tuple_hash::operator().

    ##
    # :singleton-method: infer_function_schema_flattened_returns
    #
    # Odpowiednik c10::inferFunctionSchemaFlattenedReturns.

    ##
    # :singleton-method: infer_function_schema_single_return
    #
    # Odpowiednik c10::inferFunctionSchemaSingleReturn.

    ##
    # :singleton-method: init_caffe_logging
    #
    # Odpowiednik c10::InitCaffeLogging.

    ##
    # :singleton-method: init_logging
    #
    # Odpowiednik c10::initLogging.

    ##
    # :singleton-method: initialize_functionality_offsets_and_masks
    #
    # Odpowiednik c10::initializeFunctionalityOffsetsAndMasks.

    ##
    # :singleton-method: is_channels_last_strides_2d_s4
    #
    # Odpowiednik c10::is_channels_last_strides_2d_s4.

    ##
    # :singleton-method: is_channels_last_strides_3d_s5
    #
    # Odpowiednik c10::is_channels_last_strides_3d_s5.

    ##
    # :singleton-method: is_shared_storage_alias
    #
    # Odpowiednik c10::isSharedStorageAlias.

    ##
    # :singleton-method: is_sparse
    #
    # Odpowiednik c10::isSparse.

    ##
    # :singleton-method: is_sparse_csr
    #
    # Odpowiednik c10::isSparseCsr.

    ##
    # :singleton-method: is_using_google_logging
    #
    # Odpowiednik c10::IsUsingGoogleLogging.

    ##
    # :singleton-method: join
    #
    # Odpowiednik c10::Join.

    ##
    # :singleton-method: key_str_repr
    #
    # Odpowiednik c10::KeyStrRepr.

    ##
    # :singleton-method: layout_from_backend
    #
    # Odpowiednik c10::layout_from_backend.

    ##
    # :singleton-method: less_than_lowest
    #
    # Odpowiednik c10::less_than_lowest.

    ##
    # :singleton-method: load_bytes
    #
    # Odpowiednik c10::load.

    ##
    # :singleton-method: load_word
    #
    # Odpowiednik c10::load.

    ##
    # :singleton-method: log_api_usage
    #
    # Odpowiednik c10::LogAPIUsage.

    ##
    # :singleton-method: log_api_usage_metadata
    #
    # Odpowiednik c10::LogAPIUsageMetadata.

    ##
    # :singleton-method: log_message_fatal
    #
    # Odpowiednik c10::LogMessageFatal. UWAGA! Kończy proces. Używać wyłącznie w osobnym procesie.

    ##
    # :singleton-method: log_py_torch_ddp_usage
    #
    # Odpowiednik c10::LogPyTorchDDPUsage.

    ##
    # :singleton-method: make_storage_impl
    #
    # Odpowiednik c10::make_storage_impl.

    ##
    # :singleton-method: match_type_variables
    #
    # Odpowiednik c10::matchTypeVariables.

    ##
    # :singleton-method: maybe_bool
    #
    # Odpowiednik c10::maybe_bool::apply.

    ##
    # :singleton-method: maybe_real
    #
    # Odpowiednik c10::maybe_real::apply.

    ##
    # :singleton-method: memory_profiling_enabled
    #
    # Odpowiednik c10::memoryProfilingEnabled.

    ##
    # :singleton-method: merge_primitive
    #
    # Odpowiednik c10::merge_primitive.

    ##
    # :singleton-method: merge_stride
    #
    # Odpowiednik c10::merge_primitive.

    ##
    # :singleton-method: merge_symbol
    #
    # Odpowiednik c10::merge_primitive.

    ##
    # :singleton-method: mul!
    #
    # Odpowiednik c10::operator*=.

    ##
    # :singleton-method: named_not_supported_kernel
    #
    # Odpowiednik c10::named_not_supported_kernel.

    ##
    # :singleton-method: offsets_and_masks
    #
    # Odpowiednik c10::offsetsAndMasks.

    ##
    # :singleton-method: overflows
    #
    # Odpowiednik c10::overflows.

    ##
    # :singleton-method: parse_command_line_flags
    #
    # Odpowiednik c10::ParseCommandLineFlags.

    ##
    # :singleton-method: polar
    #
    # Odpowiednik c10::polar.

    ##
    # :singleton-method: print_quoted_string
    #
    # Odpowiednik c10::printQuotedString.

    ##
    # :singleton-method: print_sequence
    #
    # Odpowiednik c10::PrintSequence.

    ##
    # :singleton-method: read_complex
    #
    # Odpowiednik c10::operator>>.

    ##
    # :singleton-method: register_privateuse1_backend
    #
    # Odpowiednik c10::register_privateuse1_backend.

    ##
    # :singleton-method: replace_all
    #
    # Odpowiednik c10::ReplaceAll.

    ##
    # :singleton-method: report_memory_usage_to_profiler
    #
    # Odpowiednik c10::reportMemoryUsageToProfiler.

    ##
    # :singleton-method: report_out_of_memory_to_profiler
    #
    # Odpowiednik c10::reportOutOfMemoryToProfiler.

    ##
    # :singleton-method: report_overflow
    #
    # Odpowiednik c10::report_overflow.

    ##
    # :singleton-method: scalar_type_to_type_meta
    #
    # Odpowiednik c10::scalarTypeToTypeMeta.

    ##
    # :singleton-method: set_allocator
    #
    # Odpowiednik c10::SetAllocator.

    ##
    # :singleton-method: set_default_dtype
    #
    # Odpowiednik c10::set_default_dtype.

    ##
    # :singleton-method: set_env
    #
    # Odpowiednik c10::utils::set_env.

    ##
    # :singleton-method: set_global_rank
    #
    # Odpowiednik c10::SetGlobalRank.

    ##
    # :singleton-method: set_stack_trace_fetcher
    #
    # Odpowiednik c10::SetStackTraceFetcher. Tryby lazy i string zmieniają ustawienie całego procesu.

    ##
    # :singleton-method: set_storage_impl_create
    #
    # Odpowiednik c10::SetStorageImplCreate. Rejestracja PrivateUse1 jest globalna i jednorazowa.

    ##
    # :singleton-method: set_usage_message
    #
    # Odpowiednik c10::SetUsageMessage.

    ##
    # :singleton-method: set_warn_always
    #
    # Odpowiednik c10::WarningUtils::set_warnAlways.

    ##
    # :singleton-method: show_dispatch_trace
    #
    # Odpowiednik c10::show_dispatch_trace.

    ##
    # :singleton-method: show_log_info_to_stderr
    #
    # Odpowiednik c10::ShowLogInfoToStderr.

    ##
    # :singleton-method: signs_differ
    #
    # Odpowiednik c10::signs_differ.

    ##
    # :singleton-method: simple_get_hash
    #
    # Odpowiednik c10::_hash_detail::simple_get_hash.

    ##
    # :singleton-method: stream_string
    #
    # Odpowiednik c10::operator<<.

    ##
    # :singleton-method: sub!
    #
    # Odpowiednik c10::operator-=.

    ##
    # :singleton-method: throw_enforce_finite_not_met
    #
    # Odpowiednik c10::ThrowEnforceFiniteNotMet.

    ##
    # :singleton-method: throw_enforce_not_met
    #
    # Odpowiednik c10::ThrowEnforceNotMet.

    ##
    # :singleton-method: throw_null_data_ptr_error
    #
    # Odpowiednik c10::throwNullDataPtrError.

    ##
    # :singleton-method: to_runtime_per_backend_functionality_key
    #
    # Odpowiednik c10::toRuntimePerBackendFunctionalityKey.

    ##
    # :singleton-method: try_eval_type_variables
    #
    # Odpowiednik c10::tryEvalTypeVariables.

    ##
    # :singleton-method: twang_mix64
    #
    # Odpowiednik c10::twang_mix64.

    ##
    # :singleton-method: type_verbosity
    #
    # Odpowiednik c10::type_verbosity.

    ##
    # :singleton-method: unify_type_list
    #
    # Odpowiednik c10::unifyTypeList.

    ##
    # :singleton-method: unsigned_negative
    #
    # Odpowiednik c10::is_negative.

    ##
    # :singleton-method: unsigned_signum
    #
    # Odpowiednik c10::signum.

    ##
    # :singleton-method: update_logging_levels_from_flags
    #
    # Odpowiednik c10::UpdateLoggingLevelsFromFlags.

    ##
    # :singleton-method: usage_message
    #
    # Odpowiednik c10::UsageMessage.

    ##
    # :singleton-method: warn
    #
    # Odpowiednik c10::warn.

    ##
    # :singleton-method: warn_deprecated_data_ptr
    #
    # Odpowiednik c10::warnDeprecatedDataPtr.

    # Interfejs c10 dla AcceleratorError.
    class AcceleratorError
      ##
      # :method: get_error_code
      #
      # Odpowiednik c10::AcceleratorError::get_error_code.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::AcceleratorError::AcceleratorError.
    end

    # Interfejs c10 dla Allocator.
    class Allocator
      ##
      # :method: allocate
      #
      # Odpowiednik c10::Allocator::allocate.

      ##
      # :method: clone
      #
      # Odpowiednik c10::Allocator::clone.

      ##
      # :method: copy_data
      #
      # Odpowiednik c10::Allocator::copy_data.

      ##
      # :method: is_simple_data_ptr
      #
      # Odpowiednik c10::Allocator::is_simple_data_ptr.

      ##
      # :method: raw_allocate
      #
      # Odpowiednik c10::Allocator::raw_allocate.

      ##
      # :method: raw_deallocate
      #
      # Odpowiednik c10::Allocator::raw_deallocate.

      ##
      # :method: raw_deleter
      #
      # Odpowiednik c10::Allocator::raw_deleter.
    end

    # Interfejs c10 dla AllocatorRegisterer.
    class AllocatorRegisterer
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::AllocatorRegisterer::AllocatorRegisterer<t>.
    end

    # Interfejs c10 dla ApproximateClockToUnixTimeConverter.
    class ApproximateClockToUnixTimeConverter
      ##
      # :method: make_converter
      #
      # Odpowiednik c10::ApproximateClockToUnixTimeConverter::makeConverter.

      ##
      # :singleton-method: measure_pair
      #
      # Odpowiednik c10::ApproximateClockToUnixTimeConverter::measurePair.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::ApproximateClockToUnixTimeConverter::ApproximateClockToUnixTimeConverter.
    end

    # Interfejs c10 dla Argument.
    class Argument
      ##
      # :method: assign
      #
      # Odpowiednik c10::Argument::operator=.

      ##
      # :method: close
      #
      # Odpowiednik c10::Argument::~Argument.

      ##
      # :singleton-method: copy_from
      #
      # Odpowiednik c10::Argument::Argument.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::Argument::Argument.
    end

    # Interfejs c10 dla AutogradMetaInterface.
    class AutogradMetaInterface
      ##
      # :method: close
      #
      # Odpowiednik c10::AutogradMetaInterface::~AutogradMetaInterface.

      ##
      # :method: fw_grad
      #
      # Odpowiednik c10::AutogradMetaInterface::fw_grad.

      ##
      # :method: grad
      #
      # Odpowiednik c10::AutogradMetaInterface::grad.

      ##
      # :method: mutable_grad
      #
      # Odpowiednik c10::AutogradMetaInterface::mutable_grad.

      ##
      # :method: requires_grad
      #
      # Odpowiednik c10::AutogradMetaInterface::requires_grad.

      ##
      # :method: set_fw_grad
      #
      # Odpowiednik c10::AutogradMetaInterface::set_fw_grad.

      ##
      # :method: set_requires_grad
      #
      # Odpowiednik c10::AutogradMetaInterface::set_requires_grad.
    end

    # Interfejs c10 dla Await.
    class Await
      ##
      # :method: close
      #
      # Odpowiednik c10::Await::~Await.
    end

    # Interfejs c10 dla BFloat16.
    class BFloat16
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::BFloat16::BFloat16.
    end

    # Interfejs c10 dla BackendMeta.
    class BackendMeta
      ##
      # :method: clone
      #
      # Odpowiednik c10::BackendMeta::clone.

      ##
      # :method: close
      #
      # Odpowiednik c10::BackendMeta::~BackendMeta.
    end

    # Interfejs c10 dla Bits16.
    class Bits16
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::bits16::bits16.
    end

    # Interfejs c10 dla Bits1x8.
    class Bits1x8
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::bits1x8::bits1x8.
    end

    # Interfejs c10 dla Bits2x4.
    class Bits2x4
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::bits2x4::bits2x4.
    end

    # Interfejs c10 dla Bits4x2.
    class Bits4x2
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::bits4x2::bits4x2.
    end

    # Interfejs c10 dla Bits8.
    class Bits8
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::bits8::bits8.
    end

    # Interfejs c10 dla Bitset.
    class Bitset
      ##
      # :method: close
      #
      # Odpowiednik c10::utils::bitset::~bitset.
    end

    # Interfejs c10 dla BoxedKernel.
    class BoxedKernel
      ##
      # :method: is_fallthrough
      #
      # Odpowiednik c10::BoxedKernel::isFallthrough.

      ##
      # :method: is_valid
      #
      # Odpowiednik c10::BoxedKernel::isValid.

      ##
      # :singleton-method: make_ambiguous_autograd_other
      #
      # Odpowiednik c10::BoxedKernel::makeAmbiguousAutogradOther.

      ##
      # :singleton-method: make_fallthrough
      #
      # Odpowiednik c10::BoxedKernel::makeFallthrough.

      ##
      # :singleton-method: make_named_not_supported
      #
      # Odpowiednik c10::BoxedKernel::makeNamedNotSupported.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::BoxedKernel::BoxedKernel.
    end

    # Interfejs c10 dla C10FlagParser.
    class C10FlagParser
      ##
      # :method: success
      #
      # Odpowiednik c10::C10FlagParser::success.
    end

    # Interfejs c10 dla ClassAttribute.
    class ClassAttribute
      ##
      # :method: get_kind
      #
      # Odpowiednik c10::ClassAttribute::getKind.

      ##
      # :method: get_name
      #
      # Odpowiednik c10::ClassAttribute::getName.

      ##
      # :method: get_type
      #
      # Odpowiednik c10::ClassAttribute::getType.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::ClassAttribute::ClassAttribute.
    end

    # Interfejs c10 dla ClassType.
    class ClassType
      ##
      # :method: add_attribute
      #
      # Odpowiednik c10::ClassType::addAttribute.

      ##
      # :method: add_constant
      #
      # Odpowiednik c10::ClassType::addConstant.

      ##
      # :method: add_forward_hook
      #
      # Odpowiednik c10::ClassType::addForwardHook.

      ##
      # :method: add_forward_pre_hook
      #
      # Odpowiednik c10::ClassType::addForwardPreHook.

      ##
      # :method: add_method
      #
      # Odpowiednik c10::ClassType::addMethod.

      ##
      # :method: add_or_check_attribute
      #
      # Odpowiednik c10::ClassType::addOrCheckAttribute.

      ##
      # :method: add_property
      #
      # Odpowiednik c10::ClassType::addProperty.

      ##
      # :method: add_static_method
      #
      # Odpowiednik c10::ClassType::addStaticMethod.

      ##
      # :method: check_forward_hook_schema
      #
      # Odpowiednik c10::ClassType::checkForwardHookSchema.

      ##
      # :method: check_forward_pre_hook_schema
      #
      # Odpowiednik c10::ClassType::checkForwardPreHookSchema.

      ##
      # :method: check_not_exist
      #
      # Odpowiednik c10::ClassType::checkNotExist.

      ##
      # :method: compilation_unit
      #
      # Odpowiednik c10::ClassType::compilation_unit.

      ##
      # :method: constant_names
      #
      # Odpowiednik c10::ClassType::constantNames.

      ##
      # :method: constant_values
      #
      # Odpowiednik c10::ClassType::constantValues.

      ##
      # :method: contained_types
      #
      # Odpowiednik c10::ClassType::containedTypes.

      ##
      # :method: doc_string
      #
      # Odpowiednik c10::ClassType::doc_string.

      ##
      # :method: equals
      #
      # Odpowiednik c10::ClassType::equals.

      ##
      # :method: find_attribute
      #
      # Odpowiednik c10::ClassType::findAttribute.

      ##
      # :method: find_attribute_slot
      #
      # Odpowiednik c10::ClassType::findAttributeSlot.

      ##
      # :method: find_constant
      #
      # Odpowiednik c10::ClassType::findConstant.

      ##
      # :method: find_constant_slot
      #
      # Odpowiednik c10::ClassType::findConstantSlot.

      ##
      # :method: find_forward_hook
      #
      # Odpowiednik c10::ClassType::findForwardHook.

      ##
      # :method: find_forward_pre_hook
      #
      # Odpowiednik c10::ClassType::findForwardPreHook.

      ##
      # :method: find_hook
      #
      # Odpowiednik c10::ClassType::findHook.

      ##
      # :method: find_method
      #
      # Odpowiednik c10::ClassType::findMethod.

      ##
      # :method: find_static_method
      #
      # Odpowiednik c10::ClassType::findStaticMethod.

      ##
      # :method: get_attribute
      #
      # Odpowiednik c10::ClassType::getAttribute.

      ##
      # :method: get_attribute_name
      #
      # Odpowiednik c10::ClassType::getAttributeName.

      ##
      # :method: get_attribute_slot
      #
      # Odpowiednik c10::ClassType::getAttributeSlot.

      ##
      # :method: get_attributes
      #
      # Odpowiednik c10::ClassType::getAttributes.

      ##
      # :method: get_constant
      #
      # Odpowiednik c10::ClassType::getConstant.

      ##
      # :method: get_constant_name
      #
      # Odpowiednik c10::ClassType::getConstantName.

      ##
      # :method: get_constant_slot
      #
      # Odpowiednik c10::ClassType::getConstantSlot.

      ##
      # :method: get_forward_hooks
      #
      # Odpowiednik c10::ClassType::getForwardHooks.

      ##
      # :method: get_forward_pre_hooks
      #
      # Odpowiednik c10::ClassType::getForwardPreHooks.

      ##
      # :method: get_hook
      #
      # Odpowiednik c10::ClassType::getHook.

      ##
      # :method: get_method
      #
      # Odpowiednik c10::ClassType::getMethod.

      ##
      # :method: get_property
      #
      # Odpowiednik c10::ClassType::getProperty.

      ##
      # :method: has_attribute
      #
      # Odpowiednik c10::ClassType::hasAttribute.

      ##
      # :method: has_constant
      #
      # Odpowiednik c10::ClassType::hasConstant.

      ##
      # :method: has_method
      #
      # Odpowiednik c10::ClassType::hasMethod.

      ##
      # :method: is_buffer
      #
      # Odpowiednik c10::ClassType::is_buffer.

      ##
      # :method: is_module
      #
      # Odpowiednik c10::ClassType::is_module.

      ##
      # :method: is_parameter
      #
      # Odpowiednik c10::ClassType::is_parameter.

      ##
      # :method: is_subtype_of_ext
      #
      # Odpowiednik c10::ClassType::isSubtypeOfExt.

      ##
      # :method: is_unresolved_class_attribute
      #
      # Odpowiednik c10::ClassType::isUnresolvedClassAttribute.

      ##
      # :method: methods
      #
      # Odpowiednik c10::ClassType::methods.

      ##
      # :method: num_attributes
      #
      # Odpowiednik c10::ClassType::numAttributes.

      ##
      # :method: num_constants
      #
      # Odpowiednik c10::ClassType::numConstants.

      ##
      # :method: properties
      #
      # Odpowiednik c10::ClassType::properties.

      ##
      # :method: refine
      #
      # Odpowiednik c10::ClassType::refine.

      ##
      # :method: repr_str
      #
      # Odpowiednik c10::ClassType::repr_str.

      ##
      # :method: str
      #
      # Odpowiednik c10::ClassType::str.

      ##
      # :method: unsafe_change_attribute_type
      #
      # Odpowiednik c10::ClassType::unsafeChangeAttributeType.

      ##
      # :method: unsafe_remove_attribute
      #
      # Odpowiednik c10::ClassType::unsafeRemoveAttribute.

      ##
      # :method: unsafe_remove_constant
      #
      # Odpowiednik c10::ClassType::unsafeRemoveConstant.

      ##
      # :method: unsafe_remove_method
      #
      # Odpowiednik c10::ClassType::unsafeRemoveMethod.

      ##
      # :singleton-method: create
      #
      # Odpowiednik c10::ClassType::create.
    end

    # Interfejs c10 dla CompilationUnit.
    class CompilationUnit
      ##
      # :singleton-method: new
      #
      # Odpowiednik torch::jit::CompilationUnit.
    end

    # Interfejs c10 dla Complex.
    class Complex
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::complex::complex<T>.
    end

    # Interfejs c10 dla ComplexFloat.
    class ComplexFloat
      ##
      # :method: imag
      #
      # Odpowiednik c10::complex<float>::imag.

      ##
      # :method: real
      #
      # Odpowiednik c10::complex<float>::real.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::complex::complex<T>.
    end

    # Interfejs c10 dla ComplexHalf.
    class ComplexHalf
      ##
      # :method: add!
      #
      # Odpowiednik c10::complex::operator+=.

      ##
      # :method: imag
      #
      # Odpowiednik c10::complex::imag.

      ##
      # :method: mul!
      #
      # Odpowiednik c10::complex::operator*=.

      ##
      # :method: real
      #
      # Odpowiednik c10::complex::real.

      ##
      # :method: sub!
      #
      # Odpowiednik c10::complex::operator-=.

      ##
      # :method: to_complex
      #
      # Odpowiednik c10::complex::operator complex.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::complex::complex.
    end

    # Interfejs c10 dla ComplexLiterals.
    module ComplexLiterals
      ##
      # :singleton-method: id
      #
      # Odpowiednik c10::complex_literals::operator""_id.

      ##
      # :singleton-method: if_float
      #
      # Odpowiednik c10::complex_literals::operator""_if.
    end

    # Interfejs c10 dla DataPtr.
    class DataPtr
      ##
      # :method: cast_context
      #
      # Odpowiednik c10::DataPtr::cast_context.

      ##
      # :method: clear
      #
      # Odpowiednik c10::DataPtr::clear.

      ##
      # :method: compare_exchange_deleter
      #
      # Odpowiednik c10::DataPtr::compare_exchange_deleter.

      ##
      # :method: device
      #
      # Odpowiednik c10::DataPtr::device.

      ##
      # :method: get
      #
      # Odpowiednik c10::DataPtr::get.

      ##
      # :method: get_context
      #
      # Odpowiednik c10::DataPtr::get_context.

      ##
      # :method: get_deleter
      #
      # Odpowiednik c10::DataPtr::get_deleter.

      ##
      # :method: mutable_get
      #
      # Odpowiednik c10::DataPtr::mutable_get.

      ##
      # :method: unsafe_reset_data_and_ctx
      #
      # Odpowiednik c10::DataPtr::unsafe_reset_data_and_ctx.

      ##
      # :method: unsafe_set_device
      #
      # Odpowiednik c10::DataPtr::unsafe_set_device.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::DataPtr::DataPtr.
    end

    # Interfejs c10 dla DebugInfoBase.
    class DebugInfoBase
      ##
      # :method: close
      #
      # Odpowiednik c10::DebugInfoBase::~DebugInfoBase.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::DebugInfoBase::DebugInfoBase.
    end

    # Interfejs c10 dla Dict.
    class Dict
      ##
      # :method: assign
      #
      # Odpowiednik c10::Dict::operator=.

      ##
      # :method: close
      #
      # Odpowiednik c10::Dict::~Dict<Key, Value>.

      ##
      # :method: erase_at
      #
      # Odpowiednik c10::Dict::erase.

      ##
      # :method: unsafe_set_key_type
      #
      # Odpowiednik c10::Dict::unsafeSetKeyType.

      ##
      # :method: unsafe_set_value_type
      #
      # Odpowiednik c10::Dict::unsafeSetValueType.
    end

    # Interfejs c10 dla DictType.
    class DictType
      ##
      # :singleton-method: get
      #
      # Odpowiednik c10::DictType::get.
    end

    # Interfejs c10 dla DispatchKeyExtractor.
    class DispatchKeyExtractor
      ##
      # :method: check_invariants
      #
      # Odpowiednik c10::DispatchKeyExtractor::checkInvariants.

      ##
      # :method: deregister_schema
      #
      # Odpowiednik c10::DispatchKeyExtractor::deregisterSchema.

      ##
      # :method: dump_state
      #
      # Odpowiednik c10::DispatchKeyExtractor::dumpState.

      ##
      # :method: get_dispatch_key_set_boxed
      #
      # Odpowiednik c10::DispatchKeyExtractor::getDispatchKeySetBoxed.

      ##
      # :method: get_dispatch_key_set_unboxed
      #
      # Odpowiednik c10::DispatchKeyExtractor::getDispatchKeySetUnboxed.

      ##
      # :method: register_schema
      #
      # Odpowiednik c10::DispatchKeyExtractor::registerSchema.

      ##
      # :method: set_operator_has_fallthrough_for_key
      #
      # Odpowiednik c10::DispatchKeyExtractor::setOperatorHasFallthroughForKey.

      ##
      # :singleton-method: make
      #
      # Odpowiednik c10::DispatchKeyExtractor::make.

      ##
      # :singleton-method: make_uninitialized
      #
      # Odpowiednik c10::DispatchKeyExtractor::makeUninitialized.
    end

    # Interfejs c10 dla DispatchKeySet.
    class DispatchKeySet
      ##
      # :method: get_dispatch_table_index_for_dispatch_key_set
      #
      # Odpowiednik c10::DispatchKeySet::getDispatchTableIndexForDispatchKeySet.

      ##
      # :method: has_any
      #
      # Odpowiednik c10::DispatchKeySet::has_any.

      ##
      # :method: has_backend
      #
      # Odpowiednik c10::DispatchKeySet::has_backend.

      ##
      # :method: remove_backend
      #
      # Odpowiednik c10::DispatchKeySet::remove_backend.

      ##
      # :singleton-method: backend_bits_to_repr
      #
      # Odpowiednik c10::DispatchKeySet::backend_bits_to_repr.

      ##
      # :singleton-method: from_backend
      #
      # Odpowiednik c10::DispatchKeySet::DispatchKeySet.

      ##
      # :singleton-method: from_backends
      #
      # Odpowiednik c10::DispatchKeySet::DispatchKeySet.

      ##
      # :singleton-method: from_raw_repr
      #
      # Odpowiednik c10::DispatchKeySet::from_raw_repr.

      ##
      # :singleton-method: full
      #
      # Odpowiednik c10::DispatchKeySet::DispatchKeySet.

      ##
      # :singleton-method: full_after
      #
      # Odpowiednik c10::DispatchKeySet::DispatchKeySet.

      ##
      # :singleton-method: keys_to_repr
      #
      # Odpowiednik c10::DispatchKeySet::keys_to_repr.
    end

    # Interfejs c10 dla Dispatcher.
    class Dispatcher
      ##
      # :method: call_with_dispatch_key_slow_path
      #
      # Odpowiednik c10::Dispatcher::callWithDispatchKeySlowPath.

      ##
      # :method: check_invariants
      #
      # Odpowiednik c10::Dispatcher::checkInvariants.

      ##
      # :method: close
      #
      # Odpowiednik zamknięcia uchwytu Ruby bez niszczenia singletonu LibTorch.

      ##
      # :method: find_dangling_impls
      #
      # Odpowiednik c10::Dispatcher::findDanglingImpls.

      ##
      # :method: get_py_stub
      #
      # Odpowiednik c10::Dispatcher::getPyStub.

      ##
      # :method: register_def
      #
      # Odpowiednik c10::Dispatcher::registerDef.

      ##
      # :method: register_library
      #
      # Odpowiednik c10::Dispatcher::registerLibrary.

      ##
      # :method: register_name
      #
      # Odpowiednik c10::Dispatcher::registerName.

      ##
      # :method: register_python_module
      #
      # Odpowiednik c10::Dispatcher::registerPythonModule.

      ##
      # :method: throw_if_has_python_module
      #
      # Odpowiednik c10::Dispatcher::throwIfHasPythonModule.
    end

    # Interfejs c10 dla DynamicType.
    class DynamicType
      ##
      # :method: arguments
      #
      # Odpowiednik c10::DynamicType::arguments.

      ##
      # :method: close
      #
      # Odpowiednik c10::DynamicType::~DynamicType.
    end

    # Interfejs c10 dla EnumHolder.
    class EnumHolder
      ##
      # :method: is
      #
      # Odpowiednik c10::EnumHolder::is.

      ##
      # :method: name
      #
      # Odpowiednik c10::EnumHolder::name.

      ##
      # :method: qualified_class_name
      #
      # Odpowiednik c10::EnumHolder::qualifiedClassName.

      ##
      # :method: type
      #
      # Odpowiednik c10::EnumHolder::type.

      ##
      # :method: unqualified_class_name
      #
      # Odpowiednik c10::EnumHolder::unqualifiedClassName.

      ##
      # :method: value
      #
      # Odpowiednik c10::EnumHolder::value.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::EnumHolder::EnumHolder.
    end

    # Interfejs c10 dla EnumType.
    class EnumType
      ##
      # :method: compilation_unit
      #
      # Odpowiednik c10::EnumType::compilation_unit.

      ##
      # :method: contained_types
      #
      # Odpowiednik c10::EnumType::containedTypes.

      ##
      # :method: enum_names_values
      #
      # Odpowiednik c10::EnumType::enumNamesValues.

      ##
      # :method: equals
      #
      # Odpowiednik c10::EnumType::equals.

      ##
      # :method: get_value_type
      #
      # Odpowiednik c10::EnumType::getValueType.

      ##
      # :method: is_subtype_of_ext
      #
      # Odpowiednik c10::EnumType::isSubtypeOfExt.

      ##
      # :method: qualified_class_name
      #
      # Odpowiednik c10::EnumType::qualifiedClassName.

      ##
      # :method: repr_str
      #
      # Odpowiednik c10::EnumType::repr_str.

      ##
      # :method: str
      #
      # Odpowiednik c10::EnumType::str.

      ##
      # :singleton-method: create
      #
      # Odpowiednik c10::EnumType::create.
    end

    # Interfejs c10 dla Error.
    class Error
      ##
      # :method: add_context
      #
      # Odpowiednik c10::Error::add_context.

      ##
      # :method: backtrace
      #
      # Odpowiednik c10::Error::backtrace.

      ##
      # :method: caller
      #
      # Odpowiednik c10::Error::caller.

      ##
      # :method: context
      #
      # Odpowiednik c10::Error::context.

      ##
      # :method: msg
      #
      # Odpowiednik c10::Error::msg.

      ##
      # :method: what
      #
      # Odpowiednik c10::Error::what.

      ##
      # :method: what_without_backtrace
      #
      # Odpowiednik c10::Error::what_without_backtrace.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::Error::Error.
    end

    # Interfejs c10 dla Event.
    class Event
      ##
      # :method: assign
      #
      # Odpowiednik c10::Event::operator=.

      ##
      # :method: close
      #
      # Odpowiednik c10::Event::~Event.

      ##
      # :singleton-method: move
      #
      # Odpowiednik c10::Event::Event.
    end

    # Interfejs c10 dla ExtraMeta.
    class ExtraMeta
      ##
      # :method: clone
      #
      # Odpowiednik c10::ExtraMeta::clone.

      ##
      # :method: close
      #
      # Odpowiednik c10::ExtraMeta::~ExtraMeta.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::ExtraMeta::ExtraMeta.
    end

    # Interfejs c10 dla Float4E2M1FNX2.
    class Float4E2M1FNX2
      ##
      # :method: val_
      #
      # Odpowiednik c10::Float4_e2m1fn_x2::val_.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::Float4_e2m1fn_x2::Float4_e2m1fn_x2.
    end

    # Interfejs c10 dla Float8E4M3FN.
    class Float8E4M3FN
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::Float8_e4m3fn::Float8_e4m3fn.
    end

    # Interfejs c10 dla Float8E4M3FNUZ.
    class Float8E4M3FNUZ
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::Float8_e4m3fnuz::Float8_e4m3fnuz.
    end

    # Interfejs c10 dla Float8E5M2.
    class Float8E5M2
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::Float8_e5m2::Float8_e5m2.
    end

    # Interfejs c10 dla Float8E5M2FNUZ.
    class Float8E5M2FNUZ
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::Float8_e5m2fnuz::Float8_e5m2fnuz.
    end

    # Interfejs c10 dla Float8E8M0FNU.
    class Float8E8M0FNU
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::Float8_e8m0fnu::Float8_e8m0fnu.
    end

    # Interfejs c10 dla FunctionSchema.
    class FunctionSchema
      ##
      # :method: alias_analysis
      #
      # Odpowiednik c10::FunctionSchema::aliasAnalysis.

      ##
      # :method: can_alias_type_sets_alias
      #
      # Odpowiednik c10::FunctionSchema::canAliasTypeSetsAlias.

      ##
      # :method: check_and_normalize_inputs
      #
      # Odpowiednik c10::FunctionSchema::checkAndNormalizeInputs.

      ##
      # :method: clone_with_remapped_types
      #
      # Odpowiednik c10::FunctionSchema::cloneWithRemappedTypes.

      ##
      # :method: dump
      #
      # Odpowiednik c10::FunctionSchema::dump.

      ##
      # :method: find_error_in_kwargs
      #
      # Odpowiednik c10::FunctionSchema::findErrorInKwargs.

      ##
      # :method: format_type_mismatch_msg
      #
      # Odpowiednik c10::FunctionSchema::formatTypeMismatchMsg.

      ##
      # :method: get_alias_type_set_contained_types
      #
      # Odpowiednik c10::FunctionSchema::getAliasTypeSetContainedTypes.

      ##
      # :method: get_correct_list
      #
      # Odpowiednik c10::FunctionSchema::getCorrectList.

      ##
      # :method: is_aliasing
      #
      # Odpowiednik c10::FunctionSchema::is_aliasing.

      ##
      # :method: is_mutable
      #
      # Odpowiednik c10::FunctionSchema::is_mutable.

      ##
      # :method: map_type_to_alias_type_set
      #
      # Odpowiednik c10::FunctionSchema::mapTypeToAliasTypeSet.

      ##
      # :method: may_alias
      #
      # Odpowiednik c10::FunctionSchema::may_alias.

      ##
      # :method: may_contain_alias
      #
      # Odpowiednik c10::FunctionSchema::may_contain_alias.

      ##
      # :method: set_alias_analysis
      #
      # Odpowiednik c10::FunctionSchema::setAliasAnalysis.
    end

    # Interfejs c10 dla FunctionType.
    class FunctionType
      ##
      # :method: equals
      #
      # Odpowiednik c10::FunctionType::equals.

      ##
      # :method: function
      #
      # Odpowiednik c10::FunctionType::function.

      ##
      # :method: str
      #
      # Odpowiednik c10::FunctionType::str.

      ##
      # :singleton-method: create
      #
      # Odpowiednik c10::FunctionType::create.
    end

    # Interfejs c10 dla FunctionalityOffsetAndMask.
    class FunctionalityOffsetAndMask
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::FunctionalityOffsetAndMask::FunctionalityOffsetAndMask.
    end

    # Interfejs c10 dla Future.
    class Future
      ##
      # :method: close
      #
      # Odpowiednik c10::Future::~Future.

      ##
      # :method: exception_ptr
      #
      # Odpowiednik c10::Future::exception_ptr.

      ##
      # :method: storages
      #
      # Odpowiednik c10::Future::storages.
    end

    # Interfejs c10 dla GatheredContext.
    class GatheredContext
      ##
      # :method: close
      #
      # Odpowiednik c10::GatheredContext::~GatheredContext.
    end

    # Interfejs c10 dla IValue.
    class IValue
      ##
      # :method: assign
      #
      # Odpowiednik c10::IValue::operator=.

      ##
      # :method: check_custom_class_type
      #
      # Odpowiednik c10::ivalue::checkCustomClassType.

      ##
      # :method: close
      #
      # Odpowiednik c10::IValue::~IValue.

      ##
      # :method: deepcopy
      #
      # Odpowiednik c10::IValue::deepcopy.

      ##
      # :method: dump
      #
      # Odpowiednik c10::IValue::dump.

      ##
      # :method: fast_equals_for_container
      #
      # Odpowiednik c10::_fastEqualsForContainer.

      ##
      # :method: hash_alias
      #
      # Odpowiednik c10::IValue::HashAliasedIValue::operator().

      ##
      # :method: hash_identity
      #
      # Odpowiednik c10::IValue::HashIdentityIValue::operator().

      ##
      # :method: hash_tensor
      #
      # Odpowiednik c10::IValue::HashAliasedIValue::hashTensor.

      ##
      # :method: internal_to_pointer
      #
      # Odpowiednik c10::IValue::internalToPointer.

      ##
      # :method: same_alias
      #
      # Odpowiednik c10::IValue::CompAliasedIValues::operator().

      ##
      # :method: same_identity
      #
      # Odpowiednik c10::IValue::CompIdentityIValues::operator().

      ##
      # :method: set_elements
      #
      # Odpowiednik c10::ivalue::Tuple::setElements.

      ##
      # :method: take_await
      #
      # Odpowiednik c10::IValue::toAwait.

      ##
      # :method: take_future
      #
      # Odpowiednik c10::IValue::toFuture.

      ##
      # :method: to_blob
      #
      # Odpowiednik c10::IValue::toBlob.

      ##
      # :method: to_capsule
      #
      # Odpowiednik c10::IValue::toCapsule.

      ##
      # :method: to_custom_class
      #
      # Odpowiednik c10::IValue::toCustomClass.

      ##
      # :method: to_dimname
      #
      # Odpowiednik c10::IValue::toDimname.

      ##
      # :method: to_enum_holder
      #
      # Odpowiednik c10::IValue::toEnumHolder.

      ##
      # :method: to_module
      #
      # Odpowiednik c10::IValue::toModule.

      ##
      # :method: to_object
      #
      # Odpowiednik c10::IValue::toObject.

      ##
      # :method: to_object_ref
      #
      # Odpowiednik c10::IValue::toObjectRef.

      ##
      # :method: to_py_object
      #
      # Odpowiednik c10::IValue::toPyObject.

      ##
      # :method: to_py_object_holder
      #
      # Odpowiednik c10::IValue::toPyObjectHolder.

      ##
      # :method: to_quantizer
      #
      # Odpowiednik c10::IValue::toQuantizer.

      ##
      # :method: to_rref
      #
      # Odpowiednik c10::IValue::toRRef.

      ##
      # :method: tuple_hash
      #
      # Odpowiednik c10::ivalue::Tuple::hash.

      ##
      # :method: unsafe_set_element
      #
      # Odpowiednik c10::ivalue::Tuple::unsafeSetElement.

      ##
      # :method: unsafe_to_tensor_impl
      #
      # Odpowiednik c10::IValue::unsafeToTensorImpl.

      ##
      # :method: visit
      #
      # Odpowiednik c10::IValue::visit.

      ##
      # :singleton-method: make_capsule
      #
      # Odpowiednik c10::IValue::make_capsule.
    end

    # Interfejs c10 dla InefficientStdFunctionContext.
    class InefficientStdFunctionContext
      ##
      # :method: assign
      #
      # Odpowiednik c10::InefficientStdFunctionContext::operator=.

      ##
      # :method: close
      #
      # Odpowiednik c10::InefficientStdFunctionContext::~InefficientStdFunctionContext.

      ##
      # :singleton-method: make_data_ptr
      #
      # Odpowiednik c10::InefficientStdFunctionContext::makeDataPtr.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::InefficientStdFunctionContext::InefficientStdFunctionContext.
    end

    # Interfejs c10 dla InterfaceType.
    class InterfaceType
      ##
      # :method: add_method
      #
      # Odpowiednik c10::InterfaceType::addMethod.

      ##
      # :method: close
      #
      # Odpowiednik c10::InterfaceType::~InterfaceType.

      ##
      # :method: equals
      #
      # Odpowiednik c10::InterfaceType::equals.

      ##
      # :method: get_method
      #
      # Odpowiednik c10::InterfaceType::getMethod.

      ##
      # :method: is_module
      #
      # Odpowiednik c10::InterfaceType::is_module.

      ##
      # :method: is_subtype_of_ext
      #
      # Odpowiednik c10::InterfaceType::isSubtypeOfExt.

      ##
      # :method: methods
      #
      # Odpowiednik c10::InterfaceType::methods.

      ##
      # :method: str
      #
      # Odpowiednik c10::InterfaceType::str.

      ##
      # :singleton-method: create
      #
      # Odpowiednik c10::InterfaceType::create.
    end

    # Interfejs c10 dla IntrusivePtr.
    class IntrusivePtr
      ##
      # :method: assign
      #
      # Odpowiednik c10::intrusive_ptr::operator=.

      ##
      # :method: close
      #
      # Odpowiednik c10::intrusive_ptr::~intrusive_ptr<T, NullType>.

      ##
      # :method: defined
      #
      # Odpowiednik c10::intrusive_ptr::defined.

      ##
      # :method: deref
      #
      # Odpowiednik c10::intrusive_ptr::operator*.

      ##
      # :method: get
      #
      # Odpowiednik c10::intrusive_ptr::operator->.

      ##
      # :method: raw_decref
      #
      # Odpowiednik c10::raw::intrusive_ptr::decref.

      ##
      # :method: raw_incref
      #
      # Odpowiednik c10::raw::intrusive_ptr::incref.

      ##
      # :method: raw_make_weak
      #
      # Odpowiednik c10::raw::intrusive_ptr::make_weak.

      ##
      # :method: raw_use_count
      #
      # Odpowiednik c10::raw::intrusive_ptr::use_count.

      ##
      # :method: release
      #
      # Odpowiednik c10::intrusive_ptr::release.

      ##
      # :method: reset
      #
      # Odpowiednik c10::intrusive_ptr::reset.

      ##
      # :method: swap
      #
      # Odpowiednik c10::intrusive_ptr::swap.

      ##
      # :method: to_bool
      #
      # Odpowiednik c10::intrusive_ptr::operator bool.

      ##
      # :method: unique
      #
      # Odpowiednik c10::intrusive_ptr::unique.

      ##
      # :method: unsafe_reclaim_from_nonowning
      #
      # Odpowiednik c10::intrusive_ptr::unsafe_reclaim_from_nonowning.

      ##
      # :method: use_count
      #
      # Odpowiednik c10::intrusive_ptr::use_count.

      ##
      # :method: weak_use_count
      #
      # Odpowiednik c10::intrusive_ptr::weak_use_count.

      ##
      # :singleton-method: from_token
      #
      # Odpowiednik c10::intrusive_ptr::intrusive_ptr<T, NullType>.

      ##
      # :singleton-method: from_unique
      #
      # Odpowiednik c10::intrusive_ptr::intrusive_ptr<T, NullType>.

      ##
      # :singleton-method: make
      #
      # Odpowiednik c10::intrusive_ptr::make.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::intrusive_ptr::intrusive_ptr<T, NullType>.

      ##
      # :singleton-method: reclaim
      #
      # Odpowiednik c10::intrusive_ptr::reclaim.

      ##
      # :singleton-method: reclaim_copy
      #
      # Odpowiednik c10::intrusive_ptr::reclaim_copy.

      ##
      # :singleton-method: unsafe_adapt_non_heap_allocated
      #
      # Odpowiednik c10::intrusive_ptr::unsafe_adapt_non_heap_allocated.

      ##
      # :singleton-method: unsafe_steal_from_new
      #
      # Odpowiednik c10::intrusive_ptr::unsafe_steal_from_new.
    end

    # Interfejs c10 dla KernelFunction.
    class KernelFunction
      ##
      # :method: _equals_boxed_and_unboxed
      #
      # Odpowiednik c10::KernelFunction::_equalsBoxedAndUnboxed.

      ##
      # :method: dump_state
      #
      # Odpowiednik c10::KernelFunction::dumpState.

      ##
      # :method: is_fallthrough
      #
      # Odpowiednik c10::KernelFunction::isFallthrough.

      ##
      # :method: is_valid
      #
      # Odpowiednik c10::KernelFunction::isValid.

      ##
      # :method: is_valid_sym_unboxed
      #
      # Odpowiednik c10::KernelFunction::isValidSymUnboxed.

      ##
      # :method: is_valid_unboxed
      #
      # Odpowiednik c10::KernelFunction::isValidUnboxed.

      ##
      # :singleton-method: make_ambiguous_autograd_other
      #
      # Odpowiednik c10::KernelFunction::makeAmbiguousAutogradOther.

      ##
      # :singleton-method: make_fallthrough
      #
      # Odpowiednik c10::KernelFunction::makeFallthrough.

      ##
      # :singleton-method: make_from_boxed_kernel
      #
      # Odpowiednik c10::KernelFunction::makeFromBoxedKernel.

      ##
      # :singleton-method: make_named_not_supported
      #
      # Odpowiednik c10::KernelFunction::makeNamedNotSupported.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::KernelFunction::KernelFunction.
    end

    # Interfejs c10 dla List.
    class List
      ##
      # :method: assign
      #
      # Odpowiednik c10::List::operator=.

      ##
      # :method: close
      #
      # Odpowiednik c10::List::~List<T>.

      ##
      # :method: unsafe_set_element_type
      #
      # Odpowiednik c10::List::unsafeSetElementType.
    end

    # Interfejs c10 dla ListType.
    class ListType
      ##
      # :method: is_subtype_of_ext
      #
      # Odpowiednik c10::ListType::isSubtypeOfExt.

      ##
      # :singleton-method: get
      #
      # Odpowiednik c10::ListType::get.
    end

    # Interfejs c10 dla LoggerVoidify.
    class LoggerVoidify
      ##
      # :method: &
      #
      # Odpowiednik c10::LoggerVoidify::operator&.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::LoggerVoidify::LoggerVoidify.
    end

    # Interfejs c10 dla MessageLogger.
    class MessageLogger
      ##
      # :method: close
      #
      # Odpowiednik c10::MessageLogger::~MessageLogger.

      ##
      # :method: stream
      #
      # Odpowiednik c10::MessageLogger::stream.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::MessageLogger::MessageLogger.
    end

    # Interfejs c10 dla NamedTensorMetaInterface.
    class NamedTensorMetaInterface
      ##
      # :method: clone
      #
      # Odpowiednik c10::NamedTensorMetaInterface::clone.

      ##
      # :method: close
      #
      # Odpowiednik c10::NamedTensorMetaInterface::~NamedTensorMetaInterface.

      ##
      # :method: slow_dim
      #
      # Odpowiednik c10::NamedTensorMetaInterface::slow_dim.
    end

    # Interfejs c10 dla ObjectValue.
    class ObjectValue
      ##
      # :method: compilation_unit
      #
      # Odpowiednik c10::Object::compilation_unit.

      ##
      # :method: copy
      #
      # Odpowiednik c10::Object::copy.

      ##
      # :method: copy_to_weak_compilation_ref
      #
      # Odpowiednik c10::Object::copy_to_weak_compilation_ref.

      ##
      # :method: deepcopy
      #
      # Odpowiednik c10::Object::deepcopy.

      ##
      # :method: get_attr
      #
      # Odpowiednik c10::Object::getAttr.

      ##
      # :method: get_slot
      #
      # Odpowiednik c10::Object::getSlot.

      ##
      # :method: is_empty_strong_compilation_ref
      #
      # Odpowiednik c10::Object::is_empty_strong_compilation_ref.

      ##
      # :method: is_weak_compilation_ref
      #
      # Odpowiednik c10::Object::is_weak_compilation_ref.

      ##
      # :method: name
      #
      # Odpowiednik c10::Object::name.

      ##
      # :method: set_attr
      #
      # Odpowiednik c10::Object::setAttr.

      ##
      # :method: set_slot
      #
      # Odpowiednik c10::Object::setSlot.

      ##
      # :method: slots
      #
      # Odpowiednik c10::Object::slots.

      ##
      # :method: type
      #
      # Odpowiednik c10::Object::type.

      ##
      # :method: unsafe_make_weak_compilation_ref
      #
      # Odpowiednik c10::Object::unsafe_make_weak_compilation_ref.

      ##
      # :method: unsafe_remove_attr
      #
      # Odpowiednik c10::Object::unsafeRemoveAttr.

      ##
      # :method: unsafe_remove_slot
      #
      # Odpowiednik c10::Object::unsafeRemoveSlot.

      ##
      # :singleton-method: create
      #
      # Odpowiednik c10::Object::create.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::Object::Object.
    end

    # Interfejs c10 dla OperatorHandle.
    class OperatorHandle
      ##
      # :method: !=
      #
      # Odpowiednik c10::OperatorHandle::operator!=.

      ##
      # :method: ==
      #
      # Odpowiednik c10::OperatorHandle::operator==.

      ##
      # :method: assign
      #
      # Odpowiednik c10::OperatorHandle::operator=.

      ##
      # :method: call_boxed
      #
      # Odpowiednik c10::OperatorHandle::callBoxed.

      ##
      # :method: call_boxed_for_dispatch_key
      #
      # Odpowiednik c10::OperatorHandle::callBoxedForDispatchKey.

      ##
      # :method: call_boxed_ref
      #
      # Odpowiednik c10::OperatorHandle::callBoxed.

      ##
      # :method: check_invariants
      #
      # Odpowiednik c10::OperatorHandle::checkInvariants.

      ##
      # :method: close
      #
      # Odpowiednik c10::OperatorHandle::~OperatorHandle.

      ##
      # :method: get_python_op
      #
      # Odpowiednik c10::OperatorHandle::getPythonOp.

      ##
      # :method: get_tags
      #
      # Odpowiednik c10::OperatorHandle::getTags.

      ##
      # :method: has_tag
      #
      # Odpowiednik c10::OperatorHandle::hasTag.

      ##
      # :method: redispatch_boxed
      #
      # Odpowiednik c10::OperatorHandle::redispatchBoxed.

      ##
      # :method: set_report_error_callback_
      #
      # Odpowiednik c10::OperatorHandle::setReportErrorCallback_.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::OperatorHandle::OperatorHandle.
    end

    # Interfejs c10 dla OperatorKernel.
    class OperatorKernel
      ##
      # :method: close
      #
      # Odpowiednik c10::OperatorKernel::~OperatorKernel.
    end

    # Interfejs c10 dla OptionalType.
    class OptionalType
      ##
      # :singleton-method: get
      #
      # Odpowiednik c10::OptionalType::get.
    end

    # Interfejs c10 dla PlacementDeleteContext.
    class PlacementDeleteContext
      ##
      # :method: close
      #
      # Odpowiednik c10::PlacementDeleteContext::~PlacementDeleteContext.

      ##
      # :singleton-method: make_data_ptr
      #
      # Odpowiednik c10::PlacementDeleteContext::makeDataPtr.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::PlacementDeleteContext::PlacementDeleteContext.
    end

    # Metody dostępne po kompilacji z --enable-python.
    if defined?(PyObjectHolder)
      # Uchwyt obiektu Pythona w IValue.
      class PyObjectHolder
        ##
        # :method: close
        #
        # Odpowiednik c10::PyObjectHolder::~PyObjectHolder.

        ##
        # :method: extract_tensors
        #
        # Odpowiednik c10::PyObjectHolder::extractTensors.

        ##
        # :method: get_py_object
        #
        # Odpowiednik c10::PyObjectHolder::getPyObject.

        ##
        # :method: to_i_value
        #
        # Odpowiednik c10::PyObjectHolder::toIValue.

        ##
        # :method: to_str
        #
        # Odpowiednik c10::PyObjectHolder::toStr.

        ##
        # :method: try_to_infer_type
        #
        # Odpowiednik c10::PyObjectHolder::tryToInferType.
      end
    end

    # Interfejs c10 dla QInt32.
    class QInt32
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::qint32::qint32.
    end

    # Interfejs c10 dla QInt8.
    class QInt8
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::qint8::qint8.
    end

    # Interfejs c10 dla QUInt2x4.
    class QUInt2x4
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::quint2x4::quint2x4.
    end

    # Interfejs c10 dla QUInt4x2.
    class QUInt4x2
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::quint4x2::quint4x2.
    end

    # Interfejs c10 dla QUInt8.
    class QUInt8
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::quint8::quint8.
    end

    # Interfejs c10 dla RRefInterface.
    class RRefInterface
      ##
      # :method: close
      #
      # Odpowiednik c10::RRefInterface::~RRefInterface.

      ##
      # :method: confirmed_by_owner
      #
      # Odpowiednik c10::RRefInterface::confirmedByOwner.

      ##
      # :method: is_owner
      #
      # Odpowiednik c10::RRefInterface::isOwner.

      ##
      # :method: owner
      #
      # Odpowiednik c10::RRefInterface::owner.

      ##
      # :method: owner_name
      #
      # Odpowiednik c10::RRefInterface::ownerName.

      ##
      # :method: type
      #
      # Odpowiednik c10::RRefInterface::type.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::RRefInterface::RRefInterface.
    end

    # Interfejs c10 dla RegistrationSubscription.
    class RegistrationSubscription
      ##
      # :method: drain
      #
      # Odpowiednik odczytu kolejki zdarzeń OpRegistrationListener.
    end

    # Interfejs c10 dla ScalarTypeType.
    class ScalarTypeType
      ##
      # :method: equals
      #
      # Odpowiednik c10::EnumerationType::equals.
    end

    # Interfejs c10 dla SchemaArgument.
    class SchemaArgument
      ##
      # :method: ==
      #
      # Odpowiednik c10::SchemaArgument::operator==.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::SchemaArgument::SchemaArgument.
    end

    # Interfejs c10 dla Sha1.
    class Sha1
      ##
      # :method: reset
      #
      # Odpowiednik c10::sha1::reset.

      ##
      # :method: str
      #
      # Odpowiednik c10::sha1::str.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::sha1::sha1.
    end

    # Interfejs c10 dla SmallVector.
    class SmallVector
      ##
      # :method: close
      #
      # Odpowiednik c10::SmallVectorImpl::~SmallVectorImpl<T>.

      ##
      # :method: resize_for_overwrite
      #
      # Odpowiednik c10::SmallVectorImpl::resize_for_overwrite.

      ##
      # :method: set_size
      #
      # Odpowiednik c10::SmallVectorBase::set_size.
    end

    # Interfejs c10 dla StaticCastWithInterType.
    module StaticCastWithInterType
      ##
      # :singleton-method: apply
      #
      # Odpowiednik c10::static_cast_with_inter_type::apply.
    end

    # Interfejs c10 dla Storage.
    class Storage
      ##
      # :method: allocator
      #
      # Odpowiednik c10::Storage::allocator.

      ##
      # :method: data_ptr
      #
      # Odpowiednik c10::Storage::data_ptr.

      ##
      # :method: mutable_data
      #
      # Odpowiednik c10::Storage::mutable_data.

      ##
      # :method: mutable_data_ptr
      #
      # Odpowiednik c10::Storage::mutable_data_ptr.

      ##
      # :method: reset_legacy
      #
      # Odpowiednik c10::Storage::reset_legacy.

      ##
      # :method: set_data_ptr
      #
      # Odpowiednik c10::Storage::set_data_ptr.

      ##
      # :method: set_data_ptr_noswap
      #
      # Odpowiednik c10::Storage::set_data_ptr_noswap.

      ##
      # :method: set_nbytes
      #
      # Odpowiednik c10::Storage::set_nbytes.

      ##
      # :method: unsafe_get_storage_impl
      #
      # Odpowiednik c10::Storage::unsafeGetStorageImpl.

      ##
      # :method: unsafe_release_storage_impl
      #
      # Odpowiednik c10::Storage::unsafeReleaseStorageImpl.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::Storage::Storage.
    end

    class Storage
      # Znacznik pożyczonego magazynu.
      class UnsafeBorrowT
        ##
        # :singleton-method: new
        #
        # Odpowiednik c10::Storage::unsafe_borrow_t::unsafe_borrow_t.
      end
    end

    # Interfejs c10 dla StorageImpl.
    class StorageImpl
      ##
      # :method: _mutable_data_ptr_no_checks
      #
      # Odpowiednik c10::StorageImpl::_mutable_data_ptr_no_checks.

      ##
      # :method: allocator
      #
      # Odpowiednik c10::StorageImpl::allocator.

      ##
      # :method: close
      #
      # Odpowiednik c10::StorageImpl::~StorageImpl.

      ##
      # :method: data_ptr
      #
      # Odpowiednik c10::StorageImpl::data_ptr.

      ##
      # :method: get_extra_meta
      #
      # Odpowiednik c10::StorageImpl::get_extra_meta.

      ##
      # :method: mutable_data
      #
      # Odpowiednik c10::StorageImpl::mutable_data.

      ##
      # :method: mutable_data_ptr
      #
      # Odpowiednik c10::StorageImpl::mutable_data_ptr.

      ##
      # :method: pyobj_slot
      #
      # Odpowiednik c10::StorageImpl::pyobj_slot.

      ##
      # :method: received_cuda
      #
      # Odpowiednik c10::StorageImpl::received_cuda.

      ##
      # :method: release_data_and_set_meta_custom_data_ptr_error_msg_
      #
      # Odpowiednik c10::StorageImpl::release_data_and_set_meta_custom_data_ptr_error_msg_.

      ##
      # :method: release_resources
      #
      # Odpowiednik c10::StorageImpl::release_resources.

      ##
      # :method: reset
      #
      # Odpowiednik c10::StorageImpl::reset.

      ##
      # :method: set_allocator
      #
      # Odpowiednik c10::StorageImpl::set_allocator.

      ##
      # :method: set_data_ptr
      #
      # Odpowiednik c10::StorageImpl::set_data_ptr.

      ##
      # :method: set_data_ptr_noswap
      #
      # Odpowiednik c10::StorageImpl::set_data_ptr_noswap.

      ##
      # :method: set_nbytes
      #
      # Odpowiednik c10::StorageImpl::set_nbytes.

      ##
      # :method: set_received_cuda
      #
      # Odpowiednik c10::StorageImpl::set_received_cuda.

      ##
      # :method: set_resizable
      #
      # Odpowiednik c10::StorageImpl::set_resizable.

      ##
      # :method: set_throw_on_mutable_data_ptr
      #
      # Odpowiednik c10::StorageImpl::set_throw_on_mutable_data_ptr.

      ##
      # :method: set_warn_deprecated_on_mutable_data_ptr
      #
      # Odpowiednik c10::StorageImpl::set_warn_deprecated_on_mutable_data_ptr.

      ##
      # :method: throw_data_ptr_access_error
      #
      # Odpowiednik c10::StorageImpl::throw_data_ptr_access_error.

      ##
      # :method: unsafe_set_nbytes
      #
      # Odpowiednik c10::StorageImpl::unsafe_set_nbytes.
    end

    # Interfejs c10 dla StorageType.
    class StorageType
      ##
      # :method: annotation_str_impl
      #
      # Odpowiednik c10::StorageType::annotation_str_impl.
    end

    # Interfejs c10 dla Stride.
    class Stride
      ##
      # :method: ==
      #
      # Odpowiednik c10::Stride::operator==.

      ##
      # :method: is_complete
      #
      # Odpowiednik c10::Stride::isComplete.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::Stride::Stride.
    end

    # Interfejs c10 dla StringType.
    class StringType
      ##
      # :method: annotation_str_impl
      #
      # Odpowiednik c10::StringType::annotation_str_impl.
    end

    # Interfejs c10 dla StrongTypePtr.
    class StrongTypePtr
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::StrongTypePtr::StrongTypePtr.
    end

    # Interfejs c10 dla SymBool.
    class SymBool
      ##
      # :method: release
      #
      # Odpowiednik c10::SymBool::release.

      ##
      # :method: to_sym_node_impl_unowned
      #
      # Odpowiednik c10::SymBool::toSymNodeImplUnowned.
    end

    # Interfejs c10 dla SymBoolType.
    class SymBoolType
      ##
      # :method: annotation_str_impl
      #
      # Odpowiednik c10::SymBoolType::annotation_str_impl.
    end

    # Interfejs c10 dla SymFloat.
    class SymFloat
      ##
      # :method: release
      #
      # Odpowiednik c10::SymFloat::release.

      ##
      # :method: to_sym_node_impl_unowned
      #
      # Odpowiednik c10::SymFloat::toSymNodeImplUnowned.
    end

    # Interfejs c10 dla SymFloatType.
    class SymFloatType
      ##
      # :method: annotation_str_impl
      #
      # Odpowiednik c10::SymFloatType::annotation_str_impl.
    end

    # Interfejs c10 dla SymInt.
    class SymInt
      ##
      # :method: assign
      #
      # Odpowiednik c10::SymInt::operator=.

      ##
      # :method: close
      #
      # Odpowiednik c10::SymInt::~SymInt.

      ##
      # :method: release
      #
      # Odpowiednik c10::SymInt::release.

      ##
      # :method: release_
      #
      # Odpowiednik c10::SymInt::release_.

      ##
      # :method: to_sym_node_impl_unowned
      #
      # Odpowiednik c10::SymInt::toSymNodeImplUnowned.

      ##
      # :method: unsafe_set_data
      #
      # Odpowiednik c10::SymInt::unsafe_set_data.
    end

    # Interfejs c10 dla SymIntType.
    class SymIntType
      ##
      # :method: annotation_str_impl
      #
      # Odpowiednik c10::SymIntType::annotation_str_impl.
    end

    # Interfejs c10 dla SymNodeImpl.
    class SymNodeImpl
      ##
      # :method: close
      #
      # Odpowiednik c10::SymNodeImpl::~SymNodeImpl.

      ##
      # :method: dyn_cast
      #
      # Odpowiednik c10::SymNodeImpl::dyn_cast.

      ##
      # :method: to_string
      #
      # Odpowiednik c10::SymNodeImpl::operator<<.
    end

    # Interfejs c10 dla Symbol.
    class Symbol
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::Symbol::Symbol.
    end

    # Interfejs c10 dla SymbolicShape.
    class SymbolicShape
      ##
      # :method: dump
      #
      # Odpowiednik c10::SymbolicShape::dump.
    end

    # Interfejs c10 dla SymbolicShapeMeta.
    class SymbolicShapeMeta
      ##
      # :method: assume_channels_last
      #
      # Odpowiednik c10::SymbolicShapeMeta::assume_channels_last.

      ##
      # :method: assume_channels_last_3d
      #
      # Odpowiednik c10::SymbolicShapeMeta::assume_channels_last_3d.

      ##
      # :method: assume_channels_last_3d_contiguous
      #
      # Odpowiednik c10::SymbolicShapeMeta::assume_channels_last_3d_contiguous.

      ##
      # :method: assume_channels_last_contiguous
      #
      # Odpowiednik c10::SymbolicShapeMeta::assume_channels_last_contiguous.

      ##
      # :method: assume_contiguous
      #
      # Odpowiednik c10::SymbolicShapeMeta::assume_contiguous.

      ##
      # :method: assume_non_overlapping_and_dense
      #
      # Odpowiednik c10::SymbolicShapeMeta::assume_non_overlapping_and_dense.

      ##
      # :method: close
      #
      # Odpowiednik c10::SymbolicShapeMeta::~SymbolicShapeMeta.

      ##
      # :method: dim
      #
      # Odpowiednik c10::SymbolicShapeMeta::dim.

      ##
      # :method: has_is_channels_last
      #
      # Odpowiednik c10::SymbolicShapeMeta::has_is_channels_last.

      ##
      # :method: has_is_channels_last_3d
      #
      # Odpowiednik c10::SymbolicShapeMeta::has_is_channels_last_3d.

      ##
      # :method: has_is_channels_last_3d_contiguous
      #
      # Odpowiednik c10::SymbolicShapeMeta::has_is_channels_last_3d_contiguous.

      ##
      # :method: has_is_channels_last_contiguous
      #
      # Odpowiednik c10::SymbolicShapeMeta::has_is_channels_last_contiguous.

      ##
      # :method: has_is_contiguous
      #
      # Odpowiednik c10::SymbolicShapeMeta::has_is_contiguous.

      ##
      # :method: has_is_non_overlapping_and_dense
      #
      # Odpowiednik c10::SymbolicShapeMeta::has_is_non_overlapping_and_dense.

      ##
      # :method: has_numel
      #
      # Odpowiednik c10::SymbolicShapeMeta::has_numel.

      ##
      # :method: is_channels_last
      #
      # Odpowiednik c10::SymbolicShapeMeta::is_channels_last.

      ##
      # :method: is_channels_last_3d
      #
      # Odpowiednik c10::SymbolicShapeMeta::is_channels_last_3d.

      ##
      # :method: is_channels_last_3d_contiguous
      #
      # Odpowiednik c10::SymbolicShapeMeta::is_channels_last_3d_contiguous.

      ##
      # :method: is_channels_last_contiguous
      #
      # Odpowiednik c10::SymbolicShapeMeta::is_channels_last_contiguous.

      ##
      # :method: is_contiguous
      #
      # Odpowiednik c10::SymbolicShapeMeta::is_contiguous.

      ##
      # :method: is_non_overlapping_and_dense
      #
      # Odpowiednik c10::SymbolicShapeMeta::is_non_overlapping_and_dense.

      ##
      # :method: numel
      #
      # Odpowiednik c10::SymbolicShapeMeta::numel.

      ##
      # :method: refresh_contiguous
      #
      # Odpowiednik c10::SymbolicShapeMeta::refresh_contiguous.

      ##
      # :method: refresh_numel
      #
      # Odpowiednik c10::SymbolicShapeMeta::refresh_numel.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::SymbolicShapeMeta::SymbolicShapeMeta.
    end

    # Interfejs c10 dla TensorImpl.
    class TensorImpl
      ##
      # :method: _change_backend_component_keys
      #
      # Odpowiednik c10::TensorImpl::_change_backend_component_keys.

      ##
      # :method: _fw_grad
      #
      # Odpowiednik c10::TensorImpl::_fw_grad.

      ##
      # :method: _set_conj
      #
      # Odpowiednik c10::TensorImpl::_set_conj.

      ##
      # :method: _set_fw_grad
      #
      # Odpowiednik c10::TensorImpl::_set_fw_grad.

      ##
      # :method: _set_neg
      #
      # Odpowiednik c10::TensorImpl::_set_neg.

      ##
      # :method: _set_zero
      #
      # Odpowiednik c10::TensorImpl::_set_zero.

      ##
      # :method: autograd_meta
      #
      # Odpowiednik c10::TensorImpl::autograd_meta.

      ##
      # :method: bump_version
      #
      # Odpowiednik c10::TensorImpl::bump_version.

      ##
      # :method: close
      #
      # Odpowiednik c10::TensorImpl::~TensorImpl.

      ##
      # :method: data
      #
      # Odpowiednik c10::TensorImpl::data.

      ##
      # :method: data_dtype_initialized
      #
      # Odpowiednik c10::TensorImpl::data_dtype_initialized.

      ##
      # :method: data_ptr_impl
      #
      # Odpowiednik c10::TensorImpl::data_ptr_impl.

      ##
      # :method: dtype
      #
      # Odpowiednik c10::TensorImpl::dtype.

      ##
      # :method: empty_tensor_restride
      #
      # Odpowiednik c10::TensorImpl::empty_tensor_restride.

      ##
      # :method: empty_tensor_restride_symint
      #
      # Odpowiednik c10::TensorImpl::empty_tensor_restride_symint.

      ##
      # :method: extend
      #
      # Odpowiednik c10::TensorImpl::Extend.

      ##
      # :method: free_memory
      #
      # Odpowiednik c10::TensorImpl::FreeMemory.

      ##
      # :method: generic_set_sizes_contiguous
      #
      # Odpowiednik c10::TensorImpl::generic_set_sizes_contiguous.

      ##
      # :method: generic_sizes
      #
      # Odpowiednik c10::TensorImpl::generic_sizes.

      ##
      # :method: generic_storage_offset
      #
      # Odpowiednik c10::TensorImpl::generic_storage_offset.

      ##
      # :method: generic_strides
      #
      # Odpowiednik c10::TensorImpl::generic_strides.

      ##
      # :method: get_backend_meta
      #
      # Odpowiednik c10::TensorImpl::get_backend_meta.

      ##
      # :method: get_backend_meta_intrusive_ptr
      #
      # Odpowiednik c10::TensorImpl::get_backend_meta_intrusive_ptr.

      ##
      # :method: grad
      #
      # Odpowiednik c10::TensorImpl::grad.

      ##
      # :method: has_compatible_shallow_copy_type
      #
      # Odpowiednik c10::TensorImpl::has_compatible_shallow_copy_type.

      ##
      # :method: layout
      #
      # Odpowiednik c10::TensorImpl::layout.

      ##
      # :method: mutable_data
      #
      # Odpowiednik c10::TensorImpl::mutable_data.

      ##
      # :method: mutable_data_dtype_initialized
      #
      # Odpowiednik c10::TensorImpl::mutable_data_dtype_initialized.

      ##
      # :method: mutable_data_ptr_impl
      #
      # Odpowiednik c10::TensorImpl::mutable_data_ptr_impl.

      ##
      # :method: mutable_float_data
      #
      # Odpowiednik c10::TensorImpl::mutable_data.

      ##
      # :method: mutable_grad
      #
      # Odpowiednik c10::TensorImpl::mutable_grad.

      ##
      # :method: named_tensor_meta
      #
      # Odpowiednik c10::TensorImpl::named_tensor_meta.

      ##
      # :method: pyobj_slot
      #
      # Odpowiednik c10::TensorImpl::pyobj_slot.

      ##
      # :method: raw_mutable_data
      #
      # Odpowiednik c10::TensorImpl::raw_mutable_data.

      ##
      # :method: release_resources
      #
      # Odpowiednik c10::TensorImpl::release_resources.

      ##
      # :method: release_storage_and_set_meta_custom_data_ptr_error_msg_
      #
      # Odpowiednik c10::TensorImpl::release_storage_and_set_meta_custom_data_ptr_error_msg_.

      ##
      # :method: remove_autograd_key
      #
      # Odpowiednik c10::TensorImpl::remove_autograd_key.

      ##
      # :method: reserve_space
      #
      # Odpowiednik c10::TensorImpl::ReserveSpace.

      ##
      # :method: reshape
      #
      # Odpowiednik c10::TensorImpl::Reshape.

      ##
      # :method: resize
      #
      # Odpowiednik c10::TensorImpl::Resize.

      ##
      # :method: set_allow_tensor_metadata_change
      #
      # Odpowiednik c10::TensorImpl::set_allow_tensor_metadata_change.

      ##
      # :method: set_autograd_meta
      #
      # Odpowiednik c10::TensorImpl::set_autograd_meta.

      ##
      # :method: set_backend_meta
      #
      # Odpowiednik c10::TensorImpl::set_backend_meta.

      ##
      # :method: set_custom_device
      #
      # Odpowiednik c10::TensorImpl::set_custom_device.

      ##
      # :method: set_custom_layout
      #
      # Odpowiednik c10::TensorImpl::set_custom_layout.

      ##
      # :method: set_custom_sizes_strides
      #
      # Odpowiednik c10::TensorImpl::set_custom_sizes_strides.

      ##
      # :method: set_named_tensor_meta
      #
      # Odpowiednik c10::TensorImpl::set_named_tensor_meta.

      ##
      # :method: set_python_custom_device
      #
      # Odpowiednik c10::TensorImpl::set_python_custom_device.

      ##
      # :method: set_python_custom_layout
      #
      # Odpowiednik c10::TensorImpl::set_python_custom_layout.

      ##
      # :method: set_python_custom_sizes_strides
      #
      # Odpowiednik c10::TensorImpl::set_python_custom_sizes_strides.

      ##
      # :method: set_python_dispatch
      #
      # Odpowiednik c10::TensorImpl::set_python_dispatch.

      ##
      # :method: set_requires_grad
      #
      # Odpowiednik c10::TensorImpl::set_requires_grad.

      ##
      # :method: set_size
      #
      # Odpowiednik c10::TensorImpl::set_size.

      ##
      # :method: set_sizes_and_strides
      #
      # Odpowiednik c10::TensorImpl::set_sizes_and_strides.

      ##
      # :method: set_sizes_contiguous
      #
      # Odpowiednik c10::TensorImpl::set_sizes_contiguous.

      ##
      # :method: set_storage_access_should_throw
      #
      # Odpowiednik c10::TensorImpl::set_storage_access_should_throw.

      ##
      # :method: set_storage_and_dtype
      #
      # Odpowiednik c10::TensorImpl::set_storage_and_dtype.

      ##
      # :method: set_storage_keep_dtype
      #
      # Odpowiednik c10::TensorImpl::set_storage_keep_dtype.

      ##
      # :method: set_storage_offset
      #
      # Odpowiednik c10::TensorImpl::set_storage_offset.

      ##
      # :method: set_stride
      #
      # Odpowiednik c10::TensorImpl::set_stride.

      ##
      # :method: set_version_counter
      #
      # Odpowiednik c10::TensorImpl::set_version_counter.

      ##
      # :method: set_wrapped_number
      #
      # Odpowiednik c10::TensorImpl::set_wrapped_number.

      ##
      # :method: shallow_copy_and_detach
      #
      # Odpowiednik c10::TensorImpl::shallow_copy_and_detach.

      ##
      # :method: shallow_copy_from
      #
      # Odpowiednik c10::TensorImpl::shallow_copy_from.

      ##
      # :method: share_data
      #
      # Odpowiednik c10::TensorImpl::ShareData.

      ##
      # :method: share_external_pointer
      #
      # Odpowiednik c10::TensorImpl::ShareExternalPointer.

      ##
      # :method: sizes_and_strides
      #
      # Odpowiednik c10::TensorImpl::sizes_and_strides.

      ##
      # :method: unsafe_storage
      #
      # Odpowiednik c10::TensorImpl::unsafe_storage.

      ##
      # :method: version_counter
      #
      # Odpowiednik c10::TensorImpl::version_counter.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::TensorImpl::TensorImpl.
    end

    # Interfejs c10 dla TensorType.
    class TensorType
      ##
      # :method: merge
      #
      # Odpowiednik c10::TensorType::merge.

      ##
      # :method: scalar_type
      #
      # Odpowiednik c10::TensorType::scalarType.

      ##
      # :method: stride_properties
      #
      # Odpowiednik c10::TensorType::stride_properties.

      ##
      # :method: with_sizes
      #
      # Odpowiednik c10::TensorType::withSizes.

      ##
      # :method: with_sizes_strides
      #
      # Odpowiednik c10::TensorType::withSizesStrides.

      ##
      # :method: with_strides
      #
      # Odpowiednik c10::TensorType::withStrides.

      ##
      # :singleton-method: contiguous_strides_of
      #
      # Odpowiednik c10::TensorType::contiguousStridesOf.

      ##
      # :singleton-method: create_contiguous
      #
      # Odpowiednik c10::TensorType::createContiguous.

      ##
      # :singleton-method: from_bool_type
      #
      # Odpowiednik c10::TensorType::fromBoolType.

      ##
      # :singleton-method: from_metadata
      #
      # Odpowiednik c10::TensorType::create.

      ##
      # :singleton-method: from_number_type
      #
      # Odpowiednik c10::TensorType::fromNumberType.
    end

    # Interfejs c10 dla ThreadLocalDebugInfo.
    class ThreadLocalDebugInfo
      ##
      # :singleton-method: _force_current_debug_info
      #
      # Odpowiednik c10::ThreadLocalDebugInfo::_forceCurrentDebugInfo.

      ##
      # :singleton-method: _peek
      #
      # Odpowiednik c10::ThreadLocalDebugInfo::_peek.

      ##
      # :singleton-method: _pop
      #
      # Odpowiednik c10::ThreadLocalDebugInfo::_pop.

      ##
      # :singleton-method: _push
      #
      # Odpowiednik c10::ThreadLocalDebugInfo::_push.

      ##
      # :singleton-method: current
      #
      # Odpowiednik c10::ThreadLocalDebugInfo::current.

      ##
      # :singleton-method: get
      #
      # Odpowiednik c10::ThreadLocalDebugInfo::get.
    end

    # Interfejs c10 dla TupleElements.
    class TupleElements
      ##
      # :method: close
      #
      # Odpowiednik c10::ivalue::TupleElements::~TupleElements.

      ##
      # :singleton-method: from_array_ref
      #
      # Odpowiednik c10::ivalue::TupleElements::TupleElements.
    end

    # Interfejs c10 dla TupleType.
    class TupleType
      ##
      # :method: is_subtype_of_ext
      #
      # Odpowiednik c10::TupleType::isSubtypeOfExt.

      ##
      # :method: names
      #
      # Odpowiednik c10::TupleType::names.

      ##
      # :method: schema
      #
      # Odpowiednik c10::TupleType::schema.

      ##
      # :singleton-method: create_named
      #
      # Odpowiednik c10::TupleType::createNamed.

      ##
      # :singleton-method: create_named_views
      #
      # Odpowiednik c10::TupleType::createNamed.
    end

    # Interfejs c10 dla Type.
    class Type
      ##
      # :method: annotation_str
      #
      # Odpowiednik c10::Type::annotation_str.

      ##
      # :method: close
      #
      # Odpowiednik c10::Type::~Type.

      ##
      # :method: is_subtype_of_ext
      #
      # Odpowiednik c10::Type::isSubtypeOfExt.

      ##
      # :method: qualified_type_name
      #
      # Odpowiednik c10::NamedType::name.
    end

    # Interfejs c10 dla TypeFactoryBase.
    class TypeFactoryBase
      ##
      # :singleton-method: base_python_types
      #
      # Odpowiednik c10::TypeFactoryBase::basePythonTypes.

      ##
      # :singleton-method: create
      #
      # Odpowiednik c10::TypeFactoryBase::create.

      ##
      # :singleton-method: create_named
      #
      # Odpowiednik c10::TypeFactoryBase::createNamed.

      ##
      # :singleton-method: create_named_tuple
      #
      # Odpowiednik c10::TypeFactoryBase::createNamedTuple.

      ##
      # :singleton-method: create_tuple
      #
      # Odpowiednik c10::ivalue::TupleTypeFactory::create.

      ##
      # :singleton-method: fallback
      #
      # Odpowiednik c10::ivalue::TupleTypeFactory::fallback.

      ##
      # :singleton-method: get
      #
      # Odpowiednik c10::TypeFactoryBase::get.
    end

    # Interfejs c10 dla TypeIndex.
    class TypeIndex
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::util::type_index::type_index.
    end

    # Interfejs c10 dla UndefinedTensorImpl.
    class UndefinedTensorImpl
      ##
      # :method: set_storage_offset
      #
      # Odpowiednik c10::UndefinedTensorImpl::set_storage_offset.

      ##
      # :singleton-method: singleton
      #
      # Odpowiednik c10::UndefinedTensorImpl::singleton.
    end

    # Interfejs c10 dla UnionType.
    class UnionType
      ##
      # :method: subtract_type_set
      #
      # Odpowiednik c10::UnionType::subtractTypeSet.
    end

    # Interfejs c10 dla WarnAlways.
    class WarnAlways
      ##
      # :method: close
      #
      # Odpowiednik c10::WarningUtils::WarnAlways::~WarnAlways.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::WarningUtils::WarnAlways::WarnAlways.
    end

    # Interfejs c10 dla Warning.
    class Warning
      ##
      # :method: msg
      #
      # Odpowiednik c10::Warning::msg.

      ##
      # :method: source_location
      #
      # Odpowiednik c10::Warning::source_location.

      ##
      # :method: type
      #
      # Odpowiednik c10::Warning::type.

      ##
      # :method: verbatim
      #
      # Odpowiednik c10::Warning::verbatim.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::Warning::Warning.
    end

    # Interfejs c10 dla WeakIValue.
    class WeakIValue
      ##
      # :method: close
      #
      # Odpowiednik c10::WeakIValue::~WeakIValue.
    end

    # Interfejs c10 dla WeakIntrusivePtr.
    class WeakIntrusivePtr
      ##
      # :method: _unsafe_get_target
      #
      # Odpowiednik c10::weak_intrusive_ptr::_unsafe_get_target.

      ##
      # :method: assign
      #
      # Odpowiednik c10::weak_intrusive_ptr::operator=.

      ##
      # :method: close
      #
      # Odpowiednik c10::weak_intrusive_ptr::~weak_intrusive_ptr<T, NullType>.

      ##
      # :method: lock
      #
      # Odpowiednik c10::weak_intrusive_ptr::lock.

      ##
      # :method: raw_decref
      #
      # Odpowiednik c10::raw::weak_intrusive_ptr::decref.

      ##
      # :method: raw_incref
      #
      # Odpowiednik c10::raw::weak_intrusive_ptr::incref.

      ##
      # :method: raw_lock
      #
      # Odpowiednik c10::raw::weak_intrusive_ptr::lock.

      ##
      # :method: raw_use_count
      #
      # Odpowiednik c10::raw::weak_intrusive_ptr::use_count.

      ##
      # :method: release
      #
      # Odpowiednik c10::weak_intrusive_ptr::release.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::weak_intrusive_ptr::weak_intrusive_ptr<T, NullType>.

      ##
      # :singleton-method: reclaim
      #
      # Odpowiednik c10::weak_intrusive_ptr::reclaim.

      ##
      # :singleton-method: reclaim_copy
      #
      # Odpowiednik c10::weak_intrusive_ptr::reclaim_copy.
    end

    # Interfejs c10 dla WeakOrStrongCompilationUnit.
    class WeakOrStrongCompilationUnit
      ##
      # :method: get_strong_ref_or_throw
      #
      # Odpowiednik c10::WeakOrStrongCompilationUnit::getStrongRefOrThrow.

      ##
      # :method: get_weak_ref_or_throw
      #
      # Odpowiednik c10::WeakOrStrongCompilationUnit::getWeakRefOrThrow.

      ##
      # :method: holding_empty_strong_ref
      #
      # Odpowiednik c10::WeakOrStrongCompilationUnit::holdingEmptyStrongRef.

      ##
      # :method: holding_strong_ref
      #
      # Odpowiednik c10::WeakOrStrongCompilationUnit::holdingStrongRef.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::WeakOrStrongCompilationUnit::WeakOrStrongCompilationUnit.
    end

    # Interfejs c10 dla WeakOrStrongTypePtr.
    class WeakOrStrongTypePtr
      ##
      # :method: as_weak_type_ptr
      #
      # Odpowiednik c10::WeakOrStrongTypePtr::asWeakTypePtr.

      ##
      # :method: holds_empty_strong_ref
      #
      # Odpowiednik c10::WeakOrStrongTypePtr::holds_empty_strong_ref.

      ##
      # :method: holds_strong_ref
      #
      # Odpowiednik c10::WeakOrStrongTypePtr::holds_strong_ref.

      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::WeakOrStrongTypePtr::WeakOrStrongTypePtr.
    end

    # Interfejs c10 dla WeakTypePtr.
    class WeakTypePtr
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::WeakTypePtr::WeakTypePtr.
    end
  end
end
