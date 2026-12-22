# frozen_string_literal: true

# Generowane przez tools/c10_additions.py.
# Deklaracje LibTorch 2.15 dla RbTorchAI.
module RbTorchAI
  # Deklaracje LibTorch 2.15 dla C10.
  module C10
    ##
    # :singleton-method: add_overflows
    #
    #   c10::add_overflows: bool (T, T, T *)

    ##
    # :singleton-method: format_sym_int_array_ref_to_int_array_ref_error
    #
    #   c10::formatSymIntArrayRefToIntArrayRefError: std::string (SymIntArrayRef, const SymInt &, const char *, int64_t)

    ##
    # :singleton-method: get_device_allocator
    #
    #   c10::getDeviceAllocator: DeviceAllocator *(const DeviceType &)

    ##
    # :singleton-method: get_scalar_type_abbr
    #
    #   c10::getScalarTypeAbbr: std::string_view (ScalarType)

    ##
    # :singleton-method: hash_mempool_id
    #
    #   c10::MempoolIdHash::operator(): std::size_t (const MempoolId_t &) const noexcept

    ##
    # :singleton-method: make_scope_exit
    #
    #   c10::make_scope_exit: scope_exit<std::decay_t<Callable>> (Callable &&)

    ##
    # :singleton-method: opaque_scalar_type
    #
    #   c10::opaqueScalarType: ScalarType (ScalarType)

    ##
    # :singleton-method: safe_conv
    #
    #   c10::safe_conv: To (From, const char *)

    ##
    # :singleton-method: sym_equals
    #
    #   c10::sym_equals: c10::SymBool (SymIntArrayRef, SymIntArrayRef)

    ##
    # :singleton-method: transparent_string_hash
    #
    #   c10::TransparentStringHash::operator(): size_t (std::string_view) const noexcept

    ##
    # :singleton-method: unchecked_cast_to_int
    #
    #   c10::unchecked_cast_to_int: dest_t (src_t)

    ##
    # :singleton-method: unsafe_wrapping_convert
    #
    #   c10::unsafe_wrapping_convert: To (From, const char *)

    # Deklaracje LibTorch 2.15 dla AutogradState.
    class AutogradState
      ##
      # :method: get_grad_layout_enforcement_enabled
      #
      #   c10::AutogradState::get_grad_layout_enforcement_enabled: bool () const

      ##
      # :method: get_graph_exec_group
      #
      #   c10::AutogradState::get_graph_exec_group: const std::optional<SafePyObject> &() const

      ##
      # :method: set_grad_layout_enforcement_enabled
      #
      #   c10::AutogradState::set_grad_layout_enforcement_enabled: void (bool)

      ##
      # :method: set_graph_exec_group
      #
      #   c10::AutogradState::set_graph_exec_group: void (const std::optional<SafePyObject> &)
    end

    # Deklaracje LibTorch 2.15 dla CachingAllocator.
    module CachingAllocator
      ##
      # :singleton-method: get_allocator_settings
      #
      #   c10::CachingAllocator::getAllocatorSettings: std::string ()

      ##
      # :singleton-method: set_allocator_settings
      #
      #   c10::CachingAllocator::setAllocatorSettings: void (const std::string &)

      # Deklaracje LibTorch 2.15 dla AcceleratorAllocatorConfig.
      class AcceleratorAllocatorConfig
        ##
        # :method: close
        #
        #   c10::CachingAllocator::AcceleratorAllocatorConfig::~AcceleratorAllocatorConfig: void ()

        ##
        # :method: parse_args
        #
        #   c10::CachingAllocator::AcceleratorAllocatorConfig::parseArgs: void (const std::string &)

        ##
        # :singleton-method: call_device_config_parser_hook
        #
        #   c10::CachingAllocator::AcceleratorAllocatorConfig::callDeviceConfigParserHook: void (const std::string &)

        ##
        # :singleton-method: garbage_collection_threshold
        #
        #   c10::CachingAllocator::AcceleratorAllocatorConfig::garbage_collection_threshold: double ()

        ##
        # :singleton-method: get_config_parser_hook
        #
        #   c10::CachingAllocator::AcceleratorAllocatorConfig::getConfigParserHook: std::function<void (const std::string &)> &()

        ##
        # :singleton-method: get_keys
        #
        #   c10::CachingAllocator::AcceleratorAllocatorConfig::getKeys: const std::unordered_set<std::string> &()

        ##
        # :singleton-method: get_mutable_keys
        #
        #   c10::CachingAllocator::AcceleratorAllocatorConfig::getMutableKeys: std::unordered_set<std::string> &()

        ##
        # :singleton-method: instance
        #
        #   c10::CachingAllocator::AcceleratorAllocatorConfig::instance: AcceleratorAllocatorConfig &()

        ##
        # :singleton-method: large_segment_size
        #
        #   c10::CachingAllocator::AcceleratorAllocatorConfig::large_segment_size: size_t ()

        ##
        # :singleton-method: last_allocator_settings
        #
        #   c10::CachingAllocator::AcceleratorAllocatorConfig::last_allocator_settings: std::string ()

        ##
        # :singleton-method: max_non_split_rounding_size
        #
        #   c10::CachingAllocator::AcceleratorAllocatorConfig::max_non_split_rounding_size: size_t ()

        ##
        # :singleton-method: max_split_size
        #
        #   c10::CachingAllocator::AcceleratorAllocatorConfig::max_split_size: size_t ()

        ##
        # :singleton-method: pinned_max_cached_size
        #
        #   c10::CachingAllocator::AcceleratorAllocatorConfig::pinned_max_cached_size: size_t ()

        ##
        # :singleton-method: pinned_max_round_threshold
        #
        #   c10::CachingAllocator::AcceleratorAllocatorConfig::pinned_max_round_threshold: size_t ()

        ##
        # :singleton-method: pinned_use_background_threads
        #
        #   c10::CachingAllocator::AcceleratorAllocatorConfig::pinned_use_background_threads: bool ()

        ##
        # :singleton-method: register_device_config_parser_hook
        #
        #   c10::CachingAllocator::AcceleratorAllocatorConfig::registerDeviceConfigParserHook: void (std::function<void (const std::string &)> &&, const std::un

        ##
        # :singleton-method: roundup_power2_divisions
        #
        #   c10::CachingAllocator::AcceleratorAllocatorConfig::roundup_power2_divisions: const std::vector<size_t> &()
        #   c10::CachingAllocator::AcceleratorAllocatorConfig::roundup_power2_divisions: size_t (size_t)

        ##
        # :singleton-method: use_expandable_segments
        #
        #   c10::CachingAllocator::AcceleratorAllocatorConfig::use_expandable_segments: bool ()
      end

      # Deklaracje LibTorch 2.15 dla ConfigTokenizer.
      class ConfigTokenizer
        ##
        # :method: []
        #
        #   c10::CachingAllocator::ConfigTokenizer::operator[]: const std::string &(size_t) const

        ##
        # :method: check_token
        #
        #   c10::CachingAllocator::ConfigTokenizer::checkToken: bool (size_t, const std::string &) const

        ##
        # :method: size
        #
        #   c10::CachingAllocator::ConfigTokenizer::size: size_t () const

        ##
        # :method: skip_key
        #
        #   c10::CachingAllocator::ConfigTokenizer::skipKey: size_t (size_t) const

        ##
        # :method: to_bool
        #
        #   c10::CachingAllocator::ConfigTokenizer::toBool: bool (size_t) const

        ##
        # :method: to_double
        #
        #   c10::CachingAllocator::ConfigTokenizer::toDouble: double (size_t) const

        ##
        # :method: to_size_t
        #
        #   c10::CachingAllocator::ConfigTokenizer::toSizeT: size_t (size_t) const

        ##
        # :singleton-method: new
        #
        #   c10::CachingAllocator::ConfigTokenizer::ConfigTokenizer: void (const std::string &)
      end

      # Deklaracje LibTorch 2.15 dla DeviceConfigParserHookRegistry.
      class DeviceConfigParserHookRegistry
        ##
        # :singleton-method: new
        #
        #   c10::CachingAllocator::DeviceConfigParserHookRegistry::DeviceConfigParserHookRegistry: void (std::function<void (const std::string &)> &&, const std
      end
    end

    # Deklaracje LibTorch 2.15 dla CachingDeviceAllocator.
    module CachingDeviceAllocator
      ##
      # :singleton-method: parse_trace_entry_action
      #
      #   c10::CachingDeviceAllocator::parseTraceEntryAction: TraceEntry::Action (std::string_view)

      # Deklaracje LibTorch 2.15 dla AnnotationEntry.
      class AnnotationEntry
        ##
        # :method: record_user_metadata
        #
        #   c10::CachingDeviceAllocator::AnnotationEntry::recordUserMetadata: void (const std::string &, std::string)

        ##
        # :singleton-method: new
        #
        #   c10::CachingDeviceAllocator::AnnotationEntry::AnnotationEntry: void (c10::DeviceIndex, approx_time_t)
      end

      # Deklaracje LibTorch 2.15 dla TraceEntry.
      class TraceEntry
        ##
        # :singleton-method: new
        #
        #   c10::CachingDeviceAllocator::TraceEntry::TraceEntry: void (Action, c10::DeviceIndex, size_t, size_t, void *, MempoolId_t, approx_time_t, std::shared
      end
    end

    # Deklaracje LibTorch 2.15 dla ComplexBFloat16.
    class ComplexBFloat16
      ##
      # :method: add!
      #
      #   c10::complex::operator+=: complex<BFloat16> &(const complex<BFloat16> &)

      ##
      # :method: imag
      #
      #   c10::complex::imag: BFloat16 () const

      ##
      # :method: mul!
      #
      #   c10::complex::operator*=: complex<BFloat16> &(const complex<BFloat16> &)

      ##
      # :method: real
      #
      #   c10::complex::real: BFloat16 () const

      ##
      # :method: sub!
      #
      #   c10::complex::operator-=: complex<BFloat16> &(const complex<BFloat16> &)

      ##
      # :method: to_complex
      #
      #   c10::complex::operator complex: c10::complex<float> () const

      ##
      # :singleton-method: new
      #
      #   c10::complex::complex: void ()
      #   c10::complex::complex: void (const BFloat16 &, const BFloat16 &)
      #   c10::complex::complex: void (const c10::complex<float> &)
    end

    # Deklaracje LibTorch 2.15 dla DebugInfoKind.
    class DebugInfoKind
      ##
      # :method: !=
      #
      #   c10::DebugInfoKind::operator!=: bool (const DebugInfoKind) const

      ##
      # :method: <
      #
      #   c10::DebugInfoKind::operator<: bool (const DebugInfoKind) const

      ##
      # :method: ==
      #
      #   c10::DebugInfoKind::operator==: bool (const DebugInfoKind) const

      ##
      # :singleton-method: new
      #
      #   c10::DebugInfoKind::DebugInfoKind: void ()
      #   c10::DebugInfoKind::DebugInfoKind: void (value_type)
    end

    # Deklaracje LibTorch 2.15 dla DeviceAllocator.
    class DeviceAllocator
      ##
      # :method: close
      #
      #   c10::DeviceAllocator::~DeviceAllocator: void () noexcept

      ##
      # :method: empty_cache
      #
      #   c10::DeviceAllocator::emptyCache: void (MempoolId_t)

      ##
      # :method: get_device_stats
      #
      #   c10::DeviceAllocator::getDeviceStats: CachingDeviceAllocator::DeviceStats (c10::DeviceIndex)

      ##
      # :method: get_memory_info
      #
      #   c10::DeviceAllocator::getMemoryInfo: std::pair<size_t, size_t> (c10::DeviceIndex)

      ##
      # :method: initialized
      #
      #   c10::DeviceAllocator::initialized: bool ()

      ##
      # :method: record_stream
      #
      #   c10::DeviceAllocator::recordStream: void (const DataPtr &, c10::Stream)

      ##
      # :method: reset_accumulated_stats
      #
      #   c10::DeviceAllocator::resetAccumulatedStats: void (c10::DeviceIndex)

      ##
      # :method: reset_peak_stats
      #
      #   c10::DeviceAllocator::resetPeakStats: void (c10::DeviceIndex)

      ##
      # :singleton-method: new
      #
      #   c10::DeviceAllocator::DeviceAllocator: void ()
    end

    # Deklaracje LibTorch 2.15 dla DeviceCapability.
    class DeviceCapability
      ##
      # :method: for_each_supported_scalar_type
      #
      #   c10::DeviceCapability::forEachSupportedScalarType: void (F &&) const

      ##
      # :singleton-method: new
      #
      #   c10::DeviceCapability::DeviceCapability: void ()
    end

    # Deklaracje LibTorch 2.15 dla DispatchKeyExtractor.
    class DispatchKeyExtractor
      ##
      # :method: dispatch_arg_indices_reverse
      #
      #   c10::DispatchKeyExtractor::dispatchArgIndicesReverse: const c10::utils::bitset &() const

      ##
      # :method: get_dispatch_key_set_from_raw_dispatch_key_set
      #
      #   c10::DispatchKeyExtractor::getDispatchKeySetFromRawDispatchKeySet: DispatchKeySet (DispatchKeySet, DispatchKeySet) const
    end

    # Deklaracje LibTorch 2.15 dla Dispatcher.
    class Dispatcher
      ##
      # :method: has_backend_fallback_for_dispatch_key
      #
      #   c10::Dispatcher::hasBackendFallbackForDispatchKey: bool (DispatchKey) const
    end

    # Deklaracje LibTorch 2.15 dla Errors.
    module Errors
      # Deklaracje LibTorch 2.15 dla BufferError.
      class BufferError
        ##
        # :singleton-method: new
        #
        #   c10::BufferError::BufferError: void (SourceLocation, std::string)
      end

      # Deklaracje LibTorch 2.15 dla DistBackendError.
      class DistBackendError
        ##
        # :singleton-method: new
        #
        #   c10::DistBackendError::DistBackendError: void (SourceLocation, std::string)
      end

      # Deklaracje LibTorch 2.15 dla DistError.
      class DistError
        ##
        # :singleton-method: new
        #
        #   c10::DistError::DistError: void (SourceLocation, std::string)
      end

      # Deklaracje LibTorch 2.15 dla DistNetworkError.
      class DistNetworkError
        ##
        # :singleton-method: new
        #
        #   c10::DistNetworkError::DistNetworkError: void (SourceLocation, std::string)
      end

      # Deklaracje LibTorch 2.15 dla DistQueueEmptyError.
      class DistQueueEmptyError
        ##
        # :singleton-method: new
        #
        #   c10::DistQueueEmptyError::DistQueueEmptyError: void (SourceLocation, std::string)
      end

      # Deklaracje LibTorch 2.15 dla DistStoreError.
      class DistStoreError
        ##
        # :singleton-method: new
        #
        #   c10::DistStoreError::DistStoreError: void (SourceLocation, std::string)
      end

      # Deklaracje LibTorch 2.15 dla EnforceFiniteError.
      class EnforceFiniteError
        ##
        # :singleton-method: new
        #
        #   c10::EnforceFiniteError::EnforceFiniteError: void (SourceLocation, std::string)
      end

      # Deklaracje LibTorch 2.15 dla ErrorAlwaysShowCppStacktrace.
      class ErrorAlwaysShowCppStacktrace
        ##
        # :method: what_without_backtrace
        #
        #   c10::ErrorAlwaysShowCppStacktrace::what_without_backtrace: const char *() const noexcept

        ##
        # :singleton-method: new
        #
        #   c10::ErrorAlwaysShowCppStacktrace::ErrorAlwaysShowCppStacktrace: void (SourceLocation, std::string)
      end

      # Deklaracje LibTorch 2.15 dla IndexError.
      class IndexError
        ##
        # :singleton-method: new
        #
        #   c10::IndexError::IndexError: void (SourceLocation, std::string)
      end

      # Deklaracje LibTorch 2.15 dla LinAlgError.
      class LinAlgError
        ##
        # :singleton-method: new
        #
        #   c10::LinAlgError::LinAlgError: void (SourceLocation, std::string)
      end

      # Deklaracje LibTorch 2.15 dla NotImplementedError.
      class NotImplementedError
        ##
        # :singleton-method: new
        #
        #   c10::NotImplementedError::NotImplementedError: void (SourceLocation, std::string)
      end

      # Deklaracje LibTorch 2.15 dla OnnxfiBackendSystemError.
      class OnnxfiBackendSystemError
        ##
        # :singleton-method: new
        #
        #   c10::OnnxfiBackendSystemError::OnnxfiBackendSystemError: void (SourceLocation, std::string)
      end

      # Deklaracje LibTorch 2.15 dla OutOfMemoryError.
      class OutOfMemoryError
        ##
        # :singleton-method: new
        #
        #   c10::OutOfMemoryError::OutOfMemoryError: void (SourceLocation, std::string)
      end

      # Deklaracje LibTorch 2.15 dla SyntaxError.
      class SyntaxError
        ##
        # :singleton-method: new
        #
        #   c10::SyntaxError::SyntaxError: void (SourceLocation, std::string)
      end

      # Deklaracje LibTorch 2.15 dla TypeError.
      class TypeError
        ##
        # :singleton-method: new
        #
        #   c10::TypeError::TypeError: void (SourceLocation, std::string)
      end

      # Deklaracje LibTorch 2.15 dla ValueError.
      class ValueError
        ##
        # :singleton-method: new
        #
        #   c10::ValueError::ValueError: void (SourceLocation, std::string)
      end
    end

    # Deklaracje LibTorch 2.15 dla FakeTensorMode.
    class FakeTensorMode
      ##
      # :method: clear_constant
      #
      #   c10::FakeTensorMode::clear_constant: void (c10::TensorImpl *) noexcept

      ##
      # :method: clear_non_cpu_constants
      #
      #   c10::FakeTensorMode::clear_non_cpu_constants: void ()

      ##
      # :method: get_constant
      #
      #   c10::FakeTensorMode::get_constant: const c10::intrusive_ptr<c10::TensorImpl> &(c10::TensorImpl *) const

      ##
      # :method: invalidate_constant_aliases
      #
      #   c10::FakeTensorMode::invalidate_constant_aliases: void (c10::StorageImpl *)

      ##
      # :method: set_constant
      #
      #   c10::FakeTensorMode::set_constant: void (c10::TensorImpl *, c10::intrusive_ptr<c10::TensorImpl>)

      ##
      # :singleton-method: new
      #
      #   c10::FakeTensorMode::FakeTensorMode: void (std::shared_ptr<c10::SafePyObject>, std::shared_ptr<c10::SafePyObject>)
    end

    # Deklaracje LibTorch 2.15 dla Float8E4M3FN.
    class Float8E4M3FN
      ##
      # :method: isinf
      #
      #   c10::Float8_e4m3fn::isinf: bool () const
    end

    # Deklaracje LibTorch 2.15 dla Float8E4M3FNUZ.
    class Float8E4M3FNUZ
      ##
      # :method: isinf
      #
      #   c10::Float8_e4m3fnuz::isinf: bool () const
    end

    # Deklaracje LibTorch 2.15 dla HeaderOnlyArrayRef.
    class HeaderOnlyArrayRef
      ##
      # :method: []
      #
      #   c10::HeaderOnlyArrayRef::operator[]: const T &(size_t) const

      ##
      # :method: at
      #
      #   c10::HeaderOnlyArrayRef::at: const T &(size_t) const

      ##
      # :method: back
      #
      #   c10::HeaderOnlyArrayRef::back: const T &() const

      ##
      # :method: front
      #
      #   c10::HeaderOnlyArrayRef::front: const T &() const
    end

    # Deklaracje LibTorch 2.15 dla IValue.
    class IValue
      ##
      # :method: is_unsigned
      #
      #   c10::IValue::isUnsigned: bool () const

      ##
      # :method: to_u_int
      #
      #   c10::IValue::toUInt: uint64_t () const

      ##
      # :singleton-method: from_tuple
      #
      #   c10::IValue::IValue: void (const std::tuple<Args...> &)
      #   c10::IValue::IValue: void (std::tuple<Args...> &&)

      ##
      # :singleton-method: from_unsigned
      #
      #   c10::IValue::IValue: void (uint64_t)
    end

    # Deklaracje LibTorch 2.15 dla IntrusivePtr.
    class IntrusivePtr
      ##
      # :method: <=>
      #
      #   c10::operator<=>: std::strong_ordering (const intrusive_ptr<TTarget1, NullType1> &, const intrusive_ptr<TTarget2, NullType2> &) noexcept

      ##
      # :method: is_uniquely_owned
      #
      #   c10::intrusive_ptr::is_uniquely_owned: bool () const noexcept
    end

    # Deklaracje LibTorch 2.15 dla KernelFunction.
    class KernelFunction
      ##
      # :method: assign
      #
      #   c10::KernelFunction::operator=: KernelFunction &(const KernelFunction &)

      ##
      # :method: boxed_kernel_functor
      #
      #   c10::KernelFunction::boxedKernelFunctor: const KernelFunctor *() const

      ##
      # :method: close
      #
      #   c10::KernelFunction::~KernelFunction: void () noexcept

      ##
      # :method: register_token
      #
      #   c10::KernelFunction::registerToken: void (std::weak_ptr<KernelToken>) const

      ##
      # :singleton-method: move
      #
      #   c10::KernelFunction::KernelFunction: void (KernelFunction &&) noexcept

      ##
      # :singleton-method: new
      #
      #   c10::KernelFunction::KernelFunction: void (const KernelFunction &)
    end

    # Deklaracje LibTorch 2.15 dla KernelToken.
    class KernelToken
      ##
      # :method: invalidate
      #
      #   c10::KernelToken::invalidate: void ()

      ##
      # :method: is_valid
      #
      #   c10::KernelToken::isValid: bool () const
    end

    # Deklaracje LibTorch 2.15 dla OperatorHandle.
    class OperatorHandle
      ##
      # :method: dispatch_key_extractor
      #
      #   c10::OperatorHandle::dispatchKeyExtractor: const DispatchKeyExtractor &() const

      ##
      # :method: get_computed_kernel_for_dispatch_key
      #
      #   c10::OperatorHandle::getComputedKernelForDispatchKey: SafeKernelFunction (DispatchKey) const

      ##
      # :method: get_python_op
      #
      #   c10::OperatorHandle::getPythonOp: PyObject *(F) const

      ##
      # :method: lookup
      #
      #   c10::OperatorHandle::lookup: const KernelFunction &(DispatchKeySet) const
    end

    # Deklaracje LibTorch 2.15 dla SafeKernelFunction.
    class SafeKernelFunction
      ##
      # :method: call_boxed
      #
      #   c10::SafeKernelFunction::callBoxed: void (const OperatorHandle &, DispatchKeySet, Stack *) const

      ##
      # :method: debug
      #
      #   c10::SafeKernelFunction::debug: const std::string &() const

      ##
      # :method: kernel_function
      #
      #   c10::SafeKernelFunction::kernelFunction: const KernelFunction &() const

      ##
      # :method: op_handle
      #
      #   c10::SafeKernelFunction::opHandle: const OperatorHandle &() const

      ##
      # :singleton-method: new
      #
      #   c10::SafeKernelFunction::SafeKernelFunction: void (const KernelFunction *, std::string, std::shared_ptr<OperatorHandle>)
    end

    # Deklaracje LibTorch 2.15 dla ScopeExit.
    class ScopeExit
      ##
      # :method: close
      #
      #   c10::scope_exit::~scope_exit<Callable>: void ()

      ##
      # :method: release
      #
      #   c10::scope_exit::release: void ()

      ##
      # :singleton-method: move
      #
      #   c10::scope_exit::scope_exit<Callable>: void (scope_exit<Callable> &&) noexcept

      ##
      # :singleton-method: new
      #
      #   c10::scope_exit::scope_exit<Callable>: void (Fp &&)
    end

    # Deklaracje LibTorch 2.15 dla SourceLocation.
    module SourceLocation
      ##
      # :singleton-method: current
      #
      #   c10::SourceLocation::current: SourceLocation (const char *, const char *, const std::uint_least32_t) noexcept
    end

    # Deklaracje LibTorch 2.15 dla StaticCastWithInterType.
    module StaticCastWithInterType
      ##
      # :singleton-method: apply
      #
      #   c10::static_cast_with_inter_type::apply: c10::BFloat16 (c10::complex<c10::BFloat16>)
      #   c10::static_cast_with_inter_type::apply: c10::BFloat16 (c10::complex<c10::Half>)
      #   c10::static_cast_with_inter_type::apply: c10::Half (c10::complex<c10::BFloat16>)
      #   c10::static_cast_with_inter_type::apply: c10::complex<c10::BFloat16> (c10::BFloat16)
      #   c10::static_cast_with_inter_type::apply: c10::complex<c10::BFloat16> (c10::Float8_e4m3fn)
      #   c10::static_cast_with_inter_type::apply: c10::complex<c10::BFloat16> (c10::Float8_e4m3fnuz)
      #   c10::static_cast_with_inter_type::apply: c10::complex<c10::BFloat16> (c10::Float8_e5m2)
      #   c10::static_cast_with_inter_type::apply: c10::complex<c10::BFloat16> (c10::Float8_e5m2fnuz)
      #   c10::static_cast_with_inter_type::apply: c10::complex<c10::BFloat16> (c10::Float8_e8m0fnu)
      #   c10::static_cast_with_inter_type::apply: c10::complex<c10::BFloat16> (c10::Half)
      #   c10::static_cast_with_inter_type::apply: c10::complex<c10::BFloat16> (c10::complex<c10::Half>)
      #   c10::static_cast_with_inter_type::apply: c10::complex<c10::BFloat16> (c10::complex<double>)
      #   c10::static_cast_with_inter_type::apply: c10::complex<c10::Half> (c10::complex<c10::BFloat16>)
    end

    # Deklaracje LibTorch 2.15 dla Storage.
    class Storage
      ##
      # :method: swap_data_ptr
      #
      #   c10::Storage::swap_data_ptr: void (Storage &) const

      ##
      # :singleton-method: new
      #
      #   c10::Storage::Storage: void (use_byte_size_t, SymInt, at::DataPtr, at::Allocator *, bool)
    end

    # Deklaracje LibTorch 2.15 dla StorageImpl.
    class StorageImpl
      ##
      # :method: clear_data_ptr_access_error_msg_
      #
      #   c10::StorageImpl::clear_data_ptr_access_error_msg_: void ()

      ##
      # :method: clear_materializer
      #
      #   c10::StorageImpl::clear_materializer: void ()

      ##
      # :method: decref_pyobject
      #
      #   c10::StorageImpl::decref_pyobject: void () const noexcept

      ##
      # :method: has_materializer
      #
      #   c10::StorageImpl::has_materializer: bool () const

      ##
      # :method: incref_pyobject
      #
      #   c10::StorageImpl::incref_pyobject: void () const noexcept

      ##
      # :method: set_materializer
      #
      #   c10::StorageImpl::set_materializer: void (MaterializeFn)

      ##
      # :method: swap_data_ptr
      #
      #   c10::StorageImpl::swap_data_ptr: void (StorageImpl &)

      ##
      # :method: throw_on_immutable_data_ptr
      #
      #   c10::StorageImpl::throw_on_immutable_data_ptr: bool () const

      ##
      # :method: throw_on_mutable_data_ptr
      #
      #   c10::StorageImpl::throw_on_mutable_data_ptr: bool () const

      ##
      # :method: try_incref_pyobject
      #
      #   c10::StorageImpl::try_incref_pyobject: bool () const noexcept
    end

    # Deklaracje LibTorch 2.15 dla Stream.
    class Stream
      ##
      # :method: is_capturing
      #
      #   c10::Stream::is_capturing: bool () const

      ##
      # :method: native_handle
      #
      #   c10::Stream::native_handle: void *() const
    end

    # Deklaracje LibTorch 2.15 dla SymBool.
    class SymBool
      ##
      # :method: to_sym_int
      #
      #   c10::SymBool::toSymInt: SymInt () const
    end

    # Deklaracje LibTorch 2.15 dla SymbolicShapeMeta.
    class SymbolicShapeMeta
      ##
      # :method: has_materialized_sizes
      #
      #   c10::SymbolicShapeMeta::has_materialized_sizes: bool () const

      ##
      # :method: has_materialized_strides
      #
      #   c10::SymbolicShapeMeta::has_materialized_strides: bool () const

      ##
      # :method: is_contiguous
      #
      #   c10::SymbolicShapeMeta::is_contiguous: const SymBool &(at::MemoryFormat) const

      ##
      # :method: materialized_sizes
      #
      #   c10::SymbolicShapeMeta::materialized_sizes: IntArrayRef () const

      ##
      # :method: materialized_strides
      #
      #   c10::SymbolicShapeMeta::materialized_strides: IntArrayRef () const
    end

    # Deklaracje LibTorch 2.15 dla TensorImpl.
    class TensorImpl
      ##
      # :method: decref_pyobject
      #
      #   c10::TensorImpl::decref_pyobject: void () const noexcept

      ##
      # :method: fake_device
      #
      #   c10::TensorImpl::fake_device: std::optional<c10::Device> () const

      ##
      # :method: fake_tensor_mode
      #
      #   c10::TensorImpl::fake_tensor_mode: std::shared_ptr<FakeTensorMode> () const

      ##
      # :method: incref_pyobject
      #
      #   c10::TensorImpl::incref_pyobject: void () const noexcept

      ##
      # :method: is_contiguous_default_impl
      #
      #   c10::TensorImpl::is_contiguous_default_impl: T (at::MemoryFormat) const

      ##
      # :method: is_fake
      #
      #   c10::TensorImpl::is_fake: bool () const

      ##
      # :method: is_non_overlapping_and_dense_or_false
      #
      #   c10::TensorImpl::is_non_overlapping_and_dense_or_false: bool () const

      ##
      # :method: maybe_get_extra_meta
      #
      #   c10::TensorImpl::maybe_get_extra_meta: ExtraMeta *() const

      ##
      # :method: set_and_normalize_fake_device
      #
      #   c10::TensorImpl::set_and_normalize_fake_device: void (c10::Device)

      ##
      # :method: set_fake_device
      #
      #   c10::TensorImpl::set_fake_device: void (c10::Device)

      ##
      # :method: set_fake_tensor_mode
      #
      #   c10::TensorImpl::set_fake_tensor_mode: void (std::shared_ptr<FakeTensorMode>)

      ##
      # :method: sym_is_contiguous
      #
      #   c10::TensorImpl::sym_is_contiguous: c10::SymBool (at::MemoryFormat) const

      ##
      # :method: sym_is_contiguous_default
      #
      #   c10::TensorImpl::sym_is_contiguous_default: c10::SymBool (at::MemoryFormat) const

      ##
      # :method: sym_is_non_overlapping_and_dense
      #
      #   c10::TensorImpl::sym_is_non_overlapping_and_dense: SymBool () const

      ##
      # :method: sym_is_non_overlapping_and_dense_default
      #
      #   c10::TensorImpl::sym_is_non_overlapping_and_dense_default: SymBool () const

      ##
      # :method: try_incref_pyobject
      #
      #   c10::TensorImpl::try_incref_pyobject: bool () const noexcept
    end

    # Deklaracje LibTorch 2.15 dla Utils.
    module Utils
      ##
      # :singleton-method: for_each_set_bit
      #
      #   c10::utils::for_each_set_bit: void (bitset, Func &&)

      ##
      # :singleton-method: unset_env
      #
      #   c10::utils::unset_env: void (const char *)
    end

    # Deklaracje LibTorch 2.15 dla WeakIntrusivePtr.
    class WeakIntrusivePtr
      ##
      # :method: <=>
      #
      #   c10::operator<=>: std::strong_ordering (const weak_intrusive_ptr<TTarget1, NullType1> &, const weak_intrusive_ptr<TTarget2, NullType2> &) noexcept
    end
  end

  # Deklaracje LibTorch 2.15 dla Generator.
  class Generator
    ##
    # :method: philox_state
    #
    #   c10::GeneratorImpl::philox_state: void (uint64_t, at::Tensor &, at::Tensor &, at::Tensor &)
  end

  # Deklaracje LibTorch 2.15 dla Scalar.
  class Scalar
    ##
    # :method: is_unsigned
    #
    #   c10::Scalar::isUnsigned: bool () const

    ##
    # :method: to_b_complex32
    #
    #   c10::Scalar::toBComplex32: c10::complex<c10::BFloat16> () const
  end
end
