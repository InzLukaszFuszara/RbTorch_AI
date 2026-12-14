# frozen_string_literal: true

# Generowane przez tools/c10_registry.py.
module RbTorchAI
  module C10
    # Symbol c10 z przestrzenią nazw. Identyfikator liczbowy jest lokalny dla procesu.
    class Symbol
      ##
      # :singleton-method: from_qual_string
      #
      # Odpowiednik c10::Symbol::fromQualString.

      ##
      # :singleton-method: from_domain_and_unqual_string
      #
      # Odpowiednik c10::Symbol::fromDomainAndUnqualString.

      ##
      # :singleton-method: aten
      #
      # Odpowiednik c10::Symbol::aten.

      ##
      # :singleton-method: prim
      #
      # Odpowiednik c10::Symbol::prim.

      ##
      # :singleton-method: attr
      #
      # Odpowiednik c10::Symbol::attr.

      ##
      # :singleton-method: scope
      #
      # Odpowiednik c10::Symbol::scope.

      ##
      # :singleton-method: user
      #
      # Odpowiednik c10::Symbol::user.

      ##
      # :singleton-method: onnx
      #
      # Odpowiednik c10::Symbol::onnx.

      ##
      # :singleton-method: cuda
      #
      # Odpowiednik c10::Symbol::cuda.

      ##
      # :singleton-method: caffe2
      #
      # Odpowiednik c10::Symbol::caffe2.

      ##
      # :singleton-method: dimname
      #
      # Odpowiednik c10::Symbol::dimname.

      ##
      # :method: ns
      #
      # Odpowiednik c10::Symbol::ns.

      ##
      # :method: to_i
      #
      # Odpowiednik c10::Symbol::operator unsigned int.

      ##
      # :method: domain_string
      #
      # Odpowiednik c10::Symbol::domainString.

      ##
      # :method: to_qual_string
      #
      # Odpowiednik c10::Symbol::toQualString.

      ##
      # :method: to_unqual_string
      #
      # Odpowiednik c10::Symbol::toUnqualString.

      ##
      # :method: to_display_string
      #
      # Odpowiednik c10::Symbol::toDisplayString.

      ##
      # :method: is_aten
      #
      # Odpowiednik c10::Symbol::is_aten.

      ##
      # :method: is_attr
      #
      # Odpowiednik c10::Symbol::is_attr.

      ##
      # :method: is_cuda
      #
      # Odpowiednik c10::Symbol::is_cuda.

      ##
      # :method: is_prim
      #
      # Odpowiednik c10::Symbol::is_prim.

      ##
      # :method: is_prims
      #
      # Odpowiednik c10::Symbol::is_prims.

      ##
      # :method: is_nvprims
      #
      # Odpowiednik c10::Symbol::is_nvprims.

      ##
      # :method: is_onnx
      #
      # Odpowiednik c10::Symbol::is_onnx.

      ##
      # :method: is_user
      #
      # Odpowiednik c10::Symbol::is_user.

      ##
      # :method: is_caffe2
      #
      # Odpowiednik c10::Symbol::is_caffe2.

      ##
      # :method: is_dimname
      #
      # Odpowiednik c10::Symbol::is_dimname.
    end

    # Zbiory aliasów przed operacją i po niej. Kolejność elementów jest nieokreślona.
    class AliasInfo
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::AliasInfo::AliasInfo.

      ##
      # :singleton-method: wildcard_set
      #
      # Odpowiednik c10::AliasInfo::wildcardSet.

      ##
      # :method: is_write
      #
      # Odpowiednik c10::AliasInfo::isWrite.

      ##
      # :method: is_wildcard_before
      #
      # Odpowiednik c10::AliasInfo::isWildcardBefore.

      ##
      # :method: is_wildcard_after
      #
      # Odpowiednik c10::AliasInfo::isWildcardAfter.

      ##
      # :method: before_sets
      #
      # Odpowiednik c10::AliasInfo::beforeSets.

      ##
      # :method: after_sets
      #
      # Odpowiednik c10::AliasInfo::afterSets.

      ##
      # :method: contained_types
      #
      # Odpowiednik c10::AliasInfo::containedTypes.

      ##
      # :method: before_set
      #
      # Odpowiednik c10::AliasInfo::beforeSet.

      ##
      # :method: set_is_write
      #
      # Odpowiednik c10::AliasInfo::setIsWrite.

      ##
      # :method: add_before_set
      #
      # Odpowiednik c10::AliasInfo::addBeforeSet.

      ##
      # :method: add_after_set
      #
      # Odpowiednik c10::AliasInfo::addAfterSet.

      ##
      # :method: add_contained_type
      #
      # Odpowiednik c10::AliasInfo::addContainedType.
    end

    # Para nazwy operatora i nazwy przeciążenia. Pusty napis oznacza domyślne przeciążenie.
    class OperatorName
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::OperatorName::OperatorName.

      ##
      # :method: get_namespace
      #
      # Odpowiednik c10::OperatorName::getNamespace.

      ##
      # :method: set_namespace_if_not_set
      #
      # Odpowiednik c10::OperatorName::setNamespaceIfNotSet.
    end

    # Kopia argumentu. Brak wartości domyślnej daje nil, jawne None daje IValue.
    class Argument
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::Argument::Argument.

      ##
      # :method: name
      #
      # Odpowiednik c10::Argument::name.

      ##
      # :method: n
      #
      # Odpowiednik c10::Argument::N.

      ##
      # :method: type
      #
      # Odpowiednik c10::Argument::type.

      ##
      # :method: real_type
      #
      # Odpowiednik c10::Argument::real_type.

      ##
      # :method: kwarg_only
      #
      # Odpowiednik c10::Argument::kwarg_only.

      ##
      # :method: is_out
      #
      # Odpowiednik c10::Argument::is_out.

      ##
      # :method: is_inferred_type
      #
      # Odpowiednik c10::Argument::is_inferred_type.

      ##
      # :method: alias_info
      #
      # Odpowiednik c10::Argument::alias_info.

      ##
      # :method: default_value
      #
      # Odpowiednik c10::Argument::default_value.

      ##
      # :method: clone_with_type
      #
      # Odpowiednik c10::Argument::cloneWithType.

      ##
      # :method: format_type_mismatch_msg
      #
      # Odpowiednik c10::Argument::formatTypeMismatchMsg.

      ##
      # :method: is_backward_compatible_with
      #
      # Odpowiednik c10::Argument::isBackwardCompatibleWith.

      ##
      # :method: is_forward_compatible_with
      #
      # Odpowiednik c10::Argument::isForwardCompatibleWith.
    end

    # Kopia schematu. Zmiana przestrzeni nazw nie modyfikuje zarejestrowanego operatora.
    class FunctionSchema
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::FunctionSchema::FunctionSchema.

      ##
      # :method: get_namespace
      #
      # Odpowiednik c10::FunctionSchema::getNamespace.

      ##
      # :method: set_namespace_if_not_set
      #
      # Odpowiednik c10::FunctionSchema::setNamespaceIfNotSet.

      ##
      # :method: name
      #
      # Odpowiednik c10::FunctionSchema::name.

      ##
      # :method: overload_name
      #
      # Odpowiednik c10::FunctionSchema::overload_name.

      ##
      # :method: operator_name
      #
      # Odpowiednik c10::FunctionSchema::operator_name.

      ##
      # :method: is_vararg
      #
      # Odpowiednik c10::FunctionSchema::is_vararg.

      ##
      # :method: is_varret
      #
      # Odpowiednik c10::FunctionSchema::is_varret.

      ##
      # :method: has_any_alias_info
      #
      # Odpowiednik c10::FunctionSchema::hasAnyAliasInfo.

      ##
      # :method: is_default_alias_analysis_kind
      #
      # Odpowiednik c10::FunctionSchema::isDefaultAliasAnalysisKind.

      ##
      # :method: arguments
      #
      # Odpowiednik c10::FunctionSchema::arguments.

      ##
      # :method: returns
      #
      # Odpowiednik c10::FunctionSchema::returns.

      ##
      # :method: is_mutable
      #
      # Odpowiednik c10::FunctionSchema::is_mutable.

      ##
      # :method: argument_index_with_name
      #
      # Odpowiednik c10::FunctionSchema::argumentIndexWithName.

      ##
      # :method: clone_with_name
      #
      # Odpowiednik c10::FunctionSchema::cloneWithName.

      ##
      # :method: clone_with_arguments
      #
      # Odpowiednik c10::FunctionSchema::cloneWithArguments.

      ##
      # :method: clone_with_returns
      #
      # Odpowiednik c10::FunctionSchema::cloneWithReturns.

      ##
      # :method: clone_with_real_types
      #
      # Odpowiednik c10::FunctionSchema::cloneWithRealTypes.

      ##
      # :method: is_backward_compatible_with
      #
      # Odpowiednik c10::FunctionSchema::isBackwardCompatibleWith.

      ##
      # :method: is_forward_compatible_with
      #
      # Odpowiednik c10::FunctionSchema::isForwardCompatibleWith.

      ##
      # :method: is_subtype_of
      #
      # Odpowiednik c10::FunctionSchema::isSubtypeOf.
    end

    # Przy każdym odczycie ponownie wyszukuje operator według nazwy i przeciążenia.
    class OperatorHandle
      ##
      # :method: operator_name
      #
      # Odpowiednik c10::OperatorHandle::operator_name.

      ##
      # :method: has_schema
      #
      # Odpowiednik c10::OperatorHandle::hasSchema.

      ##
      # :method: dump_state
      #
      # Odpowiednik c10::OperatorHandle::dumpState.

      ##
      # :method: dump_computed_table
      #
      # Odpowiednik c10::OperatorHandle::dumpComputedTable.

      ##
      # :method: debug
      #
      # Odpowiednik c10::OperatorHandle::debug.

      ##
      # :method: schema
      #
      # Odpowiednik c10::OperatorHandle::schema.

      ##
      # :method: has_kernel_for_any_dispatch_key
      #
      # Odpowiednik c10::OperatorHandle::hasKernelForAnyDispatchKey.

      ##
      # :method: has_kernel_for_dispatch_key
      #
      # Odpowiednik c10::OperatorHandle::hasKernelForDispatchKey.

      ##
      # :method: has_computed_kernel_for_dispatch_key
      #
      # Odpowiednik c10::OperatorHandle::hasComputedKernelForDispatchKey.

      ##
      # :method: is_kernel_fallthrough_kernel
      #
      # Odpowiednik c10::OperatorHandle::isKernelFallthroughKernel.
    end

    # Rejestr LibTorch dostępny przez singleton. Brak schematu daje nil w find_schema.
    class Dispatcher
      ##
      # :singleton-method: singleton
      #
      # Odpowiednik c10::Dispatcher::singleton.

      ##
      # :method: get_all_op_names
      #
      # Odpowiednik c10::Dispatcher::getAllOpNames.

      ##
      # :method: find_op
      #
      # Odpowiednik c10::Dispatcher::findOp.

      ##
      # :method: find_schema
      #
      # Odpowiednik c10::Dispatcher::findSchema.

      ##
      # :method: find_schema_or_throw
      #
      # Odpowiednik c10::Dispatcher::findSchemaOrThrow.

      ##
      # :method: get_registrations_for_dispatch_key
      #
      # Odpowiednik c10::Dispatcher::getRegistrationsForDispatchKey.

      ##
      # :method: has_backend_fallback_for_dispatch_key
      #
      # Odpowiednik c10::Dispatcher::hasBackendFallbackForDispatchKey.

      ##
      # :method: get_all_op_names_for_dispatch_key
      #
      # Odpowiednik c10::Dispatcher::getAllOpNamesForDispatchKey.
    end
  end
end
