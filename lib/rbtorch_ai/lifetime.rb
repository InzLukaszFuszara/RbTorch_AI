# frozen_string_literal: true

# Generowane przez tools/c10_lifetime.py.
module RbTorchAI
  module C10
    # Interfejs c10::SymInt.
    class SymInt
      ##
      # :method: wrap_node
      #
      # Odpowiednik c10::SymInt::wrap_node.

      ##
      # :singleton-method: check_range
      #
      # Odpowiednik c10::SymInt::check_range.

      ##
      # :singleton-method: min_representable_int
      #
      # Odpowiednik c10::SymInt::min_representable_int.

      ##
      # :method: as_int_unchecked
      #
      # Odpowiednik c10::SymInt::as_int_unchecked.

      ##
      # :method: clone
      #
      # Odpowiednik c10::SymInt::clone.

      ##
      # :method: to_sym_float
      #
      # Odpowiednik c10::SymInt::operator SymFloat.

      ##
      # :method: guard_int
      #
      # Odpowiednik c10::SymInt::guard_int.

      ##
      # :method: expect_size
      #
      # Odpowiednik c10::SymInt::expect_size.
    end

    # Interfejs c10::SymFloat.
    class SymFloat
      ##
      # :method: wrap_node
      #
      # Odpowiednik c10::SymFloat::wrap_node.

      ##
      # :method: guard_float
      #
      # Odpowiednik c10::SymFloat::guard_float.

      ##
      # :method: to_sym_node_impl
      #
      # Odpowiednik c10::SymFloat::toSymNodeImpl.

      ##
      # :method: as_float_unchecked
      #
      # Odpowiednik c10::SymFloat::as_float_unchecked.
    end

    # Interfejs c10::SymBool.
    class SymBool
      ##
      # :method: wrap_node
      #
      # Odpowiednik c10::SymBool::wrap_node.

      ##
      # :method: as_bool_unchecked
      #
      # Odpowiednik c10::SymBool::as_bool_unchecked.

      ##
      # :method: guard_bool
      #
      # Odpowiednik c10::SymBool::guard_bool.

      ##
      # :method: guard_size_oblivious
      #
      # Odpowiednik c10::SymBool::guard_size_oblivious.

      ##
      # :method: guard_or_false
      #
      # Odpowiednik c10::SymBool::guard_or_false.

      ##
      # :method: guard_or_true
      #
      # Odpowiednik c10::SymBool::guard_or_true.

      ##
      # :method: statically_known_true
      #
      # Odpowiednik c10::SymBool::statically_known_true.

      ##
      # :method: expect_true
      #
      # Odpowiednik c10::SymBool::expect_true.
    end

    # Operacje zależą od typu węzła. LibTorch zgłasza wyjątek dla niedostępnych operacji.
    class SymNodeImpl
      ##
      # :method: guard_bool
      #
      # Odpowiednik c10::SymNodeImpl::guard_bool.

      ##
      # :method: guard_size_oblivious
      #
      # Odpowiednik c10::SymNodeImpl::guard_size_oblivious.

      ##
      # :method: guard_or_false
      #
      # Odpowiednik c10::SymNodeImpl::guard_or_false.

      ##
      # :method: guard_or_true
      #
      # Odpowiednik c10::SymNodeImpl::guard_or_true.

      ##
      # :method: statically_known_true
      #
      # Odpowiednik c10::SymNodeImpl::statically_known_true.

      ##
      # :method: expect_true
      #
      # Odpowiednik c10::SymNodeImpl::expect_true.

      ##
      # :method: guard_int
      #
      # Odpowiednik c10::SymNodeImpl::guard_int.

      ##
      # :method: expect_size
      #
      # Odpowiednik c10::SymNodeImpl::expect_size.

      ##
      # :method: guard_float
      #
      # Odpowiednik c10::SymNodeImpl::guard_float.

      ##
      # :method: int_
      #
      # Odpowiednik c10::SymNodeImpl::int_.

      ##
      # :method: bool_
      #
      # Odpowiednik c10::SymNodeImpl::bool_.

      ##
      # :method: maybe_as_int
      #
      # Odpowiednik c10::SymNodeImpl::maybe_as_int.

      ##
      # :method: _graph_repr
      #
      # Odpowiednik c10::SymNodeImpl::_graph_repr.

      ##
      # :method: ceil
      #
      # Odpowiednik c10::SymNodeImpl::ceil.

      ##
      # :method: floor
      #
      # Odpowiednik c10::SymNodeImpl::floor.

      ##
      # :method: neg
      #
      # Odpowiednik c10::SymNodeImpl::neg.

      ##
      # :method: sym_not
      #
      # Odpowiednik c10::SymNodeImpl::sym_not.

      ##
      # :method: clone
      #
      # Odpowiednik c10::SymNodeImpl::clone.

      ##
      # :method: sym_float
      #
      # Odpowiednik c10::SymNodeImpl::sym_float.

      ##
      # :method: wrap_int
      #
      # Odpowiednik c10::SymNodeImpl::wrap_int.

      ##
      # :method: wrap_bool
      #
      # Odpowiednik c10::SymNodeImpl::wrap_bool.

      ##
      # :method: wrap_float
      #
      # Odpowiednik c10::SymNodeImpl::wrap_float.

      ##
      # :method: add
      #
      # Odpowiednik c10::SymNodeImpl::add.

      ##
      # :method: sub
      #
      # Odpowiednik c10::SymNodeImpl::sub.

      ##
      # :method: mul
      #
      # Odpowiednik c10::SymNodeImpl::mul.

      ##
      # :method: truediv
      #
      # Odpowiednik c10::SymNodeImpl::truediv.

      ##
      # :method: float_truediv
      #
      # Odpowiednik c10::SymNodeImpl::float_truediv.

      ##
      # :method: int_truediv
      #
      # Odpowiednik c10::SymNodeImpl::int_truediv.

      ##
      # :method: pow
      #
      # Odpowiednik c10::SymNodeImpl::pow.

      ##
      # :method: float_pow
      #
      # Odpowiednik c10::SymNodeImpl::float_pow.

      ##
      # :method: pow_by_natural
      #
      # Odpowiednik c10::SymNodeImpl::pow_by_natural.

      ##
      # :method: floordiv
      #
      # Odpowiednik c10::SymNodeImpl::floordiv.

      ##
      # :method: int_floordiv
      #
      # Odpowiednik c10::SymNodeImpl::int_floordiv.

      ##
      # :method: mod
      #
      # Odpowiednik c10::SymNodeImpl::mod.

      ##
      # :method: eq
      #
      # Odpowiednik c10::SymNodeImpl::eq.

      ##
      # :method: ne
      #
      # Odpowiednik c10::SymNodeImpl::ne.

      ##
      # :method: gt
      #
      # Odpowiednik c10::SymNodeImpl::gt.

      ##
      # :method: lt
      #
      # Odpowiednik c10::SymNodeImpl::lt.

      ##
      # :method: le
      #
      # Odpowiednik c10::SymNodeImpl::le.

      ##
      # :method: ge
      #
      # Odpowiednik c10::SymNodeImpl::ge.

      ##
      # :method: sym_min
      #
      # Odpowiednik c10::SymNodeImpl::sym_min.

      ##
      # :method: sym_max
      #
      # Odpowiednik c10::SymNodeImpl::sym_max.

      ##
      # :method: sym_or
      #
      # Odpowiednik c10::SymNodeImpl::sym_or.

      ##
      # :method: sym_and
      #
      # Odpowiednik c10::SymNodeImpl::sym_and.

      ##
      # :method: sym_ite
      #
      # Odpowiednik c10::SymNodeImpl::sym_ite.

      ##
      # :method: is_contiguous
      #
      # Odpowiednik c10::SymNodeImpl::is_contiguous.

      ##
      # :method: is_channels_last_contiguous_2d
      #
      # Odpowiednik c10::SymNodeImpl::is_channels_last_contiguous_2d.

      ##
      # :method: is_channels_last_contiguous_3d
      #
      # Odpowiednik c10::SymNodeImpl::is_channels_last_contiguous_3d.

      ##
      # :method: is_channels_last_strides_2d
      #
      # Odpowiednik c10::SymNodeImpl::is_channels_last_strides_2d.

      ##
      # :method: is_channels_last_strides_3d
      #
      # Odpowiednik c10::SymNodeImpl::is_channels_last_strides_3d.

      ##
      # :method: is_non_overlapping_and_dense
      #
      # Odpowiednik c10::SymNodeImpl::is_non_overlapping_and_dense.
    end

    # Interfejs c10::Storage.
    class Storage
      ##
      # :singleton-method: create_legacy
      #
      # Odpowiednik c10::Storage::create_legacy.

      ##
      # :method: get_weak_storage_impl
      #
      # Odpowiednik c10::Storage::getWeakStorageImpl.

      ##
      # :method: to_bool
      #
      # Odpowiednik c10::Storage::operator bool.
    end

    # Słaba referencja do StorageImpl. Po wygaśnięciu lock zwraca nil.
    class WeakStorage
      ##
      # :method: lock
      #
      # Odpowiednik c10::weak_intrusive_ptr::lock.

      ##
      # :method: expired
      #
      # Odpowiednik c10::weak_intrusive_ptr::expired.

      ##
      # :method: use_count
      #
      # Odpowiednik c10::weak_intrusive_ptr::use_count.

      ##
      # :method: weak_use_count
      #
      # Odpowiednik c10::weak_intrusive_ptr::weak_use_count.

      ##
      # :method: reset
      #
      # Odpowiednik c10::weak_intrusive_ptr::reset.

      ##
      # :method: swap
      #
      # Odpowiednik c10::weak_intrusive_ptr::swap.
    end

    # deepcopy przyjmuje opcjonalne urządzenie. equals zwraca IValue.
    class IValue
      ##
      # :method: deepcopy
      #
      # Odpowiednik c10::IValue::deepcopy.

      ##
      # :method: swap
      #
      # Odpowiednik c10::IValue::swap.

      ##
      # :singleton-method: hash
      #
      # Odpowiednik c10::IValue::hash.

      ##
      # :method: equals
      #
      # Odpowiednik c10::IValue::equals.

      ##
      # :method: is
      #
      # Odpowiednik c10::IValue::is.

      ##
      # :method: overlaps
      #
      # Odpowiednik c10::IValue::overlaps.

      ##
      # :method: use_count
      #
      # Odpowiednik c10::IValue::use_count.

      ##
      # :method: is_intrusive_ptr
      #
      # Odpowiednik c10::IValue::isIntrusivePtr.

      ##
      # :method: is_intrusive_ptr_legacy_behavior
      #
      # Odpowiednik c10::IValue::isIntrusivePtrLegacyBehavior.

      ##
      # :method: hash
      #
      # Odpowiednik c10::IValue::hash.

      ##
      # :method: to_i_value
      #
      # Odpowiednik c10::IValue::toIValue.

      ##
      # :method: to_future
      #
      # Odpowiednik c10::IValue::toFuture.
    end

    # Wynik typu wskazanego przez deskryptor. Metody wait zwalniają GVL podczas oczekiwania.
    class Future
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::Future::new.

      ##
      # :method: create_instance
      #
      # Odpowiednik c10::Future::createInstance.

      ##
      # :method: mark_completed
      #
      # Odpowiednik c10::Future::markCompleted.

      ##
      # :method: value
      #
      # Odpowiednik c10::Future::value.

      ##
      # :method: const_value
      #
      # Odpowiednik c10::Future::constValue.

      ##
      # :method: completed
      #
      # Odpowiednik c10::Future::completed.

      ##
      # :method: element_type
      #
      # Odpowiednik c10::Future::elementType.

      ##
      # :method: devices
      #
      # Odpowiednik c10::Future::devices.

      ##
      # :method: has_error
      #
      # Odpowiednik c10::Future::hasError.

      ##
      # :method: has_value
      #
      # Odpowiednik c10::Future::hasValue.

      ##
      # :method: try_retrieve_error_message
      #
      # Odpowiednik c10::Future::tryRetrieveErrorMessage.

      ##
      # :method: set_error
      #
      # Odpowiednik c10::Future::setError.

      ##
      # :method: set_error_if_needed
      #
      # Odpowiednik c10::Future::setErrorIfNeeded.

      ##
      # :method: wait
      #
      # Odpowiednik c10::Future::wait.

      ##
      # :method: wait_and_throw
      #
      # Odpowiednik c10::Future::waitAndThrow.
    end
  end
end
