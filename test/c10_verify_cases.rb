# frozen_string_literal: true

# Wygenerowano przez tools/c10_verify.py.
# Strona Ruby porównań funkcji c10 z programem C++ (audit/c10-verify-reference.tsv).
module C10VerifyCases
  C = RbTorchAI::C10

  CASES = {
    # c10::isIntegralType
    '0f5e1cb6828e91e06bef' => ->(x, y) { C.is_integral_type(x, y) },
    # c10::isIntegralType
    '14c5b0eaa146db72be0e' => ->(x) { C.is_integral_type(x) },
    # c10::isFloatingType
    '6f9623d42645dca931b5' => ->(x) { C.is_floating_type(x) },
    # c10::isComplexType
    '70b307f18f264ed5d7f4' => ->(x) { C.is_complex_type(x) },
    # c10::isQIntType
    '4e7b0f3d6533a9c8122d' => ->(x) { C.is_q_int_type(x) },
    # c10::isBitsType
    '48b89e62da2f6a63b61a' => ->(x) { C.is_bits_type(x) },
    # c10::isBarebonesUnsignedType
    '84d715268d21fa37c958' => ->(x) { C.is_barebones_unsigned_type(x) },
    # c10::isFloat8Type
    'd4276e0a28b2fe9ef18b' => ->(x) { C.is_float8_type(x) },
    # c10::isReducedFloatingType
    '08453da9f408ec6a14ea' => ->(x) { C.is_reduced_floating_type(x) },
    # c10::isSignedType
    'cdec4658f107390bd34c' => ->(x) { C.is_signed_type(x) },
    # c10::elementSize
    'cd3fdb98e4d2fe3f0238' => ->(x) { C.element_size(x) },
    # c10::toComplexType
    '9b752a9ed52b286d24d4' => ->(x) { C.to_complex_type(x) },
    # c10::toRealValueType
    '61f80abb8a496a9ecdc4' => ->(x) { C.to_real_value_type(x) },
    # c10::toQIntType
    'bd255742694a9b989b92' => ->(x) { C.to_q_int_type(x) },
    # c10::toUnderlying
    '415f449c490bedd88ed3' => ->(x) { C.to_underlying(x) },
    # c10::toString
    'e4c2e508155fdb01cec6' => ->(x) { C.format_value('dtype', x) },
    # c10::promoteTypes
    'ec894fb203db25424137' => ->(x, y) { C.promote_types(x, y) },
    # c10::canCast
    '392df7bb937f17e21940' => ->(x, y) { C.can_cast(x, y) },
    # c10::isUnderlying
    '2d4daa346b10e7684b55' => ->(x, y) { C.is_underlying(x, y) },
    # c10::backendToDeviceType
    '12cce68f9ae3a57a49be' => ->(x) { C.backend_to_device_type(x) },
    # c10::backendToDispatchKey
    'a21bfeaaa149fb19ff30' => ->(x) { C.backend_to_dispatch_key(x) },
    # c10::layout_from_backend
    '70ca3429c30346ef6914' => ->(x) { C.layout_from_backend(x) },
    # c10::isSparse
    '420fef2d1ee2a1ce29cd' => ->(x) { C.is_sparse(x) },
    # c10::isSparseCsr
    '7b8a048a8c7d892c0244' => ->(x) { C.is_sparse_csr(x) },
    # c10::toString
    '6912aba040b4a760aa85' => ->(x) { C.format_value('backend', x) },
    # c10::dispatchKeyToBackend
    'd564c4c53671d4f66ece' => ->(x) { C.dispatch_key_to_backend(x) },
    # c10::dispatchKeyToDeviceType
    'eb6574bb8ee131da7263' => ->(x) { C.dispatch_key_to_device_type(x) },
    # c10::dispatchKeyToLayout
    '861070c75555c6ff7d9e' => ->(x) { C.dispatch_key_to_layout(x) },
    # c10::isAliasDispatchKey
    '3ba7a9739f08c97c821e' => ->(x) { C.is_alias_dispatch_key(x) },
    # c10::isBackendDispatchKey
    'a2c9e693815fa489dc25' => ->(x) { C.is_backend_dispatch_key(x) },
    # c10::isPerBackendFunctionalityKey
    'b80dc2d2f4a88463faaa' => ->(x) { C.is_per_backend_functionality_key(x) },
    # c10::toFunctionalityKey
    '0f1e122ce27fdd2bc578' => ->(x) { C.to_functionality_key(x) },
    # c10::toBackendComponent
    'e6aa0ca0da19e9cf0855' => ->(x) { C.to_backend_component(x) },
    # c10::getDispatchTableIndexForDispatchKey
    '97722acc3caea93450e6' => ->(x) { C.get_dispatch_table_index_for_dispatch_key(x) },
    # c10::getRuntimeDispatchKeySet
    '398e44e3c17a89f83135' => ->(x) { C.get_runtime_dispatch_key_set(x) },
    # c10::getBackendKeySetFromAutograd
    '74adf3ef391e3e5a0624' => ->(x) { C.get_backend_key_set_from_autograd(x) },
    # c10::toString
    '70f2f8804ede1b3919eb' => ->(x) { C.format_value('key', x) },
    # c10::parseDispatchKey
    '5117930aef1f1445ba6a' => ->(x) { C.parse_dispatch_key(x.to_s) },
    # c10::isIncludedInAlias
    '9f5efdefd1d6f8932c76' => ->(x, y) { C.is_included_in_alias(x, y) },
    # c10::runtimeDispatchKeySetHas
    '2833c41c1c5c16a5f9d3' => ->(x, y) { C.runtime_dispatch_key_set_has(x, y) },
    # c10::toRuntimePerBackendFunctionalityKey
    'cdf396bc0473552ca8d3' => ->(x, y) { C.to_runtime_per_backend_functionality_key(x, y) },
    # c10::getAutogradKeyFromBackend
    'f6a6a0d1ab4d8e9c9d76' => ->(x) { C.get_autograd_key_from_backend(x) },
    # c10::getAutogradRelatedKeySetFromBackend
    '1a6ae45a813d9b317c79' => ->(x) { C.get_autograd_related_key_set_from_backend(x) },
    # c10::getAutocastRelatedKeySetFromBackend
    'ad50d6dee956c13dfb0b' => ->(x) { C.get_autocast_related_key_set_from_backend(x) },
    # c10::toString
    '3504f92e84387d2306bd' => ->(x) { C.format_value('component', x) },
    # c10::isValidDeviceType
    'be8be51f30bf678f2a9d' => ->(x) { C.is_valid_device_type(x) },
    # c10::DeviceTypeName
    '3cf4ab65ad1759ed3b7e' => ->(x, y) { C.device_type_name(x, y) },
    # c10::maybe_wrap_dim
    '6366778127c42869b5c5' => ->(x, y, z) { C.maybe_wrap_dim(x, y, z) },
    # c10::canonical_axis_index_
    'def940080ef37c7d1226' => ->(x, y) { C.canonical_axis_index_(x, y) },
    # c10::sym_eq
    '9e4b34b4fbdb56c61bdd' => ->(x, y) { C.sym_eq(x, y) },
    # c10::sym_ne
    '617e0237ca96b3374196' => ->(x, y) { C.sym_ne(x, y) },
    # c10::sym_lt
    '6426c06c790d64c75511' => ->(x, y) { C.sym_lt(x, y) },
    # c10::sym_le
    '876002b0c99fcac9ca01' => ->(x, y) { C.sym_le(x, y) },
    # c10::sym_gt
    'b7c213f5d1b393e0a070' => ->(x, y) { C.sym_gt(x, y) },
    # c10::sym_ge
    '6f19a982aaf5693a3039' => ->(x, y) { C.sym_ge(x, y) },
    # c10::guard_or_false
    'ff2008336bf7994de4d0' => ->(x) { C.guard_or_false(x, 'f', 1) },
    # c10::guard_or_true
    '706462df82122cc15338' => ->(x) { C.guard_or_true(x, 'f', 1) },
    # c10::guard_size_oblivious
    '385038e3df30aa07c820' => ->(x) { C.guard_size_oblivious(x, 'f', 1) },
    # c10::statically_known_true
    '5beb8c0e50e2c922bef1' => ->(x) { C.statically_known_true(x, 'f', 1) },
    # c10::hash_combine
    'da567c16fca244d02148' => ->(x, y) { C.hash_combine(x % (2**64), y % (2**64)) },
    # c10::twang_mix64
    '21cf8b8f5ca67714bccd' => ->(x) { C.twang_mix64(x % (2**64)) }
  }.freeze

  # Dziedziny argumentów w kolejności parametrów.
  DOMAINS = {
    '0f5e1cb6828e91e06bef' => %w[dtype flag],
    '14c5b0eaa146db72be0e' => %w[dtype],
    '6f9623d42645dca931b5' => %w[dtype],
    '70b307f18f264ed5d7f4' => %w[dtype],
    '4e7b0f3d6533a9c8122d' => %w[dtype],
    '48b89e62da2f6a63b61a' => %w[dtype],
    '84d715268d21fa37c958' => %w[dtype],
    'd4276e0a28b2fe9ef18b' => %w[dtype],
    '08453da9f408ec6a14ea' => %w[dtype],
    'cdec4658f107390bd34c' => %w[dtype],
    'cd3fdb98e4d2fe3f0238' => %w[dtype],
    '9b752a9ed52b286d24d4' => %w[dtype],
    '61f80abb8a496a9ecdc4' => %w[dtype],
    'bd255742694a9b989b92' => %w[dtype],
    '415f449c490bedd88ed3' => %w[dtype],
    'e4c2e508155fdb01cec6' => %w[dtype],
    'ec894fb203db25424137' => %w[dtype dtype],
    '392df7bb937f17e21940' => %w[dtype dtype],
    '2d4daa346b10e7684b55' => %w[dtype dtype],
    '12cce68f9ae3a57a49be' => %w[backend],
    'a21bfeaaa149fb19ff30' => %w[backend],
    '70ca3429c30346ef6914' => %w[backend],
    '420fef2d1ee2a1ce29cd' => %w[backend],
    '7b8a048a8c7d892c0244' => %w[backend],
    '6912aba040b4a760aa85' => %w[backend],
    'd564c4c53671d4f66ece' => %w[key],
    'eb6574bb8ee131da7263' => %w[key],
    '861070c75555c6ff7d9e' => %w[key],
    '3ba7a9739f08c97c821e' => %w[key],
    'a2c9e693815fa489dc25' => %w[key],
    'b80dc2d2f4a88463faaa' => %w[key],
    '0f1e122ce27fdd2bc578' => %w[key],
    'e6aa0ca0da19e9cf0855' => %w[key],
    '97722acc3caea93450e6' => %w[key],
    '398e44e3c17a89f83135' => %w[key],
    '74adf3ef391e3e5a0624' => %w[key],
    '70f2f8804ede1b3919eb' => %w[key],
    '5117930aef1f1445ba6a' => %w[key],
    '9f5efdefd1d6f8932c76' => %w[key key],
    '2833c41c1c5c16a5f9d3' => %w[key key],
    'cdf396bc0473552ca8d3' => %w[key component],
    'f6a6a0d1ab4d8e9c9d76' => %w[component],
    '1a6ae45a813d9b317c79' => %w[component],
    'ad50d6dee956c13dfb0b' => %w[component],
    '3504f92e84387d2306bd' => %w[component],
    'be8be51f30bf678f2a9d' => %w[device],
    '3cf4ab65ad1759ed3b7e' => %w[device flag],
    '6366778127c42869b5c5' => %w[dims small flag],
    'def940080ef37c7d1226' => %w[dims small],
    '9e4b34b4fbdb56c61bdd' => %w[small small],
    '617e0237ca96b3374196' => %w[small small],
    '6426c06c790d64c75511' => %w[small small],
    '876002b0c99fcac9ca01' => %w[small small],
    'b7c213f5d1b393e0a070' => %w[small small],
    '6f19a982aaf5693a3039' => %w[small small],
    'ff2008336bf7994de4d0' => %w[flag],
    '706462df82122cc15338' => %w[flag],
    '385038e3df30aa07c820' => %w[flag],
    '5beb8c0e50e2c922bef1' => %w[flag],
    'da567c16fca244d02148' => %w[small small],
    '21cf8b8f5ca67714bccd' => %w[small]
  }.freeze
end
