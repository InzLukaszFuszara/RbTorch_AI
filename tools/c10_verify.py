"""Compare c10 functions over whole enum domains with the pinned LibTorch (stage 1.3).

Each spec names a declaration (cpp name and inventory type), the domain of its arguments,
the C++ expression and the Ruby expression. The script writes:

  - a C++ reference program, which prints "id<TAB>input<TAB>result" for every input,
  - test/c10_verify_cases.rb with the Ruby side of every spec.

Run the program once and keep its output in audit/c10-verify-reference.tsv; test/c10_verify_test.rb
calls Ruby with every input and compares. tools/verification_evidence.py marks the IDs as reference.

    python3 -B tools/c10_verify.py /tmp/c10_verify.cpp
    c++ -std=c++20 -I"$LIBTORCH/include" /tmp/c10_verify.cpp -L"$LIBTORCH/lib" -Wl,-rpath,"$LIBTORCH/lib" \\
      -ltorch_cpu -lc10 -o /tmp/c10_verify && /tmp/c10_verify > audit/c10-verify-reference.tsv
"""
import csv
import sys
from pathlib import Path

import libtorch

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "audit"

# Domains: C++ loop over all values and the printed name of the value.
DOMAINS = {
    "dtype": ("for (int i = 0; i < int(ScalarType::NumOptions); ++i) { auto {v} = ScalarType(i);", "dtype_name({v})"),
    # Only keys whose name parses back to the same key: enumerators such as EndOfFunctionalityKeys
    # print as another key's name, so neither C++ strings nor Ruby symbols can name them.
    "key": ("for (int i = 0; i <= int(DispatchKey::EndOfAliasKeys); ++i) { auto {v} = DispatchKey(i); "
            "if (!named({v})) continue;", "std::string(toString({v}))"),
    "backend": ("for (int i = 0; i < int(Backend::NumOptions); ++i) { auto {v} = Backend(i);",
                "std::string(toString({v}))"),
    "component": ("for (int i = 0; i <= int(BackendComponent::EndOfBackendKeys); ++i) { auto {v} = BackendComponent(i);",
                  "std::string(toString({v}))"),
    "device": ("for (int i = 0; i < int(COMPILE_TIME_MAX_DEVICE_TYPES); ++i) { auto {v} = DeviceType(i);",
               "DeviceTypeName({v}, true)"),
    "flag": ("for (bool {v} : {false, true}) {", "std::string({v} ? \"true\" : \"false\")"),
    "small": ("for (int64_t {v} : {-3, -1, 0, 1, 2, 5}) {", "std::to_string({v})"),
    "dims": ("for (int64_t {v} : {-4, -3, -1, 0, 2, 3}) {", "std::to_string({v})"),
}

# (cpp, inventory type, domains, C++ expression, Ruby expression); x and y are the arguments.
SPECS = [
    ("c10::isIntegralType", "bool (ScalarType, bool)", ["dtype", "flag"], "isIntegralType(x, y)", "C.is_integral_type(x, y)"),
    ("c10::isIntegralType", "bool (ScalarType)", ["dtype"], "isIntegralType(x)", "C.is_integral_type(x)"),
    ("c10::isFloatingType", "bool (ScalarType)", ["dtype"], "isFloatingType(x)", "C.is_floating_type(x)"),
    ("c10::isComplexType", "bool (ScalarType)", ["dtype"], "isComplexType(x)", "C.is_complex_type(x)"),
    ("c10::isQIntType", "bool (ScalarType)", ["dtype"], "isQIntType(x)", "C.is_q_int_type(x)"),
    ("c10::isBitsType", "bool (ScalarType)", ["dtype"], "isBitsType(x)", "C.is_bits_type(x)"),
    ("c10::isBarebonesUnsignedType", "bool (ScalarType)", ["dtype"], "isBarebonesUnsignedType(x)",
     "C.is_barebones_unsigned_type(x)"),
    ("c10::isFloat8Type", "bool (ScalarType)", ["dtype"], "isFloat8Type(x)", "C.is_float8_type(x)"),
    ("c10::isReducedFloatingType", "bool (ScalarType)", ["dtype"], "isReducedFloatingType(x)",
     "C.is_reduced_floating_type(x)"),
    ("c10::isSignedType", "bool (ScalarType)", ["dtype"], "isSignedType(x)", "C.is_signed_type(x)"),
    ("c10::elementSize", "size_t (ScalarType)", ["dtype"], "elementSize(x)", "C.element_size(x)"),
    ("c10::toComplexType", "ScalarType (ScalarType)", ["dtype"], "toComplexType(x)", "C.to_complex_type(x)"),
    ("c10::toRealValueType", "ScalarType (ScalarType)", ["dtype"], "toRealValueType(x)", "C.to_real_value_type(x)"),
    ("c10::toQIntType", "ScalarType (ScalarType)", ["dtype"], "toQIntType(x)", "C.to_q_int_type(x)"),
    ("c10::toUnderlying", "ScalarType (ScalarType)", ["dtype"], "toUnderlying(x)", "C.to_underlying(x)"),
    ("c10::toString", "const char *(ScalarType)", ["dtype"], "std::string(toString(x))", "C.format_value('dtype', x)"),
    ("c10::promoteTypes", "ScalarType (ScalarType, ScalarType)", ["dtype", "dtype"], "promoteTypes(x, y)",
     "C.promote_types(x, y)"),
    ("c10::canCast", "bool (const ScalarType, const ScalarType)", ["dtype", "dtype"], "canCast(x, y)",
     "C.can_cast(x, y)"),
    ("c10::isUnderlying", "bool (ScalarType, ScalarType)", ["dtype", "dtype"], "isUnderlying(x, y)",
     "C.is_underlying(x, y)"),
    ("c10::backendToDeviceType", "DeviceType (Backend)", ["backend"], "backendToDeviceType(x)",
     "C.backend_to_device_type(x)"),
    ("c10::backendToDispatchKey", "DispatchKey (Backend)", ["backend"], "backendToDispatchKey(x)",
     "C.backend_to_dispatch_key(x)"),
    ("c10::layout_from_backend", "Layout (Backend)", ["backend"], "layout_from_backend(x)", "C.layout_from_backend(x)"),
    ("c10::isSparse", "bool (Backend)", ["backend"], "isSparse(x)", "C.is_sparse(x)"),
    ("c10::isSparseCsr", "bool (Backend)", ["backend"], "isSparseCsr(x)", "C.is_sparse_csr(x)"),
    ("c10::toString", "const char *(Backend)", ["backend"], "std::string(toString(x))",
     "C.format_value('backend', x)"),
    ("c10::dispatchKeyToBackend", "Backend (DispatchKey)", ["key"], "dispatchKeyToBackend(x)",
     "C.dispatch_key_to_backend(x)"),
    ("c10::dispatchKeyToDeviceType", "c10::DeviceType (DispatchKey)", ["key"], "dispatchKeyToDeviceType(x)",
     "C.dispatch_key_to_device_type(x)"),
    ("c10::dispatchKeyToLayout", "Layout (DispatchKey)", ["key"], "dispatchKeyToLayout(x)",
     "C.dispatch_key_to_layout(x)"),
    ("c10::isAliasDispatchKey", "bool (DispatchKey)", ["key"], "isAliasDispatchKey(x)", "C.is_alias_dispatch_key(x)"),
    ("c10::isBackendDispatchKey", "bool (DispatchKey)", ["key"], "isBackendDispatchKey(x)",
     "C.is_backend_dispatch_key(x)"),
    ("c10::isPerBackendFunctionalityKey", "bool (DispatchKey)", ["key"], "isPerBackendFunctionalityKey(x)",
     "C.is_per_backend_functionality_key(x)"),
    ("c10::toFunctionalityKey", "DispatchKey (DispatchKey)", ["key"], "toFunctionalityKey(x)",
     "C.to_functionality_key(x)"),
    ("c10::toBackendComponent", "BackendComponent (DispatchKey)", ["key"], "toBackendComponent(x)",
     "C.to_backend_component(x)"),
    ("c10::getDispatchTableIndexForDispatchKey", "int (DispatchKey)", ["key"],
     "getDispatchTableIndexForDispatchKey(x)", "C.get_dispatch_table_index_for_dispatch_key(x)"),
    ("c10::getRuntimeDispatchKeySet", "DispatchKeySet (DispatchKey)", ["key"], "getRuntimeDispatchKeySet(x)",
     "C.get_runtime_dispatch_key_set(x)"),
    ("c10::getBackendKeySetFromAutograd", "DispatchKeySet (DispatchKey)", ["key"],
     "getBackendKeySetFromAutograd(x)", "C.get_backend_key_set_from_autograd(x)"),
    ("c10::toString", "const char *(DispatchKey)", ["key"], "std::string(toString(x))", "C.format_value('key', x)"),
    ("c10::parseDispatchKey", "c10::DispatchKey (const std::string &)", ["key"], "parseDispatchKey(toString(x))",
     "C.parse_dispatch_key(x.to_s)"),
    ("c10::isIncludedInAlias", "bool (DispatchKey, DispatchKey)", ["key", "key"], "isIncludedInAlias(x, y)",
     "C.is_included_in_alias(x, y)"),
    ("c10::runtimeDispatchKeySetHas", "bool (DispatchKey, DispatchKey)", ["key", "key"],
     "runtimeDispatchKeySetHas(x, y)", "C.runtime_dispatch_key_set_has(x, y)"),
    ("c10::toRuntimePerBackendFunctionalityKey", "DispatchKey (DispatchKey, BackendComponent)", ["key", "component"],
     "toRuntimePerBackendFunctionalityKey(x, y)", "C.to_runtime_per_backend_functionality_key(x, y)"),
    ("c10::getAutogradKeyFromBackend", "DispatchKey (BackendComponent)", ["component"], "getAutogradKeyFromBackend(x)",
     "C.get_autograd_key_from_backend(x)"),
    ("c10::getAutogradRelatedKeySetFromBackend", "DispatchKeySet (BackendComponent)", ["component"],
     "getAutogradRelatedKeySetFromBackend(x)", "C.get_autograd_related_key_set_from_backend(x)"),
    ("c10::getAutocastRelatedKeySetFromBackend", "DispatchKeySet (BackendComponent)", ["component"],
     "getAutocastRelatedKeySetFromBackend(x)", "C.get_autocast_related_key_set_from_backend(x)"),
    ("c10::toString", "const char *(BackendComponent)", ["component"], "std::string(toString(x))",
     "C.format_value('component', x)"),
    ("c10::isValidDeviceType", "bool (DeviceType)", ["device"], "isValidDeviceType(x)", "C.is_valid_device_type(x)"),
    ("c10::DeviceTypeName", "std::string (DeviceType, bool)", ["device", "flag"], "DeviceTypeName(x, y)",
     "C.device_type_name(x, y)"),
    ("c10::maybe_wrap_dim", "int64_t (int64_t, int64_t, bool)", ["dims", "small", "flag"], "maybe_wrap_dim(x, y, z)",
     "C.maybe_wrap_dim(x, y, z)"),
    ("c10::canonical_axis_index_", "int (int, int)", ["dims", "small"], "canonical_axis_index_(int(x), int(y))",
     "C.canonical_axis_index_(x, y)"),
    ("c10::sym_eq", "bool (int64_t, int64_t)", ["small", "small"], "sym_eq(x, y)", "C.sym_eq(x, y)"),
    ("c10::sym_ne", "bool (int64_t, int64_t)", ["small", "small"], "sym_ne(x, y)", "C.sym_ne(x, y)"),
    ("c10::sym_lt", "bool (int64_t, int64_t)", ["small", "small"], "sym_lt(x, y)", "C.sym_lt(x, y)"),
    ("c10::sym_le", "bool (int64_t, int64_t)", ["small", "small"], "sym_le(x, y)", "C.sym_le(x, y)"),
    ("c10::sym_gt", "bool (int64_t, int64_t)", ["small", "small"], "sym_gt(x, y)", "C.sym_gt(x, y)"),
    ("c10::sym_ge", "bool (int64_t, int64_t)", ["small", "small"], "sym_ge(x, y)", "C.sym_ge(x, y)"),
    ("c10::guard_or_false", "bool (bool, const char *, int64_t)", ["flag"], "guard_or_false(x, \"f\", 1)",
     "C.guard_or_false(x, 'f', 1)"),
    ("c10::guard_or_true", "bool (bool, const char *, int64_t)", ["flag"], "guard_or_true(x, \"f\", 1)",
     "C.guard_or_true(x, 'f', 1)"),
    ("c10::guard_size_oblivious", "bool (bool, const char *, int64_t)", ["flag"],
     "guard_size_oblivious(x, \"f\", 1)", "C.guard_size_oblivious(x, 'f', 1)"),
    ("c10::statically_known_true", "bool (bool, const char *, int64_t)", ["flag"],
     "statically_known_true(x, \"f\", 1)", "C.statically_known_true(x, 'f', 1)"),
    ("c10::hash_combine", "size_t (size_t, size_t)", ["small", "small"], "hash_combine(size_t(x), size_t(y))",
     "C.hash_combine(x % (2**64), y % (2**64))"),
    ("c10::twang_mix64", "uint64_t (uint64_t) noexcept", ["small"], "twang_mix64(uint64_t(x))",
     "C.twang_mix64(x % (2**64))"),
]

PRELUDE = r'''#include <c10/core/Backend.h>
#include <c10/core/DispatchKeySet.h>
#include <c10/core/ScalarType.h>
#include <c10/core/WrapDimMinimal.h>
#include <c10/core/SymInt.h>
#include <c10/core/SymBool.h>
#include <c10/util/hash.h>
#include <c10/util/Exception.h>
#include <ATen/ATen.h>
#include <iostream>
#include <map>
#include <sstream>
using namespace c10;

// Ruby names of c10 functions: torch names (getDtypeNames), nil for ScalarType::Undefined.
std::string dtype_name(ScalarType t) { return t == ScalarType::Undefined ? "nil" : std::string(getDtypeNames(t).first); }
std::string show(bool v) { return v ? "true" : "false"; }
std::string show(const std::string& v) { return v; }
std::string show(const char* v) { return v; }
std::string show(ScalarType v) { return dtype_name(v); }
std::string show(DispatchKey v) { return toString(v); }
std::string show(Backend v) { return toString(v); }
std::string show(BackendComponent v) { return toString(v); }
std::string show(DeviceType v) { return DeviceTypeName(v, true); }
std::string show(DispatchKeySet v) { return toString(v); }
std::string show(Layout v) {
    static const std::map<Layout, std::string> names = {
        {kStrided, "strided"}, {kSparse, "sparse"}, {kSparseCsr, "sparse_csr"}, {kSparseCsc, "sparse_csc"},
        {kSparseBsr, "sparse_bsr"}, {kSparseBsc, "sparse_bsc"}, {kMkldnn, "mkldnn"}, {kJagged, "jagged"}};
    return names.at(v);
}
template <class T> std::string show(T v) { return std::to_string(v); }
bool named(DispatchKey k) {
    try { return parseDispatchKey(toString(k)) == k; } catch (const std::exception&) { return false; }
}
template <class F> void check(const char* id, const std::string& input, F f) {
    std::string result;
    try { result = show(f()); } catch (const std::exception&) { result = "error"; }
    std::cout << id << "\t" << input << "\t" << result << "\n";
}
int main() {
    SetStackTraceFetcher([] { return std::string(); });
'''


def ids():
    found = {}
    with (AUDIT / "c10-overloads.tsv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            found.setdefault((row["cpp"], row["type"]), row["id"])
    return found


def program(entries):
    lines = [PRELUDE]
    for identifier, (_, _, domains, cpp, _) in entries:
        names = "xyz"[:len(domains)]
        loops = [DOMAINS[d][0].replace("{v}", v) for v, d in zip(names, domains)]
        label = ' + "," + '.join(DOMAINS[d][1].replace("{v}", v) for v, d in zip(names, domains))
        lines.append("    " + " ".join(loops))
        lines.append(f'        check("{identifier}", {label}, [&] {{ return {cpp}; }});')
        lines.append("    " + "}" * len(loops))
    lines.append("}")
    return "\n".join(lines) + "\n"


def cases(entries):
    lines = ["# frozen_string_literal: true", "", "# Wygenerowano przez tools/c10_verify.py.",
             "# Strona Ruby porównań funkcji c10 z programem C++ (audit/c10-verify-reference.tsv).",
             "module C10VerifyCases", "  C = RbTorchAI::C10", "", "  CASES = {"]
    items = []
    for identifier, (cpp, _, domains, _, ruby) in entries:
        names = ", ".join("xyz"[:len(domains)])
        items.append(f"    # {cpp}\n    '{identifier}' => ->({names}) {{ {ruby} }}")
    lines.append(",\n".join(items))
    lines.extend(["  }.freeze", "", "  # Dziedziny argumentów w kolejności parametrów.", "  DOMAINS = {"])
    lines.append(",\n".join(f"    '{i}' => %w[{' '.join(d)}]" for i, (_, _, d, _, _) in entries))
    lines.extend(["  }.freeze", "end"])
    return "\n".join(lines) + "\n"


def main():
    known = ids()
    gone = libtorch.removed()  # declarations of a newer pinned LibTorch no longer has
    entries = []
    for spec in SPECS:
        key = (spec[0], spec[1])
        if key in gone:
            continue
        if key not in known:
            raise KeyError(f"No inventory ID for {key}")
        entries.append((known[key], spec))
    Path(sys.argv[1]).write_text(program(entries), encoding="utf-8")
    (ROOT / "test" / "c10_verify_cases.rb").write_text(cases(entries), encoding="utf-8")
    print(len(entries), "declarations")


if __name__ == "__main__":
    main()
