"""Map the final 368 c10 declarations without counting names as implementations."""
import csv
import hashlib
import re

from c10_coverage import AUDIT, coverage
from c10_more import GUARDS, MODULE, PREFIX, owner_name, snake

# Sorted IDs with status unmapped in 868e5fc, one per line.
BASELINE = "1d88f8cadc3a05c614d60db5479bc6f4e4ed32f028e7c74ca7a9b548e71cf75d"
NATIVE = {"add_overflows", "mul_overflows", "safe_multiplies_u64"}
MODULES = {"CachingAllocator", "WarningUtils", "utils", "util", "llvm", "ivalue",
           "detail_", "_hash_detail", "enforce_detail", "complex_literals"}
OPERATORS = {"operator->": "get", "operator=": "assign", "operator&": "bit_and",
             "operator<<": "to_string", "operator complex": "to_complex",
             "operator type-parameter-0-0": "value", 'operator""_id': "id",
             'operator""_if': "if_float"}


def comparison(func, sig):
    op = func.removeprefix("operator")
    if "OptionalIntArrayRef" in sig:
        cls = "OptionalArrayRef" if sig.startswith("bool (const Optional") else "ArrayRef"
        return PREFIX + cls + "#" + op, "adapter", "array views"
    if "ScalarType" in sig:
        return MODULE + (".equal_types" if op == "==" else ".different_types"), "proposed", "TypeMeta"
    for token, cls in (("DataPtr", "DataPtr"), ("weak_intrusive_ptr", "WeakIntrusivePtr"),
                       ("intrusive_ptr", "IntrusivePtr"), ("SingletonOrSharedTypePtr", "Type::SingletonOrSharedTypePtr"),
                       ("SingletonTypePtr", "SingletonTypePtr")):
        if token in sig:
            return PREFIX + cls + "#" + op, "proposed", "pointer identity"
    raise ValueError(sig)


def match(cpp, sig):
    owner, _, func = cpp.removeprefix("c10::").rpartition("::")
    if not owner and func in ("operator==", "operator!=", "operator<"):
        return comparison(func, sig)
    if func == "isSubtypeOfExt":
        return PREFIX + owner + "#is_subtype_of_ext", "native", "optional diagnostic string"
    if cpp == "c10::utils::operator!=":
        return PREFIX + "Bitset#!=", "native", "bitset values"
    cls = PREFIX + owner_name(owner) if owner else MODULE
    if owner == "ivalue":
        cls = PREFIX + "IValue"
    if owner in ("Scalar", "InferenceMode"):
        cls = "RbTorchAI::" + owner
    if func.startswith("~"):
        if owner in GUARDS or owner == "InferenceMode":
            return cls + "#close", "native", "scope exit or explicit close inside block"
        if owner == "OptionalArrayRef":
            return cls + "#close", "adapter", "release referenced view"
        return cls + "#close", "proposed", "destructor; verify ownership before exposing close"
    constructor = bool(owner) and func.split("<")[0] == owner.split("::")[-1]
    method = "new" if constructor else OPERATORS.get(func, snake(func))
    static = (not owner or constructor or owner in MODULES or owner.startswith("raw::")
              or owner in ("ThreadLocalDebugInfo", "MaybeOwnedTraitsGenericImpl") or owner.endswith("Traits") or func.startswith(("reclaim", "unsafe_reclaim", "unsafe_steal"))
              or func in ("singleton", "makeDataPtr", "makeFromUnboxedRuntimeFunction"))
    path = cls + ("." if static else "#") + method
    if (owner.startswith("CachingAllocator") or (not owner and func in NATIVE)
            or (owner == "utils" and func in {"check_env", "get_env", "has_env", "str_error"})
            or (owner == "util" and func == "crc64")):
        return path, "native", "accounting.hpp"
    if not owner and func in ("value_or_else", "fmap", "createVectorFromList"):
        return path, "adapter", "Ruby block or managed List"
    if not owner and func == "_maybe_wrap_dim":
        return MODULE + ".maybe_wrap_dim", "adapter", "int64 and SymInt via public wrapper"
    if "unsafe" in cpp or owner.startswith("raw::"):
        return path, "proposed", "requires ownership and lifetime review"
    if "*" in sig or "ptr" in owner.lower():
        return path, "proposed", "pointer conversion or lifetime"
    return path, "proposed", "pending implementation"


def generate():
    data = []
    for uid, cpp, sig, _, _, status in coverage(include_remaining=False):
        if status != "unmapped":
            continue
        path, kind, note = match(cpp, sig)
        if not re.fullmatch(r"RbTorchAI(?:::[A-Z]\w*)+[.#](?:[a-z_]\w*|==|!=|<)", path):
            raise ValueError((cpp, path))
        data.append([uid, cpp, sig, path, "proposed" if kind == "proposed" else "candidate", kind, note])
    ids = "".join(sorted(row[0] + "\n" for row in data))
    if len(data) != 368 or hashlib.sha256(ids.encode()).hexdigest() != BASELINE:
        raise ValueError("Unexpected change to the final c10 inventory")
    with (AUDIT / "c10-remaining.tsv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(["id", "cpp", "type", "ruby", "status", "binding", "scope"])
        writer.writerows(data)


if __name__ == "__main__":
    generate()
