"""Second independent batch of c10 signature IDs, including proposed Ruby names."""
import csv
import re
from collections import defaultdict

from c10_coverage import AUDIT, coverage, rows
from c10_matches import ALIASES, FACTORIES, OPS, PREFIX, ROOT
from c10_numbers import NAMES

FILE = "c10-more.tsv"
MODULE = PREFIX.removesuffix("::")
SOURCE = (ROOT / "ext/rbtorch_ai/functions.cpp").read_text()
BOUND = {name for group in re.findall(r"^    BIND\((.*?)\);", SOURCE, re.M | re.S)
         for name in re.findall(r'"(\w+)"', group)}
RUBY = {"make_array_ref", "to_vector", "create_vector_from_list"}
GUARDS = set("StreamGuard OptionalStreamGuard MultiStreamGuard AutoGradMode AutoFwGradMode ParallelGuard".split())
ADAPTERS = set("IListRef IListRefIterator OptionalRef OptionalArray".split())
ITERATORS = {"begin", "end", "cbegin", "cend", "rbegin", "rend", "crbegin", "crend"}
STATIC = FACTORIES | {"is_enabled", "set_enabled", "apply", "call_once", "getInstance", "get_state"}
EXTRA = {"operator++": "increment", "operator--": "decrement", "operator bool": "to_bool",
         "operator*": "deref", "operator->": "get", "operator[]": "[]"}
HELP = {
    "Event": "Zdarzenie urządzenia. new przyjmuje urządzenie oraz opcjonalną flagę :pytorch_default lub :backend_default.",
    "VariableVersion": "Licznik wersji uint32. Konstruktor bez argumentów tworzy wyłączony licznik.",
    "GradMode": "Stan wątku. Do zmian ograniczonych blokiem użyj AutoGradMode.",
}
NOTES = {
    "try_to_number": "Przekaż napis i :int64 lub :float64. Niepoprawny zapis daje nil.",
    "get_dtype_names": "Zwraca parę nazw typu używaną przez LibTorch.",
    "compute_dispatch_key": "Przyjmuje typ, układ i urządzenie. nil oznacza brak opcji.",
    "maybe_wrap_dim": "Przyjmuje wymiar, rangę i opcjonalną flagę wrap_scalar.",
    "sum_integers": "Sumuje wartości int64 z kontrolą przepełnienia.",
    "multiply_integers": "Mnoży wartości int64 z kontrolą przepełnienia.",
    "is_integral_type": "Typ podaje się nazwą LibTorch, np. :float32; nil oznacza ScalarType::Undefined.",
    "element_size": "Typ podaje się nazwą LibTorch, np. :float32; nil oznacza ScalarType::Undefined.",
    "is_included_in_alias": "Przyjmuje także klucze aliasów i Undefined, jak LibTorch.",
    "runtime_dispatch_key_set_has": "Przyjmuje także klucze aliasów i Undefined, jak LibTorch.",
    "device_type_name": "Przyjmuje nazwę DeviceType małymi literami, np. :metal, albo opis urządzenia.",
    "is_valid_device_type": "Przyjmuje nazwę DeviceType małymi literami, np. :metal, albo opis urządzenia.",
}


def snake(s):
    s = s.replace("UInt", "Uint")
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", s)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s).lower()


def owner_name(owner):
    if owner.startswith("SmallVector"):
        return "SmallVector"
    if owner in ALIASES:
        return ALIASES[owner]
    if owner in NAMES:
        return NAMES[owner]
    return "::".join(part if part[0].isupper() else "".join(x.capitalize() for x in part.split("_"))
                     for part in owner.split("::"))


def free(func, sig):
    if func.startswith("operator"):
        op = func[8:]
        if op in ("==", "!=") and "ArrayRef<T>" in sig:
            return PREFIX + "ArrayRef#" + op, "adapter", "ArrayRef on left"
        if op == "<<":
            return MODULE + ".to_string", "proposed", "stream output"
        if op == ">>":
            return PREFIX + "Complex.parse", "proposed", "stream input"
        if op in ("+=", "-=", "*=", "/="):
            return MODULE + "." + OPS[func], "proposed", "mutable float operand"
        return None
    name = snake(func)
    status, note = "proposed", "free function"
    if name in BOUND:
        status, note = "native", "functions.cpp"
        if name == "multiply_integers" and "SymInt" in sig:
            status, note = "proposed", "symbolic elements"
        if name == "dtype" and "()" in sig:
            status, note = "proposed", "template parameter"
        if name in ("dtype", "dtype_or_default") and "TypeMeta" in sig:
            status, note = "proposed", "TypeMeta"
        if name == "to_backend_component" and "DeviceType" in sig:
            status, note = "proposed", "DeviceType"
        if name in ("sum_integers", "multiply_integers") and "Iter" in sig:
            note = "Ruby array as the input range"
        if name in ("is_negative", "signum"):
            note = "signed int64"
            if "true_type" in sig:
                status = "proposed"
    elif name in RUBY and "*" not in sig:
        status, note = "adapter", "references.rb"
    elif name == "swap" and "basic_string_view" in sig:
        return PREFIX + "StringView#swap", "adapter", "byte view"
    elif name == "capacity_in_bytes" and "SmallVector" in sig:
        return PREFIX + "SmallVector#capacity_in_bytes", "adapter", "int64 vector"
    return MODULE + "." + name, status, note


def member(owner, func, sig):
    cls = owner_name(owner)
    constructor = func.split("<")[0] == owner.rsplit("::", 1)[-1]
    if constructor:
        method = "new"
    elif func.startswith("operator OptionalArrayRef"):
        method = "to_optional_array_ref"
    elif func.startswith("operator optional<"):
        method = "to_optional"
    elif func.startswith("operator"):
        method = EXTRA.get(func, OPS.get(func, func[8:]))
    else:
        method = snake(func)
    static = constructor or owner in {"util", "impl", "detail", "guts"} or func in STATIC or owner.endswith("Traits")
    if owner in ("RegisterOperators::Options", "IListRefIterator"):
        static = constructor
    path = PREFIX + cls + ("." if static else "#") + method
    status, note = "proposed", "member"
    if owner in ("util", "util::crc64_t") and func in ("crc64", "crc64_t", "checksum"):
        status, note = "native", "accounting.hpp"
    elif owner in GUARDS or owner in ("GradMode", "VariableVersion"):
        status, note = "native", "block scope" if owner in GUARDS else "functions.cpp"
    elif owner == "Event" and "&&" not in sig:
        status, note = "native", "device dependent"
    elif owner in ("InferenceMode", "NoGradGuard"):
        path = path.replace(PREFIX, "RbTorchAI::")
        status, note = "adapter", "block scope"
    elif owner == "Scalar":
        path = path.replace(PREFIX, "RbTorchAI::")
        if constructor and not re.search(r"&&|Sym|uint64_t|ComplexHalf", sig):
            status, note = "adapter", "Ruby numeric converted to Scalar"
    elif owner in ADAPTERS:
        status, note = "adapter", "references.rb"
    elif method in ITERATORS and cls in ("StringView", "SmallVector", "TupleElements", "ArrayRef"):
        status, note = "adapter", "index, not a pointer"
    elif cls == "StringView" and method == "copy":
        status, note = "adapter", "preallocated Ruby String"
    elif cls == "ArrayRef" and (method == "data" or (constructor and "*" not in sig and sig != "void (const T &)")):
        status, note = "adapter", "copied Ruby Array"
    elif cls == "OptionalArrayRef" and constructor and not any(token in sig for token in ("in_place", "const T &")):
        status, note = "adapter", "optional Ruby Array"
    elif cls == "TupleElements" and (method in ("vec", "assign", "as_array_ref") or "TupleElements &&" in sig):
        status, note = "adapter", "owned IValue sequence"
    elif cls == "ConstantString" and (constructor or method == "create"):
        path = PREFIX + "ConstantString.create"
        status, note = "adapter", "owned string"
    elif cls == "Tuple" and method in ("elements", "type"):
        path = PREFIX + "IValue#" + method
        status, note = "adapter", "tuple wrapped in IValue"
    elif cls == "Tuple" and method == "create_named":
        status, note = "adapter", "array and descriptor"
    elif cls == "SymBool" and func == "operator||":
        return PREFIX + "SymBool#sym_or", "adapter", "symbolic disjunction"
    return path, status, note


def collect():
    previous = {row[0] for row in coverage(include_more=False) if row[-1] == "unmapped"}
    chosen = {r["id"] for r in rows(FILE)} if (AUDIT / FILE).exists() else None
    items = []
    for row in rows("scope.tsv"):
        uid, cpp, sig = row["id"], row["cpp"], row["type"]
        if uid not in previous or (chosen is not None and uid not in chosen):
            continue
        owner, _, func = cpp[5:].rpartition("::")
        if func.startswith(("~", "unsafe", "_unsafe")):
            continue
        result = member(owner, func, sig) if owner else free(func, sig)
        if not result:
            continue
        path, kind, note = result
        if not re.fullmatch(r"RbTorchAI(?:::[A-Z]\w*)+[.#](?:[a-z_]\w*[!?]?|==|!=|\[\]|<=?|>=?)", path):
            continue
        rank = 0 if kind == "native" else 1 if kind == "adapter" else 2
        if rank == 2:
            rank += int("*" in sig) + int(func.startswith("_")) + int("detail" in cpp)
            rank += int(any(word in cpp for word in ("Logger", "LogMessage", "Allocator", "FlagParser", "PyObject")))
        items.append((rank, cpp, sig, uid, path, kind, note))
    items.sort()
    if len(items) < 1000 or any(x[0] < 2 for x in items[1000:]):
        raise ValueError(f"Unexpected size {len(items)}")
    return items[:1000]


def generate():
    data = collect()
    docs = defaultdict(dict)
    with (AUDIT / FILE).open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(["id", "cpp", "type", "ruby", "status", "binding", "scope"])
        for rank, cpp, sig, uid, path, kind, note in data:
            writer.writerow([uid, cpp, sig, path, "candidate" if rank < 2 else "proposed", kind, note])
            if kind == "native" and note != "accounting.hpp":
                owner, sep, name = re.split(r"([.#])", path[len(MODULE):].removeprefix("::"))
                docs[owner][sep + name] = cpp
    missing = BOUND - {m[1:] for m in docs[""]}
    if missing:
        raise ValueError(missing)
    lines = ["# frozen_string_literal: true", "", "# Generowane przez tools/c10_more.py.",
             "module RbTorchAI", "  # Funkcje i typy c10.", "  module C10"]
    for owner, methods in sorted(docs.items()):
        indent = "      " if owner else "    "
        if owner:
            kind = "module" if owner == "GradMode" else "class"
            lines.extend(["    # " + HELP.get(owner, "Stan obowiązuje wewnątrz bloku przekazanego do new."),
                          f"    {kind} {owner}"])
        for entry, cpp in sorted(methods.items()):
            prefix = "singleton-method" if entry.startswith(".") else "method"
            name = entry[1:]
            lines.extend([indent + "##", f"{indent}# :{prefix}: {name}", indent + "#",
                          f"{indent}# Odpowiednik {cpp}."])
            if name in NOTES:
                lines.append(indent + "# " + NOTES[name])
            lines.append("")
        if owner:
            lines[-1:] = ["    end", ""]
    lines[-1:] = ["  end", "end"]
    (ROOT / "lib/rbtorch_ai/functions.rb").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    generate()
