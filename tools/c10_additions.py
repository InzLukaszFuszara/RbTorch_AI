"""Batch 5 of c10: declarations added or changed between LibTorch 2.8 and 2.15 (stage 2.4).

Maps every ID of audit/c10-open.tsv to a Ruby method, writes audit/c10-implemented-5.tsv and
lib/rbtorch_ai/c10_additions.rb (RDoc of the native methods), and moves the IDs in the registry
audit/c10-overloads.tsv to `candidate`. The table is the source of later runs, so the script is idempotent.
Usage: python3 -B tools/c10_additions.py
"""
import csv
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "audit"
TABLE = AUDIT / "c10-implemented-5.tsv"
HEADER = ["id", "cpp", "type", "ruby", "binding", "scope"]

# C++ class (without c10::) -> Ruby class (without RbTorchAI::C10::). Others keep their name.
ERRORS = ["BufferError", "DistBackendError", "DistError", "DistNetworkError", "DistQueueEmptyError", "DistStoreError",
          "EnforceFiniteError", "ErrorAlwaysShowCppStacktrace", "IndexError", "LinAlgError", "NotImplementedError",
          "OnnxfiBackendSystemError", "OutOfMemoryError", "SyntaxError", "TypeError", "ValueError"]
OWNERS = {name: f"Errors::{name}" for name in ERRORS}
OWNERS |= {"scope_exit": "ScopeExit", "complex": "ComplexBFloat16", "Float8_e4m3fn": "Float8E4M3FN",
           "Float8_e4m3fnuz": "Float8E4M3FNUZ", "intrusive_ptr": "IntrusivePtr", "Storage": "Storage",
           "static_cast_with_inter_type": "StaticCastWithInterType"}
# Static member functions (called on the Ruby class or module).
STATIC = {"AcceleratorAllocatorConfig", "StaticCastWithInterType", "SourceLocation"}
INSTANCE = {"AcceleratorAllocatorConfig::parseArgs", "AcceleratorAllocatorConfig::~AcceleratorAllocatorConfig"}
RANGE = "copy of the Ruby array; positions are indices"
# cpp or (cpp, start of type) -> (Ruby path without RbTorchAI::, binding, note).
SPECIAL = {
    "c10::<deduction guide for ArrayRef>": ("C10.make_array_ref", "adapter", "the element type is that of the Ruby values"),
    "c10::DynamicTypeTrait::getBaseType": ("C10::DynamicTypeTrait.get_base_type", "adapter", "native tag for named type specialization"),
    "c10::DynamicTypeTrait::tagValue": ("C10::DynamicTypeTrait.tag_value", "adapter", "native tag for named type specialization"),
    "c10::GeneratorImpl::philox_state": ("Generator#philox_state", "native", "the outputs are returned"),
    "c10::Scalar::isUnsigned": ("Scalar#is_unsigned", "native", ""),
    "c10::Scalar::toBComplex32": ("Scalar#to_b_complex32", "native", "Complex with BFloat16 precision"),
    "c10::OperatorHandle::getPythonOp": ("C10::OperatorHandle#get_python_op", "native", "--enable-python"),
    "c10::MempoolIdHash::operator()": ("C10.hash_mempool_id", "native", ""),
    "c10::TransparentStringHash::operator()": ("C10.transparent_string_hash", "native", ""),
    "c10::filter": ("C10.filter_values", "adapter", "Ruby arrays have no rvalue overload"),
    ("c10::fmap", "auto"): ("C10.fmap", "adapter", "Ruby arrays have no rvalue overload"),
    ("c10::fmap", "std::vector<R>"): ("C10.map_to", "adapter", "Ruby arrays have no rvalue overload"),
    ("c10::operator<=>", "std::strong_ordering (const intrusive"): ("C10::IntrusivePtr#<=>", "native", ""),
    ("c10::operator<=>", "std::strong_ordering (const weak"): ("C10::WeakIntrusivePtr#<=>", "native", ""),
    ("c10::IValue::IValue", "void (uint64_t)"): ("C10::IValue.from_unsigned", "native", ""),
    ("c10::IValue::IValue", "void (const std::tuple"): ("C10::IValue.from_tuple", "native", "1 to 6 IValue elements"),
    ("c10::IValue::IValue", "void (std::tuple"): ("C10::IValue.from_tuple", "native", "move = true; 1 to 6 IValue elements"),
    "c10::IValue::toUInt": ("C10::IValue#to_u_int", "native", ""),
    ("c10::KernelFunction::KernelFunction", "void (KernelFunction &&)"): ("C10::KernelFunction.move", "native", ""),
    "c10::KernelFunction::operator=": ("C10::KernelFunction#assign", "native", ""),
    "c10::KernelFunction::boxedKernelFunctor": ("C10::KernelFunction#boxed_kernel_functor", "native",
                                               "address; functor type of kernels registered from Ruby"),
    ("c10::complex::complex", ""): ("C10::ComplexBFloat16.new", "native", ""),
    "c10::complex::operator complex": ("C10::ComplexBFloat16#to_complex", "native", ""),
    "c10::complex::operator+=": ("C10::ComplexBFloat16#add!", "native", ""),
    "c10::complex::operator-=": ("C10::ComplexBFloat16#sub!", "native", ""),
    "c10::complex::operator*=": ("C10::ComplexBFloat16#mul!", "native", ""),
    ("c10::scope_exit::scope_exit<Callable>", "void (scope_exit"): ("C10::ScopeExit.move", "native", ""),
    "c10::StorageImpl::clear_data_ptr_access_error_msg_": ("C10::StorageImpl#clear_data_ptr_access_error_msg_", "native", ""),
    "c10::utils::for_each_set_bit": ("C10::Utils.for_each_set_bit", "native", "bits given as an Integer"),
    "c10::utils::unset_env": ("C10::Utils.unset_env", "native", ""),
    "c10::CachingAllocator::getAllocatorSettings": ("C10::CachingAllocator.get_allocator_settings", "native", ""),
    "c10::CachingAllocator::setAllocatorSettings": ("C10::CachingAllocator.set_allocator_settings", "native", ""),
    "c10::CachingDeviceAllocator::parseTraceEntryAction":
        ("C10::CachingDeviceAllocator.parse_trace_entry_action", "native", ""),
    "c10::HeaderOnlyArrayRef::allMatch": ("C10::HeaderOnlyArrayRef#all_match", "adapter", ""),
    "c10::HeaderOnlyArrayRef::operator=": ("C10::HeaderOnlyArrayRef#assign", "adapter", ""),
    "c10::HeaderOnlyArrayRef::operator[]": ("C10::HeaderOnlyArrayRef#[]", "native", ""),
}
SPECIAL |= {f"c10::HeaderOnlyArrayRef::{name}": ("C10::HeaderOnlyArrayRef#vec", "adapter", RANGE)
            for name in ("begin", "end", "cbegin", "cend", "rbegin", "rend", "data")}
SPECIAL |= {("c10::HeaderOnlyArrayRef::HeaderOnlyArrayRef<T>", start): (f"C10::HeaderOnlyArrayRef.{ruby}", "adapter", "")
            for start, ruby in (("void (const T &)", "single"), ("void (const T *", "from_buffer"), ("void", "new"))}


def snake(name):
    name = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    return re.sub(r"([a-z\d])([A-Z])", r"\1_\2", name).lower()


def target(cpp, ctype):
    """Ruby path, binding and note of one declaration."""
    for key, value in SPECIAL.items():
        if key == cpp or (isinstance(key, tuple) and key[0] == cpp and ctype.startswith(key[1])):
            return value
    path = cpp.removeprefix("c10::")
    if "::" not in path:
        return f"C10.{snake(path)}", "native", ""
    scope, name = path.rsplit("::", 1)
    outer, _, owner = scope.rpartition("::")
    ruby = "::".join(filter(None, ("C10", outer, OWNERS.get(owner, owner))))
    if name.split("<")[0] == owner:
        note = {"FakeTensorMode": "shape_env and converter: nil", "DeviceAllocator": "raises: abstract class"}
        return f"{ruby}.new", "native", note.get(owner, "")
    if name.startswith("~"):
        return f"{ruby}#close", "native", "releases the Ruby handle"
    if owner == "HeaderOnlyArrayRef":
        return f"{ruby}#{snake(name)}", "native" if name in ("at", "front", "back") else "adapter", ""
    static = OWNERS.get(owner, owner) in STATIC and f"{owner}::{name}" not in INSTANCE
    name = "[]" if name == "operator[]" else name.removeprefix("operator")
    return f"{ruby}{'.' if static else '#'}{snake(name)}", "native", ""


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def write(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, header, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def table():
    source = {row["id"]: row for path in (AUDIT / "c10-open.tsv", TABLE) if path.exists() for row in read(path)}
    rows = []
    for row in sorted(source.values(), key=lambda r: (r["cpp"], r["type"])):
        ruby, binding, note = target(row["cpp"], row["type"])
        rows.append(dict(id=row["id"], cpp=row["cpp"], type=row["type"], ruby=f"RbTorchAI::{ruby}", binding=binding,
                         scope="; ".join(filter(None, ("LibTorch 2.15", note)))))
    return rows


def document(rows):
    """RDoc of the native methods, grouped by class."""
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["binding"] == "native":
            owner, separator, name = re.fullmatch(r"(.*?)([.#])([^.#]+)", row["ruby"]).groups()
            groups[owner][separator + name].append(f"{row['cpp']}: {row['type']}")
    modules = {"RbTorchAI", "C10", "CachingAllocator", "CachingDeviceAllocator", "Errors", "Utils", "SourceLocation",
               "StaticCastWithInterType"}
    paths = {"::".join(owner.split("::")[:depth + 1]) for owner in groups for depth in range(owner.count("::") + 1)}

    def emit(path, depth):
        name, indent = path.split("::")[-1], "  " * depth
        body = []
        for entry, declarations in sorted(groups.get(path, {}).items()):
            prefix = "singleton-method" if entry[0] == "." else "method"
            body.append([f"{indent}  ##", f"{indent}  # :{prefix}: {entry[1:]}", f"{indent}  #"]
                        + [f"{indent}  #   {text}"[:160].rstrip() for text in declarations])
        body += [emit(child, depth + 1) for child in sorted(paths) if child.rpartition("::")[0] == path]
        lines = [f"{indent}# Deklaracje LibTorch 2.15 dla {name}.",
                 f"{indent}{'module' if name in modules else 'class'} {name}"]
        for number, block in enumerate(body):
            lines += ([""] if number else []) + block
        return lines + [f"{indent}end"]

    lines = ["# frozen_string_literal: true", "", "# Generowane przez tools/c10_additions.py."] + emit("RbTorchAI", 0)
    (ROOT / "lib/rbtorch_ai/c10_additions.rb").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    rows = table()
    write(TABLE, HEADER, rows)
    document(rows)
    found = {row["id"]: row for row in rows}
    registry = read(AUDIT / "c10-overloads.tsv")
    for row in registry:
        if row["id"] in found:
            row["ruby_candidates"], row["status"] = found[row["id"]]["ruby"], "candidate"
    write(AUDIT / "c10-overloads.tsv", list(registry[0]), registry)
    header = list(csv.reader((AUDIT / "c10-open.tsv").open(encoding="utf-8"), delimiter="\t"))[0]
    write(AUDIT / "c10-open.tsv", header, [r for r in read(AUDIT / "c10-open.tsv") if r["id"] not in found])
    print(len(rows), sum(r["status"] != "candidate" for r in registry), "unmapped")


if __name__ == "__main__":
    main()
