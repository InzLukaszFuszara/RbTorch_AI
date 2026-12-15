"""Generate typed bindings for stage 1.4 declarations without a dispatcher schema (batch 5).

Selects unmapped IDs of audit/aten-overloads.tsv whose owner is listed in OWNERS
and whose parameter and result types have a Ruby conversion in simple.cpp.
Ruby names are snake_case forms of the C++ names. Trailing C++ default
arguments may be omitted in Ruby, because each wrapper calls the C++ function
with the number of arguments given. Static members are singleton methods.
Writes audit/aten-implemented-5.tsv (234 IDs), -6 (classes added later), ext/rbtorch_ai/simple.inc and
lib/rbtorch_ai/simple.rb. Requires LIBTORCH for the header scan.
"""
import csv
import os
import re
from collections import defaultdict
from pathlib import Path

from aten_ops import ROOT, rows
from aten_ops_reference import signature, split

INCLUDE = Path(os.environ.get("LIBTORCH", "/opt/libtorch")) / "include"
# C++ owner -> (owner index, Ruby path, kind). Kind "tensor" uses the Ruby receiver.
OWNERS = {
    "at": (0, "RbTorchAI", "module"),
    "at::Tensor": (1, "RbTorchAI::Tensor", "tensor"),
    "at::TensorBase": (1, "RbTorchAI::Tensor", "tensor"),
    "at::Context": (2, "RbTorchAI::Context", "context"),
    "at::accelerator": (4, "RbTorchAI::Accelerator", "module"),
    "at::namedinference": (5, "RbTorchAI::Namedinference", "module"),
    "at::internal": (6, "RbTorchAI::Internal", "module"),
    "at::sequence_number": (7, "RbTorchAI::SequenceNumber", "module"),
    "at::indexing": (8, "RbTorchAI::Indexing", "module"),
    "at::SavedTensorDefaultHooks": (9, "RbTorchAI::SavedTensorDefaultHooks", "static"),
    "at::NamesMode": (10, "RbTorchAI::NamesMode", "static"),
}
# at:: functions whose Ruby name is taken by torch:: with other semantics
# (at::tensor(double) returns a 1-D tensor, torch::tensor a 0-D one).
ATEN = {"at::tensor"}
STATIC_OWNER = {2: 3, 1: 11}
# ATen classes wrapped as Ruby objects: C++ owner -> (C++ type, Ruby class, instance slot).
# The singleton slot is the instance slot + 1. TensorIteratorBase methods use TensorIterator objects.
OBJECTS = {
    "at::TensorGeometry": ("at::TensorGeometry", "RbTorchAI::TensorGeometry", 13),
    "at::TensorIteratorConfig": ("at::TensorIteratorConfig", "RbTorchAI::TensorIteratorConfig", 15),
    "at::TensorIterator": ("at::TensorIterator", "RbTorchAI::TensorIterator", 17),
    "at::TensorIteratorBase": ("at::TensorIterator", "RbTorchAI::TensorIterator", 17),
    "at::DeprecatedTypeProperties": ("at::DeprecatedTypeProperties", "RbTorchAI::DeprecatedTypeProperties", 19),
    "at::CPUGeneratorImpl": ("at::CPUGeneratorImpl", "RbTorchAI::CPUGeneratorImpl", 21),
    "at::OperandInfo": ("at::OperandInfo", "RbTorchAI::OperandInfo", 23),
}
OBJECT_PARAMS = {"const TensorGeometry &": "Obj<at::TensorGeometry>",
                 "TensorIteratorConfig &": "Obj<at::TensorIteratorConfig>",
                 "const TensorIteratorBase &": "Obj<at::TensorIterator>",
                 "const DeprecatedTypeProperties &": "Obj<at::DeprecatedTypeProperties>"}
# Result type -> (wrapper, C++ type).
OBJECT_RESULTS = {"TensorGeometry": ("wrap_owned", "at::TensorGeometry"),
                  "TensorIterator": ("wrap_owned", "at::TensorIterator"),
                  "TensorIteratorConfig &": ("wrap_borrowed", "at::TensorIteratorConfig"),
                  "DeprecatedTypeProperties &": ("wrap_borrowed", "at::DeprecatedTypeProperties"),
                  "OperandInfo &": ("wrap_borrowed", "at::OperandInfo"),
                  "const OperandInfo &": ("wrap_borrowed", "const at::OperandInfo"),
                  "std::shared_ptr<CPUGeneratorImpl>": ("wrap_shared", "at::CPUGeneratorImpl")}
INTEGERS = {"int64_t", "int", "int16_t", "size_t", "uint64_t", "uint32_t", "long", "c10::DeviceIndex",
            "const int64_t"}
TENSORS = {"Tensor", "const Tensor &", "const at::Tensor &", "const TensorBase &", "TensorBase &", "Tensor &",
           "at::Tensor"}
PARAMS = {
    "bool": "In<bool>", "const bool": "In<bool>", "double": "In<double>", "const char *": "Text",
    "const std::string &": "In<std::string>", "std::string": "In<std::string>",
    "c10::string_view": "In<std::string>", "const std::optional<Tensor> &": "In<std::optional<at::Tensor>>",
    "IntArrayRef": "List<int64_t>", "at::IntArrayRef": "List<int64_t>", "ArrayRef<int64_t>": "List<int64_t>",
    "c10::SymIntArrayRef": "List<c10::SymInt>", "SymIntArrayRef": "List<c10::SymInt>",
    "TensorList": "List<at::Tensor>", "at::ArrayRef<Tensor>": "List<at::Tensor>",
    "ScalarType": "In<at::ScalarType>", "const Scalar &": "In<at::Scalar>", "Device": "In<at::Device>",
    "c10::DeviceType": "In<at::DeviceType>", "std::optional<Device>": "In<std::optional<at::Device>>",
    "std::optional<c10::DeviceType>": "In<std::optional<at::DeviceType>>",
    "::std::optional<bool>": "In<std::optional<bool>>", "MemoryFormat": "In<at::MemoryFormat>",
    "::std::optional<at::MemoryFormat>": "In<std::optional<at::MemoryFormat>>",
    "at::TensorOptions": "In<at::TensorOptions>", "const TensorOptions &": "In<at::TensorOptions>",
    "const at::TensorOptions &": "In<at::TensorOptions>", "TensorOptions": "In<at::TensorOptions>",
    "at::BlasBackend": "BlasIn", "at::LinalgBackend": "LinalgIn", "at::ROCmFABackend": "RocmIn",
    "Backend": "BackendIn",
}
PARAMS.update({name: f"In<{name.removeprefix('const ').replace('c10::DeviceIndex', 'c10::DeviceIndex')}>"
               for name in INTEGERS})
PARAMS.update({name: "In<at::Tensor>" for name in TENSORS})
PARAMS.update(OBJECT_PARAMS)
PARAMS.update({"std::vector<at::SymInt>": "Vector<c10::SymInt>", "at::SymInt": "In<c10::SymInt>",
               "std::optional<double>": "In<std::optional<double>>",
               "std::optional<float>": "In<std::optional<float>>", "Tensor &&": "Moved",
               "CheckedFrom": "Text"})
RESULTS = {"void", "bool", "double", "std::string", "const char *", "IntArrayRef", "DimVector",
           "std::vector<int64_t>", "c10::SymIntArrayRef", "c10::SymInt", "StrideVector", "ScalarType", "Device",
           "c10::DeviceType", "std::optional<Device>", "TensorOptions", "caffe2::TypeMeta", "Backend",
           "at::BlasBackend", "at::LinalgBackend", "at::ROCmFABackend", "Layout", "Context &",
           "const TensorBase &", "TensorBase", "TensorBase &", "std::optional<double>", "std::optional<float>",
           "std::vector<c10::SymInt> &", "c10::SymInt &", "c10::IntArrayRef", "c10::MaybeOwned<Tensor>",
           "std::tuple<c10::MaybeOwned<Tensor>, c10::MaybeOwned<Tensor>>",
           "std::tuple<c10::MaybeOwned<Tensor>, c10::MaybeOwned<Tensor>, c10::MaybeOwned<Tensor>>"} | INTEGERS | TENSORS | set(OBJECT_RESULTS)
EARLIER = ("aten-implemented.tsv", "aten-implemented-2.tsv", "aten-implemented-3.tsv", "aten-implemented-4.tsv")
# Declarations served by an existing Ruby method with the same behaviour (adapters).
ADAPTERS = {"at::Tensor::grad": "RbTorchAI::Tensor#grad"}
RENAMES = {}


ACRONYMS = {"GPUs": "Gpus", "ROCm": "Rocm", "CuDNN": "Cudnn", "CuBLASLt": "CublasLt", "CuBLAS": "Cublas",
            "OpenMP": "Openmp", "OneDNN": "Onednn", "CuSOLVER": "Cusolver", "KleidiAI": "Kleidiai"}


def snake(name):
    for acronym, word in ACRONYMS.items():
        name = name.replace(acronym, word)
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    name = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    return name.lower()


def declaration(header, line):
    """Return (is_static, number of trailing defaults, is_deleted) from the header text."""
    lines = (INCLUDE / header).read_text(encoding="utf-8").splitlines()
    text = " ".join(lines[line - 1:line + 12])
    head = text.split("(", 1)[0]
    depth, inside = 0, ""
    for char in text[len(head) + 1:]:
        if char == "(":
            depth += 1
        elif char == ")":
            if depth == 0:
                break
            depth -= 1
        inside += char
    after = text[len(head) + 1 + len(inside) + 1:].split(";", 1)[0].split("{", 1)[0]
    deleted = re.search(r"=\s*delete\b", after) is not None
    params = split(inside)
    defaults = 0
    for param in reversed(params):
        if "=" not in param.replace("==", ""):
            break
        defaults += 1
    return re.search(r"\bstatic\b", head) is not None, defaults, deleted


def candidates():
    """IDs without an earlier Ruby candidate and outside batches 1-4."""
    done = {r["id"] for name in EARLIER for r in rows(name)}
    for info in rows("scope.tsv"):
        if info["stage"] != "1.4" or info["status"] != "public" or info["ruby_candidate"] != "-" \
                or info["id"] in done:
            continue
        row = info
        owner, name = row["cpp"].rsplit("::", 1)
        if owner not in OWNERS and owner not in OBJECTS or info["template"] == "1" \
                or name.startswith(("operator", "~")):
            continue
        if name == owner.rsplit("::", 1)[-1] and (owner not in OBJECTS or owner == "at::TensorIteratorBase"):
            continue
        result, params, tail = signature(row["type"])
        if result not in RESULTS or any(param not in PARAMS for param in params):
            continue
        static, defaults, deleted = declaration(info["header"], int(info["line"]))
        if deleted:
            continue
        yield row, owner, name, result, params, tail, static, defaults, info["header"]


def target(owner, name, static, cpp=""):
    if owner in OBJECTS:
        _, path, slot = OBJECTS[owner]
        constructor = name == owner.rsplit("::", 1)[-1]
        return (slot + 1, path, False) if static or constructor else (slot, path, True)
    if cpp in ATEN:
        return 12, "RbTorchAI::ATen", False
    index, path, kind = OWNERS[owner]
    if kind == "context":
        return (STATIC_OWNER[index], path, False) if static else (index, path, True)
    if kind == "tensor":
        return (STATIC_OWNER[index], path, False) if static else (index, path, True)
    return index, path, False


def call(owner, name, kind, static, args):
    joined = ", ".join(args)
    if owner in OBJECTS:
        cpp = OBJECTS[owner][0]
        if name == owner.rsplit("::", 1)[-1]:
            return f"std::make_shared<{cpp}>({joined})"
        if not static:
            return f"object<{cpp}>(self).{name}({joined})"
    if kind == "context" and not static:
        return f"context(self).{name}({joined})"
    if kind == "tensor" and not static:
        return f"In<at::Tensor>(self).get().{name}({joined})"
    return f"{owner}::{name}({joined})"


def generate():
    entries, wrappers, registrations, docs = [], [], [], defaultdict(list)
    headers = set()
    for index, (row, owner, name, result, params, tail, static, defaults, header) in enumerate(candidates()):
        kind = OWNERS[owner][2] if owner in OWNERS else "object"
        if row["cpp"] in ADAPTERS:
            entries.append({"id": row["id"], "cpp": row["cpp"], "type": row["type"], "ruby": ADAPTERS[row["cpp"]],
                            "binding": "adapter", "scope": "existing Ruby method; see test/aten_simple_test.rb"})
            continue
        slot, path, instance = target(owner, name, static, row["cpp"])
        ruby = "new" if owner in OBJECTS and name == owner.rsplit("::", 1)[-1] else RENAMES.get(row["id"], snake(name))
        headers.add(header)
        body = [f"VALUE w{index}(VALUE self, int argc, VALUE* argv) {{", "    using namespace at;",
                "    switch (argc) {"]
        for count in range(len(params), len(params) - defaults - 1, -1):
            holders = "".join(f" {PARAMS[p]} a{i}(argv[{i}]);" for i, p in enumerate(params[:count]))
            expr = call(owner, name, kind, static, [f"a{i}.get()" for i in range(count)])
            if owner in OBJECTS and name == owner.rsplit("::", 1)[-1]:
                ret = f"return wrap_shared({expr});"
            elif result == "void":
                ret = f"{expr}; return Qnil;"
            elif result == "Context &":
                ret = f"return wrap_context({expr});"
            elif result in OBJECT_RESULTS:
                wrapper, cpp_type = OBJECT_RESULTS[result]
                extra = ", self" if wrapper == "wrap_borrowed" else ""
                ret = f"return {wrapper}<{cpp_type}>({expr}{extra});"
            else:
                ret = f"return Out{{self, argc, argv}}({expr});"
            body.append(f"    case {count}: {{{holders} {ret} }}")
        body += ["    }", "    throw Mismatch{};", "}"]
        wrappers.append("\n".join(body))
        registrations.append(f'    define({slot}, owners[{slot}], "{ruby}", {str(instance).lower()}, '
                             f"entry<{slot}>, w{index});")
        separator = "#" if instance else "."
        entries.append({"id": row["id"], "cpp": row["cpp"], "type": row["type"],
                        "ruby": f"{path}{separator}{ruby}", "binding": "native",
                        "scope": f"{defaults} optional trailing C++ defaults" if defaults else "typed C++ call"})
        docs[(path, instance)].append((ruby, row["cpp"], row["type"]))
    return entries, wrappers, registrations, docs, headers


OWNER_SETUP = """    VALUE context = rb_define_class_under(mod, "Context", rb_cObject);
    context_class = context;
    rb_undef_alloc_func(context);
    rb_define_singleton_method(context, "new", RUBY_METHOD_FUNC(context_new), 0);
    VALUE owners[32] = {
        mod, tensor_class, context, context,
        rb_define_module_under(mod, "Accelerator"), rb_define_module_under(mod, "Namedinference"),
        rb_define_module_under(mod, "Internal"), rb_define_module_under(mod, "SequenceNumber"),
        rb_define_module_under(mod, "Indexing"), rb_define_module_under(mod, "SavedTensorDefaultHooks"),
        rb_define_module_under(mod, "NamesMode"), tensor_class, rb_define_module_under(mod, "ATen")};
    const std::pair<int, VALUE> classes[] = {
        {13, object_class<at::TensorGeometry> = rb_define_class_under(mod, "TensorGeometry", rb_cObject)},
        {15, object_class<at::TensorIteratorConfig> = rb_define_class_under(mod, "TensorIteratorConfig", rb_cObject)},
        {17, object_class<at::TensorIterator> = rb_define_class_under(mod, "TensorIterator", rb_cObject)},
        {19, object_class<at::DeprecatedTypeProperties> =
                 rb_define_class_under(mod, "DeprecatedTypeProperties", rb_cObject)},
        {21, object_class<at::CPUGeneratorImpl> = rb_define_class_under(mod, "CPUGeneratorImpl", rb_cObject)},
        {23, object_class<at::OperandInfo> = rb_define_class_under(mod, "OperandInfo", rb_cObject)}};
    object_class<const at::OperandInfo> = object_class<at::OperandInfo>;
    for (const auto& [slot, klass] : classes) {
        rb_undef_alloc_func(klass);
        owners[slot] = owners[slot + 1] = klass;
    }
"""


def write(entries, wrappers, registrations, docs, headers):
    lines = ["// Generated by tools/aten_simple.py from audit/aten-overloads.tsv. Do not edit."]
    lines += sorted(f"#include <{header}>" for header in headers if header.startswith("ATen/"))
    lines += ["", "namespace rbtorch {", "namespace simple {", ""] + wrappers
    lines += ["", "void register_all(VALUE mod) {", OWNER_SETUP.rstrip("\n")] + registrations
    lines += ["}", "", "}  // namespace simple", "}  // namespace rbtorch"]
    (ROOT / "ext/rbtorch_ai/simple.inc").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # Batch 5 keeps its IDs; declarations added later go to batch 6.
    fifth = {row["id"] for row in rows("aten-implemented-5.tsv")}
    batches = {"aten-implemented-5.tsv": [e for e in entries if e["id"] in fifth],
               "aten-implemented-6.tsv": [e for e in entries if e["id"] not in fifth]}
    if len(batches["aten-implemented-5.tsv"]) != len(fifth):
        raise ValueError("Batch 5 lost an ID")
    for filename, items in batches.items():
        with (ROOT / "audit" / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, entries[0].keys(), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(items)
    doc = ["# frozen_string_literal: true", "", "# Generated by tools/aten_simple.py", "module RbTorchAI"]
    for (path, instance), methods in sorted(docs.items()):
        parts = path.split("::")[1:]
        classes = {"Tensor", "Context"} | {path.split("::")[-1] for _, path, _ in OBJECTS.values()}
        kind = "class" if parts and parts[-1] in classes else "module"
        if parts:
            doc += ["", f"  # Deklaracje ATen bez schematu dyspozytora ({'metody instancji' if instance else 'metody modułu'}).",
                    f"  {kind} {parts[-1]}"]
        indent = "    " if parts else "  "
        grouped = defaultdict(list)
        for ruby, cpp, sig in methods:
            grouped[ruby].append(f"{cpp}: {sig}")
        for number, (ruby, variants) in enumerate(sorted(grouped.items())):
            if number:
                doc.append("")
            tag = "method" if instance else "singleton-method"
            doc += [f"{indent}##", f"{indent}# :{tag}: {ruby}", f"{indent}#"]
            doc += [f"{indent}#   {text}" for text in variants]
        if parts:
            doc.append(f"  end")
    doc.append("end")
    (ROOT / "lib/rbtorch_ai/simple.rb").write_text("\n".join(doc) + "\n", encoding="utf-8")


if __name__ == "__main__":
    generated = generate()
    write(*generated)
    print(len(generated[0]), "IDs")
