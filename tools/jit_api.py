"""Manifest of the 1.8 bindings: TorchScript and serialization (audit/jit-implemented.tsv,
IDs without a path in audit/jit-open.tsv) and the RDoc of every path
(lib/rbtorch_ai/jit_api.rb, not loaded at run time).

Every public declaration of stage 1.8 in audit/scope.tsv gets exactly one Ruby path.
native = the call reaches the C++ object or function of LibTorch (ext/rbtorch_ai/jit_*.cpp);
adapter = Ruby or extension code with the semantics of the header, used where LibTorch does
not export the symbol (ext/rbtorch_ai/jit_extras.cpp, copied from the v2.15.0 sources) or
where a C++ form has no Ruby counterpart. Paths are resolved against the loaded classes:
tools/jit_methods.rb prints them (JSON), so the manifest only names existing methods.
test/jit_api_test.rb checks every path and compares behaviour with LibTorch
(tools/jit_reference.cpp, audit/jit-reference.tsv).

Usage: ruby -I<build> -Ilib tools/jit_methods.rb > /tmp/jit-methods.json
       python3 -B tools/jit_api.py /tmp/jit-methods.json  (prints counts)
"""
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIT = ROOT / "audit"
R = "RbTorchAI"
J = f"{R}::Jit"
CLASSES = {"generic_graph_node_list": "GraphNodeList", "generic_graph_node_list_iterator": "GraphNodeListIterator",
           "pretty_tree": "PrettyTree", "variable_tensor_list": "VariableTensorList",
           "slot_iterator_impl": "SlotIterator", "slot_list_impl": "SlotList", "tracer": "Tracer",
           "utils": None}
OPERATORS = {"operator==": ["=="], "operator!=": ["!="], "operator()": ["call"], "operator=": ["assign"],
             "operator*": ["deref", "*"], "operator->": ["get", "deref"], "operator++": ["increment", "next"],
             "operator--": ["decrement", "prev"], "operator[]": ["[]"], "operator<<": ["<<", "to_s"],
             "operator<": ["<"], "operator+": ["+"], "operator-": ["-"], "operator+=": ["+"],
             "operator bool": ["to_bool", "valid?"], "operator std::string": ["to_s", "str"],
             "operator>": [">"], "operator<=": ["<="], "operator>=": [">="],
             "operator SingletonOrSharedTypePtr": ["to_type"], "operator intrusive_ptr": ["to_tree_ref"],
             "what": ["what", "message"]}
# Free functions and members whose Ruby name is not the snake_case form of the C++ name.
RENAMES = {"pushIValue": "push_ivalue", "toIValue": "to_ivalue", "operator+=": "advance"}
# Declarations reimplemented in the extension or in Ruby (LibTorch does not export them).
ADAPTERS = {
    "torch::jit::Value::isValidName": "body of ir/ir.cpp v2.15.0 in jit_extras.cpp (not exported)",
    "torch::jit::ProfileOp::cloneFrom": "body of ir/ir.cpp v2.15.0 in jit_extras.cpp (not exported)",
    "torch::jit::ProfileOp::allocNewInstance": "body of ir/ir.cpp v2.15.0 in jit_extras.cpp (not exported)",
    "torch::jit::NamedValue::type": "body of ir/ir.cpp v2.15.0 in jit_extras.cpp (not exported)",
    "torch::jit::Graph::createDifferentiableSubgraph": "declared without a definition in LibTorch: "
                                                       "createWithSubgraph(prim::DifferentiableGraph)",
    "torch::jit::ModuleInstanceInfo::ModuleInstanceInfo": "body of ir/scope.cpp v2.15.0 (not exported)",
    "torch::jit::utils::get_module_info": "body of ir/scope.cpp v2.15.0 (not exported)",
    "torch::jit::Object::Object": "QualifiedName form declared without a definition: class type "
                                  "created as in api/module.cpp (is_module = false)",
    "torch::jit::getUnresolvedClassAttributes": "body of frontend/tree_views.cpp v2.15.0 (not exported)",
    "torch::jit::ClassDef::create": "body of frontend/tree_views.cpp v2.15.0 (not exported)",
    "torch::jit::VectorReader::read": "body of serialization/pickle.cpp v2.15.0 (not exported)",
    "torch::jit::StringViewReader::read": "body of serialization/pickle.cpp v2.15.0 (not exported)",
    "torch::jit::Pickler::pushEmptyDict": "declared without a definition in LibTorch: EMPTY_DICT opcode",
    "torch::jit::restoreAccurateTypeTags": "body of serialization/unpickler.cpp v2.15.0 (not exported)",
    "torch::jit::toString": "body of runtime/instruction.cpp v2.15.0 (not exported)",
    "torch::jit::InterpreterContinuation::operator()": "body of runtime/interpreter.cpp v2.15.0 "
                                                       "(not exported; no RPC context)",
    "torch::jit::InterpreterState::getFuture": "future of run_async kept by the handle (InterpreterStateImpl "
                                               "is not exported); an earlier future completes with it",
    "torch::jit::tracer::ArgumentStash::stashIntArrayRefElem": "extension thread-local stash (LibTorch's "
                                                                "stash is hidden); body of tracer.cpp v2.15.0",
    "torch::jit::tracer::ArgumentStash::stashValue": "extension thread-local stash; body of tracer.cpp v2.15.0",
    "torch::jit::tracer::ArgumentStash::empty": "extension thread-local stash (LibTorch's stash is hidden)",
    "torch::jit::tracer::ArgumentStash::hasIntArrayRef": "extension thread-local stash",
    "torch::jit::tracer::ArgumentStash::popIntArrayRef": "extension thread-local stash",
    "torch::jit::tracer::ArgumentStash::hasValue": "extension thread-local stash",
    "torch::jit::tracer::ArgumentStash::popValue": "extension thread-local stash",
    "torch::jit::checkHasValidSetGetState": "body of serialization/pickler_helper.cpp v2.15.0 (not exported)",
    "torch::jit::TuplePacker::execute": "Ruby: Jit.pack pushes every element of the tuple",
    "torch::jit::SourceRangeHasher::operator()": "Ruby: Jit.source_range_hash (std::hash<SourceRange>)",
    "torch::jit::slot_list_impl": "Ruby view over Module#parameters, #buffers, ... (policy Symbol)",
    "torch::jit::slot_iterator_impl": "Ruby iterator over a SlotList",
    "torch::jit::operator<<": "C++ operator<< through to_s; ErrorReport#<< returns a copy with the text appended",
}


def rows(name):
    with (AUDIT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def snake(name):
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    name = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    return name.lower()


def ruby_owner(parts):
    """C++ scope parts after torch -> Ruby module/class path."""
    if parts[:1] == ["serialize"]:
        return "::".join([R, "Serialize"] + parts[1:])
    if parts[:1] != ["jit"]:
        return R
    mapped = [J]
    for part in parts[1:]:
        name = CLASSES.get(part, part)
        if name:
            mapped.append(name)
    return "::".join(mapped)


# Free operators of torch::jit: the Ruby method of the class of their (second) operand.
FREE_OPERATORS = {"ArgumentInfo": "ArgumentInfo", "ArgumentSpec": "ArgumentSpec",
                  "CompleteArgumentInfo": "CompleteArgumentInfo", "CompleteArgumentSpec": "CompleteArgumentSpec",
                  "Graph": "Graph", "Node": "Node", "SourceRange": "SourceRange", "TreeRef": "Tree",
                  "pretty_tree": "PrettyTree", "ErrorReport": "ErrorReport",
                  "generic_graph_node_list_iterator": "GraphNodeListIterator"}


def free_operator(row):
    name = row["cpp"].rsplit("::", 1)[1]
    operand = re.search(r"\((?:std::ostream &, )?(?:const )?(\w+)", row["type"]).group(1)
    klass = f"{J}::{FREE_OPERATORS[operand]}"
    method = {"operator<<": "<<" if operand == "ErrorReport" else "to_s"}.get(name, name[len("operator"):])
    return f"{klass}#{method}", klass


def candidates(name, short):
    base = name.split("<")[0]
    if base in RENAMES and base.startswith("operator"):
        return [(RENAMES[base], "#")]
    if base == short:
        return [("new", ".")]
    if base.startswith("~"):
        return [("close", "#")]
    if base in OPERATORS:
        return [(n, s) for n in OPERATORS[base] for s in "#."]
    names = [RENAMES.get(base, snake(base)), base, snake(base).rstrip("_")]
    return [(n, s) for n in dict.fromkeys(names) for s in "#."]


def resolve(row, methods):
    if re.fullmatch(r"torch::jit::operator\W+", row["cpp"]):
        path, klass = free_operator(row)
        owner, method = path.split("#")
        return (path if method in methods.get(owner, {}).get("instance", []) else None), klass
    parts = row["cpp"].split("::")[1:]
    name = parts[-1]
    owners = parts[:-1]
    klass = ruby_owner(owners)
    short = owners[-1] if owners else ""
    table = methods.get(klass)
    if table is None:
        return None, klass
    for ruby, sep in candidates(name, short):
        pool = table["instance"] if sep == "#" else table["singleton"]
        if ruby == "new" and sep == ".":
            if "new" in pool or klass != R:
                return f"{klass}.new", klass
        elif ruby in pool:
            return f"{klass}{sep}{ruby}", klass
    return None, klass


# Declarations that need CPython objects: bound only in builds with --enable-python.
PYTHON_BUILD = {"torch::jit::Graph::createPythonOp": f"{J}::Graph#create_python_op",
                "torch::jit::PythonOp::autogradFunction": f"{J}::PythonOp#autograd_function"}
PYTHON_NOTE = "only with --enable-python (THPObjectPtr; createPythonOp is defined in libtorch_python)"
# Since 1.9: libtorch_python 2.15.0 hides createPythonOp (and ConcretePythonOp), so the method raises.
PYTHON_NOTES = {"torch::jit::Graph::createPythonOp": "only with --enable-python; createPythonOp is not exported by "
                                                    "libtorch_python 2.15.0, the method raises NotImplementedError"}


def manifest(methods):
    entries = []
    for row in rows("scope.tsv"):
        if row["stage"] != "1.8" or row["status"] != "public":
            continue
        ruby, klass = resolve(row, methods)
        cpp = row["cpp"]
        if cpp in PYTHON_BUILD:
            entries.append({"id": row["id"], "cpp": cpp, "type": row["type"], "profiles": row["profiles"],
                            "ruby": PYTHON_BUILD[cpp], "binding": "native", "scope": PYTHON_NOTES.get(cpp, PYTHON_NOTE), "class": klass})
            continue
        owner = cpp.rsplit("::", 1)[0]
        if cpp in ADAPTERS or owner in ADAPTERS:
            binding, note = "adapter", ADAPTERS.get(cpp) or ADAPTERS[owner]
            if cpp == "torch::jit::operator<<" and "ErrorReport" not in row["type"]:
                binding, note = "native", "C++ operator<< (to_s)"
        elif cpp.startswith("torch::serialize::") or cpp in ("torch::save", "torch::load"):
            binding, note = "native", "torch::serialize archives (ext/rbtorch_ai/archive.cpp)"
        else:
            binding, note = "native", "C++ call through ext/rbtorch_ai/jit_*.cpp"
        if "python" in row["profiles"] and "cpu" not in row["profiles"]:
            note += "; python-profile declaration exported by libtorch_cpu"
        entries.append({"id": row["id"], "cpp": cpp, "type": row["type"], "profiles": row["profiles"],
                        "ruby": ruby or "-", "binding": binding, "scope": note, "class": klass})
    fields = ["id", "cpp", "type", "profiles", "ruby", "binding", "scope"]
    with (AUDIT / "jit-implemented.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(e for e in entries if e["ruby"] != "-")
    with (AUDIT / "jit-open.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, ["id", "cpp", "type", "class"], delimiter="\t", lineterminator="\n",
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(e for e in entries if e["ruby"] == "-")
    return entries


def write_doc(entries):
    grouped = defaultdict(lambda: defaultdict(list))
    for entry in entries:
        if entry["ruby"] == "-":
            continue
        owner, separator, name = re.split(r"([.#])", entry["ruby"], maxsplit=1)
        grouped[(owner, separator == "#")][name].append(
            (f"{entry['cpp']}: {entry['type']}", f"{entry['binding']}: {entry['scope']}"))
    modules = {mod for mod, data in METHODS.items() if data.get("module")}
    doc = ["# frozen_string_literal: true", "", "# Generated by tools/jit_api.py", "module RbTorchAI"]
    for (owner, instance), methods in sorted(grouped.items()):
        parts = owner.split("::")[1:]
        kind = "metody instancji" if instance else "metody modułu"
        doc += [""] if len(doc) > 4 else []
        for depth, part in enumerate(parts):
            if depth == len(parts) - 1:
                doc.append(f"{'  ' * (depth + 1)}# TorchScript i serializacja 1.8 ({kind}).")
            path = "::".join(["RbTorchAI"] + parts[:depth + 1])
            doc.append(f"{'  ' * (depth + 1)}{'module' if path in modules else 'class'} {part}")
        indent = "  " * (len(parts) + 1)
        for number, (name, variants) in enumerate(sorted(methods.items())):
            if number:
                doc.append("")
            tag = "method" if instance else "singleton-method"
            doc += [f"{indent}##", f"{indent}# :{tag}: {name}", f"{indent}#"]
            doc += [f"{indent}#   {text}" for text, _ in variants]
            doc += [f"{indent}#", f"{indent}# " + "; ".join(sorted({note for _, note in variants}))]
        for depth in reversed(range(len(parts))):
            doc.append(f"{'  ' * (depth + 1)}end")
    doc.append("end")
    (ROOT / "lib/rbtorch_ai/jit_api.rb").write_text("\n".join(doc) + "\n", encoding="utf-8")


if __name__ == "__main__":
    METHODS = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    result = manifest(METHODS)
    write_doc(result)
    print(f"jit-implemented.tsv: {sum(e['ruby'] != '-' for e in result)} IDs",
          dict(Counter(e["binding"] for e in result if e["ruby"] != "-")),
          "open:", sum(e["ruby"] == "-" for e in result))
