"""Manifest of the 1.6 torch::nn bindings (audit/nn-implemented.tsv, IDs without a path in
audit/nn-open.tsv) and the RDoc of every path (lib/rbtorch_ai/nn_api.rb, not loaded at run time).

Every public declaration of stage 1.6 in audit/scope.tsv gets exactly one Ruby path. Options
classes come from tools/nn_options.py (audit/nn-options.json); class templates map to their first
specialization and the scope column names the others. test/nn_api_test.rb checks that each path
exists and compares behaviour with LibTorch (tools/nn_reference.cpp).

Usage: python3 -B tools/nn_api.py  (after tools/nn_options.py; writes the manifest, prints counts)
"""
import csv
import json
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIT = ROOT / "audit"
R = "RbTorchAI"
N = f"{R}::Nn"
FN = f"{N}::Functional"

# Class templates of torch::nn -> concrete Ruby classes (the first one is the manifest path).
FAMILIES = {
    "AdaptiveAvgPoolImpl": ["AdaptiveAvgPool1dImpl", "AdaptiveAvgPool2dImpl", "AdaptiveAvgPool3dImpl"],
    "AdaptiveMaxPoolImpl": ["AdaptiveMaxPool1dImpl", "AdaptiveMaxPool2dImpl", "AdaptiveMaxPool3dImpl"],
    "AvgPoolImpl": ["AvgPool1dImpl", "AvgPool2dImpl", "AvgPool3dImpl"],
    "MaxPoolImpl": ["MaxPool1dImpl", "MaxPool2dImpl", "MaxPool3dImpl"],
    "LPPoolImpl": ["LPPool1dImpl", "LPPool2dImpl", "LPPool3dImpl"],
    "MaxUnpoolImpl": ["MaxUnpool1dImpl", "MaxUnpool2dImpl", "MaxUnpool3dImpl"],
    "ConvNdImpl": ["Conv1dImpl", "Conv2dImpl", "Conv3dImpl", "ConvTranspose1dImpl", "ConvTranspose2dImpl",
                   "ConvTranspose3dImpl"],
    "ConvTransposeNdImpl": ["ConvTranspose1dImpl", "ConvTranspose2dImpl", "ConvTranspose3dImpl"],
    "ConstantPadImpl": ["ConstantPad1dImpl", "ConstantPad2dImpl", "ConstantPad3dImpl"],
    "ReflectionPadImpl": ["ReflectionPad1dImpl", "ReflectionPad2dImpl", "ReflectionPad3dImpl"],
    "ReplicationPadImpl": ["ReplicationPad1dImpl", "ReplicationPad2dImpl", "ReplicationPad3dImpl"],
    "ZeroPadImpl": ["ZeroPad1dImpl", "ZeroPad2dImpl", "ZeroPad3dImpl"],
    "InstanceNormImpl": ["InstanceNorm1dImpl", "InstanceNorm2dImpl", "InstanceNorm3dImpl"],
    "BatchNormImplBase": ["BatchNorm1dImpl", "BatchNorm2dImpl", "BatchNorm3dImpl"],
    "NormImplBase": ["BatchNorm1dImpl", "BatchNorm2dImpl", "BatchNorm3dImpl", "InstanceNorm1dImpl",
                     "InstanceNorm2dImpl", "InstanceNorm3dImpl"],
    "Cloneable": ["Cloneable"],
}
OPERATORS = {"operator()": "call", "operator[]": "[]", "operator+=": "add_assign", "operator=": "assign",
             "operator*": "deref", "operator->": "get", "operator bool": "to_bool"}
CPU_ONLY = "CPU: forward of Ruby modules runs in the Ruby thread"
NOTES = {
    "torch::nn::AnyModuleHolder": "internal holder of AnyModule: mapped to the AnyModule method it implements",
    "torch::nn::AnyModulePlaceholder": "internal holder of AnyModule: mapped to the AnyModule method it implements",
    "torch::nn::AnyModuleHolder::CheckedGetter": "argument check of AnyModule#forward",
    "torch::nn::AnyModuleHolder::InvokeForward": "forward call of AnyModule#any_forward",
    "torch::nn::AnyValue": "Ruby value with type checks (get/try_get take a class)",
    "torch::nn::NamedAnyModule": "name and AnyModule; Sequential.new accepts an Array of them",
    "torch::nn::ModuleHolder": "Ruby holder of a module; templates take the module class as argument",
    "torch::nn::AnyModule": "Ruby holder keeping the module class; forward of Ruby arguments",
    "torch::nn::ASMoutput": "Struct output, loss",
    "torch::nn::SequentialImpl": "AnyModule entries: modules with one tensor input",
    "torch::nn::ModuleListImpl": "list of module handles",
    "torch::nn::ModuleDictImpl": "Hash, Array of pairs or ModuleDict as source",
}
AHOLDER = {"clone_module": "clone", "copy": "new", "forward": "any_forward", "ptr": "ptr"}


def rows(name):
    with (AUDIT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def ruby_methods():
    """Public methods of a plain Ruby object: Options fields with these names get a '_' suffix."""
    out = subprocess.run(["ruby", "-e", "puts Object.public_instance_methods"], capture_output=True, text=True,
                         check=True)
    return set(out.stdout.split())


def options_index():
    """C++ owner of an Options struct -> (Ruby class path, other specializations)."""
    index = {}
    for entry in json.loads((AUDIT / "nn-options.json").read_text(encoding="utf-8")):
        path = f"{N}::{entry['ruby']}"
        index.setdefault(entry["owner"], []).append(path)
    return index


def option_path(row, index, reserved):
    owner, name = row["cpp"].rsplit("::", 1)
    paths = index[owner]
    short = owner.rsplit("::", 1)[1]
    others = f"; also {', '.join(p.rsplit('::', 1)[1] for p in paths[1:])}" if len(paths) > 1 else ""
    if name.split("<")[0] == short:
        note = "String name" if "const char" in row["type"] else "typed C++ constructor; keywords set fields"
        if "enumtype" in row["type"]:
            note = "reduction Symbol"
        return f"{paths[0]}.new", "native", note + others
    method = f"{name}_" if name in reserved else name
    if "decltype(*this)" in row["type"] or "initializer_list" in row["type"]:
        return f"{paths[0]}##{method}", "native", "setter: one argument, returns self; name= sets too" + others
    return f"{paths[0]}##{method}", "native", "getter: copy of the C++ field" + others


def impl_path(row):
    owner, name = row["cpp"].rsplit("::", 1)
    short = owner.rsplit("::", 1)[1]
    classes = FAMILIES.get(short, [short])
    klass = f"{N}::{classes[0]}"
    note = NOTES.get(owner, "typed C++ call")
    if len(classes) > 1:
        note += "; class template: also " + ", ".join(classes[1:])
    base = name.split("<")[0]
    if base == short or base in ("NormImplBase",):
        return f"{klass}.new", "native", note + ("; options object or constructor fields" if "Options" in row["type"]
                                                 or "(" in row["type"] else "")
    if name in OPERATORS:
        return f"{klass}##{OPERATORS[name]}", "native", note
    if name == "generate_square_subsequent_mask":
        return f"{klass}.{name}", "native", note
    if short in ("ModuleListImpl", "SequentialImpl", "ModuleDictImpl") and name in ("begin", "end"):
        return f"{klass}##{name}", "adapter", "Enumerator over a snapshot of the module handles"
    if short in ("ParameterListImpl", "ParameterDictImpl") and name in ("begin", "end", "size", "is_empty", "extend",
                                                                          "keys", "values", "empty"):
        return f"{klass}##{name}", "adapter", "Ruby over named_parameters(false)"
    return f"{klass}##{name}", "native", note


def misc_path(row):
    cpp, kind = row["cpp"], row["type"]
    owner, name = cpp.rsplit("::", 1)
    short = owner.rsplit("::", 1)[1]
    if owner == "torch::nn::functional":
        if name == "smooth_l1_loss" and kind.count(",") == 3:
            return f"{FN}.smooth_l1_loss", "adapter", "fourth argument beta selects smooth_l1_loss_beta"
        note = "options object or keywords" if "FuncOptions" in kind else "typed C++ call"
        if name in ("multi_head_attention_forward",):
            note = "MultiheadAttentionForwardFuncOptions object"
        if name == "_interp_output_size":
            note = "closed_over_args as [input, size, scale_factor, recompute_scale_factor]"
        return f"{FN}.{name}", "native", note
    if owner == "torch::nn::init":
        return f"{N}::Init.{name}", "native", "typed C++ call"
    if owner == "torch::nn::utils":
        return f"{N}::Utils.{name}", "native", "Array of tensors for vector and initializer_list"
    if owner == "torch::nn::utils::rnn":
        return f"{N}::Utils::Rnn.{name}", "native", "typed C++ call"
    if owner == "torch::nn::utils::rnn::PackedSequence":
        path = ".new" if name == "PackedSequence" else f"##{name}"
        return f"{N}::Utils::Rnn::PackedSequence{path}", "native", "copy of the C++ PackedSequence"
    if owner == "torch::nn::modules::utils":
        return f"{N}::Modules::Utils.{name}", "native", "typed C++ call"
    if owner == "torch::nn::parallel":
        if name == "replicate":
            return f"{N}::Parallel.replicate", "native", "replicas share gradient edges (ReduceAdd), as in LibTorch"
        return f"{N}::Parallel.{name}", "adapter", CPU_ONLY + ("; several devices need CUDA (Scatter, Gather)"
                                                                if name == "data_parallel" else "")
    if owner == "torch::nn::functions::CrossMapLRN2d":
        return f"{N}::Functions::CrossMapLRN2d.apply", "native", \
            "Function::apply runs forward and records backward; reimplemented from v2.8.0 (symbols not exported)"
    if owner == "torch::nn":
        if name == "replicate_grad_edges":
            return f"{N}.replicate_grad_edges", "native", "friend template of Module, copied from data_parallel.h"
        if "ostream" in kind:
            return f"{N}::Module##to_s", "adapter", "pretty_print text"
        if name == "operator<<":
            return f"{R}::Serialize::OutputArchive##<<", "adapter", "Module#save(archive)"
        return f"{R}::Serialize::InputArchive##>>", "adapter", "Module#load(archive)"
    if short in ("AnyModuleHolder", "AnyModulePlaceholder", "CheckedGetter", "InvokeForward"):
        note = NOTES.get(owner, "")
        if short == "CheckedGetter":
            return f"{N}::AnyModule##forward", "adapter", note
        if short == "InvokeForward":
            return f"{N}::AnyModule##any_forward", "adapter", note
        target = AHOLDER.get(name, "new")
        return f"{N}::AnyModule{'.' if target == 'new' else '##'}{target}", "adapter", note
    if short in ("Embedding", "EmbeddingBag"):
        return f"{N}::{short}.from_pretrained", "native", "options object or keywords"
    note = NOTES.get(owner, "typed C++ call")
    klass = f"{N}::{short}"
    binding = "adapter" if short in ("AnyModule", "ModuleHolder", "AnyValue", "NamedAnyModule", "ASMoutput") \
        else "native"
    if name.split("<")[0] == short:
        return f"{klass}.new", binding, note
    if name.startswith("~"):
        return f"{klass}##close", binding, "destructor: " + note
    if name in OPERATORS:
        return f"{klass}##{OPERATORS[name]}", binding, note
    if short == "Module" and name in ("apply", "as"):
        return f"{klass}##{name}", "adapter", "Ruby block or class"
    if short == "Module" and name in ("save", "load"):
        return f"{klass}##{name}", "native", "archive object or path"
    return f"{klass}##{name}", binding, note


def binding(row, index, reserved):
    owner = row["cpp"].rsplit("::", 1)[0]
    short = owner.rsplit("::", 1)[1]
    if short.endswith("Options"):
        return option_path(row, index, reserved)
    if short.endswith("Impl") or short in FAMILIES:
        return impl_path(row)
    return misc_path(row)


def manifest():
    reserved = ruby_methods()
    index = options_index()
    entries = []
    for row in rows("scope.tsv"):
        if row["stage"] != "1.6" or row["status"] != "public":
            continue
        ruby, kind, note = binding(row, index, reserved)
        entries.append({"id": row["id"], "cpp": row["cpp"], "type": row["type"], "profiles": row["profiles"],
                        "ruby": ruby.replace("##", "#"), "binding": kind, "scope": note})
    with (AUDIT / "nn-implemented.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, ["id", "cpp", "type", "profiles", "ruby", "binding", "scope"],
                                delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(entries)
    with (AUDIT / "nn-open.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, ["id", "cpp", "type"], delimiter="\t", lineterminator="\n",
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(e for e in entries if e["ruby"] == "-")
    return entries


MODULES = {"RbTorchAI", "Nn", "Functional", "Init", "Utils", "Rnn", "Modules", "Parallel", "Functions", "Serialize"}


def write_doc(entries):
    grouped = defaultdict(lambda: defaultdict(list))
    for entry in entries:
        owner, separator, name = re.split(r"([.#])", entry["ruby"], maxsplit=1)
        grouped[(owner, separator == "#")][name].append(
            (f"{entry['cpp']}: {entry['type']}", f"{entry['binding']}: {entry['scope']}"))
    doc = ["# frozen_string_literal: true", "", "# Generated by tools/nn_api.py", "module RbTorchAI"]
    for (owner, instance), methods in sorted(grouped.items()):
        parts = owner.split("::")[1:]
        kind = "metody instancji" if instance else "metody modułu"
        doc += [""] if len(doc) > 4 else []
        for depth, part in enumerate(parts):
            if depth == len(parts) - 1:
                doc.append(f"{'  ' * (depth + 1)}# Sieci neuronowe 1.6 ({kind}).")
            doc.append(f"{'  ' * (depth + 1)}{'module' if part in MODULES else 'class'} {part}")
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
    (ROOT / "lib/rbtorch_ai/nn_api.rb").write_text("\n".join(doc) + "\n", encoding="utf-8")


if __name__ == "__main__":
    result = manifest()
    write_doc(result)
    print(f"nn-implemented.tsv: {len(result)} IDs", dict(Counter(e["binding"] for e in result)),
          "open:", sum(e["ruby"] == "-" for e in result))
