"""Manifest of the 1.7 bindings: torch::optim and torch::data (audit/training-implemented.tsv,
IDs without a path in audit/training-open.tsv) and the RDoc of every path
(lib/rbtorch_ai/training_api.rb, not loaded at run time).

Every public declaration of stage 1.7 in audit/scope.tsv gets exactly one Ruby path.
native = the call reaches the C++ object of LibTorch (ext/rbtorch_ai/training.cpp);
adapter = Ruby implementation with the semantics of the header (data pipeline in Ruby threads).
Options and ParamState classes come from tools/optim_options.py (audit/optim-options.json).
test/training_api_test.rb checks that each path exists and compares behaviour with LibTorch
(tools/training_reference.cpp).

Usage: python3 -B tools/training_api.py  (after tools/optim_options.py; prints counts)
"""
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIT = ROOT / "audit"
R = "RbTorchAI"
O = f"{R}::Optim"
D = f"{R}::Data"
DS = f"{D}::Datasets"
S = f"{D}::Samplers"
TR = f"{D}::Transforms"
ALGORITHMS = {"Adagrad", "Adam", "AdamW", "LBFGS", "RMSprop", "SGD"}
NATIVE_SAMPLERS = {"RandomSampler", "SequentialSampler", "StreamSampler", "DistributedRandomSampler",
                   "DistributedSequentialSampler", "DistributedSampler", "Sampler"}
OPERATORS = {"operator*": "deref", "operator->": "get", "operator++": "increment", "operator==": "==",
             "operator!=": "!=", "operator()": "call", "operator=": "assign"}
RUBY_THREADS = "Ruby implementation; batches are read in Ruby threads"


def rows(name):
    with (AUDIT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def typed_classes():
    return {entry["name"]: entry for entry in json.loads((AUDIT / "optim-options.json").read_text(encoding="utf-8"))}


def split(cpp):
    owner, name = cpp.rsplit("::", 1)
    return owner, owner.rsplit("::", 1)[1], name


def member(klass, name, kind, note):
    base = name.split("<")[0]
    short = klass.rsplit("::", 1)[1]
    if base == short:
        return f"{klass}.new", kind, note
    if name.startswith("~"):
        return f"{klass}##close", kind, "destructor: releases the Ruby reference; " + note
    if name in OPERATORS:
        return f"{klass}##{OPERATORS[name]}", kind, note
    return f"{klass}##{name}", kind, note


def typed_path(row, entry):
    _, short, name = split(row["cpp"])
    klass = f"{O}::{short}"
    if name == short:
        return f"{klass}.new", "native", "typed C++ constructor; keywords set fields" + \
            ("" if entry["kind"] == "ParamState" else "; lr nil = C++ default")
    if name in ("get_lr", "set_lr"):
        return f"{klass}##{name}", "native", "virtual call on the C++ object"
    if name == "serialize":
        return f"{klass}##serialize", "native", "InputArchive reads, OutputArchive writes (or file path)"
    if "decltype(*this)" in row["type"]:
        return f"{klass}##{name}", "native", "setter: one argument, returns self; name= sets too"
    return f"{klass}##{name}", "native", "getter: value of the C++ field (Tensor shares storage)"


def optim_path(row, typed):
    cpp, kind = row["cpp"], row["type"]
    owner, short, name = split(cpp)
    if short in typed:
        return typed_path(row, typed[short])
    if owner == "torch::optim":
        if name in ("deque_to_list", "list_to_deque"):
            return f"{O}.{name}", "adapter", "Array <-> RbTorchAI::C10::List of tensors"
        if name == "operator<<":
            return f"{R}::Serialize::OutputArchive##<<", "adapter", "Optimizer#save(archive)"
        if name == "operator>>":
            return f"{R}::Serialize::InputArchive##>>", "adapter", "Optimizer#load(archive)"
        if "Optimizer &" in kind:
            return f"{O}.serialize", "adapter", "serialize(archive, optimizer): Optimizer#save/load(archive)"
        note = "copied from torch/csrc/api/src/optim/serialize.cpp v2.8.0 (symbol not exported)"
        if "BufferContainer" in kind:
            note = "header template with std::vector<Tensor>; [:buffers, tensors] or :buffers"
        elif "vector<int64_t>" in kind:
            note += "; [:int64_list, values] or :int64_list"
        else:
            note += "; Integer value or Integer as the type"
        return f"{O}.serialize", "native", note
    klass = f"{O}::{short}"
    if short in ALGORITHMS:
        notes = {"step": "block = LossClosure (required by LBFGS)", "save": "Serialize::OutputArchive or path",
                 "load": "Serialize::InputArchive or path"}
        if name == short:
            return f"{klass}.new", "native", "Array of tensors or OptimizerParamGroup; options object, lr or field keywords"
        return f"{klass}##{name}", "native", notes[name]
    if short == "LRScheduler":
        return member(klass, name, "native", "Ruby subclass defines get_lrs (C++ LRScheduler subclass calls it)")
    if short in ("StepLR", "ReduceLROnPlateauScheduler"):
        return member(klass, name, "native", "typed C++ call")
    if short == "OptimizerParamGroup":
        return member(klass, name, "adapter", "Ruby group; options are copied to C++ by the optimizer "
                                              "(set_options on param_groups updates LibTorch)")
    if short == "Optimizer":
        if name == "Optimizer":
            return f"{klass}.new", "native", "base constructor called by SGD, Adam, ... (abstract in C++)"
        if name in ("operator=",):
            return f"{klass}##assign", "adapter", "moves the C++ handle of an optimizer of the same class"
        notes = {"state": "Hash parameter -> typed state view (AdamParamState, ...)",
                 "defaults": "typed options view", "param_groups": "groups with typed options views",
                 "save": "Serialize::OutputArchive or path", "load": "Serialize::InputArchive or path"}
        return member(klass, name, "native", notes.get(name, "typed C++ call"))
    if short in ("OptimizerOptions", "OptimizerParamState"):
        note = "copy of the C++ object" if name in ("operator=", "clone") or name == short else "virtual call"
        return member(klass, name, "native", note)
    raise KeyError(cpp)


def data_path(row):
    cpp, kind = row["cpp"], row["type"]
    owner, short, name = split(cpp)
    if owner == "torch::data":
        if name == "make_data_loader":
            return f"{D}.make_data_loader", "adapter", "StatelessDataLoader with sampler (class or object), " \
                                                      "StatefulDataLoader for StatefulDataset"
        raise KeyError(cpp)
    if owner == "torch::data::datasets":
        if name == "make_shared_dataset":
            return f"{DS}.make_shared_dataset", "adapter", "class and constructor arguments"
        if name == "map":
            return f"{DS}.map", "adapter", "MapDataset.new"
        if name == "operator<<":
            return f"{R}::Serialize::OutputArchive##<<", "adapter", "StatefulDataset#save(archive)"
        return f"{R}::Serialize::InputArchive##>>", "adapter", "StatefulDataset#load(archive)"
    if owner == "torch::data::samplers":
        if name == "operator<<":
            return f"{R}::Serialize::OutputArchive##<<", "adapter", "Sampler#save(archive)"
        return f"{R}::Serialize::InputArchive##>>", "adapter", "Sampler#load(archive)"
    if short == "Example":
        if "void>" in name:
            return f"{D}::TensorExample.new", "adapter", "Struct data (Example<Tensor, NoTarget>)"
        if name.startswith("operator"):
            return f"{D}::TensorExample##data", "adapter", "conversion to Data&"
        return f"{D}::Example.new", "adapter", "Struct data, target"
    if short == "WorkerException":
        if name == "what":
            return f"{D}::WorkerException##message", "adapter", "what() text"
        return f"{D}::WorkerException.new", "adapter", "StandardError with original_exception"
    if ".samplers::" in cpp or "::samplers::" in owner:
        klass = f"{S}::{short}"
        if short in NATIVE_SAMPLERS:
            note = "Serialize archive or path" if name in ("save", "load") else "typed C++ call"
            if short == "DistributedSampler" and name.startswith("DistributedSampler"):
                note = "abstract in C++: constructed through DistributedRandomSampler or DistributedSequentialSampler"
            return member(klass, name, "native", note)
        if short == "BatchSize":
            if name.startswith("operator unsigned long long"):
                return f"{klass}##to_int", "adapter", "implicit conversion to size_t"
            if name.startswith("operator unsigned long"):
                return f"{klass}##to_i", "adapter", "conversion to size_t"
            return member(klass, name, "adapter", "Comparable with Integer; returned by StreamSampler#next")
        if short == "CustomBatchRequest":
            if name == "CustomBatchRequest" and "&" in kind:
                return f"{klass}##dup", "adapter", "copy or move of a Ruby request"
            return member(klass, name, "adapter", "abstract: subclass defines size")
        raise KeyError(cpp)
    if "::transforms::" in owner:
        klass = f"{TR}::{short}"
        if short == "Normalize":
            return member(klass, name, "native", "typed C++ call")
        if short == "Stack":
            return f"{klass}##apply_batch", "native", "torch::stack in LibTorch; Example or TensorExample batch"
        return member(klass, name, "adapter", "Ruby block or subclass")
    if "::datasets::" in owner:
        klass = f"{DS}::{short}"
        if short == "TensorDataset":
            return member(klass, name, "native", "C++ TensorDataset (Array of tensors is stacked)")
        if short == "MNIST":
            kind_ = "adapter" if name == "get" else "native"
            return member(klass, name, kind_, "Example of images and targets rows" if name == "get" else "typed C++ call")
        if short == "SharedBatchDataset" and name == "SharedBatchDataset":
            return f"{klass}.new", "adapter", "shared Ruby reference"
        notes = {"ChunkDataset": "preloader_count Ruby threads, cache_size and cross_chunk_shuffle_count as in C++",
                 "ChunkDatasetOptions": "values checked as in the C++ constructor"}
        if short == "ChunkDatasetOptions" and name != short:
            note = "setter: returns self; name= sets too" if "decltype(*this)" in kind else "getter"
            return f"{klass}##{name}", "adapter", note
        return member(klass, name, "adapter", notes.get(short, "Ruby subclass or Ruby implementation"))
    klass = f"{D}::{short}"
    if short == "DataLoaderOptions" and name != short:
        note = "setter: returns self; name= sets too" if "decltype(*this)" in kind else "getter"
        return f"{klass}##{name}", "adapter", note
    if short == "FullDataLoaderOptions":
        return f"{klass}.new", "adapter", "max_jobs defaults to 2 * workers; returned by DataLoaderBase#options"
    return member(klass, name, "adapter", RUBY_THREADS)


def manifest():
    typed = typed_classes()
    entries = []
    for row in rows("scope.tsv"):
        if row["stage"] != "1.7" or row["status"] != "public":
            continue
        if row["cpp"].startswith("torch::optim::"):
            ruby, kind, note = optim_path(row, typed)
        else:
            ruby, kind, note = data_path(row)
        entries.append({"id": row["id"], "cpp": row["cpp"], "type": row["type"], "profiles": row["profiles"],
                        "ruby": ruby.replace("##", "#"), "binding": kind, "scope": note})
    fields = ["id", "cpp", "type", "profiles", "ruby", "binding", "scope"]
    with (AUDIT / "training-implemented.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(entries)
    with (AUDIT / "training-open.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, ["id", "cpp", "type"], delimiter="\t", lineterminator="\n",
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(e for e in entries if e["ruby"] == "-")
    return entries


MODULES = {"RbTorchAI", "Optim", "Data", "Datasets", "Samplers", "Transforms", "Serialize"}


def write_doc(entries):
    grouped = defaultdict(lambda: defaultdict(list))
    for entry in entries:
        owner, separator, name = re.split(r"([.#])", entry["ruby"], maxsplit=1)
        grouped[(owner, separator == "#")][name].append(
            (f"{entry['cpp']}: {entry['type']}", f"{entry['binding']}: {entry['scope']}"))
    doc = ["# frozen_string_literal: true", "", "# Generated by tools/training_api.py", "module RbTorchAI"]
    for (owner, instance), methods in sorted(grouped.items()):
        parts = owner.split("::")[1:]
        kind = "metody instancji" if instance else "metody modułu"
        doc += [""] if len(doc) > 4 else []
        for depth, part in enumerate(parts):
            if depth == len(parts) - 1:
                doc.append(f"{'  ' * (depth + 1)}# Trening i dane 1.7 ({kind}).")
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
    (ROOT / "lib/rbtorch_ai/training_api.rb").write_text("\n".join(doc) + "\n", encoding="utf-8")


if __name__ == "__main__":
    result = manifest()
    write_doc(result)
    print(f"training-implemented.tsv: {len(result)} IDs", dict(Counter(e["binding"] for e in result)),
          "open:", sum(e["ruby"] == "-" for e in result))
