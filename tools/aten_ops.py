"""Bind 1.4 ATen declarations that call at::_ops through the dispatcher allowlist.

The declaration IDs come from the frozen 1.2 inventory (audit/scope.tsv).
Each ID keeps its full C++ type. Ruby names follow the C++ owner:
at::name -> RbTorchAI.name, at::Tensor::name -> RbTorchAI::Tensor#name,
at::symint::name -> RbTorchAI::Symint.name. The generator never accepts
an operator name from Ruby. It writes:

* audit/aten-implemented.tsv, -2 and -3 (500, 500 and 554 IDs in 1.4, minus audit/removed-*.tsv),
* audit/aten-implemented-10.tsv (2.4: dispatcher IDs added or changed by a LibTorch upgrade),
* ext/rbtorch_ai/aten_ops.inc (dispatcher allowlist),
* lib/rbtorch_ai/aten_ops.rb (RDoc with schemas from ATen/ops/*_ops.h).

Run from the repository root with LIBTORCH set to the pinned LibTorch (LIBTORCH_VERSION).
"""
import csv
import os
import re
from collections import defaultdict
from pathlib import Path

import libtorch

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "audit"
BATCHES = (("aten-implemented.tsv", 500), ("aten-implemented-2.tsv", 500), ("aten-implemented-3.tsv", 554))
UPGRADE = "aten-implemented-10.tsv"
OWNERS = {"module": 0, "tensor": 1, "symint": 2}
SCHEMA = re.compile(r'struct TORCH_API \w+ \{.*? name = "(.*?)";.*? overload_name = "(.*?)";'
                    r'.*? schema_str = "(.*?)";', re.S)


def rows(name):
    with (AUDIT / name).open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def declarations():
    """Public 1.4 IDs without a Ruby candidate that have a dispatcher schema."""
    found = [r for r in rows("scope.tsv") if r["stage"] == "1.4" and r["status"] == "public"
             and r["ruby_candidate"] == "-" and r["schema"] != "-"]
    return sorted(found, key=lambda r: (r["header"], int(r["line"]), r["id"]))


def receivers():
    return {(r["cpp"], r["type"]): int(r["receiver"]) for r in rows("tensor_overloads.tsv")}


def binding(row, positions):
    cpp = row["cpp"]
    name = cpp.rsplit("::", 1)[1]
    if cpp.startswith("at::Tensor::"):
        return "tensor", f"RbTorchAI::Tensor#{name}", positions[(cpp, row["type"])]
    if cpp.startswith("at::symint::"):
        return "symint", f"RbTorchAI::Symint.{name}", -1
    if cpp.count("::") != 1:
        raise ValueError(f"Unexpected owner {cpp}")
    return "module", f"RbTorchAI.{name}", -1


def scope(row, owner):
    notes = []
    if row["template"] == "1":
        notes.append("int64_t and c10::SymInt specializations share Integer arguments")
    elif "Sym" in row["type"]:
        notes.append("SymInt arguments accept Integer or RbTorchAI::C10::SymInt")
    if "TensorOptions" in row["type"]:
        notes.append("TensorOptions expanded to dtype, layout, device and pin_memory")
    if owner == "tensor":
        notes.append("receiver from TensorBody.h")
    if not notes:
        notes.append("dispatcher call with schema arguments")
    return "; ".join(notes)


def manifest():
    positions = receivers()
    entries = []
    for row in declarations():
        owner, ruby, _ = binding(row, positions)
        entries.append({"id": row["id"], "cpp": row["cpp"], "type": row["type"], "ruby": ruby,
                        "binding": "native", "scope": f"{row['schema']}; {scope(row, owner)}"})
    gone = libtorch.removed(("removed", "changed"))
    by_id = {e["id"]: e for e in entries}
    # Batches keep their 1.4 membership (IDs removed by a newer LibTorch drop out, IDs changed by it
    # come back under the new ID); every other dispatcher ID goes to the upgrade batch.
    batches = {filename: [r["id"] for r in rows(filename)] for filename, _ in BATCHES}
    upgrade = [r["id"] for r in rows(UPGRADE)] if (AUDIT / UPGRADE).is_file() else []
    listed = {uid for ids in batches.values() for uid in ids} | set(upgrade)
    unknown = listed - by_id.keys() - gone
    if unknown:
        raise ValueError(f"Batch IDs without a dispatcher declaration: {sorted(unknown)[:5]}")
    batches[UPGRADE] = [uid for uid in upgrade if uid in by_id] + [e["id"] for e in entries if e["id"] not in listed]
    for filename, ids in batches.items():
        kept = [by_id[uid] for uid in ids if uid in by_id]
        with (AUDIT / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, entries[0].keys(), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(kept)
    return entries


def schemas():
    folder = Path(os.environ["LIBTORCH"]) / "include/ATen/ops"
    found = {}
    for path in folder.glob("*_ops.h"):
        for name, overload, text in SCHEMA.findall(path.read_text(encoding="utf-8")):
            found[(name, overload)] = text
    return found


def specs():
    positions = receivers()
    table = {}
    for row in declarations():
        owner, ruby, receiver = binding(row, positions)
        op, _, overload = row["schema"].partition(".")
        key = (owner, ruby.split("#")[-1].split(".")[-1], op, overload, receiver)
        table[key] = table.get(key, False) or "TensorOptions" in row["type"]
    return table


def write_include(table):
    lines = ["// Generated by tools/aten_ops.py from audit/scope.tsv. Do not edit."]
    for (owner, name, op, overload, receiver), factory in sorted(table.items()):
        flag = "true" if factory else "false"
        lines.append(f'{{{OWNERS[owner]}, "{name}", "{op}", "{overload}", {receiver}, {flag}}},')
    (ROOT / "ext/rbtorch_ai/aten_ops.inc").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_rdoc(table, texts):
    groups = defaultdict(lambda: defaultdict(list))
    for owner, name, op, overload, _ in sorted(table):
        groups[owner][name].append(texts[(op, overload)])
    lines = ["# frozen_string_literal: true", "", "# Generated by tools/aten_ops.py", "module RbTorchAI"]

    def emit(indent, tag, methods):
        for index, (name, variants) in enumerate(sorted(methods.items())):
            if index:
                lines.append("")
            lines.extend([f"{indent}##", f"{indent}# :{tag}: {name}", f"{indent}#"])
            lines.extend(f"{indent}#   {text}" for text in dict.fromkeys(variants))

    emit("  ", "singleton-method", groups["module"])
    lines.extend(["", "  # Metody instancji ATen dodane w 1.4.", "  class Tensor"])
    emit("    ", "method", groups["tensor"])
    lines.extend(["  end", "", "  # Szablony at::symint dla int64_t i c10::SymInt.", "  module Symint"])
    emit("    ", "singleton-method", groups["symint"])
    lines.extend(["  end", "end"])
    (ROOT / "lib/rbtorch_ai/aten_ops.rb").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    manifest()
    entries = specs()
    write_include(entries)
    write_rdoc(entries, schemas())
