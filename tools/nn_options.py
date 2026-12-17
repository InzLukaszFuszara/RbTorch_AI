"""Native torch::nn Options classes of stage 1.6 (ext/rbtorch_ai/nn_options.inc).

Every Options or FuncOptions struct of audit/scope.tsv (stage 1.6) gets a Ruby class that owns
the C++ object. Class templates (ConvOptions<D>, AdaptiveAvgPoolOptions<output_size_t>, ...) get
one Ruby class per specialization named by the typedefs of the LibTorch headers
(Conv1dOptions = ConvOptions<1>). Typedefs of the same type become Ruby constant aliases
(BatchNorm1dOptions = BatchNormOptions, Functional::ReLUFuncOptions = ReLUOptions).

Constructors use the parameter types of the scope declarations; fields use decltype of
the getter, so LibTorch owns the types and the defaults.

Usage: LIBTORCH=... python3 -B tools/nn_options.py
"""
import csv
import json
import os
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HEADERS = Path(os.environ.get("LIBTORCH", "")) / "include/torch/csrc/api/include/torch/nn/options"
USING = re.compile(r"using\s+(\w+Options)\s*=\s*([^;]+);", re.S)


def scope_rows():
    with (ROOT / "audit/scope.tsv").open(encoding="utf-8", newline="") as stream:
        return [row for row in csv.DictReader(stream, delimiter="\t")
                if row["stage"] == "1.6" and row["status"] != "removed"]


def owner_of(cpp):
    owner, name = cpp.rsplit("::", 1)
    return owner, name


def option_families(rows):
    """C++ owner -> {'ctors': [types], 'fields': [names], 'template': bool, 'params': [...]}."""
    families = defaultdict(lambda: {"ctors": [], "fields": [], "template": False, "extra": []})
    for row in rows:
        owner, name = owner_of(row["cpp"])
        short = owner.rsplit("::", 1)[1]
        if not short.endswith("Options"):
            continue
        family = families[owner]
        family["template"] = family["template"] or row["template"] == "1"
        base = name.split("<")[0]
        if base == short:
            family["ctors"].append(row["type"])
        elif row["type"].endswith("noexcept") and row["type"].startswith("const ") and "() const" in row["type"]:
            family["fields"].append((int(row["line"]), name))
        elif "decltype(*this)" not in row["type"] and not row["type"].endswith("() noexcept"):
            family["extra"].append((name, row["type"]))
    return families


def header_usings():
    """[(namespace, alias, target)] from the option headers."""
    result = []
    for path in sorted(HEADERS.glob("*.h")):
        text = re.sub(r"//[^\n]*", "", path.read_text(encoding="utf-8"))
        depth = []
        position = 0
        for match in re.finditer(r"namespace\s+functional\s*\{|\{|\}|" + USING.pattern, text, re.S):
            token = match.group(0)
            if token.startswith("namespace"):
                depth.append("functional")
            elif token == "{":
                depth.append("")
            elif token == "}":
                if depth:
                    depth.pop()
            else:
                namespace = "torch::nn::functional" if "functional" in depth else "torch::nn"
                result.append((namespace, match.group(1), " ".join(match.group(2).split())))
            position = match.end()
    return result


def qualify(name, namespace):
    """Fully qualified C++ name of a typedef target written in the given namespace."""
    base = name.split("<")[0]
    if base.startswith("torch::"):
        return name
    if namespace.endswith("functional") and (base.endswith("FuncOptions") or base in FUNCTIONAL_LOCAL):
        return f"torch::nn::functional::{name}"
    return f"torch::nn::{name}"


FUNCTIONAL_LOCAL = set()


def classes(rows):
    families = option_families(rows)
    for owner in families:
        if owner.startswith("torch::nn::functional::"):
            FUNCTIONAL_LOCAL.add(owner.rsplit("::", 1)[1])
    usings = header_usings()
    # C++ type (qualified) -> list of (ruby owner, ruby name)
    concrete = {}
    names = defaultdict(list)
    for namespace, alias, target in usings:
        qualified = qualify(target, namespace)
        names[qualified].append((namespace, alias))
    entries = []
    for family in families.values():
        family["fields"] = [name for _, name in sorted(set(family["fields"]))]
    for owner, family in sorted(families.items()):
        short = owner.rsplit("::", 1)[1]
        if family["template"]:
            for cpp_type, aliases in sorted(names.items()):
                if cpp_type.split("<")[0] != owner:
                    continue
                argument = cpp_type[cpp_type.index("<") + 1:-1].strip()
                canonical = sorted(aliases, key=lambda item: (item[0] != owner.rsplit("::", 1)[0], item[1]))
                entries.append({"owner": owner, "cpp": cpp_type, "argument": argument,
                                "namespace": canonical[0][0], "name": canonical[0][1],
                                "aliases": canonical[1:], "family": family})
        else:
            namespace = owner.rsplit("::", 1)[0]
            entries.append({"owner": owner, "cpp": owner, "argument": None, "namespace": namespace,
                            "name": short, "aliases": names.get(owner, []), "family": family})
    # Aliases of concrete typedefs (AdaptiveAvgPool1dFuncOptions = AdaptiveAvgPool1dOptions).
    by_name = {(e["namespace"], e["name"]): e for e in entries}
    for namespace, alias, target in usings:
        if "<" in target:
            continue
        key = (namespace, target) if (namespace, target) in by_name else ("torch::nn", target)
        entry = by_name.get(key)
        if entry and (namespace, alias) not in entry["aliases"] and (namespace, alias) != key:
            entry["aliases"].append((namespace, alias))
    return entries


def substitute(text, entry):
    if entry["argument"] is None:
        return text
    argument = entry["argument"]
    if argument.isdigit():
        text = re.sub(r"\bD\b", argument, text)
    else:
        text = re.sub(r"\boutput_size_t\b", argument, text)
    return text


ENUM = re.compile(r"^torch::enumtype::k(\w+)$")
SIMPLE = {"int64_t": "int64_t", "double": "double", "bool": "bool", "std::string": "std::string",
          "std::vector<int64_t>": "std::vector<int64_t>", "Tensor": "at::Tensor"}


def parameter(text, entry, index):
    text = substitute(text.strip(), entry)
    text = re.sub(r"^const\s+(.*?)\s*&$", r"\1", text)
    if text == "const char *":
        return None
    if ENUM.match(text):
        return f"enum_arg<{text}>(v[{index}])"
    if text.endswith("Options"):
        return f"unbox<torch::nn::{text}>(v[{index}])"
    if text in SIMPLE:
        return f"Read<{SIMPLE[text]}>::get(v[{index}])"
    if text.endswith("_t"):
        return f"Read<O::{text}>::get(v[{index}])"
    if text.startswith("ExpandingArray"):
        return f"Read<{text}>::get(v[{index}])"
    return f"Read<torch::nn::{text}>::get(v[{index}])"


def constructors(entry):
    lines = []
    for signature in entry["family"]["ctors"]:
        inner = signature[signature.index("(") + 1:signature.rindex(")")].strip()
        params = [p for p in split_params(inner)] if inner else []
        args = [parameter(p, entry, i) for i, p in enumerate(params)]
        if any(arg is None for arg in args):
            continue
        lines.append(f"    CTOR({len(args)}, {', '.join(args) if args else ''});")
    return lines


def split_params(text):
    depth, start, parts = 0, 0, []
    for i, char in enumerate(text):
        if char in "<(":
            depth += 1
        elif char in ">)":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return [p.strip() for p in parts]


def ruby_owner(namespace):
    return "functional" if namespace.endswith("functional") else "nn"


def render(entries):
    out = ["// Generated by tools/nn_options.py from audit/scope.tsv and the LibTorch option headers."]
    for entry in entries:
        out.append("{")
        out.append(f"    using O = {entry['cpp']};")
        out.append(f"    auto& spec = define<O>(\"{entry['name']}\", {ruby_owner(entry['namespace'])});")
        out.extend(constructors(entry))
        for field in sorted(set(entry["family"]["fields"]), key=entry["family"]["fields"].index):
            out.append(f"    FIELD({field});")
        for namespace, alias in entry["aliases"]:
            out.append(f"    alias(spec, \"{alias}\", {ruby_owner(namespace)});")
        out.append("}")
    return "\n".join(out) + "\n"


def main():
    entries = classes(scope_rows())
    (ROOT / "ext/rbtorch_ai/nn_options.inc").write_text(render(entries), encoding="utf-8")
    summary = [{"owner": e["owner"], "cpp": e["cpp"], "ruby": ("Functional::" if ruby_owner(e["namespace"]) == "functional" else "") + e["name"],
                "aliases": [("Functional::" if ruby_owner(n) == "functional" else "") + a for n, a in e["aliases"]],
                "fields": e["family"]["fields"]} for e in entries]
    (ROOT / "audit/nn-options.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(f"nn_options.inc: {len(entries)} classes, {sum(len(e['aliases']) for e in entries)} aliases")


if __name__ == "__main__":
    main()
