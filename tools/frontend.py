"""Generate Ruby forwarding methods and RDoc from the pinned Clang inventory."""
import csv
from collections import defaultdict
from pathlib import Path

import libtorch


def rows(filename):
    with open("audit/" + filename) as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def render(tree, level=1):
    pad = "  " * level
    for name, children in tree.items():
        if name == "_":
            continue
        kind = "class" if name in {"Storage", "Tensor", "PackedSequence", "Generator"} else "module"
        yield f"{pad}# Interfejs {name} w LibTorch."
        yield f"{pad}{kind} {name}"
        for method, sep, cpp in children.get("_", []):
            tag = "singleton-method" if sep == "." else "method"
            yield f"{pad}  ##"
            yield f"{pad}  # :{tag}: {method}"
            yield f"{pad}  #"
            yield f"{pad}  # Odpowiednik {cpp}."
            for signature in sorted(types[cpp]):
                yield f"{pad}  #   {signature}"
            yield ""
        for line in render(children, level + 1):
            yield line
        yield f"{pad}end"
        yield ""


if __name__ == "__main__":
    types = defaultdict(set)
    for row in rows(libtorch.inventory().name):
        types[row["cpp"]].add(row["type"])
    tree = {}
    code = ["# frozen_string_literal: true", "", "# Wygenerowano przez tools/frontend.py.",
            "module RbTorchAI"]
    for row in rows("bindings.tsv"):
        cpp, ruby = row["cpp"], row["ruby"]
        if not types[cpp]:
            raise ValueError(f"Unknown declaration: {cpp}")
        sep = "#" if "#" in ruby else "."
        path, method = ruby.split(sep)
        if path == "RbTorchAI::Generator":
            path = "RbTorchAI::Stable::Generator"
            if method == "device":
                continue
        node = tree
        for key in path.split("::")[1:]:
            node = node.setdefault(key, {})
        node.setdefault("_", []).append((method, sep, cpp))
    for group in ("Fft", "Special"):
        code.extend([f"  # Funkcje torch::{group.lower()}.", f"  module {group}"])
        for method, _, _ in tree[group]["_"]:
            code.extend([f"    # Odpowiednik torch::{group.lower()}::{method}.",
                         f"    def self.{method}(...)",
                         f"      RbTorchAI.{group.lower()}_{method}(...)",
                         "    end", ""])
        code[-1] = "  end"
        code.append("")
    code[-1] = "end"
    doc = ["# frozen_string_literal: true", "", "# Sygnatury C++ generowane przez tools/frontend.py.",
           "# rubocop:disable Lint/EmptyClass",
           "# Metody natywne i ich odpowiedniki w LibTorch.", "module RbTorchAI", *render(tree)]
    doc[-1] = "end"
    doc = [line for n, line in enumerate(doc) if line or doc[n + 1].strip() != "end"]
    doc.append("# rubocop:enable Lint/EmptyClass")
    for filename, lines in [("frontend", code), ("frontend_api", doc)]:
        Path("lib/rbtorch_ai", filename + ".rb").write_text("\n".join(lines) + "\n")
