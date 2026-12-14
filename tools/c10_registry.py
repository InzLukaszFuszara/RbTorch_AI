"""Generate RDoc and overload mappings from the registered C++ method groups."""
import re
from collections import defaultdict

from c10_coverage import AUDIT, rows

ROOT = AUDIT.parent
CLASSES = {"Sym": "Symbol", "Alias": "AliasInfo", "Name": "OperatorName", "Arg": "Argument",
           "Schema": "FunctionSchema", "Lookup": "OperatorHandle", "Dispatcher": "Dispatcher"}
NOTES = {
    "Symbol": "Symbol c10 z przestrzenią nazw. Identyfikator liczbowy jest lokalny dla procesu.",
    "OperatorHandle": "Przy każdym odczycie ponownie wyszukuje operator według nazwy i przeciążenia.",
    "FunctionSchema": "Kopia schematu. Zmiana przestrzeni nazw nie modyfikuje zarejestrowanego operatora.",
    "Argument": "Kopia argumentu. Brak wartości domyślnej daje nil, jawne None daje IValue.",
    "AliasInfo": "Zbiory aliasów przed operacją i po niej. Kolejność elementów jest nieokreślona.",
    "OperatorName": "Para nazwy operatora i nazwy przeciążenia. Pusty napis oznacza domyślne przeciążenie.",
    "Dispatcher": "Rejestr LibTorch dostępny przez singleton. Brak schematu daje nil w find_schema.",
}


def key(owner, func):
    if func == owner:
        return "new"
    if func == "operator unsigned int":
        return "to_i"
    return re.sub(r"(?<!^)([A-Z])", r"_\1", func).lower()


def inventory():
    result = defaultdict(list)
    for row in rows("scope.tsv"):
        if row["stage"] != "1.3" or row["status"] != "public":
            continue
        scope, _, func = row["cpp"].rpartition("::")
        owner = scope.removeprefix("c10::")
        if owner not in CLASSES.values():
            continue
        signature = row["type"]
        if func == "Argument" and ("&&" in signature or "TypePtr, TypePtr" in signature):
            continue
        if func == "AliasInfo" and "bool" in signature:
            continue
        if func == "is_mutable" and "SchemaArgument" in signature:
            continue
        result[owner, key(owner, func)].append(row)
    return result


def generate():
    data = inventory()
    table = ["id\tcpp\truby"]
    docs = ["# frozen_string_literal: true", "", "# Generowane przez tools/c10_registry.py.",
            "module RbTorchAI", "  module C10"]
    source = (ROOT / "ext/rbtorch_ai/registry.cpp").read_text()
    groups = re.findall(r"^    (GROUP|STATIC)\((\w+), ([^;]+)\);", source, re.M)
    for tag, owner in CLASSES.items():
        docs.extend([f"    # {NOTES[owner]}", f"    class {owner}"])
        for kind, target, body in groups:
            if target != tag:
                continue
            prefix, sep = ("singleton-method", ".") if kind == "STATIC" else ("method", "#")
            for name in re.findall(r'"(\w+)"', body):
                matches = data[owner, name]
                if not matches:
                    raise ValueError((owner, name))
                for row in matches:
                    table.append(f'{row["id"]}\t{row["cpp"]}\tRbTorchAI::C10::{owner}{sep}{name}')
                docs.extend(["      ##", f"      # :{prefix}: {name}", "      #",
                             f'      # Odpowiednik {matches[0]["cpp"]}.', ""])
        docs[-1:] = ["    end", ""]
    docs[-1:] = ["  end", "end"]
    (AUDIT / "registry.tsv").write_text("\n".join(table) + "\n", encoding="utf-8")
    (ROOT / "lib/rbtorch_ai/registry.rb").write_text("\n".join(docs) + "\n", encoding="utf-8")


if __name__ == "__main__":
    generate()
