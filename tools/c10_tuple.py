"""Map supported tuple, string and IValue overloads to Ruby and generate RDoc."""
from c10_coverage import AUDIT, rows

METHODS = {
    "TupleElements": ("ivalue::TupleElements", {
        ".new": "TupleElements", "size": "size", "empty": "empty", "at": "at",
        "[]": "operator[]", "back": "back", "vec": "vec", "hash": "hash", "set_contents": "setContents",
    }),
    "Tuple": ("ivalue::Tuple", {".create_named": "createNamed"}),
    "ConstantString": ("ivalue::ConstantString", {
        ".create": "create", "string": "string", "string_view": "string_view",
        "to_s": "operator const std::basic_string<char> &",
    }),
    "SymInt": ("SymInt", {"add!": "operator+=", "mul!": "operator*=", "div!": "operator/="}),
    "IValue": ("IValue", {
        ".uninitialized": "uninitialized", "get_sub_values": "getSubValues", "repr": "repr",
        "elements": "ivalue::Tuple::elements", "tuple_size": "ivalue::Tuple::size",
    }),
}
NOTES = {
    "TupleElements": "Kopia elementów. Metody at, back oraz vec zachowują opakowanie IValue.",
    "Tuple": "create_named przyjmuje tablicę lub TupleElements oraz TupleType. Zwraca IValue.",
    "ConstantString": "Stały napis LibTorch. Odczyt zwraca kopię danych w Ruby.",
    "SymInt": "Operacje modyfikują odbiorcę i przyjmują drugi SymInt.",
    "IValue": "elements i tuple_size wymagają krotki. repr stosuje domyślne formatowanie LibTorch.",
}


def supported(signature):
    return not any(x in signature for x in (
        "initializer_list", "ArrayRef", "TupleElements &&", "() &&", "const char *", "std::string_view)",
    ))


def generate():
    data = [r for r in rows("scope.tsv") if r["stage"] == "1.3" and r["status"] == "public"]
    table = ["id\tcpp\truby"]
    docs = ["# frozen_string_literal: true", "", "# Generowane przez tools/c10_tuple.py.",
            "module RbTorchAI", "  module C10"]
    for klass, (owner, names) in METHODS.items():
        docs.extend([f"    # {NOTES[klass]}", f"    class {klass}"])
        for method, func in names.items():
            cpp = "c10::" + (func if func.startswith("ivalue::") else owner + "::" + func)
            prefix, sep = ("singleton-method", ".") if method.startswith(".") else ("method", "#")
            name = method.lstrip(".")
            matches = [r for r in data if r["cpp"] == cpp and supported(r["type"])]
            if not matches:
                raise ValueError(cpp)
            for row in matches:
                table.append(f'{row["id"]}\t{cpp}\tRbTorchAI::C10::{klass}{sep}{name}')
            docs.extend(["      ##", f"      # :{prefix}: {name}", "      #",
                         f"      # Odpowiednik {cpp}.", ""])
        docs[-1:] = ["    end", ""]
    docs[-1:] = ["  end", "end"]
    (AUDIT / "tuple.tsv").write_text("\n".join(table) + "\n", encoding="utf-8")
    (AUDIT.parent / "lib/rbtorch_ai/tuple.rb").write_text("\n".join(docs) + "\n", encoding="utf-8")


if __name__ == "__main__":
    generate()
