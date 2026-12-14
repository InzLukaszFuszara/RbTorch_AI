"""Generate RDoc and overload candidates for the native ownership and symbolic APIs."""
import re
from c10_coverage import AUDIT, rows

guards = "guard_bool guard_size_oblivious guard_or_false guard_or_true statically_known_true expect_true"
methods = {
    "SymInt": "wrap_node .check_range .min_representable_int as_int_unchecked clone to_sym_float guard_int expect_size",
    "SymFloat": "wrap_node guard_float to_sym_node_impl as_float_unchecked",
    "SymBool": "wrap_node as_bool_unchecked " + guards,
    "SymNodeImpl": guards + """ guard_int expect_size guard_float int_ bool_ maybe_as_int _graph_repr
        ceil floor neg sym_not clone sym_float wrap_int wrap_bool wrap_float add sub mul truediv
        float_truediv int_truediv pow float_pow pow_by_natural floordiv int_floordiv mod eq ne gt
        lt le ge sym_min sym_max sym_or sym_and sym_ite is_contiguous is_channels_last_contiguous_2d
        is_channels_last_contiguous_3d is_channels_last_strides_2d is_channels_last_strides_3d
        is_non_overlapping_and_dense""",
    "Storage": ".create_legacy get_weak_storage_impl to_bool",
    "WeakStorage": "lock expired use_count weak_use_count reset swap",
    "IValue": """deepcopy swap .hash equals is overlaps use_count is_intrusive_ptr
        is_intrusive_ptr_legacy_behavior hash to_i_value to_future""",
    "Future": """.new create_instance mark_completed value const_value completed element_type devices
        has_error has_value try_retrieve_error_message set_error set_error_if_needed wait wait_and_throw""",
}
notes = {
    "Future": "Wynik typu wskazanego przez deskryptor. Metody wait zwalniają GVL podczas oczekiwania.",
    "WeakStorage": "Słaba referencja do StorageImpl. Po wygaśnięciu lock zwraca nil.",
    "IValue": "deepcopy przyjmuje opcjonalne urządzenie. equals zwraca IValue.",
    "SymNodeImpl": "Operacje zależą od typu węzła. LibTorch zgłasza wyjątek dla niedostępnych operacji.",
}
aliases = {"operator SymFloat": "to_sym_float", "operator bool": "to_bool", "Future": "new"}


def generate():
    doc = ["# frozen_string_literal: true", "", "# Generowane przez tools/c10_lifetime.py.",
           "module RbTorchAI", "  module C10"]
    table = ["id\tcpp\truby"]
    inventory = [r for r in rows("scope.tsv") if r["stage"] == "1.3" and r["status"] == "public"]
    for klass, names in methods.items():
        owner = "weak_intrusive_ptr" if klass == "WeakStorage" else klass
        doc.extend([f"    # {notes.get(klass, 'Interfejs c10::' + owner + '.')}", f"    class {klass}"])
        for entry in names.split():
            static = entry.startswith(".")
            name = entry.lstrip(".")
            ruby = f"RbTorchAI::C10::{klass}" + ("." if static else "#") + name
            target = name
            for row in inventory:
                scope, _, func = row["cpp"].rpartition("::")
                if scope != "c10::" + owner:
                    continue
                snake = aliases.get(func, re.sub(r"(?<!^)([A-Z])", r"_\1", func).lower())
                if name != snake or " &&" in row["type"] or "HashIdentity" in row["type"]:
                    continue
                if name == "hash" and static != row["type"].startswith("size_t"):
                    continue
                target = func
                table.append(f'{row["id"]}\t{row["cpp"]}\t{ruby}')
            kind = "singleton-method" if static else "method"
            doc.extend(["      ##", f"      # :{kind}: {name}", "      #",
                        f"      # Odpowiednik c10::{owner}::{target}.", ""])
        doc[-1] = "    end"
        doc.append("")
    doc[-1:] = ["  end", "end"]
    (AUDIT / "lifetime.tsv").write_text("\n".join(table) + "\n", encoding="utf-8")
    (AUDIT.parent / "lib/rbtorch_ai/lifetime.rb").write_text("\n".join(doc) + "\n", encoding="utf-8")


if __name__ == "__main__":
    generate()
