"""Apply reviewed signature IDs to the three source tables and generate native RDoc."""
import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "audit"
SOURCES = ("c10-matches.tsv", "c10-more.tsv", "c10-remaining.tsv")


MANIFESTS = {"c10-implemented.tsv": 473, "c10-implemented-2.tsv": 474, "c10-implemented-3.tsv": 388,
             "c10-implemented-4.tsv": 34}


def implementations():
    for name, count in MANIFESTS.items():
        with (AUDIT / name).open(encoding="utf-8") as stream:
            entries = list(csv.DictReader(stream, delimiter="\t"))
        if len(entries) != count:
            raise ValueError(f"Expected {count} IDs in {name}")
        yield from entries


def apply():
    entries = list(implementations())
    pending = {item["id"]: item for item in entries}
    if len(pending) != len(entries):
        raise ValueError("Duplicate implementation ID")
    outputs = {}
    for filename in SOURCES:
        with (AUDIT / filename).open(encoding="utf-8") as stream:
            records = list(csv.DictReader(stream, delimiter="\t"))
        for row in records:
            item = pending.pop(row["id"], None)
            if item is None:
                continue
            if (item["cpp"], item["type"]) != (row["cpp"], row["type"]):
                raise ValueError(f"Signature drift: {row['id']}")
            if item["binding"] not in ("native", "adapter"):
                raise ValueError(item["binding"])
            for key in ("ruby", "binding", "scope"):
                if key in row:
                    row[key] = item[key]
            row["status"] = "candidate"
        outputs[filename] = records
    if pending:
        raise ValueError(f"Unmatched implementation IDs: {sorted(pending)}")
    for filename, records in outputs.items():
        with (AUDIT / filename).open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, records[0].keys(), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    index = AUDIT / "c10-1.3.tsv"
    with index.open(encoding="utf-8") as stream:
        known = {(r["cpp"], r["ruby"]) for r in csv.DictReader(stream, delimiter="\t")}
    names = {(r["cpp"], r["ruby"]) for r in entries}
    with index.open("a", encoding="utf-8", newline="") as stream:
        csv.writer(stream, delimiter="\t", lineterminator="\n").writerows(sorted(names - known))
    return entries


def document(entries):
    groups = defaultdict(dict)
    for row in entries:
        if row["binding"] != "native":
            continue
        path = row["ruby"].removeprefix("RbTorchAI::C10").removeprefix("::")
        separator = "#" if "#" in path else "."
        owner, method = path.split(separator)
        groups[owner][separator + method] = row["cpp"]
    groups[""][".log_message_fatal"] = "c10::LogMessageFatal. UWAGA! Kończy proces. Używać wyłącznie w osobnym procesie"
    groups[""][".set_storage_impl_create"] = "c10::SetStorageImplCreate. Rejestracja PrivateUse1 jest globalna i jednorazowa"
    groups[""][".set_stack_trace_fetcher"] = "c10::SetStackTraceFetcher. Tryby lazy i string zmieniają ustawienie całego procesu"
    groups["Dispatcher"]["#close"] = "zamknięcia uchwytu Ruby bez niszczenia singletonu LibTorch"
    groups["RegistrationSubscription"]["#drain"] = "odczytu kolejki zdarzeń OpRegistrationListener"
    groups["CompilationUnit"][".new"] = "torch::jit::CompilationUnit"
    groups["ComplexFloat"].update({"#real": "c10::complex<float>::real", "#imag": "c10::complex<float>::imag"})
    groups["Float4E2M1FNX2"]["#val_"] = "c10::Float4_e2m1fn_x2::val_"
    groups["WeakIntrusivePtr"]["#lock"] = "c10::weak_intrusive_ptr::lock"
    lines = ["# frozen_string_literal: true", "", "# Generowane przez tools/c10_implemented.py.",
             "module RbTorchAI", "  # Typy i funkcje natywne c10.", "  module C10"]
    for owner, methods in sorted(groups.items()):
        indent = "      " if owner else "    "
        if owner == "PyObjectHolder":
            lines.extend(["    # Metody dostępne po kompilacji z --enable-python.", "    if defined?(PyObjectHolder)", "      # Uchwyt obiektu Pythona w IValue.", "      class PyObjectHolder"])
            indent = "        "
        elif owner == "Storage::UnsafeBorrowT":
            lines.extend(["    class Storage", "      # Znacznik pożyczonego magazynu.", "      class UnsafeBorrowT"])
            indent = "        "
        elif owner:
            kind = "module" if owner in ("ComplexLiterals", "StaticCastWithInterType") else "class"
            lines.extend(["    # Interfejs c10 dla " + owner + ".", f"    {kind} {owner}"])
        for entry, cpp in sorted(methods.items()):
            prefix = "singleton-method" if entry.startswith(".") else "method"
            lines.extend([indent + "##", f"{indent}# :{prefix}: {entry[1:]}", indent + "#",
                          f"{indent}# Odpowiednik {cpp}.", ""])
        if owner in ("PyObjectHolder", "Storage::UnsafeBorrowT"):
            lines[-1:] = ["      end", "    end", ""]
        elif owner:
            lines[-1:] = ["    end", ""]
    lines[-1:] = ["  end", "end"]
    (ROOT / "lib/rbtorch_ai/implemented.rb").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    document(apply())
