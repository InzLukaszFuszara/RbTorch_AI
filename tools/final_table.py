"""Final C++ -> Ruby table of release 2.0 (audit/api-2.0.tsv) and its summary (audit/api-2.0-summary.tsv).

One row per public ID of audit/scope.tsv: stage, profiles, C++ declaration, Ruby path, binding kind
(native/adapter, "-" where the manifest has none) and the strongest per-ID behaviour evidence already
recorded. No tests are executed; the table only joins existing audit files.

Evidence values:
  values/shape/error/unavailable/unsupported  1.4 comparison with C++ (aten-verification.tsv)
  tested/tested-shared/reference/reference-name/reference-shared/untested
                                               name-level evidence (c10-verification.tsv,
                                               aten-verification-other.tsv)
  stage-reference                              stages 1.5-1.9: the stage has reference cases compared
                                               with a C++ program, but no per-ID evidence table
  open                                         no Ruby path (audit/ext-open.tsv, brak sprzętu)

Usage: python3 -B tools/final_table.py
"""
import csv
from collections import Counter, defaultdict
from pathlib import Path

AUDIT = Path(__file__).resolve().parent.parent / "audit"
STAGES = ("1.3", "1.4", "1.5", "1.6", "1.7", "1.8", "1.9")
MANIFESTS = {
    "1.3": ["c10-implemented.tsv", "c10-implemented-2.tsv", "c10-implemented-3.tsv", "c10-implemented-4.tsv",
            "c10-implemented-5.tsv"],
    "1.4": ["aten-implemented.tsv"] + [f"aten-implemented-{i}.tsv" for i in range(2, 11)],
    "1.5": ["autograd-implemented.tsv"],
    "1.6": ["nn-implemented.tsv"],
    "1.7": ["training-implemented.tsv"],
    "1.8": ["jit-implemented.tsv"],
    "1.9": ["ext-implemented.tsv"],
}
FIELDS = ("id", "stage", "profiles", "cpp", "type", "ruby", "binding", "evidence")


def rows(name):
    with (AUDIT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def paths():
    """id -> (ruby, binding) from the stage manifests and the verification tables."""
    result = {}
    for name in ("c10-verification.tsv", "aten-verification.tsv", "aten-verification-other.tsv"):
        for r in rows(name):
            result[r["id"]] = (r["ruby"], "-")
    for files in MANIFESTS.values():
        for name in files:
            for r in rows(name):
                result[r["id"]] = (r["ruby"], r["binding"])
    return result


def evidence():
    result = {}
    for name in ("c10-verification.tsv", "aten-verification-other.tsv", "aten-verification.tsv"):
        for r in rows(name):
            result[r["id"]] = r["status"]
    return result


def build():
    known, proof = paths(), evidence()
    opened = {r["id"] for r in rows("ext-open.tsv")}
    table = []
    for r in rows("scope.tsv"):
        if r["status"] != "public":
            continue
        ruby, binding = known.get(r["id"], ("-", "-"))
        if r["id"] in opened:
            status = "open"
        elif r["stage"] in ("1.3", "1.4"):
            status = proof.get(r["id"], "untested")
        else:
            status = "stage-reference"
        table.append(dict(zip(FIELDS, (r["id"], r["stage"], r["profiles"], r["cpp"], r["type"],
                                       ruby, binding, status), strict=True)))
    return table


def write(table):
    with (AUDIT / "api-2.0.tsv").open("w", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    by_stage = defaultdict(list)
    for r in table:
        by_stage[r["stage"]].append(r)
    by_stage["total"] = table
    statuses = sorted({r["evidence"] for r in table})
    with (AUDIT / "api-2.0-summary.tsv").open("w", encoding="utf-8") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["stage", "public", "ruby_path", "native", "adapter", *statuses])
        for stage in (*STAGES, "total"):
            group = by_stage[stage]
            bindings = Counter(r["binding"] for r in group)
            counts = Counter(r["evidence"] for r in group)
            writer.writerow([stage, len(group), sum(r["ruby"] != "-" for r in group), bindings["native"],
                             bindings["adapter"], *(counts[s] for s in statuses)])


if __name__ == "__main__":
    write(build())
