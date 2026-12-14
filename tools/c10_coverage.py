"""Join the frozen 1.2 inventory with Ruby candidates without counting names as tests."""
import csv
from collections import defaultdict
from pathlib import Path

AUDIT = Path(__file__).resolve().parents[1] / "audit"


def rows(filename):
    with (AUDIT / filename).open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def coverage():
    candidates = defaultdict(set)
    exact = {r["id"]: r["ruby"] for r in rows("numbers.tsv")}
    exact.update({r["id"]: r["ruby"] for r in rows("value-types.tsv")})
    exact.update({r["id"]: r["ruby"] for r in rows("tensor-impl.tsv")})
    exact.update({r["id"]: r["ruby"] for r in rows("lifetime.tsv")})
    exact.update({r["id"]: r["ruby"] for r in rows("constructors.tsv")})
    exact.update({r["id"]: r["ruby"] for r in rows("registry.tsv")})
    exact.update({r["id"]: r["ruby"] for r in rows("tuple.tsv")})
    for row in rows("c10-1.3.tsv"):
        candidates[row["cpp"]].add(row["ruby"])
    for row in rows("scope.tsv"):
        if row["stage"] != "1.3" or row["status"] != "public":
            continue
        names = candidates[row["cpp"]].copy()
        if row["id"] in exact:
            names.add(exact[row["id"]])
        if row["ruby_candidate"] != "-":
            names.add(row["ruby_candidate"])
        yield (row["id"], row["cpp"], row["type"], row["profiles"],
               " | ".join(sorted(names)) or "-", "candidate" if names else "unmapped")


if __name__ == "__main__":
    with (AUDIT / "c10-overloads.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["id", "cpp", "type", "profiles", "ruby_candidates", "status"])
        writer.writerows(coverage())
