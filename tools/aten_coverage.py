"""Join the frozen 1.2 inventory of stage 1.4 with Ruby bindings by declaration ID.

The ruby_candidate column of scope.tsv comes from earlier name matches.
Batch manifests add exactly one Ruby path per ID. Status candidate means that
a Ruby interface is assigned; behaviour is checked by separate tests.
"""
import csv
from pathlib import Path

AUDIT = Path(__file__).resolve().parents[1] / "audit"
MANIFESTS = {"aten-implemented.tsv": 500, "aten-implemented-2.tsv": 500, "aten-implemented-3.tsv": 552,
             "aten-implemented-4.tsv": 309, "aten-implemented-5.tsv": 215,
             "aten-implemented-6.tsv": 186, "aten-implemented-7.tsv": 250, "aten-implemented-8.tsv": 100,
             "aten-implemented-9.tsv": 320, "aten-implemented-10.tsv": 172}


def rows(filename):
    with (AUDIT / filename).open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def implementations():
    seen = {}
    for name, count in MANIFESTS.items():
        entries = list(rows(name))
        if len(entries) != count:
            raise ValueError(f"Expected {count} IDs in {name}, found {len(entries)}")
        for item in entries:
            if item["id"] in seen or item["binding"] not in ("native", "adapter"):
                raise ValueError(f"Invalid or duplicate ID {item['id']}")
            seen[item["id"]] = item
    return seen


def coverage():
    batch = implementations()
    for row in rows("scope.tsv"):
        if row["stage"] != "1.4" or row["status"] != "public":
            continue
        names = set() if row["ruby_candidate"] == "-" else {row["ruby_candidate"]}
        item = batch.pop(row["id"], None)
        if item:
            if (item["cpp"], item["type"]) != (row["cpp"], row["type"]):
                raise ValueError(f"Changed declaration {row['id']}")
            names.add(item["ruby"])
        status = "candidate" if names else "unmapped"
        yield row["id"], row["cpp"], row["type"], row["profiles"], " | ".join(sorted(names)) or "-", status
    if batch:
        raise ValueError(f"Unknown signature IDs: {sorted(batch)}")


def reason(row, scope):
    """Short note on why an ID has no Ruby interface yet (audit/aten-open.tsv)."""
    from aten_ops_reference import signature
    from aten_simple import OBJECTS, OWNERS, PARAMS, RESULTS
    owner, name = row["cpp"].rsplit("::", 1)
    if scope[row["id"]]["template"] == "1":
        return "template without a fixed list of specializations"
    if name.startswith("~") or name.startswith("operator"):
        return "operator or destructor"
    if owner not in OWNERS and owner not in OBJECTS and not owner.startswith("torch"):
        return f"no Ruby object for {owner}"
    result, params, _ = signature(row["type"])
    missing = [t for t in [result] if t not in RESULTS] + [t for t in params if t not in PARAMS]
    return "unsupported type: " + missing[0] if missing else "needs a dedicated adapter"


if __name__ == "__main__":
    data = list(coverage())
    with (AUDIT / "aten-overloads.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["id", "cpp", "type", "profiles", "ruby_candidates", "status"])
        writer.writerows(data)
    scope = {r["id"]: r for r in rows("scope.tsv")}
    with (AUDIT / "aten-open.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["id", "cpp", "type", "remaining"])
        for uid, cpp, sig, _, _, status in data:
            if status == "unmapped":
                writer.writerow([uid, cpp, sig, reason({"id": uid, "cpp": cpp, "type": sig}, scope)])
    counts = {}
    for row in data:
        counts[row[-1]] = counts.get(row[-1], 0) + 1
    print(len(data), counts)
