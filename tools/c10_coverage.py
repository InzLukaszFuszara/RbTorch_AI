"""Join the frozen 1.2 inventory with Ruby candidates without counting names as tests."""
import csv
from collections import defaultdict
from itertools import chain
from pathlib import Path

AUDIT = Path(__file__).resolve().parents[1] / "audit"


def rows(filename):
    with (AUDIT / filename).open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def coverage(include_batch=True, include_more=True, include_remaining=True):
    batch = {}
    if include_batch:
        files = ["c10-matches.tsv"] + (["c10-more.tsv"] if include_more else [])
        if include_more and include_remaining:
            files.append("c10-remaining.tsv")
        for item in chain.from_iterable(map(rows, files)):
            uid = item["id"]
            if uid in batch or item["status"] not in {"candidate", "proposed"}:
                raise ValueError(f"Invalid or duplicate signature {uid}")
            batch[uid] = item
    candidates = defaultdict(set)
    exact = {r["id"]: r["ruby"] for r in rows("numbers.tsv")}
    exact.update({r["id"]: r["ruby"] for r in rows("value-types.tsv")})
    exact.update({r["id"]: r["ruby"] for r in rows("tensor-impl.tsv")})
    exact.update({r["id"]: r["ruby"] for r in rows("lifetime.tsv")})
    exact.update({r["id"]: r["ruby"] for r in rows("constructors.tsv")})
    exact.update({r["id"]: r["ruby"] for r in rows("registry.tsv")})
    exact.update({r["id"]: r["ruby"] for r in rows("tuple.tsv")})
    # Batch 5 (tools/c10_additions.py): declarations of LibTorch 2.15.
    added = {r["id"]: r["ruby"] for r in rows("c10-implemented-5.tsv")}
    # New names are scoped by declaration ID in the source batches.
    from c10_implemented import implementations
    scoped = {(row["cpp"], row["ruby"]) for row in implementations()}
    for row in rows("c10-1.3.tsv"):
        if (row["cpp"], row["ruby"]) in scoped:
            continue
        candidates[row["cpp"]].add(row["ruby"])
    for row in rows("scope.tsv"):
        if row["stage"] != "1.3" or row["status"] != "public":
            continue
        names = candidates[row["cpp"]].copy()
        if row["id"] in exact:
            names = {exact[row["id"]]}
        if row["id"] in added:
            names = {added[row["id"]]}
        if row["ruby_candidate"] != "-":
            names.add(row["ruby_candidate"])
        item = batch.pop(row["id"], None)
        if item:
            if (item["cpp"], item["type"]) != (row["cpp"], row["type"]):
                raise ValueError(f"Changed declaration {row['id']}")
            if item["status"] == "candidate":
                names = {item["ruby"]}  # the reviewed method of this ID
        target = " | ".join(sorted(names)) or (item["ruby"] if item else "-")
        status = "candidate" if names else "proposed" if item else "unmapped"
        yield row["id"], row["cpp"], row["type"], row["profiles"], target, status
    if batch:
        raise ValueError(f"Unknown signature IDs: {sorted(batch)}")


if __name__ == "__main__":
    from c10_implemented import apply
    apply()
    data = list(coverage())
    with (AUDIT / "c10-overloads.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["id", "cpp", "type", "profiles", "ruby_candidates", "status"])
        writer.writerows(data)

    # Keep explanations only for declarations that are still open.
    pending = {row[0] for row in data if row[-1] == "proposed"}
    reasons = {row["id"]: row["remaining"] for row in rows("c10-open.tsv")}
    if pending - reasons.keys():
        raise ValueError(f"Missing proposal notes: {sorted(pending - reasons.keys())}")
    with (AUDIT / "c10-open.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["id", "cpp", "type", "ruby", "remaining"])
        for uid, cpp, sig, _, target, status in data:
            if status == "proposed":
                writer.writerow([uid, cpp, sig, target, reasons[uid]])
