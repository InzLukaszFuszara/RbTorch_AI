"""Record the verification evidence of 1.3 and 1.4 declarations without a dispatcher schema.

Dispatcher overloads of 1.4 and typed torch::, at::Tensor and at::TensorBase declarations
have per-ID results in audit/aten-verification.tsv (tools/aten_verify.py), so run this script
after tools/aten_verify.py --audit. The remaining IDs use hand-written bindings. This script
classifies each of them by the evidence present in the repository:

  reference        - the ID itself is a case of a C++ reference program (meta functions,
                     operators of c10 number types in audit/numbers-reference.tsv,
                     c10 enum functions in audit/c10-verify-reference.tsv)
  reference-name   - the Ruby method is called in a test compared with a C++ program,
                     and no other ID of the stage maps to the same Ruby method
  reference-shared - as above, but the Ruby method serves several IDs (overloads),
                     so the comparison does not tell which overload was exercised
  tested           - the Ruby method is called in Minitest without a C++ reference
  tested-shared    - as tested, for a Ruby method that serves several IDs
  untested         - no call of the Ruby method in the tests

A name in a test is not proof of the behaviour of every overload (KNOWLEDGE.md).
Usage: python3 -B tools/verification_evidence.py [META_CASES_JSON]
"""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "audit"


def rows(name):
    with (AUDIT / name).open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def resolved(text):
    """Replace constant aliases of a test file (C = RbTorchAI::C10) by the last name of their path."""
    for alias, path in re.findall(r"^\s*([A-Z]\w*) = ((?:[A-Z]\w*::)*[A-Z]\w*)$", text, re.M):
        text = re.sub(rf"(?<!::)\b{alias}(?=[.\[]|::)", path.split("::")[-1], text)
    return text


def corpus():
    reference, tests = [], []
    for path in sorted((ROOT / "test").glob("*.rb")):
        text = resolved(path.read_text(encoding="utf-8"))
        tests.append(text)
        if "REFERENCE" in text or path.name.endswith("_cases.rb"):
            reference.append(text)
    return "\n".join(reference), "\n".join(tests)


def pattern(ruby):
    """Regular expression of a call of the Ruby path in test code."""
    if "#" in ruby:
        name = ruby.split("#", 1)[1]
        # C10.name and RbTorchAI.name are module functions.
        return re.compile(r"(?<!\bC10)(?<!\bRbTorchAI)(?<!\bC)(?<!\bT)\." + re.escape(name) + r"(?![\w?!=])")
    owner, _, name = ruby.rpartition(".")
    short = owner.split("::")[-1]
    if name == "new":
        return re.compile(r"\b" + re.escape(short) + r"(?:\.new\b|\[)")
    return re.compile(r"\b" + re.escape(short) + r"\." + re.escape(name) + r"(?![\w?!=])")


def classify(entries, meta_ids, reference, tests, shared_ids=frozenset()):
    paths = Counter(path for row in entries for path in row["ruby_candidates"].split(" | "))
    for row in entries:
        candidates = row["ruby_candidates"].split(" | ")
        shared = max(paths[p] for p in candidates) > 1
        if row["id"] in meta_ids:
            status = "reference"
        elif row["id"] in shared_ids:
            status = "reference-shared"
        elif any(pattern(p).search(reference) for p in candidates):
            status = "reference-shared" if shared else "reference-name"
        elif any(pattern(p).search(tests) for p in candidates):
            status = "tested-shared" if shared else "tested"
        else:
            status = "untested"
        yield [row["id"], row["cpp"], row["type"], row["ruby_candidates"], status,
               str(max(paths[p] for p in candidates))]


def write(name, data):
    with (AUDIT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["id", "cpp", "type", "ruby", "status", "ids_per_method"])
        writer.writerows(data)
    print(name, len(data), dict(Counter(item[4] for item in data)))


def number_ids():
    """IDs that test/numbers_test.rb calls one by one and compares with tools/c10_numbers.py output.

    Ruby Integer below 2**63 selects the int32_t/int64_t overloads, so IDs with uint32_t/uint64_t
    operands are compared through an overload with the same result (reference-shared).
    """
    reference = {line.split("\t", 1)[0] for line in
                 (AUDIT / "numbers-reference.tsv").read_text(encoding="utf-8").splitlines()}
    exact, shared = set(), set()
    for row in rows("numbers.tsv"):
        if row["operands"] != "-" and row["id"] in reference:
            unsigned = {"uint", "ulong"} & set(row["operands"].split(","))
            (shared if unsigned else exact).add(row["id"])
    return exact, shared


if __name__ == "__main__":
    meta = set()
    if len(sys.argv) > 1:
        meta = {item["id"] for item in json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))}
    reference, tests = corpus()
    scope = {r["id"]: r for r in rows("scope.tsv")}
    harness = {r["id"] for r in rows("aten-verification.tsv")}
    aten = [r for r in rows("aten-overloads.tsv") if r["id"] not in harness]
    write("aten-verification-other.tsv", list(classify(aten, meta, reference, tests)))
    exact, shared = number_ids()
    exact |= {line.split("\t", 1)[0] for line in
              (AUDIT / "c10-verify-reference.tsv").read_text(encoding="utf-8").splitlines()}
    write("c10-verification.tsv", list(classify(list(rows("c10-overloads.tsv")), exact, reference, tests, shared)))
