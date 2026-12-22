"""Compare expected.jsonl (C++) with actual.jsonl (Ruby) and write audit/aten-verification.tsv.

Statuses per declaration ID (best evidence over all variants, a mismatch wins):
  values   - both sides succeeded; result, arguments after the call and aliasing are equal,
             including values
  shape    - as values, without values (uninitialized memory)
  error    - every variant raised in C++ and in Ruby with the same first line of the message
  unavailable - as error, and LibTorch rejects the call for any data in the CPU profile
             (kernel only for CUDA/MPS/MIOpen/XLA, named dimension not supported by the operator)
  crash    - LibTorch ends the C++ process for every variant that does not raise
  mismatch - a difference in a result, an argument, an error or the chosen schema
  unsupported - the harness has no generator for a parameter type
The overload column says whether Ruby dispatch chose the schema of the declaration
(match), another schema (the name is given) or a binding outside the dispatcher (direct).
"""
import csv
import re
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = {"at::Tensor &", "const at::Tensor &"}
UNAVAILABLE = re.compile(r"Could not run '|with tensor backend other than CPU|Cannot access accelerator device|"
                         r"not an accelerator|== kXLA|You passed a dimname \(string\) to this op in place of a "
                         r"dimension index but it does not yet support")


def records(path):
    found = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            item = json.loads(line)
        except ValueError:
            continue
        found[(item["case"], item["variant"])] = item
    return found


def same(expected, actual, path="result"):
    """Return None when equal, else a short description of the first difference."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in expected:
            if key == "values" and (expected[key] is None or actual.get(key) is None):
                if (expected[key] is None) != (actual.get(key) is None):
                    return f"{path}.values recorded on one side"
                continue
            difference = same(expected[key], actual.get(key), f"{path}.{key}")
            if difference:
                return difference
        extra = set(actual) - set(expected) - {"values"}
        return f"{path}: Ruby adds {sorted(extra)}" if extra else None
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return f"{path}: length {len(expected)} != {len(actual)}"
        for index, (e, a) in enumerate(zip(expected, actual)):
            difference = same(e, a, f"{path}[{index}]")
            if difference:
                return difference
        return None
    if isinstance(expected, bool) or isinstance(actual, bool):
        return None if expected is actual else f"{path}: {expected} != {actual}"
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        # LAPACK and BLAS kernels may take another path for other buffer alignment.
        close = abs(expected - actual) <= 1e-9 * max(1.0, abs(expected))
        return None if expected == actual or close else f"{path}: {expected} != {actual}"
    return None if expected == actual else f"{path}: {str(expected)[:60]} != {str(actual)[:60]}"


def has_values(item):
    if isinstance(item, dict):
        return item.get("values") is not None
    if isinstance(item, list):
        return any(has_values(i) for i in item)
    return item is not None


def reference_results(case):
    result = case["result"]
    if result.startswith("::std::tuple<"):
        inner = result[len("::std::tuple<"):-1]
        return [part.strip() in REFERENCE for part in inner.split(",")]
    return result in REFERENCE


def identity(expected, actual, flags):
    """A C++ reference result is the argument itself, so Ruby must return that argument object."""
    if isinstance(flags, list):
        if not isinstance(expected, list) or not isinstance(actual, list):
            return None
        for e, a, f in zip(expected, actual, flags):
            note = identity(e, a, f)
            if note:
                return note
        return None
    if flags and isinstance(expected, dict) and "same" in expected and expected["same"][1] == 0:
        if actual != expected["same"][0]:
            return f"reference result is a new Ruby object (argument {expected['same'][0]})"
    return None


def compare(case, expected, actual):
    """State of one variant: (state, note)."""
    if expected.get("crash") is not None:
        return "crash", f"C++ signal {expected['crash']}"
    if actual is None:
        return "mismatch", "no Ruby record"
    if "harness" in actual:
        return "mismatch", "harness: " + actual["harness"]
    if actual.get("crash") is not None:
        return "mismatch", f"Ruby process ended ({actual['crash']})"
    overload = actual.get("overload")
    # Declarations without a schema (torch::, TensorBase) are checked by their results only.
    other = overload and case["schema"] != "-" and overload != case["schema"]
    if other and not ("error" in expected and "error" in actual):
        state, note = compare_values(case, expected, actual)
        # Another schema gave the same outcome for these arguments (e.g. None for both).
        return (state, None) if state != "mismatch" else ("mismatch", f"Ruby chose {overload}: {note}")
    if other:
        # Both raise: for None arguments C++ picks the overload by the static type of nullopt,
        # which Ruby nil does not carry, so another schema rejects the same arguments.
        return "error", expected["error"]
    return compare_values(case, expected, actual)


def compare_values(case, expected, actual):
    if "error" in expected:
        if "error" not in actual:
            return "mismatch", "C++ raised: " + expected["error"][:120]
        if expected["error"] == actual["error"]:
            return "error", expected["error"]
        return "error-message", f"C++: {expected['error'][:100]} | Ruby: {actual['error'][:100]}"
    if "error" in actual:
        return "mismatch", "Ruby raised: " + actual["error"][:160]
    difference = same(expected["result"], actual["result"])
    if not difference:
        difference = same(expected["arguments"], actual["arguments"], "arguments")
    if difference:
        return "mismatch", difference
    note = identity(expected["result"], actual.get("ident"), reference_results(case))
    if note:
        return "mismatch", note
    recorded = has_values(expected["result"]) or has_values(expected["arguments"])
    return ("values" if recorded else "shape"), None


def summarize(case, states):
    if case["unsupported"]:
        return "unsupported", f"no generator for {case['unsupported']}"
    kinds = Counter(state for state, _ in states)
    notes = [note for state, note in states if state == "mismatch"]
    if notes:
        return "mismatch", notes[0]
    for status in ("values", "shape"):
        if kinds[status]:
            return status, None
    if kinds["error-message"]:
        return "mismatch", next(note for state, note in states if state == "error-message")
    if kinds["error"]:
        messages = [note for state, note in states if state == "error"]
        status = "unavailable" if all(UNAVAILABLE.search(m) for m in messages) else "error"
        return status, messages[0][:160]
    return "crash", states[0][1] if states else "no variant"


def merge(rows):
    """Keep the evidence of IDs outside this run that are still in scope, in the order of aten-overloads.tsv."""
    def table(name):
        with (ROOT / "audit" / name).open(encoding="utf-8") as stream:
            return list(csv.reader(stream, delimiter="\t"))[1:]

    known = {row[0]: row for row in table("aten-verification.tsv")}
    known.update({row[0]: row for row in rows})
    return [known[row[0]] for row in table("aten-overloads.tsv") if row[0] in known]


def write_audit(folder):
    data = json.loads((folder / "cases.json").read_text(encoding="utf-8"))
    expected = records(folder / "expected.jsonl")
    actual = {}
    for path in sorted(folder.glob("actual_*.jsonl")):
        actual.update(records(path))
    rows, counts, overloads = [], Counter(), Counter()
    from aten_verify import handles
    for index, case in enumerate(data["cases"]):
        if case["schema"] == "-" and handles(case["cpp"]):
            continue
        states, chosen = [], set()
        for variant in case["variants"]:
            key = (index, variant["variant"])
            ruby = actual.get(key)
            if ruby and ruby.get("skipped"):
                ruby = None if key not in expected else ruby
            states.append(compare(case, expected.get(key, {"crash": "missing"}), ruby))
            if ruby and "overload" in ruby:
                chosen.add(ruby["overload"] or "direct")
        status, note = summarize(case, states)
        if case["schema"] == "-":
            overload = "-"
        elif case["schema"] in chosen:
            overload = "match"
        elif chosen == {"direct"}:
            overload = "direct"
        else:
            overload = ",".join(sorted(chosen)) or "-"
        tally = Counter(state for state, _ in states)
        rows.append([case["id"], case["cpp"], case["type"], case["schema"], case["ruby"], status, overload,
                     " ".join(f"{k}:{v}" for k, v in sorted(tally.items())),
                     (note or "-").replace("\t", " ").replace('"', "'")])
        counts[status] += 1
        overloads[overload if overload in ("match", "direct", "-") else "other"] += 1
    rows = merge(rows)
    with (ROOT / "audit" / "aten-verification.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["id", "cpp", "type", "schema", "ruby", "status", "overload", "variants", "note"])
        writer.writerows(rows)
    print(len(rows), dict(counts), dict(overloads))
