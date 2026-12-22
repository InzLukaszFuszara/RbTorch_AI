"""Reconcile public declaration candidates for the pinned LibTorch (LIBTORCH_VERSION). No tests are executed."""
import csv
import hashlib
import json
import re
import subprocess
import tempfile
import zlib
from collections import defaultdict
from pathlib import Path

import aten_reference
import libtorch
import frontend_reference
import tensor_reference

PROFILES = ("cpu", "windows", "cuda", "xpu", "python", "distributed", "runtime")
STAGES = tuple(f"1.{i}" for i in range(3, 10))
AUDIT = Path("audit")
FIELDS = ("id", "status", "primary", "stage", "profiles", "cpp", "type", "header", "line",
          "template", "basis", "ruby_candidate", "schema", "evidence", "restriction")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def stage(name, header):
    if name.startswith(("c10d::", "THP", "torch::cuda::", "torch::xpu::", "at::cuda::",
                        "c10::cuda::", "c10::xpu::", "torch::stable::")):
        return "1.9"
    if name.startswith("torch::nn::"):
        return "1.6"
    if name.startswith(("torch::optim::", "torch::data::")):
        return "1.7"
    if name.startswith(("torch::jit::", "torch::serialize::")) or name in {"torch::save", "torch::load"}:
        return "1.8"
    if name.startswith("torch::autograd::") or name.endswith(("::remove_hook", "::register_hook", "::backward")):
        return "1.5"
    if name.startswith("c10::"):
        return "1.3"
    if name.startswith(("at::", "torch::fft::", "torch::special::")) or header.endswith("variable_factories.h"):
        return "1.4"
    return "1.9"


# Declarations without TORCH_API/TORCH_PYTHON_API that are absent from the dynamic symbol table of
# the pinned LibTorch (nm -D --defined-only -C libtorch_python.so libtorch_cpu.so libc10.so). A C++
# program cannot link them either, so they are not public API. The full justification is in
# audit/non-public.tsv. Checked for 2.8.0 (2.0) and 2.15.0 (2.3: THPStream_init is exported since).
NOT_EXPORTED = {
    "THPException_init": "torch._C module initialisation (torch/csrc/Module.cpp initModule)",
    "THPGenerator_init": "torch._C module initialisation (torch/csrc/Module.cpp initModule)",
    "THPVariable_initModule": "torch._C module initialisation (torch/csrc/Module.cpp initModule)",
    "torch::registerDtypeObject": "fills the internal dtype table during torch._C initialisation (torch/csrc/utils/tensor_dtypes.cpp)",
    "torch::registerLayoutObject": "fills the internal layout table during torch._C initialisation (torch/csrc/utils/tensor_layouts.cpp)",
    "torch::utils::initializeMemoryFormats": "torch._C module initialisation (torch/csrc/Module.cpp initModule)",
    "torch::utils::tensor_from_cuda_array_interface": "internal helper of torch.as_tensor/torch.tensor in libtorch_python (torch/csrc/utils/tensor_new.cpp)",
    "torch::unwind::stats": "debug counters of the library's internal unwind cache, used only by tests of libtorch_cpu",
}


def policy(name, header):
    if name in NOT_EXPORTED:
        return "internal", "not-exported"
    if "/detail/" in header or "/impl/" in header:
        return "internal", "implementation-path"
    if name.startswith("at::Tensor::__dispatch_"):
        return "internal", "dispatcher-shim"
    return "public", "accessible-declaration"


def symbols(directory):
    exported = set()
    for lib in ("libc10.so", "libtorch.so", "libtorch_cpu.so"):
        data = subprocess.check_output(["nm", "-D", "--defined-only", "-C", directory / lib], text=True)
        for line in data.splitlines():
            match = re.match(r"^\w+ [TW] ((?:torch|at|c10|c10d)::[\w:~]+)(?:\[abi:\w+\])?\(", line)
            if match:
                exported.add(match[1])
    return exported


def docs(path):
    if path.suffix == ".txt":
        return set(path.read_text().splitlines())
    payload = path.read_bytes().split(b"\n", 4)[-1]
    return {line.split(" cpp:function ")[0] for line in zlib.decompress(payload).decode().splitlines()
            if " cpp:function " in line}


def references():
    # Generate only the call manifests. Previously executed programs and tests stay untouched.
    refs = {}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for tool, test, prefix in [(frontend_reference, "frontend", ""), (aten_reference, "aten", "at::"),
                                   (tensor_reference, "tensor", "at::Tensor::")]:
            tool.generate(folder)
            for name, line, *_ in json.loads((folder / "cases.json").read_text()):
                if str(line).isdigit():
                    refs[prefix + name, str(line)] = f"cpu:test/{test}_parity_test.rb@{line}"
    return refs


def crosswalk():
    mapping, schemas, restrictions = {}, {}, {}
    for file in (libtorch.inventory().stem, "cuda-delta", "xpu-delta", "overloads", "tensor_overloads"):
        for r in read(AUDIT / (file + ".tsv")):
            key = (r["cpp"], r["type"], r.get("header", "ATen/core/TensorBody.h"), r["line"])
            method = r.get("ruby", r.get("ruby_candidates"))
            if method != "-":
                mapping[key] = method
            if "operator" in r:
                schemas[key] = r["operator"] + ("." + r["overload"] if r["overload"] else "")
    for r in read(AUDIT / "inputs.tsv"):
        restrictions[r["cpp"], r["type"]] = r["scope"]
    return mapping, schemas, restrictions


def signature(key):
    # LLVM 18 and 19 spell decltype(*this) differently.
    return key[0], key[1].replace("decltype(* this)", "decltype(*this)"), key[2], key[3]


def collect(folder):
    profiles = defaultdict(set)
    locations = defaultdict(set)
    known = {}
    for profile in PROFILES:
        batch = defaultdict(list)
        for r in read(folder / (profile + ".tsv")):
            if r["header"].endswith("/torch/ordered_dict.h") and r["cpp"].startswith("torch::Item::"):
                r["cpp"] = r["cpp"].replace("torch::Item::", "torch::OrderedDict::Item::")
                r["template"] = "1"
            key = (r["cpp"], r["type"], r["header"], r["line"], r["identity"], r["template"])
            batch[signature(key)].append(key)
        if not batch:
            raise ValueError(f"Empty profile: {profile}")
        for location, keys in batch.items():
            for key in keys:
                if len(keys) == len(locations[location]) == 1:
                    # Same source overload across ABI targets. Never merge siblings from a macro.
                    key = next(iter(locations[location]))
                elif key not in profiles and key[4] in known and known[key[4]] != signature(key)[:2]:
                    # Clang USRs can agree across ABIs even for different source types. Since 2.3
                    # the derived ID leaves out the line, so it survives an upgrade that shifts it.
                    new_id = hashlib.sha256(repr((*key[:3], *key[4:])).encode()).hexdigest()[:20]
                    key = (*key[:4], new_id, key[5])
                known[key[4]] = signature(key)[:2]
                profiles[key].add(profile)
                locations[location].add(key)
    return profiles


def previous(upgrade):
    """Upgrade mode (2.3): the scope of the previous LibTorch and the IDs to reopen.

    An ID kept from the previous release keeps its Ruby candidate and evidence. An ID that
    declarations.tsv marks `added` or `changed` (also a kept USR with another result type) starts
    without both, so the stage tables list it as open until a binding is verified again."""
    if not upgrade:
        return None, set()
    with (AUDIT / "scope.tsv").open(encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream, delimiter="\t") if r["status"] != "removed"]
    # By ID, and by declaration for IDs derived from a colliding USR (their hash used to include the line).
    old = {r["id"]: r for r in rows} | {(r["cpp"], r["type"], r["header"]): r for r in rows}
    reopened = {r["new_id"] for r in read(upgrade / "declarations.tsv") if r["change"] in ("added", "changed")}
    return old, reopened


def reconcile(profiles, documented, exported, upgrade=None):
    mapping, schemas, restrictions = crosswalk()
    refs = references()
    old, reopened = previous(upgrade)
    by_id = defaultdict(list)
    for key in profiles:
        by_id[key[4]].append(key)
    for identity, keys in sorted(by_id.items(), key=lambda pair: min(pair[1])):
        ordered = sorted(keys, key=lambda k: (policy(k[0], k[2])[0] != "public", "cpu" not in profiles[k], k))
        for i, key in enumerate(ordered):
            name, signature, header, line, _, template = key
            state, reason = policy(name, header)
            if i:
                state, reason = "duplicate", "same-clang-usr"
            basis = [reason]
            if name in documented:
                basis.append("sphinx-name")
            if name in exported:
                basis.append("elf-name")
            if key[:4] in schemas:
                basis.append("dispatcher")
            uid = identity if not i else f"{identity}.{i}"
            candidate = mapping.get(key[:4], "-")
            ref = refs.get((name, line), "-") if "cpu" in profiles[key] else "-"
            if old is not None:
                before = None if identity in reopened else old.get(uid, old.get((name, signature, header)))
                if before and before["cpp"] == name:
                    candidate = before["ruby_candidate"]
                    ref = before["evidence"] if ref == "-" else ref
                else:
                    candidate = ref = "-"
            limitation = restrictions.get(key[:2], "-")
            if template == "1":
                limitation = "template-family" if limitation == "-" else "template-family," + limitation
            yield dict(zip(FIELDS, (uid, state,
                                    identity if i else "-", stage(name, header),
                                    ",".join(p for p in PROFILES if p in profiles[key]),
                                    name, signature, header, line, template, ",".join(basis),
                                    candidate, schemas.get(key[:4], "-"), ref, limitation), strict=True))


def unmatched_docs(records, documented, output):
    names = {r["cpp"] for r in records}
    templates = {re.sub(r"<.*>$", "", n) for n in names}
    with output.open("w") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["cpp_main", "comparison"])
        for name in sorted(documented - names):
            if name in templates:
                reason = "template-name"
            elif "::" not in name:
                reason = "unqualified"
            elif name.startswith("torch::stable::"):
                reason = "stable-main"
            elif name.startswith("at::native::"):
                reason = "native-namespace"
            else:
                reason = "no-exact-name"
            writer.writerow([name, reason])


def summarize(records, output):
    primary = {r["id"]: r for r in records if r["status"] == "public"}
    with output.open("w") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["profile", *STAGES, "unique_public", "ruby_candidates", "reference_cases"])
        for profile in (*PROFILES, "union"):
            groups = defaultdict(list)
            for r in records:
                key = r["id"].split(".")[0]
                if key in primary and (profile == "union" or profile in r["profiles"].split(",")):
                    groups[key].append(r)
            counts = [sum(primary[key]["stage"] == stage for key in groups) for stage in STAGES]
            def count(field):
                return sum(any(r[field] != "-" for r in rows) for rows in groups.values())
            writer.writerow([profile, *counts, len(groups), count("ruby_candidate"), count("evidence") if profile in ("cpu", "union") else 0])


def non_public(records):
    with (AUDIT / "non-public.tsv").open("w") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["id", "cpp", "type", "header", "line", "justification"])
        for r in records:
            if r["cpp"] in NOT_EXPORTED and r["status"] == "internal":
                writer.writerow([r["id"], r["cpp"], r["type"], r["header"], r["line"],
                                 "declared without TORCH_API/TORCH_PYTHON_API and not in the dynamic symbol table "
                                 f"of LibTorch {libtorch.VERSION}; " + NOT_EXPORTED[r["cpp"]]])


def reclassify():
    """Apply policy() and audit/removed-*.tsv to the existing scope.tsv (no Clang inventory needed)
    and rewrite the summary."""
    with (AUDIT / "scope.tsv").open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream, delimiter="\t"))
    gone = libtorch.removed()
    for r in records:
        if r["status"] == "public" and r["cpp"] in NOT_EXPORTED:
            r["status"], reason = policy(r["cpp"], r["header"])
            r["basis"] = r["basis"].replace("accessible-declaration", reason)
        # 2.2: declarations the pinned LibTorch no longer has (audit/removed-<version>.tsv).
        if r["status"] == "public" and (r["id"] in gone or (r["cpp"], r["type"]) in gone):
            r["status"] = "removed"
            r["basis"] = r["basis"].replace("accessible-declaration", f"removed-in-{libtorch.VERSION}")
    with (AUDIT / "scope.tsv").open("w") as stream:
        writer = csv.DictWriter(stream, FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    summarize(records, AUDIT / "scope-summary.tsv")
    non_public(records)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--reclassify"]:
        reclassify()
        sys.exit()
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", type=Path)
    parser.add_argument("sphinx", type=Path)
    parser.add_argument("libraries", type=Path)
    parser.add_argument("--upgrade", type=Path, help="audit/upgrade/OLD-NEW: carry IDs over from the current scope.tsv")
    args = parser.parse_args()
    documented = docs(args.sphinx)
    records = list(reconcile(collect(args.profiles), documented, symbols(args.libraries), args.upgrade))
    unmatched_docs(records, documented, AUDIT / "sphinx-delta.tsv")
    with (AUDIT / "scope.tsv").open("w") as stream:
        writer = csv.DictWriter(stream, FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    summarize(records, AUDIT / "scope-summary.tsv")
    non_public(records)
    print("Sphinx SHA256", hashlib.sha256(args.sphinx.read_bytes()).hexdigest())
