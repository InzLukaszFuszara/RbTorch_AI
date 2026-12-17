"""Classify what changes between two LibTorch releases, for a planned upgrade (ROADMAP.md, 2.1).

Subcommands (run from the repository root, nothing is built or tested):

  declarations OLD_DIR NEW_DIR OUT
      OLD_DIR and NEW_DIR hold tools/scan_profile.py outputs (<profile>.tsv) of both releases,
      made with the same libclang. Rows are matched by Clang identity (USR digest). Unmatched rows
      with the same qualified name are paired by type similarity as `changed`; the rest are `added`
      or `removed`. A header change of a kept identity is `moved`. The Ruby method and binding of
      the old identity come from audit/api-2.0.tsv. Writes OUT/declarations.tsv.

  operators OLD_LIBTORCH NEW_LIBTORCH OUT
      Compares the dispatcher schemas (schema_str in ATen/ops/*_ops.h): added, removed, changed
      (same operator.overload, different schema). Writes OUT/operators.tsv.

  symbols NATIVE_SO NEW_LIBTORCH OUT
      Undefined symbols of a built native.so that the libraries of NEW_LIBTORCH do not export.
      Ruby loads the extension lazily, so these end the process only when called. Writes
      OUT/unresolved.tsv.

  sources OLD NEW OUT
      Upstream files whose bodies are copied into the extension (tools/upstream_copies.tsv),
      fetched for tags vOLD and vNEW: unchanged, changed (unified diff saved) or missing.
      Writes OUT/sources.tsv and OUT/sources/*.diff.

  build MAKE_LOG OUT
      Compiler errors of `make -k` against the new release, by source file of the extension
      (first error per translation unit hides later ones, so repeat after each fix). Writes
      OUT/build.tsv.

  summary OUT
      Counts per stage and change kind from the tables present in OUT (OUT/summary.tsv).

A typical run is listed in audit/README.md (section "Aktualizacja LibTorch").
"""
import csv
import difflib
import re
import subprocess
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import libtorch  # noqa: E402

AUDIT = libtorch.ROOT / "audit"
PROFILES = ("cpu", "windows", "cuda", "xpu", "python", "distributed", "runtime")
DECLARATION_FIELDS = ("change", "stage", "profiles", "old_id", "new_id", "cpp", "old_type", "new_type",
                      "old_header", "new_header", "new_line", "ruby", "binding")
LIBS = ("libc10.so", "libtorch_cpu.so", "libtorch.so", "libtorch_python.so", "libtorch_cuda.so",
        "libc10_cuda.so", "libtorch_cuda_linalg.so", "libtorch_xpu.so", "libc10_xpu.so")


def stage(name, header):
    # Same rule as tools/api_scope.py (kept local: api_scope imports the reference generators).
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


def read(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def write(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def scans(folder):
    """identity -> row (first profile wins) and identity -> profiles, over all profile files present."""
    rows, profiles = {}, defaultdict(list)
    for profile in PROFILES:
        path = Path(folder) / f"{profile}.tsv"
        if not path.is_file():
            continue
        for r in read(path):
            rows.setdefault(r["identity"], r)
            profiles[r["identity"]].append(profile)
    if not rows:
        raise SystemExit(f"No <profile>.tsv in {folder}")
    return rows, profiles


def ruby_index():
    by_id, by_signature = {}, {}
    path = AUDIT / "api-2.0.tsv"
    if path.is_file():
        for r in read(path):
            value = (r["ruby"], r["binding"])
            by_id[r["id"].split(".")[0]] = value
            by_signature.setdefault((r["cpp"], r["type"]), value)
    return by_id, by_signature


def pair(removed, added):
    """Greedy pairing of unmatched identities with the same qualified name, most similar types first."""
    scored = sorted(((difflib.SequenceMatcher(None, o["type"], n["type"]).ratio(), o["identity"], n["identity"])
                     for o in removed for n in added), reverse=True)
    used_old, used_new, pairs = set(), set(), []
    for _, old, new in scored:
        if old not in used_old and new not in used_new:
            used_old.add(old)
            used_new.add(new)
            pairs.append((old, new))
    return pairs


def declarations(old_dir, new_dir, out):
    old, old_profiles = scans(old_dir)
    new, new_profiles = scans(new_dir)
    by_id, by_signature = ruby_index()
    gone = defaultdict(list)
    for identity in old.keys() - new.keys():
        gone[old[identity]["cpp"]].append(old[identity])
    born = defaultdict(list)
    for identity in new.keys() - old.keys():
        born[new[identity]["cpp"]].append(new[identity])
    records = []

    def record(change, o, n):
        ref = o or n
        ruby, binding = ("-", "-")
        if o:
            ruby, binding = by_id.get(o["identity"], by_signature.get((o["cpp"], o["type"]), ("-", "-")))
        profiles = new_profiles.get(n["identity"]) if n else old_profiles.get(o["identity"])
        records.append((change, stage(ref["cpp"], ref["header"]), ",".join(profiles),
                        o["identity"] if o else "-", n["identity"] if n else "-", ref["cpp"],
                        o["type"] if o else "-", n["type"] if n else "-", o["header"] if o else "-",
                        n["header"] if n else "-", n["line"] if n else "-", ruby, binding))

    for name in sorted(gone.keys() | born.keys()):
        matched = pair(gone.get(name, []), born.get(name, []))
        olds = {r["identity"]: r for r in gone.get(name, [])}
        news = {r["identity"]: r for r in born.get(name, [])}
        for o, n in matched:
            record("changed", olds.pop(o), news.pop(n))
        for o in olds.values():
            record("removed", o, None)
        for n in news.values():
            record("added", None, n)
    for identity in sorted(old.keys() & new.keys()):
        if old[identity]["header"] != new[identity]["header"]:
            record("moved", old[identity], new[identity])
    records.sort(key=lambda r: (r[1], r[0], r[5], r[3], r[4]))
    write(out / "declarations.tsv", DECLARATION_FIELDS, records)
    print(f"declarations: kept {len(old.keys() & new.keys())},",
          ", ".join(f"{k} {v}" for k, v in sorted(Counter(r[0] for r in records).items())))


SCHEMA = re.compile(r'schema_str = "((?:[^"\\]|\\.)*)"')


def schemas(root):
    found = {}
    for header in sorted((libtorch.home(root) / "include/ATen/ops").glob("*_ops.h")):
        for text in SCHEMA.findall(header.read_text(encoding="utf-8")):
            found[text.split("(", 1)[0]] = text
    if not found:
        raise SystemExit(f"No schema_str under {root}")
    return found


def operators(old_root, new_root, out):
    old, new = schemas(old_root), schemas(new_root)
    rows = []
    for key in sorted(old.keys() | new.keys()):
        if key not in new:
            rows.append(("removed", key, old[key], "-"))
        elif key not in old:
            rows.append(("added", key, "-", new[key]))
        elif old[key] != new[key]:
            rows.append(("changed", key, old[key], new[key]))
    write(out / "operators.tsv", ("change", "operator", "old_schema", "new_schema"), rows)
    print(f"operators: old {len(old)}, new {len(new)},",
          ", ".join(f"{k} {v}" for k, v in sorted(Counter(r[0] for r in rows).items())))


def nm(path, *flags):
    result = subprocess.run(["nm", "-D", *flags, str(path)], capture_output=True, text=True, check=True)
    return {line.split()[-1] for line in result.stdout.splitlines() if line.strip()}


def symbols(native, root, out):
    exported = set()
    for lib in LIBS:
        path = libtorch.home(root) / "lib" / lib
        if path.exists():
            exported |= nm(path, "--defined-only")
    missing = sorted(s for s in nm(native, "--undefined-only") - exported
                     if re.match(r"_Z(N|TVN|TIN|TSN)K?(3c10|5torch|2at|4c10d)", s))
    demangled = subprocess.run(["c++filt"], input="\n".join(missing), capture_output=True, text=True).stdout.splitlines()
    write(out / "unresolved.tsv", ("symbol", "demangled"), zip(missing, demangled or [""] * len(missing)))
    print(f"symbols: {len(missing)} undefined LibTorch symbols of {native} not exported by {root}")


def fetch(path, version, cache):
    target = cache / f"v{version}" / path
    if not target.is_file():
        try:
            with urllib.request.urlopen(libtorch.source_url(path, version), timeout=60) as response:
                data = response.read()
        except OSError:
            return None
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return target.read_text(encoding="utf-8").splitlines(keepends=True)


def sources(old, new, out):
    cache = out / "sources" / ".cache"
    rows = []
    for r in read(Path(__file__).parent / "upstream_copies.tsv"):
        before, after = fetch(r["upstream"], old, cache), fetch(r["upstream"], new, cache)
        if before is None or after is None:
            change = "missing-old" if before is None else "missing-new"
        elif before == after:
            change = "unchanged"
        else:
            change = "changed"
            diff = difflib.unified_diff(before, after, f"v{old}/{r['upstream']}", f"v{new}/{r['upstream']}")
            name = r["upstream"].replace("/", "__") + ".diff"
            (out / "sources" / name).write_text("".join(diff), encoding="utf-8")
        rows.append((change, r["local"], r["upstream"], r["what"]))
    write(out / "sources.tsv", ("change", "local", "upstream", "what"), rows)
    print("sources:", ", ".join(f"{k} {v}" for k, v in sorted(Counter(r[0] for r in rows).items())))


ERROR = re.compile(r"^(?P<file>[^:\s]+):(?P<line>\d+):(?:\d+:)? (?:fatal )?error: (?P<message>.*)$")


def build(log, out):
    prefix = str(libtorch.ROOT / "ext/rbtorch_ai") + "/"
    def local(path):  # no machine paths in the repository: ext/ relative, others from include/
        return path.replace(prefix, "") if path.startswith(prefix) else re.sub(r"^.*?/include/", "include/", path)

    rows = sorted({(local(m["file"]), m["line"], m["message"])
                   for m in map(ERROR.match, Path(log).read_text(encoding="utf-8", errors="replace").splitlines()) if m},
                  key=lambda r: (r[0], int(r[1]), r[2]))
    write(out / "build.tsv", ("change", "file", "line", "message"), [("error", *r) for r in rows])
    print(f"build: {len(rows)} errors in {len({r[0] for r in rows})} files")


def summary(out):
    counts = Counter()
    if (out / "declarations.tsv").is_file():
        for r in read(out / "declarations.tsv"):
            implemented = "implemented" if r["ruby"] != "-" else "new"
            counts["declarations", r["stage"], r["change"], implemented] += 1
    for table, kind in (("operators.tsv", "operators"), ("sources.tsv", "sources"), ("unresolved.tsv", "symbols"),
                        ("build.tsv", "build")):
        if (out / table).is_file():
            for r in read(out / table):
                counts[kind, "-", r.get("change", "unresolved"), "-"] += 1
    write(out / "summary.tsv", ("table", "stage", "change", "ruby", "count"),
          [(*key, value) for key, value in sorted(counts.items())])


def main(argv):
    commands = {"declarations": (declarations, 3), "operators": (operators, 3), "symbols": (symbols, 3),
                "sources": (sources, 3), "build": (build, 2), "summary": (summary, 1)}
    if not argv or argv[0] not in commands or len(argv) - 1 != commands[argv[0]][1]:
        raise SystemExit(__doc__)
    function, _ = commands[argv[0]]
    *args, out = argv[1:]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if function is summary:
        function(out)
    else:
        function(*[a if function is sources else Path(a) for a in args], out)


if __name__ == "__main__":
    main(sys.argv[1:])
