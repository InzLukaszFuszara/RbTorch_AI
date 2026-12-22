"""Classify what changes between two LibTorch releases, for a planned upgrade (ROADMAP.md, 2.1).

Subcommands (run from the repository root, nothing is built or tested):

  declarations OLD_DIR NEW_DIR OUT
      OLD_DIR and NEW_DIR hold tools/scan_profile.py outputs (<profile>.tsv) of both releases,
      made with the same libclang. Rows are matched by Clang identity (USR digest). Unmatched rows
      with the same qualified name are paired by type similarity as `changed`; the rest are `added`
      or `removed`. A kept identity with another type (the USR omits the result type) is also
      `changed`, unless only the spelling differs (noexcept, at:: and c10:: aliases): `respelled`.
      One with another header only is `moved`. The Ruby method and binding of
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

  removed OUT NEW
      After the switch to NEW: audit/removed-NEW.tsv with the `removed` and `changed` rows of
      OUT/declarations.tsv (a changed ID is an old signature that NEW no longer declares),
      keyed by the audit/scope.tsv ID (Clang identity, else qualified name and type). Generators
      skip these IDs through libtorch.removed() until audit/scope.tsv is rebuilt for NEW.

  prune NEW METHODS
      After the switch to NEW and a build: METHODS is the output of tools/removed_methods.rb.
      Drops the rows of the IDs in audit/removed-NEW.tsv (`removed`) from the stage tables in
      audit/ (not scope.tsv, the inventories, removed-*.tsv, non-public.tsv, api-*.tsv, upgrade/),
      and the RDoc blocks of the `missing` Ruby methods from lib/rbtorch_ai/*.rb, with classes
      and modules left empty. Tests and hand-written Ruby code are fixed by hand.

  windows SCOPE CPU_SCAN
      Windows profile of the new release without a Windows machine: the rows of CPU_SCAN (the new
      cpu.tsv), less the IDs that SCOPE (audit/scope.tsv of the old release) has in cpu but not in
      windows, plus the old windows-only rows (MSVC spellings such as `long` or a missing noexcept)
      whose header is still there, shifted like the nearest kept declaration of that header. Prints a <profile>.tsv. ID added in the new
      release take the cpu membership until .github/workflows/api-inventory.yml is run on Windows.

  rescope OUT
      After audit/scope.tsv is rebuilt for the new release (tools/api_scope.py --upgrade OUT): drops
      from the ID tables in audit/ the rows whose ID the new scope no longer has or reopens (`added`
      and `changed` in OUT/declarations.tsv), copies type, header and profiles of kept IDs from the
      new scope, and lists every public ID without a binding in the open table of its stage
      (registries c10-overloads.tsv and aten-overloads.tsv get it as `unmapped`). With OUT/methods.tsv
      (tools/removed_methods.rb) also writes OUT/unscoped.tsv: Ruby methods still bound whose name no
      ID table of audit/ mentions any more.

  rebind OUT REV [STATUS]
      After `rescope`: the bindings of `changed` IDs. Without STATUS prints the Ruby paths of the
      rows that the stage tables had for the old IDs at git revision REV (before `rescope`); pipe them
      through `ruby -I<build>/lib -Ilib tools/method_status.rb` to get STATUS. With STATUS, every old
      row whose Ruby paths are all bound in the build (an adapter may be inherited) comes back under
      the new ID and type; the registries mark the ID `candidate` and the open tables drop it.
      Behaviour is verified separately (tools/aten_verify.py, tools/c10_verify.py).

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


def spelling(text):
    """Type text without spellings that differ between releases for the same C++ type."""
    text = re.sub(r" noexcept(\([^()]*\))?", "", text)
    text = re.sub(r"decltype\(::c10::impl::ScalarTypeToCPPType< ::c10::ScalarType::(\w+)>::t\)",
                  r"c10::impl::ScalarTypeToCPPTypeT<c10::ScalarType::\1>", text)
    text = re.sub(r"(^|[\s(<,])::(?=\w)", r"\1", text).replace("typename ", "").replace("decltype(auto)", "auto")
    return re.sub(r"\bat::", "c10::", text)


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
        # A Clang USR omits the result type: the same identity can change its return type.
        if spelling(old[identity]["type"]) != spelling(new[identity]["type"]):
            record("changed", old[identity], new[identity])
        elif old[identity]["type"] != new[identity]["type"]:
            record("respelled", old[identity], new[identity])
        elif old[identity]["header"] != new[identity]["header"]:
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


def removed(out, new):
    scope = {}
    for r in read(AUDIT / "scope.tsv"):
        key = r["id"].split(".")[0]
        scope.setdefault(key, key)
        scope.setdefault((r["cpp"], r["type"]), key)
    rows = []
    for r in read(out / "declarations.tsv"):
        if r["change"] in ("removed", "changed"):
            key = scope.get(r["old_id"]) or scope.get((r["cpp"], r["old_type"]))
            if not key:
                raise SystemExit(f"{r['cpp']} {r['old_type']}: no audit/scope.tsv ID")
            rows.append((key, r["change"], r["stage"], r["cpp"], r["old_type"], r["new_type"], r["old_header"],
                         r["ruby"], r["binding"]))
    write(AUDIT / f"removed-{new}.tsv", ("id", "change", "stage", "cpp", "type", "new_type", "header", "ruby",
                                         "binding"), sorted(rows))
    print(f"removed: {len(rows)} IDs")


def windows(scope, cpu_scan):
    old = read(scope)
    profiles = defaultdict(set)
    for r in old:
        profiles[r["id"].split(".")[0]].update(r["profiles"].split(","))
    linux_only = {key for key, value in profiles.items() if "cpu" in value and "windows" not in value}
    new = read(cpu_scan)
    rows = [r for r in new if r["identity"] not in linux_only]
    by_id = {r["identity"]: r for r in new}
    anchors = defaultdict(list)
    for r in old:
        twin = by_id.get(r["id"].split(".")[0])
        if "cpu" in r["profiles"].split(",") and twin and twin["header"] == r["header"]:
            anchors[r["header"]].append((int(r["line"]), int(twin["line"])))
    kept = 0
    for r in old:
        names = r["profiles"].split(",")
        if "windows" not in names or "cpu" in names or r["status"] == "removed" or not anchors[r["header"]]:
            continue
        # The nearest kept declaration of the same header gives the line shift.
        line, moved = min(anchors[r["header"]], key=lambda pair: abs(pair[0] - int(r["line"])))
        kept += 1
        rows.append({"cpp": r["cpp"], "type": r["type"], "header": r["header"],
                     "line": str(moved + int(r["line"]) - line), "identity": r["id"].split(".")[0],
                     "template": r["template"]})
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(("cpp", "type", "header", "line", "identity", "template"))
    writer.writerows(sorted({(r["cpp"], r["type"], r["header"], r["line"], r["identity"], r["template"])
                             for r in rows}))
    print(f"windows: {len(rows)} rows, {kept} windows-only rows kept", file=sys.stderr)


KEEP_TABLES = ("scope.tsv", "scope-summary.tsv", "non-public.tsv", "sphinx-delta.tsv")
MARK = "\x00"
OPENING = re.compile(r"^(\s*)(class|module)\s+([A-Z][\w:]*)")


def ruby_path(stack, kind, name):
    owner = "::".join(stack)
    return f"{owner}{'#' if kind == 'method' else '.'}{name}"


def prune_rdoc(text, missing):
    """Remove `##` RDoc blocks of missing methods, then the classes and modules that held only them."""
    lines = text.split("\n")
    out, stack, i = [], [], 0
    while i < len(lines):
        line = lines[i]
        opening = OPENING.match(line)
        if opening and not line.rstrip().endswith(" end"):
            stack.append((len(opening.group(1)), opening.group(3), len(out)))
        elif stack and line.strip() == "end" and len(line) - len(line.lstrip()) == stack[-1][0]:
            stack.pop()
        elif line.strip() == "##" and i + 1 < len(lines):
            tag = re.match(r"^\s*# :(method|singleton-method): (\S+)", lines[i + 1])
            end = i + 1
            while end < len(lines) and lines[end].lstrip().startswith("#"):
                end += 1
            names = [part for _, name, _ in stack for part in name.split("::")]
            if tag and ruby_path(names, tag.group(1), tag.group(2)) in missing:
                if end < len(lines) and not lines[end].strip():
                    end += 1
                if out and not out[-1].strip() and end < len(lines) and lines[end].strip() == "end":
                    out.pop()
                for _, _, index in stack:  # containers that may be left empty
                    out[index] += MARK
                i = end
                continue
        out.append(line)
        i += 1
    text = "\n".join(out)
    empty = re.compile(r"((?:^[ \t]*#[^\n]*\n)*)^([ \t]*)(?:class|module) [^\n]*" + MARK + r"+\n\2end\n(?:[ \t]*\n)?",
                       re.M)
    while True:
        text, count = empty.subn("", text)
        if not count:
            return re.sub(r"\n\n([ \t]*end\n)", r"\n\1", text.replace(MARK, "")) if MARK in text or count == 0 \
                else text


def prune(new, methods):
    removed_rows = [r for r in read(AUDIT / f"removed-{new}.tsv") if r["change"] == "removed"]
    gone = {r["id"] for r in removed_rows}
    pairs = {(r["cpp"], r["type"]) for r in removed_rows} | {r["cpp"] for r in removed_rows}
    missing = {r["ruby"] for r in read(methods) if r["status"] == "missing"}
    tables = 0
    for path in sorted(AUDIT.glob("*.tsv")):
        if path.name in KEEP_TABLES or path.name.startswith(("libtorch-", "removed-", "api-")):
            continue
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        header = lines[0].rstrip("\n").split("\t") if lines else []
        if "id" not in header and {"cpp", "ruby"} <= set(header):
            # Tables keyed by name: the row of a removed declaration whose Ruby method is gone.
            cpp, ruby = header.index("cpp"), header.index("ruby")
            kind = header.index("type") if "type" in header else None

            def keep(line):
                cells = line.rstrip("\n").split("\t")
                key = (cells[cpp], cells[kind]) if kind is not None else cells[cpp]
                return not (cells[ruby] in missing and key in pairs)
            kept = lines[:1] + [line for line in lines[1:] if keep(line)]
        else:
            kept = [line for line in lines if line.split("\t", 1)[0].split(".")[0] not in gone]
        if len(kept) != len(lines):
            path.write_text("".join(kept), encoding="utf-8")
            tables += 1
            print(f"{path.relative_to(libtorch.ROOT)}: -{len(lines) - len(kept)} rows")
    for path in sorted((libtorch.ROOT / "lib" / "rbtorch_ai").glob("*.rb")):
        text = path.read_text(encoding="utf-8")
        result = prune_rdoc(text, missing)
        if result != text:
            path.write_text(result, encoding="utf-8")
            print(f"{path.relative_to(libtorch.ROOT)}: RDoc pruned")
    print(f"prune: {tables} tables, {len(missing)} missing Ruby methods")


# Stage -> (tables whose IDs count as bound, open table). The 1.3 and 1.4 registries list every ID.
STAGE_TABLES = {"1.3": ("c10-overloads.tsv", "c10-open.tsv"), "1.4": ("aten-overloads.tsv", "aten-open.tsv"),
                "1.5": ("autograd-implemented.tsv", "autograd-open.tsv"),
                "1.6": ("nn-implemented.tsv", "nn-open.tsv"),
                "1.7": ("training-implemented.tsv", "training-open.tsv"),
                "1.8": ("jit-implemented.tsv", "jit-open.tsv"), "1.9": ("ext-implemented.tsv", "ext-open.tsv")}


OPEN_TABLES = {open_table for _, open_table in STAGE_TABLES.values()}


def rescope(out):
    scope = {r["id"]: r for r in read(AUDIT / "scope.tsv")}
    changes = {r["new_id"]: r for r in read(out / "declarations.tsv") if r["change"] in ("added", "changed")}
    old, new = out.name.split("-", 1)
    # A removed ID whose declaration (name, type, header) is still in the new scope under another ID:
    # IDs derived from colliding Clang USRs (tools/api_scope.py) changed with the line until 2.3.
    by_declaration = {(r["cpp"], r["type"], r["header"]): r["id"] for r in scope.values() if r["status"] == "public"}
    renamed = {r["old_id"]: by_declaration[r["cpp"], r["old_type"], r["old_header"]]
               for r in read(out / "declarations.tsv")
               if r["change"] == "removed" and (r["cpp"], r["old_type"], r["old_header"]) in by_declaration}

    def note(uid):
        change = changes.get(uid)
        if change and change["change"] == "changed":
            return f"changed in LibTorch {new}, was {change['old_id']}"
        return f"added in LibTorch {new}" if change else f"public since LibTorch {new}"

    tables = 0
    for path in sorted(AUDIT.glob("*.tsv")):
        if path.name in KEEP_TABLES or path.name.startswith(("libtorch-", "removed-", "api-")):
            continue
        rows = read(path)
        with path.open(encoding="utf-8") as stream:
            header = stream.readline().rstrip("\n").split("\t")
        if not header or header[0] != "id":
            continue
        kept, seen = [], set()
        for r in rows:
            r = {**r, "id": renamed.get(r["id"], r["id"])}
            if r["id"] in seen:  # two old IDs of one declaration (per-ABI USRs merged in the new release)
                continue
            seen.add(r["id"])
            current = scope.get(r["id"]) or scope.get(r["id"].split(".")[0])
            reopened = r["id"].split(".")[0] in changes and r.get("status") != "unmapped"
            if not current or (reopened and path.name not in OPEN_TABLES):
                continue
            kept.append({**r, **{key: current[key] for key in ("type", "header", "profiles") if key in r}})
        if kept != rows:
            write(path, header, [[r[key] for key in header] for r in kept])
            tables += 1
            print(f"{path.relative_to(libtorch.ROOT)}: -{len(rows) - len(kept)} rows")
    for stage_name, (bound, open_table) in STAGE_TABLES.items():
        known = {r["id"] for name in (bound, open_table) for r in read(AUDIT / name)}
        missing = [r for r in scope.values() if r["stage"] == stage_name and r["status"] == "public"
                   and r["id"] not in known]
        if not missing:
            continue
        for name in (bound, open_table) if bound.endswith("-overloads.tsv") else (open_table,):
            with (AUDIT / name).open(encoding="utf-8") as stream:
                header = stream.readline().rstrip("\n").split("\t")
            rows = [[r[key] for key in header] for r in read(AUDIT / name)]
            for r in missing:
                lead = changes.get(r["id"], {}).get("ruby", "-")
                values = {"id": r["id"], "cpp": r["cpp"], "type": r["type"], "profiles": r["profiles"],
                          "ruby_candidates": "-", "status": "unmapped", "ruby": lead, "class": lead,
                          "remaining": note(r["id"]), "scope": note(r["id"])}
                rows.append([values[key] for key in header])
            write(AUDIT / name, header, rows)
        print(f"{stage_name}: {len(missing)} open IDs ({open_table})")
    if (out / "methods.tsv").is_file():
        named = set()
        for path in AUDIT.glob("*.tsv"):
            if not path.name.startswith(("removed-", "api-")):
                for r in read(path):
                    for key in ("ruby", "ruby_candidate", "ruby_candidates", "class"):
                        named.update(part.strip() for part in re.split(r" \| |;", r.get(key) or "-"))
        unscoped = [(r["ruby"], r["binding"]) for r in read(out / "methods.tsv")
                    if r["status"] == "defined" and r["ruby"] not in named]
        write(out / "unscoped.tsv", ("ruby", "binding"), unscoped)
        print(f"unscoped: {len(unscoped)} Ruby methods")
    print(f"rescope: {tables} tables ({old} -> {new})")


REBIND_TABLES = ("c10-matches.tsv", "c10-more.tsv", "c10-remaining.tsv")


def rebind(out, rev, status=None):
    scope = {r["id"]: r for r in read(AUDIT / "scope.tsv")}
    changed = {r["old_id"]: r["new_id"] for r in read(out / "declarations.tsv")
               if r["change"] == "changed" and scope.get(r["new_id"], {}).get("status") == "public"}
    names = sorted(p.name for p in AUDIT.glob("*-implemented*.tsv")) + list(REBIND_TABLES)
    old = {}
    for name in names:
        text = subprocess.run(["git", "show", f"{rev}:audit/{name}"], cwd=libtorch.ROOT, capture_output=True,
                              text=True, check=True).stdout
        old[name] = [r for r in csv.DictReader(text.splitlines(), delimiter="\t") if r["id"] in changed]
    if status is None:
        for rows in old.values():
            for r in rows:
                print("\n".join(r["ruby"].split(" | ")))
        return
    bound = {r[0]: r[1] for r in csv.reader(status.open(encoding="utf-8"), delimiter="\t")}

    def ok(r):
        states = {bound.get(path, "missing") for path in r["ruby"].split(" | ")}
        return states <= {"defined"} or (r.get("binding") == "adapter" and states <= {"defined", "inherited"})

    rebound = {}
    for name, rows in old.items():
        current = read(AUDIT / name)
        with (AUDIT / name).open(encoding="utf-8") as stream:
            header = stream.readline().rstrip("\n").split("\t")
        known = {r["id"] for r in current}
        added = 0
        for r in rows:
            uid = changed[r["id"]]
            if uid in known or not ok(r):
                continue
            new = scope[uid]
            current.append({**r, "id": uid, **{key: new[key] for key in ("type", "header", "profiles") if key in r}})
            rebound.setdefault(uid, r["ruby"])
            known.add(uid)
            added += 1
        if added:
            write(AUDIT / name, header, [[r[key] for key in header] for r in current])
            print(f"{name}: +{added} rows")
    for registry in ("c10-overloads.tsv", "aten-overloads.tsv"):
        rows = read(AUDIT / registry)
        for r in rows:
            if r["id"] in rebound and r["status"] == "unmapped":
                r["ruby_candidates"], r["status"] = rebound[r["id"]], "candidate"
        write(AUDIT / registry, list(rows[0].keys()), [list(r.values()) for r in rows])
    for open_table in OPEN_TABLES:
        rows = read(AUDIT / open_table)
        with (AUDIT / open_table).open(encoding="utf-8") as stream:
            header = stream.readline().rstrip("\n").split("\t")
        kept = [r for r in rows if r["id"] not in rebound]
        if len(kept) != len(rows):
            write(AUDIT / open_table, header, [[r[key] for key in header] for r in kept])
            print(f"{open_table}: -{len(rows) - len(kept)} rows")
    print(f"rebind: {len(rebound)} of {len(changed)} changed IDs bound again")


def main(argv):
    commands = {"declarations": (declarations, 3), "operators": (operators, 3), "symbols": (symbols, 3),
                "sources": (sources, 3), "build": (build, 2), "removed": (removed, 2), "prune": (prune, 2),
                "summary": (summary, 1), "windows": (windows, 2), "rescope": (rescope, 1), "rebind": (rebind, 3)}
    if argv[:1] == ["rebind"] and len(argv) in (3, 4):
        return rebind(Path(argv[1]), argv[2], Path(argv[3]) if len(argv) == 4 else None)
    if not argv or argv[0] not in commands or len(argv) - 1 != commands[argv[0]][1]:
        raise SystemExit(__doc__)
    function, _ = commands[argv[0]]
    if function is removed:
        return removed(Path(argv[1]), argv[2])
    if function is windows:
        return windows(Path(argv[1]), Path(argv[2]))
    if function is prune:
        return prune(argv[1], Path(argv[2]))
    *args, out = argv[1:]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if function in (summary, rescope):
        function(out)
    else:
        function(*[a if function is sources else Path(a) for a in args], out)


if __name__ == "__main__":
    main(sys.argv[1:])
