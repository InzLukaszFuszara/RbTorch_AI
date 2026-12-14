"""List public LibTorch declarations visible to Clang in the selected build."""
import csv
import os
import re
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

from clang import cindex as c

if os.getenv("LIBCLANG"):
    c.Config.set_library_file(os.environ["LIBCLANG"])

include = Path(os.environ["LIBTORCH"]).resolve() / "include"
frontend = include / "torch/csrc/api/include"
headers = ["torch/torch.h", "torch/script.h", "torch/custom_class.h",
           "torch/csrc/stable/tensor.h", "torch/csrc/stable/library.h",
           "ATen/ATen.h", "ATen/DeviceAccelerator.h", "c10/core/StreamGuard.h"]
kind = c.CursorKind
functions = {kind.FUNCTION_DECL, kind.CXX_METHOD, kind.CONSTRUCTOR, kind.DESTRUCTOR,
             kind.CONVERSION_FUNCTION, kind.FUNCTION_TEMPLATE}
containers = {kind.NAMESPACE, kind.CLASS_DECL, kind.STRUCT_DECL, kind.CLASS_TEMPLATE,
              kind.CLASS_TEMPLATE_PARTIAL_SPECIALIZATION, kind.LINKAGE_SPEC, kind.UNEXPOSED_DECL}
skip = {c.AccessSpecifier.PRIVATE, c.AccessSpecifier.PROTECTED}


def parse():
    args = ["-std=c++17", "-x", "c++", f"-I{include}", f"-I{frontend}"]
    if os.getenv("CLANG_RESOURCE_DIR"):
        args.append("-resource-dir=" + os.environ["CLANG_RESOURCE_DIR"])
    extra = os.environ.get("AUDIT_HEADERS", "").split()
    source = "".join(f"#include <{h}>\n" for h in headers + extra)
    if sys.platform == "win32":
        args += ["-I" + p for p in os.environ["INCLUDE"].split(";") if p]
        args += ["-fms-compatibility-version=19.44", "-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH", "-DNOMINMAX"]
    with tempfile.TemporaryDirectory() as folder:
        entry = Path(folder) / "inventory.cpp"
        entry.write_text(source)
        tu = c.Index.create().parse(str(entry), args=args + sys.argv[1:],
                                    options=c.TranslationUnit.PARSE_SKIP_FUNCTION_BODIES)
    errors = [str(d) for d in tu.diagnostics if d.severity >= c.Diagnostic.Error]
    if errors:
        raise SystemExit("\n".join(errors[:10]))
    return tu


def declarations(cursor, scope=()):
    for child in cursor.get_children():
        if child.kind not in containers | functions or child.access_specifier in skip:
            continue
        name = child.spelling
        if child.kind == kind.NAMESPACE:
            if not scope and name not in ("torch", "at", "c10"):
                continue
            if name in ("detail", "impl", "native", "_ops", "redispatch", ""):
                continue
        if child.kind in containers:
            if name or child.kind in (kind.LINKAGE_SPEC, kind.UNEXPOSED_DECL):
                yield from declarations(child, scope + ((name,) if name else ()))
            continue
        if not scope or scope[0] not in ("torch", "at", "c10") or not name or not child.location.file:
            continue
        path = Path(child.location.file.name)
        if not path.is_relative_to(include):
            continue
        header = str(path.relative_to(include))
        if header.startswith("ATen/ops/") and header.endswith(("_ops.h", "_native.h", "_dispatch.h")):
            continue
        if child.kind != kind.FUNCTION_TEMPLATE and child.is_deleted_method():
            continue
        if child.semantic_parent != cursor and child.semantic_parent.kind in containers:
            continue
        qualified = "::".join((*scope, name))
        yield qualified, child.type.spelling, header, child.location.line


def candidates():
    # A name match is only a lead. It never certifies argument or result types.
    index = defaultdict(set)
    for line in Path("ROADMAP.md").read_text().splitlines():
        match = re.match(r"\| `([^`]+)` \| `(RbTorchAI[^`]+)` \|", line)
        if match and "Usunięte" not in line:
            index[match[1]].add(match[2])
    with open("audit/bindings.tsv") as data:
        for row in csv.DictReader(data, delimiter="\t"):
            index[row["cpp"]].add(row["ruby"])
    return index


if __name__ == "__main__":
    version = (frontend / "torch/version.h").read_text()
    if not re.search(r'"2\.8\.0"', version):
        raise SystemExit("Expected LibTorch 2.8.0")
    unit = parse()
    rows = sorted(set(declarations(unit.cursor)))
    if not rows:
        raise SystemExit("Empty Clang inventory")
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    index = candidates()
    with open("audit/factories.tsv") as data:
        factories = {(r["cpp"], r["type"]): r["ruby"] for r in csv.DictReader(data, delimiter="\t")}
    with open("audit/tensor_access.tsv") as data:
        access = {(r["cpp"], r["type"]): r["ruby"] for r in csv.DictReader(data, delimiter="\t")}
    with open("audit/inputs.tsv") as data:
        access.update({(r["cpp"], r["type"]): r["ruby"] for r in csv.DictReader(data, delimiter="\t")})
    with open("audit/overloads.tsv") as data:
        wrappers = {(r["cpp"], r["type"], r["header"], int(r["line"])): r["ruby"]
                    for r in csv.DictReader(data, delimiter="\t") if r["ruby"] != "-"}
    writer.writerow(["cpp", "type", "header", "line", "ruby_candidates"])
    for name, signature, header, line in rows:
        possible = index[name]
        if header.endswith("/variable_factories.h") and (name, signature) in factories:
            possible = possible | {factories[name, signature]}
        if (name, signature) in access:
            possible = possible | {access[name, signature]}
        wrapper = wrappers.get((name, signature, header, line))
        if wrapper:
            possible = possible | {wrapper}
        if name.startswith("at::TensorBase::"):
            possible = possible | index[name.replace("TensorBase", "Tensor", 1)]
        writer.writerow([name, signature, header, line, ";".join(sorted(possible)) or "-"])
