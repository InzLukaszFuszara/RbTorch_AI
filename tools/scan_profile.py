"""Collect per-profile declarations with Clang identities, including specializations."""
import csv
import hashlib
import sys
import sysconfig
from pathlib import Path

import audit_api as api
import libtorch

PROFILES = {
    "cpu": [],
    "windows": [],
    "distributed": [
        "torch/csrc/distributed/c10d/" + name + ".hpp"
        for name in ("ProcessGroup", "FileStore", "TCPStore", "GroupRegistry", "Backend", "Work",
                     "HashStore", "PrefixStore", "comm", "default_comm_hooks")
    ],
    "runtime": ["torch/csrc/autograd/profiler.h", "torch/csrc/profiler/api.h",
                "torch/csrc/inductor/aoti_runner/model_container_runner_cpu.h", "ATen/Parallel.h",
                "ATen/CPUGeneratorImpl.h", "torch/csrc/inductor/aoti_torch/utils.h"],
    "python": ["torch/python.h", "torch/csrc/autograd/python_variable.h", "torch/csrc/Device.h",
               "torch/csrc/Dtype.h", "torch/csrc/Generator.h", "torch/csrc/Layout.h",
               "torch/csrc/MemoryFormat.h", "torch/csrc/DynamicTypes.h"],
    "cuda": ["ATen/cuda/CUDAContextLight.h", "c10/cuda/CUDAStream.h", "c10/cuda/CUDAFunctions.h",
             "torch/nn/parallel/data_parallel.h", "c10/cuda/CUDAGuard.h"],
    "xpu": ["c10/xpu/XPUStream.h"],
}
ROOTS = {"at", "torch", "c10", "c10d"}
FIELDS = ["cpp", "type", "header", "line", "identity", "template"]


def visit(cursor, scope=(), template=False):
    for node in cursor.get_children():
        kind = node.kind
        if kind not in api.containers | api.functions or node.access_specifier in api.skip:
            continue
        name = node.spelling
        if kind == api.kind.NAMESPACE:
            if (not scope and name not in ROOTS) or name in {"", "detail", "native", "impl", "redispatch", "_ops"}:
                continue
        if kind in api.containers:
            if not scope and name and name not in ROOTS:
                continue
            if name or kind in (api.kind.LINKAGE_SPEC, api.kind.UNEXPOSED_DECL):
                generic = kind in (api.kind.CLASS_TEMPLATE, api.kind.CLASS_TEMPLATE_PARTIAL_SPECIALIZATION)
                yield from visit(node, scope + ((name,) if name else ()), template or generic)
            continue
        if not name or not node.location.file or (not scope and not name.startswith("THP")):
            continue
        path = Path(node.location.file.name)
        if not path.is_relative_to(api.include):
            continue
        header = path.relative_to(api.include).as_posix()
        if header.startswith("ATen/ops/") and header.endswith(("_ops.h", "_native.h", "_dispatch.h")):
            continue
        if kind != api.kind.FUNCTION_TEMPLATE and node.is_deleted_method():
            continue
        if node.semantic_parent != cursor and node.semantic_parent.kind in api.containers:
            continue
        usr = node.get_usr()
        if not usr:
            raise ValueError(f"No USR in {header}:{node.location.line}")
        digest = hashlib.sha256(usr.encode()).hexdigest()[:20]
        yield ("::".join((*scope, name)), node.type.spelling, header, node.location.line,
               digest, int(template or kind == api.kind.FUNCTION_TEMPLATE))


if __name__ == "__main__":
    profile = sys.argv.pop(1)
    libtorch.expect(path=api.include.parent)
    if profile == "python":
        sys.argv.append("-I" + sysconfig.get_path("include"))
        api.headers.insert(0, "Python.h")
    api.headers.extend(PROFILES[profile])
    unit = api.parse()
    data = sorted(set(visit(unit.cursor)))
    if not data:
        raise SystemExit("No declarations")
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(FIELDS)
    writer.writerows(data)
