"""Resolve ATen inline calls to dispatcher schemas and exact gem registrations."""
import csv

import libtorch
import os
import re
from functools import lru_cache
from pathlib import Path

include = Path(os.environ["LIBTORCH"]) / "include"


@lru_cache(None)
def lines(header):
    return (include / header).read_text().splitlines()


def schemas():
    pattern = re.compile(r'struct TORCH_API (\w+) \{.*? name = "(.*?)";.*? overload_name = "(.*?)";', re.S)
    for path in (include / "ATen/ops").glob("*_ops.h"):
        for key, op, overload in pattern.findall(path.read_text()):
            yield key, (op, overload)


def registrations():
    for table in ["operators", "tensor"]:
        data = Path(f"ext/rbtorch_ai/{table}.inc").read_text()
        yield from re.findall(r'\{"(\w+)", "(aten::\w+)", "(\w*)"(?:, -1)?\}', data)


def resolve():
    ops = dict(schemas())
    registered = set(registrations())
    with open(libtorch.inventory()) as src:
        for row in csv.DictReader(src, delimiter="\t"):
            header, line = row["header"], int(row["line"])
            if not header.startswith("ATen/ops/") or not re.fullmatch(r"at::(?:symint::)?\w+", row["cpp"]):
                continue
            body = lines(header)
            match = re.match(r"\s*return at::_ops::(\w+)::call\(", body[line] if line < len(body) else "")
            if not match:
                continue
            op, overload = ops[match[1]]
            name = row["cpp"].split("::")[-1]
            ruby = "RbTorchAI." + name if (name, op, overload) in registered else "-"
            yield row["cpp"], row["type"], header, line, op, overload, ruby


if __name__ == "__main__":
    with open("audit/overloads.tsv", "w") as dst:
        writer = csv.writer(dst, delimiter="\t", lineterminator="\n")
        writer.writerow(["cpp", "type", "header", "line", "operator", "overload", "ruby"])
        writer.writerows(resolve())
