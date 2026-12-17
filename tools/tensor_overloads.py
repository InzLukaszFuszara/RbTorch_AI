"""Join TensorBody declarations to inline definitions, schemas and receiver positions."""
import csv
import re
from pathlib import Path

import libtorch

from frontend import rows
from overloads import lines, schemas

HEADER = "ATen/core/TensorBody.h"


def definitions(body):
    pattern = re.compile(r"inline (.+) Tensor::(\w+)(\(.*\) const) \{")
    result = {}
    for i, line in enumerate(body[:-1]):
        method = pattern.fullmatch(line)
        if not method:
            continue
        call = re.fullmatch(r"\s*return at::_ops::(\w+)::call\((.*)\);", body[i + 1])
        if not call:
            continue
        before, receiver, _ = call[2].partition("const_cast<Tensor&>(*this)")
        if not receiver:
            raise ValueError(line)
        signature = f"{method[1]} {method[2]}{method[3]}"
        if signature in result:
            raise ValueError(signature)
        result[signature] = (call[1], before.count(","))
    return result


def resolve():
    body = lines(HEADER)
    lookup = definitions(body)
    ops = dict(schemas())
    data = Path("ext/rbtorch_ai/tensor.inc").read_text()
    registered = set(re.findall(r'\{"(\w+)", "(aten::\w+)", "(\w*)", (\d+)\}', data))
    for row in rows(libtorch.inventory().name):
        if row["header"] != HEADER or not row["cpp"].startswith("at::Tensor::"):
            continue
        decl = body[int(row["line"]) - 1].strip().removesuffix(";")
        signature = re.sub(r'=(?:"[^"]*"|\{[^}]*\}|[^,)]+)', "", decl)
        if signature not in lookup:
            continue
        key, index = lookup[signature]
        op, overload = ops[key]
        name = row["cpp"].removeprefix("at::Tensor::")
        match = (name, op, overload, str(index)) in registered
        yield row["cpp"], row["type"], row["line"], op, overload, index, "RbTorchAI::Tensor#" + name if match else "-"


if __name__ == "__main__":
    with open("audit/tensor_overloads.tsv", "w") as dst:
        writer = csv.writer(dst, delimiter="\t", lineterminator="\n")
        writer.writerow(["cpp", "type", "line", "operator", "overload", "receiver", "ruby"])
        writer.writerows(resolve())
