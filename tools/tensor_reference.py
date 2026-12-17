"""Generate typed member calls and operator expressions for the Tensor CPU audit."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from libtorch import cxx_standard
from aten_reference import OPS
from frontend import rows

EXTRA = set("add sub subtract eq ne lt le gt ge isfinite isinf isnan isreal signbit logical_not".split())
ARGS = {"const at::Tensor &": "y", "const at::Scalar &": "scalar"}


def members():
    for row in rows("tensor_overloads.tsv"):
        name = row["cpp"].split("::")[-1]
        if row["ruby"] == "-" or name.removesuffix("_") not in OPS | EXTRA:
            continue
        method = re.fullmatch(r"(at::Tensor &?)\((.*)\) const", row["type"])
        if not method:
            continue
        params = method[2].split(", ") if method[2] else []
        if not all(p in ARGS for p in params):
            continue
        args = [ARGS[p] for p in params]
        pointer = f"{method[1]}(at::Tensor::*)({method[2]}) const"
        call = f"(x.*static_cast<Fn>(&at::Tensor::{name}))({', '.join(args)})"
        yield [name, row["line"], args, "float"], f"using Fn = {pointer}; results.push_back({call});"


def operators():
    for row in rows("tensor_access.tsv"):
        if not row["cpp"].startswith("at::operator"):
            continue
        op = row["cpp"].removeprefix("at::operator")
        name = row["ruby"].split("#")[-1]
        arg = "scalar" if "Scalar" in row["type"] else "y"
        yield [name, "op_" + arg, [arg], "int"], f"results.push_back(x {op} {arg});"
    for name, expr in [("-@", "-x"), ("~", "~x"), ("[]", "x[int64_t(-1)]")]:
        yield [name, "unary", ["index"] if name == "[]" else [], "int"], f"results.push_back({expr});"


def generate(folder):
    source = ['''#include <ATen/ATen.h>
#include <ATen/TensorOperators.h>
#include <torch/serialize.h>
int main(int argc, char **argv) {
    std::vector<at::Tensor> results;
    const auto base = at::arange(1,7,at::kDouble).reshape({2,3}).div(8);
    const auto ints = at::arange(-2,4,at::kLong).reshape({2,3});
''']
    cases = []
    for case, call in [*members(), *operators()]:
        cases.append(case)
        if case[-1] == "int":
            init = "auto x = ints.clone(); auto y = at::full_like(x, 3); const at::Scalar scalar(2);"
        else:
            init = "auto x = base.clone(); auto y = at::full_like(x, 1.5); const at::Scalar scalar(2.0);"
        source.append(f"    {{ {init} {call} }}")
    source.append("    torch::save(results, argv[1]);\n}")
    (folder / "cases.json").write_text(json.dumps(cases))
    (folder / "reference.cpp").write_text("\n".join(source))


if __name__ == "__main__":
    root = Path(os.environ["LIBTORCH"]).resolve()
    directory = Path(sys.argv[1]).resolve()
    directory.mkdir(exist_ok=True, parents=True)
    generate(directory)
    subprocess.run([os.environ.get("CXX", "c++"), f"-std={cxx_standard()}",
                    f"-I{root}/include", f"-I{root}/include/torch/csrc/api/include",
                    str(directory / "reference.cpp"), f"-L{root}/lib", f"-Wl,-rpath,{root}/lib",
                    "-ltorch", "-ltorch_cpu", "-lc10", "-o", str(directory / "reference")], check=True)
    subprocess.run([directory / "reference", directory / "expected.pt"], check=True)
