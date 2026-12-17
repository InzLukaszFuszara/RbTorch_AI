"""Generate CPU results using typed C++ function pointers, without Ruby dispatch."""
import json
import os
import subprocess
import sys
from pathlib import Path

from libtorch import cxx_standard
from frontend import rows

OPS = set("""
abs absolute acos acosh angle arccos arccosh arcsin arcsinh arctan arctanh asin
asinh atan atanh ceil conj_physical cos cosh deg2rad digamma erf erfc erfinv exp
exp2 expm1 fix floor frac hardsigmoid hardswish i0 lgamma log log10 log1p log2
log_sigmoid mish neg negative positive rad2deg reciprocal relu relu6 round rsqrt
selu sgn sigmoid sign silu sin sinc sinh sqrt square tan tanh trunc
atan2 copysign div divide float_power floor_divide fmax fmin fmod hypot
logaddexp logaddexp2 maximum minimum mul multiply nextafter pow remainder true_divide
""".split())


def arguments(signature):
    result, params = signature[:-1].split("(", 1)
    if result.strip() not in ("at::Tensor", "at::Tensor &"):
        return
    inputs = []
    for param in params.split(", "):
        if param == "const at::Tensor &":
            inputs.append("y" if "x" in inputs else "x")
        elif param == "at::Tensor &":
            inputs.append("out")
        elif param == "const at::Scalar &":
            inputs.append("scalar")
        else:
            return
    return inputs


def generate(folder):
    cases = []
    source = ['''#include <ATen/ATen.h>
#include <torch/serialize.h>
int main(int argc, char **argv) {
    auto x = at::arange(1,7,at::kDouble).reshape({2,3}).div(8);
    auto y = at::full({2,3}, 1.5, at::kDouble);
    const at::Scalar scalar(2.0);
    std::vector<at::Tensor> results;
''']
    for row in rows("overloads.tsv"):
        name = row["cpp"].removeprefix("at::")
        if name.removesuffix("_outf").removesuffix("_out").rstrip("_") not in OPS or row["ruby"] == "-":
            continue
        args = arguments(row["type"])
        if not args:
            continue
        cases.append([name, row["line"], args])
        init = "x.clone()" if name.endswith("_") else "at::empty({0}, at::kDouble)"
        source.append(f'    {{ using Fn = {row["type"]}; auto out = {init};')
        source.append(f'      results.push_back(static_cast<Fn*>(&{row["cpp"]})({", ".join(args)})); }}')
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
