"""Build the LibTorch reference tensors for the FFT and special-function tests."""
import json
import os
import subprocess
import sys
from pathlib import Path

import libtorch

from frontend import rows


def arguments(row):
    name, signature = row["cpp"], row["type"]
    if name.endswith("fftfreq"):
        return ["n", "d", "options"] if "double" in signature else ["n", "options"]
    if name.startswith("torch::fft::"):
        return ["signal"]
    values = {"Tensor &": "out", "const Scalar &": "scalar", "int64_t": "one",
              "IntArrayRef": "axes", "bool": "keep", "std::optional<ScalarType>": "dtype"}
    args = []
    for field in signature.split("(", 1)[1][:-1].split(", "):
        if field == "const Tensor &":
            args.append("y" if "x" in args or "::zeta" in name else "x")
        else:
            args.append(values[field])
    return args


def generate(folder):
    cases = []
    source = ['''#include <torch/fft.h>
#include <torch/special.h>
#include <torch/serialize.h>

int main(int argc, char** argv) {
    const auto options = at::TensorOptions().dtype(at::kDouble);
    const auto x = at::full({2,3}, 0.5, options);
    const auto y = at::full({2,3}, 2.0, options);
    const auto signal = at::arange(6, options).reshape({2,3});
    const at::Scalar scalar(2.0);
    const std::vector<int64_t> axes{1};
    const int64_t n = 6, one = 1;
    const double d = 0.25;
    const bool keep = true;
    const auto dtype = at::kDouble;
    std::vector<at::Tensor> results;
''']
    for row in rows(libtorch.inventory().name):
        if not row["cpp"].startswith(("torch::special::", "torch::fft::")):
            continue
        args = arguments(row)
        cases.append([row["cpp"], row["line"], args])
        source.append("    {")
        if "out" in args:
            source.append("        auto out = at::empty({0}, options);")
        source.append(f'        results.push_back({row["cpp"]}({", ".join(args)}));')
        source.append("    }")
    source.append("    torch::save(results, argv[1]);\n}")
    (folder / "cases.json").write_text(json.dumps(cases))
    (folder / "reference.cpp").write_text("\n".join(source))


if __name__ == "__main__":
    root = Path(os.environ["LIBTORCH"]).resolve()
    directory = Path(sys.argv[1]).resolve()
    directory.mkdir(exist_ok=True, parents=True)
    generate(directory)
    subprocess.run([os.environ.get("CXX", "c++"), f"-std={libtorch.cxx_standard()}",
                    f"-I{root}/include", f"-I{root}/include/torch/csrc/api/include",
                    str(directory / "reference.cpp"), f"-L{root}/lib", f"-Wl,-rpath,{root}/lib",
                    "-ltorch", "-ltorch_cpu", "-lc10", "-o", str(directory / "reference")], check=True)
    subprocess.run([directory / "reference", directory / "expected.pt"], check=True)
