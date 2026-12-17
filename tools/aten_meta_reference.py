"""Compare RbTorchAI::Meta outputs with direct calls of at::meta::structured_*::meta.

The program derives its own probe from each structured class, allocates the
outputs requested through set_output_* (as LibTorch functional registrations do)
and calls meta with the deterministic inputs of tools/aten_ops_reference.py.
It records dtype, sizes and strides of the outputs, or the rejection.
Usage: python3 -B tools/aten_meta_reference.py "$RBTORCH_ATEN_META_REFERENCE"
"""
import json
import os
import subprocess
import sys
from pathlib import Path

from libtorch import cxx_standard
from aten_meta import classes
from aten_ops import schemas
from aten_ops_reference import MAIN, PRELUDE, signature, value

PROBE = r'''
#include <ATen/TensorIterator.h>
#include <ATen/TensorMeta.h>
%s

template <class Base>
struct Probe final : Base {
    std::array<at::Tensor, 8> outputs;
    void store(int64_t i, at::IntArrayRef sizes, at::IntArrayRef strides, at::TensorOptions options) {
        outputs.at(i) = strides.empty() ? at::empty(sizes, options) : at::empty_strided(sizes, strides, options);
    }
    void set_output_strided(int64_t i, at::IntArrayRef sizes, at::IntArrayRef strides,
                            at::TensorOptions options, at::DimnameList names) override {
        store(i, sizes, strides, options);
        if constexpr (std::is_base_of_v<at::TensorIteratorBase, Base>)
            Base::set_output_raw_strided(i, sizes, strides, options, names);
    }
    void set_output_raw_strided(int64_t i, at::IntArrayRef sizes, at::IntArrayRef strides,
                                at::TensorOptions options, at::DimnameList names) override {
        store(i, sizes, strides, options);
        if constexpr (std::is_base_of_v<at::TensorIteratorBase, Base>)
            Base::set_output_raw_strided(i, sizes, strides, options, names);
    }
    const at::Tensor& maybe_get_output(int64_t i) override { return outputs.at(i); }
    std::vector<at::Tensor> defined() const {
        std::vector<at::Tensor> result;
        for (const auto& item : outputs) if (item.defined()) result.push_back(item);
        return result;
    }
};
'''


def generate(folder):
    items = classes(schemas())
    headers = "\n".join(sorted({f"#include <{item['header']}>" for item in items}))
    source, entries = [PRELUDE.replace("using Case", PROBE % headers + "\nusing Case")], []
    for item in items:
        row = next(r for r in item["rows"] if r["cpp"].endswith("::meta"))
        _, params, _ = signature(row["type"])
        args = [value(param, index, False) for index, param in enumerate(params)]
        if None in args:
            continue
        names = [f"a{i}" for i in range(len(args))]
        decls = "".join(f" auto {n} = {e};" for n, (e, _) in zip(names, args))
        probe = f"Probe<at::meta::{item['struct']}>"
        call = f"[&](auto&... v) {{ {probe} p; p.meta(v...); return p.defined(); }}"
        source.append(f"static void case_{len(entries)}(int i) {{{decls} run(i, false, {call}, {', '.join(names)}); }}")
        entries.append({"ruby": item["ruby"], "id": row["id"], "args": [spec for _, spec in args]})
    source.append(MAIN % ", ".join(f"case_{i}" for i in range(len(entries))))
    (folder / "reference.cpp").write_text("\n".join(source) + "\n", encoding="utf-8")
    (folder / "cases.json").write_text(json.dumps(entries), encoding="utf-8")


if __name__ == "__main__":
    libtorch = Path(os.environ["LIBTORCH"]).resolve()
    directory = Path(sys.argv[1]).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    generate(directory)
    subprocess.run([os.environ.get("CXX", "c++"), f"-std={cxx_standard()}", "-O0", "-w", f"-I{libtorch}/include",
                    str(directory / "reference.cpp"), f"-L{libtorch}/lib", f"-Wl,-rpath,{libtorch}/lib",
                    "-ltorch_cpu", "-lc10", "-o", str(directory / "reference")], check=True)
    with (directory / "expected.jsonl").open("w", encoding="utf-8") as output:
        subprocess.run([directory / "reference"], stdout=output, check=True)
