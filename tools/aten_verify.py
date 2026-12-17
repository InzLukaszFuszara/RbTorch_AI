"""Compare every 1.4 ATen overload with a dispatcher schema against LibTorch C++.

Each case calls one declaration ID through a C++ pointer whose type comes from
audit/aten-overloads.tsv, so C++ overload resolution is fixed by the AST type.
Argument values come from VARIANTS. A variant gives shapes, dtypes, integers,
lists, optional values and strings, chosen from the parameter names in the
LibTorch header. The C++ program and tools/aten_verify.rb build the same inputs
from libtorch import cxx_standard
from args.txt and cases.json, so both sides compute on the same data.

Every variant runs in a forked child with a time limit. The program records the
result (dtype, sizes, strides, offset, values, aliasing of arguments), every
tensor argument after the call, the first line of a c10::Error, or a crash.
Usage, from the repository root with LIBTORCH set to LibTorch 2.8.0:

    python3 -B tools/aten_verify.py "$DIR"           # reference.cpp, cases.json, expected.jsonl
    ruby -Ilib -Iext tools/aten_verify.rb "$DIR"     # actual.jsonl (needs the --enable-audit build)
    python3 -B tools/aten_verify.py --audit "$DIR"   # audit/aten-verification.tsv
"""
import csv
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "audit"
SCHEMA = re.compile(r'struct TORCH_API \w+ \{.*? name = "(.*?)";.*? overload_name = "(.*?)";'
                    r'.*? schema_str = "(.*?)";', re.S)
# Values are skipped for uninitialized memory. Shapes, strides and aliasing are still compared.
# linalg_lstsq: LAPACK gelsy decides the rank from values that depend on buffer alignment.
# Results without comparable values: uninitialized memory, or fbgemm packed buffers holding object addresses.
UNINITIALIZED = re.compile(r"empty|resize|_unsafe_view|new_empty|_make_dep_token|_weight_norm_interface|"
                           r"_compute_linear_combination|linalg_lstsq|fbgemm_pack")
# Output tensors whose name marks integer indices.
INDEX_OUT = re.compile(r"^(indices|argmax|index|counts|inverse_indices|out1)$")
INDEX_IN = re.compile(r"^(index|indices|idx|offsets|lengths|crow_indices|col_indices|ccol_indices|"
                      r"row_indices|batch_sizes|input_lengths|target_lengths|cu_seqlens_q|cu_seqlens_k|"
                      r"repeats|boundaries|sorted_sequence|cumulative_sequence_lengths)$")
DIM = re.compile(r"^(dim|dim0|dim1|dim2|axis|axis0|axis1|start_dim|end_dim|source|destination|"
                 r"split_dim|chunk_dim|dimension)$")
SIZE = re.compile(r"^(size|sizes|shape|self_sizes|input_size|grad_input_size|output_sizes|self_size)$")

# One row per variant. dims holds the default value of dim-like parameters.
VARIANTS = [
    dict(name="matrix", shape=[2, 3], dtype="f64", fill=False, flag=False, int=1, dim=1, mod=2,
         scalar="d:2", kernel=[1], stride=[1], padding=[0], dilation=[1], out_size=[1],
         weight=[2, 3], bias=[3], names=None, equation="ij,ij->i"),
    dict(name="square", shape=[3, 3], dtype="spd", fill=True, flag=True, int=1, dim=0, mod=3,
         scalar="d:0.5", kernel=[1], stride=[1], padding=[0], dilation=[1], out_size=[2],
         weight=[3, 3], bias=[3], names=None, equation="ij,jk->ik"),
    dict(name="vector", shape=[4], dtype="f64", fill=False, flag=False, int=0, dim=0, mod=4,
         scalar="i:2", kernel=[2], stride=[1], padding=[0], dilation=[1], out_size=[2],
         weight=[4], bias=[4], names=None, equation="i,i->"),
    dict(name="image", shape=[1, 2, 4, 4], dtype="f64", fill=True, flag=False, int=1, dim=1, mod=2,
         scalar="d:1", kernel=[2, 2], stride=[1, 1], padding=[0, 0], dilation=[1, 1], out_size=[2, 2],
         weight=[2, 2, 2, 2], bias=[2], names=None, equation="abcd,abcd->ab"),
    dict(name="long", shape=[2, 3], dtype="i64", fill=False, flag=False, int=1, dim=1, mod=2,
         scalar="i:2", kernel=[1], stride=[1], padding=[0], dilation=[1], out_size=[1],
         weight=[2, 3], bias=[3], names=None, equation="ij,ij->i"),
    dict(name="named", shape=[2, 3], dtype="f64", fill=True, flag=False, int=1, dim=1, mod=2,
         scalar="d:2", kernel=[1], stride=[1], padding=[0], dilation=[1], out_size=[1],
         weight=[2, 3], bias=[3], names=["A", "B"], equation="ij,ij->i"),
    dict(name="signal", shape=[1, 2, 4], dtype="f64", fill=True, flag=False, int=1, dim=1, mod=2,
         scalar="d:1", kernel=[2], stride=[1], padding=[0], dilation=[1], out_size=[2],
         weight=[2, 2, 2], bias=[2], names=None, equation="abc,abc->ab", spatial=1),
    dict(name="volume", shape=[1, 2, 4, 4, 4], dtype="f64", fill=True, flag=False, int=1, dim=1, mod=2,
         scalar="d:1", kernel=[2, 2, 2], stride=[1, 1, 1], padding=[0, 0, 0], dilation=[1, 1, 1],
         out_size=[2, 2, 2], weight=[2, 2, 2, 2, 2], bias=[2], names=None, equation="abcde,abcde->ab", spatial=3),
]
VARIANTS += [
    dict(name="batch", shape=[2, 2, 2], dtype="f64", fill=False, flag=False, int=1, dim=1, mod=2,
         scalar="d:2", kernel=[1], stride=[1], padding=[0], dilation=[1], out_size=[1],
         weight=[2, 2, 2], bias=[2], names=None, equation="bij,bjk->bik"),
    dict(name="complex", shape=[2, 3], dtype="c128", fill=False, flag=False, int=1, dim=1, mod=2,
         scalar="d:2", kernel=[1], stride=[1], padding=[0], dilation=[1], out_size=[1],
         weight=[2, 3], bias=[3], names=None, equation="ij,ij->i"),
    dict(name="scalar", shape=[], dtype="f64", fill=False, flag=False, int=0, dim=0, mod=1,
         scalar="d:2", kernel=[1], stride=[1], padding=[0], dilation=[1], out_size=[1],
         weight=[], bias=[], names=None, equation=",->"),
]
VARIANTS[3]["spatial"] = 2
# Class indices of loss targets.
TARGET = re.compile(r"nll_loss|cross_entropy|multi_margin|multilabel_margin|ctc_loss")
SPATIAL = re.compile(r"([123])d(?:_|$)")
STRINGS = {"reduce": "sum", "reduction": "mean", "rounding_mode": "trunc", "approximate": "none",
           "side": "left", "interpolation": "linear", "ord": "fro", "UPLO": "L", "uplo": "L",
           "indexing": "ij", "norm": "backward", "padding": "valid", "mode": "reflect",
           "pad_mode": "reflect", "padding_mode": "zeros", "driver": "gelsy", "layout": "strided",
           "attr": "none", "algorithm": "none", "data_format": "ncw", "compute_mode": "none"}


# Typed declarations without a dispatcher schema that the harness also calls.
TYPED = re.compile(r"^(torch::special::|torch::fft::|torch::[a-z_0-9]+$|at::Tensor::|at::TensorBase::)")
RESULTS = {"at::Tensor", "at::Tensor &", "const at::Tensor &", "bool", "int64_t", "double", "c10::SymInt",
           "at::Scalar", "at::ScalarType", "void", "at::TensorBase", "const at::TensorBase &", "at::IntArrayRef",
           "c10::SymIntArrayRef", "size_t", "::std::vector<at::Tensor>", "::std::tuple<at::Tensor, at::Tensor>",
           "::std::tuple<at::Tensor &, at::Tensor &>"}
UNQUALIFIED = {"Tensor": "at::Tensor", "Scalar": "at::Scalar", "IntArrayRef": "at::IntArrayRef", "SymInt": "c10::SymInt",
               "TensorList": "at::TensorList", "ScalarType": "at::ScalarType", "MemoryFormat": "at::MemoryFormat",
               "TensorOptions": "at::TensorOptions", "OptionalIntArrayRef": "at::OptionalIntArrayRef",
               "SymIntArrayRef": "c10::SymIntArrayRef", "TensorBase": "at::TensorBase", "Layout": "at::Layout",
               "Device": "at::Device", "Generator": "at::Generator", "DimnameList": "at::DimnameList"}


def handles(cpp):
    """Assignment and reference counts depend on the handles each harness keeps (own tests)."""
    name = cpp.rsplit("::", 1)[1]
    return TYPED.match(cpp) is not None and (name.startswith("operator") or name.endswith("use_count"))


def normalize(ctype):
    """Spell a type of the inventory as in the ATen headers (at::, ::std::optional)."""
    ctype = re.sub(r"(?<![\w:])(" + "|".join(UNQUALIFIED) + r")\b", lambda m: UNQUALIFIED[m.group(1)], ctype)
    ctype = re.sub(r"(?<!:)\bstd::optional<", "::std::optional<", ctype)
    ctype = ctype.replace("std::string_view", "c10::string_view").replace("::c10::string_view", "c10::string_view")
    ctype = re.sub(r"(\S)&", r"\1 &", ctype) if "&" in ctype and " &" not in ctype else ctype
    return ctype


def split(params):
    result, depth, current = [], 0, ""
    for char in params:
        depth += char in "<([{" and 1 or 0
        depth -= char in ">)]}" and 1 or 0
        if char == "," and depth == 0:
            result.append(current.strip())
            current = ""
        else:
            current += char
    return result + ([current.strip()] if current.strip() else [])


def signature(text):
    head, params = text.split("(", 1)
    params, _, tail = params.rpartition(")")
    return head.strip(), split(params), tail.strip()


def rows(name):
    with (AUDIT / name).open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def schemas(include):
    found = {}
    for path in (include / "ATen/ops").glob("*_ops.h"):
        for name, overload, text in SCHEMA.findall(path.read_text(encoding="utf-8")):
            found[(name, overload)] = text
    return found


def schema_args(text):
    """Names of schema arguments, the kwarg-only outputs and the declared defaults."""
    params = split(text.split("(", 1)[1].rsplit(") ->", 1)[0])
    kw, outs, names = False, set(), []
    for param in params:
        if param == "*":
            kw = True
            continue
        kind, name = param.split("=", 1)[0].strip().rsplit(" ", 1)
        names.append(name)
        if kw and "!" in kind:
            outs.add(name)
    return names, outs


def declaration(include, row, scope):
    """Parameter names and default expressions from the header line of the declaration."""
    path = include / scope["header"]
    if not path.exists():
        path = include / "torch/csrc/api/include" / scope["header"]
    text = path.read_text(encoding="utf-8").split("\n")
    start = int(scope["line"]) - 1
    line = " ".join(text[start:start + 8])
    name = row["cpp"].rsplit("::", 1)[1]
    head = re.search(r"\b" + re.escape(name) + r"\(", line)
    if head is None:
        return None, None
    depth, end = 1, head.end()
    while depth:
        depth += {"(": 1, ")": -1}.get(line[end], 0)
        end += 1
    inner = line[head.end():end - 1]
    params = split(inner) if inner.strip() else []
    template = None
    if row["cpp"].startswith("at::symint::"):
        template = "c10::SymInt" if "c10::SymInt>" in text[int(scope["line"]) - 2] else "int64_t"
    result = []
    for param in params:
        decl, _, default = param.partition("=")
        result.append((re.split(r"[\s&*]", decl.strip())[-1], default.strip() or None))
    return result, template


def tensor(variant, k, role, name=""):
    """Token list of a tensor recipe: kind shape modulo names k."""
    shape = variant["shape"]
    kind = {"f64": "f", "spd": "s", "i64": "l", "c128": "c"}[variant["dtype"]]
    mod = variant["mod"]
    if role == "index":
        kind = "l"
    elif role == "mask":
        kind, mod = "b", 2
    elif role == "weight":
        shape = variant["weight"]
    elif role == "bias":
        shape = variant["bias"]
    if kind == "s" and shape != [3, 3]:
        kind = "f"
    names = variant["names"] if variant["names"] and len(shape) == len(variant["names"]) else None
    return {"t": kind, "shape": shape, "mod": mod, "k": k, "names": names}


def out_tensor(variant, name):
    dtype = "i64" if variant["dtype"] == "i64" or INDEX_OUT.match(name) else \
        "c128" if variant["dtype"] == "c128" else "f64"
    return {"t": "e", "dtype": dtype}


def role(name, op=""):
    if INDEX_IN.match(name) or (name == "target" and TARGET.search(op)):
        return "index"
    if name in ("mask", "attn_mask") or name.endswith("_mask"):
        return "mask"
    if "weight" in name:
        return "weight"
    if name.startswith("bias"):
        return "bias"
    return "data"


def int_list(variant, name, op=""):
    # Spatial lists follow the dimension in the operator name (LibTorch reads them without a length check).
    match = SPATIAL.search(op)
    nd = int(match.group(1)) if match else None
    if name == "padding" and "pad" in op and nd:
        return [1] * (2 * nd)
    if nd and name in ("kernel_size", "stride", "padding", "dilation", "output_size", "output_padding"):
        key = {"kernel_size": "kernel", "output_size": "out_size", "output_padding": "padding"}.get(name, name)
        return (variant[key] * 3)[:1] * nd if variant.get("spatial") != nd else variant[key]
    if SIZE.match(name):
        return variant["shape"]
    if name == "normalized_shape":
        return variant["shape"][-1:]
    if name in ("kernel_size", "stride", "padding", "dilation", "output_size", "output_padding"):
        key = {"kernel_size": "kernel", "output_size": "out_size", "output_padding": "padding"}.get(name, name)
        return variant[key]
    if name in ("split_sizes", "split_size") and variant["shape"]:
        size = variant["shape"][min(variant["dim"], len(variant["shape"]) - 1)]
        return [1, size - 1] if size > 1 else [1]
    return [variant["dim"]]


def integer(variant, name):
    if name in ("dim1", "dim2", "dim0") and len(variant["shape"]) > 1:
        return {"dim0": 0, "dim1": 0, "dim2": 1}[name]
    if name == "low":
        return 0
    if name == "high":
        return 5
    if DIM.match(name):
        return variant["dim"]
    if name in ("groups", "num_groups", "k", "n", "steps", "chunks", "sections", "repeats"):
        return 1 if name != "n" else 2
    return variant["int"]


def scalar(variant):
    kind, value = variant["scalar"].split(":")
    return {"s": kind, "v": float(value) if kind == "d" else int(value)}


def value(ctype, name, variant, k, outs, op=""):
    """Argument spec for one C++ parameter, or None when the harness has no generator."""
    fill = variant["fill"]
    opt = ctype.startswith("::std::optional<") or ctype.startswith("const ::std::optional<") \
        or ctype.startswith("at::Optional")
    if opt and not fill and ctype != "const c10::List< ::std::optional<at::Tensor>> &":
        return None if ctype in ("at::Stream",) else {"none": True}
    base = re.sub(r"^const |\s*&$", "", ctype).strip()
    base = re.sub(r"^::std::optional<(.*)>$", r"\1", base)
    base = {"at::OptionalIntArrayRef": "at::IntArrayRef", "at::OptionalSymIntArrayRef": "c10::SymIntArrayRef"}.get(base, base)
    if base == "at::Tensor":
        if ctype == "at::Tensor &" and name in outs:
            return {"tensor": out_tensor(variant, name)}
        return {"tensor": tensor(variant, k, role(name, op), name)}
    if base == "at::TensorList" or base == "at::ITensorListRef":
        return {"tensors": [tensor(variant, k, role(name)), tensor(variant, k + 1, role(name))]}
    if base == "c10::List< ::std::optional<at::Tensor>>":
        return {"opt_tensors": [tensor(variant, k, "index"), None]}
    if base in ("int64_t", "c10::SymInt"):
        return {"int": integer(variant, name)}
    if base in ("at::IntArrayRef", "c10::SymIntArrayRef"):
        return {"ints": int_list(variant, name, op)}
    if base == "bool":
        return {"bool": variant["flag"]}
    if base == "double":
        return {"double": 0.5}
    if base == "at::Scalar":
        return {"scalar": scalar(variant)}
    if base == "at::ArrayRef<at::Scalar>":
        return {"scalars": [scalar(variant), scalar(variant)]}
    if base == "at::ArrayRef<double>":
        return {"doubles": [2.0] * len(variant["kernel"])} if name != "weights" else {"doubles": [0.5, 0.5]}
    if base == "at::ScalarType":
        return {"dtype": "int64" if variant["dtype"] == "i64" else "float64"}
    if base == "at::Layout":
        return {"layout": "strided"}
    if base == "at::Device":
        return {"device": "cpu"}
    if base == "at::MemoryFormat":
        return {"memory_format": "contiguous"}
    if base == "c10::string_view":
        if name == "equation":
            return {"string": variant["equation"]}
        return {"string": STRINGS.get(name, "none")}
    if base == "at::Dimname":
        return {"dimname": "A"}
    if base == "at::DimnameList":
        return {"dimnames": ["A", "B"][:len(variant["shape"])]}
    if base == "at::TensorOptions":
        if not fill:
            return {"options": None}
        return {"options": "int64" if variant["dtype"] == "i64" else "float64"}
    if base == "at::Storage":
        return {"storage": tensor(variant, k, "data")}
    if base == "at::DeviceIndex":
        return {"int": -1}
    if base == "at::Generator":
        return {"generator": 7}
    match = re.fullmatch(r"::std::array<bool, (\d)>", base)
    if match:
        return {"bools": [True] * int(match.group(1))}
    return None


SAMPLES = AUDIT / "aten-samples.json"
SAMPLE_VARIANTS = 2  # extra variants per ID taken from tools/aten_samples.py
SAMPLE_BASE = 100  # variant numbers of the samples, after the synthetic VARIANTS
OUT_NAMES = re.compile(r"^(out\d*|result\d*|grad_input|grad_weight|grad_bias|values|indices|output|"
                       r"L|U|P|Q|R|S|V|Vh|LU|LD|pivots|info|eigenvalues|eigenvectors|solution|residuals|rank|"
                       r"singular_values|sign|logabsdet|mantissa|exponent|min|max|min_indices|max_indices|"
                       r"save_mean|save_invstd|running_mean|running_var|a|b|c|d)$")


def load_samples(path=SAMPLES):
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {name: entries for name, entries in data.items() if entries}


def captured(value):
    return isinstance(value, dict) and value.get("t") == "v"


def finite(value):
    return not isinstance(value, str)


def sample_value(ctype, value):
    """Argument spec of one captured schema value for a C++ parameter type, or None."""
    opt = ctype.startswith(("::std::optional<", "const ::std::optional<", "at::Optional"))
    if value is None:
        return {"none": True} if opt or ctype == "const c10::List< ::std::optional<at::Tensor>> &" else None
    base = re.sub(r"^const |\s*&$", "", ctype).strip()
    base = re.sub(r"^::std::optional<(.*)>$", r"\1", base)
    base = {"at::OptionalIntArrayRef": "at::IntArrayRef", "at::OptionalSymIntArrayRef": "c10::SymIntArrayRef"}.get(base, base)
    if base == "at::Tensor" and captured(value):
        return {"tensor": value}
    if base in ("at::TensorList", "at::ITensorListRef") and isinstance(value, list) and all(map(captured, value)):
        return {"tensors": value}
    if base == "c10::List< ::std::optional<at::Tensor>>" and isinstance(value, list) \
            and all(v is None or captured(v) for v in value):
        return {"opt_tensors": value}
    if base in ("int64_t", "c10::SymInt", "at::DeviceIndex") and isinstance(value, int):
        return {"int": int(value)}
    if base in ("at::IntArrayRef", "c10::SymIntArrayRef") and isinstance(value, list):
        return {"ints": [int(v) for v in value]}
    if base == "bool" and isinstance(value, (bool, int)):
        return {"bool": bool(value)}
    if base == "double" and isinstance(value, (int, float)) and not isinstance(value, bool):
        return {"double": float(value)}
    if base == "at::Scalar" and isinstance(value, dict) and "s" in value and finite(value["v"]):
        return {"scalar": value}
    if base == "at::ArrayRef<at::Scalar>" and isinstance(value, list) and all(finite(v["v"]) for v in value):
        return {"scalars": value}
    if base == "at::ArrayRef<double>" and isinstance(value, list) and all(map(finite, value)):
        return {"doubles": [float(v) for v in value]}
    if base == "c10::string_view" and isinstance(value, str):
        return {"string": value}
    if re.fullmatch(r"::std::array<bool, \d>", base) and isinstance(value, list):
        return {"bools": [bool(v) for v in value]}
    keys = {"at::ScalarType": "dtype", "at::Layout": "layout", "at::Device": "device",
            "at::MemoryFormat": "memory_format", "at::Generator": "generator"}
    if base in keys and isinstance(value, dict) and keys[base] in value:
        return value
    return None


def sample_entries(case, samples, by_name):
    """Captured argument sets for the schema of the case, also from overloads of the same operator."""
    exact = samples.get(case["schema"], [])
    if exact:
        return exact
    names = set(case["names"])
    for other in by_name.get(case["schema"].split(".")[0], []):
        keys = set(samples[other][0]) - {"__results__"}
        if keys - names <= {"self"} and all(OUT_NAMES.match(n) or n in keys or "TensorOptions" in t
                                            for n, t in zip(case["names"], case["types"])):
            return samples[other]
    return []


def sample_variant(case, entry, outs, number):
    out_index = 0
    args = []
    for ctype, name in zip(case["types"], case["names"]):
        if "TensorOptions" in ctype:
            dtype = entry.get("dtype")
            args.append({"options": dtype["dtype"] if isinstance(dtype, dict) else None})
        elif name in entry and not (name in outs and entry[name] is None):
            spec = sample_value(ctype, entry[name])
            if spec is None:
                return None
            args.append(spec)
        elif ctype == "at::Tensor &" and (name in outs or OUT_NAMES.match(name)):
            results = entry["__results__"]
            dtype = results[out_index] if out_index < len(results) and results[out_index] else "float64"
            out_index += 1
            args.append({"tensor": {"t": "e", "dtype": dtype}})
        else:
            return None
    self_spec = None
    if case["receiver"] >= 0:
        receiver = entry.get("self")
        if not (isinstance(receiver, dict) and receiver.get("t") == "v"):
            return None
        self_spec = {"tensor": receiver}
    return {"variant": number, "self": self_spec, "args": args}


def add_samples(case, outs, samples, by_name):
    if case["schema"] == "-" or case["unsupported"]:
        return
    found = 0
    for entry in sample_entries(case, samples, by_name):
        variant = sample_variant(case, entry, outs, SAMPLE_BASE + found)
        if variant:
            case["variants"].append(variant)
            found += 1
        if found == SAMPLE_VARIANTS:
            break


def cases(include):
    texts = schemas(include)
    samples = load_samples()
    by_name = {}
    for name in samples:
        by_name.setdefault(name.split(".")[0], []).append(name)
    scope = {r["id"]: r for r in rows("scope.tsv")}
    receivers = {(r["cpp"], r["type"]): int(r["receiver"]) for r in rows("tensor_overloads.tsv")}
    for row in rows("aten-overloads.tsv"):
        entry = scope[row["id"]]
        if entry["schema"] == "-" and not TYPED.match(row["cpp"]):
            continue
        result, types, tail = signature(row["type"])
        result, types = normalize(result), [normalize(t) for t in types]
        if entry["schema"] == "-":
            owner, short_name = row["cpp"].rsplit("::", 1)
            constructor = owner.rsplit("::", 1)[-1] == short_name or handles(row["cpp"])
            if not all(t in BUILDERS for t in types) or result not in RESULTS or entry["template"] == "1" \
                    or constructor or "&&" in tail:
                continue
            names, outs = [], {n for n in ("out", "result") if "Tensor &" in row["type"]}
        else:
            op, _, overload = entry["schema"].partition(".")
            names, outs = schema_args(texts[(op, overload)])
        params, template = declaration(include, row, entry)
        if entry["schema"] == "-" and (params is None or len(params) != len(types)):
            continue
        if len(params) != len(types):
            raise ValueError(f"Parameter names do not match {row['id']}")
        method = row["cpp"].startswith(("at::Tensor::", "at::TensorBase::"))
        receiver = receivers.get((row["cpp"], row["type"]), 0) if method else -1
        named = any("Dimname" in t for t in types)
        short = row["cpp"].rsplit("::", 1)[1]
        spatial = SPATIAL.search(short)
        variants = []
        for index, variant in enumerate(VARIANTS):
            if variant["names"] and not named:
                continue
            if variant.get("spatial") in (1, 3) and (not spatial or int(spatial.group(1)) != variant["spatial"]):
                continue
            args = [value(t, n, variant, i + 1, outs, short) for i, (t, (n, _)) in enumerate(zip(types, params))]
            if None in args:
                break
            self_arg = {"tensor": tensor(variant, 0, "data")} if method else None
            variants.append({"variant": index, "self": self_arg, "args": args})
        unsupported = [t for t, (n, _) in zip(types, params) if value(t, n, VARIANTS[1], 1, outs) is None]
        case = {"id": row["id"], "cpp": row["cpp"], "type": row["type"], "schema": entry["schema"],
               "ruby": row["ruby_candidates"], "result": result, "types": types, "tail": tail,
               "names": [n for n, _ in params], "defaults": [d for _, d in params], "template": template,
               "receiver": receiver, "schema_names": names,
               "values": not UNINITIALIZED.search(row["cpp"].rsplit("::", 1)[1]),
               "variants": variants if not unsupported else [],
               "unsupported": unsupported[0] if unsupported else None}
        add_samples(case, outs, samples, by_name)
        yield case


def pointer(case):
    joined = ", ".join(case["types"])
    cpp, result = case["cpp"], case["result"]
    if cpp.startswith(("at::Tensor::", "at::TensorBase::")):
        owner = cpp.rsplit("::", 1)[0]
        return f"static_cast<{result} ({owner}::*)({joined}) {case['tail']}>(&{cpp})"
    if case["template"]:
        return f"static_cast<{result} (*)({joined})>(&{cpp}<{case['template']}>)"
    return f"static_cast<{result} (*)({joined})>(&{cpp})"


BUILDERS = {
    "const at::Tensor &": "tensor_arg", "at::Tensor &": "tensor_arg", "at::TensorList": "tensor_list",
    "const at::ITensorListRef &": "tensor_list", "int64_t": "int_arg", "c10::SymInt": "symint_arg",
    "at::IntArrayRef": "int_list", "c10::SymIntArrayRef": "symint_list", "bool": "bool_arg",
    "double": "double_arg", "const at::Scalar &": "scalar_arg", "at::ScalarType": "dtype_arg",
    "at::Layout": "layout_arg", "at::Device": "device_arg", "c10::string_view": "string_arg",
    "at::Dimname": "dimname_arg", "at::DimnameList": "dimname_list", "at::TensorOptions": "options_arg",
    "const at::TensorOptions &": "options_arg",
    "at::Storage": "storage_arg", "at::DeviceIndex": "device_index_arg",
    "at::ArrayRef<at::Scalar>": "scalar_list", "const c10::List< ::std::optional<at::Tensor>> &": "optional_tensors",
    "::std::array<bool, 2>": "bools<2>", "::std::array<bool, 3>": "bools<3>", "::std::array<bool, 4>": "bools<4>",
    "const ::std::optional<at::Tensor> &": "opt<at::Tensor, tensor_arg>",
    "::std::optional<double>": "opt<double, double_arg>", "::std::optional<int64_t>": "opt<int64_t, int_arg>",
    "::std::optional<bool>": "opt<bool, bool_arg>", "::std::optional<at::ScalarType>": "opt<at::ScalarType, dtype_arg>",
    "::std::optional<at::Layout>": "opt<at::Layout, layout_arg>", "::std::optional<at::Device>": "opt<at::Device, device_arg>",
    "::std::optional<at::Generator>": "opt<at::Generator, generator_arg>",
    "::std::optional<at::MemoryFormat>": "opt<at::MemoryFormat, memory_format_arg>",
    "::std::optional<c10::string_view>": "opt<std::string, string_arg>",
    "::std::optional<c10::SymInt>": "opt<c10::SymInt, symint_arg>",
    "const ::std::optional<at::Scalar> &": "opt<at::Scalar, scalar_arg>",
    "::std::optional<at::DimnameList>": "opt_dimnames", "::std::optional<at::ArrayRef<double>>": "opt_doubles",
    "at::OptionalIntArrayRef": "opt_int_list", "at::OptionalSymIntArrayRef": "opt_symint_list",
}


def tokens(spec):
    """Flatten an argument spec to whitespace-separated tokens for the C++ reader."""
    if spec is None:
        return ["-"]
    if spec.get("none"):
        return ["-"]
    key, item = next(iter(spec.items()))
    if key in ("tensor", "storage"):
        return tensor_tokens(item)
    if key == "tensors":
        return [str(len(item))] + [tok for t in item for tok in tensor_tokens(t)]
    if key == "opt_tensors":
        return [str(len(item))] + [tok for t in item for tok in (tensor_tokens(t) if t else ["-"])]
    if key in ("int", "double"):
        return ["+", repr(item)]
    if key == "bool":
        return ["+", "1" if item else "0"]
    if key == "bools":
        return ["".join("1" if b else "0" for b in item)]
    if key in ("ints", "doubles"):
        return ["+", str(len(item))] + [repr(i) for i in item]
    if key == "scalar":
        return ["+", item["s"], repr(item["v"])]
    if key == "scalars":
        return [str(len(item))] + [tok for s in item for tok in (s["s"], repr(s["v"]))]
    if key == "dimnames":
        return ["+", str(len(item))] + item
    if key == "options":
        return [item or "-"]
    if key == "generator":
        return ["+", str(item)]
    return ["+", item]


def tensor_tokens(item):
    if item["t"] == "e":
        return ["e", item["dtype"]]
    if item["t"] == "v":
        return ["v", item["dtype"], ",".join(map(str, item["shape"])) or "_", str(len(item["values"]))] + \
            [repr(float(v)) if not isinstance(v, str) else v for v in item["values"]]
    names = ",".join(item["names"]) if item["names"] else "-"
    return [item["t"], ",".join(map(str, item["shape"])) or "_", str(item["mod"]), str(item["k"]), names]


def write_args(folder, entries):
    with (folder / "args.txt").open("w", encoding="utf-8") as stream:
        for index, case in enumerate(entries):
            for variant in case["variants"]:
                toks = [str(index), str(variant["variant"])]
                toks += tensor_tokens(variant["self"]["tensor"]) if variant["self"] else []
                toks += [tok for spec in variant["args"] for tok in tokens(spec)]
                stream.write(" ".join(toks) + "\n")


def generate(folder, include, parts=8):
    entries = [c for c in cases(include)]
    prelude = (Path(__file__).with_name("aten_verify.hpp")).read_text(encoding="utf-8")
    sources = [[prelude] for _ in range(parts)]
    table = []
    for index, case in enumerate(entries):
        if not case["variants"]:
            continue
        part = sources[index % parts]
        builders = [BUILDERS[t] for t in case["types"]]
        decls = " ".join(f"auto a{i} = {b}(in);" for i, b in enumerate(builders))
        names = [f"a{i}" for i in range(len(builders))]
        call = pointer(case)
        if case["cpp"].startswith(("at::Tensor::", "at::TensorBase::")):
            decls = "auto self = tensor_arg(in); " + decls
            lam = f"[&](auto&, auto&... v) -> decltype(auto) {{ return (self.*{call})(v...); }}"
            names = ["self"] + names
        else:
            lam = f"[&](auto&... v) -> decltype(auto) {{ return {call}(v...); }}"
        values = "true" if case["values"] else "false"
        part.append(f"void case_{index}(Input& in) {{ {decls} run({values}, {lam}{''.join(', ' + n for n in names)}); }}")
        table.append(index)
    for number, part in enumerate(sources):
        cases_here = [i for i in table if i % parts == number]
        part.append("void register_%d(std::vector<std::pair<int, Case>>& out) {%s}" % (
            number, "".join(f" out.emplace_back({i}, case_{i});" for i in cases_here)))
        (folder / f"reference_{number}.cpp").write_text("\n".join(part) + "\n", encoding="utf-8")
    main = [prelude, "".join(f"void register_{n}(std::vector<std::pair<int, Case>>&);" for n in range(parts)),
            "int main(int argc, char** argv) { std::vector<std::pair<int, Case>> table;",
            "".join(f" register_{n}(table);" for n in range(parts)),
            " return run_all(argc, argv, table); }"]
    (folder / "reference_main.cpp").write_text("\n".join(main) + "\n", encoding="utf-8")
    write_args(folder, entries)
    (folder / "cases.json").write_text(json.dumps({"variants": VARIANTS, "cases": entries}), encoding="utf-8")
    return entries


def compile_all(folder, libtorch, parts=8):
    compiler = os.environ.get("CXX", "c++")
    flags = [f"-std={cxx_standard()}", "-O0", "-w", f"-I{libtorch}/include", f"-I{libtorch}/include/torch/csrc/api/include"]
    names = [f"reference_{n}" for n in range(parts)] + ["reference_main"]

    def build(name):
        obj = folder / f"{name}.o"
        subprocess.run([compiler, *flags, "-c", str(folder / f"{name}.cpp"), "-o", str(obj)], check=True)
        return str(obj)

    with ThreadPoolExecutor(max_workers=os.cpu_count() or 2) as pool:
        objects = list(pool.map(build, names))
    subprocess.run([compiler, *objects, f"-L{libtorch}/lib", f"-Wl,-rpath,{libtorch}/lib",
                    "-ltorch_cpu", "-lc10", "-o", str(folder / "reference")], check=True)


def run(folder, shards=4):
    """Run the reference in shards inside a scratch folder (some operators create files)."""
    scratch = folder / "scratch"
    scratch.mkdir(exist_ok=True)

    def shard(number):
        with (folder / f"expected_{number}.jsonl").open("w", encoding="utf-8") as output:
            subprocess.run([folder / "reference", folder / "args.txt", str(number), str(shards)],
                           stdout=output, stderr=subprocess.DEVNULL, cwd=scratch, check=True)

    with ThreadPoolExecutor(max_workers=shards) as pool:
        list(pool.map(shard, range(shards)))
    with (folder / "expected.jsonl").open("w", encoding="utf-8") as output:
        for number in range(shards):
            output.write((folder / f"expected_{number}.jsonl").read_text(encoding="utf-8"))
            (folder / f"expected_{number}.jsonl").unlink()


if __name__ == "__main__":
    if sys.argv[1] == "--audit":
        from aten_verify_audit import write_audit
        write_audit(Path(sys.argv[2]).resolve())
        sys.exit(0)
    libtorch = Path(os.environ["LIBTORCH"]).resolve()
    directory = Path(sys.argv[1]).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    generate(directory, libtorch / "include")
    if "--no-build" not in sys.argv:
        compile_all(directory, libtorch)
        run(directory)
