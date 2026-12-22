"""Manifest of the last hand-written 1.4 bindings (audit/aten-implemented-9.tsv).

The IDs are the public 1.4 declarations that are still unmapped after batches 1-8:
operators, destructors, templates, typed at::tensor overloads, deleted Tensor&&
overloads, torch:: variable factories and declarations with types that need an
adapter. Bindings live in ext/rbtorch_ai/rest.hpp, ext/rbtorch_ai/blob.hpp,
ext/rbtorch_ai/dispatch.hpp (torch:: factories) and lib/rbtorch_ai/aten_adapters.rb.
Every ID gets exactly one Ruby path; test/aten_rest_test.rb checks that each path
exists and compares behaviour with LibTorch (tools/aten_rest_reference.cpp).
"""
import csv
import re
from collections import defaultdict
from pathlib import Path

from aten_coverage import AUDIT, MANIFESTS, rows

OUTPUT = "aten-implemented-9.tsv"
R = "RbTorchAI"

# C++ class -> Ruby class.
CLASSES = {
    "at::CPUGeneratorImpl": f"{R}::CPUGeneratorImpl", "at::Context": f"{R}::Context",
    "at::DeprecatedTypeProperties": f"{R}::DeprecatedTypeProperties",
    "at::DeprecatedTypePropertiesDeleter": f"{R}::DeprecatedTypePropertiesDeleter",
    "at::DisableRecordFunctionGuard": f"{R}::DisableRecordFunctionGuard", "at::Generator": f"{R}::Generator",
    "at::GenericPackedTensorAccessor": f"{R}::GenericPackedTensorAccessor",
    "at::GenericPackedTensorAccessorBase": f"{R}::GenericPackedTensorAccessor",
    "at::TensorAccessor": f"{R}::TensorAccessor", "at::TensorAccessorBase": f"{R}::TensorAccessor",
    "at::InferExpandGeometryResult": f"{R}::InferExpandGeometryResult", "at::IterArgs": f"{R}::IterArgs",
    "at::NoNamesGuard": f"{R}::NoNamesGuard", "at::NoTF32Guard": f"{R}::NoTF32Guard",
    "at::ObserverContext": f"{R}::ObserverContext", "at::OperandInfo": f"{R}::OperandInfo",
    "at::OptionalTensorRef": f"{R}::OptionalTensorRef", "at::Quantizer": f"{R}::C10::Quantizer",
    "at::ROCmBackwardPassGuard": f"{R}::ROCmBackwardPassGuard", "at::Range": f"{R}::ATen::Range",
    "at::RecordFunction": f"{R}::RecordFunction", "at::RecordFunctionCallback": f"{R}::RecordFunctionCallback",
    "at::RecordFunctionCallbacksEntry": f"{R}::RecordFunctionCallbacksEntry",
    "at::RecordFunctionGuard": f"{R}::RecordFunctionGuard",
    "at::SavedTensorDefaultHooks": f"{R}::SavedTensorDefaultHooks",
    "at::SplitUntil32Bit::iterator": f"{R}::SplitUntil32Bit::Iterator", "at::Tensor": f"{R}::Tensor",
    "at::TensorBase": f"{R}::Tensor", "at::TensorArg": f"{R}::TensorArg",
    "at::TensorGeometryArg": f"{R}::TensorGeometryArg", "at::TensorIteratorBase": f"{R}::TensorIterator",
    "at::TensorIteratorConfig": f"{R}::TensorIteratorConfig", "at::TensorMaker": f"{R}::TensorMaker",
    "at::TensorRef": f"{R}::TensorRef", "at::ThreadLocalStateGuard": f"{R}::ThreadLocalStateGuard",
    "at::_GeneratorRegister": f"{R}::GeneratorRegister",
    "at::GraphImplInterface": f"{R}::GraphImplInterface", "at::accelerator::Graph": f"{R}::Accelerator::Graph",
    "at::functorch::FuncTorchTLSBase": f"{R}::Functorch::FuncTorchTLSBase",
    "at::indexing::TensorIndex": f"{R}::Indexing::TensorIndex",
    "at::internal::OpaqueOptionalTensorRef": f"{R}::Internal::OpaqueOptionalTensorRef",
    "at::internal::ThreadIdGuard": f"{R}::Internal::ThreadIdGuard", "at::mt19937_engine": f"{R}::MT19937Engine",
}

# Operators -> Ruby methods (conventions of the c10 stage, KNOWLEDGE.md).
OPERATORS = {"operator==": "==", "operator!=": "!=", "operator*": "deref", "operator->": "get",
             "operator=": "assign", "operator++": "increment", "operator()": "call", "operator[]": "[]",
             "operator/": "/", "operator bool": "to_bool", "operator TensorOptions": "to_tensor_options",
             "operator+=": "add!", "operator-=": "sub!", "operator*=": "mul!", "operator/=": "div!",
             "operator&=": "bit_and!", "operator|=": "bit_or!", "operator^=": "bit_xor!"}

# Free functions -> Ruby paths and notes.
FUNCTIONS = {
    "at::GetGeneratorPrivate": (f"{R}.get_generator_private", "native", "GeneratorFunc object or nil"),
    "at::_sum_to": (f"{R}._sum_to", "native", "template over int64_t and SymInt sizes: Integer arrays"),
    "at::accelerator::isAcceleratorExcluded": (f"{R}::Accelerator.is_accelerator_excluded", "native",
                                               "variadic device types as Ruby arguments"),
    "at::check_defined": (f"{R}.check_defined", "native", "initializer_list as Ruby Array of tensors"),
    "at::check_generator": (f"{R}.check_generator", "native", "T given as RbTorchAI::CPUGeneratorImpl"),
    "at::check_intlist": (f"{R}.check_intlist", "native", "std::array<int64_t, N>: N as last argument"),
    "at::get_generator_or_default": (f"{R}.get_generator_or_default", "native",
                                     "T given as RbTorchAI::CPUGeneratorImpl"),
    "at::make_generator": (f"{R}.make_generator", "native", "Impl given as RbTorchAI::CPUGeneratorImpl, seed"),
    "at::GraphImplRegistry": (f"{R}.graph_impl_registry", "adapter",
                              "registered keys; objects come from create_graph_impl"),
    "at::indexing::set_item": (f"{R}::Indexing.set_item", "native", "T is Tensor or Scalar by the Ruby value"),
    "at::functorch::functorchTLSAccessor": (f"{R}::Functorch.functorch_tls_accessor", "native",
                                            "nil when functorch is not active"),
    "at::functorch::getCopyOfFuncTorchTLS": (f"{R}::Functorch.get_copy_of_func_torch_tls", "native",
                                             "unique_ptr owned by Ruby"),
    "at::functorch::setFuncTorchTLS": (f"{R}::Functorch.set_func_torch_tls", "native", "nil clears the state"),
    "at::get_record_function_tls_": (f"{R}.get_record_function_tls_", "native", "copy as RecordFunctionTLS"),
    "at::set_record_function_tls_": (f"{R}.set_record_function_tls_", "native", "RecordFunctionTLS"),
    "at::indexing::handleDimInMultiDimIndexing": (f"{R}::Indexing.handle_dim_in_multi_dim_indexing",
                                                  "native", "dim and specified_dims as in/out Arrays"),
    "at::inferExpandGeometry_dimvector": (f"{R}.infer_expand_geometry_dimvector", "native",
                                          "returns InferExpandGeometryResult"),
    "at::internal::launch_no_thread_state": (f"{R}::Internal.launch_no_thread_state", "native",
                                             "unexported: at::launch on the same pool; Ruby Thread runs the block"),
    "at::intraop_launch": (f"{R}.intraop_launch", "native", "Ruby Thread runs the block after LibTorch starts it"),
    "at::launch": (f"{R}.launch", "native", "Ruby Thread runs the block after LibTorch starts it"),
    "at::maybe_wrap_dims": (f"{R}.maybe_wrap_dims", "native", "Container as Ruby Array, changed in place"),
    "at::maybe_wrap_dims_n": (f"{R}.maybe_wrap_dims_n", "native", "int64_t* as Ruby Array, changed in place"),
    "at::wrap_all_dims": (f"{R}.wrap_all_dims", "native", "std::vector<int64_t>& as Ruby Array, changed in place"),
    "at::parallel_for": (f"{R}.parallel_for", "native", "chunks from at::parallel_for, block in calling thread"),
    "at::parallel_reduce": (f"{R}.parallel_reduce", "native", "ident, f and sf as Ruby values and procs"),
    "at::print": (f"{R}.print", "native", "IO receives the text of at::print"),
    "at::wrapPropagateTLSState": (f"{R}.wrap_propagate_tls_state", "adapter",
                                  "ThreadLocalState captured, ThreadLocalStateGuard around the call"),
    "at::tensor": (f"{R}::ATen.tensor_of", "native", "C++ element type as first argument"),
}

STREAMS = {  # operator<< overloads by streamed type.
    "at::BlasBackend": (f"{R}::ATen.blas_backend_to_s", "native"),
    "at::LinalgBackend": (f"{R}::ATen.linalg_backend_to_s", "native"),
    "at::ROCmFABackend": (f"{R}::ATen.rocm_fa_backend_to_s", "native"),
    "const DeprecatedTypeProperties &": (f"{R}::DeprecatedTypeProperties#to_s", "native"),
    "const Dimname &": (f"{R}::Dimname#to_s", "native"),
    "const Range &": (f"{R}::ATen::Range#to_s", "native"),
    "const Tensor &": (f"{R}::Tensor#to_s", "native"),
    "const TensorGeometryArg &": (f"{R}::TensorGeometryArg#to_s", "native"),
    "const Slice &": (f"{R}::Indexing::Slice#to_s", "native"),
    "const TensorIndex &": (f"{R}::Indexing::TensorIndex#to_s", "native"),
    "const std::vector<TensorIndex> &": (f"{R}::Indexing.tensor_indices_to_s", "native"),
}

TYPE_NAMES = [("complex<double>", "complex_double"), ("complex<float>", "complex_float"),
              ("BFloat16", "bfloat16"), ("Bool", "bool"), ("Half", "half"), ("double", "double"),
              ("float", "float"), ("int16_t", "int16"), ("int8_t", "int8"), ("uint8_t", "uint8"),
              ("int64_t", "int64"), ("<int>", "int"), ("(int", "int")]


def tensor_type(signature):
    for text, name in TYPE_NAMES:
        if text in signature:
            return name
    raise ValueError(f"Unknown at::tensor element type: {signature}")


def deleted(row):
    """Overloads with Tensor&& that TensorBody/ExpandUtils.h declare as = delete."""
    return "Tensor &&" in row["type"] and row["cpp"].startswith("at::expand_")


def method(row):
    owner, name = row["cpp"].rsplit("::", 1)
    klass = CLASSES[owner]
    base = name.split("<", 1)[0]
    short = owner.rsplit("::", 1)[1]
    if base == short:  # constructor
        if owner in ("at::TensorBase",):
            path = f"{R}::Tensor.move" if "&&" in row["type"] else f"{R}::Tensor.new"
            return path, "adapter", "TensorBase is represented by RbTorchAI::Tensor"
        if owner == "at::Generator":
            note = "nil gives an undefined generator" if "noexcept" in row["type"] or row["type"] == "void ()" \
                else "GeneratorImpl shared with the argument"
            return f"{klass}.new", "native", note
        if owner == "at::Quantizer":
            return f"{klass}.new", "native", "abstract class: raises, quantizers come from LibTorch"
        if owner == "at::indexing::TensorIndex":
            return f"{klass}.new", "adapter", "template constructor: Ruby value converted like the typed overloads"
        if owner in ("at::TensorAccessor", "at::TensorAccessorBase", "at::GenericPackedTensorAccessor",
                     "at::GenericPackedTensorAccessorBase"):
            return f"{klass}.new", "native", "PtrType as tensor; sizes and strides checked against its storage"
        return f"{klass}.new", "native", "typed C++ call"
    if name.startswith("~"):
        return f"{klass}#close", "native" if owner != "at::ObserverContext" else "adapter", "destructor"
    if re.match(r"operator(?![A-Za-z0-9_])", name):
        op = OPERATORS[name]
        note = "operator"
        if owner in ("at::Tensor", "at::TensorBase") and name == "operator=":
            if row["type"].endswith(") &&"):  # rvalue-qualified: writes into the tensor
                return f"{klass}#assign_values", "native", "rvalue assignment fills the tensor (copy_/fill_)"
            if "Tensor &&" in row["type"] or "TensorBase &&" in row["type"]:
                return f"{klass}#assign", "native", "move assignment: the argument handle is released"
            return f"{klass}#assign", "native", "handle assignment"
        if owner == "at::DeprecatedTypePropertiesDeleter":
            return f"{klass}#call", "adapter", "registry objects are not freed: the Ruby handle is closed"
        if owner == "at::IterArgs":
            return f"{klass}#apply", "adapter", "Array, C10::List and C10::IListRef are expanded"
        if owner == "at::TensorAccessor" or owner == "at::GenericPackedTensorAccessor":
            note = "bounds-checked element or sub-accessor"
        return f"{klass}#{op}", "native", note
    ruby_name = re.sub(r"(?<!^)(?=[A-Z])", "_", base).lower()
    if owner == "at::IterArgs":
        return f"{klass}#{ruby_name}", "adapter", "mixin for Ruby classes that define call(value)"
    if owner == "at::Tensor" and base == "m":
        return f"{klass}#m", "adapter", "callable receives the tensor and the arguments"
    if owner == "at::Tensor" and base == "data":
        return f"{klass}#typed_data_ptr", "native", "T given as dtype"
    if owner == "at::RecordFunction" and base == "before":
        return f"{klass}#before", "native", ("FunctionDescriptor as String, Symbol or FunctionSchema; "
                                              "name interned, inputs kept by RecordFunction::Inputs")
    if owner == "at::TensorIteratorBase" and base in ("for_each", "serial_for_each", "parallel_reduce",
                                                     "foreach_reduced_elt"):
        return f"{klass}#{base}", "native", "block gets byte offsets, strides and sizes; runs serially in Ruby"
    if owner == "at::TensorBase" and base == "const_data_ptr":
        return f"{klass}#typed_const_data_ptr", "native", "T given as dtype"
    if owner == "at::Context" and base == "getLevelZero":
        return f"{klass}.get_level_zero", "native", "raises without XPU"
    if owner == "at::Context" and base == "getNVRTC":
        return f"{klass}#get_nvrtc", "native", "raises without CUDA"
    if owner == "at::Generator" and base == "pyobj":
        return f"{klass}#pyobj", "native", "nil without Python"
    accessors = {"accessor", "packed_accessor", "packed_accessor32", "packed_accessor64", "generic_packed_accessor"}
    if base in accessors:
        return f"{klass}#{base}", "native", "T and N given as dtype and dimension count"
    if owner == "at::TensorMaker":
        return f"{klass}#{ruby_name}", "native", "setters return the maker; callbacks run in RbTorchAI.poll_callbacks"
    if owner == "at::SavedTensorDefaultHooks" and base in ("get_hooks", "pop_hooks", "push_hooks"):
        return f"{klass}.{base}", "native", "Python hooks: raises without Python"
    if owner == "at::SavedTensorDefaultHooks":
        return f"{klass}.{base}", "native", "copy as SavedTensorDefaultHooksTLS"
    return f"{klass}#{ruby_name}", "native", "typed C++ call"


def binding(row):
    cpp = row["cpp"]
    if deleted(row):
        name = cpp.rsplit("::", 1)[1]
        return f"{R}.{name}", "adapter", "C++ overload is deleted (= delete); Ruby uses the const Tensor& overload"
    if cpp.startswith("torch::"):
        name = cpp.split("::", 1)[1]
        if name == "from_blob":
            return f"{R}.from_blob", "adapter", "values copied; strides, options and deleter via TensorMaker"
        return f"{R}.{name}", "native", "torch:: variable factory: requires_grad and TensorOptions accepted"
    if cpp == "at::tensor":
        return FUNCTIONS[cpp][0], "native", f"tensor_of(:{tensor_type(row['type'])}, ...)"
    if cpp in ("at::operator<<", "at::indexing::operator<<"):
        streamed = row["type"].split("(std::ostream &, ", 1)[1].rstrip(")")
        path, kind = STREAMS[streamed]
        return path, kind, "operator<< as text"
    if cpp in ("at::operator==", "at::operator!="):
        return f"{R}::Dimname#{OPERATORS[cpp.rsplit('::', 1)[1]]}", "native", "operator"
    if cpp.startswith("at::symint::"):
        name = cpp.rsplit("::", 1)[1]
        symbolic = "SymInt" in row["type"].split("(", 1)[0]
        return f"{R}::Symint.{name}", "native", ("pass :symint for the c10::SymInt specialization" if symbolic
                                                  else "int64_t specialization")
    if cpp in FUNCTIONS:
        return FUNCTIONS[cpp]
    return method(row)


def open_rows():
    done = set()
    for name in MANIFESTS:
        if name != OUTPUT:
            done.update(r["id"] for r in rows(name))
    for row in rows("scope.tsv"):
        if row["stage"] == "1.4" and row["status"] == "public" and row["ruby_candidate"] == "-" \
                and row["id"] not in done:
            yield row


def manifest():
    entries = []
    for row in open_rows():
        ruby, kind, note = binding(row)
        entries.append({"id": row["id"], "cpp": row["cpp"], "type": row["type"], "ruby": ruby,
                        "binding": kind, "scope": note})
    with (AUDIT / OUTPUT).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, ["id", "cpp", "type", "ruby", "binding", "scope"], delimiter="\t",
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(entries)
    return entries


MODULES = {"ATen", "C10", "Indexing", "Internal", "Functorch", "Symint", "Accelerator",
           "SavedTensorDefaultHooks", "IterArgs"}


def write_doc(entries):
    """RDoc for the paths of batch 9 (lib/rbtorch_ai/aten_rest.rb, not loaded at run time)."""
    grouped = defaultdict(lambda: defaultdict(list))
    for entry in entries:
        owner, separator, name = re.split(r"([.#])", entry["ruby"], maxsplit=1)
        text = f"{entry['cpp']}: {entry['type']}"
        grouped[(owner, separator == "#")][name].append((text, f"{entry['binding']}: {entry['scope']}"))
    doc = ["# frozen_string_literal: true", "", "# Generated by tools/aten_rest.py", "module RbTorchAI"]
    for (owner, instance), methods in sorted(grouped.items()):
        parts = owner.split("::")[1:]
        if parts:
            kind = "metody instancji" if instance else "metody modułu"
            doc += ["", f"  # Ostatnie deklaracje ATen 1.4 ({kind})."]
        for depth, part in enumerate(parts):
            doc.append(f"{'  ' * (depth + 1)}{'module' if part in MODULES else 'class'} {part}")
        indent = "  " * (len(parts) + 1)
        for number, (name, variants) in enumerate(sorted(methods.items())):
            if number:
                doc.append("")
            tag = "method" if instance else "singleton-method"
            doc += [f"{indent}##", f"{indent}# :{tag}: {name}", f"{indent}#"]
            doc += [f"{indent}#   {text}" for text, _ in variants]
            doc += [f"{indent}#", f"{indent}# " + "; ".join(sorted({note for _, note in variants}))]
        for depth in reversed(range(len(parts))):
            doc.append(f"{'  ' * (depth + 1)}end")
    doc.append("end")
    path = Path(__file__).resolve().parents[1] / "lib/rbtorch_ai/aten_rest.rb"
    path.write_text("\n".join(doc) + "\n", encoding="utf-8")


if __name__ == "__main__":
    found = manifest()
    write_doc(found)
    kinds = {}
    for entry in found:
        kinds[entry["binding"]] = kinds.get(entry["binding"], 0) + 1
    print(len(found), kinds)
