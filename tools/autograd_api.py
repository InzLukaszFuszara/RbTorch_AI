"""Manifest of the 1.5 autograd bindings (audit/autograd-implemented.tsv,
IDs without a path in audit/autograd-open.tsv).

Every public declaration of stage 1.5 in audit/scope.tsv (torch::autograd, the profiler
headers of torch/csrc/autograd and the hook/backward members of at::Tensor) gets exactly
one Ruby path. Bindings live in ext/rbtorch_ai/autograd_api.hpp and the files it includes
(autograd_nodes.hpp, autograd_engine.hpp, autograd_meta.hpp, autograd_profiler.hpp),
ext/rbtorch_ai/autograd.hpp, ext/rbtorch_ai/gvl.hpp and lib/rbtorch_ai/autograd.rb.
test/autograd_api_test.rb checks that each path exists and compares behaviour with
LibTorch (tools/autograd_reference.cpp).

Usage: python3 tools/autograd_api.py  (writes the manifest, prints counts)
"""
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIT = ROOT / "audit"
OUTPUT = "autograd-implemented.tsv"
OPEN = "autograd-open.tsv"
R = "RbTorchAI"
A = f"{R}::Autograd"
P = f"{A}::Profiler"

# C++ class -> Ruby class.
CLASSES = {
    "at::Tensor": f"{R}::Tensor", "at::TensorBase": f"{R}::Tensor",
    "torch::autograd::profiler::LegacyEvent": f"{P}::LegacyEvent",
    "torch::autograd::profiler::KinetoEvent": f"{P}::KinetoEvent",
    "torch::autograd::profiler::ProfilerResult": f"{P}::ProfilerResult",
    "torch::autograd::profiler::RangeEventList": f"{P}::RangeEventList",
    "torch::autograd::profiler::RecordProfile": f"{P}::RecordProfile",
    "torch::autograd::profiler::TLSLegacyProfilerGuard": f"{P}::TLSLegacyProfilerGuard",
    "torch::autograd::profiler::ProfilerDisableOptions": f"{P}::ProfilerDisableOptions",
    "torch::autograd::GraphTask::ExecInfo::Capture::GradCaptureHook": f"{A}::GraphTask::ExecInfo::Capture::GradCaptureHook",
    "torch::autograd::GraphTask::ExecInfo::Capture": f"{A}::GraphTask::ExecInfo::Capture",
    "torch::autograd::GraphTask::ExecInfo": f"{A}::GraphTask::ExecInfo",
    "torch::autograd::utils::DelayWarningHandler": f"{A}::Utils::DelayWarningHandler",
    "torch::autograd::AnomalyMode": f"{A}::AnomalyMode",
    "torch::autograd::AutogradContext": f"{A}::AutogradContext",
}

OPERATORS = {"operator()": "call", "operator==": "==", "operator!=": "!=", "operator=": "assign",
             "operator[]": "[]"}

# Modules whose members are singleton functions (static members or namespaces).
STATIC = {"torch::autograd::AnomalyMode", "torch::autograd::ForwardADLevel::get_by_idx",
          "torch::autograd::ForwardADLevel::get_next_idx", "torch::autograd::ForwardADLevel::has_any_level", "torch::autograd::ForwardADLevel::release_idx",
          "torch::autograd::ForwardADLevel::try_get_by_idx", "torch::autograd::ForwardGrad::undef_grad",
          "torch::autograd::Function::apply", "torch::autograd::InputBuffer::variables",
          "torch::autograd::profiler::LegacyEvent::fromIValue"}

GIL = "engine runs without the GVL; Ruby callbacks take it back (gvl.hpp)"
OWN = "LibTorch symbol not exported: reimplemented from v2.15.0 sources in autograd_engine.hpp"
NOTES = {
    "torch::autograd::GraphTask": OWN + "; current task kept in the binding's thread-local",
    "torch::autograd::GraphTaskGuard": OWN + "; block form restores the previous task",
    "torch::autograd::NodeGuard": "LibTorch symbol not exported: own thread-local current node, read first by get_current_node",
    "torch::autograd::ChainedViewFunc": "LibTorch symbol not exported: reimplemented from v2.15.0 sources in autograd_meta.hpp",
    "torch::autograd::utils::DelayWarningHandler": OWN,
    "torch::autograd::CppFunctionTensorPreHook": "hooks are Ruby Procs; " + OWN,
    "torch::autograd::CppFunctionSingleTensorPreHook": "hook is a Ruby Proc or block; " + OWN,
    "torch::autograd::TypeAndSize": "zeros reimplemented (inline at::zeros_symint)",
    "torch::autograd::InputBuffer": "variables reimplemented (not exported); add with optional streams",
    "torch::autograd::InputMetadata": "reduce_grad returns the reduced tensor; the Ruby argument is not rebound",
    "torch::autograd::VariableHooks": "called through at::impl::GetVariableHooks() (VariableHooks is not exported)",
    "torch::autograd::Scatter": "CUDA only: raises in a build without RBTORCH_CUDA",
    "torch::autograd::Gather": "CUDA only: raises in a build without RBTORCH_CUDA",
    "torch::autograd::profiler::ProfilerResult": "unique_ptr owned by Ruby; save needs a Kineto trace",
    "torch::autograd::profiler::KinetoEvent": "event copied from ProfilerResult",
    "torch::autograd::profiler::LegacyEvent": "copy owned by Ruby",
    "torch::autograd::profiler::RecordProfile": "guard: block form, path String or IO",
    "torch::autograd::profiler::TLSLegacyProfilerGuard": "guard: block form, callback Proc gets RangeEventList",
    "torch::autograd::SavedVariableHooks": "pack and unpack are Ruby Procs; " + GIL,
    "torch::autograd::FunctionPreHook": "Ruby subclass or Proc; " + GIL,
    "torch::autograd::FunctionPostHook": "Ruby subclass or Proc; " + GIL,
    "torch::autograd::PostAccumulateGradHook": "Ruby subclass or Proc; " + GIL,
    "torch::autograd::GraphTask::ExecInfo::Capture::GradCaptureHook": "Ruby Proc; " + GIL,
    "torch::autograd::Node": "shared_ptr; one Ruby object per node; Ruby subclasses define apply",
    "torch::autograd::TraceableFunction": "Ruby subclass of Node",
    "torch::autograd::CppNode": "CppNode<RubyFunction> created by Function.apply",
    "torch::autograd::AutogradContext": "context passed to forward/backward of a Ruby Function",
    "torch::autograd::Function": "Ruby class with self.forward(ctx, inputs) and self.backward(ctx, grads); " + GIL,
}
FUNCTION_NOTES = {
    "backward": GIL, "grad": GIL,
    "get_current_graph_task_execution_order": "binding's own current task first, else LibTorch; execution order reimplemented",
    "add_node_to_current_graph_task_exec_info": "binding's own current task first, else LibTorch",
    "get_current_node": "NodeGuard of the binding first, else LibTorch",
    "collect_next_edges": "variadic: Ruby arguments (Tensors, Arrays, nil)",
    "compute_requires_grad": "variadic: Ruby arguments (Tensors, Arrays, nil)",
    "extract_vars": "variadic: Ruby arguments; returns [is_var, list]",
    "to_output_type": "T given as :variable or :variable_list",
    "wrap_outputs": "function_constructor is a block returning a Node",
    "_wrap_outputs": "jvp_user_function is a Proc; view_as_self_fn as Proc",
    "fire_node_creation_hooks": "runs the hooks of the thread that have not run for the node yet",
    "get_current_input_grad_buffers": "graph task of the engine; nil for a buffer that cannot be updated in place",
    "maybe_override_stale_capture_stream": OWN,
    "deleteNode": "Ruby handle released; the node is freed when unused",
}


def snake(name):
    if name.startswith("DO_NOT_USE_DEPRECATED_"):
        return name.lower()
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()


def class_path(owner):
    if owner in CLASSES:
        return CLASSES[owner]
    return f"{A}::{owner.rsplit('::', 1)[1]}"


def function(row):
    cpp = row["cpp"]
    namespace, name = cpp.rsplit("::", 1)
    ruby = snake(name)
    if namespace == "torch::autograd::profiler":
        return f"{P}.{ruby}", "native", "C++ ostream given as IO" if "ostream" in row["type"] else "typed C++ call"
    if namespace == "torch::autograd::forward_ad":
        return f"{A}::ForwardAD.{ruby}", "native", "typed C++ call"
    if namespace == "torch::autograd::utils":
        return f"{A}::Utils.{ruby}", "native", "typed C++ call"
    if name.startswith("CppNode_"):
        return f"{A}.{snake(name)}", "native", "Ruby Function class instead of T"
    if name in ("backward", "grad"):
        return f"{A}.{name}", "adapter", FUNCTION_NOTES[name]
    if name.startswith("isFwGradDefinedTensorList"):
        return f"{A}.is_fw_grad_defined_tensor_list", "native", "Array or C10::List of optional tensors"
    if name in ("autogradNotImplementedFallback", "autogradNotImplementedInplaceOrViewFallback",
                "basicAutogradNotImplementedFallback"):
        return f"{A}.{ruby}", "native", "RbTorchAI::CppFunction for Library#impl_function"
    return f"{A}.{ruby}", "native", FUNCTION_NOTES.get(name, FUNCTION_NOTES.get(ruby, "typed C++ call"))


def method(row):
    owner, name = row["cpp"].rsplit("::", 1)
    klass = class_path(owner)
    short = owner.rsplit("::", 1)[1]
    note = NOTES.get(owner, "typed C++ call")
    if owner == "at::Tensor" and name == "backward":
        return f"{klass}#backward", "adapter", GIL
    if owner in ("at::Tensor", "at::TensorBase"):
        return f"{klass}#{name}", "native", "hook is a Ruby block; template overloads by block result (nil keeps the gradient)"
    if name == short:
        return f"{klass}.new", "native", note
    if name.startswith("~"):
        return f"{klass}#close", "native", "destructor: " + note
    if owner in ("torch::autograd::Scatter", "torch::autograd::Gather") and name == "apply":
        return f"{klass}#call", "native", "Node#call runs apply; " + note
    if owner == "torch::autograd::Node" and "pyobj" in name:
        return f"{klass}#{snake(name)}", "native", "slot address or PyObject counters; the counters need a Python interpreter"
    if name == "retrieve_unpack_hook":
        return f"{klass}#{name}", "native", "address of the PyObject, nil without a Python hook"
    if name in ("structuredInputShapes", "structuredInputStrides"):
        return f"{klass}#{snake(name)}", "native", "sizes of a tensor or an Array of sizes for a tensor list"
    if name.startswith("operator"):
        return f"{klass}#{OPERATORS[name]}", "native", note
    if owner in STATIC or row["cpp"] in STATIC:
        return f"{klass}.{snake(name)}", "native", note
    return f"{klass}#{snake(name)}", "native", note


def binding(row):
    owner = row["cpp"].rsplit("::", 1)[0]
    if owner in ("torch::autograd", "torch::autograd::profiler", "torch::autograd::forward_ad",
                 "torch::autograd::utils"):
        return function(row)
    return method(row)


def rows(name):
    with (AUDIT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def manifest():
    entries = []
    for row in rows("scope.tsv"):
        if row["stage"] != "1.5" or row["status"] != "public":
            continue
        ruby, kind, note = binding(row)
        entries.append({"id": row["id"], "cpp": row["cpp"], "type": row["type"], "profiles": row["profiles"],
                        "ruby": ruby, "binding": kind, "scope": note})
    with (AUDIT / OUTPUT).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, ["id", "cpp", "type", "profiles", "ruby", "binding", "scope"],
                                delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(entries)
    with (AUDIT / OPEN).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, ["id", "cpp", "type"], delimiter="\t", lineterminator="\n",
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(e for e in entries if e["ruby"] == "-")
    return entries


MODULES = {"RbTorchAI", "Autograd", "Profiler", "AnomalyMode", "ForwardAD", "Utils"}


def write_doc(entries):
    """RDoc for every path (lib/rbtorch_ai/autograd_api.rb, not loaded at run time)."""
    grouped = defaultdict(lambda: defaultdict(list))
    for entry in entries:
        owner, separator, name = re.split(r"([.#])", entry["ruby"], maxsplit=1)
        text = f"{entry['cpp']}: {entry['type']}"
        grouped[(owner, separator == "#")][name].append((text, f"{entry['binding']}: {entry['scope']}"))
    doc = ["# frozen_string_literal: true", "", "# Generated by tools/autograd_api.py", "module RbTorchAI"]
    for (owner, instance), methods in sorted(grouped.items()):
        parts = owner.split("::")[1:]
        kind = "metody instancji" if instance else "metody modułu"
        doc += [""] if len(doc) > 4 else []
        for depth, part in enumerate(parts):
            if depth == len(parts) - 1:
                doc.append(f"{'  ' * (depth + 1)}# Autograd 1.5 ({kind}).")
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
    (ROOT / "lib/rbtorch_ai/autograd_api.rb").write_text("\n".join(doc) + "\n", encoding="utf-8")


if __name__ == "__main__":
    result = manifest()
    write_doc(result)
    print(f"{OUTPUT}: {len(result)} IDs", dict(Counter(e["binding"] for e in result)))
