"""Manifest of the 1.9 bindings: extensions and hardware configurations (audit/ext-implemented.tsv,
IDs without a verified path in audit/ext-open.tsv with the reason) and the RDoc of every path
(lib/rbtorch_ai/ext_api.rb, not loaded at run time).

Every public declaration of stage 1.9 in audit/scope.tsv gets exactly one Ruby path.
native = the call reaches the C++ object or function of LibTorch (ext/rbtorch_ai/ext_*.cpp,
autograd_dynamo.hpp, custom.cpp, registration.cpp, stable.cpp, ...); adapter = Ruby or extension
code with the semantics of the header, used where LibTorch does not export the symbol (copied
from the v2.8.0 sources) or where a C++ template or form has no Ruby counterpart.

Paths are resolved against the loaded classes of each build variant: tools/ext_methods.rb prints
them (JSON). CPU-profile declarations resolve in the CPU build, cuda-profile ones in the
--enable-cuda build and python-profile ones in the --enable-python build, so the manifest only
names methods that exist in the variant that has to provide them. XPU declarations are compiled
(ext_cuda.cpp with RBTORCH_XPU and the SYCL headers) but cannot be linked or loaded here: no
libc10_xpu/libtorch_xpu and no Intel GPU, so they stay in ext-open.tsv with that reason.
test/ext_api_test.rb checks every path and compares behaviour with LibTorch
(tools/ext_reference.cpp, audit/ext-reference.tsv).

Usage: ruby -I<build> -Ilib tools/ext_methods.rb > /tmp/ext-cpu.json (also cuda and python builds)
       python3 -B tools/ext_api.py /tmp/ext-cpu.json /tmp/ext-cuda.json /tmp/ext-python.json
"""
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIT = ROOT / "audit"
R = "RbTorchAI"
PY = f"{R}::Python"
# C++ namespace and class parts -> Ruby constant names.
NAMES = {"enumtype": "Enumtype", "_compute_enum_name": "ComputeEnumName", "utils": "Utils",
         "torch_dispatch_mode": "TorchDispatchMode", "mps": "Mps", "cuda": "Cuda", "xpu": "Xpu",
         "nested": "Nested", "aot_inductor": "AotInductor", "inductor": "Inductor", "dynamo": "Dynamo",
         "autograd": "Autograd", "stable": "Stable", "unwind": "Unwind", "python": "Python", "arg": "Arg",
         "tcputil": "Tcputil", "CppCommHookInterface<T>": "CppCommHookInterface",
         "_AllReduceBySumCommHook": "AllReduceBySumCommHook", "_SupplementBase": "SupplementBase",
         "CUDACachingAllocator": "CUDACachingAllocator"}
OPERATORS = {"operator==": ["=="], "operator!=": ["!="], "operator()": ["call"], "operator=": ["assign"],
             "operator<": ["<"], "operator<<": ["to_s", "capture_status_to_s"], "operator[]": ["[]"],
             "operator*": ["deref"], "operator->": ["get", "deref"]}
CONVERSIONS = {"operator AtenTensorOpaque *": "to_handle", "operator Stream": "to_stream", "operator CUstream_st *":
               "to_cuda_stream_t", "operator sycl::queue &": "to_sycl__queue_ref",
               "operator sycl::queue *": "to_sycl__queue_ptr"}
# Declarations whose Ruby path is not found by the name rules (C++ id -> path); a list picks by type.
EXPLICIT = {
    "torch::class_::class_": f"{R}::Class_.new",
    "torch::class_::def": f"{R}::Class_#def",
    "torch::class_::def_static": f"{R}::Class_#def_static",
    "torch::class_::def_property": f"{R}::Class_#def_property",
    "torch::class_::def_readonly": f"{R}::Class_#def_readonly",
    "torch::class_::def_readwrite": f"{R}::Class_#def_readwrite",
    "torch::class_::def_pickle": f"{R}::Class_#def_pickle",
    "torch::class_::_def_unboxed": f"{R}::Class_#_def_unboxed",
    "torch::selective_class_": f"{R}.selective_class_",
    "torch::schema": f"{R}.schema",
    "torch::dispatch": f"{R}.dispatch",
    "torch::init": f"{R}.init",
    "torch::make_custom_class": f"{R}.make_custom_class",
    "torch::getCustomClass": f"{R}.get_custom_class",
    "torch::isCustomClass": f"{R}.is_custom_class",
    "torch::registerCustomClass": f"{R}.register_custom_class",
    "torch::registerCustomClassMethod": f"{R}.register_custom_class_method",
    "torch::customClassSchemasForBCCheck": f"{R}.custom_class_schemas_for_bc_check",
    "torch::getAllCustomClassesNames": f"{R}.get_all_custom_classes_names",
    "torch::apply": f"{R}.apply",
    "torch::unpack": f"{R}.unpack",
    "torch::count_tensors": f"{R}.count_tensors",
    "torch::count_variables": f"{R}.count_variables",
    "torch::equal_if_defined": f"{R}.equal_if_defined",
    "torch::pickle_save": f"{R}.pickle_save",
    "torch::pickle_load": f"{R}.pickle_load",
    "torch::arg::none": f"{R}::Arg.none",
    "torch::arg::operator=": f"{R}::Arg#assign",
    "torch::PyTorchError::PyTorchError": f"{PY}::PyTorchError.attribute_error",
    "torch::TypeError::TypeError": f"{PY}::PyTorchError.type_error",
    "torch::PyTorchError::what": f"{PY}::PyTorchError#what",
    "torch::PyTorchError::python_type": f"{PY}::PyTorchError#python_type",
    "torch::TypeError::python_type": f"{PY}::PyTorchError#python_type",
    "torch::AttributeError::python_type": f"{PY}::PyTorchError#python_type",
    "torch::PyWarningHandler::PyWarningHandler": f"{PY}::PyWarningHandler.new",
    "torch::PyWarningHandler::~PyWarningHandler": f"{PY}::PyWarningHandler#close",
    "torch::PyWarningHandler::set_in_exception": f"{PY}::PyWarningHandler#set_in_exception",
    "torch::PyWarningHandler::InternalHandler::process": f"{PY}::PyWarningHandler::InternalHandler#process",
    "torch::PyWarningHandler::InternalHandler::~InternalHandler": f"{PY}::PyWarningHandler::InternalHandler#close",
    "c10::cuda::operator<<": [("CaptureStatus", f"{R}::C10::Cuda.capture_status_to_s"),
                              ("CUDAStream", f"{R}::C10::Cuda::CUDAStream#to_s")],
    "c10::xpu::operator<<": f"{R}::C10::Xpu::XPUStream#to_s",
    "c10::cuda::GetDevice": f"{R}::C10::Cuda.get_device",
    "c10::cuda::GetDeviceCount": f"{R}::C10::Cuda.get_device_count",
    "c10::cuda::SetDevice": f"{R}::C10::Cuda.set_device_raw",
    "c10::cuda::MaybeSetDevice": f"{R}::C10::Cuda.maybe_set_device",
    "c10::cuda::ExchangeDevice": f"{R}::C10::Cuda.exchange_device",
    "c10::cuda::MaybeExchangeDevice": f"{R}::C10::Cuda.maybe_exchange_device",
    "c10::cuda::SetTargetDevice": f"{R}::C10::Cuda.set_target_device",
    "c10::cuda::getCurrentCUDAStream": f"{R}::C10::Cuda.get_current_cudastream",
    "c10::cuda::setCurrentCUDAStream": f"{R}::C10::Cuda.set_current_cudastream",
    "c10::cuda::getDefaultCUDAStream": f"{R}::C10::Cuda.get_default_cuda_stream",
    "c10::cuda::WarningState::get_sync_debug_mode": f"{R}::C10::Cuda::WarningState#get_sync_debug_mode",
    "c10::cuda::WarningState::set_sync_debug_mode": f"{R}::C10::Cuda::WarningState#set_sync_debug_mode",
    "c10::cuda::CUDACachingAllocator::name": f"{R}::C10::Cuda::CUDACachingAllocator.allocator_name",
    "c10::cuda::MemPool::operator=": f"{R}::C10::Cuda::MemPool#assign",
    "c10::xpu::getCurrentXPUStream": f"{R}::C10::Xpu.get_current_xpustream",
    "c10::xpu::setCurrentXPUStream": f"{R}::C10::Xpu.set_current_xpustream",
    "c10::xpu::syncStreamsOnDevice": f"{R}::C10::Xpu.sync_streams_on_device",
    "at::cuda::getCurrentCUDABlasHandle": f"{R}::Cuda.get_current_cudablas_handle",
    "at::cuda::getCurrentCUDABlasLtHandle": f"{R}::Cuda.get_current_cudablas_lt_handle",
    "at::cuda::getCurrentCUDASolverDnHandle": f"{R}::Cuda.get_current_cudasolver_dn_handle",
    "at::cuda::getCurrentCUDASparseHandle": f"{R}::Cuda.get_current_cudasparse_handle",
    "at::cuda::getNumGPUs": f"{R}::Cuda.get_num_gpus",
    "at::cuda::getCUDADeviceAllocator": f"{R}::Cuda.get_cuda_device_allocator",
    "THPVariable_Unpack": [("THPVariable *", f"{PY}.thp_variable_unpack_variable"), ("PyObject *", f"{PY}.thp_variable_unpack")],
    "THPUtils_packUInt32": f"{PY}.thp_utils_pack_uint32",
    "THPUtils_packUInt64": f"{PY}.thp_utils_pack_uint64",
    "THPUtils_unpackUInt32": f"{PY}.thp_utils_unpack_uint32",
    "THPUtils_unpackUInt64": f"{PY}.thp_utils_unpack_uint64",
    "c10d::ReduceOp::operator c10d::ReduceOp::RedOpType": f"{R}::C10d::ReduceOp#to_i",
    "c10d::isP2POp": f"{R}::C10d.is_p2p_op",
    "torch::ExpandingArray::operator ArrayRef<type-parameter-0-1>": f"{R}::ExpandingArray#deref",
    "torch::IMethod::name": f"{R}::IMethod#method_name",
    "torch::IMethod::operator()": f"{R}::IMethod#invoke",
    "torch::aot_inductor::ProxyExecutor::call_function": f"{R}::AotInductor::ProxyExecutor#invoke",
    "torch::class_::class_<CurClass>": f"{R}::Class_.new",
    "torch::get_cpp_stacktraces_enabled": f"{R}.get_cpp_stacktraces_enabled",
    "torch::get_symbolize_mode": f"{R}.get_symbolize_mode",
    "torch::unwind::unwind": f"{R}::Unwind.unwind",
    "torch::inductor::AOTIModelContainerRunner::getConstantNamesToOriginalFQNs":
        f"{R}::Inductor::AOTIModelContainerRunner#get_constant_names_to_original_fqns",
    "torch::operator<<": [("OutputArchive", f"{R}::Serialize::OutputArchive#<<"),
                          ("ExpandingArrayWithOptionalElem", f"{R}::ExpandingArrayWithOptionalElem#to_s"),
                          ("ExpandingArray", f"{R}::ExpandingArray#to_s")],
    "torch::operator>>": f"{R}::Serialize::InputArchive#>>",
    "torch::operator==": f"{R}::OrderedDict#==",
    "torch::wrap_pybind_function": f"{PY}.wrap_pybind_function",
    "torch::wrap_pybind_function_no_gil": f"{PY}.wrap_pybind_function_no_gil",
}
# Declarations reimplemented in the extension or in Ruby (not exported or templates).
ADAPTERS = {
    "torch::getAllCustomClassesNames": "Ruby registry of the classes registered by the extension (lib/rbtorch_ai/extensions.rb; "
                                       "LibTorch's map is not exported)",
    "torch::apply": "Ruby: calls the block with every argument in order (lib/rbtorch_ai/extensions.rb; template over Ts&&...)",
    "torch::unpack": "Ruby: calls function with accessor.call(i) for 0...n or the given indices (lib/rbtorch_ai/extensions.rb; template)",
    "torch::count_tensors": "CountTensors over every argument (variadic template)",
    "torch::count_variables": "CountVariables over every argument (variadic template)",
    "THPDtype_init": "body of v2.8.0 torch/csrc/Dtype.cpp copied into ext_python_extras.cpp (not exported by libtorch_python)",
    "THPLayout_New": "body of v2.8.0 torch/csrc/Layout.cpp copied into ext_python_extras.cpp (not exported by libtorch_python)",
    "THPLayout_init": "body of v2.8.0 torch/csrc/Layout.cpp copied into ext_python_extras.cpp (not exported by libtorch_python)",
    "THPMemoryFormat_New": "body of v2.8.0 torch/csrc/MemoryFormat.cpp copied into ext_python_extras.cpp (not exported by libtorch_python)",
    "THPMemoryFormat_init": "body of v2.8.0 torch/csrc/MemoryFormat.cpp copied into ext_python_extras.cpp (not exported by libtorch_python)",
    "THPGenerator_NewWithVar": "body of v2.8.0 torch/csrc/Generator.cpp copied into ext_python_extras.cpp (not exported by libtorch_python)",
    "THPUtils_checkIndex": "body of v2.8.0 torch/csrc/utils.cpp copied into ext_python_extras.cpp (not exported by libtorch_python)",
    "torch::utils::warn_numpy_not_writeable": "body of v2.8.0 torch/csrc/utils/tensor_numpy.cpp copied into ext_python_extras.cpp (not exported by libtorch_python)",
    "torch::utils::validate_numpy_for_dlpack_deleter_bug": "body of v2.8.0 torch/csrc/utils/tensor_numpy.cpp; own flag copied into ext_python_extras.cpp (not exported by libtorch_python)",
    "torch::utils::is_numpy_dlpack_deleter_bugged": "body of v2.8.0 torch/csrc/utils/tensor_numpy.cpp; own flag copied into ext_python_extras.cpp (not exported by libtorch_python)",
    "torch::PyWarningHandler::InternalHandler::process": "body of v2.8.0 torch/csrc/Exceptions.cpp (vtable key function) copied into ext_python_extras.cpp (not exported by libtorch_python)",
    "c10d::get_thread_isolation_mode": "value last set through set_thread_isolation_mode (getter is not exported)",
    "c10d::AllReduceCommHook": "body of default_comm_hooks.cpp v2.8.0 in ext_c10d_hooks.cpp (vtable not exported)",
    "c10d::FP16CompressCommHook": "body of default_comm_hooks.cpp v2.8.0 in ext_c10d_hooks.cpp (vtable not exported)",
    "c10d::_AllReduceBySumCommHook": "body of default_comm_hooks.cpp v2.8.0 in ext_c10d_hooks.cpp (vtable not exported)",
}
# Declarations that cannot be executed in this environment (reason stays in ext-open.tsv).
UNAVAILABLE = {
    "THPStream_init": "not exported by libtorch_python 2.8.0 and initialises or writes LibTorch-internal static state (type objects/tables), so it is not copied; Python.thp_stream_init raises NotImplementedError",
    "THPException_init": "not exported by libtorch_python 2.8.0 and initialises or writes LibTorch-internal static state (type objects/tables), so it is not copied; Python.thp_exception_init raises NotImplementedError",
    "THPGenerator_init": "not exported by libtorch_python 2.8.0 and initialises or writes LibTorch-internal static state (type objects/tables), so it is not copied; Python.thp_generator_init raises NotImplementedError",
    "THPVariable_initModule": "not exported by libtorch_python 2.8.0 and initialises or writes LibTorch-internal static state (type objects/tables), so it is not copied; Python.thp_variable_init_module raises NotImplementedError",
    "torch::registerDtypeObject": "not exported by libtorch_python 2.8.0 and initialises or writes LibTorch-internal static state (type objects/tables), so it is not copied; Python.register_dtype_object raises NotImplementedError",
    "torch::registerLayoutObject": "not exported by libtorch_python 2.8.0 and initialises or writes LibTorch-internal static state (type objects/tables), so it is not copied; Python.register_layout_object raises NotImplementedError",
    "torch::utils::initializeMemoryFormats": "not exported by libtorch_python 2.8.0 and initialises or writes LibTorch-internal static state (type objects/tables), so it is not copied; Python.initialize_memory_formats raises NotImplementedError",
    "torch::utils::tensor_from_cuda_array_interface": "not exported by libtorch_python 2.8.0 and initialises or writes LibTorch-internal static state (type objects/tables), so it is not copied; Python.tensor_from_cuda_array_interface raises NotImplementedError",
    "torch::unwind::stats": "not exported by libtorch_cpu 2.8.0 (no TORCH_API) and reads the library's internal unwind "
                            "cache: a C++ program cannot link it either; Unwind.stats raises NotImplementedError",
}
XPU_NOTE = ("compiled with RBTORCH_XPU and the SYCL headers (intel-sycl-rt 2026.2.1); not linked: "
            "libc10_xpu/libtorch_xpu are only on download.pytorch.org (blocked) and there is no Intel GPU (brak sprzętu)")


def rows(name):
    with (AUDIT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def snake(name):
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    name = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    return name.lower()


def thp_name(name):
    prefix, rest = name.split("_", 1)
    return "thp_" + snake(prefix[3:]) + "_" + snake(rest)


def split_cpp(cpp):
    """Split at :: outside template brackets."""
    parts, depth, cur = [], 0, ""
    i = 0
    while i < len(cpp):
        c = cpp[i]
        if c == "<":
            depth += 1
        elif c == ">":
            depth -= 1
        if depth == 0 and cpp.startswith("::", i):
            parts.append(cur)
            cur = ""
            i += 2
            continue
        cur += c
        i += 1
    parts.append(cur)
    return parts


def owner_path(parts, profiles):
    """C++ scope parts -> Ruby module/class path."""
    if parts[:1] == ["c10d"]:
        return "::".join([R, "C10d"] + [NAMES.get(p, p) for p in parts[1:]])
    if parts[:2] in (["c10", "cuda"], ["c10", "xpu"]):
        return "::".join([R, "C10", NAMES[parts[1]]] + [NAMES.get(p, p) for p in parts[2:]])
    if parts[:2] == ["at", "cuda"]:
        return f"{R}::Cuda"
    if parts[:1] == ["torch"]:
        rest = parts[1:]
        if "python" in profiles.split(",") and "cpu" not in profiles.split(","):
            if rest[:1] in ([], ["utils"], ["python"]):
                return PY
            if rest[:1] in (["PyWarningHandler"], ["PyTorchError"], ["TypeError"], ["AttributeError"]):
                return "::".join([PY] + rest)
        return "::".join([R] + [ruby_const(p) for p in rest])
    return PY if parts and parts[0].startswith("THP") else R


def ruby_const(part):
    """torch::enumtype::kSum -> Enumtype::KSum (Ruby constants start upper case)."""
    if re.fullmatch(r"k[A-Z0-9].*", part):
        return "K" + part[1:]
    return NAMES.get(part, part)


def candidates(name, short):
    base = name if name.startswith("operator") else name.split("<")[0]
    if name in CONVERSIONS:
        return [(CONVERSIONS[name], "#")]
    if base == short.split("<")[0]:
        return [("new", ".")]
    if base.startswith("~"):
        return [("close", "#")]
    if base in OPERATORS:
        return [(n, s) for n in OPERATORS[base] for s in "#."]
    names = [snake(base), base, snake(base).rstrip("_"), snake(base).lstrip("_"), base.lower()]
    return [(n, s) for n in dict.fromkeys(names) for s in "#."]


def find(methods, klass, name, short):
    table = methods.get(klass)
    if table is None:
        return None
    for ruby, sep in candidates(name, short):
        pool = table["instance"] if sep == "#" else table["singleton"]
        if ruby == "new" and sep == ".":
            if "new" in pool or "allocate" in pool or not table.get("module"):
                return f"{klass}.new"
        elif ruby in pool:
            return f"{klass}{sep}{ruby}"
    return None


def exists(methods, path):
    owner, sep, name = re.split(r"([.#])", path, maxsplit=1)
    table = methods.get(owner)
    if table is None:
        return False
    return name in (table["instance"] if sep == "#" else table["singleton"]) or (sep == "." and name == "new")


def resolve(row, methods):
    cpp = row["cpp"]
    explicit = EXPLICIT.get(cpp)
    if isinstance(explicit, list):
        explicit = next(path for key, path in explicit if key in row["type"])
    parts = split_cpp(cpp)
    klass = owner_path(parts[:-1], row["profiles"])
    if explicit:
        return (explicit if exists(methods, explicit) else None), explicit.split("#")[0].split(".")[0]
    name = parts[-1]
    if len(parts) == 1 and name.startswith("THP"):
        path = f"{PY}.{thp_name(name)}"
        return (path if exists(methods, path) else None), PY
    short = parts[-2] if len(parts) > 1 else ""
    return find(methods, klass, name, short), klass


def variant(profiles):
    p = profiles.split(",")
    if "cpu" in p:
        return "cpu"
    for name in ("cuda", "python", "xpu", "distributed", "runtime"):
        if name in p:
            return name
    return "cpu"


def note_for(row, binding_note, build):
    file = {"cpu": "CPU build", "distributed": "CPU build (c10d, Gloo-less: Ruby/C++ Backend and HashStore/TCPStore)",
            "runtime": "CPU build (AOTInductor runtime, model .so from torch._inductor)",
            "cuda": "--enable-cuda build (loaded without GPU: device calls report brak sprzętu)",
            "python": "--enable-python build (embedded CPython 3.13 with the torch 2.8.0 wheel)"}[build]
    return f"{binding_note}; {file}"


def manifest(variants):
    entries = []
    for row in rows("scope.tsv"):
        if row["stage"] != "1.9" or row["status"] != "public":
            continue
        build = variant(row["profiles"])
        cpp = row["cpp"]
        base = {"id": row["id"], "cpp": cpp, "type": row["type"], "profiles": row["profiles"]}
        if build == "xpu":
            ruby, klass = resolve(row, variants["cpu"])
            if ruby:  # generic stream members already in every build
                entries.append({**base, "ruby": ruby, "binding": "native", "class": klass,
                                "scope": "generic c10::Stream member (accelerators.cpp); XPU device calls: brak sprzętu"})
            else:
                entries.append({**base, "ruby": "-", "binding": "-", "class": klass, "scope": XPU_NOTE})
            continue
        methods = variants.get("cuda" if build == "cuda" else "python" if build == "python" else "cpu")
        ruby, klass = resolve(row, methods)
        if cpp in UNAVAILABLE:
            entries.append({**base, "ruby": "-", "binding": "-", "class": klass, "scope": UNAVAILABLE[cpp]})
            continue
        owner = cpp.rsplit("::", 1)[0]
        if cpp in ADAPTERS or owner in ADAPTERS:
            binding, note = "adapter", ADAPTERS.get(cpp) or ADAPTERS[owner]
        else:
            binding, note = "native", "C++ call"
        entries.append({**base, "ruby": ruby or "-", "binding": binding if ruby else "-", "class": klass,
                        "scope": note_for(row, note, build) if ruby else "no Ruby path"})
    fields = ["id", "cpp", "type", "profiles", "ruby", "binding", "scope"]
    with (AUDIT / "ext-implemented.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(e for e in entries if e["ruby"] != "-")
    with (AUDIT / "ext-open.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, ["id", "cpp", "type", "profiles", "class", "scope"], delimiter="\t",
                                lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(e for e in entries if e["ruby"] == "-")
    return entries


def write_doc(entries, modules):
    grouped = defaultdict(lambda: defaultdict(list))
    for entry in entries:
        if entry["ruby"] == "-":
            continue
        owner, separator, name = re.split(r"([.#])", entry["ruby"], maxsplit=1)
        grouped[(owner, separator == "#")][name].append(
            (f"{entry['cpp']}: {entry['type']}", f"{entry['binding']}: {entry['scope']}"))
    doc = ["# frozen_string_literal: true", "", "# Generated by tools/ext_api.py", "module RbTorchAI"]
    for (owner, instance), methods in sorted(grouped.items()):
        parts = owner.split("::")[1:]
        kind = "metody instancji" if instance else "metody modułu"
        doc += [""] if len(doc) > 4 else []
        if not parts:
            indent = "  "
            doc.append(f"  # Rozszerzenia i konfiguracje sprzętowe 1.9 ({kind}).")
        for depth, part in enumerate(parts):
            if depth == len(parts) - 1:
                doc.append(f"{'  ' * (depth + 1)}# Rozszerzenia i konfiguracje sprzętowe 1.9 ({kind}).")
            path = "::".join(["RbTorchAI"] + parts[:depth + 1])
            doc.append(f"{'  ' * (depth + 1)}{'module' if path in modules else 'class'} {part}")
        indent = "  " * (len(parts) + 1)
        for number, (name, variants_) in enumerate(sorted(methods.items())):
            if number:
                doc.append("")
            tag = "method" if instance else "singleton-method"
            doc += [f"{indent}##", f"{indent}# :{tag}: {name}", f"{indent}#"]
            doc += [f"{indent}#   {text}" for text, _ in variants_]
            doc += [f"{indent}#", f"{indent}# " + "; ".join(sorted({note for _, note in variants_}))]
        for depth in reversed(range(len(parts))):
            doc.append(f"{'  ' * (depth + 1)}end")
    doc.append("end")
    (ROOT / "lib/rbtorch_ai/ext_api.rb").write_text("\n".join(doc) + "\n", encoding="utf-8")


if __name__ == "__main__":
    VARIANTS = {}
    for path, name in zip(sys.argv[1:], ("cpu", "cuda", "python")):
        VARIANTS[name] = json.loads(Path(path).read_text(encoding="utf-8"))
    VARIANTS.setdefault("cuda", VARIANTS["cpu"])
    VARIANTS.setdefault("python", VARIANTS["cpu"])
    MODULES = {mod for data in VARIANTS.values() for mod, info in data.items() if info.get("module")}
    result = manifest(VARIANTS)
    write_doc(result, MODULES)
    print(f"ext-implemented.tsv: {sum(e['ruby'] != '-' for e in result)} IDs",
          dict(Counter(e["binding"] for e in result if e["ruby"] != "-")),
          "open:", sum(e["ruby"] == "-" for e in result))
