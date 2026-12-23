"""Generate typed bindings for stage 1.4 declarations without a dispatcher schema (batch 5).

Selects unmapped IDs of audit/aten-overloads.tsv whose owner is listed in OWNERS
and whose parameter and result types have a Ruby conversion in simple.hpp.
Ruby names are snake_case forms of the C++ names. Trailing C++ default
arguments may be omitted in Ruby, because each wrapper calls the C++ function
with the number of arguments given. Static members are singleton methods.
Writes audit/aten-implemented-5.tsv (234 IDs), -6 (classes added later), ext/rbtorch_ai/simple.inc, simple_slots.inc and
lib/rbtorch_ai/simple.rb. Requires LIBTORCH for the header scan.
"""
import csv
import os
import re
from collections import defaultdict
from pathlib import Path

from aten_ops import ROOT, rows
from aten_ops_reference import signature, split

INCLUDE = Path(os.environ.get("LIBTORCH", "/opt/libtorch")) / "include"
# C++ owner -> (owner index, Ruby path, kind). Kind "tensor" uses the Ruby receiver.
OWNERS = {
    "at": (0, "RbTorchAI", "module"),
    "at::Tensor": (1, "RbTorchAI::Tensor", "tensor"),
    "at::TensorBase": (1, "RbTorchAI::Tensor", "tensor"),
    "at::Context": (2, "RbTorchAI::Context", "context"),
    "at::accelerator": (4, "RbTorchAI::Accelerator", "module"),
    "at::internal": (6, "RbTorchAI::Internal", "module"),
    "at::sequence_number": (7, "RbTorchAI::SequenceNumber", "module"),
    "at::indexing": (8, "RbTorchAI::Indexing", "module"),
    "at::SavedTensorDefaultHooks": (9, "RbTorchAI::SavedTensorDefaultHooks", "static"),
}
# at:: functions whose Ruby name is taken by torch:: with other semantics
# (at::tensor(double) returns a 1-D tensor, torch::tensor a 0-D one).
ATEN = {"at::tensor"}
STATIC_OWNER = {2: 3, 1: 11}
# ATen classes wrapped as Ruby objects: C++ owner -> (C++ type, Ruby class, instance slot).
# The singleton slot is the instance slot + 1. TensorIteratorBase methods use TensorIterator objects.
OBJECTS = {
    "at::TensorGeometry": ("at::TensorGeometry", "RbTorchAI::TensorGeometry", 13),
    "at::TensorIteratorConfig": ("at::TensorIteratorConfig", "RbTorchAI::TensorIteratorConfig", 15),
    "at::TensorIterator": ("at::TensorIterator", "RbTorchAI::TensorIterator", 17),
    "at::TensorIteratorBase": ("at::TensorIterator", "RbTorchAI::TensorIterator", 17),
    "at::DeprecatedTypeProperties": ("at::DeprecatedTypeProperties", "RbTorchAI::DeprecatedTypeProperties", 19),
    "at::CPUGeneratorImpl": ("at::CPUGeneratorImpl", "RbTorchAI::CPUGeneratorImpl", 21),
    "at::OperandInfo": ("at::OperandInfo", "RbTorchAI::OperandInfo", 23),
}
# Classes added in batch 7 (slots from 25). Names that clash with Ruby core classes live in RbTorchAI::ATen.
LATER_OBJECTS = [
    ("at::AutoDispatchBelowADInplaceOrView", "RbTorchAI::AutoDispatchBelowADInplaceOrView"),
    ("at::AutoDispatchBelowAutograd", "RbTorchAI::AutoDispatchBelowAutograd"),
    ("at::AutoDispatchSkipFunctionalize", "RbTorchAI::AutoDispatchSkipFunctionalize"),
    ("at::AutoNonVariableTypeMode", "RbTorchAI::AutoNonVariableTypeMode"),
    ("at::NoNamesGuard", "RbTorchAI::NoNamesGuard"),
    ("at::NoTF32Guard", "RbTorchAI::NoTF32Guard"),
    ("at::ROCmBackwardPassGuard", "RbTorchAI::ROCmBackwardPassGuard"),
    ("at::DisableRecordFunctionGuard", "RbTorchAI::DisableRecordFunctionGuard"),
    ("at::RecordFunctionGuard", "RbTorchAI::RecordFunctionGuard"),
    ("at::ThreadLocalState", "RbTorchAI::ThreadLocalState"),
    ("at::ThreadLocalStateGuard", "RbTorchAI::ThreadLocalStateGuard"),
    ("at::internal::ThreadIdGuard", "RbTorchAI::Internal::ThreadIdGuard"),
    ("at::StepCallbacks", "RbTorchAI::StepCallbacks"),
    ("at::RecordFunction", "RbTorchAI::RecordFunction"),
    ("at::RecordFunctionCallback", "RbTorchAI::RecordFunctionCallback"),
    ("at::DeprecatedTypePropertiesRegistry", "RbTorchAI::DeprecatedTypePropertiesRegistry"),
    ("at::Dimname", "RbTorchAI::Dimname"),
    ("at::NamedTensorMeta", "RbTorchAI::NamedTensorMeta"),
    ("at::TensorArg", "RbTorchAI::TensorArg"),
    ("at::TensorGeometryArg", "RbTorchAI::TensorGeometryArg"),
    ("at::TensorRef", "RbTorchAI::TensorRef"),
    ("at::OptionalTensorRef", "RbTorchAI::OptionalTensorRef"),
    ("at::internal::OpaqueOptionalTensorRef", "RbTorchAI::Internal::OpaqueOptionalTensorRef"),
    ("at::SplitUntil32Bit", "RbTorchAI::SplitUntil32Bit"),
    ("at::SplitUntil32Bit::iterator", "RbTorchAI::SplitUntil32Bit::Iterator"),
    ("at::mt19937_engine", "RbTorchAI::MT19937Engine"),
    ("at::Range", "RbTorchAI::ATen::Range"),
    ("at::StringView", "RbTorchAI::ATen::StringView"),
    ("at::indexing::Slice", "RbTorchAI::Indexing::Slice"),
    ("at::indexing::TensorIndex", "RbTorchAI::Indexing::TensorIndex"),
    ("at::indexing::EllipsisIndexType", "RbTorchAI::Indexing::EllipsisIndexType"),
    ("at::namedinference::TensorName", "RbTorchAI::Namedinference::TensorName"),
    ("at::namedinference::TensorNames", "RbTorchAI::Namedinference::TensorNames"),
    ("at::functorch::FuncTorchTLSBase", "RbTorchAI::Functorch::FuncTorchTLSBase"),
    ("at::TensorBase::unsafe_borrow_t", "RbTorchAI::Tensor::UnsafeBorrowT"),
    ("at::GraphImplInterface", "RbTorchAI::GraphImplInterface"),
    ("at::accelerator::Graph", "RbTorchAI::Accelerator::Graph"),
]
# Slots 25-98; EXTERNAL starts at 100.
if len(LATER_OBJECTS) > 37:
    raise ValueError("No free slot below EXTERNAL")
for number, (cpp, path) in enumerate(LATER_OBJECTS):
    OBJECTS[cpp] = (cpp, path, 25 + 2 * number)
# Named tensors were removed in LibTorch 2.15 (2.2): the classes keep their slots and are not defined.
for cpp in ("at::Dimname", "at::NamedTensorMeta", "at::namedinference::TensorName", "at::namedinference::TensorNames",
            "at::NoNamesGuard"):
    del OBJECTS[cpp]
GUARDS = {cpp for cpp, _ in LATER_OBJECTS if cpp.endswith(("Guard", "Mode")) or cpp.startswith("at::AutoDispatch")}
# Owners whose Ruby objects come from earlier stages: C++ owner -> (Ruby class, receiver expression, slot).
EXTERNAL = {
    "at::Generator": ("RbTorchAI::Generator", "Owned<at::Generator>::get(self)", 100),
    "at::Quantizer": ("RbTorchAI::C10::Quantizer", "(*Owned<c10::intrusive_ptr<at::Quantizer>>::get(self))", 102),
}
OBJECT_PARAMS = {"const TensorGeometry &": "Obj<at::TensorGeometry>",
                 "TensorIteratorConfig &": "Obj<at::TensorIteratorConfig>",
                 "const TensorIteratorBase &": "Obj<at::TensorIterator>",
                 "const DeprecatedTypeProperties &": "Obj<at::DeprecatedTypeProperties>",
                 "TensorGeometry": "Obj<at::TensorGeometry>",
                 "const TensorArg &": "Obj<at::TensorArg>", "TensorArg": "Obj<at::TensorArg>",
                 "const TensorGeometryArg &": "Obj<at::TensorGeometryArg>",
                 "ArrayRef<TensorArg>": "Objects<at::TensorArg>", "at::ArrayRef<TensorArg>": "Objects<at::TensorArg>",
                 "const ThreadLocalState &": "Obj<at::ThreadLocalState>",
                 "StepCallbacks &&": "Copy<at::StepCallbacks>",
                 "Slice": "Obj<at::indexing::Slice>", "const TensorIndex &": "Obj<at::indexing::TensorIndex>",
                 "at::indexing::EllipsisIndexType": "Obj<at::indexing::EllipsisIndexType>",
                 "const ArrayRef<TensorIndex> &": "Objects<at::indexing::TensorIndex>",
                 "TensorName": "Obj<at::namedinference::TensorName>",
                 "const TensorName &": "Obj<at::namedinference::TensorName>",
                 "const TensorNames &": "Obj<at::namedinference::TensorNames>",
                 "const iterator &": "Obj<at::SplitUntil32Bit::iterator>",
                 "RecordFunctionCallback": "Obj<at::RecordFunctionCallback>",
                 "const Generator &": "In<at::Generator>", "at::Generator": "In<at::Generator>",
                 "Generator": "In<at::Generator>", "std::optional<Generator>": "In<std::optional<at::Generator>>",
                 "const std::optional<Generator> &": "In<std::optional<at::Generator>>"}
# Result type -> (wrapper, C++ type).
OBJECT_RESULTS = {"TensorGeometry": ("wrap_owned", "at::TensorGeometry"),
                  "TensorIterator": ("wrap_owned", "at::TensorIterator"),
                  "TensorIteratorConfig &": ("wrap_borrowed", "at::TensorIteratorConfig"),
                  "DeprecatedTypeProperties &": ("wrap_borrowed", "at::DeprecatedTypeProperties"),
                  "OperandInfo &": ("wrap_borrowed", "at::OperandInfo"),
                  "const OperandInfo &": ("wrap_borrowed", "const at::OperandInfo"),
                  "std::shared_ptr<CPUGeneratorImpl>": ("wrap_shared", "at::CPUGeneratorImpl"),
                  "Range": ("wrap_owned", "at::Range"),
                  "const Slice &": ("wrap_borrowed", "const at::indexing::Slice"),
                  "const TensorName &": ("wrap_borrowed", "const at::namedinference::TensorName"),
                  "TensorNames &": ("wrap_borrowed", "at::namedinference::TensorNames"),
                  "StepCallbacks": ("wrap_owned", "at::StepCallbacks"),
                  "iterator": ("wrap_kept", "at::SplitUntil32Bit::iterator"),
                  "SplitUntil32Bit": ("wrap_kept", "at::SplitUntil32Bit"),
                  "RecordFunctionCallback &": ("wrap_borrowed", "at::RecordFunctionCallback"),
                  "DeprecatedTypePropertiesRegistry &": ("wrap_borrowed", "at::DeprecatedTypePropertiesRegistry"),
                  "NamedTensorMeta *": ("wrap_pointer", "at::NamedTensorMeta"),
                  "std::unique_ptr<TensorIterator>": ("wrap_unique", "at::TensorIterator"),
                  "std::unique_ptr<c10::NamedTensorMetaInterface>": ("wrap_unique", "at::NamedTensorMeta"),
                  "std::unique_ptr<FuncTorchTLSBase>": ("wrap_unique", "at::functorch::FuncTorchTLSBase"),
                  "std::unique_ptr<GraphImplInterface>": ("wrap_unique", "at::GraphImplInterface"),
                  "OptionalTensorRef *": ("wrap_pointer", "at::OptionalTensorRef"),
                  "const OptionalTensorRef *": ("wrap_pointer", "const at::OptionalTensorRef"),
                  "std::optional<StepCallbacks>": ("wrap_optional", "at::StepCallbacks"),
                  "const NamedTensorMeta *": ("wrap_pointer", "const at::NamedTensorMeta")}
INTEGERS = {"int64_t", "int", "int16_t", "size_t", "uint64_t", "uint32_t", "long", "c10::DeviceIndex",
            "CallbackHandle", "RecordFunctionHandle",
            "const int64_t"}
TENSORS = {"Tensor", "const Tensor &", "const at::Tensor &", "const TensorBase &", "TensorBase &", "Tensor &",
           "at::Tensor"}
PARAMS = {
    "bool": "In<bool>", "const bool": "In<bool>", "double": "In<double>", "const char *": "Text",
    "const std::string &": "In<std::string>", "std::string": "In<std::string>",
    "c10::string_view": "In<std::string>", "const std::optional<Tensor> &": "In<std::optional<at::Tensor>>",
    "IntArrayRef": "List<int64_t>", "at::IntArrayRef": "List<int64_t>", "ArrayRef<int64_t>": "List<int64_t>",
    "c10::SymIntArrayRef": "List<c10::SymInt>", "SymIntArrayRef": "List<c10::SymInt>",
    "TensorList": "List<at::Tensor>", "at::ArrayRef<Tensor>": "List<at::Tensor>",
    "ScalarType": "In<at::ScalarType>", "const Scalar &": "In<at::Scalar>", "Device": "In<at::Device>",
    "c10::DeviceType": "In<at::DeviceType>", "std::optional<Device>": "In<std::optional<at::Device>>",
    "std::optional<c10::DeviceType>": "In<std::optional<at::DeviceType>>",
    "::std::optional<bool>": "In<std::optional<bool>>", "MemoryFormat": "In<at::MemoryFormat>",
    "::std::optional<at::MemoryFormat>": "In<std::optional<at::MemoryFormat>>",
    "at::TensorOptions": "In<at::TensorOptions>", "const TensorOptions &": "In<at::TensorOptions>",
    "const at::TensorOptions &": "In<at::TensorOptions>", "TensorOptions": "In<at::TensorOptions>",
    "at::BlasBackend": "BlasIn", "at::LinalgBackend": "LinalgIn", "at::ROCmFABackend": "RocmIn",
    "Backend": "BackendIn",
}
PARAMS.update({name: f"In<{name.removeprefix('const ').replace('c10::DeviceIndex', 'c10::DeviceIndex')}>"
               for name in INTEGERS})
PARAMS.update({name: "In<at::Tensor>" for name in TENSORS})
PARAMS.update(OBJECT_PARAMS)
PARAMS.update({"std::vector<at::SymInt>": "Vector<c10::SymInt>", "at::SymInt": "In<c10::SymInt>",
               "std::optional<double>": "In<std::optional<double>>",
               "std::optional<float>": "In<std::optional<float>>", "Tensor &&": "Moved",
               "CheckedFrom": "Text"})
PARAMS.update({
    "uint8_t": "In<uint8_t>", "int8_t": "In<int8_t>", "float": "In<float>", "int32_t": "In<int32_t>",
    "std::optional<int32_t>": "In<std::optional<int32_t>>", "std::optional<bool>": "In<std::optional<bool>>",
    "at::ScalarType": "In<at::ScalarType>", "at::Backend": "BackendIn", "at::DeviceType": "In<at::DeviceType>",
    "Layout": "In<at::Layout>", "at::Layout": "In<at::Layout>", "c10::Stream": "In<c10::Stream>",
    "c10::Storage &": "In<c10::Storage>", "const c10::Storage &": "In<c10::Storage>",
    "const std::string_view &": "In<std::string>", "const std::vector<int64_t> &": "Vector<int64_t>",
    "at::ArrayRef<ScalarType>": "List<at::ScalarType>", "at::ArrayRef<Tensor>": "List<at::Tensor>",
    "ITensorListRef": "List<at::Tensor>", "const ITensorListRef &": "List<at::Tensor>",
    "std::vector<Tensor> &&": "Vector<at::Tensor>",
    "const at::Device &": "In<at::Device>", "const IntArrayRef": "List<int64_t>",
    "const c10::SymIntArrayRef": "List<c10::SymInt>", "const SymIntArrayRef &": "List<c10::SymInt>",
    "OptionalIntArrayRef": "In<std::optional<std::vector<int64_t>>>",
    "c10::TensorImpl *": "Impl", "TensorImpl *": "Impl", "const c10::TensorImpl *": "Impl",
    "Dimname": "In<at::Dimname>", "DimnameList": "List<at::Dimname>", "ArrayRef<Dimname>": "List<at::Dimname>",
    "std::vector<Dimname> &&": "Vector<at::Dimname>", "std::optional<DimnameList>": "OptionalList<at::Dimname>",
    "at::QEngine": "Enum<c10::QEngine>", "Float32MatmulPrecision": "Enum<at::Float32MatmulPrecision>",
    "RecordScope": "Enum<at::RecordScope>", "SymInt": "In<c10::SymInt>",
    "std::optional<c10::SymInt>": "In<std::optional<c10::SymInt>>", "std::string": "In<std::string>",
    "c10::complex<float>": "In<c10::complex<float>>", "c10::complex<double>": "In<c10::complex<double>>",
    "const std::vector<std::vector<int64_t>> &": "Nested<int64_t>",
    "const std::vector<std::vector<c10::SymInt>> &": "Nested<c10::SymInt>",
})
PARAMS.update({
    "Symbol": "In<c10::Symbol>", "HAS_NON_WILDCARD": "Enum<at::NamedTensorMeta::HAS_NON_WILDCARD>",
    "c10::intrusive_ptr<TensorImpl, UndefinedTensorImpl>": "ImplPtr", "const c10::TensorImpl &": "ImplRef",
    "const c10::SymInt &": "In<c10::SymInt>", "const std::optional<TensorBase> &": "In<std::optional<at::TensorBase>>",
    "const c10::OperatorName &": "In<c10::OperatorName>", "std::nullopt_t": "Nothing",
    "c10::ArrayRef<c10::IValue>": "List<c10::IValue>", "std::vector<c10::IValue> &&": "Vector<c10::IValue>",
    "const std::unordered_set<RecordScope, std::hash<RecordScope>> &": "Scopes",
    "void *": "Address", "const void *": "Address",
    "c10::intrusive_ptr<TensorImpl, UndefinedTensorImpl>": "ImplPtr",
    "c10::MaybeOwned<TensorBase> &&": "OwnedBase", "QuantizerPtr": "In<c10::intrusive_ptr<at::Quantizer>>",
    "ArrayRef<Tensor>": "List<at::Tensor>", "const MaterializedITensorListRef &": "Materialized",
    "std::bitset<dim_bitset_size>": "Bits", "c10::intrusive_ptr<c10::GeneratorImpl>": "GeneratorImplPtr",
})
# Declarations added in LibTorch 2.9-2.15.
PARAMS.update({
    "CuDNNDepthwiseKernel": "Enum<at::CuDNNDepthwiseKernel>", "Float32Backend": "Enum<at::Float32Backend>",
    "Float32Op": "Enum<at::Float32Op>", "Float32Precision": "Enum<at::Float32Precision>",
    "std::optional<Float32Op>": "OptionalEnum<at::Float32Op>", "GraphCaptureMode": "Enum<at::GraphCaptureMode>",
    "MempoolId_t": "PoolId", "const GraphImplArgs &": "GraphArgs", "const c10::DeviceType": "In<at::DeviceType>",
    "std::vector<Tensor>": "Vector<at::Tensor>", "const std::vector<Tensor> &": "Vector<at::Tensor>",
    "at::MemoryFormat": "In<at::MemoryFormat>",
    "const std::optional<ScalarType> &": "In<std::optional<at::ScalarType>>",
})
# Copy and move constructors of wrapped classes: new(other) copies, move(other) leaves other moved-from.
for _cpp, _path, _slot in list(OBJECTS.values()):
    _short = _cpp.rsplit("::", 1)[-1]
    PARAMS.setdefault(f"const {_short} &", f"Obj<{_cpp}>")
    PARAMS.setdefault(f"{_short} &&", f"MovedObj<{_cpp}>")
RESULTS = {"void", "bool", "double", "std::string", "const char *", "IntArrayRef", "DimVector",
           "std::vector<int64_t>", "c10::SymIntArrayRef", "c10::SymInt", "StrideVector", "ScalarType", "Device",
           "c10::DeviceType", "std::optional<Device>", "TensorOptions", "caffe2::TypeMeta", "Backend",
           "at::BlasBackend", "at::LinalgBackend", "at::ROCmFABackend", "Layout", "Context &",
           "const TensorBase &", "TensorBase", "TensorBase &", "std::optional<double>", "std::optional<float>",
           "std::vector<c10::SymInt> &", "c10::SymInt &", "c10::IntArrayRef", "c10::MaybeOwned<Tensor>",
           "std::tuple<c10::MaybeOwned<Tensor>, c10::MaybeOwned<Tensor>>",
           "std::tuple<c10::MaybeOwned<Tensor>, c10::MaybeOwned<Tensor>, c10::MaybeOwned<Tensor>>",
           "std::optional<int32_t>", "at::QEngine", "const std::vector<at::QEngine> &", "Float32MatmulPrecision",
           "MemOverlap", "MemOverlapStatus", "Dimname", "DimnameList", "std::optional<DimnameList>",
           "std::vector<Dimname>", "std::optional<Dimname>", "std::optional<c10::DeviceType>", "DeviceIndex",
           "std::vector<Tensor>", "at::Generator", "const Generator &", "Generator", "c10::Stream", "Storage",
           "at::MemoryFormat", "DispatchKeySet", "DispatchKey", "QScheme", "Symbol", "uint32_t", "uint8_t",
           "std::bitset<dim_bitset_size>", "std::array<at::SDPBackend, at::num_sdp_backends>",
           "const std::optional<std::string> &", "const std::string &", "std::vector<SymInt>", "SymDimVector",
           "std::tuple<std::vector<int64_t>, std::vector<int64_t>>", "RecordScope", "SymInt",
           "SymIntArrayRef", "const char *", "const Tensor &", "int32_t", "NameType",
           "c10::intrusive_ptr<c10::TensorImpl>", "c10::intrusive_ptr<TensorImpl, UndefinedTensorImpl>",
           "const c10::intrusive_ptr<TensorImpl, UndefinedTensorImpl> &", "TensorImpl *", "QuantizerPtr",
           "c10::MaybeOwned<TensorBase>", "std::vector<TensorImpl *>", "Allocator *", "std::optional<StepCallbacks>",
           "const std::vector<c10::IValue> &", "c10::ArrayRef<const IValue>",
           "c10::intrusive_ptr<c10::StorageImpl>", "c10::GeneratorImpl *",
           "const c10::intrusive_ptr<c10::GeneratorImpl> &", "std::unique_ptr<c10::NamedTensorMetaInterface>",
           "std::unordered_map<std::string, IValue>", "void *", "PtrVector", "NameVector &", "const NameVector &",
           "CuBLASReductionOption", "CuDNNDepthwiseKernel", "Float32Backend", "Float32Op", "Float32Precision",
           "std::optional<bool>", "std::optional<ScalarType>", "c10::SymBool", "MempoolId_t",
           "std::tuple<at::Tensor, at::Tensor, at::Tensor>", "std::pair<size_t, size_t>", "const at::Generator &",
           "at::CachingDeviceAllocator::DeviceStats", "c10::DeviceCapability",
           } | INTEGERS | TENSORS | set(OBJECT_RESULTS)
EARLIER = ("aten-implemented.tsv", "aten-implemented-2.tsv", "aten-implemented-3.tsv", "aten-implemented-4.tsv",
           "aten-implemented-10.tsv")
# Declarations served by an existing Ruby method with the same behaviour (adapters).
ADAPTERS = {"at::Tensor::grad": "RbTorchAI::Tensor#grad"}
# Native methods bound in earlier stages for the same C++ member (support.cpp, stable.cpp).
EXISTING = {"RbTorchAI::Generator#graphsafe_get_state", "RbTorchAI::Generator#graphsafe_set_state",
            "RbTorchAI::Generator#key_set", "RbTorchAI::Generator#pyobj", "RbTorchAI::Generator#get",
            "RbTorchAI::Tensor#get_intrusive_ptr"}
RENAMES = {}
# Absent from the exports of libtorch_cpu.so: wrappers call reimpl:: in simple.hpp, written after the
# LibTorch sources. Check with nm -D --undefined-only native.so after adding declarations.
NOT_EXPORTED = {"at::TensorIteratorBase::apply_perm_and_mul"}
# Defined by LibTorch only under a build option: reimpl:: raises NotImplementedError in other builds.
BUILD_ONLY = {"at::Context::rocmAllowGroupGemmCk": "defined only in ROCm builds of LibTorch; raises elsewhere"}
# Raw-pointer parameters and results whose ownership the wrapper settles; reimpl:: in simple.hpp.
POINTERS = {"at::unsafeTensorFromTH": "takes a Ruby tensor as th_pointer; retain=false hands over a new reference",
            "at::DeprecatedTypeProperties::unsafeTensorFromTH":
                "takes a Ruby tensor as th_pointer; retain=false hands over a new reference",
            "at::unsafeStorageFromTH": "takes a Storage as th_pointer; retain=false hands over a new reference",
            "at::DeprecatedTypeProperties::unsafeStorageFromTH":
                "takes a Storage as th_pointer; retain=false hands over a new reference",
            "at::TensorBase::unsafeReleaseTensorImpl": "the released reference is owned by the returned TensorImpl",
            "at::Generator::unsafeReleaseGeneratorImpl": "the released reference is owned by the returned Generator",
            "at::NamedTensorMeta::clone": "the copy is returned as NamedTensorMeta"}
NOT_EXPORTED_TYPES = {("at::assert_no_partial_overlap", "void (c10::TensorImpl *, c10::TensorImpl *)")}


ACRONYMS = {"GPUs": "Gpus", "ROCm": "Rocm", "CuDNN": "Cudnn", "CuBLASLt": "CublasLt", "CuBLAS": "Cublas",
            "OpenMP": "Openmp", "OneDNN": "Onednn", "CuSOLVER": "Cusolver", "KleidiAI": "Kleidiai"}


def snake(name):
    for acronym, word in ACRONYMS.items():
        name = name.replace(acronym, word)
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    name = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    return name.lower()


def declaration(header, line):
    """Return (is_static, number of trailing defaults, is_deleted) from the header text."""
    lines = (INCLUDE / header).read_text(encoding="utf-8").splitlines()
    text = " ".join(lines[line - 1:line + 12])
    head = text.split("(", 1)[0]
    depth, inside = 0, ""
    for char in text[len(head) + 1:]:
        if char == "(":
            depth += 1
        elif char == ")":
            if depth == 0:
                break
            depth -= 1
        inside += char
    after = text[len(head) + 1 + len(inside) + 1:].split(";", 1)[0].split("{", 1)[0]
    deleted = re.search(r"=\s*delete\b", after) is not None
    params = split(inside)
    defaults = 0
    for param in reversed(params):
        if "=" not in param.replace("==", ""):
            break
        defaults += 1
    return re.search(r"\bstatic\b", head) is not None, defaults, deleted


def candidates():
    """IDs without an earlier Ruby candidate and outside batches 1-4."""
    done = {r["id"] for name in EARLIER for r in rows(name)}
    for info in rows("scope.tsv"):
        if info["stage"] != "1.4" or info["status"] != "public" or info["ruby_candidate"] != "-" \
                or info["id"] in done:
            continue
        row = info
        owner, name = row["cpp"].rsplit("::", 1)
        if owner not in OWNERS and owner not in OBJECTS and owner not in EXTERNAL or info["template"] == "1" \
                or name.startswith(("operator", "~")):
            continue
        if name.split("<")[0] == owner.rsplit("::", 1)[-1] and (owner not in OBJECTS or owner == "at::TensorIteratorBase"):
            continue
        result, params, tail = signature(row["type"].replace(" noexcept(false)", ""))
        if result not in RESULTS or any(param not in PARAMS for param in params):
            continue
        static, defaults, deleted = declaration(info["header"], int(info["line"]))
        if deleted:
            continue
        yield row, owner, name, result, params, tail, static, defaults, info["header"]


def target(owner, name, static, cpp=""):
    if owner in EXTERNAL:
        path, _, slot = EXTERNAL[owner]
        return (slot + 1, path, False) if static else (slot, path, True)
    if owner in OBJECTS:
        _, path, slot = OBJECTS[owner]
        constructor = name == owner.rsplit("::", 1)[-1]
        return (slot + 1, path, False) if static or constructor else (slot, path, True)
    if cpp in ATEN:
        return 12, "RbTorchAI::ATen", False
    index, path, kind = OWNERS[owner]
    if kind == "context":
        return (STATIC_OWNER[index], path, False) if static else (index, path, True)
    if kind == "tensor":
        return (STATIC_OWNER[index], path, False) if static else (index, path, True)
    return index, path, False


def call(owner, name, kind, static, args, cpp="", sig=""):
    joined = ", ".join(args)
    if cpp in BUILD_ONLY:
        return f"reimpl::{name}({joined})"
    if cpp in NOT_EXPORTED or (cpp, sig) in NOT_EXPORTED_TYPES or cpp in POINTERS:
        receiver = [f"object<{OBJECTS[owner][0]}>(self)"] if owner in OBJECTS and not static else []
        if kind == "tensor" and not static:
            receiver = ["In<at::Tensor>(self).get()"]
        if owner in EXTERNAL and not static:
            receiver = [EXTERNAL[owner][1]]
        return f"reimpl::{name}({', '.join(receiver + args)})"
    if owner in EXTERNAL and not static:
        return f"{EXTERNAL[owner][1]}.{name}({joined})"
    if owner in OBJECTS:
        cpp = OBJECTS[owner][0]
        if name == owner.rsplit("::", 1)[-1]:
            return f"std::make_shared<{cpp}>({joined})"
        if not static:
            return f"object<{cpp}>(self).{name}({joined})"
    if kind == "context" and not static:
        return f"context(self).{name}({joined})"
    if kind == "tensor" and not static:
        return f"In<at::Tensor>(self).get().{name}({joined})"
    return f"{owner}::{name}({joined})"


def holder(cpp, param):
    if cpp in POINTERS and param == "void *":
        return "StorageTh" if "Storage" in cpp else "TensorTh"
    return PARAMS[param]


def scope(row, defaults):
    if row["cpp"] in POINTERS:
        return POINTERS[row["cpp"]]
    if row["cpp"] in BUILD_ONLY:
        return BUILD_ONLY[row["cpp"]]
    if row["cpp"] in NOT_EXPORTED or (row["cpp"], row["type"]) in NOT_EXPORTED_TYPES:
        return "symbol not exported; reimplemented after the LibTorch 2.8.0 source"
    return f"{defaults} optional trailing C++ defaults" if defaults else "typed C++ call"


def generate():
    entries, wrappers, registrations, docs = [], [], [], defaultdict(list)
    headers = set()
    for index, (row, owner, name, result, params, tail, static, defaults, header) in enumerate(candidates()):
        kind = OWNERS[owner][2] if owner in OWNERS else "object"
        if row["cpp"] in ADAPTERS:
            entries.append({"id": row["id"], "cpp": row["cpp"], "type": row["type"], "ruby": ADAPTERS[row["cpp"]],
                            "binding": "adapter", "scope": "existing Ruby method; see test/aten_simple_test.rb"})
            continue
        slot, path, instance = target(owner, name, static, row["cpp"])
        ruby = "new" if owner in OBJECTS and name == owner.rsplit("::", 1)[-1] else RENAMES.get(row["id"], snake(name))
        if ruby == "new" and params == [f"{name} &&"]:
            ruby = "move"
        existing = f"{path}{'#' if instance else '.'}{ruby}"
        if existing in EXISTING:
            entries.append({"id": row["id"], "cpp": row["cpp"], "type": row["type"], "ruby": existing,
                            "binding": "adapter", "scope": "native method of an earlier stage"})
            continue
        headers.add(header)
        body = [f"VALUE w{index}(VALUE self, int argc, VALUE* argv) {{", "    using namespace at;",
                "    switch (argc) {"]
        for count in range(len(params), len(params) - defaults - 1, -1):
            holders = "".join(f" {holder(row['cpp'], p)} a{i}(argv[{i}]);" for i, p in enumerate(params[:count]))
            expr = call(owner, name, kind, static, [f"a{i}.get()" for i in range(count)], row["cpp"], row["type"])
            if owner in OBJECTS and name == owner.rsplit("::", 1)[-1]:
                # Constructors may keep pointers to their arguments: the converted arguments live with the
                # object and the Ruby arguments stay referenced from it.
                types = ", ".join(holder(row["cpp"], p) for p in params[:count])
                values = ", ".join(f"argv[{i}]" for i in range(count))
                args = [f"std::get<{i}>(*h).get()" for i in range(count)]
                holders = f" auto h = std::make_shared<std::tuple<{types}>>({values});" if count else ""
                expr = call(owner, name, kind, static, args, row["cpp"], row["type"])
                ret = f"return wrap_constructed({expr}, {'h' if count else 'nullptr'}, argc, argv);"
            elif result == "void":
                ret = f"{expr}; return Qnil;"
            elif result == "Context &":
                ret = f"return wrap_context({expr});"
            elif result in OBJECT_RESULTS:
                wrapper, cpp_type = OBJECT_RESULTS[result]
                extra = ", self" if wrapper in ("wrap_borrowed", "wrap_kept", "wrap_pointer") else ""
                ret = f"return {wrapper}<{cpp_type}>({expr}{extra});"
            else:
                ret = f"return Out{{self, argc, argv}}({expr});"
            body.append(f"    case {count}: {{{holders} {ret} }}")
        body += ["    }", "    throw Mismatch{};", "}"]
        wrappers.append("\n".join(body))
        registrations.append(f'    define({slot}, owners[{slot}], "{ruby}", {str(instance).lower()}, '
                             f"entry<{slot}>, w{index});")
        separator = "#" if instance else "."
        entries.append({"id": row["id"], "cpp": row["cpp"], "type": row["type"],
                        "ruby": f"{path}{separator}{ruby}", "binding": "native",
                        "scope": scope(row, defaults)})
        docs[(path, instance)].append((ruby, row["cpp"], row["type"]))
    return entries, wrappers, registrations, docs, headers


OWNER_SETUP = """    VALUE context = rb_define_class_under(mod, "Context", rb_cObject);
    context_class = context;
    rb_undef_alloc_func(context);
    rb_define_singleton_method(context, "new", RUBY_METHOD_FUNC(context_new), 0);
    VALUE owners[128] = {
        mod, tensor_class, context, context,
        rb_define_module_under(mod, "Accelerator"), Qnil,
        rb_define_module_under(mod, "Internal"), rb_define_module_under(mod, "SequenceNumber"),
        rb_define_module_under(mod, "Indexing"), rb_define_module_under(mod, "SavedTensorDefaultHooks"),
        Qnil, tensor_class, rb_define_module_under(mod, "ATen")};
"""


def owner_setup():
    """Class definitions for OBJECTS and EXTERNAL owners, in slot order."""
    lines = [OWNER_SETUP.rstrip("\n"), "    const std::pair<int, VALUE> classes[] = {"]
    seen = {}
    for cpp, path, slot in sorted(OBJECTS.values(), key=lambda item: item[2]):
        if slot in seen:
            continue
        seen[slot] = cpp
        relative = path.removeprefix("RbTorchAI::")
        lines.append(f'        {{{slot}, object_class<{cpp}> = define_object<{cpp}>(mod, "{relative}")}},')
    lines[-1] = lines[-1].rstrip(",") + "};"
    lines += ["    object_class<const at::OperandInfo> = object_class<at::OperandInfo>;",
              "    object_class<const at::indexing::Slice> = object_class<at::indexing::Slice>;",
              "    for (const auto& [slot, klass] : classes) owners[slot] = owners[slot + 1] = klass;"]
    for path, _, slot in EXTERNAL.values():
        lines.append(f'    owners[{slot}] = owners[{slot + 1}] = rb_path2class("{path}");')
    return "\n".join(lines) + "\n"


def write(entries, wrappers, registrations, docs, headers):
    lines = ["// Generated by tools/aten_simple.py from audit/aten-overloads.tsv. Do not edit."]
    lines += sorted(f"#include <{header}>" for header in headers if header.startswith("ATen/"))
    lines += ["", "namespace rbtorch {", "namespace simple {", ""] + wrappers
    slots = {}
    for cpp, path, slot in OBJECTS.values():
        slots.setdefault(path.split("::")[-1], slot)
    constants = ["// Generated by tools/aten_simple.py. Do not edit."]
    constants += [f"constexpr int slot_{name} = {slot};" for name, slot in sorted(slots.items())]
    (ROOT / "ext/rbtorch_ai/simple_slots.inc").write_text("\n".join(constants) + "\n", encoding="utf-8")
    lines += ["", "void register_all(VALUE mod) {", owner_setup().rstrip("\n")] + registrations
    lines += ["}", "", "}  // namespace simple", "}  // namespace rbtorch"]
    (ROOT / "ext/rbtorch_ai/simple.inc").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # Batches 5-7 keep their IDs; declarations added later go to the simple part of batch 8.
    kept = {name: {row["id"] for row in rows(name)}
            for name in ("aten-implemented-5.tsv", "aten-implemented-6.tsv", "aten-implemented-7.tsv")}
    batches = {name: [e for e in entries if e["id"] in ids] for name, ids in kept.items()}
    batches["aten-implemented-8.tsv"] = [e for e in entries if not any(e["id"] in ids for ids in kept.values())]
    gone = {i for ids in kept.values() for i in ids} - {row["id"] for row in rows("scope.tsv")}
    if any(len(batches[name]) != len(ids - gone) for name, ids in kept.items()):
        raise ValueError("An earlier batch lost an ID")
    for filename, items in batches.items():
        with (ROOT / "audit" / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, entries[0].keys(), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(items)
    doc = ["# frozen_string_literal: true", "", "# Generated by tools/aten_simple.py", "module RbTorchAI"]
    for (path, instance), methods in sorted(docs.items()):
        parts = path.split("::")[1:]
        classes = {"Tensor", "Context", "SplitUntil32Bit"} | {path.split("::")[-1] for _, path, _ in OBJECTS.values()} \
            | {path.split("::")[-1] for path, _, _ in EXTERNAL.values()}
        if parts:
            doc += ["", f"  # Deklaracje ATen bez schematu dyspozytora ({'metody instancji' if instance else 'metody modułu'})."]
        for depth, part in enumerate(parts):
            doc.append(f"{'  ' * (depth + 1)}{'class' if part in classes else 'module'} {part}")
        indent = "  " * (len(parts) + 1)
        grouped = defaultdict(list)
        for ruby, cpp, sig in methods:
            grouped[ruby].append(f"{cpp}: {sig}")
        for number, (ruby, variants) in enumerate(sorted(grouped.items())):
            if number:
                doc.append("")
            tag = "method" if instance else "singleton-method"
            doc += [f"{indent}##", f"{indent}# :{tag}: {ruby}", f"{indent}#"]
            doc += [f"{indent}#   {text}" for text in variants]
        for depth in reversed(range(len(parts))):
            doc.append(f"{'  ' * (depth + 1)}end")
    doc.append("end")
    (ROOT / "lib/rbtorch_ai/simple.rb").write_text("\n".join(doc) + "\n", encoding="utf-8")


if __name__ == "__main__":
    generated = generate()
    write(*generated)
    print(len(generated[0]), "IDs")
