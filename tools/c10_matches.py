"""Generate signature-level Ruby matches, keeping proposals separate from registered targets."""
import csv
import re
from collections import defaultdict

from c10_coverage import AUDIT, coverage, rows
from c10_numbers import NAMES

ROOT = AUDIT.parent
PREFIX = "RbTorchAI::C10::"
UTILITY = """StringView SmallVector Complex LLVM DynamicType DynamicTypeTrait AutogradState
QualifiedName Bitset ShapeSymbol SymbolicShape VaryingShape TensorType""".split()
ALIASES = {"basic_string_view": "StringView", "complex": "Complex", "llvm": "LLVM",
           "utils::bitset": "Bitset", "ivalue::Tuple": "Tuple", "ivalue::TupleElements": "TupleElements",
           "ivalue::ConstantString": "ConstantString", "weak_intrusive_ptr": "WeakIntrusivePtr",
           "intrusive_ptr": "IntrusivePtr"}
PLAN = """TensorType Type ClassType InterfaceType EnumType FunctionType TupleType ListType
TypeFactoryBase TensorImpl StorageImpl Storage GeneratorImpl DispatchKeySet SymbolicShapeMeta
IValue Object Future Await WeakIValue EnumHolder FunctionSchema Dispatcher OperatorHandle
KernelFunction BoxedKernel Event OptionalStreamGuard StreamGuard AutogradMetaInterface
VariableVersion AutogradState DataPtr Allocator OptionalArrayRef ArrayRef List Dict
IListRef IListRefIterator OptionalArray OptionalRef QualifiedName Stride InferredType
DynamicType DynamicTypeTrait DynamicType::Arguments Type::SingletonOrSharedTypePtr
TypeFactoryBase ClassAttribute RRefInterface Error Warning SafePyObject DispatchKeyExtractor
ExclusivelyOwned MaybeOwned RegisterOperators RegisterOperators::Options Registry
WeakOrStrongTypePtr WeakOrStrongCompilationUnit ThreadLocalDebugInfo ThreadLocal
SmallVectorImpl SmallVector SmallVectorTemplateCommon SmallVectorBase SmallVectorTemplateBase
basic_string_view complex llvm ivalue::Tuple ivalue::TupleElements ivalue::ConstantString
ShapeSymbol SymbolicShape VaryingShape SymbolicShapeMeta intrusive_ptr weak_intrusive_ptr
MaybeOwnedTraits ExclusivelyOwnedTraits SingletonTypePtr OptimisticLazy Synchronized
utils::bitset CachingAllocator::Stat WarningUtils Argument ExtraMeta Stride
DispatchKeySet::iterator TypedOperatorHandle AutogradMetaInterface""".split()
FACTORIES = set("""create createNamed createContiguous getInferred fromBoolType fromNumberType
contiguousStridesOf from_raw_repr fromStaticSize newSymbol get_tls_state set_tls_state
tagValue getBaseType NUM_BITS singleton realSingleton options make borrowed owned
makeFromBoxedFunction makeFromBoxedFunctor makeFromBoxedKernel makeFromUnboxedFunction
makeFromUnboxedFunctor makeFromUnboxedLambda makeFromUnboxedRuntimeFunction makeFallthrough
makeAmbiguousAutogradOther basePythonTypes""".split())
OPS = {"operator=": "assign", "operator[]": "[]", "operator bool": "to_bool",
       "operator+=": "add!", "operator-=": "sub!", "operator*=": "mul!", "operator/=": "div!",
       "operator ArrayRef": "as_array_ref", "operator vector": "vec",
       "operator*": "deref", "operator->": "get", "operator()": "call"}
REDUCED = {k: v for k, v in NAMES.items() if not k.startswith("Sym")}
NOTES = {
    "StringView": "Widok bajtowy z własną kopią danych. Brak wyniku wyszukiwania daje nil.",
    "SmallVector": "Wektor int64_t. Pozycje iteratorów są indeksami. data zwraca kopię.",
    "Complex": "Liczba c10::complex<double>. real i imag przyjmują opcjonalną nową wartość.",
    "LLVM": "Operacje liczbowe LibTorch. Szablony bez jawnej szerokości używają słowa 64-bitowego.",
    "AutogradState": "Kopia stanu wątku. Zmiany wprowadza set_tls_state. Przywracaj poprzedni stan w ensure.",
    "DynamicTypeTrait": "Argumentem jest nazwa typu, np. :IntType. get_base_type wymaga typu bazowego.",
    "SymbolicShape": "Brak rangi oznacza nil. W tablicy wymiarów nil tworzy nowy symbol.",
    "VaryingShape": "Kształt z opcjonalnymi wymiarami int64_t.",
    "Await": "Przyjmuje deskryptor typu. mark_completed i set_args wymagają wartości IValue.",
    "WeakIValue": "Po wygaśnięciu lock zwraca IValue zawierające None.",
    "Bitset": "Zbiór bitów o stałej szerokości. Iteracja używa kopii.",
}


def snake(name):
    name = name.replace("UInt", "Uint")
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()


def owner_name(owner):
    if owner.startswith("SmallVector"):
        return "SmallVector"
    return ALIASES.get(owner, owner.replace("::iterator", "::Iterator"))


def method(owner, func):
    if func.split("<")[0] == owner.rsplit("::", 1)[-1]:
        return ".new"
    if func.startswith("~") or func.startswith("unsafe") or func.startswith("_unsafe"):
        return None
    if func in OPS:
        return "#" + OPS[func]
    if func.startswith("operator "):
        if func.startswith("operator basic_string"):
            return "#to_s"
        if func.startswith("operator complex"):
            return "#to_c"
        return None
    if func.startswith("operator"):
        return "#" + func[8:]
    if owner == "TensorType" and func == "requiresGrad":
        return "#requires_grad_opt"
    if func == "isSubtypeOfExt":
        return "#is_subtype_of"
    sep = "." if func in FACTORIES or owner in ("llvm", "TypeFactoryBase") else "#"
    return sep + snake(func)


def free_target(func, sig):
    op = func.removeprefix("operator")
    if op in ("==", "!=", "<", ">", "<=", ">=", "*", "+", "-", "/", "%"):
        if "complex<" in sig:
            return "Complex", "#" + op + ("@" if "," not in sig and op in "+-" else ""), "complex<double>"
        if "SymInt" in sig:
            return "SymInt", "#" + op, "Ruby Integer/Float; signed int64 or double"
        for cpp, ruby in REDUCED.items():
            if re.search(r"\b" + cpp + r"\b", sig):
                return ruby, "#" + op, "Ruby Float uses double"
        for cls in ("Symbol", "AliasInfo", "OperatorName", "FunctionSchema", "Argument", "Dict", "List", "Type"):
            if re.search(r"\b" + cls + r"\b", sig):
                return cls, "#" + op, "value comparison"
    if op == "<<":
        types = {**REDUCED, "complex": "Complex", "basic_string_view": "StringView"}
        for cls in ("Type SymInt SymFloat SymBool AliasInfo Argument FunctionSchema OperatorName "
                    "DispatchKeySet ShapeSymbol SymbolicShape VaryingShape SmallVector").split():
            types[cls] = cls
        for cpp, ruby in types.items():
            if re.search(r"\b" + cpp + r"\b", sig):
                return ruby, "#to_s", "ostream to Ruby String"
    return None


DEFAULT_QUERIES = set("""dim_default numel_default storage_offset_default sizes_default strides_default
sym_sizes_default sym_numel_default sym_strides_default sym_storage_offset_default
is_non_overlapping_and_dense_default is_python_dispatch _is_zerotensor is_contiguous_default
is_strides_like is_strides_like_default""".split())
DELEGATES = {
    "GeneratorImpl": ("Generator", "device clone seed current_seed get_state get_offset set_state set_current_seed set_offset"),
    "StorageImpl": ("Storage", "device device_type resizable data nbytes sym_nbytes"),
}


def target(row):
    cpp, sig = row["cpp"][5:], row["type"]
    if "::" not in cpp:
        return free_target(cpp, sig)
    owner, func = cpp.rsplit("::", 1)
    if owner not in PLAN:
        return None
    if owner in DELEGATES and func in DELEGATES[owner][1].split():
        return DELEGATES[owner][0], "#" + func, "delegated " + owner
    if owner == "IValue" and func == "make_capsule":
        return owner, ".make_capsule", owner
    name = method(owner, func)
    if not name or not re.fullmatch(r"[.#](?:[a-z_]\w*!?|==|!=|<|>|<=|>=|\[\])", name):
        return None
    return owner_name(owner), name, owner


def registered(row, cls, name, family):
    sig = row["type"]
    if family.startswith("delegated "):
        return True
    if cls == "TensorImpl":
        return name[1:] in DEFAULT_QUERIES
    if cls == "WeakIValue":
        return True
    if cls == "Await":
        return name != "#set_fn"
    if cls == "IValue":
        return name == "#to_await" and "const &" in sig
    if "::" not in row["cpp"][5:]:
        return True
    if cls == "DynamicTypeTrait":
        return row["line"] != "219"
    if cls == "DynamicType":
        return name in ".create #tag #fallback #name #dynamic_kind #str #contained_type #contained_type_size #equals #is_subtype_of".split()
    if cls == "TensorType":
        return name in ".get_inferred #sizes #strides #symbolic_sizes #requires_grad_opt #dimensioned_only #with_undefined #with_possibly_undefined #contiguous #with_dim #with_symbolic_shapes #is_subtype_of".split()
    if cls == "LLVM":
        return name not in ".align_addr .alignment_adjustment .is_int .is_uint .is_shifted_int .is_shifted_uint".split() and not (
            name in (".sign_extend32", ".sign_extend64", ".align_to") and "," not in sig)
    if cls == "StringView":
        return name not in "#begin #end #cbegin #cend #rbegin #rend #crbegin #crend #copy".split()
    if cls == "SmallVector":
        return name not in "#begin #end #rbegin #rend #set_size #resize_for_overwrite".split()
    if cls == "Complex":
        return "Half" not in sig and "float>" not in sig
    if cls == "SymbolicShape":
        return name != "#dump"
    return cls in UTILITY


def selection():
    # Preserve the selected IDs when a later binding is added to another table.
    if (AUDIT / "c10-matches.tsv").exists():
        base = {row["id"] for row in rows("c10-matches.tsv")}
        if len(base) != 1000:
            raise ValueError("Invalid batch membership")
    else:
        base = {item[0] for item in coverage(include_batch=False) if item[-1] == "unmapped"}
    entries = []
    for row in rows("scope.tsv"):
        if row["id"] not in base:
            continue
        match = target(row)
        if not match:
            continue
        cls, name, family = match
        live = registered(row, cls, name, family)
        status = "candidate" if live else "proposed"
        rank = -1 if live else PLAN.index(family)
        note = family if live else "design only"
        if live and cls in NOTES:
            note = NOTES[cls] if family in PLAN else note
        path = ("RbTorchAI::" if cls == "Generator" else PREFIX) + cls + name
        entries.append((rank, row["cpp"], row["type"], row["id"], path, status, note))
    return sorted(entries)


def generate():
    data = selection()
    print("available", len(data), "registered", sum(e[5] == "candidate" for e in data))
    if len(data) < 1000 or any(e[5] == "candidate" for e in data[1000:]):
        raise ValueError("Check batch boundaries")
    with (AUDIT / "c10-matches.tsv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(["id", "cpp", "type", "ruby", "status", "scope"])
        for _, cpp, sig, uid, ruby, status, note in data[:1000]:
            writer.writerow([uid, cpp, sig, ruby, status, note])
    document(data[:1000])


def document(data):
    methods = defaultdict(dict)
    for _, cpp, _, _, path, status, _ in data:
        if status != "candidate":
            continue
        cls, sep, name = re.split(r"([.#])", path.removeprefix(PREFIX))
        if cls in ("DynamicType", "TensorType") and name in ("str", "contained_type", "contained_type_size", "equals", "is_subtype_of"):
            continue
        if cls not in UTILITY + ["WeakIValue", "Await", "TensorImpl", "IValue"] and name not in ("==", "!=", "to_s"):
            continue
        if cls in ("SymInt", "Type") and name in ("==", "!="):
            continue
        methods[cls][sep + name] = cpp
    doc = ["# frozen_string_literal: true", "", "# Generowane przez tools/c10_matches.py.",
           "module RbTorchAI", "  module C10"]
    methods["Await"][".new"] = "c10::make_intrusive<c10::ivalue::Await>"
    for cls, names in sorted(methods.items()):
        kind = "module" if cls in ("LLVM", "DynamicTypeTrait") else "class"
        doc.extend(["    # " + NOTES.get(cls, "Interfejs " + cls + " w LibTorch."), f"    {kind} {cls}"])
        for method_name, cpp in sorted(names.items()):
            prefix = "singleton-method" if method_name.startswith(".") else "method"
            target_name = cpp.split("<type-parameter")[0]
            doc.extend(["      ##", f"      # :{prefix}: {method_name[1:]}", "      #",
                        f"      # Odpowiednik {target_name}.", ""])
        doc[-1:] = ["    end", ""]
    doc[-1:] = ["  end", "end"]
    (ROOT / "lib/rbtorch_ai/utilities.rb").write_text("\n".join(doc) + "\n", encoding="utf-8")


if __name__ == "__main__":
    generate()
