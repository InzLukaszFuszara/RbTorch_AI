// Stage 1.8: torch::jit declarations whose definitions LibTorch 2.15.0 does not export from
// libtorch_cpu.so (hidden visibility) or never defines. Bodies are copied from the
// v2.15.0 sources named next to each definition; declared-only members get the body
// that the header describes. See audit/jit-implemented.tsv (scope column).
#include <ATen/core/jit_type.h>
#include <torch/csrc/jit/frontend/tracer.h>
#include <torch/csrc/jit/api/object.h>
#include <torch/csrc/jit/frontend/tree_views.h>
#include <torch/csrc/jit/ir/ir.h>
#include <torch/csrc/jit/ir/named_value.h>
#include <torch/csrc/jit/ir/scope.h>
#include <torch/csrc/jit/runtime/instruction.h>
#include <torch/csrc/jit/runtime/interpreter.h>
#include <torch/csrc/jit/serialization/pickle.h>
#include <torch/csrc/jit/serialization/pickler.h>
#include <torch/csrc/jit/serialization/unpickler.h>
#include <algorithm>
#include <cstring>
#include <unordered_set>

namespace torch::jit {

// ir/ir.cpp
bool Value::isValidName(const std::string& name) {
    if (name.empty()) return true;
    return name.find_first_not_of("0123456789") != std::string::npos;
}
void ProfileOp::cloneFrom(Node* other_) {
    Node::cloneFrom(other_);
    auto other = other_->cast<ProfileOp>();
    this->callback_ = other->getCallback();
}
Node* ProfileOp::allocNewInstance(Graph* g) { return new ProfileOp(g, {nullptr}); }
const Symbol ProfileOp::Kind = ::c10::prim::profile;
TypePtr NamedValue::type() const { return value_ ? value_->type() : ivalue_.type(); }
// Declared in ir.h without a definition: a DifferentiableGraph node with an empty Subgraph.
Node* Graph::createDifferentiableSubgraph() { return createWithSubgraph(prim::DifferentiableGraph); }

// ir/scope.cpp
ModuleInstanceInfo::ModuleInstanceInfo(c10::ClassTypePtr module_type, std::string instance_name)
    : module_type_(std::move(module_type)), instance_name_(std::move(instance_name)) {}
namespace utils {
std::string get_module_info(const ModuleInstanceInfo& module_instance_info) {
    std::string module_info;
    const auto& class_type = module_instance_info.class_type();
    std::string instance_name = module_instance_info.instance_name();
    std::string type_name;
    if (class_type) {
        type_name += class_type->name()->qualifiedName();
        type_name = type_name.substr(type_name.find_last_of('.') + 1);
    }
    if (type_name.empty()) type_name = "UNKNOWN_TYPE";
    if (instance_name.empty()) instance_name = "UNKNOWN_INSTANCE";
    module_info.append(instance_name).append("(").append(type_name).append(")");
    return module_info;
}
}  // namespace utils

// api/object.h declares this constructor without a definition; the body follows
// create_module_object in api/module.cpp for a class that is not a module.
Object::Object(c10::QualifiedName class_name, std::shared_ptr<CompilationUnit> cu, bool shouldMangle) {
    if (class_name.prefix().empty()) class_name = c10::QualifiedName("__torch__", class_name.name());
    if (shouldMangle && cu->get_class(class_name) != nullptr) class_name = cu->mangle(class_name);
    auto cls = c10::ClassType::create(std::move(class_name), cu, /*is_module=*/false);
    cu->register_type(cls);
    _ivalue_ = c10::ivalue::Object::create(c10::StrongTypePtr(std::move(cu), std::move(cls)), 0);
}

// frontend/tree_views.cpp
namespace {
void collectUnresolvedNames(std::vector<std::string>& names, const TreeView& node) {
    if (node.kind() == TK_ASSIGN) {
        for (const auto& expr : Assign{node.get()}.lhs_list()) collectUnresolvedNames(names, expr);
    } else if (node.kind() == TK_TUPLE_LITERAL) {
        for (const auto& expr : TupleLiteral{node.get()}.inputs()) collectUnresolvedNames(names, expr);
    } else if (node.kind() == TK_LIST_LITERAL) {
        for (const auto& expr : ListLiteral{node.get()}.inputs()) collectUnresolvedNames(names, expr);
    } else if (node.kind() == TK_VAR) {
        names.push_back(Var{node.get()}.name().name());
    }
}
}  // namespace
std::vector<std::string> getUnresolvedClassAttributes(const ClassDef& def) {
    if (!def.assigns().present()) return {};
    std::vector<std::string> ret;
    for (const auto& assign : def.assigns().get()) collectUnresolvedNames(ret, assign);
    return ret;
}
ClassDef ClassDef::create(const SourceRange& range, const Ident& name, const Maybe<Expr>& superclass,
                          const List<Stmt>& body, const List<Property>& properties, const List<Assign>& assigns) {
    return ClassDef(Compound::create(TK_CLASS_DEF, range,
                                     {name, superclass, body, Maybe<List<Property>>::create(range, properties),
                                      Maybe<List<Assign>>::create(range, assigns)}));
}

// serialization/pickle.cpp
size_t VectorReader::read(uint64_t pos, void* buf, size_t n, const char* /*what*/) const {
    std::copy(data_.data() + pos, data_.data() + pos + n, reinterpret_cast<char*>(buf));
    return n;
}
size_t StringViewReader::read(uint64_t pos, void* buf, size_t n, const char* /*what*/) const {
    std::copy(data_.data() + pos, data_.data() + pos + n, reinterpret_cast<char*>(buf));
    return n;
}

// pickler.h declares pushEmptyDict without a definition: the EMPTY_DICT opcode.
void Pickler::pushEmptyDict() { push<PickleOpCode>(PickleOpCode::EMPTY_DICT); }

// serialization/unpickler.cpp
void restoreAccurateTypeTags(const IValue& root, const TypePtr& type_tag) {
    struct Work {
        TypePtr type;
        IValue value;
    };
    std::vector<Work> to_process = {{type_tag, root}};
    std::unordered_set<const void*> scanned;
    while (!to_process.empty()) {
        Work w = std::move(to_process.back());
        to_process.pop_back();
        if (w.value.isPtrType()) {
            const void* key = w.value.internalToPointer();
            if (!scanned.insert(key).second) continue;
        }
        auto kind = w.type->kind();
        if (auto dyn = w.type->castRaw<c10::DynamicType>()) kind = dyn->dynamicKind();
        switch (kind) {
        case TensorType::Kind: case StorageType::Kind: case NumberType::Kind: case FloatType::Kind:
        case ComplexType::Kind: case IntType::Kind: case NoneType::Kind: case GeneratorType::Kind:
        case QuantizerType::Kind: case BoolType::Kind: case VarType::Kind: case CapsuleType::Kind:
        case PyObjectType::Kind: case StringType::Kind: case FunctionType::Kind: case DeviceObjType::Kind:
        case StreamObjType::Kind: case QSchemeType::Kind: case LayoutType::Kind: case MemoryFormatType::Kind:
        case ScalarTypeType::Kind: case RRefType::Kind: case AnyType::Kind: case AnyListType::Kind:
        case AnyTupleType::Kind: case AnyClassType::Kind: case AnyEnumType::Kind:
            break;
        case c10::SymIntType::Kind:
            TORCH_CHECK(!w.value.toSymInt().is_heap_allocated());
            break;
        case c10::SymFloatType::Kind:
            TORCH_CHECK(!w.value.toSymFloat().is_symbolic());
            break;
        case c10::SymBoolType::Kind:
            TORCH_CHECK(!w.value.toSymBool().is_heap_allocated());
            break;
        case DynamicType::Kind: case UnionType::Kind: case EnumType::Kind:
            TORCH_INTERNAL_ASSERT(false);
        case TupleType::Kind: {
            auto t = w.value.toTuple();
            for (size_t i = 0; i < w.type->containedTypeSize(); ++i)
                to_process.push_back({w.type->containedType(i), t->elements().at(i)});
        } break;
        case FutureType::Kind: {
            auto f = w.value.toFuture();
            if (f->completed()) to_process.push_back({w.type->containedType(0), f->value()});
        } break;
        case AwaitType::Kind: {
            auto aw = w.value.toAwait();
            if (aw->completed()) to_process.push_back({w.type->containedType(0), aw->wait()});
        } break;
        case OptionalType::Kind:
            if (!w.value.isNone()) to_process.push_back({w.type->containedType(0), w.value});
            break;
        case ListType::Kind: {
            if (!w.value.isList()) break;
            auto elem_type = w.type->containedType(0);
            auto lst = w.value.toList();
            lst.unsafeSetElementType(elem_type);
            for (const IValue& item : lst) to_process.push_back({elem_type, item});
        } break;
        case DictType::Kind: {
            auto d = w.value.toGenericDict();
            auto keyType = w.type->containedType(0);
            auto valType = w.type->containedType(1);
            d.unsafeSetKeyType(keyType);
            d.unsafeSetValueType(valType);
            for (const auto& item : d) {
                to_process.push_back({keyType, item.key()});
                to_process.push_back({valType, item.value()});
            }
        } break;
        case InterfaceType::Kind:
        case ClassType::Kind: {
            auto obj = w.value.toObject();
            auto typ = obj->type();
            for (size_t i = 0; i < typ->numAttributes(); ++i)
                to_process.push_back({typ->getAttribute(i), obj->getSlot(i)});
        }
        }
    }
}

// serialization/pickler_helper.cpp (v2.15.0; pickler.cpp with a shared_ptr argument in v2.8.0)
bool checkHasValidSetGetState(const c10::ClassType& cls) {
    auto getstate = cls.findMethod("__getstate__");
    if (getstate == nullptr) return false;
    auto get_schema = getstate->getSchema();
    TORCH_CHECK(get_schema.arguments().size() == 1,
                "'__getstate__' must have 'self' as its only argument, but found ", get_schema.arguments().size(),
                " arguments");
    TORCH_CHECK(get_schema.returns().size() == 1, "'__getstate__' must return 1 value, but found ",
                get_schema.returns().size());
    auto setstate = cls.findMethod("__setstate__");
    if (!setstate) return false;
    auto set_schema = setstate->getSchema();
    TORCH_CHECK(set_schema.arguments().size() == 2,
                "'__setstate__' must have 'self' and the state as its only arguments, but found ",
                set_schema.arguments().size(), " arguments");
    TORCH_CHECK(set_schema.returns().size() == 1, "'__setstate__' must return None, but found ",
                set_schema.returns().size(), " return values");
    TORCH_CHECK(set_schema.returns().at(0).type()->isSubtypeOf(*NoneType::get()),
                "'__setstate__' must return None, but found value of type",
                set_schema.returns().at(0).type()->annotation_str());
    auto get_type = get_schema.returns().at(0).type();
    auto set_type = set_schema.arguments().at(1).type();
    TORCH_CHECK(get_type->isSubtypeOf(*set_type), "'__getstate__'s return type (", get_type->annotation_str(),
                ") does not match '__setstate__'s argument type (", set_type->annotation_str(), ")");
    return true;
}

// runtime/instruction.cpp
char const* toString(OpCode op) {
    switch (op) {
#define OP_STRING(x, _) \
    case x:             \
        return #x;
        FORALL_OPCODES(OP_STRING)
#undef OP_STRING
    }
    return nullptr;
}
namespace {
const char* op_info(OpCode op) {
    switch (op) {
#define OP_INFO(x, info) \
    case x:              \
        return info;
        FORALL_OPCODES(OP_INFO)
#undef OP_INFO
    }
    return "";
}
}  // namespace

// runtime/interpreter.cpp (CodeImpl::dump through the public accessors of Code)
std::ostream& operator<<(std::ostream& out, const Code& code) {
    out << *code.graph() << "\n";
    const auto& instructions = code.instructions();
    const auto& source = code.instructions_source();
    for (size_t i = 0; i < instructions.size(); ++i) {
        const auto& inst = instructions[i];
        auto nargs = std::strlen(op_info(inst.op));
        out << i << " " << toString(inst.op);
        if (nargs > 0) out << " " << inst.X;
        if (nargs > 1) out << " " << inst.N;
        if (inst.op == OP || inst.op == CALL || inst.op == OPN) out << " # " << *source[i];
        else out << "\n";
    }
    return out;
}
void InterpreterContinuation::operator()() {
    if (tls_state_ != std::nullopt) {
        at::ThreadLocalStateGuard g(*tls_state_);
        state.runAsync(stack);
    } else {
        state.runAsync(stack);
    }
}

// frontend/tracer.cpp: the thread-local stash of the extension and the two functions that
// fill it (the exported LibTorch versions fill LibTorch's hidden stash).
// ArgumentStash keeps its thread-local maps private and LibTorch hides ArgumentStash::stash, so
// the extension defines its own copy and its stash functions. `#define private public` would change
// the names of LibTorch functions under MSVC.
namespace {
using IntLists = std::unordered_map<std::string, tracer::ArgumentStash::IntArrayRefTrace> tracer::ArgumentStash::*;
using Values = std::unordered_map<std::string, Value*> tracer::ArgumentStash::*;
struct IntListsTag { friend IntLists exposed(IntListsTag); };
struct ValuesTag { friend Values exposed(ValuesTag); };
template<class Tag, class Pointer, Pointer Member> struct Expose { friend Pointer exposed(Tag) { return Member; } };
template struct Expose<IntListsTag, IntLists, &tracer::ArgumentStash::intlists>;
template struct Expose<ValuesTag, Values, &tracer::ArgumentStash::values>;
thread_local tracer::ArgumentStash* own_stash = nullptr;
tracer::ArgumentStash remember(tracer::ArgumentStash* address) {
    own_stash = address;
    return {};
}
tracer::ArgumentStash& argument_stash() {
    (void)tracer::ArgumentStash::empty();  // Initializes the thread-local stash.
    return *own_stash;
}
}  // namespace
thread_local tracer::ArgumentStash tracer::ArgumentStash::stash = remember(&stash);
#ifdef _WIN32
// frontend/source_range.cpp: not exported by LibTorch for Windows.
StringCordView::IteratorImpl& StringCordView::IteratorImpl::operator+=(size_t num) {
    if (!has_next()) return *this;
    size_t target_pos = pos_ + num;
    if (target_pos >= str_->accumulated_sizes_[line_] && (line_ + 1) < str_->accumulated_sizes_.size() &&
        target_pos < str_->accumulated_sizes_[line_ + 1]) {
        pos_ = target_pos;
        return *this;
    }
    size_t target_abs_pos = pos() + num;
    if (target_abs_pos >= size_) return *this = str_->end_impl();
    auto upper = std::upper_bound(str_->accumulated_sizes_.begin(), str_->accumulated_sizes_.end(), target_abs_pos);
    if (upper == str_->accumulated_sizes_.end()) return *this = str_->end_impl();
    size_t line = upper - str_->accumulated_sizes_.begin() - 1;
    return *this = IteratorImpl(str_, line, target_abs_pos - str_->accumulated_sizes_[line], str_->size() - target_abs_pos);
}
#endif

}  // namespace torch::jit

namespace rbtorch::jit {
using namespace torch::jit;
void stash_int_array_ref_elem(const std::string& arg_name, size_t size, size_t idx, const at::Tensor& var) {
    if (!tracer::isTracing()) return;
    auto& list_trace = (argument_stash().*exposed(IntListsTag{})).emplace(arg_name, size).first->second;
    TORCH_CHECK(size == list_trace.size() && idx < list_trace.size() && list_trace[idx] == nullptr,
                "Invalid IntArrayRef stash index");
    Value* ten = tracer::getValueTrace(var);
    auto& g = *ten->owningGraph();
    WithInsertPoint guard(ten->node()->next());
    list_trace[idx] = g.insert(aten::Int, {ten});
}
void stash_value(const std::string& arg_name, size_t /*idx*/, const at::Tensor& var, const TypePtr& type) {
    if (!tracer::isTracing()) return;
    Value* ten = tracer::getValueTrace(var);
    WithInsertPoint guard(ten->node()->next());
    auto& g = *ten->owningGraph();
    if (type == IntType::get()) ten = g.insert(aten::Int, {ten});
    else if (type == FloatType::get()) ten = g.insert(aten::Float, {ten});
    else if (type == NumberType::get()) ten = g.insert(aten::ScalarImplicit, {ten});
    (argument_stash().*exposed(ValuesTag{})).emplace(arg_name, ten);
}
}  // namespace rbtorch::jit
