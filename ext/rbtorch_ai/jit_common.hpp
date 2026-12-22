#pragma once
// Stage 1.8: TorchScript (torch::jit) and serialization. Shared wrappers and conversions of
// jit_ir.cpp, jit_api.cpp, jit_runtime.cpp, jit_frontend.cpp and jit_tracer.cpp.
// tools/jit_api.py assigns every declaration ID of stage 1.8 to one Ruby path
// (audit/jit-implemented.tsv).
//
// Ownership: IR objects (Node, Value, Block) are owned by their Graph, so a Ruby handle keeps the
// std::shared_ptr<Graph> together with the raw pointer. Bindings that free IR objects
// (Node#destroy, erase_*, remove_all_*) mark the freed addresses dead, and a later access through
// another handle raises instead of reading freed memory. Functions are owned by their
// CompilationUnit (or by the handle for functions created from Ruby).
#include <torch/script.h>
#include <torch/csrc/jit/api/compilation_unit.h>
#include <torch/csrc/jit/api/function_impl.h>
#include <torch/csrc/jit/api/module.h>
#include <torch/csrc/jit/api/object.h>
#include <torch/csrc/jit/ir/ir.h>
#include <torch/csrc/jit/ir/scope.h>
#include <torch/csrc/jit/ir/named_value.h>
#include <torch/csrc/jit/frontend/source_range.h>
#include <torch/csrc/jit/frontend/tree.h>
#include <torch/csrc/jit/frontend/tree_views.h>
#include <torch/csrc/jit/frontend/sugared_value.h>
#include <torch/csrc/jit/frontend/resolver.h>
#include <torch/csrc/jit/frontend/schema_matching.h>
#include <torch/csrc/jit/runtime/operator.h>
#include <torch/csrc/jit/runtime/interpreter.h>
#include <torch/csrc/jit/runtime/graph_executor.h>
#include <unordered_set>
#include "api.hpp"
#include "gvl.hpp"

namespace rbtorch {
namespace value_types { VALUE wrap_type(const c10::TypePtr&); }
namespace lifetime { VALUE wrap_future(const c10::IValue&); }
namespace jit {
namespace tj = torch::jit;
using tj::Graph;
using tj::Node;
using tj::Value;
using tj::Block;
using GraphP = std::shared_ptr<Graph>;
using UnitP = std::shared_ptr<tj::CompilationUnit>;
using Stack = std::vector<c10::IValue>;

#define JIT_IS(k) (id == rb_intern(#k))
// Method with arity check before entering C++ (rb_raise must not skip destructors).
#define JDEF(klass, name, lo, hi, ...)                                                            \
    rb_define_method(klass, name, rbtorch::MethodArgs([](int argc, VALUE* argv, VALUE self) -> VALUE { \
        rb_check_arity(argc, lo, hi);                                                             \
        (void)argv; (void)self;                                                                   \
        return checked([&]() -> VALUE { __VA_ARGS__ });                                           \
    }), -1)
#define JSDEF(klass, name, lo, hi, ...)                                                           \
    rb_define_singleton_method(klass, name, rbtorch::MethodArgs([](int argc, VALUE* argv, VALUE self) -> VALUE { \
        rb_check_arity(argc, lo, hi);                                                             \
        (void)argv; (void)self;                                                                   \
        return checked([&]() -> VALUE { __VA_ARGS__ });                                           \
    }), -1)
#define JARG(i, fallback) (argc > (i) && !NIL_P(argv[i]) ? argv[i] : (fallback))

inline VALUE flag(bool b) { return b ? Qtrue : Qfalse; }
inline VALUE path_class(const char* path) { return rb_path2class(path); }
VALUE klass(const char* name);  // RbTorchAI::Jit::<name>, cached
VALUE define_class(VALUE under, const char* name, VALUE super = rb_cObject);

// ------------------------------------------------------------------------------------------
// Scalars and simple values.
inline int64_t i64(VALUE v) { return integer(v); }
inline size_t size_arg(VALUE v) {
    auto n = integer(v);
    TORCH_CHECK(n >= 0, "Expected a non-negative integer");
    return static_cast<size_t>(n);
}
inline std::string str(VALUE v) { return string_arg(v); }
inline VALUE rstr(const std::string& s) { return ruby_string(s); }
inline VALUE rint(int64_t v) { return LL2NUM(v); }
inline VALUE ruint(uint64_t v) { return ULL2NUM(v); }
inline VALUE bytes(const char* data, size_t n) {
    auto make = [&] { return rb_str_new(data, static_cast<long>(n)); };
    return protect(make);
}
std::string path_arg(VALUE v);
std::vector<std::string> strings(VALUE v);
VALUE strings_value(const std::vector<std::string>& values);
std::vector<int64_t> ints(VALUE v);
std::vector<size_t> sizes(VALUE v);
VALUE ints_value(c10::ArrayRef<int64_t> values);
VALUE array(long capacity = 0);
void push(VALUE array, VALUE item);
template <class C, class F>
VALUE list(const C& items, F f) {
    VALUE result = array();
    for (const auto& item : items) push(result, f(item));
    return result;
}

c10::Symbol symbol(VALUE v);         // C10::Symbol, or "aten::add"
VALUE wrap_symbol(c10::Symbol s);
c10::QualifiedName qualified(VALUE v);  // C10::QualifiedName or String
VALUE wrap_qualified(const c10::QualifiedName& q);
c10::IValue ivalue(VALUE v);         // C10::IValue box or a Ruby value converted as Any
c10::IValue ivalue_as(VALUE v, const c10::TypePtr& type);
VALUE wrap_ivalue(const c10::IValue& v);  // unpacked Ruby value
VALUE box_ivalue(const c10::IValue& v);   // C10::IValue box
c10::TypePtr type_arg(VALUE v);
VALUE wrap_type(const c10::TypePtr& t);
c10::FunctionSchema& schema_arg(VALUE v);
VALUE wrap_schema(const c10::FunctionSchema& s);
c10::OperatorName operator_name(VALUE v);
VALUE wrap_operator_name(const c10::OperatorName& n);
std::optional<c10::Device> device_opt(VALUE v);
at::ScalarType dtype(VALUE v);
VALUE wrap_dtype(at::ScalarType t);
VALUE wrap_future(c10::intrusive_ptr<c10::ivalue::Future> f);
at::Tensor tensor_arg(VALUE v);
std::vector<at::Tensor> tensors(VALUE v);
VALUE tensors_value(c10::ArrayRef<at::Tensor> values);
c10::ClassTypePtr class_type(VALUE v);
tj::Kwargs kwargs(VALUE hash);
Stack ivalues(VALUE array);
VALUE ivalues_value(c10::ArrayRef<c10::IValue> values);
tj::ExtraFilesMap extra_files(VALUE hash);
void fill_extra_files(VALUE hash, const tj::ExtraFilesMap& files);
c10::intrusive_ptr<c10::ivalue::Object> object_ptr(VALUE v);

// ------------------------------------------------------------------------------------------
// Graph IR handles.
template <class T>
struct Ir {
    GraphP graph;
    T* ptr;
};
std::unordered_set<const void*>& dead();
void mark_dead(Node* n);   // node, its outputs and blocks (recursively)
void mark_dead(Block* b);
void mark_dead(Value* v);
template <class T>
inline void revive(const T* p) { dead().erase(p); }

GraphP& graph(VALUE v);
VALUE wrap_graph(GraphP g);
Node* node(VALUE v);
Value* value(VALUE v);
Block* block(VALUE v);
Node* node_opt(VALUE v);
VALUE wrap_node(Node* n);
VALUE wrap_value(Value* v);
VALUE wrap_block(Block* b);
std::vector<Value*> values(VALUE array);
VALUE values_value(c10::ArrayRef<Value*> vs);
VALUE nodes_value(const std::vector<Node*>& ns);
VALUE blocks_value(c10::ArrayRef<Block*> bs);
GraphP shared(Graph* g);

// Scope and call stack.
c10::intrusive_ptr<tj::Scope> scope(VALUE v);
VALUE wrap_scope(c10::intrusive_ptr<tj::Scope> s);
tj::InlinedCallStackPtr callstack(VALUE v);
VALUE wrap_callstack(tj::InlinedCallStackPtr s);

// Source ranges.
tj::SourceRange& range(VALUE v);
VALUE wrap_range(const tj::SourceRange& r);
std::shared_ptr<tj::Source> source(VALUE v);
VALUE wrap_source(std::shared_ptr<tj::Source> s);
tj::TreeRef tree(VALUE v);
VALUE wrap_tree(const tj::TreeRef& t);  // most specific view class for the tree kind
template <class V>
V view(VALUE v) { return V(tree(v)); }
template <class V>
VALUE wrap_view(const V& v) { return wrap_tree(v.tree()); }

// Functions, modules and units.
struct FunctionRef {
    UnitP unit;                         // owner when the function lives in a unit
    std::shared_ptr<tj::Function> own;  // owner when created from Ruby
    c10::intrusive_ptr<c10::ivalue::Object> object;  // keeps a module method alive
    tj::Function* ptr = nullptr;
};
tj::Function& function(VALUE v);
tj::GraphFunction& graph_function(VALUE v);
VALUE wrap_function(tj::Function* f, UnitP unit, std::shared_ptr<tj::Function> own = {},
                    c10::intrusive_ptr<c10::ivalue::Object> object = {});
UnitP& unit(VALUE v);
VALUE wrap_unit(UnitP u);
tj::Module& module(VALUE v);
VALUE wrap_module(tj::Module m);
VALUE wrap_object(tj::Object o);
VALUE wrap_method(tj::Method m);
tj::Method& method(VALUE v);
VALUE wrap_property(const tj::Object::Property& p);

// Runtime.
Stack& stack(VALUE v);
VALUE wrap_stack(Stack s);
VALUE borrow_stack(Stack& s);  // view valid only during a callback; closed afterwards
void close_stack(VALUE v);
std::shared_ptr<tj::Operator> op(VALUE v);
VALUE wrap_operator(std::shared_ptr<tj::Operator> o);
tj::Operation operation(VALUE v);  // Jit::Operation or a Proc taking a Jit::Stack
VALUE wrap_operation(tj::Operation o);
tj::Code& code(VALUE v);
VALUE wrap_code(const tj::Code& c);
VALUE wrap_executor(tj::GraphExecutor& e, VALUE owner);
VALUE wrap_graph_executor_state(const tj::GraphExecutorState& s);
VALUE wrap_plan(const tj::ExecutionPlan& p);
tj::TaskLauncher launcher(VALUE v);  // nil = at::launch; Proc receives a Proc to run

// Sugared values and resolvers.
std::shared_ptr<tj::SugaredValue> sugared(VALUE v);
VALUE wrap_sugared(std::shared_ptr<tj::SugaredValue> s);
tj::ResolverPtr resolver(VALUE v);  // nil = nativeResolver(); Ruby object = RubyResolver
VALUE wrap_resolver(tj::ResolverPtr r);
tj::NamedValue& named(VALUE v);
VALUE wrap_named(const tj::NamedValue& n);
std::vector<tj::NamedValue> named_values(VALUE array);
tj::Self* self_arg(VALUE v);
GraphP value_graph(VALUE v);
tj::MatchedSchema& matched(VALUE v);
bool member_of(VALUE set_or_map, Node* n);  // Node::isMemberOf(OperatorSet / OperatorMap)

// Runs code that may call Ruby callbacks under the GVL: a Ruby exception from a callback is
// raised again unchanged.
template <class F>
auto with_callbacks(F body) -> decltype(body()) {
    try {
        return body();
    } catch (const gvl::CallbackError& e) {
        rb_set_errinfo(e.error->get());
        throw RubyError{e.state};
    }
}
// Calls a Ruby callable from C++ (also from LibTorch code that the binding called).
VALUE call_proc(VALUE proc, int argc, const VALUE* argv);

void register_ir(VALUE jit);
void register_api(VALUE jit);
void register_runtime(VALUE jit);
void register_frontend(VALUE jit);
void register_tracer(VALUE jit);
}  // namespace jit
}  // namespace rbtorch
