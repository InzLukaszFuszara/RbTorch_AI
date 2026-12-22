// SPDX-License-Identifier: GPL-3.0-only
// Stage 1.8: TorchScript IR (torch/csrc/jit/ir): Graph, Node, Value, Block, Use, Scope,
// InlinedCallStack, node lists, insertion guards, attribute values and IR helper functions.
#include <torch/csrc/jit/ir/constants.h>
#include <torch/csrc/jit/ir/attributes.h>
#include <torch/csrc/jit/ir/graph_node_list.h>
#include <torch/csrc/jit/frontend/schema_matching.h>
#include "jit_common.hpp"
#ifdef RBTORCH_PYTHON
#include <torch/csrc/utils/object_ptr.h>
namespace rbtorch::python {
// python.cpp: Python references held by RbTorchAI::Python::PyObject handles, under the GIL.
PyObject* new_reference(VALUE object);
VALUE wrap_reference(PyObject* owned);
VALUE locked(const std::function<VALUE()>& body);
}  // namespace rbtorch::python
#endif

namespace rbtorch {
namespace jit {
namespace {
using NodeH = Owned<Ir<Node>>;
using ValueH = Owned<Ir<Value>>;
using BlockH = Owned<Ir<Block>>;
using GraphH = Owned<GraphP>;
struct UseRef { GraphP graph; tj::Use use; };
using UseH = Owned<UseRef>;
using ScopeH = Owned<c10::intrusive_ptr<tj::Scope>>;
using StackH = Owned<tj::InlinedCallStackPtr>;
using InfoH = Owned<tj::ModuleInstanceInfo>;
struct NodeList { GraphP graph; Node* head; int dir; };
using ListH = Owned<NodeList>;
using IterH = Owned<NodeList>;  // same layout: current node and direction
struct InsertGuard { GraphP graph; std::optional<tj::WithInsertPoint> guard; };
struct ScopeGuard { GraphP graph; std::optional<tj::WithCurrentScope> guard; };
struct WrapRef { GraphP graph; std::shared_ptr<tj::Wrap<Node>> n; std::shared_ptr<tj::Wrap<Value>> v;
                 std::shared_ptr<tj::Wrap<Block>> b; };
using AttrH = Owned<std::shared_ptr<tj::AttributeValue>>;

VALUE graph_class, node_class, value_class, block_class, use_class, scope_class, callstack_class,
    info_class, list_class, iter_class, insert_class, current_scope_class, wrap_class, attr_class,
    scalar_attr_class, vector_attr_class, graph_attr_class, graphs_attr_class, profile_class,
    profile_ivalue_class, attr_error_class, python_op_class;

Node* step(Node* n, int dir) { return dir == tj::kNextDirection ? n->next() : n->prev(); }
template <class T>
T* live(const Ir<T>& h) {
    TORCH_CHECK(h.ptr && !dead().count(h.ptr), "IR object was destroyed");
    return h.ptr;
}
void check_graph(const GraphP& g, Graph* owner) {
    TORCH_CHECK(g.get() == owner, "IR objects belong to different graphs");
}
}  // namespace

std::unordered_set<const void*>& dead() {
    static std::unordered_set<const void*> set;
    return set;
}
void mark_dead(Value* v) { dead().insert(v); }
void mark_dead(Block* b) {
    for (auto* v : b->inputs()) mark_dead(v);
    for (auto* n : b->nodes()) mark_dead(n);
    dead().insert(b->param_node());
    dead().insert(b->return_node());
    dead().insert(b);
}
void mark_dead(Node* n) {
    for (auto* v : n->outputs()) mark_dead(v);
    for (auto* b : n->blocks()) mark_dead(b);
    dead().insert(n);
}

GraphP shared(Graph* g) {
    TORCH_CHECK(g, "Missing graph");
    auto p = g->weak_from_this().lock();
    TORCH_CHECK(p, "Graph is not owned by a shared_ptr");
    return p;
}
GraphP& graph(VALUE v) {
    auto& g = GraphH::get(v);
    TORCH_CHECK(g, "Empty graph");
    return g;
}
VALUE wrap_graph(GraphP g) { return g ? GraphH::create(graph_class, std::move(g)) : Qnil; }
Node* node(VALUE v) { return live(NodeH::get(v)); }
Node* node_opt(VALUE v) { return NIL_P(v) ? nullptr : node(v); }
Value* value(VALUE v) { return live(ValueH::get(v)); }
Block* block(VALUE v) { return live(BlockH::get(v)); }
VALUE wrap_node(Node* n) {
    if (!n) return Qnil;
    revive(n);
    VALUE k = n->kind() == c10::prim::profile ? profile_class
            : n->kind() == c10::prim::profile_ivalue ? profile_ivalue_class
            : n->kind() == c10::prim::PythonOp ? python_op_class : node_class;
    return NodeH::create(k, Ir<Node>{shared(n->owningGraph()), n});
}
VALUE wrap_value(Value* v) {
    if (!v) return Qnil;
    revive(v);
    return ValueH::create(value_class, Ir<Value>{shared(v->owningGraph()), v});
}
VALUE wrap_block(Block* b) {
    if (!b) return Qnil;
    revive(b);
    return BlockH::create(block_class, Ir<Block>{shared(b->owningGraph()), b});
}
std::vector<Value*> values(VALUE array) {
    if (!RB_TYPE_P(array, T_ARRAY)) throw Mismatch{};
    std::vector<Value*> result;
    for (long i = 0; i < RARRAY_LEN(array); ++i) result.push_back(value(rb_ary_entry(array, i)));
    return result;
}
VALUE values_value(c10::ArrayRef<Value*> vs) { return list(vs, [](Value* v) { return wrap_value(v); }); }
VALUE nodes_value(const std::vector<Node*>& ns) { return list(ns, [](Node* n) { return wrap_node(n); }); }
VALUE blocks_value(c10::ArrayRef<Block*> bs) { return list(bs, [](Block* b) { return wrap_block(b); }); }
c10::intrusive_ptr<tj::Scope> scope(VALUE v) { return NIL_P(v) ? c10::intrusive_ptr<tj::Scope>() : ScopeH::get(v); }
VALUE wrap_scope(c10::intrusive_ptr<tj::Scope> s) { return s ? ScopeH::create(scope_class, std::move(s)) : Qnil; }
tj::InlinedCallStackPtr callstack(VALUE v) { return NIL_P(v) ? tj::InlinedCallStackPtr() : StackH::get(v); }
VALUE wrap_callstack(tj::InlinedCallStackPtr s) { return s ? StackH::create(callstack_class, std::move(s)) : Qnil; }

GraphP value_graph(VALUE v) { return ValueH::get(v).graph; }

namespace {
GraphP& owner_of(VALUE self) {
    if (rb_typeddata_is_kind_of(self, &NodeH::type)) return NodeH::get(self).graph;
    if (rb_typeddata_is_kind_of(self, &ValueH::type)) return ValueH::get(self).graph;
    if (rb_typeddata_is_kind_of(self, &BlockH::type)) return BlockH::get(self).graph;
    return graph(self);
}
std::function<Value*(Value*)> value_map(VALUE proc) {
    if (NIL_P(proc)) return [](Value* v) { return v; };
    return [proc](Value* v) -> Value* {
        VALUE arg = wrap_value(v);
        VALUE out = call_proc(proc, 1, &arg);
        return value(out);
    };
}
std::function<c10::TypePtr(c10::TypePtr)> type_map(VALUE proc) {
    return [proc](c10::TypePtr t) -> c10::TypePtr {
        VALUE arg = wrap_type(t);
        return type_arg(call_proc(proc, 1, &arg));
    };
}
std::vector<c10::TypePtr> types(VALUE array) {
    if (!RB_TYPE_P(array, T_ARRAY)) throw Mismatch{};
    std::vector<c10::TypePtr> result;
    for (long i = 0; i < RARRAY_LEN(array); ++i) result.push_back(type_arg(rb_ary_entry(array, i)));
    return result;
}
VALUE types_value(const std::vector<c10::TypePtr>& ts) { return list(ts, [](const c10::TypePtr& t) { return wrap_type(t); }); }
std::vector<GraphP> graphs(VALUE array) {
    if (!RB_TYPE_P(array, T_ARRAY)) throw Mismatch{};
    std::vector<GraphP> result;
    for (long i = 0; i < RARRAY_LEN(array); ++i) result.push_back(graph(rb_ary_entry(array, i)));
    return result;
}
std::vector<double> doubles(VALUE array) {
    if (!RB_TYPE_P(array, T_ARRAY)) throw Mismatch{};
    std::vector<double> result;
    for (long i = 0; i < RARRAY_LEN(array); ++i) result.push_back(NUM2DBL(rb_ary_entry(array, i)));
    return result;
}
VALUE doubles_value(const std::vector<double>& xs) { return list(xs, [](double x) { return DBL2NUM(x); }); }
c10::complex<double> complex_arg(VALUE v) {
    if (rb_obj_is_kind_of(v, rb_cComplex))
        return {NUM2DBL(rb_funcall(v, rb_intern("real"), 0)), NUM2DBL(rb_funcall(v, rb_intern("imaginary"), 0))};
    return {NUM2DBL(v), 0.0};
}
VALUE complex_value(c10::complex<double> c) { return rb_Complex(DBL2NUM(c.real()), DBL2NUM(c.imag())); }
std::optional<tj::SourceRange> range_opt(VALUE v) {
    if (NIL_P(v)) return std::nullopt;
    return range(v);
}
std::optional<tj::ScopePtr> scope_opt(VALUE v) {
    if (NIL_P(v)) return std::nullopt;
    return scope(v);
}
const char* attribute_kind(tj::AttributeKind k) {
    static const char* names[] = {"f", "fs", "c", "cs", "i", "is", "s", "ss", "t", "ts", "g", "gs", "ty", "tys", "ival"};
    return names[static_cast<int>(k)];
}
VALUE kind_symbol(tj::AttributeKind k) { return ID2SYM(rb_intern(attribute_kind(k))); }
tj::AttributeKind kind_arg(VALUE v) {
    auto name = SYMBOL_P(v) ? std::string(rb_id2name(SYM2ID(v))) : str(v);
    for (int i = 0; i <= static_cast<int>(tj::AttributeKind::ival); ++i)
        if (name == attribute_kind(static_cast<tj::AttributeKind>(i))) return static_cast<tj::AttributeKind>(i);
    TORCH_CHECK(false, "Unknown attribute kind ", name);
}

// Node attribute read for every kind (Node#f, #fs, ... and Node#get).
VALUE attribute_value(Node* n, tj::AttributeKind kind, c10::Symbol name) {
    using K = tj::AttributeKind;
    switch (kind) {
    case K::f: return DBL2NUM(n->f(name));
    case K::fs: return doubles_value(n->fs(name));
    case K::c: return complex_value(n->c(name));
    case K::cs: return list(n->cs(name), [](const c10::complex<double>& c) { return complex_value(c); });
    case K::i: return rint(n->i(name));
    case K::is: return ints_value(n->is(name));
    case K::s: return rstr(n->s(name));
    case K::ss: return strings_value(n->ss(name));
    case K::t: return wrap_tensor(n->t(name));
    case K::ts: return tensors_value(n->ts(name));
    case K::g: return wrap_graph(n->g(name));
    case K::gs: return list(n->gs(name), [](const GraphP& g) { return wrap_graph(g); });
    case K::ty: return wrap_type(n->ty(name));
    case K::tys: return types_value(n->tys(name));
    case K::ival: return wrap_ivalue(n->ival(name));
    }
    return Qnil;
}
Node* set_attribute(Node* n, tj::AttributeKind kind, c10::Symbol name, VALUE v) {
    using K = tj::AttributeKind;
    switch (kind) {
    case K::f: return n->f_(name, NUM2DBL(v));
    case K::fs: return n->fs_(name, doubles(v));
    case K::c: return n->c_(name, complex_arg(v));
    case K::cs: {
        std::vector<c10::complex<double>> xs;
        for (long i = 0; i < RARRAY_LEN(v); ++i) xs.push_back(complex_arg(rb_ary_entry(v, i)));
        return n->cs_(name, xs);
    }
    case K::i: return n->i_(name, i64(v));
    case K::is: return n->is_(name, ints(v));
    case K::s: return n->s_(name, str(v));
    case K::ss: return n->ss_(name, strings(v));
    case K::t: return n->t_(name, tensor_arg(v));
    case K::ts: return n->ts_(name, tensors(v));
    case K::g: return n->g_(name, graph(v));
    case K::gs: return n->gs_(name, graphs(v));
    case K::ty: return n->ty_(name, type_arg(v));
    case K::tys: return n->tys_(name, types(v));
    case K::ival: return n->ival_(name, ivalue(v));
    }
    return n;
}

// Attribute values (attributes.h) as standalone objects.
std::unique_ptr<tj::AttributeValue> make_attribute(tj::AttributeKind kind, c10::Symbol name, VALUE v) {
    using K = tj::AttributeKind;
    switch (kind) {
    case K::f: return std::make_unique<tj::FloatAttr>(name, NUM2DBL(v));
    case K::fs: return std::make_unique<tj::FloatsAttr>(name, doubles(v));
    case K::c: return std::make_unique<tj::ComplexAttr>(name, complex_arg(v));
    case K::cs: {
        std::vector<c10::complex<double>> xs;
        for (long i = 0; i < RARRAY_LEN(v); ++i) xs.push_back(complex_arg(rb_ary_entry(v, i)));
        return std::make_unique<tj::ComplexValsAttr>(name, xs);
    }
    case K::i: return std::make_unique<tj::IntAttr>(name, i64(v));
    case K::is: return std::make_unique<tj::IntsAttr>(name, ints(v));
    case K::s: return std::make_unique<tj::StringAttr>(name, str(v));
    case K::ss: return std::make_unique<tj::StringsAttr>(name, strings(v));
    case K::t: return std::make_unique<tj::TensorAttr>(name, tensor_arg(v));
    case K::ts: return std::make_unique<tj::TensorsAttr>(name, tensors(v));
    case K::g: return std::make_unique<tj::GraphAttr>(name, graph(v));
    case K::gs: return std::make_unique<tj::GraphsAttr>(name, graphs(v));
    case K::ty: return std::make_unique<tj::TypeAttr>(name, type_arg(v));
    case K::tys: return std::make_unique<tj::TypesAttr>(name, types(v));
    case K::ival: return std::make_unique<tj::IValueAttr>(name, ivalue(v));
    }
    return nullptr;
}
VALUE attribute_class(tj::AttributeKind k) {
    using K = tj::AttributeKind;
    if (k == K::g) return graph_attr_class;
    if (k == K::gs) return graphs_attr_class;
    bool vec = k == K::fs || k == K::cs || k == K::is || k == K::ss || k == K::ts || k == K::tys;
    return vec ? vector_attr_class : scalar_attr_class;
}
VALUE wrap_attribute(std::unique_ptr<tj::AttributeValue> a) {
    auto k = a->kind();
    return AttrH::create(attribute_class(k), std::shared_ptr<tj::AttributeValue>(std::move(a)));
}
template <class A>
VALUE typed_value(tj::AttributeValue& a) {
    auto& value = static_cast<A&>(a).value();
    if constexpr (std::is_same_v<A, tj::FloatAttr>) return DBL2NUM(value);
    else if constexpr (std::is_same_v<A, tj::FloatsAttr>) return doubles_value(value);
    else if constexpr (std::is_same_v<A, tj::ComplexAttr>) return complex_value(value);
    else if constexpr (std::is_same_v<A, tj::ComplexValsAttr>) return list(value, [](const c10::complex<double>& c) { return complex_value(c); });
    else if constexpr (std::is_same_v<A, tj::IntAttr>) return rint(value);
    else if constexpr (std::is_same_v<A, tj::IntsAttr>) return ints_value(value);
    else if constexpr (std::is_same_v<A, tj::StringAttr>) return rstr(value);
    else if constexpr (std::is_same_v<A, tj::StringsAttr>) return strings_value(value);
    else if constexpr (std::is_same_v<A, tj::TensorAttr>) return wrap_tensor(value);
    else if constexpr (std::is_same_v<A, tj::TensorsAttr>) return tensors_value(value);
    else if constexpr (std::is_same_v<A, tj::TypeAttr>) return wrap_type(value);
    else if constexpr (std::is_same_v<A, tj::TypesAttr>) return types_value(value);
    else if constexpr (std::is_same_v<A, tj::IValueAttr>) return wrap_ivalue(value);
    else if constexpr (std::is_same_v<A, tj::GraphAttr>) return wrap_graph(value);
    else return list(value, [](const GraphP& g) { return wrap_graph(g); });
}
VALUE attribute_payload(tj::AttributeValue& a) {
    using K = tj::AttributeKind;
    switch (a.kind()) {
    case K::f: return typed_value<tj::FloatAttr>(a);
    case K::fs: return typed_value<tj::FloatsAttr>(a);
    case K::c: return typed_value<tj::ComplexAttr>(a);
    case K::cs: return typed_value<tj::ComplexValsAttr>(a);
    case K::i: return typed_value<tj::IntAttr>(a);
    case K::is: return typed_value<tj::IntsAttr>(a);
    case K::s: return typed_value<tj::StringAttr>(a);
    case K::ss: return typed_value<tj::StringsAttr>(a);
    case K::t: return typed_value<tj::TensorAttr>(a);
    case K::ts: return typed_value<tj::TensorsAttr>(a);
    case K::g: return typed_value<tj::GraphAttr>(a);
    case K::gs: return typed_value<tj::GraphsAttr>(a);
    case K::ty: return typed_value<tj::TypeAttr>(a);
    case K::tys: return typed_value<tj::TypesAttr>(a);
    case K::ival: return typed_value<tj::IValueAttr>(a);
    }
    return Qnil;
}

std::string print_node(Node* n, VALUE args) {
    std::ostringstream out;
    size_t level = 0;
    bool values = true, depth = true, scope_info = true, source = true;
    if (!NIL_P(args)) {
        if (RARRAY_LEN(args) > 0) level = size_arg(rb_ary_entry(args, 0));
        if (RARRAY_LEN(args) > 1) values = boolean(rb_ary_entry(args, 1));
        if (RARRAY_LEN(args) > 2) depth = boolean(rb_ary_entry(args, 2));
        if (RARRAY_LEN(args) > 3) scope_info = boolean(rb_ary_entry(args, 3));
        if (RARRAY_LEN(args) > 4) source = boolean(rb_ary_entry(args, 4));
    }
    std::vector<const Node*> groups;
    n->print(out, level, &groups, values, depth, scope_info, source);
    return out.str();
}

c10::intrusive_ptr<c10::ivalue::Object> object_arg(VALUE v) { return object_ptr(v); }

// Profiling callbacks receive the stack as a Jit::Stack view valid during the call.
std::function<void(std::vector<c10::IValue>&)> profile_callback(VALUE proc) {
    auto held = std::make_shared<gvl::Held>(proc);
    return [held](std::vector<c10::IValue>& values) {
        gvl::callback([&] {
            VALUE view = borrow_stack(values);
            VALUE p = held->get();
            int state = 0;
            struct Args { VALUE p; VALUE view; } a{p, view};
            rb_protect([](VALUE data) -> VALUE {
                auto* x = reinterpret_cast<Args*>(data);
                return rb_funcall(x->p, rb_intern("call"), 1, x->view);
            }, reinterpret_cast<VALUE>(&a), &state);
            close_stack(view);
            if (state) throw RubyError{state};
        });
    };
}
template <class P>
P* profile_node(VALUE self) {
    auto* n = node(self);
    TORCH_CHECK(n->kind() == P::Kind, "Expected a ", P::Kind.toQualString(), " node");
    return static_cast<P*>(n);
}

void define_graph() {
    VALUE k = graph_class;
    JSDEF(k, "new", 0, 1, return GraphH::create(self, std::make_shared<Graph>(NIL_P(JARG(0, Qnil)) ? c10::make_intrusive<tj::Scope>() : scope(argv[0]))););
    JDEF(k, "add_input", 0, 1, return wrap_value(graph(self)->addInput(argc ? str(argv[0]) : "")););
    JDEF(k, "insert_input", 1, 2, return wrap_value(graph(self)->insertInput(size_arg(argv[0]), argc > 1 ? str(argv[1]) : "")););
    JDEF(k, "erase_input", 1, 1, {
        auto& g = graph(self);
        auto i = size_arg(argv[0]);
        TORCH_CHECK(i < g->inputs().size(), "Input index out of range");
        Value* v = g->inputs()[i];
        g->eraseInput(i);
        mark_dead(v);
        return Qnil;
    });
    JDEF(k, "register_output", 1, 1, return ruint(graph(self)->registerOutput(value(argv[0]))););
    JDEF(k, "erase_output", 1, 1, graph(self)->eraseOutput(size_arg(argv[0])); return Qnil;);
    JDEF(k, "inputs", 0, 0, return values_value(graph(self)->inputs()););
    JDEF(k, "outputs", 0, 0, return values_value(graph(self)->outputs()););
    JDEF(k, "nodes", 0, 0, { auto& g = graph(self); return ListH::create(list_class, NodeList{g, g->block()->return_node(), tj::kNextDirection}); });
    JDEF(k, "num_nodes", 0, 0, return ruint(graph(self)->numNodes()););
    JDEF(k, "param_node", 0, 0, return wrap_node(graph(self)->param_node()););
    JDEF(k, "return_node", 0, 0, return wrap_node(graph(self)->return_node()););
    JDEF(k, "block", 0, 0, return wrap_block(graph(self)->block()););
    JDEF(k, "debug_names", 0, 0, {
        VALUE h = rb_hash_new();
        for (auto& [name, v] : graph(self)->debugNames()) rb_hash_aset(h, rstr(name), wrap_value(v));
        return h;
    });
    JDEF(k, "push_scope", 1, 1, graph(self)->push_scope(str(argv[0])); return Qnil;);
    JDEF(k, "pop_scope", 0, 0, graph(self)->pop_scope(); return Qnil;);
    JDEF(k, "current_scope", 0, 0, return wrap_scope(graph(self)->current_scope()););
    JDEF(k, "set_current_scope", 1, 1, graph(self)->set_current_scope(scope(argv[0])); return Qnil;);
    JDEF(k, "set_op_version", 1, 1, {
        std::optional<size_t> v;
        if (!NIL_P(argv[0])) v = size_arg(argv[0]);
        graph(self)->set_op_version(v);
        return Qnil;
    });
    JDEF(k, "get_op_version", 0, 0, { auto v = graph(self)->get_op_version(); return v ? ruint(*v) : Qnil; });
    JDEF(k, "create", 1, 3, {
        auto& g = graph(self);
        auto kind = symbol(argv[0]);
        if (argc > 1 && RB_TYPE_P(argv[1], T_ARRAY))
            return wrap_node(g->create(kind, values(argv[1]), argc > 2 ? size_arg(argv[2]) : 1));
        TORCH_CHECK(argc < 3, "Expected (kind, inputs, num_outputs) or (kind, num_outputs)");
        return wrap_node(g->create(kind, argc > 1 ? size_arg(argv[1]) : 1));
    });
    JDEF(k, "create_none", 0, 0, return wrap_node(graph(self)->createNone()););
    JDEF(k, "create_autograd_zero", 0, 0, return wrap_node(graph(self)->createAutogradZero()););
    JDEF(k, "create_uninitialized", 1, 1, return wrap_node(graph(self)->createUninitialized(type_arg(argv[0]))););
    JDEF(k, "create_with_subgraph", 1, 1, return wrap_node(graph(self)->createWithSubgraph(symbol(argv[0]))););
    JDEF(k, "create_differentiable_subgraph", 0, 0, return wrap_node(graph(self)->createDifferentiableSubgraph()););
    JDEF(k, "create_tuple", 1, 2, {
        c10::TupleTypePtr named;
        if (argc > 1 && !NIL_P(argv[1])) named = type_arg(argv[1])->expect<c10::TupleType>();
        return wrap_node(graph(self)->createTuple(values(argv[0]), named));
    });
    JDEF(k, "create_tuple_unpack", 1, 1, return wrap_node(graph(self)->createTupleUnpack(value(argv[0]))););
    JDEF(k, "create_tuple_index", 3, 3, return wrap_node(graph(self)->createTupleIndex(value(argv[0]), value(argv[1]), type_arg(argv[2]))););
    JDEF(k, "create_tuple_slice", 4, 4, return wrap_node(graph(self)->createTupleSlice(value(argv[0]), i64(argv[1]), i64(argv[2]), i64(argv[3]))););
    JDEF(k, "create_enum_name", 1, 1, return wrap_node(graph(self)->createEnumName(value(argv[0]))););
    JDEF(k, "create_enum_value", 1, 1, return wrap_node(graph(self)->createEnumValue(value(argv[0]))););
    JDEF(k, "create_list", 2, 2, return wrap_node(graph(self)->createList(type_arg(argv[0]), values(argv[1]))););
    JDEF(k, "create_list_unpack", 2, 2, return wrap_node(graph(self)->createListUnpack(value(argv[0]), size_arg(argv[1]))););
    JDEF(k, "create_dict", 4, 4, return wrap_node(graph(self)->createDict(type_arg(argv[0]), type_arg(argv[1]), values(argv[2]), values(argv[3]))););
    JDEF(k, "create_num_to_tensor", 1, 1, return wrap_node(graph(self)->createNumToTensor(value(argv[0]))););
    JDEF(k, "create_object", 1, 1, return wrap_node(graph(self)->createObject(class_type(argv[0]))););
    JDEF(k, "create_set_attr", 3, 3, return wrap_node(graph(self)->createSetAttr(value(argv[0]), str(argv[1]), value(argv[2]))););
    JDEF(k, "create_get_attr", 2, 2, return wrap_node(graph(self)->createGetAttr(value(argv[0]), str(argv[1]))););
    JDEF(k, "insert_get_attr", 2, 2, return wrap_value(graph(self)->insertGetAttr(value(argv[0]), str(argv[1]))););
    JDEF(k, "create_store", 2, 2, return wrap_node(graph(self)->createStore(str(argv[0]), value(argv[1]))););
    JDEF(k, "create_load", 2, 2, return wrap_node(graph(self)->createLoad(str(argv[0]), type_arg(argv[1]))););
    JDEF(k, "create_is_instance", 2, 2, return wrap_node(graph(self)->createIsInstance(value(argv[0]), types(argv[1]))););
    JDEF(k, "insert_unchecked_cast", 2, 2, return wrap_value(graph(self)->insertUncheckedCast(value(argv[0]), type_arg(argv[1]))););
    JDEF(k, "insert_to_list", 2, 2, return wrap_value(graph(self)->insertToList(value(argv[0]), type_arg(argv[1]))););
    JDEF(k, "create_clone", 1, 3, {
        VALUE proc = JARG(1, Qnil);
        return with_callbacks([&] { return wrap_node(graph(self)->createClone(node(argv[0]), value_map(proc), argc > 2 ? boolean(argv[2]) : true)); });
    });
    JDEF(k, "insert_constant", 1, 3, return wrap_value(graph(self)->insertConstant(ivalue(argv[0]), range_opt(JARG(1, Qnil)), scope_opt(JARG(2, Qnil)))););
    JDEF(k, "insert", 2, 4, {
        auto args = named_values(argv[1]);
        auto kw = argc > 2 && !NIL_P(argv[2]) ? named_values(argv[2]) : std::vector<tj::NamedValue>{};
        return wrap_value(graph(self)->insert(symbol(argv[0]), args, kw, range_opt(JARG(3, Qnil))));
    });
    JDEF(k, "append_node", 1, 1, return wrap_node(graph(self)->appendNode(node(argv[0]))););
    JDEF(k, "prepend_node", 1, 1, return wrap_node(graph(self)->prependNode(node(argv[0]))););
    JDEF(k, "insert_node", 1, 1, return wrap_node(graph(self)->insertNode(node(argv[0]))););
    JDEF(k, "set_insert_point", 1, 1, {
        auto& g = graph(self);
        if (rb_typeddata_is_kind_of(argv[0], &BlockH::type)) {
            Block* b = block(argv[0]);
            check_graph(g, b->owningGraph());
            g->setInsertPoint(b);
        } else {
            Node* n = node(argv[0]);
            check_graph(g, n->owningGraph());
            TORCH_CHECK(n->owningBlock(), "Node is not in a block list");
            g->setInsertPoint(n);
        }
        return Qnil;
    });
    JDEF(k, "insert_point", 0, 0, return wrap_node(graph(self)->insertPoint()););
    JDEF(k, "lint", 0, 0, graph(self)->lint(); return Qnil;);
    JDEF(k, "dump", 0, 0, graph(self)->dump(); return Qnil;);
    JDEF(k, "to_s", 0, 0, { std::ostringstream out; out << *graph(self); return rstr(out.str()); });
    JDEF(k, "to_string", 0, 1, return rstr(graph(self)->toString(argc ? boolean(argv[0]) : true)););
    JDEF(k, "print", 0, 1, {
        std::ostringstream out;
        graph(self)->print(out, argc ? boolean(argv[0]) : true);
        return rstr(out.str());
    });
    JDEF(k, "copy", 0, 0, return wrap_graph(graph(self)->copy()););
    JDEF(k, "copy_unique", 0, 0, return wrap_graph(GraphP(graph(self)->copyUnique())););
    JDEF(k, "remap_types", 0, 1, {
        VALUE proc = argc ? argv[0] : rb_block_proc();
        with_callbacks([&] { graph(self)->remapTypes(type_map(proc)); });
        return Qnil;
    });
    JDEF(k, "close", 0, 0, return GraphH::close(self););
    JDEF(k, "==", 1, 1, return flag(rb_typeddata_is_kind_of(argv[0], &GraphH::type) && graph(self) == graph(argv[0])););
    JDEF(k, "insert_function_call", 2, 2, return wrap_value(graph(self)->insertFunctionCall(&function(argv[0]), matched(argv[1]))););
    JDEF(k, "insert_method_call", 2, 2, return wrap_value(graph(self)->insertMethodCall(str(argv[0]), matched(argv[1]))););
}

void define_node() {
    VALUE k = node_class;
    JDEF(k, "kind", 0, 0, return wrap_symbol(node(self)->kind()););
    JDEF(k, "owning_graph", 0, 0, return wrap_graph(NodeH::get(self).graph););
    JDEF(k, "owning_block", 0, 0, return wrap_block(node(self)->owningBlock()););
    JDEF(k, "source_range", 0, 0, return wrap_range(node(self)->sourceRange()););
    JDEF(k, "set_source_range", 1, 1, node(self)->setSourceRange(range(argv[0])); return self;);
    JDEF(k, "scope", 0, 0, return wrap_scope(node(self)->scope()););
    JDEF(k, "set_scope", 1, 1, node(self)->setScope(scope(argv[0])); return Qnil;);
    JDEF(k, "scope_name", 0, 0, return rstr(node(self)->scopeName()););
    JDEF(k, "callstack", 0, 0, { auto c = node(self)->callstack(); return c ? wrap_callstack(*c) : Qnil; });
    JDEF(k, "set_call_stack", 1, 1, node(self)->setCallStack(callstack(argv[0])); return Qnil;);
    JDEF(k, "get_historic_schema_name", 0, 0, { auto s = node(self)->getHistoricSchemaName(); return s ? rstr(*s) : Qnil; });
    JDEF(k, "set_historic_schema_name", 1, 1, node(self)->setHistoricSchemaName(str(argv[0])); return Qnil;);
    JDEF(k, "copy_metadata", 1, 1, node(self)->copyMetadata(node(argv[0])); return self;);
    JDEF(k, "inputs", 0, 0, return values_value(node(self)->inputs()););
    JDEF(k, "outputs", 0, 0, return values_value(node(self)->outputs()););
    JDEF(k, "output", 0, 1, {
        Node* n = node(self);
        if (!argc) return wrap_value(n->output());
        auto i = size_arg(argv[0]);
        TORCH_CHECK(i < n->outputs().size(), "Output index out of range");
        return wrap_value(n->output(i));
    });
    JDEF(k, "input", 0, 1, {
        Node* n = node(self);
        if (!argc) return wrap_value(n->input());
        auto i = size_arg(argv[0]);
        TORCH_CHECK(i < n->inputs().size(), "Input index out of range");
        return wrap_value(n->input(i));
    });
    JDEF(k, "has_named_input", 1, 1, return flag(node(self)->hasNamedInput(str(argv[0]))););
    JDEF(k, "named_input", 1, 1, {
        Node* n = node(self);
        if (RB_TYPE_P(argv[0], T_STRING)) return wrap_value(n->namedInput(str(argv[0])));
        return wrap_value(n->namedInput(symbol(argv[0])));
    });
    JDEF(k, "get", 1, 1, { auto v = node(self)->get(symbol(argv[0])); return v ? wrap_ivalue(*v) : Qnil; });
    JDEF(k, "is_constant", 1, 1, return flag(node(self)->is_constant(symbol(argv[0]))););
    JDEF(k, "has_uses", 0, 0, return flag(node(self)->hasUses()););
    JDEF(k, "has_side_effects", 0, 0, return flag(node(self)->hasSideEffects()););
    JDEF(k, "is_nondeterministic", 0, 0, return flag(node(self)->isNondeterministic()););
    JDEF(k, "must_be_none", 0, 0, return flag(node(self)->mustBeNone()););
    JDEF(k, "not_executed_op", 0, 0, return flag(node(self)->notExecutedOp()););
    JDEF(k, "blocks", 0, 0, return blocks_value(node(self)->blocks()););
    JDEF(k, "add_block", 0, 0, return wrap_block(node(self)->addBlock()););
    JDEF(k, "erase_block", 1, 1, {
        Node* n = node(self);
        auto i = size_arg(argv[0]);
        TORCH_CHECK(i < n->blocks().size(), "Block index out of range");
        mark_dead(n->blocks()[i]);
        n->eraseBlock(i);
        return Qnil;
    });
    JDEF(k, "blocks_from_graph_block", 0, 0, return ruint(node(self)->blocksFromGraphBlock()););
    JDEF(k, "find_common_ancestor_block_with", 1, 1, return wrap_block(node(self)->findCommonAncestorBlockWith(node(argv[0]))););
    JDEF(k, "add_input", 1, 1, return wrap_value(node(self)->addInput(value(argv[0]))););
    JDEF(k, "insert_input", 2, 2, return wrap_value(node(self)->insertInput(size_arg(argv[0]), value(argv[1]))););
    JDEF(k, "replace_input", 2, 2, {
        Node* n = node(self);
        auto i = size_arg(argv[0]);
        TORCH_CHECK(i < n->inputs().size(), "Input index out of range");
        return wrap_value(n->replaceInput(i, value(argv[1])));
    });
    JDEF(k, "replace_input_with", 2, 2, node(self)->replaceInputWith(value(argv[0]), value(argv[1])); return Qnil;);
    JDEF(k, "add_output", 0, 0, return wrap_value(node(self)->addOutput()););
    JDEF(k, "insert_output", 1, 1, return wrap_value(node(self)->insertOutput(size_arg(argv[0]))););
    JDEF(k, "erase_output", 1, 1, {
        Node* n = node(self);
        auto i = size_arg(argv[0]);
        TORCH_CHECK(i < n->outputs().size(), "Output index out of range");
        TORCH_CHECK(!n->outputs()[i]->hasUses(), "Output has uses");
        mark_dead(n->outputs()[i]);
        n->eraseOutput(i);
        return Qnil;
    });
    JDEF(k, "remove_input", 1, 1, {
        Node* n = node(self);
        auto i = size_arg(argv[0]);
        TORCH_CHECK(i < n->inputs().size(), "Input index out of range");
        n->removeInput(i);
        return Qnil;
    });
    JDEF(k, "remove_all_inputs", 0, 0, node(self)->removeAllInputs(); return Qnil;);
    JDEF(k, "remove_all_outputs", 0, 0, {
        Node* n = node(self);
        for (auto* v : n->outputs()) TORCH_CHECK(!v->hasUses(), "Output has uses");
        for (auto* v : n->outputs()) mark_dead(v);
        n->removeAllOutputs();
        return Qnil;
    });
    JDEF(k, "permute_inputs", 1, 1, node(self)->permuteInputs(sizes(argv[0])); return Qnil;);
    JDEF(k, "permute_outputs", 1, 1, node(self)->permuteOutputs(sizes(argv[0])); return Qnil;);
    JDEF(k, "replace_all_uses_with", 1, 1, node(self)->replaceAllUsesWith(node(argv[0])); return Qnil;);
    JDEF(k, "replace_with_new_symbol", 1, 1, {
        Node* n = node(self);
        Node* r = n->replaceWithNewSymbol(symbol(argv[0]));
        return wrap_node(r);
    });
    JDEF(k, "insert_before", 1, 1, node(self)->insertBefore(node(argv[0])); return self;);
    JDEF(k, "insert_after", 1, 1, node(self)->insertAfter(node(argv[0])); return self;);
    JDEF(k, "move_before", 1, 1, node(self)->moveBefore(node(argv[0])); return Qnil;);
    JDEF(k, "move_after", 1, 1, node(self)->moveAfter(node(argv[0])); return Qnil;);
    JDEF(k, "is_before", 1, 1, return flag(node(self)->isBefore(node(argv[0]))););
    JDEF(k, "is_after", 1, 1, return flag(node(self)->isAfter(node(argv[0]))););
    JDEF(k, "is_dominated_by", 1, 1, return flag(node(self)->isDominatedBy(node(argv[0]))););
    JDEF(k, "destroy", 0, 0, {
        Node* n = node(self);
        for (auto* v : n->outputs()) TORCH_CHECK(!v->hasUses(), "Cannot destroy a node whose outputs have uses");
        mark_dead(n);
        n->destroy();
        return Qnil;
    });
    JDEF(k, "next", 0, 0, return wrap_node(node(self)->next()););
    JDEF(k, "prev", 0, 0, return wrap_node(node(self)->prev()););
    JDEF(k, "set_next", 1, 1, node(self)->next() = node_opt(argv[0]); return Qnil;);
    JDEF(k, "set_prev", 1, 1, node(self)->prev() = node_opt(argv[0]); return Qnil;);
    JDEF(k, "iterator", 0, 0, { auto& h = NodeH::get(self); live(h); return IterH::create(iter_class, NodeList{h.graph, h.ptr, tj::kNextDirection}); });
    JDEF(k, "reverse_iterator", 0, 0, { auto& h = NodeH::get(self); live(h); return IterH::create(iter_class, NodeList{h.graph, h.ptr, tj::kPrevDirection}); });
    JDEF(k, "matches", 1, 2, {
        Node* n = node(self);
        if (rb_typeddata_is_kind_of(argv[0], &Owned<c10::FunctionSchema>::type)) return flag(n->matches(schema_arg(argv[0])));
        std::vector<c10::Symbol> consts;
        if (argc > 1)
            for (long i = 0; i < RARRAY_LEN(argv[1]); ++i) consts.push_back(symbol(rb_ary_entry(argv[1], i)));
        auto text = str(argv[0]);
        return flag(n->matches(text.c_str(), consts));
    });
    JDEF(k, "maybe_schema", 0, 0, { auto s = node(self)->maybeSchema(); return s ? wrap_schema(*s) : Qnil; });
    JDEF(k, "schema", 0, 0, return wrap_schema(node(self)->schema()););
    JDEF(k, "maybe_operator", 0, 0, {
        auto* o = node(self)->maybeOperator();
        if (!o) return Qnil;
        for (auto& candidate : tj::getAllOperatorsFor(node(self)->kind()))
            if (candidate.get() == o) return wrap_operator(candidate);
        return Qnil;
    });
    JDEF(k, "get_operator", 0, 0, {
        auto& o = node(self)->getOperator();
        for (auto& candidate : tj::getAllOperatorsFor(node(self)->kind()))
            if (candidate.get() == &o) return wrap_operator(candidate);
        return Qnil;
    });
    JDEF(k, "get_operation", 0, 0, return wrap_operation(node(self)->getOperation()););
    JDEF(k, "is_member_of", 1, 1, {
        return flag(member_of(argv[0], node(self)));
    });
    // Attributes.
    JDEF(k, "has_attribute", 1, 1, return flag(node(self)->hasAttribute(symbol(argv[0]))););
    JDEF(k, "has_attribute_s", 1, 1, return flag(node(self)->hasAttributeS(str(argv[0]))););
    JDEF(k, "kind_of", 1, 1, return kind_symbol(node(self)->kindOf(symbol(argv[0]))););
    JDEF(k, "kind_of_s", 1, 1, return kind_symbol(node(self)->kindOfS(str(argv[0]))););
    JDEF(k, "remove_attribute", 1, 1, node(self)->removeAttribute(symbol(argv[0])); return self;);
    JDEF(k, "remove_attribute_s", 1, 1, node(self)->removeAttributeS(str(argv[0])); return self;);
    JDEF(k, "has_attributes", 0, 0, return flag(node(self)->hasAttributes()););
    JDEF(k, "num_attributes", 0, 0, return ruint(node(self)->numAttributes()););
    JDEF(k, "attribute_names", 0, 0, return list(node(self)->attributeNames(), [](c10::Symbol s) { return wrap_symbol(s); }););
    JDEF(k, "attribute_names_s", 0, 0, return list(node(self)->attributeNamesS(), [](const char* s) { return rstr(s); }););
    JDEF(k, "copy_attributes", 1, 1, node(self)->copyAttributes(*node(argv[0])); return self;);
    JDEF(k, "attribute", 2, 2, return attribute_value(node(self), kind_arg(argv[0]), symbol(argv[1])););
    JDEF(k, "set_attribute", 3, 3, set_attribute(node(self), kind_arg(argv[0]), symbol(argv[1]), argv[2]); return self;);
    JDEF(k, "print", 0, 5, return rstr(print_node(node(self), rb_ary_new_from_values(argc, argv))););
    JDEF(k, "dump", 0, 0, node(self)->dump(); return Qnil;);
    JDEF(k, "to_s", 0, 0, { std::ostringstream out; out << *node(self); return rstr(out.str()); });
    JDEF(k, "wrap", 0, 0, {
        auto& h = NodeH::get(self);
        auto ref = WrapRef{h.graph, live(h)->wrap(), nullptr, nullptr};
        return Owned<WrapRef>::create(wrap_class, ref);
    });
    JDEF(k, "==", 1, 1, return flag(rb_typeddata_is_kind_of(argv[0], &NodeH::type) && NodeH::get(self).ptr == NodeH::get(argv[0]).ptr););
    JDEF(k, "hash", 0, 0, return rint(reinterpret_cast<intptr_t>(NodeH::get(self).ptr)););
    JDEF(k, "close", 0, 0, return NodeH::close(self););
    JDEF(k, "cast", 1, 1, {
        Node* n = node(self);
        if (argv[0] == profile_class) return n->cast<tj::ProfileOp>() ? NodeH::create(profile_class, NodeH::get(self)) : Qnil;
        if (argv[0] == profile_ivalue_class) return n->cast<tj::ProfileIValueOp>() ? NodeH::create(profile_ivalue_class, NodeH::get(self)) : Qnil;
        TORCH_CHECK(argv[0] == node_class, "Unsupported node class");
        return self;
    });
    JDEF(k, "expect", 1, 1, {
        Node* n = node(self);
        if (argv[0] == profile_class) return NodeH::create(profile_class, Ir<Node>{NodeH::get(self).graph, n->expect<tj::ProfileOp>()});
        if (argv[0] == profile_ivalue_class) return NodeH::create(profile_ivalue_class, Ir<Node>{NodeH::get(self).graph, n->expect<tj::ProfileIValueOp>()});
        TORCH_CHECK(argv[0] == node_class, "Unsupported node class");
        return self;
    });
    // Typed attribute accessors f, fs, c, cs, ... and setters f_, fs_, ...
    static const char* kinds[] = {"f", "fs", "c", "cs", "i", "is", "s", "ss", "t", "ts", "g", "gs", "ty", "tys", "ival"};
    for (auto name : kinds) {
        rb_define_method(k, name, rbtorch::Method1([](VALUE self, VALUE key) -> VALUE {
            ID id = rb_frame_this_func();
            return checked([&] { return attribute_value(node(self), kind_arg(rb_str_new_cstr(rb_id2name(id))), symbol(key)); });
        }), 1);
        rb_define_method(k, (std::string(name) + "_").c_str(), rbtorch::Method2([](VALUE self, VALUE key, VALUE v) -> VALUE {
            std::string id = rb_id2name(rb_frame_this_func());
            return checked([&] {
                set_attribute(node(self), kind_arg(rb_str_new(id.data(), id.size() - 1)), symbol(key), v);
                return self;
            });
        }), 2);
    }
    // ProfileOp and ProfileIValueOp.
    JSDEF(profile_class, "new", 1, 2, {
        auto& g = graph(argv[0]);
        VALUE proc = argc > 1 ? argv[1] : rb_block_given_p() ? rb_block_proc() : Qnil;
        auto cb = NIL_P(proc) ? std::function<void(std::vector<c10::IValue>&)>() : profile_callback(proc);
        Node* n = new tj::ProfileOp(g.get(), cb);
        return NodeH::create(self, Ir<Node>{g, n});
    });
    JSDEF(profile_ivalue_class, "new", 1, 2, {
        auto& g = graph(argv[0]);
        VALUE proc = argc > 1 ? argv[1] : rb_block_given_p() ? rb_block_proc() : Qnil;
        auto cb = NIL_P(proc) ? std::function<void(std::vector<c10::IValue>&)>() : profile_callback(proc);
        Node* n = new tj::ProfileIValueOp(g.get(), cb);
        return NodeH::create(self, Ir<Node>{g, n});
    });
    JDEF(profile_class, "set_callback", 0, 1, {
        VALUE proc = argc ? argv[0] : rb_block_proc();
        profile_node<tj::ProfileOp>(self)->setCallback(profile_callback(proc));
        return Qnil;
    });
    JDEF(profile_ivalue_class, "set_callback", 0, 1, {
        VALUE proc = argc ? argv[0] : rb_block_proc();
        profile_node<tj::ProfileIValueOp>(self)->setCallback(profile_callback(proc));
        return Qnil;
    });
    JDEF(profile_class, "get_callback", 0, 0, return wrap_operation(tj::Operation(profile_node<tj::ProfileOp>(self)->getCallback())););
    JDEF(profile_ivalue_class, "get_callback", 0, 0, return wrap_operation(tj::Operation(profile_node<tj::ProfileIValueOp>(self)->getCallback())););
    JDEF(profile_class, "has_seen_tensor", 0, 0, return flag(profile_node<tj::ProfileOp>(self)->hasSeenTensor()););
    JDEF(profile_class, "set_has_seen_tensor", 1, 1, profile_node<tj::ProfileOp>(self)->setHasSeenTensor(boolean(argv[0])); return Qnil;);
    JDEF(profile_class, "clone_from", 1, 1, profile_node<tj::ProfileOp>(self)->cloneFrom(node(argv[0])); return Qnil;);
    JDEF(profile_ivalue_class, "clone_from", 1, 1, profile_node<tj::ProfileIValueOp>(self)->cloneFrom(node(argv[0])); return Qnil;);
    JDEF(profile_class, "alloc_new_instance", 1, 1, {
        auto& g = graph(argv[0]);
        return NodeH::create(profile_class, Ir<Node>{g, profile_node<tj::ProfileOp>(self)->allocNewInstance(g.get())});
    });
    JDEF(profile_ivalue_class, "alloc_new_instance", 1, 1, {
        auto& g = graph(argv[0]);
        return NodeH::create(profile_ivalue_class, Ir<Node>{g, profile_node<tj::ProfileIValueOp>(self)->allocNewInstance(g.get())});
    });
}

// PythonOp: only Python creates these nodes (prim::PythonOp, ConcretePythonOp in
// libtorch_python); its virtual members are called through the node's own vtable.
tj::PythonOp* python_op(VALUE self) {
    Node* n = node(self);
    TORCH_CHECK(n->kind() == c10::prim::PythonOp, "Expected a prim::PythonOp node");
    return static_cast<tj::PythonOp*>(n);
}
void define_python_op() {
    VALUE k = python_op_class;
    JDEF(k, "name", 0, 0, return rstr(python_op(self)->name()););
    JDEF(k, "write_scalars", 0, 0, { std::ostringstream out; python_op(self)->writeScalars(out); return rstr(out.str()); });
    JDEF(k, "lint_python", 0, 0, python_op(self)->lint_python(); return Qnil;);
    JDEF(k, "clone_from", 1, 1, python_op(self)->cloneFrom(node(argv[0])); return Qnil;);
    JDEF(k, "alloc_new_instance", 1, 1, {
        auto& g = graph(argv[0]);
        return NodeH::create(python_op_class, Ir<Node>{g, python_op(self)->allocNewInstance(g.get())});
    });
#ifdef RBTORCH_PYTHON
    JDEF(k, "autograd_function", 0, 0, {
        return python::locked([&]() -> VALUE {
            auto f = python_op(self)->autogradFunction();
            return f ? python::wrap_reference(f->release()) : Qnil;
        });
    });
    // Graph::createPythonOp and ConcretePythonOp are hidden in libtorch_python 2.8.0: a call through
    // the lazy binding would end the process (symbol lookup error), so the method raises instead.
    rb_define_method(graph_class, "create_python_op", rbtorch::MethodArgs([](int argc, VALUE*, VALUE) -> VALUE {
        rb_check_arity(argc, 3, 3);
        rb_raise(rb_eNotImpError, "torch::jit::Graph::createPythonOp is not exported by libtorch_python 2.8.0");
        return Qnil;
    }), -1);
#endif
}

void define_value() {
    VALUE k = value_class;
    JDEF(k, "type", 0, 0, return wrap_type(value(self)->type()););
    JDEF(k, "set_type", 1, 1, value(self)->setType(type_arg(argv[0])); return self;);
    JDEF(k, "infer_type_from", 1, 1, {
        Value* v = value(self);
        if (rb_typeddata_is_kind_of(argv[0], &type_descriptor)) v->inferTypeFrom(tensor(argv[0]));
        else v->inferTypeFrom(object_arg(argv[0]));
        return Qnil;
    });
    JDEF(k, "is_complete_tensor", 0, 0, return flag(value(self)->isCompleteTensor()););
    JDEF(k, "requires_grad", 0, 0, return flag(value(self)->requires_grad()););
    JDEF(k, "must_be_none", 0, 0, return flag(value(self)->mustBeNone()););
    JDEF(k, "must_not_be_none", 0, 0, return flag(value(self)->mustNotBeNone()););
    JDEF(k, "unique", 0, 0, return ruint(value(self)->unique()););
    JDEF(k, "has_debug_name", 0, 0, return flag(value(self)->hasDebugName()););
    JDEF(k, "set_debug_name", 1, 1, value(self)->setDebugName(str(argv[0])); return self;);
    JDEF(k, "debug_name", 0, 0, return rstr(value(self)->debugName()););
    JDEF(k, "debug_name_base", 0, 0, return rstr(value(self)->debugNameBase()););
    JDEF(k, "offset", 0, 0, return ruint(value(self)->offset()););
    JDEF(k, "set_offset", 1, 1, value(self)->setOffset(size_arg(argv[0])); return Qnil;);
    JDEF(k, "node", 0, 0, return wrap_node(value(self)->node()););
    JDEF(k, "owning_graph", 0, 0, return wrap_graph(ValueH::get(self).graph););
    JDEF(k, "uses", 0, 0, {
        auto& h = ValueH::get(self);
        return list(live(h)->uses(), [&](const tj::Use& u) { return UseH::create(use_class, UseRef{h.graph, u}); });
    });
    JDEF(k, "has_uses", 0, 0, return flag(value(self)->hasUses()););
    JDEF(k, "replace_first_use_with", 1, 1, value(self)->replaceFirstUseWith(value(argv[0])); return Qnil;);
    JDEF(k, "replace_all_uses_with", 1, 1, value(self)->replaceAllUsesWith(value(argv[0])); return Qnil;);
    JDEF(k, "replace_all_uses_after_node_with", 2, 2, value(self)->replaceAllUsesAfterNodeWith(node(argv[0]), value(argv[1])); return Qnil;);
    JDEF(k, "replace_all_uses_dominated_by_node_with", 2, 2, value(self)->replaceAllUsesDominatedByNodeWith(node(argv[0]), value(argv[1])); return Qnil;);
    JDEF(k, "copy_metadata", 1, 1, value(self)->copyMetadata(value(argv[0])); return self;);
    JDEF(k, "wrap", 0, 0, {
        auto& h = ValueH::get(self);
        return Owned<WrapRef>::create(wrap_class, WrapRef{h.graph, nullptr, live(h)->wrap(), nullptr});
    });
    JDEF(k, "==", 1, 1, return flag(rb_typeddata_is_kind_of(argv[0], &ValueH::type) && ValueH::get(self).ptr == ValueH::get(argv[0]).ptr););
    JDEF(k, "hash", 0, 0, return rint(reinterpret_cast<intptr_t>(ValueH::get(self).ptr)););
    JDEF(k, "close", 0, 0, return ValueH::close(self););
    JSDEF(k, "is_valid_name", 1, 1, return flag(tj::Value::isValidName(str(argv[0]))););
    // Use.
    JSDEF(use_class, "new", 2, 2, {
        auto& h = NodeH::get(argv[0]);
        return UseH::create(self, UseRef{h.graph, tj::Use(live(h), size_arg(argv[1]))});
    });
    JDEF(use_class, "user", 0, 0, return wrap_node(UseH::get(self).use.user););
    JDEF(use_class, "offset", 0, 0, return ruint(UseH::get(self).use.offset););
    JDEF(use_class, "==", 1, 1, return flag(rb_typeddata_is_kind_of(argv[0], &UseH::type) && UseH::get(self).use.operator==(UseH::get(argv[0]).use)););
}

void define_block() {
    VALUE k = block_class;
    JSDEF(k, "new", 1, 2, {
        auto& g = graph(argv[0]);
        Node* owner = argc > 1 ? node_opt(argv[1]) : nullptr;
        TORCH_CHECK(owner, "A block needs an owning node; use Node#add_block");
        return wrap_block(owner->addBlock());
    });
    JDEF(k, "inputs", 0, 0, return values_value(block(self)->inputs()););
    JDEF(k, "outputs", 0, 0, return values_value(block(self)->outputs()););
    JDEF(k, "nodes", 0, 0, { auto& h = BlockH::get(self); return ListH::create(list_class, NodeList{h.graph, live(h)->return_node(), tj::kNextDirection}); });
    JDEF(k, "return_node", 0, 0, return wrap_node(block(self)->return_node()););
    JDEF(k, "param_node", 0, 0, return wrap_node(block(self)->param_node()););
    JDEF(k, "owning_graph", 0, 0, return wrap_graph(BlockH::get(self).graph););
    JDEF(k, "owning_node", 0, 0, return wrap_node(block(self)->owningNode()););
    JDEF(k, "add_input", 0, 1, return wrap_value(block(self)->addInput(argc ? str(argv[0]) : "")););
    JDEF(k, "insert_input", 1, 2, return wrap_value(block(self)->insertInput(size_arg(argv[0]), argc > 1 ? str(argv[1]) : "")););
    JDEF(k, "erase_input", 1, 1, {
        Block* b = block(self);
        auto i = size_arg(argv[0]);
        TORCH_CHECK(i < b->inputs().size(), "Input index out of range");
        mark_dead(b->inputs()[i]);
        b->eraseInput(i);
        return Qnil;
    });
    JDEF(k, "remove_all_inputs", 0, 0, {
        Block* b = block(self);
        for (auto* v : b->inputs()) mark_dead(v);
        b->removeAllInputs();
        return Qnil;
    });
    JDEF(k, "register_output", 1, 1, return ruint(block(self)->registerOutput(value(argv[0]))););
    JDEF(k, "insert_output", 2, 2, return ruint(block(self)->insertOutput(size_arg(argv[0]), value(argv[1]))););
    JDEF(k, "erase_output", 1, 1, block(self)->eraseOutput(size_arg(argv[0])); return Qnil;);
    JDEF(k, "remove_all_outputs", 0, 0, block(self)->removeAllOutputs(); return Qnil;);
    JDEF(k, "replace_output", 2, 2, block(self)->replaceOutput(size_arg(argv[0]), value(argv[1])); return Qnil;);
    JDEF(k, "append_node", 1, 1, return wrap_node(block(self)->appendNode(node(argv[0]))););
    JDEF(k, "prepend_node", 1, 1, return wrap_node(block(self)->prependNode(node(argv[0]))););
    JDEF(k, "permute_inputs", 1, 1, block(self)->permuteInputs(sizes(argv[0])); return Qnil;);
    JDEF(k, "permute_outputs", 1, 1, block(self)->permuteOutputs(sizes(argv[0])); return Qnil;);
    JDEF(k, "clone_from", 1, 2, {
        VALUE proc = argc > 1 ? argv[1] : rb_block_given_p() ? rb_block_proc() : Qnil;
        with_callbacks([&] { block(self)->cloneFrom(block(argv[0]), value_map(proc)); });
        return Qnil;
    });
    JDEF(k, "remap_types", 0, 1, {
        VALUE proc = argc ? argv[0] : rb_block_proc();
        with_callbacks([&] { block(self)->remapTypes(type_map(proc)); });
        return Qnil;
    });
    JDEF(k, "clear", 0, 0, {
        Block* b = block(self);
        for (auto* n : b->nodes()) mark_dead(n);
        for (auto* v : b->inputs()) mark_dead(v);
        b->clear();
        return Qnil;
    });
    JDEF(k, "wrap", 0, 0, {
        auto& h = BlockH::get(self);
        return Owned<WrapRef>::create(wrap_class, WrapRef{h.graph, nullptr, nullptr, live(h)->wrap()});
    });
    JDEF(k, "==", 1, 1, return flag(rb_typeddata_is_kind_of(argv[0], &BlockH::type) && BlockH::get(self).ptr == BlockH::get(argv[0]).ptr););
    JDEF(k, "close", 0, 0, return BlockH::close(self););
    // Wrap<T>: cleared when the object is destroyed.
    JDEF(wrap_class, "elem", 0, 0, {
        auto& w = Owned<WrapRef>::get(self);
        if (w.n) return w.n->elem ? wrap_node(w.n->elem) : Qnil;
        if (w.v) return w.v->elem ? wrap_value(w.v->elem) : Qnil;
        return w.b && w.b->elem ? wrap_block(w.b->elem) : Qnil;
    });
    JDEF(wrap_class, "clear", 0, 0, {
        auto& w = Owned<WrapRef>::get(self);
        if (w.n) w.n->clear();
        if (w.v) w.v->clear();
        if (w.b) w.b->clear();
        return Qnil;
    });
    JSDEF(wrap_class, "new", 1, 1, {
        if (rb_typeddata_is_kind_of(argv[0], &NodeH::type)) return rb_funcall(argv[0], rb_intern("wrap"), 0);
        if (rb_typeddata_is_kind_of(argv[0], &ValueH::type)) return rb_funcall(argv[0], rb_intern("wrap"), 0);
        return rb_funcall(argv[0], rb_intern("wrap"), 0);
    });
}

// generic_graph_node_list and its iterator: (current node, direction).
void define_lists() {
    VALUE l = list_class, it = iter_class;
    JSDEF(l, "new", 2, 2, { auto& h = NodeH::get(argv[0]); return ListH::create(self, NodeList{h.graph, live(h), static_cast<int>(i64(argv[1]))}); });
    JDEF(l, "begin", 0, 0, { auto& x = ListH::get(self); return IterH::create(iter_class, NodeList{x.graph, step(x.head, x.dir), x.dir}); });
    JDEF(l, "end", 0, 0, { auto& x = ListH::get(self); return IterH::create(iter_class, NodeList{x.graph, x.head, x.dir}); });
    JDEF(l, "rbegin", 0, 0, { auto& x = ListH::get(self); return IterH::create(iter_class, NodeList{x.graph, step(x.head, !x.dir), !x.dir}); });
    JDEF(l, "rend", 0, 0, { auto& x = ListH::get(self); return IterH::create(iter_class, NodeList{x.graph, x.head, !x.dir}); });
    JDEF(l, "front", 0, 0, { auto& x = ListH::get(self); Node* n = step(x.head, x.dir); return n == x.head ? Qnil : wrap_node(n); });
    JDEF(l, "back", 0, 0, { auto& x = ListH::get(self); Node* n = step(x.head, !x.dir); return n == x.head ? Qnil : wrap_node(n); });
    JDEF(l, "reverse", 0, 0, { auto& x = ListH::get(self); return ListH::create(list_class, NodeList{x.graph, x.head, !x.dir}); });
    JDEF(l, "to_a", 0, 0, {
        auto& x = ListH::get(self);
        TORCH_CHECK(!dead().count(x.head), "IR object was destroyed");
        std::vector<Node*> ns;
        for (Node* n = step(x.head, x.dir); n != x.head; n = step(n, x.dir)) ns.push_back(n);
        return nodes_value(ns);
    });
    JSDEF(it, "new", 0, 2, {
        if (!argc) return IterH::create(self, NodeList{nullptr, nullptr, tj::kNextDirection});
        auto& h = NodeH::get(argv[0]);
        return IterH::create(self, NodeList{h.graph, live(h), argc > 1 ? static_cast<int>(i64(argv[1])) : tj::kNextDirection});
    });
    JDEF(it, "deref", 0, 0, { auto& x = IterH::get(self); TORCH_CHECK(x.head && !dead().count(x.head), "Invalid iterator"); return wrap_node(x.head); });
    JDEF(it, "increment", 0, 0, { auto& x = IterH::get(self); TORCH_CHECK(x.head, "Invalid iterator"); x.head = step(x.head, x.dir); return self; });
    JDEF(it, "decrement", 0, 0, { auto& x = IterH::get(self); TORCH_CHECK(x.head, "Invalid iterator"); x.head = step(x.head, !x.dir); return self; });
    JDEF(it, "post_increment", 0, 0, {
        auto& x = IterH::get(self);
        TORCH_CHECK(x.head, "Invalid iterator");
        VALUE old = IterH::create(iter_class, x);
        x.head = step(x.head, x.dir);
        return old;
    });
    JDEF(it, "post_decrement", 0, 0, {
        auto& x = IterH::get(self);
        TORCH_CHECK(x.head, "Invalid iterator");
        VALUE old = IterH::create(iter_class, x);
        x.head = step(x.head, !x.dir);
        return old;
    });
    JDEF(it, "reverse", 0, 0, { auto& x = IterH::get(self); return IterH::create(iter_class, NodeList{x.graph, x.head, !x.dir}); });
    JDEF(it, "destroy_current", 0, 0, {
        auto& x = IterH::get(self);
        TORCH_CHECK(x.head && !dead().count(x.head), "Invalid iterator");
        Node* n = x.head;
        for (auto* v : n->outputs()) TORCH_CHECK(!v->hasUses(), "Cannot destroy a node whose outputs have uses");
        x.head = step(n, !x.dir);
        mark_dead(n);
        n->destroy();
        return Qnil;
    });
    JDEF(it, "assign", 1, 1, { IterH::get(self) = IterH::get(argv[0]); return self; });
    JDEF(it, "dup", 0, 0, return IterH::create(iter_class, IterH::get(self)););
    JDEF(it, "==", 1, 1, return flag(rb_typeddata_is_kind_of(argv[0], &IterH::type) && IterH::get(self).head == IterH::get(argv[0]).head););
    JDEF(it, "!=", 1, 1, return flag(!rb_typeddata_is_kind_of(argv[0], &IterH::type) || IterH::get(self).head != IterH::get(argv[0]).head););
}

void define_scopes() {
    VALUE k = scope_class;
    JSDEF(k, "new", 0, 2, {
        if (!argc) return ScopeH::create(self, c10::make_intrusive<tj::Scope>());
        return ScopeH::create(self, c10::make_intrusive<tj::Scope>(scope(argv[0]), symbol(argv[1])));
    });
    JDEF(k, "push", 1, 1, return wrap_scope(ScopeH::get(self)->push(symbol(argv[0]))););
    JDEF(k, "parent", 0, 0, return wrap_scope(ScopeH::get(self)->parent()););
    JDEF(k, "is_root", 0, 0, return flag(ScopeH::get(self)->isRoot()););
    JDEF(k, "is_blank", 0, 0, return flag(ScopeH::get(self)->isBlank()););
    JDEF(k, "get_root", 0, 0, return wrap_scope(ScopeH::get(self)->getRoot()););
    JDEF(k, "get_depth", 0, 0, return ruint(ScopeH::get(self)->getDepth()););
    JDEF(k, "name", 0, 0, return wrap_symbol(ScopeH::get(self)->name()););
    JDEF(k, "names_from_root", 0, 1, return rstr(ScopeH::get(self)->namesFromRoot(argc ? str(argv[0]) : "/")););
    // ModuleInstanceInfo.
    JSDEF(info_class, "new", 0, 2, {
        if (!argc) return InfoH::create(self);
        rb_check_arity(argc, 2, 2);
        return InfoH::create(self, class_type(argv[0]), str(argv[1]));
    });
    JDEF(info_class, "class_type", 0, 0, { auto t = InfoH::get(self).class_type(); return t ? wrap_type(t) : Qnil; });
    JDEF(info_class, "instance_name", 0, 0, return rstr(InfoH::get(self).instance_name()););
    JDEF(info_class, "==", 1, 1, return flag(rb_typeddata_is_kind_of(argv[0], &InfoH::type) && InfoH::get(self) == InfoH::get(argv[0])););
    // InlinedCallStack: Function* must stay alive (keep its unit or module referenced).
    VALUE c = callstack_class;
    JSDEF(c, "new", 2, 5, {
        bool chained = rb_typeddata_is_kind_of(argv[0], &StackH::type);
        int at = chained ? 1 : 0;
        TORCH_CHECK(argc >= at + 2, "Expected function and source range");
        auto* fn = &function(argv[at]);
        auto& r = range(argv[at + 1]);
        std::optional<tj::ModuleInstanceInfo> info;
        if (argc > at + 2 && !NIL_P(argv[at + 2])) info = InfoH::get(argv[at + 2]);
        std::optional<std::string> name;
        if (argc > at + 3) name = str(argv[at + 3]);
        c10::intrusive_ptr<tj::InlinedCallStack> s;
        if (chained) {
            auto callee = StackH::get(argv[0]);
            if (name) s = c10::make_intrusive<tj::InlinedCallStack>(callee, fn, r, info, *name);
            else if (argc > 3) s = c10::make_intrusive<tj::InlinedCallStack>(callee, fn, r, info);
            else s = c10::make_intrusive<tj::InlinedCallStack>(callee, fn, r);
        } else {
            if (name) s = c10::make_intrusive<tj::InlinedCallStack>(fn, r, info, *name);
            else if (argc > 2) s = c10::make_intrusive<tj::InlinedCallStack>(fn, r, info);
            else s = c10::make_intrusive<tj::InlinedCallStack>(fn, r);
        }
        VALUE result = StackH::create(self, s);
        rb_iv_set(result, "@function", argv[at]);
        return result;
    });
    JDEF(c, "callee", 0, 0, { auto x = StackH::get(self)->callee(); return x ? wrap_callstack(*x) : Qnil; });
    JDEF(c, "set_callee", 1, 1, {
        std::optional<tj::InlinedCallStackPtr> x;
        if (!NIL_P(argv[0])) x = callstack(argv[0]);
        StackH::get(self)->setCallee(x);
        return Qnil;
    });
    JDEF(c, "module_instance", 0, 0, { auto x = StackH::get(self)->module_instance(); return x ? InfoH::create(info_class, *x) : Qnil; });
    JDEF(c, "source_range", 0, 0, return wrap_range(StackH::get(self)->source_range()););
    JDEF(c, "function", 0, 0, return rb_iv_get(self, "@function"););
    JDEF(c, "function_name", 0, 0, return rstr(StackH::get(self)->function_name()););
    JDEF(c, "vec", 0, 0, {
        VALUE fn = rb_iv_get(self, "@function");
        return list(StackH::get(self)->vec(), [&](const tj::InlinedCallStackEntry& e) {
            const auto& info = std::get<2>(e);
            return rb_ary_new_from_args(3, std::get<0>(e) ? fn : Qnil, wrap_range(std::get<1>(e)),
                                        info ? InfoH::create(info_class, *info) : Qnil);
        });
    });
    JDEF(c, "==", 1, 1, return flag(rb_typeddata_is_kind_of(argv[0], &StackH::type) && *StackH::get(self) == *StackH::get(argv[0])););
    JDEF(c, "!=", 1, 1, return flag(!rb_typeddata_is_kind_of(argv[0], &StackH::type) || *StackH::get(self) != *StackH::get(argv[0])););
}

void define_guards() {
    // WithInsertPoint and WithCurrentScope: the C++ destructor runs in #close (or at block end).
    JSDEF(insert_class, "new", 1, 1, {
        if (rb_typeddata_is_kind_of(argv[0], &BlockH::type)) {
            auto& h = BlockH::get(argv[0]);
            InsertGuard g{h.graph, std::nullopt};
            VALUE obj = Owned<InsertGuard>::create(self, std::move(g));
            Owned<InsertGuard>::get(obj).guard.emplace(live(h));
            return obj;
        }
        auto& h = NodeH::get(argv[0]);
        VALUE obj = Owned<InsertGuard>::create(self, InsertGuard{h.graph, std::nullopt});
        Owned<InsertGuard>::get(obj).guard.emplace(live(h));
        return obj;
    });
    JDEF(insert_class, "close", 0, 0, {
        if (RTYPEDDATA_DATA(self)) Owned<InsertGuard>::get(self).guard.reset();
        return Owned<InsertGuard>::close(self);
    });
    JSDEF(current_scope_class, "new", 2, 2, {
        auto& g = graph(argv[0]);
        VALUE obj = Owned<ScopeGuard>::create(self, ScopeGuard{g, std::nullopt});
        Owned<ScopeGuard>::get(obj).guard.emplace(*g, scope(argv[1]));
        return obj;
    });
    JDEF(current_scope_class, "close", 0, 0, {
        if (RTYPEDDATA_DATA(self)) Owned<ScopeGuard>::get(self).guard.reset();
        return Owned<ScopeGuard>::close(self);
    });
}

void define_attributes() {
    // AttributeValue hierarchy: new(kind, name, value) for scalar and vector values.
    for (VALUE k : {scalar_attr_class, vector_attr_class, graph_attr_class, graphs_attr_class}) {
        JSDEF(k, "new", 2, 3, {
            tj::AttributeKind kind;
            VALUE name, payload;
            if (self == graph_attr_class) { kind = tj::AttributeKind::g; name = argv[0]; payload = argv[1]; }
            else if (self == graphs_attr_class) { kind = tj::AttributeKind::gs; name = argv[0]; payload = argv[1]; }
            else { rb_check_arity(argc, 3, 3); kind = kind_arg(argv[0]); name = argv[1]; payload = argv[2]; }
            auto a = make_attribute(kind, symbol(name), payload);
            TORCH_CHECK(attribute_class(kind) == self, "Attribute kind does not match the class");
            return AttrH::create(self, std::shared_ptr<tj::AttributeValue>(std::move(a)));
        });
    }
    VALUE k = attr_class;
    JDEF(k, "name", 0, 0, return wrap_symbol(AttrH::get(self)->name););
    JDEF(k, "kind", 0, 0, return kind_symbol(AttrH::get(self)->kind()););
    JDEF(k, "clone", 0, 0, return wrap_attribute(AttrH::get(self)->clone()););
    JDEF(k, "value", 0, 0, return attribute_payload(*AttrH::get(self)););
    JDEF(k, "close", 0, 0, return AttrH::close(self););
    JSDEF(rb_path2class("RbTorchAI::Jit"), "to_string", 1, 1, {
        if (RB_INTEGER_TYPE_P(argv[0])) {
            auto i = i64(argv[0]);
            TORCH_CHECK(i >= 0 && i <= static_cast<int64_t>(tj::AttributeKind::ival), "Invalid AttributeKind");
            return rstr(tj::toString(static_cast<tj::AttributeKind>(i)));
        }
        return rstr(tj::toString(kind_arg(argv[0])));
    });
    // IRAttributeError: message built by the C++ constructor.
    JSDEF(attr_error_class, "build", 2, 2, {
        tj::IRAttributeError e(symbol(argv[0]), boolean(argv[1]));
        return rstr(e.what());
    });
}

void define_functions(VALUE jit) {
    JSDEF(jit, "find_all_nodes", 2, 3, {
        bool recurse = argc > 2 && boolean(argv[2]);
        auto kind = symbol(argv[1]);
        if (RB_TYPE_P(argv[0], T_ARRAY)) {
            std::vector<Block*> bs;
            for (long i = 0; i < RARRAY_LEN(argv[0]); ++i) bs.push_back(block(rb_ary_entry(argv[0], i)));
            return nodes_value(tj::findAllNodes(bs, kind, recurse));
        }
        if (rb_typeddata_is_kind_of(argv[0], &BlockH::type)) return nodes_value(tj::findAllNodes(*block(argv[0]), kind, recurse));
        return nodes_value(tj::findAllNodes(*graph(argv[0]), kind, recurse));
    });
    JSDEF(jit, "insert_graph", 3, 4, {
        auto& g = graph(argv[0]);
        auto& callee = graph(argv[1]);
        auto inputs = values(argv[2]);
        if (argc < 4) return values_value(tj::insertGraph(*g, *callee, inputs));
        std::unordered_map<Value*, Value*> map;
        auto out = tj::insertGraph(*g, *callee, inputs, map);
        for (auto& [from, to] : map) rb_hash_aset(argv[3], wrap_value(from), wrap_value(to));
        return values_value(out);
    });
    JSDEF(jit, "insert_constant", 2, 4, return wrap_value(tj::insertConstant(*graph(argv[0]), ivalue(argv[1]), range_opt(JARG(2, Qnil)), scope_opt(JARG(3, Qnil)))););
    JSDEF(jit, "try_insert_constant", 2, 4, {
        auto v = tj::tryInsertConstant(*graph(argv[0]), ivalue(argv[1]), range_opt(JARG(2, Qnil)), scope_opt(JARG(3, Qnil)));
        return v ? wrap_value(*v) : Qnil;
    });
    JSDEF(jit, "to_ivalue", 1, 1, { auto v = tj::toIValue(value(argv[0])); return v ? wrap_ivalue(*v) : Qnil; });
    JSDEF(jit, "constant_as", 2, 2, {
        auto v = tj::toIValue(value(argv[0]));
        if (!v) return Qnil;
        auto expected = type_arg(argv[1]);
        if (!v->type()->isSubtypeOf(*expected)) return Qnil;
        return wrap_ivalue(*v);
    });
    JSDEF(jit, "lint_graph", 1, 1, tj::LintGraph(graph(argv[0])); return Qnil;);
    JSDEF(jit, "create_tuple_unpack", 1, 1, return values_value(tj::createTupleUnpack(value(argv[0]))););
    JSDEF(jit, "unpack_outputs", 1, 1, return values_value(tj::unpackOutputs(values(argv[0]))););
    JSDEF(jit, "inline_call_to", 2, 3, {
        Node* n = node(argv[0]);
        auto& callee = graph_function(argv[1]);
        if (argc > 2 && rb_typeddata_is_kind_of(argv[2], &GraphH::type))
            return values_value(tj::inlineCallTo(n, &callee, graph(argv[2]).get()));
        return values_value(tj::inlineCallTo(n, &callee, argc > 2 ? boolean(argv[2]) : true));
    });
    JSDEF(jit, "replace_block_with_fallback_graph", 2, 2, return wrap_node(tj::replaceBlockWithFallbackGraph(block(argv[0]), values(argv[1]))););
    JSDEF(jit, "get_nodes_module_hierarchy", 1, 1, return rstr(tj::utils::getNodesModuleHierarchy(*node(argv[0]))););
    JSDEF(jit, "get_module_info", 1, 1, return rstr(tj::utils::get_module_info(InfoH::get(argv[0]))););
}
}  // namespace

void register_ir(VALUE jit) {
    graph_class = define_class(jit, "Graph");
    node_class = define_class(jit, "Node");
    value_class = define_class(jit, "Value");
    block_class = define_class(jit, "Block");
    use_class = define_class(jit, "Use");
    scope_class = define_class(jit, "Scope");
    callstack_class = define_class(jit, "InlinedCallStack");
    info_class = define_class(jit, "ModuleInstanceInfo");
    list_class = define_class(jit, "GraphNodeList");
    iter_class = define_class(jit, "GraphNodeListIterator");
    insert_class = define_class(jit, "WithInsertPoint");
    current_scope_class = define_class(jit, "WithCurrentScope");
    wrap_class = define_class(jit, "Wrap");
    attr_class = define_class(jit, "AttributeValue");
    scalar_attr_class = define_class(jit, "ScalarAttributeValue", attr_class);
    vector_attr_class = define_class(jit, "VectorAttributeValue", attr_class);
    graph_attr_class = define_class(jit, "GraphAttr", attr_class);
    graphs_attr_class = define_class(jit, "GraphsAttr", attr_class);
    profile_class = define_class(jit, "ProfileOp", node_class);
    profile_ivalue_class = define_class(jit, "ProfileIValueOp", node_class);
    python_op_class = define_class(jit, "PythonOp", node_class);
    attr_error_class = rb_define_class_under(jit, "IRAttributeError", rb_eStandardError);
    for (VALUE* k : {&graph_class, &node_class, &value_class, &block_class, &use_class, &scope_class, &callstack_class,
                     &info_class, &list_class, &iter_class, &insert_class, &current_scope_class, &wrap_class, &attr_class,
                     &scalar_attr_class, &vector_attr_class, &graph_attr_class, &graphs_attr_class, &profile_class,
                     &profile_ivalue_class, &attr_error_class, &python_op_class})
        rb_global_variable(k);
    rb_define_const(jit, "K_NEXT_DIRECTION", INT2NUM(tj::kNextDirection));
    rb_define_const(jit, "K_PREV_DIRECTION", INT2NUM(tj::kPrevDirection));
    define_graph();
    define_node();
    define_value();
    define_python_op();
    define_block();
    define_lists();
    define_scopes();
    define_guards();
    define_attributes();
    define_functions(jit);
}
}  // namespace jit
}  // namespace rbtorch
