// SPDX-License-Identifier: GPL-3.0-only
// Stage 1.8: TorchScript runtime: Stack and its helpers (ATen/core/stack.h), Operation,
// Operator and the operator registry, interpreter Code, GraphExecutor, ExecutionPlan,
// ArgumentSpec, executor settings, guards, schema parsing and JITException.
#include <torch/csrc/jit/runtime/argument_spec.h>
#include <torch/csrc/jit/runtime/custom_operator.h>
#include <torch/csrc/jit/runtime/jit_exception.h>
#include <torch/csrc/jit/runtime/variable_tensor_list.h>
#include <torch/csrc/jit/runtime/instruction.h>
#include <torch/csrc/jit/frontend/function_schema_parser.h>
#include <torch/csrc/jit/frontend/versioned_symbols.h>
#include <torch/csrc/jit/frontend/strtod.h>
#include <torch/csrc/jit/python/update_graph_executor_opt.h>
#include <ATen/core/function.h>
#include "jit_common.hpp"

namespace rbtorch {
namespace jit {
namespace {
// A stack owned by its handle, or borrowed from C++ for the duration of a callback.
struct StackRef {
    Stack own;
    Stack* borrowed = nullptr;
    Stack& get() { return borrowed ? *borrowed : own; }
};
using StackH = Owned<StackRef>;
using OperatorH = Owned<std::shared_ptr<tj::Operator>>;
using OperationH = Owned<tj::Operation>;
struct CodeRef { tj::Code code; };
using CodeH = Owned<CodeRef>;
struct ExecutorRef { std::shared_ptr<tj::GraphExecutor> own; tj::GraphExecutor* ptr; };
using ExecutorH = Owned<ExecutorRef>;
using PlanH = Owned<tj::ExecutionPlan>;
// InterpreterState::getFuture is not exported: the handle keeps the future of run_async
// (or one created first, completed together with the future of run_async).
struct StateRef {
    tj::InterpreterState state;
    c10::TypePtr return_type;
    c10::intrusive_ptr<c10::ivalue::Future> future;
};
using StateH = Owned<StateRef>;
using SpecH = Owned<tj::ArgumentSpec>;
struct InfoRef { std::shared_ptr<tj::ArgumentSpec> spec; size_t i; };
using InfoH = Owned<InfoRef>;
using CreatorH = Owned<std::shared_ptr<tj::ArgumentSpecCreator>>;
using CompleteH = Owned<std::shared_ptr<tj::CompleteArgumentSpec>>;
struct CompleteInfoRef { std::shared_ptr<tj::CompleteArgumentSpec> spec; int i; };
using CompleteInfoH = Owned<CompleteInfoRef>;
using SetH = Owned<std::vector<std::shared_ptr<tj::Operator>>>;
template <class T>
struct OpMap { tj::OperatorMap<T> map; };
struct RubyValue { std::shared_ptr<gvl::Held> held; };
using MapH = Owned<std::shared_ptr<tj::OperatorMap<RubyValue>>>;
using SchemaMapH = Owned<std::shared_ptr<tj::FunctionSchemaMap<RubyValue>>>;
using RegistrationH = Owned<std::shared_ptr<tj::RegisterOperators>>;
using ContinuationH = Owned<std::shared_ptr<tj::InterpreterContinuation>>;
using ProfilingGuardH = Owned<tj::EnableProfilingGuard>;
using OptimizerGuardH = Owned<tj::GraphOptimizerEnabledGuard>;

VALUE stack_class, operator_class, operation_class, code_class, mobile_code_class, executor_class, plan_class,
    state_class, spec_class, info_class, creator_class, complete_class, complete_info_class, set_class, map_class,
    schema_map_class, registration_class, continuation_class, profiling_guard_class, optimizer_guard_class,
    jit_exception_class, suspend_class, instruction_class, executor_state_class;

c10::AliasAnalysisKind alias_kind(VALUE v) {
    if (NIL_P(v)) return c10::AliasAnalysisKind::FROM_SCHEMA;
    auto s = SYMBOL_P(v) ? std::string(rb_id2name(SYM2ID(v))) : str(v);
    if (s == "internal_special_case" || s == "INTERNAL_SPECIAL_CASE") return c10::AliasAnalysisKind::INTERNAL_SPECIAL_CASE;
    if (s == "conservative" || s == "CONSERVATIVE") return c10::AliasAnalysisKind::CONSERVATIVE;
    if (s == "pure_function" || s == "PURE_FUNCTION") return c10::AliasAnalysisKind::PURE_FUNCTION;
    TORCH_CHECK(s == "from_schema" || s == "FROM_SCHEMA", "Unknown AliasAnalysisKind ", s);
    return c10::AliasAnalysisKind::FROM_SCHEMA;
}
VALUE alias_symbol(c10::AliasAnalysisKind k) {
    return ID2SYM(rb_intern(c10::toString(k)));
}
std::vector<c10::Argument> arguments(VALUE v) {
    std::vector<c10::Argument> result;
    if (NIL_P(v)) return result;
    for (long i = 0; i < RARRAY_LEN(v); ++i) result.push_back(Owned<c10::Argument>::get(rb_ary_entry(v, i)));
    return result;
}
std::shared_ptr<tj::Operator> find_shared(const tj::Operator* o, c10::Symbol kind) {
    for (auto& candidate : tj::getAllOperatorsFor(kind))
        if (candidate.get() == o) return candidate;
    return nullptr;
}
VALUE operators_value(const std::vector<std::shared_ptr<tj::Operator>>& ops) {
    return list(ops, [](const std::shared_ptr<tj::Operator>& o) { return wrap_operator(o); });
}
std::vector<std::string> literal_list(VALUE v) {
    if (RB_TYPE_P(v, T_STRING)) return {str(v)};
    return strings(v);
}
std::vector<std::shared_ptr<tj::Operator>> literal_ops(const std::vector<std::string>& sigs) {
    std::vector<std::shared_ptr<tj::Operator>> result;
    for (auto& s : sigs) result.push_back(tj::getOperatorForLiteral(s.c_str()));
    return result;
}
RubyValue ruby_value(VALUE v) { return RubyValue{std::make_shared<gvl::Held>(v)}; }
// pop<Types...>(stack): the types as Symbols, first to last. Every element is checked before the
// first one leaves the stack.
struct PopType {
    const char* name;
    bool (*holds)(const c10::IValue&);
    c10::IValue (*pop)(Stack&);
};
template <class T>
c10::IValue pop_one(Stack& s) { return std::get<0>(tj::pop<T>(s)); }
VALUE pop_types(Stack& s, VALUE names) {
    using V = c10::IValue;
    static const PopType types[] = {
        {"tensor", [](const V& v) { return v.isTensor(); }, pop_one<at::Tensor>},
        {"int", [](const V& v) { return v.isInt(); }, pop_one<int64_t>},
        {"float", [](const V& v) { return v.isDouble(); }, pop_one<double>},
        {"complex", [](const V& v) { return v.isComplexDouble(); }, pop_one<c10::complex<double>>},
        {"bool", [](const V& v) { return v.isBool(); }, pop_one<bool>},
        {"string", [](const V& v) { return v.isString(); }, pop_one<std::string>},
        {"scalar", [](const V& v) { return v.isScalar(); }, pop_one<at::Scalar>},
        {"device", [](const V& v) { return v.isDevice(); }, pop_one<c10::Device>},
        {"int_list", [](const V& v) { return v.isIntList(); }, pop_one<std::vector<int64_t>>},
        {"float_list", [](const V& v) { return v.isDoubleList(); }, pop_one<std::vector<double>>},
        {"tensor_list", [](const V& v) { return v.isTensorList(); }, pop_one<std::vector<at::Tensor>>},
        {"ivalue", [](const V&) { return true; }, pop_one<V>}};
    auto count = static_cast<size_t>(RARRAY_LEN(names));
    TORCH_CHECK(count > 0, "Expected at least one type");
    TORCH_CHECK(count <= s.size(), "Stack has fewer elements");
    std::vector<const PopType*> found;
    for (size_t i = 0; i < count; ++i) {
        VALUE item = rb_ary_entry(names, static_cast<long>(i));
        auto name = SYMBOL_P(item) ? std::string(rb_id2name(SYM2ID(item))) : str(item);
        const PopType* type = nullptr;
        for (const auto& candidate : types)
            if (name == candidate.name) type = &candidate;
        TORCH_CHECK(type, "Unknown stack type ", name);
        const auto& value = tj::peek(s, i, count);
        TORCH_CHECK(type->holds(value), "Expected ", name, " at position ", i, " but got ", value.tagKind());
        found.push_back(type);
    }
    Stack values(count);
    for (size_t i = count; i-- > 0;) values[i] = found[i]->pop(s);
    return ivalues_value(values);
}
VALUE stack_entries(const std::vector<tj::StackEntry>& entries) {
    return list(entries, [](const tj::StackEntry& e) { return rb_ary_new_from_args(2, rstr(e.filename), wrap_range(e.range)); });
}
}  // namespace

// ------------------------------------------------------------------------------------------
Stack& stack(VALUE v) { return StackH::get(v).get(); }
VALUE wrap_stack(Stack s) { return StackH::create(stack_class, StackRef{std::move(s), nullptr}); }
VALUE borrow_stack(Stack& s) { return StackH::create(stack_class, StackRef{{}, &s}); }
void close_stack(VALUE v) { StackH::close(v); }
std::shared_ptr<tj::Operator> op(VALUE v) { return OperatorH::get(v); }
VALUE wrap_operator(std::shared_ptr<tj::Operator> o) { return o ? OperatorH::create(operator_class, std::move(o)) : Qnil; }
std::string tag_name(at::Tag t) {
    static const char* names[] = {"core", "cudagraph_unsafe", "data_dependent_output", "dynamic_output_shape",
                                  "flexible_layout", "generated", "inplace_view", "maybe_aliasing_or_mutating",
                                  "needs_contiguous_strides", "needs_exact_strides", "needs_fixed_stride_order",
                                  "nondeterministic_bitwise", "nondeterministic_seeded", "pointwise",
                                  "pt2_compliant_tag", "view_copy"};
    return names[static_cast<int>(t)];
}

tj::Operation operation(VALUE v) {
    if (rb_typeddata_is_kind_of(v, &OperationH::type)) return OperationH::get(v);
    auto held = std::make_shared<gvl::Held>(v);
    return tj::Operation([held](Stack& s) {
        gvl::callback([&] {
            VALUE view = borrow_stack(s);
            struct Args { VALUE p; VALUE v; } a{held->get(), view};
            int state = 0;
            rb_protect([](VALUE d) -> VALUE {
                auto* x = reinterpret_cast<Args*>(d);
                return rb_funcall(x->p, rb_intern("call"), 1, x->v);
            }, reinterpret_cast<VALUE>(&a), &state);
            close_stack(view);
            if (state) throw RubyError{state};
        });
    });
}
VALUE wrap_operation(tj::Operation o) { return OperationH::create(operation_class, std::move(o)); }
tj::Code& code(VALUE v) { return CodeH::get(v).code; }
VALUE wrap_code(const tj::Code& c) { return CodeH::create(code_class, CodeRef{c}); }
VALUE wrap_executor(tj::GraphExecutor& e, VALUE owner) {
    VALUE obj = ExecutorH::create(executor_class, ExecutorRef{nullptr, &e});
    rb_iv_set(obj, "@owner", owner);
    return obj;
}
VALUE wrap_plan(const tj::ExecutionPlan& p) { return PlanH::create(plan_class, p); }
VALUE wrap_graph_executor_state(const tj::GraphExecutorState& s) {
    VALUE plans = rb_hash_new();
    for (auto& [spec, plan] : s.execution_plans) rb_hash_aset(plans, SpecH::create(spec_class, spec), wrap_plan(plan));
    VALUE fallback = wrap_plan(s.fallback);
    VALUE g = s.graph ? wrap_graph(shared(const_cast<Graph*>(s.graph))) : Qnil;
    return rb_funcall(executor_state_class, rb_intern("new"), 3, g, fallback, plans);
}
tj::TaskLauncher launcher(VALUE v) {
    if (NIL_P(v)) return at::launch;
    auto held = std::make_shared<gvl::Held>(v);
    return [held](std::function<void()> task) {
        // The task runs when the Ruby launcher calls the Proc it receives.
        auto shared_task = std::make_shared<std::function<void()>>(std::move(task));
        gvl::callback([&] {
            VALUE runner = OperationH::create(operation_class, tj::Operation([shared_task](Stack&) { (*shared_task)(); }));
            call_proc(held->get(), 1, &runner);
        });
    };
}

namespace {
void define_stack(VALUE jit) {
    VALUE k = stack_class;
    JSDEF(k, "new", 0, 1, return StackH::create(self, StackRef{argc ? ivalues(argv[0]) : Stack{}, nullptr}););
    JDEF(k, "size", 0, 0, return ruint(stack(self).size()););
    JDEF(k, "to_a", 0, 0, return ivalues_value(stack(self)););
    JDEF(k, "boxes", 0, 0, return list(stack(self), [](const c10::IValue& v) { return box_ivalue(v); }););
    JDEF(k, "[]", 1, 1, {
        auto& s = stack(self);
        auto i = i64(argv[0]);
        if (i < 0) i += static_cast<int64_t>(s.size());
        TORCH_CHECK(i >= 0 && static_cast<size_t>(i) < s.size(), "Stack index out of range");
        return wrap_ivalue(s[i]);
    });
    JDEF(k, "close", 0, 0, return StackH::close(self););
    // Free functions of ATen/core/stack.h (Stack& and Stack* overloads map to the same object).
    JSDEF(jit, "peek", 3, 3, {
        auto& s = stack(argv[0]);
        auto i = size_arg(argv[1]), n = size_arg(argv[2]);
        TORCH_CHECK(n <= s.size() && i < n, "Stack index out of range");
        return wrap_ivalue(tj::peek(s, i, n));
    });
    JSDEF(jit, "peek_slice", 4, 4, {
        auto& s = stack(argv[0]);
        auto i = size_arg(argv[1]), len = size_arg(argv[2]), n = size_arg(argv[3]);
        TORCH_CHECK(n <= s.size() && i + len <= n, "Stack slice out of range");
        return ivalues_value(tj::peekSlice(s, i, len, n));
    });
    JSDEF(jit, "last", 2, 2, {
        auto& s = stack(argv[0]);
        auto n = size_arg(argv[1]);
        TORCH_CHECK(n <= s.size(), "Stack has fewer elements");
        return ivalues_value(tj::last(s, n));
    });
    JSDEF(jit, "drop", 2, 2, {
        auto& s = stack(argv[0]);
        auto n = size_arg(argv[1]);
        TORCH_CHECK(n <= s.size(), "Stack has fewer elements");
        tj::drop(s, n);
        return Qnil;
    });
    JSDEF(jit, "pop", 1, 2, {
        auto& s = stack(argv[0]);
        if (argc == 1) {
            TORCH_CHECK(!s.empty(), "Empty stack");
            return wrap_ivalue(tj::pop(s));
        }
        if (RB_TYPE_P(argv[1], T_ARRAY)) return pop_types(s, argv[1]);
        auto n = size_arg(argv[1]);
        TORCH_CHECK(n <= s.size(), "Stack has fewer elements");
        return ivalues_value(tj::pop(s, n));
    });
    JSDEF(jit, "push", 1, UNLIMITED_ARGUMENTS, {
        auto& s = stack(argv[0]);
        for (int i = 1; i < argc; ++i) tj::push_one(s, ivalue(argv[i]));
        return Qnil;
    });
    JSDEF(jit, "push_one", 2, 2, {
        auto& s = stack(argv[0]);
        if (rb_obj_is_kind_of(argv[1], rb_path2class("RbTorchAI::TensorOptions"))) {
            auto options = rb_funcall(argv[1], rb_intern("to_h"), 0);
            c10::TensorOptions o;
            VALUE d = rb_hash_aref(options, ID2SYM(rb_intern("dtype")));
            if (!NIL_P(d)) o = o.dtype(dtype(d));
            VALUE dev = rb_hash_aref(options, ID2SYM(rb_intern("device")));
            if (!NIL_P(dev)) o = o.device(as_device(dev));
            tj::push_one(s, o);
        } else tj::push_one(s, ivalue(argv[1]));
        return Qnil;
    });
    JSDEF(jit, "push_list_elements", 2, 2, {
        auto& s = stack(argv[0]);
        auto v = ivalue(argv[1]);
        TORCH_CHECK(v.isList(), "Expected a List");
        tj::push_list_elements(s, v.toList());
        return Qnil;
    });
    JSDEF(jit, "pack", 2, 2, {
        auto& s = stack(argv[0]);
        if (RB_TYPE_P(argv[1], T_ARRAY)) {
            // std::tuple<Args...>: every element is pushed (TuplePacker).
            for (long i = 0; i < RARRAY_LEN(argv[1]); ++i) tj::pack(s, ivalue(rb_ary_entry(argv[1], i)));
        } else tj::pack(s, ivalue(argv[1]));
        return Qnil;
    });
}

void define_operators(VALUE jit) {
    VALUE k = operator_class;
    JSDEF(k, "new", 2, 6, {
        // new(schema_string, operation_or_proc, alias_kind = nil)
        // new(name, overload, arguments, returns, operation, alias_kind)
        // new(OperatorHandle, operation)
        if (argc >= 5) {
            auto o = std::make_shared<tj::Operator>(str(argv[0]), str(argv[1]), arguments(argv[2]), arguments(argv[3]), operation(argv[4]), alias_kind(JARG(5, Qnil)));
            return OperatorH::create(self, o);
        }
        if (rb_obj_is_kind_of(argv[0], rb_const_get(rb_const_get(rb_const_get(rb_cObject, rb_intern("RbTorchAI")), rb_intern("C10")), rb_intern("OperatorHandle"))) == Qtrue) {
            auto name = operator_name(rb_funcall(argv[0], rb_intern("operator_name"), 0));
            auto handle = c10::Dispatcher::singleton().findOp(name);
            TORCH_CHECK(handle, "Operator not registered: ", c10::toString(name));
            return OperatorH::create(self, std::make_shared<tj::Operator>(*handle, operation(argv[1])));
        }
        if (rb_typeddata_is_kind_of(argv[0], &Owned<c10::Symbol>::type) || SYMBOL_P(argv[0])) {
            // Symbol overload: OperationCreator returns the same operation for every node.
            static std::unordered_map<std::string, tj::Operation> creators;
            auto key = symbol(argv[0]).toQualString();
            creators.insert_or_assign(key, operation(argv[1]));
            auto o = std::make_shared<tj::Operator>(symbol(argv[0]), +[](const Node* n) -> tj::Operation {
                return creators.at(n->kind().toQualString());
            }, alias_kind(JARG(2, Qnil)));
            return OperatorH::create(self, o);
        }
        return OperatorH::create(self, std::make_shared<tj::Operator>(str(argv[0]), operation(argv[1]), alias_kind(JARG(2, Qnil))));
    });
    JDEF(k, "schema", 0, 0, return wrap_schema(op(self)->schema()););
    JDEF(k, "get_operation", 0, 1, return wrap_operation(op(self)->getOperation(argc ? node_opt(argv[0]) : nullptr)););
    JDEF(k, "get_operation_for_dispatch_key", 1, 1, {
        auto key = c10::parseDispatchKey(str(argv[0]));
        return wrap_operation(op(self)->getOperationForDispatchKey(key));
    });
    JDEF(k, "get_tags", 0, 0, return list(op(self)->getTags(), [](at::Tag t) { return rstr(tag_name(t)); }););
    JDEF(k, "is_c10_op", 0, 0, return flag(op(self)->isC10Op()););
    JDEF(k, "alias_analysis_kind", 0, 0, return alias_symbol(op(self)->aliasAnalysisKind()););
    JDEF(k, "has_operation", 0, 0, return flag(op(self)->hasOperation()););
    JDEF(k, "==", 1, 1, return flag(rb_typeddata_is_kind_of(argv[0], &OperatorH::type) && op(self) == op(argv[0])););
    // Operation.
    VALUE o = operation_class;
    JSDEF(o, "new", 0, 1, {
        if (!argc && !rb_block_given_p()) return OperationH::create(self, tj::Operation(nullptr));
        return OperationH::create(self, operation(argc ? argv[0] : rb_block_proc()));
    });
    JDEF(o, "call", 1, 1, {
        auto& f = OperationH::get(self);
        TORCH_CHECK(f, "Empty operation");
        if (RB_TYPE_P(argv[0], T_ARRAY)) {
            Stack s = ivalues(argv[0]);
            with_callbacks([&] { f(s); });
            return ivalues_value(s);
        }
        with_callbacks([&] { f(stack(argv[0])); });
        return Qnil;
    });
    JDEF(o, "to_bool", 0, 0, return flag(static_cast<bool>(OperationH::get(self))););
    JDEF(o, "target", 0, 0, {
        // Operation::target<T>(): a Ruby-defined operation exposes its Proc.
        return Qnil;
    });
    // Registry functions.
    JSDEF(jit, "canonical_schema_string", 1, 1, return rstr(tj::canonicalSchemaString(schema_arg(argv[0]))););
    JSDEF(jit, "get_all_operators", 0, 0, return operators_value(tj::getAllOperators()););
    JSDEF(jit, "get_all_operators_for", 1, 1, return operators_value(tj::getAllOperatorsFor(symbol(argv[0]))););
    JSDEF(jit, "get_all_sorted_operators_for", 1, 1, return operators_value(tj::getAllSortedOperatorsFor(symbol(argv[0]))););
    JSDEF(jit, "find_operator_for", 1, 1, return wrap_operator(tj::findOperatorFor(operator_name(argv[0]))););
    JSDEF(jit, "find_similar_operators", 1, 1, return list(tj::findSimilarOperators(symbol(argv[0])), [](c10::Symbol s) { return wrap_symbol(s); }););
    JSDEF(jit, "register_operator", 1, 1, { tj::Operator copy = *op(argv[0]); tj::registerOperator(std::move(copy)); return Qnil; });
    JSDEF(jit, "deregister_operator", 1, 1, tj::deregisterOperator(schema_arg(argv[0])); return Qnil;);
    JSDEF(jit, "get_operator_for_literal", 1, 1, { auto s = str(argv[0]); return wrap_operator(tj::getOperatorForLiteral(s.c_str())); });
    JSDEF(jit, "alias_analysis_has_special_case_for", 1, 1, return flag(tj::aliasAnalysisHasSpecialCaseFor(symbol(argv[0]))););
    JSDEF(jit, "operator_generator", 2, 5, {
        // (schema_string, proc, alias_kind = nil) or (name, overload, arguments, returns, proc[, alias_kind])
        if (argc >= 5) return rb_funcall(operator_class, rb_intern("new"), argc, argv);
        return rb_funcall(operator_class, rb_intern("new"), argc, argv);
    });
    // RegisterOperators: registration ends with #close (C++ destructor) as in C++ (none: operators stay).
    JSDEF(registration_class, "new", 0, 1, {
        if (!argc) return RegistrationH::create(self, std::make_shared<tj::RegisterOperators>());
        std::vector<std::optional<tj::Operator>> ops;
        for (long i = 0; i < RARRAY_LEN(argv[0]); ++i) {
            VALUE item = rb_ary_entry(argv[0], i);
            if (NIL_P(item)) ops.emplace_back(std::nullopt);
            else ops.emplace_back(*op(item));
        }
        return RegistrationH::create(self, std::make_shared<tj::RegisterOperators>(std::move(ops)));
    });
    // OperatorSet, OperatorMap and FunctionSchemaMap.
    JSDEF(set_class, "new", 1, 1, return SetH::create(self, literal_ops(literal_list(argv[0]))););
    JDEF(set_class, "insert", 1, 1, {
        auto& ops = SetH::get(self);
        for (auto& o2 : literal_ops(literal_list(argv[0]))) ops.push_back(o2);
        return Qnil;
    });
    JDEF(set_class, "get_ops", 0, 0, return operators_value(SetH::get(self)););
    JSDEF(map_class, "new", 0, 1, {
        auto m = std::make_shared<tj::OperatorMap<RubyValue>>();
        VALUE obj = MapH::create(self, m);
        if (argc) rb_funcall(obj, rb_intern("insert"), 1, argv[0]);
        return obj;
    });
    JDEF(map_class, "insert", 1, 2, {
        auto& m = *MapH::get(self);
        if (argc == 2) {
            if (rb_typeddata_is_kind_of(argv[0], &SetH::type)) {
                for (auto& o2 : SetH::get(argv[0])) m.insert(o2, ruby_value(argv[1]));
            } else m.insert(op(argv[0]), ruby_value(argv[1]));
            return Qnil;
        }
        // Hash of signature literal or Operator => value.
        VALUE keys = rb_funcall(argv[0], rb_intern("keys"), 0);
        for (long i = 0; i < RARRAY_LEN(keys); ++i) {
            VALUE key = rb_ary_entry(keys, i);
            VALUE v = rb_hash_aref(argv[0], key);
            auto o2 = RB_TYPE_P(key, T_STRING) ? tj::getOperatorForLiteral(str(key).c_str()) : op(key);
            m.insert(o2, ruby_value(v));
        }
        return Qnil;
    });
    JDEF(map_class, "erase", 1, 1, MapH::get(self)->erase(op(argv[0])); return Qnil;);
    JDEF(map_class, "contains", 1, 1, {
        auto& m = *MapH::get(self);
        if (rb_typeddata_is_kind_of(argv[0], &OperatorH::type)) return flag(m.contains(*op(argv[0])));
        return flag(m.contains(node(argv[0])));
    });
    JDEF(map_class, "find", 1, 1, {
        auto& m = *MapH::get(self);
        std::optional<RubyValue> r = rb_typeddata_is_kind_of(argv[0], &OperatorH::type) ? m.find(*op(argv[0])) : (node(argv[0])->maybeOperator() ? m.find(*node(argv[0])->maybeOperator()) : std::nullopt);
        return r ? r->held->get() : Qnil;
    });
    JDEF(map_class, "get_all_keys_and_values", 0, 0, {
        return list(MapH::get(self)->getAllKeysAndValues(), [](const std::pair<std::shared_ptr<tj::Operator>, RubyValue>& p) {
            return rb_ary_new_from_args(2, wrap_operator(p.first), p.second.held->get());
        });
    });
    JSDEF(schema_map_class, "new", 0, 0, return SchemaMapH::create(self, std::make_shared<tj::FunctionSchemaMap<RubyValue>>()););
    JDEF(schema_map_class, "insert", 2, 2, SchemaMapH::get(self)->insert(schema_arg(argv[0]), ruby_value(argv[1])); return Qnil;);
    JDEF(schema_map_class, "erase", 1, 1, SchemaMapH::get(self)->erase(schema_arg(argv[0])); return Qnil;);
    JDEF(schema_map_class, "contains", 1, 1, return flag(SchemaMapH::get(self)->find(schema_arg(argv[0])).has_value()););
    JDEF(schema_map_class, "find", 1, 1, { auto r = SchemaMapH::get(self)->find(schema_arg(argv[0])); return r ? r->held->get() : Qnil; });
    JDEF(schema_map_class, "get_all_keys_and_values", 0, 0, {
        return list(SchemaMapH::get(self)->getAllKeysAndValues(), [](const std::pair<c10::FunctionSchema, RubyValue>& p) {
            return rb_ary_new_from_args(2, wrap_schema(p.first), p.second.held->get());
        });
    });
}

void define_code(VALUE jit) {
    VALUE k = code_class;
    JSDEF(k, "new", 0, 3, {
        if (!argc) return CodeH::create(self, CodeRef{tj::Code()});
        return CodeH::create(self, CodeRef{tj::Code(graph(argv[0]), argc > 1 ? str(argv[1]) : "", argc > 2 ? size_arg(argv[2]) : 0)});
    });
    JSDEF(mobile_code_class, "new", 2, 6, {
        tj::MobileCode c(graph(argv[0]), str(argv[1]), argc > 2 && boolean(argv[2]), argc > 3 && boolean(argv[3]),
                         argc > 4 ? boolean(argv[4]) : true, argc > 5 ? size_arg(argv[5]) : 0);
        return CodeH::create(self, CodeRef{c});
    });
    JDEF(k, "to_bool", 0, 0, return flag(static_cast<bool>(code(self))););
    JDEF(k, "num_inputs", 0, 0, return ruint(code(self).num_inputs()););
    JDEF(k, "num_outputs", 0, 0, return ruint(code(self).num_outputs()););
    JDEF(k, "num_bailouts", 0, 0, return ruint(code(self).num_bailouts()););
    JDEF(k, "register_size", 0, 0, return ruint(code(self).register_size()););
    JDEF(k, "graph", 0, 0, return wrap_graph(code(self).graph()););
    JDEF(k, "constant_table", 0, 0, return ivalues_value(code(self).constant_table()););
    JDEF(k, "type_table", 0, 0, return list(code(self).type_table(), [](const c10::TypePtr& t) { return wrap_type(t); }););
    JDEF(k, "instructions", 0, 0, {
        return list(code(self).instructions(), [](const tj::Instruction& i) {
            return rb_funcall(instruction_class, rb_intern("new"), 3, rstr(tj::toString(i.op)), INT2NUM(i.X), INT2NUM(i.N));
        });
    });
    JDEF(k, "instructions_source", 0, 0, return nodes_value(code(self).instructions_source()););
    JDEF(k, "op_to_num_specified_args", 0, 0, {
        VALUE h = rb_hash_new();
        for (auto& [name, n] : code(self).op_to_num_specified_args()) rb_hash_aset(h, rstr(name), ruint(n));
        return h;
    });
    JDEF(k, "request_bailout", 1, 1, code(self).request_bailout(size_arg(argv[0])); return Qnil;);
    JDEF(k, "grad_executors", 0, 0, return list(code(self).grad_executors(), [&](tj::GraphExecutor* e) { return wrap_executor(*e, self); }););
    JDEF(k, "diff_graph_op_executors", 0, 0, return list(code(self).diff_graph_op_executors(), [&](tj::GraphExecutor* e) { return wrap_executor(*e, self); }););
    JDEF(k, "to_s", 0, 0, { std::ostringstream out; out << code(self); return rstr(out.str()); });
    // InterpreterState and continuation.
    JSDEF(state_class, "new", 1, 2, {
        auto& c = code(argv[0]);
        auto outputs = c.graph()->outputs();
        c10::TypePtr ret;
        if (outputs.size() == 1) ret = outputs[0]->type();
        else {
            std::vector<c10::TypePtr> types;
            for (auto* o : outputs) types.push_back(o->type());
            ret = c10::TupleType::create(types);
        }
        VALUE obj = StateH::create(self, StateRef{tj::InterpreterState(c, launcher(JARG(1, Qnil))), ret, {}});
        rb_iv_set(obj, "@code", argv[0]);
        return obj;
    });
    JDEF(state_class, "run", 1, 1, with_callbacks([&] { StateH::get(self).state.run(stack(argv[0])); }); return Qnil;);
    JDEF(state_class, "run_async", 1, 1, {
        auto& ref = StateH::get(self);
        auto f = with_callbacks([&] { return ref.state.runAsync(stack(argv[0])); });
        if (ref.future && ref.future != f) {
            auto mine = ref.future;
            f->addCallback([mine](c10::ivalue::Future& done) {
                if (done.hasError()) mine->setError(done.exception_ptr());
                else mine->markCompleted(done.value(), done.storages());
            });
            return wrap_future(mine);
        }
        ref.future = f;
        return wrap_future(f);
    });
    JDEF(state_class, "get_future", 0, 0, {
        auto& ref = StateH::get(self);
        if (!ref.future) ref.future = c10::make_intrusive<c10::ivalue::Future>(ref.return_type);
        return wrap_future(ref.future);
    });
    JSDEF(continuation_class, "new", 2, 3, {
        auto c = std::make_shared<tj::InterpreterContinuation>(StateH::get(argv[0]).state, stack(argv[1]), argc > 2 ? i64(argv[2]) : 0);
        return ContinuationH::create(self, c);
    });
    JDEF(continuation_class, "call", 0, 0, with_callbacks([&] { (*ContinuationH::get(self))(); }); return Qnil;);
    // GraphExecutor and ExecutionPlan.
    VALUE e = executor_class;
    JSDEF(e, "new", 0, 3, {
        if (!argc) return ExecutorH::create(self, ExecutorRef{std::make_shared<tj::GraphExecutor>(), nullptr});
        std::shared_ptr<tj::GraphExecutor> ex;
        if (argc > 2) ex = std::make_shared<tj::GraphExecutor>(graph(argv[0]), str(argv[1]), str(argv[2]) == "profiling" ? tj::ExecutorExecutionMode::PROFILING : tj::ExecutorExecutionMode::SIMPLE);
        else ex = std::make_shared<tj::GraphExecutor>(graph(argv[0]), argc > 1 ? str(argv[1]) : "");
        return ExecutorH::create(self, ExecutorRef{ex, nullptr});
    });
    auto ex = [](VALUE self) -> tj::GraphExecutor& {
        auto& r = ExecutorH::get(self);
        return r.ptr ? *r.ptr : *r.own;
    };
    (void)ex;
#define EXEC(self) (ExecutorH::get(self).ptr ? *ExecutorH::get(self).ptr : *ExecutorH::get(self).own)
    JDEF(e, "run", 1, 1, with_callbacks([&] { EXEC(self).run(stack(argv[0])); }); return Qnil;);
    JDEF(e, "run_async", 1, 2, {
        auto launch = launcher(JARG(1, Qnil));
        return with_callbacks([&] { return wrap_future(EXEC(self).runAsync(stack(argv[0]), launch)); });
    });
    JDEF(e, "get_plan_for", 1, 2, {
        std::optional<size_t> depth;
        if (argc > 1 && !NIL_P(argv[1])) depth = size_arg(argv[1]);
        return with_callbacks([&] { return wrap_plan(EXEC(self).getPlanFor(stack(argv[0]), depth)); });
    });
    JDEF(e, "get_input_independent_plan", 0, 0, {
        return with_callbacks([&] { return wrap_plan(EXEC(self).getInputIndependentPlan()); });
    });
    JDEF(e, "get_debug_state", 0, 0, return wrap_graph_executor_state(EXEC(self).getDebugState()););
    JDEF(e, "debug_flush_compilation_cache", 0, 0, EXEC(self).debugFlushCompilationCache(); return Qnil;);
    JDEF(e, "is_optimized", 0, 0, return flag(EXEC(self).isOptimized()););
    JSDEF(plan_class, "new", 0, 2, {
        if (!argc) return PlanH::create(self);
        return PlanH::create(self, graph(argv[0]), argc > 1 ? str(argv[1]) : "");
    });
    JDEF(plan_class, "to_bool", 0, 0, return flag(static_cast<bool>(PlanH::get(self))););
    JDEF(plan_class, "graph", 0, 0, return wrap_graph(PlanH::get(self).graph););
    JDEF(plan_class, "code", 0, 0, return wrap_code(PlanH::get(self).code););
    // Executor settings and helpers.
    JSDEF(jit, "replace_block_with_fallback_graph_", 2, 2, return wrap_node(tj::replaceBlockWithFallbackGraph(block(argv[0]), values(argv[1]))););
    JSDEF(jit, "run_required_passes", 1, 1, tj::runRequiredPasses(graph(argv[0])); return Qnil;);
    JSDEF(jit, "debug_set_fusion_group_inlining", 1, 1, tj::debugSetFusionGroupInlining(boolean(argv[0])); return Qnil;);
    JSDEF(jit, "get_fusion_group_inlining", 0, 0, return flag(tj::getFusionGroupInlining()););
    JSDEF(jit, "debug_set_autodiff_subgraph_inlining", 1, 1, tj::debugSetAutodiffSubgraphInlining(boolean(argv[0])); return Qnil;);
    JSDEF(jit, "last_executed_optimized_graph", 0, 0, return wrap_graph(tj::lastExecutedOptimizedGraph()););
    JSDEF(jit, "get_profiling_mode", 0, 0, return flag(tj::getProfilingMode().load()););
    JSDEF(jit, "set_profiling_mode", 1, 1, { bool old = tj::getProfilingMode().exchange(boolean(argv[0])); return flag(old); });
    JSDEF(jit, "get_executor_mode", 0, 0, return flag(tj::getExecutorMode().load()););
    JSDEF(jit, "set_executor_mode", 1, 1, { bool old = tj::getExecutorMode().exchange(boolean(argv[0])); return flag(old); });
    JSDEF(jit, "get_num_profiled_runs", 0, 0, return ruint(tj::getNumProfiledRuns().load()););
    JSDEF(jit, "set_num_profiled_runs", 1, 1, { auto old = tj::getNumProfiledRuns().exchange(size_arg(argv[0])); return ruint(old); });
    JSDEF(jit, "get_bailout_depth", 0, 0, return ruint(tj::getBailoutDepth()););
    JSDEF(jit, "is_new_executor_enabled", 0, 0, return flag(tj::IsNewExecutorEnabled()););
    JSDEF(jit, "get_graph_executor_optimize", 0, 0, return flag(tj::getGraphExecutorOptimize()););
    JSDEF(jit, "set_graph_executor_optimize", 1, 1, tj::setGraphExecutorOptimize(boolean(argv[0])); return Qnil;);
    JSDEF(jit, "get_inline_everything_mode", 0, 0, return flag(tj::getInlineEverythingMode()););
    JSDEF(jit, "set_inline_everything_mode", 1, 1, { bool old = tj::getInlineEverythingMode(); tj::getInlineEverythingMode() = boolean(argv[0]); return flag(old); });
    JSDEF(jit, "get_fusion_strategy", 0, 0, {
        return list(tj::getFusionStrategy(), [](const std::pair<tj::FusionBehavior, size_t>& p) {
            return rb_ary_new_from_args(2, ID2SYM(rb_intern(p.first == tj::FusionBehavior::STATIC ? "static" : "dynamic")), ruint(p.second));
        });
    });
    JSDEF(jit, "set_fusion_strategy", 1, 1, {
        tj::FusionStrategy s;
        for (long i = 0; i < RARRAY_LEN(argv[0]); ++i) {
            VALUE pair = rb_ary_entry(argv[0], i);
            auto kind = str(rb_funcall(rb_ary_entry(pair, 0), rb_intern("to_s"), 0));
            s.emplace_back(kind == "static" ? tj::FusionBehavior::STATIC : tj::FusionBehavior::DYNAMIC, size_arg(rb_ary_entry(pair, 1)));
        }
        return list(tj::setFusionStrategy(s), [](const std::pair<tj::FusionBehavior, size_t>& p) {
            return rb_ary_new_from_args(2, ID2SYM(rb_intern(p.first == tj::FusionBehavior::STATIC ? "static" : "dynamic")), ruint(p.second));
        });
    });
    JSDEF(jit, "preoptimize_graph", 1, 2, {
        auto g = graph(argv[0]);
        tj::preoptimizeGraph(g, argc > 1 ? boolean(argv[1]) : true);
        return wrap_graph(g);
    });
    JSDEF(jit, "in_torchscript_runtime", 0, 0, return flag(tj::in_torchscript_runtime()););
    JSDEF(jit, "current_callstack", 0, 0, return stack_entries(tj::currentCallstack()););
    JSDEF(jit, "current_module_hierarchy", 0, 0, return strings_value(tj::currentModuleHierarchy()););
    JSDEF(jit, "tensor_type_in_current_execution_context", 1, 1, return wrap_type(tj::tensorTypeInCurrentExecutionContext(tensor_arg(argv[0]))););
    JSDEF(jit, "launch", 0, 1, {
        VALUE proc = argc ? argv[0] : rb_block_proc();
        auto held = std::make_shared<gvl::Held>(proc);
        // at::launch runs the task in the inter-op pool; the Ruby block runs under the GVL.
        at::launch([held] { gvl::callback([&] { call_proc(held->get(), 0, nullptr); }); });
        return Qnil;
    });
    // Guards: the C++ destructor runs in #close (or at block end).
    JSDEF(profiling_guard_class, "new", 0, 0, return ProfilingGuardH::create(self););
    JDEF(profiling_guard_class, "close", 0, 0, return ProfilingGuardH::close(self););
    JSDEF(optimizer_guard_class, "new", 1, 1, return OptimizerGuardH::create(self, boolean(argv[0])););
    JDEF(optimizer_guard_class, "close", 0, 0, return OptimizerGuardH::close(self););
}

void define_specs(VALUE jit) {
    JSDEF(spec_class, "new", 2, 2, return SpecH::create(self, size_arg(argv[0]), size_arg(argv[1])););
    JDEF(spec_class, "add_optional", 1, 1, SpecH::get(self).addOptional(ivalue(argv[0])); return Qnil;);
    JDEF(spec_class, "add_tensor", 2, 2, SpecH::get(self).addTensor(c10::IValue(tensor_arg(argv[0])), boolean(argv[1])); return Qnil;);
    JDEF(spec_class, "combine_hash", 1, 1, {
        auto& r = InfoH::get(argv[0]);
        SpecH::get(self).combineHash(r.spec->tensorAt(r.i));
        return Qnil;
    });
    JDEF(spec_class, "hash_code", 0, 0, return ruint(SpecH::get(self).hashCode()););
    JDEF(spec_class, "hash", 0, 0, return ruint(SpecH::get(self).hashCode() & 0x3fffffffffffffffULL););
    JDEF(spec_class, "is_present", 1, 1, {
        auto i = size_arg(argv[0]);
        TORCH_CHECK(i < SpecH::get(self).numOptionals(), "Optional index out of range");
        return flag(SpecH::get(self).isPresent(i));
    });
    JDEF(spec_class, "num_optionals", 0, 0, return ruint(SpecH::get(self).numOptionals()););
    JDEF(spec_class, "num_tensors", 0, 0, return ruint(SpecH::get(self).numTensors()););
    JDEF(spec_class, "==", 1, 1, return flag(rb_typeddata_is_kind_of(argv[0], &SpecH::type) && SpecH::get(self) == SpecH::get(argv[0])););
    JDEF(spec_class, "eql?", 1, 1, return flag(rb_typeddata_is_kind_of(argv[0], &SpecH::type) && SpecH::get(self) == SpecH::get(argv[0])););
    JDEF(spec_class, "!=", 1, 1, return flag(!rb_typeddata_is_kind_of(argv[0], &SpecH::type) || SpecH::get(self) != SpecH::get(argv[0])););
    JDEF(spec_class, "tensor_at", 1, 1, {
        auto i = size_arg(argv[0]);
        TORCH_CHECK(i < SpecH::get(self).numTensors(), "Tensor index out of range");
        return InfoH::create(info_class, InfoRef{std::make_shared<tj::ArgumentSpec>(SpecH::get(self)), i});
    });
#define INFO(self) InfoH::get(self).spec->tensorAt(InfoH::get(self).i)
    JDEF(info_class, "to_s", 0, 0, { std::ostringstream out; out << INFO(self); return rstr(out.str()); });
    JDEF(spec_class, "to_s", 0, 0, { std::ostringstream out; out << SpecH::get(self); return rstr(out.str()); });
    JDEF(info_class, "defined", 0, 0, return flag(INFO(self).defined()););
    JDEF(info_class, "device", 0, 0, return wrap_device(INFO(self).device()););
    JDEF(info_class, "requires_grad", 0, 0, return flag(INFO(self).requires_grad()););
    JDEF(info_class, "dim", 0, 0, return INT2NUM(INFO(self).dim()););
    JDEF(info_class, "type", 0, 0, return wrap_dtype(INFO(self).type()););
    JDEF(info_class, "to_type", 0, 0, return wrap_type(INFO(self).toType()););
    JDEF(info_class, "to_type_ptr", 0, 0, return wrap_type(static_cast<c10::TypePtr>(INFO(self))););
    // ArgumentSpecCreator.
    JSDEF(creator_class, "new", 1, 1, {
        VALUE obj = CreatorH::create(self, std::make_shared<tj::ArgumentSpecCreator>(*graph(argv[0])));
        rb_iv_set(obj, "@graph", argv[0]);
        return obj;
    });
    JDEF(creator_class, "create", 2, 2, return SpecH::create(spec_class, CreatorH::get(self)->create(boolean(argv[0]), stack(argv[1]))););
    JDEF(creator_class, "specialize_types", 2, 2, CreatorH::get(self)->specializeTypes(*graph(argv[0]), SpecH::get(argv[1])); return Qnil;);
    JDEF(creator_class, "dump", 0, 0, CreatorH::get(self)->dump(); return Qnil;);
    // CompleteArgumentSpec and CompleteArgumentInfo.
    JSDEF(complete_class, "new", 2, 2, {
        auto inputs = ivalues(argv[1]);
        return CompleteH::create(self, std::make_shared<tj::CompleteArgumentSpec>(boolean(argv[0]), inputs));
    });
    JDEF(complete_class, "size", 0, 0, return ruint(CompleteH::get(self)->size()););
    JDEF(complete_class, "hash_code", 0, 0, return ruint(CompleteH::get(self)->hashCode()););
    JDEF(complete_class, "==", 1, 1, return flag(rb_typeddata_is_kind_of(argv[0], &CompleteH::type) && *CompleteH::get(self) == *CompleteH::get(argv[0])););
    JDEF(complete_class, "!=", 1, 1, return flag(!rb_typeddata_is_kind_of(argv[0], &CompleteH::type) || *CompleteH::get(self) != *CompleteH::get(argv[0])););
    JDEF(complete_class, "at", 1, 1, {
        auto i = size_arg(argv[0]);
        TORCH_CHECK(i < CompleteH::get(self)->size(), "Index out of range");
        return CompleteInfoH::create(complete_info_class, CompleteInfoRef{CompleteH::get(self), static_cast<int>(i)});
    });
    JDEF(complete_class, "to_s", 0, 0, { std::ostringstream out; out << *CompleteH::get(self); return rstr(out.str()); });
    JSDEF(complete_info_class, "new", 2, 2, {
        auto i = size_arg(argv[1]);
        TORCH_CHECK(i < CompleteH::get(argv[0])->size(), "Index out of range");
        return CompleteInfoH::create(self, CompleteInfoRef{CompleteH::get(argv[0]), static_cast<int>(i)});
    });
#define CINFO(self) tj::CompleteArgumentInfo(*CompleteInfoH::get(self).spec, CompleteInfoH::get(self).i)
    JDEF(complete_info_class, "defined", 0, 0, return flag(CINFO(self).defined()););
    JDEF(complete_info_class, "is_tensor", 0, 0, return flag(CINFO(self).isTensor()););
    JDEF(complete_info_class, "device", 0, 0, return wrap_device(CINFO(self).device()););
    JDEF(complete_info_class, "requires_grad", 0, 0, return flag(CINFO(self).requires_grad()););
    JDEF(complete_info_class, "ndimension", 0, 0, return INT2NUM(CINFO(self).ndimension()););
    JDEF(complete_info_class, "type", 0, 0, return wrap_dtype(CINFO(self).type()););
    JDEF(complete_info_class, "sizes", 0, 0, return ints_value(CINFO(self).sizes()););
    JDEF(complete_info_class, "strides", 0, 0, return ints_value(CINFO(self).strides()););
    JDEF(complete_info_class, "to_type_ptr", 0, 0, return wrap_type(static_cast<c10::TypePtr>(CINFO(self))););
    JDEF(complete_info_class, "to_type", 0, 0, return wrap_type(static_cast<c10::TypePtr>(CINFO(self))););
    JDEF(complete_info_class, "to_s", 0, 0, { std::ostringstream out; out << CINFO(self); return rstr(out.str()); });
    JSDEF(jit, "convert_optional", 1, 1, {
        std::optional<c10::ScalarType> t;
        if (!NIL_P(argv[0])) t = dtype(argv[0]);
        auto r = tj::convertOptional(t);
        return r ? INT2NUM(*r) : Qnil;
    });
}

void define_misc(VALUE jit) {
    JSDEF(jit, "parse_schema", 1, 2, return wrap_schema(tj::parseSchema(str(argv[0]), argc > 1 ? boolean(argv[1]) : true)););
    JSDEF(jit, "parse_name", 1, 1, return wrap_operator_name(tj::parseName(str(argv[0]))););
    JSDEF(jit, "parse_schema_or_name", 1, 2, {
        auto r = tj::parseSchemaOrName(str(argv[0]), argc > 1 ? boolean(argv[1]) : true);
        if (std::holds_alternative<c10::OperatorName>(r)) return wrap_operator_name(std::get<c10::OperatorName>(r));
        return wrap_schema(std::get<c10::FunctionSchema>(r));
    });
    JSDEF(jit, "get_symbol_for_version", 2, 2, return wrap_symbol(tj::get_symbol_for_version(symbol(argv[0]), NUM2ULL(argv[1]))););
    JSDEF(jit, "get_min_version_for_kind", 1, 1, return ruint(tj::get_min_version_for_kind(symbol(argv[0]))););
    JSDEF(jit, "strtod_c", 1, 1, {
        auto s = str(argv[0]);
        char* end = nullptr;
        double v = tj::strtod_c(s.c_str(), &end);
        return rb_ary_new_from_args(2, DBL2NUM(v), LONG2NUM(end - s.c_str()));
    });
    JSDEF(jit, "strtof_c", 1, 1, {
        auto s = str(argv[0]);
        char* end = nullptr;
        float v = tj::strtof_c(s.c_str(), &end);
        return rb_ary_new_from_args(2, DBL2NUM(v), LONG2NUM(end - s.c_str()));
    });
    // variable_tensor_list: std::vector<at::Tensor> as an Array of tensors.
    JSDEF(rb_path2class("RbTorchAI::Jit::VariableTensorList"), "build", 0, 1, {
        tj::variable_tensor_list l(argc ? tensors(argv[0]) : std::vector<at::Tensor>{});
        return tensors_value(l);
    });
    // JITException: Ruby exception class carrying python_class_name and original_msg.
    JSDEF(jit_exception_class, "_build", 1, 3, {
        std::optional<std::string> cls, orig;
        if (argc > 1 && !NIL_P(argv[1])) cls = str(argv[1]);
        if (argc > 2 && !NIL_P(argv[2])) orig = str(argv[2]);
        tj::JITException e(str(argv[0]), cls, orig);
        VALUE r = array();
        push(r, rstr(e.what()));
        push(r, e.getPythonClassName() ? rstr(*e.getPythonClassName()) : Qnil);
        push(r, e.getOriginalMsg() ? rstr(*e.getOriginalMsg()) : Qnil);
        return r;
    });
    JSDEF(jit_exception_class, "get_caught_original_msg", 0, 0, return rstr(tj::JITException::getCaughtOriginalMsg()););
    JSDEF(jit_exception_class, "get_caught_python_class_name", 0, 0, return rstr(tj::JITException::getCaughtPythonClassName()););
    JSDEF(jit_exception_class, "set_caught_original_msg", 1, 1, tj::JITException::setCaughtOriginalMsg(str(argv[0])); return Qnil;);
    JSDEF(jit_exception_class, "set_caught_python_class_name", 1, 1, tj::JITException::setCaughtPythonClassName(str(argv[0])); return Qnil;);
    JSDEF(suspend_class, "_what", 1, 1, {
        auto v = ivalue(argv[0]);
        TORCH_CHECK(v.isFuture(), "Expected a Future");
        tj::Suspend s(v.toFuture());
        return rstr(s.what());
    });
}
}  // namespace

void register_runtime(VALUE jit) {
    stack_class = define_class(jit, "Stack");
    operator_class = define_class(jit, "Operator");
    operation_class = define_class(jit, "Operation");
    code_class = define_class(jit, "Code");
    mobile_code_class = define_class(jit, "MobileCode", code_class);
    executor_class = define_class(jit, "GraphExecutor");
    plan_class = define_class(jit, "ExecutionPlan");
    state_class = define_class(jit, "InterpreterState");
    continuation_class = define_class(jit, "InterpreterContinuation");
    spec_class = define_class(jit, "ArgumentSpec");
    info_class = define_class(jit, "ArgumentInfo");
    creator_class = define_class(jit, "ArgumentSpecCreator");
    complete_class = define_class(jit, "CompleteArgumentSpec");
    complete_info_class = define_class(jit, "CompleteArgumentInfo");
    set_class = define_class(jit, "OperatorSet");
    map_class = define_class(jit, "OperatorMap");
    schema_map_class = define_class(jit, "FunctionSchemaMap");
    registration_class = define_class(jit, "RegisterOperators");
    profiling_guard_class = define_class(jit, "EnableProfilingGuard");
    optimizer_guard_class = define_class(jit, "GraphOptimizerEnabledGuard");
    jit_exception_class = rb_define_class_under(jit, "JITException", rb_eRuntimeError);
    suspend_class = rb_define_class_under(jit, "Suspend", rb_eStandardError);
    instruction_class = rb_struct_define_under(jit, "Instruction", "op", "x", "n", nullptr);
    executor_state_class = rb_struct_define_under(jit, "GraphExecutorState", "graph", "fallback", "execution_plans", nullptr);
    rb_define_class_under(jit, "VariableTensorList", rb_cArray);
    for (VALUE* k : {&stack_class, &operator_class, &operation_class, &code_class, &mobile_code_class, &executor_class,
                     &plan_class, &state_class, &continuation_class, &spec_class, &info_class, &creator_class,
                     &complete_class, &complete_info_class, &set_class, &map_class, &schema_map_class,
                     &registration_class, &profiling_guard_class, &optimizer_guard_class, &jit_exception_class,
                     &suspend_class, &instruction_class, &executor_state_class})
        rb_global_variable(k);
    define_stack(jit);
    define_operators(jit);
    define_code(jit);
    define_specs(jit);
    define_misc(jit);
}

// Node::isMemberOf for OperatorSet and OperatorMap handles.
bool member_of(VALUE v, Node* n) {
    if (rb_typeddata_is_kind_of(v, &SetH::type)) {
        auto* o = n->maybeOperator();
        if (!o) return false;
        for (auto& candidate : SetH::get(v))
            if (candidate.get() == o) return true;
        return false;
    }
    return MapH::get(v)->contains(n);
}
}  // namespace jit
}  // namespace rbtorch
