// SPDX-License-Identifier: GPL-3.0-only
// Stage 1.8: TorchScript frontend: sources and ranges, StringCordView, lexer, trees and tree
// views, parser, sugared values, resolvers, NamedValue, schema matching, ErrorReport,
// ScriptTypeParser and NameMangler.
#include <torch/csrc/jit/frontend/error_report.h>
#include <torch/csrc/jit/frontend/lexer.h>
#include <torch/csrc/jit/frontend/name_mangler.h>
#include <torch/csrc/jit/frontend/parser.h>
#include <torch/csrc/jit/frontend/script_type_parser.h>
#include "jit_common.hpp"

namespace rbtorch {
namespace jit {
namespace {
using RangeH = Owned<tj::SourceRange>;
using SourceH = Owned<std::shared_ptr<tj::Source>>;
struct CordRef { std::shared_ptr<tj::StringCordView> cord; };
using CordH = Owned<CordRef>;
struct CordIter { std::shared_ptr<tj::StringCordView> cord; tj::StringCordView::Iterator it; };
using CordIterH = Owned<CordIter>;
struct CordImpl { std::shared_ptr<tj::StringCordView> cord; tj::StringCordView::IteratorImpl it; };
using CordImplH = Owned<CordImpl>;
using TreeH = Owned<tj::TreeRef>;
using TokenH = Owned<tj::Token>;
struct LexerRef { std::shared_ptr<tj::Source> source; std::unique_ptr<tj::Lexer> lexer; };
using LexerH = Owned<LexerRef>;
struct ParserRef { std::shared_ptr<tj::Source> source; std::unique_ptr<tj::Parser> parser; };
using ParserH = Owned<ParserRef>;
using SugaredH = Owned<std::shared_ptr<tj::SugaredValue>>;
using ResolverH = Owned<tj::ResolverPtr>;
struct NamedRef { tj::NamedValue value; GraphP graph; };
using NamedH = Owned<NamedRef>;
struct MatchedHolder { tj::MatchedSchema matched; GraphP graph; };
using MatchedH = Owned<MatchedHolder>;
using TypeParserH = Owned<tj::ScriptTypeParser>;
using ManglerH = Owned<tj::NameMangler>;
using CallStackH = Owned<tj::ErrorReport::CallStack>;
using CallsH = Owned<std::unique_ptr<tj::ErrorReport::Calls>>;
struct PrettyRef { std::unique_ptr<tj::pretty_tree> pretty; };
using PrettyH = Owned<PrettyRef>;
using TrieH = Owned<std::unique_ptr<tj::TokenTrie>>;
using ParserDataH = Owned<std::unique_ptr<tj::SharedParserData>>;
struct ListIter { tj::TreeRef list; size_t pos; };
using ListIterH = Owned<ListIter>;

VALUE range_class, source_class, cord_class, cord_iter_class, cord_impl_class, tree_class, compound_class,
    string_class, view_class, token_class, lexer_class, parser_class, sugared_class, resolver_class, named_class,
    matched_class, type_parser_class, mangler_class, call_stack_class, calls_class, pretty_class, trie_class, parser_data_class,
    error_class, tagged_class, list_iter_class;
std::unordered_map<int, VALUE>& view_classes() {
    static std::unordered_map<int, VALUE> map;
    return map;
}
std::unordered_map<std::string, VALUE>& sugared_classes() {
    static std::unordered_map<std::string, VALUE> map;
    return map;
}
VALUE view(const char* name) { return klass(name); }
}  // namespace

tj::SourceRange& range(VALUE v) { return RangeH::get(v); }
VALUE wrap_range(const tj::SourceRange& r) { return RangeH::create(range_class, r); }
std::shared_ptr<tj::Source> source(VALUE v) { return SourceH::get(v); }
VALUE wrap_source(std::shared_ptr<tj::Source> s) { return s ? SourceH::create(source_class, std::move(s)) : Qnil; }
tj::TreeRef tree(VALUE v) { return TreeH::get(v); }
VALUE wrap_tree(const tj::TreeRef& t) {
    if (!t) return Qnil;
    auto found = view_classes().find(t->kind());
    return TreeH::create(found == view_classes().end() ? view_class : found->second, t);
}
std::shared_ptr<tj::SugaredValue> sugared(VALUE v) { return NIL_P(v) ? nullptr : SugaredH::get(v); }
VALUE wrap_sugared(std::shared_ptr<tj::SugaredValue> s) {
    if (!s) return Qnil;
    VALUE k = sugared_class;
    auto& map = sugared_classes();
    std::string name;
    if (std::dynamic_pointer_cast<tj::SimpleValue>(s)) name = "SimpleValue";
    else if (std::dynamic_pointer_cast<tj::CastValue>(s)) name = "CastValue";
    else if (std::dynamic_pointer_cast<tj::BuiltinFunction>(s)) name = "BuiltinFunction";
    else if (std::dynamic_pointer_cast<tj::SugaredTupleValue>(s)) name = "SugaredTupleValue";
    else if (std::dynamic_pointer_cast<tj::BuiltinModule>(s)) name = "BuiltinModule";
    else if (std::dynamic_pointer_cast<tj::ClassValue>(s)) name = "ClassValue";
    else if (std::dynamic_pointer_cast<tj::NamedTupleConstructor>(s)) name = "NamedTupleConstructor";
    else if (std::dynamic_pointer_cast<tj::FunctionValue>(s)) name = "FunctionValue";
    else if (std::dynamic_pointer_cast<tj::ClosureValue>(s)) name = "ClosureValue";
    else if (std::dynamic_pointer_cast<tj::MethodValue>(s)) name = "MethodValue";
    else if (std::dynamic_pointer_cast<tj::PrintValue>(s)) name = "PrintValue";
    else if (std::dynamic_pointer_cast<tj::TensorCastValue>(s)) name = "TensorCastValue";
    else if (std::dynamic_pointer_cast<tj::MagicMethod>(s)) name = "MagicMethod";
    else if (std::dynamic_pointer_cast<tj::LegacyTensorConstructor>(s)) name = "LegacyTensorConstructor";
    else if (std::dynamic_pointer_cast<tj::SpecialFormValue>(s)) name = "SpecialFormValue";
    else if (std::dynamic_pointer_cast<tj::RangeValue>(s)) name = "RangeValue";
    else if (std::dynamic_pointer_cast<tj::IterableTree>(s)) name = "IterableTree";
    else if (std::dynamic_pointer_cast<tj::ExceptionMessageValue>(s)) name = "ExceptionMessageValue";
    else if (std::dynamic_pointer_cast<tj::ExceptionValue>(s)) name = "ExceptionValue";
    else if (std::dynamic_pointer_cast<tj::SugaredEnumClass>(s)) name = "SugaredEnumClass";
    else if (std::dynamic_pointer_cast<tj::SliceValue>(s)) name = "SliceValue";
    else if (std::dynamic_pointer_cast<tj::TorchCheckValue>(s)) name = "TorchCheckValue";
    if (!name.empty()) {
        auto found = map.find(name);
        if (found != map.end()) k = found->second;
    }
    return SugaredH::create(k, std::move(s));
}
tj::NamedValue& named(VALUE v) { return NamedH::get(v).value; }
VALUE wrap_named(const tj::NamedValue& n) { return NamedH::create(named_class, NamedRef{n, nullptr}); }
std::vector<tj::NamedValue> named_values(VALUE array) {
    if (!RB_TYPE_P(array, T_ARRAY)) throw Mismatch{};
    std::vector<tj::NamedValue> result;
    for (long i = 0; i < RARRAY_LEN(array); ++i) {
        VALUE item = rb_ary_entry(array, i);
        if (rb_typeddata_is_kind_of(item, &NamedH::type)) result.push_back(named(item));
        else if (rb_obj_is_kind_of(item, klass("Value"))) result.emplace_back(value(item));
        else result.emplace_back(ivalue(item));
    }
    return result;
}
tj::MatchedSchema& matched(VALUE v) { return MatchedH::get(v).matched; }

// Resolver implemented in Ruby: resolve_value(name, function, range), resolve_type(name, range).
namespace {
struct RubyResolver final : tj::Resolver {
    std::shared_ptr<gvl::Held> object;
    explicit RubyResolver(VALUE v) : object(std::make_shared<gvl::Held>(v)) {}
    std::shared_ptr<tj::SugaredValue> resolveValue(const std::string& name, tj::GraphFunction& m, const tj::SourceRange& loc) override {
        return gvl::callback([&]() -> std::shared_ptr<tj::SugaredValue> {
            VALUE obj = object->get();
            if (!rb_respond_to(obj, rb_intern("resolve_value"))) return nullptr;
            VALUE args[] = {rstr(name), wrap_function(&m, nullptr), wrap_range(loc)};
            auto body = [&] { return rb_funcallv(obj, rb_intern("resolve_value"), 3, args); };
            VALUE out = protect(body);
            return sugared(out);
        });
    }
    c10::TypePtr resolveType(const std::string& name, const tj::SourceRange& loc) override {
        return gvl::callback([&]() -> c10::TypePtr {
            VALUE obj = object->get();
            if (!rb_respond_to(obj, rb_intern("resolve_type"))) return nullptr;
            VALUE args[] = {rstr(name), wrap_range(loc)};
            auto body = [&] { return rb_funcallv(obj, rb_intern("resolve_type"), 2, args); };
            VALUE out = protect(body);
            return NIL_P(out) ? nullptr : type_arg(out);
        });
    }
};
}  // namespace
tj::ResolverPtr resolver(VALUE v) {
    if (NIL_P(v)) return tj::nativeResolver();
    if (rb_typeddata_is_kind_of(v, &ResolverH::type)) return ResolverH::get(v);
    return std::make_shared<RubyResolver>(v);
}
VALUE wrap_resolver(tj::ResolverPtr r) { return r ? ResolverH::create(resolver_class, std::move(r)) : Qnil; }

namespace {
// ---- conversions for tree views -----------------------------------------------------------
VALUE out(const tj::TreeView& v) { return wrap_tree(v.tree()); }
VALUE out(const tj::TreeRef& t) { return wrap_tree(t); }
VALUE out(const std::string& s) { return rstr(s); }
VALUE out(bool b) { return flag(b); }
VALUE out(int v) { return INT2NUM(v); }
VALUE out(int64_t v) { return rint(v); }
VALUE out(size_t v) { return ruint(v); }
VALUE out(double v) { return DBL2NUM(v); }
VALUE out(c10::complex<double> c) { return rb_Complex(DBL2NUM(c.real()), DBL2NUM(c.imag())); }
VALUE out(const tj::SourceRange& r) { return wrap_range(r); }
template <class T>
VALUE out(const tj::Maybe<T>& m) { return wrap_tree(m.tree()); }
template <class T>
VALUE out(const tj::List<T>& l) { return wrap_tree(l.tree()); }

template <class T>
struct In {
    static T get(VALUE v, const tj::SourceRange&) { return T(tree(v)); }
};
template <class T>
struct In<tj::List<T>> {
    static tj::List<T> get(VALUE v, const tj::SourceRange& r) {
        if (!RB_TYPE_P(v, T_ARRAY)) return tj::List<T>(tree(v));
        std::vector<T> items;
        for (long i = 0; i < RARRAY_LEN(v); ++i) items.push_back(In<T>::get(rb_ary_entry(v, i), r));
        return tj::List<T>::create(r, items);
    }
};
template <class T>
struct In<tj::Maybe<T>> {
    static tj::Maybe<T> get(VALUE v, const tj::SourceRange& r) {
        if (NIL_P(v)) return tj::Maybe<T>::create(r);
        auto t = tree(v);
        if (t->kind() == tj::TK_OPTION) return tj::Maybe<T>(t);
        return tj::Maybe<T>::create(r, T(t));
    }
};
template <>
struct In<std::string> {
    static std::string get(VALUE v, const tj::SourceRange&) { return str(v); }
};
template <>
struct In<int> {
    static int get(VALUE v, const tj::SourceRange&) {
        if (RB_TYPE_P(v, T_STRING) || SYMBOL_P(v)) return tj::stringToKind(SYMBOL_P(v) ? rb_id2name(SYM2ID(v)) : str(v));
        return NUM2INT(v);
    }
};
template <>
struct In<bool> {
    static bool get(VALUE v, const tj::SourceRange&) { return boolean(v); }
};
template <class T>
T arg(VALUE v, const tj::SourceRange& r) { return In<T>::get(v, r); }

// create(range, ...) for every view with a static create.
#define VCREATE(Class, N, ...)                                                    \
    JSDEF(view(#Class), "create", N + 1, N + 1, {                                \
        auto& r = range(argv[0]);                                                 \
        (void)r;                                                                  \
        return out(tj::Class::create(r __VA_OPT__(,) __VA_ARGS__));               \
    })
#define A(i, T) arg<T>(argv[(i) + 1], r)
#define VGET(Class, name, expr) JDEF(view(#Class), name, 0, 0, { tj::Class v(tree(self)); return out(v.expr); })
#define VNEW(Class) JSDEF(view(#Class), "new", 1, 1, { tj::Class v(tree(argv[0])); return TreeH::create(self, v.tree()); })

void define_views(VALUE jit) {
    using namespace tj;
    VALUE tv = view_class;
    JSDEF(tv, "new", 1, 1, return TreeH::create(self, tj::TreeView(tree(argv[0])).tree()););
    JDEF(tv, "tree", 0, 0, {
        auto t = tree(self);
        return TreeH::create(t->isAtom() ? string_class : compound_class, t);
    });
    JDEF(tv, "get", 0, 0, return TreeH::create(tree_class, tree(self)););
    JDEF(tv, "range", 0, 0, return wrap_range(tree(self)->range()););
    JDEF(tv, "kind", 0, 0, return INT2NUM(tree(self)->kind()););
    JDEF(tv, "dump", 0, 0, tj::TreeView(tree(self)).dump(); return Qnil;);
    JDEF(tv, "to_tree_ref", 0, 0, return TreeH::create(tree_class, static_cast<tj::TreeRef>(tj::TreeView(tree(self)))););
    JDEF(tv, "to_s", 0, 0, { std::ostringstream o; o << tree(self); return rstr(o.str()); });
    for (const char* name : {"Expr", "Stmt", "Ident", "Attribute", "Param", "Decl", "Def", "Property", "ClassDef",
                             "If", "While", "For", "ListComp", "DictComp", "Global", "AugAssignKind", "AugAssign", "Assign",
                             "Return", "Raise", "Assert", "Pass", "Dots", "Break", "Continue", "ExprStmt", "BinOp", "UnaryOp",
                             "Const", "StringLiteral", "Apply", "Select", "SliceExpr", "Subscript", "Var", "WithItem", "With",
                             "TernaryIf", "ListLiteral", "TupleLiteral", "DictLiteral", "Starred", "Delete", "List", "Maybe"}) {
        (void)name;
    }
    VNEW(Expr); VNEW(Stmt); VNEW(Ident); VNEW(Attribute); VNEW(Param); VNEW(Decl); VNEW(Def); VNEW(Property);
    VNEW(ClassDef); VNEW(If); VNEW(While); VNEW(For); VNEW(ListComp); VNEW(DictComp); VNEW(Global);
    VNEW(AugAssignKind); VNEW(AugAssign); VNEW(Assign); VNEW(Return); VNEW(Raise); VNEW(Assert); VNEW(Pass);
    VNEW(Dots); VNEW(Break); VNEW(Continue); VNEW(ExprStmt); VNEW(BinOp); VNEW(UnaryOp); VNEW(Const);
    VNEW(StringLiteral); VNEW(Apply); VNEW(Select); VNEW(SliceExpr); VNEW(Subscript); VNEW(Var); VNEW(WithItem);
    VNEW(With); VNEW(TernaryIf); VNEW(ListLiteral); VNEW(TupleLiteral); VNEW(DictLiteral); VNEW(Starred); VNEW(Delete);
    // Ident
    VCREATE(Ident, 1, A(0, std::string));
    VGET(Ident, "name", name());
    // Attribute
    VCREATE(Attribute, 2, A(0, Ident), A(1, TreeRef));
    VGET(Attribute, "name", name());
    VGET(Attribute, "value", value());
    // Param
    VCREATE(Param, 4, A(0, Ident), A(1, Maybe<Expr>), A(2, Maybe<Expr>), A(3, bool));
    VGET(Param, "ident", ident());
    VGET(Param, "type", type());
    VGET(Param, "default_value", defaultValue());
    VGET(Param, "kwarg_only", kwarg_only());
    JDEF(view("Param"), "with_type", 1, 1, { Param p(tree(self)); return out(p.withType(arg<Maybe<Expr>>(argv[0], p.range()))); });
    // Decl
    VCREATE(Decl, 2, A(0, List<Param>), A(1, Maybe<Expr>));
    VGET(Decl, "params", params());
    VGET(Decl, "return_type", return_type());
    // Def
    VCREATE(Def, 3, A(0, Ident), A(1, Decl), A(2, List<Stmt>));
    VGET(Def, "name", name());
    VGET(Def, "decl", decl());
    VGET(Def, "statements", statements());
    JDEF(view("Def"), "with_name", 1, 1, return out(Def(tree(self)).withName(str(argv[0]))););
    JDEF(view("Def"), "with_decl", 1, 1, return out(Def(tree(self)).withDecl(Decl(tree(argv[0])))););
    // Property
    VCREATE(Property, 3, A(0, Ident), A(1, Def), A(2, Maybe<Def>));
    VGET(Property, "name", name());
    VGET(Property, "getter", getter());
    VGET(Property, "setter", setter());
    // ClassDef
    JSDEF(view("ClassDef"), "create", 4, 6, {
        auto& r = range(argv[0]);
        if (argc == 4) return out(ClassDef::create(r, arg<Ident>(argv[1], r), arg<Maybe<Expr>>(argv[2], r), arg<List<Stmt>>(argv[3], r)));
        rb_check_arity(argc, 6, 6);
        return out(ClassDef::create(r, arg<Ident>(argv[1], r), arg<Maybe<Expr>>(argv[2], r), arg<List<Stmt>>(argv[3], r),
                                    arg<List<Property>>(argv[4], r), arg<List<Assign>>(argv[5], r)));
    });
    VGET(ClassDef, "name", name());
    VGET(ClassDef, "superclass", superclass());
    VGET(ClassDef, "body", body());
    VGET(ClassDef, "properties", properties());
    VGET(ClassDef, "assigns", assigns());
    JDEF(view("ClassDef"), "with_name", 1, 1, return out(ClassDef(tree(self)).withName(str(argv[0]))););
    JSDEF(jit, "get_unresolved_class_attributes", 1, 1, return strings_value(tj::getUnresolvedClassAttributes(ClassDef(tree(argv[0])))););
    // If, While, For
    VCREATE(If, 3, A(0, Expr), A(1, List<Stmt>), A(2, List<Stmt>));
    VGET(If, "cond", cond());
    VGET(If, "true_branch", trueBranch());
    VGET(If, "false_branch", falseBranch());
    JDEF(view("If"), "with_new_branches", 2, 2, {
        If i(tree(self));
        return out(i.withNewBranches(arg<List<Stmt>>(argv[0], i.range()), arg<List<Stmt>>(argv[1], i.range())));
    });
    VCREATE(While, 2, A(0, Expr), A(1, List<Stmt>));
    VGET(While, "cond", cond());
    VGET(While, "body", body());
    VCREATE(For, 3, A(0, List<Expr>), A(1, List<Expr>), A(2, List<Stmt>));
    VGET(For, "targets", targets());
    VGET(For, "itrs", itrs());
    VGET(For, "body", body());
    // Comprehensions
    VCREATE(ListComp, 3, A(0, Expr), A(1, Expr), A(2, Expr));
    VGET(ListComp, "elt", elt());
    VGET(ListComp, "target", target());
    VGET(ListComp, "iter", iter());
    VCREATE(DictComp, 4, A(0, Expr), A(1, Expr), A(2, Expr), A(3, Expr));
    VGET(DictComp, "key", key());
    VGET(DictComp, "value", value());
    VGET(DictComp, "target", target());
    VGET(DictComp, "iter", iter());
    // Statements
    VCREATE(Global, 1, A(0, List<Ident>));
    VGET(Global, "names", names());
    JSDEF(view("AugAssignKind"), "new", 1, 1, { AugAssignKind k(tree(argv[0])); return TreeH::create(self, k.tree()); });
    VCREATE(AugAssign, 3, A(0, Expr), A(1, AugAssignKind), A(2, Expr));
    VGET(AugAssign, "aug_op", aug_op());
    VGET(AugAssign, "lhs", lhs());
    VGET(AugAssign, "rhs", rhs());
    VCREATE(Assign, 3, A(0, List<Expr>), A(1, Maybe<Expr>), A(2, Maybe<Expr>));
    VGET(Assign, "lhs", lhs());
    VGET(Assign, "lhs_list", lhs_list());
    VGET(Assign, "rhs", rhs());
    VGET(Assign, "type", type());
    VCREATE(Return, 1, A(0, Expr));
    VGET(Return, "expr", expr());
    VCREATE(Raise, 1, A(0, Expr));
    VGET(Raise, "expr", expr());
    VCREATE(Assert, 2, A(0, Expr), A(1, Maybe<Expr>));
    VGET(Assert, "test", test());
    VGET(Assert, "msg", msg());
    VCREATE(Pass, 0);
    VCREATE(Dots, 0);
    VCREATE(Break, 0);
    VCREATE(Continue, 0);
    VCREATE(ExprStmt, 1, A(0, Expr));
    VGET(ExprStmt, "expr", expr());
    VCREATE(Delete, 1, A(0, List<Expr>));
    VGET(Delete, "targets", targets());
    // Expressions
    VCREATE(BinOp, 3, A(0, int), A(1, Expr), A(2, Expr));
    VGET(BinOp, "lhs", lhs());
    VGET(BinOp, "rhs", rhs());
    VCREATE(UnaryOp, 2, A(0, int), A(1, Expr));
    VCREATE(Const, 1, A(0, std::string));
    VGET(Const, "is_floating_point", isFloatingPoint());
    VGET(Const, "is_integral", isIntegral());
    VGET(Const, "is_complex", isComplex());
    VGET(Const, "as_integral", asIntegral());
    VGET(Const, "as_floating_point", asFloatingPoint());
    VGET(Const, "as_complex", asComplex());
    VGET(Const, "text", text());
    VCREATE(StringLiteral, 1, A(0, std::string));
    VGET(StringLiteral, "text", text());
    VCREATE(Apply, 3, A(0, Expr), A(1, List<Expr>), A(2, List<Attribute>));
    VGET(Apply, "callee", callee());
    VGET(Apply, "inputs", inputs());
    VGET(Apply, "attributes", attributes());
    VCREATE(Select, 2, A(0, Expr), A(1, Ident));
    VGET(Select, "value", value());
    VGET(Select, "selector", selector());
    VCREATE(SliceExpr, 3, A(0, Maybe<Expr>), A(1, Maybe<Expr>), A(2, Maybe<Expr>));
    VGET(SliceExpr, "start", start());
    VGET(SliceExpr, "end", end());
    VGET(SliceExpr, "step", step());
    JDEF(view("SliceExpr"), "start_or", 1, 1, return out(SliceExpr(tree(self)).startOr(i64(argv[0]))););
    JDEF(view("SliceExpr"), "end_or", 1, 1, return out(SliceExpr(tree(self)).endOr(i64(argv[0]))););
    JDEF(view("SliceExpr"), "step_or", 1, 1, return out(SliceExpr(tree(self)).stepOr(i64(argv[0]))););
    VCREATE(Subscript, 2, A(0, Expr), A(1, List<Expr>));
    VGET(Subscript, "value", value());
    VGET(Subscript, "subscript_exprs", subscript_exprs());
    VCREATE(Var, 1, A(0, Ident));
    VGET(Var, "name", name());
    VCREATE(WithItem, 2, A(0, Expr), A(1, Maybe<Var>));
    VGET(WithItem, "target", target());
    VGET(WithItem, "var", var());
    VCREATE(With, 2, A(0, List<WithItem>), A(1, List<Stmt>));
    VGET(With, "targets", targets());
    VGET(With, "body", body());
    VCREATE(TernaryIf, 3, A(0, Expr), A(1, Expr), A(2, Expr));
    VGET(TernaryIf, "cond", cond());
    VGET(TernaryIf, "true_expr", true_expr());
    VGET(TernaryIf, "false_expr", false_expr());
    VCREATE(ListLiteral, 1, A(0, List<Expr>));
    VGET(ListLiteral, "inputs", inputs());
    VCREATE(TupleLiteral, 1, A(0, List<Expr>));
    VGET(TupleLiteral, "inputs", inputs());
    VCREATE(DictLiteral, 2, A(0, List<Expr>), A(1, List<Expr>));
    VGET(DictLiteral, "key_inputs", key_inputs());
    VGET(DictLiteral, "value_inputs", value_inputs());
    VCREATE(Starred, 1, A(0, Expr));
    VGET(Starred, "expr", expr());
    // List<T> and Maybe<T> over TreeRef (elements are returned as their views).
    VALUE l = view("List");
    JSDEF(l, "new", 1, 1, { tj::List<tj::TreeView> x(tree(argv[0])); return TreeH::create(self, x.tree()); });
    JSDEF(l, "create", 2, 2, {
        auto& r = range(argv[0]);
        std::vector<tj::TreeView> items;
        for (long i = 0; i < RARRAY_LEN(argv[1]); ++i) items.emplace_back(tree(rb_ary_entry(argv[1], i)));
        return out(tj::List<tj::TreeView>::create(r, items));
    });
    JSDEF(l, "unsafe_create", 2, 2, {
        tj::TreeList trees;
        for (long i = 0; i < RARRAY_LEN(argv[1]); ++i) trees.push_back(tree(rb_ary_entry(argv[1], i)));
        return out(tj::List<tj::TreeView>::unsafeCreate(range(argv[0]), std::move(trees)));
    });
    JDEF(l, "size", 0, 0, return ruint(tj::List<tj::TreeView>(tree(self)).size()););
    JDEF(l, "empty", 0, 0, return flag(tj::List<tj::TreeView>(tree(self)).empty()););
    JDEF(l, "[]", 1, 1, {
        tj::List<tj::TreeView> x(tree(self));
        auto i = size_arg(argv[0]);
        TORCH_CHECK(i < x.size(), "List index out of range");
        return out(x[i]);
    });
    JDEF(l, "to_a", 0, 0, {
        tj::List<tj::TreeView> x(tree(self));
        VALUE r = array();
        for (auto item : x) push(r, out(item));
        return r;
    });
    JDEF(l, "begin", 0, 0, return ListIterH::create(list_iter_class, ListIter{tree(self), 0}););
    JDEF(l, "end", 0, 0, { auto t = tree(self); return ListIterH::create(list_iter_class, ListIter{t, t->trees().size()}); });
    JDEF(l, "map", 0, 1, {
        VALUE proc = argc ? argv[0] : rb_block_proc();
        tj::List<tj::TreeView> x(tree(self));
        return with_callbacks([&] { return out(x.map([&](const tj::TreeView& item) { VALUE a = out(item); return tree(call_proc(proc, 1, &a)); })); });
    });
    VALUE li = list_iter_class;
    JDEF(li, "deref", 0, 0, {
        auto& it = ListIterH::get(self);
        TORCH_CHECK(it.pos < it.list->trees().size(), "Iterator at end");
        return wrap_tree(it.list->trees()[it.pos]);
    });
    JDEF(li, "increment", 0, 0, { ListIterH::get(self).pos++; return self; });
    JDEF(li, "decrement", 0, 0, { auto& it = ListIterH::get(self); TORCH_CHECK(it.pos > 0, "Iterator at begin"); it.pos--; return self; });
    JDEF(li, "advance", 1, 1, { ListIterH::get(self).pos += i64(argv[0]); return self; });
    JDEF(li, "==", 1, 1, return flag(rb_typeddata_is_kind_of(argv[0], &ListIterH::type) && ListIterH::get(self).pos == ListIterH::get(argv[0]).pos && ListIterH::get(self).list == ListIterH::get(argv[0]).list););
    JDEF(li, "!=", 1, 1, return flag(!rb_typeddata_is_kind_of(argv[0], &ListIterH::type) || ListIterH::get(self).pos != ListIterH::get(argv[0]).pos || ListIterH::get(self).list != ListIterH::get(argv[0]).list););
    JSDEF(li, "new", 2, 2, return ListIterH::create(self, ListIter{tree(argv[0]), size_arg(argv[1])}););
    VALUE m = view("Maybe");
    JSDEF(m, "new", 1, 1, {
        auto t = tree(argv[0]);
        if (t->kind() == tj::TK_OPTION) return TreeH::create(self, t);
        return out(tj::Maybe<tj::TreeView>::create(t->range(), tj::TreeView(t)));
    });
    JSDEF(m, "create", 1, 2, {
        auto& r = range(argv[0]);
        if (argc == 1) return out(tj::Maybe<tj::TreeView>::create(r));
        return out(tj::Maybe<tj::TreeView>::create(r, tj::TreeView(tree(argv[1]))));
    });
    JDEF(m, "present", 0, 0, return flag(tj::Maybe<tj::TreeView>(tree(self)).present()););
    JDEF(m, "get", 0, 0, return out(tj::Maybe<tj::TreeView>(tree(self)).get()););
    JDEF(m, "map", 0, 1, {
        VALUE proc = argc ? argv[0] : rb_block_proc();
        tj::Maybe<tj::TreeView> x(tree(self));
        return with_callbacks([&] { return out(x.map([&](const tj::TreeView& item) { VALUE a = out(item); return tree(call_proc(proc, 1, &a)); })); });
    });
}
#undef VCREATE
#undef VGET
#undef VNEW
#undef A

void register_view_kinds() {
    using namespace tj;
    auto& map = view_classes();
    auto set = [&](int kind, const char* name) { map[kind] = klass(name); };
    set(TK_IDENT, "Ident"); set(TK_LIST, "List"); set(TK_OPTION, "Maybe"); set(TK_APPLY, "Apply");
    set(TK_ATTRIBUTE, "Attribute"); set(TK_PARAM, "Param"); set(TK_DECL, "Decl"); set(TK_DEF, "Def");
    set(TK_PROP, "Property"); set(TK_CLASS_DEF, "ClassDef"); set(TK_IF, "If"); set(TK_WHILE, "While");
    set(TK_FOR, "For"); set(TK_LIST_COMP, "ListComp"); set(TK_DICT_COMP, "DictComp"); set(TK_GLOBAL, "Global");
    set(TK_AUG_ASSIGN, "AugAssign"); set(TK_ASSIGN, "Assign"); set(TK_RETURN, "Return"); set(TK_RAISE, "Raise");
    set(TK_ASSERT, "Assert"); set(TK_PASS, "Pass"); set(TK_DOTS, "Dots"); set(TK_BREAK, "Break");
    set(TK_CONTINUE, "Continue"); set(TK_EXPR_STMT, "ExprStmt"); set(TK_CONST, "Const");
    set(TK_STRINGLITERAL, "StringLiteral"); set(int('.'), "Select"); set(TK_SLICE_EXPR, "SliceExpr");
    set(TK_SUBSCRIPT, "Subscript"); set(TK_VAR, "Var"); set(TK_WITH_ITEM, "WithItem"); set(TK_WITH, "With");
    set(TK_IF_EXPR, "TernaryIf"); set(TK_LIST_LITERAL, "ListLiteral"); set(TK_TUPLE_LITERAL, "TupleLiteral");
    set(TK_DICT_LITERAL, "DictLiteral"); set(TK_STARRED, "Starred"); set(TK_DELETE, "Delete");
    set(TK_STRING, "String");
    for (int k : std::initializer_list<int>{TK_AND, TK_OR, int('<'), int('>'), TK_IS, TK_ISNOT, TK_EQ, TK_LE, TK_GE, TK_NE, int('+'), int('-'),
                  int('/'), int('*'), int('%'), int('&'), int('|'), int('^'), int('@'), TK_POW, TK_LSHIFT, TK_RSHIFT,
                  TK_FLOOR_DIV, TK_IN, TK_NOTIN})
        set(k, "BinOp");
    for (int k : std::initializer_list<int>{TK_UNARY_MINUS, int('~'), TK_NOT}) set(k, "UnaryOp");
    for (int k : std::initializer_list<int>{TK_TRUE, TK_FALSE, TK_NONE, TK_NONE_TYPE, TK_CAST}) set(k, "Expr");
}

// ---- trees, sources, ranges, lexer --------------------------------------------------------
void define_trees(VALUE jit) {
    VALUE t = tree_class;
    JDEF(t, "kind", 0, 0, return INT2NUM(tree(self)->kind()););
    JDEF(t, "is_atom", 0, 0, return flag(tree(self)->isAtom()););
    JDEF(t, "range", 0, 0, return wrap_range(tree(self)->range()););
    JDEF(t, "string_value", 0, 0, return rstr(tree(self)->stringValue()););
    JDEF(t, "trees", 0, 0, return list(tree(self)->trees(), [](const tj::TreeRef& x) { return wrap_tree(x); }););
    JDEF(t, "tree", 1, 1, {
        auto x = tree(self);
        auto i = size_arg(argv[0]);
        TORCH_CHECK(i < x->trees().size(), "Subtree index out of range");
        return wrap_tree(x->tree(i));
    });
    JDEF(t, "map", 0, 1, {
        VALUE proc = argc ? argv[0] : rb_block_proc();
        auto x = tree(self);
        return with_callbacks([&] { return wrap_tree(x->map([&](tj::TreeRef c) { VALUE a = wrap_tree(c); return tree(call_proc(proc, 1, &a)); })); });
    });
    JDEF(t, "match", 1, 1, {
        auto x = tree(self);
        x->matchNumSubtrees(In<int>::get(argv[0], x->range()), x->trees().size());
        return list(x->trees(), [](const tj::TreeRef& c) { return wrap_tree(c); });
    });
    JDEF(t, "match_d", 3, 3, {
        auto x = tree(self);
        auto file = str(argv[1]);
        x->matchNumSubtreesD(In<int>::get(argv[0], x->range()), file.c_str(), NUM2INT(argv[2]), x->trees().size(), false);
        return list(x->trees(), [](const tj::TreeRef& c) { return wrap_tree(c); });
    });
    JDEF(t, "match_num_subtrees", 2, 2, { auto x = tree(self); x->matchNumSubtrees(In<int>::get(argv[0], x->range()), size_arg(argv[1])); return Qnil; });
    JDEF(t, "match_num_subtrees_d", 4, 5, {
        auto x = tree(self);
        auto file = str(argv[1]);
        x->matchNumSubtreesD(In<int>::get(argv[0], x->range()), file.c_str(), NUM2INT(argv[2]), size_arg(argv[3]), argc > 4 && boolean(argv[4]));
        return Qnil;
    });
    JDEF(t, "view", 0, 0, return wrap_tree(tree(self)););
    JDEF(t, "to_s", 0, 0, { std::ostringstream o; o << tree(self); return rstr(o.str()); });
    JDEF(t, "==", 1, 1, return flag(rb_typeddata_is_kind_of(argv[0], &TreeH::type) && tree(self) == tree(argv[0])););
    JSDEF(t, "new", 1, 1, {
        // Tree(int kind): an atom without range or value (as in C++ the base class).
        struct Bare : tj::Tree { using tj::Tree::Tree; };
        return TreeH::create(self, tj::TreeRef(c10::make_intrusive<Bare>(In<int>::get(argv[0], {}))));
    });
    JSDEF(string_class, "new", 1, 1, return TreeH::create(self, tj::TreeRef(c10::make_intrusive<tj::String>(str(argv[0])))););
    JSDEF(string_class, "create", 1, 1, return TreeH::create(self, tj::String::create(str(argv[0]))););
    JSDEF(compound_class, "new", 2, 3, {
        auto kind = In<int>::get(argv[0], {});
        if (argc == 2) return TreeH::create(self, tj::TreeRef(c10::make_intrusive<tj::Compound>(kind, range(argv[1]))));
        tj::TreeList trees;
        for (long i = 0; i < RARRAY_LEN(argv[2]); ++i) trees.push_back(tree(rb_ary_entry(argv[2], i)));
        return TreeH::create(self, tj::TreeRef(c10::make_intrusive<tj::Compound>(kind, range(argv[1]), std::move(trees))));
    });
    JSDEF(compound_class, "create", 3, 3, {
        tj::TreeList trees;
        for (long i = 0; i < RARRAY_LEN(argv[2]); ++i) trees.push_back(tree(rb_ary_entry(argv[2], i)));
        return wrap_tree(tj::Compound::create(In<int>::get(argv[0], {}), range(argv[1]), std::move(trees)));
    });
    JSDEF(jit, "merge_ranges", 2, 2, {
        tj::TreeList trees;
        for (long i = 0; i < RARRAY_LEN(argv[1]); ++i) trees.push_back(tree(rb_ary_entry(argv[1], i)));
        // mergeRanges is static in tree.h: same computation through a Compound.
        return wrap_range(tj::Compound(tj::TK_LIST, range(argv[0]), std::move(trees)).range());
    });
    JSDEF(jit, "kind_to_string", 1, 1, return rstr(tj::kindToString(NUM2INT(argv[0]))););
    JSDEF(jit, "string_to_kind", 1, 1, return INT2NUM(tj::stringToKind(str(argv[0]))););
    // pretty_tree
    JSDEF(pretty_class, "new", 1, 2, {
        VALUE obj = PrettyH::create(self);
        Owned<PrettyRef>::get(obj).pretty = std::make_unique<tj::pretty_tree>(tree(argv[0]), argc > 1 ? size_arg(argv[1]) : 40);
        rb_iv_set(obj, "@tree", argv[0]);
        return obj;
    });
    JDEF(pretty_class, "get_flat", 1, 1, return rstr(PrettyH::get(self).pretty->get_flat(tree(argv[0]))););
    JDEF(pretty_class, "print", 0, 2, {
        auto& p = *PrettyH::get(self).pretty;
        std::ostringstream o;
        p.print(o, argc ? tree(argv[0]) : p.tree, argc > 1 ? NUM2INT(argv[1]) : 0);
        return rstr(o.str());
    });
    JDEF(pretty_class, "to_s", 0, 0, { std::ostringstream o; o << *PrettyH::get(self).pretty; return rstr(o.str()); });
}

void define_sources(VALUE jit) {
    // StringCordView over copies of Ruby strings (owned_strings keep the pieces alive).
    VALUE c = cord_class;
    JSDEF(c, "new", 0, 1, {
        if (!argc) return CordH::create(self, CordRef{std::make_shared<tj::StringCordView>()});
        if (rb_typeddata_is_kind_of(argv[0], &CordH::type)) return CordH::create(self, CordRef{std::make_shared<tj::StringCordView>(*CordH::get(argv[0]).cord)});
        std::vector<std::shared_ptr<std::string>> owned;
        std::vector<std::string_view> views;
        VALUE pieces = RB_TYPE_P(argv[0], T_ARRAY) ? argv[0] : rb_ary_new_from_args(1, argv[0]);
        for (long i = 0; i < RARRAY_LEN(pieces); ++i) {
            owned.push_back(std::make_shared<std::string>(str(rb_ary_entry(pieces, i))));
            views.emplace_back(*owned.back());
        }
        return CordH::create(self, CordRef{std::make_shared<tj::StringCordView>(std::move(views), std::move(owned))});
    });
#define CORD(self) (*CordH::get(self).cord)
    JDEF(c, "size", 0, 0, return ruint(CORD(self).size()););
    JDEF(c, "find", 2, 2, return ruint(CORD(self).find(str(argv[0]), size_arg(argv[1]))););
    JDEF(c, "find_regex", 2, 2, return ruint(CORD(self).find_regex(str(argv[0]), size_arg(argv[1]))););
    JDEF(c, "substr", 2, 2, return CordH::create(cord_class, CordRef{std::make_shared<tj::StringCordView>(CORD(self).substr(size_arg(argv[0]), size_arg(argv[1])))}););
    JDEF(c, "at", 1, 1, { auto i = size_arg(argv[0]); TORCH_CHECK(i < CORD(self).size(), "Index out of range"); return rstr(std::string(1, CORD(self).at(i))); });
    JDEF(c, "[]", 1, 1, { auto i = size_arg(argv[0]); TORCH_CHECK(i < CORD(self).size(), "Index out of range"); return rstr(std::string(1, CORD(self)[i])); });
    JDEF(c, "str", 0, 0, return rstr(CORD(self).str()););
    JDEF(c, "==", 1, 1, {
        if (RB_TYPE_P(argv[0], T_STRING)) return flag(CORD(self) == str(argv[0]));
        return flag(rb_typeddata_is_kind_of(argv[0], &CordH::type) && CORD(self) == CORD(argv[0]));
    });
    JDEF(c, "piece", 1, 1, { auto i = size_arg(argv[0]); auto p = CORD(self).piece(i); return rstr(std::string(p)); });
    JDEF(c, "begin", 0, 0, { auto& r = CordH::get(self); return CordIterH::create(cord_iter_class, CordIter{r.cord, r.cord->begin()}); });
    JDEF(c, "end", 0, 0, { auto& r = CordH::get(self); return CordIterH::create(cord_iter_class, CordIter{r.cord, r.cord->end()}); });
    JDEF(c, "iter_for_pos", 1, 1, { auto& r = CordH::get(self); return CordIterH::create(cord_iter_class, CordIter{r.cord, r.cord->iter_for_pos(size_arg(argv[0]))}); });
    JDEF(c, "assign", 1, 1, { CORD(self) = CORD(argv[0]); return self; });
    // Iterator and IteratorImpl.
    VALUE it = cord_iter_class;
    JSDEF(it, "new", 0, 4, {
        if (!argc) return CordIterH::create(self, CordIter{nullptr, tj::StringCordView::Iterator()});
        auto& r = CordH::get(argv[0]);
        if (argc == 1) return CordIterH::create(self, CordIter{r.cord, tj::StringCordView::Iterator(r.cord.get())});
        rb_check_arity(argc, 4, 4);
        return CordIterH::create(self, CordIter{r.cord, tj::StringCordView::Iterator(r.cord.get(), size_arg(argv[1]), size_arg(argv[2]), size_arg(argv[3]))});
    });
#define CIT(self) CordIterH::get(self).it
    JDEF(it, "has_next", 0, 0, return flag(CIT(self).has_next()););
    JDEF(it, "next_iter", 0, 0, return CordIterH::create(cord_iter_class, CordIter{CordIterH::get(self).cord, CIT(self).next_iter()}););
    JDEF(it, "deref", 0, 0, { TORCH_CHECK(CIT(self).has_next(), "Iterator at end"); return rstr(std::string(1, *CIT(self))); });
    JDEF(it, "+", 1, 1, return CordIterH::create(cord_iter_class, CordIter{CordIterH::get(self).cord, CIT(self) + size_arg(argv[0])}););
    JDEF(it, "increment", 0, 0, { ++CIT(self); return self; });
    JDEF(it, "post_increment", 0, 0, { auto old = CIT(self)++; return CordIterH::create(cord_iter_class, CordIter{CordIterH::get(self).cord, old}); });
    JDEF(it, "advance", 1, 1, { CIT(self) += size_arg(argv[0]); return self; });
    JDEF(it, "==", 1, 1, return flag(rb_typeddata_is_kind_of(argv[0], &CordIterH::type) && CIT(self) == CIT(argv[0])););
    JDEF(it, "!=", 1, 1, return flag(!rb_typeddata_is_kind_of(argv[0], &CordIterH::type) || CIT(self) != CIT(argv[0])););
    JDEF(it, "pos", 0, 0, return ruint(CIT(self).pos()););
    JDEF(it, "rest_line", 0, 0, return rstr(std::string(CIT(self).rest_line())););
    VALUE im = cord_impl_class;
    JSDEF(im, "new", 0, 4, {
        if (!argc) return CordImplH::create(self, CordImpl{nullptr, tj::StringCordView::IteratorImpl()});
        if (rb_typeddata_is_kind_of(argv[0], &CordImplH::type)) return CordImplH::create(self, CordImplH::get(argv[0]));
        auto& r = CordH::get(argv[0]);
        if (argc == 1) return CordImplH::create(self, CordImpl{r.cord, tj::StringCordView::IteratorImpl(r.cord.get())});
        rb_check_arity(argc, 4, 4);
        return CordImplH::create(self, CordImpl{r.cord, tj::StringCordView::IteratorImpl(r.cord.get(), size_arg(argv[1]), size_arg(argv[2]), size_arg(argv[3]))});
    });
#define CIM(self) CordImplH::get(self).it
    JDEF(im, "has_next", 0, 0, return flag(CIM(self).has_next()););
    JDEF(im, "next_iter", 0, 0, return CordImplH::create(cord_impl_class, CordImpl{CordImplH::get(self).cord, CIM(self).next_iter()}););
    JDEF(im, "deref", 0, 0, { TORCH_CHECK(CIM(self).has_next(), "Iterator at end"); return rstr(std::string(1, *CIM(self))); });
    JDEF(im, "+", 1, 1, return CordImplH::create(cord_impl_class, CordImpl{CordImplH::get(self).cord, CIM(self) + size_arg(argv[0])}););
    JDEF(im, "increment", 0, 0, { ++CIM(self); return self; });
    JDEF(im, "post_increment", 0, 0, { auto old = CIM(self)++; return CordImplH::create(cord_impl_class, CordImpl{CordImplH::get(self).cord, old}); });
    JDEF(im, "advance", 1, 1, { CIM(self) += size_arg(argv[0]); return self; });
    JDEF(im, "==", 1, 1, return flag(rb_typeddata_is_kind_of(argv[0], &CordImplH::type) && CIM(self) == CIM(argv[0])););
    JDEF(im, "!=", 1, 1, return flag(!rb_typeddata_is_kind_of(argv[0], &CordImplH::type) || CIM(self) != CIM(argv[0])););
    JDEF(im, "pos", 0, 0, return ruint(CIM(self).pos()););
    JDEF(im, "rest_line", 0, 0, return rstr(std::string(CIM(self).rest_line())););
    JDEF(im, "assign", 1, 1, { CordImplH::get(self) = CordImplH::get(argv[0]); return self; });
    // Source
    VALUE s = source_class;
    JSDEF(s, "new", 1, 4, {
        std::optional<std::string> file;
        if (argc > 1 && !NIL_P(argv[1])) file = str(argv[1]);
        size_t line = argc > 2 ? size_arg(argv[2]) : 0;
        if (rb_typeddata_is_kind_of(argv[0], &CordH::type))
            return SourceH::create(self, std::make_shared<tj::Source>(CORD(argv[0]), file, line));
        auto text = str(argv[0]);
        bool copy = argc < 4 || boolean(argv[3]);
        TORCH_CHECK(copy, "DONT_COPY would keep a pointer to Ruby memory; use COPIES_STRING");
        return SourceH::create(self, std::make_shared<tj::Source>(std::string_view(text), file, line, nullptr, tj::Source::COPIES_STRING));
    });
#define SRC(self) (*SourceH::get(self))
    JDEF(s, "offset_for_line", 1, 1, { auto l = size_arg(argv[0]); TORCH_CHECK(l < SRC(self).num_lines(), "Line out of range"); return ruint(SRC(self).offset_for_line(l)); });
    JDEF(s, "num_lines", 0, 0, return ruint(SRC(self).num_lines()););
    JDEF(s, "lineno_for_offset", 1, 1, return ruint(SRC(self).lineno_for_offset(size_arg(argv[0]))););
    JDEF(s, "lineno_to_source_lineno", 1, 1, return ruint(SRC(self).lineno_to_source_lineno(size_arg(argv[0]))););
    JDEF(s, "get_line", 1, 1, {
        auto l = size_arg(argv[0]);
        TORCH_CHECK(l < SRC(self).num_lines(), "Line out of range");
        return CordH::create(cord_class, CordRef{std::make_shared<tj::StringCordView>(SRC(self).get_line(l))});
    });
    JDEF(s, "text_str", 0, 0, return CordH::create(cord_class, CordRef{std::make_shared<tj::StringCordView>(SRC(self).text_str())}););
    JDEF(s, "char_at", 1, 1, { auto i = size_arg(argv[0]); TORCH_CHECK(i < SRC(self).size(), "Index out of range"); return rstr(std::string(1, SRC(self).char_at(i))); });
    JDEF(s, "size", 0, 0, return ruint(SRC(self).size()););
    JDEF(s, "filename", 0, 0, { auto& f = SRC(self).filename(); return f ? rstr(*f) : Qnil; });
    JDEF(s, "set_filename", 1, 1, { SRC(self).filename() = NIL_P(argv[0]) ? std::nullopt : std::optional<std::string>(str(argv[0])); return Qnil; });
    JDEF(s, "starting_line_no", 0, 0, return ruint(SRC(self).starting_line_no()););
    JDEF(s, "find_source_range_that_generated", 1, 1, { auto r = SRC(self).findSourceRangeThatGenerated(range(argv[0])); return r ? wrap_range(*r) : Qnil; });
    // SourceRange
    VALUE r = range_class;
    JSDEF(r, "new", 0, 3, {
        if (!argc) return RangeH::create(self);
        rb_check_arity(argc, 3, 3);
        if (rb_typeddata_is_kind_of(argv[1], &CordIterH::type))
            return RangeH::create(self, tj::SourceRange(source(argv[0]), CIT(argv[1]), size_arg(argv[2])));
        auto src = source(argv[0]);
        auto start = size_arg(argv[1]), end = size_arg(argv[2]);
        TORCH_CHECK(start <= end && end <= src->size(), "Range out of source bounds");
        return RangeH::create(self, tj::SourceRange(src, start, end));
    });
    JDEF(r, "token_text", 0, 0, { auto& x = range(self); TORCH_CHECK(x.source(), "Range without source"); return rstr(std::string(x.token_text())); });
    JDEF(r, "text", 0, 0, { auto& x = range(self); TORCH_CHECK(x.source(), "Range without source"); return CordH::create(cord_class, CordRef{std::make_shared<tj::StringCordView>(x.text())}); });
    JDEF(r, "size", 0, 0, return ruint(range(self).size()););
    JDEF(r, "start", 0, 0, return ruint(range(self).start()););
    JDEF(r, "end", 0, 0, return ruint(range(self).end()););
    JDEF(r, "source", 0, 0, return wrap_source(range(self).source()););
    JDEF(r, "str", 0, 0, return rstr(range(self).str()););
    JDEF(r, "highlight", 0, 0, { std::ostringstream o; range(self).highlight(o); return rstr(o.str()); });
    JDEF(r, "print_with_context", 0, 3, {
        std::ostringstream o;
        range(self).print_with_context(o, argc > 0 ? size_arg(argv[0]) : 3, argc > 1 ? boolean(argv[1]) : true, argc > 2 ? str(argv[2]) : "");
        return rstr(o.str());
    });
    JDEF(r, "file_line_col", 0, 0, {
        auto f = range(self).file_line_col();
        if (!f) return Qnil;
        return rb_ary_new_from_args(3, rstr(std::get<0>(*f)), ruint(std::get<1>(*f)), ruint(std::get<2>(*f)));
    });
    JDEF(r, "find_source_range_that_generated", 0, 0, { auto x = range(self).findSourceRangeThatGenerated(); return x ? wrap_range(*x) : Qnil; });
    JDEF(r, "==", 1, 1, return flag(rb_typeddata_is_kind_of(argv[0], &RangeH::type) && range(self) == range(argv[0])););
    JDEF(r, "!=", 1, 1, return flag(!rb_typeddata_is_kind_of(argv[0], &RangeH::type) || range(self) != range(argv[0])););
    JDEF(r, "hash", 0, 0, return ruint(tj::SourceRangeHasher()(range(self)) & 0x3fffffffffffffffULL););
    JSDEF(jit, "source_range_hash", 1, 1, return ruint(tj::SourceRangeHasher()(range(argv[0]))););
    JSDEF(jit, "owned_source_range", 1, 1, return wrap_range(tj::OwnedSourceRange(range(argv[0]))););
    JSDEF(tagged_class, "build", 2, 2, {
        tj::TaggedRange t(size_arg(argv[0]), range(argv[1]));
        return rb_funcall(tagged_class, rb_intern("new"), 2, ruint(t.bytes), wrap_range(t.range));
    });
    JSDEF(jit, "format_stack_trace", 1, 1, {
        std::vector<tj::StackEntry> entries;
        for (long i = 0; i < RARRAY_LEN(argv[0]); ++i) {
            VALUE e = rb_ary_entry(argv[0], i);
            entries.push_back(tj::StackEntry{str(rb_ary_entry(e, 0)), range(rb_ary_entry(e, 1))});
        }
        std::ostringstream o;
        tj::format_stack_trace(o, entries);
        return rstr(o.str());
    });
}

void define_lexer(VALUE jit) {
    VALUE tk = token_class;
    JSDEF(tk, "new", 2, 2, return TokenH::create(self, In<int>::get(argv[0], {}), range(argv[1])););
    JDEF(tk, "kind", 0, 0, return INT2NUM(TokenH::get(self).kind););
    JDEF(tk, "range", 0, 0, return wrap_range(TokenH::get(self).range););
    JDEF(tk, "text", 0, 0, return rstr(TokenH::get(self).text()););
    JDEF(tk, "text_view", 0, 0, return rstr(std::string(TokenH::get(self).text_view())););
    JDEF(tk, "kind_string", 0, 0, return rstr(TokenH::get(self).kindString()););
    VALUE lx = lexer_class;
    JSDEF(lx, "new", 1, 1, {
        auto src = rb_typeddata_is_kind_of(argv[0], &SourceH::type) ? source(argv[0]) : std::make_shared<tj::Source>(str(argv[0]));
        VALUE obj = LexerH::create(self);
        auto& l = LexerH::get(obj);
        l.source = src;
        l.lexer = std::make_unique<tj::Lexer>(src);
        return obj;
    });
#define LEX(self) (*LexerH::get(self).lexer)
    JDEF(lx, "cur", 0, 0, return TokenH::create(token_class, LEX(self).cur()););
    JDEF(lx, "lookahead", 0, 0, return TokenH::create(token_class, LEX(self).lookahead()););
    JDEF(lx, "next", 0, 0, return TokenH::create(token_class, LEX(self).next()););
    JDEF(lx, "next_if", 1, 1, return flag(LEX(self).nextIf(In<int>::get(argv[0], {}))););
    JDEF(lx, "expect", 1, 1, return TokenH::create(token_class, LEX(self).expect(In<int>::get(argv[0], {}))););
    JDEF(lx, "report_error", 1, 2, {
        if (argc == 2) LEX(self).reportError(str(argv[0]), TokenH::get(argv[1]));
        else LEX(self).reportError(str(argv[0]));
        return Qnil;
    });
    JDEF(lx, "expected", 1, 2, {
        if (argc == 2) LEX(self).expected(str(argv[0]), TokenH::get(argv[1]));
        else LEX(self).expected(str(argv[0]));
        return Qnil;
    });
    // Parser (frontend/parser.h): builds trees from TorchScript source.
    VALUE ps = parser_class;
    JSDEF(ps, "new", 1, 1, {
        auto src = rb_typeddata_is_kind_of(argv[0], &SourceH::type) ? source(argv[0]) : std::make_shared<tj::Source>(str(argv[0]));
        VALUE obj = ParserH::create(self);
        auto& p = ParserH::get(obj);
        p.source = src;
        p.parser = std::make_unique<tj::Parser>(src);
        return obj;
    });
    JDEF(ps, "parse_function", 1, 1, return wrap_tree(ParserH::get(self).parser->parseFunction(boolean(argv[0]))););
    JDEF(ps, "parse_class", 0, 0, return wrap_tree(ParserH::get(self).parser->parseClass()););
    JDEF(ps, "parse_exp", 0, 0, return out(ParserH::get(self).parser->parseExp()););
    JDEF(ps, "parse_type_comment", 0, 0, return out(ParserH::get(self).parser->parseTypeComment()););
    JDEF(ps, "cur", 0, 0, return TokenH::create(token_class, ParserH::get(self).parser->lexer().cur()););
    // SharedParserData and TokenTrie.
    VALUE pd = parser_data_class;
    JSDEF(pd, "new", 0, 0, return ParserDataH::create(self, std::make_unique<tj::SharedParserData>()););
    JSDEF(jit, "shared_parser_data", 0, 0, {
        // The process-wide instance: a non-owning handle (no-op deleter).
        VALUE obj = ParserDataH::create(parser_data_class, std::unique_ptr<tj::SharedParserData>());
        rb_iv_set(obj, "@shared", Qtrue);
        return obj;
    });
    auto data = [](VALUE self) -> tj::SharedParserData& {
        auto& p = ParserDataH::get(self);
        return p ? *p : tj::sharedParserData();
    };
    (void)data;
#define PDATA(self) (ParserDataH::get(self) ? *ParserDataH::get(self) : tj::sharedParserData())
    JDEF(pd, "is_unary", 1, 1, { int prec = 0; bool r = PDATA(self).isUnary(In<int>::get(argv[0], {}), &prec); return r ? INT2NUM(prec) : Qnil; });
    JDEF(pd, "is_binary", 1, 1, { int prec = 0; bool r = PDATA(self).isBinary(In<int>::get(argv[0], {}), &prec); return r ? INT2NUM(prec) : Qnil; });
    JDEF(pd, "is_right_associative", 1, 1, return flag(PDATA(self).isRightAssociative(In<int>::get(argv[0], {}))););
    JDEF(pd, "match", 3, 3, {
        auto& ci = CordIterH::get(argv[0]);
        int kind = 0;
        tj::StringCordView::Iterator start, end;
        bool r = PDATA(self).match(ci.it, boolean(argv[1]), boolean(argv[2]), &kind, &start, &end);
        if (!r) return Qnil;
        return rb_ary_new_from_args(3, INT2NUM(kind), CordIterH::create(cord_iter_class, CordIter{ci.cord, start}),
                                    CordIterH::create(cord_iter_class, CordIter{ci.cord, end}));
    });
    VALUE tt = trie_class;
    JSDEF(tt, "new", 0, 0, return TrieH::create(self, std::make_unique<tj::TokenTrie>()););
    JDEF(tt, "insert", 2, 2, {
        // The trie keeps a pointer to the string: store a copy for the life of the handle.
        VALUE copy = rb_str_new_frozen(rb_str_dup(argv[0]));
        rb_ary_push(rb_iv_get(self, "@keep") == Qnil ? rb_iv_set(self, "@keep", rb_ary_new()) : rb_iv_get(self, "@keep"), copy);
        TrieH::get(self)->insert(RSTRING_PTR(copy), In<int>::get(argv[1], {}));
        return Qnil;
    });
    JDEF(tt, "kind", 0, 0, return INT2NUM(TrieH::get(self)->kind););
    JDEF(tt, "child_chars", 0, 0, return list(TrieH::get(self)->child_chars, [](char ch) { return rstr(std::string(1, ch)); }););
    // ErrorReport: message as C++ formats it.
    VALUE er = error_class;
    JSDEF(er, "_message", 1, 1, {
        if (rb_typeddata_is_kind_of(argv[0], &RangeH::type)) return rstr(tj::ErrorReport(range(argv[0])).what());
        if (rb_typeddata_is_kind_of(argv[0], &TokenH::type)) return rstr(tj::ErrorReport(TokenH::get(argv[0])).what());
        return rstr(tj::ErrorReport(tree(argv[0])).what());
    });
    JSDEF(er, "current_call_stack", 0, 0, return rstr(tj::ErrorReport::current_call_stack()););
    JSDEF(call_stack_class, "new", 2, 2, return CallStackH::create(self, str(argv[0]), range(argv[1])););
    JSDEF(call_stack_class, "update_pending_range", 1, 1, tj::ErrorReport::CallStack::update_pending_range(range(argv[0])); return Qnil;);
    JDEF(call_stack_class, "close", 0, 0, return CallStackH::close(self););
    // ErrorReport::Calls: a list of calls, each given as [function name, source range].
    JSDEF(calls_class, "new", 0, 0, return CallsH::create(self, std::make_unique<tj::ErrorReport::Calls>()););
    JDEF(calls_class, "push_back", 2, 2, CallsH::get(self)->push_back({str(argv[0]), range(argv[1])}); return Qnil;);
    JDEF(calls_class, "pop_back", 0, 0, {
        TORCH_CHECK(!CallsH::get(self)->empty(), "Empty call list");
        CallsH::get(self)->pop_back();
        return Qnil;
    });
    JDEF(calls_class, "empty", 0, 0, return flag(CallsH::get(self)->empty()););
    JDEF(calls_class, "update_pending_range", 1, 1, {
        TORCH_CHECK(!CallsH::get(self)->empty(), "Empty call list");
        CallsH::get(self)->update_pending_range(range(argv[0]));
        return Qnil;
    });
    JDEF(calls_class, "get_stack", 0, 0, {
        return list(CallsH::get(self)->get_stack(), [](const tj::Call& call) {
            VALUE pair = array(2);
            push(pair, rstr(call.fn_name));
            push(pair, wrap_range(call.caller_range));
            return pair;
        });
    });
}

// ---- sugared values, resolvers, named values, schema matching ------------------------------
tj::GraphFunction& fn(VALUE v) { return graph_function(v); }
VALUE sugared_list(const std::vector<std::shared_ptr<tj::SugaredValue>>& xs) {
    return list(xs, [](const std::shared_ptr<tj::SugaredValue>& s) { return wrap_sugared(s); });
}
std::optional<tj::NamedValue> named_opt(VALUE v) {
    if (NIL_P(v)) return std::nullopt;
    return named_values(rb_ary_new_from_args(1, v))[0];
}

void define_sugared(VALUE jit) {
    VALUE k = sugared_class;
    JDEF(k, "kind", 0, 0, return rstr(sugared(self)->kind()););
    JDEF(k, "as_value", 2, 2, return wrap_value(sugared(self)->asValue(range(argv[0]), fn(argv[1]))););
    JDEF(k, "attr", 3, 3, return with_callbacks([&] { return wrap_sugared(sugared(self)->attr(range(argv[0]), fn(argv[1]), str(argv[2]))); }););
    JDEF(k, "has_attr", 3, 3, return flag(sugared(self)->hasAttr(range(argv[0]), fn(argv[1]), str(argv[2]))););
    JDEF(k, "set_attr", 4, 4, sugared(self)->setAttr(range(argv[0]), fn(argv[1]), str(argv[2]), value(argv[3])); return Qnil;);
    JDEF(k, "as_tuple", 2, 3, {
        std::optional<size_t> size;
        if (argc > 2 && !NIL_P(argv[2])) size = size_arg(argv[2]);
        return sugared_list(sugared(self)->asTuple(range(argv[0]), fn(argv[1]), size));
    });
    JDEF(k, "as_tuple_value", 2, 2, return wrap_sugared(sugared(self)->asTupleValue(range(argv[0]), fn(argv[1]))););
    JDEF(k, "as_type", 2, 2, return sugared_list(sugared(self)->asType(range(argv[0]), method(argv[1]))););
    JDEF(k, "call", 4, 5, {
        auto args = named_values(argv[2]);
        auto kw = named_values(argv[3]);
        return with_callbacks([&] { return wrap_sugared(sugared(self)->call(range(argv[0]), fn(argv[1]), args, kw, argc > 4 ? size_arg(argv[4]) : 1)); });
    });
    JDEF(k, "iter", 2, 2, return wrap_sugared(sugared(self)->iter(range(argv[0]), fn(argv[1]))););
    JDEF(k, "static_len", 0, 0, { auto n = sugared(self)->staticLen(); return n ? rint(*n) : Qnil; });
    JDEF(k, "should_emit_unrolled", 0, 0, return flag(sugared(self)->shouldEmitUnrolled()););
    JDEF(k, "len", 2, 2, return wrap_value(sugared(self)->len(range(argv[0]), fn(argv[1]))););
    JDEF(k, "getitem", 3, 4, {
        c10::TypePtr hint;
        if (argc > 3 && !NIL_P(argv[3])) hint = type_arg(argv[3]);
        return wrap_sugared(sugared(self)->getitem(range(argv[0]), fn(argv[1]), value(argv[2]), hint));
    });
    JDEF(k, "==", 1, 1, return flag(rb_typeddata_is_kind_of(argv[0], &SugaredH::type) && sugared(self) == sugared(argv[0])););
#define SUG(name) sugared_classes().at(name)
#define CAST(T, self) ([&]() -> T& { auto p = std::dynamic_pointer_cast<T>(sugared(self)); TORCH_CHECK(p, "Unexpected sugared value"); return *p; }())
    JSDEF(SUG("SimpleValue"), "new", 1, 1, return wrap_sugared(std::make_shared<tj::SimpleValue>(value(argv[0]))););
    JDEF(SUG("SimpleValue"), "get_value", 0, 0, return wrap_value(CAST(tj::SimpleValue, self).getValue()););
    JSDEF(SUG("BuiltinFunction"), "new", 1, 2, return wrap_sugared(std::make_shared<tj::BuiltinFunction>(symbol(argv[0]), named_opt(JARG(1, Qnil)))););
    JSDEF(SUG("BuiltinFunction"), "try_create", 1, 2, return wrap_sugared(tj::BuiltinFunction::tryCreate(symbol(argv[0]), named_opt(JARG(1, Qnil)))););
    JDEF(SUG("BuiltinFunction"), "symbol", 0, 0, return wrap_symbol(CAST(tj::BuiltinFunction, self).symbol););
    JSDEF(SUG("SugaredTupleValue"), "new", 1, 1, {
        std::vector<std::shared_ptr<tj::SugaredValue>> xs;
        for (long i = 0; i < RARRAY_LEN(argv[0]); ++i) xs.push_back(sugared(rb_ary_entry(argv[0], i)));
        return wrap_sugared(std::make_shared<tj::SugaredTupleValue>(xs));
    });
    JSDEF(SUG("BuiltinModule"), "new", 1, 2, {
        std::optional<int64_t> v;
        if (argc > 1 && !NIL_P(argv[1])) v = i64(argv[1]);
        return wrap_sugared(std::make_shared<tj::BuiltinModule>(str(argv[0]), v));
    });
    JSDEF(SUG("ClassValue"), "new", 1, 1, return wrap_sugared(std::make_shared<tj::ClassValue>(class_type(argv[0]))););
    JSDEF(SUG("NamedTupleConstructor"), "new", 1, 1, return wrap_sugared(std::make_shared<tj::NamedTupleConstructor>(type_arg(argv[0])->expect<c10::TupleType>())););
    JSDEF(SUG("FunctionValue"), "new", 1, 2, {
        if (RB_TYPE_P(argv[0], T_ARRAY)) {
            std::vector<tj::StrongFunctionPtr> ps;
            for (long i = 0; i < RARRAY_LEN(argv[0]); ++i) {
                VALUE f = rb_ary_entry(argv[0], i);
                ps.emplace_back(unit(rb_funcall(f, rb_intern("cu"), 0)), &function(f));
            }
            return wrap_sugared(std::make_shared<tj::FunctionValue>(ps));
        }
        if (argc == 2) return wrap_sugared(std::make_shared<tj::FunctionValue>(tj::StrongFunctionPtr(unit(argv[1]), &function(argv[0]))));
        return wrap_sugared(std::make_shared<tj::FunctionValue>(&function(argv[0])));
    });
    JDEF(SUG("FunctionValue"), "callees", 0, 0, return list(CAST(tj::FunctionValue, self).callees(), [](tj::Function* f) { return wrap_function(f, nullptr); }););
    JSDEF(SUG("ClosureValue"), "new", 1, 1, return wrap_sugared(std::make_shared<tj::ClosureValue>(value(argv[0]))););
    JSDEF(SUG("MethodValue"), "new", 2, 2, {
        if (RB_TYPE_P(argv[1], T_ARRAY)) return wrap_sugared(std::make_shared<tj::MethodValue>(value(argv[0]), strings(argv[1])));
        return wrap_sugared(std::make_shared<tj::MethodValue>(value(argv[0]), str(argv[1])));
    });
    JSDEF(SUG("PrintValue"), "new", 0, 0, return wrap_sugared(std::make_shared<tj::PrintValue>()););
    JSDEF(SUG("TorchCheckValue"), "new", 0, 0, return wrap_sugared(std::make_shared<tj::TorchCheckValue>()););
    JSDEF(SUG("CastValue"), "new", 2, 2, return wrap_sugared(std::make_shared<tj::CastValue>(type_arg(argv[0]), symbol(argv[1]))););
    JSDEF(SUG("TensorCastValue"), "new", 2, 2, return wrap_sugared(std::make_shared<tj::TensorCastValue>(dtype(argv[0]), named_values(rb_ary_new_from_args(1, argv[1]))[0])););
    JSDEF(SUG("MagicMethod"), "new", 2, 2, return wrap_sugared(std::make_shared<tj::MagicMethod>(str(argv[0]), sugared(argv[1]))););
    JSDEF(SUG("SpecialFormValue"), "new", 1, 1, return wrap_sugared(std::make_shared<tj::SpecialFormValue>(symbol(argv[0]))););
    JSDEF(SUG("SpecialFormValue"), "create", 1, 1, return wrap_sugared(tj::SpecialFormValue::create(symbol(argv[0]))););
    JDEF(SUG("SpecialFormValue"), "form", 0, 0, return wrap_symbol(CAST(tj::SpecialFormValue, self).form()););
    JSDEF(SUG("LegacyTensorConstructor"), "new", 3, 3, return wrap_sugared(std::make_shared<tj::LegacyTensorConstructor>(symbol(argv[0]), dtype(argv[1]), as_device(argv[2]))););
    JSDEF(SUG("LegacyTensorConstructor"), "create", 3, 3, return wrap_sugared(tj::LegacyTensorConstructor::create(symbol(argv[0]), dtype(argv[1]), as_device(argv[2]))););
    JDEF(SUG("LegacyTensorConstructor"), "dtype", 0, 0, return wrap_dtype(CAST(tj::LegacyTensorConstructor, self).dtype()););
    JSDEF(SUG("RangeValue"), "new", 3, 4, {
        std::optional<int64_t> n;
        if (argc > 3 && !NIL_P(argv[3])) n = i64(argv[3]);
        return wrap_sugared(std::make_shared<tj::RangeValue>(range(argv[0]), fn(argv[1]), values(argv[2]), n));
    });
    JSDEF(SUG("IterableTree"), "new", 0, 3, {
        if (!argc) return wrap_sugared(std::make_shared<tj::IterableTree>());
        rb_check_arity(argc, 3, 3);
        std::vector<tj::SugaredValuePtr> xs;
        for (long i = 0; i < RARRAY_LEN(argv[2]); ++i) xs.push_back(sugared(rb_ary_entry(argv[2], i)));
        return wrap_sugared(std::make_shared<tj::IterableTree>(range(argv[0]), fn(argv[1]), xs));
    });
    JDEF(SUG("IterableTree"), "add_child", 3, 3, CAST(tj::IterableTree, self).addChild(range(argv[0]), fn(argv[1]), sugared(argv[2])); return Qnil;);
    JDEF(SUG("IterableTree"), "get_children", 0, 0, return sugared_list(CAST(tj::IterableTree, self).get_children()););
    JDEF(SUG("IterableTree"), "get_base_iterables", 0, 0, return sugared_list(CAST(tj::IterableTree, self).get_base_iterables()););
    JSDEF(SUG("ExceptionMessageValue"), "new", 1, 2, {
        Value* cls = argc > 1 && !NIL_P(argv[1]) ? value(argv[1]) : nullptr;
        return wrap_sugared(std::make_shared<tj::ExceptionMessageValue>(value(argv[0]), cls));
    });
    JDEF(SUG("ExceptionMessageValue"), "get_value", 0, 0, return wrap_value(CAST(tj::ExceptionMessageValue, self).getValue()););
    JDEF(SUG("ExceptionMessageValue"), "get_qualified_class_name", 0, 0, return wrap_value(CAST(tj::ExceptionMessageValue, self).getQualifiedClassName()););
    JSDEF(SUG("ExceptionValue"), "new", 1, 1, return wrap_sugared(std::make_shared<tj::ExceptionValue>(str(argv[0]))););
    JSDEF(SUG("SugaredEnumClass"), "new", 1, 1, return wrap_sugared(std::make_shared<tj::SugaredEnumClass>(type_arg(argv[0])->expect<c10::EnumType>())););
    JSDEF(SUG("SliceValue"), "new", 3, 3, return wrap_sugared(std::make_shared<tj::SliceValue>(value(argv[0]), value(argv[1]), value(argv[2]))););
    JDEF(SUG("SliceValue"), "start", 0, 0, return wrap_value(CAST(tj::SliceValue, self).start()););
    JDEF(SUG("SliceValue"), "stop", 0, 0, return wrap_value(CAST(tj::SliceValue, self).stop()););
    JDEF(SUG("SliceValue"), "step", 0, 0, return wrap_value(CAST(tj::SliceValue, self).step()););
    JSDEF(jit, "to_values", 2, 2, return values_value(tj::toValues(*graph(argv[0]), named_values(argv[1]))););
    // Resolvers.
    JSDEF(jit, "native_resolver", 0, 0, return wrap_resolver(tj::nativeResolver()););
    // NativeResolver: the resolver of nativeResolver() as a class; OwnedSourceRange keeps its own Source copy.
    JSDEF(rb_path2class("RbTorchAI::Jit::NativeResolver"), "new", 0, 0, return ResolverH::create(self, tj::nativeResolver()););
    JSDEF(rb_path2class("RbTorchAI::Jit::OwnedSourceRange"), "new", 1, 1, return RangeH::create(self, tj::OwnedSourceRange(range(argv[0]))););
    JSDEF(jit, "get_pep604_union_members", 1, 1, return list(tj::get_pep604_union_members(tj::Expr(tree(argv[0]))), [](const tj::Expr& e) { return wrap_view(e); }););
    JSDEF(jit, "_flatten_pep604_union", 1, 2, {
        std::vector<tj::Expr> out;
        tj::_flatten_pep604_union(tj::Expr(tree(argv[0])), &out);
        VALUE result = argc > 1 && !NIL_P(argv[1]) ? argv[1] : array();
        for (auto& e : out) push(result, wrap_view(e));
        return result;
    });
    JSDEF(jit, "pep604union_to_union", 1, 1, return wrap_view(tj::pep604union_to_union(tj::Expr(tree(argv[0])))););
    JDEF(range_class, "to_s", 0, 0, { std::ostringstream o; o << range(self); return rstr(o.str()); });
    JDEF(tree_class, "close", 0, 0, return TreeH::close(self););
    JDEF(source_class, "close", 0, 0, return SourceH::close(self););
    JDEF(sugared_class, "close", 0, 0, return SugaredH::close(self););
    JDEF(resolver_class, "close", 0, 0, return ResolverH::close(self););
    JSDEF(resolver_class, "new", 1, 1, return ResolverH::create(self, resolver(argv[0])););
    JDEF(resolver_class, "resolve_value", 3, 3, return with_callbacks([&] { return wrap_sugared(ResolverH::get(self)->resolveValue(str(argv[0]), fn(argv[1]), range(argv[2]))); }););
    JDEF(resolver_class, "resolve_type", 2, 2, return with_callbacks([&] { return wrap_type(ResolverH::get(self)->resolveType(str(argv[0]), range(argv[1]))); }););
    // NamedValue.
    VALUE nv = named_class;
    JSDEF(nv, "new", 1, 3, {
        // (value), (name, value), (range, value), (range, name, value); value: Jit::Value or IValue
        auto is_value = [](VALUE x) { return rb_obj_is_kind_of(x, klass("Value")) == Qtrue; };
        VALUE last = argv[argc - 1];
        GraphP g = is_value(last) ? value_graph(last) : nullptr;
        NamedRef ref{tj::NamedValue(c10::IValue()), g};
        if (argc == 1) ref.value = is_value(last) ? tj::NamedValue(value(last)) : tj::NamedValue(ivalue(last));
        else if (argc == 2 && rb_typeddata_is_kind_of(argv[0], &RangeH::type)) {
            TORCH_CHECK(is_value(last), "NamedValue(range, value) needs a Jit::Value");
            ref.value = tj::NamedValue(range(argv[0]), value(last));
        } else if (argc == 2) ref.value = is_value(last) ? tj::NamedValue(str(argv[0]), value(last)) : tj::NamedValue(str(argv[0]), ivalue(last));
        else {
            TORCH_CHECK(is_value(last), "NamedValue(range, name, value) needs a Jit::Value");
            ref.value = tj::NamedValue(range(argv[0]), str(argv[1]), value(last));
        }
        return NamedH::create(self, std::move(ref));
    });
    JDEF(nv, "name", 0, 0, { auto& n = named(self); return n.name().empty() && !rb_ivar_defined(self, rb_intern("@x")) ? rstr(n.name()) : rstr(n.name()); });
    JDEF(nv, "loc", 0, 0, return wrap_range(named(self).loc()););
    JDEF(nv, "loc_or", 1, 1, return wrap_range(named(self).locOr(range(argv[0]))););
    JDEF(nv, "type", 0, 0, return wrap_type(named(self).type()););
    JDEF(nv, "value", 1, 1, return wrap_value(named(self).value(*graph(argv[0]))););
    // MatchedSchema and schema matching.
    VALUE ms = matched_class;
    JDEF(ms, "inputs", 0, 0, return values_value(matched(self).inputs););
    JDEF(ms, "return_types", 0, 0, return list(matched(self).return_types, [](const c10::TypePtr& t) { return wrap_type(t); }););
    JDEF(ms, "return_field_names", 0, 0, { auto& n = matched(self).return_field_names; return n ? strings_value(*n) : Qnil; });
    JDEF(ms, "schema_name", 0, 0, return rstr(matched(self).schema_name););
    JSDEF(jit, "match_schema", 5, 6, {
        auto& g = graph(argv[2]);
        auto m = tj::matchSchema(schema_arg(argv[0]), range(argv[1]), *g, named_values(argv[3]), named_values(argv[4]), named_opt(JARG(5, Qnil)));
        return MatchedH::create(matched_class, MatchedHolder{std::move(m), g});
    });
    JSDEF(jit, "match_schemas", 5, 7, {
        std::vector<const c10::FunctionSchema*> schemas;
        for (long i = 0; i < RARRAY_LEN(argv[0]); ++i) schemas.push_back(&schema_arg(rb_ary_entry(argv[0], i)));
        auto& g = graph(argv[2]);
        auto r = tj::matchSchemas(schemas, range(argv[1]), *g, named_values(argv[3]), named_values(argv[4]), named_opt(JARG(5, Qnil)), argc > 6 && boolean(argv[6]));
        return rb_ary_new_from_args(2, ruint(r.first), MatchedH::create(matched_class, MatchedHolder{std::move(r.second), g}));
    });
    JSDEF(jit, "is_block_listed_schema", 1, 1, return flag(tj::isBlockListedSchema(schema_arg(argv[0]))););
    JSDEF(jit, "convertible_to_list", 2, 2, return flag(tj::convertibleToList(type_arg(argv[0]), type_arg(argv[1]))););
    JSDEF(jit, "get_full_schema_name", 1, 1, return rstr(tj::getFullSchemaName(schema_arg(argv[0]))););
    JSDEF(jit, "emit_builtin_call", 5, 6, return wrap_value(tj::emitBuiltinCall(range(argv[0]), *graph(argv[1]), symbol(argv[2]), named_values(argv[3]), named_values(argv[4]), named_opt(JARG(5, Qnil)))););
    JSDEF(jit, "find_input_with_name", 2, 3, { auto r = tj::findInputWithName(str(argv[0]), named_values(argv[1]), argc > 2 && boolean(argv[2])); return r ? ruint(*r) : Qnil; });
    JSDEF(jit, "try_convert_to_type", 5, 5, return wrap_value(tj::tryConvertToType(range(argv[0]), *graph(argv[1]), type_arg(argv[2]), value(argv[3]), boolean(argv[4]))););
    // ScriptTypeParser and NameMangler.
    VALUE tp = type_parser_class;
    JSDEF(tp, "new", 0, 1, {
        if (!argc || NIL_P(argv[0])) return TypeParserH::create(self);
        return TypeParserH::create(self, resolver(argv[0]));
    });
    JDEF(tp, "parse_type", 1, 1, return with_callbacks([&] { return wrap_type(TypeParserH::get(self).parseType(str(argv[0]))); }););
    JDEF(tp, "parse_type_from_expr", 1, 1, return with_callbacks([&] { return wrap_type(TypeParserH::get(self).parseTypeFromExpr(tj::Expr(tree(argv[0])))); }););
    JDEF(tp, "parse_broadcast_list", 1, 1, {
        auto r = TypeParserH::get(self).parseBroadcastList(tj::Expr(tree(argv[0])));
        return r ? rb_ary_new_from_args(2, wrap_type(r->first), INT2NUM(r->second)) : Qnil;
    });
    JDEF(tp, "parse_schema_from_def", 2, 2, return with_callbacks([&] { return wrap_schema(TypeParserH::get(self).parseSchemaFromDef(tj::Def(tree(argv[0])), boolean(argv[1]))); }););
    JDEF(tp, "parse_class_constant", 1, 1, return box_ivalue(TypeParserH::get(self).parseClassConstant(tj::Assign(tree(argv[0])))););
    JSDEF(mangler_class, "new", 0, 0, return ManglerH::create(self););
    JDEF(mangler_class, "mangle", 1, 1, return wrap_qualified(ManglerH::get(self).mangle(qualified(argv[0]))););
}
}  // namespace


void register_frontend(VALUE jit) {
    range_class = define_class(jit, "SourceRange");
    source_class = define_class(jit, "Source");
    cord_class = define_class(jit, "StringCordView");
    cord_iter_class = define_class(cord_class, "Iterator");
    cord_impl_class = define_class(cord_class, "IteratorImpl");
    tree_class = define_class(jit, "Tree");
    compound_class = define_class(jit, "Compound", tree_class);
    string_class = define_class(jit, "String", tree_class);
    view_class = define_class(jit, "TreeView");
    VALUE expr = define_class(jit, "Expr", view_class);
    VALUE stmt = define_class(jit, "Stmt", view_class);
    for (const char* name : {"Ident", "Attribute", "Param", "Decl", "Def", "Property", "ClassDef", "AugAssignKind", "List", "Maybe"})
        define_class(jit, name, view_class);
    for (const char* name : {"If", "While", "For", "Global", "AugAssign", "Assign", "Return", "Raise", "Assert", "Pass",
                             "Break", "Continue", "ExprStmt", "With", "Delete"})
        define_class(jit, name, stmt);
    for (const char* name : {"ListComp", "DictComp", "Dots", "BinOp", "UnaryOp", "Const", "StringLiteral", "Apply", "Select",
                             "SliceExpr", "Subscript", "Var", "WithItem", "TernaryIf", "ListLiteral", "TupleLiteral",
                             "DictLiteral", "Starred"})
        define_class(jit, name, expr);
    list_iter_class = define_class(jit, "ListIterator");
    token_class = define_class(jit, "Token");
    lexer_class = define_class(jit, "Lexer");
    parser_class = define_class(jit, "Parser");
    parser_data_class = define_class(jit, "SharedParserData");
    trie_class = define_class(jit, "TokenTrie");
    pretty_class = define_class(jit, "PrettyTree");
    sugared_class = define_class(jit, "SugaredValue");
    for (const char* name : {"SimpleValue", "BuiltinFunction", "SugaredTupleValue", "BuiltinModule", "ClassValue",
                             "NamedTupleConstructor", "FunctionValue", "ClosureValue", "MethodValue", "PrintValue",
                             "TensorCastValue", "MagicMethod", "SpecialFormValue", "RangeValue", "IterableTree",
                             "ExceptionMessageValue", "ExceptionValue", "SugaredEnumClass", "SliceValue",
                             "TorchCheckValue"})
        sugared_classes()[name] = define_class(jit, name, sugared_class);
    sugared_classes()["CastValue"] = define_class(jit, "CastValue", sugared_classes()["BuiltinFunction"]);
    sugared_classes()["LegacyTensorConstructor"] = define_class(jit, "LegacyTensorConstructor", sugared_classes()["SpecialFormValue"]);
    resolver_class = define_class(jit, "Resolver");
    define_class(jit, "NativeResolver", resolver_class);
    define_class(jit, "OwnedSourceRange", range_class);
    named_class = define_class(jit, "NamedValue");
    matched_class = define_class(jit, "MatchedSchema");
    type_parser_class = define_class(jit, "ScriptTypeParser");
    mangler_class = define_class(jit, "NameMangler");
    error_class = rb_define_class_under(jit, "ErrorReport", rb_eRuntimeError);
    call_stack_class = define_class(error_class, "CallStack");
    calls_class = define_class(error_class, "Calls");
    tagged_class = rb_struct_define_under(jit, "TaggedRange", "bytes", "range", nullptr);
    for (VALUE* k : {&range_class, &source_class, &cord_class, &cord_iter_class, &cord_impl_class, &tree_class, &compound_class,
                     &string_class, &view_class, &token_class, &lexer_class, &parser_class, &sugared_class, &resolver_class,
                     &named_class, &matched_class, &type_parser_class, &mangler_class, &call_stack_class, &calls_class, &pretty_class,
                     &trie_class, &parser_data_class, &error_class, &tagged_class, &list_iter_class})
        rb_global_variable(k);
    for (auto& [name, k] : sugared_classes()) rb_gc_register_mark_object(k);
    register_view_kinds();
    define_views(jit);
    define_trees(jit);
    define_sources(jit);
    define_lexer(jit);
    define_sugared(jit);
}
}  // namespace jit
}  // namespace rbtorch
