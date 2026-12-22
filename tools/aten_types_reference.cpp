// LibTorch CPU results for test/aten_types_test.rb (batch 7 of stage 1.4).
// Each line holds a case name and the value in Ruby inspect notation.
#include <ATen/ATen.h>
#include <ATen/Context.h>
#include <ATen/ExpandUtils.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/TensorIndexing.h>
#include <ATen/TensorUtils.h>
#include <ATen/WrapDimUtils.h>
#include <ATen/WrapDimUtilsMulti.h>
#include <ATen/core/MT19937RNGEngine.h>
#include <ATen/core/Range.h>
#include <ATen/record_function.h>
#include <ATen/SDPBackend.h>
#include <c10/core/impl/LocalDispatchKeySet.h>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace at;
namespace I = at::indexing;

std::string show(bool v) { return v ? "true" : "false"; }
std::string show(int64_t v) { return std::to_string(v); }
std::string show(int v) { return std::to_string(v); }
std::string show(uint64_t v) { return std::to_string(v); }
std::string show(double v) {
    std::ostringstream text;
    text << v;
    auto s = text.str();
    return s.find_first_of(".e") == std::string::npos ? s + ".0" : s;
}
std::string show(const std::string& v) { return "\"" + v + "\""; }
std::string show(const char* v) { return v ? show(std::string(v)) : "nil"; }
std::string sym(const std::string& v) { return ":" + v; }
std::string show(IntArrayRef v) {
    std::string text = "[";
    for (size_t i = 0; i < v.size(); ++i) text += (i ? ", " : "") + std::to_string(v[i]);
    return text + "]";
}
std::string show(const std::vector<int64_t>& v) { return show(IntArrayRef(v)); }
template <class A, class B>
std::string pair(const A& a, const B& b) { return "[" + show(a) + ", " + show(b) + "]"; }
std::string list(std::initializer_list<std::string> items) {
    std::string text = "[";
    size_t i = 0;
    for (const auto& item : items) text += (i++ ? ", " : "") + item;
    return text + "]";
}
std::string overlap(MemOverlapStatus s) {
    const char* names[] = {"full", "partial", "no", "too_hard"};
    return sym(names[static_cast<int>(s)]);
}
std::string overlap(MemOverlap s) {
    const char* names[] = {"no", "yes", "too_hard"};
    return sym(names[static_cast<int>(s)]);
}
std::string qengine(c10::QEngine e) {
    const char* names[] = {"no_qengine", "fbgemm", "qnnpack", "onednn", "x86"};
    return sym(names[static_cast<int>(e)]);
}
std::string sdp(SDPBackend b) {
    const char* names[] = {"error", "math", "flash_attention", "efficient_attention", "cudnn_attention", "overrideable"};
    return sym(names[static_cast<int>(b) + 1]);
}
template <class F>
std::string status(F f) {
    try {
        f();
        return ":ok";
    } catch (const std::exception&) {
        return ":error";
    }
}
#define CASE(n, expr) std::cout << n << '\t' << (expr) << '\n'

int main() {
    auto X = [] { return arange(6, kDouble).reshape({2, 3}); };
    CASE("range_size", show(Range(2, 9).size()));
    I::Slice s(1, 5, 2);
    CASE("slice_fields", list({show(s.start().expect_int()), show(s.stop().expect_int()), show(s.step().expect_int())}));
    I::Slice d(std::nullopt, std::nullopt, std::nullopt);
    CASE("slice_defaults", list({show(d.start().expect_int()), show(d.stop().expect_int()), show(d.step().expect_int())}));
    CASE("index_kinds", list({show(I::TensorIndex(3).is_integer()), show(I::TensorIndex(std::nullopt).is_none()),
                              show(I::TensorIndex("...").is_ellipsis()), show(I::TensorIndex(d).is_slice())}));
    CASE("get_item", show(I::get_item(X(), {I::TensorIndex(1)}, true).sum().item<double>()));
    CASE("get_item_slice", show(I::get_item(X(), {I::TensorIndex("..."), I::TensorIndex(I::Slice(1, std::nullopt, std::nullopt))}, true).sizes()));
    {
        auto x = X();
        I::set_item(x, {I::TensorIndex(0)}, zeros({3}, kDouble), true);
        CASE("set_item", show(x.sum().item<double>()));
    }
    {
        auto x = X();
        CASE("overlap_status", list({overlap(get_overlap_status(x, x)), overlap(get_overlap_status(x, x.narrow(1, 0, 2))),
                                     overlap(get_overlap_status(x, X()))}));
        CASE("internal_overlap", list({overlap(has_internal_overlap(x)), overlap(has_internal_overlap(ones({3}).expand({2, 3})))}));
    }
    {
        std::string text = "[";
        auto engines = globalContext().supportedQEngines();
        for (size_t i = 0; i < engines.size(); ++i) text += (i ? ", " : "") + qengine(engines[i]);
        CASE("q_engines", text + "]");
        auto p = globalContext().float32MatmulPrecision();
        const char* names[] = {"highest", "high", "medium"};
        CASE("matmul_precision", sym(names[static_cast<int>(p)]));
        text = "[";
        auto order = globalContext().sDPPriorityOrder();
        for (size_t i = 0; i < order.size(); ++i) text += (i ? ", " : "") + sdp(order[i]);
        CASE("sdp_order", text + "]");
    }
    {
        auto r = infer_size_symint(std::vector<c10::SymInt>{2, 1}, std::vector<c10::SymInt>{3});
        CASE("infer_size", list({show(r[0].expect_int()), show(r[1].expect_int())}));
        auto [sizes, strides] = inferExpandGeometry({3}, {1}, {2, 3});
        CASE("infer_expand", pair(sizes, strides));
    }
    {
        mt19937_engine e(5);
        CASE("engine", list({show(e.seed()), show(e.is_valid())}));
        CASE("string_view", list({show(StringView("abc").str()), "nil"}));
    }
    {
        auto x = X();
        TensorArg a(x, "x", 1);
        TensorGeometryArg g(a);
        CASE("check_dim_range", list({status([&] { checkDimRange("f", g, 1, 3); }), status([&] { checkDimRange("f", g, 3, 4); })}));
        auto y = X(), z = ones({3});
        TensorArg b(y, "b", 2), c(z, "c", 3);
        CASE("check_same_size", list({status([&] { checkSameSize("f", a, b); }), status([&] { checkSameSize("f", a, c); })}));
        CASE("check_scalar_type", list({status([&] { checkScalarType("f", a, kDouble); }), status([&] { checkScalarType("f", a, kFloat); })}));
        auto w = ones({2});
        CASE("check_all_same_type", status([&] { checkAllSameType("f", {a, TensorArg(w, "b", 2)}); }));
        CASE("device_and_key", list({show(int64_t(get_device(x))), sym(c10::toString(legacyExtractDispatchKey(x)))}));
        CASE("kernel_dtype", show(should_include_kernel_dtype("add", kDouble)));
        CASE("step_callbacks", show(getStepCallbacks(RecordScope::FUNCTION).empty()));
    }
    {
        auto r = expand_outplace(std::vector<Tensor>{ones({3}), ones({2, 1})});
        CASE("expand_list", list({show(r[0].sizes()), show(r[1].sizes())}));
        CASE("sum_to", show(sum_to(X(), IntArrayRef{3}, false).sum().item<double>()));
        auto t = I::scalarToTensor(2.5, TensorOptions().dtype(kDouble), Device(kCPU));
        CASE("scalar_to_tensor", list({show(t.dim()), show(t.item<double>())}));
        auto gen = globalContext().defaultGenerator(Device(kCPU));
        gen.set_current_seed(9);
        CASE("default_generator", show(gen.current_seed()));
    }
    {
        RecordFunction record(RecordScope::USER_SCOPE);
        record.before("label", 7);
        CASE("record_function", list({show(record.name()), show(record.seqNr()), sym("user_scope"), show(record.isActive())}));
    }
    return 0;
}
