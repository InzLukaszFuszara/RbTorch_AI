// LibTorch CPU results for test/jit_api_test.rb (stage 1.8, TorchScript and serialization).
// Each line holds a case name and the value in Ruby inspect notation; errors are given as
// [:error, "first non-empty line of the message"]. The output is kept in audit/jit-reference.tsv.
// Archives exchanged with Ruby are in test/fixtures/jit: the program writes cpp_module.pt and
// reads ruby_module.pt, which Ruby writes first:
//   ruby -I<build> -Ilib -rrbtorch_ai -e 'require_relative "test/jit_api_cases"; JitApiCases.write_fixture'
//
// Build: c++ -std=c++20 -O1 -I$LIBTORCH/include -I$LIBTORCH/include/torch/csrc/api/include \
//   tools/jit_reference.cpp -L$LIBTORCH/lib -Wl,-rpath,$LIBTORCH/lib -ltorch_cpu -lc10 \
//   -o /tmp/jit_reference && /tmp/jit_reference test/fixtures/jit > audit/jit-reference.tsv
#include <torch/csrc/jit/frontend/error_report.h>
#include <torch/csrc/jit/frontend/sugared_value.h>
#include <torch/csrc/jit/frontend/tracer.h>
#include <torch/csrc/jit/passes/freeze_module.h>
#include <torch/csrc/jit/serialization/import.h>
#include <torch/csrc/jit/serialization/pickle.h>
#include <torch/csrc/jit/frontend/function_schema_parser.h>
#include <torch/jit.h>
#include <torch/script.h>
#include <charconv>
#include <cstdio>
#include <functional>
#include <iostream>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

using at::Tensor;
namespace tj = torch::jit;

std::string show(bool v) { return v ? "true" : "false"; }
std::string show(int64_t v) { return std::to_string(v); }
std::string show(int v) { return std::to_string(v); }
std::string show(size_t v) { return std::to_string(v); }
std::string show(unsigned v) { return std::to_string(v); }
// Float#inspect: shortest digits; fixed notation for decimal exponents -4..14.
std::string show(double v) {
    if (std::isnan(v)) return "NaN";
    if (std::isinf(v)) return v > 0 ? "Infinity" : "-Infinity";
    char buffer[64];
    auto end = std::to_chars(buffer, buffer + sizeof(buffer), v, std::chars_format::scientific).ptr;
    std::string s(buffer, end), sign;
    if (s[0] == '-') sign = "-", s = s.substr(1);
    auto e = s.find('e');
    int exponent = std::stoi(s.substr(e + 1));
    std::string digits = s.substr(0, 1) + (e > 1 ? s.substr(2, e - 2) : "");
    if (exponent < -4 || exponent > 14) {
        std::string mantissa = digits.substr(0, 1) + "." + (digits.size() > 1 ? digits.substr(1) : "0");
        char exp[8];
        std::snprintf(exp, sizeof(exp), "e%c%02d", exponent < 0 ? '-' : '+', std::abs(exponent));
        return sign + mantissa + exp;
    }
    if (exponent < 0) return sign + "0." + std::string(-exponent - 1, '0') + digits;
    if (static_cast<int>(digits.size()) <= exponent + 1)
        return sign + digits + std::string(exponent + 1 - digits.size(), '0') + ".0";
    return sign + digits.substr(0, exponent + 1) + "." + digits.substr(exponent + 1);
}
std::string show(const std::string& v) {
    std::string text = "\"";
    for (char c : v) {
        if (c == '\n') text += "\\n";
        else if (c == '"' || c == '\\') text += std::string("\\") + c;
        else text += c;
    }
    return text + "\"";
}
std::string show(const char* v) { return show(std::string(v)); }
std::string sym(const std::string& v) { return ":" + v; }
std::string nil() { return "nil"; }
std::string list(const std::vector<std::string>& items) {
    std::string text = "[";
    for (size_t i = 0; i < items.size(); ++i) text += (i ? ", " : "") + items[i];
    return text + "]";
}
// Values of a tensor as a flat Array of Floats, nil for an undefined tensor.
std::string show(const Tensor& t) {
    if (!t.defined()) return nil();
    auto flat = t.detach().to(at::kDouble).contiguous().reshape({-1});
    std::vector<std::string> items;
    for (int64_t i = 0; i < flat.numel(); ++i) items.push_back(show(flat[i].item<double>()));
    return list(items);
}
template<class T> std::string show(const std::vector<T>& v);
template<class T> std::string show(const std::deque<T>& v);
template<class T> std::string show(const std::optional<T>& v) { return v ? show(*v) : nil(); }
template<class T> std::string show(const std::vector<T>& v) {
    std::vector<std::string> items;
    for (const auto& item : v) items.push_back(show(item));
    return list(items);
}
template<class T> std::string show(const std::deque<T>& v) { return show(std::vector<T>(v.begin(), v.end())); }

// First non-empty line of the message (ErrorReport starts with an empty line), stripped.
std::string error_line(const std::string& what) {
    size_t pos = 0;
    while (pos < what.size()) {
        auto end = what.find('\n', pos);
        if (end == std::string::npos) end = what.size();
        auto line = what.substr(pos, end - pos);
        auto first = line.find_first_not_of(" \t\r");
        if (first != std::string::npos) {
            auto last = line.find_last_not_of(" \t\r");
            return list({sym("error"), show(line.substr(first, last - first + 1))});
        }
        pos = end + 1;
    }
    return list({sym("error"), nil()});
}

template<class F>
std::string guarded(F f) {
    try {
        return f();
    } catch (const c10::Error& e) {
        return error_line(e.what_without_backtrace());
    } catch (const std::exception& e) {
        return error_line(e.what());
    }
}

void emit(const std::string& name, const std::function<std::string()>& f) {
    std::cout << name << "\t" << guarded(f) << "\n";
}

// Same source and members as JitApiCases.build in test/jit_api_cases.rb.
const char* SOURCE = R"(def forward(self, x: Tensor, bias: float = 0.0) -> Tensor:
    return x * self.w + self.b + bias

def twice(self, x: Tensor) -> Tuple[Tensor, int]:
    return (x * 2, self.scale)
)";
const char* FUNCTIONS = R"(def mul_add(a: int, b: int) -> int:
    return a * b + 1

def total(xs: List[float]) -> float:
    s = 0.0
    for x in xs:
        s += x
    return s
)";

tj::Module build() {
    tj::Module m("Net");
    m.register_parameter("w", torch::tensor({1.0, -2.0}, torch::kDouble), false);
    m.register_buffer("b", torch::tensor({0.5, 0.25}, torch::kDouble));
    m.register_attribute("scale", c10::IntType::get(), 3);
    m.register_attribute("training", c10::BoolType::get(), true);
    m.define(SOURCE);
    return m;
}
Tensor input() { return torch::tensor({1.0, 2.0}, torch::kDouble); }

std::string show(const c10::IValue& v) {
    if (v.isTensor()) return show(v.toTensor());
    if (v.isInt()) return show(v.toInt());
    if (v.isDouble()) return show(v.toDouble());
    if (v.isBool()) return show(v.toBool());
    if (v.isString()) return show(v.toStringRef());
    if (v.isNone()) return nil();
    if (v.isTuple()) {
        std::vector<std::string> items;
        for (const auto& e : v.toTupleRef().elements()) items.push_back(show(e));
        return list(items);
    }
    if (v.isList()) {
        std::vector<std::string> items;
        for (const auto& e : v.toListRef()) items.push_back(show(e));
        return list(items);
    }
    if (v.isGenericDict()) {
        std::vector<std::string> items;
        for (const auto& e : v.toGenericDict()) items.push_back(list({show(e.key()), show(e.value())}));
        return list(items);
    }
    return show(v.tagKind());
}

// FNV-1a (64 bits), as JitApiCases.fnv.
uint64_t fnv_value(const std::string& bytes) {
    uint64_t hash = 0xcbf29ce484222325ULL;
    for (unsigned char c : bytes) hash = (hash ^ c) * 0x100000001b3ULL;
    return hash;
}
// Stored ZIP records [name, size, fnv] without the random serialization_id, as JitApiCases.records.
std::string records(const std::string& bytes) {
    auto u16 = [&](size_t at) { return size_t(uint8_t(bytes[at])) | size_t(uint8_t(bytes[at + 1])) << 8; };
    auto u32 = [&](size_t at) { return u16(at) | u16(at + 2) << 16; };
    std::vector<std::string> out;
    size_t offset = 0;
    while (offset + 4 <= bytes.size() && bytes.compare(offset, 4, "PK\x03\x04") == 0) {
        size_t size = u32(offset + 18), name_length = u16(offset + 26), extra_length = u16(offset + 28);
        auto name = bytes.substr(offset + 30, name_length);
        auto data = bytes.substr(offset + 30 + name_length + extra_length, size);
        if (name.size() < 16 || name.compare(name.size() - 16, 16, "serialization_id") != 0)
            out.push_back(list({show(name), show(size), std::to_string(fnv_value(data))}));
        offset += 30 + name_length + extra_length + size;
    }
    return list(out);
}
std::string records(const std::vector<char>& bytes) { return records(std::string(bytes.begin(), bytes.end())); }

template<class L>
std::string named_values(const L& items) {
    std::vector<std::string> out;
    for (const auto& item : items) out.push_back(list({show(item.name), show(item.value)}));
    return list(out);
}

std::string summary(tj::Module m, tj::ExtraFilesMap& files) {
    return list({show(m.forward({input()}).toTensor()), show(m.forward({input()}, {{"bias", 1.5}}).toTensor()),
                 show(m.get_method("twice")({input()})), named_values(m.named_parameters()), show(files["meta.txt"])});
}
std::string loaded(const std::string& path) {
    tj::ExtraFilesMap files{{"meta.txt", ""}};
    auto m = tj::load(path, std::nullopt, files);
    return summary(m, files);
}
std::string unmangled(const std::string& text) { return std::regex_replace(text, std::regex("___torch_mangle_\\d+\\."), ""); }
template<class T> std::string str(const T& value) {
    std::ostringstream out;
    out << value;
    return out.str();
}

int main(int argc, char** argv) {
    std::string dir = argc > 1 ? argv[1] : "test/fixtures/jit";
    build().save(dir + "/cpp_module.pt", {{"meta.txt", "from C++"}});
    emit("forward", [] { return show(build().forward({input()}).toTensor()); });
    emit("forward_kwargs", [] { return show(build().forward({input()}, {{"bias", 1.5}}).toTensor()); });
    emit("forward_too_many", [] { return show(build().forward({input(), 1.0, 2.0})); });
    emit("forward_unknown_kwarg", [] { return show(build().forward({input()}, {{"gain", 2.0}})); });
    emit("method_twice", [] { return show(build().get_method("twice")({input()})); });
    emit("missing_method", [] { build().get_method("nope"); return nil(); });
    emit("parameters", [] { return named_values(build().named_parameters()); });
    emit("buffers", [] { return named_values(build().named_buffers()); });
    emit("attributes", [] {
        std::vector<std::string> items;
        for (const auto& a : build().named_attributes(false))
            if (!a.value.isTensor()) items.push_back(list({show(a.name), show(a.value)}));
        return list(items);
    });
    emit("graph_forward", [] { return show(str(*build().get_method("forward").graph())); });
    emit("schema_twice", [] { return show(str(build().get_method("twice").function().getSchema())); });
    emit("save_records", [] {
        std::ostringstream out;
        build().save(out, {{"meta.txt", "x"}});
        return records(out.str());
    });
    emit("load_cpp_archive", [&] { return loaded(dir + "/cpp_module.pt"); });
    emit("cpp_loads_ruby", [&] { return loaded(dir + "/ruby_module.pt"); });
    emit("load_missing", [] { tj::load("/nonexistent/rbtorch_ai_model.pt"); return nil(); });
    emit("load_garbage", [] {
        std::istringstream in("not a zip archive");
        tj::load(in);
        return nil();
    });
    emit("eval_mode", [] {
        auto m = build();
        m.eval();
        auto first = m.is_training();
        m.train();
        return list({show(first), show(m.is_training())});
    });
    emit("compile_mul_add", [] { return show(torch::jit::compile(FUNCTIONS)->get_function("mul_add")({6, 2})); });
    emit("compile_total", [] {
        return show(torch::jit::compile(FUNCTIONS)->get_function("total")({c10::List<double>({0.5, 1.25, 2.0})}));
    });
    emit("compile_error", [] { torch::jit::compile("def f(x: int) -> int:\n    return y\n"); return nil(); });
    // A Ruby IValue handle holds one more reference, so the Pickler memoizes the container
    // (use_count > 1); the reference keeps a second reference too.
    emit("pickle", [] {
        c10::IValue value(c10::List<int64_t>({1, 2, 3}));
        auto held = value;
        std::vector<std::string> bytes;
        for (unsigned char c : tj::pickle(value)) bytes.push_back(std::to_string(c));
        return list(bytes);
    });
    emit("pickle_save_records", [] {
        c10::Dict<std::string, c10::List<double>> d;
        d.insert("k", c10::List<double>({1.5, 2.5}));
        c10::IValue value(d);
        auto held = value;
        return records(tj::pickle_save(value));
    });
    emit("pickle_round_trip", [] {
        c10::Dict<std::string, double> d;
        d.insert("a", 1.5);
        d.insert("b", 2.5);
        return show(tj::pickle_load(tj::pickle_save(c10::IValue(d))));
    });
    emit("trace", [] {
        auto result = tj::tracer::trace(
            {input()}, [](tj::Stack inputs) -> tj::Stack { return {inputs[0].toTensor() * 2 + 1}; },
            [](const at::Tensor&) { return std::string(); }, true, false);
        std::vector<std::string> outs;
        for (const auto& v : result.second) outs.push_back(show(v));
        return list({show(str(*result.first->graph)), list(outs)});
    });
    emit("compile_graph", [] {
        auto cu = torch::jit::compile(FUNCTIONS);
        return show(str(*tj::toGraphFunction(cu->get_function("mul_add")).graph()));
    });
    emit("parse_schema", [] { return show(str(torch::jit::parseSchema("my::op(Tensor a, int b=1, *, float? c=None) -> Tensor[]"))); });
    emit("module_children", [] {
        tj::Module parent("Parent");
        parent.register_module("child", build());
        std::vector<std::string> names;
        for (const auto& m : parent.named_modules()) names.push_back(show(m.name));
        return list({list(names), show(parent.modules().size() - 1), show(parent.parameters().size()),
                     show(*parent.parameters().begin())});
    });
    emit("freeze_graph", [] {
        auto m = build();
        m.eval();
        return show(unmangled(str(*tj::freeze(m).get_method("forward").graph())));
    });
    emit("num_nodes", [] {
        auto cu = torch::jit::compile(FUNCTIONS);
        return show(tj::toGraphFunction(cu->get_function("mul_add")).graph()->numNodes());
    });
    emit("input_independent_plan", [] {
        auto cu = torch::jit::compile(FUNCTIONS);
        tj::GraphExecutor executor(tj::toGraphFunction(cu->get_function("mul_add")).graph(), "mul_add");
        const auto& plan = executor.getInputIndependentPlan();
        tj::Stack stack{6, 2};
        tj::InterpreterState(plan.code).run(stack);
        return list({show(str(*plan.graph)), show(stack.at(0).toInt()), show(&plan == &executor.getInputIndependentPlan())});
    });
    emit("pop_types", [] {
        tj::Stack stack{true, 2, 1.5, "x"};
        auto [i, d, s] = tj::pop<int64_t, double, std::string>(stack);
        auto [last] = tj::pop<bool>(&stack);
        return list({show(i), show(d), show(s), show(last), show(stack.size())});
    });
    emit("error_calls", [] {
        tj::SourceRange first(std::make_shared<tj::Source>("a = b\n"), 0, 1);
        tj::SourceRange second(first.source(), 4, 5);
        tj::ErrorReport::Calls calls;
        auto before = calls.empty();
        calls.push_back({"f", first});
        calls.push_back({"g", first});
        calls.update_pending_range(second);
        std::vector<std::string> seen;
        for (const auto& call : calls.get_stack())
            seen.push_back(list({show(call.fn_name), show(call.caller_range.start()), show(call.caller_range.end())}));
        calls.pop_back();
        return list({show(before), list(seen), show(calls.get_stack().size()), show(calls.empty())});
    });
    emit("torch_check", [] {
        auto cu = torch::jit::compile(FUNCTIONS);
        auto& fn = tj::toGraphFunction(cu->get_function("mul_add"));
        auto graph = fn.graph();
        tj::SourceRange range(std::make_shared<tj::Source>("check"), 0, 5);
        tj::TorchCheckValue check;
        tj::NamedValue cond(range, "", graph->insertConstant(true)), message(range, "", graph->insertConstant("bad"));
        check.call(range, fn, {cond, message}, {}, 1);
        auto text = str(*graph);
        return list({show(check.kind()), show(text), guarded([&] { check.call(range, fn, {}, {}, 1); return nil(); })});
    });
    emit("object_loader_version", [] {
        auto cu = std::make_shared<tj::CompilationUnit>();
        auto type = c10::ClassType::create("__torch__.Pair", cu);
        type->addAttribute("a", c10::IntType::get());
        type->addAttribute("b", c10::IntType::get());
        cu->register_type(type);
        c10::Dict<std::string, int64_t> state;
        state.insert("b", 5);
        state.insert("a", 4);
        auto object = tj::ObjLoaderFuncWithVersion(c10::StrongTypePtr(cu, type), state, 3);
        return list({show(object->getAttr("a").toInt()), show(object->getAttr("b").toInt())});
    });
}
