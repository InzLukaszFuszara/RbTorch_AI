// LibTorch CPU results for test/ext_api_test.rb (stage 1.9, extensions: enumtype, ExpandingArray,
// variadic counters, SchemaInfo, pickle, c10d stores/ReduceOp/utilities, AOTInductor handles).
// Each line holds a case name and the value in Ruby inspect notation; errors are given as
// [:error, "first non-empty line of the message"]. The output is kept in audit/ext-reference.tsv.
//
// Build: c++ -std=c++20 -O1 -I$LIBTORCH/include -I$LIBTORCH/include/torch/csrc/api/include \
//   tools/ext_reference.cpp -L$LIBTORCH/lib -Wl,-rpath,$LIBTORCH/lib -ltorch_cpu -lc10 \
//   -o /tmp/ext_reference && /tmp/ext_reference > audit/ext-reference.tsv
#include <torch/csrc/distributed/c10d/HashStore.hpp>
#include <torch/csrc/distributed/c10d/PrefixStore.hpp>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <torch/csrc/distributed/c10d/Types.hpp>
#include <torch/csrc/distributed/c10d/Utils.hpp>
#include <torch/csrc/inductor/aoti_runtime/utils.h>
#include <torch/csrc/inductor/aoti_torch/utils.h>
#include <torch/csrc/stable/device.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/csrc/utils/schema_info.h>
#include <torch/csrc/utils/variadic.h>
#include <torch/enum.h>
#include <torch/expanding_array.h>
#include <torch/serialize.h>
#include <torch/torch.h>
#include <charconv>
#include <cstdio>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using at::Tensor;

std::string show(bool v) { return v ? "true" : "false"; }
std::string show(int64_t v) { return std::to_string(v); }
std::string show(int v) { return std::to_string(v); }
std::string show(size_t v) { return std::to_string(v); }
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

template<class T> std::string shown(const T& v) {
    std::ostringstream out;
    out << v;
    return show(out.str());
}
std::string bytes(const std::vector<uint8_t>& v) { return show(std::string(v.begin(), v.end())); }
// Ruby Array of the IValue list [1, 2.5, "x"].
std::string show(const c10::IValue& v) {
    std::vector<std::string> items;
    for (const auto& item : v.toList()) {
        auto e = item.get();
        if (e.isInt()) items.push_back(show(e.toInt()));
        else if (e.isDouble()) items.push_back(show(e.toDouble()));
        else items.push_back(show(e.toStringRef()));
    }
    return list(items);
}

int main() {
    namespace E = torch::enumtype;
    const char* schema = "aten::add_.Tensor(Tensor(a!) self, Tensor other, *, Scalar alpha=1) -> Tensor(a!)";
    emit("enum_names", [] {
        return list({show(torch::enumtype::get_enum_name(std::variant<E::kSum>(E::kSum{}))), show(E::_compute_enum_name{}(E::kRNN_TANH{})),
                     show(torch::enumtype::get_enum_name(std::variant<E::kBilinear>(E::kBilinear{})))});
    });
    emit("enum_reduction", [] {
        using R = std::variant<E::kNone, E::kMean, E::kSum>;
        return list({show(static_cast<int64_t>(E::reduction_get_enum(R(E::kNone{})))),
                     show(static_cast<int64_t>(E::reduction_get_enum(R(E::kMean{})))),
                     show(static_cast<int64_t>(E::reduction_get_enum(R(E::kSum{}))))});
    });
    emit("expanding_array", [] {
        torch::ExpandingArray<2> a(3);
        return list({show(std::vector<int64_t>(a->begin(), a->end())), show(a.size()), shown(a)});
    });
    emit("expanding_optional", [] {
        torch::ExpandingArrayWithOptionalElem<3> a({1, std::nullopt, 2});
        std::vector<std::optional<int64_t>> v(a->begin(), a->end());
        return list({show(v), shown(a)});
    });
    emit("count_tensors", [] {
        return show(torch::count_tensors(torch::ones({1}), std::vector<Tensor>{torch::ones({1}), torch::ones({2})}));
    });
    emit("schema_info", [&] {
        torch::utils::SchemaInfo info(torch::jit::parseSchema(schema));
        return list({show(info.is_mutable()), show(info.is_mutable("other")), show(info.is_mutable("self")),
                     show(info.has_argument("alpha")), show(info.is_nondeterministic())});
    });
    emit("pickle", [] {
        c10::impl::GenericList items(c10::AnyType::get());
        items.push_back(c10::IValue(1));
        items.push_back(c10::IValue(2.5));
        items.push_back(c10::IValue("x"));
        c10::IValue value(items);
        auto data = torch::pickle_save(value);
        return list({show(data.size()), show(torch::pickle_load(data))});
    });
    emit("hash_store", [] {
        auto store = c10::make_intrusive<c10d::HashStore>();
        store->set("a", std::vector<uint8_t>{'x', 'y'});
        auto get = [&](const std::string& k) { return bytes(store->get(k)); };
        std::vector<std::string> out{get("a")};
        out.push_back(show(store->add("n", 5)));
        out.push_back(show(store->add("n", 2)));
        out.push_back(show(store->check({"a", "b"})));
        out.push_back(show(store->getNumKeys()));
        out.push_back(bytes(store->compareSet("a", std::vector<uint8_t>{'x', 'y'}, std::vector<uint8_t>{'z'})));
        out.push_back(get("a"));
        out.push_back(show(store->deleteKey("a")));
        out.push_back(show(store->getNumKeys()));
        return list(out);
    });
    emit("prefix_store", [] {
        auto base = c10::make_intrusive<c10d::HashStore>();
        c10d::PrefixStore prefixed("p", base);
        prefixed.set("k", std::vector<uint8_t>{'v'});
        return list({bytes(base->get("p/k")), bytes(prefixed.get("k")), show(prefixed.check({"k"})),
                     show(base->check({"k"}))});
    });
    emit("store_missing_key", [] {
        c10d::HashStore store;
        store.setTimeout(std::chrono::milliseconds(1));
        return bytes(store.get("none"));
    });
    emit("reduce_op", [] {
        c10d::ReduceOp max(c10d::ReduceOp::MAX), avg(c10d::ReduceOp::AVG);
        return list({show(static_cast<int64_t>(max.op_)), show(static_cast<int64_t>(avg.op_)),
                     show(max == c10d::ReduceOp(c10d::ReduceOp::MAX))});
    });
    emit("split", [] { return show(c10d::split(',', "a,b,c")); });
    emit("lengths_and_offsets", [] {
        std::vector<int64_t> lengths(2), offsets(2);
        auto total = c10d::computeLengthsAndOffsets(std::vector<int64_t>{}, torch::ones({4, 2}), &lengths, &offsets);
        return list({show(total), show(lengths), show(offsets)});
    });
    emit("assert_non_empty", [] {
        c10d::assertNonEmpty([](const std::string& m) { TORCH_CHECK(false, m); }, std::vector<Tensor>{});
        return nil();
    });
    emit("aoti_handle", [] {
        torch::aot_inductor::RAIIAtenTensorHandle h(
            torch::aot_inductor::new_tensor_handle(torch::arange(6, torch::kFloat32).reshape({2, 3})));
        std::vector<int64_t> sizes(h.sizes(), h.sizes() + 2), strides(h.strides(), h.strides() + 2);
        return list({show(sizes), show(strides)});
    });
    // Declarations added in LibTorch 2.15 (stage 2.6).
    emit("store_list_keys", [] {
        c10d::HashStore store;
        store.set("b", std::vector<uint8_t>{'1'});
        store.set("a", std::vector<uint8_t>{'2'});
        auto keys = store.listKeys();
        std::sort(keys.begin(), keys.end());
        return show(keys);
    });
    emit("pre_mul_sum", [] {
        auto op = c10d::makePreMulSum(0.5);
        auto& s = static_cast<c10d::PreMulSumSupplement&>(*op.supplement_);
        return list({show(static_cast<int64_t>(op.op_)), show(s.double_factor)});
    });
    emit("complex_view_as_real", [] {
        std::vector<std::string> out;
        for (int i = 0; i < static_cast<int>(c10d::ReduceOp::PREMUL_SUM); ++i)
            out.push_back(show(c10d::isComplexViewAsRealAllowed(c10d::ReduceOp(static_cast<c10d::ReduceOp::RedOpType>(i)))));
        return list(out);
    });
    emit("assert_root_rank", [] {
        c10d::assertRootRank([](const std::string& m) { TORCH_CHECK(false, m); }, 2, 2);
        return nil();
    });
    emit("group_support", [] {
        auto group = c10::make_intrusive<c10d::ProcessGroup>(0, 1);
        return list({show(group->supportsWindow()), show(group->supportsReconfigure())});
    });
    emit("stable_device", [] {
        torch::stable::Device d("cuda:1"), cpu(c10::DeviceType::CPU);
        std::vector<std::string> out{show(static_cast<int64_t>(d.index())), show(d.is_cuda()), show(cpu.has_index()),
                                     show(static_cast<int64_t>(cpu.index())), show(d == cpu)};
        d.set_index(3);
        out.push_back(show(static_cast<int64_t>(d.index())));
        return list(out);
    });
    emit("stable_tensor", [] {
        torch::stable::Tensor t(torch::aot_inductor::new_tensor_handle(torch::arange(6, torch::kFloat32).reshape({2, 3}).select(1, 1)));
        auto sizes = t.sizes(), strides = t.strides();
        return list({show(std::vector<int64_t>(sizes.begin(), sizes.end())), show(std::vector<int64_t>(strides.begin(), strides.end())),
                     show(static_cast<int64_t>(t.storage_offset())),
                     show(static_cast<int64_t>(t.element_size()))});
    });
}
