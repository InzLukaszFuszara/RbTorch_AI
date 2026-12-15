// LibTorch CPU results for test/aten_rest_test.rb (batches 8 and 9 of stage 1.4).
// Each line holds a case name and the value in Ruby inspect notation.
#include <ATen/ATen.h>
#include <ATen/CPUGeneratorImpl.h>
#include <ATen/ExpandUtils.h>
#include <ATen/Parallel.h>
#include <ATen/WrapDimUtilsMulti.h>
#include <ATen/core/Range.h>
#include <ATen/TensorUtils.h>
#include <torch/csrc/autograd/generated/variable_factories.h>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace at;

std::string show(bool v) { return v ? "true" : "false"; }
std::string show(int64_t v) { return std::to_string(v); }
std::string show(int v) { return std::to_string(v); }
std::string show(uint32_t v) { return std::to_string(v); }
std::string show(double v) {
    std::ostringstream text;
    text << v;
    auto s = text.str();
    return s.find_first_of(".e") == std::string::npos ? s + ".0" : s;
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
std::string sym(const std::string& v) { return ":" + v; }
std::string show(IntArrayRef v) {
    std::string text = "[";
    for (size_t i = 0; i < v.size(); ++i) text += (i ? ", " : "") + std::to_string(v[i]);
    return text + "]";
}
std::string show(const std::vector<int64_t>& v) { return show(IntArrayRef(v)); }
std::string list(std::initializer_list<std::string> items) {
    std::string text = "[";
    size_t i = 0;
    for (const auto& item : items) text += (i++ ? ", " : "") + item;
    return text + "]";
}
std::string values(const Tensor& t) {
    auto flat = t.contiguous().to(kDouble).reshape({-1});
    std::string text = "[";
    for (int64_t i = 0; i < flat.numel(); ++i) text += (i ? ", " : "") + show(flat[i].item<double>());
    return text + "]";
}
template <class T>
std::string streamed(const T& value) {
    std::ostringstream text;
    text << value;
    return show(text.str());
}

#define CASE(n, expr) std::cout << n << '\t' << (expr) << '\n'

int main() {
    auto X = [] { return arange(6, kDouble).reshape({2, 3}); };
    {
        auto f = tensor({1.5f, 2.5f});
        CASE("tensor_float", list({values(f), sym("float32")}));
        auto s = tensor(static_cast<int16_t>(7));
        CASE("tensor_int16_scalar", list({show(s.dim()), show(s.item<int64_t>()), sym("int16")}));
        auto u = tensor(ArrayRef<uint8_t>({1, 2, 250}), TensorOptions().dtype(kDouble));
        CASE("tensor_uint8_options", values(u));
        CASE("tensor_complex_real", values(at::real(tensor({c10::complex<double>(1, 2)}))));
    }
    {
        auto t = arange(4, kDouble);
        t += 1;
        t *= 2;
        t -= ones({4}, kDouble);
        t /= 2;
        CASE("compound_ops", values(t));
        auto a = tensor({6, 5}, kLong), b = tensor({3, 1}, kLong);
        a &= b;
        auto c = tensor({6, 5}, kLong);
        c |= b;
        auto d = tensor({6, 5}, kLong);
        d ^= b;
        CASE("bit_ops", list({values(a), values(c), values(d)}));
        auto x = X();
        x.narrow(0, 0, 1) = 5;
        CASE("assign_values", values(x));
        Tensor y;
        y = X();
        CASE("assign_handle", show(y.sum().item<double>()));
    }
    {
        auto x = X();
        auto a = x.accessor<double, 2>();
        a[1][2] = 9;
        CASE("accessor", list({show(a[1][2]), show(a.sizes()), show(a.strides()), show(x.sum().item<double>())}));
        auto px = X();
        auto p = px.packed_accessor32<double, 2>();
        CASE("packed_transpose", show(p.transpose(0, 1)[2][1]));
    }
    {
        double data[6] = {1, 2, 3, 4, 5, 6};
        auto t = for_blob(data, {2, 2}).strides({1, 2}).storage_offset(1).options(kDouble).make_tensor();
        CASE("tensor_maker_strided", values(t));
        auto f = torch::from_blob(data, {3}, TensorOptions().dtype(kDouble).requires_grad(true));
        CASE("torch_from_blob", list({values(f.detach()), show(f.requires_grad())}));
    }
    {
        auto i = tensor({0, 2}, kLong).reshape({1, 2});
        auto v = tensor({1.0f, 2.0f});
        auto s = torch::sparse_coo_tensor(i, v, {3}, TensorOptions().requires_grad(true));
        CASE("torch_sparse_coo", list({values(s.to_dense().detach()), show(s.requires_grad())}));
        auto z = torch::_efficientzerotensor({2}, TensorOptions().dtype(kFloat).requires_grad(true));
        CASE("torch_zerotensor", list({show(z.requires_grad()), show(z._is_zerotensor())}));
        auto q = torch::_empty_affine_quantized({2}, TensorOptions().dtype(kQUInt8), 0.1, 0);
        CASE("torch_quantized", list({show(q.q_scale()), show(q.q_zero_point())}));
        auto c = torch::_to_copy(X(), TensorOptions().dtype(kFloat).requires_grad(true));
        CASE("torch_to_copy", list({sym("float32"), show(c.requires_grad())}));
    }
    {
        // The Tensor&& overloads are deleted; Ruby maps them to these const Tensor& overloads.
        auto a = ones({2, 3}), b = ones({3}), c = ones({2, 1});
        auto e = expand_inplace(a, b);
        auto o = expand_outplace(c, b);
        auto s = expand_size(b, IntArrayRef{2, 3});
        CASE("expand", list({show(e->sizes()), show(std::get<0>(o)->sizes()), show(s->sizes())}));
    }
    {
        Range r(0, 10);
        // at::operator<<(ostream&, const Range&) is not exported: format of aten/src/ATen/core/Range.cpp.
        auto text = [](const Range& x) { return show("Range[" + std::to_string(x.begin) + ", " + std::to_string(x.end) + "]"); };
        CASE("range", list({text(r), text(r / 3)}));
        auto t = tensor({1.0, 2.0});
        CASE("tensor_text", streamed(t));
        std::ostringstream printed;
        print(printed, t, 80);
        CASE("print", show(printed.str()));
        CASE("symint", list({show(symint::sizes<int64_t>(X())), show(symint::numel<int64_t>(X())),
                             show(symint::size<int64_t>(X(), 1)), show(symint::strides<int64_t>(X()))}));
    }
    {
        auto checked = check_intlist<2>({3}, "x", 1);
        CASE("check_intlist", show(std::vector<int64_t>(checked.begin(), checked.end())));
        std::vector<int64_t> dims = {-1, 0};
        wrap_all_dims(dims, 2);
        std::vector<int64_t> more = {-1, -3};
        maybe_wrap_dims(more, 3);
        int64_t raw[2] = {-2, 1};
        maybe_wrap_dims_n(raw, 2, 2);
        CASE("wrap_dims", list({show(dims), show(more), show(std::vector<int64_t>(raw, raw + 2))}));
        std::atomic<int64_t> sum{0};
        parallel_for(0, 100, 10, [&](int64_t b, int64_t e) { for (auto k = b; k < e; ++k) sum += k; });
        auto total = parallel_reduce(0, 100, 10, int64_t(0), [](int64_t b, int64_t e, int64_t acc) {
            for (auto k = b; k < e; ++k) acc += k;
            return acc;
        }, std::plus<int64_t>());
        CASE("parallel", list({show(sum.load()), show(total)}));
    }
    {
        auto gen = at::detail::createCPUGenerator(42);
        auto engine = gen.get<CPUGeneratorImpl>()->engine();
        CASE("mt19937", show(engine()));
        CASE("undefined_generator", show(Generator().defined()));
        auto geometry = inferExpandGeometry_dimvector(IntArrayRef{3, 1}, IntArrayRef{1, 1}, IntArrayRef{2, 3, 4});
        CASE("expand_geometry", list({show(IntArrayRef(geometry.sizes)), show(IntArrayRef(geometry.strides))}));
        CASE("sum_to", values(_sum_to(ones({2, 3}, kDouble), IntArrayRef{3})));
    }
    return 0;
}
