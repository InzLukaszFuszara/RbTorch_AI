// LibTorch CPU results for test/autograd_api_test.rb (stage 1.5, autograd).
// Each line holds a case name and the value in Ruby inspect notation; errors are given as
// [:error, "first line of the message"]. The output is kept in audit/autograd-reference.tsv.
//
// Build: c++ -std=c++20 -I$LIBTORCH/include -I$LIBTORCH/include/torch/csrc/api/include \
//   tools/autograd_reference.cpp -L$LIBTORCH/lib -Wl,-rpath,$LIBTORCH/lib -ltorch_cpu -lc10 \
//   -o /tmp/autograd_reference && /tmp/autograd_reference > audit/autograd-reference.tsv
#include <ATen/ATen.h>
#include <torch/csrc/autograd/anomaly_mode.h>
#include <torch/csrc/autograd/autograd.h>
#include <torch/csrc/autograd/autograd_not_implemented_fallback.h>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/csrc/autograd/edge.h>
#include <torch/csrc/autograd/forward_grad.h>
#include <torch/csrc/autograd/function.h>
#include <torch/csrc/autograd/function_hook.h>
#include <torch/csrc/autograd/functions/utils.h>
#include <torch/csrc/autograd/graph_task.h>
#include <torch/csrc/autograd/input_buffer.h>
#include <torch/csrc/autograd/input_metadata.h>
#include <torch/csrc/autograd/saved_variable.h>
#include <torch/csrc/autograd/saved_variable_hooks.h>
#include <torch/csrc/autograd/variable.h>
#include <charconv>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace torch::autograd;
using at::Tensor;

std::string show(bool v) { return v ? "true" : "false"; }
std::string show(int64_t v) { return std::to_string(v); }
std::string show(int v) { return std::to_string(v); }
std::string show(size_t v) { return std::to_string(v); }
std::string show(uint32_t v) { return std::to_string(v); }
std::string show(double v) {
    char buffer[64];
    auto end = std::to_chars(buffer, buffer + sizeof(buffer), v).ptr;  // shortest form, like Float#inspect
    std::string s(buffer, end);
    if (s == "inf") return "Infinity";
    if (s == "nan" || s == "-nan") return "NaN";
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
std::string show(const char* v) { return show(std::string(v)); }
std::string sym(const std::string& v) { return ":" + v; }
std::string nil() { return "nil"; }
std::string list(const std::vector<std::string>& items) {
    std::string text = "[";
    for (size_t i = 0; i < items.size(); ++i) text += (i ? ", " : "") + items[i];
    return text + "]";
}
// Values of a tensor as a flat Array of Floats, nil for an undefined tensor.
std::string values(const Tensor& t) {
    if (!t.defined()) return nil();
    auto flat = t.detach().to(at::kDouble).contiguous().reshape({-1});
    std::vector<std::string> items;
    for (int64_t i = 0; i < flat.numel(); ++i) items.push_back(show(flat[i].item<double>()));
    return list(items);
}
std::string error_line(const std::string& what) {
    auto line = what.substr(0, what.find('\n'));
    return list({sym("error"), show(line)});
}

template <class F>
std::string guarded(F f) {
    try {
        return f();
    } catch (const c10::Error& e) {
        return error_line(e.what_without_backtrace());
    } catch (const std::exception& e) {
        return error_line(e.what());
    }
}

Tensor leaf(std::vector<double> data) {
    return at::tensor(data, at::kDouble).requires_grad_();
}
Tensor scalar(double v) { return at::full({}, v, at::kDouble).requires_grad_(); }

// Custom functions mirrored by the Ruby classes in test/autograd_api_test.rb.
struct Square : public Function<Square> {
    static Tensor forward(AutogradContext* ctx, Tensor x) {
        ctx->save_for_backward({x});
        return x * x;
    }
    static variable_list backward(AutogradContext* ctx, variable_list grads) {
        auto x = ctx->get_saved_variables()[0];
        return {grads[0] * 2 * x};
    }
};
struct MulPair : public Function<MulPair> {
    static Tensor forward(AutogradContext* ctx, Tensor a, Tensor b) {
        ctx->save_for_backward({a, b});
        ctx->saved_data["needs"] = std::vector<bool>{ctx->needs_input_grad(0), ctx->needs_input_grad(1)};
        return a * b;
    }
    static variable_list backward(AutogradContext* ctx, variable_list grads) {
        auto saved = ctx->get_saved_variables();
        return {ctx->needs_input_grad(0) ? grads[0] * saved[1] : Tensor(),
                ctx->needs_input_grad(1) ? grads[0] * saved[0] : Tensor()};
    }
};
struct DoubleInPlace : public Function<DoubleInPlace> {
    static Tensor forward(AutogradContext* ctx, Tensor x) {
        x.mul_(2);
        ctx->mark_dirty({x});
        return x;
    }
    static variable_list backward(AutogradContext*, variable_list grads) { return {grads[0] * 2}; }
};
struct ArgMax : public Function<ArgMax> {
    static variable_list forward(AutogradContext* ctx, Tensor x) {
        auto index = x.argmax();
        ctx->mark_non_differentiable({index});
        ctx->save_for_backward({at::one_hot(index, x.numel()).to(x.scalar_type())});
        return {x.max(), index};
    }
    static variable_list backward(AutogradContext* ctx, variable_list grads) {
        return {grads[0] * ctx->get_saved_variables()[0]};
    }
};
std::vector<bool> materialized_seen;
struct Split : public Function<Split> {
    static variable_list forward(AutogradContext* ctx, Tensor x, bool materialize) {
        ctx->set_materialize_grads(materialize);
        return {x * 1, x * 2};
    }
    static variable_list backward(AutogradContext*, variable_list grads) {
        materialized_seen = {grads[0].defined(), grads[1].defined()};
        auto g = grads[0].clone();
        if (grads[1].defined()) g = g + grads[1] * 2;
        return {g, Tensor()};
    }
};
struct Failing : public Function<Failing> {
    static Tensor forward(AutogradContext*, Tensor x) { return x * 1; }
    static variable_list backward(AutogradContext*, variable_list) {
        TORCH_CHECK(false, "backward failed");
    }
};
std::string dtype_name(std::optional<at::ScalarType> type) {
    if (!type) return nil();
    TORCH_CHECK(*type == at::kDouble || *type == at::kFloat);
    return sym(*type == at::kDouble ? "float64" : "float32");
}
// Adds its gradient to the buffer of the input in place and returns no gradient.
std::string direct_seen;
struct DirectAdd : public Function<DirectAdd> {
    static variable_list forward(AutogradContext*, Tensor x) { return {x * 5}; }
    static variable_list backward(AutogradContext*, variable_list grads) {
        auto buffer = get_current_input_grad_buffers(get_current_node().get())[0];
        direct_seen = values(buffer);
        buffer.add_(grads[0] * 5);
        return {Tensor()};
    }
};

struct Pack : public SavedVariableHooks {
    Tensor stored;
    void call_pack_hook(const at::Tensor& t) override { stored = t * 2; }
    at::Tensor call_unpack_hook() override { return stored / 2 + 1; }
};

int main() {
    std::vector<std::pair<std::string, std::function<std::string()>>> cases;
    auto add = [&](const std::string& name, std::function<std::string()> f) { cases.emplace_back(name, f); };

    add("higher_order", [] {
        auto x = scalar(3);
        auto y = x.pow(3);
        auto g1 = grad({y}, {x}, {}, std::nullopt, true)[0];
        auto g2 = grad({g1}, {x}, {}, std::nullopt, true)[0];
        auto g3 = grad({g2}, {x})[0];
        return list({values(g1), values(g2), values(g3), show(g1.requires_grad()), show(g3.requires_grad())});
    });
    add("accumulate", [] {
        auto x = scalar(3);
        auto y = x * x;
        backward({y}, {}, true);
        auto first = values(x.grad());
        backward({y});
        return list({first, values(x.grad())});
    });
    add("backward_twice", [] {
        auto x = scalar(3);
        auto y = x.exp();
        backward({y});
        return guarded([&] { backward({y}); return nil(); });
    });
    add("unused_allowed", [] {
        auto x = scalar(3), other = scalar(1);
        auto grads = grad({x * x}, {x, other}, {}, std::nullopt, false, true);
        return list({values(grads[0]), values(grads[1])});
    });
    add("unused_error", [] {
        auto x = scalar(3), other = scalar(1);
        return guarded([&] { grad({x * x}, {other}); return nil(); });
    });
    add("implicit_grad", [] {
        auto x = leaf({1, 2});
        return guarded([&] { backward({x * x}); return nil(); });
    });
    add("explicit_grad", [] {
        auto x = leaf({1, 2});
        backward({x * x}, {at::tensor({3.0, 5.0}, at::kDouble)});
        return values(x.grad());
    });
    add("inputs_subset", [] {
        auto a = scalar(2), b = scalar(5);
        backward({a * b}, {}, std::nullopt, false, {b});
        return list({values(a.grad()), values(b.grad())});
    });
    add("leaf_inplace", [] {
        auto x = leaf({1, 2});
        return guarded([&] { x.add_(1); return nil(); });
    });
    add("version_counter", [] {
        auto a = leaf({1, 2});
        auto b = a * 2;
        auto c = b.sin();
        b.add_(1);
        return guarded([&] { backward({c.sum()}); return nil(); });
    });
    add("integer_requires_grad", [] {
        auto x = at::ones({2}, at::kLong);
        return guarded([&] { x.requires_grad_(); return nil(); });
    });
    add("graph_state", [] {
        auto x = leaf({1, 2});
        auto y = (x * x).sum();
        auto node = y.grad_fn();
        auto edge = node->next_edge(0);
        auto acc = edge.function->next_edge(0).function;
        return list({show(node->name()), show(node->num_inputs()), show(node->num_outputs()),
                     show(edge.function->name()), show(edge.input_nr), show(acc->name()),
                     show(x.is_leaf()), show(y.is_leaf()), show(y.requires_grad()),
                     show(x.grad_fn() == nullptr), show(y.output_nr())});
    });
    add("retain_grad", [] {
        auto x = leaf({1, 2});
        auto h = x * 3;
        h.retain_grad();
        backward({(h * h).sum()});
        return list({values(h.grad()), values(x.grad()), show(h.retains_grad())});
    });
    add("hook_scale", [] {
        auto x = scalar(3);
        x.register_hook([](Tensor g) { return g * 2; });
        backward({x * x});
        return values(x.grad());
    });
    add("hook_removed", [] {
        auto x = scalar(3);
        int calls = 0;
        auto first = x.register_hook([&](Tensor g) { ++calls; return g * 10; });
        x.register_hook([](Tensor g) { return g + 1; });
        x.remove_hook(first);
        backward({x * x});
        return list({values(x.grad()), show(calls)});
    });
    add("hook_order", [] {
        auto x = scalar(1);
        std::vector<std::string> seen;
        x.register_hook([&](Tensor g) { seen.push_back("a"); return g * 2; });
        x.register_hook([&](Tensor g) { seen.push_back("b"); return g + 3; });
        backward({x * 5});
        return list({list({show(seen[0]), show(seen[1])}), values(x.grad())});
    });
    add("hook_observe", [] {
        auto x = scalar(2);
        std::vector<std::string> seen;
        x.register_hook([&](Tensor g) { seen.push_back(values(g)); });
        backward({x * 4});
        return list({list(seen), values(x.grad())});
    });
    add("hook_shape", [] {
        auto x = leaf({1, 2});
        x.register_hook([](Tensor g) { return g.sum(); });
        return guarded([&] { backward({(x * x).sum()}); return nil(); });
    });
    add("hook_intermediate", [] {
        auto x = scalar(3);
        auto h = x * 2;
        h.register_hook([](Tensor g) { return g * 100; });
        backward({h * h});
        return values(x.grad());
    });
    add("custom_square", [] {
        auto x = leaf({1, 3});
        auto y = Square::apply(x);
        auto name = y.grad_fn()->name();
        backward({y.sum()});
        return list({values(y), values(x.grad()), show(name.find("CppNode") != std::string::npos)});
    });
    add("custom_needs_input_grad", [] {
        auto a = scalar(2);
        auto b = at::full({}, 7.0, at::kDouble);
        auto y = MulPair::apply(a, b);
        backward({y});
        return list({values(a.grad()), values(b.grad()), show(b.requires_grad())});
    });
    add("custom_dirty", [] {
        auto x = leaf({1, 2});
        auto base = x * 1;
        auto version = base._version();
        auto y = DoubleInPlace::apply(base);
        bool same = y.is_same(base);
        backward({y.sum()});
        return list({values(y), values(x.grad()), show(same), show(base._version() - version)});
    });
    add("custom_dirty_leaf", [] {
        auto x = leaf({1, 2});
        return guarded([&] { DoubleInPlace::apply(x); return nil(); });
    });
    add("custom_non_differentiable", [] {
        auto x = leaf({1, 5, 2});
        auto out = ArgMax::apply(x);
        backward({out[0]});
        return list({values(out[0]), show(out[1].item<int64_t>()), show(out[1].requires_grad()), values(x.grad())});
    });
    add("custom_materialize", [] {
        auto x = scalar(3);
        auto out = Split::apply(x, true);
        backward({out[0]});
        auto on = list({show(materialized_seen[0]), show(materialized_seen[1]), values(x.grad())});
        auto z = scalar(3);
        auto off = Split::apply(z, false);
        backward({off[0]});
        return list({on, list({show(materialized_seen[0]), show(materialized_seen[1]), values(z.grad())})});
    });
    add("custom_double_backward", [] {
        auto x = scalar(3);
        auto y = Square::apply(x);
        auto g = grad({y}, {x}, {}, std::nullopt, true)[0];
        auto gg = grad({g}, {x})[0];
        return list({values(g), values(gg)});
    });
    add("custom_error", [] {
        auto x = scalar(3);
        auto y = Failing::apply(x);
        return guarded([&] { backward({y}); return nil(); });
    });
    add("no_grad", [] {
        auto x = scalar(3);
        bool inside;
        {
            at::NoGradGuard guard;
            inside = (x * 2).requires_grad();
        }
        return list({show(inside), show((x * 2).requires_grad()), show(at::GradMode::is_enabled())});
    });
    add("mode_restored_after_error", [] {
        bool grad_inside = true, inference_inside = false;
        try {
            at::NoGradGuard guard;
            grad_inside = at::GradMode::is_enabled();
            throw std::runtime_error("inside");
        } catch (const std::exception&) {}
        try {
            c10::InferenceMode guard;
            inference_inside = c10::InferenceMode::is_enabled();
            throw std::runtime_error("inside");
        } catch (const std::exception&) {}
        try {
            AnomalyMode::set_enabled(true);
            DetectAnomalyGuard guard(false);
            throw std::runtime_error("inside");
        } catch (const std::exception&) {}
        bool anomaly = AnomalyMode::is_enabled();
        AnomalyMode::set_enabled(false);
        return list({show(grad_inside), show(at::GradMode::is_enabled()), show(inference_inside),
                     show(c10::InferenceMode::is_enabled()), show(anomaly)});
    });
    add("inference_tensor", [] {
        Tensor t;
        {
            c10::InferenceMode guard;
            t = at::ones({2}, at::kDouble);
        }
        auto x = leaf({1, 2});
        return list({show(t.is_inference()), guarded([&] { (x * t).sum(); return show(true); }),
                     guarded([&] { t.requires_grad_(); return nil(); })});
    });
    add("anomaly_nan", [] {
        auto x = scalar(0);
        DetectAnomalyGuard guard;
        auto y = x / x;
        return guarded([&] { backward({y}); return nil(); });
    });
    add("anomaly_flags", [] {
        bool before = AnomalyMode::is_enabled();
        std::string inside;
        {
            DetectAnomalyGuard guard(false);
            inside = list({show(AnomalyMode::is_enabled()), show(AnomalyMode::should_check_nan())});
        }
        return list({show(before), inside, show(AnomalyMode::is_enabled())});
    });
    add("dual_levels", [] {
        auto a = forward_ad::enter_dual_level();
        auto error = guarded([] { forward_ad::enter_dual_level(); return nil(); });
        forward_ad::exit_dual_level(a);
        auto b = forward_ad::enter_dual_level();
        forward_ad::exit_dual_level(b);
        return list({show(int64_t(a)), error, show(int64_t(b))});
    });
    add("forward_grad", [] {
        auto level = forward_ad::enter_dual_level();
        auto x = at::tensor({1.0, 2.0}, at::kDouble);
        x._set_fw_grad(at::tensor({10.0, 20.0}, at::kDouble), level, true);
        auto y = x * x;
        auto tangent = y._fw_grad(level);
        auto defined = isFwGradDefined(x);
        forward_ad::exit_dual_level(level);
        return list({values(tangent), show(defined), show(y._fw_grad(level).defined())});
    });
    add("saved_variable", [] {
        auto x = leaf({1, 2});
        SavedVariable saved(x, false);
        auto first = saved.unpack();
        saved.reset_data();
        return list({values(first), show(first.requires_grad()),
                     guarded([&] { saved.unpack(); return nil(); })});
    });
    add("saved_variable_output", [] {
        auto x = leaf({1, 2});
        auto y = x * 2;
        SavedVariable saved(y, true);
        auto back = saved.unpack(y.grad_fn());
        return list({values(back), show(back.grad_fn() == y.grad_fn())});
    });
    add("saved_hooks", [] {
        auto x = at::tensor({1.0, 4.0}, at::kDouble);
        SavedVariable saved(x, false);
        bool before = saved.has_hooks();
        saved.register_hooks(std::make_unique<Pack>());
        return list({show(before), show(saved.has_hooks()), values(saved.unpack()),
                     guarded([&] { saved.register_hooks(std::make_unique<Pack>()); return nil(); })});
    });
    add("graph_release", [] {
        auto x = leaf({1, 2});
        auto y = (x.exp() * x).sum();
        c10::weak_intrusive_ptr<Node> node(y.grad_fn());  // LibTorch 2.15: intrusive_ptr
        auto mul = y.grad_fn()->next_edge(0).function;
        mul->release_variables();
        auto error = guarded([&] { backward({y}); return nil(); });
        y = Tensor();
        mul.reset();
        return list({error, show(node.expired())});
    });
    add("graph_release_after_backward", [] {
        auto x = leaf({1, 2});
        auto y = x.exp().sum();
        backward({y}, {}, true);
        auto retained = values(x.grad());
        backward({y});
        auto second = values(x.grad());
        return list({retained, second, guarded([&] { backward({y}); return nil(); })});
    });
    add("node_hooks", [] {
        auto x = scalar(2);
        auto y = x * 3;
        auto node = y.grad_fn();
        int post = 0;
        struct Post : FunctionPostHook {
            int* calls;
            explicit Post(int* c) : calls(c) {}
            variable_list operator()(const variable_list& outputs, const variable_list&) override {
                ++*calls;
                return outputs;
            }
        };
        struct Pre : FunctionPreHook {
            variable_list operator()(const variable_list& grads) override { return {grads[0] * 10}; }
        };
        auto key = node->add_post_hook(std::make_unique<Post>(&post));
        auto removed = node->add_post_hook(std::make_unique<Post>(&post));
        bool first = node->del_post_hook(removed), second = node->del_post_hook(removed);
        node->add_pre_hook(std::make_unique<Pre>());
        backward({y}, {}, true);
        (void)key;
        return list({show(first), show(second), show(post), values(x.grad()),
                     show(node->pre_hooks().size()), show(node->post_hooks().size())});
    });
    add("input_metadata", [] {
        auto x = at::ones({2, 3}, at::kDouble);
        InputMetadata meta(x);
        auto big = at::ones({4, 2, 3}, at::kDouble);
        auto expandable = meta.is_expandable_to_shape(big);
        auto reduced = meta.reduce_grad(big);  // rebinds big; the Ruby binding returns the result only
        return list({show(meta.is_same_shape(at::zeros({2, 3}))), show(meta.is_same_shape(at::zeros({3, 2}))),
                     show(expandable), show(meta.is_expandable_to_shape(at::ones({3}))),
                     values(reduced.sum(0)), show(meta.was_default_constructed()),
                     show(InputMetadata().was_default_constructed()), values(meta.zeros_like().sum())});
    });
    add("input_metadata_error", [] {
        auto x = at::ones({2, 3}, at::kDouble);
        InputMetadata meta(x);
        return guarded([&] {
            meta.maybe_reduce(0, at::ones({3, 2}, at::kDouble), [](const std::string& m) { return "hook: " + m; });
            return nil();
        });
    });
    add("edge", [] {
        auto x = leaf({1});
        auto y = x * 2;
        Edge empty;
        Edge a(y.grad_fn(), 0), b(y.grad_fn(), 0), c(y.grad_fn(), 1);
        return list({show(empty.is_valid()), show(a.is_valid()), show(a == b), show(a != c), show(empty == Edge())});
    });
    add("gradient_edge", [] {
        auto x = leaf({1});
        auto edges = collect_next_edges(x, x * 2);
        return list({show(edges.size()), show(edges[0].function->name()), show(edges[1].function->name())});
    });
    add("requires_grad_helpers", [] {
        auto a = leaf({1}), b = at::ones({1}, at::kDouble);
        return list({show(compute_requires_grad(a, b)), show(compute_requires_grad(b)),
                     show(any_variable_requires_grad({b, a})), show(any_variable_requires_grad({b})),
                     show(isDifferentiableType(at::kFloat)), show(isDifferentiableType(at::kLong)),
                     show(isDifferentiableType(at::kComplexDouble))});
    });
    add("check_input_variables", [] {
        auto a = leaf({1});
        return list({guarded([&] { check_input_variables("Name", {a}, 2); return nil(); }),
                     guarded([&] { check_input_variables("Name", {a, Tensor()}, 2, 1); return nil(); })});
    });
    add("fallback_mode", [] {
        auto before = getAutogradFallbackMode();
        setAutogradFallbackMode(AutogradFallbackMode::Nothing);
        auto after = getAutogradFallbackMode();
        setAutogradFallbackMode(before);
        auto error = guarded([] { setAutogradFallbackMode(AutogradFallbackMode::Error); return nil(); });
        auto name = [](AutogradFallbackMode m) {
            return m == AutogradFallbackMode::Nothing ? sym("nothing") : m == AutogradFallbackMode::Warn ? sym("warn") : sym("error");
        };
        return list({name(before), name(after), error, name(getAutogradFallbackMode())});
    });
    add("creation_meta", [] {
        auto name = [](CreationMeta m) {
            switch (m) {
                case CreationMeta::DEFAULT: return sym("default");
                case CreationMeta::IN_CUSTOM_FUNCTION: return sym("in_custom_function");
                case CreationMeta::MULTI_OUTPUT_NODE: return sym("multi_output_node");
                case CreationMeta::NO_GRAD_MODE: return sym("no_grad_mode");
                case CreationMeta::INFERENCE_MODE: return sym("inference_mode");
            }
            return nil();
        };
        return list({name(propagate_creation_meta(CreationMeta::DEFAULT, CreationMeta::NO_GRAD_MODE)),
                     name(propagate_creation_meta(CreationMeta::NO_GRAD_MODE, CreationMeta::DEFAULT)),
                     name(propagate_creation_meta(CreationMeta::MULTI_OUTPUT_NODE, CreationMeta::INFERENCE_MODE))});
    });
    add("view_inplace", [] {
        auto x = leaf({1, 2, 3, 4});
        std::vector<Tensor> parts;
        {
            auto base = x * 1;
            parts = base.split(2);
        }
        return guarded([&] { parts[0].mul_(2); return nil(); });
    });
    add("view_no_grad_inplace", [] {
        auto x = leaf({1, 2});
        Tensor view;
        {
            at::NoGradGuard guard;
            view = x.view({2});
        }
        return guarded([&] { view.mul_(2); return nil(); });
    });
    add("view_rebase", [] {
        auto x = leaf({1, 2, 3});
        auto base = x * 1;
        auto view = base.narrow(0, 0, 2);
        view.mul_(3);
        backward({base.sum()});
        return list({values(x.grad()), show(view.grad_fn()->name()), show(base.grad_fn()->name())});
    });
    add("type_and_size", [] {
        auto x = at::ones({2, 3}, at::kFloat);
        TypeAndSize info(x);
        auto z = at::zeros_symint(info.sym_sizes, info.options);  // TypeAndSize::zeros is not exported
        return list({values(z.sum()), show(z.dim()), show(std::string(c10::toString(z.scalar_type())))});
    });
    add("set_data", [] {
        auto x = leaf({1, 2});
        x.set_data(at::tensor({5.0, 6.0, 7.0}, at::kDouble));
        backward({(x * x).sum()});
        return list({values(x.grad()), show(x.requires_grad())});
    });
    add("detach_variable_data", [] {
        auto x = leaf({1, 2});
        auto y = x * 2;
        auto d = y.variable_data();
        auto t = y.tensor_data();
        return list({show(d.requires_grad()), show(d.is_leaf()), show(t.requires_grad()),
                     show(y.is_view()), show(y._version())});
    });

    add("grad_dtype", [] {
        auto x = leaf({1, 2});
        auto meta = impl::get_autograd_meta(x);
        auto& hooks = *at::impl::GetVariableHooks();
        std::vector<std::string> seen{dtype_name(meta->grad_dtype(x)), dtype_name(hooks.grad_dtype(x))};
        meta->set_grad_dtype(at::kFloat, x);
        backward({(x * x).sum()});
        seen.push_back(dtype_name(hooks.grad_dtype(x)));
        seen.push_back(dtype_name(x.grad().scalar_type()));
        auto y = leaf({1});
        hooks.set_grad_dtype(y, std::nullopt);
        seen.push_back(dtype_name(hooks.grad_dtype(y)));
        seen.push_back(guarded([&] { hooks.set_grad_dtype(x * 2, at::kFloat); return nil(); }));
        return list(seen);
    });
    add("input_metadata_grad_dtype", [] {
        InputMetadata meta(at::ones({2}, at::kDouble));
        auto before = dtype_name(meta.grad_dtype());
        meta.set_grad_dtype(at::kFloat);
        auto single = dtype_name(meta.grad_dtype());
        meta.set_grad_dtype(std::nullopt);
        return list({before, single, dtype_name(meta.grad_dtype())});
    });
    add("node_creation", [] {
        auto y = leaf({1, 2}) * 3;
        auto node = y.grad_fn();
        return list({show(node->forward_op_name()), show(node->name()), show(node->node_creation_hooks_fired())});
    });
    add("node_release_resources", [] {
        auto y = (leaf({1, 2}) * 3).sum();
        auto node = y.grad_fn();
        auto before = node->next_edge(0).is_valid();
        struct Same : public FunctionPreHook {
            variable_list operator()(const variable_list& grads) override { return grads; }
        };
        node->add_pre_hook(std::make_unique<Same>());
        node->release_resources();
        return list({show(before), show(node->next_edge(0).is_valid()), show(node->pre_hooks().size())});
    });
    add("input_buffer_direct", [] {
        InputBuffer buffer(2);
        auto first = at::tensor({1.0, 2.0}, at::kDouble);
        buffer.add(0, Tensor(first), std::nullopt, std::nullopt, nullptr);
        auto shared = buffer.get_for_direct_accumulation(0, std::nullopt, std::nullopt);
        {
            at::NoGradGuard guard;
            buffer.add(0, at::tensor({10.0, 20.0}, at::kDouble), std::nullopt, std::nullopt, nullptr);
        }
        auto direct = buffer.get_for_direct_accumulation(0, std::nullopt, std::nullopt);
        direct.add_(1);
        return list({values(shared), values(buffer[0]),
                     values(buffer.get_for_direct_accumulation(1, std::nullopt, std::nullopt)), values(first)});
    });
    add("input_grad_buffers", [] {
        auto x = leaf({1, 2});
        auto direct = DirectAdd::apply(x)[0];
        backward({(direct + x * 2).sum()});
        return list({direct_seen, values(x.grad())});
    });
    add("input_grad_buffers_error", [] {
        auto y = leaf({1}) * 2;
        return guarded([&] { get_current_input_grad_buffers(y.grad_fn().get()); return nil(); });
    });
    add("forward_level", [] {
        auto before = ForwardADLevel::has_any_level();
        auto level = forward_ad::enter_dual_level();
        auto inside = ForwardADLevel::has_any_level();
        forward_ad::exit_dual_level(level);
        return list({show(before), show(inside), show(ForwardADLevel::has_any_level())});
    });
    add("saved_raw_data", [] {
        auto x = at::tensor({1.0, 2.0}, at::kDouble);
        SavedVariable saved(x, false);
        auto raw = values(*saved.get_raw_data());
        saved.register_hooks(std::make_unique<Pack>());
        return list({raw, saved.get_raw_data() ? values(*saved.get_raw_data()) : nil(),
                     saved.retrieve_unpack_hook() ? std::string("true") : nil()});
    });

    for (auto& [name, f] : cases) std::cout << name << "\t" << guarded(f) << "\n";
}
