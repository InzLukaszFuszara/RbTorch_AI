// LibTorch CPU results for test/training_api_test.rb (stage 1.7, torch::optim and torch::data).
// Each line holds a case name and the value in Ruby inspect notation; errors are given as
// [:error, "first line of the message"]. The output is kept in audit/training-reference.tsv.
// Fields of the Options and ParamState classes come from ext/rbtorch_ai/optim_fields.inc
// (tools/optim_options.py), so new fields of the headers are printed without changes here.
//
// Build: c++ -std=c++17 -O1 -I$LIBTORCH/include -I$LIBTORCH/include/torch/csrc/api/include \
//   tools/training_reference.cpp -L$LIBTORCH/lib -Wl,-rpath,$LIBTORCH/lib -ltorch_cpu -lc10 \
//   -o /tmp/training_reference && /tmp/training_reference > audit/training-reference.tsv
#include <ATen/Parallel.h>
#include <torch/data.h>
#include <torch/optim.h>
#include <torch/serialize.h>
#include <charconv>
#include <cstdio>
#include <functional>
#include <iostream>
#include <string>
#include <vector>
#include "../ext/rbtorch_ai/optim_fields.inc"

using namespace torch::optim;
using namespace torch::data;
using at::Tensor;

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
std::string show(const std::tuple<double, double>& v) { return list({show(std::get<0>(v)), show(std::get<1>(v))}); }

std::string error_line(const std::string& what) {
    return list({sym("error"), show(what.substr(0, what.find('\n')))});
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

// [[field, value], ...] of a typed Options or ParamState object, in header order.
template<class K, class Base>
std::string fields_of(Base& object) {
    std::vector<std::string> items;
    auto* o = dynamic_cast<K*>(&object);
    if (!o) return nil();
#define FIELD(C, B, N) \
    if constexpr (std::is_same_v<C, K>) items.push_back(list({sym(#N), show(o->N())}));
    RBTORCH_OPTIM_FIELDS(FIELD)
#undef FIELD
    return list(items);
}

template<class K>
std::string fields(const OptimizerOptions& options) {
    return fields_of<K>(const_cast<OptimizerOptions&>(options));
}

// Model of the training cases: y = x @ w + b with fixed values.
struct Problem {
    Tensor w = torch::linspace(-1, 1, 6, torch::kDouble).reshape({3, 2}).requires_grad_();
    Tensor b = torch::tensor({0.5, -0.25}, torch::kDouble).requires_grad_();
    Tensor x = torch::linspace(-2, 3, 12, torch::kDouble).reshape({4, 3});
    Tensor y = torch::linspace(1, -1, 8, torch::kDouble).reshape({4, 2});
    Tensor loss() { return (x.matmul(w) + b - y).pow(2).mean(); }
    std::vector<Tensor> params() { return {w, b}; }
};

template<class O>
Tensor train_step(O& optimizer, Problem& p) {
    auto closure = [&] {
        optimizer.zero_grad();
        auto loss = p.loss();
        loss.backward();
        return loss;
    };
    return optimizer.step(closure);
}

template<class A, class K>
void training_case(const std::string& name, K options) {
    emit("train_" + name, [&] {
        Problem p;
        A optimizer(p.params(), options);
        std::vector<std::string> losses;
        for (int i = 0; i < 3; ++i) losses.push_back(show(train_step(optimizer, p).template item<double>()));
        auto& state = *optimizer.state().at(p.w.unsafeGetTensorImpl());
        using S = std::remove_reference_t<decltype(state)>;
        std::string state_fields;
#define STATE(C, B, N) \
        if constexpr (std::string_view(#B) == "State") \
            if (state_fields.empty() && dynamic_cast<C*>(&state)) state_fields = fields_of<C, S>(state);
        RBTORCH_OPTIM_FIELDS(STATE)
#undef STATE
        return list({list(losses), show(p.w), show(p.b), state_fields});
    });
    // Two steps, save, two steps on a fresh optimizer after load; equals four steps.
    emit("resume_" + name, [&] {
        Problem p;
        A first(p.params(), options);
        for (int i = 0; i < 2; ++i) train_step(first, p);
        torch::serialize::OutputArchive out;
        first.save(out);
        std::string path = "/tmp/rbtorch_training_reference_" + name + ".pt";
        out.save_to(path);
        A second(p.params(), options);
        torch::serialize::InputArchive in;
        in.load_from(path);
        second.load(in);
        std::remove(path.c_str());
        std::vector<std::string> losses;
        for (int i = 0; i < 2; ++i) losses.push_back(show(train_step(second, p).template item<double>()));
        return list({list(losses), show(p.w), show(p.b)});
    });
}

template<class K>
void options_case(K options) {
    std::string name = c10::demangle(typeid(K).name());
    name = name.substr(name.rfind(':') + 1);
    emit("options_" + name, [&] { return fields<K>(options); });
}

struct SumReader : datasets::ChunkDataReader<int> {
    using BatchType = std::vector<int>;
    std::vector<std::vector<int>> chunks{{1, 2, 3}, {10, 20}, {}, {100, 200, 300, 400}, {7}};
    std::vector<int> read_chunk(size_t index) override { return chunks.at(index); }
    size_t chunk_count() override { return chunks.size(); }
    void reset() override {}
};

// Batches of a TensorDataset of rows [i, 10 * i] through make_data_loader.
template<class Sampler>
std::string loader_batches(Sampler sampler, DataLoaderOptions options) {
    auto rows = torch::arange(10, torch::kDouble).unsqueeze(1) * torch::tensor({1.0, 10.0}, torch::kDouble);
    auto dataset = datasets::TensorDataset(rows).map(transforms::Stack<TensorExample>());
    auto loader = make_data_loader(std::move(dataset), std::move(sampler), options);
    std::vector<std::string> batches;
    for (auto& batch : *loader) batches.push_back(show(batch.data));
    return list(batches);
}

std::string sampler_run(samplers::Sampler<>& sampler, size_t batch) {
    std::vector<std::string> items;
    while (auto indices = sampler.next(batch)) items.push_back(show(*indices));
    return list(items);
}

int main() {
    at::set_num_threads(1);
    // Default values and setters of the typed options and states.
    options_case(AdagradOptions());
    options_case(AdamOptions());
    options_case(AdamWOptions());
    options_case(LBFGSOptions());
    options_case(RMSpropOptions());
    options_case(SGDOptions(0.1));
    emit("options_setters", [] {
        return list({fields<SGDOptions>(SGDOptions(0.5).momentum(0.9).dampening(0.1).weight_decay(0.01).nesterov(true)),
                     fields<AdamOptions>(AdamOptions(0.01).betas(std::make_tuple(0.8, 0.88)).eps(1e-6).amsgrad(true)),
                     fields<LBFGSOptions>(LBFGSOptions(0.5).max_iter(7).max_eval(9).history_size(3)
                                              .line_search_fn("strong_wolfe"))});
    });
    emit("states_default", [] {
        AdagradParamState a; AdamParamState b; AdamWParamState c; LBFGSParamState d; RMSpropParamState e;
        SGDParamState f;
        return list({fields_of<AdagradParamState, OptimizerParamState>(a), fields_of<AdamParamState, OptimizerParamState>(b),
                     fields_of<AdamWParamState, OptimizerParamState>(c), fields_of<LBFGSParamState, OptimizerParamState>(d),
                     fields_of<RMSpropParamState, OptimizerParamState>(e), fields_of<SGDParamState, OptimizerParamState>(f)});
    });
    emit("options_get_set_lr", [] {
        AdamWOptions o(0.3);
        OptimizerOptions& base = o;
        auto before = base.get_lr();
        base.set_lr(0.7);
        return list({show(before), show(o.lr())});
    });

    // Training steps with options other than the defaults, state after three steps, resume.
    training_case<SGD>("SGD", SGDOptions(0.1).momentum(0.9).nesterov(true).weight_decay(0.01));
    training_case<SGD>("SGD_dampening", SGDOptions(0.05).momentum(0.5).dampening(0.2));
    training_case<Adam>("Adam", AdamOptions(0.05).betas(std::make_tuple(0.8, 0.95)).weight_decay(0.1).amsgrad(true));
    training_case<AdamW>("AdamW", AdamWOptions(0.05).amsgrad(true));
    training_case<Adagrad>("Adagrad", AdagradOptions(0.2).lr_decay(0.1).weight_decay(0.01).initial_accumulator_value(0.5));
    training_case<RMSprop>("RMSprop", RMSpropOptions(0.01).momentum(0.5).centered(true).weight_decay(0.01));
    training_case<LBFGS>("LBFGS", LBFGSOptions(0.5).max_iter(4).history_size(3));
    training_case<LBFGS>("LBFGS_strong_wolfe", LBFGSOptions(1).max_iter(5).line_search_fn("strong_wolfe"));

    emit("param_groups", [] {
        Problem p;
        std::vector<OptimizerParamGroup> groups{OptimizerParamGroup({p.w}),
                                                OptimizerParamGroup({p.b}, std::make_unique<SGDOptions>(SGDOptions(0.5).momentum(0.5)))};
        SGD optimizer(groups, SGDOptions(0.1));
        train_step(optimizer, p);
        auto extra = torch::ones({2}, torch::kDouble).requires_grad_();
        optimizer.add_param_group(OptimizerParamGroup({extra}));
        optimizer.param_groups()[0].options().set_lr(0.2);
        train_step(optimizer, p);
        std::vector<std::string> lrs;
        for (auto& group : optimizer.param_groups()) lrs.push_back(show(group.options().get_lr()));
        return list({show(p.w), show(p.b), list(lrs), show(optimizer.size()),
                     show(optimizer.param_groups()[1].has_options())});
    });
    emit("state_view", [] {
        Problem p;
        Adam optimizer(p.params(), AdamOptions(0.1));
        train_step(optimizer, p);
        auto& state = static_cast<AdamParamState&>(*optimizer.state().at(p.w.unsafeGetTensorImpl()));
        state.step(10);
        train_step(optimizer, p);
        return list({show(state.step()), show(p.w)});
    });
    emit("zero_grad", [] {
        Problem p;
        SGD optimizer(p.params(), SGDOptions(0.1));
        p.loss().backward();
        optimizer.zero_grad(false);
        auto kept = show(p.w.grad());
        optimizer.zero_grad();
        return list({kept, show(p.w.grad())});
    });

    // Schedulers.
    emit("step_lr", [] {
        Problem p;
        SGD optimizer(p.params(), SGDOptions(1.0));
        StepLR scheduler(optimizer, 2, 0.5);
        std::vector<std::string> lrs;
        for (int i = 0; i < 6; ++i) {
            scheduler.step();
            lrs.push_back(show(optimizer.param_groups()[0].options().get_lr()));
        }
        return list(lrs);
    });
    emit("plateau", [] {
        Problem p;
        Adam optimizer(p.params(), AdamOptions(1.0));
        ReduceLROnPlateauScheduler scheduler(optimizer, ReduceLROnPlateauScheduler::min, 0.5, 1, 0.1,
                                             ReduceLROnPlateauScheduler::rel, 1, {0.2});
        std::vector<std::string> lrs;
        for (float metric : {5.0f, 4.0f, 4.0f, 4.0f, 4.0f, 4.0f, 3.0f, 3.0f, 3.0f, 3.0f}) {
            scheduler.step(metric);
            lrs.push_back(show(optimizer.param_groups()[0].options().get_lr()));
        }
        return list(lrs);
    });
    struct Decay : LRScheduler {
        using LRScheduler::LRScheduler;
        std::vector<double> get_lrs() override {
            auto lrs = get_current_lrs();
            for (auto& lr : lrs) lr = lr * 0.9 - 0.01 * step_count_;
            return lrs;
        }
    };
    emit("custom_scheduler", [] {
        Problem p;
        std::vector<OptimizerParamGroup> groups{OptimizerParamGroup({p.w}),
                                                OptimizerParamGroup({p.b}, std::make_unique<SGDOptions>(0.5))};
        SGD optimizer(groups, SGDOptions(1.0));
        Decay scheduler(optimizer);
        std::vector<std::string> lrs;
        for (int i = 0; i < 4; ++i) {
            scheduler.step();
            for (auto& group : optimizer.param_groups()) lrs.push_back(show(group.options().get_lr()));
        }
        return list(lrs);
    });

    // Archives: options and state serialize, helpers of optim/serialize.h.
    emit("options_serialize", [] {
        torch::serialize::OutputArchive out;
        RMSpropOptions(0.3).alpha(0.5).centered(true).serialize(out);
        out.save_to("/tmp/rbtorch_training_options.pt");
        torch::serialize::InputArchive in;
        in.load_from("/tmp/rbtorch_training_options.pt");
        RMSpropOptions loaded;
        loaded.serialize(in);
        std::remove("/tmp/rbtorch_training_options.pt");
        return fields<RMSpropOptions>(loaded);
    });
    emit("state_serialize", [] {
        torch::serialize::OutputArchive out;
        AdamParamState state;
        state.step(4).exp_avg(torch::tensor({1.5, 2.5}, torch::kDouble)).exp_avg_sq(torch::tensor({0.25}, torch::kDouble));
        state.serialize(out);
        out.save_to("/tmp/rbtorch_training_state.pt");
        torch::serialize::InputArchive in;
        in.load_from("/tmp/rbtorch_training_state.pt");
        AdamParamState loaded;
        loaded.serialize(in);
        std::remove("/tmp/rbtorch_training_state.pt");
        return fields_of<AdamParamState, OptimizerParamState>(loaded);
    });
    emit("serialize_buffers", [] {
        torch::serialize::OutputArchive out;
        std::vector<Tensor> buffers{torch::tensor({1.0, 2.0}, torch::kDouble), torch::tensor({3.0}, torch::kDouble)};
        torch::optim::serialize(out, "buffers", buffers);
        out.save_to("/tmp/rbtorch_training_buffers.pt");
        torch::serialize::InputArchive in;
        in.load_from("/tmp/rbtorch_training_buffers.pt");
        std::vector<Tensor> loaded;
        torch::optim::serialize(in, "buffers", loaded);
        std::remove("/tmp/rbtorch_training_buffers.pt");
        return show(loaded);
    });
    emit("deque_to_list", [] {
        std::deque<Tensor> values{torch::tensor({1.0}, torch::kDouble), torch::tensor({2.0, 3.0}, torch::kDouble)};
        auto converted = list_to_deque(deque_to_list(values));
        return list({show(deque_to_list(values).size()), show(converted)});
    });

    // Errors raised by the C++ constructors and checks.
    emit("error_nesterov", [] {
        Problem p;
        SGD optimizer(p.params(), SGDOptions(0.1).nesterov(true));
        return nil();
    });
    emit("error_negative_lr", [] {
        Problem p;
        Adam optimizer(p.params(), AdamOptions(-1));
        return nil();
    });
    emit("error_betas", [] {
        Problem p;
        AdamW optimizer(p.params(), AdamWOptions(0.1).betas(std::make_tuple(1.5, 0.9)));
        return nil();
    });
    emit("error_lbfgs_groups", [] {
        Problem p;
        LBFGS optimizer(std::vector<OptimizerParamGroup>{OptimizerParamGroup({p.w}), OptimizerParamGroup({p.b})},
                        LBFGSOptions());
        return nil();
    });

    // Samplers: order, epochs, reset, save and load.
    emit("random_sampler", [] {
        torch::manual_seed(7);
        samplers::RandomSampler sampler(10);
        auto first = sampler_run(sampler, 4);
        sampler.reset(5);
        return list({first, sampler_run(sampler, 2), show(sampler.index())});
    });
    emit("random_sampler_resume", [] {
        torch::manual_seed(11);
        samplers::RandomSampler sampler(9);
        sampler.next(4);
        torch::serialize::OutputArchive out;
        sampler.save(out);
        auto rest = sampler_run(sampler, 2);
        samplers::RandomSampler other(3);
        out.save_to("/tmp/rbtorch_training_sampler.pt");
        torch::serialize::InputArchive in;
        in.load_from("/tmp/rbtorch_training_sampler.pt");
        other.load(in);
        std::remove("/tmp/rbtorch_training_sampler.pt");
        return list({rest, sampler_run(other, 2), show(other.index())});
    });
    emit("sequential_sampler", [] {
        samplers::SequentialSampler sampler(7);
        auto first = sampler_run(sampler, 3);
        sampler.reset(4);
        return list({first, sampler_run(sampler, 3), show(sampler.index())});
    });
    emit("distributed_samplers", [] {
        torch::manual_seed(3);
        samplers::DistributedRandomSampler random(10, 3, 1, true);
        auto epoch0 = sampler_run(random, 2);
        random.set_epoch(1);
        random.reset();
        auto epoch1 = sampler_run(random, 2);
        samplers::DistributedSequentialSampler sequential(10, 3, 2, false);
        auto plain = sampler_run(sequential, 3);
        samplers::DistributedSequentialSampler duplicated(10, 3, 0, true);
        return list({epoch0, epoch1, show(random.epoch()), plain, sampler_run(duplicated, 10), show(duplicated.index())});
    });
    emit("stream_sampler", [] {
        samplers::StreamSampler sampler(7);
        std::vector<std::string> sizes;
        while (auto batch = sampler.next(3)) sizes.push_back(show(batch->size()));
        sampler.reset(2);
        sizes.push_back(show(sampler.next(3)->size()));
        return list(sizes);
    });

    // Data loading: TensorDataset + Stack through make_data_loader.
    emit("loader_sequential", [] {
        return loader_batches(samplers::SequentialSampler(10), DataLoaderOptions(4));
    });
    emit("loader_drop_last", [] {
        return loader_batches(samplers::SequentialSampler(10), DataLoaderOptions(4).drop_last(true));
    });
    emit("loader_random", [] {
        torch::manual_seed(5);
        return loader_batches(samplers::RandomSampler(10), DataLoaderOptions(3));
    });
    emit("loader_workers", [] {
        return loader_batches(samplers::SequentialSampler(10), DataLoaderOptions(3).workers(2));
    });
    emit("loader_options", [] {
        FullDataLoaderOptions full(DataLoaderOptions(5).workers(3).drop_last(true));
        return list({show(full.batch_size), show(full.workers), show(full.max_jobs), show(full.drop_last),
                     show(full.enforce_ordering), full.timeout ? show(int64_t(full.timeout->count())) : nil()});
    });
    emit("loader_epochs", [] {
        auto dataset = datasets::TensorDataset(torch::arange(5, torch::kDouble)).map(transforms::Stack<TensorExample>());
        auto loader = make_data_loader(std::move(dataset), samplers::SequentialSampler(5), DataLoaderOptions(2));
        std::vector<std::string> epochs;
        for (int epoch = 0; epoch < 2; ++epoch) {
            std::vector<std::string> batches;
            for (auto& batch : *loader) batches.push_back(show(batch.data));
            epochs.push_back(list(batches));
        }
        return list(epochs);
    });
    emit("tensor_dataset", [] {
        datasets::TensorDataset dataset(std::vector<Tensor>{torch::tensor({1.0, 2.0}, torch::kDouble),
                                                            torch::tensor({3.0, 4.0}, torch::kDouble)});
        return list({show(dataset.size()), show(dataset.get(1).data), show(dataset.tensor.sizes().vec())});
    });
    emit("stack_examples", [] {
        std::vector<Example<>> batch{{torch::tensor({1.0, 2.0}, torch::kDouble), torch::tensor(1.0, torch::kDouble)},
                                     {torch::tensor({3.0, 4.0}, torch::kDouble), torch::tensor(2.0, torch::kDouble)}};
        auto stacked = transforms::Stack<>().apply_batch(batch);
        return list({show(stacked.data), show(stacked.data.sizes().vec()), show(stacked.target)});
    });
    emit("normalize", [] {
        transforms::Normalize<> normalize({0.5, 1.0}, {2.0, 4.0});
        return show(normalize(torch::arange(8, torch::kDouble).reshape({2, 2, 2})));
    });

    // ChunkDataset with one preloader: chunk order and example order from RandomSampler.
    emit("chunk_dataset", [] {
        torch::manual_seed(13);
        datasets::ChunkDataset<SumReader> dataset(SumReader(), samplers::RandomSampler(0), samplers::RandomSampler(0),
                                                  datasets::ChunkDatasetOptions(1, 3, 2048, 2));
        dataset.reset();
        std::vector<std::string> batches;
        while (auto batch = dataset.get_batch()) batches.push_back(show(std::vector<int64_t>(batch->begin(), batch->end())));
        return list(batches);
    });
    emit("chunk_dataset_sequential", [] {
        auto dataset = datasets::make_shared_dataset<
            datasets::ChunkDataset<SumReader, samplers::SequentialSampler, samplers::SequentialSampler>>(
            SumReader(), samplers::SequentialSampler(0), samplers::SequentialSampler(0),
            datasets::ChunkDatasetOptions(1, 4));
        auto loader = make_data_loader(std::move(dataset), DataLoaderOptions(4));
        std::vector<std::string> batches;
        for (auto& batch : *loader) batches.push_back(show(std::vector<int64_t>(batch.begin(), batch.end())));
        return list(batches);
    });
    emit("chunk_options_error", [] {
        datasets::ChunkDatasetOptions options(1, 4, 2);
        return nil();
    });
    emit("chunk_batch_size_error", [] {
        datasets::ChunkDataset<SumReader> dataset(SumReader(), samplers::RandomSampler(0), samplers::RandomSampler(0),
                                                  datasets::ChunkDatasetOptions(1, 3));
        dataset.reset();
        dataset.get_batch(2);
        return nil();
    });
}
