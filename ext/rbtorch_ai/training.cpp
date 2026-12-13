#include <torch/optim.h>
#include <torch/expanding_array.h>
#include <torch/enum.h>
#include <torch/data/samplers.h>
#include <torch/data/datasets/mnist.h>
#include <torch/data/transforms/tensor.h>
#include <torch/serialize/archive.h>
#include <ruby.h>
#include "bridge.hpp"

namespace rbtorch::training {
using namespace torch::optim;
using namespace torch::data::samplers;
using torch::data::datasets::MNIST;
using Normalize = torch::data::transforms::Normalize<>;
using Plateau = ReduceLROnPlateauScheduler;
using Group = OptimizerParamGroup;
using Options = OptimizerOptions;
using State = OptimizerParamState;
using at::Tensor;
static VALUE klass;

struct Handle {
    std::shared_ptr<Optimizer> opt;
    std::unique_ptr<StepLR> step_lr;
    std::unique_ptr<Plateau> plateau;
    std::unique_ptr<Sampler<>> sampler;
    std::unique_ptr<StreamSampler> stream;
    std::unique_ptr<MNIST> mnist;
    std::unique_ptr<Normalize> normalize;
    std::unique_ptr<State> state;
    std::unique_ptr<Options> copy;
    // Resolve the group on every access. Adding a group may reallocate the vector.
    std::optional<size_t> group;
    bool busy = false;
    size_t scheduled_groups = 0;

    Options& options() {
        if (copy) return *copy;
        TORCH_CHECK(opt, "Missing optimizer");
        return group ? opt->param_groups().at(*group).options() : opt->defaults();
    }
};

const rb_data_type_t descriptor = {
    "RbTorchAI::TrainingHandle", {nullptr, [](void* p) { delete static_cast<Handle*>(p); }},
    nullptr, nullptr, RUBY_TYPED_FREE_IMMEDIATELY
};

Handle& get(VALUE obj) {
    if (!rb_typeddata_is_kind_of(obj, &descriptor)) throw Mismatch{};
    return *static_cast<Handle*>(RTYPEDDATA_DATA(obj));
}

VALUE create() {
    auto allocate = [] { return TypedData_Wrap_Struct(klass, &descriptor, nullptr); };
    VALUE obj = protect(allocate);
    RTYPEDDATA_DATA(obj) = new Handle;
    return obj;
}

struct Args {
    VALUE values;
    explicit Args(VALUE v) : values(v) {
        if (!RB_TYPE_P(v, T_ARRAY)) throw Mismatch{};
    }
    long size() const { return RARRAY_LEN(values); }
    VALUE operator[](long i) const {
        if (i >= size()) throw Mismatch{};
        return rb_ary_entry(values, i);
    }
    size_t count(long i, bool positive = false) const {
        auto n = integer((*this)[i]);
        TORCH_CHECK(n >= (positive ? 1 : 0), "Invalid size");
        return n;
    }
    double number(long i) const {
        auto v = (*this)[i];
        return RB_FLOAT_TYPE_P(v) ? RFLOAT_VALUE(v) : integer(v);
    }
    template<class T> std::vector<T> numbers() const {
        std::vector<T> result;
        for (long i = 0; i < size(); i++) result.push_back(number(i));
        return result;
    }
};

Tensor as_tensor(VALUE v) {
    if (!rb_typeddata_is_kind_of(v, &type_descriptor)) throw Mismatch{};
    return tensor(v);
}

std::vector<Tensor> parameters(Args a) {
    std::vector<Tensor> result;
    for (long i = 0; i < a.size(); ++i) result.push_back(as_tensor(a[i]));
    TORCH_CHECK(!result.empty(), "Empty parameter list");
    return result;
}

template<class T, class O>
void build_optimizer(Handle& h, Args groups, O defaults) {
    std::vector<Group> list;
    for (long i = 0; i < groups.size(); ++i) {
        Args pair(groups[i]);
        Group group(parameters(Args(pair[0])));
        if (!NIL_P(pair[1])) {
            auto& options = get(pair[1]).options();
            TORCH_CHECK(dynamic_cast<O*>(&options), "Incompatible group options");
            group.set_options(options.clone());
        }
        list.push_back(group);
    }
    TORCH_CHECK(!list.empty(), "Empty parameter groups");
    h.opt = std::make_shared<T>(list, defaults);
}

void make_optimizer(Handle& h, std::string kind, Args a) {
    Args groups(a[0]);
    double lr = a.number(1);
    if (kind == "SGD")
        build_optimizer<SGD>(h, groups, SGDOptions(lr).momentum(a.number(2))
            .dampening(a.number(3)).weight_decay(a.number(4)).nesterov(boolean(a[5])));
    else if (kind == "Adam" || kind == "AdamW") {
        Args betas(a[2]);
        TORCH_CHECK(betas.size() == 2, "Expected two betas");
        auto configure = [&](auto options) {
            options.betas(std::make_tuple(betas.number(0), betas.number(1)));
            return options.eps(a.number(3)).weight_decay(a.number(4)).amsgrad(boolean(a[5]));
        };
        if (kind == "Adam") build_optimizer<Adam>(h, groups, configure(AdamOptions(lr)));
        else build_optimizer<AdamW>(h, groups, configure(AdamWOptions(lr)));
    } else if (kind == "Adagrad")
        build_optimizer<Adagrad>(h, groups, AdagradOptions(lr).lr_decay(a.number(2))
            .weight_decay(a.number(3)).initial_accumulator_value(a.number(4)).eps(a.number(5)));
    else if (kind == "RMSprop")
        build_optimizer<RMSprop>(h, groups, RMSpropOptions(lr).alpha(a.number(2)).eps(a.number(3))
            .weight_decay(a.number(4)).momentum(a.number(5)).centered(boolean(a[6])));
    else if (kind == "LBFGS") {
        TORCH_CHECK(groups.size() == 1, "LBFGS requires one parameter group");
        LBFGSOptions options(lr);
        options.max_iter(a.count(2,true)).tolerance_grad(a.number(4))
            .tolerance_change(a.number(5)).history_size(a.count(6,true));
        if (!NIL_P(a[3])) options.max_eval(a.count(3,true));
        if (!NIL_P(a[7])) options.line_search_fn(string_arg(a[7]));
        build_optimizer<LBFGS>(h, groups, options);
    } else throw Mismatch{};
}

VALUE build(VALUE, VALUE tag, VALUE values) {
    return checked([&] {
        Args a(values);
        auto kind = string_arg(tag);
        VALUE object = create();
        auto& h = get(object);
        if (kind == "OptimizerOptions") h.copy = std::make_unique<Options>();
        else if (kind == "OptimizerParamState") h.state = std::make_unique<State>();
        else if (kind == "SequentialSampler") h.sampler = std::make_unique<SequentialSampler>(a.count(0));
        else if (kind == "RandomSampler") {
            auto dtype = string_arg(a[1]);
            TORCH_CHECK(dtype == "int64" || dtype == "int32", "Expected int32 or int64");
            h.sampler = std::make_unique<RandomSampler>(a.count(0), dtype == "int32" ? at::kInt : at::kLong);
        } else if (kind == "StreamSampler") h.stream = std::make_unique<StreamSampler>(a.count(0));
        else if (kind == "DistributedRandomSampler" || kind == "DistributedSequentialSampler") {
            auto n = a.count(0,true), replicas = a.count(1,true), rank = a.count(2);
            TORCH_CHECK(rank < replicas, "Invalid replica rank");
            bool duplicates = boolean(a[3]);
            if (kind == "DistributedRandomSampler")
                h.sampler = std::make_unique<DistributedRandomSampler>(n, replicas, rank, duplicates);
            else h.sampler = std::make_unique<DistributedSequentialSampler>(n, replicas, rank, duplicates);
        } else if (kind == "MNIST") {
            auto mode = string_arg(a[1]);
            TORCH_CHECK(mode == "train" || mode == "test", "Invalid MNIST mode");
            h.mnist = std::make_unique<MNIST>(string_arg(a[0]), mode == "train" ? MNIST::Mode::kTrain : MNIST::Mode::kTest);
        } else if (kind == "Normalize")
            h.normalize = std::make_unique<Normalize>(Args(a[0]).numbers<double>(), Args(a[1]).numbers<double>());
        else if (kind == "StepLR" || kind == "Plateau") {
            h.opt = get(a[0]).opt;
            TORCH_CHECK(h.opt, "Expected optimizer");
            if (kind == "StepLR") {
                auto step = a.count(1,true);
                TORCH_CHECK(step <= UINT_MAX, "Step too large");
                h.step_lr = std::make_unique<StepLR>(*h.opt, step, a.number(2));
            } else {
                auto mode = string_arg(a[1]), threshold = string_arg(a[5]);
                TORCH_CHECK(mode == "min" || mode == "max", "Invalid mode");
                TORCH_CHECK(threshold == "rel" || threshold == "abs", "Invalid threshold mode");
                h.scheduled_groups = h.opt->param_groups().size();
                auto mins = Args(a[7]).numbers<float>();
                TORCH_CHECK(mins.empty() || mins.size() == h.opt->param_groups().size(), "Wrong min_lr size");
                h.plateau = std::make_unique<Plateau>(*h.opt, mode == "min" ? Plateau::min : Plateau::max,
                    a.number(2), integer(a[3]), a.number(4), threshold == "rel" ? Plateau::rel : Plateau::abs,
                    integer(a[6]), mins, a.number(8), boolean(a[9]));
            }
        } else make_optimizer(h, kind, a);
        return object;
    });
}

template<class T>
VALUE archive(T& obj, bool save, VALUE path) {
    auto filename = string_arg(path);
    if (save) {
        torch::serialize::OutputArchive out;
        obj.save(out);
        out.save_to(filename);
    } else {
        torch::serialize::InputArchive in;
        in.load_from(filename);
        obj.load(in);
    }
    return Qnil;
}

VALUE sample(Handle& h, const std::string& op, Args a) {
    if (op == "load" || op == "save")
        return h.stream ? archive(*h.stream, op == "save", a[0]) : archive(*h.sampler, op == "save", a[0]);
    if (op == "reset") {
        std::optional<size_t> n;
        if (!NIL_P(a[0])) n = a.count(0);
        if (h.stream) h.stream->reset(n);
        else {
            if (dynamic_cast<DistributedSampler<>*>(h.sampler.get()) && n)
                TORCH_CHECK(*n > 0, "Empty distributed sampler");
            h.sampler->reset(n);
        }
        return Qnil;
    }
    if (op == "next") {
        auto n = a.count(0,true);
        if (h.stream) {
            auto batch = h.stream->next(n);
            return batch ? SIZET2NUM(batch->size()) : Qnil;
        }
        auto batch = h.sampler->next(n);
        if (!batch) return Qnil;
        auto array = [&] {
            auto result = rb_ary_new();
            for (auto index : *batch) rb_ary_push(result, SIZET2NUM(index));
            return result;
        };
        return protect(array);
    }
    auto* sampler = h.sampler.get();
    if (auto* distributed = dynamic_cast<DistributedSampler<>*>(sampler)) {
        if (op == "epoch") return SIZET2NUM(distributed->epoch());
        if (op == "set_epoch") {
            distributed->set_epoch(a.count(0));
            return Qnil;
        }
    }
    if (op == "index") {
#define INDEX(T) if (auto* s = dynamic_cast<T*>(sampler)) return SIZET2NUM(s->index())
        INDEX(RandomSampler);
        INDEX(SequentialSampler);
        INDEX(DistributedRandomSampler);
        INDEX(DistributedSequentialSampler);
#undef INDEX
    }
    throw Mismatch{};
}

VALUE update(Handle& h, VALUE block) {
    TORCH_CHECK(!h.busy, "Recursive optimizer step");
    Optimizer::LossClosure closure;
    if (!NIL_P(block)) closure = [block] {
        auto call = [&] { return rb_funcall(block, rb_intern("call"), 0); };
        return as_tensor(protect(call));
    };
    TORCH_CHECK(closure || !dynamic_cast<LBFGS*>(h.opt.get()), "LBFGS requires a closure");
    struct Guard {
        Handle& h;
        ~Guard() { h.busy = false; }
    } guard{h};
    h.busy = true;
    auto loss = h.opt->step(closure);
    return loss.defined() ? wrap_tensor(loss) : Qnil;
}

VALUE invoke(VALUE self, VALUE operation, VALUE values) {
    return checked([&]() -> VALUE {
        auto& h = get(self);
        auto op = string_arg(operation);
        Args a(values);
        if (h.sampler || h.stream) return sample(h, op, a);
        if (h.mnist) {
            if (op == "images") return wrap_tensor(h.mnist->images());
            if (op == "targets") return wrap_tensor(h.mnist->targets());
            if (op == "size") return SIZET2NUM(h.mnist->size().value());
            if (op == "is_train") return h.mnist->is_train() ? Qtrue : Qfalse;
        }
        if (h.normalize && op == "call") return wrap_tensor((*h.normalize)(as_tensor(a[0])));
        if (op == "deserialize") {
            TORCH_CHECK(h.state || h.copy, "Load into a standalone copy");
            torch::serialize::InputArchive in;
            in.load_from(string_arg(a[0]));
            if (h.state) h.state->serialize(in);
            else h.options().serialize(in);
            return Qnil;
        }
        if (op == "serialize") {
            torch::serialize::OutputArchive out;
            if (h.state) h.state->serialize(out);
            else h.options().serialize(out);
            out.save_to(string_arg(a[0]));
            return Qnil;
        }
        if (op == "clone") {
            auto result = create();
            if (h.state) get(result).state = h.state->clone();
            else get(result).copy = h.options().clone();
            return result;
        }
        if (op == "get_lr") return DBL2NUM(h.options().get_lr());
        if (op == "set_lr") {
            h.options().set_lr(a.number(0));
            return Qnil;
        }
        TORCH_CHECK(h.opt, "Expected optimizer");
        auto& opt = *h.opt;
        if (op == "size") return SIZET2NUM(opt.size());
        if (h.step_lr && op == "schedule") h.step_lr->step();
        else if (h.plateau && op == "schedule") {
            TORCH_CHECK(h.scheduled_groups == opt.param_groups().size(), "Group count changed");
            h.plateau->step(a.number(0));
        }
        else if (op == "step") return update(h, a[0]);
        else if (op == "zero_grad") opt.zero_grad(boolean(a[0]));
        else if (op == "options") {
            auto result = create();
            auto& view = get(result);
            view.opt = h.opt;
            if (!NIL_P(a[0])) view.group = a.count(0);
            view.options();
            return result;
        } else if (op == "state") {
            auto it = opt.state().find(as_tensor(a[0]).unsafeGetTensorImpl());
            if (it == opt.state().end() || !it->second) return Qnil;
            auto result = create();
            get(result).state = it->second->clone();
            return result;
        } else if (op == "load" || op == "save") {
            TORCH_CHECK(!h.busy, "Optimizer in use");
            return archive(opt, op == "save", a[0]);
        } else if (op == "add" || op == "replace") {
            TORCH_CHECK(!h.busy && !dynamic_cast<LBFGS*>(&opt), "Cannot change groups");
            auto options = NIL_P(a[1]) ? opt.defaults().clone() : get(a[1]).options().clone();
            TORCH_CHECK(typeid(*options) == typeid(opt.defaults()), "Incompatible group options");
            if (op == "add") opt.add_param_group(Group(parameters(Args(a[0])), std::move(options)));
            else opt.param_groups().at(a.count(0)).set_options(std::move(options));
        } else if (op == "append") {
            TORCH_CHECK(!h.busy && !dynamic_cast<LBFGS*>(&opt), "Cannot append parameters");
            opt.add_parameters(parameters(Args(a[0])));
        } else throw Mismatch{};
        return Qnil;
    });
}
} // namespace rbtorch::training

extern "C" void register_training(VALUE mod) {
    using namespace rbtorch::training;
    klass = rb_define_class_under(mod, "TrainingHandle", rb_cObject);
    rb_global_variable(&klass);
    rb_undef_alloc_func(klass);
    rb_define_singleton_method(klass, "build", RUBY_METHOD_FUNC(build), 2);
    rb_define_method(klass, "invoke", RUBY_METHOD_FUNC(invoke), 2);
}
