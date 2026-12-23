#include <torch/optim.h>
#include <torch/expanding_array.h>
#include <torch/enum.h>
#include <torch/data/samplers.h>
#include <torch/data/datasets/mnist.h>
#include <torch/data/transforms/tensor.h>
#include <torch/data/transforms/stack.h>
#include <torch/data/datasets/tensor.h>
#include <torch/serialize/archive.h>
#include "ruby_headers.hpp"
#include <deque>
#include "bridge.hpp"
#include "optim_fields.inc"

namespace rbtorch {
torch::serialize::OutputArchive* output_archive(VALUE value);
torch::serialize::InputArchive* input_archive(VALUE value);
}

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
using torch::data::datasets::TensorDataset;
static VALUE klass;

// LRScheduler whose get_lrs is a Ruby method. The Ruby owner is passed on every step, so no
// VALUE is kept between calls (GC compaction may move it).
struct RubyScheduler : LRScheduler {
    VALUE self = Qnil;
    explicit RubyScheduler(Optimizer& optimizer) : LRScheduler(optimizer) {}
    std::vector<double> get_lrs() override {
        return gvl::ruby([&] {
            auto call = [&] { return rb_funcall(self, rb_intern("get_lrs"), 0); };
            return functional::Read<std::vector<double>>::get(protect(call));
        });
    }
    std::vector<double> current() const { return get_current_lrs(); }
    unsigned count() const { return step_count_; }
};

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
    std::unique_ptr<RubyScheduler> custom;
    std::unique_ptr<TensorDataset> tensors;
    // Resolve the group on every access. Adding a group may reallocate the vector.
    std::optional<size_t> group;
    // View of Optimizer::state()[key]; resolved on every access.
    std::optional<void*> state_key;
    bool busy = false;
    size_t scheduled_groups = 0;

    Options& options() {
        if (copy) return *copy;
        TORCH_CHECK(opt, "Missing optimizer");
        return group ? opt->param_groups().at(*group).options() : opt->defaults();
    }

    bool is_state() const { return state || state_key; }

    State& param_state() {
        if (state) return *state;
        TORCH_CHECK(opt && state_key, "Missing parameter state");
        auto it = opt->state().find(*state_key);
        TORCH_CHECK(it != opt->state().end() && it->second, "Parameter state was removed");
        return *it->second;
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

// Ruby <-> C++ values of the TORCH_ARG fields (types from decltype of the getter).
VALUE out(double v) { return DBL2NUM(v); }
VALUE out(bool v) { return v ? Qtrue : Qfalse; }
VALUE out(int64_t v) { return LL2NUM(v); }
VALUE out(const Tensor& v) { return v.defined() ? wrap_tensor(v) : Qnil; }
VALUE out(const std::string& v) { return rb_utf8_str_new(v.data(), static_cast<long>(v.size())); }
template<class T> VALUE out(const std::vector<T>& v);
template<class T> VALUE out(const std::deque<T>& v);
template<class T> VALUE out(const std::optional<T>& v) { return v ? out(*v) : Qnil; }
VALUE out(const std::tuple<double, double>& v) { return rb_assoc_new(out(std::get<0>(v)), out(std::get<1>(v))); }
template<class C> VALUE out_list(const C& values) {
    auto result = rb_ary_new();
    for (const auto& v : values) rb_ary_push(result, out(v));
    return result;
}
template<class T> VALUE out(const std::vector<T>& v) { return out_list(v); }
template<class T> VALUE out(const std::deque<T>& v) { return out_list(v); }

template<class T> struct In {
    static T get(VALUE v) { return functional::Read<T>::get(v); }
};
template<class T> struct In<std::optional<T>> {
    static std::optional<T> get(VALUE v) {
        if (NIL_P(v)) return std::nullopt;
        return In<T>::get(v);
    }
};
template<> struct In<std::tuple<double, double>> {
    static std::tuple<double, double> get(VALUE v) {
        Args a(v);
        TORCH_CHECK(a.size() == 2, "Expected two betas");
        return {a.number(0), a.number(1)};
    }
};
template<class T> struct In<std::deque<T>> {
    static std::deque<T> get(VALUE v) {
        auto list = functional::Read<std::vector<T>>::get(v);
        return {list.begin(), list.end()};
    }
};

template<class K, class Base, class F>
bool with(Base* p, F&& f) {
    if constexpr (std::is_base_of_v<Base, K>) {
        if (auto* typed = p ? dynamic_cast<K*>(p) : nullptr) {
            f(*typed);
            return true;
        }
    }
    return false;
}

// Name of the concrete C++ class behind an options or state handle.
const char* kind_of(Handle& h) {
    const char* result = nullptr;
    Options* Options_ptr = h.is_state() ? nullptr : &h.options();
    State* State_ptr = h.is_state() ? &h.param_state() : nullptr;
#define RBTORCH_KIND(K, B, A, D) if (!result) with<K>(B##_ptr, [&](K&) { result = #K; });
    RBTORCH_OPTIM_CLASSES(RBTORCH_KIND)
#undef RBTORCH_KIND
    return result ? result : (State_ptr ? "OptimizerParamState" : "OptimizerOptions");
}

// a[0] = field name, a[1] = optional new value. Returns the (new) value of the field.
VALUE field(Handle& h, Args a) {
    auto name = string_arg(a[0]);
    Options* Options_ptr = h.is_state() ? nullptr : &h.options();
    State* State_ptr = h.is_state() ? &h.param_state() : nullptr;
    VALUE result = Qundef;
#define RBTORCH_FIELD(K, B, N) \
    if (result == Qundef && name == #N) with<K>(B##_ptr, [&](K& o) { \
        if (a.size() > 1) o.N(In<std::decay_t<decltype(o.N())>>::get(a[1])); \
        auto read = [&] { return out(o.N()); }; \
        result = protect(read); \
    });
    RBTORCH_OPTIM_FIELDS(RBTORCH_FIELD)
#undef RBTORCH_FIELD
    if (result == Qundef) throw Mismatch{};
    return result;
}

template<class K, int D>
void make_typed(Handle& h, Args a, std::true_type) {
    if constexpr (D) {
        if (a.size() == 0 || NIL_P(a[0])) {
            h.copy = std::make_unique<K>();
            return;
        }
    }
    TORCH_CHECK(a.size() > 0 && !NIL_P(a[0]), "lr is required");
    h.copy = std::make_unique<K>(a.number(0));
}

template<class K, int D>
void make_typed(Handle& h, Args, std::false_type) {
    h.state = std::make_unique<K>();
}

bool make_typed(Handle& h, const std::string& kind, Args a) {
#define RBTORCH_MAKE(K, B, A, D) \
    if (kind == #K) { make_typed<K, D>(h, a, std::is_base_of<Options, K>{}); return true; }
    RBTORCH_OPTIM_CLASSES(RBTORCH_MAKE)
#undef RBTORCH_MAKE
    return false;
}

template<class T, class O>
void build_optimizer(Handle& h, Args groups, VALUE defaults) {
    auto* typed = dynamic_cast<O*>(&get(defaults).options());
    TORCH_CHECK(typed, "Incompatible optimizer options");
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
    h.opt = std::make_shared<T>(list, *typed);
}

template<class K, class A>
bool try_build(Handle& h, const std::string& kind, Args a, const char* name) {
    if constexpr (std::is_base_of_v<Options, K>) {
        if (kind == name) {
            build_optimizer<A, K>(h, Args(a[0]), a[1]);
            return true;
        }
    }
    return false;
}

void make_optimizer(Handle& h, const std::string& kind, Args a) {
#define RBTORCH_OPTIMIZER(K, B, A, D) if (try_build<K, A>(h, kind, a, #A)) return;
    RBTORCH_OPTIM_CLASSES(RBTORCH_OPTIMIZER)
#undef RBTORCH_OPTIMIZER
    throw Mismatch{};
}

VALUE build(VALUE, VALUE tag, VALUE values) {
    return checked([&] {
        Args a(values);
        auto kind = string_arg(tag);
        VALUE object = create();
        auto& h = get(object);
        if (make_typed(h, kind, a)) return object;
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
        else if (kind == "TensorDataset") {
            if (RB_TYPE_P(a[0], T_ARRAY)) h.tensors = std::make_unique<TensorDataset>(parameters(Args(a[0])));
            else h.tensors = std::make_unique<TensorDataset>(as_tensor(a[0]));
        } else if (kind == "LRScheduler") {
            h.opt = get(a[0]).opt;
            TORCH_CHECK(h.opt, "Expected optimizer");
            h.custom = std::make_unique<RubyScheduler>(*h.opt);
        } else if (kind == "StepLR" || kind == "Plateau") {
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

// target is a Serialize::OutputArchive/InputArchive or a file path.
template<class T>
VALUE archive(T& obj, bool save, VALUE target) {
    if (save) {
        if (auto* given = output_archive(target)) obj.save(*given);
        else {
            torch::serialize::OutputArchive file;
            obj.save(file);
            file.save_to(string_arg(target));
        }
    } else if (auto* given = input_archive(target)) obj.load(*given);
    else {
        torch::serialize::InputArchive file;
        file.load_from(string_arg(target));
        obj.load(file);
    }
    return Qnil;
}

// Options and parameter state: serialize(archive) of the concrete C++ class.
VALUE serialize_entry(Handle& h, bool save, VALUE target) {
    if (save) {
        auto* out = output_archive(target);
        std::optional<torch::serialize::OutputArchive> file;
        if (!out) out = &file.emplace();
        if (h.is_state()) h.param_state().serialize(*out);
        else h.options().serialize(*out);
        if (file) file->save_to(string_arg(target));
        return Qnil;
    }
    auto* in = input_archive(target);
    std::optional<torch::serialize::InputArchive> file;
    if (!in) {
        in = &file.emplace();
        in->load_from(string_arg(target));
    }
    if (h.is_state()) h.param_state().serialize(*in);
    else h.options().serialize(*in);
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
        return gvl::ruby([&] {
            auto call = [&] { return rb_funcall(block, rb_intern("call"), 0); };
            return as_tensor(protect(call));
        });
    };
    TORCH_CHECK(closure || !dynamic_cast<LBFGS*>(h.opt.get()), "LBFGS requires a closure");
    struct Guard {
        Handle& h;
        ~Guard() { h.busy = false; }
    } guard{h};
    h.busy = true;
    auto opt = h.opt;
    int64_t size = 0;
    for (const auto& group : opt->param_groups()) size = gvl::add_elements(size, gvl::elements(group.params()));
    auto loss = gvl::compute(size, [&] { return opt->step(closure); });
    return loss.defined() ? wrap_tensor(loss) : Qnil;
}

template<class T>
VALUE protect_out(const T& value) {
    auto make = [&] { return out(value); };
    return protect(make);
}

VALUE invoke(VALUE self, VALUE operation, VALUE values) {
    return checked([&]() -> VALUE {
        auto& h = get(self);
        auto op = string_arg(operation);
        Args a(values);
        if (h.sampler || h.stream) return sample(h, op, a);
        if (h.mnist) {
            // Copies: the dataset keeps the memory, so the GC must not count it (owned_bytes in native.cpp).
            if (op == "images") return wrap_tensor(Tensor(h.mnist->images()));
            if (op == "targets") return wrap_tensor(Tensor(h.mnist->targets()));
            if (op == "size") return SIZET2NUM(h.mnist->size().value());
            if (op == "is_train") return h.mnist->is_train() ? Qtrue : Qfalse;
        }
        if (h.normalize && op == "call") return wrap_tensor((*h.normalize)(as_tensor(a[0])));
        if (h.tensors) {
            if (op == "get") return wrap_tensor(h.tensors->get(a.count(0)).data);
            if (op == "size") return SIZET2NUM(h.tensors->size().value());
            if (op == "tensor") return wrap_tensor(Tensor(h.tensors->tensor));
            throw Mismatch{};
        }
        if (h.custom) {
            if (op == "schedule") {
                h.custom->self = a[0];
                struct Reset {
                    RubyScheduler& s;
                    ~Reset() { s.self = Qnil; }
                } reset{*h.custom};
                h.custom->step();
                return Qnil;
            }
            if (op == "get_current_lrs") return protect_out(h.custom->current());
            if (op == "step_count") return UINT2NUM(h.custom->count());
            throw Mismatch{};
        }
        if (op == "deserialize" || op == "serialize") return serialize_entry(h, op == "serialize", a[0]);
        if (op == "kind") return rb_str_new_cstr(kind_of(h));
        if (op == "field") return field(h, a);
        if (op == "clone") {
            auto result = create();
            if (h.is_state()) get(result).state = h.param_state().clone();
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
            void* key = as_tensor(a[0]).unsafeGetTensorImpl();
            auto it = opt.state().find(key);
            if (it == opt.state().end() || !it->second) return Qnil;
            auto result = create();
            auto& view = get(result);
            view.opt = h.opt;
            view.state_key = key;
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
// torch::optim::serialize(archive, key, int64_t / std::vector<int64_t>) are not exported by
// libtorch_cpu.so: copied from torch/csrc/api/src/optim/serialize.cpp of v2.15.0.
void write_steps(torch::serialize::OutputArchive& archive, const std::string& key,
                 const std::vector<int64_t>& steps) {
    std::vector<Tensor> tensors;
    tensors.reserve(steps.size());
    for (const auto& step : steps) tensors.push_back(torch::tensor(static_cast<int64_t>(step)));
    torch::optim::serialize(archive, key, tensors);
}

std::vector<int64_t> read_steps(torch::serialize::InputArchive& archive, const std::string& key) {
    std::vector<int64_t> steps;
    std::vector<Tensor> tensors;
    torch::optim::serialize(archive, key, tensors);
    for (const auto& step : tensors) steps.push_back(step.item<int64_t>());
    return steps;
}

// serialize(archive, key, kind, value): kind is int64, int64_list or buffers.
VALUE serialize_value(VALUE, VALUE target, VALUE key, VALUE kind, VALUE value) {
    return checked([&]() -> VALUE {
        auto name = string_arg(key), type = string_arg(kind);
        if (auto* out = output_archive(target)) {
            if (type == "int64") out->write(name, c10::IValue(integer(value)));
            else if (type == "int64_list") write_steps(*out, name, functional::Read<std::vector<int64_t>>::get(value));
            else if (type == "buffers")
                torch::optim::serialize(*out, name, functional::Read<std::vector<Tensor>>::get(value));
            else throw Mismatch{};
            return Qnil;
        }
        auto* in = input_archive(target);
        if (!in) throw Mismatch{};
        if (type == "int64") {
            c10::IValue ivalue;
            in->read(name, ivalue);
            return LL2NUM(ivalue.toInt());
        }
        if (type == "int64_list") return protect_out(read_steps(*in, name));
        if (type == "buffers") {
            std::vector<Tensor> buffers;
            torch::optim::serialize(*in, name, buffers);
            return protect_out(buffers);
        }
        throw Mismatch{};
    });
}

// transforms::Stack: datas (and targets, or nil for TensorExample) are stacked along dim 0.
VALUE stack(VALUE, VALUE datas, VALUE targets) {
    return checked([&]() -> VALUE {
        auto data = functional::Read<std::vector<Tensor>>::get(datas);
        if (NIL_P(targets)) {
            std::vector<torch::data::TensorExample> batch(data.begin(), data.end());
            return wrap_tensor(torch::data::transforms::Stack<torch::data::TensorExample>().apply_batch(batch).data);
        }
        auto target = functional::Read<std::vector<Tensor>>::get(targets);
        TORCH_CHECK(target.size() == data.size(), "Expected one target per example");
        std::vector<torch::data::Example<>> batch;
        for (size_t i = 0; i < data.size(); ++i) batch.emplace_back(data[i], target[i]);
        auto result = torch::data::transforms::Stack<>().apply_batch(batch);
        return rb_assoc_new(wrap_tensor(result.data), wrap_tensor(result.target));
    });
}

// select_rows(tensors, indices): the rows as one batch, equal to stacking select(0, index) of each
// example, or nil when the general path must decide (other index objects, indices out of range,
// layouts index_select does not cover, gradients that should see the views).
VALUE select_rows(VALUE, VALUE list, VALUE indices) {
    return checked([&]() -> VALUE {
        if (!RB_TYPE_P(indices, T_ARRAY) || RARRAY_LEN(indices) == 0) return Qnil;
        auto tensors = functional::Read<std::vector<Tensor>>::get(list);
        int64_t rows = std::numeric_limits<int64_t>::max();
        for (const auto& tensor : tensors) {
            if (!tensor.defined() || tensor.layout() != at::kStrided || tensor.is_quantized() || tensor.is_nested() ||
                tensor.dim() == 0 || tensor.requires_grad())
                return Qnil;
            rows = std::min(rows, tensor.size(0));
        }
        const int64_t count = RARRAY_LEN(indices);
        auto index = at::empty({count}, at::kLong);
        auto* out = index.mutable_data_ptr<int64_t>();
        for (int64_t i = 0; i < count; ++i) {
            VALUE value = RARRAY_AREF(indices, i);
            if (!FIXNUM_P(value) || FIX2LONG(value) < 0 || FIX2LONG(value) >= rows) return Qnil;
            out[i] = FIX2LONG(value);
        }
        std::vector<Tensor> batches;
        for (const auto& tensor : tensors) {
            const int64_t size = tensor.size(0) ? tensor.numel() / tensor.size(0) * count : 0;
            batches.push_back(gvl::compute(size, [&] { return tensor.index_select(0, index.to(tensor.device())); }));
        }
        return protect_out(batches);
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
    rb_define_singleton_method(klass, "serialize", RUBY_METHOD_FUNC(serialize_value), 4);
    rb_define_singleton_method(klass, "stack", RUBY_METHOD_FUNC(stack), 2);
    rb_define_singleton_method(klass, "select_rows", RUBY_METHOD_FUNC(select_rows), 2);
}
