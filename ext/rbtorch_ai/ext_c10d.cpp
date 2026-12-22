// Stage 1.9: torch.distributed C++ API (c10d): stores, ReduceOp, Work, Backend, ProcessGroup,
// group registry, communication hooks and the helpers of Utils.hpp.
//
// Ruby subclasses of C10d::Store, C10d::Backend and C10d::CommHookInterface are C++ subclasses
// whose virtual methods call the Ruby methods defined by the subclass. Such an object may be
// held by LibTorch (ProcessGroup, PrefixStore), so its Ruby object stays alive until the end of
// the process (as the registrations of torch::class_).
#include <torch/csrc/distributed/c10d/Backend.hpp>
#include <torch/csrc/distributed/c10d/FileStore.hpp>
#include <torch/csrc/distributed/c10d/GroupRegistry.hpp>
#include <torch/csrc/distributed/c10d/HashStore.hpp>
#include <torch/csrc/distributed/c10d/PrefixStore.hpp>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <torch/csrc/distributed/c10d/TCPStore.hpp>
#include <torch/csrc/distributed/c10d/Types.hpp>
#include <torch/csrc/distributed/c10d/Utils.hpp>
#include <torch/csrc/distributed/c10d/Window.hpp>
#include <torch/csrc/distributed/c10d/Work.hpp>
#include <torch/csrc/distributed/c10d/comm.hpp>
#include <torch/csrc/distributed/c10d/debug.h>
#include <torch/csrc/distributed/c10d/default_comm_hooks.hpp>
#include "ext_common.hpp"
#include "gvl.hpp"

namespace rbtorch {
namespace lifetime { bool future_box(VALUE, c10::IValue&); }
namespace ext {
namespace {
using StoreP = c10::intrusive_ptr<c10d::Store>;
using WorkP = c10::intrusive_ptr<c10d::Work>;
using BackendP = c10::intrusive_ptr<c10d::Backend>;
using GroupP = c10::intrusive_ptr<c10d::ProcessGroup>;
using OpP = c10::intrusive_ptr<c10d::ReduceOp>;
using WindowP = c10::intrusive_ptr<c10d::Window>;
using OptsP = c10::intrusive_ptr<c10d::Backend::Options>;
using SupP = c10::intrusive_ptr<c10d::_SupplementBase>;
using FutureP = c10::intrusive_ptr<c10::ivalue::Future>;
using Tensors = std::vector<at::Tensor>;

VALUE store_class, hash_store_class, file_store_class, tcp_store_class, prefix_store_class, work_class,
    backend_class, group_class, reduce_op_class, supplement_class, bucket_class, hook_class, options_class, window_class;

FutureP future_arg(VALUE v) {
    c10::IValue box;
    if (!lifetime::future_box(v, box) || !box.isFuture()) throw Mismatch{};
    return box.toFuture();
}
std::vector<std::vector<at::Tensor>> tensor_lists(VALUE v) {
    if (!RB_TYPE_P(v, T_ARRAY)) throw Mismatch{};
    std::vector<std::vector<at::Tensor>> out;
    for (long i = 0; i < RARRAY_LEN(v); ++i) out.push_back(jit::tensors(rb_ary_entry(v, i)));
    return out;
}
VALUE tensor_lists_value(const std::vector<std::vector<at::Tensor>>& v) {
    return list(v, [](const std::vector<at::Tensor>& x) { return jit::tensors_value(x); });
}
// Writes the results of a collective back into the Ruby arrays (the C++ vectors are copies).
void sync_list(VALUE array, const Tensors& values) {
    for (size_t i = 0; i < values.size() && static_cast<long>(i) < RARRAY_LEN(array); ++i)
        rb_ary_store(array, static_cast<long>(i), wrap_tensor(values[i]));
}

// ------------------------------------------------------------------------------------------
// Enums as Symbols.
const char* const op_types[] = {"broadcast", "allreduce", "allreduce_coalesced", "reduce", "allgather",
    "_allgather_base", "allgather_coalesced", "gather", "scatter", "reduce_scatter", "alltoall_base", "alltoall",
    "send", "recv", "recvanysource", "barrier", "_reduce_scatter_base", "coalesced", "_allreduce_sparse",
    "reduce_scatter_tensor_coalesced", "allgather_into_tensor_coalesced"};
c10d::OpType op_type(VALUE v) {
    if (RB_INTEGER_TYPE_P(v)) return static_cast<c10d::OpType>(integer(v));
    std::string n = SYMBOL_P(v) ? rb_id2name(SYM2ID(v)) : str(v);
    if (n == "unknown") return c10d::OpType::UNKNOWN;
    for (size_t i = 0; i < sizeof(op_types) / sizeof(*op_types); ++i)
        if (n == op_types[i]) return static_cast<c10d::OpType>(i);
    TORCH_CHECK(false, "Unknown c10d::OpType: ", n);
}
VALUE op_type_value(c10d::OpType t) {
    auto i = static_cast<size_t>(t);
    return symbol(i < sizeof(op_types) / sizeof(*op_types) ? op_types[i] : "unknown");
}
const char* const red_ops[] = {"sum", "avg", "product", "min", "max", "band", "bor", "bxor", "premul_sum", "unused"};
c10d::ReduceOp::RedOpType red_op(VALUE v) {
    if (RB_INTEGER_TYPE_P(v)) return static_cast<c10d::ReduceOp::RedOpType>(integer(v));
    std::string n = SYMBOL_P(v) ? rb_id2name(SYM2ID(v)) : str(v);
    for (size_t i = 0; i < 10; ++i)
        if (n == red_ops[i]) return static_cast<c10d::ReduceOp::RedOpType>(i);
    TORCH_CHECK(false, "Unknown ReduceOp: ", n);
}
const char* const backend_types[] = {"undefined", "gloo", "nccl", "ucc", "mpi", "xccl", "custom"};
c10d::ProcessGroup::BackendType backend_type(VALUE v) {
    if (RB_INTEGER_TYPE_P(v)) return static_cast<c10d::ProcessGroup::BackendType>(integer(v));
    std::string n = SYMBOL_P(v) ? rb_id2name(SYM2ID(v)) : str(v);
    for (size_t i = 0; i < 7; ++i)
        if (n == backend_types[i]) return static_cast<c10d::ProcessGroup::BackendType>(i);
    TORCH_CHECK(false, "Unknown BackendType: ", n);
}
VALUE backend_type_value(c10d::ProcessGroup::BackendType t) {
    auto i = static_cast<size_t>(t);
    return i < 7 ? symbol(backend_types[i]) : rint(static_cast<int64_t>(i));
}
const char* const debug_levels[] = {"off", "info", "detail"};
const char* const error_types[] = {"success", "timeout", "comm_error", "remote_error"};

// ------------------------------------------------------------------------------------------
// ReduceOp and options.
c10d::ReduceOp& reduce_op_ref(VALUE v) { return *held<OpP>(v); }
c10d::ReduceOp reduce_op(VALUE v) {
    if (NIL_P(v)) return c10d::ReduceOp();
    if (rb_typeddata_is_kind_of(v, &Owned<OpP>::type)) return reduce_op_ref(v);
    return c10d::ReduceOp(red_op(v));
}
VALUE wrap_reduce_op(const c10d::ReduceOp& op) {
    return Owned<OpP>::create(reduce_op_class, c10::make_intrusive<c10d::ReduceOp>(op));
}
VALUE get(VALUE hash, const char* key) {
    return NIL_P(hash) ? Qnil : rb_hash_aref(hash, symbol(key));
}
template <class O>
O options(VALUE h) {
    if (!NIL_P(h) && !RB_TYPE_P(h, T_HASH)) throw Mismatch{};
    O o;
    VALUE v;
    if (!NIL_P(v = get(h, "timeout"))) o.timeout = millis(v);
    if (!NIL_P(v = get(h, "async_op"))) o.asyncOp = RTEST(v);
    if constexpr (std::is_same_v<O, c10d::BroadcastOptions> || std::is_same_v<O, c10d::ReduceOptions>) {
        if (!NIL_P(v = get(h, "root_rank"))) o.rootRank = integer(v);
        if (!NIL_P(v = get(h, "root_tensor"))) o.rootTensor = integer(v);
    }
    if constexpr (std::is_same_v<O, c10d::GatherOptions> || std::is_same_v<O, c10d::ScatterOptions>) {
        if (!NIL_P(v = get(h, "root_rank"))) o.rootRank = integer(v);
    }
    if constexpr (std::is_same_v<O, c10d::AllreduceOptions> || std::is_same_v<O, c10d::AllreduceCoalescedOptions> ||
                  std::is_same_v<O, c10d::ReduceOptions> || std::is_same_v<O, c10d::ReduceScatterOptions>) {
        if (!NIL_P(v = get(h, "reduce_op"))) o.reduceOp = reduce_op(v);
    }
    if constexpr (std::is_same_v<O, c10d::AllreduceOptions> || std::is_same_v<O, c10d::AllreduceCoalescedOptions>) {
        if (!NIL_P(v = get(h, "sparse_indices"))) o.sparseIndices = jit::tensor_arg(v);
    }
    if constexpr (std::is_same_v<O, c10d::BarrierOptions>) {
        if (!NIL_P(v = get(h, "device_ids"))) {
            o.device_ids.clear();
            for (auto i : jit::ints(v)) o.device_ids.push_back(i);
        }
    }
    return o;
}
template <class O>
VALUE options_value(const O& o) {
    VALUE h = rb_hash_new();
    rb_hash_aset(h, symbol("timeout"), millis_value(o.timeout));
    rb_hash_aset(h, symbol("async_op"), flag(o.asyncOp));
    if constexpr (std::is_same_v<O, c10d::BroadcastOptions> || std::is_same_v<O, c10d::ReduceOptions>) {
        rb_hash_aset(h, symbol("root_rank"), rint(o.rootRank));
        rb_hash_aset(h, symbol("root_tensor"), rint(o.rootTensor));
    }
    if constexpr (std::is_same_v<O, c10d::GatherOptions> || std::is_same_v<O, c10d::ScatterOptions>)
        rb_hash_aset(h, symbol("root_rank"), rint(o.rootRank));
    if constexpr (std::is_same_v<O, c10d::AllreduceOptions> || std::is_same_v<O, c10d::AllreduceCoalescedOptions> ||
                  std::is_same_v<O, c10d::ReduceOptions> || std::is_same_v<O, c10d::ReduceScatterOptions>)
        rb_hash_aset(h, symbol("reduce_op"), wrap_reduce_op(o.reduceOp));
    if constexpr (std::is_same_v<O, c10d::BarrierOptions>) {
        VALUE ids = array();
        for (auto i : o.device_ids) push(ids, rint(i));
        rb_hash_aset(h, symbol("device_ids"), ids);
    }
    return h;
}

// PutOptions, SignalOptions, WaitSignalOptions: {timeout:, hints:}.
std::unordered_map<std::string, std::string> string_map(VALUE hash) {
    if (!RB_TYPE_P(hash, T_HASH)) throw Mismatch{};
    std::unordered_map<std::string, std::string> out;
    VALUE keys = rb_funcall(hash, rb_intern("keys"), 0);
    for (long i = 0; i < RARRAY_LEN(keys); ++i) {
        VALUE k = rb_ary_entry(keys, i);
        out[SYMBOL_P(k) ? rb_id2name(SYM2ID(k)) : str(k)] = str(rb_hash_aref(hash, k));
    }
    return out;
}
VALUE string_map_value(const std::unordered_map<std::string, std::string>& map) {
    VALUE h = rb_hash_new();
    for (auto& [k, v] : std::map<std::string, std::string>(map.begin(), map.end())) rb_hash_aset(h, rstr(k), rstr(v));
    return h;
}
template <class O>
O window_options(VALUE h) {
    if (!NIL_P(h) && !RB_TYPE_P(h, T_HASH)) throw Mismatch{};
    O o;
    VALUE v;
    if (!NIL_P(v = get(h, "timeout"))) o.timeout = millis(v);
    if (!NIL_P(v = get(h, "hints"))) o.hints = string_map(v);
    return o;
}
template <class O>
VALUE window_options_value(const O& o) {
    VALUE h = rb_hash_new();
    rb_hash_aset(h, symbol("timeout"), millis_value(o.timeout));
    rb_hash_aset(h, symbol("hints"), string_map_value(o.hints));
    return h;
}
// ReconfigureOptions: {uuid:, handles:, timeout:, hints:}; an Array orders the ranks, a Set does not.
c10d::ReconfigureOptions reconfigure_options(VALUE h) {
    if (!RB_TYPE_P(h, T_HASH)) throw Mismatch{};
    c10d::ReconfigureOptions o;
    VALUE v;
    if (!NIL_P(v = get(h, "uuid"))) o.uuid = integer(v);
    if (!NIL_P(v = get(h, "handles"))) {
        if (RB_TYPE_P(v, T_ARRAY)) {
            o.handles = jit::strings(v);
        } else {
            auto items = [&] { return rb_funcall(v, rb_intern("to_a"), 0); };
            auto names = jit::strings(protect(items));
            o.handles = std::unordered_set<std::string>(names.begin(), names.end());
        }
    }
    if (!NIL_P(v = get(h, "timeout"))) o.timeout = millis(v);
    if (!NIL_P(v = get(h, "hints"))) o.hints = string_map(v);
    return o;
}
VALUE reconfigure_options_value(const c10d::ReconfigureOptions& o) {
    VALUE h = rb_hash_new();
    rb_hash_aset(h, symbol("uuid"), rint(o.uuid));
    VALUE handles;
    if (auto ordered = std::get_if<std::vector<std::string>>(&o.handles)) {
        handles = jit::strings_value(*ordered);
    } else {
        auto& set = std::get<std::unordered_set<std::string>>(o.handles);
        std::vector<std::string> names(set.begin(), set.end());
        std::sort(names.begin(), names.end());
        VALUE items = jit::strings_value(names);
        auto convert = [&] { return rb_funcall(items, rb_intern("to_set"), 0); };
        handles = protect(convert);
    }
    rb_hash_aset(h, symbol("handles"), handles);
    rb_hash_aset(h, symbol("timeout"), o.timeout ? millis_value(*o.timeout) : Qnil);
    rb_hash_aset(h, symbol("hints"), string_map_value(o.hints));
    return h;
}

// ------------------------------------------------------------------------------------------
// Work.
VALUE wrap_work(WorkP w) { return w ? Owned<WorkP>::create(work_class, std::move(w)) : Qnil; }
WorkP work_arg(VALUE v) { return held<WorkP>(v); }

// ------------------------------------------------------------------------------------------
// Hooks.hpp: the argument structs are Hashes. A hook given to a Ruby Backend subclass is a Proc
// that calls the C++ std::function.
const char* const hook_ops[] = {"send", "recv", "broadcast", "allreduce", "reduce", "allgather", "reduce_scatter",
    "alltoall", "barrier", "scatter", "gather", "split", "new_window", "allreduce_coalesced", "allgather_base",
    "allgather_coalesced", "allgather_into_tensor_coalesced", "reduce_scatter_base", "reduce_scatter_tensor_coalesced",
    "alltoall_base", "unknown"};
c10d::HookOpName hook_op(VALUE v) {
    std::string n = SYMBOL_P(v) ? rb_id2name(SYM2ID(v)) : str(v);
    for (size_t i = 0; i < std::size(hook_ops); ++i)
        if (n == hook_ops[i]) return static_cast<c10d::HookOpName>(i);
    TORCH_CHECK(false, "Unknown HookOpName: ", n);
}
VALUE hook_op_value(c10d::HookOpName n) { return symbol(hook_ops[static_cast<size_t>(n)]); }
VALUE hash_of(std::initializer_list<std::pair<const char*, VALUE>> items) {
    VALUE h = rb_hash_new();
    for (auto& [k, v] : items) rb_hash_aset(h, symbol(k), v);
    return h;
}
VALUE hook_args(const c10d::PreHookArgs& a) {
    return hash_of({{"name", hook_op_value(a.name)}, {"async_op", flag(a.async_op)},
                    {"input_tensors", jit::tensors_value(a.input_tensors)},
                    {"output_tensors", jit::tensors_value(a.output_tensors)}, {"root", rint(a.root)}, {"op_id", rint(a.op_id)}});
}
VALUE hook_args(const c10d::PostHookArgs& a) {
    return hash_of({{"name", hook_op_value(a.name)}, {"async_op", flag(a.async_op)}, {"work", wrap_work(a.work)},
                    {"op_id", rint(a.op_id)}});
}
VALUE hook_args(const c10d::CompletionHookArgs& a) {
    return hash_of({{"completion_key", ULL2NUM(a.completionKey)}, {"duration_ms", a.duration_ms ? DBL2NUM(*a.duration_ms) : Qnil}});
}
// The Ruby hook of register_*_hook(id) { |args| }: kept by the C++ function, called with the GVL.
template <class Args>
std::function<void(const Args&)> ruby_hook(VALUE callable) {
    auto held = std::make_shared<gvl::Held>(callable);
    return [held](const Args& args) { gvl::with_gvl([&] { call(held->get(), {hook_args(args)}); }); };
}
c10d::AbortHook ruby_abort_hook(VALUE callable) {
    auto held = std::make_shared<gvl::Held>(callable);
    return [held] { gvl::with_gvl([&] { call(held->get(), {}); }); };
}
using HookCall = std::function<void(VALUE)>;
VALUE hook_proc(HookCall f) {
    static VALUE holder = [] {
        VALUE k = define_class("C10d::HookFunction");
        rb_gc_register_mark_object(k);
        return k;
    }();
    VALUE data = Owned<HookCall>::create(holder, std::move(f));
    return rb_proc_new(+[](RB_BLOCK_CALL_FUNC_ARGLIST(argument, function)) -> VALUE {
        return checked([&] {
            Owned<HookCall>::get(function)(argc ? argument : Qnil);
            return Qnil;
        });
    }, data);
}
VALUE block_arg(int argc, VALUE* argv, int index) {
    if (argc > index) return argv[index];
    TORCH_CHECK(rb_block_given_p(), "A block or a callable is required");
    return rb_block_proc();
}

// ------------------------------------------------------------------------------------------
// Ruby subclasses: does the Ruby class of self define the method below the binding class?
bool overrides(VALUE self, VALUE base, const char* name) {
    VALUE m = rb_funcall(self, rb_intern("method"), 1, symbol(name));
    VALUE owner = rb_funcall(m, rb_intern("owner"), 0);
    return owner != base && RTEST(rb_funcall(owner, rb_intern("<="), 1, base));
}
VALUE invoke(VALUE self, const char* name, std::initializer_list<VALUE> args) {
    auto f = [&] { return rb_funcallv(self, rb_intern(name), static_cast<int>(args.size()), args.begin()); };
    return protect(f);
}

struct RubyStore final : c10d::Store {
    VALUE self = Qnil;
    using c10d::Store::Store;
    [[noreturn]] void missing(const char* name) const {
        C10_THROW_ERROR(NotImplementedError, std::string("Ruby Store subclass does not define ") + name);
    }
    bool has(const char* name) const { return overrides(self, store_class, name); }
    c10::intrusive_ptr<c10d::Store> clone() override {
        if (!has("clone")) missing("clone");
        return held<StoreP>(invoke(self, "clone", {}));
    }
    void set(const std::string& key, const std::vector<uint8_t>& value) override {
        if (!has("set")) missing("set");
        invoke(self, "set", {rstr(key), bytes_value(value)});
    }
    std::vector<uint8_t> compareSet(const std::string& key, const std::vector<uint8_t>& current,
                                    const std::vector<uint8_t>& desired) override {
        if (!has("compare_set")) return c10d::Store::compareSet(key, current, desired);
        return byte_vector(invoke(self, "compare_set", {rstr(key), bytes_value(current), bytes_value(desired)}));
    }
    std::vector<uint8_t> get(const std::string& key) override {
        if (!has("get")) missing("get");
        return byte_vector(invoke(self, "get", {rstr(key)}));
    }
    int64_t add(const std::string& key, int64_t value) override {
        if (!has("add")) missing("add");
        return integer(invoke(self, "add", {rstr(key), rint(value)}));
    }
    bool deleteKey(const std::string& key) override {
        if (!has("delete_key")) missing("delete_key");
        return RTEST(invoke(self, "delete_key", {rstr(key)}));
    }
    bool check(const std::vector<std::string>& keys) override {
        if (!has("check")) missing("check");
        return RTEST(invoke(self, "check", {jit::strings_value(keys)}));
    }
    int64_t getNumKeys() override {
        if (!has("get_num_keys")) missing("get_num_keys");
        return integer(invoke(self, "get_num_keys", {}));
    }
    void wait(const std::vector<std::string>& keys) override {
        if (!has("wait")) missing("wait");
        invoke(self, "wait", {jit::strings_value(keys)});
    }
    void wait(const std::vector<std::string>& keys, const std::chrono::milliseconds& timeout) override {
        if (!has("wait")) missing("wait");
        invoke(self, "wait", {jit::strings_value(keys), millis_value(timeout)});
    }
    std::vector<std::string> listKeys() override {
        if (!has("list_keys")) return c10d::Store::listKeys();
        return jit::strings(invoke(self, "list_keys", {}));
    }
    void barrier(const std::string& key, int64_t world_size, const std::chrono::milliseconds& timeout) override {
        if (!has("barrier")) return c10d::Store::barrier(key, world_size, timeout);
        invoke(self, "barrier", {rstr(key), rint(world_size), millis_value(timeout)});
    }
};

c10d::Store& store_ref(VALUE v) { return *held<StoreP>(v); }
VALUE wrap_store(StoreP s) {
    if (!s) return Qnil;
    if (auto r = dynamic_cast<RubyStore*>(s.get())) return r->self;
    VALUE k = dynamic_cast<c10d::PrefixStore*>(s.get()) ? prefix_store_class
            : dynamic_cast<c10d::TCPStore*>(s.get()) ? tcp_store_class
            : dynamic_cast<c10d::FileStore*>(s.get()) ? file_store_class
            : dynamic_cast<c10d::HashStore*>(s.get()) ? hash_store_class : store_class;
    return Owned<StoreP>::create(k, std::move(s));
}
// Direct call of a pure virtual method on a Ruby subclass that does not define it.
void check_not_ruby(VALUE self, const char* name) {
    if (dynamic_cast<RubyStore*>(held<StoreP>(self).get()))
        C10_THROW_ERROR(NotImplementedError, std::string("Ruby Store subclass does not define ") + name);
}

void register_stores(VALUE c10d) {
    store_class = define_class("C10d::Store");
    rb_gc_register_mark_object(store_class);
    // Store() / Store(timeout) / Store(const Store&) / Store(Store&&): only for Ruby subclasses.
    rb_define_alloc_func(store_class, +[](VALUE klass) {
        return checked([&] { return Owned<StoreP>::create(klass, StoreP()); });
    });
    XDEF(store_class, "initialize", 0, 1, {
        TORCH_CHECK(rb_obj_class(self) != store_class, "c10d::Store is abstract: subclass it in Ruby");
        StoreP s;
        if (argc && rb_typeddata_is_kind_of(argv[0], &Owned<StoreP>::type)) {
            auto r = c10::make_intrusive<RubyStore>(store_ref(argv[0]).getTimeout());  // copy: the timeout
            s = r;
        } else {
            s = argc && !NIL_P(argv[0]) ? StoreP(c10::make_intrusive<RubyStore>(millis(argv[0])))
                                        : StoreP(c10::make_intrusive<RubyStore>());
        }
        static_cast<RubyStore*>(s.get())->self = self;
        rb_gc_register_mark_object(self);
        Owned<StoreP>::get(self) = s;
        return self;
    });
    XDEF(store_class, "clone", 0, 0, check_not_ruby(self, "clone"); return wrap_store(store_ref(self).clone()););
    // set(key, String) is the non-virtual std::string overload; Array of bytes uses the vector one.
    XDEF(store_class, "set", 2, 2, {
        check_not_ruby(self, "set");
        if (RB_TYPE_P(argv[1], T_STRING)) store_ref(self).set(str(argv[0]), std::string(RSTRING_PTR(argv[1]), RSTRING_LEN(argv[1])));
        else store_ref(self).set(str(argv[0]), byte_vector(argv[1]));
        return Qnil;
    });
    XDEF(store_class, "compare_set", 3, 3, {
        if (RB_TYPE_P(argv[1], T_STRING) && RB_TYPE_P(argv[2], T_STRING)) {
            auto r = store_ref(self).compareSet(str(argv[0]), std::string(RSTRING_PTR(argv[1]), RSTRING_LEN(argv[1])),
                                                std::string(RSTRING_PTR(argv[2]), RSTRING_LEN(argv[2])));
            return jit::bytes(r.data(), r.size());
        }
        return bytes_value(store_ref(self).compareSet(str(argv[0]), byte_vector(argv[1]), byte_vector(argv[2])));
    });
    XDEF(store_class, "get", 1, 1, check_not_ruby(self, "get"); return bytes_value(store_ref(self).get(str(argv[0]))););
    XDEF(store_class, "get_to_str", 1, 1, return rstr(store_ref(self).get_to_str(str(argv[0]))););
    XDEF(store_class, "add", 2, 2, check_not_ruby(self, "add"); return rint(store_ref(self).add(str(argv[0]), integer(argv[1]))););
    XDEF(store_class, "delete_key", 1, 1, check_not_ruby(self, "delete_key"); return flag(store_ref(self).deleteKey(str(argv[0]))););
    XDEF(store_class, "check", 1, 1, check_not_ruby(self, "check"); return flag(store_ref(self).check(jit::strings(argv[0]))););
    XDEF(store_class, "get_num_keys", 0, 0, check_not_ruby(self, "get_num_keys"); return rint(store_ref(self).getNumKeys()););
    XDEF(store_class, "wait", 1, 2, {
        check_not_ruby(self, "wait");
        auto keys = jit::strings(argv[0]);
        if (argc == 2) store_ref(self).wait(keys, millis(argv[1]));
        else store_ref(self).wait(keys);
        return Qnil;
    });
    XDEF(store_class, "get_timeout", 0, 0, return millis_value(store_ref(self).getTimeout()););
    XDEF(store_class, "set_timeout", 1, 1, store_ref(self).setTimeout(millis(argv[0])); return Qnil;);
    XDEF(store_class, "watch_key", 1, 1, {
        VALUE block = rb_block_proc();
        rb_gc_register_mark_object(block);
        store_ref(self).watchKey(str(argv[0]), [block](std::optional<std::string> a, std::optional<std::string> b) {
            call(block, {a ? rstr(*a) : Qnil, b ? rstr(*b) : Qnil});
        });
        return Qnil;
    });
    XDEF(store_class, "append", 2, 2, store_ref(self).append(str(argv[0]), byte_vector(argv[1])); return Qnil;);
    XDEF(store_class, "multi_get", 1, 1,
         return list(store_ref(self).multiGet(jit::strings(argv[0])), [](const std::vector<uint8_t>& b) { return bytes_value(b); }););
    XDEF(store_class, "multi_set", 2, 2, {
        std::vector<std::vector<uint8_t>> values;
        for (long i = 0; i < RARRAY_LEN(argv[1]); ++i) values.push_back(byte_vector(rb_ary_entry(argv[1], i)));
        store_ref(self).multiSet(jit::strings(argv[0]), values);
        return Qnil;
    });
    XDEF(store_class, "has_extended_api", 0, 0, return flag(store_ref(self).hasExtendedApi()););
    XDEF(store_class, "queue_push", 2, 2, store_ref(self).queuePush(str(argv[0]), byte_vector(argv[1])); return Qnil;);
    XDEF(store_class, "queue_pop", 1, 2, return bytes_value(store_ref(self).queuePop(str(argv[0]), argc < 2 || RTEST(argv[1]))););
    XDEF(store_class, "queue_len", 1, 1, return rint(store_ref(self).queueLen(str(argv[0]))););
    // The base bodies are called for a Ruby subclass, so that its method can use super.
    XDEF(store_class, "list_keys", 0, 0, {
        auto& s = store_ref(self);
        auto keys = dynamic_cast<RubyStore*>(&s) ? s.c10d::Store::listKeys() : s.listKeys();
        std::sort(keys.begin(), keys.end());
        return jit::strings_value(keys);
    });
    XDEF(store_class, "barrier", 2, 3, {
        auto& s = store_ref(self);
        auto key = str(argv[0]);
        auto size = integer(argv[1]);
        if (dynamic_cast<RubyStore*>(&s)) s.c10d::Store::barrier(key, size, argc == 3 ? millis(argv[2]) : s.getTimeout());
        else if (argc == 3) s.barrier(key, size, millis(argv[2]));
        else static_cast<c10d::Store&>(s).barrier(key, size);
        return Qnil;
    });
    XDEF(store_class, "close", 0, 0, Owned<StoreP>::get(self).reset(); return Qnil;);

    hash_store_class = define_class("C10d::HashStore", store_class);
    XSDEF(hash_store_class, "new", 0, 0, return wrap_store(c10::make_intrusive<c10d::HashStore>()););
    file_store_class = define_class("C10d::FileStore", store_class);
    XSDEF(file_store_class, "new", 2, 2, return wrap_store(c10::make_intrusive<c10d::FileStore>(jit::path_arg(argv[0]), static_cast<int>(integer(argv[1])))););
    XDEF(file_store_class, "get_path", 0, 0, return rstr(static_cast<c10d::FileStore&>(store_ref(self)).getPath()););
    prefix_store_class = define_class("C10d::PrefixStore", store_class);
    XSDEF(prefix_store_class, "new", 2, 2, return wrap_store(c10::make_intrusive<c10d::PrefixStore>(str(argv[0]), held<StoreP>(argv[1]))););
    XDEF(prefix_store_class, "get_underlying_store", 0, 0,
         return wrap_store(static_cast<c10d::PrefixStore&>(store_ref(self)).getUnderlyingStore()););
    XDEF(prefix_store_class, "get_underlying_non_prefix_store", 0, 0,
         return wrap_store(static_cast<c10d::PrefixStore&>(store_ref(self)).getUnderlyingNonPrefixStore()););
    tcp_store_class = define_class("C10d::TCPStore", store_class);
    // TCPStore.new(host, port:, is_server:, num_workers:, wait_workers:, timeout:, multi_tenant:,
    //              master_listen_fd:, use_libuv:) (TCPStoreOptions fields).
    XSDEF(tcp_store_class, "new", 1, 2, {
        c10d::TCPStoreOptions o;
        VALUE h = argc == 2 ? argv[1] : Qnil;
        VALUE v;
        if (!NIL_P(v = get(h, "port"))) o.port = static_cast<uint16_t>(integer(v));
        if (!NIL_P(v = get(h, "is_server"))) o.isServer = RTEST(v);
        if (!NIL_P(v = get(h, "num_workers"))) o.numWorkers = size_arg(v);
        if (!NIL_P(v = get(h, "wait_workers"))) o.waitWorkers = RTEST(v);
        if (!NIL_P(v = get(h, "timeout"))) o.timeout = millis(v);
        if (!NIL_P(v = get(h, "multi_tenant"))) o.multiTenant = RTEST(v);
        if (!NIL_P(v = get(h, "master_listen_fd"))) o.masterListenFd = static_cast<int>(integer(v));
        if (!NIL_P(v = get(h, "use_libuv"))) o.useLibUV = RTEST(v);
        auto host = str(argv[0]);
        return wrap_store(c10::make_intrusive<c10d::TCPStore>(host, o));
    });
    auto tcp = [](VALUE v) -> c10d::TCPStore& { return static_cast<c10d::TCPStore&>(store_ref(v)); };
    (void)tcp;
    XDEF(tcp_store_class, "get_host", 0, 0, return rstr(static_cast<c10d::TCPStore&>(store_ref(self)).getHost()););
    XDEF(tcp_store_class, "get_port", 0, 0, return rint(static_cast<c10d::TCPStore&>(store_ref(self)).getPort()););
    XDEF(tcp_store_class, "is_lib_uv_backend", 0, 0, return flag(static_cast<c10d::TCPStore&>(store_ref(self)).isLibUvBackend()););
    XDEF(tcp_store_class, "repr", 0, 0, return rstr(static_cast<c10d::TCPStore&>(store_ref(self)).repr()););
    XDEF(tcp_store_class, "wait_for_workers", 0, 0, static_cast<c10d::TCPStore&>(store_ref(self)).waitForWorkers(); return Qnil;);
    XDEF(tcp_store_class, "_split_set", 2, 2,
         static_cast<c10d::TCPStore&>(store_ref(self))._splitSet(str(argv[0]), byte_vector(argv[1])); return Qnil;);

    // StoreTimeoutGuard(store, timeout): the block runs with the timeout, close restores it.
    VALUE guard = define_class("C10d::StoreTimeoutGuard");
    using GuardH = Owned<c10d::StoreTimeoutGuard>;
    rb_define_singleton_method(guard, "new", rbtorch::Method2([](VALUE klass, VALUE store, VALUE timeout) -> VALUE {
        VALUE obj = checked([&] { return GuardH::create(klass, store_ref(store), millis(timeout)); });
        rb_iv_set(obj, "@store", store);
        if (!rb_block_given_p()) return obj;
        return rb_ensure(RUBY_METHOD_FUNC(rb_yield), obj, RUBY_METHOD_FUNC(GuardH::close), obj);
    }), 2);
    rb_define_method(guard, "close", RUBY_METHOD_FUNC(GuardH::close), 0);
    (void)c10d;
}

// ------------------------------------------------------------------------------------------
// ReduceOp, supplements, Work.
void register_types(VALUE c10d) {
    supplement_class = define_class("C10d::SupplementBase");
    VALUE pre_mul = define_class("C10d::PreMulSumSupplement", supplement_class);
    rb_define_const(c10d, "NCCLPreMulSumSupplement", pre_mul);  // alias, as in Types.hpp
    XSDEF(pre_mul, "new", 1, 1, {
        if (rb_typeddata_is_kind_of(argv[0], &type_descriptor))
            return Owned<SupP>::create(self, c10::make_intrusive<c10d::PreMulSumSupplement>(tensor(argv[0])));
        return Owned<SupP>::create(self, c10::make_intrusive<c10d::PreMulSumSupplement>(NUM2DBL(rb_to_float(argv[0]))));
    });
    XDEF(pre_mul, "double_factor", 0, 0,
         return DBL2NUM(static_cast<c10d::PreMulSumSupplement&>(*held<SupP>(self)).double_factor););
    XDEF(pre_mul, "tensor_factor", 0, 0, {
        auto& t = static_cast<c10d::PreMulSumSupplement&>(*held<SupP>(self)).tensor_factor;
        return t.defined() ? wrap_tensor(t) : Qnil;
    });
    XDEF(supplement_class, "close", 0, 0, Owned<SupP>::get(self).reset(); return Qnil;);  // ~_SupplementBase

    reduce_op_class = define_class("C10d::ReduceOp");
    rb_gc_register_mark_object(reduce_op_class);
    // ReduceOp(), ReduceOp(RedOpType), ReduceOp(RedOpType, supplement), ReduceOp(const ReduceOp&).
    XSDEF(reduce_op_class, "new", 0, 2, {
        if (argc == 0) return Owned<OpP>::create(self, c10::make_intrusive<c10d::ReduceOp>());
        if (rb_typeddata_is_kind_of(argv[0], &Owned<OpP>::type))
            return Owned<OpP>::create(self, c10::make_intrusive<c10d::ReduceOp>(reduce_op_ref(argv[0])));
        if (argc == 2)
            return Owned<OpP>::create(self, c10::make_intrusive<c10d::ReduceOp>(red_op(argv[0]), held<SupP>(argv[1])));
        return Owned<OpP>::create(self, c10::make_intrusive<c10d::ReduceOp>(red_op(argv[0])));
    });
    XDEF(reduce_op_class, "to_i", 0, 0, return rint(static_cast<c10d::ReduceOp::RedOpType>(reduce_op_ref(self))););
    XDEF(reduce_op_class, "op", 0, 0, return symbol(red_ops[static_cast<int>(reduce_op_ref(self).op_)]););
    XDEF(reduce_op_class, "==", 1, 1, {
        auto& op = reduce_op_ref(self);
        if (rb_typeddata_is_kind_of(argv[0], &Owned<OpP>::type)) return flag(op.operator==(reduce_op_ref(argv[0])));
        if (RB_INTEGER_TYPE_P(argv[0])) return flag(op == static_cast<std::uint8_t>(integer(argv[0])));
        return flag(op == red_op(argv[0]));
    });
    XDEF(reduce_op_class, "assign", 1, 2, {
        auto& op = reduce_op_ref(self);
        if (argc == 2 && RTEST(argv[1])) op = std::move(reduce_op_ref(argv[0]));
        else op = reduce_op_ref(argv[0]);
        return self;
    });
    XDEF(reduce_op_class, "supplement", 0, 0, {
        auto& s = reduce_op_ref(self).supplement_;
        return s ? Owned<SupP>::create(rb_path2class("RbTorchAI::C10d::PreMulSumSupplement"), s) : Qnil;
    });
    XDEF(reduce_op_class, "close", 0, 0, Owned<OpP>::get(self).reset(); return Qnil;);

    // makePreMulSum<T>(factor): T = double or at::Tensor.
    XSDEF(c10d, "make_pre_mul_sum", 1, 1, {
        if (rb_typeddata_is_kind_of(argv[0], &type_descriptor)) return wrap_reduce_op(c10d::makePreMulSum(at::Tensor(tensor(argv[0]))));
        return wrap_reduce_op(c10d::makePreMulSum(NUM2DBL(rb_to_float(argv[0]))));
    });
    XSDEF(c10d, "is_complex_view_as_real_allowed", 1, 1, return flag(c10d::isComplexViewAsRealAllowed(reduce_op(argv[0]))););

    work_class = define_class("C10d::Work");
    rb_gc_register_mark_object(work_class);
    // Work(rank = -1, op_type = :unknown, profiling_title = nil, input_tensors = nil)
    XSDEF(work_class, "new", 0, 4, {
        int rank = argc > 0 ? static_cast<int>(integer(argv[0])) : -1;
        auto type = argc > 1 ? op_type(argv[1]) : c10d::OpType::UNKNOWN;
        std::string title = argc > 2 && !NIL_P(argv[2]) ? str(argv[2]) : "";
        std::optional<Tensors> inputs;
        if (argc > 3 && !NIL_P(argv[3])) inputs = jit::tensors(argv[3]);
        auto w = c10::make_intrusive<c10d::Work>(rank, type, title.empty() ? nullptr : title.c_str(), inputs);
        return Owned<WorkP>::create(self, std::move(w));
    });
    XSDEF(work_class, "create_from_future", 1, 1, return wrap_work(c10d::Work::create_from_future(future_arg(argv[0]))););
    XDEF(work_class, "is_completed", 0, 0, return flag(work_arg(self)->isCompleted()););
    XDEF(work_class, "is_success", 0, 0, return flag(work_arg(self)->isSuccess()););
    XDEF(work_class, "exception", 0, 0, {
        auto e = work_arg(self)->exception();
        if (!e) return Qnil;
        try {
            std::rethrow_exception(e);
        } catch (const std::exception& error) {
            return rstr(error.what());
        }
    });
    XDEF(work_class, "source_rank", 0, 0, return INT2NUM(work_arg(self)->sourceRank()););
    XDEF(work_class, "result", 0, 0, return jit::tensors_value(work_arg(self)->result()););
    XDEF(work_class, "synchronize", 0, 0, work_arg(self)->synchronize(); return Qnil;);
    XDEF(work_class, "wait", 0, 1, {
        auto w = work_arg(self);
        return flag(argc ? w->wait(millis(argv[0])) : w->wait());
    });
    XDEF(work_class, "abort", 0, 0, work_arg(self)->abort(); return Qnil;);
    XDEF(work_class, "get_future", 0, 0, return jit::wrap_future(work_arg(self)->getFuture()););
    XDEF(work_class, "get_future_result", 0, 0, return jit::wrap_future(work_arg(self)->getFutureResult()););
    XDEF(work_class, "get_duration", 0, 0, return DBL2NUM(work_arg(self)->getDuration()););
    XDEF(work_class, "get_sequencenumber", 0, 0, return ULL2NUM(work_arg(self)->getSequencenumber()););
    XDEF(work_class, "retrieve_op_type", 0, 0, return op_type_value(work_arg(self)->retrieveOpType()););
    XDEF(work_class, "block_current_stream", 0, 0, work_arg(self)->blockCurrentStream(); return Qnil;);
    XDEF(work_class, "get_timeout", 0, 0, return millis_value(work_arg(self)->getTimeout()););
    XDEF(work_class, "get_completion_key", 0, 0, return ULL2NUM(work_arg(self)->getCompletionKey()););
    XSDEF(c10d, "set_comm_profiling_name", 1, 1, c10d::set_comm_profiling_name(str(argv[0])); return Qnil;);
    XSDEF(c10d, "get_comm_profiling_name", 0, 0, return rstr(c10d::get_comm_profiling_name()););
    XDEF(work_class, "close", 0, 0, Owned<WorkP>::get(self).reset(); return Qnil;);  // ~Work

    VALUE info = define_class("C10d::WorkInfo");
    using InfoH = Owned<std::shared_ptr<c10d::WorkInfo>>;
    // WorkInfo(op_type, seq, time_started, time_finished, active_duration): times as Float seconds
    // of std::chrono::steady_clock (LibTorch 2.15; system_clock in 2.8).
    XSDEF(info, "new", 5, 5, {
        using Clock = std::chrono::steady_clock;
        auto at = [](VALUE v) {
            return Clock::time_point(std::chrono::duration_cast<Clock::duration>(
                std::chrono::duration<double>(NUM2DBL(rb_to_float(v)))));
        };
        return InfoH::create(self, std::make_shared<c10d::WorkInfo>(op_type(argv[0]), NUM2ULL(argv[1]), at(argv[2]), at(argv[3]),
                                                                    std::chrono::duration<float>(NUM2DBL(rb_to_float(argv[4])))));
    });
    XDEF(info, "op_type", 0, 0, return op_type_value(InfoH::get(self)->opType););
    XDEF(info, "seq", 0, 0, return ULL2NUM(InfoH::get(self)->seq););
    XDEF(info, "active_duration", 0, 0, return DBL2NUM(InfoH::get(self)->activeDuration.count()););
    XSDEF(c10d, "op_type_to_string", 1, 1, return rstr(c10d::opTypeToString(op_type(argv[0]))););
    XSDEF(c10d, "is_p2p_op", 1, 2, return flag(c10d::isP2POp(op_type(argv[0]), argc == 2 && RTEST(argv[1]))););
}

// ------------------------------------------------------------------------------------------
// Window: C++ windows returned by a backend and Ruby subclasses.
const char* const window_access[] = {"unified", "separate"};
struct RubyWindow final : c10d::Window {
    VALUE self = Qnil;
    bool has(const char* name) const { return overrides(self, window_class, name); }
    static WorkP work(VALUE v) { return NIL_P(v) ? WorkP() : work_arg(v); }
    void tensor_register(const at::Tensor& tensor, bool owning) override {
        if (!has("tensor_register")) return c10d::Window::tensor_register(tensor, owning);
        invoke(self, "tensor_register", {wrap_tensor(tensor), flag(owning)});
    }
    void tensor_deregister() override {
        if (!has("tensor_deregister")) return c10d::Window::tensor_deregister();
        invoke(self, "tensor_deregister", {});
    }
    WorkP put(const at::Tensor& tensor, int64_t rank, int64_t offset, bool async, const c10d::PutOptions& o) override {
        if (!has("put")) return c10d::Window::put(tensor, rank, offset, async, o);
        return work(invoke(self, "put", {wrap_tensor(tensor), rint(rank), rint(offset), flag(async), window_options_value(o)}));
    }
    at::Tensor map_remote_tensor(int64_t rank) override {
        if (!has("map_remote_tensor")) return c10d::Window::map_remote_tensor(rank);
        return jit::tensor_arg(invoke(self, "map_remote_tensor", {rint(rank)}));
    }
    WorkP signal(int64_t rank, bool async, const c10d::SignalOptions& o) override {
        if (!has("signal")) return c10d::Window::signal(rank, async, o);
        return work(invoke(self, "signal", {rint(rank), flag(async), window_options_value(o)}));
    }
    WorkP wait_signal(int64_t rank, bool async, const c10d::WaitSignalOptions& o) override {
        if (!has("wait_signal")) return c10d::Window::wait_signal(rank, async, o);
        return work(invoke(self, "wait_signal", {rint(rank), flag(async), window_options_value(o)}));
    }
    c10d::WindowAttr get_attr(int64_t rank) override {
        if (!has("get_attr")) return c10d::Window::get_attr(rank);
        VALUE v = get(invoke(self, "get_attr", {rint(rank)}), "access_type");
        return {is_symbol(v, "separate") ? c10d::WindowAccessType::SEPARATE : c10d::WindowAccessType::UNIFIED};
    }
};
VALUE wrap_window(WindowP w) {
    if (!w) return Qnil;
    if (auto r = dynamic_cast<RubyWindow*>(w.get())) return r->self;
    return Owned<WindowP>::create(window_class, std::move(w));
}
#define WINDOW(self, call) \
    (dynamic_cast<RubyWindow*>(held<WindowP>(self).get()) ? held<WindowP>(self)->c10d::Window::call : held<WindowP>(self)->call)
void register_window(VALUE) {
    window_class = define_class("C10d::Window");
    rb_gc_register_mark_object(window_class);
    VALUE k = window_class;
    rb_define_alloc_func(k, +[](VALUE klass) { return checked([&] { return Owned<WindowP>::create(klass, WindowP()); }); });
    XDEF(k, "initialize", 0, 0, {
        auto w = c10::make_intrusive<RubyWindow>();
        w->self = self;
        rb_gc_register_mark_object(self);
        Owned<WindowP>::get(self) = w;
        return self;
    });
    XDEF(k, "tensor_register", 1, 2, WINDOW(self, tensor_register(jit::tensor_arg(argv[0]), argc < 2 || RTEST(argv[1]))); return Qnil;);
    XDEF(k, "tensor_deregister", 0, 0, WINDOW(self, tensor_deregister()); return Qnil;);
    XDEF(k, "put", 4, 5, {
        auto o = window_options<c10d::PutOptions>(argc == 5 ? argv[4] : Qnil);
        return wrap_work(WINDOW(self, put(jit::tensor_arg(argv[0]), integer(argv[1]), integer(argv[2]), RTEST(argv[3]), o)));
    });
    XDEF(k, "map_remote_tensor", 1, 1, return wrap_tensor(WINDOW(self, map_remote_tensor(integer(argv[0])))););
    XDEF(k, "signal", 2, 3, {
        auto o = window_options<c10d::SignalOptions>(argc == 3 ? argv[2] : Qnil);
        return wrap_work(WINDOW(self, signal(integer(argv[0]), RTEST(argv[1]), o)));
    });
    XDEF(k, "wait_signal", 2, 3, {
        auto o = window_options<c10d::WaitSignalOptions>(argc == 3 ? argv[2] : Qnil);
        return wrap_work(WINDOW(self, wait_signal(integer(argv[0]), RTEST(argv[1]), o)));
    });
    XDEF(k, "get_attr", 1, 1, {
        auto a = WINDOW(self, get_attr(integer(argv[0])));
        return hash_of({{"access_type", symbol(window_access[static_cast<int>(a.access_type)])}});
    });
    XDEF(k, "close", 0, 0, Owned<WindowP>::get(self).reset(); return Qnil;);  // ~Window
}

// ------------------------------------------------------------------------------------------
// Backend: C++ backends returned by LibTorch and Ruby subclasses.
VALUE wrap_options(OptsP o) { return o ? Owned<OptsP>::create(options_class, std::move(o)) : Qnil; }
OptsP options_arg(VALUE v) { return NIL_P(v) ? OptsP() : held<OptsP>(v); }
VALUE wrap_backend(BackendP b);
struct RubyBackend final : c10d::Backend {
    VALUE self = Qnil;
    RubyBackend(int rank, int size) : c10d::Backend(rank, size) {}
    bool has(const char* name) const { return overrides(self, backend_class, name); }
    WorkP work(VALUE v) const {
        if (NIL_P(v)) return {};
        return work_arg(v);
    }
    const std::string getBackendName() const override {
        if (has("get_backend_name")) return str(invoke(self, "get_backend_name", {}));
        return c10d::Backend::getBackendName();
    }
    bool supportsSplitting() const override {
        return has("supports_splitting") ? RTEST(invoke(self, "supports_splitting", {})) : c10d::Backend::supportsSplitting();
    }
    bool supportsCoalescing() const override {
        return has("supports_coalescing") ? RTEST(invoke(self, "supports_coalescing", {})) : c10d::Backend::supportsCoalescing();
    }
    bool supportsTimeEstimation() const override {
        return has("supports_time_estimation") ? RTEST(invoke(self, "supports_time_estimation", {}))
                                               : c10d::Backend::supportsTimeEstimation();
    }
    void startCoalescing() override {
        if (has("start_coalescing")) invoke(self, "start_coalescing", {});
        else c10d::Backend::startCoalescing();
    }
    WorkP endCoalescing() override {
        return has("end_coalescing") ? work(invoke(self, "end_coalescing", {})) : c10d::Backend::endCoalescing();
    }
#define RB_COLLECTIVE(cpp, ruby, Opts)                                                                \
    WorkP cpp(Tensors& tensors, const Opts& opts) override {                                         \
        if (!has(ruby)) return c10d::Backend::cpp(tensors, opts);                                    \
        VALUE list = jit::tensors_value(tensors);                                                     \
        auto w = work(invoke(self, ruby, {list, options_value(opts)}));                                 \
        tensors = jit::tensors(list);                                                                 \
        return w;                                                                                     \
    }
    RB_COLLECTIVE(broadcast, "broadcast", c10d::BroadcastOptions)
    RB_COLLECTIVE(allreduce, "allreduce", c10d::AllreduceOptions)
    RB_COLLECTIVE(allreduce_sparse, "allreduce_sparse", c10d::AllreduceOptions)
    RB_COLLECTIVE(allreduce_coalesced, "allreduce_coalesced", c10d::AllreduceCoalescedOptions)
    RB_COLLECTIVE(reduce, "reduce", c10d::ReduceOptions)
#undef RB_COLLECTIVE
#define RB_LISTS(cpp, ruby, Out, In, Opts)                                                            \
    WorkP cpp(Out& outputs, In& inputs, const Opts& opts) override {                                 \
        if (!has(ruby)) return c10d::Backend::cpp(outputs, inputs, opts);                            \
        return work(invoke(self, ruby, {to_ruby(outputs), to_ruby(inputs), options_value(opts)}));     \
    }
    static VALUE to_ruby(Tensors& t) { return jit::tensors_value(t); }
    static VALUE to_ruby(std::vector<Tensors>& t) { return tensor_lists_value(t); }
    static VALUE to_ruby(at::Tensor& t) { return wrap_tensor(t); }
    RB_LISTS(allgather, "allgather", std::vector<Tensors>, Tensors, c10d::AllgatherOptions)
    RB_LISTS(_allgather_base, "_allgather_base", at::Tensor, at::Tensor, c10d::AllgatherOptions)
    RB_LISTS(allgather_coalesced, "allgather_coalesced", std::vector<Tensors>, Tensors, c10d::AllgatherOptions)
    RB_LISTS(allgather_into_tensor_coalesced, "allgather_into_tensor_coalesced", Tensors, Tensors, c10d::AllgatherOptions)
    RB_LISTS(gather, "gather", std::vector<Tensors>, Tensors, c10d::GatherOptions)
    RB_LISTS(scatter, "scatter", Tensors, std::vector<Tensors>, c10d::ScatterOptions)
    RB_LISTS(reduce_scatter, "reduce_scatter", Tensors, std::vector<Tensors>, c10d::ReduceScatterOptions)
    RB_LISTS(_reduce_scatter_base, "_reduce_scatter_base", at::Tensor, at::Tensor, c10d::ReduceScatterOptions)
    RB_LISTS(reduce_scatter_tensor_coalesced, "reduce_scatter_tensor_coalesced", Tensors, Tensors, c10d::ReduceScatterOptions)
    RB_LISTS(alltoall, "alltoall", Tensors, Tensors, c10d::AllToAllOptions)
    RB_LISTS(all_gather_single, "all_gather_single", at::Tensor, at::Tensor, c10d::AllgatherOptions)
    RB_LISTS(all_gather_single_coalesced, "all_gather_single_coalesced", Tensors, Tensors, c10d::AllgatherOptions)
    RB_LISTS(gather_single, "gather_single", at::Tensor, at::Tensor, c10d::GatherOptions)
    RB_LISTS(gather_into_tensor, "gather_into_tensor", at::Tensor, at::Tensor, c10d::GatherOptions)
    RB_LISTS(reduce_scatter_single, "reduce_scatter_single", at::Tensor, at::Tensor, c10d::ReduceScatterOptions)
    RB_LISTS(reduce_scatter_single_coalesced, "reduce_scatter_single_coalesced", Tensors, Tensors, c10d::ReduceScatterOptions)
#undef RB_LISTS
    WorkP alltoall_base(at::Tensor& out, at::Tensor& in, std::vector<int64_t>& out_split, std::vector<int64_t>& in_split,
                        const c10d::AllToAllOptions& opts) override {
        if (!has("alltoall_base")) return c10d::Backend::alltoall_base(out, in, out_split, in_split, opts);
        return work(invoke(self, "alltoall_base", {wrap_tensor(out), wrap_tensor(in), jit::ints_value(out_split),
                                                 jit::ints_value(in_split), options_value(opts)}));
    }
    WorkP all_to_all_single(at::Tensor& out, at::Tensor& in, std::vector<int64_t>& out_split, std::vector<int64_t>& in_split,
                        const c10d::AllToAllOptions& opts) override {
        if (!has("all_to_all_single")) return c10d::Backend::all_to_all_single(out, in, out_split, in_split, opts);
        return work(invoke(self, "all_to_all_single", {wrap_tensor(out), wrap_tensor(in), jit::ints_value(out_split),
                                                 jit::ints_value(in_split), options_value(opts)}));
    }
    void monitoredBarrier(const c10d::BarrierOptions& opts, bool wait_all) override {
        if (has("monitored_barrier")) invoke(self, "monitored_barrier", {options_value(opts), flag(wait_all)});
        else c10d::Backend::monitoredBarrier(opts, wait_all);
    }
    void setSequenceNumberForGroup() override {
        if (has("set_sequence_number_for_group")) invoke(self, "set_sequence_number_for_group", {});
        else c10d::Backend::setSequenceNumberForGroup();
    }
    uint64_t getSequenceNumberForGroup() override {
        return has("get_sequence_number_for_group") ? NUM2ULL(invoke(self, "get_sequence_number_for_group", {}))
                                                    : c10d::Backend::getSequenceNumberForGroup();
    }
#define RB_P2P(cpp, ruby)                                                                             \
    WorkP cpp(Tensors& tensors, int rank, int tag) override {                                        \
        if (!has(ruby)) return c10d::Backend::cpp(tensors, rank, tag);                               \
        return work(invoke(self, ruby, {jit::tensors_value(tensors), INT2NUM(rank), INT2NUM(tag)}));    \
    }
    RB_P2P(send, "send")
    RB_P2P(recv, "recv")
#undef RB_P2P
    WorkP recvAnysource(Tensors& tensors, int tag) override {
        if (!has("recv_anysource")) return c10d::Backend::recvAnysource(tensors, tag);
        return work(invoke(self, "recv_anysource", {jit::tensors_value(tensors), INT2NUM(tag)}));
    }
    WorkP barrier(const c10d::BarrierOptions& opts) override {
        if (!has("barrier")) return c10d::Backend::barrier(opts);
        return work(invoke(self, "barrier", {options_value(opts)}));
    }
    void waitForPendingWorks() override {
        if (has("wait_for_pending_works")) invoke(self, "wait_for_pending_works", {});
        else c10d::Backend::waitForPendingWorks();
    }
    void enableCollectivesTiming() override {
        if (has("enable_collectives_timing")) invoke(self, "enable_collectives_timing", {});
        else c10d::Backend::enableCollectivesTiming();
    }
    void abort() override {
        if (has("abort")) invoke(self, "abort", {});
        else c10d::Backend::abort();
    }
    void shutdown() override {
        if (has("shutdown")) invoke(self, "shutdown", {});
        else c10d::Backend::shutdown();
    }
    c10d::ErrorType getError() override {
        if (!has("get_error")) return c10d::Backend::getError();
        return static_cast<c10d::ErrorType>(integer(invoke(self, "get_error", {})));
    }
#define RB_BOOL(cpp, ruby, suffix) \
    bool cpp() suffix override { return has(ruby) ? RTEST(invoke(self, ruby, {})) : c10d::Backend::cpp(); }
    RB_BOOL(isInitialized, "is_initialized", )
    RB_BOOL(supportsShrinking, "supports_shrinking", const)
    RB_BOOL(supportsReconfigure, "supports_reconfigure", const)
    RB_BOOL(supportsWindow, "supports_window", const)
    RB_BOOL(supportsAbortHooks, "supports_abort_hooks", const)
    RB_BOOL(supportsCompletionHooks, "supports_completion_hooks", const)
#undef RB_BOOL
#define RB_VOID(cpp, ruby)                                  \
    void cpp() override {                                   \
        if (has(ruby)) invoke(self, ruby, {});              \
        else c10d::Backend::cpp();                          \
    }
    RB_VOID(startTimeEstimate, "start_time_estimate")
    RB_VOID(suspend, "suspend")
    RB_VOID(resume, "resume")
#undef RB_VOID
    float endTimeEstimate() override {
        if (!has("end_time_estimate")) return c10d::Backend::endTimeEstimate();
        return static_cast<float>(NUM2DBL(rb_to_float(invoke(self, "end_time_estimate", {}))));
    }
    BackendP backend(VALUE v) const {
        if (NIL_P(v)) return {};
        return held<BackendP>(v);
    }
    BackendP shrink(const std::vector<int64_t>& ranks, int flags, const OptsP& opts) override {
        if (!has("shrink")) return c10d::Backend::shrink(ranks, flags, opts);
        return backend(invoke(self, "shrink", {jit::ints_value(ranks), INT2NUM(flags), wrap_options(opts)}));
    }
    BackendP split(const StoreP& store, const std::vector<int>& ranks, const OptsP& opts) override {
        if (!has("split")) return c10d::Backend::split(store, ranks, opts);
        VALUE list = jit::ints_value(std::vector<int64_t>(ranks.begin(), ranks.end()));
        return backend(invoke(self, "split", {wrap_store(store), list, wrap_options(opts)}));
    }
    BackendP merge(const StoreP& store, const OptsP& opts, const int& rank, const int& size) override {
        if (!has("merge")) return c10d::Backend::merge(store, opts, rank, size);
        return backend(invoke(self, "merge", {wrap_store(store), wrap_options(opts), INT2NUM(rank), INT2NUM(size)}));
    }
    OptsP getBackendOptions() override {
        return has("get_backend_options") ? options_arg(invoke(self, "get_backend_options", {})) : c10d::Backend::getBackendOptions();
    }
    void setTimeout(std::chrono::milliseconds timeout) override {
        if (has("set_timeout")) invoke(self, "set_timeout", {millis_value(timeout)});
        else c10d::Backend::setTimeout(timeout);
    }
    void addEphemeralTimeout(const std::chrono::milliseconds& timeout) override {
        if (has("add_ephemeral_timeout")) invoke(self, "add_ephemeral_timeout", {millis_value(timeout)});
        else c10d::Backend::addEphemeralTimeout(timeout);
    }
    c10d::ReconfigureHandle get_reconfigure_handle() const override {
        return has("get_reconfigure_handle") ? str(invoke(self, "get_reconfigure_handle", {}))
                                             : c10d::Backend::get_reconfigure_handle();
    }
    WorkP reconfigure(const c10d::ReconfigureOptions& opts) override {
        if (!has("reconfigure")) return c10d::Backend::reconfigure(opts);
        return work(invoke(self, "reconfigure", {reconfigure_options_value(opts)}));
    }
    WindowP new_window(const std::optional<at::Tensor>& tensor) override {
        if (!has("new_window")) return c10d::Backend::new_window(tensor);
        return held<WindowP>(invoke(self, "new_window", {tensor ? wrap_tensor(*tensor) : Qnil}));
    }
    void registerAbortHook(int64_t id, c10d::AbortHook hook) override {
        if (!has("register_abort_hook")) return c10d::Backend::registerAbortHook(id, std::move(hook));
        invoke(self, "register_abort_hook", {rint(id), hook_proc([hook](VALUE) { hook(); })});
    }
    void unregisterAbortHook(int64_t id) override {
        if (!has("unregister_abort_hook")) return c10d::Backend::unregisterAbortHook(id);
        invoke(self, "unregister_abort_hook", {rint(id)});
    }
    // The Proc takes {completion_key:, duration_ms:}.
    void registerCompletionHook(int64_t id, c10d::CompletionHook hook) override {
        if (!has("register_completion_hook")) return c10d::Backend::registerCompletionHook(id, std::move(hook));
        invoke(self, "register_completion_hook", {rint(id), hook_proc([hook](VALUE h) {
            c10d::CompletionHookArgs args;
            if (!RB_TYPE_P(h, T_HASH)) throw Mismatch{};
            VALUE v;
            if (!NIL_P(v = get(h, "completion_key"))) args.completionKey = NUM2ULL(v);
            if (!NIL_P(v = get(h, "duration_ms"))) args.duration_ms = static_cast<float>(NUM2DBL(rb_to_float(v)));
            hook(args);
        })});
    }
    void unregisterCompletionHook(int64_t id) override {
        if (!has("unregister_completion_hook")) return c10d::Backend::unregisterCompletionHook(id);
        invoke(self, "unregister_completion_hook", {rint(id)});
    }
    std::unordered_map<std::string, uint64_t> getMemoryStats() override {
        if (!has("get_memory_stats")) return c10d::Backend::getMemoryStats();
        VALUE h = invoke(self, "get_memory_stats", {});
        if (!RB_TYPE_P(h, T_HASH)) throw Mismatch{};
        std::unordered_map<std::string, uint64_t> out;
        VALUE keys = rb_funcall(h, rb_intern("keys"), 0);
        for (long i = 0; i < RARRAY_LEN(keys); ++i) {
            VALUE k = rb_ary_entry(keys, i);
            out[SYMBOL_P(k) ? rb_id2name(SYM2ID(k)) : str(k)] = NUM2ULL(rb_hash_aref(h, k));
        }
        return out;
    }
};

c10d::Backend& backend_ref(VALUE v) { return *held<BackendP>(v); }
VALUE wrap_backend(BackendP b) {
    if (!b) return Qnil;
    if (auto r = dynamic_cast<RubyBackend*>(b.get())) return r->self;
    return Owned<BackendP>::create(backend_class, std::move(b));
}
bool is_ruby_backend(VALUE v) { return dynamic_cast<RubyBackend*>(held<BackendP>(v).get()) != nullptr; }
// A direct Ruby call of a collective that a Ruby subclass does not define reaches the C++ base.
#define BASE_OR_VIRTUAL(self, call) \
    (is_ruby_backend(self) ? backend_ref(self).c10d::Backend::call : backend_ref(self).call)

std::vector<int> int_ranks(VALUE v) {
    auto ranks = jit::ints(v);
    return std::vector<int>(ranks.begin(), ranks.end());
}
std::optional<at::Tensor> tensor_opt(VALUE v) {
    return NIL_P(v) ? std::nullopt : std::optional<at::Tensor>(jit::tensor_arg(v));
}
void check_pyobject(VALUE self) {
    c10::impl::getGlobalPyInterpreter();
    TORCH_CHECK(backend_ref(self).pyobj_slot()->load_pyobj(), "No Python object is attached");
}
void register_backend(VALUE c10d) {
    backend_class = define_class("C10d::Backend");
    rb_gc_register_mark_object(backend_class);
    rb_define_alloc_func(backend_class, +[](VALUE klass) {
        return checked([&] { return Owned<BackendP>::create(klass, BackendP()); });
    });
    // Backend(rank, size): for Ruby subclasses (c10d::Backend is abstract).
    XDEF(backend_class, "initialize", 2, 2, {
        TORCH_CHECK(rb_obj_class(self) != backend_class, "c10d::Backend is abstract: subclass it in Ruby");
        auto b = c10::make_intrusive<RubyBackend>(static_cast<int>(integer(argv[0])), static_cast<int>(integer(argv[1])));
        b->self = self;
        rb_gc_register_mark_object(self);
        Owned<BackendP>::get(self) = b;
        return self;
    });
    options_class = define_class("C10d::Backend::Options");
    rb_gc_register_mark_object(options_class);
    // Options(backend, timeout = default) or Options(const Options&).
    XSDEF(options_class, "new", 1, 2, {
        if (rb_typeddata_is_kind_of(argv[0], &Owned<OptsP>::type))
            return Owned<OptsP>::create(self, c10::make_intrusive<c10d::Backend::Options>(*held<OptsP>(argv[0])));
        auto o = argc == 2 ? c10::make_intrusive<c10d::Backend::Options>(str(argv[0]), millis(argv[1]))
                           : c10::make_intrusive<c10d::Backend::Options>(str(argv[0]));
        return Owned<OptsP>::create(self, std::move(o));
    });
    XDEF(options_class, "backend", 0, 0, return rstr(held<OptsP>(self)->backend););
    XDEF(options_class, "timeout", 0, 0, return millis_value(held<OptsP>(self)->timeout););
    XDEF(options_class, "clone", 0, 0, return wrap_options(held<OptsP>(self)->clone()););
    XDEF(options_class, "timeout=", 1, 1, held<OptsP>(self)->timeout = millis(argv[0]); return argv[0];);
#define OPTION(name, read, write)                                             \
    XDEF(options_class, #name, 0, 0, return read(held<OptsP>(self)->name););  \
    XDEF(options_class, #name "=", 1, 1, held<OptsP>(self)->name = write(argv[0]); return argv[0];)
    OPTION(group_name, rstr, str);
    OPTION(group_desc, rstr, str);
    OPTION(use_pg_for_symm_mem_rendezvous, flag, RTEST);
    OPTION(enable_reconfigure, flag, RTEST);
#undef OPTION
    XDEF(options_class, "close", 0, 0, Owned<OptsP>::get(self).reset(); return Qnil;);  // ~Options

    VALUE k = backend_class;
    XDEF(k, "get_rank", 0, 0, return INT2NUM(backend_ref(self).getRank()););
    XDEF(k, "get_size", 0, 0, return INT2NUM(backend_ref(self).getSize()););
    XDEF(k, "get_id", 0, 0, return rint(backend_ref(self).getID()););
    XDEF(k, "supports_splitting", 0, 0, return flag(BASE_OR_VIRTUAL(self, supportsSplitting())););
    XDEF(k, "supports_coalescing", 0, 0, return flag(BASE_OR_VIRTUAL(self, supportsCoalescing())););
    XDEF(k, "supports_time_estimation", 0, 0, return flag(BASE_OR_VIRTUAL(self, supportsTimeEstimation())););
    XDEF(k, "start_coalescing", 0, 0, BASE_OR_VIRTUAL(self, startCoalescing()); return Qnil;);
    XDEF(k, "end_coalescing", 0, 0, return wrap_work(BASE_OR_VIRTUAL(self, endCoalescing())););
    XDEF(k, "get_backend_name", 0, 0, return rstr(BASE_OR_VIRTUAL(self, getBackendName())););
#define COLLECTIVE(name, cpp, Opts)                                                                   \
    XDEF(k, name, 1, 2, {                                                                            \
        auto t = jit::tensors(argv[0]);                                                               \
        auto o = options<Opts>(argc == 2 ? argv[1] : Qnil);                                          \
        auto w = BASE_OR_VIRTUAL(self, cpp(t, o));                                                    \
        sync_list(argv[0], t);                                                                        \
        return wrap_work(w);                                                                          \
    });
    COLLECTIVE("broadcast", broadcast, c10d::BroadcastOptions)
    COLLECTIVE("allreduce", allreduce, c10d::AllreduceOptions)
    COLLECTIVE("allreduce_sparse", allreduce_sparse, c10d::AllreduceOptions)
    COLLECTIVE("allreduce_coalesced", allreduce_coalesced, c10d::AllreduceCoalescedOptions)
    COLLECTIVE("reduce", reduce, c10d::ReduceOptions)
#undef COLLECTIVE
#define LISTS(name, cpp, OUT, IN, Opts)                                                               \
    XDEF(k, name, 2, 3, {                                                                            \
        auto out = OUT(argv[0]);                                                                     \
        auto in = IN(argv[1]);                                                                       \
        auto o = options<Opts>(argc == 3 ? argv[2] : Qnil);                                         \
        return wrap_work(BASE_OR_VIRTUAL(self, cpp(out, in, o)));                                     \
    });
#define TL tensor_lists
#define TS jit::tensors
#define T1 jit::tensor_arg
    LISTS("allgather", allgather, TL, TS, c10d::AllgatherOptions)
    LISTS("_allgather_base", _allgather_base, T1, T1, c10d::AllgatherOptions)
    LISTS("allgather_coalesced", allgather_coalesced, TL, TS, c10d::AllgatherOptions)
    LISTS("allgather_into_tensor_coalesced", allgather_into_tensor_coalesced, TS, TS, c10d::AllgatherOptions)
    LISTS("gather", gather, TL, TS, c10d::GatherOptions)
    LISTS("scatter", scatter, TS, TL, c10d::ScatterOptions)
    LISTS("reduce_scatter", reduce_scatter, TS, TL, c10d::ReduceScatterOptions)
    LISTS("_reduce_scatter_base", _reduce_scatter_base, T1, T1, c10d::ReduceScatterOptions)
    LISTS("reduce_scatter_tensor_coalesced", reduce_scatter_tensor_coalesced, TS, TS, c10d::ReduceScatterOptions)
    LISTS("alltoall", alltoall, TS, TS, c10d::AllToAllOptions)
    LISTS("all_gather_single", all_gather_single, T1, T1, c10d::AllgatherOptions)
    LISTS("all_gather_single_coalesced", all_gather_single_coalesced, TS, TS, c10d::AllgatherOptions)
    LISTS("gather_single", gather_single, T1, T1, c10d::GatherOptions)
    LISTS("gather_into_tensor", gather_into_tensor, T1, T1, c10d::GatherOptions)
    LISTS("reduce_scatter_single", reduce_scatter_single, T1, T1, c10d::ReduceScatterOptions)
    LISTS("reduce_scatter_single_coalesced", reduce_scatter_single_coalesced, TS, TS, c10d::ReduceScatterOptions)
#undef LISTS
    XDEF(k, "alltoall_base", 4, 5, {
        auto out = T1(argv[0]);
        auto in = T1(argv[1]);
        auto os = jit::ints(argv[2]);
        auto is = jit::ints(argv[3]);
        auto o = options<c10d::AllToAllOptions>(argc == 5 ? argv[4] : Qnil);
        return wrap_work(BASE_OR_VIRTUAL(self, alltoall_base(out, in, os, is, o)));
    });
    XDEF(k, "all_to_all_single", 4, 5, {
        auto out = T1(argv[0]);
        auto in = T1(argv[1]);
        auto os = jit::ints(argv[2]);
        auto is = jit::ints(argv[3]);
        auto o = options<c10d::AllToAllOptions>(argc == 5 ? argv[4] : Qnil);
        return wrap_work(BASE_OR_VIRTUAL(self, all_to_all_single(out, in, os, is, o)));
    });
    XDEF(k, "monitored_barrier", 0, 2, {
        auto o = options<c10d::BarrierOptions>(argc ? argv[0] : Qnil);
        BASE_OR_VIRTUAL(self, monitoredBarrier(o, argc == 2 && RTEST(argv[1])));
        return Qnil;
    });
    XDEF(k, "set_sequence_number_for_group", 0, 0, BASE_OR_VIRTUAL(self, setSequenceNumberForGroup()); return Qnil;);
    XDEF(k, "get_sequence_number_for_group", 0, 0, return ULL2NUM(BASE_OR_VIRTUAL(self, getSequenceNumberForGroup())););
    XDEF(k, "send", 3, 3, {
        auto t = TS(argv[0]);
        return wrap_work(BASE_OR_VIRTUAL(self, send(t, static_cast<int>(integer(argv[1])), static_cast<int>(integer(argv[2])))));
    });
    XDEF(k, "recv", 3, 3, {
        auto t = TS(argv[0]);
        auto w = BASE_OR_VIRTUAL(self, recv(t, static_cast<int>(integer(argv[1])), static_cast<int>(integer(argv[2]))));
        sync_list(argv[0], t);
        return wrap_work(w);
    });
    XDEF(k, "recv_anysource", 2, 2, {
        auto t = TS(argv[0]);
        return wrap_work(BASE_OR_VIRTUAL(self, recvAnysource(t, static_cast<int>(integer(argv[1])))));
    });
    XDEF(k, "barrier", 0, 1, {
        auto o = options<c10d::BarrierOptions>(argc ? argv[0] : Qnil);
        return wrap_work(BASE_OR_VIRTUAL(self, barrier(o)));
    });
    XDEF(k, "register_on_completion_hook", 0, 0, {
        VALUE block = rb_block_proc();
        rb_gc_register_mark_object(block);
        backend_ref(self).registerOnCompletionHook([block](std::shared_ptr<c10d::WorkInfo> info) {
            call(block, {Owned<std::shared_ptr<c10d::WorkInfo>>::create(rb_path2class("RbTorchAI::C10d::WorkInfo"), info)});
        });
        return Qnil;
    });
    XDEF(k, "wait_for_pending_works", 0, 0, BASE_OR_VIRTUAL(self, waitForPendingWorks()); return Qnil;);
    XDEF(k, "enable_collectives_timing", 0, 0, BASE_OR_VIRTUAL(self, enableCollectivesTiming()); return Qnil;);
    XDEF(k, "has_hooks", 0, 0, return flag(backend_ref(self).hasHooks()););
    XDEF(k, "get_error", 0, 0, return symbol(error_types[static_cast<int>(BASE_OR_VIRTUAL(self, getError()))]););
    XDEF(k, "abort", 0, 0, BASE_OR_VIRTUAL(self, abort()); return Qnil;);
    XDEF(k, "shutdown", 0, 0, BASE_OR_VIRTUAL(self, shutdown()); return Qnil;);
    XDEF(k, "eager_connect_single_device", 1, 1, backend_ref(self).eagerConnectSingleDevice(device(argv[0])); return Qnil;);
    XDEF(k, "set_bound_device_id", 1, 1, {
        backend_ref(self).setBoundDeviceId(NIL_P(argv[0]) ? std::nullopt : std::optional<at::Device>(device(argv[0])));
        return Qnil;
    });
    XDEF(k, "get_bound_device_id", 0, 0, {
        auto d = backend_ref(self).getBoundDeviceId();
        return d ? wrap_device(*d) : Qnil;
    });
    XDEF(k, "set_group_uid", 1, 1, backend_ref(self).setGroupUid(str(argv[0])); return Qnil;);
    XDEF(k, "get_group_uid", 0, 0, return rstr(backend_ref(self).getGroupUid()););
    XDEF(k, "set_group_desc", 1, 1, backend_ref(self).setGroupDesc(str(argv[0])); return Qnil;);
    XDEF(k, "get_group_desc", 0, 0, return rstr(backend_ref(self).getGroupDesc()););
    XDEF(k, "get_mem_allocator", 0, 0, return address(backend_ref(self).getMemAllocator().get()););
    XDEF(k, "allocate_tensor", 1, 2, {
        auto opts = argc == 2 ? Owned<at::TensorOptions>::get(argv[1]) : at::TensorOptions();
        return wrap_tensor(backend_ref(self).allocateTensor(static_cast<long>(integer(argv[0])), opts));
    });
    XDEF(k, "supports_tensor_alloc", 1, 1, return flag(backend_ref(self).supportsTensorAlloc(static_cast<c10::DeviceIndex>(integer(argv[0])))););
    XDEF(k, "get_backend_options", 0, 0, return wrap_options(BASE_OR_VIRTUAL(self, getBackendOptions())););
    XDEF(k, "get_use_pg_for_symm_mem_rendezvous", 0, 0, return flag(backend_ref(self).getUsePgForSymmMemRendezvous()););
    XDEF(k, "set_use_pg_for_symm_mem_rendezvous", 1, 1, backend_ref(self).setUsePgForSymmMemRendezvous(RTEST(argv[0])); return Qnil;);
    XDEF(k, "is_initialized", 0, 0, return flag(BASE_OR_VIRTUAL(self, isInitialized())););
    XDEF(k, "supports_shrinking", 0, 0, return flag(BASE_OR_VIRTUAL(self, supportsShrinking())););
    XDEF(k, "supports_reconfigure", 0, 0, return flag(BASE_OR_VIRTUAL(self, supportsReconfigure())););
    XDEF(k, "supports_window", 0, 0, return flag(BASE_OR_VIRTUAL(self, supportsWindow())););
    XDEF(k, "supports_abort_hooks", 0, 0, return flag(BASE_OR_VIRTUAL(self, supportsAbortHooks())););
    XDEF(k, "supports_completion_hooks", 0, 0, return flag(BASE_OR_VIRTUAL(self, supportsCompletionHooks())););
    XDEF(k, "start_time_estimate", 0, 0, BASE_OR_VIRTUAL(self, startTimeEstimate()); return Qnil;);
    XDEF(k, "end_time_estimate", 0, 0, return DBL2NUM(BASE_OR_VIRTUAL(self, endTimeEstimate())););
    XDEF(k, "suspend", 0, 0, BASE_OR_VIRTUAL(self, suspend()); return Qnil;);
    XDEF(k, "resume", 0, 0, BASE_OR_VIRTUAL(self, resume()); return Qnil;);
    XDEF(k, "set_timeout", 1, 1, BASE_OR_VIRTUAL(self, setTimeout(millis(argv[0]))); return Qnil;);
    XDEF(k, "add_ephemeral_timeout", 1, 1, BASE_OR_VIRTUAL(self, addEphemeralTimeout(millis(argv[0]))); return Qnil;);
    XDEF(k, "shrink", 1, 3, {
        auto ranks = jit::ints(argv[0]);
        int flags = argc > 1 ? static_cast<int>(integer(argv[1])) : 0;
        auto opts = options_arg(argc > 2 ? argv[2] : Qnil);
        return wrap_backend(BASE_OR_VIRTUAL(self, shrink(ranks, flags, opts)));
    });
    XDEF(k, "split", 3, 3, {
        auto ranks = int_ranks(argv[1]);
        return wrap_backend(BASE_OR_VIRTUAL(self, split(held<StoreP>(argv[0]), ranks, options_arg(argv[2]))));
    });
    XDEF(k, "merge", 4, 4, {
        int rank = static_cast<int>(integer(argv[2])), size = static_cast<int>(integer(argv[3]));
        return wrap_backend(BASE_OR_VIRTUAL(self, merge(held<StoreP>(argv[0]), options_arg(argv[1]), rank, size)));
    });
    XDEF(k, "get_reconfigure_handle", 0, 0, return rstr(BASE_OR_VIRTUAL(self, get_reconfigure_handle())););
    XDEF(k, "reconfigure", 1, 1, return wrap_work(BASE_OR_VIRTUAL(self, reconfigure(reconfigure_options(argv[0])))););
    XDEF(k, "new_window", 0, 1, return wrap_window(BASE_OR_VIRTUAL(self, new_window(tensor_opt(argc ? argv[0] : Qnil)))););
    XDEF(k, "register_abort_hook", 1, 2,
         BASE_OR_VIRTUAL(self, registerAbortHook(integer(argv[0]), ruby_abort_hook(block_arg(argc, argv, 1)))); return Qnil;);
    XDEF(k, "unregister_abort_hook", 1, 1, BASE_OR_VIRTUAL(self, unregisterAbortHook(integer(argv[0]))); return Qnil;);
    XDEF(k, "register_completion_hook", 1, 2, {
        auto hook = ruby_hook<c10d::CompletionHookArgs>(block_arg(argc, argv, 1));
        BASE_OR_VIRTUAL(self, registerCompletionHook(integer(argv[0]), hook));
        return Qnil;
    });
    XDEF(k, "unregister_completion_hook", 1, 1, BASE_OR_VIRTUAL(self, unregisterCompletionHook(integer(argv[0]))); return Qnil;);
    XDEF(k, "get_memory_stats", 0, 0, {
        auto stats = BASE_OR_VIRTUAL(self, getMemoryStats());
        VALUE h = rb_hash_new();
        for (auto& [name, value] : std::map<std::string, uint64_t>(stats.begin(), stats.end())) rb_hash_aset(h, rstr(name), ULL2NUM(value));
        return h;
    });
    XDEF(k, "pyobj_slot", 0, 0, return address(backend_ref(self).pyobj_slot()););
    // The counters are noexcept, so a missing interpreter or object is reported before the call.
    XDEF(k, "incref_pyobject", 0, 0, check_pyobject(self); backend_ref(self).incref_pyobject(); return Qnil;);
    XDEF(k, "decref_pyobject", 0, 0, check_pyobject(self); backend_ref(self).decref_pyobject(); return Qnil;);
    XDEF(k, "try_incref_pyobject", 0, 0, {
        c10::impl::getGlobalPyInterpreter();
        return flag(backend_ref(self).try_incref_pyobject());
    });
    XDEF(k, "close", 0, 0, Owned<BackendP>::get(self).reset(); return Qnil;);  // ~Backend
    (void)c10d;
}
#undef TL
#undef TS
#undef T1

// ------------------------------------------------------------------------------------------
// ProcessGroup.
c10d::ProcessGroup& group_ref(VALUE v) { return *held<GroupP>(v); }
VALUE wrap_group(GroupP g) { return g ? Owned<GroupP>::create(group_class, std::move(g)) : Qnil; }

void register_group(VALUE c10d) {
    group_class = define_class("C10d::ProcessGroup");
    rb_gc_register_mark_object(group_class);
    VALUE k = group_class;
    // ProcessGroup(store, rank, size) or ProcessGroup(rank, size).
    XSDEF(k, "new", 2, 3, {
        if (argc == 3) {
            auto g = c10::make_intrusive<c10d::ProcessGroup>(held<StoreP>(argv[0]), static_cast<int>(integer(argv[1])),
                                                             static_cast<int>(integer(argv[2])));
            VALUE obj = Owned<GroupP>::create(self, std::move(g));
            rb_iv_set(obj, "@store", argv[0]);
            return obj;
        }
        return Owned<GroupP>::create(self, c10::make_intrusive<c10d::ProcessGroup>(static_cast<int>(integer(argv[0])),
                                                                                    static_cast<int>(integer(argv[1]))));
    });
    XSDEF(k, "backend_type_to_string", 1, 1, return rstr(c10d::ProcessGroup::backendTypeToString(backend_type(argv[0]))););
    XSDEF(k, "str_to_backend_type", 1, 1, return backend_type_value(c10d::ProcessGroup::strToBackendType(str(argv[0]))););
    XDEF(k, "get_rank", 0, 0, return INT2NUM(group_ref(self).getRank()););
    XDEF(k, "get_size", 0, 0, return INT2NUM(group_ref(self).getSize()););
    XDEF(k, "get_id", 0, 0, return rint(group_ref(self).getID()););
    XDEF(k, "get_backend_id", 1, 1, return rint(group_ref(self).getBackendID(backend_type(argv[0]))););
    XDEF(k, "get_backend_name", 0, 0, return rstr(group_ref(self).getBackendName()););
    XDEF(k, "get_backend_type", 0, 0, return backend_type_value(group_ref(self).getBackendType()););
    XDEF(k, "start_coalescing", 1, 1, group_ref(self).startCoalescing(device_type(argv[0])); return Qnil;);
    XDEF(k, "end_coalescing", 1, 1, return wrap_work(group_ref(self).endCoalescing(device_type(argv[0]))););
#define COLLECTIVE(name, cpp, Opts)                                                                   \
    XDEF(k, name, 1, 2, {                                                                            \
        auto t = jit::tensors(argv[0]);                                                               \
        auto o = options<Opts>(argc == 2 ? argv[1] : Qnil);                                          \
        auto w = group_ref(self).cpp(t, o);                                                           \
        sync_list(argv[0], t);                                                                        \
        return wrap_work(w);                                                                          \
    });
    COLLECTIVE("broadcast", broadcast, c10d::BroadcastOptions)
    COLLECTIVE("allreduce", allreduce, c10d::AllreduceOptions)
    COLLECTIVE("allreduce_coalesced", allreduce_coalesced, c10d::AllreduceCoalescedOptions)
    COLLECTIVE("reduce", reduce, c10d::ReduceOptions)
#undef COLLECTIVE
#define LISTS(name, cpp, OUT, IN, Opts)                                                               \
    XDEF(k, name, 2, 3, {                                                                            \
        auto out = OUT(argv[0]);                                                                     \
        auto in = IN(argv[1]);                                                                       \
        auto o = options<Opts>(argc == 3 ? argv[2] : Qnil);                                         \
        return wrap_work(group_ref(self).cpp(out, in, o));                                           \
    });
#define TL tensor_lists
#define TS jit::tensors
#define T1 jit::tensor_arg
    LISTS("allgather", allgather, TL, TS, c10d::AllgatherOptions)
    LISTS("_allgather_base", _allgather_base, T1, T1, c10d::AllgatherOptions)
    LISTS("allgather_coalesced", allgather_coalesced, TL, TS, c10d::AllgatherOptions)
    LISTS("allgather_into_tensor_coalesced", allgather_into_tensor_coalesced, TS, TS, c10d::AllgatherOptions)
    LISTS("gather", gather, TL, TS, c10d::GatherOptions)
    LISTS("scatter", scatter, TS, TL, c10d::ScatterOptions)
    LISTS("reduce_scatter", reduce_scatter, TS, TL, c10d::ReduceScatterOptions)
    LISTS("_reduce_scatter_base", _reduce_scatter_base, T1, T1, c10d::ReduceScatterOptions)
    LISTS("reduce_scatter_tensor_coalesced", reduce_scatter_tensor_coalesced, TS, TS, c10d::ReduceScatterOptions)
    LISTS("alltoall", alltoall, TS, TS, c10d::AllToAllOptions)
    LISTS("all_gather_single", all_gather_single, T1, T1, c10d::AllgatherOptions)
    LISTS("all_gather_single_coalesced", all_gather_single_coalesced, TS, TS, c10d::AllgatherOptions)
    LISTS("gather_single", gather_single, T1, T1, c10d::GatherOptions)
    LISTS("gather_into_tensor", gather_into_tensor, T1, T1, c10d::GatherOptions)
    LISTS("reduce_scatter_single", reduce_scatter_single, T1, T1, c10d::ReduceScatterOptions)
    LISTS("reduce_scatter_single_coalesced", reduce_scatter_single_coalesced, TS, TS, c10d::ReduceScatterOptions)
#undef LISTS
    XDEF(k, "alltoall_base", 4, 5, {
        auto out = T1(argv[0]);
        auto in = T1(argv[1]);
        auto os = jit::ints(argv[2]);
        auto is = jit::ints(argv[3]);
        auto o = options<c10d::AllToAllOptions>(argc == 5 ? argv[4] : Qnil);
        return wrap_work(group_ref(self).alltoall_base(out, in, os, is, o));
    });
    XDEF(k, "all_to_all_single", 4, 5, {
        auto out = T1(argv[0]);
        auto in = T1(argv[1]);
        auto os = jit::ints(argv[2]);
        auto is = jit::ints(argv[3]);
        auto o = options<c10d::AllToAllOptions>(argc == 5 ? argv[4] : Qnil);
        return wrap_work(group_ref(self).all_to_all_single(out, in, os, is, o));
    });
    XDEF(k, "monitored_barrier", 0, 2, {
        auto o = options<c10d::BarrierOptions>(argc ? argv[0] : Qnil);
        group_ref(self).monitoredBarrier(o, argc == 2 && RTEST(argv[1]));
        return Qnil;
    });
    XDEF(k, "get_sequence_number_for_group", 0, 0, return ULL2NUM(group_ref(self).getSequenceNumberForGroup()););
    XDEF(k, "send", 3, 3, {
        auto t = TS(argv[0]);
        return wrap_work(group_ref(self).send(t, static_cast<int>(integer(argv[1])), static_cast<int>(integer(argv[2]))));
    });
    XDEF(k, "recv", 3, 3, {
        auto t = TS(argv[0]);
        auto w = group_ref(self).recv(t, static_cast<int>(integer(argv[1])), static_cast<int>(integer(argv[2])));
        sync_list(argv[0], t);
        return wrap_work(w);
    });
    XDEF(k, "recv_anysource", 2, 2, {
        auto t = TS(argv[0]);
        return wrap_work(group_ref(self).recvAnysource(t, static_cast<int>(integer(argv[1]))));
    });
    XDEF(k, "barrier", 0, 1, {
        auto o = options<c10d::BarrierOptions>(argc ? argv[0] : Qnil);
        return wrap_work(group_ref(self).barrier(o));
    });
#undef TL
#undef TS
#undef T1
    // setBackend(device_type, backend_type, backend = nil)
    XDEF(k, "set_backend", 2, 3, {
        std::optional<BackendP> b;
        if (argc == 3 && !NIL_P(argv[2])) b = held<BackendP>(argv[2]);
        group_ref(self).setBackend(device_type(argv[0]), backend_type(argv[1]), b);
        if (argc == 3) rb_ary_push(rb_ivar_defined(self, rb_intern("@backends")) ? rb_iv_get(self, "@backends")
                                                                                 : rb_iv_set(self, "@backends", rb_ary_new()), argv[2]);
        return Qnil;
    });
    // getBackend(DeviceType Symbol) or getBackend(BackendType Symbol such as :custom).
    XDEF(k, "get_backend", 1, 1, {
        if (SYMBOL_P(argv[0])) {
            std::string n = rb_id2name(SYM2ID(argv[0]));
            for (auto t : backend_types)
                if (n == t) return wrap_backend(group_ref(self).getBackend(backend_type(argv[0])));
        }
        return wrap_backend(group_ref(self).getBackend(device_type(argv[0])));
    });
    XDEF(k, "get_default_backend", 0, 0, return wrap_backend(group_ref(self).getDefaultBackend()););
    XDEF(k, "set_default_backend", 1, 1, {
        if (RB_TYPE_P(argv[0], T_STRING)) group_ref(self).setDefaultBackend(str(argv[0]));
        else group_ref(self).setDefaultBackend(backend_type(argv[0]));
        return Qnil;
    });
    XDEF(k, "has_backends", 0, 0, return flag(group_ref(self).hasBackends()););
    XDEF(k, "get_device_types", 0, 0,
         return list(group_ref(self).getDeviceTypes(), [](const c10::Device& d) { return wrap_device(d); }););
    XDEF(k, "register_on_completion_hook", 0, 0, {
        VALUE block = rb_block_proc();
        rb_gc_register_mark_object(block);
        group_ref(self).registerOnCompletionHook([block](std::shared_ptr<c10d::WorkInfo> info) {
            call(block, {Owned<std::shared_ptr<c10d::WorkInfo>>::create(rb_path2class("RbTorchAI::C10d::WorkInfo"), info)});
        });
        return Qnil;
    });
    XDEF(k, "wait_for_pending_works", 0, 0, group_ref(self).waitForPendingWorks(); return Qnil;);
    XDEF(k, "enable_collectives_timing", 0, 0, group_ref(self).enableCollectivesTiming(); return Qnil;);
    XDEF(k, "has_hooks", 0, 0, return flag(group_ref(self).hasHooks()););
    XDEF(k, "release_resources", 0, 0, group_ref(self).release_resources(); return Qnil;);
    XDEF(k, "shutdown", 0, 0, group_ref(self).shutdown(); return Qnil;);
    XDEF(k, "abort", 0, 0, group_ref(self).abort(); return Qnil;);
    XDEF(k, "get_store", 0, 0, return wrap_store(group_ref(self).getStore()););
    XDEF(k, "set_timeout", 1, 1, group_ref(self).setTimeout(millis(argv[0])); return Qnil;);
    XDEF(k, "add_ephemeral_timeout", 1, 1, group_ref(self).addEphemeralTimeout(millis(argv[0])); return Qnil;);
    XDEF(k, "increment_split_count", 0, 0, return rint(group_ref(self).incrementSplitCount()););
    XDEF(k, "has_backend_for_device_type", 1, 1, return flag(group_ref(self).hasBackendForDeviceType(device_type(argv[0]))););
    XDEF(k, "get_use_pg_for_symm_mem_rendezvous", 0, 0, return flag(group_ref(self).getUsePgForSymmMemRendezvous()););
    XDEF(k, "set_use_pg_for_symm_mem_rendezvous", 1, 1, group_ref(self).setUsePgForSymmMemRendezvous(RTEST(argv[0])); return Qnil;);
    XDEF(k, "supports_reconfigure", 0, 0, return flag(group_ref(self).supportsReconfigure()););
    XDEF(k, "get_reconfigure_handle", 0, 0, return rstr(group_ref(self).get_reconfigure_handle()););
    XDEF(k, "reconfigure", 1, 1, return wrap_work(group_ref(self).reconfigure(reconfigure_options(argv[0]))););
    XDEF(k, "supports_window", 0, 0, return flag(group_ref(self).supportsWindow()););
    XDEF(k, "new_window", 0, 1, return wrap_window(group_ref(self).new_window(tensor_opt(argc ? argv[0] : Qnil))););
    XDEF(k, "supports_abort_hooks", 0, 0, return flag(group_ref(self).supportsAbortHooks()););
    XDEF(k, "supports_completion_hooks", 0, 0, return flag(group_ref(self).supportsCompletionHooks()););
    // register_*_hook(id) { |args| } or register_*_hook(id, callable); the hooks run in id order.
    XDEF(k, "register_abort_hook", 1, 2,
         group_ref(self).registerAbortHook(integer(argv[0]), ruby_abort_hook(block_arg(argc, argv, 1))); return Qnil;);
    XDEF(k, "register_completion_hook", 1, 2,
         group_ref(self).registerCompletionHook(integer(argv[0]), ruby_hook<c10d::CompletionHookArgs>(block_arg(argc, argv, 1)));
         return Qnil;);
    XDEF(k, "register_pre_hook", 1, 2,
         group_ref(self).registerPreHook(integer(argv[0]), ruby_hook<c10d::PreHookArgs>(block_arg(argc, argv, 1))); return Qnil;);
    XDEF(k, "register_post_hook", 1, 2,
         group_ref(self).registerPostHook(integer(argv[0]), ruby_hook<c10d::PostHookArgs>(block_arg(argc, argv, 1))); return Qnil;);
    XDEF(k, "unregister_abort_hook", 1, 1, group_ref(self).unregisterAbortHook(integer(argv[0])); return Qnil;);
    XDEF(k, "unregister_completion_hook", 1, 1, group_ref(self).unregisterCompletionHook(integer(argv[0])); return Qnil;);
    XDEF(k, "unregister_pre_hook", 1, 1, group_ref(self).unregisterPreHook(integer(argv[0])); return Qnil;);
    XDEF(k, "unregister_post_hook", 1, 1, group_ref(self).unregisterPostHook(integer(argv[0])); return Qnil;);
    // fire_pre_hook(name, async_op, root[, inputs[, outputs]]): a Tensor, an Array of Tensors or (for
    // one side) an Array of Arrays selects the overload.
    XDEF(k, "fire_pre_hook", 3, 5, {
        auto name = hook_op(argv[0]);
        bool async = RTEST(argv[1]);
        auto root = integer(argv[2]);
        auto& g = group_ref(self);
        if (argc == 3) return rint(g.firePreHook(name, async, root));
        auto nested = [](VALUE v) { return RB_TYPE_P(v, T_ARRAY) && RARRAY_LEN(v) && RB_TYPE_P(rb_ary_entry(v, 0), T_ARRAY); };
        if (argc == 4) return rint(g.firePreHook(name, async, root, jit::tensors(argv[3])));
        if (nested(argv[3])) return rint(g.firePreHook(name, async, root, tensor_lists(argv[3]), jit::tensors(argv[4])));
        if (nested(argv[4])) return rint(g.firePreHook(name, async, root, jit::tensors(argv[3]), tensor_lists(argv[4])));
        if (RB_TYPE_P(argv[3], T_ARRAY)) return rint(g.firePreHook(name, async, root, jit::tensors(argv[3]), jit::tensors(argv[4])));
        return rint(g.firePreHook(name, async, root, jit::tensor_arg(argv[3]), jit::tensor_arg(argv[4])));
    });
    XDEF(k, "fire_post_hook", 4, 4, {
        group_ref(self).firePostHook(hook_op(argv[0]), RTEST(argv[1]), integer(argv[2]), NIL_P(argv[3]) ? WorkP() : work_arg(argv[3]));
        return Qnil;
    });
    // splitGroup(ranks, timeout = nil, opts = nil, name = nil, desc = nil, devices = nil)
    XDEF(k, "split_group", 1, 6, {
        auto text = [&](int i) { return argc > i && !NIL_P(argv[i]) ? std::optional<std::string>(str(argv[i])) : std::nullopt; };
        std::optional<std::chrono::milliseconds> timeout;
        if (argc > 1 && !NIL_P(argv[1])) timeout = millis(argv[1]);
        std::optional<OptsP> opts;
        if (argc > 2 && !NIL_P(argv[2])) opts = held<OptsP>(argv[2]);
        std::optional<std::vector<c10::Device>> devices;
        if (argc > 5 && !NIL_P(argv[5])) {
            if (!RB_TYPE_P(argv[5], T_ARRAY)) throw Mismatch{};
            devices.emplace();
            for (long i = 0; i < RARRAY_LEN(argv[5]); ++i) devices->push_back(device(rb_ary_entry(argv[5], i)));
        }
        return wrap_group(group_ref(self).splitGroup(int_ranks(argv[0]), timeout, opts, text(3), text(4), devices));
    });
    VALUE merge_options = define_class("C10d::ProcessGroup::MergeOptions");
    using MergeP = c10::intrusive_ptr<c10d::ProcessGroup::MergeOptions>;
    // MergeOptions(timeout = default, group_name = nil, group_desc = nil)
    XSDEF(merge_options, "new", 0, 3, {
        auto text = [&](int i) { return argc > i && !NIL_P(argv[i]) ? std::optional<std::string>(str(argv[i])) : std::nullopt; };
        auto timeout = argc && !NIL_P(argv[0]) ? millis(argv[0]) : kProcessGroupDefaultTimeout;
        return Owned<MergeP>::create(self, c10::make_intrusive<c10d::ProcessGroup::MergeOptions>(timeout, text(1), text(2)));
    });
    XDEF(merge_options, "timeout", 0, 0, return millis_value(held<MergeP>(self)->timeout););
    XDEF(merge_options, "group_name", 0, 0, auto& n = held<MergeP>(self)->group_name; return n ? rstr(*n) : Qnil;);
    XDEF(merge_options, "group_desc", 0, 0, auto& n = held<MergeP>(self)->group_desc; return n ? rstr(*n) : Qnil;);
    XDEF(merge_options, "close", 0, 0, Owned<MergeP>::get(self).reset(); return Qnil;);  // ~MergeOptions
    XDEF(k, "merge_remote_group", 3, 3, {
        int size = static_cast<int>(integer(argv[2]));
        return wrap_group(group_ref(self).mergeRemoteGroup(held<StoreP>(argv[0]), *held<MergeP>(argv[1]), size));
    });
    XSDEF(c10d, "current_process_group", 0, 0, return wrap_group(c10d::currentProcessGroup()););
    XSDEF(c10d, "set_process_group", 1, 1, c10d::setProcessGroup(NIL_P(argv[0]) ? GroupP() : held<GroupP>(argv[0])); return Qnil;);
    XSDEF(c10d, "is_process_group_registered", 1, 1, return flag(c10d::is_process_group_registered(str(argv[0]))););
    XSDEF(c10d, "wait_tensors", 1, 1, return jit::tensors_value(c10d::wait_tensors(jit::tensors(argv[0]))););
    XDEF(k, "get_group_name", 0, 0, return rstr(group_ref(self).getGroupName()););
    XDEF(k, "set_group_name", 1, 1, group_ref(self).setGroupName(str(argv[0])); return Qnil;);
    XDEF(k, "get_group_desc", 0, 0, return rstr(group_ref(self).getGroupDesc()););
    XDEF(k, "set_group_desc", 1, 1, group_ref(self).setGroupDesc(str(argv[0])); return Qnil;);
    XDEF(k, "set_bound_device_id", 1, 1, {
        group_ref(self).setBoundDeviceId(NIL_P(argv[0]) ? std::nullopt : std::optional<at::Device>(device(argv[0])));
        return Qnil;
    });
    XDEF(k, "get_bound_device_id", 0, 0, {
        auto d = group_ref(self).getBoundDeviceId();
        return d ? wrap_device(*d) : Qnil;
    });
    XDEF(k, "close", 0, 0, Owned<GroupP>::get(self).reset(); return Qnil;);  // ~ProcessGroup

    // GroupRegistry.hpp.
    static bool isolation = false;  // get_thread_isolation_mode is not exported: value last set here
    XSDEF(c10d, "set_thread_isolation_mode", 1, 1, {
        c10d::set_thread_isolation_mode(RTEST(argv[0]));
        isolation = RTEST(argv[0]);
        return Qnil;
    });
    XSDEF(c10d, "get_thread_isolation_mode", 0, 0, return flag(isolation););
    XSDEF(c10d, "register_process_group", 2, 2, c10d::register_process_group(str(argv[0]), held<GroupP>(argv[1])); return Qnil;);
    XSDEF(c10d, "resolve_process_group", 1, 1, return wrap_group(c10d::resolve_process_group(str(argv[0]))););
    XSDEF(c10d, "unregister_process_group", 1, 1, c10d::unregister_process_group(str(argv[0])); return Qnil;);
    XSDEF(c10d, "unregister_all_process_groups", 0, 0, c10d::unregister_all_process_groups(); return Qnil;);
    // Work registry (Work.hpp) and functional helpers.
    XSDEF(c10d, "register_work", 2, 2, c10d::register_work(jit::tensor_arg(argv[0]), work_arg(argv[1])); return Qnil;);
    XSDEF(c10d, "unregister_work", 1, 1, c10d::unregister_work(work_arg(argv[0])); return Qnil;);
    XSDEF(c10d, "get_work_registry_size", 0, 0, return SIZET2NUM(c10d::get_work_registry_size()););
    XSDEF(c10d, "wait_tensor", 1, 1, return wrap_tensor(c10d::wait_tensor(jit::tensor_arg(argv[0]))););
    XSDEF(c10d, "allow_inflight_collective_as_graph_input", 0, 0, return flag(c10d::allow_inflight_collective_as_graph_input()););
    XSDEF(c10d, "set_allow_inflight_collective_as_graph_input", 1, 1,
          c10d::set_allow_inflight_collective_as_graph_input(RTEST(argv[0])); return Qnil;);
    // debug.h
    XSDEF(c10d, "set_debug_level", 1, 1, {
        int level = -1;
        std::string n = SYMBOL_P(argv[0]) ? rb_id2name(SYM2ID(argv[0])) : str(argv[0]);
        for (int i = 0; i < 3; ++i) if (n == debug_levels[i]) level = i;
        TORCH_CHECK(level >= 0, "Unknown DebugLevel: ", n);
        c10d::setDebugLevel(static_cast<c10d::DebugLevel>(level));
        return Qnil;
    });
    XSDEF(c10d, "set_debug_level_from_environment", 0, 0, c10d::setDebugLevelFromEnvironment(); return Qnil;);
    XSDEF(c10d, "debug_level", 0, 0, return symbol(debug_levels[static_cast<int>(c10d::debug_level())]););
    XSDEF(c10d, "broadcast_coalesced", 3, 4, {
        auto t = jit::tensors(argv[1]);
        c10d::broadcast_coalesced(held<GroupP>(argv[0]), t, size_arg(argv[2]), argc == 4 ? static_cast<int>(integer(argv[3])) : 0);
        return Qnil;
    });
}

// ------------------------------------------------------------------------------------------
// GradBucket and communication hooks.
struct Bucket {
    std::vector<std::vector<int64_t>> sizes;  // storage of the IntArrayRef in sizes_vec
    std::unique_ptr<c10d::GradBucket> bucket;
};
c10d::GradBucket& bucket_ref(VALUE v) {
    auto& b = Owned<Bucket>::get(v);
    TORCH_CHECK(b.bucket, "Closed GradBucket");
    return *b.bucket;
}
VALUE borrow_bucket(c10d::GradBucket& b) {
    Bucket holder;
    holder.bucket = std::make_unique<c10d::GradBucket>(b);  // copy of the bucket passed by LibTorch
    return Owned<Bucket>::create(bucket_class, std::move(holder));
}

struct RubyHook final : c10d::CommHookInterface {
    VALUE self = Qnil;
    FutureP runHook(c10d::GradBucket& bucket) override {
        VALUE b = borrow_bucket(bucket);
        VALUE result = invoke(self, "run_hook", {b});
        bucket.getBufferRef() = bucket_ref(b).getBufferRef();
        return future_arg(result);
    }
    at::Tensor parseHookResult(const c10::IValue& result) override {
        return jit::tensor_arg(invoke(self, "parse_hook_result", {jit::box_ivalue(result)}));
    }
};
struct RubyCppHook final : c10d::CppCommHookInterface<GroupP> {
    VALUE self = Qnil;
    using c10d::CppCommHookInterface<GroupP>::CppCommHookInterface;
    FutureP runHook(c10d::GradBucket& bucket) override {
        VALUE b = borrow_bucket(bucket);
        VALUE result = invoke(self, "run_hook", {b});
        return future_arg(result);
    }
    const GroupP& state() const { return state_; }
};
using HookP = std::shared_ptr<c10d::CommHookInterface>;

void register_hooks(VALUE c10d) {
    bucket_class = define_class("C10d::GradBucket");
    rb_gc_register_mark_object(bucket_class);
    // GradBucket(index, bucket_count, tensor, offsets, lengths, sizes_vec, parameters, sparse_grad_indices)
    XSDEF(bucket_class, "new", 7, 8, {
        Bucket holder;
        for (long i = 0; i < RARRAY_LEN(argv[5]); ++i) holder.sizes.push_back(jit::ints(rb_ary_entry(argv[5], i)));
        std::vector<c10::IntArrayRef> refs(holder.sizes.begin(), holder.sizes.end());
        std::optional<at::Tensor> sparse;
        if (argc == 8 && !NIL_P(argv[7])) sparse = jit::tensor_arg(argv[7]);
        holder.bucket = std::make_unique<c10d::GradBucket>(size_arg(argv[0]), size_arg(argv[1]), jit::tensor_arg(argv[2]),
                                                          jit::sizes(argv[3]), jit::sizes(argv[4]), refs,
                                                          jit::tensors(argv[6]), sparse);
        return Owned<Bucket>::create(self, std::move(holder));
    });
    XDEF(bucket_class, "get_index", 0, 0, return SIZET2NUM(bucket_ref(self).getIndex()););
    XDEF(bucket_class, "get_buffer", 0, 0, return wrap_tensor(bucket_ref(self).getBuffer()););
    XDEF(bucket_class, "get_buffer_ref", 0, 0, return wrap_tensor(bucket_ref(self).getBufferRef()););
    XDEF(bucket_class, "set_buffer", 1, 1, auto t = jit::tensor_arg(argv[0]); bucket_ref(self).setBuffer(t); return Qnil;);
    XDEF(bucket_class, "get_gradients", 0, 0, return jit::tensors_value(bucket_ref(self).getGradients()););
    XDEF(bucket_class, "get_parameters", 0, 0, return jit::tensors_value(bucket_ref(self).getParameters()););
    XDEF(bucket_class, "is_last", 0, 0, return flag(bucket_ref(self).isLast()););
    XDEF(bucket_class, "get_sparse_grad_indices", 0, 0, {
        auto& s = bucket_ref(self).getSparseGradIndices();
        return s ? wrap_tensor(*s) : Qnil;
    });

    hook_class = define_class("C10d::CommHookInterface");
    rb_gc_register_mark_object(hook_class);
    rb_define_alloc_func(hook_class, +[](VALUE klass) {
        return checked([&] { return Owned<HookP>::create(klass, HookP()); });
    });
    XDEF(hook_class, "initialize", 0, 0, {
        TORCH_CHECK(rb_obj_class(self) != hook_class, "CommHookInterface is abstract: subclass it in Ruby");
        auto h = std::make_shared<RubyHook>();
        h->self = self;
        rb_gc_register_mark_object(self);
        Owned<HookP>::get(self) = h;
        return self;
    });
    auto hook = [](VALUE v) -> c10d::CommHookInterface& { return *held<HookP>(v); };
    (void)hook;
    XDEF(hook_class, "run_hook", 1, 1, {
        auto& h = *held<HookP>(self);
        TORCH_CHECK(!dynamic_cast<RubyHook*>(&h), "Ruby CommHookInterface subclass does not define run_hook");
        return jit::wrap_future(h.runHook(bucket_ref(argv[0])));
    });
    XDEF(hook_class, "parse_hook_result", 1, 1, {
        auto& h = *held<HookP>(self);
        TORCH_CHECK(!dynamic_cast<RubyHook*>(&h), "Ruby CommHookInterface subclass does not define parse_hook_result");
        return wrap_tensor(h.parseHookResult(jit::ivalue(argv[0])));
    });
    XDEF(hook_class, "close", 0, 0, Owned<HookP>::get(self).reset(); return Qnil;);
    // CppCommHookInterface<intrusive_ptr<ProcessGroup>>: state is a ProcessGroup; run_hook in Ruby.
    VALUE cpp = define_class("C10d::CppCommHookInterface", hook_class);
    XDEF(cpp, "initialize", 1, 1, {
        auto h = std::make_shared<RubyCppHook>(held<GroupP>(argv[0]));
        h->self = self;
        rb_gc_register_mark_object(self);
        Owned<HookP>::get(self) = h;
        return self;
    });
    XDEF(cpp, "parse_hook_result", 1, 1, return wrap_tensor(held<HookP>(self)->parseHookResult(jit::ivalue(argv[0]))););
    XDEF(cpp, "state", 0, 0, {
        auto r = dynamic_cast<RubyCppHook*>(held<HookP>(self).get());
        TORCH_CHECK(r, "Not a Ruby CppCommHookInterface");
        return wrap_group(r->state());
    });
    // Built-in hooks (default_comm_hooks.hpp).
    struct Builtin {
        const char* name;
        HookP (*make)(const GroupP&);
    };
    static const Builtin builtins[] = {
        {"C10d::AllReduceCommHook", [](const GroupP& g) -> HookP { return std::make_shared<c10d::AllReduceCommHook>(g); }},
        {"C10d::FP16CompressCommHook", [](const GroupP& g) -> HookP { return std::make_shared<c10d::FP16CompressCommHook>(g); }},
        {"C10d::AllReduceBySumCommHook", [](const GroupP& g) -> HookP { return std::make_shared<c10d::_AllReduceBySumCommHook>(g); }},
    };
    for (auto& b : builtins) {
        VALUE klass = define_class(b.name, cpp);
        rb_ivar_set(klass, rb_intern("@factory"), ULL2NUM(reinterpret_cast<uintptr_t>(b.make)));
        rb_define_singleton_method(klass, "new", rbtorch::Method1([](VALUE k, VALUE group) -> VALUE {
            return checked([&] {
                auto make = reinterpret_cast<HookP (*)(const GroupP&)>(NUM2ULL(rb_ivar_get(k, rb_intern("@factory"))));
                VALUE obj = Owned<HookP>::create(k, make(held<GroupP>(group)));
                rb_iv_set(obj, "@group", group);
                return obj;
            });
        }), 1);
        XDEF(klass, "run_hook", 1, 1, return jit::wrap_future(held<HookP>(self)->runHook(bucket_ref(argv[0]))););
    }
    (void)c10d;
}

// ------------------------------------------------------------------------------------------
// Utils.hpp: assertions call the block with the message (default: raise RuntimeError).
std::function<void(const std::string&)> fail_fn() {
    VALUE block = rb_block_given_p() ? rb_block_proc() : Qnil;
    return [block](const std::string& message) {
        if (!NIL_P(block)) call(block, {rstr(message)});
        TORCH_CHECK(false, message);
    };
}
void register_utils(VALUE c10d) {
    XSDEF(c10d, "get_tensors_numel", 1, 1, return SIZET2NUM(c10d::getTensorsNumel(jit::tensors(argv[0]))););
    XSDEF(c10d, "get_tensor_shapes", 1, 1, return jit::tensors_value(c10d::getTensorShapes(jit::tensors(argv[0]))););
    XSDEF(c10d, "to_string", 1, 1, {
        if (RB_TYPE_P(argv[0], T_ARRAY)) return rstr(c10d::toString(c10::IntArrayRef(jit::ints(argv[0]))));
        auto layout = argument(argv[0], c10::LayoutType::get()).toLayout();
        return rstr(c10d::toString(layout));
    });
    XSDEF(c10d, "split", 2, 2, {
        auto s = str(argv[0]);
        TORCH_CHECK(s.size() == 1, "Expected one separator character");
        return jit::strings_value(c10d::split(s[0], str(argv[1])));
    });
    XSDEF(c10d, "get_cvar_string", 2, 2, return rstr(c10d::getCvarString(jit::strings(argv[0]), str(argv[1]).c_str())););
    XSDEF(c10d, "get_cvar_int", 2, 2, return INT2NUM(c10d::getCvarInt(jit::strings(argv[0]), static_cast<int>(integer(argv[1])))););
    XSDEF(c10d, "get_cvar_bool", 2, 2, return flag(c10d::getCvarBool(jit::strings(argv[0]), RTEST(argv[1]))););
    // assertSameType(type, tensors): the DeprecatedTypeProperties of a Tensor argument.
    XSDEF(c10d, "assert_same_type", 2, 2, {
        c10d::assertSameType(jit::tensor_arg(argv[0]).type(), jit::tensors(argv[1]));
        return Qnil;
    });
    XSDEF(c10d, "assert_same_sizes", 2, 2, {
        auto sizes = jit::ints(argv[0]);
        c10d::assertSameSizes(c10::IntArrayRef(sizes), jit::tensors(argv[1]));
        return Qnil;
    });
    XSDEF(c10d, "assert_same_size_and_type", 1, 1, c10d::assertSameSizeAndType(jit::tensors(argv[0])); return Qnil;);
#define ASSERT_LIST(name, cpp) \
    XSDEF(c10d, name, 1, 1, { auto t = jit::tensors(argv[0]); c10d::cpp(fail_fn(), t); return Qnil; });
    ASSERT_LIST("assert_non_empty", assertNonEmpty)
    ASSERT_LIST("assert_single_element", assertSingleElement)
    ASSERT_LIST("assert_single_element_input", assertSingleElementInput)
    ASSERT_LIST("assert_single_element_output", assertSingleElementOutput)
    ASSERT_LIST("assert_dense", assertDense)
    ASSERT_LIST("assert_cpu", assertCPU)
    ASSERT_LIST("assert_same_device", assertSameDevice)
#undef ASSERT_LIST
    XSDEF(c10d, "assert_gather_output_tensor_list", 2, 2,
          c10d::assertGatherOutputTensorList(fail_fn(), tensor_lists(argv[0]), integer(argv[1])); return Qnil;);
    XSDEF(c10d, "assert_scatter_input_tensor_list", 2, 2,
          c10d::assertScatterInputTensorList(fail_fn(), tensor_lists(argv[0]), integer(argv[1])); return Qnil;);
    XSDEF(c10d, "assert_empty_output_tensor_list", 1, 1,
          c10d::assertEmptyOutputTensorList(fail_fn(), jit::tensors(argv[0])); return Qnil;);
    XSDEF(c10d, "assert_empty_input_tensor_list", 1, 1,
          c10d::assertEmptyInputTensorList(fail_fn(), jit::tensors(argv[0])); return Qnil;);
    XSDEF(c10d, "assert_non_empty_input_tensor_list", 1, 1,
          c10d::assertNonEmptyInputTensorList(fail_fn(), size_arg(argv[0])); return Qnil;);
    XSDEF(c10d, "assert_input_output_tensor_lists_same_size", 2, 2,
          c10d::assertInputOutputTensorListsSameSize(fail_fn(), size_arg(argv[0]), size_arg(argv[1])); return Qnil;);
    XSDEF(c10d, "assert_input_tensor_list_size_equals_world_size", 2, 2,
          c10d::assertInputTensorListSizeEqualsWorldSize(fail_fn(), size_arg(argv[0]), integer(argv[1])); return Qnil;);
    XSDEF(c10d, "assert_allgather_coalesced_output_tensor_lists", 3, 3,
          c10d::assertAllgatherCoalescedOutputTensorLists(fail_fn(), tensor_lists(argv[0]), size_arg(argv[1]), integer(argv[2]));
          return Qnil;);
    XSDEF(c10d, "assert_all_to_all_tensor_list_sizes", 3, 3,
          c10d::assertAllToAllTensorListSizes(fail_fn(), size_arg(argv[0]), size_arg(argv[1]), integer(argv[2])); return Qnil;);
    XSDEF(c10d, "assert_root_rank", 2, 2, c10d::assertRootRank(fail_fn(), integer(argv[0]), integer(argv[1])); return Qnil;);
    XSDEF(c10d, "assert_root_tensor", 2, 2, c10d::assertRootTensor(fail_fn(), integer(argv[0]), integer(argv[1])); return Qnil;);
    // assertTypeMatch(type_or_options, tensors, index): a Tensor gives its DeprecatedTypeProperties.
    XSDEF(c10d, "assert_type_match", 3, 3, {
        auto t = jit::tensors(argv[1]);
        auto i = size_arg(argv[2]);
        if (rb_typeddata_is_kind_of(argv[0], &type_descriptor)) c10d::assertTypeMatch(fail_fn(), tensor(argv[0]).type(), t, i);
        else c10d::assertTypeMatch(fail_fn(), Owned<at::TensorOptions>::get(argv[0]), t, i);
        return Qnil;
    });
    XSDEF(c10d, "assert_sizes_match", 3, 3, {
        auto t = jit::tensors(argv[1]);
        auto sizes = jit::ints(argv[0]);
        c10d::assertSizesMatch(fail_fn(), c10::IntArrayRef(sizes), t, size_arg(argv[2]));
        return Qnil;
    });
    XSDEF(c10d, "assert_layout_match", 1, 3, {
        if (argc == 1) {
            auto t = jit::tensors(argv[0]);
            c10d::assertLayoutMatch(fail_fn(), t);
        } else {
            auto t = jit::tensors(argv[1]);
            auto layout = argument(argv[0], c10::LayoutType::get()).toLayout();
            c10d::assertLayoutMatch(fail_fn(), layout, t, argc == 3 ? size_arg(argv[2]) : 0);
        }
        return Qnil;
    });
    XSDEF(c10d, "assert_type_and_sizes_match", 1, 3, {
        auto t = jit::tensors(argv[0]);
        if (argc == 1) c10d::assertTypeAndSizesMatch(fail_fn(), t);
        else {
            auto sizes = jit::ints(argv[2]);
            if (rb_typeddata_is_kind_of(argv[1], &type_descriptor))
                c10d::assertTypeAndSizesMatch(fail_fn(), t, tensor(argv[1]).type(), c10::IntArrayRef(sizes));
            else
                c10d::assertTypeAndSizesMatch(fail_fn(), t, Owned<at::TensorOptions>::get(argv[1]), c10::IntArrayRef(sizes));
        }
        return Qnil;
    });
    // fmap(inputs, fn): Array mapped by the block (header template).
    XSDEF(c10d, "fmap", 1, 1, {
        auto items = jit::tensors(argv[0]);
        VALUE block = rb_block_proc();
        auto out = c10d::fmap(items, [&](const at::Tensor& t) { return call(block, {wrap_tensor(t)}); });
        VALUE result = array();
        for (auto v : out) push(result, v);
        return result;
    });
    XSDEF(c10d, "flatten_dense_tensors", 1, 1, return wrap_tensor(c10d::flattenDenseTensors(jit::tensors(argv[0]))););
    XSDEF(c10d, "new_like_flat", 1, 2, {
        if (argc == 2) {
            auto lists = tensor_lists(argv[0]);
            return wrap_tensor(c10d::newLikeFlat(lists, size_arg(argv[1])));
        }
        auto t = jit::tensors(argv[0]);
        return wrap_tensor(c10d::newLikeFlat(t));
    });
    XSDEF(c10d, "get_sizes", 1, 1,
          return list(c10d::getSizes(jit::tensors(argv[0])), [](const std::vector<int64_t>& s) { return jit::ints_value(s); }););
    XSDEF(c10d, "get_devices", 1, 1, {
        VALUE out = array();
        for (int d : c10d::getDevices(jit::tensors(argv[0]))) push(out, INT2NUM(d));
        return out;
    });
    // getDataPointer<T>: address of the data as T* (T from the tensor dtype).
    XSDEF(c10d, "get_data_pointer", 1, 1, return address(c10d::getDataPointer<char>(jit::tensor_arg(argv[0]))););
    XSDEF(c10d, "get_data_pointers", 1, 1, {
        VALUE out = array();
        for (auto p : c10d::getDataPointers<char>(jit::tensors(argv[0]))) push(out, address(p));
        return out;
    });
    XSDEF(c10d, "check_split_sizes", 3, 3,
          c10d::checkSplitSizes(jit::ints(argv[0]), jit::tensor_arg(argv[1]), static_cast<int>(integer(argv[2]))); return Qnil;);
    // computeLengthsAndOffsets(split_sizes, tensor, group_size) or (tensors): [total, lengths, offsets].
    XSDEF(c10d, "compute_lengths_and_offsets", 1, 3, {
        std::vector<int64_t> lengths, offsets;
        size_t total;
        if (argc == 1) {
            auto t = jit::tensors(argv[0]);
            lengths.resize(t.size());
            offsets.resize(t.size());
            total = c10d::computeLengthsAndOffsets(t, &lengths, &offsets);
        } else {
            auto n = size_arg(argv[2]);
            lengths.resize(n);
            offsets.resize(n);
            total = c10d::computeLengthsAndOffsets(jit::ints(argv[0]), jit::tensor_arg(argv[1]), &lengths, &offsets);
        }
        return rb_ary_new_from_args(3, SIZET2NUM(total), jit::ints_value(lengths), jit::ints_value(offsets));
    });
    XSDEF(c10d, "get_global_rank_start_and_stride", 1, 1, {
        std::vector<uint64_t> ranks;
        for (auto r : jit::ints(argv[0])) ranks.push_back(static_cast<uint64_t>(r));
        int start = 0, stride = 0;
        c10d::getGlobalRankStartAndStride(ranks, start, stride);
        return rb_ary_new_from_args(2, INT2NUM(start), INT2NUM(stride));
    });
    // tcputil: socket descriptors (Integer); values and vectors of int64_t.
    VALUE tcp = rb_define_module_under(c10d, "Tcputil");
    XSDEF(tcp, "send_bytes", 2, 3, {
        auto s = str(argv[1]);
        c10d::tcputil::sendBytes<char>(static_cast<int>(integer(argv[0])), s.data(), s.size(), argc == 3 && RTEST(argv[2]));
        return Qnil;
    });
    XSDEF(tcp, "recv_bytes", 2, 2, {
        std::string s(size_arg(argv[1]), '\0');
        c10d::tcputil::recvBytes<char>(static_cast<int>(integer(argv[0])), s.data(), s.size());
        return jit::bytes(s.data(), s.size());
    });
    XSDEF(tcp, "send_value", 2, 3,
          c10d::tcputil::sendValue<int64_t>(static_cast<int>(integer(argv[0])), integer(argv[1]), argc == 3 && RTEST(argv[2]));
          return Qnil;);
    XSDEF(tcp, "recv_value", 1, 1, return rint(c10d::tcputil::recvValue<int64_t>(static_cast<int>(integer(argv[0])))););
    XSDEF(tcp, "send_vector", 2, 3,
          c10d::tcputil::sendVector<int64_t>(static_cast<int>(integer(argv[0])), jit::ints(argv[1]), argc == 3 && RTEST(argv[2]));
          return Qnil;);
    XSDEF(tcp, "recv_vector", 1, 1, return jit::ints_value(c10d::tcputil::recvVector<int64_t>(static_cast<int>(integer(argv[0])))););
    XSDEF(tcp, "send_string", 2, 3,
          c10d::tcputil::sendString(static_cast<int>(integer(argv[0])), str(argv[1]), argc == 3 && RTEST(argv[2])); return Qnil;);
    XSDEF(tcp, "recv_string", 1, 1, return rstr(c10d::tcputil::recvString(static_cast<int>(integer(argv[0])))););
}
}  // namespace

void register_c10d(VALUE mod) {
    VALUE c10d = rb_define_module_under(mod, "C10d");
    register_types(c10d);
    register_stores(c10d);
    register_window(c10d);
    register_backend(c10d);
    register_group(c10d);
    register_hooks(c10d);
    register_utils(c10d);
}
}  // namespace ext
}  // namespace rbtorch
