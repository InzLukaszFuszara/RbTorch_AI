// Stage 1.5: saved variables, forward gradients, autograd metadata and views, VariableHooks.
#ifdef RBTORCH_CUDA
#include <torch/csrc/autograd/functions/comm.h>
#endif

namespace torch::autograd {
// ChainedViewFunc (variable.cpp, not exported from libtorch_cpu.so; unchanged from 2.8.0 to 2.15.0).
std::vector<c10::SymInt> ChainedViewFunc::get_symints() const {
    auto symints = first->get_symints();
    auto second_symints = second->get_symints();
    symints.reserve(symints.size() + second_symints.size());
    symints.insert(symints.end(), std::make_move_iterator(second_symints.begin()),
                   std::make_move_iterator(second_symints.end()));
    return symints;
}
std::vector<at::Tensor> ChainedViewFunc::get_tensors() const {
    auto tensors = first->get_tensors();
    auto second_tensors = second->get_tensors();
    tensors.reserve(tensors.size() + second_tensors.size());
    tensors.insert(tensors.end(), std::make_move_iterator(second_tensors.begin()),
                   std::make_move_iterator(second_tensors.end()));
    return tensors;
}
at::Tensor ChainedViewFunc::operator()(const at::Tensor& input_base) const { return (*second)((*first)(input_base)); }
std::unique_ptr<ViewFunc> ChainedViewFunc::clone_and_set(std::optional<std::vector<c10::SymInt>> symints,
                                                         std::optional<std::vector<at::Tensor>> tensors) const {
    std::optional<std::vector<c10::SymInt>> first_symints;
    std::optional<std::vector<c10::SymInt>> second_symints;
    if (symints.has_value()) {
        TORCH_INTERNAL_ASSERT(symints->size() == num_symints());
        first_symints = std::vector<c10::SymInt>(symints->begin(),
                                                 symints->begin() + static_cast<std::ptrdiff_t>(first->num_symints()));
        second_symints = std::vector<c10::SymInt>(symints->begin() + static_cast<std::ptrdiff_t>(first->num_symints()),
                                                  symints->end());
    }
    std::optional<std::vector<at::Tensor>> first_tensors;
    std::optional<std::vector<at::Tensor>> second_tensors;
    if (tensors.has_value()) {
        TORCH_INTERNAL_ASSERT(tensors->size() == num_tensors());
        first_tensors = std::vector<at::Tensor>(tensors->begin(),
                                                tensors->begin() + static_cast<std::ptrdiff_t>(first->num_tensors()));
        second_tensors = std::vector<at::Tensor>(tensors->begin() + static_cast<std::ptrdiff_t>(first->num_tensors()),
                                                 tensors->end());
    }
    return std::make_unique<ChainedViewFunc>(first->clone_and_set(first_symints, first_tensors),
                                             second->clone_and_set(second_symints, second_tensors));
}
}  // namespace torch::autograd

namespace rbtorch {
namespace simple {
VALUE saved_variable_class, forward_level_class, forward_grad_class, autograd_meta_class, view_meta_class,
    view_func_class, chained_view_class, erroring_view_class, view_info_class, variable_function_class,
    variable_hooks_class, delay_handler_class, scatter_class, gather_class;

// SavedVariable.
ag::SavedVariable& saved_of(VALUE value) { return object<ag::SavedVariable>(value); }
VALUE saved_variable_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 0, 3);
    return run([&] {
        if (argc == 0) return wrap_shared_as(klass, std::make_shared<ag::SavedVariable>());
        if (argc == 1 && rb_typeddata_is_kind_of(argv[0], &Owned<Ref<ag::SavedVariable>>::type))
            return wrap_shared_as(klass, std::make_shared<ag::SavedVariable>(std::move(saved_of(argv[0]))));
        rb_check_arity(argc, 2, 3);
        bool output = In<bool>(argv[1]).get();
        bool inplace = arg_bool(argc, argv, 2, false);
        if (NIL_P(argv[0]))
            return wrap_shared_as(klass, std::make_shared<ag::SavedVariable>(std::optional<ag::Variable>(), output, inplace));
        return wrap_shared_as(klass, std::make_shared<ag::SavedVariable>(ag::Variable(In<at::Tensor>(argv[0]).get()), output, inplace));
    });
}
VALUE saved_variable_call(int argc, VALUE* argv, VALUE self) {
    ID id = rb_frame_this_func();
    return engine_run([&]() -> VALUE {
        auto& saved = saved_of(self);
        if (id == rb_intern("unpack")) {
            rb_check_arity(argc, 0, 1);
            auto node = argc ? node_ptr(argv[0]) : nullptr;
            return tensor_or_nil(gvl::engine([&] { return saved.unpack(node); }));
        }
        if (id == rb_intern("assign")) {
            rb_check_arity(argc, 1, 1);
            saved = std::move(saved_of(argv[0]));
            return self;
        }
        if (id == rb_intern("register_hooks")) {
            rb_check_arity(argc, 1, 1);
            auto hooks = take<ag::SavedVariableHooks>(argv[0]);
            gvl::engine([&] { saved.register_hooks(std::move(hooks)); });
            return Qnil;
        }
        rb_check_arity(argc, 0, 0);
        if (id == rb_intern("reset_data")) saved.reset_data();
        else if (id == rb_intern("has_hooks")) return flag(saved.has_hooks());
        else if (id == rb_intern("retrieve_unpack_hook")) return python_address(saved.retrieve_unpack_hook());
        else if (id == rb_intern("get_raw_data")) {
            auto data = saved.get_raw_data();
            return data ? tensor_or_nil(*data) : Qnil;
        } else {
            auto data = saved.retrieve_unpack_hook_data();
            return data ? rb_ary_new_from_args(2, Qnil, Qnil) : Qnil;
        }
        return Qnil;
    });
}

// ForwardADLevel and ForwardGrad.
VALUE level_value(std::shared_ptr<ag::ForwardADLevel> level) { return wrap_shared_as(forward_level_class, std::move(level)); }
VALUE forward_level_new(VALUE klass, VALUE idx) {
    return run([&] { return wrap_shared_as(klass, std::make_shared<ag::ForwardADLevel>(In<uint64_t>(idx).get())); });
}
VALUE forward_level_static(int argc, VALUE* argv, VALUE) {
    ID id = rb_frame_this_func();
    return run([&]() -> VALUE {
        if (id == rb_intern("get_next_idx")) {
            rb_check_arity(argc, 0, 0);
            return ULL2NUM(ag::ForwardADLevel::get_next_idx());
        }
        if (id == rb_intern("has_any_level")) {
            rb_check_arity(argc, 0, 0);
            return flag(ag::ForwardADLevel::has_any_level());
        }
        rb_check_arity(argc, 1, 1);
        auto idx = In<uint64_t>(argv[0]).get();
        if (id == rb_intern("release_idx")) {
            ag::ForwardADLevel::release_idx(idx);
            return Qnil;
        }
        if (id == rb_intern("get_by_idx")) return level_value(ag::ForwardADLevel::get_by_idx(idx));
        return level_value(ag::ForwardADLevel::try_get_by_idx(idx));
    });
}
std::shared_ptr<ag::ForwardGrad> grad_ptr(VALUE value) {
    auto& ref = Owned<Ref<ag::ForwardGrad>>::get(value);
    TORCH_CHECK(ref.owned, "Borrowed forward gradient");
    return ref.owned;
}
VALUE forward_level_update(VALUE self, VALUE grad) {
    ID id = rb_frame_this_func();
    return run([&] {
        auto& level = object<ag::ForwardADLevel>(self);
        if (id == rb_intern("erase")) level.erase(grad_ptr(grad));
        else level.insert(grad_ptr(grad));
        return Qnil;
    });
}
VALUE forward_grad_new(VALUE klass) { return run([&] { return wrap_shared_as(klass, std::make_shared<ag::ForwardGrad>()); }); }
VALUE forward_grad_call(int argc, VALUE* argv, VALUE self) {
    ID id = rb_frame_this_func();
    return run([&]() -> VALUE {
        auto& grad = object<ag::ForwardGrad>(self);
        if (id == rb_intern("set_value")) {
            rb_check_arity(argc, 2, 2);
            grad.set_value(In<at::Tensor>(argv[0]).get(), In<uint64_t>(argv[1]).get());
            return Qnil;
        }
        if (id == rb_intern("reset")) {
            rb_check_arity(argc, 1, 2);
            grad.reset(In<uint64_t>(argv[0]).get(), arg_bool(argc, argv, 1, true));
            return Qnil;
        }
        if (id == rb_intern("value")) {
            rb_check_arity(argc, 1, 1);
            return tensor_or_nil(grad.value(In<uint64_t>(argv[0]).get()));
        }
        if (id == rb_intern("contains")) {
            rb_check_arity(argc, 1, 1);
            return flag(grad.contains(In<uint64_t>(argv[0]).get()));
        }
        rb_check_arity(argc, 0, 0);
        if (id == rb_intern("clear")) grad.clear();
        else return flag(grad.empty());
        return Qnil;
    });
}
VALUE forward_grad_undef(VALUE) { return run([&] { return tensor_or_nil(ag::ForwardGrad::undef_grad()); }); }

// AutogradMeta and DifferentiableViewMeta.
const char* creation_names[] = {"default", "in_custom_function", "multi_output_node", "no_grad_mode", "inference_mode"};
ag::CreationMeta creation_meta(VALUE value) {
    if (!SYMBOL_P(value)) throw Mismatch{};
    std::string text = rb_id2name(rb_sym2id(value));
    for (int i = 0; i < 5; ++i)
        if (text == creation_names[i]) return static_cast<ag::CreationMeta>(i);
    throw Mismatch{};
}
VALUE creation_value(ag::CreationMeta meta) { return symbol(creation_names[static_cast<int>(meta)]); }
ag::AutogradMeta& meta_of(VALUE value) { return object<ag::AutogradMeta>(value); }
ag::DifferentiableViewMeta& view_meta_of(VALUE value) {
    auto meta = dynamic_cast<ag::DifferentiableViewMeta*>(&meta_of(value));
    TORCH_CHECK(meta, "Not a DifferentiableViewMeta");
    return *meta;
}
VALUE wrap_meta(ag::AutogradMeta* meta, VALUE owner) {
    if (!meta) return Qnil;
    bool view = dynamic_cast<ag::DifferentiableViewMeta*>(meta) != nullptr;
    return wrap_borrowed_as(view ? view_meta_class : autograd_meta_class, *meta, owner);
}
VALUE get_autograd_meta_fn(VALUE, VALUE tensor) {
    return run([&] { return wrap_meta(ag::impl::get_autograd_meta(In<at::Tensor>(tensor).get()), tensor); });
}
VALUE autograd_meta_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 0, 3);
    return run([&] {
        at::TensorImpl* impl = argc && !NIL_P(argv[0]) ? In<at::Tensor>(argv[0]).get().unsafeGetTensorImpl() : nullptr;
        bool requires_grad = arg_bool(argc, argv, 1, false);
        ag::Edge edge = argc > 2 && !NIL_P(argv[2]) ? edge_of(argv[2]) : ag::Edge();
        VALUE result = wrap_shared_as(klass, std::make_shared<ag::AutogradMeta>(impl, requires_grad, edge));
        if (argc) rb_iv_set(result, "@tensor", argv[0]);
        return result;
    });
}
VALUE autograd_meta_call(int argc, VALUE* argv, VALUE self) {
    ID id = rb_frame_this_func();
    return run([&]() -> VALUE {
        auto& meta = meta_of(self);
        if (id == rb_intern("set_requires_grad")) {
            rb_check_arity(argc, 2, 2);
            meta.set_requires_grad(In<bool>(argv[0]).get(), In<at::Tensor>(argv[1]).get().unsafeGetTensorImpl());
            return Qnil;
        }
        if (id == rb_intern("fw_grad")) {
            rb_check_arity(argc, 2, 2);
            return tensor_or_nil(meta.fw_grad(In<uint64_t>(argv[0]).get(), In<at::Tensor>(argv[1]).get()));
        }
        if (id == rb_intern("set_fw_grad")) {
            rb_check_arity(argc, 4, 4);
            meta.set_fw_grad(In<at::Tensor>(argv[0]).get(), In<at::Tensor>(argv[1]).get(), In<uint64_t>(argv[2]).get(),
                             In<bool>(argv[3]).get());
            return Qnil;
        }
        if (id == rb_intern("grad_dtype")) {
            rb_check_arity(argc, 1, 1);
            return grad_dtype_value(meta.grad_dtype(In<at::Tensor>(argv[0]).get()));
        }
        if (id == rb_intern("set_grad_dtype")) {
            rb_check_arity(argc, 2, 2);
            meta.set_grad_dtype(grad_dtype_arg(argv[0]), In<at::Tensor>(argv[1]).get());
            return Qnil;
        }
        rb_check_arity(argc, 0, 0);
        if (id == rb_intern("requires_grad")) return flag(meta.requires_grad());
        if (id == rb_intern("mutable_grad")) return tensor_or_nil(meta.mutable_grad());
        if (id == rb_intern("grad")) return tensor_or_nil(meta.grad());
        if (id == rb_intern("grad_fn")) return wrap_node(meta.grad_fn_);
        if (id == rb_intern("output_nr")) return UINT2NUM(meta.output_nr_);
        if (id == rb_intern("retains_grad")) return flag(meta.retains_grad_);
        return flag(meta.is_view_);
    });
}
ag::ViewInfo& view_info_of(VALUE value) { return object<ag::ViewInfo>(value); }
std::optional<ag::ViewInfo> take_view_info(VALUE value) {
    if (NIL_P(value)) return std::nullopt;
    return std::move(*take<ag::ViewInfo>(value));
}
VALUE view_meta_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 4, 5);
    return run([&] {
        auto impl = In<at::Tensor>(argv[0]).get().unsafeGetTensorImpl();
        auto creation = argc > 4 ? creation_meta(argv[4]) : ag::CreationMeta::DEFAULT;
        bool shared = In<bool>(argv[3]).get();
        auto backward = take_view_info(argv[1]);
        auto forward = take_view_info(argv[2]);
        std::shared_ptr<ag::AutogradMeta> meta =
            std::make_shared<ag::DifferentiableViewMeta>(impl, std::move(backward), std::move(forward), shared, creation);
        VALUE result = wrap_shared_as(klass, meta);
        rb_iv_set(result, "@tensor", argv[0]);
        return result;
    });
}
VALUE view_meta_call(int argc, VALUE* argv, VALUE self) {
    ID id = rb_frame_this_func();
    return run([&]() -> VALUE {
        auto& meta = view_meta_of(self);
        if (id == rb_intern("set_attr_version")) {
            rb_check_arity(argc, 1, 1);
            meta.set_attr_version(In<uint32_t>(argv[0]).get());
            return Qnil;
        }
        if (id == rb_intern("set_creation_meta")) {
            rb_check_arity(argc, 1, 1);
            meta.set_creation_meta(creation_meta(argv[0]));
            return Qnil;
        }
        rb_check_arity(argc, 0, 0);
        if (id == rb_intern("shared_view_info")) return flag(meta.shared_view_info());
        if (id == rb_intern("has_bw_view")) return flag(meta.has_bw_view());
        if (id == rb_intern("has_fw_view")) return flag(meta.has_fw_view());
        if (id == rb_intern("get_attr_version")) return UINT2NUM(meta.get_attr_version());
        if (id == rb_intern("get_creation_meta")) return creation_value(meta.get_creation_meta());
        auto& info = id == rb_intern("get_backward_view") ? meta.get_backward_view() : meta.get_forward_view();
        return wrap_borrowed_as(view_info_class, const_cast<ag::ViewInfo&>(info), self);
    });
}

// ViewFunc, ChainedViewFunc, ErroringViewFunc and ViewInfo.
VALUE view_func_class_for(const ag::ViewFunc* func) {
    const std::string name = typeid(*func).name();
    if (name == typeid(ag::ChainedViewFunc).name()) return chained_view_class;
    if (name == typeid(ag::ErroringViewFunc).name()) return erroring_view_class;
    return view_func_class;
}
VALUE wrap_view_func(std::unique_ptr<ag::ViewFunc> func) {
    if (!func) return Qnil;
    VALUE klass = view_func_class_for(func.get());
    return wrap_unique_as(klass, std::move(func));
}
VALUE chained_new(VALUE klass, VALUE first, VALUE second) {
    return run([&] {
        auto a = take<ag::ViewFunc>(first);
        auto b = take<ag::ViewFunc>(second);
        return wrap_unique_as<ag::ViewFunc>(klass, std::make_unique<ag::ChainedViewFunc>(std::move(a), std::move(b)));
    });
}
VALUE erroring_new(VALUE klass, VALUE message) {
    return run([&] { return wrap_unique_as<ag::ViewFunc>(klass, std::make_unique<ag::ErroringViewFunc>(string_arg(message))); });
}
template <class T>
std::optional<std::vector<T>> optional_vector(VALUE value) {
    if (NIL_P(value)) return std::nullopt;
    if constexpr (std::is_same_v<T, at::Tensor>) return vars(value);
    else return List<T>(value).value;
}
VALUE view_func_call(int argc, VALUE* argv, VALUE self) {
    ID id = rb_frame_this_func();
    return run([&]() -> VALUE {
        const auto& func = object<ag::ViewFunc>(self);
        Out out{self, 0, nullptr};
        if (id == rb_intern("call")) {
            rb_check_arity(argc, 1, 1);
            return wrap_tensor(func(In<at::Tensor>(argv[0]).get()));
        }
        if (id == rb_intern("clone_and_set")) {
            rb_check_arity(argc, 0, 2);
            auto symints = argc > 0 ? optional_vector<c10::SymInt>(argv[0]) : std::nullopt;
            auto tensors = argc > 1 ? optional_vector<at::Tensor>(argv[1]) : std::nullopt;
            return wrap_view_func(func.clone_and_set(symints, tensors));
        }
        rb_check_arity(argc, 0, 0);
        if (id == rb_intern("get_symints")) return out(func.get_symints());
        if (id == rb_intern("num_symints")) return ULL2NUM(func.num_symints());
        if (id == rb_intern("get_tensors")) return vars_value(func.get_tensors());
        return ULL2NUM(func.num_tensors());
    });
}
using VariableFn = std::function<ag::Variable(const ag::Variable&)>;
VariableFn variable_fn(VALUE value) {
    if (NIL_P(value)) return nullptr;
    if (rb_obj_is_proc(value)) return variable_function(value);
    return Owned<VariableFn>::get(value);
}
VALUE variable_fn_value(const VariableFn& fn) {
    if (!fn) return Qnil;
    return Owned<VariableFn>::create(variable_function_class, fn);
}
VALUE variable_fn_call(VALUE self, VALUE tensor) {
    return engine_run([&] {
        auto fn = Owned<VariableFn>::get(self);
        ag::Variable value = NIL_P(tensor) ? ag::Variable() : ag::Variable(In<at::Tensor>(tensor).get());
        return tensor_or_nil(gvl::engine([&] { return fn(value); }));
    });
}
VALUE view_info_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 1, 3);
    return run([&] {
        auto base = In<at::Tensor>(argv[0]).get();
        auto func = argc > 1 ? take_optional<ag::ViewFunc>(argv[1]) : nullptr;
        auto rev = argc > 2 ? variable_fn(argv[2]) : nullptr;
        return wrap_unique_as<ag::ViewInfo>(klass, std::make_unique<ag::ViewInfo>(base, std::move(func), rev));
    });
}
VALUE view_info_call(int argc, VALUE* argv, VALUE self) {
    ID id = rb_frame_this_func();
    return run([&]() -> VALUE {
        auto& info = view_info_of(self);
        if (id == rb_intern("chain")) {
            rb_check_arity(argc, 2, 4);
            auto func = argc > 2 ? take_optional<ag::ViewFunc>(argv[2]) : nullptr;
            auto rev = argc > 3 ? variable_fn(argv[3]) : nullptr;
            auto chained = info.chain(In<at::Tensor>(argv[0]).get(), In<at::Tensor>(argv[1]).get(), std::move(func), rev);
            return wrap_unique_as<ag::ViewInfo>(view_info_class, std::make_unique<ag::ViewInfo>(std::move(chained)));
        }
        rb_check_arity(argc, 0, 0);
        if (id == rb_intern("has_view_fn")) return flag(info.has_view_fn());
        if (id == rb_intern("view_fn")) {
            auto& func = info.view_fn();
            return wrap_borrowed_as(view_func_class_for(&func), const_cast<ag::ViewFunc&>(func), self);
        }
        if (id == rb_intern("rev_view_fn")) return variable_fn_value(info.rev_view_fn());
        return tensor_or_nil(info.base_);
    });
}
VALUE make_variable_differentiable_view_fn(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 5, 6);
    return run([&] {
        auto data = In<at::Tensor>(argv[0]).get();
        auto creation = creation_meta(argv[4]);
        bool shared = In<bool>(argv[3]).get();
        bool allow = arg_bool(argc, argv, 5, true);
        auto backward = take_view_info(argv[1]);
        auto forward = take_view_info(argv[2]);
        return tensor_or_nil(ag::make_variable_differentiable_view(data, std::move(backward), std::move(forward), shared,
                                                                   creation, allow));
    });
}
VALUE make_variable_non_differentiable_view_fn(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 2, 3);
    return run([&] {
        return tensor_or_nil(ag::make_variable_non_differentiable_view(In<at::Tensor>(argv[0]).get(),
                                                                       In<at::Tensor>(argv[1]).get(),
                                                                       arg_bool(argc, argv, 2, true)));
    });
}
VALUE make_variable_fn(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 1, 3);
    return run([&] {
        at::Tensor data = In<at::Tensor>(argv[0]).get();
        if (argc > 1 && rb_typeddata_is_kind_of(argv[1], &Owned<Ref<ag::Edge>>::type))
            return tensor_or_nil(ag::make_variable(data, edge_of(argv[1]), arg_bool(argc, argv, 2, true)));
        return tensor_or_nil(ag::make_variable(data, arg_bool(argc, argv, 1, false), arg_bool(argc, argv, 2, true)));
    });
}
VALUE propagate_creation_meta_fn(VALUE, VALUE previous, VALUE next) {
    return run([&] { return creation_value(ag::propagate_creation_meta(creation_meta(previous), creation_meta(next))); });
}
VALUE handle_view_on_rebase_fn(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 1, 2);
    return run([&] {
        ag::handle_view_on_rebase(&view_meta_of(argv[0]), arg_bool(argc, argv, 1, false));
        return Qnil;
    });
}
VALUE has_same_meta_fn(VALUE, VALUE base, VALUE other) {
    return run([&] { return flag(ag::utils::has_same_meta(In<at::Tensor>(base).get(), In<at::Tensor>(other).get())); });
}

// VariableHooks: the instance registered by LibTorch, called through VariableHooksInterface.
const at::impl::VariableHooksInterface& hooks() { return *at::impl::GetVariableHooks(); }
VALUE variable_hooks_new(VALUE klass) {
    return run([&] { return Owned<const at::impl::VariableHooksInterface*>::create(klass, &hooks()); });
}
VALUE variable_hooks_call(int argc, VALUE* argv, VALUE) {
    ID id = rb_frame_this_func();
    if (id == rb_intern("_register_hook")) {
        rb_check_arity(argc, 1, 2);
        VALUE proc = block_or(argc, argv, 1);
        return run([&] {
            TORCH_CHECK(rb_obj_is_proc(proc), "Expected a block or Proc");
            const at::TensorBase& tensor = In<at::Tensor>(argv[0]).get();
            return UINT2NUM(hooks()._register_hook(tensor, tensor_hook(proc, &tensor)));
        });
    }
    if (id == rb_intern("basic_autograd_not_implemented_fallback")) {
        rb_check_arity(argc, 3, 3);
        return engine_run([&] {
            auto op = schemas::resolve(argv[0]);
            auto keys = Owned<c10::DispatchKeySet>::get(argv[1]);
            if (!RB_TYPE_P(argv[2], T_ARRAY)) throw Mismatch{};
            torch::jit::Stack stack;
            for (long i = 0; i < RARRAY_LEN(argv[2]); ++i) stack.push_back(argument(rb_ary_entry(argv[2], i), c10::AnyType::get()));
            gvl::engine([&] { hooks().basic_autograd_not_implemented_fallback(op, keys, &stack); });
            VALUE result = rb_ary_new();
            for (const auto& item : stack) rb_ary_push(result, unpack(item));
            return result;
        });
    }
    if (id == rb_intern("_backward")) {
        rb_check_arity(argc, 2, 5);
        return engine_run([&] {
            at::Tensor self = In<at::Tensor>(argv[0]).get();
            auto inputs = vars(argv[1]);
            std::optional<at::Tensor> gradient;
            if (argc > 2 && !NIL_P(argv[2])) gradient = In<at::Tensor>(argv[2]).get();
            std::optional<bool> keep;
            if (argc > 3 && !NIL_P(argv[3])) keep = In<bool>(argv[3]).get();
            bool create = arg_bool(argc, argv, 4, false);
            gvl::engine([&] { hooks()._backward(self, inputs, gradient, keep, create); });
            return Qnil;
        });
    }
    return run([&]() -> VALUE {
        rb_check_arity(argc, 1, 2);
        auto& tensor = In<at::Tensor>(argv[0]).get();
        auto& h = hooks();
        if (id == rb_intern("remove_hook")) {
            rb_check_arity(argc, 2, 2);
            h.remove_hook(tensor, In<unsigned>(argv[1]).get());
            return Qnil;
        }
        if (id == rb_intern("set_data")) {
            rb_check_arity(argc, 2, 2);
            h.set_data(tensor, In<at::Tensor>(argv[1]).get());
            return Qnil;
        }
        if (id == rb_intern("requires_grad_")) {
            rb_check_arity(argc, 2, 2);
            h.requires_grad_(tensor, In<bool>(argv[1]).get());
            return Qnil;
        }
        if (id == rb_intern("set_grad_dtype")) {
            rb_check_arity(argc, 2, 2);
            h.set_grad_dtype(tensor, grad_dtype_arg(argv[1]));
            return Qnil;
        }
        rb_check_arity(argc, 1, 1);
        if (id == rb_intern("grad_dtype")) return grad_dtype_value(h.grad_dtype(tensor));
        if (id == rb_intern("tensor_data")) return tensor_or_nil(h.tensor_data(tensor));
        if (id == rb_intern("variable_data")) return tensor_or_nil(h.variable_data(tensor));
        if (id == rb_intern("grad_fn")) return wrap_node(h.grad_fn(tensor));
        if (id == rb_intern("is_view")) return flag(h.is_view(tensor));
        if (id == rb_intern("base")) return tensor_or_nil(h.base(tensor));
        if (id == rb_intern("name")) return ruby_string(h.name(tensor));
        if (id == rb_intern("is_leaf")) return flag(h.is_leaf(tensor));
        if (id == rb_intern("output_nr")) return LL2NUM(h.output_nr(tensor));
        if (id == rb_intern("data")) return tensor_or_nil(h.data(tensor));
        if (id == rb_intern("_version")) return LL2NUM(h._version(tensor));
        if (id == rb_intern("retains_grad")) return flag(h.retains_grad(tensor));
        h.retain_grad(tensor);
        return Qnil;
    });
}

// VariableInfo.
VALUE variable_info_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 0, 2);
    return run([&] {
        if (!argc) return wrap_shared_as(klass, std::make_shared<ag::VariableInfo>());
        return wrap_shared_as(klass, std::make_shared<ag::VariableInfo>(In<at::Tensor>(argv[0]).get(), arg_bool(argc, argv, 1, false)));
    });
}
VALUE variable_info_read(VALUE self) {
    ID id = rb_frame_this_func();
    return run([&]() -> VALUE {
        auto& info = object<ag::VariableInfo>(self);
        Out out{self, 0, nullptr};
        if (id == rb_intern("zeros")) {
            // The device guard of VariableInfo::zeros is local: it is reset when the call returns.
            at::OptionalDeviceGuard guard;
            return tensor_or_nil(info.zeros(guard));
        }
        if (id == rb_intern("layout")) return out(info.layout);
        if (id == rb_intern("device")) return out(info.device);
        if (id == rb_intern("scalar_type")) return out(info.scalar_type);
        if (id == rb_intern("size")) return out(info.size);
        if (id == rb_intern("requires_grad")) return flag(info.requires_grad);
        if (id == rb_intern("is_empty")) return flag(info.is_empty);
        return info.the_var ? tensor_or_nil(*info.the_var) : Qnil;
    });
}

// DelayWarningHandler: #capture installs it for a block; #replay_warnings sends the warnings on.
using DelayHandler = ag::utils::DelayWarningHandler;
VALUE delay_new(VALUE klass) { return run([&] { return wrap_shared_as(klass, std::make_shared<DelayHandler>()); }); }
VALUE delay_replay(VALUE self) {
    return run([&] {
        object<DelayHandler>(self).replay_warnings();
        return Qnil;
    });
}
VALUE delay_capture(VALUE self) {
    rb_need_block();
    int state = 0;
    VALUE result = run([&] {
        c10::WarningUtils::WarningHandlerGuard guard(&object<DelayHandler>(self));
        return rb_protect(rb_yield, self, &state);
    });
    if (state) rb_jump_tag(state);
    return result;
}

#ifdef RBTORCH_CUDA
VALUE scatter_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 1, 5);
    return run([&] {
        std::vector<at::Device> devices;
        if (!RB_TYPE_P(argv[0], T_ARRAY)) throw Mismatch{};
        for (long i = 0; i < RARRAY_LEN(argv[0]); ++i) devices.push_back(In<at::Device>(rb_ary_entry(argv[0], i)).get());
        std::optional<std::vector<int64_t>> chunks;
        if (argc > 1 && !NIL_P(argv[1])) chunks = List<int64_t>(argv[1]).value;
        int64_t dim = argc > 2 ? In<int64_t>(argv[2]).get() : 0;
        std::optional<std::vector<std::optional<at::cuda::CUDAStream>>> streams;
        if (argc > 3 && !NIL_P(argv[3])) {
            if (!RB_TYPE_P(argv[3], T_ARRAY)) throw Mismatch{};
            streams.emplace();
            for (long i = 0; i < RARRAY_LEN(argv[3]); ++i) {
                VALUE item = rb_ary_entry(argv[3], i);
                if (NIL_P(item)) streams->emplace_back();
                else streams->emplace_back(at::cuda::CUDAStream(at::cuda::CUDAStream::UNCHECKED, In<c10::Stream>(item).get()));
            }
        }
        auto node = NodePtr(new ag::Scatter(devices, chunks, dim, streams, arg_bool(argc, argv, 4, false)),
                                              ag::deleteNode);
        return wrap_node(node);
    });
}
VALUE gather_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 1, 2);
    return run([&] {
        auto node = NodePtr(new ag::Gather(In<at::Device>(argv[0]).get(), argc > 1 ? In<int64_t>(argv[1]).get() : 0),
                                              ag::deleteNode);
        return wrap_node(node);
    });
}
#else
VALUE scatter_new(int, VALUE*, VALUE) {
    return run([&]() -> VALUE { TORCH_CHECK(false, "Scatter and Gather require the CUDA build (--enable-cuda)"); });
}
VALUE gather_new(int argc, VALUE* argv, VALUE klass) { return scatter_new(argc, argv, klass); }
#endif

void register_autograd_meta(VALUE) {
    saved_variable_class = define_class<ag::SavedVariable>(ag_module, "SavedVariable");
    AG_SDEF(saved_variable_class, "new", saved_variable_new, -1);
    for (auto name : {"unpack", "assign", "register_hooks", "reset_data", "has_hooks", "retrieve_unpack_hook_data",
                      "retrieve_unpack_hook", "get_raw_data"})
        rb_define_method(saved_variable_class, name, RUBY_METHOD_FUNC(saved_variable_call), -1);

    forward_level_class = define_class<ag::ForwardADLevel>(ag_module, "ForwardADLevel");
    AG_SDEF(forward_level_class, "new", forward_level_new, 1);
    for (auto name : {"get_next_idx", "release_idx", "get_by_idx", "try_get_by_idx", "has_any_level"})
        rb_define_singleton_method(forward_level_class, name, RUBY_METHOD_FUNC(forward_level_static), -1);
    AG_DEF(forward_level_class, "erase", forward_level_update, 1);
    AG_DEF(forward_level_class, "insert", forward_level_update, 1);
    forward_grad_class = define_class<ag::ForwardGrad>(ag_module, "ForwardGrad");
    AG_SDEF(forward_grad_class, "new", forward_grad_new, 0);
    AG_SDEF(forward_grad_class, "undef_grad", forward_grad_undef, 0);
    for (auto name : {"set_value", "reset", "value", "contains", "clear", "empty"})
        rb_define_method(forward_grad_class, name, RUBY_METHOD_FUNC(forward_grad_call), -1);

    autograd_meta_class = define_class<ag::AutogradMeta>(ag_module, "AutogradMeta");
    AG_SDEF(autograd_meta_class, "new", autograd_meta_new, -1);
    for (auto name : {"set_requires_grad", "fw_grad", "set_fw_grad", "requires_grad", "mutable_grad", "grad",
                      "grad_fn", "output_nr", "retains_grad", "is_view", "grad_dtype", "set_grad_dtype"})
        rb_define_method(autograd_meta_class, name, RUBY_METHOD_FUNC(autograd_meta_call), -1);
    view_meta_class = subclass(ag_module, "DifferentiableViewMeta", autograd_meta_class);
    rb_global_variable(&view_meta_class);
    AG_SDEF(view_meta_class, "new", view_meta_new, -1);
    for (auto name : {"set_attr_version", "set_creation_meta", "shared_view_info", "has_bw_view", "has_fw_view",
                      "get_attr_version", "get_creation_meta", "get_backward_view", "get_forward_view"})
        rb_define_method(view_meta_class, name, RUBY_METHOD_FUNC(view_meta_call), -1);
    VALUE impl = rb_define_module_under(ag_module, "Impl");
    AG_SDEF(impl, "get_autograd_meta", get_autograd_meta_fn, 1);

    view_func_class = define_class<ag::ViewFunc>(ag_module, "ViewFunc");
    for (auto name : {"call", "clone_and_set", "get_symints", "num_symints", "get_tensors", "num_tensors"})
        rb_define_method(view_func_class, name, RUBY_METHOD_FUNC(view_func_call), -1);
    chained_view_class = subclass(ag_module, "ChainedViewFunc", view_func_class);
    erroring_view_class = subclass(ag_module, "ErroringViewFunc", view_func_class);
    rb_global_variable(&chained_view_class);
    rb_global_variable(&erroring_view_class);
    AG_SDEF(chained_view_class, "new", chained_new, 2);
    AG_SDEF(erroring_view_class, "new", erroring_new, 1);
    view_info_class = define_class<ag::ViewInfo>(ag_module, "ViewInfo");
    AG_SDEF(view_info_class, "new", view_info_new, -1);
    for (auto name : {"chain", "has_view_fn", "view_fn", "rev_view_fn", "base"})
        rb_define_method(view_info_class, name, RUBY_METHOD_FUNC(view_info_call), -1);
    variable_function_class = subclass(ag_module, "VariableFunction", rb_cObject);
    rb_global_variable(&variable_function_class);
    AG_DEF(variable_function_class, "call", variable_fn_call, 1);
    AG_SDEF(ag_module, "make_variable_differentiable_view", make_variable_differentiable_view_fn, -1);
    AG_SDEF(ag_module, "make_variable_non_differentiable_view", make_variable_non_differentiable_view_fn, -1);
    AG_SDEF(ag_module, "make_variable", make_variable_fn, -1);
    AG_SDEF(ag_module, "propagate_creation_meta", propagate_creation_meta_fn, 2);
    AG_SDEF(ag_module, "handle_view_on_rebase", handle_view_on_rebase_fn, -1);

    variable_hooks_class = subclass(ag_module, "VariableHooks", rb_cObject);
    rb_global_variable(&variable_hooks_class);
    AG_SDEF(variable_hooks_class, "new", variable_hooks_new, 0);
    for (auto name : {"_register_hook", "basic_autograd_not_implemented_fallback", "_backward", "remove_hook",
                      "set_data", "requires_grad_", "tensor_data", "variable_data", "grad_fn", "is_view", "base", "name",
                      "is_leaf", "output_nr", "data", "_version", "retains_grad", "retain_grad", "grad_dtype",
                      "set_grad_dtype"})
        rb_define_method(variable_hooks_class, name, RUBY_METHOD_FUNC(variable_hooks_call), -1);

    variable_info_class = define_class<ag::VariableInfo>(ag_module, "VariableInfo");
    AG_SDEF(variable_info_class, "new", variable_info_new, -1);
    for (auto name : {"zeros", "layout", "device", "scalar_type", "size", "requires_grad", "is_empty", "the_var"})
        rb_define_method(variable_info_class, name, RUBY_METHOD_FUNC(variable_info_read), 0);

    VALUE utils = rb_define_module_under(ag_module, "Utils");
    AG_SDEF(utils, "has_same_meta", has_same_meta_fn, 2);
    delay_handler_class = define_class<DelayHandler>(utils, "DelayWarningHandler");
    AG_SDEF(delay_handler_class, "new", delay_new, 0);
    AG_DEF(delay_handler_class, "replay_warnings", delay_replay, 0);
    AG_DEF(delay_handler_class, "capture", delay_capture, 0);

    scatter_class = subclass(ag_module, "Scatter", node_class);
    gather_class = subclass(ag_module, "Gather", node_class);
    rb_global_variable(&scatter_class);
    rb_global_variable(&gather_class);
    AG_SDEF(scatter_class, "new", scatter_new, -1);
    AG_SDEF(gather_class, "new", gather_new, -1);
}

}  // namespace simple
}  // namespace rbtorch
