namespace functional {
namespace F = torch::nn::functional;
Variables pack(at::Tensor value) { return {std::move(value)}; }
Variables pack(std::tuple<at::Tensor, at::Tensor> pair) {
    return {std::get<0>(pair), std::get<1>(pair)};
}

// Runs a function, without the GVL when the inputs are large.
template<class F, class... Inputs>
auto run(F body, const Inputs&... inputs) {
    int64_t total = 0;
    ((total = gvl::add_elements(total, gvl::elements(inputs))), ...);
    return gvl::compute(total, std::move(body));
}

#define SET(key) if (VALUE v = args.option(#key); v != Qundef) \
    opts.key(Read<Field<decltype(opts.key())>>::get(v))
#define NN(name, limit, ...) static Variables run_##name(Args& args) { __VA_ARGS__ }
#include "functional.inc"
#undef NN
#undef SET

template<Variables (*run)(Args&), int limit>
VALUE invoke(int argc, VALUE* argv, VALUE) {
    VALUE kwargs = rb_keyword_given_p() ? argv[--argc] : Qnil;
    rb_check_arity(argc, 0, limit);
    return checked([&] {
        Args args{argc, argv, kwargs, NIL_P(kwargs) ? 0 : RHASH_SIZE(kwargs)};
        auto outputs = run(args);
        auto convert = [&] {
            if (outputs.size() == 1) return args.result(outputs.front());
            VALUE result = rb_ary_new();
            for (const auto& output : outputs) rb_ary_push(result, args.result(output));
            return result;
        };
        return protect(convert);
    });
}

void register_functions(VALUE mod) {
    VALUE nn = rb_define_module_under(mod, "Nn");
    VALUE target = rb_define_module_under(nn, "Functional");
#define NN(name, limit, ...) rb_define_singleton_method(target, #name, RUBY_METHOD_FUNC((invoke<run_##name, limit>)), -1);
#include "functional.inc"
#undef NN
}
} // namespace functional
