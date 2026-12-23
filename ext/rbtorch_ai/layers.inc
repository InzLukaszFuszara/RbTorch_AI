{
    using Layer = nn::AdaptiveAvgPool1dImpl;
    Binding spec{"AdaptiveAvgPool1dImpl", [](Call& args) -> Ptr {
        using Options = nn::AdaptiveAvgPool1dOptions;
        Options options(ARG(0, output_size));
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::AdaptiveAvgPool1dOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::AdaptiveAvgPool2dImpl;
    Binding spec{"AdaptiveAvgPool2dImpl", [](Call& args) -> Ptr {
        using Options = nn::AdaptiveAvgPool2dOptions;
        Options options(ARG(0, output_size));
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::AdaptiveAvgPool2dOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::AdaptiveAvgPool3dImpl;
    Binding spec{"AdaptiveAvgPool3dImpl", [](Call& args) -> Ptr {
        using Options = nn::AdaptiveAvgPool3dOptions;
        Options options(ARG(0, output_size));
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::AdaptiveAvgPool3dOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::AdaptiveMaxPool1dImpl;
    Binding spec{"AdaptiveMaxPool1dImpl", [](Call& args) -> Ptr {
        using Options = nn::AdaptiveMaxPool1dOptions;
        Options options(ARG(0, output_size));
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        if (id == rb_intern("forward_with_indices")) return output(run(layer, [&] { return layer.forward_with_indices(x0); }, x0));
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::AdaptiveMaxPool1dOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::AdaptiveMaxPool2dImpl;
    Binding spec{"AdaptiveMaxPool2dImpl", [](Call& args) -> Ptr {
        using Options = nn::AdaptiveMaxPool2dOptions;
        Options options(ARG(0, output_size));
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        if (id == rb_intern("forward_with_indices")) return output(run(layer, [&] { return layer.forward_with_indices(x0); }, x0));
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::AdaptiveMaxPool2dOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::AdaptiveMaxPool3dImpl;
    Binding spec{"AdaptiveMaxPool3dImpl", [](Call& args) -> Ptr {
        using Options = nn::AdaptiveMaxPool3dOptions;
        Options options(ARG(0, output_size));
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        if (id == rb_intern("forward_with_indices")) return output(run(layer, [&] { return layer.forward_with_indices(x0); }, x0));
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::AdaptiveMaxPool3dOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::AvgPool1dImpl;
    Binding spec{"AvgPool1dImpl", [](Call& args) -> Ptr {
        using Options = nn::AvgPool1dOptions;
        Options options(ARG(0, kernel_size));
        SET(stride);
        SET(padding);
        SET(ceil_mode);
        SET(count_include_pad);
        SET(divisor_override);
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::AvgPool1dOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::AvgPool2dImpl;
    Binding spec{"AvgPool2dImpl", [](Call& args) -> Ptr {
        using Options = nn::AvgPool2dOptions;
        Options options(ARG(0, kernel_size));
        SET(stride);
        SET(padding);
        SET(ceil_mode);
        SET(count_include_pad);
        SET(divisor_override);
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::AvgPool2dOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::AvgPool3dImpl;
    Binding spec{"AvgPool3dImpl", [](Call& args) -> Ptr {
        using Options = nn::AvgPool3dOptions;
        Options options(ARG(0, kernel_size));
        SET(stride);
        SET(padding);
        SET(ceil_mode);
        SET(count_include_pad);
        SET(divisor_override);
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::AvgPool3dOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::MaxPool1dImpl;
    Binding spec{"MaxPool1dImpl", [](Call& args) -> Ptr {
        using Options = nn::MaxPool1dOptions;
        Options options(ARG(0, kernel_size));
        SET(stride);
        SET(padding);
        SET(dilation);
        SET(ceil_mode);
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        if (id == rb_intern("forward_with_indices")) return output(run(layer, [&] { return layer.forward_with_indices(x0); }, x0));
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::MaxPool1dOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::MaxPool2dImpl;
    Binding spec{"MaxPool2dImpl", [](Call& args) -> Ptr {
        using Options = nn::MaxPool2dOptions;
        Options options(ARG(0, kernel_size));
        SET(stride);
        SET(padding);
        SET(dilation);
        SET(ceil_mode);
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        if (id == rb_intern("forward_with_indices")) return output(run(layer, [&] { return layer.forward_with_indices(x0); }, x0));
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::MaxPool2dOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::MaxPool3dImpl;
    Binding spec{"MaxPool3dImpl", [](Call& args) -> Ptr {
        using Options = nn::MaxPool3dOptions;
        Options options(ARG(0, kernel_size));
        SET(stride);
        SET(padding);
        SET(dilation);
        SET(ceil_mode);
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        if (id == rb_intern("forward_with_indices")) return output(run(layer, [&] { return layer.forward_with_indices(x0); }, x0));
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::MaxPool3dOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::MaxUnpool1dImpl;
    Binding spec{"MaxUnpool1dImpl", [](Call& args) -> Ptr {
        using Options = nn::MaxUnpool1dOptions;
        Options options(ARG(0, kernel_size));
        SET(stride);
        SET(padding);
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        auto x1 = args.read<Tensor>(1, "indices");
        auto x2 = args.read<std::optional<std::vector<int64_t>>>(2, "output_size", std::optional<std::vector<int64_t>>{});
        args.check(3);
        return output(run(layer, [&] { return layer.forward(x0, x1, x2); }, x0, x1, x2));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::MaxUnpool1dOptions>(spec);
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::MaxUnpool2dImpl;
    Binding spec{"MaxUnpool2dImpl", [](Call& args) -> Ptr {
        using Options = nn::MaxUnpool2dOptions;
        Options options(ARG(0, kernel_size));
        SET(stride);
        SET(padding);
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        auto x1 = args.read<Tensor>(1, "indices");
        auto x2 = args.read<std::optional<std::vector<int64_t>>>(2, "output_size", std::optional<std::vector<int64_t>>{});
        args.check(3);
        return output(run(layer, [&] { return layer.forward(x0, x1, x2); }, x0, x1, x2));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::MaxUnpool2dOptions>(spec);
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::MaxUnpool3dImpl;
    Binding spec{"MaxUnpool3dImpl", [](Call& args) -> Ptr {
        using Options = nn::MaxUnpool3dOptions;
        Options options(ARG(0, kernel_size));
        SET(stride);
        SET(padding);
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        auto x1 = args.read<Tensor>(1, "indices");
        auto x2 = args.read<std::optional<std::vector<int64_t>>>(2, "output_size", std::optional<std::vector<int64_t>>{});
        args.check(3);
        return output(run(layer, [&] { return layer.forward(x0, x1, x2); }, x0, x1, x2));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::MaxUnpool3dOptions>(spec);
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::LPPool1dImpl;
    Binding spec{"LPPool1dImpl", [](Call& args) -> Ptr {
        using Options = nn::LPPool1dOptions;
        Options options(ARG(0, norm_type), ARG(1, kernel_size));
        SET(stride);
        SET(ceil_mode);
        args.check(2);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::LPPool1dOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::LPPool2dImpl;
    Binding spec{"LPPool2dImpl", [](Call& args) -> Ptr {
        using Options = nn::LPPool2dOptions;
        Options options(ARG(0, norm_type), ARG(1, kernel_size));
        SET(stride);
        SET(ceil_mode);
        args.check(2);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::LPPool2dOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::LPPool3dImpl;
    Binding spec{"LPPool3dImpl", [](Call& args) -> Ptr {
        using Options = nn::LPPool3dOptions;
        Options options(ARG(0, norm_type), ARG(1, kernel_size));
        SET(stride);
        SET(ceil_mode);
        args.check(2);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::LPPool3dOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::FractionalMaxPool2dImpl;
    Binding spec{"FractionalMaxPool2dImpl", [](Call& args) -> Ptr {
        using Options = nn::FractionalMaxPool2dOptions;
        Options options(ARG(0, kernel_size));
        SET(output_size);
        SET(output_ratio);
        SET(_random_samples);
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        if (id == rb_intern("forward_with_indices")) return output(run(layer, [&] { return layer.forward_with_indices(x0); }, x0));
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::FractionalMaxPool2dOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::FractionalMaxPool3dImpl;
    Binding spec{"FractionalMaxPool3dImpl", [](Call& args) -> Ptr {
        using Options = nn::FractionalMaxPool3dOptions;
        Options options(ARG(0, kernel_size));
        SET(output_size);
        SET(output_ratio);
        SET(_random_samples);
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        if (id == rb_intern("forward_with_indices")) return output(run(layer, [&] { return layer.forward_with_indices(x0); }, x0));
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::FractionalMaxPool3dOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::Conv1dImpl;
    Binding spec{"Conv1dImpl", [](Call& args) -> Ptr {
        using Options = nn::Conv1dOptions;
        Options options(ARG(0, in_channels), ARG(1, out_channels), ARG(2, kernel_size));
        SET(stride);
        SET(padding);
        SET(dilation);
        SET(groups);
        SET(bias);
        SET(padding_mode);
        args.check(3);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::Conv1dOptions>(spec);
    spec.parameters = [](nn::Module& m) { static_cast<Layer&>(m).reset_parameters(); };
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::Conv2dImpl;
    Binding spec{"Conv2dImpl", [](Call& args) -> Ptr {
        using Options = nn::Conv2dOptions;
        Options options(ARG(0, in_channels), ARG(1, out_channels), ARG(2, kernel_size));
        SET(stride);
        SET(padding);
        SET(dilation);
        SET(groups);
        SET(bias);
        SET(padding_mode);
        args.check(3);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::Conv2dOptions>(spec);
    spec.parameters = [](nn::Module& m) { static_cast<Layer&>(m).reset_parameters(); };
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::Conv3dImpl;
    Binding spec{"Conv3dImpl", [](Call& args) -> Ptr {
        using Options = nn::Conv3dOptions;
        Options options(ARG(0, in_channels), ARG(1, out_channels), ARG(2, kernel_size));
        SET(stride);
        SET(padding);
        SET(dilation);
        SET(groups);
        SET(bias);
        SET(padding_mode);
        args.check(3);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::Conv3dOptions>(spec);
    spec.parameters = [](nn::Module& m) { static_cast<Layer&>(m).reset_parameters(); };
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::ConvTranspose1dImpl;
    Binding spec{"ConvTranspose1dImpl", [](Call& args) -> Ptr {
        using Options = nn::ConvTranspose1dOptions;
        Options options(ARG(0, in_channels), ARG(1, out_channels), ARG(2, kernel_size));
        SET(stride);
        SET(padding);
        SET(output_padding);
        SET(groups);
        SET(bias);
        SET(dilation);
        SET(padding_mode);
        args.check(3);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::ConvTranspose1dOptions>(spec);
    spec.parameters = [](nn::Module& m) { static_cast<Layer&>(m).reset_parameters(); };
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::ConvTranspose2dImpl;
    Binding spec{"ConvTranspose2dImpl", [](Call& args) -> Ptr {
        using Options = nn::ConvTranspose2dOptions;
        Options options(ARG(0, in_channels), ARG(1, out_channels), ARG(2, kernel_size));
        SET(stride);
        SET(padding);
        SET(output_padding);
        SET(groups);
        SET(bias);
        SET(dilation);
        SET(padding_mode);
        args.check(3);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::ConvTranspose2dOptions>(spec);
    spec.parameters = [](nn::Module& m) { static_cast<Layer&>(m).reset_parameters(); };
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::ConvTranspose3dImpl;
    Binding spec{"ConvTranspose3dImpl", [](Call& args) -> Ptr {
        using Options = nn::ConvTranspose3dOptions;
        Options options(ARG(0, in_channels), ARG(1, out_channels), ARG(2, kernel_size));
        SET(stride);
        SET(padding);
        SET(output_padding);
        SET(groups);
        SET(bias);
        SET(dilation);
        SET(padding_mode);
        args.check(3);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::ConvTranspose3dOptions>(spec);
    spec.parameters = [](nn::Module& m) { static_cast<Layer&>(m).reset_parameters(); };
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::LinearImpl;
    Binding spec{"LinearImpl", [](Call& args) -> Ptr {
        using Options = nn::LinearOptions;
        Options options(ARG(0, in_features), ARG(1, out_features));
        SET(bias);
        args.check(2);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::LinearOptions>(spec);
    spec.parameters = [](nn::Module& m) { static_cast<Layer&>(m).reset_parameters(); };
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::BilinearImpl;
    Binding spec{"BilinearImpl", [](Call& args) -> Ptr {
        using Options = nn::BilinearOptions;
        Options options(ARG(0, in1_features), ARG(1, in2_features), ARG(2, out_features));
        SET(bias);
        args.check(3);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input1");
        auto x1 = args.read<Tensor>(1, "input2");
        args.check(2);
        return output(run(layer, [&] { return layer.forward(x0, x1); }, x0, x1));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::BilinearOptions>(spec);
    spec.parameters = [](nn::Module& m) { static_cast<Layer&>(m).reset_parameters(); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::FlattenImpl;
    Binding spec{"FlattenImpl", [](Call& args) -> Ptr {
        using Options = nn::FlattenOptions;
        Options options;
        SET(start_dim);
        SET(end_dim);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::FlattenOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::UnflattenImpl;
    Binding spec{"UnflattenImpl", [](Call& args) -> Ptr {
        using Options = nn::UnflattenOptions;
        Options options(ARG(0, dim), ARG(1, sizes));
        args.check(2);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::UnflattenOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::IdentityImpl;
    Binding spec{"IdentityImpl", [](Call& args) -> Ptr {
        args.check(0); return std::make_shared<Layer>();
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::DropoutImpl;
    Binding spec{"DropoutImpl", [](Call& args) -> Ptr {
        using Options = nn::DropoutOptions;
        Options options;
        SET(p);
        SET(inplace);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::DropoutOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::Dropout2dImpl;
    Binding spec{"Dropout2dImpl", [](Call& args) -> Ptr {
        using Options = nn::Dropout2dOptions;
        Options options;
        SET(p);
        SET(inplace);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::Dropout2dOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::Dropout3dImpl;
    Binding spec{"Dropout3dImpl", [](Call& args) -> Ptr {
        using Options = nn::Dropout3dOptions;
        Options options;
        SET(p);
        SET(inplace);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::Dropout3dOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::AlphaDropoutImpl;
    Binding spec{"AlphaDropoutImpl", [](Call& args) -> Ptr {
        using Options = nn::AlphaDropoutOptions;
        Options options;
        SET(p);
        SET(inplace);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::AlphaDropoutOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::FeatureAlphaDropoutImpl;
    Binding spec{"FeatureAlphaDropoutImpl", [](Call& args) -> Ptr {
        using Options = nn::FeatureAlphaDropoutOptions;
        Options options;
        SET(p);
        SET(inplace);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::FeatureAlphaDropoutOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::EmbeddingImpl;
    Binding spec{"EmbeddingImpl", [](Call& args) -> Ptr {
        using Options = nn::EmbeddingOptions;
        Options options(ARG(0, num_embeddings), ARG(1, embedding_dim));
        SET(padding_idx);
        SET(max_norm);
        SET(norm_type);
        SET(scale_grad_by_freq);
        SET(sparse);
        SET(_weight);
        args.check(2);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::EmbeddingOptions>(spec);
    spec.parameters = [](nn::Module& m) { static_cast<Layer&>(m).reset_parameters(); };
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::EmbeddingBagImpl;
    Binding spec{"EmbeddingBagImpl", [](Call& args) -> Ptr {
        using Options = nn::EmbeddingBagOptions;
        Options options(ARG(0, num_embeddings), ARG(1, embedding_dim));
        SET(padding_idx);
        SET(max_norm);
        SET(norm_type);
        SET(scale_grad_by_freq);
        SET(mode);
        SET(sparse);
        SET(_weight);
        SET(include_last_offset);
        args.check(2);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        auto x1 = args.read<Tensor>(1, "offsets", Tensor{});
        auto x2 = args.read<Tensor>(2, "per_sample_weights", Tensor{});
        args.check(3);
        return output(run(layer, [&] { return layer.forward(x0, x1, x2); }, x0, x1, x2));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::EmbeddingBagOptions>(spec);
    spec.parameters = [](nn::Module& m) { static_cast<Layer&>(m).reset_parameters(); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::LayerNormImpl;
    Binding spec{"LayerNormImpl", [](Call& args) -> Ptr {
        using Options = nn::LayerNormOptions;
        Options options(ARG(0, normalized_shape));
        SET(eps);
        SET(elementwise_affine);
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::LayerNormOptions>(spec);
    spec.parameters = [](nn::Module& m) { static_cast<Layer&>(m).reset_parameters(); };
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::GroupNormImpl;
    Binding spec{"GroupNormImpl", [](Call& args) -> Ptr {
        using Options = nn::GroupNormOptions;
        Options options(ARG(0, num_groups), ARG(1, num_channels));
        SET(eps);
        SET(affine);
        args.check(2);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::GroupNormOptions>(spec);
    spec.parameters = [](nn::Module& m) { static_cast<Layer&>(m).reset_parameters(); };
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::LocalResponseNormImpl;
    Binding spec{"LocalResponseNormImpl", [](Call& args) -> Ptr {
        using Options = nn::LocalResponseNormOptions;
        Options options(ARG(0, size));
        SET(alpha);
        SET(beta);
        SET(k);
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::LocalResponseNormOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::CELUImpl;
    Binding spec{"CELUImpl", [](Call& args) -> Ptr {
        using Options = nn::CELUOptions;
        Options options;
        SET(alpha);
        SET(inplace);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::CELUOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::ELUImpl;
    Binding spec{"ELUImpl", [](Call& args) -> Ptr {
        using Options = nn::ELUOptions;
        Options options;
        SET(alpha);
        SET(inplace);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::ELUOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::GELUImpl;
    Binding spec{"GELUImpl", [](Call& args) -> Ptr {
        using Options = nn::GELUOptions;
        Options options;
        SET(approximate);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::GELUOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::GLUImpl;
    Binding spec{"GLUImpl", [](Call& args) -> Ptr {
        using Options = nn::GLUOptions;
        Options options;
        SET(dim);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::GLUOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::HardshrinkImpl;
    Binding spec{"HardshrinkImpl", [](Call& args) -> Ptr {
        using Options = nn::HardshrinkOptions;
        Options options;
        SET(lambda);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::HardshrinkOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::HardtanhImpl;
    Binding spec{"HardtanhImpl", [](Call& args) -> Ptr {
        using Options = nn::HardtanhOptions;
        Options options;
        SET(min_val);
        SET(max_val);
        SET(inplace);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::HardtanhOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::LeakyReLUImpl;
    Binding spec{"LeakyReLUImpl", [](Call& args) -> Ptr {
        using Options = nn::LeakyReLUOptions;
        Options options;
        SET(negative_slope);
        SET(inplace);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::LeakyReLUOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::LogSigmoidImpl;
    Binding spec{"LogSigmoidImpl", [](Call& args) -> Ptr {
        args.check(0); return std::make_shared<Layer>();
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::LogSoftmaxImpl;
    Binding spec{"LogSoftmaxImpl", [](Call& args) -> Ptr {
        using Options = nn::LogSoftmaxOptions;
        Options options(ARG(0, dim));
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::LogSoftmaxOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::MishImpl;
    Binding spec{"MishImpl", [](Call& args) -> Ptr {
        args.check(0); return std::make_shared<Layer>();
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::PReLUImpl;
    Binding spec{"PReLUImpl", [](Call& args) -> Ptr {
        using Options = nn::PReLUOptions;
        Options options;
        SET(num_parameters);
        SET(init);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::PReLUOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::RReLUImpl;
    Binding spec{"RReLUImpl", [](Call& args) -> Ptr {
        using Options = nn::RReLUOptions;
        Options options;
        SET(lower);
        SET(upper);
        SET(inplace);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::RReLUOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::ReLUImpl;
    Binding spec{"ReLUImpl", [](Call& args) -> Ptr {
        using Options = nn::ReLUOptions;
        Options options;
        SET(inplace);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::ReLUOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::ReLU6Impl;
    Binding spec{"ReLU6Impl", [](Call& args) -> Ptr {
        using Options = nn::ReLU6Options;
        Options options;
        SET(inplace);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::ReLU6Options>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::SELUImpl;
    Binding spec{"SELUImpl", [](Call& args) -> Ptr {
        using Options = nn::SELUOptions;
        Options options;
        SET(inplace);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::SELUOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::SiLUImpl;
    Binding spec{"SiLUImpl", [](Call& args) -> Ptr {
        args.check(0); return std::make_shared<Layer>();
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::SigmoidImpl;
    Binding spec{"SigmoidImpl", [](Call& args) -> Ptr {
        args.check(0); return std::make_shared<Layer>();
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::SoftmaxImpl;
    Binding spec{"SoftmaxImpl", [](Call& args) -> Ptr {
        using Options = nn::SoftmaxOptions;
        Options options(ARG(0, dim));
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::SoftmaxOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::Softmax2dImpl;
    Binding spec{"Softmax2dImpl", [](Call& args) -> Ptr {
        args.check(0); return std::make_shared<Layer>();
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::SoftminImpl;
    Binding spec{"SoftminImpl", [](Call& args) -> Ptr {
        using Options = nn::SoftminOptions;
        Options options(ARG(0, dim));
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::SoftminOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::SoftplusImpl;
    Binding spec{"SoftplusImpl", [](Call& args) -> Ptr {
        using Options = nn::SoftplusOptions;
        Options options;
        SET(beta);
        SET(threshold);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::SoftplusOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::SoftshrinkImpl;
    Binding spec{"SoftshrinkImpl", [](Call& args) -> Ptr {
        using Options = nn::SoftshrinkOptions;
        Options options;
        SET(lambda);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::SoftshrinkOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::SoftsignImpl;
    Binding spec{"SoftsignImpl", [](Call& args) -> Ptr {
        args.check(0); return std::make_shared<Layer>();
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::TanhImpl;
    Binding spec{"TanhImpl", [](Call& args) -> Ptr {
        args.check(0); return std::make_shared<Layer>();
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::TanhshrinkImpl;
    Binding spec{"TanhshrinkImpl", [](Call& args) -> Ptr {
        args.check(0); return std::make_shared<Layer>();
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::ThresholdImpl;
    Binding spec{"ThresholdImpl", [](Call& args) -> Ptr {
        using Options = nn::ThresholdOptions;
        Options options(ARG(0, threshold), ARG(1, value));
        SET(inplace);
        args.check(2);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::ThresholdOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::BCELossImpl;
    Binding spec{"BCELossImpl", [](Call& args) -> Ptr {
        using Options = nn::BCELossOptions;
        Options options;
        SET(weight);
        SET(reduction);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        auto x1 = args.read<Tensor>(1, "target");
        args.check(2);
        return output(run(layer, [&] { return layer.forward(x0, x1); }, x0, x1));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::BCELossOptions>(spec);
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::BCEWithLogitsLossImpl;
    Binding spec{"BCEWithLogitsLossImpl", [](Call& args) -> Ptr {
        using Options = nn::BCEWithLogitsLossOptions;
        Options options;
        SET(weight);
        SET(reduction);
        SET(pos_weight);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        auto x1 = args.read<Tensor>(1, "target");
        args.check(2);
        return output(run(layer, [&] { return layer.forward(x0, x1); }, x0, x1));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::BCEWithLogitsLossOptions>(spec);
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::CTCLossImpl;
    Binding spec{"CTCLossImpl", [](Call& args) -> Ptr {
        using Options = nn::CTCLossOptions;
        Options options;
        SET(blank);
        SET(reduction);
        SET(zero_infinity);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "log_probs");
        auto x1 = args.read<Tensor>(1, "targets");
        auto x2 = args.read<Tensor>(2, "input_lengths");
        auto x3 = args.read<Tensor>(3, "target_lengths");
        args.check(4);
        return output(run(layer, [&] { return layer.forward(x0, x1, x2, x3); }, x0, x1, x2, x3));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::CTCLossOptions>(spec);
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::CosineEmbeddingLossImpl;
    Binding spec{"CosineEmbeddingLossImpl", [](Call& args) -> Ptr {
        using Options = nn::CosineEmbeddingLossOptions;
        Options options;
        SET(margin);
        SET(reduction);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input1");
        auto x1 = args.read<Tensor>(1, "input2");
        auto x2 = args.read<Tensor>(2, "target");
        args.check(3);
        return output(run(layer, [&] { return layer.forward(x0, x1, x2); }, x0, x1, x2));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::CosineEmbeddingLossOptions>(spec);
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::CrossEntropyLossImpl;
    Binding spec{"CrossEntropyLossImpl", [](Call& args) -> Ptr {
        using Options = nn::CrossEntropyLossOptions;
        Options options;
        SET(weight);
        SET(ignore_index);
        SET(reduction);
        SET(label_smoothing);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        auto x1 = args.read<Tensor>(1, "target");
        args.check(2);
        return output(run(layer, [&] { return layer.forward(x0, x1); }, x0, x1));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::CrossEntropyLossOptions>(spec);
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::HingeEmbeddingLossImpl;
    Binding spec{"HingeEmbeddingLossImpl", [](Call& args) -> Ptr {
        using Options = nn::HingeEmbeddingLossOptions;
        Options options;
        SET(margin);
        SET(reduction);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        auto x1 = args.read<Tensor>(1, "target");
        args.check(2);
        return output(run(layer, [&] { return layer.forward(x0, x1); }, x0, x1));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::HingeEmbeddingLossOptions>(spec);
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::HuberLossImpl;
    Binding spec{"HuberLossImpl", [](Call& args) -> Ptr {
        using Options = nn::HuberLossOptions;
        Options options;
        SET(reduction);
        SET(delta);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        auto x1 = args.read<Tensor>(1, "target");
        args.check(2);
        return output(run(layer, [&] { return layer.forward(x0, x1); }, x0, x1));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::HuberLossOptions>(spec);
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::KLDivLossImpl;
    Binding spec{"KLDivLossImpl", [](Call& args) -> Ptr {
        using Options = nn::KLDivLossOptions;
        Options options;
        SET(reduction);
        SET(log_target);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        auto x1 = args.read<Tensor>(1, "target");
        args.check(2);
        return output(run(layer, [&] { return layer.forward(x0, x1); }, x0, x1));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::KLDivLossOptions>(spec);
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::L1LossImpl;
    Binding spec{"L1LossImpl", [](Call& args) -> Ptr {
        using Options = nn::L1LossOptions;
        Options options;
        SET(reduction);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        auto x1 = args.read<Tensor>(1, "target");
        args.check(2);
        return output(run(layer, [&] { return layer.forward(x0, x1); }, x0, x1));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::L1LossOptions>(spec);
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::MSELossImpl;
    Binding spec{"MSELossImpl", [](Call& args) -> Ptr {
        using Options = nn::MSELossOptions;
        Options options;
        SET(reduction);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        auto x1 = args.read<Tensor>(1, "target");
        args.check(2);
        return output(run(layer, [&] { return layer.forward(x0, x1); }, x0, x1));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::MSELossOptions>(spec);
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::MarginRankingLossImpl;
    Binding spec{"MarginRankingLossImpl", [](Call& args) -> Ptr {
        using Options = nn::MarginRankingLossOptions;
        Options options;
        SET(margin);
        SET(reduction);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input1");
        auto x1 = args.read<Tensor>(1, "input2");
        auto x2 = args.read<Tensor>(2, "target");
        args.check(3);
        return output(run(layer, [&] { return layer.forward(x0, x1, x2); }, x0, x1, x2));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::MarginRankingLossOptions>(spec);
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::MultiLabelMarginLossImpl;
    Binding spec{"MultiLabelMarginLossImpl", [](Call& args) -> Ptr {
        using Options = nn::MultiLabelMarginLossOptions;
        Options options;
        SET(reduction);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        auto x1 = args.read<Tensor>(1, "target");
        args.check(2);
        return output(run(layer, [&] { return layer.forward(x0, x1); }, x0, x1));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::MultiLabelMarginLossOptions>(spec);
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::MultiLabelSoftMarginLossImpl;
    Binding spec{"MultiLabelSoftMarginLossImpl", [](Call& args) -> Ptr {
        using Options = nn::MultiLabelSoftMarginLossOptions;
        Options options;
        SET(weight);
        SET(reduction);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        auto x1 = args.read<Tensor>(1, "target");
        args.check(2);
        return output(run(layer, [&] { return layer.forward(x0, x1); }, x0, x1));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::MultiLabelSoftMarginLossOptions>(spec);
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::MultiMarginLossImpl;
    Binding spec{"MultiMarginLossImpl", [](Call& args) -> Ptr {
        using Options = nn::MultiMarginLossOptions;
        Options options;
        SET(p);
        SET(margin);
        SET(weight);
        SET(reduction);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        auto x1 = args.read<Tensor>(1, "target");
        args.check(2);
        return output(run(layer, [&] { return layer.forward(x0, x1); }, x0, x1));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::MultiMarginLossOptions>(spec);
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::NLLLossImpl;
    Binding spec{"NLLLossImpl", [](Call& args) -> Ptr {
        using Options = nn::NLLLossOptions;
        Options options;
        SET(weight);
        SET(ignore_index);
        SET(reduction);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        auto x1 = args.read<Tensor>(1, "target");
        args.check(2);
        return output(run(layer, [&] { return layer.forward(x0, x1); }, x0, x1));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::NLLLossOptions>(spec);
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::PoissonNLLLossImpl;
    Binding spec{"PoissonNLLLossImpl", [](Call& args) -> Ptr {
        using Options = nn::PoissonNLLLossOptions;
        Options options;
        SET(log_input);
        SET(full);
        SET(eps);
        SET(reduction);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        auto x1 = args.read<Tensor>(1, "target");
        args.check(2);
        return output(run(layer, [&] { return layer.forward(x0, x1); }, x0, x1));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::PoissonNLLLossOptions>(spec);
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::SmoothL1LossImpl;
    Binding spec{"SmoothL1LossImpl", [](Call& args) -> Ptr {
        using Options = nn::SmoothL1LossOptions;
        Options options;
        SET(reduction);
        SET(beta);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        auto x1 = args.read<Tensor>(1, "target");
        args.check(2);
        return output(run(layer, [&] { return layer.forward(x0, x1); }, x0, x1));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::SmoothL1LossOptions>(spec);
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::SoftMarginLossImpl;
    Binding spec{"SoftMarginLossImpl", [](Call& args) -> Ptr {
        using Options = nn::SoftMarginLossOptions;
        Options options;
        SET(reduction);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        auto x1 = args.read<Tensor>(1, "target");
        args.check(2);
        return output(run(layer, [&] { return layer.forward(x0, x1); }, x0, x1));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::SoftMarginLossOptions>(spec);
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::TripletMarginLossImpl;
    Binding spec{"TripletMarginLossImpl", [](Call& args) -> Ptr {
        using Options = nn::TripletMarginLossOptions;
        Options options;
        SET(margin);
        SET(p);
        SET(eps);
        SET(swap);
        SET(reduction);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "anchor");
        auto x1 = args.read<Tensor>(1, "positive");
        auto x2 = args.read<Tensor>(2, "negative");
        args.check(3);
        return output(run(layer, [&] { return layer.forward(x0, x1, x2); }, x0, x1, x2));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::TripletMarginLossOptions>(spec);
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::TripletMarginWithDistanceLossImpl;
    Binding spec{"TripletMarginWithDistanceLossImpl", [](Call& args) -> Ptr {
        using Options = nn::TripletMarginWithDistanceLossOptions;
        Options options;
        SET(margin);
        SET(swap);
        SET(reduction);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "anchor");
        auto x1 = args.read<Tensor>(1, "positive");
        auto x2 = args.read<Tensor>(2, "negative");
        args.check(3);
        return output(run(layer, [&] { return layer.forward(x0, x1, x2); }, x0, x1, x2));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::TripletMarginWithDistanceLossOptions>(spec);
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::GRUCellImpl;
    Binding spec{"GRUCellImpl", [](Call& args) -> Ptr {
        using Options = nn::GRUCellOptions;
        Options options(ARG(0, input_size), ARG(1, hidden_size));
        SET(bias);
        args.check(2);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        auto x1 = args.read<Tensor>(1, "hx", Tensor{});
        args.check(2);
        return output(run(layer, [&] { return layer.forward(x0, x1); }, x0, x1));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::GRUCellOptions>(spec);
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::GRUImpl;
    Binding spec{"GRUImpl", [](Call& args) -> Ptr {
        using Options = nn::GRUOptions;
        Options options(ARG(0, input_size), ARG(1, hidden_size));
        SET(num_layers);
        SET(bias);
        SET(batch_first);
        SET(dropout);
        SET(bidirectional);
        args.check(2);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.take(0, "input");
        auto x1 = args.read<Tensor>(1, "hx", Tensor{});
        args.check(2);
        if (id == rb_intern("forward_with_packed_input")) {
            const Packed input = packed(x0);
            return output(run(layer, [&] { return layer.forward_with_packed_input(input, x1); }, input, x1));
        }
        const Tensor input = argument(x0, c10::TensorType::get()).toTensor();
        return output(run(layer, [&] { return layer.forward(input, x1); }, input, x1));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::GRUOptions>(spec);
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::LSTMCellImpl;
    Binding spec{"LSTMCellImpl", [](Call& args) -> Ptr {
        using Options = nn::LSTMCellOptions;
        Options options(ARG(0, input_size), ARG(1, hidden_size));
        SET(bias);
        args.check(2);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        auto x1 = args.state(1);
        args.check(2);
        return output(run(layer, [&] { return layer.forward(x0, x1); }, x0, x1));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::LSTMCellOptions>(spec);
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::LSTMImpl;
    Binding spec{"LSTMImpl", [](Call& args) -> Ptr {
        using Options = nn::LSTMOptions;
        Options options(ARG(0, input_size), ARG(1, hidden_size));
        SET(num_layers);
        SET(bias);
        SET(batch_first);
        SET(dropout);
        SET(bidirectional);
        SET(proj_size);
        args.check(2);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.take(0, "input");
        auto x1 = args.state(1);
        args.check(2);
        if (id == rb_intern("forward_with_packed_input")) {
            const Packed input = packed(x0);
            return output(run(layer, [&] { return layer.forward_with_packed_input(input, x1); }, input, x1));
        }
        const Tensor input = argument(x0, c10::TensorType::get()).toTensor();
        return output(run(layer, [&] { return layer.forward(input, x1); }, input, x1));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::LSTMOptions>(spec);
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::RNNCellImpl;
    Binding spec{"RNNCellImpl", [](Call& args) -> Ptr {
        using Options = nn::RNNCellOptions;
        Options options(ARG(0, input_size), ARG(1, hidden_size));
        SET(bias);
        SET(nonlinearity);
        args.check(2);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        auto x1 = args.read<Tensor>(1, "hx", Tensor{});
        args.check(2);
        return output(run(layer, [&] { return layer.forward(x0, x1); }, x0, x1));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::RNNCellOptions>(spec);
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::RNNImpl;
    Binding spec{"RNNImpl", [](Call& args) -> Ptr {
        using Options = nn::RNNOptions;
        Options options(ARG(0, input_size), ARG(1, hidden_size));
        SET(num_layers);
        SET(bias);
        SET(batch_first);
        SET(dropout);
        SET(bidirectional);
        SET(nonlinearity);
        args.check(2);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.take(0, "input");
        auto x1 = args.read<Tensor>(1, "hx", Tensor{});
        args.check(2);
        if (id == rb_intern("forward_with_packed_input")) {
            const Packed input = packed(x0);
            return output(run(layer, [&] { return layer.forward_with_packed_input(input, x1); }, input, x1));
        }
        const Tensor input = argument(x0, c10::TensorType::get()).toTensor();
        return output(run(layer, [&] { return layer.forward(input, x1); }, input, x1));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::RNNOptions>(spec);
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::MultiheadAttentionImpl;
    Binding spec{"MultiheadAttentionImpl", [](Call& args) -> Ptr {
        using Options = nn::MultiheadAttentionOptions;
        Options options(ARG(0, embed_dim), ARG(1, num_heads));
        SET(dropout);
        SET(bias);
        SET(add_bias_kv);
        SET(add_zero_attn);
        SET(kdim);
        SET(vdim);
        args.check(2);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "query");
        auto x1 = args.read<Tensor>(1, "key");
        auto x2 = args.read<Tensor>(2, "value");
        auto x3 = args.read<Tensor>(3, "key_padding_mask", Tensor{});
        auto x4 = args.read<bool>(4, "need_weights", true);
        auto x5 = args.read<Tensor>(5, "attn_mask", Tensor{});
        auto x6 = args.read<bool>(6, "average_attn_weights", true);
        args.check(7);
        return output(run(layer, [&] { return layer.forward(x0, x1, x2, x3, x4, x5, x6); }, x0, x1, x2, x3, x4, x5, x6));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::MultiheadAttentionOptions>(spec);
    spec.parameters = [](nn::Module& m) { static_cast<Layer&>(m)._reset_parameters(); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::TransformerEncoderLayerImpl;
    Binding spec{"TransformerEncoderLayerImpl", [](Call& args) -> Ptr {
        using Options = nn::TransformerEncoderLayerOptions;
        Options options(ARG(0, d_model), ARG(1, nhead));
        SET(dim_feedforward);
        SET(dropout);
        SET(activation);
        args.check(2);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "src");
        auto x1 = args.read<Tensor>(1, "src_mask", Tensor{});
        auto x2 = args.read<Tensor>(2, "src_key_padding_mask", Tensor{});
        args.check(3);
        return output(run(layer, [&] { return layer.forward(x0, x1, x2); }, x0, x1, x2));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::TransformerEncoderLayerOptions>(spec);
    spec.parameters = [](nn::Module& m) { static_cast<Layer&>(m).reset_parameters(); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::TransformerDecoderLayerImpl;
    Binding spec{"TransformerDecoderLayerImpl", [](Call& args) -> Ptr {
        using Options = nn::TransformerDecoderLayerOptions;
        Options options(ARG(0, d_model), ARG(1, nhead));
        SET(dim_feedforward);
        SET(dropout);
        SET(activation);
        args.check(2);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "tgt");
        auto x1 = args.read<Tensor>(1, "memory");
        auto x2 = args.read<Tensor>(2, "tgt_mask", Tensor{});
        auto x3 = args.read<Tensor>(3, "memory_mask", Tensor{});
        auto x4 = args.read<Tensor>(4, "tgt_key_padding_mask", Tensor{});
        auto x5 = args.read<Tensor>(5, "memory_key_padding_mask", Tensor{});
        args.check(6);
        return output(run(layer, [&] { return layer.forward(x0, x1, x2, x3, x4, x5); }, x0, x1, x2, x3, x4, x5));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::TransformerDecoderLayerOptions>(spec);
    spec.parameters = [](nn::Module& m) { static_cast<Layer&>(m).reset_parameters(); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::TransformerEncoderImpl;
    Binding spec{"TransformerEncoderImpl", [](Call& args) -> Ptr {
        using Options = nn::TransformerEncoderOptions;
        Options options(nn::TransformerEncoderLayer(args.layer<nn::TransformerEncoderLayerImpl>(0, "encoder_layer")), ARG(1, num_layers));
        args.check(2);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "src");
        auto x1 = args.read<Tensor>(1, "src_mask", Tensor{});
        auto x2 = args.read<Tensor>(2, "src_key_padding_mask", Tensor{});
        args.check(3);
        return output(run(layer, [&] { return layer.forward(x0, x1, x2); }, x0, x1, x2));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::TransformerEncoderOptions>(spec);
    spec.parameters = [](nn::Module& m) { static_cast<Layer&>(m).reset_parameters(); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::TransformerDecoderImpl;
    Binding spec{"TransformerDecoderImpl", [](Call& args) -> Ptr {
        using Options = nn::TransformerDecoderOptions;
        Options options(nn::TransformerDecoderLayer(args.layer<nn::TransformerDecoderLayerImpl>(0, "decoder_layer")), ARG(1, num_layers));
        args.check(2);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "tgt");
        auto x1 = args.read<Tensor>(1, "memory");
        auto x2 = args.read<Tensor>(2, "tgt_mask", Tensor{});
        auto x3 = args.read<Tensor>(3, "memory_mask", Tensor{});
        auto x4 = args.read<Tensor>(4, "tgt_key_padding_mask", Tensor{});
        auto x5 = args.read<Tensor>(5, "memory_key_padding_mask", Tensor{});
        args.check(6);
        return output(run(layer, [&] { return layer.forward(x0, x1, x2, x3, x4, x5); }, x0, x1, x2, x3, x4, x5));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::TransformerDecoderOptions>(spec);
    spec.parameters = [](nn::Module& m) { static_cast<Layer&>(m).reset_parameters(); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::TransformerImpl;
    Binding spec{"TransformerImpl", [](Call& args) -> Ptr {
        using Options = nn::TransformerOptions;
        Options options(ARG(0, d_model), ARG(1, nhead));
        SET(num_encoder_layers);
        SET(num_decoder_layers);
        SET(dim_feedforward);
        SET(dropout);
        SET(activation);
        args.check(2);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "src");
        auto x1 = args.read<Tensor>(1, "tgt");
        auto x2 = args.read<Tensor>(2, "src_mask", Tensor{});
        auto x3 = args.read<Tensor>(3, "tgt_mask", Tensor{});
        auto x4 = args.read<Tensor>(4, "memory_mask", Tensor{});
        auto x5 = args.read<Tensor>(5, "src_key_padding_mask", Tensor{});
        auto x6 = args.read<Tensor>(6, "tgt_key_padding_mask", Tensor{});
        auto x7 = args.read<Tensor>(7, "memory_key_padding_mask", Tensor{});
        args.check(8);
        return output(run(layer, [&] { return layer.forward(x0, x1, x2, x3, x4, x5, x6, x7); }, x0, x1, x2, x3, x4, x5, x6, x7));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::TransformerOptions>(spec);
    spec.parameters = [](nn::Module& m) { static_cast<Layer&>(m).reset_parameters(); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::ParameterDictImpl;
    Binding spec{"ParameterDictImpl", [](Call& args) -> Ptr {
        args.check(0); return std::make_shared<Layer>();
    }, nullptr, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};

    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::ParameterListImpl;
    Binding spec{"ParameterListImpl", [](Call& args) -> Ptr {
        args.check(0); return std::make_shared<Layer>();
    }, nullptr, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};

    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::FoldImpl;
    Binding spec{"FoldImpl", [](Call& args) -> Ptr {
        using Options = nn::FoldOptions;
        Options options(ARG(0, output_size), ARG(1, kernel_size));
        SET(dilation);
        SET(padding);
        SET(stride);
        args.check(2);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::FoldOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::UnfoldImpl;
    Binding spec{"UnfoldImpl", [](Call& args) -> Ptr {
        using Options = nn::UnfoldOptions;
        Options options(ARG(0, kernel_size));
        SET(dilation);
        SET(padding);
        SET(stride);
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::UnfoldOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::PixelShuffleImpl;
    Binding spec{"PixelShuffleImpl", [](Call& args) -> Ptr {
        using Options = nn::PixelShuffleOptions;
        Options options(ARG(0, upscale_factor));
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::PixelShuffleOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::PixelUnshuffleImpl;
    Binding spec{"PixelUnshuffleImpl", [](Call& args) -> Ptr {
        using Options = nn::PixelUnshuffleOptions;
        Options options(ARG(0, downscale_factor));
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::PixelUnshuffleOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::UpsampleImpl;
    Binding spec{"UpsampleImpl", [](Call& args) -> Ptr {
        using Options = nn::UpsampleOptions;
        Options options;
        SET(size);
        SET(scale_factor);
        SET(mode);
        SET(align_corners);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::UpsampleOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::BatchNorm1dImpl;
    Binding spec{"BatchNorm1dImpl", [](Call& args) -> Ptr {
        using Options = nn::BatchNorm1dOptions;
        Options options(ARG(0, num_features));
        SET(eps);
        SET(momentum);
        SET(affine);
        SET(track_running_stats);
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::BatchNorm1dOptions>(spec);
    spec.parameters = [](nn::Module& m) { static_cast<Layer&>(m).reset_parameters(); };
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::BatchNorm2dImpl;
    Binding spec{"BatchNorm2dImpl", [](Call& args) -> Ptr {
        using Options = nn::BatchNorm2dOptions;
        Options options(ARG(0, num_features));
        SET(eps);
        SET(momentum);
        SET(affine);
        SET(track_running_stats);
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::BatchNorm2dOptions>(spec);
    spec.parameters = [](nn::Module& m) { static_cast<Layer&>(m).reset_parameters(); };
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::BatchNorm3dImpl;
    Binding spec{"BatchNorm3dImpl", [](Call& args) -> Ptr {
        using Options = nn::BatchNorm3dOptions;
        Options options(ARG(0, num_features));
        SET(eps);
        SET(momentum);
        SET(affine);
        SET(track_running_stats);
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::BatchNorm3dOptions>(spec);
    spec.parameters = [](nn::Module& m) { static_cast<Layer&>(m).reset_parameters(); };
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::InstanceNorm1dImpl;
    Binding spec{"InstanceNorm1dImpl", [](Call& args) -> Ptr {
        using Options = nn::InstanceNorm1dOptions;
        Options options(ARG(0, num_features));
        SET(eps);
        SET(momentum);
        SET(affine);
        SET(track_running_stats);
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::InstanceNorm1dOptions>(spec);
    spec.parameters = [](nn::Module& m) { static_cast<Layer&>(m).reset_parameters(); };
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::InstanceNorm2dImpl;
    Binding spec{"InstanceNorm2dImpl", [](Call& args) -> Ptr {
        using Options = nn::InstanceNorm2dOptions;
        Options options(ARG(0, num_features));
        SET(eps);
        SET(momentum);
        SET(affine);
        SET(track_running_stats);
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::InstanceNorm2dOptions>(spec);
    spec.parameters = [](nn::Module& m) { static_cast<Layer&>(m).reset_parameters(); };
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::InstanceNorm3dImpl;
    Binding spec{"InstanceNorm3dImpl", [](Call& args) -> Ptr {
        using Options = nn::InstanceNorm3dOptions;
        Options options(ARG(0, num_features));
        SET(eps);
        SET(momentum);
        SET(affine);
        SET(track_running_stats);
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::InstanceNorm3dOptions>(spec);
    spec.parameters = [](nn::Module& m) { static_cast<Layer&>(m).reset_parameters(); };
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::ConstantPad1dImpl;
    Binding spec{"ConstantPad1dImpl", [](Call& args) -> Ptr {
        using Options = nn::ConstantPad1dOptions;
        Options options(ARG(0, padding), ARG(1, value));
        args.check(2);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::ConstantPad1dOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::ConstantPad2dImpl;
    Binding spec{"ConstantPad2dImpl", [](Call& args) -> Ptr {
        using Options = nn::ConstantPad2dOptions;
        Options options(ARG(0, padding), ARG(1, value));
        args.check(2);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::ConstantPad2dOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::ConstantPad3dImpl;
    Binding spec{"ConstantPad3dImpl", [](Call& args) -> Ptr {
        using Options = nn::ConstantPad3dOptions;
        Options options(ARG(0, padding), ARG(1, value));
        args.check(2);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::ConstantPad3dOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::ReflectionPad1dImpl;
    Binding spec{"ReflectionPad1dImpl", [](Call& args) -> Ptr {
        using Options = nn::ReflectionPad1dOptions;
        Options options(ARG(0, padding));
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::ReflectionPad1dOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::ReflectionPad2dImpl;
    Binding spec{"ReflectionPad2dImpl", [](Call& args) -> Ptr {
        using Options = nn::ReflectionPad2dOptions;
        Options options(ARG(0, padding));
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::ReflectionPad2dOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::ReflectionPad3dImpl;
    Binding spec{"ReflectionPad3dImpl", [](Call& args) -> Ptr {
        using Options = nn::ReflectionPad3dOptions;
        Options options(ARG(0, padding));
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::ReflectionPad3dOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::ReplicationPad1dImpl;
    Binding spec{"ReplicationPad1dImpl", [](Call& args) -> Ptr {
        using Options = nn::ReplicationPad1dOptions;
        Options options(ARG(0, padding));
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::ReplicationPad1dOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::ReplicationPad2dImpl;
    Binding spec{"ReplicationPad2dImpl", [](Call& args) -> Ptr {
        using Options = nn::ReplicationPad2dOptions;
        Options options(ARG(0, padding));
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::ReplicationPad2dOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::ReplicationPad3dImpl;
    Binding spec{"ReplicationPad3dImpl", [](Call& args) -> Ptr {
        using Options = nn::ReplicationPad3dOptions;
        Options options(ARG(0, padding));
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::ReplicationPad3dOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::ZeroPad1dImpl;
    Binding spec{"ZeroPad1dImpl", [](Call& args) -> Ptr {
        using Options = nn::ZeroPad1dOptions;
        Options options(ARG(0, padding));
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::ZeroPad1dOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::ZeroPad2dImpl;
    Binding spec{"ZeroPad2dImpl", [](Call& args) -> Ptr {
        using Options = nn::ZeroPad2dOptions;
        Options options(ARG(0, padding));
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::ZeroPad2dOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::ZeroPad3dImpl;
    Binding spec{"ZeroPad3dImpl", [](Call& args) -> Ptr {
        using Options = nn::ZeroPad3dOptions;
        Options options(ARG(0, padding));
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::ZeroPad3dOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::CosineSimilarityImpl;
    Binding spec{"CosineSimilarityImpl", [](Call& args) -> Ptr {
        using Options = nn::CosineSimilarityOptions;
        Options options;
        SET(dim);
        SET(eps);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input1");
        auto x1 = args.read<Tensor>(1, "input2");
        args.check(2);
        return output(run(layer, [&] { return layer.forward(x0, x1); }, x0, x1));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::CosineSimilarityOptions>(spec);
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::PairwiseDistanceImpl;
    Binding spec{"PairwiseDistanceImpl", [](Call& args) -> Ptr {
        using Options = nn::PairwiseDistanceOptions;
        Options options;
        SET(p);
        SET(eps);
        SET(keepdim);
        args.check(0);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input1");
        auto x1 = args.read<Tensor>(1, "input2");
        args.check(2);
        return output(run(layer, [&] { return layer.forward(x0, x1); }, x0, x1));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::PairwiseDistanceOptions>(spec);
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::CrossMapLRN2dImpl;
    Binding spec{"CrossMapLRN2dImpl", [](Call& args) -> Ptr {
        using Options = nn::CrossMapLRN2dOptions;
        Options options(ARG(0, size));
        SET(alpha);
        SET(beta);
        SET(k);
        args.check(1);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        args.check(1);
        return output(run(layer, [&] { return layer.forward(x0); }, x0));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::CrossMapLRN2dOptions>(spec);
    spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };
    add_layer(typeid(Layer), spec);
}

{
    using Layer = nn::AdaptiveLogSoftmaxWithLossImpl;
    Binding spec{"AdaptiveLogSoftmaxWithLossImpl", [](Call& args) -> Ptr {
        using Options = nn::AdaptiveLogSoftmaxWithLossOptions;
        Options options(ARG(0, in_features), ARG(1, n_classes), ARG(2, cutoffs));
        SET(div_value);
        SET(head_bias);
        args.check(3);
        return std::make_shared<Layer>(options);
    }, [](nn::Module& base, Call& args, ID id) -> VALUE {
        auto& layer = static_cast<Layer&>(base);
        auto x0 = args.read<Tensor>(0, "input");
        auto x1 = args.read<Tensor>(1, "target");
        args.check(2);
        return output(run(layer, [&] { return layer.forward(x0, x1); }, x0, x1));
    }, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
    with_options<Layer, nn::AdaptiveLogSoftmaxWithLossOptions>(spec);
    spec.parameters = [](nn::Module& m) { static_cast<Layer&>(m).reset_parameters(); };
    add_layer(typeid(Layer), spec);
}
