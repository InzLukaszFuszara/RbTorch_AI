NN(adaptive_avg_pool1d, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::AdaptiveAvgPool1dFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::adaptive_avg_pool1d(input, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().output_size())>>(1, "output_size"));
    args.validate();
    return pack(F::adaptive_avg_pool1d(input, opts));
)

NN(adaptive_avg_pool2d, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::AdaptiveAvgPool2dFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::adaptive_avg_pool2d(input, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().output_size())>>(1, "output_size"));
    args.validate();
    return pack(F::adaptive_avg_pool2d(input, opts));
)

NN(adaptive_avg_pool3d, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::AdaptiveAvgPool3dFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::adaptive_avg_pool3d(input, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().output_size())>>(1, "output_size"));
    args.validate();
    return pack(F::adaptive_avg_pool3d(input, opts));
)

NN(adaptive_max_pool1d, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::AdaptiveMaxPool1dFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::adaptive_max_pool1d(input, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().output_size())>>(1, "output_size"));
    args.validate();
    return pack(F::adaptive_max_pool1d(input, opts));
)

NN(adaptive_max_pool2d, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::AdaptiveMaxPool2dFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::adaptive_max_pool2d(input, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().output_size())>>(1, "output_size"));
    args.validate();
    return pack(F::adaptive_max_pool2d(input, opts));
)

NN(adaptive_max_pool3d, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::AdaptiveMaxPool3dFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::adaptive_max_pool3d(input, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().output_size())>>(1, "output_size"));
    args.validate();
    return pack(F::adaptive_max_pool3d(input, opts));
)

NN(affine_grid, 3,
    auto theta = args.read<at::Tensor>(0, "theta");
    auto size = args.read<std::vector<int64_t>>(1, "size");
    auto align_corners = args.read<bool>(2, "align_corners", false);
    args.validate();
    return pack(F::affine_grid(theta, size, align_corners));
)

NN(alpha_dropout, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::AlphaDropoutFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::alpha_dropout(input, *given)); }
    Options opts;
    SET(p);
    SET(training);
    SET(inplace);
    args.validate();
    return pack(F::alpha_dropout(input, opts));
)

NN(avg_pool1d, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::AvgPool1dFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::avg_pool1d(input, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().kernel_size())>>(1, "kernel_size"));
    SET(stride);
    SET(padding);
    SET(ceil_mode);
    SET(count_include_pad);
    args.validate();
    return pack(F::avg_pool1d(input, opts));
)

NN(avg_pool2d, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::AvgPool2dFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::avg_pool2d(input, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().kernel_size())>>(1, "kernel_size"));
    SET(stride);
    SET(padding);
    SET(ceil_mode);
    SET(count_include_pad);
    SET(divisor_override);
    args.validate();
    return pack(F::avg_pool2d(input, opts));
)

NN(avg_pool3d, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::AvgPool3dFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::avg_pool3d(input, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().kernel_size())>>(1, "kernel_size"));
    SET(stride);
    SET(padding);
    SET(ceil_mode);
    SET(count_include_pad);
    SET(divisor_override);
    args.validate();
    return pack(F::avg_pool3d(input, opts));
)

NN(batch_norm, 4,
    auto input = args.read<at::Tensor>(0, "input");
    auto running_mean = args.read<at::Tensor>(1, "running_mean");
    auto running_var = args.read<at::Tensor>(2, "running_var");
    using Options = F::BatchNormFuncOptions;
    if (auto given = args.options_object<Options>(3)) { args.validate(); return pack(F::batch_norm(input, running_mean, running_var, *given)); }
    Options opts;
    SET(weight);
    SET(bias);
    SET(training);
    SET(momentum);
    SET(eps);
    args.validate();
    return pack(F::batch_norm(input, running_mean, running_var, opts));
)

NN(bilinear, 4,
    auto input1 = args.read<at::Tensor>(0, "input1");
    auto input2 = args.read<at::Tensor>(1, "input2");
    auto weight = args.read<at::Tensor>(2, "weight");
    auto bias = args.read<at::Tensor>(3, "bias", at::Tensor());
    args.validate();
    return pack(F::bilinear(input1, input2, weight, bias));
)

NN(binary_cross_entropy, 3,
    auto input = args.read<at::Tensor>(0, "input");
    auto target = args.read<at::Tensor>(1, "target");
    using Options = F::BinaryCrossEntropyFuncOptions;
    if (auto given = args.options_object<Options>(2)) { args.validate(); return pack(F::binary_cross_entropy(input, target, *given)); }
    Options opts;
    SET(weight);
    SET(reduction);
    args.validate();
    return pack(F::binary_cross_entropy(input, target, opts));
)

NN(binary_cross_entropy_with_logits, 3,
    auto input = args.read<at::Tensor>(0, "input");
    auto target = args.read<at::Tensor>(1, "target");
    using Options = F::BinaryCrossEntropyWithLogitsFuncOptions;
    if (auto given = args.options_object<Options>(2)) { args.validate(); return pack(F::binary_cross_entropy_with_logits(input, target, *given)); }
    Options opts;
    SET(weight);
    SET(reduction);
    SET(pos_weight);
    args.validate();
    return pack(F::binary_cross_entropy_with_logits(input, target, opts));
)

NN(celu, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::CELUFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::celu(input, *given)); }
    Options opts;
    SET(alpha);
    SET(inplace);
    args.validate();
    return pack(F::celu(input, opts));
)

NN(conv1d, 3,
    auto input = args.read<at::Tensor>(0, "input");
    auto weight = args.read<at::Tensor>(1, "weight");
    using Options = F::Conv1dFuncOptions;
    if (auto given = args.options_object<Options>(2)) { args.validate(); return pack(F::conv1d(input, weight, *given)); }
    Options opts;
    SET(bias);
    SET(stride);
    SET(padding);
    SET(dilation);
    SET(groups);
    args.validate();
    return pack(F::conv1d(input, weight, opts));
)

NN(conv2d, 3,
    auto input = args.read<at::Tensor>(0, "input");
    auto weight = args.read<at::Tensor>(1, "weight");
    using Options = F::Conv2dFuncOptions;
    if (auto given = args.options_object<Options>(2)) { args.validate(); return pack(F::conv2d(input, weight, *given)); }
    Options opts;
    SET(bias);
    SET(stride);
    SET(padding);
    SET(dilation);
    SET(groups);
    args.validate();
    return pack(F::conv2d(input, weight, opts));
)

NN(conv3d, 3,
    auto input = args.read<at::Tensor>(0, "input");
    auto weight = args.read<at::Tensor>(1, "weight");
    using Options = F::Conv3dFuncOptions;
    if (auto given = args.options_object<Options>(2)) { args.validate(); return pack(F::conv3d(input, weight, *given)); }
    Options opts;
    SET(bias);
    SET(stride);
    SET(padding);
    SET(dilation);
    SET(groups);
    args.validate();
    return pack(F::conv3d(input, weight, opts));
)

NN(conv_transpose1d, 3,
    auto input = args.read<at::Tensor>(0, "input");
    auto weight = args.read<at::Tensor>(1, "weight");
    using Options = F::ConvTranspose1dFuncOptions;
    if (auto given = args.options_object<Options>(2)) { args.validate(); return pack(F::conv_transpose1d(input, weight, *given)); }
    Options opts;
    SET(bias);
    SET(stride);
    SET(padding);
    SET(output_padding);
    SET(groups);
    SET(dilation);
    args.validate();
    return pack(F::conv_transpose1d(input, weight, opts));
)

NN(conv_transpose2d, 3,
    auto input = args.read<at::Tensor>(0, "input");
    auto weight = args.read<at::Tensor>(1, "weight");
    using Options = F::ConvTranspose2dFuncOptions;
    if (auto given = args.options_object<Options>(2)) { args.validate(); return pack(F::conv_transpose2d(input, weight, *given)); }
    Options opts;
    SET(bias);
    SET(stride);
    SET(padding);
    SET(output_padding);
    SET(groups);
    SET(dilation);
    args.validate();
    return pack(F::conv_transpose2d(input, weight, opts));
)

NN(conv_transpose3d, 3,
    auto input = args.read<at::Tensor>(0, "input");
    auto weight = args.read<at::Tensor>(1, "weight");
    using Options = F::ConvTranspose3dFuncOptions;
    if (auto given = args.options_object<Options>(2)) { args.validate(); return pack(F::conv_transpose3d(input, weight, *given)); }
    Options opts;
    SET(bias);
    SET(stride);
    SET(padding);
    SET(output_padding);
    SET(groups);
    SET(dilation);
    args.validate();
    return pack(F::conv_transpose3d(input, weight, opts));
)

NN(cosine_embedding_loss, 4,
    auto input1 = args.read<at::Tensor>(0, "input1");
    auto input2 = args.read<at::Tensor>(1, "input2");
    auto target = args.read<at::Tensor>(2, "target");
    using Options = F::CosineEmbeddingLossFuncOptions;
    if (auto given = args.options_object<Options>(3)) { args.validate(); return pack(F::cosine_embedding_loss(input1, input2, target, *given)); }
    Options opts;
    SET(margin);
    SET(reduction);
    args.validate();
    return pack(F::cosine_embedding_loss(input1, input2, target, opts));
)

NN(cosine_similarity, 3,
    auto x1 = args.read<at::Tensor>(0, "x1");
    auto x2 = args.read<at::Tensor>(1, "x2");
    using Options = F::CosineSimilarityFuncOptions;
    if (auto given = args.options_object<Options>(2)) { args.validate(); return pack(F::cosine_similarity(x1, x2, *given)); }
    Options opts;
    SET(dim);
    SET(eps);
    args.validate();
    return pack(F::cosine_similarity(x1, x2, opts));
)

NN(cross_entropy, 3,
    auto input = args.read<at::Tensor>(0, "input");
    auto target = args.read<at::Tensor>(1, "target");
    using Options = F::CrossEntropyFuncOptions;
    if (auto given = args.options_object<Options>(2)) { args.validate(); return pack(F::cross_entropy(input, target, *given)); }
    Options opts;
    SET(weight);
    SET(ignore_index);
    SET(reduction);
    SET(label_smoothing);
    args.validate();
    return pack(F::cross_entropy(input, target, opts));
)

NN(ctc_loss, 5,
    auto log_probs = args.read<at::Tensor>(0, "log_probs");
    auto targets = args.read<at::Tensor>(1, "targets");
    auto input_lengths = args.read<at::Tensor>(2, "input_lengths");
    auto target_lengths = args.read<at::Tensor>(3, "target_lengths");
    using Options = F::CTCLossFuncOptions;
    if (auto given = args.options_object<Options>(4)) { args.validate(); return pack(F::ctc_loss(log_probs, targets, input_lengths, target_lengths, *given)); }
    Options opts;
    SET(blank);
    SET(reduction);
    SET(zero_infinity);
    args.validate();
    return pack(F::ctc_loss(log_probs, targets, input_lengths, target_lengths, opts));
)

NN(dropout, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::DropoutFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::dropout(input, *given)); }
    Options opts;
    SET(p);
    SET(training);
    SET(inplace);
    args.validate();
    return pack(F::dropout(input, opts));
)

NN(dropout2d, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::Dropout2dFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::dropout2d(input, *given)); }
    Options opts;
    SET(p);
    SET(training);
    SET(inplace);
    args.validate();
    return pack(F::dropout2d(input, opts));
)

NN(dropout3d, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::Dropout3dFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::dropout3d(input, *given)); }
    Options opts;
    SET(p);
    SET(training);
    SET(inplace);
    args.validate();
    return pack(F::dropout3d(input, opts));
)

NN(elu, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::ELUFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::elu(input, *given)); }
    Options opts;
    SET(alpha);
    SET(inplace);
    args.validate();
    return pack(F::elu(input, opts));
)

NN(embedding, 3,
    auto input = args.read<at::Tensor>(0, "input");
    auto weight = args.read<at::Tensor>(1, "weight");
    using Options = F::EmbeddingFuncOptions;
    if (auto given = args.options_object<Options>(2)) { args.validate(); return pack(F::embedding(input, weight, *given)); }
    Options opts;
    SET(padding_idx);
    SET(max_norm);
    SET(norm_type);
    SET(scale_grad_by_freq);
    SET(sparse);
    args.validate();
    return pack(F::embedding(input, weight, opts));
)

NN(embedding_bag, 3,
    auto input = args.read<at::Tensor>(0, "input");
    auto weight = args.read<at::Tensor>(1, "weight");
    using Options = F::EmbeddingBagFuncOptions;
    if (auto given = args.options_object<Options>(2)) { args.validate(); return pack(F::embedding_bag(input, weight, *given)); }
    Options opts;
    SET(offsets);
    SET(max_norm);
    SET(norm_type);
    SET(scale_grad_by_freq);
    SET(mode);
    SET(sparse);
    SET(per_sample_weights);
    SET(include_last_offset);
    SET(padding_idx);
    args.validate();
    return pack(F::embedding_bag(input, weight, opts));
)

NN(feature_alpha_dropout, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::FeatureAlphaDropoutFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::feature_alpha_dropout(input, *given)); }
    Options opts;
    SET(p);
    SET(training);
    SET(inplace);
    args.validate();
    return pack(F::feature_alpha_dropout(input, opts));
)

NN(fold, 3,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::FoldFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::fold(input, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().output_size())>>(1, "output_size"), args.read<Field<decltype(std::declval<Options>().kernel_size())>>(2, "kernel_size"));
    SET(dilation);
    SET(padding);
    SET(stride);
    args.validate();
    return pack(F::fold(input, opts));
)

NN(fractional_max_pool2d, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::FractionalMaxPool2dFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::fractional_max_pool2d(input, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().kernel_size())>>(1, "kernel_size"));
    SET(output_size);
    SET(output_ratio);
    SET(_random_samples);
    args.validate();
    return pack(F::fractional_max_pool2d(input, opts));
)

NN(fractional_max_pool3d, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::FractionalMaxPool3dFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::fractional_max_pool3d(input, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().kernel_size())>>(1, "kernel_size"));
    SET(output_size);
    SET(output_ratio);
    SET(_random_samples);
    args.validate();
    return pack(F::fractional_max_pool3d(input, opts));
)

NN(gelu, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::GELUFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::gelu(input, *given)); }
    Options opts;
    SET(approximate);
    args.validate();
    return pack(F::gelu(input, opts));
)

NN(glu, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::GLUFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::glu(input, *given)); }
    Options opts;
    SET(dim);
    args.validate();
    return pack(F::glu(input, opts));
)

NN(grid_sample, 3,
    auto input = args.read<at::Tensor>(0, "input");
    auto grid = args.read<at::Tensor>(1, "grid");
    using Options = F::GridSampleFuncOptions;
    if (auto given = args.options_object<Options>(2)) { args.validate(); return pack(F::grid_sample(input, grid, *given)); }
    Options opts;
    SET(mode);
    SET(padding_mode);
    SET(align_corners);
    args.validate();
    return pack(F::grid_sample(input, grid, opts));
)

NN(group_norm, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::GroupNormFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::group_norm(input, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().num_groups())>>(1, "num_groups"));
    SET(weight);
    SET(bias);
    SET(eps);
    args.validate();
    return pack(F::group_norm(input, opts));
)

NN(gumbel_softmax, 2,
    auto logits = args.read<at::Tensor>(0, "logits");
    using Options = F::GumbelSoftmaxFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::gumbel_softmax(logits, *given)); }
    Options opts;
    SET(tau);
    SET(hard);
    SET(dim);
    args.validate();
    return pack(F::gumbel_softmax(logits, opts));
)

NN(hardshrink, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::HardshrinkFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::hardshrink(input, *given)); }
    Options opts;
    SET(lambda);
    args.validate();
    return pack(F::hardshrink(input, opts));
)

NN(hardtanh, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::HardtanhFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::hardtanh(input, *given)); }
    Options opts;
    SET(min_val);
    SET(max_val);
    SET(inplace);
    args.validate();
    return pack(F::hardtanh(input, opts));
)

NN(hinge_embedding_loss, 3,
    auto input = args.read<at::Tensor>(0, "input");
    auto target = args.read<at::Tensor>(1, "target");
    using Options = F::HingeEmbeddingLossFuncOptions;
    if (auto given = args.options_object<Options>(2)) { args.validate(); return pack(F::hinge_embedding_loss(input, target, *given)); }
    Options opts;
    SET(margin);
    SET(reduction);
    args.validate();
    return pack(F::hinge_embedding_loss(input, target, opts));
)

NN(huber_loss, 3,
    auto input = args.read<at::Tensor>(0, "input");
    auto target = args.read<at::Tensor>(1, "target");
    using Options = F::HuberLossFuncOptions;
    if (auto given = args.options_object<Options>(2)) { args.validate(); return pack(F::huber_loss(input, target, *given)); }
    Options opts;
    SET(reduction);
    SET(delta);
    args.validate();
    return pack(F::huber_loss(input, target, opts));
)

NN(instance_norm, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::InstanceNormFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::instance_norm(input, *given)); }
    Options opts;
    SET(running_mean);
    SET(running_var);
    SET(weight);
    SET(bias);
    SET(use_input_stats);
    SET(momentum);
    SET(eps);
    args.validate();
    return pack(F::instance_norm(input, opts));
)

NN(interpolate, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::InterpolateFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::interpolate(input, *given)); }
    Options opts;
    SET(size);
    SET(scale_factor);
    SET(mode);
    SET(align_corners);
    SET(recompute_scale_factor);
    SET(antialias);
    args.validate();
    return pack(F::interpolate(input, opts));
)

NN(kl_div, 3,
    auto input = args.read<at::Tensor>(0, "input");
    auto target = args.read<at::Tensor>(1, "target");
    using Options = F::KLDivFuncOptions;
    if (auto given = args.options_object<Options>(2)) { args.validate(); return pack(F::kl_div(input, target, *given)); }
    Options opts;
    SET(reduction);
    SET(log_target);
    args.validate();
    return pack(F::kl_div(input, target, opts));
)

NN(l1_loss, 3,
    auto input = args.read<at::Tensor>(0, "input");
    auto target = args.read<at::Tensor>(1, "target");
    using Options = F::L1LossFuncOptions;
    if (auto given = args.options_object<Options>(2)) { args.validate(); return pack(F::l1_loss(input, target, *given)); }
    Options opts;
    SET(reduction);
    args.validate();
    return pack(F::l1_loss(input, target, opts));
)

NN(layer_norm, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::LayerNormFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::layer_norm(input, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().normalized_shape())>>(1, "normalized_shape"));
    SET(weight);
    SET(bias);
    SET(eps);
    args.validate();
    return pack(F::layer_norm(input, opts));
)

NN(leaky_relu, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::LeakyReLUFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::leaky_relu(input, *given)); }
    Options opts;
    SET(negative_slope);
    SET(inplace);
    args.validate();
    return pack(F::leaky_relu(input, opts));
)

NN(linear, 3,
    auto input = args.read<at::Tensor>(0, "input");
    auto weight = args.read<at::Tensor>(1, "weight");
    auto bias = args.read<at::Tensor>(2, "bias", at::Tensor());
    args.validate();
    return pack(F::linear(input, weight, bias));
)

NN(local_response_norm, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::LocalResponseNormFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::local_response_norm(input, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().size())>>(1, "size"));
    SET(alpha);
    SET(beta);
    SET(k);
    args.validate();
    return pack(F::local_response_norm(input, opts));
)

NN(log_softmax, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::LogSoftmaxFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::log_softmax(input, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().dim())>>(1, "dim"));
    SET(dtype);
    args.validate();
    return pack(F::log_softmax(input, opts));
)

NN(logsigmoid, 1,
    auto input = args.read<at::Tensor>(0, "input");
    args.validate();
    return pack(F::logsigmoid(input));
)

NN(lp_pool1d, 3,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::LPPool1dFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::lp_pool1d(input, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().norm_type())>>(1, "norm_type"), args.read<Field<decltype(std::declval<Options>().kernel_size())>>(2, "kernel_size"));
    SET(stride);
    SET(ceil_mode);
    args.validate();
    return pack(F::lp_pool1d(input, opts));
)

NN(lp_pool2d, 3,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::LPPool2dFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::lp_pool2d(input, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().norm_type())>>(1, "norm_type"), args.read<Field<decltype(std::declval<Options>().kernel_size())>>(2, "kernel_size"));
    SET(stride);
    SET(ceil_mode);
    args.validate();
    return pack(F::lp_pool2d(input, opts));
)

NN(lp_pool3d, 3,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::LPPool3dFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::lp_pool3d(input, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().norm_type())>>(1, "norm_type"), args.read<Field<decltype(std::declval<Options>().kernel_size())>>(2, "kernel_size"));
    SET(stride);
    SET(ceil_mode);
    args.validate();
    return pack(F::lp_pool3d(input, opts));
)

NN(margin_ranking_loss, 4,
    auto input1 = args.read<at::Tensor>(0, "input1");
    auto input2 = args.read<at::Tensor>(1, "input2");
    auto target = args.read<at::Tensor>(2, "target");
    using Options = F::MarginRankingLossFuncOptions;
    if (auto given = args.options_object<Options>(3)) { args.validate(); return pack(F::margin_ranking_loss(input1, input2, target, *given)); }
    Options opts;
    SET(margin);
    SET(reduction);
    args.validate();
    return pack(F::margin_ranking_loss(input1, input2, target, opts));
)

NN(max_pool1d, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::MaxPool1dFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::max_pool1d(input, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().kernel_size())>>(1, "kernel_size"));
    SET(stride);
    SET(padding);
    SET(dilation);
    SET(ceil_mode);
    args.validate();
    return pack(F::max_pool1d(input, opts));
)

NN(max_pool1d_with_indices, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::MaxPool1dFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::max_pool1d_with_indices(input, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().kernel_size())>>(1, "kernel_size"));
    SET(stride);
    SET(padding);
    SET(dilation);
    SET(ceil_mode);
    args.validate();
    return pack(F::max_pool1d_with_indices(input, opts));
)

NN(max_pool2d, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::MaxPool2dFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::max_pool2d(input, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().kernel_size())>>(1, "kernel_size"));
    SET(stride);
    SET(padding);
    SET(dilation);
    SET(ceil_mode);
    args.validate();
    return pack(F::max_pool2d(input, opts));
)

NN(max_pool2d_with_indices, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::MaxPool2dFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::max_pool2d_with_indices(input, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().kernel_size())>>(1, "kernel_size"));
    SET(stride);
    SET(padding);
    SET(dilation);
    SET(ceil_mode);
    args.validate();
    return pack(F::max_pool2d_with_indices(input, opts));
)

NN(max_pool3d, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::MaxPool3dFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::max_pool3d(input, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().kernel_size())>>(1, "kernel_size"));
    SET(stride);
    SET(padding);
    SET(dilation);
    SET(ceil_mode);
    args.validate();
    return pack(F::max_pool3d(input, opts));
)

NN(max_pool3d_with_indices, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::MaxPool3dFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::max_pool3d_with_indices(input, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().kernel_size())>>(1, "kernel_size"));
    SET(stride);
    SET(padding);
    SET(dilation);
    SET(ceil_mode);
    args.validate();
    return pack(F::max_pool3d_with_indices(input, opts));
)

NN(max_unpool1d, 3,
    auto input = args.read<at::Tensor>(0, "input");
    auto indices = args.read<at::Tensor>(1, "indices");
    using Options = F::MaxUnpool1dFuncOptions;
    if (auto given = args.options_object<Options>(2)) { args.validate(); return pack(F::max_unpool1d(input, indices, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().kernel_size())>>(2, "kernel_size"));
    SET(stride);
    SET(padding);
    SET(output_size);
    args.validate();
    return pack(F::max_unpool1d(input, indices, opts));
)

NN(max_unpool2d, 3,
    auto input = args.read<at::Tensor>(0, "input");
    auto indices = args.read<at::Tensor>(1, "indices");
    using Options = F::MaxUnpool2dFuncOptions;
    if (auto given = args.options_object<Options>(2)) { args.validate(); return pack(F::max_unpool2d(input, indices, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().kernel_size())>>(2, "kernel_size"));
    SET(stride);
    SET(padding);
    SET(output_size);
    args.validate();
    return pack(F::max_unpool2d(input, indices, opts));
)

NN(max_unpool3d, 3,
    auto input = args.read<at::Tensor>(0, "input");
    auto indices = args.read<at::Tensor>(1, "indices");
    using Options = F::MaxUnpool3dFuncOptions;
    if (auto given = args.options_object<Options>(2)) { args.validate(); return pack(F::max_unpool3d(input, indices, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().kernel_size())>>(2, "kernel_size"));
    SET(stride);
    SET(padding);
    SET(output_size);
    args.validate();
    return pack(F::max_unpool3d(input, indices, opts));
)

NN(mish, 1,
    auto input = args.read<at::Tensor>(0, "input");
    args.validate();
    return pack(F::mish(input));
)

NN(mse_loss, 3,
    auto input = args.read<at::Tensor>(0, "input");
    auto target = args.read<at::Tensor>(1, "target");
    using Options = F::MSELossFuncOptions;
    if (auto given = args.options_object<Options>(2)) { args.validate(); return pack(F::mse_loss(input, target, *given)); }
    Options opts;
    SET(reduction);
    args.validate();
    return pack(F::mse_loss(input, target, opts));
)

NN(multi_margin_loss, 3,
    auto input = args.read<at::Tensor>(0, "input");
    auto target = args.read<at::Tensor>(1, "target");
    using Options = F::MultiMarginLossFuncOptions;
    if (auto given = args.options_object<Options>(2)) { args.validate(); return pack(F::multi_margin_loss(input, target, *given)); }
    Options opts;
    SET(p);
    SET(margin);
    SET(weight);
    SET(reduction);
    args.validate();
    return pack(F::multi_margin_loss(input, target, opts));
)

NN(multilabel_margin_loss, 3,
    auto input = args.read<at::Tensor>(0, "input");
    auto target = args.read<at::Tensor>(1, "target");
    using Options = F::MultilabelMarginLossFuncOptions;
    if (auto given = args.options_object<Options>(2)) { args.validate(); return pack(F::multilabel_margin_loss(input, target, *given)); }
    Options opts;
    SET(reduction);
    args.validate();
    return pack(F::multilabel_margin_loss(input, target, opts));
)

NN(multilabel_soft_margin_loss, 3,
    auto input = args.read<at::Tensor>(0, "input");
    auto target = args.read<at::Tensor>(1, "target");
    using Options = F::MultilabelSoftMarginLossFuncOptions;
    if (auto given = args.options_object<Options>(2)) { args.validate(); return pack(F::multilabel_soft_margin_loss(input, target, *given)); }
    Options opts;
    SET(weight);
    SET(reduction);
    args.validate();
    return pack(F::multilabel_soft_margin_loss(input, target, opts));
)

NN(nll_loss, 3,
    auto input = args.read<at::Tensor>(0, "input");
    auto target = args.read<at::Tensor>(1, "target");
    using Options = F::NLLLossFuncOptions;
    if (auto given = args.options_object<Options>(2)) { args.validate(); return pack(F::nll_loss(input, target, *given)); }
    Options opts;
    SET(weight);
    SET(ignore_index);
    SET(reduction);
    args.validate();
    return pack(F::nll_loss(input, target, opts));
)

NN(normalize, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::NormalizeFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::normalize(input, *given)); }
    Options opts;
    SET(p);
    SET(dim);
    SET(eps);
    SET(out);
    args.validate();
    return pack(F::normalize(input, opts));
)

NN(one_hot, 2,
    auto tensor = args.read<at::Tensor>(0, "tensor");
    auto num_classes = args.read<int64_t>(1, "num_classes", -1);
    args.validate();
    return pack(F::one_hot(tensor, num_classes));
)

NN(pad, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::PadFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::pad(input, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().pad())>>(1, "pad"));
    SET(mode);
    SET(value);
    args.validate();
    return pack(F::pad(input, opts));
)

NN(pairwise_distance, 3,
    auto x1 = args.read<at::Tensor>(0, "x1");
    auto x2 = args.read<at::Tensor>(1, "x2");
    using Options = F::PairwiseDistanceFuncOptions;
    if (auto given = args.options_object<Options>(2)) { args.validate(); return pack(F::pairwise_distance(x1, x2, *given)); }
    Options opts;
    SET(p);
    SET(eps);
    SET(keepdim);
    args.validate();
    return pack(F::pairwise_distance(x1, x2, opts));
)

NN(pdist, 2,
    auto input = args.read<at::Tensor>(0, "input");
    auto p = args.read<double>(1, "p", 2.0);
    args.validate();
    return pack(F::pdist(input, p));
)

NN(pixel_shuffle, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::PixelShuffleFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::pixel_shuffle(input, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().upscale_factor())>>(1, "upscale_factor"));
    args.validate();
    return pack(F::pixel_shuffle(input, opts));
)

NN(pixel_unshuffle, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::PixelUnshuffleFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::pixel_unshuffle(input, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().downscale_factor())>>(1, "downscale_factor"));
    args.validate();
    return pack(F::pixel_unshuffle(input, opts));
)

NN(poisson_nll_loss, 3,
    auto input = args.read<at::Tensor>(0, "input");
    auto target = args.read<at::Tensor>(1, "target");
    using Options = F::PoissonNLLLossFuncOptions;
    if (auto given = args.options_object<Options>(2)) { args.validate(); return pack(F::poisson_nll_loss(input, target, *given)); }
    Options opts;
    SET(log_input);
    SET(full);
    SET(eps);
    SET(reduction);
    args.validate();
    return pack(F::poisson_nll_loss(input, target, opts));
)

NN(prelu, 2,
    auto input = args.read<at::Tensor>(0, "input");
    auto weight = args.read<at::Tensor>(1, "weight");
    args.validate();
    return pack(F::prelu(input, weight));
)

NN(relu, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::ReLUFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::relu(input, *given)); }
    Options opts;
    SET(inplace);
    args.validate();
    return pack(F::relu(input, opts));
)

NN(relu6, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::ReLU6FuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::relu6(input, *given)); }
    Options opts;
    SET(inplace);
    args.validate();
    return pack(F::relu6(input, opts));
)

NN(rrelu, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::RReLUFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::rrelu(input, *given)); }
    Options opts;
    SET(lower);
    SET(upper);
    SET(training);
    SET(inplace);
    args.validate();
    return pack(F::rrelu(input, opts));
)

NN(selu, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::SELUFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::selu(input, *given)); }
    Options opts;
    SET(inplace);
    args.validate();
    return pack(F::selu(input, opts));
)

NN(silu, 1,
    auto input = args.read<at::Tensor>(0, "input");
    args.validate();
    return pack(F::silu(input));
)

NN(smooth_l1_loss, 3,
    auto input = args.read<at::Tensor>(0, "input");
    auto target = args.read<at::Tensor>(1, "target");
    using Options = F::SmoothL1LossFuncOptions;
    if (auto given = args.options_object<Options>(2)) { args.validate(); return pack(F::smooth_l1_loss(input, target, *given)); }
    Options opts;
    SET(reduction);
    SET(beta);
    args.validate();
    return pack(F::smooth_l1_loss(input, target, opts));
)

NN(soft_margin_loss, 3,
    auto input = args.read<at::Tensor>(0, "input");
    auto target = args.read<at::Tensor>(1, "target");
    using Options = F::SoftMarginLossFuncOptions;
    if (auto given = args.options_object<Options>(2)) { args.validate(); return pack(F::soft_margin_loss(input, target, *given)); }
    Options opts;
    SET(reduction);
    args.validate();
    return pack(F::soft_margin_loss(input, target, opts));
)

NN(softmax, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::SoftmaxFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::softmax(input, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().dim())>>(1, "dim"));
    SET(dtype);
    args.validate();
    return pack(F::softmax(input, opts));
)

NN(softmin, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::SoftminFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::softmin(input, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().dim())>>(1, "dim"));
    SET(dtype);
    args.validate();
    return pack(F::softmin(input, opts));
)

NN(softplus, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::SoftplusFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::softplus(input, *given)); }
    Options opts;
    SET(beta);
    SET(threshold);
    args.validate();
    return pack(F::softplus(input, opts));
)

NN(softshrink, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::SoftshrinkFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::softshrink(input, *given)); }
    Options opts;
    SET(lambda);
    args.validate();
    return pack(F::softshrink(input, opts));
)

NN(softsign, 1,
    auto input = args.read<at::Tensor>(0, "input");
    args.validate();
    return pack(F::softsign(input));
)

NN(tanhshrink, 1,
    auto input = args.read<at::Tensor>(0, "input");
    args.validate();
    return pack(F::tanhshrink(input));
)

NN(threshold, 3,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::ThresholdFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::threshold(input, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().threshold())>>(1, "threshold"), args.read<Field<decltype(std::declval<Options>().value())>>(2, "value"));
    SET(inplace);
    args.validate();
    return pack(F::threshold(input, opts));
)

NN(triplet_margin_loss, 4,
    auto anchor = args.read<at::Tensor>(0, "anchor");
    auto positive = args.read<at::Tensor>(1, "positive");
    auto negative = args.read<at::Tensor>(2, "negative");
    using Options = F::TripletMarginLossFuncOptions;
    if (auto given = args.options_object<Options>(3)) { args.validate(); return pack(F::triplet_margin_loss(anchor, positive, negative, *given)); }
    Options opts;
    SET(margin);
    SET(p);
    SET(eps);
    SET(swap);
    SET(reduction);
    args.validate();
    return pack(F::triplet_margin_loss(anchor, positive, negative, opts));
)

NN(triplet_margin_with_distance_loss, 4,
    auto anchor = args.read<at::Tensor>(0, "anchor");
    auto positive = args.read<at::Tensor>(1, "positive");
    auto negative = args.read<at::Tensor>(2, "negative");
    using Options = F::TripletMarginWithDistanceLossFuncOptions;
    if (auto given = args.options_object<Options>(3)) { args.validate(); return pack(F::triplet_margin_with_distance_loss(anchor, positive, negative, *given)); }
    Options opts;
    SET(distance_function);
    SET(margin);
    SET(swap);
    SET(reduction);
    args.validate();
    return pack(F::triplet_margin_with_distance_loss(anchor, positive, negative, opts));
)

NN(unfold, 2,
    auto input = args.read<at::Tensor>(0, "input");
    using Options = F::UnfoldFuncOptions;
    if (auto given = args.options_object<Options>(1)) { args.validate(); return pack(F::unfold(input, *given)); }
    Options opts(args.read<Field<decltype(std::declval<Options>().kernel_size())>>(1, "kernel_size"));
    SET(dilation);
    SET(padding);
    SET(stride);
    args.validate();
    return pack(F::unfold(input, opts));
)
