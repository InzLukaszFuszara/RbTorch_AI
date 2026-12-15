"""Collect valid ATen arguments from the OpInfo samples of PyTorch.

Runs every OpInfo sample of torch.testing (forward and, where differentiable, backward) under
a TorchDispatchMode and records the arguments of each ATen overload reached by the dispatcher.
tools/aten_verify.py turns the records into extra data variants, so declarations that reject
the synthetic inputs also get a valid call. Needs the PyTorch wheel matching LibTorch 2.8.0:

    python -B tools/aten_samples.py samples.json [PER_OVERLOAD]
"""
import json
import math
import sys
import warnings

import torch
from torch.testing._internal.common_methods_invocations import op_db
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

LIMIT = 256  # elements of one tensor
DTYPES = {torch.float64: "float64", torch.float32: "float32", torch.int64: "int64", torch.int32: "int32",
          torch.int16: "int16", torch.int8: "int8", torch.uint8: "uint8", torch.bool: "bool",
          torch.complex128: "complex128", torch.complex64: "complex64", torch.float16: "float16",
          torch.bfloat16: "bfloat16"}
LAYOUTS = {torch.strided: "strided"}
FORMATS = {torch.contiguous_format: "contiguous", torch.preserve_format: "preserve",
           torch.channels_last: "channels_last", torch.channels_last_3d: "channels_last_3d"}


class Unsupported(Exception):
    pass


def number(value):
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return value


def tensor(value):
    if value.layout != torch.strided or value.dtype not in DTYPES or value.numel() > LIMIT \
            or value.device.type != "cpu" or value.is_neg() or value.is_conj() or value.names.count(None) != value.dim():
        raise Unsupported("tensor")
    data = value.detach().contiguous()
    data = torch.view_as_real(data) if data.is_complex() else data
    values = [number(float(v)) for v in data.to(torch.float64).reshape(-1).tolist()]
    return {"t": "v", "dtype": DTYPES[value.dtype], "shape": list(value.shape), "values": values}


def scalar(value):
    if isinstance(value, bool):
        return {"s": "b", "v": int(value)}
    if isinstance(value, int):
        return {"s": "i", "v": value}
    if isinstance(value, float):
        return {"s": "d", "v": number(value)}
    raise Unsupported("scalar")


def special(value):
    """Values whose schema type is a plain int in Python (ScalarType, Layout, MemoryFormat)."""
    if isinstance(value, torch.dtype):
        return {"dtype": DTYPES[value]}
    if isinstance(value, torch.layout) and value in LAYOUTS:
        return {"layout": LAYOUTS[value]}
    if isinstance(value, torch.memory_format) and value in FORMATS:
        return {"memory_format": FORMATS[value]}
    if isinstance(value, torch.device):
        return {"device": str(value)}
    if isinstance(value, torch.Generator):
        return {"generator": 7}
    raise Unsupported(type(value).__name__)


def convert(value, kind):
    """JSON value of one schema argument; kind is the schema type without Optional."""
    if value is None:
        return None
    if isinstance(value, (torch.dtype, torch.layout, torch.memory_format, torch.device, torch.Generator)):
        return special(value)
    if kind == "Tensor":
        return tensor(value)
    if kind in ("Tensor[]", "Tensor?[]"):
        return [None if v is None else tensor(v) for v in value]
    if kind in ("int", "SymInt", "float", "bool", "str"):
        if isinstance(value, torch.Tensor):
            raise Unsupported("tensor as number")
        return number(value) if isinstance(value, float) else value
    if kind in ("int[]", "SymInt[]", "float[]", "bool[]"):
        return [int(v) if kind != "float[]" else v for v in value] if not isinstance(value, int) else [value]
    if kind == "Scalar":
        return scalar(value)
    if kind == "Scalar[]":
        return [scalar(v) for v in value]
    raise Unsupported(kind)


def kind_of(argument):
    text = str(argument.type)
    if text.startswith("Optional[") and text != "Optional[Tensor]":
        text = text[len("Optional["):-1]
    elif text == "Optional[Tensor]":
        text = "Tensor"
    return {"List[int]": "int[]", "List[SymInt]": "SymInt[]", "List[float]": "float[]", "List[Tensor]": "Tensor[]",
            "List[bool]": "bool[]", "List[Scalar]": "Scalar[]", "List[number]": "Scalar[]",
            "List[Optional[Tensor]]": "Tensor?[]", "number": "Scalar"}.get(text, text)


def record(func, args, kwargs, results):
    schema = func._schema
    values = {}
    for index, argument in enumerate(schema.arguments):
        if index < len(args):
            given = args[index]
        elif argument.name in kwargs:
            given = kwargs[argument.name]
        elif argument.has_default_value():
            given = argument.default_value
        else:
            raise Unsupported("missing")
        values[argument.name] = convert(given, kind_of(argument))
    flat = [r for r in tree_flatten(results)[0] if isinstance(r, torch.Tensor)]
    values["__results__"] = [DTYPES.get(r.dtype) for r in flat]
    return values


class Recorder(TorchDispatchMode):
    def __init__(self, store, per_overload):
        super().__init__()
        self.store = store
        self.per_overload = per_overload

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        self.keep(func, args, kwargs, result)
        return result

    def keep(self, func, args, kwargs, result):
        name = func._schema.name + ("." + func._schema.overload_name if func._schema.overload_name else "")
        bucket = self.store.setdefault(name, [])
        if len(bucket) >= self.per_overload:
            return
        try:
            entry = record(func, args, kwargs, result)
        except Exception:  # unsupported value or tensor too large
            return
        key = json.dumps(entry, sort_keys=True)
        if all(json.dumps(e, sort_keys=True) != key for e in bucket):
            bucket.append(entry)


def dtype_for(op):
    supported = op.supported_dtypes("cpu")
    for dtype in (torch.float64, torch.int64, torch.complex128, torch.float32, torch.bool):
        if dtype in supported:
            return dtype
    return None


def backward(result):
    flat = [r for r in tree_flatten(result)[0] if isinstance(r, torch.Tensor) and r.requires_grad]
    if flat:
        total = sum((r.real if r.is_complex() else r).sum() for r in flat if r.dtype.is_floating_point or r.is_complex())
        if isinstance(total, torch.Tensor):
            total.backward()


def collect(store, per_overload, samples=20):
    for op in op_db:
        dtype = dtype_for(op)
        if dtype is None:
            continue
        grad = op.supports_autograd and (dtype.is_floating_point or dtype.is_complex)
        torch.manual_seed(0)
        try:
            inputs = list(op.sample_inputs("cpu", dtype, requires_grad=grad))[:samples]
        except Exception:
            continue
        for sample in inputs:
            torch.manual_seed(0)
            try:
                with Recorder(store, per_overload):
                    result = op(sample.input, *sample.args, **sample.kwargs)
                    if grad:
                        backward(result)
            except Exception:
                continue


def collect_modules(store, per_overload, samples=8):
    from torch.testing._internal.common_modules import module_db
    for info in module_db:
        torch.manual_seed(0)
        try:
            inputs = list(info.module_inputs_func(info, device="cpu", dtype=torch.float64, requires_grad=True,
                                                  training=True))[:samples]
        except Exception:
            continue
        for item in inputs:
            if item.forward_input is None:
                continue
            torch.manual_seed(0)
            try:
                module = info.module_cls(*item.constructor_input.args, **item.constructor_input.kwargs).double()
                with Recorder(store, per_overload):
                    result = module(*item.forward_input.args, **item.forward_input.kwargs)
                    backward(result)
            except Exception:
                continue


def manual_calls(c):
    """Valid calls for declarations that OpInfo does not reach or that reject the synthetic inputs.

    c(overload, *args, **kwargs) records the call itself, so composite overloads (decomposed before
    they reach the dispatch mode) also get a sample.
    """
    a = torch.ops.aten
    x4 = torch.arange(1, 33, dtype=torch.float64).reshape(1, 2, 4, 4) / 8
    x5 = torch.arange(1, 65, dtype=torch.float64).reshape(1, 2, 2, 4, 4) / 8
    x3 = torch.arange(1, 17, dtype=torch.float64).reshape(1, 2, 8) / 8
    m = torch.arange(1, 7, dtype=torch.float64).reshape(2, 3) / 4
    v = torch.arange(1, 4, dtype=torch.float64) / 2
    long = torch.tensor([0, 2, 1, 3])
    f32 = x4.float()
    theta = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], dtype=torch.float64)
    theta3 = torch.tensor([[[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0]]], dtype=torch.float64)
    grid = a.affine_grid_generator(theta, [1, 2, 3, 3], False)
    grid3 = a.affine_grid_generator(theta3, [1, 2, 2, 3, 3], False)
    calls = [
        lambda: c(a.upsample_bilinear2d, x4, [6, 6], False, None, None),
        lambda: c(a.upsample_bilinear2d.vec, x4, [6, 6], False, None),
        lambda: c(a.upsample_nearest2d, x4, [6, 6]),
        lambda: c(a.upsample_nearest2d.vec, x4, [6, 6], None),
        lambda: c(a.upsample_nearest1d, x3, [12]),
        lambda: c(a.upsample_nearest1d.vec, x3, [12], None),
        lambda: c(a.upsample_linear1d, x3, [12], False),
        lambda: c(a.upsample_linear1d.vec, x3, [12], False, None),
        lambda: c(a.upsample_bicubic2d, x4, [6, 6], False),
        lambda: c(a.upsample_bicubic2d.vec, x4, [6, 6], False, None),
        lambda: c(a.upsample_nearest3d, x5, [3, 6, 6]),
        lambda: c(a.upsample_nearest3d.vec, x5, [3, 6, 6], None),
        lambda: c(a.upsample_trilinear3d, x5, [3, 6, 6], False),
        lambda: c(a.upsample_trilinear3d.vec, x5, [3, 6, 6], False, None),
        lambda: c(a._upsample_bicubic2d_aa, x4, [6, 6], False),
        lambda: c(a._upsample_bicubic2d_aa.vec, x4, [6, 6], False, None),
        lambda: c(a._upsample_bilinear2d_aa, x4, [6, 6], False),
        lambda: c(a._upsample_bilinear2d_aa.vec, x4, [6, 6], False, None),
        lambda: c(a._upsample_nearest_exact1d, x3, [12]),
        lambda: c(a._upsample_nearest_exact1d.vec, x3, [12], None),
        lambda: c(a._upsample_nearest_exact2d, x4, [6, 6]),
        lambda: c(a._upsample_nearest_exact2d.vec, x4, [6, 6], None),
        lambda: c(a._upsample_nearest_exact3d, x5, [3, 6, 6]),
        lambda: c(a._upsample_nearest_exact3d.vec, x5, [3, 6, 6], None),
        lambda: c(a._upsample_bicubic2d_aa_backward, torch.ones(1, 2, 6, 6, dtype=torch.float64), [6, 6],
                                                  [1, 2, 4, 4], False),
        lambda: c(a._upsample_bilinear2d_aa_backward, torch.ones(1, 2, 6, 6, dtype=torch.float64), [6, 6],
                                                   [1, 2, 4, 4], False),
        lambda: c(a.affine_grid_generator, theta, [1, 2, 3, 3], False),
        lambda: c(a.affine_grid_generator_backward, torch.ones(1, 3, 3, 2, dtype=torch.float64), [1, 2, 3, 3], False),
        lambda: c(a.grid_sampler, x4, grid, 0, 0, False),
        lambda: c(a.grid_sampler_2d, x4, grid, 0, 0, False),
        lambda: c(a._grid_sampler_2d_cpu_fallback, f32, grid.float(), 0, 0, False),
        lambda: c(a._grid_sampler_2d_cpu_fallback_backward, torch.ones(1, 2, 3, 3), f32, grid.float(), 0, 0, False),
        lambda: c(a.grid_sampler_3d, x5, grid3, 0, 0, False),
        lambda: c(a.grid_sampler_3d_backward, torch.ones(1, 2, 2, 3, 3, dtype=torch.float64), x5, grid3, 0, 0, False,
                                           [True, True]),
        lambda: c(a.nll_loss2d, torch.log_softmax(x4, 1), torch.zeros(1, 4, 4, dtype=torch.long)),
        lambda: c(a.nll_loss2d_forward, torch.log_softmax(x4, 1), torch.zeros(1, 4, 4, dtype=torch.long), None, 1,
                                     -100),
        lambda: c(a.reflection_pad3d_backward, torch.ones(1, 2, 4, 6, 6, dtype=torch.float64), x5, [1, 1, 1, 1, 1, 1]),
        lambda: c(a.replication_pad3d_backward, torch.ones(1, 2, 4, 6, 6, dtype=torch.float64), x5, [1, 1, 1, 1, 1, 1]),
        lambda: c(a._slow_conv2d_backward.output_mask, torch.ones(1, 3, 3, 3, dtype=torch.float64), x4,
                                                    torch.ones(3, 2, 2, 2, dtype=torch.float64), [2, 2], [1, 1],
                                                    [0, 0], [True, True, True]),
        lambda: c(a._embedding_bag_forward_only, torch.ones(5, 3, dtype=torch.float64), long, torch.tensor([0, 2])),
        lambda: c(a._embedding_bag, torch.ones(5, 3, dtype=torch.float64), long, torch.tensor([0, 2])),
        lambda: c(a.embedding_backward, torch.ones(4, 3, dtype=torch.float64), long, 5, -1, False, False),
        lambda: c(a.fft_rfft, v), lambda: c(a.fft_rfft2, m), lambda: c(a.fft_rfftn, m),
        lambda: c(a.fft_ihfft, v), lambda: c(a.fft_ihfft2, m), lambda: c(a.fft_ihfftn, m),
        lambda: c(a.narrow.Tensor, m, 1, torch.tensor(1), 2),
        lambda: c(a._ctc_loss, torch.log_softmax(torch.arange(30, dtype=torch.float64).reshape(5, 1, 6) / 9, 2),
                            torch.tensor([[1, 2]]), [5], [2]),
        lambda: c(a.ctc_loss.IntList, torch.log_softmax(torch.arange(30, dtype=torch.float64).reshape(5, 1, 6) / 9, 2),
                                   torch.tensor([[1, 2]]), [5], [2]),
        lambda: c(a.linalg_matrix_norm, m, 2.0, [0, 1]),
        lambda: c(a.linalg_matrix_norm.str_ord, m, "fro", [0, 1]),
        lambda: c(a.nuclear_norm, m), lambda: c(a.nuclear_norm.dim, m, [0, 1]),
        lambda: c(a.lu_solve, torch.eye(3, dtype=torch.float64), torch.eye(3, dtype=torch.float64),
                           torch.tensor([1, 2, 3], dtype=torch.int32)),
        lambda: c(a.orgqr, torch.eye(3, dtype=torch.float64), torch.tensor([0.5, 0.2], dtype=torch.float64)),
        lambda: c(a.where.self, m > 0.6, m, -m), lambda: c(a.where.ScalarOther, m > 0.6, m, 0.0),
        lambda: c(a.where.ScalarSelf, m > 0.6, 0.0, m), lambda: c(a.where.Scalar, m > 0.6, 1.0, 0.0),
        lambda: c(a.where, m > 0.6),
        lambda: c(a.stft, torch.arange(16, dtype=torch.float64), 4, 2, 4, None, False, None, True),
        lambda: c(a.stft.center, torch.arange(16, dtype=torch.float64), 4, 2, 4, None, True, "reflect", False, None,
                              True),
        lambda: c(a.istft, torch.stft(torch.arange(16, dtype=torch.float64), 4, 2, 4, return_complex=True), 4, 2, 4,
                        torch.ones(4, dtype=torch.float64)),
        lambda: c(a.isin.Tensor_Tensor, long, torch.tensor([1, 2])),
        lambda: c(a.isin.Tensor_Scalar, long, 2), lambda: c(a.isin.Scalar_Tensor, 2, long),
        lambda: c(a.isinf, m), lambda: c(a.isposinf, m), lambda: c(a.isneginf, m), lambda: c(a.signbit, m),
        lambda: c(a.bucketize.Tensor, m, torch.tensor([0.5, 1.0], dtype=torch.float64)),
        lambda: c(a.bucketize.Scalar, 0.7, torch.tensor([0.5, 1.0], dtype=torch.float64)),
        lambda: c(a.searchsorted.Tensor, torch.tensor([0.5, 1.0], dtype=torch.float64), m.reshape(-1)),
        lambda: c(a.searchsorted.Scalar, torch.tensor([0.5, 1.0], dtype=torch.float64), 0.7),
        lambda: c(a.linalg_inv_ex, torch.eye(3, dtype=torch.float64) * 2),
        lambda: c(a.linalg_ldl_factor, torch.eye(3, dtype=torch.float64) * 2),
        lambda: c(a.linalg_ldl_factor_ex, torch.eye(3, dtype=torch.float64) * 2),
        lambda: c(a.linalg_lu_factor, torch.eye(3, dtype=torch.float64) * 2),
        lambda: c(a.linalg_lu_factor_ex, torch.eye(3, dtype=torch.float64) * 2),
        lambda: c(a.linalg_solve_ex, torch.eye(3, dtype=torch.float64) * 2, v),
        lambda: c(a.linalg_eigvals, torch.eye(3, dtype=torch.float64) * 2),
        lambda: c(a.linalg_cholesky_ex, torch.eye(3, dtype=torch.float64) * 2),
        lambda: c(a.linalg_cond, torch.eye(3, dtype=torch.float64) * 2),
        lambda: c(a.linalg_cond.p_str, torch.eye(3, dtype=torch.float64) * 2, "fro"),
        lambda: c(a.native_dropout, m, 0.5, True),
        lambda: c(a.trace_backward, torch.tensor(1.0, dtype=torch.float64), [3, 3]),
        lambda: c(a.randint_like, m, 5), lambda: c(a.randint_like.low_dtype, m, 1, 5),
        lambda: c(a.randint_like.Tensor, m, torch.tensor(5)),
        lambda: c(a.one_hot, long, 5),
        lambda: c(a.tensor_split.tensor_indices_or_sections, m, torch.tensor([1]), 1),
        lambda: c(a.view_as_complex_copy, torch.ones(2, 2, dtype=torch.float64)),
        lambda: c(a.view_as_real_copy, torch.ones(2, dtype=torch.complex128)),
        lambda: c(a.pad, x4, [1, 1, 1, 1]), lambda: c(a._pad_enum, x4, [1, 1, 1, 1], 0),
        lambda: c(a.constant_pad_nd, m, [1, 1]),
        lambda: c(a.glu_jvp, torch.ones(2, 4, dtype=torch.float64), torch.ones(2, 8, dtype=torch.float64),
                          torch.ones(2, 8, dtype=torch.float64), 1),
        lambda: c(a.glu_backward_jvp, torch.ones(2, 8, dtype=torch.float64), torch.ones(2, 4, dtype=torch.float64),
                                   torch.ones(2, 8, dtype=torch.float64), torch.ones(2, 4, dtype=torch.float64),
                                   torch.ones(2, 8, dtype=torch.float64), 1),
        lambda: c(a.unflatten_dense_tensors, torch.arange(5, dtype=torch.float64), [m.reshape(-1)[:2], v]),
        lambda: c(a.cross_entropy_loss, m, torch.tensor([0, 2])),
        lambda: c(a.cosine_embedding_loss, m, m.flip(0), torch.tensor([1.0, -1.0], dtype=torch.float64)),
        lambda: c(a.embedding_bag, torch.ones(5, 3, dtype=torch.float64), long, torch.tensor([0, 2])),
        lambda: c(a.embedding_bag.padding_idx, torch.ones(5, 3, dtype=torch.float64), long, torch.tensor([0, 2]), False,
                                            0, False, None, False, None),
        lambda: c(a.histogramdd, m, [2, 2, 2]),
        lambda: c(a._histogramdd_bin_edges, m, [2, 2, 2]),
        lambda: c(a.gradient.scalarint, v),
        lambda: c(a.pad_sequence, [v, v[:2]], False, 0.0, "right"),
        lambda: c(a.scatter.reduce, m, 1, torch.tensor([[0, 1, 2], [2, 1, 0]]), m, reduce="add"),
        lambda: c(a.scatter.value_reduce, m, 1, torch.tensor([[0, 1, 2], [2, 1, 0]]), 2.0, reduce="multiply"),
        lambda: c(a.index_reduce, m, 1, torch.tensor([0, 2, 1]), m, "prod"),
        lambda: c(a.instance_norm, x4, None, None, None, None, True, 0.1, 1e-5, False),
        lambda: c(a.batch_norm, x4, None, None, None, None, True, 0.1, 1e-5, False),
        lambda: c(a._batch_norm_impl_index, x4, None, None, None, None, True, 0.1, 1e-5, False),
        lambda: c(a._native_batch_norm_legit_no_training, x4, None, None, torch.zeros(2, dtype=torch.float64),
                                                       torch.ones(2, dtype=torch.float64), 0.1, 1e-5),
        lambda: c(a._batch_norm_no_update, x4, None, None, torch.zeros(2, dtype=torch.float64),
                                        torch.ones(2, dtype=torch.float64), 0.1, 1e-5),
        lambda: c(a._batch_norm_with_update, x4, None, None, torch.zeros(2, dtype=torch.float64),
                                          torch.ones(2, dtype=torch.float64), 0.1, 1e-5),
        lambda: c(a._batch_norm_with_update_functional, x4, None, None, torch.zeros(2, dtype=torch.float64),
                                                     torch.ones(2, dtype=torch.float64), 0.1, 1e-5),
        lambda: c(a._native_batch_norm_legit_functional, x4, None, None, torch.zeros(2, dtype=torch.float64),
                                                      torch.ones(2, dtype=torch.float64), True, 0.1, 1e-5),
        lambda: c(a.batch_norm_update_stats, x4, torch.zeros(2, dtype=torch.float64), torch.ones(2, dtype=torch.float64),
                                          0.1),
        lambda: c(a._int_mm, torch.ones(17, 8, dtype=torch.int8), torch.ones(8, 8, dtype=torch.int8)),
        lambda: c(a._compute_linear_combination, m, torch.ones(2, 2, dtype=torch.float64)),
        lambda: c(a._is_all_true, m > 0), lambda: c(a._is_any_true, m > 0),
        lambda: c(a._amp_foreach_non_finite_check_and_unscale_, [m.float()], torch.zeros(1), torch.ones(1)),
        lambda: c(a._amp_update_scale_, torch.ones(1), torch.zeros(1, dtype=torch.int32), torch.zeros(1), 2.0, 0.5, 2),
        lambda: c(a._foreach_addcdiv.ScalarList, [m, m], [m, m], [m + 1, m + 1], [0.5, 2.0]),
        lambda: c(a._foreach_addcmul.ScalarList, [m, m], [m, m], [m, m], [0.5, 2.0]),
        lambda: c(a._foreach_addcdiv.Tensor, [m, m], [m, m], [m + 1, m + 1], torch.tensor([0.5, 2.0], dtype=torch.float64)),
        lambda: c(a._foreach_addcmul.Tensor, [m, m], [m, m], [m, m], torch.tensor([0.5, 2.0], dtype=torch.float64)),
        lambda: c(a._fused_adam_, [m.clone()], [m.clone()], [m.clone()], [m.clone()], [], [torch.tensor(1.0)],
                               lr=0.1, beta1=0.9, beta2=0.99, weight_decay=0.0, eps=1e-8, amsgrad=False,
                               maximize=False),
        lambda: c(a._fused_adamw_, [m.clone()], [m.clone()], [m.clone()], [m.clone()], [], [torch.tensor(1.0)],
                                lr=0.1, beta1=0.9, beta2=0.99, weight_decay=0.0, eps=1e-8, amsgrad=False,
                                maximize=False),
        lambda: c(a._fused_adam, [m], [m], [m], [m], [], [torch.tensor(1.0)], lr=0.1, beta1=0.9, beta2=0.99,
                              weight_decay=0.0, eps=1e-8, amsgrad=False, maximize=False),
        lambda: c(a._fused_adamw, [m], [m], [m], [m], [], [torch.tensor(1.0)], lr=0.1, beta1=0.9, beta2=0.99,
                               weight_decay=0.0, eps=1e-8, amsgrad=False, maximize=False),
        lambda: c(a.quantize_per_tensor_dynamic, f32, torch.quint8, False),
        lambda: c(a._saturate_weight_to_fp16, f32),
        lambda: c(a.choose_qparams_optimized, f32.reshape(-1), 32, 10, 0.1, 8),
        lambda: c(a.fbgemm_linear_fp16_weight, f32.reshape(4, 8), a.fbgemm_pack_gemm_matrix_fp16(f32.reshape(4, 8)),
                                            torch.zeros(4)),
        lambda: c(a.fbgemm_pack_gemm_matrix_fp16, f32.reshape(4, 8)),
        lambda: c(a._sobol_engine_initialize_state_, torch.zeros(2, 30, dtype=torch.long), 2),
        lambda: c(a._reshape_from_tensor, m, torch.tensor([3, 2])),
        lambda: c(a._spdiags, torch.ones(2, 3, dtype=torch.float64), torch.tensor([0, 1]), [3, 3]),
        lambda: c(a._native_multi_head_attention, torch.ones(1, 2, 4, dtype=torch.float64),
                                               torch.ones(1, 2, 4, dtype=torch.float64),
                                               torch.ones(1, 2, 4, dtype=torch.float64), 4, 2,
                                               torch.ones(12, 4, dtype=torch.float64) / 4,
                                               torch.zeros(12, dtype=torch.float64),
                                               torch.ones(4, 4, dtype=torch.float64) / 4,
                                               torch.zeros(4, dtype=torch.float64)),
        lambda: c(a._transform_bias_rescale_qkv, torch.ones(1, 2, 12, dtype=torch.float64),
                                              torch.zeros(12, dtype=torch.float64), 2),
        lambda: c(a._pack_padded_sequence, torch.ones(3, 2, 2, dtype=torch.float64), torch.tensor([3, 2]), False),
        lambda: c(a._pad_packed_sequence, torch.ones(5, 2, dtype=torch.float64), torch.tensor([2, 2, 1]), False, 0.0,
                                       3),
        lambda: c(a._pack_padded_sequence_backward, torch.ones(5, 2, dtype=torch.float64), [3, 2, 2],
                                                 torch.tensor([2, 2, 1]), False),
        lambda: c(a.lstm.input, torch.ones(3, 1, 2, dtype=torch.float64),
                             [torch.zeros(1, 1, 2, dtype=torch.float64), torch.zeros(1, 1, 2, dtype=torch.float64)],
                             [torch.ones(8, 2, dtype=torch.float64) / 4, torch.ones(8, 2, dtype=torch.float64) / 4],
                             False, 1, 0.0, False, False, False),
        lambda: c(a.gru.input, torch.ones(3, 1, 2, dtype=torch.float64), torch.zeros(1, 1, 2, dtype=torch.float64),
                            [torch.ones(6, 2, dtype=torch.float64) / 4, torch.ones(6, 2, dtype=torch.float64) / 4],
                            False, 1, 0.0, False, False, False),
        lambda: c(a.rnn_tanh.input, torch.ones(3, 1, 2, dtype=torch.float64), torch.zeros(1, 1, 2, dtype=torch.float64),
                                 [torch.ones(2, 2, dtype=torch.float64) / 4, torch.ones(2, 2, dtype=torch.float64) / 4],
                                 False, 1, 0.0, False, False, False),
        lambda: c(a.rnn_relu.input, torch.ones(3, 1, 2, dtype=torch.float64), torch.zeros(1, 1, 2, dtype=torch.float64),
                                 [torch.ones(2, 2, dtype=torch.float64) / 4, torch.ones(2, 2, dtype=torch.float64) / 4],
                                 False, 1, 0.0, False, False, False),
        lambda: c(a.lstm_cell, torch.ones(1, 2, dtype=torch.float64),
                            [torch.zeros(1, 2, dtype=torch.float64), torch.zeros(1, 2, dtype=torch.float64)],
                            torch.ones(8, 2, dtype=torch.float64) / 4, torch.ones(8, 2, dtype=torch.float64) / 4),
        lambda: c(a.addmv_, v.clone(), torch.ones(3, 3, dtype=torch.float64), v),
        lambda: c(a.addr_, torch.ones(3, 3, dtype=torch.float64), v, v),
        lambda: c(a.addbmm_, torch.ones(2, 2, dtype=torch.float64), torch.ones(3, 2, 4, dtype=torch.float64),
                          torch.ones(3, 4, 2, dtype=torch.float64)),
        lambda: c(a._weight_norm_interface, torch.ones(3, 2, dtype=torch.float64), torch.ones(3, 1, dtype=torch.float64)),
        lambda: c(a.dequantize.self, torch.quantize_per_tensor(f32.reshape(-1)[:4], 0.1, 0, torch.quint8)),
        lambda: c(a.unflatten.int, m, 1, [3, 1]),
        lambda: c(a.diagonal.default, m),
        lambda: c(a._test_ambiguous_defaults.a, torch.ones(1), 1, 1),
        lambda: c(a._test_string_default, torch.ones(1)),
    ]
    for call in calls:
        try:
            call()
        except Exception as error:  # report calls that are no longer valid
            print("manual call failed:", call.__code__.co_firstlineno, str(error)[:120], file=sys.stderr)


def collect_manual(store, per_overload):
    recorder = Recorder(store, per_overload)

    def direct(op, *args, **kwargs):
        if isinstance(op, torch._ops.OpOverloadPacket) and "default" in op.overloads():
            op = op.default
        result = op(*args, **kwargs)
        if isinstance(op, torch._ops.OpOverload):
            recorder.keep(op, args, kwargs, result)
        return result

    with recorder:
        manual_calls(direct)


def main():
    warnings.simplefilter("ignore")
    torch.set_num_threads(1)
    store = {}
    per_overload = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    collect(store, per_overload)
    collect_modules(store, per_overload)
    collect_manual(store, per_overload)
    with open(sys.argv[1], "w", encoding="utf-8") as stream:
        json.dump(store, stream)
    print(len(store), "overloads", sum(map(len, store.values())), "samples")


if __name__ == "__main__":
    main()
