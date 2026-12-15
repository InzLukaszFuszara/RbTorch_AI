# frozen_string_literal: true

require 'stringio'

# Wyrażenia Ruby dla wierszy tools/aten_rest_reference.cpp (ósma i dziewiąta partia 1.4).
module AtenRestCases
  T = RbTorchAI
  A = T::ATen
  X = -> { T.arange(6, dtype: :float64).reshape([2, 3]) }
  FLAT = lambda do |tensor|
    flat = tensor.contiguous.to(dtype: :float64).reshape([-1])
    (0...flat.numel).map { |i| flat.select(0, i).item }
  end
  DOUBLE = -> { T::TensorOptions.new.dtype(:float64) }
  LONG = ->(values) { A.tensor_of(:int64, values) }
  CASES = {
    'tensor_float' => -> { A.tensor_of(:float, [1.5, 2.5]).then { |t| [FLAT.call(t), t.dtype] } },
    'tensor_int16_scalar' => -> { A.tensor_of(:int16, 7).then { |t| [t.dim, t.item, t.dtype] } },
    'tensor_uint8_options' => -> { FLAT.call(A.tensor_of(:uint8, [1, 2, 250], DOUBLE.call)) },
    'tensor_complex_real' => -> { FLAT.call(T.real(A.tensor_of(:complex_double, [Complex(1, 2)]))) },
    'compound_ops' => lambda {
      t = T.arange(4, dtype: :float64)
      t.add!(1).mul!(2).sub!(T.ones([4], dtype: :float64)).div!(2)
      FLAT.call(t)
    },
    'bit_ops' => lambda {
      b = LONG.call([3, 1])
      [LONG.call([6, 5]).bit_and!(b), LONG.call([6, 5]).bit_or!(b), LONG.call([6, 5]).bit_xor!(b)].map(&FLAT)
    },
    'assign_values' => -> { X.call.tap { |x| x.narrow(0, 0, 1).assign_values(5) }.then(&FLAT) },
    'assign_handle' => -> { T::Tensor.new.assign(X.call).sum.item },
    'accessor' => lambda {
      x = X.call
      a = x.accessor(:float64, 2)
      a[1][2] = 9
      [a[1][2], a.sizes, a.strides, x.sum.item]
    },
    'packed_transpose' => -> { X.call.packed_accessor32(:float64, 2).transpose(0, 1)[2][1] },
    'tensor_maker_strided' => lambda {
      FLAT.call(T.for_blob([1, 2, 3, 4, 5, 6], [2, 2]).strides([1, 2]).storage_offset(1)
                 .options(DOUBLE.call).make_tensor)
    },
    'torch_from_blob' => lambda {
      T.from_blob([1, 2, 3, 4, 5, 6], [3], DOUBLE.call.requires_grad(true))
       .then { |t| [FLAT.call(t.detach), t.requires_grad] }
    },
    'torch_sparse_coo' => lambda {
      s = T.sparse_coo_tensor(LONG.call([0, 2]).reshape([1, 2]), A.tensor_of(:float, [1, 2]), [3], requires_grad: true)
      [FLAT.call(s.to_dense.detach), s.requires_grad]
    },
    'torch_zerotensor' => lambda {
      T._efficientzerotensor([2], dtype: :float32, requires_grad: true).then { |z| [z.requires_grad, z._is_zerotensor] }
    },
    'torch_quantized' => lambda {
      T._empty_affine_quantized([2], dtype: :quint8, scale: 0.1, zero_point: 0).then { |q| [q.q_scale, q.q_zero_point] }
    },
    'torch_to_copy' => lambda {
      T._to_copy(X.call, dtype: :float32, requires_grad: true).then do |c|
        [c.dtype, c.requires_grad]
      end
    },
    'expand' => lambda {
      [T.expand_inplace(T.ones([2, 3]), T.ones([3])).sizes,
       T.expand_outplace(T.ones([2, 1]), T.ones([3]))[0].sizes,
       T.expand_size(T.ones([3]), [2, 3]).sizes]
    },
    'range' => -> { A::Range.new(0, 10).then { |r| [r.to_s, (r / 3).to_s] } },
    'tensor_text' => -> { A.tensor_of(:double, [1, 2]).to_s },
    'print' => -> { StringIO.new.tap { |io| T.print(io, A.tensor_of(:double, [1, 2]), 80) }.string },
    'symint' => lambda {
      [T::Symint.sizes(X.call), T::Symint.numel(X.call), T::Symint.size(X.call, 1), T::Symint.strides(X.call)]
    },
    'check_intlist' => -> { T.check_intlist([3], 'x', 1, 2) },
    'wrap_dims' => lambda {
      dims = [-1, 0]
      more = [-1, -3]
      raw = [-2, 1]
      T.wrap_all_dims(dims, 2)
      T.maybe_wrap_dims(more, 3)
      T.maybe_wrap_dims_n(raw, 2, 2)
      [dims, more, raw]
    },
    'parallel' => lambda {
      sum = 0
      T.parallel_for(0, 100, 10) { |b, e| sum += (b...e).sum }
      [sum, T.parallel_reduce(0, 100, 10, 0, ->(b, e, acc) { acc + (b...e).sum }, ->(x, y) { x + y })]
    },
    'mt19937' => -> { T::Generator.new(42).get(T::CPUGeneratorImpl).engine.call },
    'undefined_generator' => -> { T::Generator.new(nil).defined },
    'expand_geometry' => lambda {
      T.infer_expand_geometry_dimvector([3, 1], [1, 1], [2, 3, 4]).then { |g| [g.sizes, g.strides] }
    },
    'sum_to' => -> { FLAT.call(T._sum_to(T.ones([2, 3], dtype: :float64), [3])) }
  }.freeze
end
