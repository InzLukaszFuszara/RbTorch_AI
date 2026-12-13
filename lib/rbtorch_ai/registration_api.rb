# frozen_string_literal: true

# Deklaracje RDoc bindingów C++ i dynamicznych metod Stable.
# rubocop:disable Lint/EmptyClass
# Rejestracja i operacje LibTorch.
module RbTorchAI
  # Interfejs Library w LibTorch.
  class Library
    ##
    # :singleton-method: new
    #
    #   new(kind, namespace, key = nil)
    #
    # Odpowiednik torch::Library::Library.

    ##
    # :method: _resolve
    #
    #   _resolve(name)
    #
    # Odpowiednik torch::Library::_resolve.

    ##
    # :method: class_
    #
    #   class_(name)
    #
    # Odpowiednik torch::Library::class_.

    ##
    # :method: impl_abstract_pystub
    #
    #   impl_abstract_pystub(name, context = '')
    #
    # Odpowiednik torch::Library::impl_abstract_pystub.

    ##
    # :method: assign
    #
    #   assign(other)
    #
    # Odpowiednik torch::Library::operator=.

    ##
    # :method: reset
    #
    #   reset
    #
    # Odpowiednik torch::Library::reset.

    ##
    # :method: set_python_module
    #
    #   set_python_module(name, context = '')
    #
    # Odpowiednik torch::Library::set_python_module.

    ##
    # :method: close
    #
    #   close
    #
    # Odpowiednik torch::Library::~Library.
  end

  # Interfejs OrderedDict w LibTorch.
  class OrderedDict
    ##
    # :singleton-method: new
    #
    #   new(description = 'Key')
    #
    # Odpowiednik torch::OrderedDict::OrderedDict.

    ##
    # :method: clear
    #
    #   clear
    #
    # Odpowiednik torch::OrderedDict::clear.

    ##
    # :method: contains
    #
    #   contains(key)
    #
    # Odpowiednik torch::OrderedDict::contains.

    ##
    # :method: erase
    #
    #   erase(key)
    #
    # Odpowiednik torch::OrderedDict::erase.

    ##
    # :method: find
    #
    #   find(key)
    #
    # Odpowiednik torch::OrderedDict::find.

    ##
    # :method: insert
    #
    #   insert(key, value)
    #
    # Odpowiednik torch::OrderedDict::insert.

    ##
    # :method: is_empty
    #
    #   is_empty
    #
    # Odpowiednik torch::OrderedDict::is_empty.

    ##
    # :method: key_description
    #
    #   key_description
    #
    # Odpowiednik torch::OrderedDict::key_description.

    ##
    # :method: assign
    #
    #   assign(other)
    #
    # Odpowiednik torch::OrderedDict::operator=.

    ##
    # :method: pairs
    #
    #   pairs
    #
    # Odpowiednik torch::OrderedDict::pairs.

    ##
    # :method: reserve
    #
    #   reserve(capacity)
    #
    # Odpowiednik torch::OrderedDict::reserve.

    ##
    # :method: size
    #
    #   size
    #
    # Odpowiednik torch::OrderedDict::size.

    ##
    # :method: update
    #
    #   update(other)
    #
    # Odpowiednik torch::OrderedDict::update.

    ##
    # :method: close
    #
    #   close
    #
    # Odpowiednik torch::OrderedDict::~OrderedDict.
  end

  # Interfejs Class_ w LibTorch.
  class Class_ # rubocop:disable Naming/ClassAndModuleCamelCase
    ##
    # :singleton-method: new
    #
    #   new(namespace, name)
    #
    # Odpowiednik torch::class_::class_.

    ##
    # :method: def_pickle
    #
    #   def_pickle
    #
    # Odpowiednik torch::class_::def_pickle.
  end

  # Interfejs Stable w LibTorch.
  module Stable
    ##
    # :singleton-method: add
    #
    #   add(*args, **options)
    #
    # Odpowiednik torch::stable::add.

    ##
    # :singleton-method: all
    #
    #   all(*args, **options)
    #
    # Odpowiednik torch::stable::all.

    ##
    # :singleton-method: amax
    #
    #   amax(*args, **options)
    #
    # Odpowiednik torch::stable::amax.

    ##
    # :singleton-method: bitwise_and
    #
    #   bitwise_and(*args, **options)
    #
    # Odpowiednik torch::stable::bitwise_and.

    ##
    # :singleton-method: bitwise_left_shift
    #
    #   bitwise_left_shift(*args, **options)
    #
    # Odpowiednik torch::stable::bitwise_left_shift.

    ##
    # :singleton-method: bitwise_or
    #
    #   bitwise_or(*args, **options)
    #
    # Odpowiednik torch::stable::bitwise_or.

    ##
    # :singleton-method: bitwise_right_shift
    #
    #   bitwise_right_shift(*args, **options)
    #
    # Odpowiednik torch::stable::bitwise_right_shift.

    ##
    # :singleton-method: bmm_out
    #
    #   bmm_out(*args, **options)
    #
    # Odpowiednik torch::stable::bmm_out.

    ##
    # :singleton-method: bool_from_pyobject
    #
    #   bool_from_pyobject(value)
    #
    # Odpowiednik torch::stable::bool_from_pyobject.

    ##
    # :singleton-method: bool_to_pyobject
    #
    #   bool_to_pyobject(value)
    #
    # Odpowiednik torch::stable::bool_to_pyobject.

    ##
    # :singleton-method: clone
    #
    #   clone(*args, **options)
    #
    # Odpowiednik torch::stable::clone.

    ##
    # :singleton-method: contiguous
    #
    #   contiguous(*args, **options)
    #
    # Odpowiednik torch::stable::contiguous.

    ##
    # :singleton-method: copy_
    #
    #   copy_(*args, **options)
    #
    # Odpowiednik torch::stable::copy_.

    ##
    # :singleton-method: device_from_pyobject
    #
    #   device_from_pyobject(value)
    #
    # Odpowiednik torch::stable::device_from_pyobject.

    ##
    # :singleton-method: device_to_pyobject
    #
    #   device_to_pyobject(value)
    #
    # Odpowiednik torch::stable::device_to_pyobject.

    ##
    # :singleton-method: double_from_pyobject
    #
    #   double_from_pyobject(value)
    #
    # Odpowiednik torch::stable::double_from_pyobject.

    ##
    # :singleton-method: double_to_pyobject
    #
    #   double_to_pyobject(value)
    #
    # Odpowiednik torch::stable::double_to_pyobject.

    ##
    # :singleton-method: dtype_from_pyobject
    #
    #   dtype_from_pyobject(value)
    #
    # Odpowiednik torch::stable::dtype_from_pyobject.

    ##
    # :singleton-method: dtype_to_pyobject
    #
    #   dtype_to_pyobject(value)
    #
    # Odpowiednik torch::stable::dtype_to_pyobject.

    ##
    # :singleton-method: empty
    #
    #   empty(*args, **options)
    #
    # Odpowiednik torch::stable::empty.

    ##
    # :singleton-method: empty_like
    #
    #   empty_like(*args, **options)
    #
    # Odpowiednik torch::stable::empty_like.

    ##
    # :singleton-method: empty_strided
    #
    #   empty_strided(*args, **options)
    #
    # Odpowiednik torch::stable::empty_strided.

    ##
    # :singleton-method: equal
    #
    #   equal(*args, **options)
    #
    # Odpowiednik torch::stable::equal.

    ##
    # :singleton-method: expand
    #
    #   expand(*args, **options)
    #
    # Odpowiednik torch::stable::expand.

    ##
    # :singleton-method: fill_
    #
    #   fill_(*args, **options)
    #
    # Odpowiednik torch::stable::fill_.

    ##
    # :singleton-method: flatten
    #
    #   flatten(*args, **options)
    #
    # Odpowiednik torch::stable::flatten.

    ##
    # :singleton-method: flip
    #
    #   flip(*args, **options)
    #
    # Odpowiednik torch::stable::flip.

    ##
    # :singleton-method: floor_divide
    #
    #   floor_divide(*args, **options)
    #
    # Odpowiednik torch::stable::floor_divide.

    ##
    # :singleton-method: from_blob
    #
    #   from_blob(*args, **options)
    #
    # Odpowiednik torch::stable::from_blob.

    ##
    # :singleton-method: from_file
    #
    #   from_file(*args, **options)
    #
    # Odpowiednik torch::stable::from_file.

    ##
    # :singleton-method: full
    #
    #   full(*args, **options)
    #
    # Odpowiednik torch::stable::full.

    ##
    # :singleton-method: generator_from_pyobject
    #
    #   generator_from_pyobject(value)
    #
    # Odpowiednik torch::stable::generator_from_pyobject.

    ##
    # :singleton-method: generator_to_pyobject
    #
    #   generator_to_pyobject(value)
    #
    # Odpowiednik torch::stable::generator_to_pyobject.

    ##
    # :singleton-method: get_num_threads
    #
    #   get_num_threads
    #
    # Odpowiednik torch::stable::get_num_threads.

    ##
    # :singleton-method: index_fill_
    #
    #   index_fill_(*args, **options)
    #
    # Odpowiednik torch::stable::index_fill_.

    ##
    # :singleton-method: index_select
    #
    #   index_select(*args, **options)
    #
    # Odpowiednik torch::stable::index_select.

    ##
    # :singleton-method: int64_from_pyobject
    #
    #   int64_from_pyobject(value)
    #
    # Odpowiednik torch::stable::int64_from_pyobject.

    ##
    # :singleton-method: int64_to_pyobject
    #
    #   int64_to_pyobject(value)
    #
    # Odpowiednik torch::stable::int64_to_pyobject.

    ##
    # :singleton-method: is_pinned
    #
    #   is_pinned(*args, **options)
    #
    # Odpowiednik torch::stable::is_pinned.

    ##
    # :singleton-method: layout_from_pyobject
    #
    #   layout_from_pyobject(value)
    #
    # Odpowiednik torch::stable::layout_from_pyobject.

    ##
    # :singleton-method: layout_to_pyobject
    #
    #   layout_to_pyobject(value)
    #
    # Odpowiednik torch::stable::layout_to_pyobject.

    ##
    # :singleton-method: masked_select
    #
    #   masked_select(*args, **options)
    #
    # Odpowiednik torch::stable::masked_select.

    ##
    # :singleton-method: matmul
    #
    #   matmul(*args, **options)
    #
    # Odpowiednik torch::stable::matmul.

    ##
    # :singleton-method: median
    #
    #   median(*args, **options)
    #
    # Odpowiednik torch::stable::median.

    ##
    # :singleton-method: memory_format_from_pyobject
    #
    #   memory_format_from_pyobject(value)
    #
    # Odpowiednik torch::stable::memory_format_from_pyobject.

    ##
    # :singleton-method: memory_format_to_pyobject
    #
    #   memory_format_to_pyobject(value)
    #
    # Odpowiednik torch::stable::memory_format_to_pyobject.

    ##
    # :singleton-method: mm_out
    #
    #   mm_out(*args, **options)
    #
    # Odpowiednik torch::stable::mm_out.

    ##
    # :singleton-method: narrow
    #
    #   narrow(*args, **options)
    #
    # Odpowiednik torch::stable::narrow.

    ##
    # :singleton-method: new_empty
    #
    #   new_empty(*args, **options)
    #
    # Odpowiednik torch::stable::new_empty.

    ##
    # :singleton-method: new_zeros
    #
    #   new_zeros(*args, **options)
    #
    # Odpowiednik torch::stable::new_zeros.

    ##
    # :singleton-method: nonzero
    #
    #   nonzero(*args, **options)
    #
    # Odpowiednik torch::stable::nonzero.

    ##
    # :singleton-method: pad
    #
    #   pad(*args, **options)
    #
    # Odpowiednik torch::stable::pad.

    ##
    # :singleton-method: parallel_for
    #
    #   parallel_for(first, last, grain_size)
    #
    # Odpowiednik torch::stable::parallel_for.

    ##
    # :singleton-method: permute
    #
    #   permute(*args, **options)
    #
    # Odpowiednik torch::stable::permute.

    ##
    # :singleton-method: repeat_interleave
    #
    #   repeat_interleave(*args, **options)
    #
    # Odpowiednik torch::stable::repeat_interleave.

    ##
    # :singleton-method: reshape
    #
    #   reshape(*args, **options)
    #
    # Odpowiednik torch::stable::reshape.

    ##
    # :singleton-method: roll
    #
    #   roll(*args, **options)
    #
    # Odpowiednik torch::stable::roll.

    ##
    # :singleton-method: select
    #
    #   select(*args, **options)
    #
    # Odpowiednik torch::stable::select.

    ##
    # :singleton-method: slice
    #
    #   slice(*args, **options)
    #
    # Odpowiednik torch::stable::slice.

    ##
    # :singleton-method: sort
    #
    #   sort(*args, **options)
    #
    # Odpowiednik torch::stable::sort.

    ##
    # :singleton-method: squeeze
    #
    #   squeeze(*args, **options)
    #
    # Odpowiednik torch::stable::squeeze.

    ##
    # :singleton-method: string_from_pyobject
    #
    #   string_from_pyobject(value)
    #
    # Odpowiednik torch::stable::string_from_pyobject.

    ##
    # :singleton-method: string_to_pyobject
    #
    #   string_to_pyobject(value)
    #
    # Odpowiednik torch::stable::string_to_pyobject.

    ##
    # :singleton-method: subtract
    #
    #   subtract(*args, **options)
    #
    # Odpowiednik torch::stable::subtract.

    ##
    # :singleton-method: sum
    #
    #   sum(*args, **options)
    #
    # Odpowiednik torch::stable::sum.

    ##
    # :singleton-method: sum_out
    #
    #   sum_out(*args, **options)
    #
    # Odpowiednik torch::stable::sum_out.

    ##
    # :singleton-method: tensor_from_pyobject
    #
    #   tensor_from_pyobject(value)
    #
    # Odpowiednik torch::stable::tensor_from_pyobject.

    ##
    # :singleton-method: tensor_to_pyobject
    #
    #   tensor_to_pyobject(value)
    #
    # Odpowiednik torch::stable::tensor_to_pyobject.

    ##
    # :singleton-method: to
    #
    #   to(*args, **options)
    #
    # Odpowiednik torch::stable::to.

    ##
    # :singleton-method: transpose
    #
    #   transpose(*args, **options)
    #
    # Odpowiednik torch::stable::transpose.

    ##
    # :singleton-method: unsqueeze
    #
    #   unsqueeze(*args, **options)
    #
    # Odpowiednik torch::stable::unsqueeze.

    ##
    # :singleton-method: view
    #
    #   view(*args, **options)
    #
    # Odpowiednik torch::stable::view.

    ##
    # :singleton-method: zero_
    #
    #   zero_(*args, **options)
    #
    # Odpowiednik torch::stable::zero_.

    # Interfejs Generator w LibTorch.
    class Generator
      ##
      # :singleton-method: new
      #
      #   new(seed = nil)
      #
      # Odpowiednik torch::stable::Generator::Generator.

      ##
      # :method: device
      #
      #   device
      #
      # Odpowiednik torch::stable::Generator::device.

      ##
      # :method: get
      #
      #   get
      #
      # Odpowiednik torch::stable::Generator::get.
    end

    # Interfejs Tensor w LibTorch.
    class Tensor
      ##
      # :singleton-method: new
      #
      #   new(tensor)
      #
      # Odpowiednik torch::stable::Tensor::Tensor.

      ##
      # :method: const_data_ptr
      #
      #   const_data_ptr
      #
      # Odpowiednik torch::stable::Tensor::const_data_ptr.

      ##
      # :method: data_ptr
      #
      #   data_ptr
      #
      # Odpowiednik torch::stable::Tensor::data_ptr.

      ##
      # :method: defined
      #
      #   defined
      #
      # Odpowiednik torch::stable::Tensor::defined.

      ##
      # :method: device
      #
      #   device
      #
      # Odpowiednik torch::stable::Tensor::device.

      ##
      # :method: dim
      #
      #   dim
      #
      # Odpowiednik torch::stable::Tensor::dim.

      ##
      # :method: element_size
      #
      #   element_size
      #
      # Odpowiednik torch::stable::Tensor::element_size.

      ##
      # :method: get_device_index
      #
      #   get_device_index
      #
      # Odpowiednik torch::stable::Tensor::get_device_index.

      ##
      # :method: has_storage
      #
      #   has_storage
      #
      # Odpowiednik torch::stable::Tensor::has_storage.

      ##
      # :method: is_conj
      #
      #   is_conj
      #
      # Odpowiednik torch::stable::Tensor::is_conj.

      ##
      # :method: is_contiguous
      #
      #   is_contiguous
      #
      # Odpowiednik torch::stable::Tensor::is_contiguous.

      ##
      # :method: is_cpu
      #
      #   is_cpu
      #
      # Odpowiednik torch::stable::Tensor::is_cpu.

      ##
      # :method: is_cuda
      #
      #   is_cuda
      #
      # Odpowiednik torch::stable::Tensor::is_cuda.

      ##
      # :method: is_inference
      #
      #   is_inference
      #
      # Odpowiednik torch::stable::Tensor::is_inference.

      ##
      # :method: is_neg
      #
      #   is_neg
      #
      # Odpowiednik torch::stable::Tensor::is_neg.

      ##
      # :method: layout
      #
      #   layout
      #
      # Odpowiednik torch::stable::Tensor::layout.

      ##
      # :method: mutable_data_ptr
      #
      #   mutable_data_ptr
      #
      # Odpowiednik torch::stable::Tensor::mutable_data_ptr.

      ##
      # :method: numel
      #
      #   numel
      #
      # Odpowiednik torch::stable::Tensor::numel.

      ##
      # :method: scalar_type
      #
      #   scalar_type
      #
      # Odpowiednik torch::stable::Tensor::scalar_type.

      ##
      # :method: size
      #
      #   size(dim)
      #
      # Odpowiednik torch::stable::Tensor::size.

      ##
      # :method: sizes
      #
      #   sizes
      #
      # Odpowiednik torch::stable::Tensor::sizes.

      ##
      # :method: storage_offset
      #
      #   storage_offset
      #
      # Odpowiednik torch::stable::Tensor::storage_offset.

      ##
      # :method: stride
      #
      #   stride(dim)
      #
      # Odpowiednik torch::stable::Tensor::stride.

      ##
      # :method: strides
      #
      #   strides
      #
      # Odpowiednik torch::stable::Tensor::strides.
    end

    # Interfejs Accelerator w LibTorch.
    module Accelerator
      ##
      # :singleton-method: get_current_device_index
      #
      #   get_current_device_index
      #
      # Odpowiednik torch::stable::accelerator::getCurrentDeviceIndex.
    end

    # Interfejs Cpu w LibTorch.
    module Cpu
      ##
      # :singleton-method: get_cpu_capability
      #
      #   get_cpu_capability
      #
      # Odpowiednik torch::stable::cpu::get_cpu_capability.
    end
  end
end
# rubocop:enable Lint/EmptyClass
