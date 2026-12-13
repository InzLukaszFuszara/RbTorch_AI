# frozen_string_literal: true

# Deklaracje RDoc dla metod z accelerators.cpp.
# rubocop:disable Lint/EmptyClass
# Wiązania akceleratorów LibTorch.
module RbTorchAI
  # Tensor ATen.
  class Tensor
    ##
    # :method: is_cuda
    #
    #   is_cuda
    #
    # Odpowiednik at::Tensor::is_cuda.
  end

  # Obsługa CUDA.
  module Cuda
    ##
    # :singleton-method: can_device_access_peer
    #
    #   can_device_access_peer(device, peer)
    #
    # Odpowiednik at::cuda::canDeviceAccessPeer.

    ##
    # :singleton-method: get_current_cudablas_handle
    #
    #   get_current_cudablas_handle
    #
    # Odpowiednik at::cuda::getCurrentCUDABlasHandle.

    ##
    # :singleton-method: get_current_cudablas_lt_handle
    #
    #   get_current_cudablas_lt_handle
    #
    # Odpowiednik at::cuda::getCurrentCUDABlasLtHandle.

    ##
    # :singleton-method: get_current_cudasolver_dn_handle
    #
    #   get_current_cudasolver_dn_handle
    #
    # Odpowiednik at::cuda::getCurrentCUDASolverDnHandle.

    ##
    # :singleton-method: get_current_cudasparse_handle
    #
    #   get_current_cudasparse_handle
    #
    # Odpowiednik at::cuda::getCurrentCUDASparseHandle.

    ##
    # :singleton-method: get_current_device_properties
    #
    #   get_current_device_properties
    #
    # Odpowiednik at::cuda::getCurrentDeviceProperties.

    ##
    # :singleton-method: get_device_properties
    #
    #   get_device_properties(device)
    #
    # Odpowiednik at::cuda::getDeviceProperties.

    ##
    # :singleton-method: warp_size
    #
    #   warp_size
    #
    # Odpowiednik at::cuda::warp_size.

    ##
    # :singleton-method: device_count
    #
    #   device_count
    #
    # Odpowiednik torch::cuda::device_count.
  end

  # Urządzenia i strumienie c10.
  module C10
    # Urządzenie obliczeniowe.
    class Device
      ##
      # :method: is_xpu
      #
      #   is_xpu
      #
      # Odpowiednik c10::Device::is_xpu.
    end

    # Strumień c10. Do unpack3 przekazuj tylko trójki zwrócone przez pack3.
    class Stream
      ##
      # :singleton-method: new
      #
      #   new(device)
      #
      # Odpowiednik c10::Stream::Stream.

      ##
      # :method: device
      #
      #   device
      #
      # Odpowiednik c10::Stream::device.

      ##
      # :method: device_index
      #
      #   device_index
      #
      # Odpowiednik c10::Stream::device_index.

      ##
      # :method: device_type
      #
      #   device_type
      #
      # Odpowiednik c10::Stream::device_type.

      ##
      # :method: hash
      #
      #   hash
      #
      # Odpowiednik c10::Stream::hash.

      ##
      # :method: id
      #
      #   id
      #
      # Odpowiednik c10::Stream::id.

      ##
      # :method: is_capturing
      #
      #   is_capturing
      #
      # Odpowiednik c10::Stream::is_capturing.

      ##
      # :method: native_handle
      #
      #   native_handle
      #
      # Odpowiednik c10::Stream::native_handle.

      ##
      # :method: ==
      #
      #   ==(other)
      #
      # Odpowiednik c10::Stream::operator==.

      ##
      # :method: pack3
      #
      #   pack3
      #
      # Odpowiednik c10::Stream::pack3.

      ##
      # :method: query
      #
      #   query
      #
      # Odpowiednik c10::Stream::query.

      ##
      # :method: synchronize
      #
      #   synchronize
      #
      # Odpowiednik c10::Stream::synchronize.

      ##
      # :singleton-method: unpack3
      #
      #   unpack3(id, index, type)
      #
      # Odpowiednik c10::Stream::unpack3.

      ##
      # :method: wait
      #
      #   wait(event)
      #
      # Odpowiednik c10::Stream::wait.
    end

    # Obsługa CUDA.
    module Cuda
      ##
      # :singleton-method: current_device
      #
      #   current_device
      #
      # Odpowiednik c10::cuda::current_device.

      ##
      # :singleton-method: get_current_cudastream
      #
      #   get_current_cudastream(index = -1)
      #
      # Odpowiednik c10::cuda::getCurrentCUDAStream.

      ##
      # :singleton-method: get_stream_from_external
      #
      #   get_stream_from_external(handle, index)
      #
      # Odpowiednik c10::cuda::getStreamFromExternal.

      ##
      # :singleton-method: get_stream_from_pool
      #
      #   get_stream_from_pool(priority = false, index = -1)
      #
      # Odpowiednik c10::cuda::getStreamFromPool.

      ##
      # :singleton-method: set_current_cudastream
      #
      #   set_current_cudastream(stream)
      #
      # Odpowiednik c10::cuda::setCurrentCUDAStream.

      # Widok strumienia CUDA. Uchwyty są pożyczone od LibTorch.
      class CUDAStream < Stream
        ##
        # :singleton-method: new
        #
        #   new(stream)
        #
        # Odpowiednik c10::cuda::CUDAStream::CUDAStream.

        ##
        # :method: device
        #
        #   device
        #
        # Odpowiednik c10::cuda::CUDAStream::device.

        ##
        # :method: device_index
        #
        #   device_index
        #
        # Odpowiednik c10::cuda::CUDAStream::device_index.

        ##
        # :method: device_type
        #
        #   device_type
        #
        # Odpowiednik c10::cuda::CUDAStream::device_type.

        ##
        # :method: id
        #
        #   id
        #
        # Odpowiednik c10::cuda::CUDAStream::id.

        ##
        # :method: is_capturing
        #
        #   is_capturing
        #
        # Odpowiednik c10::cuda::CUDAStream::is_capturing.

        ##
        # :method: to_stream
        #
        #   to_stream
        #
        # Odpowiednik c10::cuda::CUDAStream::operator Stream.

        ##
        # :method: to_cuda_stream_t
        #
        #   to_cuda_stream_t
        #
        # Odpowiednik c10::cuda::CUDAStream::operator cudaStream_t.

        ##
        # :method: ==
        #
        #   ==(other)
        #
        # Odpowiednik c10::cuda::CUDAStream::operator==.

        ##
        # :method: pack3
        #
        #   pack3
        #
        # Odpowiednik c10::cuda::CUDAStream::pack3.

        ##
        # :method: priority
        #
        #   priority
        #
        # Odpowiednik c10::cuda::CUDAStream::priority.

        ##
        # :singleton-method: priority_range
        #
        #   priority_range
        #
        # Odpowiednik c10::cuda::CUDAStream::priority_range.

        ##
        # :method: query
        #
        #   query
        #
        # Odpowiednik c10::cuda::CUDAStream::query.

        ##
        # :method: stream
        #
        #   stream
        #
        # Odpowiednik c10::cuda::CUDAStream::stream.

        ##
        # :method: synchronize
        #
        #   synchronize
        #
        # Odpowiednik c10::cuda::CUDAStream::synchronize.

        ##
        # :singleton-method: unpack3
        #
        #   unpack3(id, index, type)
        #
        # Odpowiednik c10::cuda::CUDAStream::unpack3.

        ##
        # :method: unwrap
        #
        #   unwrap
        #
        # Odpowiednik c10::cuda::CUDAStream::unwrap.
      end
    end

    # Obsługa XPU.
    module Xpu
      ##
      # :singleton-method: get_current_xpustream
      #
      #   get_current_xpustream(index = -1)
      #
      # Odpowiednik c10::xpu::getCurrentXPUStream.

      ##
      # :singleton-method: get_stream_from_pool
      #
      #   get_stream_from_pool(priority = false, index = -1)
      #
      # Odpowiednik c10::xpu::getStreamFromPool.

      ##
      # :singleton-method: set_current_xpustream
      #
      #   set_current_xpustream(stream)
      #
      # Odpowiednik c10::xpu::setCurrentXPUStream.

      ##
      # :singleton-method: sync_streams_on_device
      #
      #   sync_streams_on_device(index = -1)
      #
      # Odpowiednik c10::xpu::syncStreamsOnDevice.

      # Widok strumienia XPU. Kolejka SYCL pozostaje własnością LibTorch.
      class XPUStream < Stream
        ##
        # :singleton-method: new
        #
        #   new(stream)
        #
        # Odpowiednik c10::xpu::XPUStream::XPUStream.

        ##
        # :method: device
        #
        #   device
        #
        # Odpowiednik c10::xpu::XPUStream::device.

        ##
        # :method: device_index
        #
        #   device_index
        #
        # Odpowiednik c10::xpu::XPUStream::device_index.

        ##
        # :method: device_type
        #
        #   device_type
        #
        # Odpowiednik c10::xpu::XPUStream::device_type.

        ##
        # :method: id
        #
        #   id
        #
        # Odpowiednik c10::xpu::XPUStream::id.

        ##
        # :method: is_capturing
        #
        #   is_capturing
        #
        # Odpowiednik c10::xpu::XPUStream::is_capturing.

        ##
        # :method: to_stream
        #
        #   to_stream
        #
        # Odpowiednik c10::xpu::XPUStream::operator Stream.

        ##
        # :method: to_sycl__queue_ref
        #
        #   to_sycl__queue_ref
        #
        # Odpowiednik c10::xpu::XPUStream::operator sycl::queue&.

        ##
        # :method: to_sycl__queue_ptr
        #
        #   to_sycl__queue_ptr
        #
        # Odpowiednik c10::xpu::XPUStream::operator sycl::queue*.

        ##
        # :method: ==
        #
        #   ==(other)
        #
        # Odpowiednik c10::xpu::XPUStream::operator==.

        ##
        # :method: pack3
        #
        #   pack3
        #
        # Odpowiednik c10::xpu::XPUStream::pack3.

        ##
        # :method: priority
        #
        #   priority
        #
        # Odpowiednik c10::xpu::XPUStream::priority.

        ##
        # :singleton-method: priority_range
        #
        #   priority_range
        #
        # Odpowiednik c10::xpu::XPUStream::priority_range.

        ##
        # :method: query
        #
        #   query
        #
        # Odpowiednik c10::xpu::XPUStream::query.

        ##
        # :method: queue
        #
        #   queue
        #
        # Odpowiednik c10::xpu::XPUStream::queue.

        ##
        # :method: synchronize
        #
        #   synchronize
        #
        # Odpowiednik c10::xpu::XPUStream::synchronize.

        ##
        # :singleton-method: unpack3
        #
        #   unpack3(id, index, type)
        #
        # Odpowiednik c10::xpu::XPUStream::unpack3.

        ##
        # :method: unwrap
        #
        #   unwrap
        #
        # Odpowiednik c10::xpu::XPUStream::unwrap.
      end
    end
  end

  # Obsługa XPU.
  module Xpu
    ##
    # :singleton-method: device_count
    #
    #   device_count
    #
    # Odpowiednik torch::xpu::device_count.

    ##
    # :singleton-method: is_available
    #
    #   is_available
    #
    # Odpowiednik torch::xpu::is_available.

    ##
    # :singleton-method: manual_seed
    #
    #   manual_seed(seed)
    #
    # Odpowiednik torch::xpu::manual_seed.

    ##
    # :singleton-method: manual_seed_all
    #
    #   manual_seed_all(seed)
    #
    # Odpowiednik torch::xpu::manual_seed_all.

    ##
    # :singleton-method: synchronize
    #
    #   synchronize(index)
    #
    # Odpowiednik torch::xpu::synchronize.
  end
end
# rubocop:enable Lint/EmptyClass
