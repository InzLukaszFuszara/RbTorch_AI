# frozen_string_literal: true

# Version of the LibTorch used for the build and the C++ standard its headers need.
# The pinned release is in LIBTORCH_VERSION at the repository root (copied into the gem).
module LibTorchVersion
  HEADERS = %w[torch/headeronly/version.h torch/csrc/api/include/torch/version.h].freeze

  module_function

  def detect(root)
    HEADERS.each do |header|
      path = File.join(root, 'include', header)
      next unless File.file?(path)

      text = File.read(path, encoding: 'UTF-8')
      parts = %w[MAJOR MINOR PATCH].map { |part| text[/#define TORCH_VERSION_#{part}\s+(\d+)/, 1] }
      return parts.join('.') if parts.all?
    end
    abort "No TORCH_VERSION_* macros in #{root}/include"
  end

  def pinned
    path = File.expand_path('../../LIBTORCH_VERSION', __dir__)
    File.read(path, encoding: 'UTF-8').strip if File.file?(path)
  end

  # TorchConfig.cmake of LibTorch 2.10 and later forces C++20 on consumers.
  def cxx_standard(root)
    config = File.join(root, 'share/cmake/Torch/TorchConfig.cmake')
    File.file?(config) && File.read(config, encoding: 'UTF-8').include?('cxx_std_20') ? 'c++20' : 'c++17'
  end
end
