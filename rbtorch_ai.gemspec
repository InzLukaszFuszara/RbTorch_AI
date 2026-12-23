# frozen_string_literal: true

Gem::Specification.new do |spec|
  spec.name = 'rbtorch_ai'
  spec.version = '2.13.0'
  spec.authors = ['RbTorch_AI contributors']
  spec.licenses = %w[GPL-3.0-only CC-BY-SA-4.0]
  spec.summary = 'Ruby bindings for LibTorch 2.15, the PyTorch C++ API'
  spec.description = <<~TEXT
    Tensors, autograd, neural networks (torch::nn), optimizers, data loading, TorchScript and serialization
    from the public PyTorch C++ API, with optional data exchange with Numo::NArray and Polars.

    Tutorials in English and Polish: https://inzlukaszfuszara.github.io/RbTorch_AI/

    Ruby: CRuby 3.1, 3.2, 3.3, 3.4 and 4.0.
    Platforms: Linux x86_64, Linux ARM64 (aarch64) and Windows x64 (x64-mswin64, MSVC).
    RubyInstaller (MinGW) is not supported. macOS and Windows on ARM64 are not tested.
    CUDA and XPU builds are optional and have not been tested on GPU hardware.

    The native extension is compiled during installation and needs LibTorch 2.15.0 and a C++20 compiler.
  TEXT
  spec.homepage = 'https://github.com/InzLukaszFuszara/RbTorch_AI'
  spec.required_ruby_version = '>= 3.1'
  spec.files = Dir['lib/**/*.rb', 'ext/**/*.{rb,cpp,hpp,inc}', 'README.md', 'LIBTORCH_VERSION', 'LICENSES/*.txt']
  spec.extensions = ['ext/rbtorch_ai/extconf.rb']
  spec.requirements = [
    'LibTorch 2.15.0, with its directory in the LIBTORCH environment variable',
    'Linux x86_64 or ARM64 with make and a C++20 compiler, or Windows x64 with Visual Studio 2022 (MSVC v143)'
  ]
  spec.metadata = {
    'documentation_uri' => 'https://inzlukaszfuszara.github.io/RbTorch_AI/',
    'source_code_uri' => 'https://github.com/InzLukaszFuszara/RbTorch_AI',
    'changelog_uri' => 'https://github.com/InzLukaszFuszara/RbTorch_AI/blob/main/CHANGELOG.md',
    'bug_tracker_uri' => 'https://github.com/InzLukaszFuszara/RbTorch_AI/issues',
    'rubygems_mfa_required' => 'true'
  }
end
