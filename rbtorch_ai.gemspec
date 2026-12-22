# frozen_string_literal: true

Gem::Specification.new do |spec|
  spec.name = 'rbtorch_ai'
  spec.version = '2.10.2'
  spec.authors = ['RbTorch_AI contributors']
  spec.licenses = %w[GPL-3.0-only CC-BY-SA-4.0]
  spec.summary = 'Ruby bindings for LibTorch'
  spec.homepage = 'https://github.com/InzLukaszFuszara/RbTorch_AI'
  spec.required_ruby_version = '>= 3.1'
  spec.files = Dir['lib/**/*.rb', 'ext/**/*.{rb,cpp,hpp,inc}', 'README.md', 'LIBTORCH_VERSION', 'LICENSES/*.txt']
  spec.extensions = ['ext/rbtorch_ai/extconf.rb']
  spec.metadata['rubygems_mfa_required'] = 'true'
end
