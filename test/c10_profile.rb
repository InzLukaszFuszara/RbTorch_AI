# frozen_string_literal: true

# Ograniczenia dostępności natywnych metod zależnych od profilu kompilacji.
module C10Profile
  module_function

  def optional?(path)
    return !RbTorchAI::Stable.const_defined?(:PyObject, false) if python_methods.include?(path)

    path == 'RbTorchAI::C10.free_cuda_memory_callbacks_registry' &&
      ENV['RBTORCH_CUDA'] != '1' && !RbTorchAI::C10.respond_to?(:free_cuda_memory_callbacks_registry)
  end

  def python_methods
    @python_methods ||= %w[3 4].flat_map do |batch|
      file = File.expand_path("../audit/c10-implemented-#{batch}.tsv", __dir__)
      File.readlines(file, chomp: true, encoding: 'UTF-8').drop(1).filter_map do |line|
        path, scope = line.split("\t").values_at(3, 5)
        path if scope.start_with?('--enable-python') && !scope.include?('Ruby retained handle')
      end
    end.freeze
  end
end
