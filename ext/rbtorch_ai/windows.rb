# frozen_string_literal: true

# Konfiguracja mkmf dla dystrybucji LibTorch Release z ABI MSVC.
class WindowsBuild
  LIBRARIES = %w[torch torch_cpu c10].freeze
  HEADERS = %w[include/ATen/ATen.h include/torch/csrc/api/include/torch/torch.h].freeze
  # Ruby 4.0 dodaje /source-charset:utf-8, którego cl.exe nie łączy ze skrótem /utf-8.
  FLAGS = %w[
    /EHsc /bigobj /source-charset:utf-8 /execution-charset:utf-8 /MD /DNOMINMAX /DWIN32_LEAN_AND_MEAN
    /Zc:__cplusplus /Zc:preprocessor /wd4251 /wd4275
  ].freeze

  # jom (równoległy NMAKE, MAKE=jom) nie zna zapisów $(@), $(<:...), $(@:...) i $(*F:...) ani listy
  # nagłówków z mkmf. Budowa gema zaczyna się od zera, więc zależności od nagłówków są zbędne.
  def self.jom_makefile(text)
    text.sub('$(OBJS): $(HDRS) $(ruby_headers)', '')
        .gsub(/\$\(([<@])(?::[^)]*)?\)/, '$\1').gsub('$(*F:.so=)', 'native')
  end

  def initialize(root, arch:, compiler:, features: [])
    raise ArgumentError, 'Use x64-mswin64 Ruby with MSVC, not MinGW' unless arch.match?(/\Ax64-mswin64/) &&
                                                                            compiler.match?(/\Acl(?:\.exe)?(?: |$)/i)
    raise ArgumentError, "Windows CPU build does not support #{features.join(', ')}" unless features.empty?
    raise ArgumentError, 'Invalid LIBTORCH path for NMAKE' if root.match?(/["$%\r\n]/)

    @root = root.tr('\\', '/')
    validate_files
  end

  # Cudzysłowy zachowują spacje w ścieżkach przekazanych do cl.exe.
  def includes
    paths = %w[include include/torch/csrc/api/include]
    # Profiler 1.5 (kineto_shim.h) dołącza <ActivityType.h> z include/kineto.
    paths << 'include/kineto' if File.directory?(File.join(@root, 'include/kineto'))
    paths.map { |path| %(/I"#{@root}/#{path}") }.join(' ')
  end

  # Pełne ścieżki wykluczają przypadkowy wybór innej biblioteki importowej.
  def libraries
    LIBRARIES.map { |name| %("#{@root}/lib/#{name}.lib") }.join(' ')
  end

  private

  def validate_files
    required = HEADERS + LIBRARIES.product(%w[lib dll]).map { |name, ext| "lib/#{name}.#{ext}" }
    missing = required.reject { |path| File.file?(File.join(@root, path)) }
    raise ArgumentError, "Incomplete Windows LibTorch: #{missing.join(', ')}" unless missing.empty?
  end
end
