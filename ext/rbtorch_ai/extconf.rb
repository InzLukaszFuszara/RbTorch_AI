# frozen_string_literal: true

require 'mkmf'
require 'shellwords'
require_relative 'libtorch_version'

root = File.realpath(ENV.fetch('LIBTORCH'))
if RUBY_PLATFORM.match?(/mswin|mingw/)
  require_relative 'windows'

  features = %w[cuda xpu python].select { |name| enable_config(name, false) }
  begin
    build = WindowsBuild.new(root, arch: RbConfig::CONFIG.fetch('arch'),
                                   compiler: RbConfig::CONFIG.fetch('CXX'), features: features)
  rescue ArgumentError => e
    abort e.message
  end
  $INCFLAGS << " #{build.includes}"
  $CXXFLAGS << " /std:#{LibTorchVersion.cxx_standard(root)} #{WindowsBuild::FLAGS.join(' ')}"
  $LOCAL_LIBS << " #{build.libraries}"
  create_makefile('rbtorch_ai/native')
  # jom (parallel NMAKE, MAKE=jom) cannot read the header list of mkmf; a gem build starts from scratch.
  makefile = File.read('Makefile')
  File.write('Makefile', makefile.sub('$(OBJS): $(HDRS) $(ruby_headers)', '')) if ENV['MAKE']&.include?('jom')
  exit
end

lib = File.join(root, 'lib').shellescape
found = LibTorchVersion.detect(root)
pinned = LibTorchVersion.pinned
warn "LibTorch #{found} differs from the pinned #{pinned} (LIBTORCH_VERSION)" if pinned && found != pinned
$INCFLAGS << " -isystem #{root.shellescape}/include"
$INCFLAGS << " -isystem #{root.shellescape}/include/torch/csrc/api/include"
# torch/csrc/profiler/kineto_shim.h (stage 1.5 profiler) includes <ActivityType.h> of Kineto.
$INCFLAGS << " -isystem #{root.shellescape}/include/kineto" if File.directory?(File.join(root, 'include/kineto'))
$CXXFLAGS << " -std=#{LibTorchVersion.cxx_standard(root)} -g0"
$LDFLAGS << " -L#{lib} -Wl,-rpath,#{lib}"
$libs = "-ltorch -ltorch_cpu -lc10 #{$libs}"
if enable_config('cuda', false)
  cuda = File.realpath(ENV.fetch('CUDA_HOME')).shellescape
  $INCFLAGS << " -isystem #{cuda}/include"
  $LDFLAGS << " -L#{cuda}/lib64"
  $libs = "-ltorch_cuda_linalg -ltorch_cuda -lc10_cuda -lcudart #{$libs}"
  $defs << '-DRBTORCH_CUDA'
end
if enable_config('xpu', false)
  $libs = "-ltorch_xpu -lc10_xpu -lsycl #{$libs}"
  $defs << '-DRBTORCH_XPU'
end
# Audit build for tools/aten_verify.rb: records the schema chosen by dispatch.
$defs << '-DRBTORCH_AUDIT' if enable_config('audit', false)
if enable_config('python', false)
  config = find_executable('python3-config') or abort 'Missing python3-config'
  abort 'Use the torch package directory as LIBTORCH' unless File.file?(File.join(root, 'lib/libtorch_python.so'))

  $defs << '-DRBTORCH_PYTHON'
  $INCFLAGS << " #{IO.popen([config, '--includes'], &:read).strip}"
  flags = IO.popen([config, '--embed', '--ldflags'], &:read).strip
  $libs = "-ltorch_python #{flags} #{$libs}"
end
create_makefile('rbtorch_ai/native')

# mkmf discovers headers automatically but skips generated .inc files.
File.open('Makefile', 'a') do |file|
  file.puts '$(OBJS): $(wildcard $(srcdir)/*.inc $(srcdir)/*.hpp)'
  file.puts 'layers.o modules.o training.o archive.o accelerators.o: CXXFLAGS += -O0'
  file.puts 'value_lifetime.o registry.o utilities.o shapes.o functions.o: CXXFLAGS += -O0'
  file.puts 'handles.o conversions.o descriptors.o meta.o simple.o: CXXFLAGS += -O0'
  file.puts 'buffers.o dispatching.o type_tools.o extras.o diagnostics.o support.o: CXXFLAGS += -O0'
  file.puts 'numbers.o value_types.o containers.o tensor_impl.o c10_values.o: CXXFLAGS += -O0'
  file.puts 'stable.o registration.o dictionary.o python.o custom.o frontend.o inputs.o: CXXFLAGS += -O0'
  file.puts 'jit_api.o jit_ir.o jit_runtime.o jit_frontend.o jit_tracer.o jit_extras.o: CXXFLAGS += -O0'
  file.puts 'c10_additions.o c10_devices.o: CXXFLAGS += -O0'
  file.puts 'ext_misc.o ext_c10d.o ext_c10d_hooks.o ext_aoti.o ext_stable.o: CXXFLAGS += -O0'
  file.puts 'ext_cuda.o ext_python.o ext_python_extras.o: CXXFLAGS += -O0'
end
