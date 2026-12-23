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
  File.write('Makefile', WindowsBuild.jom_makefile(File.read('Makefile'))) if ENV['MAKE']&.include?('jom')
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
# Ruby built with rbenv or ruby-build has an empty CXXFLAGS, so the level must be given here.
# A faster build for development: --with-optflags=-O0.
optimization = with_config('optflags', '-O2')
$CXXFLAGS << " -std=#{LibTorchVersion.cxx_standard(root)} #{optimization} -g0"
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
# Calls of operators, layers, modules and optimizers go through these files. The others convert arguments of
# rarely called or long-running functions, so -O1 shortens the build without slowing operators. The others are
# linked last: the linker keeps the first copy of an inline function, which must come from the full level.
frequent = %w[layers native training modules custom ruby_modules functions dispatching interop registration buffers
              conversions inputs numbers raising gvl]
sources = Dir[File.join(__dir__, '*.cpp')].map { |path| File.basename(path, '.cpp') }.sort
# The slowest files start early, so that parallel make does not end with one of them.
slow = %w[autograd_bindings meta nn_options simple ext_c10d jit_frontend jit_api nn_extras jit_ir jit_runtime]
rare = slow + (sources - frequent - slow)
$objs = (frequent + rare).map { |name| "#{name}.o" }
create_makefile('rbtorch_ai/native')

# mkmf discovers headers automatically but skips generated .inc files.
File.open('Makefile', 'a') do |file|
  file.puts '$(OBJS): $(wildcard $(srcdir)/*.inc $(srcdir)/*.hpp)'
  file.puts "#{rare.map { |name| "#{name}.o" }.join(' ')}: CXXFLAGS += -O1" if optimization == '-O2'
end
