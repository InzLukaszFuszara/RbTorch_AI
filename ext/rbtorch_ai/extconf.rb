# frozen_string_literal: true

require 'mkmf'
require 'shellwords'

root = File.realpath(ENV.fetch('LIBTORCH'))
lib = File.join(root, 'lib').shellescape
$INCFLAGS << " -isystem #{root.shellescape}/include"
$INCFLAGS << " -isystem #{root.shellescape}/include/torch/csrc/api/include"
$CXXFLAGS << ' -std=c++17 -g0'
$LDFLAGS << " -L#{lib} -Wl,-rpath,#{lib}"
$libs = "-ltorch -ltorch_cpu -lc10 #{$libs}"
if enable_config('cuda', false)
  cuda = File.realpath(ENV.fetch('CUDA_HOME')).shellescape
  $INCFLAGS << " -isystem #{cuda}/include"
  $LDFLAGS << " -L#{cuda}/lib64"
  $libs = "-ltorch_cuda -lc10_cuda -lcudart #{$libs}"
  $defs << '-DRBTORCH_CUDA'
end
if enable_config('xpu', false)
  $libs = "-ltorch_xpu -lc10_xpu -lsycl #{$libs}"
  $defs << '-DRBTORCH_XPU'
end
create_makefile('rbtorch_ai/native')

# mkmf discovers headers automatically but skips generated .inc files.
File.open('Makefile', 'a') do |file|
  file.puts '$(OBJS): $(wildcard $(srcdir)/*.inc)'
  file.puts 'layers.o modules.o training.o archive.o accelerators.o: CXXFLAGS += -O0'
end
