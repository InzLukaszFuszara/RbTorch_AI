# frozen_string_literal: true

require 'mkmf'
require 'shellwords'

root = File.realpath(ENV.fetch('LIBTORCH'))
lib = File.join(root, 'lib').shellescape
$INCFLAGS << " -isystem #{root.shellescape}/include"
$CXXFLAGS << ' -std=c++17 -g0'
$LDFLAGS << " -L#{lib} -Wl,-rpath,#{lib}"
$libs = "-ltorch -ltorch_cpu -lc10 #{$libs}"
create_makefile('rbtorch_ai/native')
