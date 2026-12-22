# frozen_string_literal: true

require 'fileutils'
require 'minitest/autorun'
require 'tmpdir'
require_relative '../ext/rbtorch_ai/windows'

class WindowsBuildTest < Minitest::Test
  def setup
    @root = File.join(Dir.mktmpdir, 'LibTorch CPU')
    %w[include/ATen include/torch/csrc/api/include/torch lib].each do |dir|
      FileUtils.mkdir_p(File.join(@root, dir))
    end
    %w[include/ATen/ATen.h include/torch/csrc/api/include/torch/torch.h].each { |name| touch(name) }
    %w[torch torch_cpu c10].product(%w[lib dll]).each { |name, ext| touch("lib/#{name}.#{ext}") }
  end

  def teardown
    FileUtils.remove_entry(File.dirname(@root))
  end

  def test_release_paths_with_spaces
    build = configure
    assert_includes build.includes, %(/I"#{@root}/include/torch/csrc/api/include")
    assert_includes build.libraries, %("#{@root}/lib/torch_cpu.lib")
    assert_includes WindowsBuild::FLAGS, '/MD'
    refute(WindowsBuild::FLAGS.any? { |flag| flag.start_with?('/std:') })
  end

  def test_wrong_abi
    assert_raises(ArgumentError) { configure(arch: 'x64-mingw-ucrt') }
    assert_raises(ArgumentError) { configure(arch: 'arm64-mswin64_140') }
    assert_raises(ArgumentError) { configure(compiler: 'g++') }
  end

  def test_missing_dependencies
    FileUtils.remove_file(File.join(@root, 'lib/c10.dll'))
    FileUtils.remove_file(File.join(@root, 'lib/torch.lib'))
    error = assert_raises(ArgumentError) { configure }
    assert_includes error.message, 'lib/c10.dll'
    assert_includes error.message, 'lib/torch.lib'
  end

  def test_unsupported_features
    %w[cuda xpu python].each do |feature|
      assert_raises(ArgumentError) { configure(features: [feature]) }
    end
  end

  def test_jom_makefile
    rule = "\tcl -Fo$(@) -c -Tp$(<:\\=/) -pdb:$(*F:.so=).pdb $(@:/=\\).manifest $(OBJS)\n"
    makefile = WindowsBuild.jom_makefile("$(OBJS): $(HDRS) $(ruby_headers)\n#{rule}")
    assert_equal "\n\tcl -Fo$(@) -c -Tp$< -pdb:native.pdb $@.manifest $(OBJS)\n", makefile
  end

  private

  def touch(name)
    FileUtils.touch(File.join(@root, name))
  end

  def configure(arch: 'x64-mswin64_140', compiler: 'cl -nologo', features: [])
    WindowsBuild.new(@root, arch: arch, compiler: compiler, features: features)
  end
end
