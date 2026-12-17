# frozen_string_literal: true

require 'csv'
require 'fileutils'
require 'minitest/autorun'
require 'tmpdir'
require_relative '../ext/rbtorch_ai/libtorch_version'

# Wersja LibTorch w extconf.rb i narzędziach aktualizacji (etap 2.1), bez LibTorch.
class LibTorchVersionTest < Minitest::Test
  ROOT = File.expand_path('..', __dir__)

  def setup
    @root = Dir.mktmpdir
  end

  def teardown
    FileUtils.remove_entry(@root)
  end

  def write(name, text)
    path = File.join(@root, name)
    FileUtils.mkdir_p(File.dirname(path))
    File.write(path, text)
  end

  def version_header(major, minor, patch)
    "#define TORCH_VERSION_MAJOR #{major}\n#define TORCH_VERSION_MINOR #{minor}\n#define TORCH_VERSION_PATCH #{patch}\n"
  end

  def test_legacy_header
    write('include/torch/csrc/api/include/torch/version.h', version_header(2, 8, 0))
    assert_equal '2.8.0', LibTorchVersion.detect(@root)
    assert_equal 'c++17', LibTorchVersion.cxx_standard(@root)
  end

  def test_headeronly_header_and_cxx20
    write('include/torch/csrc/api/include/torch/version.h', "#include <torch/headeronly/version.h>\n")
    write('include/torch/headeronly/version.h', version_header(2, 15, 0))
    write('share/cmake/Torch/TorchConfig.cmake', 'target_compile_features(torch INTERFACE cxx_std_20)')
    assert_equal '2.15.0', LibTorchVersion.detect(@root)
    assert_equal 'c++20', LibTorchVersion.cxx_standard(@root)
  end

  def test_pinned
    assert_equal File.read(File.join(ROOT, 'LIBTORCH_VERSION'), encoding: 'UTF-8').strip, LibTorchVersion.pinned
    assert_match(/\A\d+\.\d+\.\d+\z/, LibTorchVersion.pinned)
  end

  def test_upstream_copies_exist
    rows = CSV.read(File.join(ROOT, 'tools/upstream_copies.tsv'), headers: true, col_sep: "\t", encoding: 'UTF-8')
    refute_empty rows
    rows.each { |row| assert File.file?(File.join(ROOT, row['local'])), row['local'] }
  end
end
