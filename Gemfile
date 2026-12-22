# frozen_string_literal: true

source 'https://rubygems.org'

gemspec

gem 'minitest', '~> 5.20'
gem 'rdoc', '~> 6.6'
gem 'rubocop', '~> 1.93'

# Testy wymiany danych: bundle config set --local with interop
group :interop, optional: true do
  install_if(-> { Gem.ruby_version >= Gem::Version.new('3.2') }) { gem 'numo-narray-alt', '~> 0.12.1' }
  install_if(-> { Gem.ruby_version >= Gem::Version.new('3.3') }) { gem 'polars-df', '~> 0.27.1' }
end
