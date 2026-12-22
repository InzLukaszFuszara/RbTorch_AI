# frozen_string_literal: true

# Metody Ruby usunięte przy aktualizacji LibTorch (status missing w audit/upgrade/*/methods.tsv,
# tools/removed_methods.rb). Historyczne listy z ROADMAP.md pomijają te nazwy.
module LibTorchChanges
  PATTERN = File.expand_path('../audit/upgrade/*/methods.tsv', __dir__)

  def self.missing
    @missing ||= Dir[PATTERN].flat_map do |path|
      File.readlines(path, chomp: true, encoding: 'UTF-8').drop(1).map { |line| line.split("\t") }
          .select { |row| row[2] == 'missing' }.map(&:first)
    end.uniq.freeze
  end

  # Nazwy metod usuniętych z obiektu Ruby (np. 'RbTorchAI.' albo 'RbTorchAI::Tensor#').
  def self.removed_names(prefix)
    missing.filter_map do |path|
      name = path.delete_prefix(prefix)
      name if path.start_with?(prefix) && !name.match?(/[#.:]/)
    end
  end
end
