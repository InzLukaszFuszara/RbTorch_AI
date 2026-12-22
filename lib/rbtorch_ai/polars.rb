# frozen_string_literal: true

require_relative '../rbtorch_ai'

begin
  require 'polars-df'
rescue LoadError => e
  raise unless e.path == 'polars-df'

  raise LoadError, 'rbtorch_ai/polars requires Polars: gem install polars-df', cause: e
end

# Wymiana danych z Polars. Obsługę włącza require 'rbtorch_ai/polars'.
# To rozszerzenie gema, a nie część PyTorch C++ API.
module RbTorchAI
  # ArrowStream (klasa natywna) jest strumieniem Arrow przekazywanym do Polars.
  private_constant :ArrowStream

  # Kolumna odczytana ze strumienia Arrow: wartości, maska obecności (nil bez braków)
  # i informacja, czy wartości leżą w pamięci Polars.
  class PolarsColumn # :nodoc:
    attr_reader :name, :values, :valid, :borrowed, :label

    def initialize(name, values, valid, borrowed)
      @name = name
      @label = "Column #{name.inspect}"
      @values = values
      @valid = valid
      @borrowed = borrowed
    end

    # Zmienia typ i wypełnia braki. Nie zapisuje w pamięci Polars.
    def resolve(null, dtype)
      result = dtype ? values.to(dtype) : values
      return result unless valid

      result.masked_fill(valid.logical_not, filler(null, result))
    end

    def dtype
      values.scalar_type
    end

    def mask
      valid || RbTorchAI.ones_like(values, dtype: :bool)
    end

    private

    def filler(null, result)
      return 0 if null == :mask
      raise ArgumentError, "#{label} has #{missing} null values; pass null: :nan, a value or :mask" if null == :raise

      value = null == :nan ? Float::NAN : null
      return value if accepts?(result, value)

      raise ArgumentError, "#{label} is #{result.scalar_type}, so null: #{null.inspect} needs another dtype:"
    end

    def missing
      valid.numel - valid.sum.item
    end

    def accepts?(result, value)
      return [true, false].include?(value) if result.scalar_type == :bool

      value.is_a?(Integer) || (value.is_a?(Float) && result.is_floating_point)
    end
  end
  private_constant :PolarsColumn

  # Kolumny dat, czasu i kategorii jako liczby int64.
  module PolarsCodes # :nodoc:
    TEMPORAL = [Polars::Date, Polars::Datetime, Polars::Duration, Polars::Time].freeze
    CATEGORICAL = [Polars::Categorical, Polars::Enum].freeze

    def self.types(temporal, categorical)
      raise ArgumentError, "Invalid temporal: #{temporal.inspect}; expected :integer" unless
        [nil, :integer].include?(temporal)
      raise ArgumentError, "Invalid categorical: #{categorical.inspect}; expected :codes" unless
        [nil, :codes].include?(categorical)

      [*(TEMPORAL if temporal), *(CATEGORICAL if categorical)]
    end

    def self.convert(data, types)
      return data if types.empty?
      return column(data, types) if data.is_a?(Polars::Series)

      data.is_a?(Polars::DataFrame) ? data.with_columns(data.get_columns.map { |series| column(series, types) }) : data
    end

    def self.column(series, types)
      type?(series, types) ? series.to_physical.cast(Polars::Int64) : series
    end

    def self.type?(series, types)
      types.any? { |type| series.dtype.is_a?(type) || series.dtype == type }
    end
  end
  private_constant :PolarsCodes

  # Odczyt Series albo DataFrame przez arrow_c_stream.
  class PolarsImport # :nodoc:
    MODES = [:raise, :nan, :mask, true, false].freeze

    def initialize(data)
      @frame = data.is_a?(Polars::DataFrame)
      raise TypeError, 'Call collect on Polars::LazyFrame first' if data.is_a?(Polars::LazyFrame)
      raise TypeError, "Expected Polars::Series or Polars::DataFrame, got #{data.class}" unless
        @frame || data.is_a?(Polars::Series)
      raise ArgumentError, 'DataFrame has no columns' if @frame && data.width.zero?

      stream = data.arrow_c_stream
      @columns = RbTorchAI.send(:_arrow_import, stream.to_i, @frame).map { |fields| PolarsColumn.new(*fields) }
    end

    def copy(null, dtype)
      check_null(null)
      return vector(@columns.first, null, dtype) unless @frame

      values = matrix(null, dtype)
      null == :mask ? [values, RbTorchAI.stack(@columns.map(&:mask), 1)] : values
    end

    # Kolumny jako osobne tensory, także różnych typów i kształtów.
    def to_h(null, dtype)
      raise ArgumentError, 'as: :hash applies only to a DataFrame' unless @frame

      check_null(null)
      @columns.to_h { |column| [column.name, vector(column, null, dtype)] }
    end

    def share
      column = @columns.first
      obstacle = if @frame then 'a DataFrame has separate columns'
                 elsif column.valid then "#{column.label} has null values"
                 elsif !column.borrowed && column.values.numel.positive?
                   "#{column.label} is Boolean or has several chunks"
                 end
      raise ArgumentError, "Cannot share memory: #{obstacle}; use share: false to copy" if obstacle

      column.values
    end

    private

    def check_null(null)
      return if MODES.include?(null) || null.is_a?(Integer) || null.is_a?(Float)

      raise ArgumentError, "Invalid null: #{null.inspect}; expected :raise, :nan, :mask or a value"
    end

    def vector(column, null, dtype)
      result = column.resolve(null, dtype)
      result = result.clone if column.borrowed && result.data_ptr == column.values.data_ptr
      null == :mask ? [result, column.mask] : result
    end

    # Bez zmiany typu i braków stack jest jedyną kopią danych.
    def matrix(null, dtype)
      check_columns(dtype)
      RbTorchAI.stack(@columns.map { |column| column.resolve(null, dtype) }, 1)
    end

    def check_columns(dtype)
      nested = @columns.find { |column| column.values.dim > 1 }
      raise TypeError, "#{nested.label} is a Polars::Array; convert it separately" if nested
      return if dtype || @columns.map(&:dtype).uniq.one?

      types = @columns.map { |column| "#{column.label}: #{column.dtype}" }.join(', ')
      raise ArgumentError, "Columns have different types (#{types}); pass dtype:, e.g. dtype: :float32"
    end
  end
  private_constant :PolarsImport

  class << self
    # Tworzy tensor z kopią danych Polars::Series albo Polars::DataFrame.
    #
    # Series daje tensor 1D, a Series typu Polars::Array tensor wielowymiarowy. DataFrame daje
    # tensor 2D o kształcie wiersze × kolumny. Kolumny różnych typów wymagają +dtype+.
    # Typy bez odpowiednika (String, List, Struct, Decimal, daty i Categorical bez opcji poniżej) zgłaszają TypeError.
    #
    # +null+ określa braki danych: +:raise+ zgłasza ArgumentError, +:nan+ wstawia NaN (typ
    # zmiennoprzecinkowy), wartość zgodna z typem wyniku wypełnia braki, a +:mask+ zwraca parę: wartości z zerami
    # w miejscu braków i tensor :bool z wartością true tam, gdzie dane są obecne.
    #
    #   RbTorchAI.from_polars(Polars::DataFrame.new({"a" => [1, nil], "b" => [0.5, 2]}), dtype: :float32, null: 0)
    #
    # Z <tt>as: :hash</tt> DataFrame daje Hash: nazwa kolumny → osobny tensor, więc kolumny mogą mieć
    # różne typy. Z <tt>null: :mask</tt> wartościami są pary.
    #
    # <tt>temporal: :integer</tt> zamienia kolumny dat i czasu na :int64: Date to dni od 1970-01-01,
    # Datetime i Duration to liczba jednostek kolumny (ms, us albo ns; Datetime od 1970-01-01 UTC),
    # a Time to nanosekundy od północy.
    # <tt>categorical: :codes</tt> zamienia Categorical i Enum na numery kategorii typu :int64. Kody wskazują
    # pozycje w RbTorchAI.polars_categories. Kody Categorical zależą od kolejności, w jakiej proces napotkał
    # kategorie, więc do modelu zapisywanego na dysk użyj Enum, który ma stałą listę.
    #
    # Z <tt>share: true</tt> tensor korzysta z pamięci liczbowej Series bez kopii. Wymaga jednego
    # fragmentu (zob. Series#rechunk) bez braków, +dtype+ i +device+; w innym przypadku zgłasza
    # ArgumentError. Dane Polars są niezmienne, więc nie wykonuj na takim tensorze operacji
    # w miejscu (np. +add_+): zmieniłyby Series i jej kopie.
    def from_polars(data, dtype: nil, device: nil, null: :raise, share: false, as: :tensor, temporal: nil,
                    categorical: nil)
      raise ArgumentError, "Invalid as: #{as.inspect}; expected :tensor or :hash" unless %i[tensor hash].include?(as)

      types = PolarsCodes.types(temporal, categorical)
      return _polars_share(data, [dtype, device, *types, *(as if as == :hash)].any?) if share

      import = PolarsImport.new(PolarsCodes.convert(data, types))
      _polars_to_device(as == :hash ? import.to_h(null, dtype) : import.copy(null, dtype), device)
    end

    # Kategorie kolumny Categorical albo Enum: kod z <tt>from_polars(..., categorical: :codes)</tt> jest
    # pozycją w tej tablicy. Dla Series zwraca tablicę napisów, a dla DataFrame Hash z kolumnami tych typów.
    # Lista dla Categorical obejmuje też kategorie innych kolumn wczytanych w tym procesie.
    #
    #   series = Polars::Series.new(%w[b a b], dtype: Polars::Enum.new(%w[a b]))
    #   RbTorchAI.polars_categories(series) # ["a", "b"]
    def polars_categories(data)
      if data.is_a?(Polars::DataFrame)
        columns = data.get_columns.select { |series| PolarsCodes.type?(series, PolarsCodes::CATEGORICAL) }
        return columns.to_h { |series| [series.name, polars_categories(series)] }
      end
      return data.cat.get_categories.to_a if
        data.is_a?(Polars::Series) && PolarsCodes.type?(data, PolarsCodes::CATEGORICAL)

      raise TypeError, 'Expected a Categorical or Enum Polars::Series, or a Polars::DataFrame'
    end

    private

    def _polars_share(data, conversion)
      if conversion
        raise ArgumentError, 'Cannot share memory: dtype:, device:, as:, temporal: and categorical: convert ' \
                             'the data; use share: false to copy'
      end

      PolarsImport.new(data).share
    end

    def _polars_to_device(result, device)
      return result unless device

      case result
      when Hash then result.transform_values { |value| _polars_to_device(value, device) }
      when Array then result.map { |value| _polars_to_device(value, device) }
      else result.to(device, result.scalar_type)
      end
    end
  end

  # Eksport do Polars.
  class Tensor
    # Zwraca kopię danych: Polars::Series dla tensora 1D, Polars::DataFrame dla 2D i Series typu
    # Polars::Array dla większej liczby wymiarów. +name+ to nazwa Series, a +schema+ lista nazw
    # kolumn DataFrame (domyślnie column_0, column_1...). Wymaga gęstego tensora CPU bez śledzenia
    # gradientu. Typy bez odpowiednika (complex, bfloat16) zgłaszają TypeError.
    #
    #   RbTorchAI.ones([2, 2]).to_polars(schema: %w[x y])
    def to_polars(name: nil, schema: nil)
      raise ArgumentError, 'Tensor requires grad; call detach first' if requires_grad
      raise ArgumentError, "Expected a strided tensor, got #{layout}; call to_dense first" unless layout == :strided
      raise ArgumentError, "Expected a CPU tensor, got #{device}; call cpu first" unless is_cpu
      raise ArgumentError, 'Polars has no zero-dimensional data; call reshape([1]) or item' if dim.zero?

      PolarsExport.new(self).build(name, schema)
    end
  end

  # Kopiuje tensor do strumienia Arrow i przekazuje go Polars.
  class PolarsExport # :nodoc:
    DTYPES = %i[bool int8 int16 int32 int64 uint8 uint16 uint32 uint64 float16 float32 float64].freeze

    def initialize(tensor)
      dtype = tensor.scalar_type
      raise TypeError, "Polars has no type for #{dtype}; convert the tensor first" unless DTYPES.include?(dtype)

      @tensor = tensor.resolve_neg
    end

    def build(name, schema)
      return frame(name, schema) if @tensor.dim == 2
      raise ArgumentError, 'schema: applies only to 2D tensors; pass name:' if schema

      raise ArgumentError, 'Polars::Array needs non-empty inner dimensions' if @tensor.sizes.drop(1).include?(0)

      values = @tensor.contiguous
      values = values.clone if values.data_ptr == @tensor.data_ptr
      Polars::Series.new(stream([values], [name || ''], false))
    end

    private

    def frame(name, schema)
      raise ArgumentError, 'name: does not apply to 2D tensors; pass schema:' if name

      width = @tensor.sizes.last
      raise ArgumentError, 'A tensor without columns has no DataFrame' if width.zero?

      names = column_names(schema || Array.new(width) { |i| "column_#{i}" }, width)
      columns = @tensor.t.contiguous
      columns = columns.clone if columns.data_ptr == @tensor.data_ptr
      Polars::DataFrame.new(stream(columns.unbind(0), names, true))
    end

    def column_names(schema, width)
      names = schema.map(&:to_s)
      raise ArgumentError, "Expected #{width} column names, got #{names.size}" unless names.size == width
      raise ArgumentError, "Duplicate column names in #{names}" if names.uniq.size < names.size

      names
    end

    def stream(columns, names, frame)
      names = names.map { |name| name.to_s.encode(Encoding::UTF_8) }
      raise ArgumentError, 'Column names must be valid UTF-8 without null bytes' unless
        names.all? { |name| name.valid_encoding? && !name.include?("\0") }

      RbTorchAI.send(:_arrow_export, columns, names, frame)
    end
  end
  private_constant :PolarsExport
end

require_relative 'polars_data'
