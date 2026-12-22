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
    attr_reader :values, :valid, :borrowed, :label

    def initialize(name, values, valid, borrowed)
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
      raise ArgumentError, "Invalid null: #{null.inspect}; expected :raise, :nan, :mask or a value" unless
        MODES.include?(null) || null.is_a?(Integer) || null.is_a?(Float)

      values = @frame ? matrix(null, dtype) : vector(null, dtype)
      null == :mask ? [values, mask] : values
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

    def vector(null, dtype)
      column = @columns.first
      result = column.resolve(null, dtype)
      column.borrowed && result.data_ptr == column.values.data_ptr ? result.clone : result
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

    def mask
      masks = @columns.map(&:mask)
      @frame ? RbTorchAI.stack(masks, 1) : masks.first
    end
  end
  private_constant :PolarsImport

  class << self
    # Tworzy tensor z kopią danych Polars::Series albo Polars::DataFrame.
    #
    # Series daje tensor 1D, a Series typu Polars::Array tensor wielowymiarowy. DataFrame daje
    # tensor 2D o kształcie wiersze × kolumny. Kolumny różnych typów wymagają +dtype+.
    # Typy bez odpowiednika (String, List, Struct, Decimal, daty, Categorical) zgłaszają TypeError.
    #
    # +null+ określa braki danych: +:raise+ zgłasza ArgumentError, +:nan+ wstawia NaN (typ
    # zmiennoprzecinkowy), wartość zgodna z typem wyniku wypełnia braki, a +:mask+ zwraca parę: wartości z zerami
    # w miejscu braków i tensor :bool z wartością true tam, gdzie dane są obecne.
    #
    #   RbTorchAI.from_polars(Polars::DataFrame.new({"a" => [1, nil], "b" => [0.5, 2]}), dtype: :float32, null: 0)
    #
    # Z <tt>share: true</tt> tensor korzysta z pamięci liczbowej Series bez kopii. Wymaga jednego
    # fragmentu (zob. Series#rechunk) bez braków, +dtype+ i +device+; w innym przypadku zgłasza
    # ArgumentError. Dane Polars są niezmienne, więc nie wykonuj na takim tensorze operacji
    # w miejscu (np. +add_+): zmieniłyby Series i jej kopie.
    def from_polars(data, dtype: nil, device: nil, null: :raise, share: false)
      if share
        raise ArgumentError, 'Cannot share memory: dtype: and device: convert the data; use share: false to copy' if
          dtype || device

        return PolarsImport.new(data).share
      end

      result = PolarsImport.new(data).copy(null, dtype)
      return result unless device

      moved = [*result].map { |tensor| tensor.to(device, tensor.scalar_type) }
      result.is_a?(Array) ? moved : moved.first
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
