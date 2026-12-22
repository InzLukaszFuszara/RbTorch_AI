# frozen_string_literal: true

# Plik Parquet → model → predykcje zapisane jako kolumna Polars.
#   gem install polars-df
#   ruby examples/polars_training.rb
require 'rbtorch_ai/polars'
require 'tmpdir'

# Dane: metraż, wiek i dzielnica mieszkania oraz jego cena w tysiącach.
def write_flats(path, count)
  random = Random.new(1)
  bonus = { 'centrum' => 300, 'nowe' => 100, 'stare' => 0 }
  flats = Array.new(count) do
    area = random.rand(25.0..120.0)
    age = random.rand(0..80)
    district = bonus.keys.sample(random: random)
    price = (area * 10) - (age * 2) + bonus[district] + random.rand(-20.0..20.0)
    { 'metraz' => area, 'wiek' => age, 'dzielnica' => district, 'cena' => price }
  end
  Polars::DataFrame.new(flats).write_parquet(path)
end

def step(model, optimizer, batch)
  optimizer.zero_grad
  loss = (model.forward(batch.data).squeeze(1) - batch.target).square.mean
  loss.backward
  optimizer.step
  loss.item
end

# Średni błąd każdej epoki.
def train(model, batches, epochs)
  optimizer = RbTorchAI::Optim::Adam.new(model.parameters, lr: 0.01)
  Array.new(epochs) do
    losses = batches.each.map { |batch| step(model, optimizer, batch) }
    losses.sum / losses.size
  end
end

RbTorchAI.manual_seed(1)
Dir.mktmpdir do |dir|
  path = File.join(dir, 'mieszkania.parquet')
  write_flats(path, 20_000)

  # Polars przygotowuje cechy leniwie, a plik jest czytany partiami w trakcie epoki.
  features = %w[metraz wiek centrum nowe]
  flats = Polars.scan_parquet(path).with_columns(
    Polars.col('metraz') / 100, Polars.col('wiek') / 100,
    (Polars.col('dzielnica') == 'centrum').alias('centrum'), (Polars.col('dzielnica') == 'nowe').alias('nowe'),
    (Polars.col('cena') / 1000).cast(Polars::Float32)
  )
  batches = RbTorchAI::Data::Datasets::PolarsBatches.new(flats, features: features, label: 'cena', batch_size: 256,
                                                                dtype: :float32)

  nn = RbTorchAI::Nn
  model = nn::Sequential.new(nn::LinearImpl.new(4, 16), nn::ReLUImpl.new, nn::LinearImpl.new(16, 1))
  losses = train(model, batches, 5)
  puts format('Błąd średniokwadratowy: %<first>.4f → %<last>.4f', first: losses.first, last: losses.last)

  # Predykcje wracają do Polars jako kolumna.
  frame = flats.collect
  predictions = RbTorchAI::NoGradGuard.new { model.forward(RbTorchAI.from_polars(frame.select(features), dtype: :float32)) }
  result = frame.with_columns(predictions.squeeze(1).to_polars(name: 'predykcja'))
  result.write_parquet(File.join(dir, 'predykcje.parquet'))
  error = (result['predykcja'] - result['cena']).abs.mean * 1000
  puts format('Średnia pomyłka: %<error>.1f tys.', error: error)
  puts Polars.read_parquet(File.join(dir, 'predykcje.parquet')).select('dzielnica', 'cena', 'predykcja').head(3)
end
