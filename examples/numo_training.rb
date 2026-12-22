# frozen_string_literal: true

# Klasyfikacja punktów z tablic Numo::NArray.
#   gem install numo-narray-alt
#   ruby examples/numo_training.rb
require 'rbtorch_ai/numo'

Numo::NArray.srand(1)
RbTorchAI.manual_seed(1)

# Klasa 1: punkty wewnątrz koła o promieniu 0,8.
points = (Numo::SFloat.new(4000, 2).rand * 2) - 1
labels = Numo::Int64.cast((points**2).sum(axis: 1) < 0.64)

data = RbTorchAI::Data
dataset = data::Datasets::NumoDataset.new(points[0...3000, true], labels[0...3000]).map(data::Transforms::Stack.new)
loader = data.make_data_loader(dataset, 100)

nn = RbTorchAI::Nn
model = nn::Sequential.new(nn::LinearImpl.new(2, 32), nn::ReLUImpl.new, nn::LinearImpl.new(32, 2))
optimizer = RbTorchAI::Optim::Adam.new(model.parameters, lr: 0.01)

15.times do
  batch = loader.begin
  until batch == loader.end
    optimizer.zero_grad
    nn::Functional.cross_entropy(model.forward(batch.get.data), batch.get.target).backward
    optimizer.step
    batch.increment
  end
end

# Wynik wraca do Numo.
scores = RbTorchAI::NoGradGuard.new { model.forward(RbTorchAI.from_numo(points[3000..-1, true].dup)) }.to_numo
predictions = scores[true, 1] > scores[true, 0]
accuracy = predictions.eq(labels[3000..]).count_true.fdiv(1000)
puts format('Trafność na danych testowych: %<accuracy>.3f', accuracy: accuracy)
