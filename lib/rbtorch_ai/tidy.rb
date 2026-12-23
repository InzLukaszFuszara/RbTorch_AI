# frozen_string_literal: true

# Wcześniejsze zwalnianie tensorów. To rozszerzenie gema, a nie część PyTorch C++ API.
module RbTorchAI
  # Wykonuje blok i zwraca jego wynik. Po bloku od razu zwalnia tensory, które powstały w nim w bieżącym
  # wątku, zamiast czekać na GC. Zostają tensory z wyniku bloku (Tensor albo Array, Hash i Struct z tensorami,
  # także zagnieżdżone) i przekazane do keep.
  #
  #   loss = RbTorchAI.tidy do
  #     output = model.forward(x)
  #     RbTorchAI::Nn::Functional.mse_loss(output, y).tap(&:backward).item
  #   end
  #
  # Zwolniony obiekt Tensor jest niezdefiniowany (+defined+ zwraca false). Pamięć, z której korzysta też
  # LibTorch (parametry, gradienty, graf, widoki), żyje dalej. Tensory zapisane w bloku w zmiennych instancji
  # lub zewnętrznych tablicach przekaż do keep, a model i zbiór danych utwórz przed blokiem. Bloki można
  # zagnieżdżać: wynik wewnętrznego należy do zewnętrznego. W bloku nie przełączaj włókien (Fiber).
  def self.tidy
    raise LocalJumpError, 'no block given (tidy)' unless block_given?

    _tidy { each_tensor(yield) { |tensor| _keep_tensor(tensor, false) } }
  end

  # Zachowuje tensor (albo tensory w Array, Hash i Struct) po zakończeniu wszystkich bloków tidy. Zwraca argument.
  def self.keep(value)
    each_tensor(value) { |tensor| _keep_tensor(tensor, true) }
  end

  def self.each_tensor(value, &block)
    case value
    when Tensor then yield value
    when Array, Struct then value.each { |item| each_tensor(item, &block) }
    when Hash then value.each_value { |item| each_tensor(item, &block) }
    end
    value
  end
  private_class_method :each_tensor
end
