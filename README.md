# RbTorch_AI

Gem `rbtorch_ai` 0.1.0 udostępnia 39 metod LibTorch przez natywne rozszerzenie Ruby.
Sprawdzono na Linux x86_64, MRI 3.3.8, GCC i LibTorch 2.8.0 CPU (ABI C++11).
Potrzebujesz Ruby >= 3.1 z nagłówkami, make, kompilatora C++17 i rozpakowanego
[LibTorch](https://pytorch.org/get-started/locally/) z katalogami include i lib.
Zachowaj bibliotekę pod tą samą ścieżką po instalacji.

```sh
export LIBTORCH=/opt/libtorch
gem build rbtorch_ai.gemspec
gem install --local rbtorch_ai-0.1.0.gem
```

```ruby
require 'rbtorch_ai'

x = RbTorchAI.ones([2, 3])
p x.add(x).sum.item # 12.0
p x.flatten.sizes   # [6]
```

Fabryki przyjmują tylko kształt i używają domyślnego typu CPU (float32).
Operacje dwuargumentowe wymagają drugiego tensora. Redukcje obejmują cały tensor.
`item` zwraca Float dla jednego elementu. Błędy LibTorch trafiają do RuntimeError.
Wywołania trzymają GVL. Nie obsługujemy jeszcze trenowania ani wyboru urządzenia.

## Praca ze źródłami

```sh
bundle install
(cd ext/rbtorch_ai && bundle exec ruby extconf.rb && make)
bundle exec ruby -Ilib -Iext test/tensor_test.rb
bundle exec rubocop
bundle exec rdoc lib
```

[Plan i tabela API](ROADMAP.md) · [Zasady projektu](KNOWLEDGE.md)
