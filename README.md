# RbTorch_AI

[Budowanie i instalacja na Linuksie](BUILDING_LINUX.md) · [Windows przez WSL 2](BUILDING_WINDOWS.md)

Gem `rbtorch_ai` 0.3.0 udostępnia 2715 funkcji modułu RbTorchAI i 561 metod instancji Tensor.
Sprawdzono na Linux x86_64, MRI 3.3.8, GCC i LibTorch 2.8.0 CPU (ABI C++11).
Potrzebujesz Ruby >= 3.1 z nagłówkami, make, kompilatora C++17 i rozpakowanego
[LibTorch](https://pytorch.org/get-started/locally/) z katalogami include i lib.
Zachowaj bibliotekę pod tą samą ścieżką po instalacji.

```sh
export LIBTORCH=/opt/libtorch
gem build rbtorch_ai.gemspec
gem install --local rbtorch_ai-0.3.0.gem
```

```ruby
require 'rbtorch_ai'

t = RbTorchAI
x = t.reshape(t.arange(6, dtype: :float32), [2, 3])
p t.sum(x, [1]).sizes # [2]
p t.add(x, 2).sum.item # 27.0
values, indices = t.max(x, 1)
p values.sum.item # 7.0
p indices.sum.item # 4
```

## Metody Tensor i bufory wyjściowe w 0.3.0

```ruby
require 'rbtorch_ai'

x = RbTorchAI.arange(6, dtype: :float32).reshape([2, 3])
view = x.view([6])
x.add_(1)
p view.sum.item # 21.0

out = RbTorchAI.zeros_like(x)
RbTorchAI.add_out(out, x, x, alpha: 2)
p out.sum.item # 63.0
RbTorchAI.add_outf(x, 1, 2, out)
p out.sum.item # 33.0
```

[Wygenerowany RDoc](lib/rbtorch_ai/tensor.rb) pokazuje schematy dyspozytora ATen.
W metodach instancji pomiń argument odpowiadający odbiorcy, zwykle `self`.
W wywołaniach `_out` podaj bufory na początku, w `_outf` na końcu.
Operacje z końcówką `_` modyfikują dane widoczne też przez widoki.
Konstruktor `Tensor.new(other)` współdzieli pamięć. Do niezależnej kopii użyj `other.clone`.
Bezargumentowy konstruktor tworzy niezdefiniowany tensor. Do obliczeń użyj fabryki.
Adres z `data_ptr` jest ważny tylko podczas życia danego bufora.

`register_hook` wymaga utrzymania obiektu Ruby przy życiu i wywołania bloku z GVL.
Wątek roboczy bez GVL zgłosi błąd. W tej wersji test obejmuje rejestrację bloku.
Pełna obsługa autograd jest planowana w 0.4.

## Wspólne zasady wywołań

Rejestr powstaje z publicznych nagłówków ATen 2.8.0. Przy ładowaniu rozszerzenie
sprawdza obecność wszystkich wymaganych schematów. Użyj dokładnie tej wersji.
[Sygnatury w RDoc](lib/rbtorch_ai/aten.rb) zawierają nazwy argumentów i wartości
domyślne. Wywołuj metodę Ruby z nagłówka RDoc, np. `RbTorchAI.add` dla
`add.Tensor` i `add.Scalar`. Przeciążenie wybiera pierwszy pasujący schemat.
Parametry można przekazać pozycyjnie lub przez słowa kluczowe ze schematu.
Opcje TensorOptions przekazuje się osobno, np. `dtype: :float64, device: 'cpu'`.

* Tablice reprezentują listy, kształty i wyniki wielokrotne. Wymiary SymInt przyjmują
  konkretne liczby całkowite. `nil` odpowiada pustej wartości opcjonalnej.
* `item` zwraca skalar Ruby zgodny z typem tensora. Błędne argumenty powodują
  TypeError, błędy wykonania LibTorch powodują RuntimeError. Operacje trzymają GVL.
* `from_blob([1, 2], [2])` i `for_blob([1, 2], [2]).make_tensor` kopiują płaską
  tablicę do natywnego bufora float32 CPU. Tensor współdzieli ten bufor i zachowuje
  go przy życiu. Późniejsze zmiany tablicy Ruby nie wpływają na tensor.
* Rejestracja nazwy nie gwarantuje obsługi każdego przeciążenia. Brakuje m.in.
  obiektów Generator i Storage, symbolicznych wyrażeń oraz części typów i układów.
  Dostępność jąder zależy od kompilacji LibTorch. Testowano wybrane operacje CPU.
* Funkcje modułu `clone`, `rand` i `select` mają znaczenie ATen. Nie ma jeszcze interfejsu trenowania.

## Praca ze źródłami

```sh
bundle install
# Po zmianie nagłówków lub tabel 0.2–0.3 wygeneruj rejestr i RDoc przed kompilacją.
bundle exec ruby tools/generate.rb
(cd ext/rbtorch_ai && bundle exec ruby extconf.rb && make)
bundle exec ruby -Ilib -Iext -e 'Dir["test/*_test.rb"].sort.each { |f| require_relative f }'
bundle exec rubocop
bundle exec rdoc lib
```

[Plan i tabela API](ROADMAP.md) · [Zasady projektu](KNOWLEDGE.md)

## Licencje

Autorzy [RbTorch_AI](https://github.com/InzLukaszFuszara/RbTorch_AI) udostępniają projekt na następujących zasadach.

- Kod źródłowy, testy, skrypty i przykłady kodu podlegają [GNU GPL w wersji 3](LICENSES/GPL-3.0-only.txt) (GPL-3.0-only).
- Tekst dokumentacji, w tym README, ROADMAP, KNOWLEDGE i opisy RDoc, podlega [CC BY-SA 4.0](LICENSES/CC-BY-SA-4.0.txt).
  Przy udostępnianiu podaj autorów, odnośnik do projektu i licencji oraz zaznacz wprowadzone zmiany.
  Adaptacje udostępniaj na tych samych warunkach.

Materiały pochodzące z PyTorch i sama biblioteka LibTorch zachowują
[licencję PyTorch](https://github.com/pytorch/pytorch/blob/v2.8.0/LICENSE).
