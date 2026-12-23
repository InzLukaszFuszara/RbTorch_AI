# RbTorch_AI

[Budowanie i instalacja na Linuksie](BUILDING_LINUX.md) · [Windows x64 MSVC lub WSL 2](BUILDING_WINDOWS.md) · [Tutoriale](https://inzlukaszfuszara.github.io/RbTorch_AI/)

Zaczynasz? 35 tutoriali po polsku i angielsku, od pierwszego tensora po transformer, jest na stronie
[inzlukaszfuszara.github.io/RbTorch_AI](https://inzlukaszfuszara.github.io/RbTorch_AI/). Bez internetu otwórz w przeglądarce plik docs/index.html z repozytorium.

Gem `rbtorch_ai` 2.15.0 udostępnia operacje ATen, typy c10, autograd, 100 funkcji sieci neuronowych, moduły torch::nn, dane, optymalizatory, serializację, strumienie urządzeń, rejestrację operatorów i rozszerzenia (c10d, AOTInductor, CPython).
Wersja 1.1.0 wprowadza natywną konfigurację Windows x64 dla Ruby MSVC i LibTorch CPU.
Wersja 1.2.0 dodaje [inwentaryzację API](audit/README.md#wersja-120) bez zmian w interfejsie Ruby.
Wersja 1.3.0 dodaje C10::IValue, kolekcje, konkretne wartości SymInt, SymFloat i SymBool oraz rozszerza TensorOptions.
Wersja 1.4.0 przypisuje interfejs Ruby wszystkim 8819 publicznym deklaracjom ATen i Tensor ([etap 1.4](ROADMAP.md#14--aten-i-tensor)).
Wersja 1.5.0 domyka autograd: 431 deklaracji torch::autograd (Function, kontekst, węzły, hooki, zapisane tensory, profiler), silnik działa bez GVL ([etap 1.5](ROADMAP.md#15--autograd)).
Wersja 1.6.0 domyka torch::nn: 2539 deklaracji (139 natywnych klas Options z getterami i setterami, moduły z obiektem opcji, kontenery, functional, init i utils), 316/316 przypadków zgodnych z C++ ([etap 1.6](ROADMAP.md#16--sieci-neuronowe)).
Wersja 1.7.0 domyka trening i dane: 565 deklaracji torch::optim i torch::data (12 natywnych klas Options i ParamState, widoki stanu optymalizatora, archiwa, harmonogram z Ruby, TensorDataset, Stack, ChunkDataset z wątkami Ruby), 57/57 przypadków zgodnych z C++ ([etap 1.7](ROADMAP.md#17--trening-i-dane)).
Wersja 1.8.0 domyka TorchScript i serializację: 1480 deklaracji torch::jit i torch::serialize (moduły, metody, kompilacja, IR grafów, interpreter, frontend, tracer, pickle, archiwa z plikami dodatkowymi), 28/28 przypadków zgodnych z C++, archiwa C++ czytane w Ruby i odwrotnie ([etap 1.8](ROADMAP.md#18--torchscript-i-serializacja)).
Wersja 1.9.0 domyka rozszerzenia i konfiguracje sprzętowe: 1254 z 1277 deklaracji (rejestracja operatorów i klas własnych, Stable ABI, c10d, AOTInductor, compiled autograd, CPython, CUDA i XPU) ma ścieżkę Ruby, 15/15 przypadków zgodnych z C++, a [macierz wariantów](audit/hardware-1.9.tsv) zapisuje wynik budowy, instalacji i „brak sprzętu” dla CUDA i XPU ([etap 1.9](ROADMAP.md#19--rozszerzenia-i-konfiguracje-sprzętowe)).
Wersja 2.0.0 zamyka plan 1.2–2.0: 18726 z 18740 publicznych deklaracji LibTorch 2.8.0 ma ścieżkę Ruby, a [tabela C++ → Ruby](audit/api-2.0.tsv) z [podsumowaniem](audit/api-2.0-summary.tsv) podaje dla każdego ID wiązanie i dowód zachowania. Pełna weryfikacja nie jest zakończona, patrz [znane ograniczenia](#znane-ograniczenia-200) i [CHANGELOG](CHANGELOG.md).
Wersja 2.2.0 przechodzi na LibTorch 2.15.0 (C++20): usuwa metody API, które LibTorch usunął (m.in. nazwane wymiary `Dimname`), patrz [CHANGELOG](CHANGELOG.md#220) i [plan 2.1–2.6](ROADMAP.md#plan-aktualizacji-do-libtorch-215-2126).
Wersja 2.3.0 odtwarza zakres publicznego API dla LibTorch 2.15.0: 18899 ID, z czego 17886 ma wiązanie z 2.0.0, a ID dodane lub zmienione w 2.15 trafiły do tabel otwartych etapów 2.4–2.6 ([CHANGELOG](CHANGELOG.md#230)).
Wersja 2.4.0 domyka c10 (3639 ID) i ATen/Tensor (8668 ID) dla LibTorch 2.15.0: nowe operatory, akceleratory, konfiguracja alokatora, fake tensory i 13 metod niedostępnych od 2.2.0 ([CHANGELOG](CHANGELOG.md#240)). Autograd, TorchScript i rozszerzenia z 2.15 dochodzą w etapach 2.5 i 2.6.
Wersja 2.5.0 domyka autograd (467 ID) i TorchScript (1492 ID) dla LibTorch 2.15.0: `grad_dtype`, hooki tworzenia węzłów, nowe pola profilera, `Jit.pop` z typami, `ErrorReport::Calls`; referencje C++ autogradu, nn, treningu i TorchScript powtórzono na 2.15.0 ([CHANGELOG](CHANGELOG.md#250)).
Wersja 2.6.0 kończy przejście na LibTorch 2.15.0: 18884 z 18899 publicznych deklaracji ma ścieżkę Ruby (otwarte: 15 ID XPU), warianty CUDA 13.2 i CPython budują się i ładują, obliczeń na GPU i Windows x64 nie sprawdzono ([CHANGELOG](CHANGELOG.md#260)).
Wersja 2.7.0 dodaje opcjonalną wymianę danych z [Numo::NArray](#numonarray) ([CHANGELOG](CHANGELOG.md#270)).
Wersja 2.8.0 dodaje wspólną pamięć z Numo bez kopiowania i zbiór `NumoDataset` ([CHANGELOG](CHANGELOG.md#280)).
Wersja 2.9.0 dodaje opcjonalną wymianę danych z [Polars](#polars) ([CHANGELOG](CHANGELOG.md#290)).
Wersja 2.10.0 dodaje zbiory `PolarsDataset` i `PolarsBatches` ([CHANGELOG](CHANGELOG.md#2100)).
Wersja 2.10.1 naprawia [podklasy Ruby modułów](#własny-moduł) ([CHANGELOG](CHANGELOG.md#2101)).
Wersja 2.10.2 naprawia budowę na Windows (MSVC) i z Ruby 3.1 ([CHANGELOG](CHANGELOG.md#2102)).
Wersja 2.11.0 dodaje opcjonalną wymianę [bajtów](#bajty), z której korzysta most ROS 2 ([CHANGELOG](CHANGELOG.md#2110)).
Wersja 2.15.0 dodaje [wcześniejsze zwalnianie pamięci](#zwalnianie-pamięci) i skraca budowę, 2.14.0 przyspieszyła [partie danych](#wydajność), 2.13.0 wykonuje duże obliczenia [bez blokady Ruby](#wątki), a 2.12.0 przyspieszyła wywołania operatorów ([CHANGELOG](CHANGELOG.md#2150)).
[CI](.github/workflows/ci.yml) buduje gem i uruchamia testy oraz tutoriale na Ruby 3.1, 3.2, 3.3, 3.4 i 4.0: Ubuntu 24.04 x86_64 i ARM64 (GCC 13), Windows Server 2022 (MSVC)
i Linux z MSVC w Wine, zawsze z LibTorch 2.15.0 CPU. Uruchom je ręcznie w zakładce Actions. Wersje do 2.0.0 sprawdzano z LibTorch 2.8.0.
Potrzebujesz Ruby >= 3.1 z nagłówkami, make, kompilatora C++20 i rozpakowanego
[LibTorch](https://pytorch.org/get-started/locally/) z katalogami include i lib.
Zachowaj bibliotekę pod tą samą ścieżką po instalacji. Na Ubuntu 24.04 (pełny opis: [BUILDING_LINUX.md](BUILDING_LINUX.md)):

```sh
sudo apt update
sudo apt install -y build-essential ruby-full ruby-dev python3-pip curl
curl -fsSLO https://raw.githubusercontent.com/InzLukaszFuszara/RbTorch_AI/main/tools/libtorch_fetch.py
python3 -B libtorch_fetch.py 2.15.0 "$HOME/.local/opt/libtorch"
export LIBTORCH="$HOME/.local/opt/libtorch/libtorch-2.15.0-cpu"
export MAKEFLAGS="-j4"
gem install --user-install --no-document rbtorch_ai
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

## Bajty

Do wymiany danych z biblioteką C, plikiem albo wiadomością ROS 2 wczytaj `rbtorch_ai/bytes`. Elementy są w napisie
wierszami, bez przerw, w kolejności bajtów procesora. Obie metody kopiują dane i nie tworzą obiektów Ruby dla liczb:

```ruby
require 'rbtorch_ai/bytes'

x = RbTorchAI.from_bytes([1.0, 2.0, 3.0, 4.0].pack('d*'), [2, 2], :float64, dtype: :float32)
p x.sizes # [2, 2]
p x.to_bytes(dtype: :float64).unpack('d*') # [1.0, 2.0, 3.0, 4.0]
```

`to_bytes` wymaga gęstego tensora CPU bez śledzenia gradientu. Gemy
[rbros2_emulator, rbros2_mujoco_bridge i rbros2_torch_bridge](https://github.com/InzLukaszFuszara/RbBridgesAndEmu_AI)
łączą w ten sposób RbTorch_AI z ROS 2 i MuJoCo, także w środowiskach uczenia ze wzmocnieniem.

## Numo::NArray

Obsługa jest opcjonalna: `require 'rbtorch_ai'` nie wczytuje Numo. Zainstaluj
[numo-narray-alt](https://github.com/yoshoku/numo-narray-alt) (Ruby >= 3.2) i wczytaj `rbtorch_ai/numo`.

```ruby
require 'rbtorch_ai/numo'

narray = Numo::SFloat[[1, 2], [3, 4]]
x = RbTorchAI.from_numo(narray, dtype: :float64)
p x.sizes # [2, 2]
p (x * 2).to_numo.to_a # [[2.0, 4.0], [6.0, 8.0]]
y = RbTorchAI.tensor(narray, requires_grad: true)
p y.detach.to_numo.class # Numo::SFloat
```

Obie konwersje domyślnie kopiują dane i zachowują kształt oraz typ, `Numo::Bit` odpowiada `:bool`.
`to_numo` wymaga gęstego tensora CPU bez śledzenia gradientu. `Numo::RObject` nie ma odpowiednika,
a typy bez klasy Numo (np. `:float16`) wymagają `to_numo(dtype: :float32)`.
Metody nie należą do PyTorch C++ API i nie wchodzą do pokrycia sygnatur.

Od 2.8.0 `share: true` pomija kopię, a gdy to niemożliwe (np. nieciągły widok, `Numo::Bit`, `dtype:`), zgłasza ArgumentError:

```ruby
x = RbTorchAI.from_numo(narray, share: true)
x.mul_(10)
p narray.to_a # [[10.0, 20.0], [30.0, 40.0]]
view = x.to_numo(share: true) # pierwszy zapis w view tworzy jej własną kopię

labels = Numo::Int64[0, 1]
dataset = RbTorchAI::Data::Datasets::NumoDataset.new(narray, labels)
p dataset.get(1).target.item # 1
```

Nie wywołuj `free` ani `store_binary` na tablicy, z której korzysta tensor: zwalniają one wspólną pamięć,
a gem nie może tego wykryć.

## Polars

Zainstaluj [polars-df](https://github.com/ankane/ruby-polars) (Ruby >= 3.3) i wczytaj `rbtorch_ai/polars`.

```ruby
require 'rbtorch_ai/polars'

frame = Polars::DataFrame.new({ 'a' => [1, 2, nil], 'b' => [0.5, 1.5, 2.5] })
x = RbTorchAI.from_polars(frame, dtype: :float32, null: 0)
p x.sizes # [3, 2]
values, mask = RbTorchAI.from_polars(frame['a'], null: :mask)
p mask.sum.item # 2
p (x * 2).to_polars(schema: frame.columns)['b'].to_a # [1.0, 3.0, 5.0]
p RbTorchAI.arange(3).to_polars(name: 'id').to_a # [0, 1, 2]
```

`Series` daje tensor 1D (typ `Polars::Array` wielowymiarowy), a `DataFrame` tensor wiersze × kolumny.
Domyślnie braki danych zgłaszają ArgumentError; `null:` przyjmuje też `:nan`, wartość albo `:mask`.
Kolumny różnych typów wymagają `dtype:`. Typy bez odpowiednika (tekst, listy, Decimal) zgłaszają TypeError.
Dane są kopiowane. `from_polars(series, share: true)` pomija kopię dla liczbowej `Series` bez braków i z jednym
fragmentem; dane Polars są niezmienne, więc nie wykonuj na takim tensorze operacji w miejscu.

Od 2.10.0 `as: :hash` daje osobny tensor dla każdej kolumny, `temporal: :integer` zamienia daty i czas na `:int64`,
a `categorical: :codes` zamienia `Categorical` i `Enum` na numery kategorii:

```ruby
kinds = Polars::Series.new('k', %w[pies kot pies], dtype: Polars::Enum.new(%w[kot pies]))
p RbTorchAI.from_polars(kinds, categorical: :codes).unbind(0).map(&:item) # [1, 0, 1]
p RbTorchAI.polars_categories(kinds) # ["kot", "pies"]
```

Kody `Categorical` zależą od kolejności, w jakiej proces napotkał kategorie. Do modelu zapisywanego na dysk użyj `Enum`.

`PolarsDataset` trzyma `DataFrame` jako tensory, a `PolarsBatches` czyta partie z `LazyFrame` bez wczytania całości:

```ruby
datasets = RbTorchAI::Data::Datasets
table = Polars::DataFrame.new({ 'a' => (0...10).to_a, 'b' => [0.5] * 10, 'y' => [0, 1] * 5 })
dataset = datasets::PolarsDataset.new(table, features: %w[a b], label: 'y', dtype: :float32)
loader = RbTorchAI::Data.make_data_loader(dataset, 4) # losowa kolejność wierszy
p loader.begin.get.data.sizes # [4, 2]

batches = datasets::PolarsBatches.new(table.lazy, features: %w[a b], label: 'y', batch_size: 4, dtype: :float32)
batches.each { |batch| p batch.target.sizes } # [4], [4], [2]
```

Partia to gotowy `Example` z tensorami, bez `Transforms::Stack`. Zamiast `table.lazy` podaj np. `Polars.scan_parquet(path)`.
Pełne przykłady: [Parquet → model → predykcje](examples/polars_training.rb) i [trening z Numo](examples/numo_training.rb).

## Sprawdzone wersje Numo i Polars

| Gem | Wersja | System | Wynik |
|---|---|---|---|
| numo-narray-alt | 0.12.1 | Linux x86_64, Ruby 3.3 | działa |
| numo-narray | 0.9.2.1 | Linux x86_64, Ruby 3.3 | działa |
| polars-df | 0.27.1 | Linux x86_64, Ruby 3.3 | działa |
| wszystkie | — | Windows (Ruby MSVC) | niesprawdzone, bez obsługi |

Na Windows użyj WSL 2, które działa jak Linux. Gem RbTorch_AI wymaga tam Ruby MSVC (`x64-mswin64`), a gotowe pakiety
polars-df są dla `x64-mingw-ucrt`.

Nowe wydanie sprawdź tak: zmień wersję w grupie `interop` pliku Gemfile, uruchom `bundle install`, potem
`bundle exec ruby -Ilib test/numo_test.rb`, `bundle exec ruby -Ilib test/polars_test.rb` i oba przykłady. Po sukcesie dopisz wiersz do tabeli.

## Znane ograniczenia 2.0.0

Wersja 2.0.0 nie potwierdza 100% zgodności z LibTorch 2.8.0. Otwarte pozycje:

* 14 funkcji `c10::xpu` jest skompilowanych, ale nie zostały zlinkowane ani uruchomione (brak libtorch_xpu i GPU Intel).
* Obliczenia CUDA i XPU na GPU oraz wszystkie warianty Windows x64 (CPU, CUDA, XPU) nie zostały wykonane w 2.0.0.
* Dowód zachowania per ID: 1444 ID c10 i 726 ID ATen bez testu, 454 ID ATen tylko z oczekiwanym błędem,
  716 ID ATen z jądrem spoza profilu CPU; etapy 1.5–1.9 (6269 ID) mają tylko przypadki referencyjne etapu.
* Hooki pack/unpack zapisanych tensorów nie są zakotwiczone dla GC (są korzeniami), więc cykl Proc–tensor nie jest zwalniany automatycznie.
* 9 deklaracji bez eksportu w LibTorch 2.8.0 przeniesiono do statusu internal ([uzasadnienie](audit/non-public.tsv)); ich metody Ruby zgłaszają NotImplementedError.

## Audyt API 1.0

Wersja 2.0.0 służy do weryfikacji zgodności z LibTorch 2.8.0.
[Audyt sygnatur](audit/README.md) opisuje zakres sprawdzony i otwarte braki.

```ruby
require 'rbtorch_ai'

x = RbTorchAI.full([2], 3.0, requires_grad: true)
(x * x).sum.backward
x.grad.sum.item # => 12.0
x.grad[-1].item # => 6.0

rng = RbTorchAI::Generator.new(42)
samples = RbTorchAI.randn([8], generator: rng)
spectrum = RbTorchAI::Fft.rfft(samples)
p spectrum.sizes # [5]
p RbTorchAI::Special.erf(samples).sizes # [8]

layer = RbTorchAI::Nn::LinearImpl.new(3, 2)
RbTorchAI::Nn::Init.xavier_uniform_(layer.parameters.first)
flat = RbTorchAI::Nn::Utils.parameters_to_vector(layer.parameters)
p flat.numel # 8
```

Fabryka `tensor` przyjmuje skalar lub prostokątną tablicę wartości jednego
typu. Dla liczb po lewej stronie Ruby używa `Tensor#coerce` tam, gdzie
operator na to pozwala. Do porównań elementowych użyj `eq` i `ne`.

```ruby
x = RbTorchAI.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad: true)
(5 - x).sum.backward
p x.grad[0][0].item # -1.0
bits = RbTorchAI.tensor([2, 3])
mask = RbTorchAI::Scalar.new(1) & bits
```

`RbTorchAI::Jit.load` wczytuje **wyłącznie zaufane modele TorchScript**.
Wczytanie obcego archiwum może prowadzić do wykonania kodu.
Źródłem może być ścieżka, binarny strumień z metodą read (wczytywany w całości)
albo obiekt ReadAdapter z metodami `size` i `read(pos, n, what)`. Hash `extra_files:`
podaje nazwy plików dodatkowych i po wczytaniu zawiera ich treść. `forward` i `Method#call`
przyjmują argumenty pozycyjne i nazwane; wyniki typu tuple są zwracane jako tablice.
`save` zapisuje do ścieżki albo strumienia z metodą write, także z plikami dodatkowymi.

```ruby
files = { 'meta.txt' => '' }
model = RbTorchAI::Jit.load('model.pt', device: :cpu, extra_files: files)
model.eval
result = model.forward(x, bias: 1.5)
model.save('copy.pt', extra_files: { 'meta.txt' => files['meta.txt'] })
```


Indeksowanie `x[i]` zwraca widok w pierwszym wymiarze.
Metody `sym_*` odczytują wyłącznie konkretne wartości SymInt.

`Fft` i `Special` przekazują argumenty do odpowiednich operatorów ATen.
Warianty `_out` przyjmują bufor wyjściowy jako pierwszy argument.
`Tensor#storage` zwraca współdzielony obiekt `C10::Storage`. Metoda
`nbytes` na tensorze opisuje jego logiczny rozmiar, a na pamięci rozmiar alokacji.
`Nested` przyjmuje listę tensorów. Parametry `dtype:` i `device:` są nazwane.
Generator CPU można klonować, zapisywać jego stan metodą `get_state`
i przywracać przez `set_state`. Operacje na przesunięciu generatora
zależą od urządzenia i na CPU mogą zgłaszać wyjątek.

## Rejestracja i Stable w 0.9.0

```ruby
require 'rbtorch_ai'

lib = RbTorchAI::Library.new(:def, 'ruby_demo')
begin
  lib.def('square(Tensor x) -> Tensor') { |x| x.square }
  input = RbTorchAI::Stable.full([2], 3)
  result = RbTorchAI::Stable.call_dispatcher('ruby_demo::square', '', [input])
  p result.get.sum.item # 18
ensure
  lib.close
end
```

`Library.new(kind, namespace, key = nil)` przyjmuje `:def`, `:fragment` albo
`:impl` i klucz dyspozytora, np. `:CPU`. Rejestracje operatorów są globalne.
Zachowaj bibliotekę przez cały czas używania operatorów. `reset` usuwa wpisy,
`close` zwalnia bibliotekę. Metody `def` i `impl` przyjmują blok lub
`CppFunction`. Jądra Ruby działają w wątkach Ruby i same przejmują GVL. Argumenty tensorowe to
`RbTorchAI::Tensor`, a wiele wyników zwraca się jako tablicę. Obie fabryki
boxed korzystają z funktora C++. Wariant unboxed obsługuje Tensor → Tensor.

`Library#class_` oraz `Class_.new(namespace, name)` rejestrują specjalizację
TorchScript z jednym polem tensorowym i konstruktorem przyjmującym tensor.
Jedną specjalizację C++ można zarejestrować raz na proces. Jej metody
i bloki pozostają zarejestrowane przez cały czas życia procesu. Metody
instancyjne otrzymują wartość pola i zwracają tensor. `def_pickle` zapisuje pole.
`OrderedDict` ma klucze tekstowe, wartości Ruby i iteratory po kopiach wpisów.
Liczba całkowita w `[]` wybiera wpis po pozycji, a napis wybiera wartość po kluczu.

### Zakres ABI

LibTorch 2.8 ma ograniczone nagłówki torch::stable. `Stable::Tensor.new(tensor)`
tworzy natywny uchwyt współdzielący dane. `get` udostępnia tensor ATen.
`dim`, `size`, `stride`, `numel`, `data_ptr`, `is_contiguous`, `is_cuda`
i indeks urządzenia odczytywane są przez stabilny uchwyt.
Pozostałe metadane i operacje używają ATen lub c10, z konwencjami argumentów
tego gema. Zmiana LibTorch może wymagać ponownej kompilacji.
`SymInt` obsługuje liczby całkowite mieszczące się bezpośrednio w słowie.
`Generator` tworzy generator CPU. `parallel_for` dzieli przedział w ATen,
a następnie wykonuje bloki Ruby kolejno z GVL, bez gwarancji kolejności przedziałów.

Konwersje `*_to_pyobject` i `*_from_pyobject` oraz `is_tensor_pyobject` wymagają
[wariantu z CPythonem](BUILDING_LINUX.md#opcjonalna-integracja-z-cpythonem).
Wariant domyślny zgłasza dla nich NotImplementedError. Pozostałe funkcje działają
bez instalacji Pythona.

## Serializacja i akceleratory w 0.8.0

```ruby
require 'rbtorch_ai'

weights = RbTorchAI.ones([2, 3])
RbTorchAI.save(weights, 'weights.pt')
restored = RbTorchAI.load('weights.pt', device: :cpu)
p restored.sizes # [2, 3]

out = RbTorchAI::Serialize::OutputArchive.new
out.write('weights', weights)
out.write('epoch', 3)
out.save_to('checkpoint.pt')

input = RbTorchAI::Serialize::InputArchive.new.load_from('checkpoint.pt')
p input.read('epoch', :value) # 3
p input.read('weights').sum.item # 6.0
input.close
```

Wczytuj wyłącznie zaufane archiwa LibTorch. `RbTorchAI.load([], path)` wczytuje
listę tensorów. Dla modułu lub optymalizatora podaj istniejący obiekt
i ścieżkę, np. `RbTorchAI.load(model, path)`. Przenoszenie między urządzeniami
przez `device:` dotyczy tensorów i ich list. `load_from` i `save_to` obsługują
też binarne IO przez bufor w pamięci. `read` i `try_read` przyjmują opcjonalny
tensor docelowy, podarchiwum lub `:value` dla napisów, liczb i wartości logicznych.
Dla buforów tensorowych użyj `is_buffer: true` przy zapisie i odczycie.

```ruby
stream = RbTorchAI::C10::Stream.new(:cpu)
copy = RbTorchAI::C10::Stream.unpack3(*stream.pack3)
p copy == stream # true
p RbTorchAI::Cuda.device_count
p RbTorchAI::Xpu.is_available
```

Wariant CPU pozwala sprawdzać dostępność urządzeń. Specjalizowane strumienie
wymagają [kompilacji z właściwym SDK](BUILDING_LINUX.md#opcjonalne-akceleratory).
W LibTorch 2.8 `is_capturing` działa przez CUDA Runtime, a `native_handle`
przez CUDA lub SYCL. Brak obsługi powoduje wyjątek. Właściwości GPU to hash
z nazwą, wersją architektury, pamięcią, rozmiarem grupy wątków i liczbą
multiprocesorów. Uchwyty bibliotek i kolejek są adresami bez przeniesienia
własności. Do `get_stream_from_external` podawaj wyłącznie ważny, żywy uchwyt
dla wskazanego urządzenia. `unpack3` służy do odtwarzania identyfikatorów
z `pack3` w tym samym procesie. `wait(event)` wymaga obiektu z metodą `block(stream)`.

## Dane i optymalizatory w 0.7.0

```ruby
require 'rbtorch_ai'

model = RbTorchAI::Nn::LinearImpl.new(3, 1)
optimizer = RbTorchAI::Optim::Adam.new(model.parameters, lr: 0.001)
dataset = RbTorchAI::Data::Datasets::MNIST.new('/data/mnist', :train)
sampler = RbTorchAI::Data::Samplers::RandomSampler.new(dataset.size)
loader = RbTorchAI::Data::StatelessDataLoader.new(dataset, sampler, 32)
begin
  it = loader.begin
  until it == loader.end
    batch = it.get
    p batch.first.target.item
    it.increment
  end
ensure
  loader.join
end
```

Dla MNIST użyj katalogu z rozpakowanymi plikami IDX. `get` iteratora zwraca
tablicę przykładów, chyba że przekształcenie partii zmienia jej typ.
`DataLoaderOptions.new(32).workers(2).max_jobs(4).drop_last(true)` włącza
odczyt równoległy. Domyślnie odczyt jest synchroniczny. Limit `timeout`
w milisekundach dotyczy oczekiwania na pracownika. Przy wielu wątkach
współdzielony zbiór musi zapewniać bezpieczny odczyt.

```ruby
optimizer.zero_grad
loss = model.forward(RbTorchAI.ones([2, 3])).square.mean
loss.backward
optimizer.step
p optimizer.param_groups.first.options.get_lr
```

LibTorch wykonuje SGD, Adam, AdamW, RMSprop, Adagrad i LBFGS, harmonogramy
StepLR i ReduceLROnPlateauScheduler, samplery, odczyt MNIST i Normalize.
W przypadku LBFGS przekaż do `step` blok zerujący gradienty, obliczający
stratę, wywołujący `backward` i zwracający tensor straty. LibTorch może
wywołać go wielokrotnie. LBFGS obsługuje jedną grupę parametrów.

Klasy szablonowe zbiorów, iteratory, ładowanie partii i bloki to adaptery
Ruby. StreamSampler zwraca BatchSize (porównywalny z Integer).
`param_groups` udostępnia kopie list parametrów z aktywnymi widokami opcji.

Od 1.7.0 opcje i stan mają klasy C++ z polami nagłówków (`SGDOptions`, `AdamParamState`, ...).
`state` zwraca widoki stanu indeksowane oryginalnymi tensorami Ruby, a zmiana pola zmienia
stan w LibTorch. `save`/`load` przyjmują archiwum `Serialize::OutputArchive`/`InputArchive`
albo ścieżkę. ChunkDataset wymaga `ChunkDatasetOptions` i czyta porcje w wątkach Ruby jak C++.

```ruby
options = RbTorchAI::Optim::SGDOptions.new(0.1).momentum(0.9).nesterov(true)
optimizer = RbTorchAI::Optim::SGD.new(model.parameters, options)
optimizer.defaults.lr = 0.05 # widok opcji domyślnych
archive = RbTorchAI::Serialize::OutputArchive.new
archive << optimizer

class Halve < RbTorchAI::Optim::LRScheduler
  protected def get_lrs = get_current_lrs.map { |lr| lr / 2 }
end
Halve.new(optimizer).step
```
Używaj klas konkretnych do tworzenia obiektów klas abstrakcyjnych C++.
Metoda `close` zwalnia odwołanie albo kończy pracę wątków. Pamięcią zarządza GC.
LibTorch 2.8 oznacza `Optimizer#add_parameters` i `Optimizer#size` jako przestarzałe.

## Moduły sieci neuronowych w 0.6.0

```ruby
require 'rbtorch_ai'

nn = RbTorchAI::Nn
linear = nn::LinearImpl.new(3, 2)
model = nn::Sequential.new(linear, nn::ReLUImpl.new)
RbTorchAI::NoGradGuard.new { linear.parameters.each { |param| param.fill_(1) } }
model.forward(RbTorchAI.ones([1, 3])).sum.backward
p model.named_parameters.fetch('0.weight').grad.sizes # [2, 3]
```

Warstwy przechowują parametry w LibTorch. Użyj `eval` do inferencji i `train` do treningu.
Metody `save(path)` i `load(path)` zapisują i odtwarzają stan zgodnej architektury.
Wczytuj wyłącznie zaufane archiwa. Do ponownej inicjalizacji wag użyj
`reset_parameters`, jeśli warstwa ją udostępnia. Ponowne `reset` może zgłosić konflikt nazw.

`Sequential` obsługuje warstwy z jednym tensorem na wejściu i wyjściu.
`AnyModule`, `ModuleHolder` i opcje to adaptery Ruby. Iteratory parametrów
operują na kopii listy odwołań. Dostępne są wybrane przeciążenia, m.in.
sploty transponowane z domyślnym rozmiarem wyjścia i
`TripletMarginWithDistanceLossImpl` z domyślną funkcją odległości.

### Własny moduł

Od 2.10.1 klasa Ruby może dziedziczyć po `Nn::Module` i zdefiniować `forward`:

```ruby
require 'rbtorch_ai'

class Residual < RbTorchAI::Nn::Module
  def initialize(width)
    super('residual')
    @linear = register_module('linear', RbTorchAI::Nn::LinearImpl.new(width, width))
  end

  def forward(input) = input + @linear.forward(input)
end

model = RbTorchAI::Nn::Sequential.new(Residual.new(3), RbTorchAI::Nn::ReLUImpl.new)
p model.forward(RbTorchAI.ones([2, 3])).sizes # [2, 3]
p model[0].class # Residual
```

`initialize` musi najpierw wywołać `super`, a bez podanej nazwy moduł nosi nazwę klasy. W `Sequential` metoda `forward`
przyjmuje i zwraca jeden tensor. Można też dziedziczyć po gotowych warstwach, np. `LinearImpl`. Jeśli taka podklasa nadpisuje
`forward`, wywołuj ją z Ruby, bo `Sequential` ją odrzuci. `clone` podklas Ruby zgłasza błąd: utwórz nowy obiekt i przenieś
stan przez `save` i `load`. Nadpisane w podklasie `train` i `eval` nie są wywoływane przez moduł nadrzędny.

## Funkcje sieci neuronowych w 0.5.0

`RbTorchAI::Nn::Functional` wywołuje bezpośrednio `torch::nn::functional`.
Poniższy przykład oblicza wynik warstwy liniowej, średni błąd kwadratowy
i gradient względem wag.

```ruby
require 'rbtorch_ai'

t = RbTorchAI
f = t::Nn::Functional
input = t.ones([1, 3])
weight = t.ones([2, 3]).requires_grad_
output = f.relu(f.linear(input, weight))
loss = f.mse_loss(output, t.zeros_like(output), reduction: :mean)
loss.backward
p loss.item            # 9.0
p weight.grad.sum.item # 18.0
```

[Lista wywołań w RDoc](lib/rbtorch_ai/functional.rb) zawiera argumenty każdej funkcji.
Argumenty wejściowe i wymagane parametry konstruktora opcji przyjmują formę
pozycyjną lub nazwaną, np. `f.softmax(output, 1)` i `f.softmax(output, dim: 1)`.
Pozostałe opcje podawaj po nazwie. Pominięte pola zachowują domyślne wartości LibTorch.

- Dla opcji wyliczeniowych używaj symboli, np. `reduction: :sum`, `mode: :bilinear`
  lub `padding: :same`. Rozmiary wielowymiarowe podawaj jako tablice.
- `max_pool2d_with_indices` zwraca parę `[wartości, indeksy]`.
- `inplace: true` może zmienić tensor wejściowy. Dla operacji z gradientami
  obowiązują ograniczenia autograd z LibTorch.
- `triplet_margin_with_distance_loss` przyjmuje `distance_function:` jako Proc
  zwracający tensor odległości dla dwóch tensorów.

## Gradienty i typy c10

```ruby
require 'rbtorch_ai'

t = RbTorchAI
x = t.full([], 3.0, device: t::C10::Device.new(:cpu)).requires_grad_
first = t::Autograd.grad([x.pow(3)], [x], create_graph: true).first
p first.item                                  # 27.0
p t::Autograd.grad([first], [x]).first.item   # 18.0
p x.grad                                      # nil
x.square.backward
p x.grad.item                                 # 6.0
p t::NoGradGuard.new { x.square.requires_grad } # false
```

`Autograd.grad` zwraca tablicę pochodnych. `Autograd.backward` oraz `Tensor#backward`
akumulują gradienty. Dla wyniku wieloelementowego przekaż gradient początkowy
o tym samym kształcie. Przy kolejnym przejściu po tym samym grafie ustaw
`retain_graph: true` w pierwszym wywołaniu.

`NoGradGuard.new`, `InferenceMode.new` i osłony urządzeń wymagają bloku.
Po wyjściu z bloku biblioteka przywraca poprzedni stan wątku, również po wyjątku.
`C10::ArrayRef` przechowuje kopię tablicy Ruby. `TensorOptions` obsługuje na razie
wybór typu przez `dtype:`. Testy wykonano na CPU. Osłony CUDA korzystają z mechanizmów
c10 i wymagają LibTorch z obsługą CUDA do pracy ze sprzętem.

### Własna funkcja różniczkowalna

```ruby
require 'rbtorch_ai'

class Square < RbTorchAI::Autograd::Function
  def self.forward(ctx, inputs)
    ctx.save_for_backward(inputs)
    [inputs.first.square]
  end

  def self.backward(ctx, gradients)
    [gradients.first.mul(ctx.get_saved_variables.first).mul(2)]
  end
end

x = RbTorchAI.full([], 4.0).requires_grad_
Square.apply([x]).first.backward
p x.grad.item # 8.0
```

Używaj nazwanych klas dostępnych pod tą samą stałą przez cały czas życia grafu.
Obie metody przyjmują i zwracają tablice. `backward` zwraca jeden gradient na wejście,
w tym `nil` dla brakującego gradientu. Kontekst przekazany przez silnik jest ważny
tylko podczas wywołania. Bloki Ruby oraz własne funkcje działają z GVL.

## Metody Tensor i bufory wyjściowe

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
Wątek roboczy bez GVL zgłosi błąd. Testy obejmują zmianę gradientu i wyjątek w bloku.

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
  TypeError, błędy wykonania LibTorch powodują RuntimeError. O zwalnianiu GVL i wątkach mówi rozdział [Wątki](#wątki).
* `from_blob([1, 2], [2])` i `for_blob([1, 2], [2]).make_tensor` kopiują płaską
  tablicę do natywnego bufora float32 CPU. Tensor współdzieli ten bufor i zachowuje
  go przy życiu. Późniejsze zmiany tablicy Ruby nie wpływają na tensor.
* Rejestracja nazwy nie gwarantuje obsługi każdego przeciążenia. Brakuje m.in.
  symbolicznych wyrażeń, części typów, układów i wariantów urządzeń.
  Dostępność jąder zależy od kompilacji LibTorch. Testowano wybrane operacje CPU.
* Funkcje modułu `clone`, `rand` i `select` mają znaczenie ATen.

## Wydajność

* Wywołanie operatora z Ruby kosztuje 1–3 µs. Licz na całych tensorach zamiast w pętli po elementach.
* Tensor bez odwołań zwalnia GC. Od 2.12.0 zna on rozmiar pamięci CPU i uruchamia się częściej przy dużych tensorach.
  Pamięci GPU nie widzi: po dużych obliczeniach wywołaj `GC.start`.
* W pętli na dużych tensorach używaj operacji w miejscu (`add_`, `mul_`) albo z buforem wyniku (`add_out`).
* Dane w tensorach podawaj modelowi przez `TensorDataset`, `NumoDataset` albo własny zbiór ze `stacked_batch`, bo cała partia
  powstaje wtedy jednym wywołaniem:

  ```ruby
  class Pairs < RbTorchAI::Data::Datasets::Dataset
    def initialize(x, y) = (super(); @x = x; @y = y)
    def size = @x.sizes.first
    def get(index) = RbTorchAI::Data::Example.new(@x.select(0, index), @y.select(0, index))
    def stacked_batch(indices) = select_rows(indices, @x, @y)
  end
  loader = RbTorchAI::Data.make_data_loader(Pairs.new(x, y).map(RbTorchAI::Data::Transforms::Stack.new), 32)
  ```
* Duży plik binarny wczytasz bez kopiowania przez `from_bytes(File.binread(path), shape, :uint8, share: true)`. Taki tensor tylko czytaj.
* Do wczytania dużych danych użyj `from_bytes`, Numo albo Polars, bo tablica Ruby tworzy obiekt lub wpis dla każdej liczby.
* Ewaluację modelu wykonuj w bloku `RbTorchAI::NoGradGuard.new { ... }`, żeby nie budować grafu gradientów.

[Benchmarki](benchmarks/README.md) porównują gem z tymi samymi operacjami w C++.

## Wątki

Od 2.13 duże obliczenia zwalniają GVL, więc inne wątki Ruby działają w ich trakcie, a kilka wątków może liczyć równolegle.
Dotyczy to operatorów ATen, warstw i funkcji `nn`, kroku optymalizatora i, jak wcześniej, `backward`.

```ruby
results = batches.map { |batch| Thread.new { RbTorchAI::NoGradGuard.new { model.forward(batch) } } }.map(&:value)
```

* Próg to 262 144 elementy tensorów wejściowych, a w warstwach także parametrów. Mniejsze operacje, widoki i metadane trzymają GVL.
  `RbTorchAI.gvl_threshold = 50_000` zmienia próg dla całego procesu, a `nil` wyłącza zwalnianie.
* Jeśli inny wątek liczy bez przerwy w samym Ruby, odzyskanie GVL trwa do 100 ms (przydział czasu w Ruby). Gem ogranicza
  wtedy zwalnianie, a wątki dzielą się czasem mniej więcej po połowie. Gdy ważniejsze są obliczenia, ustaw próg `nil` albo,
  od Ruby 3.4, skróć przydział zmienną `RUBY_THREAD_TIMESLICE`.
* Wiele wątków może czytać ten sam tensor lub model. Zmiany w miejscu, `resize_`, krok optymalizatora i trening jednego modelu
  chroń przez `Mutex`, jeśli z tych samych tensorów korzysta inny wątek. Gem nie blokuje tensorów, tak jak PyTorch.
* Argumenty operacji żyją do jej końca, także gdy inny wątek zamknie obiekt Ruby. Nie zmieniaj w tym czasie pamięci
  współdzielonej z Numo lub Polars.
* Bloki Ruby wywoływane przez LibTorch (hooki, własne operatory, `FunctionalImpl`, domknięcie optymalizatora) działają z GVL.
* `Timeout`, `Thread#raise` i `Thread#kill` działają po zakończeniu trwającej operacji. Operacja w miejscu jest wtedy już wykonana.
* Tryb gradientu (`NoGradGuard`) dotyczy tylko bieżącego wątku. Nowy wątek zaczyna z włączonymi gradientami.
* Liczbę wątków LibTorch ustaw przez `RbTorchAI.set_num_threads`, żeby kilka wątków Ruby nie konkurowało o te same rdzenie.

## Zwalnianie pamięci

Pamięć tensora wraca, gdy GC usunie obiekt Ruby. `RbTorchAI.tidy` zwalnia od razu po bloku tensory, które w nim powstały,
oprócz wyniku bloku:

```ruby
loss = RbTorchAI.tidy do
  output = model.forward(x)
  RbTorchAI::Nn::Functional.mse_loss(output, y).tap(&:backward).item
end
```

* Zostają tensory z wyniku bloku, także w `Array`, `Hash` i `Struct`, oraz przekazane do `RbTorchAI.keep(tensor)`.
  Do `keep` przekaż każdy tensor zapisany w zmiennej instancji lub tablicy spoza bloku, a model i zbiór danych utwórz przed blokiem.
* Zwolniony obiekt zostaje pusty: `defined` zwraca `false`, a operacje zgłaszają błąd. Parametry, gradienty, graf i widoki działają dalej.
* Blok obejmuje tylko bieżący wątek. Bloki można zagnieżdżać. Wewnątrz nie przełączaj włókien (`Fiber`).
* To narzędzie do pamięci, nie do ogólnego przyspieszania. Na CPU blok z jedną dużą operacją jest ponad 2 razy szybszy, zwykły krok
  treningu trwa tyle samo, a blok z wieloma tensorami po kilka MB bywa o połowę wolniejszy, bo glibc oddaje pamięć systemowi po każdym bloku.
  Temu zapobiega uruchomienie programu z `MALLOC_TRIM_THRESHOLD_=536870912 MALLOC_MMAP_THRESHOLD_=536870912`, co pomaga też bez `tidy`.

`tidy` i `keep` to rozszerzenie gema. PyTorch C++ API ich nie ma, bo C++ zwalnia tensory na końcu zakresu.

## Praca ze źródłami

```sh
bundle install
# Po zmianie nagłówków lub tabel 0.2–0.3 wygeneruj rejestr i RDoc przed kompilacją.
bundle exec ruby tools/generate.rb
# Po zmianie nagłówków lub tabeli 0.5 odtwórz bindingi funkcji sieci.
bundle exec ruby tools/generate_functional.rb
# Po zmianie definicji warstw 0.6
bundle exec ruby tools/generate_modules.rb
(cd ext/rbtorch_ai && bundle exec ruby extconf.rb && make)
# Przykład wyboru testu. Uruchom tylko testy nowego kodu, każdy jeden raz.
bundle exec ruby -Ilib -Iext test/modules_test.rb --name test_backward_through_sequence
bundle exec rubocop
bundle exec rdoc lib
```

[Plan i tabela API](ROADMAP.md) · [Zasady projektu](KNOWLEDGE.md)

## Licencje

Autorzy [RbTorch_AI](https://github.com/InzLukaszFuszara/RbTorch_AI) udostępniają projekt na następujących zasadach.

- Kod źródłowy, testy, skrypty i przykłady kodu podlegają [GNU GPL w wersji 3](LICENSES/GPL-3.0-only.txt) (GPL-3.0-only).
- Tekst dokumentacji, w tym README, ROADMAP, KNOWLEDGE, opisy RDoc i teksty tutoriali, podlega [CC BY-SA 4.0](LICENSES/CC-BY-SA-4.0.txt).
  Przy udostępnianiu podaj autorów, odnośnik do projektu i licencji oraz zaznacz wprowadzone zmiany.
  Adaptacje udostępniaj na tych samych warunkach.

Materiały pochodzące z PyTorch i sama biblioteka LibTorch zachowują
[licencję PyTorch](https://github.com/pytorch/pytorch/blob/v2.8.0/LICENSE).

## Typy c10 w 1.3

Funkcje modułu C10 przyjmują między innymi symbole typów i tablice wymiarów.
AutoGradMode przywraca poprzedni stan wątku po wyjściu z bloku, również po wyjątku.

```ruby
require 'rbtorch_ai'

core = RbTorchAI::C10
p core.promote_types(:float32, :int64) # :float32
p core.contiguous_strides([2, 3, 5]) # [15, 5, 1]
core::AutoGradMode.new(false) { p core::GradMode.is_enabled } # false
```

[Drugi zestaw sygnatur](audit/c10-more.tsv) opisuje zakres dopasowań.
Wiersze oznaczone jako `proposed` to projekty nazw.

### Własność, typy i konwersje w 1.3

```ruby
require 'rbtorch_ai'

core = RbTorchAI::C10
ptr = core.make_intrusive(42)
weak = core::WeakIntrusivePtr.new(ptr)
p ptr.deref.to_int # 42
ptr.reset
p weak.lock.defined # false

point = core::ClassType.create('example.Point')
point.add_attribute('x', core::IntType.get)
value = core::ObjectValue.create(point)
value.set_attr('x', 27)
p value.get_slot(0).to_int # 27

lhs = [7.5]
core.add!(lhs, core::Half.new(2.0))
p lhs.first # 9.5
```

- `IntrusivePtr` przechowuje komórkę z IValue. `release` przenosi referencję
  do zarządzanego tokenu, a `reclaim` przejmuje ją z tokenu. Opcjonalne
  `true` w konstruktorze kopiującym lub `assign` oznacza przeniesienie.
  `MaybeOwned` utrzymuje pożyczony obiekt przy życiu przez referencję Ruby.
- `ObjectValue` odwzorowuje c10::ivalue::Object. Liczba pól musi odpowiadać
  ClassType. W LibTorch 2.8 ponowne sprawdzenie istniejącego atrybutu przez
  `add_or_check_attribute` wymaga modułu.
- `cast_and_store` zwraca napis binarny w kolejności bajtów hosta.
  `fetch_and_cast` wymaga dokładnego rozmiaru. Typy kwantowane przyjmują
  całkowitą reprezentację wartości. `ComplexHalf`, `ComplexFloat` i `Complex`
  rozróżniają precyzję. Operatory z lewym argumentem float& zmieniają
  pierwszy element jednoelementowej tablicy.
- `DebugInfoGuard` przyjmuje stan lub parę rodzaju i informacji diagnostycznej.
  Obsługiwane rodzaje to `:test_info` i `:test_info_2`. Blok `LeftRight#write`
  aktualizuje obie kopie. Przy konflikcie równych priorytetów `Registry`
  domyślnie zgłasza SystemExit. Wywołaj `set_terminate(false)`, aby
  otrzymać RuntimeError.

Zakres specjalizacji opisują [pierwsze 500 sygnatur](audit/c10-implemented.tsv)
i [kolejne 500 sygnatur](audit/c10-implemented-2.tsv).
Status `candidate` potwierdza dostępność metody. Zgodność wszystkich wariantów
pozostaje do zweryfikowania.

### Bufory CPU i metadane

```ruby
require 'rbtorch_ai'

core = RbTorchAI::C10
allocator = core.get_allocator(:cpu)
buffer = allocator.allocate(24)
storage = core::Storage.new(24, buffer)
impl = core::TensorImpl.new(storage, :CPU, :float32)
impl.set_sizes_and_strides([2, 3], [3, 1])
p impl.sizes_and_strides # [[2, 3], [3, 1]]
```

Rozmiar pamięci podaje się w bajtach. Storage przejmuje bufor i opróżnia
źródłowy DataPtr. Widok uzyskany przez data_ptr utrzymuje pamięć przy życiu.
Do kopiowania przekaż obiekty DataPtr. Adresy liczbowe służą do odczytu.
Zmiana pojemności przez set_nbytes wymaga wyłącznej własności i pozwala
wyłącznie zmniejszyć rozmiar. Operacje na wymiarach wymagają samodzielnego
TensorImpl CPU i sprawdzają granice bufora. Warianty typowane wskaźników
obsługują float32. Pamięć po allocate nie jest inicjalizowana.

### Wywołania operatorów i typy c10

```ruby
require 'rbtorch_ai'

core = RbTorchAI::C10
op = core::Dispatcher.singleton.find_schema_or_throw('aten::neg', '')
stack = [core::IValue.new(RbTorchAI.ones([2]))]
op.call_boxed(stack)
p stack.first.to_tensor.sum.item # -2.0
```

Każdy element stosu musi być IValue. Po wykonaniu tablica zawiera wyniki.
Do check_and_normalize_inputs przekaż stos i tablicę par klucz–IValue.
Jawne wywołania z kluczem CPU przyjmują gęste tensory CPU bez gradientów.
Wariant typed sprawdza argumenty w czasie wykonania. Do from_metadata
przekaż typ, urządzenie, rangę i opcjonalną flagę gradientu (nil, true, false).
TypeFactoryBase przyjmuje na końcu flagę wyboru typu dynamicznego.
Do konwersji SymInt służą konkretne wymiary. Dla RegistrationHandleRAII
i WarnAlways wywołuj close w ensure. WarnAlways zmienia stan całego procesu.

### Statystyki i przepełnienia

Liczniki CachingAllocator przechowują własne pomiary. Metody arytmetyczne
zwracają parę zawierającą flagę przepełnienia i wynik. Domyślnie używają uint64.

```ruby
require 'rbtorch_ai'

core = RbTorchAI::C10
stat = core::CachingAllocator::Stat.new
stat.increase(2048)
stat.decrease(512)
p [stat.current, stat.peak] # [1536, 2048]
p core.add_overflows((2**64) - 1, 1) # [true, 0]
p core.mul_overflows(-3, 5, true) # [false, -15]
p core.safe_multiplies_u64([2, 3, 4], 1, 3) # [false, 12]
```

[Ostatnie 368 deklaracji](audit/c10-remaining.tsv) uzupełnia tabelę nazw Ruby.
[Rejestr](audit/c10-overloads.tsv) odróżnia kandydatów od propozycji.

### Tensor i IValue

```ruby
require 'rbtorch_ai'

core = RbTorchAI::C10
options = RbTorchAI::TensorOptions.new(:float64).device(:cpu)
tensor = RbTorchAI.ones([core::SymInt.new(2)], options)
box = core::IValue.new({ 'data' => core::Tuple.create([tensor, nil]) })
p box.to_generic_dict.fetch('data').first.sum.item # 2.0
```

[Lista mapowań](audit/c10-1.3.tsv) obejmuje stałe SymInt, SymFloat i SymBool.
TensorOptions przekazuje dtype, device, layout (strided lub sparse),
requires_grad i pinned_memory do obsługiwanych fabryk ATen.
Metody z końcówką `_opt` zwracają nil dla pominiętych pól.

IValue rozróżnia listę (Array) i krotkę (Tuple.create). Po rozpakowaniu obie
są tablicami Ruby. Hash wymaga jednego typu kluczy (String, Integer, Float,
wartości logiczne lub Tensor). Dla pustych list i niejednorodnych wartości
typem elementu jest Any. Konwersja kopiuje kontenery, zachowuje współdzielenie
pamięci tensorów i odrzuca cykle oraz zagnieżdżenia przekraczające 64 poziomy.
Odczyt inną metodą niż odpowiadająca typowi zgłasza TypeError.

### Wymiary nieregularne i format pamięci

```ruby
core = RbTorchAI::C10
dim = core::SymInt.new(core::NestedIntSymNodeImpl.new(12, 3))
box = core::IValue.new(dim)
p box.to_sym_int.to_sym_node.nested_int_coeff # 3

opts = RbTorchAI::TensorOptions.new.memory_format(:channels_last)
p RbTorchAI.empty([2, 3, 4, 5], opts).strides # [60, 1, 15, 3]
```

ConstantSymNodeImpl przyjmuje Integer albo wartość logiczną.
NestedIntSymNodeImpl opisuje identyfikator wymiaru i dodatni współczynnik.
Użyj `maybe_as_int` do odczytu opcjonalnego. Węzły nieregularne nie mają
stałej wartości. Listy tensorów z nil obsługuje `to_optional_tensor_list`.
Format pamięci można usunąć przez `memory_format(nil)`. Fabryka musi
obsługiwać argument memory_format w schemacie ATen.

### Typowane kontenery i liczby

```ruby
core = RbTorchAI::C10
values = core::List.new(core::IntType.get)
box = core::IValue.new(values)
values.push_back(4)
p box.type.get_element_type.str # "int"
p box.to_int_list              # [4]

scores = core::Dict.new(core::StringType.get, core::ListType.of_ints)
scores.insert('A', values)
p scores.at('A') # [4]
p (7 - core::Half.new(2.5)).to_float # 4.5
```

List.new(lista) i Dict.new(słownik) współdzielą dane. Metoda copy kopiuje
zewnętrzny kontener. Odczyt do Array lub Hash daje migawkę. Wpis zwrócony
przez insert albo insert_or_assign przechowuje klucz i odczytuje bieżącą
wartość. Po usunięciu klucza jego odczyt zgłasza wyjątek.

Half, BFloat16 i formaty Float8 mają konstruktory z liczby lub wzorca bitów,
np. `core::Half.new(0x3c00, core::Half.from_bits)`. Ruby Float odpowiada
double, a Integer wybiera int lub int64_t według zakresu. Operacje add!,
sub!, mul! i div! modyfikują odbiorcę, podobnie jak operatory bitowe
BFloat16 w LibTorch. Float8E8M0FNU udostępnia konwersje i isnan.

### Metadane TensorImpl

`tensor.get_intrusive_ptr` zwraca obiekt C10::TensorImpl utrzymujący tensor
przy życiu. Metody sizes i strides zwracają tablice liczb, a sym_sizes
i sym_strides zachowują SymInt. Zbiór kluczy odczytasz przez key_set,
np. `tensor.get_intrusive_ptr.key_set.has(:CPU)`. Operacje na DispatchKeySet
tworzą nowe zbiory zgodnie z regułami c10 dla bitów urządzeń i funkcjonalności.

### Wynik asynchroniczny i pamięć w 1.3

```ruby
core = RbTorchAI::C10
result = core::Future.new(core::IntType.get)
producer = Thread.new { result.mark_completed(core::IValue.new(17)) }
result.wait_and_throw
producer.value
puts result.value.to_int # 17
```

Metoda `wait_and_throw` przekazuje błąd zapisany przez `set_error`.
`Storage#get_weak_storage_impl` zwraca słabą referencję. Jej `lock`
zwraca `nil` po wygaśnięciu. `IValue#deepcopy` przyjmuje opcjonalne urządzenie.
W `TensorOptions` można usunąć ustawienia `layout`, `device`, `requires_grad`
i `pinned_memory` przez przekazanie `nil`.

### Schemat operatora i krotki

```ruby
core = RbTorchAI::C10
registry = core::Dispatcher.singleton
handle = registry.find_schema_or_throw('aten::add', 'Tensor')
schema = handle.schema
schema.arguments.map(&:name) # ["self", "other", "alpha"]
schema.arguments.last.default_value.to_int # 1

items = core::TupleElements.new(7, true)
type = core::TupleType.create([core::IntType.get, core::BoolType.get])
tuple = core::Tuple.create_named(items, type)
tuple.elements[0].to_int # 7
```

`find_schema` przyjmuje `OperatorName.new(nazwa, przeciążenie)` i zwraca
`nil`, gdy nie ma wpisu. `OperatorHandle` wyszukuje operator ponownie przy
odczycie, więc po ponownej rejestracji może wskazywać nową implementację.
`schema`, `arguments` i `alias_info` zwracają kopie. Elementy krotki
zachowują współdzielone uchwyty do tensorów i kontenerów.

`List#insert`, `emplace` i `erase` przyjmują oraz zwracają indeksy.
`erase(first, last)` pomija pozycję last. `extract` pozostawia element
domyślny. Przy powiększaniu listy przez `resize` bez wypełnienia oraz
przy `extract` obsługiwane są liczby całkowite, rzeczywiste i zespolone,
wartości logiczne, napisy oraz typy dopuszczające None.

### Widoki, wektory i wymiary w 1.3

```ruby
core = RbTorchAI::C10
view = core::StringView.new("ab\0cd")
view.find("\0c") # 2
dims = core::SmallVector.new([2, 5])
dims.insert(1, 3)
dims.data # [2, 3, 5]
shape = core::SymbolicShape.new([nil, 3, 5])
shape.symbolic_dims # [true, false, false]
core::Complex.new(2, 3).to_c # (2+3i)
```

`StringView` przechowuje własną kopię bajtów, aby odczyt pozostał poprawny
po modyfikacji napisu Ruby i po GC. Indeksy dotyczą bajtów. Wyszukiwanie
zwraca `nil` przy braku dopasowania. `SmallVector` przechowuje liczby int64_t,
a `data` zwraca kopię. Operacje na `Complex` używają precyzji double.
`AutogradState.get_tls_state` zwraca kopię. Po wywołaniu `set_tls_state`
przywróć poprzedni stan w bloku `ensure` tego samego wątku.

[Zestawienie sygnatur](audit/c10-matches.tsv) rozróżnia potencjalne
odpowiedniki w gemie i nazwy zaplanowane do implementacji.

### Kontynuacje i rejestracja operatorów w 1.3

```ruby
require 'rbtorch_ai'

c10 = RbTorchAI::C10
type = c10::IntType.get
source = c10::Future.new(type)
result = source.then(type) { |parent| c10::IValue.new(parent.value.to_int + 1) }
source.mark_completed(c10::IValue.new(3))
result.value.to_int # => 4

registry = c10::RegisterOperators.new
begin
  registry.op('example::identity(Tensor x) -> Tensor') { |x| x }
  c10::Dispatcher.singleton.find_schema_or_throw('example::identity', '').schema
ensure
  registry.close
end
```

Kontynuacje wymagają zakończenia przez ten sam obiekt Ruby. Obsługa ostrzeżeń
i logowania z Ruby działa w bieżącym wątku. Wątki robocze LibTorch zachowują
własne mechanizmy obsługi. PyObjectHolder wymaga kompilacji z `--enable-python`.
[Zakres 394 dopasowań](audit/c10-implemented-3.tsv) i [ostatnich 37 dopasowań](audit/c10-implemented-4.tsv)
opisują stan prac nad 1.3.

### Nasłuch rejestru operatorów

```ruby
require 'rbtorch_ai'

c10 = RbTorchAI::C10
listener = c10::OpRegistrationListener.new do |event, handle|
  puts event if handle.operator_name.get_namespace == 'example'
end
subscription = c10::Dispatcher.singleton.add_registration_listener(listener)
begin
  subscription.poll
ensure
  subscription.close
  listener.close
end
```

Pierwszy odczyt uwzględnia istniejące operatory. Kolejne wywołania `poll`
opróżniają natywną kolejkę pod blokadą interpretera. Po wyrejestrowaniu
operatora można odczytać jego nazwę. `Dispatcher#close` unieważnia bieżący
uchwyt Ruby. Kolejne `Dispatcher.singleton` zwraca nowy uchwyt.

Konteksty pamięci przejmują samodzielny bufor CPU i korzystają z natywnej
funkcji zwalniającej. `RRefInterface.new` tworzy lokalny opis właściciela.
Nie nawiązuje połączenia RPC. `set_storage_impl_create` rejestruje jednorazowo
fabrykę PrivateUse1, a `set_stack_trace_fetcher` zmienia ustawienie procesu.
**Wywołanie `log_message_fatal` kończy proces.** Testuj je w osobnym procesie.
