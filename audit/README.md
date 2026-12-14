# Audyt przed wydaniem 1.0

Punktem odniesienia jest [LibTorch 2.8.0](https://github.com/pytorch/pytorch/tree/v2.8.0/torch/csrc/api/include/torch).
Inwentarz dotyczy Linux x86_64, CPU, C++17 i ABI C++11. Lista z indeksu Sphinx
`main` jest pomocnicza, ponieważ zawiera również deklaracje z nowszych wersji.

## Jak czytać dane

- [Inwentarz Clang AST](libtorch-2.8.0-cpu.tsv) zawiera nazwę kwalifikowaną,
  typ funkcji, nagłówek względem katalogu include, wiersz i kandydatów Ruby.
  Wiersze można filtrować po pliku, zakresie nazw lub przeciążeniu.
- [Tabela nowych powiązań](bindings.tsv) łączy nazwy PyTorch z klasami,
  modułami i metodami Ruby dodanymi do audytu. Kropka oznacza wywołanie na
  klasie lub module, a znak `#` na instancji.
- Kolumna `ruby_candidates` łączy wystąpienia nazwy C++ w ROADMAP i tabeli
  powiązań, z uwzględnieniem dziedziczenia TensorBase. Znak `-` oznacza brak
  automatycznego dopasowania. Pasująca nazwa wymaga jeszcze weryfikacji
  parametrów, wyników, mutacji, wyjątków, domyślnych wartości i urządzeń.

Parser analizuje nagłówki wejściowe w `tools/audit_api.py` i ich zależności.
Obejmuje funkcje, metody, konstruktory, destruktory, operatory konwersji
i szablony w przestrzeniach at, torch, c10. Pomija treść funkcji, prywatne
i chronione deklaracje, usunięte metody oraz wybrane przestrzenie i nagłówki
implementacyjne. Wśród wyników nadal są elementy wewnętrzne, powtarzające
się deklaracje i szablony bez ustalonej listy konkretyzacji. Niektóre metody
odziedziczone wymagają ręcznego przypisania. Brak nagłówków opcjonalnych
w jednostce translacji może pomijać publiczne API. Dlatego liczba wierszy
nie jest mianownikiem pokrycia.

## Powiązania w pre.2

[Tabela ATen](overloads.tsv) łączy deklarację z wywołaniem at::_ops
w następnym wierszu nagłówka. Nazwa operatora i identyfikator przeciążenia
pochodzą z nagłówków *_ops.h. Puste pole overload oznacza domyślny schemat.
W kolumnie ruby podajemy wyłącznie rejestrację o zgodnej nazwie metody,
operatorze i przeciążeniu. Znak `-` może też oznaczać inną nazwę w Ruby.
Tabela obejmuje funkcje wolne, w tym warianty symint.

[Fabryki](factories.tsv) zawierają warianty torch z TensorOptions.
Parametr `requires_grad:` przyjmuje true lub false. Dla normal dotyczy
tylko przeciążenia float_float. Brak parametru zachowuje wywołanie ATen.
Dopasowanie fabryki nie potwierdza wszystkich typów argumentów.

## Powiązania w pre.3

[Tabela operatorów i dostępu do danych](tensor_access.tsv) wiąże pary
nazwa–typ z metodami Ruby. Dla binarnych operatorów C++ obejmuje tensor
po lewej stronie. Porównania równości korzystają z eq i ne. Zapis
`x += y` w Ruby przypisuje wynik dodawania. Do mutacji służy `x.add_(y)`.

[Tabela metod](tensor_overloads.tsv) łączy deklaracje w ATen/core/TensorBody.h
z definicjami inline po usunięciu wartości domyślnych. Kolumna receiver
określa pozycję tensora od zera. Dopasowanie wymaga zgodności tej pozycji,
nazwy metody Ruby, operatora i przeciążenia. Spośród 68 pozycji bez
rejestracji 67 ma nazwę zaczynającą się od podkreślenia, a item obsługuje
ręczny kod w native.cpp. Inwentarz CPU uwzględnia też dopasowania z tabeli
overloads.tsv według nazwy, typu i lokalizacji deklaracji.

## Odtworzenie audytu

Do pracy nad audytem potrzebne są Python, biblioteka libclang, odpowiadające
jej nagłówki zasobów Clang oraz moduł clang. Gem w konfiguracji domyślnej
działa bez Pythona. Przykład dla libclang 19.1.7 na Debianie

```bash
export LIBTORCH=/opt/libtorch
export LIBCLANG=/usr/lib/llvm-19/lib/libclang-19.so.1
export CLANG_RESOURCE_DIR=/usr/lib/llvm-19/lib/clang/19
python3 -m pip install clang==19.1.7
python3 tools/audit_api.py > inventory.tmp && mv inventory.tmp audit/libtorch-2.8.0-cpu.tsv
python3 tools/frontend.py
python3 tools/factories.py
ruby tools/generate.rb
python3 tools/overloads.py
python3 tools/tensor_overloads.py
```

Dodatkowe nagłówki podaj w zmiennej AUDIT_HEADERS rozdzielone spacjami.
Argumenty narzędzia po nazwie skryptu trafiają do Clang, np. `-I` lub `-D`.
Wyniki innej konfiguracji zapisuj osobno. Generator przerywa analizę po
błędzie Clang lub dla innej wersji LibTorch.

Po zmianie tabel fabryk, operatorów lub przeciążeń odśwież inwentarz AST, aby uwzględnił nowe sygnatury.

## Porównania z C++

Dla metod Tensor program referencyjny korzysta ze wskaźników do metod
o typach pobranych z AST. Operatory sprawdza za pomocą wyrażeń C++.
Wygeneruj przypadki poleceniem `python3 tools/tensor_reference.py "$RBTORCH_TENSOR_REFERENCE"`
po ustawieniu tej zmiennej na osobny katalog. W test/tensor_parity_test.rb
wybieraj nowe przypadki przez --name. Dane obejmują tensory float64 i int64,
argumenty skalarne i tensorowe oraz mutacje.


Dla ATen program C++ wybiera przeciążenie przez wskaźnik do funkcji
o typie z AST. Test Ruby sprawdza typ, kształt i wartości oraz tożsamość
zapisywanego tensora dla operacji w miejscu i wariantów out oraz outf.
Wygeneruj wzorce w osobnym katalogu i wybierz tylko nowe przypadki.
Przykład dla nowego przeciążenia, przed jego pierwszym uruchomieniem

```bash
export RBTORCH_ATEN_REFERENCE="$(mktemp -d)"
python3 tools/aten_reference.py "$RBTORCH_ATEN_REFERENCE"
ruby test/aten_parity_test.rb --name test_abs_line_27
```


Dla nowych wariantów fft i special narzędzie generuje wywołania funkcji C++,
kompiluje niezależny program i zapisuje wyniki przez torch::save. Test Ruby
porównuje kształt, typ, wartości i tożsamość bufora wyjściowego. Identyfikator
przypadku zawiera nazwę i wiersz w nagłówku. Jeden zestaw danych na przeciążenie
nie dowodzi poprawności na wszystkich urządzeniach i dla wszystkich typów.

Przy dodawaniu nowych przypadków wygeneruj wzorce w osobnym katalogu.
Zgodnie z KNOWLEDGE.md wybierz wyłącznie nowe testy i uruchom je raz.

```bash
export RBTORCH_REFERENCE="$(mktemp -d)"
python3 -B tools/frontend_reference.py "$RBTORCH_REFERENCE"
# Przykład selekcji, gdy dodano nowe przeciążenie
ruby test/frontend_parity_test.rb --name test_fft_fft_line_18
```

## Warunki zamknięcia

1. Zweryfikować granicę publicznego API oraz rozstrzygnąć deklaracje bez
   dopasowania, duplikaty i specjalizacje szablonów.
2. Uzgodnić oddzielne inwentarze CPU, CUDA, XPU i integracji z CPythonem.
3. Dla każdej publicznej sygnatury powiązać wariant Ruby i wynik porównania
   z tym samym wydaniem LibTorch. Uwzględnić znane ograniczenia z README
   dotyczące modułów, danych, Stable i urządzeń.
4. Potwierdzić kompletność na sprzęcie docelowym. Do tego czasu wydanie
   pozostaje wstępne.

## Nagłówki akceleratorów w pre.2

Do inwentarza CPU dodano dwa niezależne zestawienia różnic dla Linuksa x86_64.
Każdy wiersz z plusem dodaje deklarację, a wiersz z minusem usuwa ją z bazowego
TSV. W analizowanym zakresie [CUDA 12.6](cuda-delta.tsv) dodaje 69 deklaracji
i [XPU z oneAPI 2025.1](xpu-delta.tsv) dodaje 37. Tabele obejmują nagłówki
używane przez rozszerzenie i ich zależności. Nie potwierdzają działania na GPU.

Przed każdym poleceniem ustaw LIBTORCH na katalog odpowiedniej dystrybucji
2.8.0. Dla XPU można wskazać katalog torch z pakietu 2.8.0+xpu.
ONEAPI_INCLUDE powinien zawierać podkatalog sycl.

```bash
AUDIT_HEADERS="ATen/cuda/CUDAContextLight.h c10/cuda/CUDAStream.h c10/cuda/CUDAFunctions.h torch/cuda.h" \
  python3 tools/audit_api.py -isystem "$CUDA_HOME/include" > cuda.tsv &&
  python3 tools/backend_delta.py cuda.tsv > audit/cuda-delta.tsv
```

```bash
AUDIT_HEADERS="c10/xpu/XPUStream.h torch/xpu.h" \
  python3 tools/audit_api.py -isystem "$ONEAPI_INCLUDE" -isystem "$ONEAPI_INCLUDE/sycl" > xpu.tsv &&
  python3 tools/backend_delta.py xpu.tsv > audit/xpu-delta.tsv
```

## Tworzenie tensorów i TorchScript w pre.4

[Tabela inputs.tsv](inputs.tsv) podaje zakres każdego powiązania.
Dla operatorów z lewym skalarem używamy klasy Scalar oraz protokołu
coerce w miejscach obsługiwanych przez Ruby. Wywołania TorchScript
korzystają z typów argumentów metody forward. Obsługa CUDA w pre.4
obejmuje sprawdzenie rejestracji bez wywoływania funkcji urządzeń.

Wzorce do nowych testów wygeneruj lokalnie z LibTorch 2.8.0 na CPU.
Nie pobieraj archiwów modeli z niezaufanych źródeł.

```bash
export RBTORCH_INPUTS_REFERENCE="$(mktemp -d)"
c++ -std=c++17 -I"$LIBTORCH/include" -I"$LIBTORCH/include/torch/csrc/api/include" \
  tools/inputs_reference.cpp -L"$LIBTORCH/lib" -Wl,-rpath,"$LIBTORCH/lib" \
  -ltorch -ltorch_cpu -lc10 -o "$RBTORCH_INPUTS_REFERENCE/reference"
"$RBTORCH_INPUTS_REFERENCE/reference" "$RBTORCH_INPUTS_REFERENCE/model.pt" "$RBTORCH_INPUTS_REFERENCE/values.pt"
```

W test/inputs_test.rb wybierz przez --name wyłącznie nowe przypadki.
