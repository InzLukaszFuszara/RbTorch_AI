# Audyt przed wydaniem 1.0

Punktem odniesienia jest [LibTorch 2.8.0](https://github.com/pytorch/pytorch/tree/v2.8.0/torch/csrc/api/include/torch).
Inwentarz dotyczy Linux x86_64, CPU, C++17 i ABI C++11. Lista z indeksu Sphinx
`main` jest pomocnicza, ponieważ zawiera również deklaracje z nowszych wersji.

## Jak czytać dane

- [Inwentarz Clang AST](libtorch-2.15.0-cpu.tsv) (dla 2.8.0: [libtorch-2.8.0-cpu.tsv](libtorch-2.8.0-cpu.tsv)) zawiera nazwę kwalifikowaną,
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
python3 tools/audit_api.py > inventory.tmp && mv inventory.tmp audit/libtorch-$(cat LIBTORCH_VERSION)-cpu.tsv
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
c++ -std=c++20 -I"$LIBTORCH/include" -I"$LIBTORCH/include/torch/csrc/api/include" \
  tools/inputs_reference.cpp -L"$LIBTORCH/lib" -Wl,-rpath,"$LIBTORCH/lib" \
  -ltorch -ltorch_cpu -lc10 -o "$RBTORCH_INPUTS_REFERENCE/reference"
"$RBTORCH_INPUTS_REFERENCE/reference" "$RBTORCH_INPUTS_REFERENCE/model.pt" "$RBTORCH_INPUTS_REFERENCE/values.pt"
```

W test/inputs_test.rb wybierz przez --name wyłącznie nowe przypadki.

## Wersja 1.2.0

[Inwentarz](scope.tsv) i [podsumowanie](scope-summary.tsv) dotyczą siedmiu profili
LibTorch 2.8.0. Z 18 950 rekordów przyjęto roboczo 18 749 publicznych,
182 wewnętrzne i 19 powtórzeń. Suma zbiorów uwzględnia każdą sygnaturę raz.
Dane poniżej opisują deklaracje widoczne w wybranych jednostkach translacji.
Nie potwierdzają dostępności urządzeń, linkowania ani zgodności wyników.

* `cpp`, `type`, `header` i `line` wskazują nazwę, typ Clang oraz źródło
  względem include. Argumenty domyślne i parametry specjalizacji sprawdzaj w źródle.
  `id` to skrót USR Clang (80 bitów SHA-256). Jednoznaczne wpisy o tej samej
  nazwie, typie i lokalizacji łączymy między ABI. Kolizje różnych typów
  rozróżnia skrót rekordu. Duplikat wskazuje w `primary` identyfikator główny.
* Skan obejmuje at, c10, torch, c10d oraz globalne funkcje THP. Pomija
  prywatne i chronione elementy, usunięte metody, anonimowe przestrzenie nazw,
  detail, impl, native, redispatch, _ops i generowane nagłówki implementacji
  ATen (filtry w tools/scan_profile.py). Pole `basis` uzasadnia wyłączenia
  ścieżką detail/impl lub prefiksem at::Tensor::__dispatch_. Pozostałe dostępne
  deklaracje włączamy ostrożnie, także gdy brakuje dokumentacji publicznej.
* `stage` oznacza etap przeglądu w ROADMAP, `profiles` zawiera profile źródłowe.
  `elf-name` oznacza zgodność nazwy z wybranymi symbolami T/W Linux CPU
  (libtorch, libtorch_cpu, libc10), `sphinx-name` z indeksem dokumentacji.
  [Różnice](sphinx-delta.tsv) obejmują 182 z 1134 nazw funkcji (LibTorch 2.15.0; 218 dla 2.8.0) z
  [objects.inv](https://docs.pytorch.org/cppdocs/objects.inv) gałęzi main
  (SHA-256 661e9b45156558a90da2ec2f7dc0eb13e2869bcf8c3ee1158d8045b9c520b250).
  Dotyczy to m.in. stable, pisowni szablonów i nazw bez kwalifikatorów.
  Lista main nie ustala zakresu wydania; docs.pytorch.org nie był osiągalny w 2.3, więc indeks się nie zmienił.
* `ruby_candidate` pochodzi z wcześniejszych mapowań. `schema` podaje operator
  i przeciążenie dyspozytora. `evidence` łączy nazwę i wiersz nagłówka
  po @ z manifestem testu CPU. Nie jest wynikiem nowego testu. Znak -
  oznacza brak danych, również w `restriction`. Sprawdzaj ograniczenia w inputs.tsv.
* Otwarte szablony liczymy jako rodziny (template-family). Dla ich instancji
  przyjmujemy Tensor, Scalar, bool, typy całkowite, rzeczywiste i zespolone
  obsługiwane przez rozszerzenie oraz opcje i kolekcje tych typów tylko
  w granicach dopuszczonych przez daną funkcję. Własne klasy i callbacki
  wymagają oddzielnej weryfikacji. Jawne specjalizacje rozróżnia USR.

### Odtwarzanie

W katalogu repozytorium ustaw LIBTORCH na dystrybucję CPU x86_64 ABI C++11,
LIBCLANG na bibliotekę LLVM 19 z odpowiadającym pakietem Python clang,
a w razie potrzeby CLANG_RESOURCE_DIR na wynik clang -print-resource-dir.
Skaner używa standardu C++ wymaganego przez LibTorch (`tools/libtorch.py`: C++17 do 2.9, C++20 od 2.10). Dodatkowe nagłówki profili distributed i cuda są w `PROFILES` w tools/scan_profile.py. Zmienne TORCH_PY, TORCH_CUDA i TORCH_XPU wskazują
katalogi z include i lib, CUDA_INCLUDE i SYCL_INCLUDE katalogi nagłówków.
Dla 2.8.0 użyto koła CPU CPython 3.12, LibTorch cu126 i koła XPU z SYCL 2025.1.1; dla 2.15.0
(etap 2.3) koła torch 2.15.0 z PyPI, nagłówków CUDA 13 z kół nvidia-* i SYCL z koła intel-sycl-rt.

```bash
mkdir -p profiles
python3 tools/scan_profile.py cpu > profiles/cpu.tsv
python3 tools/scan_profile.py runtime > profiles/runtime.tsv
python3 tools/scan_profile.py distributed > profiles/distributed.tsv
LIBTORCH="$TORCH_PY" python3 tools/scan_profile.py python > profiles/python.tsv
LIBTORCH="$TORCH_CUDA" python3 tools/scan_profile.py cuda -isystem "$CUDA_INCLUDE" > profiles/cuda.tsv
LIBTORCH="$TORCH_XPU" python3 tools/scan_profile.py xpu -isystem "$SYCL_INCLUDE" -isystem "$SYCL_INCLUDE/sycl" > profiles/xpu.tsv
```

Skopiuj windows.tsv z [workflow Windows](../.github/workflows/api-inventory.yml)
do profiles (Windows Server 2022 x64, MSVC 19.44, Clang 18.1.1, -DNOMINMAX).
Następnie na Linuksie z GNU nm uruchom
`python3 tools/api_scope.py profiles audit/sphinx-names.txt "$LIBTORCH/lib"`.
Generowanie manifestów nie uruchamia testów. Profil distributed obejmuje
wspólne interfejsy c10d. Osobne konfiguracje NCCL, Gloo, MPI i platformy
spoza Linux x64 i Windows x64 pozostają poza zweryfikowanym zakresem.

## Wersja 1.3.0

[c10-1.3.tsv](c10-1.3.tsv) rejestruje 1283 pary nazw, również z obszaru ATen.
Nazwy nie zmieniają historycznych liczników 1.2. Testy konwersji zawiera
test/c10_values_test.rb. Osobny test porównuje wynik Ruby z wykonaniem
tego samego modelu w C++. Używaj wyłącznie lokalnie utworzonego modelu.
Wykonaj raz dla nowych przypadków w środowisku z zainstalowanym gemem.

```bash
tmp=$(mktemp -d)
g++ -std=c++20 -I"$LIBTORCH/include" -I"$LIBTORCH/include/torch/csrc/api/include" \
  tools/c10_reference.cpp -L"$LIBTORCH/lib" -Wl,-rpath,"$LIBTORCH/lib" \
  -ltorch -ltorch_cpu -lc10 -o "$tmp/reference"
export C10_MODEL="$tmp/nested.pt"
C10_RESULT=$("$tmp/reference" "$C10_MODEL") ruby test/c10_jit_test.rb
```

[Rejestr przeciążeń](c10-overloads.tsv) odtworzysz przez
`python3 tools/c10_coverage.py`. Łączy identyfikatory i typy z 1.2
z potencjalnymi odpowiednikami Ruby. Status candidate wymaga dalszej oceny
argumentów i kwalifikatorów. Unmapped oznacza brak nazwy w tabelach.
Trzy wpisy z dodatkowych nagłówków pozostają poza zamrożonym zbiorem 1.2.

| API 2.8 | Nagłówek |
|---|---|
| ConstantSymNodeImpl(T) | c10/core/ConstantSymNodeImpl.h |
| NestedIntSymNodeImpl(int64_t, int64_t) | ATen/core/NestedIntSymNodeImpl.h |
| NestedIntSymNodeImpl::wrap_int(int64_t) | ATen/core/NestedIntSymNodeImpl.h |

Wzorzec ośmiu konwersji skalarów w test/scalar_precision_test.rb pochodzi
z tools/scalar_reference.cpp (CPU, ABI C++11). Przy zmianie danych wejściowych
skompiluj program z nagłówkami LibTorch i biblioteką libc10. Kolejność
wierszy odpowiada stałej FORMATS.

### Operatory i kontenery w 1.3

[numbers.tsv](numbers.tsv) wiąże operator z kolejnością i typami parametrów.
[value-types.tsv](value-types.tsv) zawiera kandydatów dla deskryptorów i kolekcji.
Obie tabele korzystają z identyfikatorów scope.tsv. Nie sumuj ich bez
deduplikacji z wcześniejszymi mapowaniami. Generowanie z katalogu repozytorium
nie wykonuje testów.

```bash
tmp=$(mktemp -d)
python3 -B tools/c10_numbers.py "$tmp/reference.cpp"
python3 -B tools/c10_types.py
python3 -B tools/c10_coverage.py
```

Program referencyjny wymaga standardu C++ z tools/libtorch.py (C++20 od LibTorch 2.10), include z LibTorch oraz torch_cpu i c10.
[numbers-reference.tsv](numbers-reference.tsv) przechowuje 424 wyniki CPU
w kolejności identyfikator, wartość. Od weryfikacji przeciążeń tabela obejmuje też operandy
float, uint32_t i uint64_t oraz `float &operator+=(float &, const Half &)` (`RbTorchAI::C10.add!([x], half)`).
Przeciążenia z float wybiera `RbTorchAI::C10::Float32`, bo Float Ruby wybiera double:
`Half(6) / 2.25f` daje 2.6666667, a `Half(6) / 2.25` daje 2.6666666666666665.
Integer Ruby poniżej 2**63 wybiera przeciążenia int32_t/int64_t, więc ID z operandem bez znaku
mają w c10-verification.tsv status reference-shared; większe wartości wybierają uint64_t. Dla każdej nowej sygnatury porównaj
osobno wynik z Ruby. W test/numbers_test.rb nazwa testu zawiera identyfikator.
Zgodność dla jednej pary wartości nie rozstrzyga zachowania całego przeciążenia.
Natywne kontenery z test/value_types_test.rb zachowują typ także bez elementów.
Nie wystawiamy surowych iteratorów ani wskaźników w interfejsie Ruby.

Tabelę [tensor-impl.tsv](tensor-impl.tsv) i RDoc odtwarza
`python3 -B tools/c10_impl.py`. Uruchom ją przed tools/c10_coverage.py.
Jeden wpis z ATen dotyczy wejścia przez TensorBase::getIntrusivePtr.
Do etapu 1.3 wliczamy z tej tabeli 81 sygnatur c10.

Tabela [lifetime.tsv](lifetime.tsv) łączy identyfikatory przeciążeń z nazwami Ruby.
Generuje ją tools/c10_lifetime.py przed tools/c10_coverage.py. WeakStorage dotyczy
wyłącznie StorageImpl. Future#mark_completed przyjmuje wynik bez jawnej listy
słabych referencji. Metody SymNodeImpl delegują do konkretnego węzła i mogą
zgłosić wyjątek LibTorch. Tabela nie potwierdza wszystkich wariantów argumentów.

[constructors.tsv](constructors.tsv) przypisuje identyfikatory konstruktorom
Scalar, ArrayRef i OptionalArrayRef. Widoki Ruby przechowują kopię tablicy.
Konstruktory List i Dict mają już wpisy w value-types.tsv.

### Schematy, krotki i operatory przypisania

[registry.tsv](registry.tsv) powstaje na podstawie grup rejestracji w registry.cpp.
[tuple.tsv](tuple.tsv) obejmuje również konwersje IValue i przypisania SymInt.
Adaptery wykorzystują indeksy Ruby w miejsce iteratorów listy. Metoda repr
zwraca napis z domyślnym formatowaniem C++. Dopasowanie nie potwierdza
obsługi własnego formatera, wszystkich typów szablonowych ani przenoszenia
własności przez referencje rvalue.

```bash
python3 -B tools/c10_registry.py
python3 -B tools/c10_tuple.py
python3 tools/c10_coverage.py
```

Dla nowego przypadku porównania schematu z LibTorch CPU użyj tej samej
wersji biblioteki i ABI co w rozszerzeniu. Wykonaj porównanie tylko raz.

```bash
tmp=$(mktemp -d)
g++ -std=c++20 -I"$LIBTORCH/include" tools/registry_reference.cpp \
  -L"$LIBTORCH/lib" -Wl,-rpath,"$LIBTORCH/lib" -ltorch_cpu -lc10 -o "$tmp/reference"
REGISTRY_REFERENCE=$("$tmp/reference") ruby test/registry_reference_test.rb
```

### 1000 dodatkowych identyfikatorów 1.3

[c10-matches.tsv](c10-matches.tsv) zawiera po jednym wpisie dla 1000 różnych
identyfikatorów oznaczonych jako unmapped w 95b5de8. Pole type pochodzi z
zamrożonego inwentarza. Nazwa i tekst typu nie zawsze identyfikują specjalizację
szablonu. Pole scope opisuje wybrany wariant albo rodzinę operacji.

| Status | Liczba | Znaczenie |
|---|---:|---|
| candidate | 1000 | Nazwa istnieje w gemie. Trzeba jeszcze zweryfikować zgodność każdego przeciążenia. |
| proposed | 0 | Projekt interfejsu dla danej sygnatury. Metoda o tej samej nazwie może obsługiwać inny wariant. |

Po pierwszym zestawie w rejestrze głównym pozostało 1368 wpisów unmapped. Samo sprawdzenie
rejestracji nie dowodzi zgodności ABI ani poprawności wyniku.

- 66 pozycji DynamicTypeTrait pochodzi z makr specjalizujących typy. Inwentarz
  nie przechowuje nazwy specjalizacji przy każdym ID. get_base_type akceptuje
  tylko typy bazowe, korzystając z publicznego DynamicType::create.
- Dla SymInt adaptery Ruby używają liczb ze znakiem i double. Zakres uint64_t
  powyżej INT64_MAX oraz zaokrąglenia float wymagają osobnego sprawdzenia.
- Warianty operatorów w odwrotnej kolejności korzystają z konwersji Ruby.
  Warianty przenoszące własność mogą zwracać kopię. Adaptery generatorów
  i pamięci korzystają z istniejących klas Generator i Storage.
- Pozycje iteratorów SmallVector reprezentują indeksy. Kod nie udostępnia
  niezainicjalizowanego bufora. StringView zwraca kopię danych.
- Await obsługuje jawne przekazanie wyniku. Nie udostępnia setFn.

Odtworzenie tabel i RDoc w tej wersji wymaga dwóch poleceń.

```bash
python3 -B tools/c10_matches.py
python3 -B tools/c10_coverage.py
```

Porównanie dla nowego przypadku CPU korzysta z lokalnego programu C++.

```bash
tmp=$(mktemp -d)
g++ -std=c++20 -I"$LIBTORCH/include" tools/utilities_reference.cpp \
  -L"$LIBTORCH/lib" -Wl,-rpath,"$LIBTORCH/lib" -lc10 -o "$tmp/reference"
UTILITIES_REFERENCE=$("$tmp/reference") ruby test/utilities_reference_test.rb
```

### Drugi zestaw 1000 sygnatur 1.3

[c10-more.tsv](c10-more.tsv) zachowuje identyfikatory z inwentarza i pełny zapis typu.
Generator wybiera pozycje spoza pierwszego zestawu i przy kolejnych zmianach zachowuje zbiór ID.
Aby odtworzyć tabelę, komentarze RDoc i rejestr, wykonaj kolejno
`python3 -B tools/c10_more.py` i `python3 -B tools/c10_coverage.py`.

| Rodzaj | Liczba ID | Znaczenie |
| --- | ---: | --- |
| native | 537 | Metoda zarejestrowana w rozszerzeniu |
| adapter | 463 | Odwzorowanie przez interfejs Ruby |
| proposed | 0 | Projekt nazwy, implementacja wymaga weryfikacji lub uzupełnienia |

Test more_matches_test.rb sprawdza rozłączność obu zestawów, zgodność z rejestrem
i dostępność metod. Nie sprawdza semantyki każdego przeciążenia.
W celu porównania układu 3D i rozmiaru complex128 z LibTorch przed pierwszym
uruchomieniem functions_test.rb przygotuj wzorzec na Linuksie.

```sh
c++ -std=c++20 -I"$LIBTORCH/include" tools/functions_reference.cpp \
  -L"$LIBTORCH/lib" -Wl,-rpath,"$LIBTORCH/lib" -lc10 -o /tmp/functions_reference
export FUNCTIONS_REFERENCE="$(/tmp/functions_reference)"
```

### Ostatnie 368 sygnatur 1.3

[c10-remaining.tsv](c10-remaining.tsv) obejmuje dopełnienie dwóch poprzednich
zestawów i pierwotnych dopasowań. Zawiera 234 pozycje natywne i 134 adaptery. Trzy wiersze z poprzedniego zestawu dotyczące CRC64
zmieniły status na `candidate`. Wszystkie identyfikatory zachowano.

Wszystkie 71 destruktorów ma odpowiedniki w Ruby. Obejmują one między innymi zakończenie bloku oraz
zwolnienie widoku OptionalArrayRef. Nie wolno wywoływać destruktora na pożyczonym
wskaźniku. Kolumna `scope` wskazuje też operacje wymagające obsługi wskaźników.
Nazwy przy statusie `proposed` nie są obietnicą dostępności w gemie.

Odtwarzanie tabel po zmianach w generatorach i przygotowanie wyników C++
dla testu accounting_test.rb na Linuksie

```sh
python3 -B tools/c10_more.py
python3 -B tools/c10_remaining.py
python3 -B tools/c10_coverage.py
c++ -std=c++20 -I"$LIBTORCH/include" tools/accounting_reference.cpp \
  -L"$LIBTORCH/lib" -Wl,-rpath,"$LIBTORCH/lib" -lc10 -o /tmp/accounting_reference
export ACCOUNTING_REFERENCE="$(/tmp/accounting_reference)"
```

Test remaining_matches_test.rb kontroluje rozłączność zbiorów, zapis deklaracji
w rejestrze i publiczną dostępność kandydatów. Wyniki C++ dotyczą liczników,
przepełnienia iloczynu i CRC64 danych zawierających bajt zerowy.

### Realizacja 500 propozycji z f685d25

[c10-implemented.tsv](c10-implemented.tsv) zawiera dokładne deklaracje,
nazwy Ruby i ograniczenia implementacji. Jest to podzbiór trzech zestawów.
Z pierwszego pochodzi 132 ID, z drugiego 265, z ostatniego 103.
Wspólnie wskazują 299 metod Ruby. Wśród 500 wpisów jest 266 powiązań
natywnych i 234 adaptery. Liczby dotyczą sygnatur, również specjalizacji
szablonów o identycznym zapisie. Po tej partii pozostało 931 propozycji.

### Kolejne 500 propozycji z b2e1e69

[c10-implemented-2.tsv](c10-implemented-2.tsv) obejmuje 186 ID z pierwszej
tabeli, 238 z drugiej i 76 z ostatniej. Zbiór jest rozłączny z pierwszymi
500 wdrożeniami. Po trzeciej partii rejestr zawierał 3601 kandydatów i 37 propozycji.

379 wpisów wskazuje metody rozszerzenia, 121 korzysta z adapterów.
Kolumna scope określa zakres specjalizacji. Wskaźniki są zarządzane przez
gem, a pozycje w kolekcjach to indeksy. Specjalizacje dynamiczne korzystają
z DynamicType::create, gdy symbol konstruktora nie jest eksportowany.
TypedOperatorHandle używa schematu i stosu IValue. Kontrola typów następuje
podczas wywołania. Test implemented_second_test.rb sprawdza widoczność
metod i zgodność identyfikatorów. Osobne testy zachowania obejmują wybrane
operacje na buforach, schematach i typach.

Przy generowaniu od podstaw zachowaj kolejność poleceń.

```sh
python3 -B tools/c10_matches.py
python3 -B tools/c10_more.py
python3 -B tools/c10_remaining.py
python3 -B tools/c10_implemented.py
python3 -B tools/c10_coverage.py
```

Skrypt c10_implemented.py przypisuje implementacje wyłącznie po ID i pełnym
typie, aktualizuje indeks nazw i tworzy komentarze RDoc. Wpisy w indeksie
dopisane przez ten skrypt nie powodują dopasowania innych przeciążeń.
Test implemented_test.rb sprawdza widoczność metod i zgodność rejestru dla
każdego ID. Testy zachowania obejmują wybrane warianty.

Przed jednorazowym testem konwersji na Linuksie przygotuj wzorzec z LibTorch.

```sh
c++ -std=c++20 -I"$LIBTORCH/include" tools/implemented_reference.cpp \
  -L"$LIBTORCH/lib" -Wl,-rpath,"$LIBTORCH/lib" -lc10 -o /tmp/implemented_reference
export IMPLEMENTED_REFERENCE="$(/tmp/implemented_reference)"
```

Program porównuje operatory float z sześcioma typami o obniżonej precyzji,
konwersję do complex<Half> oraz początkowe metadane kształtu.

### Trzecia partia 1.3

[c10-implemented-3.tsv](c10-implemented-3.tsv) obejmuje 394 z 431 propozycji.
248 ID wskazuje wiązania natywne, 146 wskazuje adaptery. Łącznie prowadzą
do 322 metod. Pozostałe 37 deklaracji obejmuje czwarta partia.
Kolumna scope opisuje ograniczenia. Test manifestu porównuje identyfikatory,
typy i nazwy oraz sprawdza dostępność metod. Testy zachowania dotyczą
wybranych przypadków, w tym czasu życia obiektów Python i rejestracji operatorów.

### Czwarta partia 1.3

[c10-implemented-4.tsv](c10-implemented-4.tsv) obejmuje ostatnie 37 ID.
27 wpisów natywnych i 10 adapterów wskazuje 34 metody. Inwentarz zawiera
3638 kandydatów. [Lista propozycji](c10-open.tsv) zawiera już tylko nagłówek.
Generator c10_coverage.py zachowuje opis każdej nadal otwartej pozycji.

Dostępność zależy od profilu. Python udostępnia operacje na obiektach
interpretera, CUDA udostępnia odczyt kluczy rejestru zwalniania pamięci.
Test final_c10_test.rb sprawdza czwartą partię i wybrane przypadki zachowania.
Test c10_process_test.rb izoluje globalne ustawienia oraz diagnostykę fatalną.
Pełna równoważność semantyczna wszystkich przeciążeń pozostaje do potwierdzenia.

### Granice liczbowe i krotki

Plik c10-boundary.txt zawiera wynik programu C++ dla LibTorch 2.8.0 CPU.
Dla każdej z 64 potęg dwójki program zapisuje trzy sąsiednie wartości uint64.
Dodatkowe pięć krotek łączy SymInt, None i false. Z 197 wierszy powstają
194 unikatowe porównania. Test c10_boundary_test.rb usuwa powtórzenia przed
sprawdzeniem wartości Ruby i wymusza GC po pobraniu elementów krotki.

```sh
c++ -std=c++20 -I"$LIBTORCH/include" tools/c10_boundary_reference.cpp \
  -L"$LIBTORCH/lib" -Wl,-rpath,"$LIBTORCH/lib" -ltorch_cpu -lc10 -o /tmp/c10_boundary
/tmp/c10_boundary > audit/c10-boundary.txt
```

Dla profilu CUDA ustaw RBTORCH_CUDA=1 w testach rejestru, aby brak funkcji
free_cuda_memory_callbacks_registry był zgłaszany jako błąd.

## Wersja 1.4.0

[aten-overloads.tsv](aten-overloads.tsv) łączy 8819 publicznych ID etapu 1.4 z nazwami Ruby.
Kolumna ruby_candidate z scope.tsv pozostaje bez zmian. Partie dodają jedną ścieżkę Ruby na ID.
Status candidate nie oznacza potwierdzenia zachowania. Pozostałe ID mają status unmapped.

Trzy partie [500](aten-implemented.tsv), [500](aten-implemented-2.tsv) i [554](aten-implemented-3.tsv)
obejmują wszystkie deklaracje 1.4 ze schematem dyspozytora i bez kandydata. Generator wybiera
operator i przeciążenie z pola schema. Wywołanie przechodzi przez stałą listę w aten_ops.inc.
Ruby nie przekazuje nazwy operatora. Szablony at::symint dla int64_t i c10::SymInt korzystają
z tej samej metody w `RbTorchAI::Symint`. Wariant z TensorOptions przyjmuje dtype, layout,
device, pin_memory i requires_grad.

```sh
python3 -B tools/aten_ops.py
python3 -B tools/aten_coverage.py
```

Porównanie z LibTorch wykonuje się raz dla nowego kodu. Program wywołuje deklarację przez wskaźnik
o typie z manifestu. Każdy przypadek działa w osobnym procesie potomnym, więc przerwanie procesu
przez LibTorch nie blokuje pozostałych. Zapisuje wynik, kroki i wartości argumentów po wywołaniu
albo błąd. Dla losowania i niezainicjalizowanej pamięci porównuje tylko typ i kształt.

```sh
export RBTORCH_ATEN_OPS_REFERENCE="$(mktemp -d)"
python3 -B tools/aten_ops_reference.py "$RBTORCH_ATEN_OPS_REFERENCE"
ruby -Ilib -Iext test/aten_ops_parity_test.rb
```

W wersji 2.8.0 z 702 obsługiwanych przypadków 406 zwraca wynik, 291 zgłasza błąd, a 4 kończą proces.
Przypadek _add_batch_dim zwraca tensor bez kroków, więc test sprawdza tylko powodzenie wywołania.
Wywołania z TensorOptions, Generator, Storage, Dimname i napisami sprawdzają osobne testy.

### Czwarta partia 1.4

[aten-implemented-4.tsv](aten-implemented-4.tsv) obejmuje 272 funkcje meta jąder strukturalnych
i 30 setterów precompute_out. Klasa `RbTorchAI::Meta::StructuredAddTensor` odpowiada
at::meta::structured_add_Tensor. Metoda meta przyjmuje argumenty schematu funkcyjnego
o tej samej nazwie i przeciążeniu, w tym argumenty nazwane i domyślne. Wynik void daje nil.
Wyjścia przydzielone przez set_output_* odczytuje `#outputs`, tak jak w funkcyjnych
rejestracjach LibTorch. Meta nie sprawdza obsługi typu przez jądro, np. bitwise_xor dla float64.

```sh
python3 -B tools/aten_meta.py
python3 -B tools/aten_coverage.py
export RBTORCH_ATEN_META_REFERENCE="$(mktemp -d)"
(cd tools && python3 -B aten_meta_reference.py "$RBTORCH_ATEN_META_REFERENCE")
ruby -Ilib -Iext test/aten_meta_test.rb
```

Program referencyjny wywołuje meta bezpośrednio przez własną klasę pochodną. W 229 przypadkach
zgadza się typ, kształt i kroki wyjść lub błąd. Pozostałe 43 klasy wymagają argumentów,
których generator nie tworzy, np. list tensorów opcjonalnych lub napisów. Sprawdzają je testy jednostkowe.

### Piąta partia 1.4

[aten-implemented-5.tsv](aten-implemented-5.tsv) obejmuje 234 deklaracje bez schematu dyspozytora.
233 wpisy są natywne, Tensor::grad korzysta z istniejącej metody. Generator wybiera funkcje, których
parametry i wynik mają konwersję w simple.cpp. Nazwy Ruby są w snake_case, a skróty takie jak CuDNN
i OpenMP zapisuje jako jedno słowo (`allow_tf32_cudnn`, `has_openmp`). Końcowe argumenty domyślne C++
można pominąć. Metody statyczne są metodami klasy, np. `RbTorchAI::Context.has_lapack`.
`RbTorchAI.global_context` zwraca pożyczony singleton, a `Context.new` tworzy osobny obiekt.
Wartości BlasBackend i LinalgBackend mają postać zwracaną przez funkcje ToString.

```sh
python3 -B tools/aten_simple.py
python3 -B tools/aten_coverage.py
c++ -std=c++20 -I"$LIBTORCH/include" tools/aten_simple_reference.cpp \
  -L"$LIBTORCH/lib" -Wl,-rpath,"$LIBTORCH/lib" -ltorch_cpu -lc10 -o /tmp/aten_simple_reference
ATEN_SIMPLE_REFERENCE="$(/tmp/aten_simple_reference)" ruby -Ilib -Iext test/aten_simple_test.rb
```

Wyniki zależą od konfiguracji kompilacji LibTorch, więc wzorzec trzeba przygotować z tą samą biblioteką.
Context::versionCuDNN bez biblioteki CUDA zgłasza błąd zarówno w C++, jak i w Ruby.

### Szósta partia 1.4

[aten-implemented-6.tsv](aten-implemented-6.tsv) obejmuje 186 deklaracji. Klasy C++ mają obiekty Ruby
`RbTorchAI::TensorIterator`, `TensorIteratorConfig`, `TensorGeometry`, `DeprecatedTypeProperties`,
`CPUGeneratorImpl` i `OperandInfo`. Konstruktory są metodą `new`. Obiekt zwrócony przez referencję
trzyma właściciela, więc np. operand żyje razem z iteratorem. Metody konfiguracji zwracają ten sam obiekt.
MaybeOwned i krotki MaybeOwned zwracają tensory lub tablice tensorów. Przeciążenia z `Tensor &&`
oznaczone w nagłówku `= delete` są pomijane. Generator dzieli wynik między partie: ID z piątej partii
zostają w niej, pozostałe trafiają do szóstej.

[aten-open.tsv](aten-open.tsv) wyliczało po tej partii 685 ID bez kandydata z przyczyną w kolumnie remaining,
np. operator, szablon bez listy specjalizacji, brak obiektu Ruby lub nieobsługiwany typ.

```sh
python3 -B tools/aten_simple.py
python3 -B tools/aten_coverage.py
c++ -std=c++20 -I"$LIBTORCH/include" tools/aten_classes_reference.cpp \
  -L"$LIBTORCH/lib" -Wl,-rpath,"$LIBTORCH/lib" -ltorch_cpu -lc10 -o /tmp/aten_classes_reference
ATEN_CLASSES_REFERENCE="$(/tmp/aten_classes_reference)" ruby -Ilib -Iext test/aten_classes_test.rb
```

### Siódma partia 1.4

[aten-implemented-7.tsv](aten-implemented-7.tsv) obejmuje 325 deklaracji: 321 natywnych i 4 adaptery
do metod Generator i Tensor z wcześniejszych etapów. tools/aten_simple.py obsługuje 34 nowe klasy,
m.in. strażniki (`close` wywołuje destruktor), `RecordFunction`, `Indexing::TensorIndex`,
`Namedinference::TensorNames`, `Dimname` i `ATen::Range`. Range i StringView są w `RbTorchAI::ATen`,
aby nie zasłaniać klas Ruby. Dimname przyjmuje String, Symbol albo obiekt `Dimname`; `*` oznacza wildcard.
Wyliczenia bez funkcji ToString mają symbole małymi literami w kolejności C++.

Konstruktory zapisują przekształcone argumenty w obiekcie i odwołują się do argumentów Ruby, bo C++
przechowuje wskaźniki, np. StringView(const char*), TensorArg i TensorName. `new(other)` kopiuje,
`move(other)` przenosi obiekt jak konstruktor przenoszący. Wskaźniki danych i TensorImpl pochodzą wyłącznie
z tensorów Ruby. unsafeTensorFromTH z retain=false otrzymuje nową referencję.

Siedem deklaracji nie ma eksportowanego symbolu w libtorch_cpu.so (np. default_names,
compute_diagonal_outnames, TensorIteratorBase::apply_perm_and_mul z szóstej partii). Wrappery wywołują
odpowiedniki w simple.cpp przepisane ze źródeł LibTorch 2.8.0. Po dodaniu deklaracji sprawdź:

```sh
nm -D --undefined-only ext/rbtorch_ai/native.so | c++filt | grep -E 'at::|c10::'
c++ -std=c++20 -I"$LIBTORCH/include" tools/aten_types_reference.cpp \
  -L"$LIBTORCH/lib" -Wl,-rpath,"$LIBTORCH/lib" -ltorch_cpu -lc10 -o /tmp/aten_types_reference
ATEN_TYPES_REFERENCE="$(/tmp/aten_types_reference)" ruby -Ilib -Iext test/aten_types_test.rb
```

Program referencyjny sprawdza funkcje bez symbolu pośrednio, np. przez internal_set_names_inplace.

### Ósma i dziewiąta partia 1.4

[aten-implemented-8.tsv](aten-implemented-8.tsv) zawiera 13 deklaracji, które tools/aten_simple.py obsługuje
po dodaniu typów MaybeOwned<TensorBase>, intrusive_ptr<GeneratorImpl>, MaterializedITensorListRef i bitset.
[aten-implemented-9.tsv](aten-implemented-9.tsv) z tools/aten_rest.py przypisuje pozostałe 347 ID:
297 wiązań natywnych z ext/rbtorch_ai/rest.hpp, blob.hpp i dispatch.hpp oraz 50 adapterów
z lib/rbtorch_ai/aten_adapters.rb. Po tej partii [aten-open.tsv](aten-open.tsv) jest puste:
8819/8819 ID ma kandydata. RDoc ścieżek jest w lib/rbtorch_ai/aten_rest.rb.

- Operatory i destruktory mają nazwy z etapu c10. Przypisanie do tymczasowego tensora (`Tensor &&` po prawej
  stronie operatora) to `assign_values`, przypisanie uchwytu to `assign`.
- Szablony dostają typ jako argument: dtype dla akcesorów i `typed_data_ptr`, `CPUGeneratorImpl` dla
  generatorów, typ elementu C++ dla `ATen.tensor_of`. LibTorch nie obsługuje at::tensor dla bool i Half
  na CPU; Ruby zgłasza ten sam błąd. Akcesory sprawdzają zakres indeksów, czego C++ nie robi.
- Przeciążenia expand_* z `Tensor &&` są w nagłówku usunięte (`= delete`), więc adapter wskazuje wariant
  `const Tensor &`. TensorBase jest reprezentowany przez `RbTorchAI::Tensor`.
- `TensorMaker` kopiuje wartości Ruby do pamięci natywnej i sprawdza, czy rozmiary, kroki i storage_offset
  mieszczą się w buforze. deleter i context są wzajemnie wykluczające się jak w C++.
- Fabryki torch:: z variable_factories.h używają tych samych operatorów co at::, a `requires_grad`
  przechodzi przez autograd::make_variable. Dodano dtype kwantowane (`:quint8`, `:qint8`, `:qint32`…).
- RecordFunctionCallback ma 16 gniazd ze wskaźnikami funkcji; zdarzenia jako Hash, deleter z adresem
  i context z obiektem Ruby trafiają do kolejki, którą opróżnia `RbTorchAI.poll_callbacks` w wątku Ruby.
- launch, intraop_launch i launch_no_thread_state zwracają Thread Ruby uruchamiany przez zadanie LibTorch.
  at::internal::launch_no_thread_state i operator<< dla Range nie mają eksportowanego symbolu:
  wiązanie używa at::launch na tej samej puli i formatu z Range.cpp.

```sh
python3 -B tools/aten_rest.py
python3 -B tools/aten_coverage.py
c++ -std=c++20 -I"$LIBTORCH/include" -I"$LIBTORCH/include/torch/csrc/api/include" tools/aten_rest_reference.cpp \
  -L"$LIBTORCH/lib" -Wl,-rpath,"$LIBTORCH/lib" -ltorch_cpu -lc10 -o /tmp/aten_rest_reference
ATEN_REST_REFERENCE="$(/tmp/aten_rest_reference)" ruby -Ilib -Iext test/aten_rest_test.rb
```

### Partie z aktualizacji do LibTorch 2.15 (2.4.0)

[aten-implemented-10.tsv](aten-implemented-10.tsv) (172 ID) to nowe operatory z tools/aten_ops.py, a
[c10-implemented-5.tsv](c10-implemented-5.tsv) (229 ID) deklaracje c10 z tools/c10_additions.py: 191 natywnych
w ext/rbtorch_ai/c10_additions.cpp, c10_devices.cpp i plikach rejestru, 38 adapterów w lib/rbtorch_ai/.
Pozostałe nowe i zmienione ID są w partiach swoich generatorów. Nazwane wymiary usunięte z LibTorch nie mają
już przypadków w programach referencyjnych. Opisy liczb przy partiach 1–9 powyżej dotyczą LibTorch 2.8.0.

### Weryfikacja przeciążeń 1.3 i 1.4

[aten-verification.tsv](aten-verification.tsv) porównuje każde ID 1.4 ze schematem dyspozytora oraz
typowane metody i funkcje bez schematu z programem C++, który wywołuje deklarację przez wskaźnik
o typie z inwentarza (tools/aten_verify.py, tools/aten_verify.hpp). Ruby wywołuje ścieżkę z kolumny ruby
z tymi samymi danymi (tools/aten_verify.rb). Każdy wariant danych działa w osobnym procesie i katalogu.
Porównanie obejmuje dtype, układ, rozmiary, kroki, offset, flagi conj/neg, wartości
(tolerancja względna 1e-9), aliasy i tożsamość wyniku, zmiany argumentów oraz komunikaty błędów.
Kompilacja z `--enable-audit` udostępnia `RbTorchAI::Audit.last_overload`, więc tabela sprawdza też,
czy dyspozytor wybrał ten sam schemat co C++.

| Status | ID | Znaczenie |
| --- | ---: | --- |
| values | 5956 | Zgodne wartości co najmniej jednego wariantu danych |
| error | 443 | Wszystkie warianty odrzucone z tym samym błędem w C++ i Ruby (słabszy dowód) |
| unavailable | 705 | Jak error, ale LibTorch CPU odrzuca każde dane: jądro tylko dla CUDA/MPS/MIOpen/XLA |
| shape | 144 | Zgodne metadane, wartości nieczytelne lub niezainicjowane |
| unsupported | 1 | at::Stream bez urządzenia w profilu CPU |
| mismatch | 0 | Rozbieżność |

Oprócz 9 syntetycznych wariantów każde ID dostaje do 2 wariantów z prawidłowymi danymi z
[aten-samples.json](aten-samples.json). tools/aten_samples.py uruchamia próbki OpInfo i ModuleInfo z PyTorch 2.8.0
(forward i backward) oraz około 150 ręcznych wywołań w TorchDispatchMode i zapisuje argumenty każdego
przeciążenia ATen, do którego dotarł dyspozytor (tensory do 256 elementów jako jawne wartości). Wariant out
dostaje dane przeciążenia funkcyjnego i puste wyjścia o typie jego wyniku. Próbki podniosły status values
z 5153 do 6043 ID, a error z 2063 do 454 (716 ID przeszło do unavailable). Kolumna note podaje
pierwszy komunikat błędu.

Tabela statusów dotyczy 2.4.0 (LibTorch 2.15.0). Po zmianie wersji LibTorch `python3 -B tools/aten_verify.py --missing`
wybiera tylko ID bez wiersza w aten-verification.tsv, a audyt dołącza je do istniejących; dla 2.15 było to 191 ID:
144 values, 37 unavailable, 10 error, 0 mismatch. Dane nowych operatorów są w
[aten-samples-added.json](aten-samples-added.json) (pisane ręcznie, bo OpInfo z 2.8.0 ich nie zna).
Pozostałe wiersze zachowują wynik z LibTorch 2.8.0.

Kolumna overload: 6840 zgodnych schematów, 408 deklaracji bez schematu (`-`), 1 wywołanie bezpośrednie.
Przebieg wykrył i naprawił w dispatch.hpp: wybór przeciążenia (najmniej domyślnych argumentów,
potem najwięcej argumentów bez Optional), rozwinięcie pustego TensorOptions do jawnych None
(również dla metod Tensor), argumenty Dimname podawane jako nazwa, Symbol lub obiekt
(dimnames.inc z tools/aten_dimnames.py, usunięte w 2.2 razem z API nazwanych wymiarów) oraz wynik resize_out i resize_as_out,
który w C++ jest argumentem self. Reguły opisuje lib/rbtorch_ai/dispatch_rules.rb.

Pozostałe ID mają dowody na poziomie nazw ([aten-verification-other.tsv](aten-verification-other.tsv), 1419 ID 1.4,
oraz [c10-verification.tsv](c10-verification.tsv), 3639 ID 1.3) z tools/verification_evidence.py:

| Dowód | 1.4 | 1.3 | Znaczenie |
| --- | ---: | ---: | --- |
| reference | 231 | 440 | Wynik ID porównany z programem C++ (funkcje meta, operatory liczb c10 z numbers-reference.tsv, funkcje enumów c10 z c10-verify-reference.tsv) |
| reference-name | 320 | 454 | Nazwa porównana z C++, przeciążenie nie rozróżnione |
| reference-shared | 259 | 464 | Ścieżka Ruby wspólna z ID porównanym z C++ |
| tested | 69 | 656 | Ścieżka wywołana w teście Minitest |
| tested-shared | 6 | 405 | Ścieżka wspólna z wywołaną w teście |
| untested | 534 | 1220 | Brak dowodu zachowania |

Wzorzec metody instancji `.nazwa` nie liczy wywołań `C.nazwa` i `T.nazwa` (funkcje modułów), więc kilka
wcześniejszych dopasowań nazw spadło do tested lub untested.

[c10-verify-reference.tsv](c10-verify-reference.tsv) przechowuje 33793 wyniki C++ dla 61 funkcji c10 z argumentami
enumów (ScalarType, DispatchKey, Backend, BackendComponent, DeviceType, Layout) i małych liczb całkowitych.
[tools/c10_verify.py](../tools/c10_verify.py) wywołuje każdą funkcję dla całej dziedziny argumentów (iloczyn
kartezjański), generuje program C++ i [test/c10_verify_cases.rb](../test/c10_verify_cases.rb);
[test/c10_verify_test.rb](../test/c10_verify_test.rb) porównuje wynik lub błąd każdego wywołania. Przebieg wykrył
i usunął w Ruby odrzucanie danych, które C++ przyjmuje: `nil` jako ScalarType::Undefined, klucze aliasów i
Undefined w is_included_in_alias, runtime_dispatch_key_set_has, to_runtime_per_backend_functionality_key i
format_value('key'), BackendComponent InvalidBit, nazwy Backend (np. QuantizedXPU, UNKNOWN_BACKEND) oraz
DeviceType metal w device_type_name i is_valid_device_type.

```sh
python3 -B tools/c10_verify.py /tmp/c10_verify.cpp   # program C++ i test/c10_verify_cases.rb
c++ -std=c++20 -I"$LIBTORCH/include" /tmp/c10_verify.cpp -L"$LIBTORCH/lib" -Wl,-rpath,"$LIBTORCH/lib" \
  -ltorch_cpu -lc10 -o /tmp/c10_verify && /tmp/c10_verify > audit/c10-verify-reference.tsv
ruby -Ilib -Iext test/c10_verify_test.rb
```

```sh
cd ext/rbtorch_ai && LIBTORCH=... ruby extconf.rb --enable-audit && make -j4 && cd ../..
python -B tools/aten_samples.py audit/aten-samples.json   # Python z torch==2.8.0 (opcjonalnie)
python3 -B tools/aten_verify.py /tmp/av          # program C++ i expected.jsonl
for i in 0 1 2 3; do ruby -Ilib -Iext tools/aten_verify.rb /tmp/av $i 4 & done; wait
python3 -B tools/aten_verify.py --audit /tmp/av  # audit/aten-verification.tsv
python3 -B tools/verification_evidence.py /tmp/meta/cases.json
```

Pełny przebieg trwa około 25 minut na 4 rdzeniach. `ONLY=12,40` powtarza wybrane przypadki do actual_extra.jsonl.

## Wersja 1.5.0

[autograd-implemented.tsv](autograd-implemented.tsv) z tools/autograd_api.py przypisuje ścieżkę Ruby
wszystkim 467 ID etapu 1.5 ze [scope.tsv](scope.tsv) (stan 2.5.0, LibTorch 2.15.0):
464 wiązania natywnych z ext/rbtorch_ai/autograd_*.hpp i 3 adaptery (`Autograd.backward`, `Autograd.grad`,
`Tensor#backward`). Kolumna scope opisuje ograniczenia, a [autograd-open.tsv](autograd-open.tsv) jest puste.
RDoc ścieżek jest w lib/rbtorch_ai/autograd_api.rb.

- ext/rbtorch_ai/gvl.hpp: silnik działa przez rb_thread_call_without_gvl, callbacki Ruby przez
  rb_thread_call_with_gvl. Wyjątek Ruby przechodzi przez C++ jako `CallbackError` i jest zgłaszany ponownie.
  Obiekty Ruby trzymane przez C++ są w jednym Hash (korzeń GC); destruktory tylko kolejkują klucz.
- Symbole bez eksportu (GraphTask, GraphTaskGuard, NodeGuard, ChainedViewFunc, CppFunctionTensorPreHook,
  CppFunctionSingleTensorPreHook, DelayWarningHandler, InputBuffer::variables, TypeAndSize::zeros) są
  odtworzone w autograd_engine.hpp i autograd_meta.hpp według źródeł v2.15.0. VariableHooks wywołuje się
  przez at::impl::GetVariableHooks().
- Profiler Kineto potrzebuje include/kineto (extconf.rb i windows.rb dodają katalog, jeśli istnieje).
- [autograd-reference.tsv](autograd-reference.tsv) to wynik tools/autograd_reference.cpp; test/autograd_api_test.rb
  porównuje z nim wyrażenia z test/autograd_api_cases.rb, a test/autograd_engine_test.rb sprawdza GVL,
  wątki, wyjątki, tryby, hooki i zwalnianie callbacków.

```sh
python3 -B tools/autograd_api.py
c++ -std=c++20 -I"$LIBTORCH/include" -I"$LIBTORCH/include/torch/csrc/api/include" tools/autograd_reference.cpp \
  -L"$LIBTORCH/lib" -Wl,-rpath,"$LIBTORCH/lib" -ltorch_cpu -lc10 -o /tmp/autograd_reference
/tmp/autograd_reference > audit/autograd-reference.tsv
ruby -Ilib -Iext test/autograd_api_test.rb && ruby -Ilib -Iext test/autograd_engine_test.rb
```

## Wersja 1.6.0

[nn-implemented.tsv](nn-implemented.tsv) z tools/nn_api.py przypisuje ścieżkę Ruby wszystkim 2539 ID etapu 1.6
ze [scope.tsv](scope.tsv): 2432 wiązania natywne i 107 adapterów (AnyModule/AnyValue, ModuleHolder, kontenery
Ruby, `Parallel.data_parallel`). Rodziny szablonów wskazują pierwszą konkretną klasę, kolumna scope opisuje
ograniczenia, a [nn-open.tsv](nn-open.tsv) jest puste. RDoc ścieżek jest w lib/rbtorch_ai/nn_api.rb.

- tools/nn_options.py czyta nagłówki opcji i tworzy ext/rbtorch_ai/nn_options.inc (139 klas, 69 aliasów)
  oraz [nn-options.json](nn-options.json) (pola w kolejności nagłówka). tools/generate_modules.rb i
  tools/generate_functional.rb biorą z niego konstruktory modułów i funkcji przyjmujących obiekt opcji.
- Symbole bez eksportu (CrossMapLRN2d forward/backward, parallel::replicate, ReduceAdd, replicate_grad_edges,
  `*_with_indices`, `_interp_output_size`, `_unpool_output_size`) są odtworzone w ext/rbtorch_ai/nn_extras.cpp
  według źródeł v2.8.0, bez nagłówków CUDA.
- [nn-reference.tsv](nn-reference.tsv) to wynik tools/nn_reference.cpp (generuje go tools/nn_reference.py razem
  z test/nn_api_cases.rb). test/nn_api_test.rb porównuje 316 przypadków w jednym wątku: opcje, 132 moduły
  (forward, gradienty, eval, clone, float64), functional, kontenery, init, utils i archiwa.

```sh
python3 -B tools/nn_options.py && ruby tools/generate_modules.rb && ruby tools/generate_functional.rb
python3 -B tools/nn_api.py && python3 -B tools/nn_reference.py
c++ -std=c++20 -I"$LIBTORCH/include" -I"$LIBTORCH/include/torch/csrc/api/include" tools/nn_reference.cpp \
  -L"$LIBTORCH/lib" -Wl,-rpath,"$LIBTORCH/lib" -ltorch_cpu -lc10 -o /tmp/nn_reference
/tmp/nn_reference > audit/nn-reference.tsv
ruby -Ilib -Iext test/nn_api_test.rb
```

## Wersja 2.0.0

`python3 -B tools/api_scope.py --reclassify` stosuje regułę `NOT_EXPORTED` do istniejącego [scope.tsv](scope.tsv)
bez inwentarza Clang: 9 deklaracji bez `TORCH_API`/`TORCH_PYTHON_API`, nieobecnych w `nm -D --defined-only`
libtorch_python.so i libtorch_cpu.so 2.8.0, ma status internal i podstawę `not-exported`. Skrypt odtwarza
[scope-summary.tsv](scope-summary.tsv) (18740 publicznych ID, etap 1.9: 1268) i [non-public.tsv](non-public.tsv)
z uzasadnieniem dla każdego ID. tools/ext_api.py pomija te ID, [ext-open.tsv](ext-open.tsv) ma 14 ID XPU.
W 2.3 (LibTorch 2.15.0) `THPStream_init` jest eksportowane, więc reguła obejmuje 8 deklaracji.

`python3 -B tools/final_table.py` łączy scope.tsv, manifesty etapów i tabele weryfikacji w
[api-2.0.tsv](api-2.0.tsv) (id, etap, profile, C++, typ, Ruby, wiązanie, dowód) oraz
[api-2.0-summary.tsv](api-2.0-summary.tsv). Dowód `stage-reference` oznacza ID etapu 1.5–1.9 bez tabeli
dowodu per ID; wiązanie `-` w etapach 1.3–1.4 oznacza brak zapisanego rodzaju w starszych manifestach.
Skrypt niczego nie uruchamia. Ścieżka Ruby nie jest dowodem zgodności.

## Wersja 1.9.0

Stan 2.6.0 (LibTorch 2.15.0): 1525 z 1540 ID ma ścieżkę Ruby (1499 natywnych, 26 adapterów), a ext-open.tsv ma 15 ID
XPU. ext-reference.tsv ma 22 przypadki: 15 dawnych bez zmian i 7 nowych (store_list_keys, pre_mul_sum,
complex_view_as_real, assert_root_rank, group_support, stable_device, stable_tensor). hardware-1.9.tsv opisuje budowy
z LibTorch 2.15.0. 17 wierszy CUDA w upgrade/2.8.0-2.15.0/methods.tsv pochodzi z budowy --enable-cuda.
Nagłówki ATen/cuda/MemPool.h i at::xpu::MemPool są poza skanowanym zestawem. Dalszy opis podaje liczby z wersji 1.9.0.

[ext-implemented.tsv](ext-implemented.tsv) z tools/ext_api.py przypisuje ścieżkę Ruby 1254 z 1277 ID etapu 1.9 (od 2.0.0: z 1268)
ze [scope.tsv](scope.tsv): 1227 wiązań natywnych (ext/rbtorch_ai/ext_misc.cpp, ext_c10d.cpp, ext_aoti.cpp,
ext_cuda.cpp, ext_python.cpp, autograd_dynamo.hpp, custom.cpp, registration.cpp, stable.cpp) i 27 adapterów
(lib/rbtorch_ai/extensions.rb, kopie v2.8.0 w ext_c10d_hooks.cpp i ext_python_extras.cpp, szablony wariadyczne).
[ext-open.tsv](ext-open.tsv) ma 23 ID z powodem: 14 funkcji c10::xpu (brak libtorch_xpu do linkowania i GPU
Intel) oraz 9 funkcji bez eksportu, które inicjują wewnętrzny stan LibTorch (THPStream_init, THPException_init,
THPGenerator_init, THPVariable_initModule, registerDtypeObject, registerLayoutObject, initializeMemoryFormats,
tensor_from_cuda_array_interface, torch::unwind::stats); wiązania Ruby zgłaszają NotImplementedError.
RDoc ścieżek jest w lib/rbtorch_ai/ext_api.rb.

- tools/ext_methods.rb wypisuje metody załadowanych klas; manifest łączy trzy budowy (CPU, --enable-cuda,
  --enable-python), a wiersze profilu cuda i python rozwiązuje w budowie danego wariantu.
- [ext-reference.tsv](ext-reference.tsv) to wynik tools/ext_reference.cpp. test/ext_api_test.rb porównuje 15
  przypadków z test/ext_api_cases.rb (enumtype, ExpandingArray, count_tensors, SchemaInfo, pickle, magazyny c10d,
  ReduceOp, narzędzia c10d, uchwyty AOTInductor) i sprawdza adaptery oraz przypadki wariantów CUDA i Python.
- Graph#create_python_op z 1.8 zgłasza teraz NotImplementedError: Graph::createPythonOp i ConcretePythonOp nie są
  eksportowane przez libtorch_python 2.8.0, a wywołanie przez leniwe wiązanie kończyło proces.
- [hardware-1.9.tsv](hardware-1.9.tsv) zapisuje dla każdego wariantu budowę, instalację, ładowanie, testy
  i urządzenie. CUDA i XPU: brak sprzętu; Windows: niewykonane.

```sh
ruby -I<build> -Ilib tools/ext_methods.rb > /tmp/ext-cpu.json   # oraz budowy --enable-cuda i --enable-python
python3 -B tools/ext_api.py /tmp/ext-cpu.json /tmp/ext-cuda.json /tmp/ext-python.json
c++ -std=c++20 -I"$LIBTORCH/include" -I"$LIBTORCH/include/torch/csrc/api/include" tools/ext_reference.cpp \
  -L"$LIBTORCH/lib" -Wl,-rpath,"$LIBTORCH/lib" -ltorch_cpu -lc10 -o /tmp/ext_reference
/tmp/ext_reference > audit/ext-reference.tsv
ruby -Ilib -Iext test/ext_api_test.rb
```

## Wersja 1.8.0

[jit-implemented.tsv](jit-implemented.tsv) z tools/jit_api.py przypisuje ścieżkę Ruby wszystkim 1492 ID etapu 1.8
ze [scope.tsv](scope.tsv) (stan 2.5.0, LibTorch 2.15.0): 1446 wiązań natywnych (ext/rbtorch_ai/jit_api.cpp, jit_ir.cpp, jit_runtime.cpp,
jit_frontend.cpp, jit_tracer.cpp) i 46 adapterów. [jit-open.tsv](jit-open.tsv) jest puste, a RDoc ścieżek jest
w lib/rbtorch_ai/jit_api.rb. tools/jit_methods.rb wypisuje metody załadowanych klas, więc manifest nazywa tylko
istniejące ścieżki.

- Symbole bez eksportu w libtorch_cpu.so (m.in. restoreAccurateTypeTags, checkHasValidSetGetState, VectorReader,
  StringViewReader, ClassDef::create z właściwościami, ProfileOp, operator<< dla Code, toString(OpCode),
  ModuleInstanceInfo, InterpreterContinuation::operator()) są odtworzone w ext/rbtorch_ai/jit_extras.cpp według
  źródeł v2.15.0; deklaracje bez definicji w LibTorch (Graph::createDifferentiableSubgraph, Pickler::pushEmptyDict,
  Object(QualifiedName, ...)) dostały treść opisaną w nagłówku. ArgumentStash ma własny stos wątku rozszerzenia,
  a InterpreterState#get_future przyszłość z run_async (InterpreterStateImpl nie jest eksportowany).
- Graph#create_python_op i PythonOp#autograd_function wymagają obiektów CPython i istnieją tylko w budowie
  z --enable-python; pozostałe metody PythonOp wywołują metody wirtualne węzła.
- [jit-reference.tsv](jit-reference.tsv) to wynik tools/jit_reference.cpp. test/jit_api_test.rb porównuje 34
  przypadki z test/jit_api_cases.rb: forward z argumentami nazwanymi, metody, parametry, bufory, atrybuty, grafy,
  schematy, rekordy archiwum zapisanego przez Ruby i C++ (bez losowego serialization_id), archiwa wymiany
  w test/fixtures/jit (C++→Ruby i Ruby→C++ z plikami dodatkowymi), błędy wczytania i wywołania, kompilację,
  pickle, śledzenie, freeze i parser schematów.

```sh
ruby -I<build> -Ilib tools/jit_methods.rb > /tmp/jit-methods.json && python3 -B tools/jit_api.py /tmp/jit-methods.json
ruby -I<build> -Ilib -rrbtorch_ai -e 'require_relative "test/jit_api_cases"; JitApiCases.write_fixture'
c++ -std=c++20 -I"$LIBTORCH/include" -I"$LIBTORCH/include/torch/csrc/api/include" tools/jit_reference.cpp \
  -L"$LIBTORCH/lib" -Wl,-rpath,"$LIBTORCH/lib" -ltorch_cpu -lc10 -o /tmp/jit_reference
/tmp/jit_reference test/fixtures/jit > audit/jit-reference.tsv
ruby -Ilib -Iext test/jit_api_test.rb
```

## Wersja 1.7.0

[training-implemented.tsv](training-implemented.tsv) z tools/training_api.py przypisuje ścieżkę Ruby wszystkim
565 ID etapu 1.7 ze [scope.tsv](scope.tsv): 411 wiązań natywnych (torch::optim, samplery, MNIST, Normalize,
TensorDataset, Stack) i 154 adaptery (potok danych w wątkach Ruby, grupy parametrów, operatory archiwów).
[training-open.tsv](training-open.tsv) jest puste, a RDoc ścieżek jest w lib/rbtorch_ai/training_api.rb.

- tools/optim_options.py czyta pola TORCH_ARG nagłówków sześciu algorytmów i tworzy
  ext/rbtorch_ai/optim_fields.inc (makra klas i pól dla training.cpp), lib/rbtorch_ai/optim_options.rb (klasy
  Ruby z RDoc) oraz [optim-options.json](optim-options.json) (12 klas, 59 pól w kolejności nagłówka).
- `torch::optim::serialize` dla int64_t i std::vector<int64_t> nie jest eksportowane przez libtorch_cpu.so;
  training.cpp odtwarza je według torch/csrc/api/src/optim/serialize.cpp v2.8.0.
- [training-reference.tsv](training-reference.tsv) to wynik tools/training_reference.cpp, który drukuje pola
  przez te same makra optim_fields.inc. test/training_api_test.rb porównuje 57 przypadków z
  test/training_api_cases.rb w jednym wątku.

```sh
python3 -B tools/optim_options.py && python3 -B tools/training_api.py
c++ -std=c++20 -I"$LIBTORCH/include" -I"$LIBTORCH/include/torch/csrc/api/include" tools/training_reference.cpp \
  -L"$LIBTORCH/lib" -Wl,-rpath,"$LIBTORCH/lib" -ltorch_cpu -lc10 -o /tmp/training_reference
/tmp/training_reference > audit/training-reference.tsv
ruby -Ilib -Iext test/training_api_test.rb
```

## Aktualizacja LibTorch

Wersję LibTorch, do której odnosi się audyt, zawiera plik [LIBTORCH_VERSION](../LIBTORCH_VERSION).
Narzędzia czytają ją przez tools/libtorch.py, a extconf.rb przez ext/rbtorch_ai/libtorch_version.rb.
Skan innej wersji wymaga `LIBTORCH_EXPECTED=<wersja>`.

```bash
# Python z modułem clang; LIBCLANG i CLANG_RESOURCE_DIR jak wyżej
PYTHON=venv/bin/python NATIVE=build/native.so tools/libtorch_upgrade.sh 2.15.0 ~/.cache/rbtorch-libtorch
# po kompilacji `make -k` z LIBTORCH=~/.cache/rbtorch-libtorch/libtorch-2.15.0-cpu
python3 -B tools/libtorch_diff.py build make.log audit/upgrade/2.8.0-2.15.0
python3 -B tools/libtorch_diff.py summary audit/upgrade/2.8.0-2.15.0
```

Katalog audit/upgrade/STARA-NOWA:

- `declarations.tsv`: `change` = added, removed, changed (ta sama nazwa kwalifikowana, inny USR,
  para wybrana według podobieństwa typów) albo moved (ten sam USR, inny nagłówek). Kolumny `ruby`
  i `binding` pochodzą z [api-2.0.tsv](api-2.0.tsv) dla starego ID. Od 2.3 wszystkie profile: cpu, runtime,
  distributed, python, cuda, xpu i windows (profile cuda, xpu i windows starej wersji odtworzone ze scope.tsv).
- `operators.tsv`: schematy `schema_str` z ATen/ops/*_ops.h, klucz `operator.overload`.
- `sources.tsv`: pliki LibTorch skopiowane do rozszerzenia ([lista](../tools/upstream_copies.tsv)),
  porównane między tagami. Diffy zostają w katalogu roboczym.
- `unresolved.tsv`: symbole LibTorch importowane przez native.so, których nowa wersja nie eksportuje.
- `build.tsv`: błędy kompilatora z `make -k`, bez powtórzeń.
- `summary.tsv`: liczby według tabeli, etapu i rodzaju zmiany.
- `methods.tsv`: metody Ruby usuniętych ID po przejściu na nową wersję
  (`ruby -I<build>/lib -Ilib tools/removed_methods.rb audit/removed-NOWA.tsv`): `defined`, `inherited`
  albo `missing` (brak wiązania).
- `unscoped.tsv`: metody Ruby nadal związane, których żadna tabela ID w audit/ już nie wymienia (`rescope`).

Po przejściu na nową wersję (etap 2.2 dla 2.15.0):

```bash
python3 -B tools/libtorch_diff.py removed audit/upgrade/2.8.0-2.15.0 2.15.0   # audit/removed-2.15.0.tsv
python3 -B tools/api_scope.py --reclassify                                     # status removed w scope.tsv
ruby -I<build>/lib -Ilib tools/removed_methods.rb audit/removed-2.15.0.tsv > audit/upgrade/2.8.0-2.15.0/methods.tsv
python3 -B tools/libtorch_diff.py prune 2.15.0 audit/upgrade/2.8.0-2.15.0/methods.tsv
```

`prune` usuwa wiersze usuniętych ID z tabel etapów (bez scope.tsv, inwentarzy, removed-*.tsv
i api-*.tsv) oraz bloki RDoc metod `missing`. Kod Ruby i testy poprawia się ręcznie;
test/libtorch_changes.rb pomija w historycznych listach ROADMAP nazwy ze statusem `missing`.

Oba skany muszą pochodzić z tego samego libclang. Skan z LLVM 18 różni się od scope.tsv (LLVM 19)
w 98 z 18068 ID CPU, dlatego porównujemy dwa świeże skany, a nie scope.tsv ze skanem nowej wersji.

Odtworzenie zakresu dla nowej wersji (etap 2.3). Skany LLVM 19 wszystkich profili nowej wersji,
cuda z nagłówkami CUDA z kół nvidia-* (`-isystem`), xpu z nagłówkami SYCL z koła intel-sycl-rt i pustym
c10/xpu/impl/xpu_cmake_macros.h w osobnym katalogu `-isystem`. Profil windows bez maszyny Windows
wyprowadza `libtorch_diff.py windows`; właściwy daje workflow api-inventory.yml (uruchamiany ręcznie).

```bash
S=scan/2.15.0   # cpu.tsv runtime.tsv distributed.tsv python.tsv cuda.tsv xpu.tsv
python3 -B tools/libtorch_diff.py windows audit/scope.tsv $S/cpu.tsv > $S/windows.tsv
python3 -B tools/libtorch_diff.py declarations scan/2.8.0 $S audit/upgrade/2.8.0-2.15.0
python3 tools/audit_api.py > audit/libtorch-2.15.0-cpu.tsv
python3 -B tools/api_scope.py $S audit/sphinx-names.txt "$LIBTORCH/lib" --upgrade audit/upgrade/2.8.0-2.15.0
python3 -B tools/libtorch_diff.py rescope audit/upgrade/2.8.0-2.15.0
# przywraca wiązania zmienionych ID, których metody Ruby nadal są w bibliotece (REV: rewizja sprzed rescope)
python3 -B tools/libtorch_diff.py rebind audit/upgrade/2.8.0-2.15.0 REV |
  ruby -I<build>/lib -Ilib tools/method_status.rb > status.tsv
python3 -B tools/libtorch_diff.py rebind audit/upgrade/2.8.0-2.15.0 REV status.tsv
```

`api_scope.py --upgrade` przenosi z poprzedniego scope.tsv kandydata Ruby i dowód każdego ID bez zmian;
ID `added` i `changed` zaczynają bez nich. ID wyprowadzone z kolidujących USR nie zależą już od numeru
linii. `rescope` usuwa z tabel ID wiersze ID, których nowy zakres nie ma albo które otwiera, przepisuje typ,
nagłówek i profile, a każde publiczne ID bez wiązania dopisuje do tabeli otwartej swojego etapu
(rejestry c10-overloads.tsv i aten-overloads.tsv dostają status `unmapped`). Oba kroki są idempotentne. Tabele przeciążeń
(overloads.tsv i tensor_overloads.tsv z tools/overloads.py i tools/tensor_overloads.py) odtwarzaj przed `api_scope.py`, bo stamtąd pochodzi kolumna `schema`.
