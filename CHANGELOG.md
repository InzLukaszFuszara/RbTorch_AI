# Zmiany

## Niewydane

## 2.15.0

Wcześniejsze zwalnianie pamięci i krótsza budowa. Pomiary: [ROADMAP.md](ROADMAP.md#plan-wydajności-212215).

### Dodane

- `RbTorchAI.tidy { ... }` zwalnia po bloku utworzone w nim tensory, bez czekania na GC, a `RbTorchAI.keep` zachowuje wskazane.
  Zasady i ograniczenia: [README.md](README.md#zwalnianie-pamięci).

### Zmienione

- Budowa na Linuksie jest o około jedną trzecią krótsza (381 → 249 s na 4 rdzeniach). Rzadko używane pliki kompilują się z `-O1`.

## 2.14.0

Szybsze partie danych. Pomiary: [ROADMAP.md](ROADMAP.md#plan-wydajności-212215).

### Zmienione

- `TensorDataset`, `MNIST` i `NumoDataset` z `Transforms::Stack` (także po `Normalize`) wybierają całą partię jednym wywołaniem LibTorch.
  Partie i błędy są takie same jak wcześniej.

### Dodane

- `BatchDataset#stacked_batch`: własny zbiór może podać gotową partię, np. przez prywatną metodę `Dataset#select_rows`.
- `RbTorchAI.from_bytes(..., share: true)`: tensor na pamięci zamrożonego napisu, bez kopiowania.

### Naprawione

- Pobieranie parametrów, gradientów i danych zbioru za każdym razem zgłaszało GC ich pełny rozmiar (od 2.12.0), co powodowało zbędne GC.

## 2.13.0

Obliczenia bez blokady Ruby (GVL). Zasady: [README.md](README.md#wątki), pomiary: [ROADMAP.md](ROADMAP.md#plan-wydajności-212215).

### Zmienione

- Operatory ATen, warstwy i funkcje `nn` oraz krok optymalizatora zwalniają GVL, gdy przetwarzają co najmniej 262 144 elementy.
  Cztery wątki z `matmul` 600×600 kończą pracę w 261 ms zamiast 770 ms. Kod, który zmienia ten sam tensor w kilku wątkach
  i polegał na GVL, potrzebuje teraz `Mutex`.
- Bloki Ruby wywoływane przez LibTorch same przejmują GVL. Wcześniej wywołanie bez niego zgłaszało błąd.

### Dodane

- `RbTorchAI.gvl_threshold` i `gvl_threshold=`: próg zwalniania GVL, `nil` wyłącza zwalnianie.

### Naprawione

- `Timeout`, `Thread#raise` i `Thread#kill` podczas `backward` i innych wywołań bez GVL pomijały destruktory C++.

## 2.12.0

Wydajność. Wyniki pomiarów i dalszy plan: [ROADMAP.md](ROADMAP.md#plan-wydajności-212215).

### Zmienione

- Rozszerzenie na Linuksie kompiluje się z `-O2`. Wcześniej 49 z 58 plików miało `-O0`, a z Ruby z rbenv lub ruby-build
  całe rozszerzenie powstawało bez optymalizacji. Budowa trwa o około 20% dłużej, a biblioteka zmalała z 80 do 21 MB.
- Wybór przeciążenia ATen odrzuca niepasujące schematy bez wyjątków C++ i korzysta z danych zapisanych przy rejestracji.
  Wybrane przeciążenia i błędy się nie zmieniły.
- GC zna rozmiar pamięci tensorów CPU. Pętla tysiąca operacji na 4 MB danych zajmuje około 0,2 GB zamiast 4,3 GB.
  `ObjectSpace.memsize_of(tensor)` podaje ten rozmiar.
- `RbTorchAI.tensor` szybciej czyta tablice Integer i Float.

### Dodane

- [Benchmarki](benchmarks/README.md) gema i program porównawczy w C++.

### Naprawione

- `Jit.operator_generator` zawsze zgłaszał TypeError.

## 2.11.0

### Dodane

- `require 'rbtorch_ai/bytes'`: `RbTorchAI.from_bytes` i `Tensor#to_bytes` wymieniają elementy tensora jako napis binarny.
  Korzysta z nich gem `rbros2_torch_bridge`.
- Linux ARM64 (aarch64): budowa, Minitest i tutoriale sprawdzone w CI na Ubuntu 24.04. `tools/libtorch_fetch.py` dołącza
  biblioteki Arm Compute Library, NVPL i libgfortran, których wymaga LibTorch dla tej architektury.
- Workflow CI przyjmuje platformę i wersję Ruby.
- Testy współbieżnego `DataLoader` (kolejność, limit czasu, limit zadań, unieważnianie iteratora) i pętli treningowej
  (gradienty numeryczne, akumulacja, zamrożone warstwy, zmiana tensora w miejscu, statystyki BatchNorm).

### Naprawione

- Instrukcje dla Linuksa i WSL oraz strona Instalacja: gem instaluje `gem install rbtorch_ai` z rubygems.org, bez klonowania
  repozytorium. `tools/libtorch_fetch.py` działa jako pojedynczy pobrany plik, a lista pakietów zawiera `python3-pip`. Skrypt przed pobieraniem sprawdza pip i kompilator C
  i podaje polecenie, które je instaluje.
- `tools/run_tests.rb` na Ruby 4.0 nie wykonywał żadnego testu, a CI pokazywało sukces. Plik bez wykonanych testów jest teraz błędem.
- Referencja `module_adaptive_log_softmax` nie zależy od procesora. Konstruktor `AdaptiveLogSoftmaxWithLoss` w LibTorch losuje
  wagi warstw w kolejności wybranej przez kompilator, więc przy tym samym ziarnie x86_64 i ARM64 dają inne wagi początkowe.

## 2.10.2

### Dodane

- Workflow [CI](.github/workflows/ci.yml), uruchamiany ręcznie: Ruby 3.1, 3.2, 3.3, 3.4 i 4.0 na Ubuntu 24.04, Windows z MSVC
  i Linuksie z MSVC w Wine. Każde zadanie buduje i instaluje gem, uruchamia Minitest i scenariusze Cucumber tutoriali.
- Równoległa budowa na Windows z jom (`$env:MAKE = 'jom'`).
- `tools/windows_dependencies.ps1 -RubyVersion` wybiera wersję Ruby MSVC.
- Metadane gema: opis, adres tutoriali, sprawdzone wersje Ruby i architektury, wymagania budowy.

### Naprawione

- Budowa z LibTorch 2.15.0 (C++20) na Windows x64 z MSVC.
- Budowa z Ruby 3.1 (makro `memcpy` z nagłówków Ruby).
- Awarie procesu na Windows po wyjątku C++ zamienionym na wyjątek Ruby.
- Podklasy Ruby `Nn::Module` i węzły autogradu na Windows zwracają ten sam obiekt Ruby. Wcześniej `Sequential`
  zgłaszał tam „The Ruby object of module … no longer exists”.
- `C10d::HashStore`, `StringCordView::IteratorImpl` i opis `VaryingShape` na Windows, gdzie LibTorch ich nie eksportuje.

## 2.10.1

### Naprawione

- Podklasy Ruby klas `Nn::Module` i gotowych warstw (np. `Nn::LinearImpl`, `Nn::Sequential`) nie zgłaszają już
  `unordered_map::at` w `new`. `initialize` wywołuje się jak w zwykłej klasie, a moduł C++ tworzy `super`.
- `Sequential` wywołuje `forward` podklasy `Nn::Module`, a `children`, `modules` i `[]` zwracają ten sam obiekt Ruby.

### Znane ograniczenia

- `clone` i `Parallel.replicate` podklas Ruby zgłaszają RuntimeError.
- `Sequential` odrzuca podklasę gotowej warstwy, która nadpisuje `forward`, bo LibTorch wywołałby wersję C++.

## 2.10.0

Ostatni etap [zgodności z Numo i Polars](ROADMAP.md#plan-zgodności-z-numo-i-polars-27210).

### Dodane

- `Data::Datasets::PolarsDataset`: zbiór z kolumn `DataFrame` dla istniejących samplerów i DataLoader.
- `Data::Datasets::PolarsBatches`: partie z `LazyFrame` (np. `Polars.scan_parquet`) bez wczytania całości, z zapisem pozycji.
- `RbTorchAI.from_polars`: `as: :hash` (osobny tensor na kolumnę), `temporal: :integer` i `categorical: :codes`.
- `RbTorchAI.polars_categories` zwraca listę kategorii dla kodów.
- Przykłady examples/polars_training.rb i examples/numo_training.rb oraz tabela sprawdzonych wersji w README.

### Zmienione

- `from_polars` zgłasza Ruby rozmiar wczytanych danych, więc GC częściej zwalnia nieużywane tensory w pętlach.

## 2.9.0

Trzeci etap [zgodności z Numo i Polars](ROADMAP.md#plan-zgodności-z-numo-i-polars-27210).

### Dodane

- `require 'rbtorch_ai/polars'` (opcjonalnie, wymaga gema polars-df): `RbTorchAI.from_polars` przyjmuje
  `Polars::Series` i `Polars::DataFrame`, z opcjami `dtype:`, `device:`, `null:` i `share:`.
- `Tensor#to_polars(name:, schema:)` zwraca `Series` dla 1D, `DataFrame` dla 2D i `Series` typu `Polars::Array`
  dla większej liczby wymiarów.

## 2.8.0

Drugi etap [zgodności z Numo i Polars](ROADMAP.md#plan-zgodności-z-numo-i-polars-27210).

### Dodane

- `RbTorchAI.from_numo(narray, share: true)`: tensor na pamięci tablicy Numo, bez kopii. Zapis widać po obu stronach.
- `Tensor#to_numo(share: true)`: tablica Numo na pamięci tensora. Pierwszy zapis w tablicy tworzy jej własną kopię.
- `Data::Datasets::NumoDataset` dla istniejących samplerów, przekształceń i DataLoader.

### Znane ograniczenia

- `NArray#free` i `NArray#store_binary` zwalniają pamięć współdzieloną z tensorem. Gem nie może tego wykryć.

## 2.7.0

Pierwszy etap [zgodności z Numo i Polars](ROADMAP.md#plan-zgodności-z-numo-i-polars-27210).

### Dodane

- `require 'rbtorch_ai/numo'` (opcjonalnie, wymaga gema numo-narray-alt): `RbTorchAI.from_numo(narray, dtype:, device:)`
  i `Tensor#to_numo(dtype:)` kopiują dane bez pośrednich tablic Ruby. `RbTorchAI.tensor` przyjmuje też `Numo::NArray`.

## 2.6.0

Etap 2.6 planu [przejścia na LibTorch 2.15](ROADMAP.md#26--rozszerzenia-konfiguracje-i-wydanie-wersja-260).
Ścieżkę Ruby ma 1525 z 1540 deklaracji rozszerzeń oraz 18884 z 18899 wszystkich publicznych deklaracji
LibTorch 2.15.0. Wariant `--enable-cuda` znów się buduje (CUDA 13.2).

### Dodane

- `C10d`: `Window`, `PreMulSumSupplement`, `ProcessGroup::MergeOptions`, hooki przed i po operacji, hooki przerwania
  i zakończenia, `current_process_group`, `Store#list_keys` i nowe metody `Backend` oraz `ProcessGroup`.
- `Inductor`: `AOTIModelContainerObserver`, uchwyty IValue i RecordFunction, nowe metody runnera
  (`set_observer`, `run_const_fold`, `update_constant_buffer_from_cpu`…).
- `Stable`: `Generator#copy`, `#assign`, `#device` i `#close`, `Accelerator.get_current_stream`
  i `get_current_device_index`.
- Wariant CUDA: `CUDAAllocatorConfig`, `ExpandableSegmentReserveSpec`, `StreamSegmentSize`, `CapturedGraph`,
  `CUDAErrorLogCapture`, `CUDABlasHandleWithWorkspace` i funkcje przestrzeni roboczej BLAS.
- Wariant Python: `thp_stream_init` (dotąd NotImplementedError), `thp_variable_wrap_move`, typ w `thp_variable_wrap`.

### Zmienione

- `Stable::Device`, `Stable::Accelerator::Stream` i `Stable::Accelerator::DeviceGuard` są osobnymi klasami, a nie
  aliasami klas `C10`. Dwie pierwsze dziedziczą po `C10::Device` i `C10::Stream`; metadane `Stable::Tensor` liczy C++.
- `C10d::NCCLPreMulSumSupplement` jest aliasem `C10d::PreMulSumSupplement`.
- Wariant CUDA, za zmianami w LibTorch: `set_use_on_oom` przyjmuje 3 argumenty, czwarty argument `MemPool.new`
  to `no_split`, a wpisy `cublas_handle_stream_to_workspace` mają postać `[uchwyt, strumień, przestrzeń, rozmiar]`.
- Kopie nieeksportowanego kodu LibTorch w rozszerzeniach odpowiadają źródłom v2.15.0.

### Usunięte

- Wariant CUDA: `MemPool#allocator` i `MemPool#is_symmetric` (LibTorch usunął te metody).

### Znane ograniczenia

- Obliczeń na GPU nie wykonano (brak sprzętu). 15 deklaracji XPU nie ma ścieżki Ruby, bo bez libtorch_xpu nie da się
  ich zlinkować. Budowy na Windows x64 z LibTorch 2.15.0 nie sprawdzono.

## 2.5.0

Etap 2.5 planu [przejścia na LibTorch 2.15](ROADMAP.md#25--autograd-torchnn-trening-i-torchscript). Wszystkie
publiczne deklaracje autogradu (467), torch::nn (2528), treningu (565) i TorchScript (1492) z LibTorch 2.15.0
mają metodę Ruby; tabele autograd-open.tsv i jit-open.tsv są puste. Żadna metoda nie znika.

### Dodane

- `Autograd::Node`: `forward_op_name`, `release_resources`, `node_creation_hooks_fired`,
  `set_node_creation_hooks_fired`, `pyobj_slot` oraz liczniki `incref_pyobject`, `decref_pyobject`
  i `try_incref_pyobject` (bez interpretera Pythona zgłaszają RuntimeError); `Autograd.fire_node_creation_hooks`.
- `grad_dtype` i `set_grad_dtype` w `InputMetadata`, `AutogradMeta` i `VariableHooks`.
- `Autograd.get_current_input_grad_buffers`, `Autograd.maybe_override_stale_capture_stream`,
  `InputBuffer#get_for_direct_accumulation`, `SavedVariable#get_raw_data`, `retrieve_unpack_hook`
  w `SavedVariable` i `SavedVariableHooks`, `ForwardADLevel.has_any_level`.
- `Profiler::KinetoEvent`: `flow_id`, `flow_type`, `flow_start`, `external_id`, `is_hidden_event`, `metadata_json`,
  `typed_metadata`, `python_id`, `python_parent_id`, `python_module_id`, `structured_input_shapes`
  i `structured_input_strides`. `Profiler.prepare_profiler` przyjmuje filtr aktywności i rozszerzenia.
- `Jit.pop(stack, %i[int float])` zdejmuje wartości z kontrolą typów; `Jit::GraphExecutor#get_input_independent_plan`,
  `Jit::Graph#num_nodes`, `Jit.obj_loader_func_with_version`, `Jit::TorchCheckValue`, `Jit::ErrorReport::Calls`.

### Zmienione

- Kopie nieeksportowanego kodu LibTorch (silnik autogradu, `InputBuffer`, treści torch::jit, optim::serialize) odpowiadają
  źródłom v2.15.0. Silnik sprawdza przechwycone gradienty tak jak `exec_post_processing` z 2.15.
- Referencje C++ etapów 1.5–1.8 policzone na 2.15.0: 54, 316, 57 i 28 dotychczasowych przypadków bez zmian,
  doszło 9 przypadków autogradu i 6 TorchScript.

## 2.4.0

Etap 2.4 planu [przejścia na LibTorch 2.15](ROADMAP.md#24--c10-i-aten). Wszystkie publiczne deklaracje c10
(3639) i ATen/Tensor (8668) z LibTorch 2.15.0 mają metodę Ruby; tabele c10-open.tsv i aten-open.tsv są puste.

### Dodane

- 66 nowych schematów dyspozytora w `RbTorchAI`, `Tensor` i `Symint`, m.in. `hash_tensor`, `linalg_polar`,
  `_philox_*`, `_upsample_lanczos2d_aa`, `_scaled_mm_v2`, `_scaled_addmm` oraz fabryki `*_like` z argumentem
  `generator:`.
- `RbTorchAI::Accelerator`: pamięć (`empty_cache`, `get_device_stats`, `get_memory_info`…), `get_default_generator`,
  `get_device_capability` i `Accelerator::Graph`; `GraphImplInterface`, `create_graph_impl`, `has_graph_impl`.
- `Context`: precyzja backendów (`float32_precision`), jądro cuDNN depthwise, FA3/FA4, Composable Kernel,
  `get_level_zero`.
- `Tensor#grad_dtype`, `#set_grad_dtype`, `#sym_is_contiguous`, `#is_contiguous_or_false`, `#typed_const_data_ptr`,
  `#is_uniquely_owned`, `Generator#philox_state`, `RbTorchAI.set_printoption_sci_mode`.
- `C10::CachingAllocator::AcceleratorAllocatorConfig` i `ConfigTokenizer` (ustawienia alokatora z hookiem Ruby),
  `C10::DeviceAllocator`, `C10::CachingDeviceAllocator::TraceEntry` i `AnnotationEntry`, `C10::DeviceCapability`.
- `C10::KernelToken`, `C10::SafeKernelFunction`, `OperatorHandle#get_computed_kernel_for_dispatch_key`,
  `#lookup` i `#dispatch_key_extractor`.
- `C10::FakeTensorMode` i metadane fake tensora w `C10::TensorImpl`; `StorageImpl#set_materializer` z blokiem,
  który działa raz, przed pierwszym odczytem danych; `swap_data_ptr`.
- `C10::ComplexBFloat16` i rzutowania `:bcomplex32`, `C10::HeaderOnlyArrayRef` (klasa nadrzędna `ArrayRef`),
  `C10::ScopeExit`, `C10::DebugInfoKind`, `C10.safe_conv`, `C10.sym_equals`, `IValue.from_unsigned`,
  `IValue.from_tuple`. Klasy błędów c10 są w `C10::Errors` jako wartości C++, nie jako wyjątki Ruby.
- 13 metod niedostępnych od 2.2.0 wróciło z typami LibTorch 2.15 ([lista](#220)).

### Zmienione

- `Context#allow_fp16_reduction_cublas` i `#allow_bf16_reduction_cublas` zwracają symbol zamiast true lub false,
  a ich settery mają drugi argument `allow_splitk`. `#check_sparse_tensor_invariants` może zwrócić nil,
  `#allow_tf32_cudnn` przyjmuje operację.
- `C10.add_overflows(a, b, true)` liczy na int64 ze znakiem (dotąd uint64), jak nowy szablon LibTorch.
- `C10::Cuda::CUDACachingAllocator::TraceEntry` i `AnnotationEntry` to te same klasy co w
  `C10::CachingDeviceAllocator`.

### Ograniczenia

- Grafy akceleratora i alokatory urządzeń sprawdzono na CPU tylko w zakresie zgłaszanego błędu.
- Z 191 deklaracji porównanych z programem C++ 47 ma zgodny tylko komunikat błędu: 37 nie ma jądra CPU,
  a 10 wymaga danych, których program porównawczy nie tworzy.
- `KernelFunction#boxed_kernel_functor` zna wyłącznie funktory jąder zarejestrowanych z Ruby.
- Blok `set_materializer` zostaje w pamięci do uruchomienia lub `clear_materializer`, także gdy magazyn zniknie.
- Wariant `--enable-cuda` nie kompiluje się jeszcze z LibTorch 2.15 (zmienione API alokatora CUDA): etap 2.6.

### Poprawki audytu z 2.3.0

- Kolumna `schema` w audit/scope.tsv 2.3.0 była pusta poza 10 wierszami, więc test „każde przeciążenie
  dyspozytora ma wynik” niczego nie sprawdzał. Kolumna ma znów 6866 schematów, a test działa na pełnych danych.
- ID tylko CUDA w removed-2.15.0.tsv jest 35 (19 usuniętych, 16 zmienionych), nie 25.
- Programy referencyjne ATen (ops, meta, simple, types, verify) używały usuniętych nazwanych wymiarów albo
  brakowało im importu i nie działały z 2.15; są poprawione i uruchomione.

### Narzędzia

- `libtorch_diff.py rebind`: ID `changed`, których metoda Ruby nadal działa, dostają nowe ID bez zmian w kodzie
  (100 ze 139 w tym etapie).
- `aten_verify.py --missing` porównuje z C++ tylko ID bez wyniku i zachowuje pozostałe wiersze;
  audit/aten-samples-added.json trzyma ręczne dane dla nowych operatorów.
- tools/c10_additions.py: tabela i RDoc deklaracji c10 z aktualizacji LibTorch.

## 2.3.0

Etap 2.3 planu [przejścia na LibTorch 2.15](ROADMAP.md#23--zakres-publicznego-api-215). Kod rozszerzenia
i interfejs Ruby się nie zmieniają; zmienia się zakres audytu.

### Zakres API LibTorch 2.15.0

- [audit/scope.tsv](audit/scope.tsv) opisuje LibTorch 2.15.0: 18 899 publicznych ID (2.8.0: 18 740).
  ID bez zmian zachowują wiązania i dowody z 2.0.0; 999 ID dodanych lub zmienionych w 2.15 oraz
  `THPStream_init` (od 2.15 eksportowane) są w tabelach otwartych etapów (c10-open.tsv, aten-open.tsv,
  autograd-open.tsv, jit-open.tsv, ext-open.tsv) i wracają w etapach 2.4–2.6.
- Pomiar różnic obejmuje wszystkie profile (cuda, xpu i windows też): 898 dodanych, 145 zmienionych,
  704 usunięte ID. [removed-2.15.0.tsv](audit/removed-2.15.0.tsv) ma teraz także 35 ID tylko CUDA; ich metody
  w wariancie `--enable-cuda` sprawdzi etap 2.6.
- Profil windows 2.15.0 jest wyprowadzony z profilu cpu (`tools/libtorch_diff.py windows`) do czasu
  uruchomienia workflow api-inventory.yml na Windows.
- Nowe kroki narzędzi: `tools/api_scope.py … --upgrade`, `tools/libtorch_diff.py windows` i `rescope`
  ([audit/README.md](audit/README.md#aktualizacja-libtorch)).

### Przestarzałe

94 metody Ruby wiążą deklaracje, które LibTorch 2.15 nadal dostarcza, ale poza nagłówkami zakresu
([unscoped.tsv](audit/upgrade/2.8.0-2.15.0/unscoped.tsv)): `RbTorchAI::C10::LLVM` (47 metod),
`RbTorchAI::C10::StringView` (31), `RbTorchAI::TensorAccessor` i `RbTorchAI::GenericPackedTensorAccessor` (13),
`RbTorchAI.maybe_wrap_dims`, `RbTorchAI.maybe_wrap_dims_n`, `RbTorchAI.wrap_all_dims`. Działają jak w 2.2.0,
ale nie należą już do mierzonego zakresu. 9 kolejnych (`C10::ArrayRef`, `C10d::NCCLPreMulSumSupplement.new`)
zostanie przypisanych do nowych ID w 2.4 i 2.6.

## 2.2.0

Etap 2.2 planu [przejścia na LibTorch 2.15](ROADMAP.md#22--kompilacja-i-ładowanie-z-libtorch-215-cpu).
Zawiera też narzędzia etapu 2.1 (dotąd niewydane).

### LibTorch 2.15.0

- Gem wymaga LibTorch 2.15.0 ([LIBTORCH_VERSION](LIBTORCH_VERSION)) i kompilatora C++20
  (extconf.rb wybiera `-std=c++20` albo `/std:c++20` według TorchConfig.cmake).
- Linux: tools/libtorch_fetch.py składa LibTorch CPU z koła torch w PyPI. Windows:
  tools/windows_dependencies.ps1 pobiera koło torch 2.15.0 z PyPI (SHA-256 z PyPI) zamiast archiwum
  z download.pytorch.org; wariant Windows z 2.15.0 nie był jeszcze uruchomiony.
- Węzły autograd są w LibTorch 2.15 obiektami `c10::intrusive_ptr`: rejestr Proców (gvl.hpp)
  trzyma `weak_intrusive_ptr`, a interfejs Ruby się nie zmienia.
- Nowe argumenty opcjonalne: `Node#add_input_metadata` i `InputMetadata.new` (grad_dtype),
  `InputBuffer#add` (węzeł odbiorcy), `Autograd.wrap_outputs_private` (pure_view; węzeł dostaje
  hooki tworzenia jak w `Function::apply`), `CompiledNodeArgs#collect_pynode_objs` (obiekty nieprzezroczyste).
  `PyCompilerInterface#call_accumulate_grad` przyjmuje `variable_grad` i zwraca tensor;
  `SwapSavedVariables#retrieve_pynode_objs` zwraca trzy pozycje. Klucze `ExperimentalConfig`
  odpowiadają konstruktorowi 2.15 (bez `profiler_metrics` i `profiler_measure_per_kernel`, nieznany klucz to błąd).
- Referencje C++ odtworzone na 2.15.0 (nn, autograd, jit, liczby c10, enumy c10). Różnice względem
  2.8.0 pochodzą z LibTorch: treść komunikatów błędów, nasycanie `Float8_e4m3fn` do ±448 zamiast NaN,
  nowy typ `bcomplex32`.

### Usunięte metody (niezgodne wstecz)

LibTorch 2.15 usunął 679 deklaracji publicznych z 2.8.0 ([audit/removed-2.15.0.tsv](audit/removed-2.15.0.tsv)),
m.in. całe API nazwanych wymiarów. 152 metody Ruby straciły wiązanie
([audit/upgrade/2.8.0-2.15.0/methods.tsv](audit/upgrade/2.8.0-2.15.0/methods.tsv), status `missing`):

  - `RbTorchAI`: `align_tensors`, `check_names_valid_for`, `cholesky`, `cholesky_out`, `cholesky_outf`, `default_names`, `dim_list_to_bitset`, `dimname_to_position`, `dimnames_to_positions`, `has_names`, `internal_set_names_inplace`, `legacy_cat_wrap_dim`, `legacy_cat_wrap_dim_symint`, `maybe_wrap_dim`, `qr`, `qr_out`, `qr_outf`, `report_nyi_dimname_overload`, `unify_from_right`
  - `RbTorchAI::AotInductor::MaybeOwningAtenTensorHandle`: `#assign`, `#close`, `#data_ptr`, `#get`, `#release`, `#reset`, `#size`, `#sizes`, `#storage_offset`, `#stride`, `#strides`, `#to_handle`, `.new`
  - `RbTorchAI::Autograd`: `.delete_node`
  - `RbTorchAI::Autograd::Node`: `#pyobj`, `#set_pyobj`
  - `RbTorchAI::C10`: `.log_message_fatal`, `.named_not_supported_kernel`, `.unsigned_negative`, `.unsigned_signum`
  - `RbTorchAI::C10::Bitset`: `#!=`, `#assign`, `#close`, `#for_each_set_bit`, `#get`, `#is_entirely_unset`, `#set`, `#unset`, `.new`, `.num_bits`
  - `RbTorchAI::C10::BoxedKernel`: `.make_named_not_supported`
  - `RbTorchAI::C10::IValue`: `#to_dimname`
  - `RbTorchAI::C10::KernelFunction`: `.make_named_not_supported`
  - `RbTorchAI::C10::NamedTensorMetaInterface`: `#clone`, `#close`, `#slow_dim`, `.new`
  - `RbTorchAI::C10::SymInt`: `#expect_size`
  - `RbTorchAI::C10::SymNodeImpl`: `#expect_size`
  - `RbTorchAI::C10::Symbol`: `#is_dimname`, `.dimname`
  - `RbTorchAI::C10::TensorImpl`: `#has_named_tensor_meta`, `#named_tensor_meta`, `#set_named_tensor_meta`
  - `RbTorchAI::Context`: `#alert_cublas_config_not_deterministic`
  - `RbTorchAI::C10d`: `.make_nccl_pre_mul_sum`
  - `RbTorchAI::C10d::ProcessGroup`: `#backend_supports_sequence_numbers`, `#set_sequence_number_for_group`
  - `RbTorchAI::CppFunction`: `.make_named_not_supported`
  - `RbTorchAI::Dimname`: `#!=`, `#==`, `#close`, `#is_basic`, `#is_wildcard`, `#matches`, `#symbol`, `#to_s`, `#type`, `#unify`, `.from_symbol`, `.is_valid_name`, `.wildcard`
  - `RbTorchAI::NamedTensorMeta`: `#check_invariants`, `#clone`, `#close`, `#names`, `#set_names`, `#slow_dim`, `.new`
  - `RbTorchAI::Namedinference`: `.are_names_equal`, `.broadcast_to_outnames`, `.check_names_for_dot`, `.compute_baddbmm_outnames`, `.compute_bmm_outnames`, `.compute_broadcast_outnames`, `.compute_cat_outnames`, `.compute_cdist_outnames`, `.compute_diagonal_outnames`, `.compute_matmul_outnames`, `.compute_squeeze_outnames`, `.propagate_names`, `.propagate_names_except`, `.propagate_names_for_addmm`, `.propagate_names_for_addmv`, `.propagate_names_for_expand`, `.propagate_names_for_reduction`, `.propagate_names_if_nonempty`, `.propagate_names_if_present_and_nonempty`
  - `RbTorchAI::Namedinference::TensorName`: `#close`, `#to_dimname`, `#unify`, `.new`
  - `RbTorchAI::Namedinference::TensorNames`: `#append`, `#check_unique`, `#close`, `#to_dimname_vec`, `#unify_from_right_inplace`, `.new`
  - `RbTorchAI::NamesMode`: `.is_enabled`, `.set_enabled`
  - `RbTorchAI::Nn::UnflattenOptions`: `#dimname`, `#dimname=`, `#namedshape`, `#namedshape=`
  - `RbTorchAI::NoNamesGuard`: `#close`, `#reset`, `.new`
  - `RbTorchAI::Tensor`: `#align_as`, `#align_to`, `#cholesky`, `#get_named_tensor_meta`, `#has_names`, `#is_variable`, `#names`, `#opt_names`, `#qr`, `#refine_names`, `#rename`, `#rename_`
  - `RbTorchAI::TensorIterator`: `#get_dim_names`

Pozostałe metody usuniętych ID działają dalej, bo obsługują też inne przeciążenia
(np. `RbTorchAI.sum` bez `Dimname`) albo te same byty pod nową tożsamością Clang (np. `c10::ArrayRef`).

### Tymczasowo niedostępne (wracają w 2.4)

Typowane wiązania sygnatur, które LibTorch 2.15 zmienił, wrócą z nowymi typami w etapie 2.4:
`Context#allow_tf32_cudnn`, `#allow_bf16_reduction_cublas`, `#allow_fp16_reduction_cublas`,
`#set_allow_bf16_reduction_cublas`, `#set_allow_fp16_reduction_cublas`, `#check_sparse_tensor_invariants`,
`#set_check_sparse_tensor_invariants`, `#get_rocm_fa_preferred_backend`, `Indexing.dispatch_index`,
`Indexing.dispatch_index_put_`, `Indexing.set_item`, `TensorIterator#set_output_raw_strided`,
`RecordFunction#before`.

### Narzędzia

- Etap 2.1: LIBTORCH_VERSION, tools/libtorch.py, tools/libtorch_fetch.py, tools/libtorch_diff.py,
  tools/libtorch_upgrade.sh, tools/upstream_copies.tsv; pomiar 2.8.0 → 2.15.0 w
  [audit/upgrade/2.8.0-2.15.0](audit/upgrade/2.8.0-2.15.0).
- `libtorch_diff.py removed` (audit/removed-WERSJA.tsv), `libtorch_diff.py prune` (wiersze tabel audytu
  i bloki RDoc metod bez wiązania), tools/removed_methods.rb (status metod Ruby usuniętych ID),
  `libtorch_fetch.py WERSJA --windows` (adres i SHA-256 koła Windows).
- `api_scope.py --reclassify` nadaje usuniętym ID status `removed`; generatory pomijają je przez
  `libtorch.removed()`. Programy referencyjne biorą standard C++ z `libtorch.cxx_standard()`.

## 2.0.0

Wydanie zamyka plan 1.2–2.0 dla LibTorch 2.8.0 na decyzję właściciela projektu.
Nie deklaruje 100% zgodności: warunki z [ROADMAP 2.0](ROADMAP.md#20--warunki-pełnego-pokrycia)
nie są spełnione, a otwarte pozycje opisuje [stan wydania 2.0.0](ROADMAP.md#stan-wydania-200).

### Zakres

- 18726 z 18740 publicznych deklaracji ma ścieżkę Ruby. [Tabela C++ → Ruby](audit/api-2.0.tsv) i
  [podsumowanie](audit/api-2.0-summary.tsv) generuje `python3 -B tools/final_table.py`.
- 9 deklaracji, których LibTorch 2.8.0 nie eksportuje (brak `TORCH_API`/`TORCH_PYTHON_API`,
  brak w tablicy symboli dynamicznych), ma status internal ([uzasadnienie](audit/non-public.tsv)).
  Metody Ruby nadal zgłaszają NotImplementedError. Poprzednio 18749 publicznych ID.

### Poprawki

- `C10::FunctionType.create` przyjmuje funkcję zwróconą przez `CompilationUnit#find_function`.
  `C10::CompilationUnit` to ta sama klasa co `Jit::CompilationUnit`, a od 1.8 `find_function`
  zwraca `Jit::GraphFunction` (regresja `runtime_third_test#test_compilation`).
- `Generator#set_pyobj` w wariancie --enable-python przyjmuje obiekt THPGenerator.
  Wiązanie z rest.hpp, odrzucające każdy obiekt, nadpisywało metodę z python.cpp.
- `aten_simple_test`: `Context.version_cudnn` zgłasza błąd tylko bez cuDNN (`Context.has_cudnn`).
- RuboCop: podział zbyt długiego wiersza w ext/rbtorch_ai/extconf.rb.

### Znane ograniczenia

- 14 funkcji `c10::xpu` bez linkowania i uruchomienia (brak libtorch_xpu i GPU Intel).
- Brak przebiegów CUDA i XPU na GPU oraz Windows x64 (CPU, CUDA, XPU).
- Dowody zachowania per ID: 1444 ID c10 i 726 ID ATen bez testu, 454 ID ATen tylko z błędem,
  716 ID ATen z jądrem spoza CPU; etapy 1.5–1.9 (6269 ID) mają tylko przypadki referencyjne etapu.
- Hooki pack/unpack zapisanych tensorów nie są zakotwiczone dla GC.
