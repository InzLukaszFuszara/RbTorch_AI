# Zmiany

## Niewydane (2.1)

- Plan przejścia na LibTorch 2.15.0 w etapach 2.1–2.6 ([ROADMAP](ROADMAP.md#plan-aktualizacji-do-libtorch-215-2126)).
- Wersja LibTorch w jednym pliku [LIBTORCH_VERSION](LIBTORCH_VERSION); extconf.rb wybiera C++17 lub C++20
  według LibTorch i ostrzega przy innej wersji niż przypięta.
- Narzędzia aktualizacji: tools/libtorch_fetch.py, tools/libtorch_diff.py, tools/libtorch_upgrade.sh,
  tools/upstream_copies.tsv; pomiar 2.8.0 → 2.15.0 w [audit/upgrade/2.8.0-2.15.0](audit/upgrade/2.8.0-2.15.0).
- Gem nadal wymaga LibTorch 2.8.0.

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
