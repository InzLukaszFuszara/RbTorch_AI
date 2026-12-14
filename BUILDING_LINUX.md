# Budowanie rbtorch_ai 1.1.0.pre.1 na Linuksie

Instrukcja dotyczy Linux x86_64, MRI Ruby od 3.1 i **LibTorch 2.8.0 CPU**.
LibTorch zawiera nagłówki i biblioteki [PyTorch C++ API](https://docs.pytorch.org/cppdocs/).
Wersja 1.1.0.pre.1 korzysta ze schematów operatorów z tego konkretnego wydania.
Do budowy gema wystarczą RubyGems, nagłówki Ruby, kompilator C++17 i Make.
Python, CUDA i CMake są zbędne w tym wariancie.

## 1. Przygotuj narzędzia

### Bazzite

Na Bazzite x86_64 użyj [Distrobox](https://distrobox.it/) z Ubuntu 24.04.
Dzięki temu kompilator i nagłówki Ruby zainstalujesz w kontenerze bez zmian
w obrazie systemowym Bazzite. W terminalu Bazzite utwórz kontener tylko raz.

```bash
distrobox create --name rbtorch --image docker.io/library/ubuntu:24.04
distrobox enter rbtorch
```

Po wejściu do kontenera wykonaj poniższe polecenia dla Ubuntu, a następnie
kroki 2–4 w tej samej sesji. Distrobox domyślnie współdzieli katalog domowy
z Bazzite. Gem kompiluj i uruchamiaj za pomocą Ruby z kontenera.

Aby zakończyć sesję, wpisz `exit`. Przy kolejnym uruchomieniu wystarczy
`distrobox enter rbtorch`. Przed ponowną kompilacją ustaw zmienną
`LIBTORCH` zgodnie z krokiem 2.

### Ubuntu 24.04 i Debian 12

W Bashu uruchom poniższe polecenia.
Na innych dystrybucjach zainstaluj odpowiedniki tych pakietów.

```bash
sudo apt update
sudo apt install -y build-essential ruby-full ruby-dev git curl unzip ca-certificates
uname -m
ruby -v
gem --version
g++ --version
```

Sprawdź, czy architektura to `x86_64` i czy Ruby ma wersję co najmniej 3.1.
Użyj tego samego Ruby do budowy, instalacji i uruchamiania programu.

## 2. Zainstaluj LibTorch

Pobierz [oficjalne archiwum CPU](https://download.pytorch.org/libtorch/cpu/) z bibliotekami
współdzielonymi i zależnościami. Wybierz stały katalog bez spacji. Polecenia zakładają
pierwszą instalację w tym miejscu.

```bash
prefix="$HOME/.local/opt/pytorch-2.8.0-cpu"
mkdir -p "$prefix"
curl --fail --location --retry 3 \
  'https://download.pytorch.org/libtorch/cpu/libtorch-shared-with-deps-2.8.0%2Bcpu.zip' \
  -o "$prefix/libtorch.zip"
unzip -q "$prefix/libtorch.zip" -d "$prefix"
export LIBTORCH="$prefix/libtorch"
ls "$LIBTORCH/include/ATen/ATen.h" "$LIBTORCH/lib/"{libtorch,libtorch_cpu,libc10}.so
```

Ostatnie polecenie powinno wypisać cztery pliki. Zmienna `LIBTORCH` wskazuje katalog
zawierający `include` i `lib`. W nowej sesji przed kompilacją ustaw ją ponownie.

```bash
export LIBTORCH="$HOME/.local/opt/pytorch-2.8.0-cpu/libtorch"
```

## 3. Zbuduj i zainstaluj gem

Jeśli pracujesz już w katalogu źródłowym 1.1.0.pre.1, pomiń klonowanie. Poniższy przykład
pobiera źródła z gałęzi wydania 1.1.0.pre.1.

```bash
git clone https://github.com/InzLukaszFuszara/RbTorch_AI.git
cd RbTorch_AI
git fetch origin feature/1.1-windows
git switch --detach FETCH_HEAD
```

W katalogu z `rbtorch_ai.gemspec` wykonaj jako zwykły użytkownik poniższe polecenia.

```bash
gem build rbtorch_ai.gemspec
gem install --local --user-install --no-document rbtorch_ai-1.1.0.pre.1.gem
```

`gem build` pakuje źródła. Dopiero `gem install` uruchamia `extconf.rb`, kompiluje
rozszerzenie i łączy je z LibTorch. Instalator zapisuje ścieżkę do bibliotek w rozszerzeniu.
Zachowaj rozpakowany katalog. Po przeniesieniu LibTorch ustaw nową ścieżkę i powtórz
instalację z opcją `--force`.

## 4. Sprawdź zainstalowaną wersję

```bash
ruby -e 'gem "rbtorch_ai", "= 1.1.0.pre.1"; require "rbtorch_ai"; puts RbTorchAI.ones([2, 3]).sum.item'
```

Oczekiwany wynik to `6.0`. Opcjonalnie uruchom testy projektu zgodnie z
[README](README.md#praca-ze-źródłami).

## Rozwiązywanie problemów

| Objaw | Co sprawdzić |
|---|---|
| `key not found: "LIBTORCH"` | Wykonaj `export LIBTORCH=...` w tej samej sesji co `gem install`. |
| Brak `ruby.h` lub `mkmf` | Zainstaluj nagłówki zgodne z używanym Ruby. Sprawdź `which ruby gem`. |
| Brak `ATen/ATen.h` | Sprawdź ścieżki z kroku 2. Archiwum zawiera własny katalog `libtorch`. |
| `libtorch_cpu.so` lub `libc10.so` nie ładuje się | Sprawdź, czy katalog nadal istnieje. Diagnostycznie uruchom test po `export LD_LIBRARY_PATH="$LIBTORCH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"`. |
| `undefined symbol` lub brak schematu operatora | Sprawdź wersję 2.8.0, ABI C++11 i ewentualne inne wersje LibTorch w `LD_LIBRARY_PATH`. |
| `gem install` kończy się błędem kompilacji | Otwórz `gem_make.out` pod ścieżką podaną przez RubyGems i sprawdź pierwszy błąd kompilatora. |

## Opcjonalne akceleratory

Domyślna konfiguracja korzysta z LibTorch CPU. Dla strumieni CUDA użyj
LibTorch z CUDA i zgodnego CUDA Toolkit z nagłówkami bibliotek matematycznych.
Sprawdź, czy katalog lib zawiera libtorch_cuda_linalg.so, wymagany przez cuSOLVER.
Ustaw LIBTORCH na katalog tej dystrybucji i CUDA_HOME na katalog Toolkit.
Przykład instalacji po zbudowaniu gema

```bash
export CUDA_HOME=/usr/local/cuda
export LD_LIBRARY_PATH="$LIBTORCH/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
gem install --local rbtorch_ai-1.1.0.pre.1.gem -- --enable-cuda
ruby tools/device_probe.rb cuda
```

Dla XPU potrzebujesz LibTorch XPU i środowiska oneAPI z kompilatorem SYCL,
nagłówkami i biblioteką libsycl widocznymi dla kompilatora rozszerzenia.

```bash
gem install --local rbtorch_ai-1.1.0.pre.1.gem -- --enable-xpu
ruby tools/device_probe.rb xpu
```

Dla każdego wariantu użyj osobnego środowiska gemów i właściwego LIBTORCH.
Skrypt sprawdza tylko dostępność urządzenia. Po komunikacie o braku urządzenia
zakończ testy danego wariantu. Błąd ładowania wymaga sprawdzenia zależności
native.so i ścieżek do bibliotek. Testy obliczeń wymagają docelowego sprzętu.

## Opcjonalna integracja z CPythonem

Dla 21 konwersji PyObject użyj katalogu pakietu torch zamiast osobnej dystrybucji
LibTorch. Wymagane są python3-config, nagłówki, współdzielona biblioteka CPython
i odpowiadający im pakiet torch 2.8.0. Przykład dla CPython 3.12 na Linuksie

```bash
export LIBTORCH="$(python3 -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent)')"
export PYTHONHOME="$(python3 -c 'import sys; print(sys.base_prefix)')"
export PYTHONPATH="$(dirname "$LIBTORCH")${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$PYTHONHOME/lib:$LIBTORCH/lib:${LD_LIBRARY_PATH:-}"
gem install --local rbtorch_ai-1.1.0.pre.1.gem -- --enable-python
LD_PRELOAD=libpython3.12.so ruby -rrbtorch_ai -e 'p RbTorchAI::Stable.int64_to_pyobject(42)'
```

Nie łącz różnych kopii bibliotek PyTorch w jednym procesie. Konwersje
inicjują interpreter przy pierwszym użyciu i przechowują referencje w obiektach
Stable::PyObject. Nie zamykaj interpretera, gdy istnieją jeszcze takie obiekty.
