# Budowanie rbtorch_ai 2.12.0 na Linuksie

Instrukcja dotyczy Linux x86_64 i ARM64 (aarch64), MRI Ruby od 3.1 i **LibTorch 2.15.0 CPU** (plik LIBTORCH_VERSION).
LibTorch zawiera nagłówki i biblioteki [PyTorch C++ API](https://docs.pytorch.org/cppdocs/).
Wersja 2.12.0 korzysta ze schematów operatorów z tego konkretnego wydania.
Do budowy gema wystarczą RubyGems, nagłówki Ruby, kompilator C++20 (GCC 10 lub nowszy) i Make. LibTorch od 2.10 wymaga C++20.
Python 3 z pip służy tylko do pobrania LibTorch w kroku 2. CUDA i CMake są zbędne w tym wariancie.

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
sudo apt install -y build-essential ruby-full ruby-dev python3-pip curl ca-certificates
uname -m
ruby -v
gem --version
g++ --version
python3 -m pip --version
```

Sprawdź, czy architektura to `x86_64` lub `aarch64` i czy Ruby ma wersję co najmniej 3.1.
Użyj tego samego Ruby do budowy, instalacji i uruchamiania programu.

## 2. Zainstaluj LibTorch

Skrypt [libtorch_fetch.py](tools/libtorch_fetch.py) składa katalog LibTorch CPU z koła torch w PyPI
(te same nagłówki i biblioteki, ABI C++11). Wymaga Pythona 3 z pip i kompilatora C
do pustej biblioteki libtorch.so (pakiety z kroku 1). Repozytorium nie jest potrzebne. Wybierz stały katalog bez spacji.

```bash
curl -fsSLO https://raw.githubusercontent.com/InzLukaszFuszara/RbTorch_AI/main/tools/libtorch_fetch.py
python3 -B libtorch_fetch.py 2.15.0 "$HOME/.local/opt/libtorch"
export LIBTORCH="$HOME/.local/opt/libtorch/libtorch-2.15.0-cpu"
ls "$LIBTORCH/include/ATen/ATen.h" "$LIBTORCH/lib/"{libtorch,libtorch_cpu,libc10}.so
```

Ostatnie polecenie powinno wypisać cztery pliki. Zmienna `LIBTORCH` wskazuje katalog
zawierający `include` i `lib`. W nowej sesji przed kompilacją ustaw ją ponownie.
Na x86_64 zamiast skryptu możesz rozpakować [oficjalne archiwum CPU](https://download.pytorch.org/libtorch/cpu/)
w wersji 2.15.0 z bibliotekami współdzielonymi; `LIBTORCH` wskazuje wtedy jego katalog `libtorch`.

## 3. Zainstaluj gem

Wykonaj jako zwykły użytkownik, w tej samej sesji co krok 2.
Przy pamięci mniejszej niż 8 GB zmień `-j4` na `-j1`.

```bash
export MAKEFLAGS="-j4"
gem install --user-install --no-document rbtorch_ai
```

RubyGems pobiera gem z [rubygems.org](https://rubygems.org/gems/rbtorch_ai), uruchamia `extconf.rb`, kompiluje
rozszerzenie (kilka minut na czterech rdzeniach) i łączy je z LibTorch. Opcja `--user-install` instaluje gem na Twoim koncie;
bez niej Ruby z pakietów Ubuntu wymaga uprawnień administratora. Instalator zapisuje ścieżkę do bibliotek w rozszerzeniu.
Zachowaj katalog LibTorch. Po jego przeniesieniu ustaw nową ścieżkę i powtórz instalację z opcją `--force`.

## 4. Sprawdź zainstalowaną wersję

```bash
ruby -e 'require "rbtorch_ai"; puts RbTorchAI.ones([2, 3]).sum.item'
```

Oczekiwany wynik to `6.0`. Opcjonalnie uruchom testy projektu zgodnie z
[README](README.md#praca-ze-źródłami).

## Rozwiązywanie problemów

| Objaw | Co sprawdzić |
|---|---|
| `can't open file '.../libtorch_fetch.py'` | Pobierz skrypt poleceniem `curl` z kroku 2 i uruchom go w tym samym katalogu. |
| `You don't have write permissions` | Dodaj opcję `--user-install` do `gem install`. |
| `No module named pip` lub `Missing tools` | Wykonaj `sudo apt install -y python3-pip build-essential` i uruchom skrypt ponownie. |
| `key not found: "LIBTORCH"` | Wykonaj `export LIBTORCH=...` w tej samej sesji co `gem install`. |
| Brak `ruby.h` lub `mkmf` | Zainstaluj nagłówki zgodne z używanym Ruby. Sprawdź `which ruby gem`. |
| Brak `ATen/ATen.h` | Sprawdź ścieżki z kroku 2. Oficjalne archiwum zawiera własny katalog `libtorch`. |
| `libtorch_cpu.so` lub `libc10.so` nie ładuje się | Sprawdź, czy katalog nadal istnieje. Diagnostycznie uruchom test po `export LD_LIBRARY_PATH="$LIBTORCH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"`. |
| `undefined symbol` lub brak schematu operatora | Sprawdź wersję 2.15.0 (extconf.rb ostrzega przy innej), ABI C++11 i ewentualne inne wersje LibTorch w `LD_LIBRARY_PATH`. |
| `gem install` kończy się błędem kompilacji | Otwórz `gem_make.out` pod ścieżką podaną przez RubyGems i sprawdź pierwszy błąd kompilatora. |

## Instalacja ze źródeł

Tak zainstalujesz wersję z gałęzi main zamiast wydanej. Najpierw wykonaj kroki 1 i 2 oraz `sudo apt install -y git`.

```bash
git clone https://github.com/InzLukaszFuszara/RbTorch_AI.git
cd RbTorch_AI
git switch main
export MAKEFLAGS="-j4"
gem build rbtorch_ai.gemspec
gem install --local --user-install --no-document rbtorch_ai-2.12.0.gem
```

## Opcjonalne akceleratory

Domyślna konfiguracja korzysta z LibTorch CPU. Dla strumieni CUDA użyj
LibTorch z CUDA i zgodnego CUDA Toolkit z nagłówkami bibliotek matematycznych.
Sprawdź, czy katalog lib zawiera libtorch_cuda_linalg.so, wymagany przez cuSOLVER.
Ustaw LIBTORCH na katalog tej dystrybucji i CUDA_HOME na katalog Toolkit.
Skrypt `tools/device_probe.rb` jest w repozytorium, uruchom go w katalogu ze źródłami.

```bash
export CUDA_HOME=/usr/local/cuda
export LD_LIBRARY_PATH="$LIBTORCH/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
gem install --user-install --no-document rbtorch_ai -- --enable-cuda
ruby tools/device_probe.rb cuda
```

Dla XPU potrzebujesz LibTorch XPU i środowiska oneAPI z kompilatorem SYCL,
nagłówkami i biblioteką libsycl widocznymi dla kompilatora rozszerzenia.

```bash
gem install --user-install --no-document rbtorch_ai -- --enable-xpu
ruby tools/device_probe.rb xpu
```

Dla każdego wariantu użyj osobnego środowiska gemów i właściwego LIBTORCH.
Skrypt sprawdza tylko dostępność urządzenia. Po komunikacie o braku urządzenia
zakończ testy danego wariantu. Błąd ładowania wymaga sprawdzenia zależności
native.so i ścieżek do bibliotek. Testy obliczeń wymagają docelowego sprzętu.

## Opcjonalna integracja z CPythonem

Dla 21 konwersji PyObject użyj katalogu pakietu torch zamiast osobnej dystrybucji
LibTorch. Wymagane są python3-config, nagłówki, współdzielona biblioteka CPython
i odpowiadający im pakiet torch 2.15.0. Przykład dla CPython 3.12 na Linuksie

```bash
export LIBTORCH="$(python3 -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent)')"
export PYTHONHOME="$(python3 -c 'import sys; print(sys.base_prefix)')"
export PYTHONPATH="$(dirname "$LIBTORCH")${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$PYTHONHOME/lib:$LIBTORCH/lib:${LD_LIBRARY_PATH:-}"
gem install --user-install --no-document rbtorch_ai -- --enable-python
LD_PRELOAD=libpython3.12.so ruby -rrbtorch_ai -e 'p RbTorchAI::Stable.int64_to_pyobject(42)'
```

Nie łącz różnych kopii bibliotek PyTorch w jednym procesie. Konwersje
inicjują interpreter przy pierwszym użyciu i przechowują referencje w obiektach
Stable::PyObject. Nie zamykaj interpretera, gdy istnieją jeszcze takie obiekty.
