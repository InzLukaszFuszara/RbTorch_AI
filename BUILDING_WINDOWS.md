# Budowanie rbtorch_ai 2.10.2 na Windows x64

Natywną konfigurację CPU sprawdza [CI](.github/workflows/ci.yml): Ruby 3.1, 3.2, 3.3, 3.4 i 4.0
na Windows Server 2022 oraz te same wersje z MSVC w Wine na Ubuntu 24.04. Minitest i scenariusze Cucumber
przechodzą na każdej z nich ([wyniki](https://github.com/InzLukaszFuszara/RbTorch_AI/actions/runs/51097053991)), z pominięciem testów Numo i Polars. CUDA nie była sprawdzana.
Alternatywną instalację w WSL opisano niżej.

## Natywna instalacja w PowerShell 7

| Składnik | Wariant |
|---|---|
| System | Windows x64, w CI Windows Server 2022 |
| Ruby | CRuby 3.1–4.0, x64-mswin64_140 (domyślnie 3.4.11) |
| Kompilator | Visual Studio 2022, MSVC v143 x64, C++20 (/std:c++20), /MD, NMAKE lub jom, Windows SDK |
| LibTorch | 2.15.0 CPU Windows x64 z koła torch w PyPI (katalog torch: include, lib z .lib i DLL, share) |

Zainstaluj narzędzia Visual Studio 2022 z pakietem **Desktop development with C++**,
Git i PowerShell 7. RubyInstaller z MinGW używa innego ABI C++.
Kompilacja natywna obsługuje CPU. Flagi cuda, xpu i python pozostają dostępne na Linuksie.

W katalogu źródłowym z plikiem rbtorch_ai.gemspec uruchom PowerShell 7.
Jeśli nie masz źródeł, pobierz je poleceniami

```powershell
git clone https://github.com/InzLukaszFuszara/RbTorch_AI.git
Set-Location RbTorch_AI
git switch main
```

Włącz środowisko x64. Skrypt zależności pobierze Ruby i koło torch z PyPI do **nowego**
katalogu i sprawdzi SHA-256 przed rozpakowaniem. Adres i SHA-256 koła dla nowej wersji
wypisuje `python3 -B tools/libtorch_fetch.py WERSJA --windows`. Zachowaj katalog po instalacji.

```powershell
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
& "$vs\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
$sdk = Join-Path $HOME 'rbtorch-sdk'
.\tools\windows_dependencies.ps1 -Destination $sdk
Get-Command cl,nmake,ruby,gem
ruby -v
gem build rbtorch_ai.gemspec
gem install --local --no-document .\rbtorch_ai-2.10.2.gem
```

Inną wersję Ruby wybiera parametr `-RubyVersion`, np. `-RubyVersion 4.0.10`. NMAKE kompiluje pliki
po kolei. Szybciej buduje [jom](https://wiki.qt.io/Jom) na wszystkich rdzeniach. Po rozpakowaniu jom do katalogu z PATH
ustaw przed `gem install`:

```powershell
$env:MAKE = 'jom'
$env:_CL_ = '/Z7'   # równoległe procesy cl nie mogą pisać do jednego pliku PDB
```

W kolejnych sesjach ustaw ścieżki do już rozpakowanych plików. Gem dodaje
katalog lib do PATH bieżącego procesu przed załadowaniem rozszerzenia.
Wskazuj tylko zaufany katalog z bibliotekami.

```powershell
$sdk = Join-Path $HOME 'rbtorch-sdk'
$env:Path = "$sdk\ruby-3.4.11-x64-mswin64_140\bin;$env:Path"
$env:LIBTORCH = Join-Path $sdk 'torch'
ruby -rrbtorch_ai -e 'puts RbTorchAI.ones([2, 3]).sum.item'
```

Oczekiwany wynik to 6.0. Pełne testy zainstalowanego gema uruchamia `ruby tools/run_tests.rb`
(wymaga gema minitest 5).

### Diagnostyka

- Przy błędzie ABI sprawdź `ruby -v` i `Get-Command ruby -All`. Wybierz x64-mswin64.
- Przy braku cl lub nmake ponownie włącz środowisko x64. Błąd C1083 może
  oznaczać, że LIBTORCH wskazuje katalog nadrzędny zamiast katalogu z include i lib.
- Przy LNK1104 lub LNK2019 sprawdź obecność torch.lib, torch_cpu.lib i c10.lib
  w lib oraz zgodność wersji, architektury i konfiguracji Release.
- Przy błędzie ładowania 126 sprawdź zależności przez `dumpbin /DEPENDENTS`
  dla native.so i torch_cpu.dll oraz instalację Microsoft Visual C++ Redistributable x64.
  Błąd 193 zwykle oznacza niezgodną architekturę. Sprawdź też inne kopie DLL w PATH.
- Szczegóły kompilacji zapisuje RubyGems w gem_make.out w katalogu wskazanym po błędzie.

## Alternatywa w WSL 2

W tym wariancie Ruby, LibTorch i aplikacja działają w Ubuntu.

## 1. Zainstaluj WSL 2

Na Windows 11 lub aktualnym Windows 10 z obsługą WSL 2 otwórz PowerShell
jako administrator. Jeśli masz już Ubuntu 24.04 na WSL 2, przejdź do kroku 2.

```powershell
wsl --install -d Ubuntu-24.04
```

Jeśli system tego wymaga, uruchom komputer ponownie. Przy pierwszym uruchomieniu
Ubuntu utwórz konto linuksowe. W PowerShell sprawdź wersję dystrybucji.

```powershell
wsl --list --verbose
```

W kolumnie `VERSION` przy Ubuntu powinna widnieć wartość `2`. Jeśli widnieje `1`,
wykonaj `wsl --set-version Ubuntu-24.04 2`. W razie problemów sprawdź
[instrukcję Microsoft](https://learn.microsoft.com/pl-pl/windows/wsl/install).

## 2. Zainstaluj narzędzia i pobierz źródła w Ubuntu

Uruchom Ubuntu z menu Start albo przez `wsl -d Ubuntu-24.04` w PowerShell.
**Od tego miejsca do końca kroku 5 używaj terminala Bash w Ubuntu.**
Polecenie `cd ~` przenosi projekt na linuksowy system plików.

```bash
cd ~
sudo apt update
sudo apt install -y build-essential ruby-full ruby-dev python3-pip git curl unzip ca-certificates
uname -m
ruby -v
```

Sprawdź, czy architektura to `x86_64`, a wersja MRI Ruby to co najmniej 3.1.
Pobierz źródła z gałęzi main. Jeśli masz już źródła 2.10.2 w Ubuntu, przejdź tylko do ich katalogu.

```bash
git clone https://github.com/InzLukaszFuszara/RbTorch_AI.git
cd RbTorch_AI
git switch main
```

## 3. Zainstaluj LibTorch

Dla WSL użyj **linuksowej** wersji LibTorch 2.15.0 CPU z nagłówkami
[PyTorch C++ API](https://docs.pytorch.org/cppdocs/) i bibliotekami współdzielonymi.
W katalogu z `rbtorch_ai.gemspec` złóż ją skryptem opisanym w [BUILDING_LINUX.md](BUILDING_LINUX.md#3-zainstaluj-libtorch), krok 3:

```bash
python3 -B tools/libtorch_fetch.py 2.15.0 "$HOME/.local/opt/libtorch"
export LIBTORCH="$HOME/.local/opt/libtorch/libtorch-2.15.0-cpu"
ls "$LIBTORCH/include/ATen/ATen.h" "$LIBTORCH/lib/"{libtorch,libtorch_cpu,libc10}.so
```

Oczekuj czterech plików. Zachowaj katalog LibTorch po instalacji i ustawiaj `LIBTORCH`
w każdej nowej sesji przed budową.

## 4. Zbuduj i zainstaluj gem

W tym samym katalogu utwórz paczkę i zainstaluj ją na swoim koncie w Ubuntu. Ostatnia komenda kompiluje C++.
Przy pamięci mniejszej niż 8 GB zmień `-j4` na `-j1`.

```bash
export MAKEFLAGS="-j4"
gem build rbtorch_ai.gemspec
gem install --local --user-install --no-document rbtorch_ai-2.10.2.gem
```

## 5. Sprawdź działanie

```bash
ruby -e 'gem "rbtorch_ai", "= 2.10.2"; require "rbtorch_ai"; puts RbTorchAI.ones([2, 3]).sum.item'
```

Oczekiwany wynik to `6.0`. Jeśli Ruby nie znajduje gema, sprawdź `which ruby gem`
w Ubuntu. Obie ścieżki powinny wskazywać na narzędzia linuksowe.
Dalszą diagnostykę opisuje [instrukcja dla Linuksa](BUILDING_LINUX.md#rozwiązywanie-problemów).
