# Budowanie rbtorch_ai 1.0.0.pre.1 na Windows x64

**Do uruchomienia gema użyj WSL 2 z Ubuntu 24.04.** Ruby, LibTorch i aplikacja działają
wtedy wewnątrz Linuksa. Instalacja nie udostępnia rozszerzenia w RubyInstaller dla Windows.

Natywna kompilacja gema 1.0.0.pre.1 na Windows jest nieobsługiwana.
[extconf.rb](ext/rbtorch_ai/extconf.rb) używa flag GCC i linuksowego `rpath`.
Oficjalne biblioteki LibTorch dla Windows korzystają z ABI MSVC, a typowy RubyInstaller
z MinGW. Samo dodanie plików DLL do `PATH` nie zapewnia zgodności tych narzędzi.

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

## 2. Zainstaluj narzędzia i LibTorch wewnątrz Ubuntu

Uruchom Ubuntu z menu Start albo przez `wsl -d Ubuntu-24.04` w PowerShell.
**Od tego miejsca do końca kroku 4 używaj terminala Bash w Ubuntu.**
Polecenie `cd ~` przenosi projekt na linuksowy system plików.

```bash
cd ~
sudo apt update
sudo apt install -y build-essential ruby-full ruby-dev git curl unzip ca-certificates
uname -m
ruby -v
```

Sprawdź, czy architektura to `x86_64`, a wersja MRI Ruby to co najmniej 3.1.
Dla WSL pobierz **linuksową** wersję LibTorch 2.8.0 CPU z nagłówkami
[PyTorch C++ API](https://docs.pytorch.org/cppdocs/) i bibliotekami współdzielonymi.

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

Oczekuj czterech plików. Zachowaj katalog LibTorch po instalacji. W nowej sesji
przed budową ustaw `export LIBTORCH="$HOME/.local/opt/pytorch-2.8.0-cpu/libtorch"`.

## 3. Zbuduj i zainstaluj gem

Jeśli masz już źródła 1.0.0.pre.1 w Ubuntu, przejdź do katalogu z `rbtorch_ai.gemspec`.
W przeciwnym razie pobierz je z gałęzi zawierającej wersję 1.0.0.pre.1.

```bash
git clone https://github.com/InzLukaszFuszara/RbTorch_AI.git
cd RbTorch_AI
git fetch origin feature/1.0-audit
git switch --detach FETCH_HEAD
```

Utwórz paczkę i zainstaluj ją na swoim koncie w Ubuntu. Druga komenda kompiluje C++.

```bash
gem build rbtorch_ai.gemspec
gem install --local --user-install --no-document rbtorch_ai-1.0.0.pre.1.gem
```

## 4. Sprawdź działanie

```bash
ruby -e 'gem "rbtorch_ai", "= 1.0.0.pre.1"; require "rbtorch_ai"; puts RbTorchAI.ones([2, 3]).sum.item'
```

Oczekiwany wynik to `6.0`. Jeśli Ruby nie znajduje gema, sprawdź `which ruby gem`
w Ubuntu. Obie ścieżki powinny wskazywać na narzędzia linuksowe.
Dalszą diagnostykę opisuje [instrukcja dla Linuksa](BUILDING_LINUX.md#rozwiązywanie-problemów).

## Opcjonalnie — natywny LibTorch dla projektów C++ w Windows

Ten krok służy wyłącznie do pracy z C++ w MSVC poza WSL. Możesz go pominąć,
jeżeli korzystasz z gema. Zainstaluj Visual Studio 2022 z narzędziami C++ dla
aplikacji klasycznych, Windows SDK i CMake. W PowerShell pobierz pakiet
**Windows x64 Release CPU** i sprawdź jego zawartość.

```powershell
$root = Join-Path $HOME 'pytorch-2.8.0-cpu'
New-Item -ItemType Directory -Force -Path $root | Out-Null
$zip = Join-Path $root 'libtorch.zip'
$url = 'https://download.pytorch.org/libtorch/cpu/libtorch-win-shared-with-deps-2.8.0%2Bcpu.zip'
Invoke-WebRequest -Uri $url -OutFile $zip
Expand-Archive -Path $zip -DestinationPath $root
$env:LIBTORCH = Join-Path $root 'libtorch'
$env:Path = "$env:LIBTORCH\lib;$env:Path"
Get-Item "$env:LIBTORCH\include\ATen\ATen.h", "$env:LIBTORCH\lib\torch.dll", "$env:LIBTORCH\lib\torch.lib"
```

Zmienne obowiązują w bieżącym PowerShell. Dla projektu CMake z `find_package(Torch REQUIRED)`
ustaw `-DCMAKE_PREFIX_PATH="$env:LIBTORCH"` i buduj konfigurację Release x64.
Dla konfiguracji Debug potrzebny jest odpowiadający jej pakiet LibTorch.
