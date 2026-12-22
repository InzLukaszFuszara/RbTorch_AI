#!/usr/bin/env bash
# Przygotowuje na Ubuntu 24.04 (GitHub Actions) Wine z MSVC, LibTorch dla Windows i Ruby x64-mswin64.
#   tools/ci/wine.sh 3.4.13
# Kolejne kroki zadania dostają w PATH polecenie `ruby`, które uruchamia Ruby w Wine.
set -euo pipefail
ruby=ruby-$1-x64-mswin64_140
repository=$(realpath "$(dirname "$0")/../..")
msvc=$RUNNER_TEMP/msvc

# Krok, który zawiesi się na sieci lub w Wine, jest przerywany i ponawiany.
retry() {
  local limit=$1 attempt
  shift
  for attempt in 1 2 3; do
    echo "[$(date +%T)] $*" >&2
    if timeout -k 10 "$limit" "$@"; then return; fi
  done
  return 1
}
apt=(retry 180 sudo apt-get -qq -o Acquire::Retries=5 -o Acquire::http::Timeout=20)
"${apt[@]}" update
"${apt[@]}" install -y --no-install-recommends wine wine64 msitools ca-certificates

export WINEPREFIX=$RUNNER_TEMP/wine WINEDEBUG=-all
# Biblioteki C++ dołączone do kompilatora zamiast niepełnych odpowiedników z Wine.
export WINEDLLOVERRIDES='mscoree,mshtml=;ucrtbase,concrt140,msvcp140,msvcp140_1,msvcp140_2,msvcp140_atomic_wait,vcruntime140,vcruntime140_1=n,b'
# Wine 9 z Ubuntu kończy pracę błędem, gdy tego katalogu nie ma.
export XDG_RUNTIME_DIR=$RUNNER_TEMP/run
mkdir -p -m 700 "$XDG_RUNTIME_DIR"
retry 120 wine wineboot --init

git init -q "$RUNNER_TEMP/msvc-wine"
cd "$RUNNER_TEMP/msvc-wine"
retry 60 git fetch -q --depth 1 https://github.com/mstorsjo/msvc-wine 38ecd7f1e1d8a0d247e68e1c35499ae089b4fe02
git checkout -q FETCH_HEAD
# Uruchomienie oznacza zgodę na licencję Visual Studio Build Tools.
retry 400 python3 vsdownload.py --accept-license --major 17 --architecture x64 --dest "$msvc" > "$RUNNER_TEMP/vsdownload.log"
retry 200 ./install.sh "$msvc"

mapfile -t wheel < <(python3 -B "$repository/tools/libtorch_fetch.py" "$(cat "$repository/LIBTORCH_VERSION")" --windows)
retry 180 curl -fsSLo "$RUNNER_TEMP/torch.zip" "${wheel[0]}"
echo "${wheel[1]}  $RUNNER_TEMP/torch.zip" | sha256sum -c
drive=$WINEPREFIX/drive_c
unzip -q "$RUNNER_TEMP/torch.zip" 'torch/include/*' 'torch/lib/*' 'torch/share/*' -d "$drive"
cd "$RUNNER_TEMP"
package=https://cache.ruby-lang.org/pub/ruby/binaries/mswin64/$ruby.zip
retry 180 curl -fsSLO "$package" -O "$package.sha256"
sha256sum -c "$ruby.zip.sha256"
unzip -q "$ruby.zip" -d "$drive"
mv "$drive/$ruby" "$drive/ruby"
# Ruby szuka tablicy plików w kodzie ucrtbase.dll Microsoftu, więc odpowiednik z Wine nie wystarcza.
find "$msvc" -ipath '*redist*ucrt*' -name 'ucrtbase.dll'
cp "$(find "$msvc" -ipath '*redist*ucrt*x64*' -name 'ucrtbase.dll' | sort | tail -1)" "$drive/ruby/bin/"
# Wine szuka ich najpierw obok ruby.exe; dalej znalazłby własne odpowiedniki w system32.
compiler=$(dirname "$(find "$msvc" -ipath '*hostx64/x64/*' -name 'vcruntime140.dll' | head -1)")
cp "$compiler"/{msvcp140,vcruntime140}*.dll "$drive/ruby/bin/"
retry 180 curl -fsSLo "$RUNNER_TEMP/jom.zip" https://download.qt.io/official_releases/jom/jom.zip
unzip -q "$RUNNER_TEMP/jom.zip" -d "$drive/jom"

mkdir "$RUNNER_TEMP/bin"
cat > "$RUNNER_TEMP/bin/ruby" <<'SCRIPT'
#!/bin/sh
exec wine 'C:\ruby\bin\ruby.exe' "$@"
SCRIPT
# Skryptów bez rozszerzenia z C:\ruby\bin Ruby w Wine nie otwiera, więc `gem` uruchamia bibliotekę.
cat > "$RUNNER_TEMP/bin/gem" <<'SCRIPT'
#!/bin/sh
exec ruby -e "require 'rubygems/gem_runner'; Gem::GemRunner.new.run(ARGV)" -- "$@"
SCRIPT
chmod +x "$RUNNER_TEMP/bin/ruby" "$RUNNER_TEMP/bin/gem"
echo "$RUNNER_TEMP/bin" >> "$GITHUB_PATH"

overrides=$WINEDLLOVERRIDES
set +u
. "$msvc/bin/x64/msvcenv.sh"
# msvcenv.sh pomija literę dysku, a gem kompiluje się na C:.
WINEPATH=$(sed -E 's/(^|;)\\/\1z:\\/g' <<< "$WINEPATH")
{
  echo "WINEPREFIX=$WINEPREFIX"
  echo "WINEDEBUG=$WINEDEBUG"
  echo "WINEDLLOVERRIDES=$overrides"
  echo "XDG_RUNTIME_DIR=$XDG_RUNTIME_DIR"
  echo "WINEPATH=C:\\ruby\\bin;C:\\jom;$WINEPATH"
  echo "INCLUDE=$INCLUDE"
  echo "LIB=$LIB"
  echo 'LIBTORCH=C:\torch'
  # Wine nie ma GetNumaNodeProcessorMaskEx, której OpenMP używa do przypisania wątków do rdzeni.
  echo 'KMP_AFFINITY=disabled'
} >> "$GITHUB_ENV"

# Usługi Wine dziedziczą wyjście programu, który je uruchomił, więc ten, kto czyta je do końca, czekałby
# na ich zamknięcie. Dlatego startują tutaj i działają do końca zadania.
server=/usr/lib/wine/wineserver
"$server" -k || true
"$server" -w
"$server" -p < /dev/null > /dev/null 2>&1
retry 120 wine wineboot < /dev/null > /dev/null 2>&1
