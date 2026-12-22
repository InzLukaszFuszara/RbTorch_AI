#!/usr/bin/env bash
# Przygotowuje na Ubuntu 24.04 (GitHub Actions) Wine z MSVC, LibTorch dla Windows i Ruby x64-mswin64.
#   tools/ci/wine.sh ruby.tgz
# Kolejne kroki zadania dostają w PATH polecenie `ruby`, które uruchamia Ruby w Wine.
set -euo pipefail
ruby_archive=$(realpath "$1")
repository=$(realpath "$(dirname "$0")/../..")
msvc=$RUNNER_TEMP/msvc

sudo apt-get update -qq
sudo apt-get install -y -qq --no-install-recommends wine wine64 msitools ca-certificates

export WINEPREFIX=$RUNNER_TEMP/wine WINEDEBUG=-all
# Biblioteki C++ z katalogu Ruby zamiast niepełnych odpowiedników z Wine.
export WINEDLLOVERRIDES='mscoree,mshtml=;concrt140,msvcp140,msvcp140_1,msvcp140_2,msvcp140_atomic_wait,vcruntime140,vcruntime140_1=n,b'
# Wine 9 z Ubuntu kończy pracę błędem, gdy tego katalogu nie ma.
export XDG_RUNTIME_DIR=$RUNNER_TEMP/run
mkdir -p -m 700 "$XDG_RUNTIME_DIR"
wine wineboot --init

git init -q "$RUNNER_TEMP/msvc-wine"
cd "$RUNNER_TEMP/msvc-wine"
git fetch -q --depth 1 https://github.com/mstorsjo/msvc-wine 38ecd7f1e1d8a0d247e68e1c35499ae089b4fe02
git checkout -q FETCH_HEAD
# Uruchomienie oznacza zgodę na licencję Visual Studio Build Tools.
python3 vsdownload.py --accept-license --major 17 --architecture x64 --dest "$msvc" > "$RUNNER_TEMP/vsdownload.log"
./install.sh "$msvc"

mapfile -t wheel < <(python3 -B "$repository/tools/libtorch_fetch.py" "$(cat "$repository/LIBTORCH_VERSION")" --windows)
curl -fsSLo "$RUNNER_TEMP/torch.zip" "${wheel[0]}"
echo "${wheel[1]}  $RUNNER_TEMP/torch.zip" | sha256sum -c
drive=$WINEPREFIX/drive_c
unzip -q "$RUNNER_TEMP/torch.zip" 'torch/include/*' 'torch/lib/*' 'torch/share/*' -d "$drive"
tar -xzf "$ruby_archive" -C "$drive"
curl -fsSLo "$RUNNER_TEMP/jom.zip" https://download.qt.io/official_releases/jom/jom.zip
unzip -q "$RUNNER_TEMP/jom.zip" -d "$drive/jom"

mkdir "$RUNNER_TEMP/bin"
cat > "$RUNNER_TEMP/bin/ruby" <<'SCRIPT'
#!/bin/sh
exec wine 'C:\ruby\bin\ruby.exe' "$@"
SCRIPT
chmod +x "$RUNNER_TEMP/bin/ruby"
echo "$RUNNER_TEMP/bin" >> "$GITHUB_PATH"

overrides=$WINEDLLOVERRIDES
set +u
. "$msvc/bin/x64/msvcenv.sh"
{
  echo "WINEPREFIX=$WINEPREFIX"
  echo "WINEDEBUG=$WINEDEBUG"
  echo "WINEDLLOVERRIDES=$overrides"
  echo "XDG_RUNTIME_DIR=$XDG_RUNTIME_DIR"
  echo "WINEPATH=C:\\ruby\\bin;C:\\jom;$WINEPATH"
  echo "INCLUDE=$INCLUDE"
  echo "LIB=$LIB"
  echo 'LIBTORCH=C:\torch'
} >> "$GITHUB_ENV"
