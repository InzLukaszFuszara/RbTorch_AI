#!/usr/bin/env bash
# Measure an upgrade from the pinned LibTorch (LIBTORCH_VERSION) to NEW; see ROADMAP.md, 2.1.
#
#   tools/libtorch_upgrade.sh NEW [WORK]
#
# WORK (default ~/.cache/rbtorch-libtorch) keeps the wheels, the assembled LibTorch directories and
# the Clang scans, so a second run only redoes missing steps. Results go to audit/upgrade/OLD-NEW/.
# Environment: PYTHON (with the clang module), LIBCLANG, CLANG_RESOURCE_DIR as in audit/README.md;
# PROFILES (default "cpu runtime distributed python"); NATIVE=path/to/native.so built against OLD
# adds the list of its LibTorch symbols that NEW no longer exports. Nothing is compiled or tested.
set -euo pipefail
cd "$(dirname "$0")/.."
old=$(tr -d '[:space:]' < LIBTORCH_VERSION)
new=${1:?usage: tools/libtorch_upgrade.sh NEW [WORK]}
work=${2:-$HOME/.cache/rbtorch-libtorch}
python=${PYTHON:-python3}
out=audit/upgrade/$old-$new
mkdir -p "$work" "$out"

for version in "$old" "$new"; do
  "$python" -B tools/libtorch_fetch.py "$version" "$work" >/dev/null
  mkdir -p "$work/scan/$version"
  for profile in ${PROFILES:-cpu runtime distributed python}; do
    target=$work/scan/$version/$profile.tsv
    [ -s "$target" ] && continue
    root=$work/libtorch-$version-cpu
    [ "$profile" = python ] && root=$work/torch-$version/torch
    LIBTORCH_EXPECTED=$version LIBTORCH=$root "$python" -B tools/scan_profile.py "$profile" > "$target.tmp"
    mv "$target.tmp" "$target"
  done
done

"$python" -B tools/libtorch_diff.py declarations "$work/scan/$old" "$work/scan/$new" "$out"
"$python" -B tools/libtorch_diff.py operators "$work/libtorch-$old-cpu" "$work/libtorch-$new-cpu" "$out"
"$python" -B tools/libtorch_diff.py sources "$old" "$new" "$work/sources-$old-$new"
cp "$work/sources-$old-$new/sources.tsv" "$out/"
if [ -n "${NATIVE:-}" ]; then
  "$python" -B tools/libtorch_diff.py symbols "$NATIVE" "$work/torch-$new/torch" "$out"
fi
"$python" -B tools/libtorch_diff.py summary "$out"
echo "Upstream diffs of copied sources: $work/sources-$old-$new/sources/"
