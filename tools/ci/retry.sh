#!/usr/bin/env bash
# Przerywa i ponawia krok, który zawiesił się na sieci lub w Wine: trzy próby po podanej liczbie sekund.
#   tools/ci/retry.sh 180 curl -fsSLO https://...
# Polecenia administratora: sudo tools/ci/retry.sh ..., bo zwykły użytkownik nie może ich przerwać.
limit=$1
shift
for _ in 1 2 3; do
  echo "[$(date +%T)] $*" >&2
  if timeout -k 10 "$limit" "$@"; then exit; fi
done
exit 1
