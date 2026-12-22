#!/usr/bin/env bash
# TYMCZASOWE: szuka zawieszeń programów w Wine.
cd "$(mktemp -d)"
cat > p.rb <<'R'
require 'rbtorch_ai'
x = RbTorchAI.tensor([1.5, 2.0, 3.0])
puts x.sum.item
R
export OMP_NUM_THREADS=1
one() {
  local s=$SECONDS
  setsid ruby p.rb > "out$1" 2>&1 & local pid=$!
  for i in $(seq 60); do sleep 0.5; kill -0 $pid 2>/dev/null || break; done
  if kill -0 $pid 2>/dev/null; then
    echo "HANG $1 output: $(cat "out$1")"
    ps -eLo pid,ppid,tid,stat,wchan:30,etimes,comm | grep -i "ruby\|wine\|services\|explorer\|plugplay\|svchost\|rpcss"
    timeout 20 winedbg --command "info proc" 2>&1 | tail -20
    for w in $(timeout 20 winedbg --command "info proc" 2>/dev/null | awk '/ruby.exe/{print $1}'); do timeout 30 winedbg --command "attach 0x$w
bt all
detach" 2>&1 | head -150; done
    kill -9 -- -$pid
  else wait $pid; echo "$? $((SECONDS-s))"; fi
}
server=$(ls /usr/lib/wine/wineserver* | head -1)
echo "== od zera"
for r in $(seq 25); do "$server" -k; "$server" -w; for k in 1 2 3 4; do one $k & done; wait; done > new.txt; grep -c "^0 " new.txt; grep -v "^0 " new.txt | head -400
echo "== stały serwer"
"$server" -p
for r in $(seq 60); do for k in 1 2 3 4; do one $k & done; wait; done > all.txt; grep -c "^0 " all.txt; grep -v "^0 " all.txt | head -400
