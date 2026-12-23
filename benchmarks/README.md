# Benchmarki

`run.rb` mierzy czas operacji gema, a `reference.cpp` te same operacje w czystym C++. Różnica to narzut wiązań Ruby.
Wynik to najkrótsza z 9 prób po co najmniej 50 ms, z jednym wątkiem LibTorch. Całość trwa około 30 sekund.

```bash
export LIBTORCH="$HOME/.local/opt/libtorch/libtorch-2.15.0-cpu"
ruby benchmarks/run.rb --json /tmp/przed.json      # zainstalowany gem
ruby benchmarks/run.rb --compare /tmp/przed.json   # po zmianie
ruby benchmarks/run.rb add linear                  # tylko pasujące nazwy

g++ -O2 -std=c++20 -isystem "$LIBTORCH/include" -isystem "$LIBTORCH/include/torch/csrc/api/include" \
  benchmarks/reference.cpp -o /tmp/reference -L"$LIBTORCH/lib" -Wl,-rpath,"$LIBTORCH/lib" -ltorch -ltorch_cpu -lc10
/tmp/reference > /tmp/cpp.json
ruby benchmarks/run.rb --compare /tmp/cpp.json
```

Rozszerzenie ze źródeł, bez instalacji gema: dodaj `-Ilib` i katalog z `rbtorch_ai/native.so`, np. `ruby -Ilib -I/tmp/build`.

- Porównuj wyniki z tej samej maszyny. Na współdzielonej maszynie różnice do 30% to szum: powtórz pomiar.
- Nowy przypadek dodaj w `cases.rb`, a jeśli ma odpowiednik w C++, pod tą samą nazwą w `reference.cpp`.
- Wyniki kolejnych wersji są w [ROADMAP.md](../ROADMAP.md#plan-wydajności-212215).
