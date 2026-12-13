# Audyt przed wydaniem 1.0

Punktem odniesienia jest [LibTorch 2.8.0](https://github.com/pytorch/pytorch/tree/v2.8.0/torch/csrc/api/include/torch).
Inwentarz dotyczy Linux x86_64, CPU, C++17 i ABI C++11. Lista z indeksu Sphinx
`main` jest pomocnicza, ponieważ zawiera również deklaracje z nowszych wersji.

## Jak czytać dane

- [Inwentarz Clang AST](libtorch-2.8.0-cpu.tsv) zawiera nazwę kwalifikowaną,
  typ funkcji, nagłówek względem katalogu include, wiersz i kandydatów Ruby.
  Wiersze można filtrować po pliku, zakresie nazw lub przeciążeniu.
- [Tabela nowych powiązań](bindings.tsv) łączy nazwy PyTorch z klasami,
  modułami i metodami Ruby dodanymi do audytu. Kropka oznacza wywołanie na
  klasie lub module, a znak `#` na instancji.
- Kolumna `ruby_candidates` łączy wystąpienia nazwy C++ w ROADMAP i tabeli
  powiązań, z uwzględnieniem dziedziczenia TensorBase. Znak `-` oznacza brak
  automatycznego dopasowania. Pasująca nazwa wymaga jeszcze weryfikacji
  parametrów, wyników, mutacji, wyjątków, domyślnych wartości i urządzeń.

Parser analizuje nagłówki wejściowe w `tools/audit_api.py` i ich zależności.
Obejmuje funkcje, metody, konstruktory, destruktory, operatory konwersji
i szablony w przestrzeniach at, torch, c10. Pomija treść funkcji, prywatne
i chronione deklaracje, usunięte metody oraz wybrane przestrzenie i nagłówki
implementacyjne. Wśród wyników nadal są elementy wewnętrzne, powtarzające
się deklaracje i szablony bez ustalonej listy konkretyzacji. Niektóre metody
odziedziczone wymagają ręcznego przypisania. Brak nagłówków opcjonalnych
w jednostce translacji może pomijać publiczne API. Dlatego liczba wierszy
nie jest mianownikiem pokrycia.

## Odtworzenie audytu

Do pracy nad audytem potrzebne są Python, biblioteka libclang, odpowiadające
jej nagłówki zasobów Clang oraz moduł clang. Gem w konfiguracji domyślnej
działa bez Pythona. Przykład dla libclang 19.1.7 na Debianie

```bash
export LIBTORCH=/opt/libtorch
export LIBCLANG=/usr/lib/llvm-19/lib/libclang-19.so.1
export CLANG_RESOURCE_DIR=/usr/lib/llvm-19/lib/clang/19
python3 -m pip install clang==19.1.7
python3 tools/audit_api.py > inventory.tmp && mv inventory.tmp audit/libtorch-2.8.0-cpu.tsv
python3 tools/frontend.py
```

Dodatkowe nagłówki podaj w zmiennej AUDIT_HEADERS rozdzielone spacjami.
Argumenty narzędzia po nazwie skryptu trafiają do Clang, np. `-I` lub `-D`.
Wyniki innej konfiguracji zapisuj osobno. Generator przerywa analizę po
błędzie Clang lub dla innej wersji LibTorch.

## Porównania z C++

Dla nowych wariantów fft i special narzędzie generuje wywołania funkcji C++,
kompiluje niezależny program i zapisuje wyniki przez torch::save. Test Ruby
porównuje kształt, typ, wartości i tożsamość bufora wyjściowego. Identyfikator
przypadku zawiera nazwę i wiersz w nagłówku. Jeden zestaw danych na przeciążenie
nie dowodzi poprawności na wszystkich urządzeniach i dla wszystkich typów.

Przy dodawaniu nowych przypadków wygeneruj wzorce w osobnym katalogu.
Zgodnie z KNOWLEDGE.md wybierz wyłącznie nowe testy i uruchom je raz.

```bash
export RBTORCH_REFERENCE="$(mktemp -d)"
python3 -B tools/frontend_reference.py "$RBTORCH_REFERENCE"
# Przykład selekcji, gdy dodano nowe przeciążenie
ruby test/frontend_parity_test.rb --name test_fft_fft_line_18
```

## Warunki zamknięcia

1. Zweryfikować granicę publicznego API oraz rozstrzygnąć deklaracje bez
   dopasowania, duplikaty i specjalizacje szablonów.
2. Uzgodnić oddzielne inwentarze CPU, CUDA, XPU i integracji z CPythonem.
3. Dla każdej publicznej sygnatury powiązać wariant Ruby i wynik porównania
   z tym samym wydaniem LibTorch. Uwzględnić znane ograniczenia z README
   dotyczące modułów, danych, Stable i urządzeń.
4. Potwierdzić kompletność na sprzęcie docelowym. Do tego czasu wydanie
   pozostaje wstępne.
