# language: pl
Funkcja: Tutoriale eksperckie
  Czytelnik kopiuje kod ze strony, uruchamia go zainstalowanym gemem i dostaje te same wyniki.

  Szablon scenariusza: <tutorial>
    Zakładając że otwieram stronę z tutorialami po polsku
    Kiedy wybieram z listy tutorial "<tutorial>"
    I dopisuję kod każdego kroku do pliku i uruchamiam go, za każdym razem dostając wynik ze strony
    I dopisuję rozwiązanie ćwiczenia
    Wtedy program wypisuje na końcu "<wynik>"

    Przykłady:
      | tutorial                         | wynik                                     |
      | Własna funkcja różniczkowalna    | 0.1000 1.0000 [ CPUFloatType{2} ]         |
      | Własny operator w LibTorch       | -1.0000 0.5000 1.0000 [ CPUFloatType{3} ] |
      | TorchScript: model bez kodu Ruby | 2                                         |
      | Transformer od podstaw           | true false                                |
      | Optymalizacja drugiego rzędu     | 3 -2 [ CPUDoubleType{2} ]                 |
