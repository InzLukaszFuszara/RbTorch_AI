# language: pl
Funkcja: Tutoriale średnio zaawansowane
  Czytelnik kopiuje kod ze strony, uruchamia go zainstalowanym gemem i dostaje te same wyniki.

  Szablon scenariusza: <tutorial>
    Zakładając że otwieram stronę z tutorialami po polsku
    Kiedy wybieram z listy tutorial "<tutorial>"
    I dopisuję kod każdego kroku do pliku i uruchamiam go, za każdym razem dostając wynik ze strony
    I dopisuję rozwiązanie ćwiczenia
    Wtedy program wypisuje na końcu "<wynik>"

    Przykłady:
      | tutorial                           | wynik                                |
      | Własny zbiór danych i partie       | 2                                    |
      | Własny model w klasie Ruby         | linear.bias linear.weight scale true |
      | Sieć splotowa dla obrazów          | [100, 2]                             |
      | Przeuczenie i jak je ograniczyć    | true                                 |
      | Sterowanie współczynnikiem uczenia | [0.05, 0.05]                         |
      | Wznawianie uczenia                 | best 0.25                            |
      | Prognozowanie szeregu czasowego    | [30, 10, 16] [1, 30, 16]             |
      | Współpraca z Numo                  | :float64 2.0                         |
      | Od tabeli Polars do prognozy       | 5                                    |
      | Klasyfikacja tekstu                | true                                 |
