# language: pl
Funkcja: Tutoriale podstawowe
  Czytelnik kopiuje kod ze strony, uruchamia go zainstalowanym gemem i dostaje te same wyniki.

  Szablon scenariusza: <tutorial>
    Zakładając że otwieram stronę z tutorialami po polsku
    Kiedy wybieram z listy tutorial "<tutorial>"
    I dopisuję kod każdego kroku do pliku i uruchamiam go, za każdym razem dostając wynik ze strony
    I dopisuję rozwiązanie ćwiczenia
    Wtedy program wypisuje na końcu "<wynik>"

    Przykłady:
      | tutorial                          | wynik                                         |
      | Pierwszy tensor                   | :int64 10                                     |
      | Tworzenie tensorów                | 2 4 6 8 10 [ CPULongType{5} ]                 |
      | Typy danych                       | 3                                             |
      | Kształt tensora                   | [4, 6]                                        |
      | Wybieranie elementów              | 21 31 [ CPULongType{2} ]                      |
      | Działania i rozszerzanie wymiarów | 32 68 212 [ CPUFloatType{3} ]                 |
      | Sumy, średnie i maksima           | 2                                             |
      | Mnożenie macierzy                 | 1 0 [ CPULongType{2} ]                        |
      | Porównania i maski                | 28.0                                          |
      | Łączenie i dzielenie              | 0  1  2 3  4  5 [ CPULongType{2,3} ]          |
      | Widoki, kopie i zmiany w miejscu  | 1  0  1 1  0  1 1  0  1 [ CPUFloatType{3,3} ] |
      | Liczby losowe                     | true                                          |
      | Między tensorem a Ruby            | 5.1 x 3.5 4.9 x 3.0 6.2 x 2.9                 |
      | Pierwszy gradient                 | 14.0                                          |
      | Spadek gradientu krok po kroku    | -2.0                                          |
      | Regresja liniowa                  | true                                          |
      | Warstwy i sieć                    | 337                                           |
      | Funkcje straty                    | 2.303 2.303                                   |
      | Pierwszy klasyfikator             | true                                          |
      | Zapis i odczyt                    | true                                          |
