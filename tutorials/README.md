# Tutoriale RbTorch_AI

35 tutoriali po polsku i po angielsku: 20 podstawowych, 10 średnio zaawansowanych i 5 eksperckich.
Otwórz w przeglądarce plik [docs/index.html](../docs/index.html). Serwer ani Node.js nie są do tego potrzebne.

35 tutorials in Polish and English: 20 basic, 10 intermediate and 5 expert ones.
Open [docs/index.html](../docs/index.html) in a browser. You need neither a server nor Node.js for that.

## Zmiana treści

Każdy tutorial to jeden plik `content/NN-nazwa.yml` z tekstem w obu językach, wspólnym kodem i jego wynikiem (`output`).
Strona (React i Bootstrap) jest w `src`. Potrzebujesz Node.js 22 lub nowszego i zainstalowanego gema.

```sh
npm ci
npm run dev                     # podgląd na żywo
npm run outputs                 # porównaj wyniki programów z polami output
npm run outputs -- --write 03   # zapisz wyniki tutorialu 03, potem przejrzyj je w git diff
npm run build                   # odtwórz docs/index.html; zapisz ten plik w repozytorium
```

Nie wypisuj w kodzie wartości zależnych od procesora, liczby wątków lub wersji Ruby: surowych liczb losowych,
nieokrągłych strat ani całych obiektów Hash. Zamiast nich wypisz wartość zaokrągloną albo wynik porównania.

## Testy

Scenariusze Gherkin w `features` otwierają docs/index.html w Chromium i robią to, co czytelnik: wybierają tutorial z listy,
klikają „Kopiuj”, dopisują kod do pliku, uruchamiają go po każdym kroku i porównują wynik ze stroną, a na końcu wykonują
rozwiązanie ćwiczenia. Każdy tutorial przechodzi w obu językach.

```sh
npx playwright install chromium # raz
npm run test:install            # instaluje gem według strony Instalacja w tutorials/.home, trwa kilka minut
npm test                        # buduje stronę i uruchamia pozostałe scenariusze
npm test -- --name 'Pierwszy tensor'
```

`npm test` używa gema z `tutorials/.home`, a gdy tego katalogu nie ma, gema zainstalowanego w systemie.
