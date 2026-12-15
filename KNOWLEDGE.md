# Zasady RbTorch_AI

* Odwzorowuj wyłącznie publiczne [PyTorch C++ API](https://docs.pytorch.org/cppdocs/). Obliczenia wykonuje LibTorch. Zachowuj typy, domyślne argumenty, efekty uboczne i współdzielenie pamięci. Dokumentuj ograniczenia.
* Stosuj Ruby snake_case dla metod i CamelCase dla klas. Jedna metoda może obsługiwać kilka przeciążeń. Sprawdzaj kolizje z Ruby i rejestruj każdą sygnaturę osobno przy ocenie pokrycia.
* Każda zmiana API wymaga aktualizacji ROADMAP.md, RDoc i testów Minitest. Porównuj z LibTorch na tych samych danych. Testuj kształt, typ, wartości, błędy i przypadki brzegowe. Dla sprzętu wymagaj testów na właściwym urządzeniu.
* Uruchamiaj tylko testy nowego kodu, każdy jeden raz. Nie powtarzaj automatycznie tych samych testów, także po instalacji gema.
* Nie uruchamiaj automatycznie CI GitHub Actions. Zachowuj tylko workflow_dispatch i uruchamiaj procesy wyłącznie na wyraźne polecenie użytkownika. Przy wysyłaniu zmian używaj [skip ci].
* Aktualizuj KNOWLEDGE.md przy zmianach zasad i sposobu pracy. W 0.6 definicje warstw w tools/generate_modules.rb generują layers.inc oraz RDoc w layers.rb.
* Utrzymuj małe metody i czytelne nazwy. Uruchom polecenia z README, sprawdź RuboCop, budowę i instalację gema. Uzasadniaj wyjątki od reguł lokalnie.
* Używaj TypedData dla obiektów natywnych. Nie przepuszczaj wyjątków C++ przez ABI Ruby. Nie wywołuj rb_raise z aktywnymi obiektami wymagającymi destrukcji.
* Przed zmianą LibTorch porównaj nagłówki i indeks dokumentacji, zweryfikuj ABI. Do repozytorium trafiają źródła, bez binariów i lokalnych ścieżek.
* Oszczędzaj tokeny. Generuj duże zestawienia lokalnie, czytaj różnice i raportuj zwięźle wyniki oraz braki.
* Od 0.7 rozróżniaj w raportach nazwy metod, przeciążenia, adaptery Ruby i testy zachowania. Nie uznawaj samej dostępności nazw za pełną zgodność.
* Obliczenia optymalizatorów, harmonogramy, samplery, MNIST i Normalize są w training.cpp. Bloki danych wykonuj w wątkach Ruby. Kończ odczyt przez join także przy przerwaniu iteracji.
* Od 0.8 porównuj statyczność metod i dostępność sygnatur z nagłówkami przypiętego LibTorch. Oddzielaj testy CPU od kompilacji i testów CUDA oraz XPU. Brak obsługi zgłaszaj jawnie.
* Wczytuj tylko zaufane archiwa. Nie zapisuj surowych uchwytów urządzeń jako trwałych identyfikatorów. W testach używaj plików tymczasowych albo binarnego StringIO.
* Od 0.9 sprawdzaj, które metody Stable korzystają z nagłówków torch::stable, a które z ATen i c10. Nie deklaruj stabilności binarnej całego gema bez jej potwierdzenia.
* Do testów rejestracji używaj odrębnych przestrzeni nazw i zwalniaj Library w ensure. Rejestracja specjalizacji torch::class_ trwa do końca procesu. Testy CPython uruchamiaj osobno, wyłącznie w wariancie --enable-python z jednym zgodnym pakietem torch.
* Referencją audytu 1.0 jest LibTorch 2.8.0. Przechowuj inwentarze Clang AST osobno dla konfiguracji. Dopasowanie nazwy, liczba asercji i procent RDoc nie są wynikiem pokrycia sygnatur.
* Przy dodawaniu metod do Fft i Special aktualizuj audit/bindings.tsv i generuj kod przez tools/frontend.py. Porównuj nowe przypadki z niezależnym programem C++ według audit/README.md.
* Od pre.2 weryfikuj przeciążenia ATen przez nazwę operatora, identyfikator schematu i wywołanie C++ o typie z AST. Generatory tabel i wzorców opisuje audit/README.md.
* Buduj CUDA i XPU osobno. Po załadowaniu właściwego wariantu uruchom tools/device_probe.rb raz dla danego backendu. Po wykryciu braku urządzenia zakończ jego testy. Błąd kompilacji, linkowania lub ładowania biblioteki nie jest wynikiem wykrywania sprzętu.
* LibTorch 2.8.0+cu126 eksportuje getCurrentCUDASolverDnHandle z libtorch_cuda_linalg.so. Przy zmianie wersji sprawdzaj zależności rozszerzenia przed wykrywaniem urządzeń.
* Od pre.3 sprawdzaj pozycję odbiorcy metod Tensor w tabeli tensor_overloads.tsv. Dla operatorów zachowuj semantykę Ruby dla == i !=, porównania elementowe mapuj na eq i ne. W testach widoków odróżniaj is_same od is_alias_of.
* Od pre.4 rozróżniaj torch::load i torch::jit::load. Do testów TorchScript twórz lokalne modele w tools/inputs_reference.cpp. Nie wczytuj nieznanych archiwów. Sprawdzaj typy argumentów forward według schematu modelu i dokumentuj obsługiwane typy IValue.
* Dla operatorów ze skalarem po lewej używaj at::operator z ATen/TensorOperators.h. Nie zamieniaj kolejności argumentów w odejmowaniu, dzieleniu i obliczaniu reszty.
* Od 1.1 buduj natywny wariant Windows CPU przez MSVC x64, NMAKE i CRuby mswin64 z bibliotekami importowymi LibTorch Release. Nie mieszaj go z RubyInstaller MinGW. Utrzymuj sumy SHA-256 i wersje w tools/windows_dependencies.ps1 oraz BUILDING_WINDOWS.md.
* Odróżniaj test konfiguracji od kompilacji na Windows. Odbiór wymaga sprawdzenia zainstalowanego rozszerzenia poza drzewem źródeł na Windows x64. Dla tej samej wersji kodu nie powtarzaj automatycznie testów.
* Od 1.2 porównuj zmiany z audit/scope.tsv według identyfikatora, typu i profilu. Zachowuj specjalizacje oraz źródło wyłączenia. Aktualizuj podsumowanie i różnice Sphinx zgodnie z audit/README.md. Nie utożsamiaj kandydata Ruby ani nazwy symbolu z potwierdzeniem zgodności.
* Dla zmian inwentarza uruchamiaj tylko nowe przypadki. Przy samej zmianie wersji paczki sprawdzaj instalację i ładowanie poza drzewem źródeł. Skan nagłówków CUDA i XPU nie wymaga ponawiania testów sprzętu.
* Od 1.3 aktualizuj audit/c10-1.3.tsv i RDoc razem z bindingami c10. Odróżniaj typy konkretne od węzłów SymNode. Dla IValue waliduj typ przed odczytem i ograniczaj głębokość konwersji. Zachowuj uchwyty tensorów i pamięci, testuj ich czas życia po GC.
* Rozróżniaj brak opcji od false. Rozwijaj TensorOptions tylko w obsługiwanych fabrykach. Na Windows uruchamiaj test nowego zakresu poza katalogiem źródeł.
* Po zmianach c10 uruchamiaj generator tools/c10_coverage.py. Dopasowanie nazwy nie dowodzi zgodności przeciążenia. Nowe nagłówki zapisuj osobno od zamrożonej podstawy 1.2.
* Przed pobraniem węzła SymInt lub SymBool sprawdź is_heap_allocated. Przenoś własność przez c10::SymNode. Nie wymuszaj liczby całkowitej dla wymiaru nieregularnego. Zachowuj nil i false jako osobne wyniki.
* Do list Tensor?[] stosuj c10::getTypePtr<std::optional<at::Tensor>>() jak w IValue::isOptionalTensorList(). Dla skalarów o ograniczonej precyzji konwertuj wartość przez odpowiedni typ LibTorch przed zwróceniem Ruby Float lub Complex.
* Dla wolnych operatorów c10 dopasowuj identyfikator z Clang oraz typy obu operandów. Kolejność zachowuj przez protokół Ruby coerce. Przy zmianach generatorów zachowaj istniejące wyniki i wykonuj wyłącznie nowe przypadki.
* Klasy w numbers.rb i value_types.rb opisują natywne metody w RDoc. Regeneruj je zgodnie z audit/README.md. Nie utożsamiaj liczby nazw z liczbą przeciążeń.
* Dla List i Dict rozróżniaj kopię uchwytu i copy. Przed mutacją odrzucaj cykle referencji. Nie trzymaj iteratorów C++ po zmianie rozmiaru słownika.
* Odwołania do TensorImpl przechowuj przez getIntrusivePtr. Nie zwracaj wskaźników po zwolnieniu właściciela. Odróżniaj klucze urządzenia i funkcjonalności w DispatchKeySet.
* Używaj wartości TypeKind zamiast referencji do statycznych pól Kind. Nie wszystkie pola Kind są eksportowane przez biblioteki LibTorch.
* Dla operacji symbolicznych i własności pamięci generuj RDoc i audit/lifetime.tsv przez python3 -B tools/c10_lifetime.py, następnie python3 tools/c10_coverage.py. Dopasowanie sygnatury oznacza kandydata. Sprawdzaj oddzielnie opcjonalne argumenty i implementacje węzłów.
* Przy oczekiwaniu na Future pozwól na pracę producenta w innym wątku Ruby. Słaby uchwyt Storage może wygasnąć. Wynik lock sprawdzaj przed użyciem.
* Dla konstruktorów przypisuj identyfikatory konkretnych przeciążeń w audit/constructors.tsv po sprawdzeniu istniejących tabel. Nie przypisuj interfejsowi Ruby wszystkich wariantów wskaźnikowych.
* Rejestruj metody schematów grupami w registry.cpp. Po zmianach uruchom generatory tools/c10_registry.py i tools/c10_tuple.py dla odpowiednich tabel, następnie tools/c10_coverage.py. Weryfikuj zachowanie oddzielnie od mapowań.
* OperatorHandle przechowuje nazwę i przeciążenie. Ponawiaj wyszukanie przed użyciem, bo wyrejestrowanie operatora unieważnia uchwyt C++. Zwracaj kopie deskryptorów i argumentów.
* Kontroluj granice przed zamianą pozycji Ruby na iterator. Sprawdzaj cykle także przez ukończone Future. Dla kolekcji z jawnym typem nie wstawiaj None jako wypełnienia, jeśli typ go nie akceptuje.
* Rozróżniaj candidate (metoda istnieje), proposed (projekt nazwy dla przeciążenia) i unmapped (brak nazwy). Nigdy nie sumuj proposed i candidate jako pokrycia. Porównuj z ID sprzed zmiany i zachowuj pełny typ C++.
* tools/c10_matches.py buduje audit/c10-matches.tsv i RDoc utilities.rb. Po zmianie odtwórz rejestr przez tools/c10_coverage.py. W kolejnych partiach zachowaj poprzednie ID i sprawdź różnice w statusach.
* W StringView używaj pozycji bajtowych, w SmallVector indeksów. Dokumentuj specjalizacje szablonów i kopiowanie buforów. Nie utrzymuj wskaźników do danych Ruby po powrocie z funkcji natywnej.
* Drugi zestaw sygnatur generuj przez python3 -B tools/c10_more.py, następnie python3 -B tools/c10_coverage.py. Zachowuj ID z audit/c10-more.tsv i rozłączność z audit/c10-matches.tsv. Metody natywne i adaptery licz według sygnatur, oddzielnie od propozycji.
* Przy dodawaniu wolnych funkcji c10 sprawdź eksport symboli w bibliotece docelowej. Sama deklaracja w nagłówku nie gwarantuje załadowania rozszerzenia.
* Zakresy AutoGradMode i StreamGuard ograniczaj do bloku. Sprawdzaj odtworzenie stanu przy wyjątku. Wzorzec FUNCTIONS_REFERENCE przygotuj przed jedynym przebiegiem nowych testów.
* Ostatnie 368 ID z inwentarza c10 odtwarzaj przez tools/c10_remaining.py po tools/c10_more.py, przed tools/c10_coverage.py. Weryfikuj rozłączność i zachowuj status proposed, dopóki brak implementacji. Komplet nazw nie oznacza zgodności przeciążeń.
* Destruktor strażnika odwzorowuj przez zakończenie bloku lub close wewnątrz zakresu. Nie zwalniaj pożyczonych wskaźników. Dla statystyk alokatora kontroluj zakres sum przed zmianą stanu.
* Dla funkcji arytmetycznych zwracających flagę i zapisujących wynik przez wskaźnik używaj pary [flaga, wynik]. Przygotuj ACCOUNTING_REFERENCE z tools/accounting_reference.cpp przed jednorazowym testem nowego kodu.
* Dla 500 wdrożeń z audit/c10-implemented.tsv zachowuj ID, typ, implementację i ograniczenia. Po zmianie generatorów źródłowych uruchom python3 -B tools/c10_implemented.py i python3 -B tools/c10_coverage.py. W audit/c10-1.3.tsv nie przenoś dopasowania konkretnego ID na wszystkie przeciążenia tej samej funkcji.
* Dla uchwytów intrusive_ptr przekazuj token zarządzany przez gem. Po przeniesieniu sprawdzaj pusty uchwyt, a przed dereferencją słabego uchwytu pobierz silną referencję. Nie przyjmuj dowolnych adresów pamięci.
* W LibTorch 2.8 ClassType::addOrCheckAttribute wywołuje is_parameter dla istniejącego pola. Wymaga to typu modułu także przy zwykłym atrybucie. Sprawdzaj warunek przed wejściem do LibTorch.
* Wyniki numeryczne IMPLEMENTED_REFERENCE przygotuj przed testem konwersji. Dla natywnych strażników diagnostycznych używaj tylko rodzajów test_info i test_info_2. Przywracaj wcześniejszy stan w ensure.
* W 1.3 utrzymuj cztery rozłączne partie liczące 500, 500, 394 i 37 ID w audit/c10-implemented.tsv, audit/c10-implemented-2.tsv, audit/c10-implemented-3.tsv i audit/c10-implemented-4.tsv. Rejestruj ograniczenia specjalizacji i aktualizuj sumy w ROADMAP.md oraz audit/README.md. Widoczność metody i zgodność zachowania to osobne kontrole.
* Dla DataPtr rozróżniaj własność, widok i przeniesienie. Przy kopiowaniu sprawdzaj obie pojemności i urządzenie. Nie przyjmuj dowolnych adresów ani funkcji zwalniających z Ruby. Zmiany kształtu sprawdzaj względem rozmiaru pamięci z uwzględnieniem offsetu i kroków.
* Operatory odnajduj ponownie według nazwy. Sprawdzaj stos IValue względem schematu przed wywołaniem. Dla specjalizacji szablonów sprawdzaj dostępność symboli po linkowaniu, również gdy deklaracja w nagłówku jest publiczna.
* W audit/c10-open.tsv utrzymuj dokładnie ID ze statusem proposed. Po zmianie wpisów uaktualnij liczniki manifestów. Sama obecność metody nie potwierdza pełnej semantyki przeciążenia.
* Dla --enable-python weryfikuj własność referencji i interpreter. Nie wystawiaj fikcyjnej klasy PyObjectHolder w profilu CPU. Wywołania zwrotne Ruby dla Future, ostrzeżeń i logowania ograniczaj do jawnych wywołań z Ruby pod GVL.
* Zdarzenia rejestru kopiuj w C++ pod mutexem. Wywołuj bloki Ruby podczas poll po opuszczeniu sekcji krytycznej. Zamknięcie uchwytu Dispatcher nie może niszczyć globalnego singletonu.
* Testy LogMessageFatal i globalnych ustawień uruchamiaj w osobnych procesach. Wyłącz zrzuty pamięci dla testu fatalnego. Nie powtarzaj wykonanych testów przy pakowaniu.
* Rozróżniaj pokrycie nazw, dostępność w danym profilu oraz zgodność zachowania. Dla c10::Scalar zachowuj uint64 bez konwersji przez podpisany ładunek IValue.
* Pliki repozytorium w testach i generatorach czytaj z jawnym encoding: 'UTF-8'. Nie zakładaj locale UTF-8. Nowe metody Tensor rejestruj w ROADMAP.md lub audit/*.tsv.
* Od 1.4 generuj wiązania ATen ze schematem przez python3 -B tools/aten_ops.py, następnie python3 -B tools/aten_coverage.py. Zachowuj ID i pełny typ w audit/aten-implemented*.tsv. Szablony at::symint mapuj na RbTorchAI::Symint. Porównania z C++ wykonuj w procesach potomnych, bo część danych kończy proces LibTorch.
* Funkcje meta jąder strukturalnych generuj przez python3 -B tools/aten_meta.py. Porównuj je z bezpośrednim wywołaniem meta w C++, a nie z pełnym operatorem, bo jądro sprawdza dodatkowo typy i może zmienić rozmiar wyjścia.
* Deklaracje bez schematu z prostymi typami generuj przez python3 -B tools/aten_simple.py. Rejestracja zgłasza błąd przy kolizji z publiczną metodą Ruby. Funkcję at:: o innej semantyce niż torch:: o tej samej nazwie umieszczaj w RbTorchAI::ATen.
* Po dodaniu deklaracji ATen sprawdzaj nm -D --undefined-only native.so. Funkcje bez eksportu odtwarzaj w simple.cpp według źródeł przypiętej wersji. Konstruktory obiektów ATen przechowują argumenty, bo C++ może trzymać do nich wskaźniki.
* Ręczne wiązania ATen bez generatora trzymaj w ext/rbtorch_ai/rest.hpp i przypisuj w tools/aten_rest.py. Funkcje wywoływane przez LibTorch (RecordFunctionCallback, deleter, context) nie mogą używać API Ruby: zapisują dane do kolejki, którą opróżnia RbTorchAI.poll_callbacks. Po zmianie dispatch.hpp lub native.cpp przebuduj native.o (touch *.o ukrywa zmiany).
