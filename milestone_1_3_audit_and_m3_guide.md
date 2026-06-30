# Audyt M1-M3 i przewodnik do Milestone 3

Źródło prawdy dla Milestone 3: aktualny `notebook_m3.py`.
Plik `notebook_m3.html` traktuję jako starszy eksport, więc nie oceniam go jako wersji do dalszej edycji.

Ten dokument ma dwa cele:

1. sprawdzić, czy notebooki spełniają wymagania milestone'ów 1-3,
2. wytłumaczyć `notebook_m3.py` tak, żeby dało się czytać notebook i równolegle rozumieć, co dzieje się w każdej sekcji.

W skrócie: implementacja jest logiczna i spójna. Najważniejszy wniosek M3 jest dobrze udokumentowany: model M2 ma dużo lepsze accuracy, ale w dużej mierze dlatego, że korzysta z metadanych sesji zbierania danych (`match_id`, `start_time`, `match_seq_num`, `patch`), a nie dlatego, że lepiej rozumie przebieg meczu.

---

## 1. Szybki werdykt

| Obszar | Status | Komentarz |
|---|---:|---|
| Milestone 1 | Spełniony | Jest wczytanie JSON, spłaszczenie, sensowne cechy, EDA, model, walidacja i submission. |
| Milestone 2 | Spełniony | Jest rozszerzony feature engineering, modele boostingowe, 5-fold CV, Optuna, analiza pochodzenia danych i submission. |
| Milestone 3 | Spełniony | Jest odtworzenie M1/M2, SHAP globalny i lokalny dla obu modeli, druga metoda XAI, porównanie M1 vs M2 i raport końcowy. |
| Kaggle M1/M2 | Nieweryfikowalne liczbowo | Format submission jest poprawny, ale bez realnych public/private scores nie da się potwierdzić punktów leaderboardowych. |
| Reprodukowalność | Dobra | `py_compile` i `marimo check` przechodzą bez błędów. Kluczowe liczby M3 zostały niezależnie przeliczone. |

Najważniejsze liczby sprawdzone niezależnie:

| Wynik | Wartość |
|---|---:|
| M1 5-fold CV | ok. `0.303 ± 0.011` |
| M2 5-fold CV | ok. `0.735 ± 0.017` |
| Top 3 SHAP M2 | `match_id`, `start_time`, `match_seq_num` |
| Udział metadanych w SHAP M2 | ok. `60%` |
| Tasowanie `time/id` w M2 | `0.715 -> 0.167` |
| Tasowanie całego gameplay w M2 | `0.715 -> 0.601` |

Interpretacja jednej linijki:

> M2 wygrywa accuracy, ale M1 daje sensowniejszą historię merytoryczną, bo podejmuje decyzje na podstawie statystyk gry, a M2 głównie rozpoznaje sesję pobrania rekordu.

---

## 2. Audyt Milestone 1

Pliki:

- wymagania: `proj_milestone_1.md`,
- implementacja: `notebook.py`.

### 2.1 Checklist wymagań

| Wymaganie M1 | Status | Gdzie / jak jest spełnione |
|---|---:|---|
| Wczytanie danych JSON | Spełnione | Notebook wczytuje `competition_train.json` i `competition_test.json`. |
| Spłaszczenie danych: jeden wiersz = jeden mecz | Spełnione | Funkcja `extract_features(match)` agreguje dane meczu i graczy do tabeli. |
| Ekstrakcja min. 7 cech | Spełnione | Jest 21 cech, m.in. `duration`, `total_kills`, `gold_per_min_mean`, `last_hits_per_min`, `bench_*`. |
| Uzasadnienie cech | Spełnione | Markdown opisuje intuicję: tempo farmy, benchmarki, czas meczu, różnice drużyn. |
| Eksploracja i wizualizacje | Spełnione | Są rozkłady cech per tier, korelacje i komentarze. |
| Model klasyfikacyjny | Spełnione | `LogisticRegression` w pipeline z imputacją i standaryzacją. |
| Walidacja | Spełnione | Holdout `train_test_split(..., stratify=y, random_state=42)`. |
| Predykcja test i submission | Spełnione | Tworzony jest `submission.csv` z kolumnami `id,tier`. |
| Kaggle score | Nieweryfikowalne | Bez wyniku z leaderboardu nie da się potwierdzić punktów za próg accuracy. |
| Czytelność i reprodukowalność | Spełnione | Notebook jest opisany i deterministyczny. |

### 2.2 Czy implementacja M1 jest poprawna?

Tak. M1 robi dokładnie to, czego wymaga pierwszy etap: zamienia zagnieżdżony JSON na tabelę, wybiera proste, sensowne cechy i trenuje pierwszy model.

Najważniejsze dobre decyzje:

- `match_id` nie trafia do cech modelu M1, więc model nie uczy się identyfikatora meczu,
- pipeline używa `SimpleImputer`, więc braki w benchmarkach nie rozwalają modelu,
- `StandardScaler` pasuje do regresji logistycznej, bo model liniowy jest wrażliwy na skale cech,
- jest stratyfikowany podział walidacyjny, więc każda ranga powinna być reprezentowana proporcjonalnie.

Ograniczenia M1:

- jeden holdout jest mniej stabilny niż 5-fold CV,
- regresja logistyczna jest prosta i liniowa, więc może nie łapać złożonych zależności,
- cechy gameplayowe same z siebie mają słaby sygnał, bo mecze są hałaśliwe, a sąsiednie rangi mocno się nakładają.

Pod obronę:

> W M1 celem nie było osiągnięcie świetnego wyniku, tylko zbudowanie poprawnego baseline'u. Model jest prosty, interpretowalny i używa cech opisujących przebieg gry. To daje dobry punkt odniesienia dla późniejszych modeli.

---

## 3. Audyt Milestone 2

Pliki:

- wymagania: `proj_milestone_2.md`,
- implementacja: `notebook_m2.py`.

### 3.1 Checklist wymagań

| Wymaganie M2 | Status | Gdzie / jak jest spełnione |
|---|---:|---|
| Rozszerzona inżynieria cech | Spełnione | Dodane różnice drużynowe, spready, struktury, tempo gry, leaver signals i metadane. |
| Model drzewiasty | Spełnione | Jest `DecisionTreeClassifier` jako model interpretacyjny. |
| Model boostingowy | Spełnione | Są LightGBM, XGBoost i CatBoost. |
| Porównanie z M1 | Spełnione | Porównywane są różne modele i zestawy cech, w tym `M1 baseline features`. |
| 5-fold stratified CV | Spełnione | Jest `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. |
| Wyniki jako średnia ± odchylenie | Spełnione | Funkcja `evaluate_cv` raportuje `mean_acc`, `std_acc`, `display`. |
| Tuning hiperparametrów | Spełnione | Optuna, 30 triali, tuning LightGBM. |
| Analiza pochodzenia danych | Spełnione | Jest sekcja diagnostyki `start_datetime`, patchy i rozkładu tierów w czasie. |
| Predykcja i submission | Spełnione | Finalny LightGBM zapisuje `submission.csv`; plik ma 801 linii, czyli nagłówek + 800 predykcji. |
| Kaggle score | Nieweryfikowalne | Brak public/private accuracy w repo. |

### 3.2 Czy implementacja M2 jest poprawna?

Tak, i jest mocniejsza niż minimalne wymagania. Notebook nie tylko trenuje boosting, ale też bada, skąd pochodzi nagły wzrost wyniku.

Najważniejsze logiczne punkty:

- porównujesz kilka rodzin modeli, a nie tylko jeden boosting,
- rozdzielasz cechy na grupy: gameplay, safe meta, time/id,
- sprawdzasz, że same metadane czasu dają bardzo dużo wyniku,
- zauważasz, że wysoki wynik może być artefaktem sposobu zbierania danych.

To jest ważne, bo M2 mógłby wyglądać jak „sukces modelu”, ale notebook uczciwie pokazuje, że ten sukces jest podejrzany merytorycznie.

### 3.3 Metadane w M2: czy to błąd?

Nie traktowałbym tego jako błąd implementacyjny. To jest świadoma decyzja eksperymentalna.

W M2 metadane są użyte po to, żeby:

- zobaczyć, jak bardzo poprawiają wynik,
- sprawdzić, czy leaderboard może premiować artefakty zbierania danych,
- przygotować grunt pod M3, gdzie XAI ma odpowiedzieć, czy model naprawdę rozumie grę.

Pod obronę:

> W M2 metadane nie są ukrytym błędem. Zostały jawnie wydzielone i przeanalizowane. Dzięki temu M3 może sprawdzić, czy finalny model podejmuje decyzje merytorycznie, czy korzysta ze shortcutu wynikającego ze sposobu zebrania danych.

---

## 4. Audyt Milestone 3

Pliki:

- wymagania: `proj_milestone_3.md`,
- implementacja: `notebook_m3.py`.

### 4.1 Checklist wymagań

| Wymaganie M3 | Status | Gdzie / jak jest spełnione |
|---|---:|---|
| Odtworzenie modeli z M1 i M2 | Spełnione | Sekcja 1 odtwarza LogReg M1 i LightGBM M2. |
| Uzasadnienie uproszczeń | Spełnione | Opisano wspólną ekstrakcję cech, parametry M2 na sztywno i brak próbkowania SHAP. |
| SHAP globalny dla obu modeli | Spełnione | Ranking średniego `mean |SHAP|` dla M1 i M2. |
| SHAP lokalny dla obu modeli | Spełnione | 3 mecze: Herald, Legend, Immortal; waterfall dla obu modeli. |
| Komentarz do SHAP | Spełnione | Są wnioski o gameplay vs metadane. |
| Interakcje / zależności | Spełnione ponad minimum | Są SHAP scatter/dependence plots dla `start_time` i `last_hits_per_min`. |
| Druga metoda XAI dla obu modeli | Spełnione | Permutation importance i PDP/ICE dla obu modeli. |
| Uzasadnienie drugiej metody | Spełnione | Wyjaśniono, że permutation mierzy spadek accuracy, a PDP/ICE kształt zależności. |
| Porównanie M1 vs M2 | Spełnione | Sekcja 4 zestawia dowody i odpowiada, która historia jest sensowniejsza. |
| Raport końcowy 0.5-1 strony | Spełnione | Sekcja 5 ma zwarte podsumowanie i refleksję. |
| Czytelność i reprodukowalność | Spełnione | Kod jest deterministyczny, checki przechodzą. |

### 4.2 Najważniejszy wniosek M3

M3 pokazuje różnicę między dwoma znaczeniami „lepszy model”:

1. „Lepszy” jako wyższe accuracy na obecnym zbiorze.
   Wtedy wygrywa M2.

2. „Lepszy” jako model, który odpowiada na właściwe pytanie: „jaka ranga wynika z przebiegu gry?”.
   Wtedy bardziej sensowny jest M1 albo model ograniczony do cech gameplayowych.

Dlaczego? Bo M2 w dużej mierze nauczył się skrótu:

> skoro dane były zbierane partiami, a różne rangi dominowały w różnych partiach, to czas/ID/patch stają się proxy rangi.

To po angielsku często nazywa się `shortcut learning`: model znajduje łatwy sygnał statystyczny, który działa w danych treningowych/testowych, ale niekoniecznie odpowiada prawdziwemu zjawisku.

Pod obronę:

> M2 ma wyższe accuracy, ale jego wyjaśnienia pokazują, że bardzo mocno zależy od metadanych procesu zbierania danych. Dlatego merytorycznie sensowniejszy jest M1: słabszy liczbowo, ale oparty na cechach opisujących realny przebieg rozgrywki.

---

## 5. Przewodnik do `notebook_m3.py`

Ta część idzie chronologicznie, tak jak notebook.

---

## 5.1 Importy i ustawienia

Notebook importuje m.in.:

- `pandas`, `numpy` - praca z tabelami i liczbami,
- `matplotlib`, `seaborn` - wykresy,
- `sklearn` - pipeline, regresja logistyczna, walidacja, permutation importance, PDP/ICE,
- `lightgbm` - model M2,
- `shap` - wyjaśnialność modeli.

Ustawiony jest:

```python
RANDOM_STATE = 42
```

To oznacza, że losowe elementy, np. podziały CV i próbkowanie ICE, powinny być powtarzalne.

Podstawowe pojęcia:

- `target` / `y` - zmienna, którą przewidujemy. Tutaj jest to `tier`, czyli ranga meczu.
- `features` / `X` - cechy wejściowe, czyli liczby opisujące mecz.
- `model` - algorytm, który uczy się mapowania `features -> tier`.

---

## 5.2 Sekcja 1: odtworzenie modeli M1 i M2

Cel tej sekcji:

> mieć oba modele w jednym notebooku, żeby porównać je tymi samymi metodami XAI.

Modele:

| Model | Co reprezentuje | Cechy |
|---|---|---|
| M1 | prosty baseline z Milestone 1 | tylko gameplay, 21 cech |
| M2 | finalny model z Milestone 2 | gameplay + safe meta + time/id, 61 cech |

### Wczytanie danych

Notebook wczytuje tylko `competition_train.json`, bo M3 nie robi submissionu. Do wyjaśnialności i oceny potrzebujemy prawdziwych etykiet `tier`, a te są tylko w treningu.

Pod obronę:

> W M3 pracuję na zbiorze treningowym, bo celem nie jest Kaggle submission, tylko zrozumienie decyzji modeli. Do tego potrzebuję prawdziwych rang.

### Ekstrakcja cech

Funkcja `extract_features(match)` robi to samo, co w M2: bierze surowy JSON jednego meczu i zamienia go na jeden wiersz tabeli.

Przykłady grup cech:

| Grupa | Przykłady | Znaczenie |
|---|---|---|
| M1 gameplay | `duration`, `gold_per_min_mean`, `last_hits_per_min`, `bench_*` | cechy z pierwszego milestone'u |
| Extra gameplay | różnice drużyn, spready, wieże, baraki, leavery | rozszerzone cechy gry z M2 |
| Safe meta | `patch`, `cluster`, `region`, `game_mode` | metadane niezwiązane bezpośrednio z mechaniką gry |
| Time/id | `start_time`, `start_day`, `match_id`, `match_seq_num` | najbardziej ryzykowne proxy sesji zbierania |

Dlaczego `time/id` jest ryzykowne?

Bo jeśli dane były zbierane partiami, np. rano głównie Herald/Guardian, a później Divine/Immortal, to `start_time` albo `match_id` zaczynają zdradzać rangę. Nie dlatego, że opisują umiejętności graczy, tylko dlatego, że opisują proces zbierania danych.

### M1: Logistic Regression

M1 to pipeline:

1. `SimpleImputer(strategy="median")`,
2. `StandardScaler()`,
3. `LogisticRegression(max_iter=4000, C=1.0)`.

Co robią te elementy?

- `SimpleImputer` uzupełnia braki medianą. To potrzebne, bo benchmarki czasem są `NaN`.
- `StandardScaler` przeskalowuje cechy, żeby miały podobną skalę. Dla regresji logistycznej to ważne.
- `LogisticRegression` uczy liniowych wag dla cech.

Regresja logistyczna w klasyfikacji wieloklasowej robi intuicyjnie coś takiego:

> dla każdej klasy liczy wynik punktowy na podstawie sumy ważonych cech, a potem wybiera klasę z najwyższym wynikiem.

M1 CV:

```text
ok. 0.303 ± 0.011
```

Czyli model trafia około 30% rang. Przy 8 klasach losowe zgadywanie to około 12.5%, więc M1 uczy się czegoś realnego, ale zadanie jest trudne.

### M2: LightGBM

M2 to `LGBMClassifier` z parametrami wklejonymi z Optuny w M2.

LightGBM to boosting drzew decyzyjnych:

- pojedyncze drzewo zadaje pytania typu „czy `start_time` < jakaś wartość?”,
- boosting buduje wiele drzew po kolei,
- kolejne drzewa poprawiają błędy poprzednich,
- finalna predykcja jest sumą sygnałów z wielu drzew.

M2 CV:

```text
ok. 0.735 ± 0.017
```

To ogromny skok względem M1, ale M3 pokazuje, skąd ten skok się bierze.

Pod obronę:

> M2 jest dużo skuteczniejszy liczbowo, ale samo CV nie mówi jeszcze, czy model używa sensownych cech. Dlatego potrzebujemy XAI.

---

## 5.3 Co to jest CV i po co go używamy?

CV, czyli cross-validation, to sposób oceniania modelu.

W 5-fold CV:

1. dzielimy dane na 5 części,
2. trenujemy model na 4 częściach,
3. testujemy na pozostałej części,
4. powtarzamy tak, żeby każda część raz była walidacją,
5. liczymy średnią i odchylenie accuracy.

`StratifiedKFold` pilnuje, żeby w każdym foldzie proporcje rang były podobne.

Dlaczego to lepsze niż jeden split?

Bo jeden split może przypadkiem być łatwiejszy albo trudniejszy. CV daje stabilniejszy obraz.

---

## 5.4 Sekcja 2: SHAP

SHAP odpowiada na pytanie:

> jak bardzo każda cecha przesunęła predykcję modelu dla konkretnego przykładu?

SHAP daje wkład cechy. Dodatni wkład przesuwa model w stronę danej klasy, ujemny od niej odsuwa.

W klasyfikacji wieloklasowej mamy osobne SHAP values dla każdej klasy. Tutaj jest 8 klas, więc dla każdej cechy i każdego meczu mamy 8 możliwych wkładów: osobno dla Herald, Guardian, ..., Immortal.

### Ważne: SHAP nie mówi „przyczynowości”

SHAP mówi:

> model używa tej cechy w taki sposób.

Nie mówi:

> ta cecha naprawdę powoduje rangę.

To rozróżnienie jest kluczowe w tym projekcie. `match_id` może mieć wysoki SHAP, ale to nie znaczy, że ID meczu powoduje rangę. To znaczy, że model nauczył się używać ID jako sygnału.

---

## 5.5 SHAP dla M1

M1 używa:

```python
shap.LinearExplainer(...)
```

To pasuje do regresji logistycznej, bo jest modelem liniowym. Dla modelu liniowego SHAP jest intuicyjnie bliski:

```text
waga cechy * różnica wartości cechy od średniej
```

W M1 cechy są najpierw imputowane i standaryzowane, więc wartości na wykresach są w jednostkach po skalowaniu.

Najważniejsze cechy M1 wg SHAP:

| Pozycja | Cecha | Interpretacja |
|---:|---|---|
| 1 | `bench_gold_per_min_mean` | jak dobrze gracze wypadają w benchmarku GPM |
| 2 | `last_hits_per_min` | tempo farmienia creepów |
| 3 | `duration` | długość meczu |
| 4 | `bench_xp_per_min_mean` | benchmark zdobywania doświadczenia |
| 5 | `bench_all_mean` | ogólny benchmark graczy |

To jest merytorycznie sensowne. Wyższe rangi zwykle lepiej farmią, efektywniej zdobywają złoto i doświadczenie, a mecze mogą mieć inny rytm.

Pod obronę:

> M1 podejmuje decyzje na podstawie cech, które da się opowiedzieć językiem gry: farma, tempo, doświadczenie, długość meczu.

---

## 5.6 SHAP dla M2

M2 używa:

```python
shap.TreeExplainer(m2_model)
```

To jest odpowiedni explainer dla modeli drzewiastych, takich jak LightGBM.

Najważniejsze cechy M2 wg SHAP:

| Pozycja | Cecha | Grupa | Interpretacja |
|---:|---|---|---|
| 1 | `match_id` | time/id | identyfikator meczu, nie opisuje gameplay |
| 2 | `start_time` | time/id | czas meczu / sesji |
| 3 | `match_seq_num` | time/id | kolejność meczu w systemie |
| 4 | `patch` | safe meta | wersja gry / okres |
| 5 | `last_hits_per_min` | gameplay | tempo farmy |

To jest kluczowy dowód. Pierwsze trzy cechy M2 nie są cechami rozgrywki.

Udział grup w SHAP M2:

| Grupa | Udział |
|---|---:|
| `time/id` | ok. 50% |
| `safe meta` | ok. 10% |
| gameplay | ok. 40% |

Czyli około 60% masy wyjaśnień pochodzi z metadanych.

Pod obronę:

> Gdyby dane były zebrane losowo względem rang, `match_id` i `start_time` nie powinny mówić nic o randze. Skoro są na szczycie SHAP, to model wykorzystuje artefakt procesu zbierania danych.

---

## 5.7 Beeswarm dla klasy Immortal

Beeswarm pokazuje dużo punktów naraz:

- jeden punkt = jeden mecz,
- oś X = wkład SHAP do klasy,
- kolor = wartość cechy, zwykle niebieski niska, czerwony wysoka,
- im dalej od zera, tym mocniejszy wpływ.

W notebooku beeswarm jest rysowany dla klasy `Immortal`.

### M1 beeswarm

Dla M1 wysokie wartości cech farmy, np. benchmark GPM i `last_hits_per_min`, przesuwają predykcję w stronę Immortal. To jest zdroworozsądkowe:

> lepsza farma -> większa szansa na wysoką rangę.

### M2 beeswarm

Dla M2 top cechy dla Immortal to metadane, np. `patch`, `start_time`, `match_id`, `start_day`, `has_gcdata`.

To oznacza:

> model rozpoznaje Immortal głównie po tym, kiedy / w jakiej partii rekord został pobrany.

To nie jest merytoryczna informacja o meczu.

---

## 5.8 Lokalne wyjaśnienia SHAP: waterfall

Waterfall odpowiada na pytanie:

> dlaczego model dla tego jednego meczu wybrał tę klasę?

Wykres zaczyna od wartości bazowej modelu, a potem pokazuje cechy, które przesuwają wynik w górę lub w dół.

Notebook wybiera 3 mecze:

1. pierwszy `Herald`,
2. pierwszy `Legend`,
3. pierwszy `Immortal`.

Dla każdego pokazuje waterfall dla M1 i M2.

### Co obserwujemy?

M1 myli się w tych przykładach, ale zwykle argumentuje cechami gameplay:

- benchmarki,
- GPM/XPM,
- długość meczu,
- last hits.

M2 trafia, ale często argumentuje metadanymi:

- `match_id`,
- `match_seq_num`,
- `start_time`,
- `patch`,
- `start_day`,
- `start_hour`.

To jest bardzo ważne:

> sama poprawna predykcja nie wystarcza. Trzeba sprawdzić, na podstawie czego model ją zrobił.

Pod obronę:

> Lokalne wyjaśnienia pokazują różnicę jakościową: M1 myli się „uczciwie”, na podstawie gry, a M2 trafia dzięki metadanym, które są proxy procesu zbierania danych.

---

## 5.9 SHAP dependence / scatter plots

Notebook rysuje:

- `start_time` dla klasy Immortal,
- `last_hits_per_min` dla klasy Immortal.

Taki wykres pokazuje:

- oś X: wartość cechy,
- oś Y: wartość SHAP tej cechy,
- każdy punkt: jeden mecz.

### `start_time`

Dla `start_time` punkty układają się skokowo, pasmami.

Interpretacja:

> model nie widzi płynnej zależności „im późniejszy mecz, tym lepsza ranga”. Widzi raczej progi odpowiadające sesjom zbierania danych.

To pasuje do hipotezy, że dane były zbierane partiami.

### `last_hits_per_min`

Dla `last_hits_per_min` zależność w M2 jest dużo słabsza, prawie płaska dla klasy Immortal.

Interpretacja:

> skoro model już zna silny sygnał z metadanych, gameplay jest tylko drobną korektą.

### Dlaczego SHAP dependence/scatter jest tylko niebieski?

To nie musi być błąd.

W notebooku użyte jest:

```python
shap.plots.scatter(m2_shap_values[:, "start_time", _k], show=False)
```

To wycina jedną cechę z obiektu SHAP. W takim wywołaniu SHAP może narysować punkty jednym domyślnym kolorem, bo nie dostał jawnie drugiej zmiennej do kolorowania.

W klasycznym czerwono-niebieskim dependence plot kolor zwykle oznacza:

- wartość tej samej cechy albo
- wartość cechy interakcyjnej.

Tutaj kolor nie jest najważniejszy. Najważniejszy jest kształt na osi X/Y: pionowe pasma i skoki dla `start_time`.

Jeśli chcesz wymusić czerwono-niebieskie kolorowanie, można w notebooku rozważyć:

```python
shap.plots.scatter(
    m2_shap_values[:, "start_time", _k],
    color=m2_shap_values[:, "start_time", _k],
    show=False,
)
```

albo użyć starszego stylu:

```python
shap.dependence_plot(
    "start_time",
    m2_shap_values.values[:, :, _k],
    X_m2,
    interaction_index=None,
)
```

Uwaga: to jest propozycja ulepszenia wizualizacji, nie warunek poprawności analizy.

Pod obronę:

> Niebieski kolor na scatter plot nie unieważnia wniosku. Ten wykres służy głównie do pokazania kształtu zależności SHAP od wartości cechy. Kolor można doprecyzować, ale główny dowód to skokowy charakter `start_time`.

---

## 5.10 Sekcja 3: druga metoda XAI

Milestone wymaga co najmniej jednej dodatkowej metody poza SHAP. Notebook używa dwóch uzupełniających podejść:

1. permutation importance,
2. PDP/ICE.

To jest dobre, bo SHAP, permutation i PDP odpowiadają na różne pytania.

| Metoda | Pytanie |
|---|---|
| SHAP | Którym cechom model przypisuje wkład? |
| Permutation importance | Ile accuracy spada, gdy zniszczymy informację z cechy? |
| PDP/ICE | Jaki kształt ma zależność predykcji od cechy? |

---

## 5.11 Permutation importance

Permutation importance działa tak:

1. bierzemy wytrenowany model i zbiór walidacyjny,
2. mierzymy bazowe accuracy,
3. tasujemy jedną kolumnę, np. `start_time`,
4. model nadal dostaje te same wartości, ale przypisane do złych meczów,
5. mierzymy spadek accuracy,
6. duży spadek oznacza, że model mocno zależał od tej cechy.

Dlaczego to jest inne niż SHAP?

- SHAP patrzy na wkład w predykcję,
- permutation patrzy na spadek jakości po zniszczeniu informacji.

Notebook trenuje modele do permutation na 80% danych i mierzy na 20% walidacji. To jest poprawne, bo permutation na danych treningowych mogłoby zawyżać ważności.

### Wynik permutation

M1:

- top cechy to gameplay,
- np. benchmarki farmy.

M2:

- top cechy znów są metadanymi,
- szczególnie `start_time`.

To potwierdza SHAP.

---

## 5.12 Tasowanie grup cech

Pojedyncze permutation importance może zaniżać znaczenie cech, które są ze sobą skorelowane.

Przykład:

- `start_time`,
- `match_id`,
- `match_seq_num`.

Te cechy niosą podobną informację o czasie/kolejności. Jeśli potasujemy tylko `start_time`, model może nadal korzystać z `match_id`.

Dlatego notebook tasuje całe grupy naraz.

Wyniki:

| Eksperyment | Accuracy po tasowaniu |
|---|---:|
| baza M2 | ok. `0.715` |
| tasowanie `time/id` | ok. `0.167` |
| tasowanie `time/id + safe meta` | ok. `0.165` |
| tasowanie całego gameplay | ok. `0.601` |
| baza M1 | ok. `0.324` |
| tasowanie gameplay M1 | ok. `0.126` |

Interpretacja:

- Jeśli zniszczymy `time/id`, M2 prawie zapada się do poziomu losowego.
- Jeśli zniszczymy cały gameplay, M2 nadal ma około `0.601`.
- Czyli struktura decyzyjna M2 stoi głównie na metadanych.

Ważne zastrzeżenie:

> `0.167` po tasowaniu time/id nie znaczy, że model trenowany od zera bez metadanych miałby tylko 0.167. To znaczy, że ten konkretny wytrenowany model zbudował swoje drzewa wokół metadanych i po ich zniszczeniu nie ma dobrego planu B.

Pod obronę:

> Tasowanie grup jest najmocniejszym dowodem ilościowym. Pokazuje nie tylko, że metadane są wysoko w SHAP, ale że po ich zniszczeniu znika prawie cały wynik M2.

---

## 5.13 PDP i ICE

PDP = Partial Dependence Plot.

PDP odpowiada na pytanie:

> co średnio dzieje się z predykcją modelu, jeśli ustawimy daną cechę na różne wartości?

ICE = Individual Conditional Expectation.

ICE robi podobną rzecz, ale osobno dla pojedynczych obserwacji.

Intuicja:

- PDP to gruba średnia linia,
- ICE to cienkie linie dla pojedynczych meczów.

Notebook rysuje:

| Model | Cecha | Po co |
|---|---|---|
| M2 | `start_time` | sprawdzić proxy sesji |
| M2 | `last_hits_per_min` | porównać z gameplay |
| M1 | `bench_gold_per_min_mean` | najważniejszy sensowny sygnał M1 |
| M1 | `last_hits_per_min` | drugi sensowny sygnał M1 |

### M2: `start_time`

Krzywa ma „klif”: prawdopodobieństwo Immortal skacze w jednym miejscu.

Interpretacja:

> to wygląda jak granica sesji zbierania danych, nie jak naturalna zależność jakości gry od czasu.

### M2: `last_hits_per_min`

Krzywa jest prawie płaska.

Interpretacja:

> M2 przy rozpoznawaniu Immortal prawie nie potrzebuje tempa farmy, bo silniejszy sygnał bierze z metadanych.

### M1: cechy farmy

Krzywe są gładkie i rosnące.

Interpretacja:

> im lepsza farma, tym większe prawdopodobieństwo wysokiej rangi.

To jest zgodne z wiedzą domenową.

Pod obronę:

> PDP/ICE pokazuje mechanizm. M1 ma gładkie, sensowne zależności od cech gry. M2 ma skokową zależność od czasu, co wygląda jak rozpoznawanie sesji zbierania danych.

---

## 5.14 Sekcja 4: porównanie M1 vs M2

To jest najważniejsza sekcja M3.

Zestawienie:

| Dowód | M1 | M2 |
|---|---|---|
| Accuracy | niższe, ok. `0.303` | wyższe, ok. `0.735` |
| Top SHAP | gameplay | time/id |
| Lokalne wyjaśnienia | argumenty z gry | często metadane |
| Permutation | gameplay ważny | time/id krytyczne |
| PDP/ICE | gładkie zależności | skoki na czasie |
| Sens merytoryczny | wyższy | podejrzany przez proxy |

Odpowiedź na pytanie milestone'u:

> M2 jest lepszy, jeśli celem jest wynik na tym konkretnym zbiorze. M1 jest sensowniejszy, jeśli celem jest model przewidujący rangę z przebiegu gry.

To jest dojrzały wniosek, bo nie mówi po prostu „M2 zły”. M2 optymalizuje dostępną funkcję celu. Problem leży w tym, że dane zawierają skrót.

Pod obronę:

> M2 nie oszukuje w sensie technicznym. On poprawnie wykorzystuje informację obecną w danych. Ale z punktu widzenia celu projektu ta informacja jest artefaktem, bo opisuje proces zbierania danych, a nie jakość gry.

---

## 5.15 Sekcja 5: raport końcowy

Raport końcowy w `notebook_m3.py` spełnia wymaganie: podsumowuje obserwacje, wybiera sensowniejszy model i wyjaśnia, jak M3 zmienia ocenę M2.

Najważniejsze zdania do zapamiętania:

- SHAP, permutation importance i PDP/ICE zgodnie wskazują na metadane jako główny sygnał M2.
- M2 ma wyższe accuracy, ale niekoniecznie lepiej rozumie grę.
- M1 ma niższy wynik, ale jego wyjaśnienia są bardziej zgodne z domeną.
- Accuracy bez XAI mogło prowadzić do błędnego wniosku, że M2 jest po prostu lepszym modelem rangi.

---

## 6. Co można ulepszyć

To nie są blokery. Notebook M3 jest poprawny. To są rzeczy, które mogą podnieść jakość prezentacji.

### 6.1 Dopisać krótkie rekomendacje do `notebook_m3.py`

W obecnym `notebook_m3.py` raport końcowy jest dobry, ale można dopisać osobny akapit „Rekomendacje”, np.:

- zbierać wszystkie rangi w każdej sesji i patchu w stałych proporcjach,
- usuwać `match_id`, `match_seq_num`, `start_*` z finalnego modelu rangi,
- raportować baseline gameplay-only obok pełnego modelu,
- użyć walidacji grupowej po sesjach czasowych, np. GroupKFold.

To było widoczne w starszym HTML, ale aktualny `.py` ma krótszą końcówkę.

### 6.2 Doprecyzować kolorowanie SHAP scatter

Jeśli chcesz czerwono-niebieskie dependency plots, dodaj jawny `color=...` albo użyj `shap.dependence_plot`.

Nie jest to błąd merytoryczny. To tylko kwestia czytelności wykresu.

### 6.3 Dodać jedno zdanie o `notebook_m3.html`

Ponieważ HTML jest starszym eksportem, warto pamiętać:

> Do dalszych zmian używamy `notebook_m3.py`; HTML należy eksportować ponownie dopiero po zakończeniu edycji.

### 6.4 Opcjonalnie: dodać model gameplay-only LightGBM w M3

M3 porównuje M1 i finalny M2, co spełnia wymagania. Ale dodatkowo ciekawy byłby trzeci punkt odniesienia:

- LightGBM tylko na `GAMEPLAY_FEATURES`.

Taki model odpowiedziałby:

> ile zyskujemy dzięki boostingowi bez metadanych?

To nie jest wymagane, ale mogłoby wzmocnić narrację.

---

## 7. Najważniejsze koncepty po ludzku

### Feature

Cecha wejściowa modelu. Np. `last_hits_per_min`.

### Target

To, co przewidujemy. Tutaj `tier`.

### Accuracy

Odsetek poprawnych predykcji.

Jeśli mamy 8 klas, losowe zgadywanie daje około:

```text
1 / 8 = 0.125 = 12.5%
```

### Leakage

Sytuacja, w której model dostaje informację, której nie powinien mieć, albo informację zastępczą bardzo blisko targetu.

W tym projekcie nie ma klasycznego leakage typu „target w cechach”, ale jest proxy/leakage przez proces zbierania danych.

### Proxy

Cecha, która sama nie jest właściwą przyczyną, ale pośrednio zdradza target.

Tutaj:

- `start_time`,
- `match_id`,
- `match_seq_num`,
- `patch`.

### Shortcut learning

Model znajduje łatwiejszy skrót niż prawdziwe rozwiązanie problemu.

Zamiast:

> rozpoznaj rangę po jakości gry,

model robi:

> rozpoznaj rangę po tym, w której sesji pobrano mecz.

### SHAP

Metoda przypisywania wkładów cech do predykcji.

Pytanie:

> które cechy przesunęły predykcję i w którą stronę?

### Permutation importance

Metoda niszczenia jednej cechy przez tasowanie.

Pytanie:

> jak bardzo spadnie wynik, jeśli model straci informację z tej cechy?

### PDP

Średnia zależność predykcji od cechy.

Pytanie:

> jak zmienia się średnia predykcja, gdy zmieniamy wartość jednej cechy?

### ICE

To samo co PDP, ale dla pojedynczych obserwacji.

Pytanie:

> czy pojedyncze mecze zachowują się podobnie jak średnia?

---

## 8. Gotowe odpowiedzi pod obronę

### Dlaczego M2 ma tak wysoki wynik?

Bo używa LightGBM i większej liczby cech, ale najważniejsze jest to, że ma dostęp do metadanych sesji zbierania danych. Dane były zbierane partiami, więc `start_time`, `match_id` i `match_seq_num` stały się proxy rangi.

### Czy M2 jest błędny?

Nie technicznie. Model poprawnie wykorzystuje sygnał obecny w danych. Problem jest merytoryczny: ten sygnał nie opisuje przebiegu gry, tylko proces zebrania datasetu.

### Dlaczego M1 jest sensowniejszy, skoro ma gorsze accuracy?

Bo jego decyzje opierają się na cechach gameplayowych: farmie, benchmarkach, długości meczu. To są cechy, które człowiek znający Dotę uznałby za powiązane z poziomem graczy.

### Co pokazał SHAP?

SHAP pokazał, że M1 używa głównie gameplayu, a M2 głównie metadanych. Top 3 cechy M2 to `match_id`, `start_time`, `match_seq_num`, czyli sygnały niezwiązane z samą grą.

### Co pokazało permutation importance?

Pokazało, że kiedy niszczymy `time/id`, accuracy M2 spada z około `0.715` do `0.167`. Czyli wynik M2 bardzo mocno zależy od tych metadanych.

### Co pokazało PDP/ICE?

PDP/ICE pokazało kształt zależności. Dla M2 `start_time` daje skokową zmianę prawdopodobieństwa Immortal, jak granica sesji zbierania. Dla M1 cechy farmy dają gładkie, rosnące zależności.

### Czy niebieskie SHAP scatter plots są problemem?

Nie muszą być. W obecnym wywołaniu `shap.plots.scatter(...)` nie przekazano jawnej zmiennej do kolorowania, więc wykres może być jednokolorowy. Wniosek opiera się na kształcie zależności, nie na kolorze. Można to ulepszyć przez jawne `color=...`.

### Który model jest „lepszy”?

Zależy od definicji. Jeśli liczy się tylko accuracy na tym konkretnym zbiorze, lepszy jest M2. Jeśli liczy się zgodność z celem projektu, czyli przewidywanie rangi z przebiegu gry, sensowniejszy jest M1 albo model gameplay-only.

---

## 9. Kontrole wykonane podczas audytu

Wykonane kontrole:

```text
.venv/bin/python -m py_compile notebook.py notebook_m2.py notebook_m3.py
.venv/bin/marimo check notebook.py notebook_m2.py notebook_m3.py
```

Obie kontrole przeszły bez błędów.

Dodatkowo niezależnie przeliczono najważniejsze liczby M3:

- kształt danych: `2872` wiersze treningowe,
- liczba cech M1: `21`,
- liczba cech M2: `61`,
- M1 CV: ok. `0.303 ± 0.011`,
- M2 CV: ok. `0.735 ± 0.017`,
- top SHAP M1: `bench_gold_per_min_mean`, `last_hits_per_min`, `duration`,
- top SHAP M2: `match_id`, `start_time`, `match_seq_num`,
- udział `time/id`: ok. `50%`,
- udział `safe meta`: ok. `10%`,
- udział metadanych razem: ok. `60%`,
- tasowanie `time/id`: `0.715 -> 0.167`,
- tasowanie gameplay w M2: `0.715 -> 0.601`,
- tasowanie gameplay w M1: `0.324 -> 0.126`.

---

## 10. Końcowa ocena spójności

Całość M1-M3 jest spójna:

1. M1 buduje prosty, uczciwy baseline na cechach gameplay.
2. M2 poprawia wynik przez boosting, rozszerzone cechy i metadane, ale zauważa problem sesji zbierania danych.
3. M3 używa XAI, żeby sprawdzić, czy przewaga M2 jest merytoryczna.

Najmocniejsza strona projektu:

> Nie kończy się na leaderboardzie. Projekt pokazuje, że wysoki wynik może pochodzić z artefaktu danych, i używa XAI, żeby to udowodnić.

Najważniejsze ryzyko:

> Jeśli ktoś patrzyłby tylko na accuracy, uznałby M2 za najlepszy model. Po wyjaśnieniach widać, że model jest silnie zależny od sposobu zebrania danych.

Finalny wniosek:

> M2 jest najlepszy konkursowo na tym konkretnym zbiorze, ale M1 jest sensowniejszy interpretacyjnie. Docelowo najlepszym kierunkiem byłby mocniejszy model, np. LightGBM, ale trenowany i walidowany bez metadanych sesji oraz z lepiej zaprojektowanym procesem zbierania danych.
