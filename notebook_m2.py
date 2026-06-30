import marimo

__generated_with = "0.22.5"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import time
    import warnings
    from collections import Counter

    import catboost
    import lightgbm as lgb
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import optuna
    import pandas as pd
    import seaborn as sns
    import xgboost as xgb
    from sklearn.base import clone
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    warnings.filterwarnings("ignore", category=UserWarning)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sns.set_theme(style="whitegrid")

    RANDOM_STATE = 42
    return (
        Counter,
        DecisionTreeClassifier,
        LabelEncoder,
        LogisticRegression,
        Pipeline,
        RANDOM_STATE,
        SimpleImputer,
        StandardScaler,
        StratifiedKFold,
        accuracy_score,
        catboost,
        clone,
        json,
        lgb,
        mo,
        np,
        optuna,
        pd,
        plt,
        sns,
        time,
        xgb,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Milestone 2 - Dota Rank Prediction

    Implementacja rozszerzona o modele drzewiaste i boostingowe, dokładam nowe cechy i walidację krzyżową.

    Przy wstępnej analizie zauważyłem, że `start_datetime` sugeruje, że mecze były zbierane sesjami, a poszczególne rangi pojawiają się w różnych oknach czasowych. Dlatego zanim zacznę robić feature engineering, najpierw robię diagnostykę czasu, a potem rozdzielam cechy na "gameplay" i "metadane sesji" i porównuję, ile wyniku daje każda grupa.

    Struktura notebooka:

    - **0** - wczytanie danych i diagnostyka `start_datetime`
    - **1** - rozszerzona inżynieria cech (M1 + nowe + metadane)
    - **2** - drzewo, trzy boostingi, walidacja krzyżowa i tuning
    - **3** - odpowiedź na pytanie "skąd pochodzą dane"
    - **4** - finalny submission
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 0. Wczytanie danych i opis zbioru

    Najpierw wczytuję oba JSON-y, definiuję porządek rang i sprawdzam, ile mam meczów oraz jak rozkładają się tiery w treningu.
    """)
    return


@app.cell
def _(json):
    with open("competition_train.json") as f:
        train_raw = json.load(f)

    with open("competition_test.json") as f:
        test_raw = json.load(f)
    return test_raw, train_raw


@app.cell
def _():
    TIER_ORDER = [
        "Herald",
        "Guardian",
        "Crusader",
        "Archon",
        "Legend",
        "Ancient",
        "Divine",
        "Immortal",
    ]
    tier_to_num = {tier: idx for idx, tier in enumerate(TIER_ORDER)}
    return TIER_ORDER, tier_to_num


@app.cell
def _(Counter, TIER_ORDER, pd, test_raw, train_raw):
    overview = pd.DataFrame(
        [
            {"dataset": "train", "rows": len(train_raw), "has_tier": True},
            {"dataset": "test", "rows": len(test_raw), "has_tier": False},
        ]
    )

    tier_counts = (
        pd.Series(Counter(match["tier"] for match in train_raw))
        .reindex(TIER_ORDER)
        .rename("match_count")
        .to_frame()
    )
    tier_counts["share"] = (
        tier_counts["match_count"] / tier_counts["match_count"].sum()
    ).round(3)
    return overview, tier_counts


@app.cell
def _(overview):
    overview
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Train ma 2872 mecze, test 800
    """)
    return


@app.cell
def _(tier_counts):
    tier_counts
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Liczność klas jest dość wyrównana (~318-397 meczów na tier), więc nie muszę robić żadnego ważenia. Najmniej jest Ancient, najwięcej Guardian, ale różnica nie jest duża. `accuracy` jest tu sensowną metryką, ale i tak nie opieram się na jednym splicie - wyniki będę raportował jako `mean ± std` z 5-fold stratified CV.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Diagnostyka `start_datetime`

    Tej części nie miałem w M1, a moim zdaniem powinna być pierwszym krokiem. Z opisu zadania wiem, że dane były zbierane w kilku sesjach z OpenDoty i w każdej sesji priorytetyzowano inne rangi. Jeśli to prawda, to `start_time`, `patch`, `match_id` i `match_seq_num` mogą nieść informację o randze, ale nie dlatego, że opisują grę, tylko dlatego, że opisują kiedy i jak dany mecz został pobrany.

    Sprawdzam to na kilka sposobów: ile meczów przypada na konkretne dni i patche, jak rozkładają się tiery po datach oraz czy zakresy train i test się pokrywają.
    """)
    return


@app.cell
def _(pd, test_raw, train_raw):
    def extract_time_audit_row(match, dataset):
        start_datetime = pd.to_datetime(
            match.get("start_time"), unit="s", errors="coerce"
        )
        return {
            "dataset": dataset,
            "tier": match.get("tier"),
            "start_time": match.get("start_time"),
            "start_datetime": start_datetime,
            "start_date": (
                start_datetime.date().isoformat()
                if not pd.isna(start_datetime)
                else None
            ),
            "patch": match.get("patch"),
            "cluster": match.get("cluster"),
            "region": match.get("region"),
            "match_id": match.get("match_id"),
            "match_seq_num": match.get("match_seq_num"),
        }

    time_audit_df = pd.DataFrame(
        [extract_time_audit_row(match, "train") for match in train_raw]
        + [extract_time_audit_row(match, "test") for match in test_raw]
    )

    date_patch_counts = (
        time_audit_df.groupby(["start_date", "patch", "dataset"])
        .size()
        .unstack("dataset", fill_value=0)
        .reset_index()
    )
    for _col in ["train", "test"]:
        if _col not in date_patch_counts.columns:
            date_patch_counts[_col] = 0
    date_patch_counts["total"] = date_patch_counts["train"] + date_patch_counts["test"]
    date_patch_counts["test_share"] = (
        date_patch_counts["test"] / date_patch_counts["total"]
    ).round(3)
    date_patch_counts = date_patch_counts[
        ["start_date", "patch", "train", "test", "total", "test_share"]
    ]
    return date_patch_counts, time_audit_df


@app.cell
def _(date_patch_counts):
    date_patch_counts
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Widać, że mecze nie są rozłożone równomiernie w czasie - są wyraźnie skupione w kilku oknach (data + patch). Każde z głównych okien pojawia się zarówno w train, jak i w teście, co jest ważne: model może nauczyć się zależności związanych z tymi oknami i wykorzystać je również w submission.
    """)
    return


@app.cell
def _(TIER_ORDER, pd, time_audit_df):
    train_time_audit_df = time_audit_df[time_audit_df["dataset"] == "train"]

    date_tier_counts = (
        pd.crosstab(train_time_audit_df["start_date"], train_time_audit_df["tier"])
        .reindex(columns=TIER_ORDER)
        .fillna(0)
        .astype(int)
    )

    date_tier_share = date_tier_counts.div(date_tier_counts.sum(axis=1), axis=0).round(
        3
    )

    tier_time_summary = (
        train_time_audit_df.groupby("tier")
        .agg(
            n=("tier", "size"),
            min_date=("start_date", "min"),
            max_date=("start_date", "max"),
            median_datetime=("start_datetime", "median"),
            patch_mode=("patch", lambda s: s.mode().iloc[0]),
            cluster_mode=("cluster", lambda s: s.mode().iloc[0]),
        )
        .reindex(TIER_ORDER)
    )
    return date_tier_counts, date_tier_share, tier_time_summary


@app.cell
def _(date_tier_counts):
    date_tier_counts
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Surowe liczności meczów na danej dacie per tier - z samych liczb ciężko coś odczytać, ale widać, że niektóre daty mają wpisy tylko w 1-2 tierach.
    """)
    return


@app.cell
def _(date_tier_share):
    date_tier_share
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Tu już widać konkretnie problem - udział rang nie rozkłada się równomiernie po datach. W części dni dominują konkretne grupy rang, a niektóre rangi prawie nie występują. Gdyby zbieranie danych było losowe względem rangi, każdy wiersz tabeli wyglądałby podobnie. Tutaj widać sesje zbierania danych, więc data meczu może być proxy rangi.
    """)
    return


@app.cell
def _(tier_time_summary):
    tier_time_summary
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Patrząc na `median_datetime` per tier widać, że poszczególne rangi były zbierane głównie w różnych okresach. Dla części tierów również `patch_mode` i `cluster_mode` różnią się od pozostałych, więc nie chodzi tylko o czas - to są całe sesje zbierania, które różniły się od siebie pod kilkoma wymiarami naraz.
    """)
    return


@app.cell
def _(pd, time_audit_df):
    range_rows = []
    for _feature in ["start_time", "match_id", "match_seq_num", "patch", "cluster"]:
        train_values = time_audit_df.loc[time_audit_df["dataset"] == "train", _feature]
        test_values = time_audit_df.loc[time_audit_df["dataset"] == "test", _feature]
        train_min = train_values.min()
        train_max = train_values.max()
        test_min = test_values.min()
        test_max = test_values.max()
        range_rows.append(
            {
                "feature": _feature,
                "train_min": train_min,
                "train_max": train_max,
                "test_min": test_min,
                "test_max": test_max,
                "test_min_inside_train": train_min <= test_min <= train_max,
                "test_max_inside_train": train_min <= test_max <= train_max,
                "test_unique_not_in_train": len(
                    set(test_values.dropna()) - set(train_values.dropna())
                ),
            }
        )
    train_test_range_check = pd.DataFrame(range_rows)
    return (train_test_range_check,)


@app.cell
def _(train_test_range_check):
    train_test_range_check
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Zakresy `start_time`, `match_id` i `match_seq_num` w teście mieszczą się w zakresach z trainu - to dobra wiadomość dla modelu, bo splity drzewa po tych cechach będą działać też na zbiorze testowym. Gdyby zakresy w teście były rozłączne z treningiem (np. tylko późniejsze mecze), model nauczyłby się czegoś, czego w teście nigdy nie zobaczy.
    """)
    return


@app.cell
def _(date_tier_counts, plt):
    _fig, _ax = plt.subplots(figsize=(10, 5))
    date_tier_counts.plot(kind="bar", stacked=True, ax=_ax)
    _ax.set_title("Rozkład rang w train według daty meczu")
    _ax.set_xlabel("Data meczu")
    _ax.set_ylabel("Liczba meczów")
    _ax.legend(title="tier", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Wykres potwierdza to, co widać w tabelach: poszczególne tiery są skupione w różnych dniach, a nie rozsiane równomiernie. Niektóre okna składają się głównie z 1-2 rang.

    `start_datetime` to nie jest neutralna informacja o meczu. Razem z `patch`, `match_id` i `match_seq_num` jest też proxy sesji zbierania danych. Dlatego dalej rozdzielam cechy na dwie grupy (gameplay i metadane sesji) i w sekcji 2 porównuję, ile wyniku daje każda z nich osobno.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Rozszerzona inżynieria cech

    W M1 miałem 21 cech, głównie średnie statystyki graczy plus kilka różnic drużynowych. Teraz dokładam nowe.

    - **różnice Radiant-Dire** dla najważniejszych statystyk (GPM, XPM, KDA, net worth, hero/tower damage, last hits), bo przewaga jednej drużyny powinna być widoczna w wyniku,
    - **spready (std) w drużynie**, bo wyższe tiery powinny być bardziej zgrane i wariancja w drużynie może spadać z rangą,
    - **stan końcowy meczu** - żywe wieże i baraki przez popcount `tower_status_*` i `barracks_status_*`, bo struktury opisują długość, jednostronność i sposób zamknięcia meczu,
    - **tempo gry** - kills per minute, ability upgrades, neutralne itemy, aghanim shardy,
    - **leaver signals** - liczba porzuceń meczu może korelować z rangą (niższe tiery częściej "zostawiają" mecz, czyli leaver_status > 0),
    - **metadane sesji** - `start_time`, `patch`, `match_id`, `match_seq_num`, `cluster`, `region`, `od_data.*`. Trzymam je w osobnej grupie, żeby mieć kontrolę nad tym, ile wyniku pochodzi z gameplay, a ile z procesu zbierania danych.
    """)
    return


@app.cell
def _(np, pd, test_raw, train_raw):
    def safe(value, default=0.0):
        if value is None:
            return default
        return value

    def popcount(value):
        return int(bin(int(value) & 0x7FF).count("1")) if value is not None else 0

    def player_mean(players, key):
        values = [safe(player.get(key, 0)) for player in players]
        return float(np.mean(values)) if values else 0.0

    def player_std(players, key):
        values = [safe(player.get(key, 0)) for player in players]
        return float(np.std(values)) if values else 0.0

    def player_sum(players, key):
        return float(sum(safe(player.get(key, 0)) for player in players))

    def benchmark_mean(players, key):
        percentiles = []
        for player in players:
            benchmarks = player.get("benchmarks") or {}
            if key in benchmarks and benchmarks[key]:
                pct = benchmarks[key].get("pct")
                if pct is not None:
                    percentiles.append(pct)
        return float(np.mean(percentiles)) if percentiles else np.nan

    def extract_features(match):
        players = match["players"]
        radiant = [player for player in players if player.get("isRadiant", True)]
        dire = [player for player in players if not player.get("isRadiant", True)]

        duration = match.get("duration", 0) or 0
        dur_min = max(duration / 60.0, 0.01)
        radiant_score = safe(match.get("radiant_score", 0))
        dire_score = safe(match.get("dire_score", 0))
        total_kills = radiant_score + dire_score

        feats = {
            "match_id": match["match_id"],
            "duration": duration,
            "first_blood_time": safe(match.get("first_blood_time", 0)),
            "total_kills": total_kills,
            "duration_per_kill": duration / (total_kills + 1),
            "gold_per_min_mean": player_mean(players, "gold_per_min"),
            "xp_per_min_mean": player_mean(players, "xp_per_min"),
            "kda_mean": player_mean(players, "kda"),
            "last_hits_mean": player_mean(players, "last_hits"),
            "last_hits_per_min": player_mean(players, "last_hits") / dur_min,
            "denies_per_min": player_mean(players, "denies") / dur_min,
            "tower_damage_mean": player_mean(players, "tower_damage"),
            "damage_per_gold": float(
                np.mean(
                    [
                        safe(player.get("hero_damage", 0))
                        / max(safe(player.get("total_gold", 1)) or 1, 1)
                        for player in players
                    ]
                )
            ),
            "nw_diff": player_sum(radiant, "net_worth") - player_sum(dire, "net_worth"),
            "kda_diff": player_mean(radiant, "kda") - player_mean(dire, "kda"),
            "nw_spread": player_std(players, "net_worth"),
            "draft_len": len(match.get("picks_bans") or []),
        }

        for key in ["gold_per_min", "xp_per_min", "last_hits_per_min", "kills_per_min"]:
            feats[f"bench_{key}_mean"] = benchmark_mean(players, key)
        bench_values = [
            benchmark_mean(players, key)
            for key in [
                "gold_per_min",
                "xp_per_min",
                "last_hits_per_min",
                "kills_per_min",
                "tower_damage",
            ]
        ]
        valid_bench_values = [value for value in bench_values if not np.isnan(value)]
        feats["bench_all_mean"] = (
            float(np.mean(valid_bench_values)) if valid_bench_values else np.nan
        )

        for key in [
            "gold_per_min",
            "xp_per_min",
            "last_hits",
            "hero_damage",
            "tower_damage",
            "kda",
            "net_worth",
        ]:
            feats[f"{key}_team_mean_diff"] = player_mean(radiant, key) - player_mean(
                dire, key
            )
            feats[f"{key}_team_std_mean"] = 0.5 * (
                player_std(radiant, key) + player_std(dire, key)
            )

        feats["tower_rad_alive"] = popcount(match.get("tower_status_radiant"))
        feats["tower_dire_alive"] = popcount(match.get("tower_status_dire"))
        feats["tower_alive_diff"] = feats["tower_rad_alive"] - feats["tower_dire_alive"]
        feats["barracks_rad_alive"] = popcount(match.get("barracks_status_radiant"))
        feats["barracks_dire_alive"] = popcount(match.get("barracks_status_dire"))
        feats["barracks_alive_diff"] = (
            feats["barracks_rad_alive"] - feats["barracks_dire_alive"]
        )
        feats["kills_per_minute_game"] = total_kills / dur_min
        feats["n_aghs_shard"] = sum(
            safe(player.get("aghanims_shard", 0)) for player in players
        )
        feats["n_neutral_items"] = sum(
            1 for player in players if safe(player.get("item_neutral", 0))
        )
        ability_lens = [
            len(player.get("ability_upgrades_arr") or []) for player in players
        ]
        feats["ability_upgrades_mean_len"] = float(np.mean(ability_lens))
        feats["ability_upgrades_std_len"] = float(np.std(ability_lens))
        feats["n_leavers"] = sum(
            1 for player in players if safe(player.get("leaver_status", 0)) > 0
        )
        feats["n_abandons"] = sum(safe(player.get("abandons", 0)) for player in players)

        od_data = match.get("od_data") or {}
        start_time = match.get("start_time", 0) or 0
        feats["start_time"] = start_time
        feats["start_day"] = int(start_time // 86400)
        feats["start_hour"] = int((start_time // 3600) % 24)
        feats["patch"] = match.get("patch", 0)
        feats["cluster"] = match.get("cluster", 0)
        feats["region"] = (
            match.get("region", -1) if match.get("region") is not None else -1
        )
        feats["game_mode"] = match.get("game_mode", 0)
        feats["lobby_type"] = match.get("lobby_type", 0)
        feats["has_api"] = int(od_data.get("has_api", False))
        feats["has_parsed"] = int(od_data.get("has_parsed", False))
        feats["has_gcdata"] = int(od_data.get("has_gcdata", False))
        feats["match_seq_num"] = match.get("match_seq_num", 0)

        return feats

    train_df = pd.DataFrame([extract_features(match) for match in train_raw])
    train_df["tier"] = [match["tier"] for match in train_raw]
    test_df = pd.DataFrame([extract_features(match) for match in test_raw])

    shapes_df = pd.DataFrame(
        [
            {
                "dataset": "train_df",
                "rows": train_df.shape[0],
                "columns": train_df.shape[1],
            },
            {
                "dataset": "test_df",
                "rows": test_df.shape[0],
                "columns": test_df.shape[1],
            },
        ]
    )
    return shapes_df, test_df, train_df


@app.cell
def _(shapes_df):
    shapes_df
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Sanity check po ekstrakcji - powinienem mieć 2872 wiersze w train i 800 w test, z tą samą liczbą kolumn (tylko train ma dodatkowo `tier`).
    """)
    return


@app.cell
def _():
    M1_FEATURES = [
        "duration",
        "first_blood_time",
        "total_kills",
        "duration_per_kill",
        "gold_per_min_mean",
        "xp_per_min_mean",
        "kda_mean",
        "last_hits_mean",
        "last_hits_per_min",
        "denies_per_min",
        "tower_damage_mean",
        "damage_per_gold",
        "nw_diff",
        "kda_diff",
        "nw_spread",
        "bench_gold_per_min_mean",
        "bench_xp_per_min_mean",
        "bench_last_hits_per_min_mean",
        "bench_kills_per_min_mean",
        "bench_all_mean",
        "draft_len",
    ]

    EXTRA_GAMEPLAY_FEATURES = [
        "gold_per_min_team_mean_diff",
        "gold_per_min_team_std_mean",
        "xp_per_min_team_mean_diff",
        "xp_per_min_team_std_mean",
        "last_hits_team_mean_diff",
        "last_hits_team_std_mean",
        "hero_damage_team_mean_diff",
        "hero_damage_team_std_mean",
        "tower_damage_team_mean_diff",
        "tower_damage_team_std_mean",
        "kda_team_mean_diff",
        "kda_team_std_mean",
        "net_worth_team_mean_diff",
        "net_worth_team_std_mean",
        "tower_rad_alive",
        "tower_dire_alive",
        "tower_alive_diff",
        "barracks_rad_alive",
        "barracks_dire_alive",
        "barracks_alive_diff",
        "kills_per_minute_game",
        "n_aghs_shard",
        "n_neutral_items",
        "ability_upgrades_mean_len",
        "ability_upgrades_std_len",
        "n_leavers",
        "n_abandons",
    ]
    GAMEPLAY_FEATURES = M1_FEATURES + EXTRA_GAMEPLAY_FEATURES

    SAFE_META_FEATURES = [
        "patch",
        "cluster",
        "region",
        "game_mode",
        "lobby_type",
        "has_api",
        "has_parsed",
        "has_gcdata",
    ]

    TIME_FEATURES = [
        "start_time",
        "start_day",
        "start_hour",
        "match_id",
        "match_seq_num",
    ]

    FINAL_FEATURES = GAMEPLAY_FEATURES + SAFE_META_FEATURES + TIME_FEATURES
    return (
        EXTRA_GAMEPLAY_FEATURES,
        FINAL_FEATURES,
        GAMEPLAY_FEATURES,
        M1_FEATURES,
        SAFE_META_FEATURES,
        TIME_FEATURES,
    )


@app.cell
def _(
    EXTRA_GAMEPLAY_FEATURES,
    FINAL_FEATURES,
    GAMEPLAY_FEATURES,
    M1_FEATURES,
    SAFE_META_FEATURES,
    TIME_FEATURES,
    pd,
):
    feature_groups_summary = pd.DataFrame(
        [
            {"group": "M1_FEATURES", "n_features": len(M1_FEATURES)},
            {
                "group": "EXTRA_GAMEPLAY_FEATURES",
                "n_features": len(EXTRA_GAMEPLAY_FEATURES),
            },
            {"group": "GAMEPLAY_FEATURES", "n_features": len(GAMEPLAY_FEATURES)},
            {"group": "SAFE_META_FEATURES", "n_features": len(SAFE_META_FEATURES)},
            {"group": "TIME_FEATURES", "n_features": len(TIME_FEATURES)},
            {"group": "FINAL_FEATURES", "n_features": len(FINAL_FEATURES)},
        ]
    )
    return (feature_groups_summary,)


@app.cell
def _(feature_groups_summary):
    feature_groups_summary
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Mam 61 cech w finalnym zestawie, rozdzielonych na grupy. `M1_FEATURES` to cechy z pierwszego milestone, `EXTRA_GAMEPLAY_FEATURES` to nowości opisane wyżej (różnice drużynowe, spready, stan końcowy meczu, tempo). `SAFE_META_FEATURES` to metadane z większą liczbą powtórzeń (`patch`, `cluster`, `region`, `game_mode`, `lobby_type`...), a `TIME_FEATURES` to najbardziej ryzykowne cechy - czas i identyfikatory.

    Sam podział na `safe meta` i `time` to świadoma decyzja: chcę móc pokazać w sekcji 2, ile wyniku daje czysty gameplay, ile dokładają bezpieczniejsze metadane, a ile dopiero cechy ryzykowne typu `start_time` i `match_id`. Dzięki temu nie ukrywam pod dywanem tego, że duża część sygnału siedzi w sposobie zbierania danych.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 1.1 Eksploracja nowych cech

    Zanim przejdę do modeli, robię szybką diagnostykę cech: gdzie są braki, czy któraś cecha jest praktycznie stała, które najsilniej korelują z rangą i jak rozkładają się względem tieru.
    """)
    return


@app.cell
def _(FINAL_FEATURES, pd, train_df):
    missing_summary = (
        train_df[FINAL_FEATURES]
        .isna()
        .mean()
        .sort_values(ascending=False)
        .rename("missing_share")
        .to_frame()
    )
    missing_summary = missing_summary[missing_summary["missing_share"] > 0].round(3)

    low_variance_rows = []
    for _col in FINAL_FEATURES:
        counts = train_df[_col].value_counts(dropna=False, normalize=True)
        low_variance_rows.append(
            {
                "feature": _col,
                "n_unique": train_df[_col].nunique(dropna=False),
                "top_value_share": counts.iloc[0] if len(counts) else 0,
            }
        )
    low_variance_summary = (
        pd.DataFrame(low_variance_rows)
        .query("n_unique <= 1 or top_value_share >= 0.995")
        .sort_values(["n_unique", "top_value_share"], ascending=[True, False])
    )
    return low_variance_summary, missing_summary


@app.cell
def _(missing_summary):
    missing_summary
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Większość cech nie ma braków. Braki pojawiają się tylko w benchmarkach (`bench_*`), bo OpenDota nie liczy percentyla dla każdej kombinacji gracz-metryka.
    """)
    return


@app.cell
def _(low_variance_summary):
    low_variance_summary
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Sprawdzam też, czy żadna z cech nie jest praktycznie stała (top value share >= 99.5%). Jeśli jakaś by się tu pojawiła, lepiej ją wyrzucić, bo nic nie wnosi do modelu.
    """)
    return


@app.cell
def _(FINAL_FEATURES, tier_to_num, train_df):
    corr_source = train_df.assign(tier_num=train_df["tier"].map(tier_to_num))
    corr_with_tier = (
        corr_source[FINAL_FEATURES + ["tier_num"]]
        .corr(numeric_only=True)["tier_num"]
        .drop("tier_num")
        .sort_values(key=lambda s: s.abs(), ascending=False)
    )
    top_corr = corr_with_tier.head(25).round(3).rename("corr_with_tier").to_frame()
    return (top_corr,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Korelacja Pearsona z zakodowaną rangą (`tier_num`) - to szybki sygnał, które cechy w ogóle "ruszają się" z rangą. Korelacja jest liniowa, więc nie wyłapie wszystkiego, ale jako sanity check przed modelem wystarcza.
    """)
    return


@app.cell
def _(top_corr):
    top_corr
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    W top 25 widać miks: cechy gameplay (`last_hits_per_min`, `denies_per_min`, `ability_upgrades_mean_len`, benchmark percentyle), ale też metadane sesji (`start_day`, `match_id`, `match_seq_num`). To zgadza się z tym, co podejrzewałem w sekcji 0 - metadane czasu też niosą sygnał o randze, mimo że nie opisują samej gry.
    """)
    return


@app.cell
def _(plt, sns, top_corr):
    _fig, _ax = plt.subplots(figsize=(8, 8))
    _plot_df = top_corr.reset_index().rename(columns={"index": "feature"})
    sns.barplot(data=_plot_df, x="corr_with_tier", y="feature", ax=_ax)
    _ax.set_title("Top cechy według korelacji z zakodowanym tierem")
    _ax.set_xlabel("Pearson correlation with tier_num")
    _ax.set_ylabel("")
    plt.tight_layout()
    plt.gcf()
    return


@app.cell
def _(plt, sns, top_corr, train_df):
    _top_features = top_corr.head(15).index.tolist()
    _corr_matrix = train_df[_top_features].corr(numeric_only=True)
    _fig, _ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        _corr_matrix,
        cmap="viridis",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        ax=_ax,
    )
    _ax.set_title("Korelacje między top 15 cechami")
    _ax.set_xlabel("")
    _ax.set_ylabel("")
    plt.tight_layout()
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Wartości korelacji z tierem są raczej umiarkowane, więc żadna pojedyncza cecha nie wystarczy do dobrego modelu. Heatmapa top cech pokazuje też, że część zmiennych jest ze sobą powiązana: szczególnie cechy czasu/ID mogą opisywać ten sam efekt sesji zbierania danych. To jest kolejny argument, żeby nie interpretować ich jako niezależnych sygnałów gameplay, tylko jako powiązane proxy procesu zbierania danych. Drzewa boostingowe powinny sobie z takimi zależnościami radzić lepiej niż regresja logistyczna.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Cztery wybrane cechy gameplay (po jednej z każdej grupy) vs tier - chcę zobaczyć na boxplotach, czy między tierami widać monotoniczny trend, czy raczej szum.
    """)
    return


@app.cell
def _(TIER_ORDER, plt, sns, train_df):
    _fig, _axes = plt.subplots(2, 2, figsize=(14, 9))
    _features_to_plot = [
        ("last_hits_per_min", "Last hits per minute"),
        ("denies_per_min", "Denies per minute"),
        ("ability_upgrades_mean_len", "Ability upgrades mean length"),
        ("tower_alive_diff", "Tower alive diff"),
    ]
    for _i, (_col, _title) in enumerate(_features_to_plot):
        _ax = _axes[_i // 2, _i % 2]
        sns.boxplot(
            data=train_df, x="tier", y=_col, order=TIER_ORDER, ax=_ax, showfliers=False
        )
        _ax.set_title(_title)
        _ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Dla `last_hits_per_min` i `denies_per_min` widać dość czysty rosnący trend z rangą - mechanicznie wyższe tiery faktycznie lepiej "farmią". `ability_upgrades_mean_len` na niższych tierach jest mniej więcej taki sam i dopiero w 3 najwyższych spada i zawęża się rozrzut. `tower_alive_diff` ma bardzo podobny rozkład dla większości tierów, więc cecha jest słabo dyskryminująca.

    Łączna obserwacja: pojedyncze cechy gameplay mają sygnał, ale słaby. To dokładnie ten powód, dla którego model wyłącznie na gameplay osiąga ~30% accuracy i samo dokładanie kolejnych takich cech raczej nie wyciągnie wyniku znacznie wyżej.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Modele boostingowe i walidacja krzyżowa

    Najważniejsza część notebooka. Chcę odpowiedzieć na dwa pytania:

    1. **Skąd pochodzi wynik?** Z gameplay, czy z metadanych czasu/sesji? Robię to przez porównanie 6 zestawów cech (od `M1 baseline` po `gameplay + all meta`).
    2. **Który model jest najlepszy na danym zestawie cech?** Każdy testowany model trenuję na każdym zestawie cech, żeby porównanie było fair.

    W porównaniu są: regresja logistyczna, płytkie drzewo, LightGBM, XGBoost i CatBoost. Drzewo traktuję też jako model interpretacyjny - zobaczę na nim, które cechy najszybciej dzielą klasy. Wszystko w `StratifiedKFold(5, shuffle=True)`, z wynikiem jako `mean ± std`.
    """)
    return


@app.cell
def _(LabelEncoder, RANDOM_STATE, StratifiedKFold, accuracy_score, np, time):
    SKF = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    def evaluate_cv(estimator_factory, X, y, needs_numeric_y=False):
        fold_accs = []
        fit_times = []

        if needs_numeric_y:
            encoder = LabelEncoder()
            y_arr = encoder.fit_transform(y)
        else:
            y_arr = np.asarray(y)

        for train_idx, val_idx in SKF.split(X, y_arr):
            X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_tr, y_val = y_arr[train_idx], y_arr[val_idx]

            model = estimator_factory()
            t0 = time.time()
            model.fit(X_tr, y_tr)
            fit_times.append(time.time() - t0)
            preds = np.asarray(model.predict(X_val)).reshape(-1)
            fold_accs.append(accuracy_score(y_val, preds))

        return {
            "mean_acc": float(np.mean(fold_accs)),
            "std_acc": float(np.std(fold_accs)),
            "display": f"{np.mean(fold_accs):.4f} ± {np.std(fold_accs):.4f}",
            "fold_accs": [float(acc) for acc in fold_accs],
            "fit_time_mean": float(np.mean(fit_times)),
        }

    return (evaluate_cv,)


@app.cell
def _(
    DecisionTreeClassifier,
    FINAL_FEATURES,
    GAMEPLAY_FEATURES,
    LogisticRegression,
    M1_FEATURES,
    Pipeline,
    RANDOM_STATE,
    SAFE_META_FEATURES,
    SimpleImputer,
    StandardScaler,
    TIME_FEATURES,
    catboost,
    clone,
    evaluate_cv,
    lgb,
    pd,
    train_df,
    xgb,
):
    X_all = train_df
    y_str = train_df["tier"]

    def make_logreg():
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=4000, C=1.0)),
            ]
        )

    def make_tree():
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    DecisionTreeClassifier(
                        max_depth=4,
                        min_samples_leaf=35,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )

    def make_lgbm():
        return lgb.LGBMClassifier(
            objective="multiclass",
            num_class=8,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
            n_estimators=180,
            learning_rate=0.05,
            num_leaves=15,
            max_depth=4,
            min_child_samples=40,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
        )

    def make_xgboost():
        return xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=8,
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            eval_metric="mlogloss",
            n_estimators=180,
            learning_rate=0.05,
            max_depth=4,
            min_child_weight=20,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
        )

    def make_catboost():
        return catboost.CatBoostClassifier(
            loss_function="MultiClass",
            random_seed=RANDOM_STATE,
            verbose=0,
            allow_writing_files=False,
            iterations=180,
            learning_rate=0.05,
            depth=4,
            l2_leaf_reg=5.0,
        )

    feature_sets = {
        "M1 baseline features": M1_FEATURES,
        "selected gameplay": GAMEPLAY_FEATURES,
        "safe meta only": SAFE_META_FEATURES,
        "time/meta only": TIME_FEATURES,
        "selected gameplay + safe meta": GAMEPLAY_FEATURES + SAFE_META_FEATURES,
        "selected gameplay + all meta": FINAL_FEATURES,
    }

    all_feature_set_names = list(feature_sets.keys())
    model_specs = [
        ("LogReg", lambda: clone(make_logreg()), False, all_feature_set_names),
        ("DecisionTree", make_tree, False, all_feature_set_names),
        ("LightGBM", make_lgbm, True, all_feature_set_names),
        ("XGBoost", make_xgboost, True, all_feature_set_names),
        ("CatBoost", make_catboost, True, all_feature_set_names),
    ]

    rows = []
    for model_name, factory, numeric_y, allowed_sets in model_specs:
        for set_name in allowed_sets:
            features = feature_sets[set_name]
            result = evaluate_cv(
                factory, X_all[features], y_str, needs_numeric_y=numeric_y
            )
            rows.append(
                {
                    "model": model_name,
                    "feature_set": set_name,
                    "n_features": len(features),
                    **result,
                }
            )

    cv_results = pd.DataFrame(rows).sort_values("mean_acc", ascending=False)
    cv_results = cv_results.reset_index(drop=True)
    return X_all, cv_results, y_str


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Wyniki wszystkich konfiguracji posortowane malejąco po `mean_acc`:
    """)
    return


@app.cell
def _(cv_results):
    cv_results[["model", "feature_set", "n_features", "display", "fit_time_mean"]]
    return


@app.cell
def _(cv_results, plt, sns):
    _fig, _ax = plt.subplots(figsize=(11, 6.5))
    _plot_df = cv_results.sort_values("mean_acc", ascending=True)
    sns.barplot(data=_plot_df, y="feature_set", x="mean_acc", hue="model", ax=_ax)
    _ax.set_xlabel("5-fold CV accuracy")
    _ax.set_ylabel("")
    _ax.set_title("Porównanie modeli i zestawów cech")
    _ax.legend(loc="right")
    plt.tight_layout()
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Niezależnie od modelu duży skok pojawia się dopiero po dodaniu metadanych czasu/sesji. Sam `time/meta only` (czyli wyłącznie `start_time`, `match_id`, `match_seq_num`, `start_day`, `start_hour`, bez ani jednej cechy z meczu) daje wysoki wynik. To potwierdza wniosek z sekcji 0: większość sygnału siedzi w sposobie zebrania danych, nie w gameplay.

    Finalnie wybieram LightGBM, bo na najważniejszym zestawie `selected gameplay + all meta` daje najlepszy wynik.
    """)
    return


@app.cell(hide_code=True)
def _(cv_results, mo):
    _best = cv_results.iloc[0]
    _m1_row = cv_results[
        (cv_results["model"] == "LogReg")
        & (cv_results["feature_set"] == "M1 baseline features")
    ].iloc[0]
    _boosting_rows = cv_results[
        cv_results["model"].isin(["LightGBM", "XGBoost", "CatBoost"])
        & (cv_results["feature_set"] == "selected gameplay + all meta")
    ].sort_values("mean_acc", ascending=False)
    _best_boosting = _boosting_rows.iloc[0]
    _gameplay_row = cv_results[
        (cv_results["model"] == "LightGBM")
        & (cv_results["feature_set"] == "selected gameplay")
    ].iloc[0]
    mo.md(
        f"""
        **Liczbowe porównanie z M1 i wewnętrzne:**

        - M1 baseline (LogReg na cechach z M1) w 5-fold CV: **{_m1_row["display"]}**
        - LightGBM tylko na `selected gameplay` (rozszerzone cechy gameplay): **{_gameplay_row["display"]}**
        - Najlepszy boosting na `selected gameplay + all meta` ({_best_boosting["model"]}): **{_best_boosting["display"]}**
        - **Najlepsza konfiguracja w ogóle:** {_best["model"]} na `{_best["feature_set"]}`, wynik **{_best["display"]}**

        Przejście z LogReg+M1 na boosting+gameplay+meta daje skok rzędu kilkudziesięciu punktów procentowych. Co istotne, większość tego skoku nie pochodzi z dodania cech gameplay (z `M1` na `selected gameplay` różnica jest mała), tylko z dorzucenia metadanych.
        """
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.1 Interpretacja cech w modelach drzewiastych

    Płytkie drzewo decyzyjne (`max_depth=4`) traktuję jako model interpretacyjny. Jego accuracy nie jest najwyższe, ale ma tylko 4 poziomy splitów, więc widać po `feature_importance`, które zmienne najszybciej rozdzielają klasy.
    """)
    return


@app.cell
def _(
    DecisionTreeClassifier,
    FINAL_FEATURES,
    Pipeline,
    RANDOM_STATE,
    SimpleImputer,
    X_all,
    pd,
    y_str,
):
    tree_interpretation_model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                DecisionTreeClassifier(
                    max_depth=4,
                    min_samples_leaf=35,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    tree_interpretation_model.fit(X_all[FINAL_FEATURES], y_str)
    tree_feature_importance = (
        pd.DataFrame(
            {
                "feature": FINAL_FEATURES,
                "importance": tree_interpretation_model.named_steps[
                    "classifier"
                ].feature_importances_,
            }
        )
        .sort_values("importance", ascending=False)
        .query("importance > 0")
        .reset_index(drop=True)
    )
    return (tree_feature_importance,)


@app.cell
def _(tree_feature_importance):
    tree_feature_importance
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    W top splitach drzewa pojawia się mix: są tam zarówno cechy metadanych (`start_time`, `match_id`, `patch`), jak i cechy gameplay. Nawet model "interpretacyjny" o ograniczonej głębokości łapie się na sygnał z metadanych.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.2 Dobór hiperparametrów LightGBM

    Do tuningu używam Optuny z samplerem TPE z 30 trials
    """)
    return


@app.cell
def _(
    FINAL_FEATURES,
    RANDOM_STATE,
    X_all,
    evaluate_cv,
    lgb,
    optuna,
    pd,
    y_str,
):
    base_lgbm_params = {
        "objective": "multiclass",
        "num_class": 8,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "verbose": -1,
        "n_estimators": 180,
        "learning_rate": 0.05,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 40,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_lambda": 2.0,
    }

    RUN_OPTUNA = True
    N_TRIALS = 30
    TIMEOUT_SEC = 600
    best_lgbm_params = base_lgbm_params.copy()
    optuna_best_value = None
    optuna_trials = 0

    if RUN_OPTUNA:

        def objective(trial):
            trial_params = {
                **base_lgbm_params,
                "n_estimators": trial.suggest_int("n_estimators", 120, 450),
                "learning_rate": trial.suggest_float(
                    "learning_rate", 0.015, 0.09, log=True
                ),
                "num_leaves": trial.suggest_int("num_leaves", 7, 31),
                "max_depth": trial.suggest_int("max_depth", 3, 6),
                "min_child_samples": trial.suggest_int("min_child_samples", 25, 80),
                "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 8.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 3.0),
            }

            def factory():
                return lgb.LGBMClassifier(**trial_params)

            result = evaluate_cv(
                factory, X_all[FINAL_FEATURES], y_str, needs_numeric_y=True
            )
            return result["mean_acc"]

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        )
        study.optimize(
            objective,
            n_trials=N_TRIALS,
            timeout=TIMEOUT_SEC,
            show_progress_bar=False,
        )
        best_lgbm_params = {**best_lgbm_params, **study.best_params}
        optuna_best_value = study.best_value
        optuna_trials = len(study.trials)

    def _tuned_lgbm_factory():
        return lgb.LGBMClassifier(**best_lgbm_params)

    tuned_lgbm_cv = evaluate_cv(
        _tuned_lgbm_factory, X_all[FINAL_FEATURES], y_str, needs_numeric_y=True
    )

    tuning_status = pd.DataFrame(
        [
            {
                "run_optuna": RUN_OPTUNA,
                "n_trials": optuna_trials,
                "best_cv_acc_from_optuna": optuna_best_value,
                "tuned_cv": tuned_lgbm_cv["display"],
                "params_used_for_submission": "optuna"
                if RUN_OPTUNA
                else "base LightGBM params",
            }
        ]
    )
    best_params_df = pd.DataFrame(
        [{"param": key, "value": value} for key, value in best_lgbm_params.items()]
    )
    return best_lgbm_params, best_params_df, tuned_lgbm_cv, tuning_status


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Najlepsze parametry znalezione przez Optunę, których używam w finalnym submission.
    """)
    return


@app.cell
def _(best_params_df):
    best_params_df
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Status tuningu: ile prób Optuna zdążyła zrobić, jaki najlepszy wynik osiągnęła i jaki dokładnie wynik CV daje finalna konfiguracja. `tuned_cv` to liczba, która powinna być najbliższa rzeczywistemu wynikowi na leaderboardzie, jeśli model dobrze generalizuje.
    """)
    return


@app.cell
def _(tuning_status):
    tuning_status
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.3 Feature importance LightGBM (po tuningu)

    Patrzę na importance dokładnie tego modelu, który idzie do submission - LightGBM z parametrami po Optunie. Dzięki temu wiem, na czym faktycznie opiera się finalna predykcja, a nie na jakimś modelu pomocniczym.
    """)
    return


@app.cell
def _(FINAL_FEATURES, LabelEncoder, X_all, best_lgbm_params, lgb, pd, y_str):
    importance_encoder = LabelEncoder()
    y_num = importance_encoder.fit_transform(y_str)
    importance_model = lgb.LGBMClassifier(**best_lgbm_params)
    importance_model.fit(X_all[FINAL_FEATURES], y_num)

    feature_importance = (
        pd.DataFrame(
            {
                "feature": FINAL_FEATURES,
                "importance": importance_model.feature_importances_,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    top_feature_importance = feature_importance.head(25)
    return (top_feature_importance,)


@app.cell
def _(top_feature_importance):
    top_feature_importance
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `importance` w LightGBM domyślnie liczy się jako liczba splitów po danej cesze. Im większa wartość, tym częściej model dzieli dane po tej cesze w którymś z drzew.
    """)
    return


@app.cell
def _(plt, sns, top_feature_importance):
    _fig, _ax = plt.subplots(figsize=(8, 8))
    sns.barplot(data=top_feature_importance, x="importance", y="feature", ax=_ax)
    _ax.set_title("Top feature importances - LightGBM (po Optunie)")
    _ax.set_xlabel("Importance")
    _ax.set_ylabel("")
    plt.tight_layout()
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(mo, top_feature_importance):
    _top_names = set(top_feature_importance.head(10)["feature"])
    _time_features = {"start_time", "start_day", "match_id", "match_seq_num"}
    _time_in_top = sorted(_top_names & _time_features)
    mo.md(
        f"""
        W top 10 cech wg importance pojawiają się te cechy z grupy czasu/ID: **{", ".join(_time_in_top) if _time_in_top else "brak w top 10"}**. To kolejne potwierdzenie, że LightGBM intensywnie używa informacji o sesji zbierania danych.
        """
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.4 Confusion matrix na predykcjach out-of-fold

    Dla zbioru testowego nie znam prawdziwych rang, więc nie mogę policzyć confusion matrix po submission. Zamiast tego robię wersję out-of-fold: każdy rekord treningowy jest predykowany przez model trenowany na pozostałych foldach. Dzięki temu macierz pokazuje realne błędy walidacyjne, a nie wynik na danych widzianych podczas treningu.
    """)
    return


@app.cell
def _(
    FINAL_FEATURES,
    LabelEncoder,
    RANDOM_STATE,
    StratifiedKFold,
    TIER_ORDER,
    X_all,
    best_lgbm_params,
    lgb,
    np,
    pd,
    y_str,
):
    _encoder = LabelEncoder()
    _y_num = _encoder.fit_transform(y_str)
    _oof_pred_num = np.empty_like(_y_num)
    _skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    _X_final = X_all[FINAL_FEATURES]

    for _train_idx, _val_idx in _skf.split(_X_final, _y_num):
        _fold_model = lgb.LGBMClassifier(**best_lgbm_params)
        _fold_model.fit(_X_final.iloc[_train_idx], _y_num[_train_idx])
        _fold_pred = np.asarray(_fold_model.predict(_X_final.iloc[_val_idx])).reshape(
            -1
        )
        _oof_pred_num[_val_idx] = _fold_pred.astype(int)

    _oof_pred_labels = _encoder.inverse_transform(_oof_pred_num)
    _oof_true_labels = np.asarray(y_str)
    oof_accuracy = float((_oof_pred_labels == _oof_true_labels).mean())

    oof_confusion_matrix = pd.crosstab(
        pd.Categorical(_oof_true_labels, categories=TIER_ORDER, ordered=True),
        pd.Categorical(_oof_pred_labels, categories=TIER_ORDER, ordered=True),
        rownames=["actual"],
        colnames=["predicted"],
        dropna=False,
    )
    oof_confusion_matrix_normalized = (
        oof_confusion_matrix.div(oof_confusion_matrix.sum(axis=1), axis=0)
        .fillna(0)
        .round(3)
    )
    return oof_accuracy, oof_confusion_matrix, oof_confusion_matrix_normalized


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Surowe liczby: wiersz = prawdziwy tier, kolumna = predykcja modelu. Sumy wierszy nie są równe (klasy nie są idealnie zbalansowane), więc poniżej pokazuję jeszcze heatmapę znormalizowaną po wierszach, żeby pomyłki w mniej licznych tierach były porównywalne wizualnie.
    """)
    return


@app.cell
def _(oof_confusion_matrix):
    oof_confusion_matrix
    return


@app.cell
def _(oof_confusion_matrix_normalized, plt, sns):
    _fig, _ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        oof_confusion_matrix_normalized,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        vmin=0,
        vmax=1,
        linewidths=0.5,
        ax=_ax,
    )
    _ax.set_title("OOF confusion matrix - normalized by actual tier")
    _ax.set_xlabel("Predicted tier")
    _ax.set_ylabel("Actual tier")
    plt.tight_layout()
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(mo, oof_accuracy):
    mo.md(f"""
    OOF accuracy finalnego LightGBM po Optunie wynosi **{oof_accuracy:.4f}**. Najważniejsza rzecz w confusion matrix to przekątna: im ciemniej poza przekątną, tym częściej model myli daną rangę z inną. Jeżeli pomyłki skupiają się głównie między sąsiednimi tierami (np. `Crusader` z `Archon`), model zachowuje się sensowniej niż gdyby mylił skrajne klasy typu `Herald` z `Immortal`.
    """)
    return


@app.cell(hide_code=True)
def _(cv_results, mo, top_feature_importance):
    _time_row = cv_results[
        (cv_results["model"] == "LightGBM")
        & (cv_results["feature_set"] == "time/meta only")
    ].iloc[0]
    _final_row = cv_results[
        (cv_results["model"] == "LightGBM")
        & (cv_results["feature_set"] == "selected gameplay + all meta")
    ].iloc[0]
    _top_features = ", ".join(top_feature_importance.head(5)["feature"].tolist())
    mo.md(
        f"""
        ## 3. Skąd pochodzą dane?

        Treść zadania pyta wprost: czy wszystkie kolumny w danych opisują przebieg rozgrywki, czy któraś przechowuje informację o randze z zupełnie innego powodu? Z mojej analizy w sekcji 0 oraz porównania modeli w sekcji 2 odpowiedź jest jednoznaczna: **część kolumn nie opisuje gry, tylko sposób zebrania danych**.

        Dane pochodzą z API OpenDota i były pobierane partiami, w różnych sesjach, z priorytetyzacją różnych rang. Widać to w `start_datetime`: poszczególne tiery mają inne mediany dat i inne patche. Konsekwencja jest prosta - model, który dostanie do ręki `start_time`, `match_id` czy `match_seq_num`, może wnioskować o randze nie z gry, tylko z tego, *kiedy* ten mecz został wepchnięty do datasetu.

        **Twarde liczby z mojej walidacji:**

        - LightGBM tylko na `time/meta only` (sam `start_time`, `match_id`, `match_seq_num`, `start_day`, `start_hour`, bez ani jednej cechy z meczu): **{_time_row["display"]}**
        - LightGBM na `selected gameplay + all meta` (finalny zestaw): **{_final_row["display"]}**

        Same metadane czasu dają więc większość wyniku finalnego modelu. To nie jest sygnał o umiejętnościach graczy, tylko artefakt zbierania. Top cechy LightGBM z analizy importance: **{_top_features}**.

        """
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Predykcja i submission

    Trenuję finalny LightGBM z parametrami po Optunie na całym zbiorze treningowym i zapisuję predykcje na zbiorze testowym do `submission.csv`. Po drodze trzymam kilka asercji jako sanity check: 800 wierszy, brak NaN-ów, znane wartości tieru.
    """)
    return


@app.cell
def _(
    FINAL_FEATURES,
    LabelEncoder,
    TIER_ORDER,
    best_lgbm_params,
    lgb,
    np,
    pd,
    test_df,
    train_df,
):
    final_encoder = LabelEncoder()
    y_final = final_encoder.fit_transform(train_df["tier"])

    final_model = lgb.LGBMClassifier(**best_lgbm_params)
    final_model.fit(train_df[FINAL_FEATURES], y_final)

    test_pred_num = np.asarray(final_model.predict(test_df[FINAL_FEATURES])).reshape(-1)
    test_pred = final_encoder.inverse_transform(test_pred_num.astype(int))

    submission = pd.DataFrame(
        {
            "id": test_df["match_id"],
            "tier": test_pred,
        }
    )

    assert len(submission) == 800, (
        f"submission must have 800 rows, got {len(submission)}"
    )
    assert submission["tier"].isna().sum() == 0, "submission has NaN tiers"
    assert set(submission["tier"]).issubset(set(TIER_ORDER)), (
        f"unknown tiers: {set(submission['tier']) - set(TIER_ORDER)}"
    )

    submission.to_csv("submission.csv", index=False)
    return (submission,)


@app.cell
def _(submission):
    submission.head(10)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Pierwsze 10 wierszy submission - format zgodny z wymaganiem Kaggle (`id` jako `match_id`, `tier` jako string z `TIER_ORDER`).
    """)
    return


@app.cell
def _(Counter, TIER_ORDER, pd, submission):
    pred_distribution = (
        pd.Series(Counter(submission["tier"]))
        .reindex(TIER_ORDER)
        .fillna(0)
        .astype(int)
        .rename("predicted_count")
        .to_frame()
    )
    pred_distribution["share"] = (
        pred_distribution["predicted_count"]
        / pred_distribution["predicted_count"].sum()
    ).round(3)
    return (pred_distribution,)


@app.cell
def _(pred_distribution):
    pred_distribution
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Rozkład predykcji per tier - sanity check, czy model nie zwija się do przewidywania 1-2 klas. Wszystkie 8 tierów jest reprezentowanych, choć rozkład nie jest idealnie równomierny (klasy w treningu też nie były). Brak dramatycznych skoków, czyli model wygląda na sensownie wyważony.
    """)
    return


@app.cell(hide_code=True)
def _(cv_results, mo, tuned_lgbm_cv):
    _final_cv = cv_results[
        (cv_results["model"] == "LightGBM")
        & (cv_results["feature_set"] == "selected gameplay + all meta")
    ].iloc[0]
    mo.md(
        f"""
        ### Podsumowanie

        Finalny submission używa `FINAL_FEATURES` (gameplay + metadane sesji) i LightGBM z parametrami dobranymi przez Optunę. Przed tuningiem, w porównaniu modeli, wariant LightGBM na `FINAL_FEATURES` dawał **{_final_cv["display"]}**, a po dobraniu parametrów wynik CV dla finalnej konfiguracji to **{tuned_lgbm_cv["display"]}**.

        Większość przewagi nad M1 nie pochodzi z tego, że LightGBM lepiej rozumie gameplay, tylko z tego, że nauczył się rozpoznawać sesje zbierania danych po `start_time`, `match_id` i pokrewnych.
        """
    )
    return


if __name__ == "__main__":
    app.run()
