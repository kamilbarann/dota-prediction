import marimo

__generated_with = "0.22.5"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import warnings

    import lightgbm as lgb
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    import shap
    from sklearn.impute import SimpleImputer
    from sklearn.inspection import PartialDependenceDisplay, permutation_importance
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import StratifiedKFold, train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import LabelEncoder, StandardScaler

    warnings.filterwarnings("ignore", category=UserWarning)
    sns.set_theme(style="whitegrid")

    RANDOM_STATE = 42
    return (
        LabelEncoder,
        LogisticRegression,
        PartialDependenceDisplay,
        Pipeline,
        RANDOM_STATE,
        SimpleImputer,
        StandardScaler,
        StratifiedKFold,
        accuracy_score,
        json,
        lgb,
        mo,
        np,
        pd,
        permutation_importance,
        plt,
        shap,
        sns,
        train_test_split,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Milestone 3 - Wyjaśnialność i wnioski o zbiorze

    W M2 pokazałem, że większość wyniku LightGBM pochodzi z metadanych związanych z procesem zbierania danych (`start_time`, `match_id`, `match_seq_num`), a nie z przebiegu rozgrywki. W tym notebooku weryfikuję tę tezę za pomocą narzędzi XAI i odpowiadam na pytanie, który model podejmuje decyzje w sposób bardziej sensowny merytorycznie: M1, czyli regresja logistyczna oparta na cechach z gry, czy M2, czyli LightGBM wykorzystujący zarówno cechy z gry, jak i metadane.

    Struktura notebooka:

    - **1** - odtworzenie modeli M1 i M2
    - **2** - SHAP: wyjaśnienia globalne i lokalne dla obu modeli
    - **3** - Permutation Importance i PDP/ICE
    - **4** - porównanie M1 vs M2: który jest sensowniejszy?
    - **5** - raport wniosków
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Odtworzenie modeli M1 i M2

    Odtwarzam oba modele w jednym notebooku, aby porównać je za pomocą tych samych narzędzi. Przyjmuję przy tym następujące uproszczenia:

    - **Wspólna ekstrakcja cech z M2.** Cechy M1 obliczam funkcją `extract_features` z M2, a lista `M1_FEATURES` odtwarza zestaw użyty w pierwszym modelu. Jedyna drobna różnica dotyczy `bench_all_mean`: w M1 była to średnia ze wszystkich zebranych percentyli, natomiast tutaj jest to średnia ze średnich obliczonych osobno dla poszczególnych metryk. Obie wersje opisują bardzo podobną informację, dlatego nie oczekuję, aby ta różnica istotnie zmieniła wyjaśnienia.
    - **Stałe hiperparametry M2.** Zamiast ponownie uruchamiać Optunę, używam parametrów znalezionych w M2. Skraca to czas wykonania i zapewnia reprodukowalność, a analizowany model odpowiada finalnej konfiguracji użytej do przygotowania submission.
    - **Brak próbkowania przy obliczaniu SHAP.** `LinearExplainer` dla M1 i `TreeExplainer` dla M2 działają w tym przypadku wystarczająco szybko, dlatego wyjaśnienia globalne obliczam na całym zbiorze treningowym.

    Poprawność odtworzenia sprawdzam za pomocą 5-krotnej walidacji krzyżowej. Otrzymane wyniki powinny być zgodne z rezultatami raportowanymi w M1 i M2.
    """)
    return


@app.cell
def _(json):
    with open("competition_train.json") as f:
        train_raw = json.load(f)
    return (train_raw,)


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
    return


@app.cell
def _(np, pd, train_raw):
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
    return (train_df,)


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
        FINAL_FEATURES,
        GAMEPLAY_FEATURES,
        M1_FEATURES,
        SAFE_META_FEATURES,
        TIME_FEATURES,
    )


@app.cell
def _(FINAL_FEATURES, train_df):
    assert train_df.shape[0] == 2872, f"expected 2872 rows, got {train_df.shape[0]}"
    _missing = [c for c in FINAL_FEATURES if c not in train_df.columns]
    assert not _missing, f"missing feature columns: {_missing}"
    return


@app.cell
def _(LabelEncoder, RANDOM_STATE, StratifiedKFold, accuracy_score, np):
    SKF = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    def evaluate_cv(estimator_factory, X, y, needs_numeric_y=False):
        fold_accs = []

        if needs_numeric_y:
            encoder = LabelEncoder()
            y_arr = encoder.fit_transform(y)
        else:
            y_arr = np.asarray(y)

        for train_idx, val_idx in SKF.split(X, y_arr):
            X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_tr, y_val = y_arr[train_idx], y_arr[val_idx]

            model = estimator_factory()
            model.fit(X_tr, y_tr)
            preds = np.asarray(model.predict(X_val)).reshape(-1)
            fold_accs.append(accuracy_score(y_val, preds))

        return {
            "mean_acc": float(np.mean(fold_accs)),
            "std_acc": float(np.std(fold_accs)),
            "display": f"{np.mean(fold_accs):.4f} ± {np.std(fold_accs):.4f}",
        }

    return (evaluate_cv,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 1.1 Model M1 - regresja logistyczna na cechach gameplay

    Używam tego samego pipeline'u co w M1: uzupełniania braków medianą, standaryzacji i regresji logistycznej. Model korzysta z 21 cech opisujących rozgrywkę i nie otrzymuje żadnych metadanych sesji zbierania.
    """)
    return


@app.cell
def _(
    LogisticRegression,
    M1_FEATURES,
    Pipeline,
    SimpleImputer,
    StandardScaler,
    evaluate_cv,
    train_df,
):
    def make_m1_model():
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=4000, C=1.0)),
            ]
        )

    X_m1 = train_df[M1_FEATURES]
    y_tier = train_df["tier"]

    m1_cv = evaluate_cv(make_m1_model, X_m1, y_tier)

    m1_model = make_m1_model()
    m1_model.fit(X_m1, y_tier)
    return X_m1, m1_cv, m1_model, y_tier


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 1.2 Model M2 - LightGBM po tuningu Optuną

    Korzystam z parametrów znalezionych przez Optunę w M2 (tabela `best_params_df`, 30 prób, najlepsze CV: 0.7350). Dzięki temu analizuję tę samą konfigurację modelu, która posłużyła do wygenerowania finalnego submission w M2.
    """)
    return


@app.cell
def _(RANDOM_STATE):
    # Parametry z tuningu Optuny w M2 (best_params_df, 30 triali, best CV 0.7350).
    M2_LGBM_PARAMS = {
        "objective": "multiclass",
        "num_class": 8,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "verbose": -1,
        "n_estimators": 226,
        "learning_rate": 0.03892542123168803,
        "num_leaves": 10,
        "max_depth": 4,
        "min_child_samples": 30,
        "subsample": 0.8672552954718422,
        "colsample_bytree": 0.7740558777108506,
        "reg_lambda": 4.6984730868647215,
        "reg_alpha": 1.2940877575244654,
    }
    return (M2_LGBM_PARAMS,)


@app.cell
def _(
    FINAL_FEATURES,
    LabelEncoder,
    M2_LGBM_PARAMS,
    evaluate_cv,
    lgb,
    train_df,
    y_tier,
):
    def make_m2_model():
        return lgb.LGBMClassifier(**M2_LGBM_PARAMS)

    X_m2 = train_df[FINAL_FEATURES]

    m2_cv = evaluate_cv(make_m2_model, X_m2, y_tier, needs_numeric_y=True)

    m2_label_encoder = LabelEncoder()
    y_tier_num = m2_label_encoder.fit_transform(y_tier)

    m2_model = make_m2_model()
    m2_model.fit(X_m2, y_tier_num)
    return X_m2, m2_cv, m2_label_encoder, m2_model


@app.cell
def _(FINAL_FEATURES, M1_FEATURES, m1_cv, m2_cv, pd):
    reproduced_models_summary = pd.DataFrame(
        [
            {
                "model": "M1: LogisticRegression",
                "features": "gameplay (M1)",
                "n_features": len(M1_FEATURES),
                "cv_accuracy (5-fold)": m1_cv["display"],
            },
            {
                "model": "M2: LightGBM (Optuna params)",
                "features": "gameplay + meta + time",
                "n_features": len(FINAL_FEATURES),
                "cv_accuracy (5-fold)": m2_cv["display"],
            },
        ]
    )
    reproduced_models_summary
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Wyniki walidacji krzyżowej obu odtworzonych modeli są zgodne z rezultatami raportowanymi w M1 i M2. Oznacza to, że do dalszej analizy XAI trafiają modele równoważne wersjom z poprzednich etapów.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. SHAP - wyjaśnienia globalne i lokalne

    SHAP przypisuje każdej cesze wkład w konkretną predykcję na podstawie wartości Shapleya z teorii gier. Kluczową własnością tej metody jest **addytywność**: suma wkładów wszystkich cech oraz wartości bazowej daje wynik modelu dla danego meczu. Dzięki temu wykres waterfall pokazuje, które cechy podniosły, a które obniżyły wynik wybranej klasy.

    Szczegóły techniczne dla moich modeli:

    - **M1 (LogisticRegression):** używam `LinearExplainer` na cechach po imputacji i standaryzacji. Dla modelu liniowego wartości SHAP są obliczane dokładnie, a wartości cech widoczne na wykresach są wyrażone w jednostkach odchylenia standardowego.
    - **M2 (LightGBM):** używam `TreeExplainer`, czyli szybkiego i dokładnego algorytmu dla modeli drzewiastych w wariancie path-dependent.
    - Oba modele przewidują osiem klas, dlatego SHAP zwraca osobny zestaw wartości dla każdej klasy, w skali surowego wyniku modelu (log-odds). W analizie globalnej obliczam średnie |SHAP| po wszystkich meczach i klasach, natomiast w analizie lokalnej pokazuję wyjaśnienie klasy przewidzianej przez dany model.
    """)
    return


@app.cell
def _(M1_FEATURES, X_m1, m1_model, shap):
    _X_m1_scaled = m1_model[:-1].transform(X_m1)
    m1_explainer = shap.LinearExplainer(
        m1_model.named_steps["classifier"],
        shap.maskers.Independent(_X_m1_scaled, max_samples=_X_m1_scaled.shape[0]),
    )
    m1_shap_values = m1_explainer(_X_m1_scaled)
    m1_shap_values.feature_names = list(M1_FEATURES)
    m1_class_names = list(m1_model.named_steps["classifier"].classes_)
    return m1_class_names, m1_shap_values


@app.cell
def _(X_m2, m2_label_encoder, m2_model, shap):
    m2_explainer = shap.TreeExplainer(m2_model)
    m2_shap_values = m2_explainer(X_m2)
    m2_class_names = list(m2_label_encoder.classes_)
    return m2_class_names, m2_shap_values


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.1 Wyjaśnienia globalne - ranking ważności cech

    Ranking przedstawia średnie |SHAP| obliczone po wszystkich meczach i ośmiu klasach. Cechy koloruję zgodnie z grupami użytymi w M2 (**gameplay**, **safe meta** oraz **time/id**), aby od razu było widać, czy model opiera się na przebiegu rozgrywki, czy na metadanych związanych ze sposobem zebrania danych.
    """)
    return


@app.cell
def _(SAFE_META_FEATURES, TIME_FEATURES, np, pd):
    def feature_group(feature):
        if feature in TIME_FEATURES:
            return "time/id"
        if feature in SAFE_META_FEATURES:
            return "safe meta"
        return "gameplay"

    def global_shap_ranking(shap_values):
        mean_abs = np.abs(np.asarray(shap_values.values)).mean(axis=(0, 2))
        return (
            pd.DataFrame(
                {
                    "feature": shap_values.feature_names,
                    "mean_abs_shap": mean_abs,
                }
            )
            .assign(group=lambda df: df["feature"].map(feature_group))
            .sort_values("mean_abs_shap", ascending=False)
            .reset_index(drop=True)
        )

    return feature_group, global_shap_ranking


@app.cell
def _(global_shap_ranking, m1_shap_values, m2_shap_values):
    m1_shap_ranking = global_shap_ranking(m1_shap_values)
    m2_shap_ranking = global_shap_ranking(m2_shap_values)
    return m1_shap_ranking, m2_shap_ranking


@app.cell
def _(m1_shap_ranking, m2_shap_ranking, plt, sns):
    _palette = {"gameplay": "#4c72b0", "safe meta": "#dd8452", "time/id": "#c44e52"}
    _fig, _axes = plt.subplots(1, 2, figsize=(15, 7))
    for _ax, _ranking, _title in [
        (_axes[0], m1_shap_ranking.head(15), "M1: LogisticRegression"),
        (_axes[1], m2_shap_ranking.head(15), "M2: LightGBM"),
    ]:
        sns.barplot(
            data=_ranking,
            x="mean_abs_shap",
            y="feature",
            hue="group",
            palette=_palette,
            ax=_ax,
        )
        _ax.set_title(_title)
        _ax.set_xlabel("mean |SHAP| (po meczach i klasach)")
        _ax.set_ylabel("")
        _ax.legend(title="grupa cech", loc="lower right")
    plt.tight_layout()
    plt.gcf()
    return


@app.cell
def _(m2_shap_ranking):
    m2_shap_ranking.head(10)
    return


@app.cell
def _(m1_shap_ranking):
    m1_shap_ranking.head(10)
    return


@app.cell
def _(m2_shap_ranking, pd):
    shap_group_share = (
        m2_shap_ranking.groupby("group")["mean_abs_shap"]
        .sum()
        .pipe(lambda s: pd.DataFrame({"total_mean_abs_shap": s, "share": s / s.sum()}))
        .round(4)
        .sort_values("share", ascending=False)
    )
    shap_group_share
    return (shap_group_share,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Rankingi globalne pokazują dwie wyraźnie różne strategie:

    - **M1** korzysta wyłącznie z cech opisujących rozgrywkę, ponieważ innych cech nie otrzymał. Na szczycie rankingu znajdują się benchmark GPM, last hits na minutę, długość meczu i benchmark XPM, czyli głównie miary tempa farmy oraz przebiegu meczu. Są to sygnały, które można sensownie powiązać z poziomem umiejętności graczy.
    - **M2** na trzech pierwszych miejscach ma `match_id`, `start_time` i `match_seq_num`. Są to cechy z grupy time/id, które nie opisują samej rozgrywki. Najważniejszą cechą modelu jest `match_id`, a pierwsza cecha gameplay (`last_hits_per_min`) pojawia się dopiero na piątym miejscu i ma średnie |SHAP| około czterokrotnie mniejsze.

    Tabela udziałów grup doprecyzowuje skalę tego zjawiska: około 50% sumy średnich |SHAP| w M2 przypada na cechy time/id, a kolejne 10% na safe meta. Łącznie metadane stanowią więc około 60% zagregowanej masy |SHAP|. Nie jest to dosłowny „procent decyzji”, ale wyraźnie pokazuje, że metadane dominują w globalnych wyjaśnieniach modelu.

    Część rankingu M2 dotycząca rozgrywki (`last_hits_per_min`, `denies_per_min`, benchmarki farmy i `duration`) częściowo pokrywa się z rankingiem M1. Gdy M2 korzysta z informacji gameplayowych, wybiera zatem podobne sygnały jak prostszy model.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Beeswarm dla klasy Immortal

    Beeswarm pokazuje nie tylko siłę, ale również **kierunek** wpływu cech. Każdy punkt odpowiada jednemu meczowi, położenie na osi X oznacza wkład SHAP do wyniku klasy Immortal, a kolor przedstawia wartość cechy: czerwoną dla wysokich i niebieską dla niskich wartości. W przypadku M1 wartości cech są standaryzowane.
    """)
    return


@app.cell
def _(m1_class_names, m1_shap_values, plt, shap):
    _k = m1_class_names.index("Immortal")
    plt.figure()
    shap.plots.beeswarm(m1_shap_values[:, :, _k], max_display=12, show=False)
    _fig = plt.gcf()
    _fig.set_size_inches(9, 6)
    _fig.suptitle("M1 (LogReg) - SHAP beeswarm, klasa Immortal", fontsize=12)
    plt.tight_layout()
    plt.gcf()
    return


@app.cell
def _(m2_class_names, m2_shap_values, plt, shap):
    _k = m2_class_names.index("Immortal")
    plt.figure()
    shap.plots.beeswarm(m2_shap_values[:, :, _k], max_display=12, show=False)
    _fig = plt.gcf()
    _fig.set_size_inches(9, 6)
    _fig.suptitle("M2 (LightGBM) - SHAP beeswarm, klasa Immortal", fontsize=12)
    plt.tight_layout()
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Dla klasy Immortal kontrast jest jeszcze wyraźniejszy niż w rankingu zagregowanym po wszystkich klasach:

    - **M1:** największe wkłady mają `bench_gold_per_min_mean` i `last_hits_per_min`. Wysokie wartości obu cech przesuwają wynik w stronę klasy Immortal, co jest zgodne z intuicją: lepsze benchmarki farmy i więcej last hitów na minutę powinny częściej występować w meczach graczy o wysokiej randze. Wyższa wartość `duration` działa w przeciwnym kierunku, więc model łączy klasę Immortal raczej z krótszymi meczami; jest to interpretacja modelu, a nie dowód związku przyczynowego.
    - **M2:** pięć najważniejszych cech dla klasy Immortal to `patch`, `start_time`, `match_id`, `start_day` i `has_gcdata`. Najwyżej sklasyfikowana cecha gameplay, `last_hits_per_min`, ma znacznie mniejszy wkład niż `patch`. Oznacza to, że przy rozpoznawaniu klasy Immortal model w dużej mierze wykorzystuje informację o czasie i sposobie pobrania meczu, a dopiero w dalszej kolejności jego przebieg.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.2 Wyjaśnienia lokalne - 3 mecze z różnych rang

    Wybieram po jednym meczu z niskiej (Herald), środkowej (Legend) i najwyższej (Immortal) rangi. Aby wybór był reprodukowalny, biorę pierwszy mecz danej rangi w zbiorze treningowym. Dla każdego przykładu pokazuję wykres waterfall dla **obu modeli** i dla klasy przewidzianej przez dany model. Pozwala to porównać argumenty, na których modele oparły decyzję dla tego samego meczu.
    """)
    return


@app.cell
def _(X_m1, X_m2, m1_model, m2_label_encoder, m2_model, pd, train_df):
    _example_tiers = ["Herald", "Legend", "Immortal"]
    example_rows = [
        int(train_df.index[train_df["tier"] == _tier][0]) for _tier in _example_tiers
    ]

    _m1_preds = m1_model.predict(X_m1.iloc[example_rows])
    _m2_preds = m2_label_encoder.inverse_transform(
        m2_model.predict(X_m2.iloc[example_rows]).astype(int)
    )

    local_examples_summary = pd.DataFrame(
        {
            "row": example_rows,
            "match_id": train_df.loc[example_rows, "match_id"].values,
            "true_tier": train_df.loc[example_rows, "tier"].values,
            "m1_pred": _m1_preds,
            "m2_pred": _m2_preds,
        }
    )
    local_examples_summary
    return (example_rows,)


@app.cell
def _(plt, shap):
    def shap_waterfall_figure(shap_values_all, row, class_idx, title, max_display=12):
        plt.figure()
        shap.plots.waterfall(
            shap_values_all[row, :, class_idx], max_display=max_display, show=False
        )
        fig = plt.gcf()
        fig.set_size_inches(9, 5.5)
        fig.suptitle(title, fontsize=11)
        fig.tight_layout()
        return fig

    return (shap_waterfall_figure,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Mecz 1 - prawdziwa ranga: Herald
    """)
    return


@app.cell
def _(
    X_m1,
    example_rows,
    m1_class_names,
    m1_model,
    m1_shap_values,
    shap_waterfall_figure,
    train_df,
):
    _row = example_rows[0]
    _pred = m1_model.predict(X_m1.iloc[[_row]])[0]
    shap_waterfall_figure(
        m1_shap_values,
        _row,
        m1_class_names.index(_pred),
        f"M1 | mecz {train_df.loc[_row, 'match_id']} | "
        f"true: {train_df.loc[_row, 'tier']} | pred: {_pred}",
    )
    return


@app.cell
def _(
    X_m2,
    example_rows,
    m2_label_encoder,
    m2_model,
    m2_shap_values,
    shap_waterfall_figure,
    train_df,
):
    _row = example_rows[0]
    _pred_num = int(m2_model.predict(X_m2.iloc[[_row]])[0])
    shap_waterfall_figure(
        m2_shap_values,
        _row,
        _pred_num,
        f"M2 | mecz {train_df.loc[_row, 'match_id']} | "
        f"true: {train_df.loc[_row, 'tier']} | "
        f"pred: {m2_label_encoder.classes_[_pred_num]}",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Mecz 2 - prawdziwa ranga: Legend
    """)
    return


@app.cell
def _(
    X_m1,
    example_rows,
    m1_class_names,
    m1_model,
    m1_shap_values,
    shap_waterfall_figure,
    train_df,
):
    _row = example_rows[1]
    _pred = m1_model.predict(X_m1.iloc[[_row]])[0]
    shap_waterfall_figure(
        m1_shap_values,
        _row,
        m1_class_names.index(_pred),
        f"M1 | mecz {train_df.loc[_row, 'match_id']} | "
        f"true: {train_df.loc[_row, 'tier']} | pred: {_pred}",
    )
    return


@app.cell
def _(
    X_m2,
    example_rows,
    m2_label_encoder,
    m2_model,
    m2_shap_values,
    shap_waterfall_figure,
    train_df,
):
    _row = example_rows[1]
    _pred_num = int(m2_model.predict(X_m2.iloc[[_row]])[0])
    shap_waterfall_figure(
        m2_shap_values,
        _row,
        _pred_num,
        f"M2 | mecz {train_df.loc[_row, 'match_id']} | "
        f"true: {train_df.loc[_row, 'tier']} | "
        f"pred: {m2_label_encoder.classes_[_pred_num]}",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Mecz 3 - prawdziwa ranga: Immortal
    """)
    return


@app.cell
def _(
    X_m1,
    example_rows,
    m1_class_names,
    m1_model,
    m1_shap_values,
    shap_waterfall_figure,
    train_df,
):
    _row = example_rows[2]
    _pred = m1_model.predict(X_m1.iloc[[_row]])[0]
    shap_waterfall_figure(
        m1_shap_values,
        _row,
        m1_class_names.index(_pred),
        f"M1 | mecz {train_df.loc[_row, 'match_id']} | "
        f"true: {train_df.loc[_row, 'tier']} | pred: {_pred}",
    )
    return


@app.cell
def _(
    X_m2,
    example_rows,
    m2_label_encoder,
    m2_model,
    m2_shap_values,
    shap_waterfall_figure,
    train_df,
):
    _row = example_rows[2]
    _pred_num = int(m2_model.predict(X_m2.iloc[[_row]])[0])
    shap_waterfall_figure(
        m2_shap_values,
        _row,
        _pred_num,
        f"M2 | mecz {train_df.loc[_row, 'match_id']} | "
        f"true: {train_df.loc[_row, 'tier']} | "
        f"pred: {m2_label_encoder.classes_[_pred_num]}",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    W tych trzech przykładach M2 za każdym razem przewiduje właściwą rangę, natomiast M1 popełnia błąd. Wykresy waterfall pokazują jednak, z czego wynikają te decyzje:

    - **Mecz 1 (Herald):** M1 przewidział Crusader, czyli pomylił się o dwa poziomy, opierając wynik głównie na XPM, GPM i benchmarkach. M2 poprawnie przewidział Herald. Największy dodatni wkład ma `match_id` (+2.81), a wśród pięciu najsilniejszych cech znajdują się również `match_seq_num` i `start_time`. Jednocześnie model wykorzystuje także cechy gameplay, między innymi `denies_per_min` i `kda_mean`.
    - **Mecz 2 (Legend):** M1 przewidział Immortal, czyli rangę wyższą o trzy poziomy. Do tej decyzji prowadzi przede wszystkim kombinacja benchmarku GPM, średniego GPM, długości draftu i KDA. M2 poprawnie przewidział Legend, a pięć największych dodatnich wkładów pochodzi z metadanych: `start_hour`, `patch`, `start_time`, `start_day` i `match_seq_num`. Cechy gameplay pojawiają się dopiero dalej.
    - **Mecz 3 (Immortal):** M1 przewidział Divine, a więc pomylił się o jeden poziom. Najsilniej działały tu długość meczu, benchmark XPM oraz tempo farmy. M2 poprawnie przewidział Immortal głównie dzięki `patch` (+3.49), `start_time` (+1.58) i `match_id` (+1.43); wkłady cech gameplay są przy nich niewielkie.

    Przykłady pokazują spójny kontrast. M1 podejmuje decyzje na podstawie cech z gry, ale nie zawsze są one trafne - błąd wynosi od jednego do trzech poziomów rangi. M2 jest w tych przypadkach bezbłędny, lecz jego najsilniejsze argumenty najczęściej opisują rekord i moment jego zebrania, a nie przebieg meczu.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.3 Dependence plots

    Porównuję zależność wartości SHAP od wartości dwóch kontrastowych cech modelu M2 dla klasy Immortal: `start_time`, czyli metadanej związanej z czasem zebrania meczu, oraz `last_hits_per_min`, czyli cechy opisującej rozgrywkę. Jeśli `start_time` pełni funkcję proxy dla partii zbierania danych, zależność powinna mieć wyraźnie progowy charakter zamiast zmieniać się płynnie.
    """)
    return


@app.cell
def _(m2_class_names, m2_shap_values, plt, shap):
    _k = m2_class_names.index("Immortal")
    plt.figure()
    shap.plots.scatter(
        m2_shap_values[:, "start_time", _k],
        color=m2_shap_values[:, "start_time", _k],
        show=False,
    )
    _fig = plt.gcf()
    _fig.set_size_inches(9, 5)
    _fig.suptitle("M2 - SHAP vs start_time (klasa Immortal)", fontsize=12)
    plt.tight_layout()
    plt.gcf()
    return


@app.cell
def _(m2_class_names, m2_shap_values, plt, shap):
    _k = m2_class_names.index("Immortal")
    plt.figure()
    shap.plots.scatter(
        m2_shap_values[:, "last_hits_per_min", _k],
        color=m2_shap_values[:, "last_hits_per_min", _k],
        show=False,
    )
    _fig = plt.gcf()
    _fig.set_size_inches(9, 5)
    _fig.suptitle("M2 - SHAP vs last_hits_per_min (klasa Immortal)", fontsize=12)
    plt.tight_layout()
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Dependence plots potwierdzają charakter obu typów cech:

    - **`start_time`:** obserwacje tworzą dwa odległe skupiska odpowiadające różnym oknom czasowym, a wartości SHAP w obrębie tych skupisk układają się na kilku wyraźnych poziomach. Taki progowy wzorzec jest typowy dla podziałów w drzewach i wskazuje, że model wykorzystuje czas jako znacznik partii danych. Zróżnicowanie wartości SHAP przy podobnym `start_time` wynika również z interakcji z pozostałymi cechami.
    - **`last_hits_per_min`:** zależność także jest schodkowa, co jest naturalne dla LightGBM, ale skala wkładów jest znacznie mniejsza. Cecha rozróżnia niskie i wysokie tempo farmy, jednak ma dużo słabszy wpływ na wynik klasy Immortal niż metadane czasowe.

    ### Podsumowanie sekcji SHAP

    **Czy rankingi ważnych cech w M1 i M2 się pokrywają?** Tylko częściowo. Gameplayowa część rankingu M2 obejmuje podobne sygnały jak ranking M1, przede wszystkim tempo farmy, benchmarki i denies. Górę rankingu M2 zajmują jednak cechy, których M1 nie widział: `match_id`, `start_time`, `match_seq_num` i `patch`.

    **Czy któryś model polega na cechach, które nie powinny być predykcyjne?** Tak  M2. Gdyby mecze były zbierane niezależnie od rangi, `match_id` i `start_time` nie powinny dostarczać informacji o klasie. W analizowanym zbiorze metadane odpowiadają jednak za około 60% sumy średnich |SHAP|, a w wyjaśnieniach lokalnych często zajmują pierwsze miejsca. SHAP wspiera zatem hipotezę z M2: przewaga numeryczna modelu wynika w dużej mierze z rozpoznawania sposobu i czasu zebrania danych, a nie wyłącznie z lepszego wykorzystania informacji o grze.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Druga metoda wyjaśnialności: permutation importance + PDP/ICE

    **Dlaczego ta metoda?** SHAP pokazał, że M2 przypisuje metadanym dużą część wkładu w predykcje. Permutation importance ocenia ten problem z innej strony: losowo tasuję pojedynczą kolumnę lub całą grupę kolumn, niszcząc jej związek z etykietą, a następnie mierzę spadek accuracy. Pozwala to odpowiedzieć na pytanie, jak bardzo jakość predykcji tego konkretnego modelu zależy od danej informacji. Jest to również użyteczna kontrola dla ważności LightGBM raportowanej w M2 na podstawie liczby splitów, która może preferować cechy o wielu unikalnych wartościach, takie jak `match_id`.

    **PDP/ICE** uzupełnia analizę o *kształt* zależności. PDP pokazuje średnią predykcję modelu po ustawieniu wybranej cechy na kolejne wartości siatki, natomiast ICE przedstawia taką samą zależność dla pojedynczych meczów. Dla modelu liniowego oczekuję gładkich krzywych, a dla modelu drzewiastego zależności mogą być schodkowe. W przypadku `start_time` szczególnie interesuje mnie to, czy występuje jeden dominujący próg związany z oknem zbierania danych.

    **Uproszczenia i decyzje metodyczne w tej sekcji:**

    - Nie ograniczam analizy do top-N cech i nie stosuję dyskretyzacji, ponieważ wybrane metody dobrze skalują się do 61 zmiennych i obsługują cechy ciągłe.
    - Permutation importance obliczam na **odłożonym, stratyfikowanym zbiorze walidacyjnym** obejmującym 20% obserwacji. Modele są trenowane na pozostałych 80%, dzięki czemu ważności odnoszą się do generalizacji, a nie do dopasowania na danych treningowych.
    - Przy tasowaniu **grup cech** stosuję jedną wspólną permutację wierszy dla całej grupy. Zachowuje to zależności wewnątrz grupy, ale zrywa jej powiązanie z etykietą i pozostałymi cechami. Jest to istotne dla silnie skorelowanych zmiennych, takich jak `start_time`, `match_id` i `match_seq_num`, które przy tasowaniu pojedynczo mogą częściowo zastępować się nawzajem.
    - Linie ICE rysuję dla losowej podpróbki 150 meczów, aby zachować czytelność, natomiast PDP jest obliczane na pełnym zbiorze. PDP/ICE wyznaczam dla modeli z sekcji 1. W przypadku silnie skorelowanych metadanych czasowych wykres PDP należy interpretować ostrożnie, ponieważ zmiana jednej cechy przy pozostawieniu pozostałych bez zmian może tworzyć kombinacje rzadkie lub nieobecne w danych. Wykres opisuje reakcję modelu, a nie zależność przyczynową.
    """)
    return


@app.cell
def _(RANDOM_STATE, train_df, train_test_split):
    perm_train_idx, perm_val_idx = train_test_split(
        train_df.index.to_numpy(),
        test_size=0.2,
        stratify=train_df["tier"],
        random_state=RANDOM_STATE,
    )
    return perm_train_idx, perm_val_idx


@app.cell
def _(
    LogisticRegression,
    M2_LGBM_PARAMS,
    Pipeline,
    SimpleImputer,
    StandardScaler,
    X_m1,
    X_m2,
    accuracy_score,
    lgb,
    m2_label_encoder,
    pd,
    perm_train_idx,
    perm_val_idx,
    y_tier,
):
    m1_perm_model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=4000, C=1.0)),
        ]
    )
    m1_perm_model.fit(X_m1.loc[perm_train_idx], y_tier.loc[perm_train_idx])
    _m1_val_acc = accuracy_score(
        y_tier.loc[perm_val_idx], m1_perm_model.predict(X_m1.loc[perm_val_idx])
    )

    y_tier_num_series = pd.Series(m2_label_encoder.transform(y_tier), index=y_tier.index)
    m2_perm_model = lgb.LGBMClassifier(**M2_LGBM_PARAMS)
    m2_perm_model.fit(X_m2.loc[perm_train_idx], y_tier_num_series.loc[perm_train_idx])
    _m2_val_acc = accuracy_score(
        y_tier_num_series.loc[perm_val_idx],
        m2_perm_model.predict(X_m2.loc[perm_val_idx]),
    )

    pd.DataFrame(
        [
            {
                "model": "M1 (trening na 80%)",
                "val_accuracy_20pct": round(float(_m1_val_acc), 4),
            },
            {
                "model": "M2 (trening na 80%)",
                "val_accuracy_20pct": round(float(_m2_val_acc), 4),
            },
        ]
    )
    return m1_perm_model, m2_perm_model, y_tier_num_series


@app.cell
def _(
    RANDOM_STATE,
    X_m1,
    X_m2,
    feature_group,
    m1_perm_model,
    m2_perm_model,
    pd,
    perm_val_idx,
    permutation_importance,
    y_tier,
    y_tier_num_series,
):
    def _perm_ranking(model, X_val, y_val):
        result = permutation_importance(
            model,
            X_val,
            y_val,
            scoring="accuracy",
            n_repeats=10,
            random_state=RANDOM_STATE,
        )
        return (
            pd.DataFrame(
                {
                    "feature": X_val.columns,
                    "acc_drop_mean": result.importances_mean,
                    "acc_drop_std": result.importances_std,
                }
            )
            .assign(group=lambda df: df["feature"].map(feature_group))
            .sort_values("acc_drop_mean", ascending=False)
            .reset_index(drop=True)
        )

    m1_perm_ranking = _perm_ranking(
        m1_perm_model, X_m1.loc[perm_val_idx], y_tier.loc[perm_val_idx]
    )
    m2_perm_ranking = _perm_ranking(
        m2_perm_model, X_m2.loc[perm_val_idx], y_tier_num_series.loc[perm_val_idx]
    )
    return m1_perm_ranking, m2_perm_ranking


@app.cell
def _(m1_perm_ranking, m2_perm_ranking, plt, sns):
    _palette = {"gameplay": "#4c72b0", "safe meta": "#dd8452", "time/id": "#c44e52"}
    _fig, _axes = plt.subplots(1, 2, figsize=(15, 7))
    for _ax, _ranking, _title in [
        (_axes[0], m1_perm_ranking.head(15), "M1: LogisticRegression"),
        (_axes[1], m2_perm_ranking.head(15), "M2: LightGBM"),
    ]:
        sns.barplot(
            data=_ranking,
            x="acc_drop_mean",
            y="feature",
            hue="group",
            palette=_palette,
            ax=_ax,
        )
        _ax.set_title(_title)
        _ax.set_xlabel("spadek accuracy po przetasowaniu cechy (zbiór walidacyjny)")
        _ax.set_ylabel("")
        _ax.legend(title="grupa cech", loc="lower right")
    plt.tight_layout()
    plt.gcf()
    return


@app.cell
def _(m2_perm_ranking):
    m2_perm_ranking.head(10).round(4)
    return


@app.cell(hide_code=True)
def _(m1_perm_ranking, m2_perm_ranking, mo):
    _m1_top = ", ".join(f"`{f}`" for f in m1_perm_ranking.head(3)["feature"])
    _m2_top = ", ".join(f"`{f}`" for f in m2_perm_ranking.head(3)["feature"])
    mo.md(
        f"""
    Permutation importance potwierdza ogólny obraz z SHAP, chociaż mierzy inną wielkość - spadek jakości predykcji po przetasowaniu cechy zamiast przypisanego jej wkładu:

    - najważniejsze cechy M1 to {_m1_top}; wszystkie opisują rozgrywkę,
    - najważniejsze cechy M2 to {_m2_top}; górę rankingu ponownie zajmują metadane związane z czasem i identyfikatorem meczu.

    Kolejność cech nie jest identyczna jak w SHAP, ale wniosek pozostaje ten sam: M1 zależy głównie od miar farmy, natomiast M2 od metadanych. Spadki po przetasowaniu pojedynczych kolumn są częściowo ograniczane przez korelacje - model może odzyskać podobną informację z cech pokrewnych (`start_time` ↔ `match_id` ↔ `match_seq_num`). Dlatego poniżej tasuję również całe grupy cech.
    """
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Tasowanie grup cech - ile wyniku M2 siedzi w metadanych?

    Tasuję całe grupy cech jedną wspólną permutacją wierszy i mierzę accuracy na zbiorze walidacyjnym. Eksperyment sprawdza, jak zmieni się działanie wytrenowanego modelu po zerwaniu związku danej grupy z rangą i pozostałymi informacjami o meczu.
    """)
    return


@app.cell
def _(
    GAMEPLAY_FEATURES,
    RANDOM_STATE,
    SAFE_META_FEATURES,
    TIME_FEATURES,
    X_m1,
    X_m2,
    accuracy_score,
    m1_perm_model,
    m2_perm_model,
    np,
    pd,
    perm_val_idx,
    y_tier,
    y_tier_num_series,
):
    def _grouped_permutation(model, X_val, y_val, groups, n_repeats=20):
        rng = np.random.default_rng(RANDOM_STATE)
        base_acc = accuracy_score(y_val, model.predict(X_val))
        rows = []
        for group_name, cols in groups.items():
            drops = []
            for _ in range(n_repeats):
                X_perm = X_val.copy()
                perm = rng.permutation(len(X_perm))
                X_perm[cols] = X_perm[cols].to_numpy()[perm]
                drops.append(base_acc - accuracy_score(y_val, model.predict(X_perm)))
            rows.append(
                {
                    "group": group_name,
                    "n_features": len(cols),
                    "base_val_acc": round(float(base_acc), 4),
                    "acc_after_shuffle": round(base_acc - float(np.mean(drops)), 4),
                    "acc_drop_mean": round(float(np.mean(drops)), 4),
                    "acc_drop_std": round(float(np.std(drops)), 4),
                }
            )
        return (
            pd.DataFrame(rows)
            .sort_values("acc_drop_mean", ascending=False)
            .reset_index(drop=True)
        )

    m2_group_perm = _grouped_permutation(
        m2_perm_model,
        X_m2.loc[perm_val_idx],
        y_tier_num_series.loc[perm_val_idx],
        {
            "time/id": TIME_FEATURES,
            "safe meta": SAFE_META_FEATURES,
            "time/id + safe meta": TIME_FEATURES + SAFE_META_FEATURES,
            "gameplay": GAMEPLAY_FEATURES,
        },
    )
    m1_group_perm = _grouped_permutation(
        m1_perm_model,
        X_m1.loc[perm_val_idx],
        y_tier.loc[perm_val_idx].to_numpy(),
        {"gameplay (wszystkie cechy M1)": list(X_m1.columns)},
    )
    return m1_group_perm, m2_group_perm


@app.cell
def _(m2_group_perm):
    m2_group_perm
    return


@app.cell
def _(m1_group_perm):
    m1_group_perm
    return


@app.cell(hide_code=True)
def _(m1_group_perm, m2_group_perm, mo):
    _g = m2_group_perm.set_index("group")
    _base = float(_g["base_val_acc"].iloc[0])
    _time_acc = float(_g.loc["time/id", "acc_after_shuffle"])
    _meta_acc = float(_g.loc["time/id + safe meta", "acc_after_shuffle"])
    _game_acc = float(_g.loc["gameplay", "acc_after_shuffle"])
    _m1_acc = float(m1_group_perm["acc_after_shuffle"].iloc[0])
    _m1_base = float(m1_group_perm["base_val_acc"].iloc[0])
    mo.md(
        f"""
    Wyniki tasowania grupowego dla M2 (baza: accuracy {_base:.3f} na walidacji):

    - po przetasowaniu pięciu cech **time/id** accuracy spada do **{_time_acc:.3f}**, czyli niewiele powyżej poziomu losowego wyboru jednej z ośmiu klas,
    - po przetasowaniu **wszystkich metadanych** wynik jest bardzo podobny i wynosi **{_meta_acc:.3f}**,
    - po przetasowaniu wszystkich 48 cech **gameplay** accuracy spada do **{_game_acc:.3f}**. Jest to zauważalna strata, ale model zachowuje większość swojej jakości dzięki metadanym.

    Dla porównania przetasowanie wszystkich cech M1 obniża jego accuracy z {_m1_base:.3f} do {_m1_acc:.3f}, czyli praktycznie do poziomu losowego. To potwierdza, że model rzeczywiście opiera się na informacjach gameplayowych, ponieważ nie ma dostępu do innego źródła sygnału.

    Ważne zastrzeżenie: wynik {_time_acc:.3f} po przetasowaniu time/id **nie oznacza**, że model wytrenowany od początku bez metadanych osiągnąłby taką samą jakość. Permutation importance opisuje zależności już wytrenowanego modelu. Jego drzewa zostały zbudowane przede wszystkim wokół podziałów po czasie i identyfikatorach, dlatego po zniszczeniu tych informacji model nie może swobodnie zastąpić ich cechami gameplay. LightGBM trenowany wyłącznie na cechach z gry osiągał w M2 około 0.30–0.35. Oba wyniki wskazują jednak, że po udostępnieniu metadanych model uczynił z nich główne źródło predykcji, a cechy z gry pełnią rolę uzupełniającą.
    """
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### PDP/ICE - kształt zależności

    Dla każdego modelu porównuję dwie cechy. Oś Y przedstawia przewidywane prawdopodobieństwo klasy Immortal:

    - **M2:** `start_time`, czyli potencjalne proxy partii zbierania danych, oraz `last_hits_per_min`, czyli cecha gameplay,
    - **M1:** `bench_gold_per_min_mean` i `last_hits_per_min`, czyli dwie najważniejsze cechy według globalnego rankingu SHAP.

    Cienkie linie przedstawiają ICE dla 150 losowych meczów, a linia przerywana pokazuje PDP, czyli średnią po pełnym zbiorze. Dla M1 wcześniej uzupełniam braki medianą, zgodnie z działaniem pipeline'u, ponieważ PDP nie może zbudować siatki dla kolumn zawierających braki.
    """)
    return


@app.cell
def _(
    PartialDependenceDisplay,
    RANDOM_STATE,
    X_m2,
    m2_class_names,
    m2_model,
    plt,
):
    # cast na float: siatka PDP generuje floaty, a pandas 3 nie wstawi ich do int64
    _X_pdp = X_m2.astype("float64")
    _disp = PartialDependenceDisplay.from_estimator(
        m2_model,
        _X_pdp,
        features=["start_time"],
        target=m2_class_names.index("Immortal"),
        kind="both",
        subsample=150,
        random_state=RANDOM_STATE,
    )
    _disp.figure_.set_size_inches(9, 5.5)
    _disp.figure_.suptitle("M2 - PDP/ICE: start_time → P(Immortal)", fontsize=12)
    plt.tight_layout()
    plt.gcf()
    return


@app.cell
def _(
    PartialDependenceDisplay,
    RANDOM_STATE,
    X_m2,
    m2_class_names,
    m2_model,
    plt,
):
    _X_pdp = X_m2.astype("float64")
    _disp = PartialDependenceDisplay.from_estimator(
        m2_model,
        _X_pdp,
        features=["last_hits_per_min"],
        target=m2_class_names.index("Immortal"),
        kind="both",
        subsample=150,
        random_state=RANDOM_STATE,
    )
    _disp.figure_.set_size_inches(9, 5.5)
    _disp.figure_.suptitle(
        "M2 - PDP/ICE: last_hits_per_min → P(Immortal)", fontsize=12
    )
    plt.tight_layout()
    plt.gcf()
    return


@app.cell
def _(PartialDependenceDisplay, RANDOM_STATE, X_m1, m1_model, plt):
    _X_pdp = X_m1.fillna(X_m1.median()).astype("float64")
    _disp = PartialDependenceDisplay.from_estimator(
        m1_model,
        _X_pdp,
        features=["bench_gold_per_min_mean"],
        target="Immortal",
        kind="both",
        subsample=150,
        random_state=RANDOM_STATE,
    )
    _disp.figure_.set_size_inches(9, 5.5)
    _disp.figure_.suptitle(
        "M1 - PDP/ICE: bench_gold_per_min_mean → P(Immortal)", fontsize=12
    )
    plt.tight_layout()
    plt.gcf()
    return


@app.cell
def _(PartialDependenceDisplay, RANDOM_STATE, X_m1, m1_model, plt):
    _X_pdp = X_m1.fillna(X_m1.median()).astype("float64")
    _disp = PartialDependenceDisplay.from_estimator(
        m1_model,
        _X_pdp,
        features=["last_hits_per_min"],
        target="Immortal",
        kind="both",
        subsample=150,
        random_state=RANDOM_STATE,
    )
    _disp.figure_.set_size_inches(9, 5.5)
    _disp.figure_.suptitle(
        "M1 - PDP/ICE: last_hits_per_min → P(Immortal)", fontsize=12
    )
    plt.tight_layout()
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Krzywe potwierdzają zasadniczą różnicę między modelami:

    - **M2, `start_time`:** średnia predykcja przez większość zakresu utrzymuje się w pobliżu 0.20, po czym przy prawej krawędzi gwałtownie spada niemal do zera. Podobny próg widać na wielu liniach ICE. Nie jest to płynna zależność związana z jakością gry, lecz reakcja drzewa na konkretny zakres czasu. Ze względu na silną korelację `start_time` z innymi metadanymi nie interpretuję tego wykresu przyczynowo.
    - **M2, `last_hits_per_min`:** krzywa PDP jest prawie płaska i pozostaje w okolicy 0.11. Tempo farmy nie zmienia więc istotnie średniego prawdopodobieństwa klasy Immortal w tym modelu, gdy pozostałe cechy są utrzymywane bez zmian.
    - **M1, `bench_gold_per_min_mean`:** krzywa jest gładka i rosnąca - od wartości bliskiej zera do około 0.47. Im wyższy benchmark GPM, tym większe przewidywane prawdopodobieństwo klasy Immortal.
    - **M1, `last_hits_per_min`:** zależność jest podobna: prawdopodobieństwo rośnie monotonicznie i przy najwyższych wartościach dochodzi do około 0.22.

    **Czy druga metoda potwierdza SHAP?** Tak, choć poszczególne rankingi nie są identyczne. Permutation importance ponownie wskazuje farmę jako główne źródło informacji w M1 oraz metadane jako najważniejsze cechy M2. Tasowanie grupowe pokazuje, że jakość M2 znacznie silniej zależy od metadanych niż od całej grupy gameplay. PDP/ICE uzupełnia ten obraz, pokazując gładkie i monotoniczne zależności w modelu liniowym oraz dominujący próg czasowy w M2. SHAP opisuje, jakie wkłady model przypisuje cechom, permutation importance mierzy wrażliwość jakości predykcji na ich zniszczenie, a PDP/ICE pokazuje kształt reakcji modelu.
    """)
    return


@app.cell(hide_code=True)
def _(m1_cv, m2_cv, m2_group_perm, mo, shap_group_share):
    _g = m2_group_perm.set_index("group")
    _meta_share = float(shap_group_share.loc[["time/id", "safe meta"], "share"].sum())
    _base = float(_g["base_val_acc"].iloc[0])
    _time_acc = float(_g.loc["time/id", "acc_after_shuffle"])
    _game_acc = float(_g.loc["gameplay", "acc_after_shuffle"])
    mo.md(
        f"""
    ## 4. Porównanie M1 vs M2 - która historia jest sensowniejsza?

    Zestawienie dowodów zebranych w sekcjach 2-3:

    | Dowód | M1 (LogReg, gameplay) | M2 (LightGBM, gameplay + meta) |
    |---|---|---|
    | accuracy (5-fold CV) | {m1_cv["display"]} | {m2_cv["display"]} |
    | top 3 cechy wg SHAP | bench GPM, last hits/min, duration | match_id, start_time, match_seq_num |
    | udział metadanych w sumie średnich &#124;SHAP&#124; | 0% (model ich nie widzi) | ~{_meta_share * 100:.0f}% |
    | top cecha wg permutation importance | bench_gold_per_min_mean | start_time |
    | accuracy po przetasowaniu time/id | n/d | {_base:.3f} → {_time_acc:.3f} |
    | accuracy po przetasowaniu całego gameplay | spadek do ~0.126 (poziom losowy) | {_base:.3f} → {_game_acc:.3f} |
    | kształt PDP kluczowych cech | gładki, monotoniczny | silny próg dla start_time |
    | wyjaśnienia lokalne (3 mecze) | błędy o 1–3 poziomy, argumenty z gry | poprawne predykcje zdominowane przez metadane |

    **Czy M2, mimo wyższego accuracy, opiera się na cechach interpretowalnych w kategoriach jakości gry?** Częściowo. Gameplayowa część jego wyjaśnień jest sensowna i pokrywa się z M1 - pojawiają się tempo farmy, denies i benchmarki - ale stanowi mniejszość. Metadane odpowiadają za około {_meta_share * 100:.0f}% sumy średnich |SHAP|, a pierwsze cztery miejsca zarówno w globalnym rankingu SHAP, jak i permutation importance zajmują cechy niezwiązane bezpośrednio z KDA, GPM czy XPM. Po przetasowaniu całej grupy gameplay model nadal osiąga {_game_acc:.3f}, co pokazuje, że większość jakości tego wytrenowanego modelu pochodzi z metadanych.

    **Czy część ważnych cech M2 to proxy momentu lub partii zbierania danych?** Tak. `match_id`, `start_time`, `match_seq_num`, `patch` i `start_hour` opisują czas, kolejność lub techniczny kontekst pobrania meczu. Wskazują na to trzy obserwacje: gwałtowny spadek accuracy po przetasowaniu metadanych, progowa reakcja PDP na `start_time` oraz lokalne wyjaśnienia, w których największe wkłady często pochodzą właśnie z tych cech. Gdyby sposób zbierania meczów był niezależny od rangi, taki sygnał nie powinien być stabilnym predyktorem poziomu graczy.

    **Jak na tym tle wypadają wyjaśnienia M1?** Są bardziej zgodne z wiedzą domenową. Globalnie dominują benchmarki i tempo farmy, kierunki wpływu dla klasy Immortal są intuicyjne, a lokalne decyzje wynikają z cech opisujących mecz. Nie oznacza to, że model jest dokładny - w trzech przykładach myli się o jeden, dwa i trzy poziomy. Jego niskie accuracy pokazuje raczej, że same zagregowane statystyki jednego meczu nie rozdzielają rang wystarczająco dobrze.

    **Który model jest więc „lepszy”?** Odpowiedź zależy od celu:

    - jeśli liczy się przede wszystkim wynik na danych powstałych w podobnym procesie zbierania, lepszy jest M2, ponieważ skutecznie wykorzystuje dostępny sygnał,
    - jeśli celem jest wnioskowanie o randze na podstawie przebiegu rozgrywki i generalizacja na mecze zebrane w innym czasie lub inną procedurą, bardziej wiarygodną historię opowiada M1 albo model drzewiasty ograniczony do cech gameplay. W M2 występuje shortcut learning: model rozpoznaje strukturę zbioru, a ten sygnał może osłabnąć lub zniknąć po zmianie sposobu pozyskiwania danych.

    Po tej analizie „lepszy model” oznacza dla mnie model, który łączy dobry wynik z mechanizmem decyzyjnym zgodnym z celem zadania. Samo accuracy mierzy tutaj nie tylko jakość modelu, lecz także jego dopasowanie do konkretnego procesu zbierania danych.
    """
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Raport wniosków

    **Najważniejsze obserwacje z analizy XAI.** SHAP, permutation importance oraz PDP/ICE prowadzą do spójnego wniosku: model M2 korzysta przede wszystkim z metadanych związanych z procesem zbierania danych. Najważniejszą cechą według globalnego rankingu SHAP jest `match_id`, a łącznie na grupy time/id i safe meta przypada około 60% sumy średnich |SHAP|. Tasowanie grup cech pokazuje praktyczne znaczenie tej zależności. Po zerwaniu związku pięciu cech time/id z etykietą i pozostałymi informacjami accuracy M2 spada z 0.715 do 0.167, natomiast po przetasowaniu wszystkich 48 cech gameplay pozostaje na poziomie 0.601. Krzywa PDP dla `start_time` jest przez większość zakresu płaska, ale przy końcu zakresu pojawia się gwałtowny spadek, co wskazuje na silny próg czasowy w modelu. Dla `last_hits_per_min` średnia krzywa M2 jest niemal płaska. Wyjaśnienia lokalne uzupełniają ten obraz: M2 poprawnie klasyfikuje trzy wybrane mecze, lecz jego najsilniejsze argumenty są zwykle metadanymi. M1 w tych samych przykładach myli się o jeden do trzech poziomów, ale wszystkie jego decyzje wynikają z cech opisujących grę.

    **Który model dostarcza sensowniejszych wyjaśnień?** Z punktu widzenia celu „przebieg meczu → ranga” bardziej sensowne są wyjaśnienia M1. Model opiera się na benchmarkach farmy, last hitach, GPM, XPM i długości meczu. Dla klasy Immortal wyższe wartości benchmarku GPM i `last_hits_per_min` zwiększają wynik modelu, a krzywe PDP są gładkie i monotoniczne. Są to zależności, które można uzasadnić wiedzą domenową, nawet jeśli ich moc predykcyjna jest ograniczona. M2 również wykorzystuje część tych sygnałów, ale są one wyraźnie słabsze od informacji o czasie, identyfikatorze i technicznym kontekście pobrania rekordu. Jego wyjaśnienia są więc statystycznie skuteczne w tym zbiorze, lecz słabiej odpowiadają pytaniu merytorycznemu.

    **Czy analiza zmienia ocenę modelu z M2?** Przede wszystkim ją precyzuje. Porównanie zestawów cech w M2 już sugerowało, że metadane odpowiadają za dużą część wyniku. Analiza XAI pokazuje teraz skalę i mechanizm tego zjawiska: metadane dominują w rankingu globalnym, w lokalnych predykcjach oraz w spadkach jakości po tasowaniu. Nie oznacza to, że LightGBM jest z natury gorszym algorytmem. Problem wynika z zestawu cech i procesu przygotowania danych - mając dostęp do bardzo łatwego skrótu, model wykorzystał go zamiast budować predykcję głównie na informacjach o grze.

    **Rekomendacje na dalszy etap.** Z pipeline'u należałoby usunąć `match_id`, `match_seq_num`, surowy `start_time` i inne zmienne identyfikujące partię pobrania danych. Mecze dla poszczególnych rang powinny być zbierane w porównywalnych oknach czasowych i możliwie losowo, aby ranga nie była skorelowana z sesją pozyskania rekordów. Walidację warto dzielić według czasu lub sesji zbierania, a nie tylko losowo po wierszach, oraz raportować osobno wyniki modelu gameplay-only. Dobrym kolejnym kandydatem byłby LightGBM ograniczony do cech z gry, oceniany na danych pochodzących z innego okna czasowego.

    **Wniosek końcowy.** M2 jest wyraźnie lepszy pod względem accuracy na obecnym zbiorze, ale jego wynik opisuje dopasowanie pary „model + sposób zebrania danych”. M1 jest słabszy numerycznie, lecz jego mechanizm decyzyjny jest bliższy właściwemu celowi projektu. Narzędzia XAI nie zastępują oceny jakości modelu, ale pokazują, czy wysoki wynik został osiągnięty z powodów, które mają szansę utrzymać się po zmianie danych.
    """)
    return


if __name__ == "__main__":
    app.run()
