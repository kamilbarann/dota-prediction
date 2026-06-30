import marimo

__generated_with = "0.22.5"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import marimo
    from collections import Counter

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    from sklearn.base import clone
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, confusion_matrix
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    sns.set_theme(style="whitegrid")
    return (
        Counter,
        LogisticRegression,
        Pipeline,
        SimpleImputer,
        StandardScaler,
        accuracy_score,
        clone,
        confusion_matrix,
        json,
        marimo,
        np,
        pd,
        plt,
        sns,
        train_test_split,
    )


@app.cell(hide_code=True)
def _(marimo):
    marimo.md(
        """
        # Milestone 1 - Dota Rank Prediction

        """
    )
    return


@app.cell
def _(json):
    with open("competition_train.json") as f:
        train_raw = json.load(f)

    with open("competition_test.json") as f:
        test_raw = json.load(f)

    match = train_raw[0]
    player = match["players"][0]
    return match, player, test_raw, train_raw


@app.cell(hide_code=True)
def _(marimo):
    marimo.md(
        """
        ## 1. Wczytanie danych i struktura JSON

        Dane wejściowe są zagnieżdżone: każdy rekord opisuje jeden mecz, a
        wewnątrz znajduje się lista 10 graczy oraz informacje o drafcie. Zanim przejdziemy do modelowania, trzeba
        przekształcić taki format do tabeli, w której jeden wiersz odpowiada jednemu meczowi.
        """
    )
    return


@app.cell
def _(Counter, match, pd, player, test_raw, train_raw):
    tier_order = [
        "Herald",
        "Guardian",
        "Crusader",
        "Archon",
        "Legend",
        "Ancient",
        "Divine",
        "Immortal",
    ]

    dataset_overview = pd.DataFrame(
        [
            {
                "dataset": "train",
                "match_count": len(train_raw),
                "has_tier": True,
            },
            {
                "dataset": "test",
                "match_count": len(test_raw),
                "has_tier": False,
            },
        ]
    )

    raw_keys_overview = pd.DataFrame(
        {
            "match_level_keys": pd.Series(sorted(match.keys())),
            "player_level_keys": pd.Series(sorted(player.keys())),
        }
    )

    tier_counts = (
        pd.Series(Counter(m["tier"] for m in train_raw))
        .reindex(tier_order)
        .rename("match_count")
    )
    return dataset_overview, raw_keys_overview, tier_counts, tier_order


@app.cell
def _(dataset_overview):
    dataset_overview
    return


@app.cell
def _(raw_keys_overview):
    raw_keys_overview
    return


@app.cell
def _(tier_counts):
    tier_counts
    return


@app.cell(hide_code=True)
def _(marimo):
    marimo.md(
        """
        Zbiór treningowy jest dość dobrze zbalansowany pomiędzy ośmioma tierami,
        więc nie ma tu dużego problemu z dominacją jednej klasy.
        """
    )
    return


@app.cell
def _(np):
    def extract_features(match):
        features = {}
        players = match["players"]
        dur_min = max(match["duration"] / 60, 0.01)
        radiant_score = match.get("radiant_score", 0)
        dire_score = match.get("dire_score", 0)

        features["match_id"] = match["match_id"]
        features["duration"] = match["duration"]
        features["first_blood_time"] = match.get("first_blood_time", 0)
        features["total_kills"] = radiant_score + dire_score
        features["duration_per_kill"] = features["duration"] / (
            features["total_kills"] + 1
        )
        features["gold_per_min_mean"] = np.mean(
            [p.get("gold_per_min", 0) or 0 for p in players]
        )
        features["xp_per_min_mean"] = np.mean(
            [p.get("xp_per_min", 0) or 0 for p in players]
        )
        features["kda_mean"] = np.mean([p.get("kda", 0) or 0 for p in players])
        features["last_hits_mean"] = np.mean(
            [p.get("last_hits", 0) or 0 for p in players]
        )
        features["tower_damage_mean"] = np.mean(
            [p.get("tower_damage", 0) or 0 for p in players]
        )
        features["last_hits_per_min"] = np.mean(
            [(p.get("last_hits", 0) or 0) / dur_min for p in players]
        )
        features["denies_per_min"] = np.mean(
            [(p.get("denies", 0) or 0) / dur_min for p in players]
        )
        features["damage_per_gold"] = np.mean(
            [
                (p.get("hero_damage", 0) or 0) / max(p.get("total_gold", 1) or 1, 1)
                for p in players
            ]
        )

        radiant = [p for p in players if p.get("isRadiant", True)]
        dire = [p for p in players if not p.get("isRadiant", True)]
        rad_nw = np.sum([p.get("net_worth", 0) or 0 for p in radiant])
        dire_nw = np.sum([p.get("net_worth", 0) or 0 for p in dire])
        rad_kda = np.mean([p.get("kda", 0) or 0 for p in radiant])
        dire_kda = np.mean([p.get("kda", 0) or 0 for p in dire])
        features["nw_diff"] = rad_nw - dire_nw
        features["kda_diff"] = rad_kda - dire_kda

        all_net_worth = [p.get("net_worth", 0) or 0 for p in players]
        features["nw_spread"] = np.std(all_net_worth)

        benchmark_mean_keys = [
            "gold_per_min",
            "xp_per_min",
            "last_hits_per_min",
            "kills_per_min",
        ]
        benchmark_summary_keys = benchmark_mean_keys + ["tower_damage"]
        all_percentiles = []
        for key in benchmark_summary_keys:
            percentiles = []
            for player in players:
                benchmarks = player.get("benchmarks") or {}
                if key in benchmarks:
                    percentile = benchmarks[key].get("pct")
                    if percentile is not None:
                        percentiles.append(percentile)

            if key in benchmark_mean_keys:
                features[f"bench_{key}_mean"] = (
                    np.mean(percentiles) if percentiles else np.nan
                )
            all_percentiles.extend(percentiles)

        features["bench_all_mean"] = (
            np.mean(all_percentiles) if all_percentiles else np.nan
        )

        picks_bans = match.get("picks_bans") or []
        features["draft_len"] = len(picks_bans)

        return features

    return (extract_features,)


@app.cell(hide_code=True)
def _(marimo):
    marimo.md(
        """
        ## 2. Spłaszczenie danych i ekstrakcja cech

        Każdy mecz zamieniam na jeden wiersz tabeli. Nie biorę osobno wszystkich
        10 graczy jako osobnych rekordów, tylko liczę z ich statystyk agregaty.


        Celowo nie używam `computed_mmr`, bo to już jest bardzo blisko samego
        rankingu. Wolałem oprzeć model na zwykłych statystykach z meczu.
        """
    )
    return


@app.cell
def _(extract_features, pd, test_raw, train_raw):
    train_df = pd.DataFrame([extract_features(match) for match in train_raw])
    train_df["tier"] = [match["tier"] for match in train_raw]

    test_df = pd.DataFrame([extract_features(match) for match in test_raw])

    dataset_shapes = pd.DataFrame(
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

    preview_cols = [
        "match_id",
        "duration",
        "gold_per_min_mean",
        "bench_all_mean",
        "bench_kills_per_min_mean",
        "nw_diff",
        "draft_len",
        "tier",
    ]
    train_preview = train_df[preview_cols].head()
    return dataset_shapes, test_df, train_df, train_preview


@app.cell
def _(dataset_shapes):
    dataset_shapes
    return


@app.cell
def _(train_preview):
    train_preview
    return


@app.cell(hide_code=True)
def _(marimo):
    marimo.md(
        """
        ## 3. Eksploracja danych i wizualizacje

        Na początek sprawdzam kilka cech, które według mnie powinny dość dobrze
        różnić poziomy gry:

        - średni benchmark GPM,
        - średnie last hits na minutę,
        - denies na minutę,
        - ogólny benchmark `bench_all_mean`.

        Chodzi o to, żeby jeszcze przed trenowaniem modelu zobaczyć, czy w danych
        w ogóle widać sensowny trend.
        """
    )
    return


@app.cell
def _(tier_order, train_df):
    tier_feature_summary = (
        train_df.groupby("tier")[
            [
                "bench_gold_per_min_mean",
                "last_hits_per_min",
                "denies_per_min",
                "bench_all_mean",
            ]
        ]
        .median()
        .reindex(tier_order)
        .round(3)
    )

    tier_feature_summary
    return


@app.cell
def _(plt, sns, tier_order, train_df):
    _fig, _axes = plt.subplots(2, 2, figsize=(14, 10))

    sns.boxplot(
        data=train_df,
        x="tier",
        y="bench_gold_per_min_mean",
        order=tier_order,
        ax=_axes[0, 0],
    )
    _axes[0, 0].set_title("Benchmark GPM (percentile)")
    _axes[0, 0].tick_params(axis="x", rotation=45)

    sns.boxplot(
        data=train_df,
        x="tier",
        y="last_hits_per_min",
        order=tier_order,
        ax=_axes[0, 1],
    )
    _axes[0, 1].set_title("Last hits per minute")
    _axes[0, 1].tick_params(axis="x", rotation=45)

    sns.boxplot(
        data=train_df,
        x="tier",
        y="denies_per_min",
        order=tier_order,
        ax=_axes[1, 0],
    )
    _axes[1, 0].set_title("Denies per minute")
    _axes[1, 0].tick_params(axis="x", rotation=45)

    sns.boxplot(
        data=train_df,
        x="tier",
        y="bench_all_mean",
        order=tier_order,
        ax=_axes[1, 1],
    )
    _axes[1, 1].set_title("Average overall benchmark")
    _axes[1, 1].tick_params(axis="x", rotation=45)

    plt.tight_layout()
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(marimo):
    marimo.md(
        """
        Na wykresach widać kilka dość logicznych zależności:

        - wyższe tiery mają zwykle wyższe benchmarki GPM i wyższy `bench_all_mean`,
        - wraz z rangą rośnie także liczba last hitów na minutę,
        """
    )
    return


@app.cell
def _(tier_order, train_df):
    tier_to_num = {tier: idx for idx, tier in enumerate(tier_order)}
    corr_source = train_df.assign(tier_num=train_df["tier"].map(tier_to_num))

    corr_with_tier = (
        corr_source.drop(columns=["match_id", "tier"])
        .corr(numeric_only=True)["tier_num"]
        .drop("tier_num")
        .sort_values(key=lambda s: s.abs(), ascending=False)
        .head(10)
        .round(3)
        .rename("correlation_with_tier")
        .to_frame()
    )

    corr_with_tier
    return (corr_with_tier,)


@app.cell
def _(corr_with_tier, plt, sns):
    _fig, _ax = plt.subplots(figsize=(8, 5))
    chart_df = corr_with_tier.reset_index().rename(columns={"index": "feature"})
    sns.barplot(data=chart_df, x="correlation_with_tier", y="feature", ax=_ax)
    _ax.set_title("Features most correlated with tier")
    _ax.set_xlabel("Pearson correlation with encoded tier")
    _ax.set_ylabel("")
    plt.tight_layout()
    plt.gcf()
    return


@app.cell
def _(marimo):
    marimo.md(
        f"""
        Dla zakodowanej rangi najmocniej wychodzą tutaj cechy związane z tempem
        farmy i benchmarkami. Najwyżej są **last_hits_per_min** i
        **bench_last_hits_per_min_mean**, co zgadza się z intuicją z boxplotów.
        """
    )
    return


@app.cell(hide_code=True)
def _(marimo):
    marimo.md(
        """
        ## 4. Model klasyfikacyjny i walidacja

        Jako główny model używam tutaj `LogisticRegression`.
        Przed dopasowaniem uzupełniam ewentualne braki medianą i standaryzuję
        cechy, bo dla regresji logistycznej taki pipeline działa lepiej.
        Do oceny jakości robię zwykły podział `train/validation`.
        """
    )
    return


@app.cell
def _(
    LogisticRegression,
    Pipeline,
    SimpleImputer,
    StandardScaler,
    accuracy_score,
    clone,
    pd,
    train_df,
    train_test_split,
):
    feature_cols = [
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
    X = train_df[feature_cols]
    y = train_df["tier"]

    assert "match_id" not in feature_cols
    assert "tier" not in feature_cols

    model_template = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=4000, C=1.0)),
        ]
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    validation_model = clone(model_template)
    validation_model.fit(X_train, y_train)
    validation_predictions = validation_model.predict(X_val)
    holdout_accuracy = accuracy_score(y_val, validation_predictions)

    model = clone(model_template)
    model.fit(X, y)

    validation_results = pd.DataFrame(
        [
            {
                "model": "LogisticRegression",
                "validation_accuracy": round(float(holdout_accuracy), 4),
                "validation_match_count": len(y_val),
            },
        ]
    )
    return (
        feature_cols,
        holdout_accuracy,
        model,
        validation_predictions,
        validation_results,
        y_val,
    )


@app.cell
def _(validation_results):
    validation_results
    return


@app.cell
def _(confusion_matrix, pd, tier_order, validation_predictions, y_val):
    confusion_df = pd.DataFrame(
        confusion_matrix(y_val, validation_predictions, labels=tier_order),
        index=tier_order,
        columns=tier_order,
    )

    errors = []
    for true_tier in tier_order:
        for pred_tier in tier_order:
            if true_tier != pred_tier and confusion_df.loc[true_tier, pred_tier] > 0:
                errors.append(
                    {
                        "true_tier": true_tier,
                        "predicted_tier": pred_tier,
                        "error_count": int(confusion_df.loc[true_tier, pred_tier]),
                    }
                )

    top_confusions = (
        pd.DataFrame(errors)
        .sort_values("error_count", ascending=False)
        .head(5)
        .reset_index(drop=True)
    )
    return confusion_df, top_confusions


@app.cell
def _(confusion_df, plt, sns):
    _fig, _ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(confusion_df, annot=True, fmt="d", cmap="Blues", ax=_ax)
    _ax.set_title("Confusion matrix for the validation set")
    plt.tight_layout()
    plt.gcf()
    return


@app.cell
def _(top_confusions):
    top_confusions
    return


@app.cell(hide_code=True)
def _(feature_cols, holdout_accuracy, marimo):
    marimo.md(
        f"""
        **Podsumowanie walidacji**

        - model: `LogisticRegression`
        - accuracy na zbiorze walidacyjnym: **{holdout_accuracy:.3f}**
        - liczba cech użytych w modelu: **{len(feature_cols)}**

        """
    )
    return


@app.cell(hide_code=True)
def _(marimo):
    marimo.md(
        """
        ## 5. Predykcja na zbiorze testowym i plik submission

        """
    )
    return


@app.cell
def _(feature_cols, model, pd, test_df, tier_order):
    X_test = test_df[feature_cols]
    y_test_pred = model.predict(X_test)

    submission = pd.DataFrame(
        {
            "id": test_df["match_id"],
            "tier": y_test_pred,
        }
    )

    assert len(submission) == len(test_df) == 800
    assert submission["tier"].isna().sum() == 0
    assert set(submission["tier"]).issubset(set(tier_order))

    submission.to_csv("submission.csv", index=False)

    submission.head()
    return (submission,)


@app.cell
def _(holdout_accuracy, pd, submission):
    summary = pd.DataFrame(
        [
            {
                "metric": "validation_accuracy",
                "value": round(float(holdout_accuracy), 4),
            },
            {
                "metric": "model_for_submission",
                "value": "LogisticRegression",
            },
            {
                "metric": "submission_prediction_count",
                "value": len(submission),
            },
        ]
    )

    summary
    return


if __name__ == "__main__":
    app.run()
