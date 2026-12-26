"""Reproduce the rank prediction comparison without rerunning the Optuna search."""

import argparse
import json
from pathlib import Path
from statistics import mean, pstdev

import matplotlib

matplotlib.use("Agg")

OUTPUT = Path("results")
METRICS = OUTPUT / "metrics.json"


def evaluate():
    import matplotlib.pyplot as plt
    import pandas as pd
    from sklearn.base import clone
    from sklearn.model_selection import StratifiedShuffleSplit

    from notebook_m3 import app

    # Reuse the notebook's feature extraction, fitted configurations and diagnostics.
    print("Running the M3 notebook...", flush=True)
    _, run = app.run()
    plt.close("all")
    frame = run["train_df"].reset_index(drop=True)
    y = frame["tier"]
    dates = pd.to_datetime(frame["start_time"], unit="s", utc=True).dt.date
    earlier = frame.index[frame["patch"] == 58]
    later = frame.index[frame["patch"] == 59]
    if (
        not len(earlier) or not len(later)
        or len(earlier) + len(later) != len(frame)
        or dates.loc[earlier].max() >= dates.loc[later].min()
        or set(y.loc[earlier]) != set(y.loc[later])
    ):
        raise ValueError("Expected patches 58 and 59 in chronological order with the same tiers.")

    # Use exactly the same random partitions across all model and feature choices.
    seed = run["RANDOM_STATE"]
    splitter = StratifiedShuffleSplit(n_splits=5, train_size=len(earlier), random_state=seed)
    splits = list(splitter.split(frame, y))
    gameplay = run["GAMEPLAY_FEATURES"]
    variants = [
        ("All features", "m2", run["FINAL_FEATURES"], run["m2_cv"]),
        ("Time and IDs only", "m2", run["TIME_FEATURES"], None),
        ("Without time and IDs", "m2", gameplay + run["SAFE_META_FEATURES"], None),
        ("Gameplay only", "m2", gameplay, None),
        ("Gameplay baseline", "m1", run["M1_FEATURES"], run["m1_cv"]),
    ]
    rows = []
    for label, key, columns, cv in variants:
        print(f"Evaluating {label}...", flush=True)
        model = run[f"{key}_model"]
        X = frame[columns]
        if cv is None:
            cv = run["evaluate_cv"](lambda: clone(model), X, y, needs_numeric_y=True)

        random_scores = [score(model, X, y, train, valid) for train, valid in splits]
        rows.append({
            "features": label,
            "model": "LightGBM" if key == "m2" else "Logistic regression",
            "n_features": len(columns),
            "cv_mean": round(cv["mean_acc"], 6),
            "cv_sd": round(cv["std_acc"], 6),
            "random_mean": round(mean(random_scores), 6),
            "random_sd": round(pstdev(random_scores), 6),
            "random_scores": [round(value, 6) for value in random_scores],
            "later_patch": round(score(model, X, y, earlier, later), 6),
        })

    return {
        "metric": "accuracy",
        "seed": seed,
        "labeled_matches": len(frame),
        "tiers": y.nunique(),
        "utc_dates": dates.nunique(),
        "train_patch": 58,
        "validation_patch": 59,
        "split_train_size": len(earlier),
        "split_validation_size": len(later),
        "models": rows,
        "m2_mean_absolute_shap_share": run["shap_group_share"]["share"].to_dict(),
        "m2_permutation_validation_size": len(run["perm_val_idx"]),
        "m2_group_permutation": run["m2_group_perm"].to_dict(orient="records"),
    }


def score(model, X, y, train, valid):
    """Fit a fresh estimator so that no fitted state crosses split boundaries."""
    from sklearn.base import clone

    fitted = clone(model).fit(X.iloc[train], y.iloc[train])
    return float(fitted.score(X.iloc[valid], y.iloc[valid]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true", help="Use the saved metrics without match data.")
    args = parser.parse_args()
    if args.plot_only:
        results = json.loads(METRICS.read_text())
    else:
        if not Path("competition_train.json").is_file():
            parser.error("Provide competition_train.json in the project root or use --plot-only.")
        results = evaluate()
        OUTPUT.mkdir(exist_ok=True)
        METRICS.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        print(f"Wrote {METRICS}")

    from plot_results import plot_accuracy

    plot_accuracy(results, OUTPUT / "accuracy.png")
    print("Wrote results/accuracy.png")


if __name__ == "__main__":
    main()
