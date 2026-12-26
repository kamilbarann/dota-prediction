"""Plot the validation results from aggregate scores alone."""

from matplotlib import rc_context, rcParamsDefault
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle


def plot_accuracy(results, output):
    rows = results["models"]
    columns = [
        ("cv_mean", "Five-fold CV", "Stratified folds", "#235D96"),
        ("random_mean", "Random splits", f"Mean of {len(rows[0]['random_scores'])} splits", "#087864"),
        ("later_patch", "Later patch", f"Patch {results['train_patch']} → {results['validation_patch']}", "#B54B21"),
    ]
    ink, muted = "#172E45", "#486179"
    height = 150 + 61 * len(rows)

    # Ignore any styling applied by the exploratory notebook.
    with rc_context({**rcParamsDefault, "font.family": "DejaVu Sans"}):
        fig = Figure(figsize=(12, height / 90), dpi=180, facecolor="white")
        ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1080), ylim=(height, 0))
        ax.axis("off")

        def text(x, y, value, size=11, color=ink, weight="normal", align="left"):
            ax.text(x, y, value, ha=align, va="center", color=color, size=size, weight=weight)

        text(24, 31, "Rank accuracy", 15, weight="bold")
        text(24, 59, "Feature set and model", color=muted)
        for i, (_, title, subtitle, color) in enumerate(columns):
            x = 340 + 246 * i
            text(x, 31, title, 13, color, "bold")
            text(x, 59, subtitle, color=muted)

        for i, row in enumerate(rows):
            top = 84 + 61 * i
            ax.hlines(top, 24, 1056, color="#DCE5EC", lw=0.8)
            text(24, top + 20, row["features"], 12, weight="bold")
            text(24, top + 43, f"{row['model']} · {row['n_features']} features", 10, muted)
            for j, (metric, _, _, color) in enumerate(columns):
                value = row[metric]
                x = 340 + 246 * j
                ax.add_patch(Rectangle((x, top + 24), 136, 13, color="#E8EFF4", lw=0))
                ax.add_patch(Rectangle((x, top + 24), 136 * value, 13, color=color, lw=0))
                text(x + 222, top + 31, f"{value:.2%}", 12, color, "bold", "right")

        ax.hlines(height - 66, 24, 1056, color="#DCE5EC", lw=0.8)
        train = results["split_train_size"]
        valid = results["split_validation_size"]
        text(24, height - 33, "All bars run from 0 to 100%.", 11, muted)
        text(
            1056, height - 33,
            f"Both split types use {train:,} training and {valid:,} validation matches.",
            11, muted, align="right",
        )
        fig.savefig(output, format="png")
